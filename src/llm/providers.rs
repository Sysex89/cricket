use anyhow::{Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use log::{debug, error, warn};
use reqwest::Client;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::sleep;

use crate::config::{redact_url_for_debug, Config};
use crate::security::redact;
use crate::Provider;
use crate::obs;

use super::{LLMRequest, LLMResponse, Message, TokenSink, ToolCall, ToolChoice, ToolSpec, Usage};

/// Trait for LLM providers
#[async_trait]
pub trait LLMProvider: Send + Sync {
    /// Send a request to the LLM and get a response
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse>;

    /// Stream a response, emitting assistant text to `sink` as it arrives, and
    /// returning the fully assembled response (including tool calls).
    ///
    /// The default implementation falls back to a single non-streaming `chat`
    /// call, so providers without streaming support still work.
    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let response = self.chat(request).await?;
        if !response.content.is_empty() {
            sink.on_text(&response.content);
        }
        Ok(response)
    }

    /// Get the provider name
    fn name(&self) -> &str;

    /// Check if the provider is available
    async fn is_available(&self) -> bool;
}

/// Mistral AI provider

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status.as_u16() == 529
        || status.is_server_error()
}

/// Diagnostics are sanitized before construction; raw reqwest errors are not
/// retained as sources because their URL may contain credentials.
#[derive(Debug, thiserror::Error)]
enum ProviderFailure {
    #[error("API error: {status} - {message}")]
    Http {
        status: reqwest::StatusCode,
        // Preserve these for the next step's Retry-After scheduling policy.
        #[allow(dead_code)]
        retry_after: Option<String>,
        #[allow(dead_code)]
        retry_after_ms: Option<String>,
        message: String,
    },
    #[error("{message}")]
    Transport { kind: TransportKind, message: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportKind {
    Timeout,
    Connect,
    Other,
}

fn is_retryable_error(err: &anyhow::Error) -> bool {
    match err.downcast_ref::<ProviderFailure>() {
        Some(ProviderFailure::Http { status, .. }) => is_retryable_status(*status),
        Some(ProviderFailure::Transport { kind, .. }) => {
            matches!(kind, TransportKind::Timeout | TransportKind::Connect)
        }
        None => false,
    }
}

/// Reqwest errors can include the full request URL, which may contain userinfo
/// or query credentials. Keep the useful error text while replacing the URL
/// and any configured API key before it reaches logs or the agent.
fn safe_transport_error(
    error: reqwest::Error,
    endpoint: &str,
    explicit_key: Option<&str>,
    context: &str,
) -> anyhow::Error {
    let kind = if error.is_timeout() {
        TransportKind::Timeout
    } else if error.is_connect() {
        TransportKind::Connect
    } else {
        TransportKind::Other
    };
    let safe_endpoint = redact_url_for_debug(endpoint);
    let mut message = error.to_string();
    if let Some(url) = error.url() {
        message = message.replace(url.as_str(), &redact_url_for_debug(url.as_str()));
    }
    message = message.replace(endpoint, &safe_endpoint);
    ProviderFailure::Transport {
        kind,
        message: format!("{}: {}", context, redact(&message, explicit_key)),
    }.into()
}

async fn non_streaming_body(
    response: reqwest::Response,
    endpoint: &str,
    explicit_key: Option<&str>,
    provider: &str,
) -> Result<String> {
    let status = response.status();
    let retry_header = |name: &str| response.headers().get(name)
        .and_then(|value| value.to_str().ok()).map(|value| redact(value, explicit_key));
    let retry_after = retry_header("retry-after");
    let retry_after_ms = retry_header("retry-after-ms");
    let body = match response.text().await {
        Ok(body) => body,
        Err(error) => {
            let error = safe_transport_error(error, endpoint, explicit_key,
                &format!("Failed to read response from {} API", provider));
            if status.is_success() { return Err(error); }
            // A failed error-body read must not turn a permanent HTTP status
            // into a retryable transport failure.
            error.to_string()
        }
    };
    if !status.is_success() {
        let safe_body = redact(&body, explicit_key);
        error!("{} API error: {} - {}", provider, status, safe_body);
        return Err(ProviderFailure::Http {
            status, retry_after, retry_after_ms,
            message: truncate_string(&safe_body, 200),
        }.into());
    }
    Ok(body)
}

async fn with_retry<F, Fut, T>(mut f: F, max_attempts: usize) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let mut attempts = 0;
    loop {
        attempts += 1;
        match f().await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if attempts >= max_attempts || !is_retryable_error(&e) {
                    return Err(e);
                }
                let backoff = Duration::from_millis(250 * (1 << (attempts - 1)));
                warn!("Retryable error (attempt {}/{}): {}. Retrying in {:?}", attempts, max_attempts, e, backoff);
                sleep(backoff).await;
            }
        }
    }
}


#[derive(Debug, Clone)]
pub struct MistralProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for MistralProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_openai_payload(&request, false, "any");

        debug!("Sending request to Mistral API: {}", redact_url_for_debug(&url));

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let timer = obs::Timer::start();

        let res = with_retry(
            move || {
                let client = client.clone();
                let config = config.clone();
                let url = url_clone.clone();
                let payload = payload_clone.clone();
                let req = req.clone();
                async move {
                    let mut req_builder = client.post(&url);
                    for (key, value) in config.get_headers() {
                        req_builder = req_builder.header(key, value);
                    }

                    let response = req_builder
                        .json(&payload)
                        .timeout(Duration::from_secs(config.timeout))
                        .send()
                        .await
                        .map_err(|error| safe_transport_error(
                            error,
                            &url,
                            config.api_key.as_deref(),
                            "Failed to send request to Mistral API",
                        ))?;

                    let body = non_streaming_body(
                        response, &url, config.api_key.as_deref(), "Mistral",
                    ).await?;

                    let json: Value = serde_json::from_str(&body)
                        .context("Failed to parse Mistral API response")?;

                    parse_mistral_response(&json, &req)
                }
            },
            3,
        )
        .await;

        match &res {
            Ok(r) => {
                if let Some(u) = &r.usage {
                    obs::log_model_call(&model_name, Some(u.prompt_tokens), Some(u.completion_tokens), Some(u.total_tokens), timer.elapsed_ms(), true);
                    obs::log_tokens(u.prompt_tokens, u.completion_tokens, u.total_tokens);
                } else {
                    obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), true);
                }
            }
            Err(_) => {
                obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), false);
            }
        }
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_openai_payload(&request, true, "any");
        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }
        let req_builder = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout.saturating_mul(20)));
        stream_openai_compatible(
            req_builder,
            sink,
            "Mistral",
            &url,
            self.config.api_key.as_deref(),
        )
        .await
    }

    fn name(&self) -> &str {
        "mistral"
    }

    async fn is_available(&self) -> bool {
        // Check if we have API key and can reach the endpoint
        if self.config.api_key.is_none() && self.config.provider != Provider::Ollama {
            return false;
        }

        // Simple ping test - skip for now, just check config
        true
    }
}

/// OpenAI provider
#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for OpenAIProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_openai_payload(&request, false, "required");

        debug!("Sending request to OpenAI API: {}", redact_url_for_debug(&url));

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let timer = obs::Timer::start();

        let res = with_retry(
            move || {
                let client = client.clone();
                let config = config.clone();
                let url = url_clone.clone();
                let payload = payload_clone.clone();
                let req = req.clone();
                async move {
                    let mut req_builder = client.post(&url);
                    for (key, value) in config.get_headers() {
                        req_builder = req_builder.header(key, value);
                    }

                    let response = req_builder
                        .json(&payload)
                        .timeout(Duration::from_secs(config.timeout))
                        .send()
                        .await
                        .map_err(|error| safe_transport_error(
                            error,
                            &url,
                            config.api_key.as_deref(),
                            "Failed to send request to OpenAI API",
                        ))?;

                    let body = non_streaming_body(
                        response, &url, config.api_key.as_deref(), "OpenAI",
                    ).await?;

                    let json: Value = serde_json::from_str(&body)
                        .context("Failed to parse OpenAI API response")?;

                    parse_openai_response(&json, &req)
                }
            },
            3,
        )
        .await;

        match &res {
            Ok(r) => {
                if let Some(u) = &r.usage {
                    obs::log_model_call(&model_name, Some(u.prompt_tokens), Some(u.completion_tokens), Some(u.total_tokens), timer.elapsed_ms(), true);
                    obs::log_tokens(u.prompt_tokens, u.completion_tokens, u.total_tokens);
                } else {
                    obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), true);
                }
            }
            Err(_) => {
                obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), false);
            }
        }
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_openai_payload(&request, true, "required");
        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }
        let req_builder = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout.saturating_mul(20)));
        stream_openai_compatible(
            req_builder,
            sink,
            "OpenAI",
            &url,
            self.config.api_key.as_deref(),
        )
        .await
    }

    fn name(&self) -> &str {
        "openai"
    }

    async fn is_available(&self) -> bool {
        self.config.api_key.is_some()
    }
}

/// Ollama provider (local)
#[derive(Debug, Clone)]
pub struct OllamaProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for OllamaProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        // Ollama's /api/chat accepts the OpenAI-style message + tools shape.
        let messages = messages_to_openai_json(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            },
            "stream": request.stream
        });

        if !request.tools.is_empty() {
            payload["tools"] = tools_to_openai_json(&request.tools);
        }

        debug!("Sending request to Ollama API: {}", redact_url_for_debug(&url));

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let timer = obs::Timer::start();

        let res = with_retry(
            move || {
                let client = client.clone();
                let config = config.clone();
                let url = url_clone.clone();
                let payload = payload_clone.clone();
                let req = req.clone();
                async move {
                    let mut req_builder = client.post(&url);
                    // Ollama doesn't typically need auth
                    req_builder = req_builder.header("Content-Type", "application/json");

                    let response = req_builder
                        .json(&payload)
                        .timeout(Duration::from_secs(config.timeout * 2)) // Ollama can be slower
                        .send()
                        .await
                        .map_err(|error| safe_transport_error(
                            error,
                            &url,
                            config.api_key.as_deref(),
                            "Failed to send request to Ollama API",
                        ))?;

                    let body = non_streaming_body(
                        response, &url, config.api_key.as_deref(), "Ollama",
                    ).await?;

                    let json: Value = serde_json::from_str(&body)
                        .context("Failed to parse Ollama API response")?;

                    parse_ollama_response(&json, &req)
                }
            },
            3,
        )
        .await;

        match &res {
            Ok(r) => {
                if let Some(u) = &r.usage {
                    obs::log_model_call(&model_name, Some(u.prompt_tokens), Some(u.completion_tokens), Some(u.total_tokens), timer.elapsed_ms(), true);
                    obs::log_tokens(u.prompt_tokens, u.completion_tokens, u.total_tokens);
                } else {
                    obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), true);
                }
            }
            Err(_) => {
                obs::log_model_call(&model_name, None, None, None, timer.elapsed_ms(), false);
            }
        }
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let mut payload = json!({
            "model": request.model,
            "messages": messages_to_openai_json(&request.messages),
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            },
            "stream": true
        });
        if !request.tools.is_empty() {
            payload["tools"] = tools_to_openai_json(&request.tools);
        }

        let req_builder = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout.saturating_mul(40)));
        stream_ollama(req_builder, sink, &url, self.config.api_key.as_deref()).await
    }

    fn name(&self) -> &str {
        "ollama"
    }

    async fn is_available(&self) -> bool {
        // Ollama typically runs locally without API key
        true
    }
}

/// Create a provider based on configuration
pub async fn create_provider(config: &Config) -> Result<Arc<dyn LLMProvider>> {
    // Bound only connection setup globally; per-request timeouts cap the
    // non-streaming calls, while streaming responses need to stay open.
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(config.timeout))
        .build()
        .context("Failed to create HTTP client")?;

    let provider = match config.provider {
        Provider::Mistral => {
            let p = MistralProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
        Provider::Openai => {
            let p = OpenAIProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
        Provider::Ollama => {
            let p = OllamaProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
    };

    Ok(provider)
}

/// Parse Mistral API response
fn parse_mistral_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    let choices = json
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid Mistral response: missing choices"))?;

    let first_choice = choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("Invalid Mistral response: no choices"))?;

    let message = first_choice
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid Mistral response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let finish_reason = first_choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let usage = parse_openai_usage(json);

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    // Prefer native tool_calls; fall back to recovering them from text for
    // cheaper open-weights models that emit calls inline.
    let mut tool_calls = parse_openai_tool_calls(message);
    if tool_calls.is_empty() {
        tool_calls = extract_tool_calls_from_text(&content);
    }

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse OpenAI API response
fn parse_openai_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    let choices = json
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid OpenAI response: missing choices"))?;

    let first_choice = choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("Invalid OpenAI response: no choices"))?;

    let message = first_choice
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid OpenAI response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let finish_reason = first_choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let usage = parse_openai_usage(json);

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let mut tool_calls = parse_openai_tool_calls(message);
    if tool_calls.is_empty() {
        tool_calls = extract_tool_calls_from_text(&content);
    }

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse Ollama API response
fn parse_ollama_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    let message = json
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid Ollama response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let finish_reason = if json.get("done").and_then(|v| v.as_bool()).unwrap_or(false) {
        Some("stop".to_string())
    } else {
        None
    };

    // Ollama reports token counts as prompt_eval_count / eval_count.
    let usage = {
        let prompt = json.get("prompt_eval_count").and_then(|v| v.as_u64());
        let completion = json.get("eval_count").and_then(|v| v.as_u64());
        match (prompt, completion) {
            (None, None) => None,
            _ => {
                let prompt = prompt.unwrap_or(0) as usize;
                let completion = completion.unwrap_or(0) as usize;
                Some(Usage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: prompt + completion,
                })
            }
        }
    };

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let mut tool_calls = parse_openai_tool_calls(message);
    if tool_calls.is_empty() {
        tool_calls = extract_tool_calls_from_text(&content);
    }

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Serialize conversation messages into the OpenAI/Mistral/Ollama chat shape,
/// including assistant tool-call turns and tool-result messages.
fn messages_to_openai_json(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            if m.role == "tool" {
                // Tool result message
                json!({
                    "role": "tool",
                    "name": m.name.clone().unwrap_or_default(),
                    "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content,
                })
            } else if m.role == "assistant" && !m.tool_calls.is_empty() {
                // Assistant turn that requests tools. Arguments must be a string.
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments.to_string(),
                            }
                        })
                    })
                    .collect();
                json!({
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": calls,
                })
            } else {
                json!({ "role": m.role, "content": m.content })
            }
        })
        .collect()
}

/// Serialize tool specs into the OpenAI/Mistral `tools` array.
fn tools_to_openai_json(tools: &[ToolSpec]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect(),
    )
}

/// Build the OpenAI/Mistral chat payload (messages + optional tools), setting
/// the streaming flag. When streaming we also opt into usage reporting.
///
/// `force_token` is the provider's value for "you must call a tool" — Mistral
/// spells it `"any"`, OpenAI spells it `"required"` — used when the request asks
/// to force a tool call.
fn build_openai_payload(request: &LLMRequest, stream: bool, force_token: &str) -> Value {
    let mut payload = json!({
        "model": request.model,
        "messages": messages_to_openai_json(&request.messages),
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "stream": stream,
    });
    if !request.tools.is_empty() {
        payload["tools"] = tools_to_openai_json(&request.tools);
        payload["tool_choice"] = match request.tool_choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::Required => json!(force_token),
            ToolChoice::None => json!("none"),
        };
    }
    if stream {
        // Ask compatible servers to include a final usage chunk.
        payload["stream_options"] = json!({ "include_usage": true });
    }
    payload
}

/// Accumulates a single streamed tool call across deltas.
#[derive(Default)]
struct ToolAccum {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

/// Merge OpenAI-style streamed `tool_calls` deltas into the accumulator,
/// indexed by the delta's `index` field.
fn accumulate_tool_call_deltas(deltas: &[Value], accum: &mut Vec<ToolAccum>) {
    for d in deltas {
        let idx = d.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        while accum.len() <= idx {
            accum.push(ToolAccum::default());
        }
        let slot = &mut accum[idx];
        if let Some(id) = d.get("id").and_then(|v| v.as_str()) {
            if !id.is_empty() {
                slot.id = Some(id.to_string());
            }
        }
        if let Some(f) = d.get("function") {
            if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                if !n.is_empty() {
                    slot.name = Some(n.to_string());
                }
            }
            if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                slot.arguments.push_str(a);
            }
        }
    }
}

/// Finalize accumulated tool calls into [`ToolCall`]s, parsing argument strings.
fn finalize_tool_accum(accum: Vec<ToolAccum>) -> Vec<ToolCall> {
    accum
        .into_iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let name = a.name.filter(|n| !n.is_empty())?;
            let arguments = if a.arguments.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&a.arguments).unwrap_or_else(|_| json!({}))
            };
            Some(ToolCall {
                id: a.id.unwrap_or_else(|| gen_call_id(i)),
                name,
                arguments,
            })
        })
        .collect()
}

/// Stream an OpenAI/Mistral SSE response, emitting content deltas to `sink` and
/// assembling the final response (content, tool calls, usage).
async fn stream_openai_compatible(
    req_builder: reqwest::RequestBuilder,
    sink: &mut (dyn TokenSink + Send),
    provider: &str,
    endpoint: &str,
    explicit_key: Option<&str>,
) -> Result<LLMResponse> {
    let response = req_builder
        .send()
        .await
        .map_err(|error| {
            safe_transport_error(
                error,
                endpoint,
                explicit_key,
                &format!("Failed to send request to {} API", provider),
            )
        })?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let safe_body = redact(&body, explicit_key);
        error!("{} API error: {} - {}", provider, status, safe_body);
        return Err(anyhow::anyhow!(
            "API error: {} - {}",
            status,
            truncate_string(&safe_body, 200)
        ));
    }

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut content = String::new();
    let mut model = String::from("unknown");
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Usage> = None;
    let mut tool_accum: Vec<ToolAccum> = Vec::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| {
            safe_transport_error(error, endpoint, explicit_key, "Error reading stream chunk")
        })?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            let line = line.trim();
            let data = match line.strip_prefix("data:") {
                Some(d) => d.trim(),
                None => continue,
            };
            if data == "[DONE]" {
                continue;
            }
            let json: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => continue,
            };

            if let Some(m) = json.get("model").and_then(|v| v.as_str()) {
                model = m.to_string();
            }
            if let Some(u) = parse_openai_usage(&json) {
                usage = Some(u);
            }
            if let Some(choice) = json.get("choices").and_then(|v| v.as_array()).and_then(|c| c.first()) {
                if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                    finish_reason = Some(fr.to_string());
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                        if !text.is_empty() {
                            content.push_str(text);
                            sink.on_text(text);
                        }
                    }
                    if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                        accumulate_tool_call_deltas(tcs, &mut tool_accum);
                    }
                }
            }
        }
    }

    let mut tool_calls = finalize_tool_accum(tool_accum);
    if tool_calls.is_empty() {
        tool_calls = extract_tool_calls_from_text(&content);
    }

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Stream an Ollama response (newline-delimited JSON objects), emitting content
/// deltas to `sink` and assembling the final response.
async fn stream_ollama(
    req_builder: reqwest::RequestBuilder,
    sink: &mut (dyn TokenSink + Send),
    endpoint: &str,
    explicit_key: Option<&str>,
) -> Result<LLMResponse> {
    let response = req_builder
        .send()
        .await
        .map_err(|error| {
            safe_transport_error(
                error,
                endpoint,
                explicit_key,
                "Failed to send request to Ollama API",
            )
        })?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        let safe_body = redact(&body, explicit_key);
        error!("Ollama API error: {} - {}", status, safe_body);
        return Err(anyhow::anyhow!(
            "API error: {} - {}",
            status,
            truncate_string(&safe_body, 200)
        ));
    }

    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut content = String::new();
    let mut model = String::from("unknown");
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<Usage> = None;
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| {
            safe_transport_error(error, endpoint, explicit_key, "Error reading stream chunk")
        })?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(nl) = buffer.find('\n') {
            let line: String = buffer.drain(..=nl).collect();
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let json: Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue,
            };

            if let Some(m) = json.get("model").and_then(|v| v.as_str()) {
                model = m.to_string();
            }
            if let Some(message) = json.get("message").and_then(|v| v.as_object()) {
                if let Some(text) = message.get("content").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        content.push_str(text);
                        sink.on_text(text);
                    }
                }
                let calls = parse_openai_tool_calls(message);
                if !calls.is_empty() {
                    tool_calls = calls;
                }
            }
            if json.get("done").and_then(|v| v.as_bool()).unwrap_or(false) {
                finish_reason = Some("stop".to_string());
                let prompt = json.get("prompt_eval_count").and_then(|v| v.as_u64());
                let completion = json.get("eval_count").and_then(|v| v.as_u64());
                if prompt.is_some() || completion.is_some() {
                    let prompt = prompt.unwrap_or(0) as usize;
                    let completion = completion.unwrap_or(0) as usize;
                    usage = Some(Usage {
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        total_tokens: prompt + completion,
                    });
                }
            }
        }
    }

    if tool_calls.is_empty() {
        tool_calls = extract_tool_calls_from_text(&content);
    }

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse the OpenAI-style `usage` object.
fn parse_openai_usage(json: &Value) -> Option<Usage> {
    json.get("usage").and_then(|u| {
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens")?.as_u64()? as usize,
            completion_tokens: u.get("completion_tokens")?.as_u64()? as usize,
            total_tokens: u.get("total_tokens")?.as_u64()? as usize,
        })
    })
}

/// Parse native `tool_calls` from an OpenAI/Mistral/Ollama assistant message.
/// Arguments may be a JSON string (OpenAI/Mistral) or an object (Ollama).
fn parse_openai_tool_calls(message: &serde_json::Map<String, Value>) -> Vec<ToolCall> {
    let Some(calls) = message.get("tool_calls").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (i, call) in calls.iter().enumerate() {
        let function = match call.get("function") {
            Some(f) => f,
            None => continue,
        };
        let name = match function.get("name").and_then(|v| v.as_str()) {
            Some(n) if !n.is_empty() => n.to_string(),
            _ => continue,
        };
        let arguments = match function.get("arguments") {
            Some(Value::String(s)) => {
                serde_json::from_str(s).unwrap_or_else(|_| json!({}))
            }
            Some(obj @ Value::Object(_)) => obj.clone(),
            _ => json!({}),
        };
        let id = call
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| gen_call_id(i));
        out.push(ToolCall { id, name, arguments });
    }
    out
}

/// Recover tool calls emitted as text by cheaper open-weights models. Handles
/// Mistral's `[TOOL_CALLS]` marker, fenced ```json blocks, and bare JSON.
///
/// Recognizes objects shaped like `{"name": ..., "arguments": {...}}` (and the
/// `tool`/`args`/`parameters`/`input` aliases), either singly or in an array.
pub fn extract_tool_calls_from_text(content: &str) -> Vec<ToolCall> {
    let candidate = isolate_tool_call_json(content);
    let Some(candidate) = candidate else {
        return Vec::new();
    };

    let parsed: Value = match serde_json::from_str(&candidate) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut out = Vec::new();
    match parsed {
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if let Some(tc) = normalize_text_tool_call(item, i) {
                    out.push(tc);
                }
            }
        }
        Value::Object(ref map) => {
            // Could be {"tool_calls": [...]} or a single call.
            if let Some(arr) = map.get("tool_calls").and_then(|v| v.as_array()) {
                for (i, item) in arr.iter().enumerate() {
                    if let Some(tc) = normalize_text_tool_call(item, i) {
                        out.push(tc);
                    }
                }
            } else if let Some(tc) = normalize_text_tool_call(&parsed, 0) {
                out.push(tc);
            }
        }
        _ => {}
    }
    out
}

/// Find the JSON substring most likely to contain tool calls.
fn isolate_tool_call_json(content: &str) -> Option<String> {
    let mut text = content.trim();

    // Strip Mistral's tool-call marker if present.
    if let Some(idx) = text.find("[TOOL_CALLS]") {
        text = text[idx + "[TOOL_CALLS]".len()..].trim();
    }

    // Prefer a fenced code block (```json ... ``` or ``` ... ```).
    if let Some(start) = text.find("```") {
        let after = &text[start + 3..];
        let after = after.strip_prefix("json").unwrap_or(after);
        let after = after.trim_start_matches(|c| c == '\n' || c == '\r' || c == ' ');
        if let Some(end) = after.find("```") {
            return Some(after[..end].trim().to_string());
        }
    }

    // Otherwise, take the outermost JSON array or object span.
    let arr = span(text, '[', ']');
    let obj = span(text, '{', '}');
    match (arr, obj) {
        (Some(a), Some(o)) => {
            // Whichever appears first.
            if a.0 <= o.0 {
                Some(text[a.0..=a.1].to_string())
            } else {
                Some(text[o.0..=o.1].to_string())
            }
        }
        (Some(a), None) => Some(text[a.0..=a.1].to_string()),
        (None, Some(o)) => Some(text[o.0..=o.1].to_string()),
        (None, None) => None,
    }
}

/// Byte span from the first `open` to the last `close` (inclusive).
fn span(text: &str, open: char, close: char) -> Option<(usize, usize)> {
    let start = text.find(open)?;
    let end = text.rfind(close)?;
    if end > start {
        Some((start, end))
    } else {
        None
    }
}

/// Normalize a loosely-shaped JSON object into a ToolCall.
fn normalize_text_tool_call(value: &Value, index: usize) -> Option<ToolCall> {
    let obj = value.as_object()?;

    // Some models nest under "function".
    let (name_src, args_src) = if let Some(f) = obj.get("function").and_then(|v| v.as_object()) {
        (f, f)
    } else {
        (obj, obj)
    };

    let name = name_src
        .get("name")
        .or_else(|| name_src.get("tool"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())?
        .to_string();

    let arguments = ["arguments", "args", "parameters", "input"]
        .iter()
        .find_map(|k| args_src.get(*k))
        .map(|v| match v {
            // Arguments may themselves be a JSON string.
            Value::String(s) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
            other => other.clone(),
        })
        .unwrap_or_else(|| json!({}));

    Some(ToolCall {
        id: gen_call_id(index),
        name,
        arguments,
    })
}

/// Generate a 9-character alphanumeric call id (Mistral requires this length).
fn gen_call_id(seed: usize) -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut n = nanos.wrapping_add(seed as u128 * 0x9E3779B97F4A7C15);
    let mut id = String::with_capacity(9);
    for _ in 0..9 {
        id.push(CHARS[(n % CHARS.len() as u128) as usize] as char);
        n /= CHARS.len() as u128;
    }
    id
}

/// Truncate a string to a maximum length
fn truncate_string(s: &str, max_len: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_len {
        s.to_string()
    } else {
        let mut result = String::new();
        for c in chars.into_iter().take(max_len - 3) {
            result.push(c);
        }
        result.push_str("...");
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_classification_uses_typed_metadata_through_context() {
        for (status, retryable) in [(400, false), (401, false), (408, true), (429, true), (503, true), (529, true)] {
            let error = anyhow::Error::new(ProviderFailure::Http {
                status: reqwest::StatusCode::from_u16(status).unwrap(),
                retry_after: None,
                retry_after_ms: None,
                message: "timeout connection temporary rate limit too many".into(),
            }).context("provider failed");
            assert_eq!(is_retryable_error(&error), retryable, "status {status}");
        }
        assert!(!is_retryable_error(&anyhow::anyhow!("timeout connection rate limit")));
        for (kind, retryable) in [(TransportKind::Timeout, true), (TransportKind::Connect, true), (TransportKind::Other, false)] {
            let error = anyhow::Error::new(ProviderFailure::Transport { kind, message: "unrelated text".into() });
            assert_eq!(is_retryable_error(&error), retryable);
        }
    }

    #[test]
    fn native_tool_calls_with_string_arguments() {
        let message = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "abc123def",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": "{\"path\": \"src/main.rs\"}"
                }
            }]
        });
        let calls = parse_openai_tool_calls(message.as_object().unwrap());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].id, "abc123def");
        assert_eq!(calls[0].arguments["path"], "src/main.rs");
    }

    #[test]
    fn native_tool_calls_with_object_arguments() {
        // Ollama returns arguments as an object, not a string.
        let message = json!({
            "tool_calls": [{
                "function": { "name": "grep", "arguments": { "pattern": "TODO", "path": "src" } }
            }]
        });
        let calls = parse_openai_tool_calls(message.as_object().unwrap());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "grep");
        assert_eq!(calls[0].arguments["pattern"], "TODO");
        assert_eq!(calls[0].id.len(), 9); // synthesized
    }

    #[test]
    fn fallback_parses_mistral_marker() {
        let text = r#"[TOOL_CALLS][{"name": "read_file", "arguments": {"path": "Cargo.toml"}}]"#;
        let calls = extract_tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "Cargo.toml");
    }

    #[test]
    fn fallback_parses_fenced_json_block() {
        let text = "Sure, let me do that.\n```json\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n```";
        let calls = extract_tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments["command"], "ls");
    }

    #[test]
    fn fallback_handles_tool_and_parameters_aliases() {
        let text = r#"{"tool": "list_files", "parameters": {"path": "."}}"#;
        let calls = extract_tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_files");
        assert_eq!(calls[0].arguments["path"], ".");
    }

    #[test]
    fn fallback_handles_stringified_arguments() {
        let text = r#"{"name": "grep", "arguments": "{\"pattern\": \"fn\", \"path\": \"src\"}"}"#;
        let calls = extract_tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["pattern"], "fn");
    }

    #[test]
    fn fallback_ignores_plain_prose() {
        let text = "The function `main` lives in src/main.rs and sets up the agent.";
        assert!(extract_tool_calls_from_text(text).is_empty());
    }

    #[test]
    fn fallback_ignores_json_without_tool_name() {
        let text = r#"Here is the config: {"temperature": 0.7, "model": "mistral-small"}"#;
        assert!(extract_tool_calls_from_text(text).is_empty());
    }

    #[test]
    fn streamed_tool_call_deltas_assemble() {
        // Simulate OpenAI/Mistral streaming: name arrives first, arguments in
        // pieces across subsequent deltas.
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[json!({"index": 0, "id": "call00001", "function": {"name": "read_file", "arguments": ""}})],
            &mut accum,
        );
        accumulate_tool_call_deltas(
            &[json!({"index": 0, "function": {"arguments": "{\"path\":"}})],
            &mut accum,
        );
        accumulate_tool_call_deltas(
            &[json!({"index": 0, "function": {"arguments": " \"a.rs\"}"}})],
            &mut accum,
        );

        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].id, "call00001");
        assert_eq!(calls[0].arguments["path"], "a.rs");
    }

    struct OneShotProvider {
        content: String,
    }

    #[async_trait]
    impl LLMProvider for OneShotProvider {
        async fn chat(&self, _request: LLMRequest) -> Result<LLMResponse> {
            Ok(LLMResponse {
                content: self.content.clone(),
                model: "oneshot".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: None,
                tool_calls: Vec::new(),
            })
        }
        fn name(&self) -> &str {
            "oneshot"
        }
        async fn is_available(&self) -> bool {
            true
        }
    }

    #[tokio::test]
    async fn default_chat_stream_falls_back_to_chat() {
        // Providers without native streaming should still emit their content
        // to the sink via the default chat_stream implementation.
        let provider = OneShotProvider {
            content: "hello world".to_string(),
        };
        let mut sink = crate::llm::BufferSink::default();
        let resp = provider
            .chat_stream(LLMRequest::default(), &mut sink)
            .await
            .unwrap();
        assert_eq!(sink.text, "hello world");
        assert_eq!(resp.content, "hello world");
    }

    #[test]
    fn tool_choice_maps_per_provider() {
        let specs = vec![ToolSpec {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
        }];
        let req = |tc| LLMRequest {
            tools: specs.clone(),
            tool_choice: tc,
            ..Default::default()
        };

        // Auto and None are spelled the same across providers.
        assert_eq!(
            build_openai_payload(&req(ToolChoice::Auto), false, "any")["tool_choice"],
            json!("auto")
        );
        assert_eq!(
            build_openai_payload(&req(ToolChoice::None), false, "any")["tool_choice"],
            json!("none")
        );
        // Forcing uses the provider-specific token: Mistral "any", OpenAI "required".
        assert_eq!(
            build_openai_payload(&req(ToolChoice::Required), false, "any")["tool_choice"],
            json!("any")
        );
        assert_eq!(
            build_openai_payload(&req(ToolChoice::Required), false, "required")["tool_choice"],
            json!("required")
        );
    }

    #[test]
    fn tool_choice_omitted_without_tools() {
        let req = LLMRequest {
            tool_choice: ToolChoice::Required,
            ..Default::default()
        };
        // No tools advertised => no tool_choice key at all.
        assert!(build_openai_payload(&req, false, "any").get("tool_choice").is_none());
    }

    #[test]
    fn tools_serialize_to_openai_shape() {
        let specs = vec![ToolSpec {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({"type": "object", "properties": {}}),
        }];
        let arr = tools_to_openai_json(&specs);
        assert_eq!(arr[0]["type"], "function");
        assert_eq!(arr[0]["function"]["name"], "read_file");
    }

    #[test]
    fn parses_mistral_response() {
        let json = json!({
            "model": "mistral-small-latest",
            "choices": [{
                "message": { "role": "assistant", "content": "Hello there." },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16 }
        });
        let resp = parse_mistral_response(&json, &LLMRequest::default()).unwrap();
        assert_eq!(resp.content, "Hello there.");
        assert_eq!(resp.model, "mistral-small-latest");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.usage.unwrap().total_tokens, 16);
        assert!(resp.tool_calls.is_empty());
    }

    #[test]
    fn parses_openai_response() {
        let json = json!({
            "model": "gpt-4o-mini",
            "choices": [{
                "message": { "role": "assistant", "content": "Answer." },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7 }
        });
        let resp = parse_openai_response(&json, &LLMRequest::default()).unwrap();
        assert_eq!(resp.content, "Answer.");
        assert_eq!(resp.usage.unwrap().completion_tokens, 2);
    }

    #[test]
    fn parses_ollama_response_with_usage() {
        let json = json!({
            "model": "llama3",
            "message": { "role": "assistant", "content": "Local answer." },
            "done": true,
            "prompt_eval_count": 18,
            "eval_count": 6
        });
        let resp = parse_ollama_response(&json, &LLMRequest::default()).unwrap();
        assert_eq!(resp.content, "Local answer.");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
        let usage = resp.usage.unwrap();
        assert_eq!(usage.prompt_tokens, 18);
        assert_eq!(usage.total_tokens, 24);
    }

    // --- HTTP / streaming integration tests (against a mock server) ---

    mod http {
        use super::super::*;
        use crate::config::Config;
        use crate::llm::BufferSink;
        use crate::Provider;
        use reqwest::Client;
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        fn cfg(url: &str, provider: Provider) -> Config {
            let mut c = Config::default();
            c.provider = provider;
            c.api_url = Some(url.to_string());
            c.api_key = Some("test-key".to_string());
            c.timeout = 10;
            c
        }

        fn success_body(provider: Provider) -> Value {
            match provider {
                Provider::Ollama => json!({
                    "model":"mock", "message":{"role":"assistant","content":"recovered"}, "done":true,
                }),
                _ => json!({
                    "model":"mock", "choices":[{"message":{"role":"assistant","content":"recovered"}, "finish_reason":"stop"}],
                }),
            }
        }

        #[tokio::test]
        async fn non_streaming_transient_statuses_recover_for_every_provider() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            for provider in [Provider::Mistral, Provider::Openai, Provider::Ollama] {
                for status in [429, 503] {
                    let server = MockServer::start().await;
                    let count = Arc::new(AtomicUsize::new(0));
                    let requests = count.clone();
                    Mock::given(method("POST"))
                        .respond_with(move |_: &wiremock::Request| {
                            if requests.fetch_add(1, Ordering::SeqCst) == 0 {
                                // No magic retry words: classification must use the status.
                                ResponseTemplate::new(status).set_body_string("busy")
                            } else {
                                ResponseTemplate::new(200).set_body_json(success_body(provider))
                            }
                        }).expect(2).mount(&server).await;
                    let client = create_provider(&cfg(&server.uri(), provider)).await.unwrap();
                    assert_eq!(client.chat(LLMRequest::default()).await.unwrap().content, "recovered");
                    assert_eq!(count.load(Ordering::SeqCst), 2);
                }
            }
        }

        #[tokio::test]
        async fn non_streaming_permanent_statuses_never_retry_even_with_retry_words() {
            for provider in [Provider::Mistral, Provider::Openai, Provider::Ollama] {
                for status in [400, 401] {
                    let server = MockServer::start().await;
                    Mock::given(method("POST"))
                        .respond_with(ResponseTemplate::new(status)
                            .set_body_string("timeout connection temporarily rate limit too many: test-key"))
                        .expect(1).mount(&server).await;
                    let client = create_provider(&cfg(&server.uri(), provider)).await.unwrap();
                    let error = client.chat(LLMRequest::default()).await.unwrap_err();
                    assert!(!is_retryable_error(&error));
                    assert!(error.to_string().contains(&status.to_string()));
                    assert!(!format!("{error:#?}").contains("test-key"));
                }
            }
        }

        #[tokio::test]
        async fn non_streaming_exhaustion_preserves_status_headers_and_redaction() {
            for provider in [Provider::Mistral, Provider::Openai, Provider::Ollama] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(ResponseTemplate::new(503)
                        .insert_header("Retry-After", "2")
                        .insert_header("retry-after-ms", "2000")
                        .set_body_string("test-key unavailable"))
                    .expect(3).mount(&server).await;
                let client = create_provider(&cfg(&server.uri(), provider)).await.unwrap();
                let error = client.chat(LLMRequest::default()).await.unwrap_err();
                let Some(ProviderFailure::Http { status, retry_after, retry_after_ms, .. }) = error.downcast_ref() else {
                    panic!("HTTP metadata was lost: {error}");
                };
                assert_eq!(*status, reqwest::StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(retry_after.as_deref(), Some("2"));
                assert_eq!(retry_after_ms.as_deref(), Some("2000"));
                assert!(error.to_string().contains("<redacted>"));
                assert!(!format!("{error:#?}").contains("test-key"));
            }
        }

        #[tokio::test]
        async fn malformed_success_response_is_not_retried() {
            for provider in [Provider::Mistral, Provider::Openai, Provider::Ollama] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(ResponseTemplate::new(200).set_body_string("timeout connection busy"))
                    .expect(1).mount(&server).await;
                let client = create_provider(&cfg(&server.uri(), provider)).await.unwrap();
                let error = client.chat(LLMRequest::default()).await.unwrap_err();
                assert!(!is_retryable_error(&error));
            }
        }

        #[tokio::test]
        async fn sanitized_transport_error_retains_timeout_category() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(100)))
                .mount(&server).await;
            let endpoint = format!("{}/?token=test-key", server.uri());
            let raw_error = Client::new().post(&endpoint).timeout(Duration::from_millis(10))
                .send().await.unwrap_err();
            let error = safe_transport_error(raw_error, &endpoint, Some("test-key"), "request failed");
            assert!(matches!(error.downcast_ref(), Some(ProviderFailure::Transport { kind: TransportKind::Timeout, .. })));
            assert!(is_retryable_error(&error));
            assert!(!format!("{error:#?}").contains("test-key"));
        }

        #[tokio::test]
        async fn mistral_chat_posts_and_parses() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "model": "mistral-small-latest",
                    "choices": [{
                        "message": { "role": "assistant", "content": "hi from mock" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5 }
                })))
                .mount(&server)
                .await;

            let provider = MistralProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Mistral),
            };
            let resp = provider.chat(LLMRequest::default()).await.unwrap();
            assert_eq!(resp.content, "hi from mock");
            assert_eq!(resp.usage.unwrap().total_tokens, 5);
        }

        #[tokio::test]
        async fn openai_chat_posts_and_parses() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "model": "gpt-4o-mini",
                    "choices": [{
                        "message": { "role": "assistant", "content": "openai mock" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                })))
                .mount(&server)
                .await;

            let provider = OpenAIProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Openai),
            };
            let resp = provider.chat(LLMRequest::default()).await.unwrap();
            assert_eq!(resp.content, "openai mock");
        }

        #[tokio::test]
        async fn http_error_status_is_surfaced() {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(500).set_body_string("failure echoed test-key"))
                .mount(&server)
                .await;

            let provider = MistralProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Mistral),
            };
            let err = provider.chat(LLMRequest::default()).await.unwrap_err();
            assert!(err.to_string().contains("500"));
            assert!(!err.to_string().contains("test-key"));
        }

        #[tokio::test]
        async fn mistral_streaming_assembles_text_and_tool_calls() {
            let sse = concat!(
                "data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"abc123xyz\",\"function\":{\"name\":\"read_file\",\"arguments\":\"\"}}]}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}]}}]}\n",
                "data: {\"choices\":[{\"finish_reason\":\"tool_calls\"}]}\n",
                "data: [DONE]\n",
            );
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(sse.as_bytes().to_vec(), "text/event-stream"),
                )
                .mount(&server)
                .await;

            let provider = MistralProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Mistral),
            };
            let mut sink = BufferSink::default();
            let resp = provider
                .chat_stream(LLMRequest::default(), &mut sink)
                .await
                .unwrap();

            assert_eq!(sink.text, "Hello");
            assert_eq!(resp.content, "Hello");
            assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
            assert_eq!(resp.tool_calls.len(), 1);
            assert_eq!(resp.tool_calls[0].name, "read_file");
            assert_eq!(resp.tool_calls[0].arguments["path"], "a.txt");
        }

        #[tokio::test]
        async fn ollama_streaming_assembles_text_and_usage() {
            let body = concat!(
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"done\":false}\n",
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\" there\"},\"done\":false}\n",
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"prompt_eval_count\":4,\"eval_count\":3}\n",
            );
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(body.as_bytes().to_vec(), "application/x-ndjson"),
                )
                .mount(&server)
                .await;

            let provider = OllamaProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Ollama),
            };
            let mut sink = BufferSink::default();
            let resp = provider
                .chat_stream(LLMRequest::default(), &mut sink)
                .await
                .unwrap();

            assert_eq!(sink.text, "Hi there");
            assert_eq!(resp.content, "Hi there");
            assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
            assert_eq!(resp.usage.unwrap().total_tokens, 7);
        }
    }
}
