use anyhow::{Context, Result};
use async_trait::async_trait;
use log::{debug, error};
use reqwest::Client;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;

use crate::config::Config;
use crate::Provider;

use super::{LLMRequest, LLMResponse, Message, ToolCall, Usage};

/// Serialize messages into OpenAI chat format, including assistant tool calls
/// and `tool`-role results. `function.arguments` is sent as a JSON string per spec.
fn openai_messages(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), json!(m.role));
            obj.insert("content".to_string(), json!(m.content));
            if !m.tool_calls.is_empty() {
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
                obj.insert("tool_calls".to_string(), Value::Array(calls));
            }
            if let Some(id) = &m.tool_call_id {
                obj.insert("tool_call_id".to_string(), json!(id));
            }
            if let Some(name) = &m.name {
                obj.insert("name".to_string(), json!(name));
            }
            Value::Object(obj)
        })
        .collect()
}

/// Parse OpenAI-style `tool_calls` from a response message object.
/// `arguments` arrives as a JSON string; malformed JSON falls back to `{}`.
fn parse_openai_tool_calls(message: &serde_json::Map<String, Value>) -> Vec<ToolCall> {
    message
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|tc| {
                    let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let function = tc.get("function")?;
                    let name = function.get("name").and_then(|v| v.as_str())?.to_string();
                    let raw_args = function
                        .get("arguments")
                        .and_then(|a| a.as_str())
                        .unwrap_or("{}");
                    let arguments = serde_json::from_str(raw_args)
                        .unwrap_or_else(|_| Value::Object(serde_json::Map::new()));
                    Some(ToolCall { id, name, arguments })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Parse Ollama-style `tool_calls`, where `arguments` is already a JSON object
/// and no call id is issued (one is synthesized from the index).
fn parse_ollama_tool_calls(message: &serde_json::Map<String, Value>) -> Vec<ToolCall> {
    message
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter_map(|(i, tc)| {
                    let function = tc.get("function")?;
                    let name = function.get("name").and_then(|v| v.as_str())?.to_string();
                    let arguments = function
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                    Some(ToolCall {
                        id: format!("call_{}", i),
                        name,
                        arguments,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Trait for LLM providers
#[async_trait]
pub trait LLMProvider: Send + Sync {
    /// Send a request to the LLM and get a response
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse>;

    /// Get the provider name
    #[allow(dead_code)]
    fn name(&self) -> &str;

    /// Check if the provider is available
    #[allow(dead_code)]
    async fn is_available(&self) -> bool;
}

/// Mistral AI provider
#[derive(Debug, Clone)]
pub struct MistralProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for MistralProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        // Convert messages to Mistral format (OpenAI-compatible)
        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
            payload["tool_choice"] = json!("auto");
        }

        debug!("Sending request to Mistral API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to Mistral API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from Mistral API")?;

        if !status.is_success() {
            error!("Mistral API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse Mistral API response")?;

        parse_mistral_response(&json, &request)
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

        // Convert messages to OpenAI format
        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
            payload["tool_choice"] = json!("auto");
        }

        debug!("Sending request to OpenAI API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to OpenAI API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from OpenAI API")?;

        if !status.is_success() {
            error!("OpenAI API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse OpenAI API response")?;

        parse_openai_response(&json, &request)
    }

    fn name(&self) -> &str {
        "openai"
    }

    async fn is_available(&self) -> bool {
        self.config.api_key.is_some()
    }
}

/// Anthropic provider
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for AnthropicProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        // Anthropic uses a different message format
        // Convert messages: system message goes to system field, others to messages array
        let mut system_content = String::new();
        let mut messages: Vec<Value> = Vec::new();

        for msg in &request.messages {
            match msg.role.as_str() {
                "system" => {
                    system_content = msg.content.clone();
                }
                _ => {
                    messages.push(json!({
                        "role": msg.role,
                        "content": msg.content
                    }));
                }
            }
        }

        let payload = json!({
            "model": request.model,
            "system": system_content,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });

        debug!("Sending request to Anthropic API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to Anthropic API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from Anthropic API")?;

        if !status.is_success() {
            error!("Anthropic API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse Anthropic API response")?;

        parse_anthropic_response(&json, &request)
    }

    fn name(&self) -> &str {
        "anthropic"
    }

    async fn is_available(&self) -> bool {
        self.config.api_key.is_some()
    }
}

/// Qwen provider
#[derive(Debug, Clone)]
pub struct QwenProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for QwenProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        // Qwen uses OpenAI-compatible format
        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
            payload["tool_choice"] = json!("auto");
        }

        debug!("Sending request to Qwen API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to Qwen API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from Qwen API")?;

        if !status.is_success() {
            error!("Qwen API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse Qwen API response")?;

        parse_qwen_response(&json, &request)
    }

    fn name(&self) -> &str {
        "qwen"
    }

    async fn is_available(&self) -> bool {
        self.config.api_key.is_some()
    }
}

/// Codestral provider
#[derive(Debug, Clone)]
pub struct CodestralProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for CodestralProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        // Codestral uses OpenAI-compatible format
        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
            payload["tool_choice"] = json!("auto");
        }

        debug!("Sending request to Codestral API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to Codestral API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from Codestral API")?;

        if !status.is_success() {
            error!("Codestral API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse Codestral API response")?;

        parse_codestral_response(&json, &request)
    }

    fn name(&self) -> &str {
        "codestral"
    }

    async fn is_available(&self) -> bool {
        self.config.api_key.is_some()
    }
}

/// OpenRouter provider (multi-model gateway, OpenAI-compatible)
#[derive(Debug, Clone)]
pub struct OpenRouterProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for OpenRouterProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();

        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream
        });
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
            payload["tool_choice"] = json!("auto");
        }

        debug!("Sending request to OpenRouter API: {}", url);

        let mut req_builder = self.client.post(&url);
        for (key, value) in self.config.get_headers() {
            req_builder = req_builder.header(key, value);
        }

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout))
            .send()
            .await
            .context("Failed to send request to OpenRouter API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from OpenRouter API")?;

        if !status.is_success() {
            error!("OpenRouter API error: {} - {}", status, body);
            return Err(anyhow::anyhow!("API error: {} - {}", status, truncate_string(&body, 200)));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse OpenRouter API response")?;

        parse_openai_response(&json, &request)
    }

    fn name(&self) -> &str {
        "openrouter"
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

        // Ollama format is similar to OpenAI
        let messages = openai_messages(&request.messages);

        let mut payload = json!({
            "model": request.model,
            "messages": messages,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            },
            "stream": request.stream
        });
        // Best-effort: tool-capable local models accept a top-level `tools` array.
        if !request.tools.is_empty() {
            payload["tools"] = json!(request.tools);
        }

        debug!("Sending request to Ollama API: {}", url);

        let mut req_builder = self.client.post(&url);
        // Ollama doesn't typically need auth
        req_builder = req_builder.header("Content-Type", "application/json");

        let response = req_builder
            .json(&payload)
            .timeout(Duration::from_secs(self.config.timeout * 2)) // Ollama can be slower
            .send()
            .await
            .context("Failed to send request to Ollama API")?;

        let status = response.status();
        let body = response
            .text()
            .await
            .context("Failed to read response from Ollama API")?;

        if !status.is_success() {
            error!("Ollama API error: {} - {}", status, body);
            return Err(anyhow::anyhow!(
                "API error: {} - {}",
                status,
                truncate_string(&body, 200)
            ));
        }

        let json: Value = serde_json::from_str(&body)
            .context("Failed to parse Ollama API response")?;

        parse_ollama_response(&json, &request)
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
    let client = Client::builder()
        .timeout(Duration::from_secs(config.timeout))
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
        Provider::Anthropic => {
            let p = AnthropicProvider {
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
        Provider::Qwen => {
            let p = QwenProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
        Provider::Codestral => {
            let p = CodestralProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
        Provider::Openrouter => {
            let p = OpenRouterProvider {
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

    let usage = json.get("usage").and_then(|u| {
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens")?.as_u64()? as usize,
            completion_tokens: u.get("completion_tokens")?.as_u64()? as usize,
            total_tokens: u.get("total_tokens")?.as_u64()? as usize,
        })
    });

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let tool_calls = parse_openai_tool_calls(message);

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

    let usage = json.get("usage").and_then(|u| {
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens")?.as_u64()? as usize,
            completion_tokens: u.get("completion_tokens")?.as_u64()? as usize,
            total_tokens: u.get("total_tokens")?.as_u64()? as usize,
        })
    });

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let tool_calls = parse_openai_tool_calls(message);

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse Anthropic API response
fn parse_anthropic_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    // Anthropic returns content directly or in a message
    let content = if let Some(content) = json.get("content").and_then(|v| v.as_array()) {
        content
            .iter()
            .filter_map(|v| {
                if v.get("type").and_then(|t| t.as_str()) == Some("text") {
                    v.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("")
    } else if let Some(content) = json.get("content").and_then(|v| v.as_str()) {
        content.to_string()
    } else {
        // Try to get from first message
        if let Some(messages) = json.get("messages").and_then(|m| m.as_array()) {
            if let Some(last_msg) = messages.last() {
                if let Some(content_val) = last_msg.get("content") {
                    if let Some(content_str) = content_val.as_str() {
                        content_str.to_string()
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        }
    };

    let finish_reason = json
        .get("stop_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // Anthropic doesn't return usage in the same format
    let usage = None;

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    // Anthropic tool calling uses a different content-block format and is not
    // wired up yet; this provider returns text only. See follow-up task.
    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls: Vec::new(),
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

    // Ollama doesn't always return usage info
    let usage = None;

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let tool_calls = parse_ollama_tool_calls(message);

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse Qwen API response (OpenAI-compatible format)
fn parse_qwen_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    let choices = json
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid Qwen response: missing choices"))?;

    let first_choice = choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("Invalid Qwen response: no choices"))?;

    let message = first_choice
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid Qwen response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let finish_reason = first_choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let usage = json.get("usage").and_then(|u| {
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens")?.as_u64()? as usize,
            completion_tokens: u.get("completion_tokens")?.as_u64()? as usize,
            total_tokens: u.get("total_tokens")?.as_u64()? as usize,
        })
    });

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let tool_calls = parse_openai_tool_calls(message);

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse Codestral API response (OpenAI-compatible format)
fn parse_codestral_response(json: &Value, _request: &LLMRequest) -> Result<LLMResponse> {
    let choices = json
        .get("choices")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("Invalid Codestral response: missing choices"))?;

    let first_choice = choices
        .first()
        .ok_or_else(|| anyhow::anyhow!("Invalid Codestral response: no choices"))?;

    let message = first_choice
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid Codestral response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let finish_reason = first_choice
        .get("finish_reason")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let usage = json.get("usage").and_then(|u| {
        Some(Usage {
            prompt_tokens: u.get("prompt_tokens")?.as_u64()? as usize,
            completion_tokens: u.get("completion_tokens")?.as_u64()? as usize,
            total_tokens: u.get("total_tokens")?.as_u64()? as usize,
        })
    });

    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let tool_calls = parse_openai_tool_calls(message);

    Ok(LLMResponse {
        content,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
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
