use anyhow::{Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use log::{debug, error, warn};
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::sleep;

use crate::config::{redact_url_for_debug, Config};
use crate::security::redact;
use crate::Provider;
use crate::obs;

use super::{
    cancelled_error, CancelToken, LLMRequest, LLMResponse, Message, TokenSink, ToolCall,
    ToolChoice, ToolSpec, Usage,
};

/// Default context window sent to local Ollama instances (`options.num_ctx`)
/// and recommended in `llama-server` launch diagnostics when unspecified.
pub const DEFAULT_OLLAMA_NUM_CTX: usize = 16_384;

/// Detect whether a `llama-server` HTTP error response indicates that the
/// server was launched without `--jinja` (required for native tool calling).
pub(crate) fn is_missing_jinja_error(status: reqwest::StatusCode, body: &str) -> bool {
    if !(status == reqwest::StatusCode::BAD_REQUEST
        || status == reqwest::StatusCode::INTERNAL_SERVER_ERROR
        || status == reqwest::StatusCode::NOT_IMPLEMENTED)
    {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("--jinja")
        || (lower.contains("jinja")
            && (lower.contains("tool")
                || lower.contains("require")
                || lower.contains("enable")
                || lower.contains("flag")
                || lower.contains("template")
                || lower.contains("not supported")
                || lower.contains("unsupported")))
}

/// Format an actionable diagnostic with the recommended `llama-server` launch
/// command when `--jinja` is missing.
pub(crate) fn format_missing_jinja_diagnostic(
    model: &str,
    n_ctx: Option<usize>,
    status: Option<reqwest::StatusCode>,
    detail: Option<&str>,
) -> String {
    let ctx = n_ctx.filter(|&n| n > 0).unwrap_or(DEFAULT_OLLAMA_NUM_CTX);
    let model_trimmed = model.trim();
    let model_arg = if model_trimmed.to_ascii_lowercase().ends_with(".gguf") {
        model_trimmed
    } else {
        "<model.gguf>"
    };
    let mut msg = match (status, detail.map(str::trim).filter(|s| !s.is_empty())) {
        (Some(st), Some(d)) => format!(
            "llama-server requires the --jinja flag for tool calling (HTTP {st}: {}).",
            truncate_string(d, 200)
        ),
        (Some(st), None) => format!(
            "llama-server requires the --jinja flag for tool calling (HTTP {st})."
        ),
        (None, Some(d)) => format!(
            "llama-server does not appear to have --jinja tool calling enabled ({}).",
            truncate_string(d, 200)
        ),
        (None, None) => {
            "llama-server does not appear to have --jinja tool calling enabled.".to_string()
        }
    };
    msg.push_str(&format!(
        "\nRestart llama-server with:\n  llama-server --jinja --ctx-size {ctx} -m {model_arg}"
    ));
    msg
}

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
    #[allow(dead_code)]
    fn name(&self) -> &str;

    /// Check if the provider is available
    #[allow(dead_code)]
    async fn is_available(&self) -> bool;
}

/// Mistral AI provider

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS
        || status == reqwest::StatusCode::REQUEST_TIMEOUT
        || status.as_u16() == 529
        || status.is_server_error()
}

const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);

/// llama-server and other local servers close a connection after 5 idle
/// seconds. A request sent just as that happens is lost, so stop using the
/// connection first; opening a new one costs next to nothing.
const IDLE_CONNECTION_LIMIT: Duration = Duration::from_secs(3);

/// Diagnostics are sanitized before construction; raw reqwest errors are not
/// retained as sources because their URL may contain credentials.
#[derive(Debug, thiserror::Error)]
enum ProviderFailure {
    #[error("API error: {status} - {message}")]
    Http {
        status: reqwest::StatusCode,
        retry_after: Option<String>,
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

async fn non_streaming_body_with_context(
    response: reqwest::Response,
    endpoint: &str,
    config: &Config,
    provider: &str,
    model: &str,
) -> Result<String> {
    let explicit_key = config.api_key.as_deref();
    let status = response.status();
    let retry_header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(|value| redact(value, explicit_key))
    };
    let retry_after = retry_header("retry-after");
    let retry_after_ms = retry_header("retry-after-ms");
    let body = match response.text().await {
        Ok(body) => body,
        Err(error) => {
            let error = safe_transport_error(
                error,
                endpoint,
                explicit_key,
                &format!("Failed to read response from {} API", provider),
            );
            if status.is_success() {
                return Err(error);
            }
            // A failed error-body read must not turn a permanent HTTP status
            // into a retryable transport failure.
            error.to_string()
        }
    };
    if !status.is_success() {
        let safe_body = redact(&body, explicit_key);
        error!("{} API error: {} - {}", provider, status, safe_body);
        if config.provider == Provider::Llamacpp && is_missing_jinja_error(status, &safe_body) {
            return Err(anyhow::anyhow!(format_missing_jinja_diagnostic(
                model,
                config.num_ctx,
                Some(status),
                Some(&safe_body),
            )));
        }
        return Err(ProviderFailure::Http {
            status,
            retry_after,
            retry_after_ms,
            message: truncate_string(&safe_body, 200),
        }
        .into());
    }
    Ok(body)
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

fn parse_non_negative_duration(raw: &str, scale_ms: bool) -> Option<Duration> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let val: f64 = s.parse().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let secs = if scale_ms { val / 1000.0 } else { val };
    if secs >= MAX_RETRY_DELAY.as_secs_f64() {
        return Some(MAX_RETRY_DELAY);
    }
    Some(Duration::from_secs_f64(secs))
}

fn parse_fixed_digits(raw: &str, len: usize) -> Option<u32> {
    if raw.len() != len || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-from-date conversion: days since 1970-01-01.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse an RFC 7231 IMF-fixdate (`"Day, DD Mon YYYY HH:MM:SS GMT"`).
fn parse_http_date(raw: &str) -> Option<SystemTime> {
    let (day_name, rest) = raw.trim().split_once(", ")?;
    if !matches!(day_name, "Mon" | "Tue" | "Wed" | "Thu" | "Fri" | "Sat" | "Sun") {
        return None;
    }
    let mut parts = rest.split_ascii_whitespace();
    let day_str = parts.next()?;
    let mon_str = parts.next()?;
    let year_str = parts.next()?;
    let time_str = parts.next()?;
    let tz = parts.next()?;
    if parts.next().is_some() || tz != "GMT" {
        return None;
    }

    let day = parse_fixed_digits(day_str, 2)?;
    let month = match mon_str {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year = i64::from(parse_fixed_digits(year_str, 4)?);
    if day == 0 || day > days_in_month(year, month) {
        return None;
    }

    let mut time_parts = time_str.split(':');
    let hour = parse_fixed_digits(time_parts.next()?, 2)?;
    let minute = parse_fixed_digits(time_parts.next()?, 2)?;
    let second = parse_fixed_digits(time_parts.next()?, 2)?;
    if time_parts.next().is_some() || hour >= 24 || minute >= 60 || second >= 60 {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let secs = i128::from(days) * 86_400
        + i128::from(hour) * 3_600
        + i128::from(minute) * 60
        + i128::from(second);
    if secs <= 0 {
        return Some(UNIX_EPOCH);
    }
    let secs = u64::try_from(secs).ok()?;
    UNIX_EPOCH.checked_add(Duration::from_secs(secs))
}

fn parse_retry_after_delay(
    retry_after_ms: Option<&str>,
    retry_after: Option<&str>,
    now: SystemTime,
) -> Option<Duration> {
    if let Some(ms) = retry_after_ms.and_then(|v| parse_non_negative_duration(v, true)) {
        return Some(ms);
    }
    let raw = retry_after?;
    if let Some(secs) = parse_non_negative_duration(raw, false) {
        return Some(secs);
    }
    let target = parse_http_date(raw)?;
    Some(
        target
            .duration_since(now)
            .unwrap_or(Duration::ZERO)
            .min(MAX_RETRY_DELAY),
    )
}

fn jitter_unit() -> f64 {
    let mut bytes = [0u8; 8];
    if getrandom::getrandom(&mut bytes).is_ok() {
        let n = u64::from_le_bytes(bytes) >> 11;
        (n as f64) / ((1u64 << 53) as f64)
    } else {
        0.5
    }
}

fn compute_retry_delay(
    attempt: usize,
    err: &anyhow::Error,
    jitter_unit: f64,
    remaining: Duration,
    now: SystemTime,
) -> Option<Duration> {
    let u = if jitter_unit.is_finite() {
        jitter_unit.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let shift = attempt.saturating_sub(1).min(10) as u32;
    let base_ms = 250u64.saturating_mul(1u64 << shift);
    let base = Duration::from_millis(base_ms).min(MAX_RETRY_DELAY);
    let factor = 0.75 + 0.5 * u;
    let backoff =
        Duration::from_secs_f64((base.as_secs_f64() * factor).min(MAX_RETRY_DELAY.as_secs_f64()));

    let delay = if let Some(ProviderFailure::Http {
        retry_after,
        retry_after_ms,
        ..
    }) = err.downcast_ref::<ProviderFailure>()
    {
        if let Some(server_delay) =
            parse_retry_after_delay(retry_after_ms.as_deref(), retry_after.as_deref(), now)
        {
            let extra_jitter = Duration::from_secs_f64(0.1 * u);
            let server_with_jitter = server_delay.saturating_add(extra_jitter).min(MAX_RETRY_DELAY);
            backoff.max(server_with_jitter)
        } else {
            backoff
        }
    } else {
        backoff
    };

    if delay > remaining {
        None
    } else {
        Some(delay)
    }
}

/// How long to wait for a reply that arrives all at once: the configured
/// timeout, plus the time a slow model needs to write `max_tokens`.
fn reply_timeout(timeout_secs: u64, max_tokens: usize) -> Duration {
    const SLOW_TOKENS_PER_SEC: u64 = 50;
    Duration::from_secs(timeout_secs + max_tokens as u64 / SLOW_TOKENS_PER_SEC)
}

fn retry_deadline(timeout_secs: u64) -> Duration {
    Duration::from_secs(timeout_secs.saturating_mul(2).clamp(10, 300))
}

struct RetryMeta<'a> {
    provider: &'a str,
    model: &'a str,
    api_key: Option<&'a str>,
}

async fn with_retry<F, Fut, T>(
    mut f: F,
    max_attempts: usize,
    deadline: Duration,
    cancel: Option<&CancelToken>,
    retry_meta: Option<RetryMeta<'_>>,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    let started = tokio::time::Instant::now();
    let mut attempts = 0;
    loop {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(cancelled_error());
        }
        attempts += 1;
        let res = match cancel {
            Some(token) => tokio::select! {
                biased;
                _ = token.cancelled() => return Err(cancelled_error()),
                res = f() => res,
            },
            None => f().await,
        };
        match res {
            Ok(v) => return Ok(v),
            Err(e) => {
                if cancel.is_some_and(CancelToken::is_cancelled) {
                    return Err(cancelled_error());
                }
                let remaining = deadline.saturating_sub(started.elapsed());
                if attempts >= max_attempts || !is_retryable_error(&e) {
                    return Err(e);
                }
                let Some(delay) = compute_retry_delay(
                    attempts,
                    &e,
                    jitter_unit(),
                    remaining,
                    SystemTime::now(),
                ) else {
                    warn!(
                        "Retryable error (attempt {}/{}): {}. Retry delay exceeds remaining deadline {:?}; stopping retries",
                        attempts, max_attempts, e, remaining
                    );
                    return Err(e);
                };
                warn!(
                    "Retryable error (attempt {}/{}): {}. Retrying in {:?}",
                    attempts, max_attempts, e, delay
                );
                if let Some(meta) = &retry_meta {
                    let reason = redact(&e.to_string(), meta.api_key);
                    obs::log_retry(
                        meta.provider,
                        meta.model,
                        attempts,
                        max_attempts,
                        delay.as_millis() as u64,
                        &reason,
                    );
                }
                match cancel {
                    Some(token) => tokio::select! {
                        biased;
                        _ = token.cancelled() => return Err(cancelled_error()),
                        _ = sleep(delay) => {}
                    },
                    None => sleep(delay).await,
                }
            }
        }
    }
}

fn optional_nonzero(n: usize) -> Option<usize> {
    if n > 0 { Some(n) } else { None }
}

fn log_model_result(model_name: &str, timer: &obs::Timer, res: &Result<LLMResponse>) {
    match res {
        Ok(r) => {
            if let Some(u) = &r.usage {
                let cached = optional_nonzero(u.cached_tokens);
                let reasoning = optional_nonzero(u.reasoning_tokens);
                obs::log_model_call(
                    model_name,
                    Some(u.prompt_tokens),
                    Some(u.completion_tokens),
                    Some(u.total_tokens),
                    cached,
                    reasoning,
                    timer.elapsed_ms(),
                    true,
                );
                obs::log_tokens(
                    u.prompt_tokens,
                    u.completion_tokens,
                    u.total_tokens,
                    cached,
                    reasoning,
                );
            } else {
                obs::log_model_call(
                    model_name,
                    None,
                    None,
                    None,
                    None,
                    None,
                    timer.elapsed_ms(),
                    true,
                );
            }
        }
        Err(_) => {
            obs::log_model_call(
                model_name,
                None,
                None,
                None,
                None,
                None,
                timer.elapsed_ms(),
                false,
            );
        }
    }
}

/// Send a streaming HTTP request with pre-stream retries on transient transport
/// failures and HTTP statuses (408/429/5xx/529). Never retries once a 2xx
/// response has been returned to begin consuming the byte stream.
async fn send_stream_response(
    client: &Client,
    config: &Config,
    url: &str,
    payload: &Value,
    provider: &str,
    model: &str,
    timeout: Duration,
) -> Result<reqwest::Response> {
    let client = client.clone();
    let config_clone = config.clone();
    let url = url.to_string();
    let payload = payload.clone();
    let provider_owned = provider.to_string();
    let model_owned = model.to_string();

    let deadline = retry_deadline(config.timeout);

    with_retry(
        move || {
            let client = client.clone();
            let config = config_clone.clone();
            let url = url.clone();
            let payload = payload.clone();
            let provider = provider_owned.clone();
            let model_name = model_owned.clone();
            async move {
                let mut req_builder = client.post(&url);
                for (key, value) in config.get_headers() {
                    req_builder = req_builder.header(key, value);
                }
                let response = req_builder
                    .json(&payload)
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(|error| {
                        safe_transport_error(
                            error,
                            &url,
                            config.api_key.as_deref(),
                            &format!("Failed to send request to {} API", provider),
                        )
                    })?;

                if !response.status().is_success() {
                    let _ = non_streaming_body_with_context(
                        response,
                        &url,
                        &config,
                        &provider,
                        &model_name,
                    )
                    .await?;
                    unreachable!("non_streaming_body_with_context always returns Err for non-success status");
                }
                Ok(response)
            }
        },
        3,
        deadline,
        None,
        Some(RetryMeta {
            provider,
            model,
            api_key: config.api_key.as_deref(),
        }),
    )
    .await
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
        let payload = build_mistral_payload(&request, false);

        debug!("Sending request to Mistral API: {}", redact_url_for_debug(&url));

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();

        let deadline = retry_deadline(self.config.timeout);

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
                        .timeout(reply_timeout(config.timeout, req.max_tokens))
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
            deadline,
            None,
            Some(RetryMeta {
                provider: "Mistral",
                model: &model_name,
                api_key: self.config.api_key.as_deref(),
            }),
        )
        .await;

        log_model_result(&model_name, &timer, &res);
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_mistral_payload(&request, true);
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();
        let res = stream_openai_compatible(
            &self.client,
            &self.config,
            &url,
            &payload,
            Duration::from_secs(self.config.timeout.saturating_mul(20)),
            sink,
            "Mistral",
            &model_name,
            TextFallbackConfig::from_request(&request),
        )
        .await;
        log_model_result(&model_name, &timer, &res);
        res
    }

    fn name(&self) -> &str {
        "mistral"
    }

    async fn is_available(&self) -> bool {
        // Check if we have API key and can reach the endpoint
        if self.config.api_key.is_none()
            && !matches!(self.config.provider, Provider::Ollama | Provider::Llamacpp)
        {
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
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();

        let deadline = retry_deadline(self.config.timeout);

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
                        .timeout(reply_timeout(config.timeout, req.max_tokens))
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
            deadline,
            None,
            Some(RetryMeta {
                provider: "OpenAI",
                model: &model_name,
                api_key: self.config.api_key.as_deref(),
            }),
        )
        .await;

        log_model_result(&model_name, &timer, &res);
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_openai_payload(&request, true, "required");
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();
        let res = stream_openai_compatible(
            &self.client,
            &self.config,
            &url,
            &payload,
            Duration::from_secs(self.config.timeout.saturating_mul(20)),
            sink,
            "OpenAI",
            &model_name,
            TextFallbackConfig::from_request(&request),
        )
        .await;
        log_model_result(&model_name, &timer, &res);
        res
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
        let payload = build_ollama_payload(&request, &self.config, false);

        debug!("Sending request to Ollama API: {}", redact_url_for_debug(&url));

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();

        let deadline = retry_deadline(self.config.timeout);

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
                        .timeout(reply_timeout(config.timeout * 2, req.max_tokens)) // Ollama can be slower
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
            deadline,
            None,
            Some(RetryMeta {
                provider: "Ollama",
                model: &model_name,
                api_key: self.config.api_key.as_deref(),
            }),
        )
        .await;

        log_model_result(&model_name, &timer, &res);
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_ollama_payload(&request, &self.config, true);

        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();
        let res = stream_ollama(
            &self.client,
            &self.config,
            &url,
            &payload,
            Duration::from_secs(self.config.timeout.saturating_mul(40)),
            sink,
            &model_name,
            TextFallbackConfig::from_request(&request),
        )
        .await;
        log_model_result(&model_name, &timer, &res);
        res
    }

    fn name(&self) -> &str {
        "ollama"
    }

    async fn is_available(&self) -> bool {
        // Ollama typically runs locally without API key
        true
    }
}

/// Local `llama.cpp` (`llama-server`) provider using OpenAI-compatible
/// `/v1/chat/completions` with `"cache_prompt": true` for local LCP KV-cache
/// reuse and missing `--jinja` diagnostics.
#[derive(Debug, Clone)]
pub struct LlamacppProvider {
    client: Client,
    config: Config,
}

#[async_trait]
impl LLMProvider for LlamacppProvider {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_llamacpp_payload(&request, false);

        debug!(
            "Sending request to llama.cpp API: {}",
            redact_url_for_debug(&url)
        );

        let client = self.client.clone();
        let config = self.config.clone();
        let url_clone = url.clone();
        let payload_clone = payload.clone();
        let req = request.clone();
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();

        let deadline = retry_deadline(self.config.timeout);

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
                        .timeout(reply_timeout(config.timeout * 2, req.max_tokens))
                        .send()
                        .await
                        .map_err(|error| {
                            safe_transport_error(
                                error,
                                &url,
                                config.api_key.as_deref(),
                                "Failed to send request to llama.cpp API",
                            )
                        })?;

                    let body = non_streaming_body_with_context(
                        response,
                        &url,
                        &config,
                        "llama.cpp",
                        &req.model,
                    )
                    .await?;

                    let json: Value = serde_json::from_str(&body)
                        .context("Failed to parse llama.cpp API response")?;

                    parse_openai_response(&json, &req)
                }
            },
            3,
            deadline,
            None,
            Some(RetryMeta {
                provider: "llama.cpp",
                model: &model_name,
                api_key: self.config.api_key.as_deref(),
            }),
        )
        .await;

        log_model_result(&model_name, &timer, &res);
        res
    }

    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let url = self.config.get_api_url();
        let payload = build_llamacpp_payload(&request, true);
        let model_name = request.model.clone();
        let _request_guard = obs::RequestSpanGuard::start();
        let timer = obs::Timer::start();
        let res = stream_openai_compatible(
            &self.client,
            &self.config,
            &url,
            &payload,
            Duration::from_secs(self.config.timeout.saturating_mul(40)),
            sink,
            "llama.cpp",
            &model_name,
            TextFallbackConfig::from_request(&request),
        )
        .await;
        log_model_result(&model_name, &timer, &res);
        res
    }

    fn name(&self) -> &str {
        "llamacpp"
    }

    async fn is_available(&self) -> bool {
        // llama-server runs locally without requiring an API key
        true
    }
}

/// Leaves the temperature out of requests to models that refuse to have it set.
/// Hosted reasoning models often fix it and answer HTTP 400 to anything else, so
/// such a refusal is retried without one and remembered for that model.
struct OptionalTemperature<P> {
    inner: P,
    refused_by: Mutex<HashSet<String>>,
}

impl<P: LLMProvider> OptionalTemperature<P> {
    fn new(inner: P) -> Self {
        Self { inner, refused_by: Mutex::new(HashSet::new()) }
    }

    fn prepare(&self, mut request: LLMRequest) -> LLMRequest {
        if crate::catalog::has_fixed_temperature(&request.model)
            || self.refused_by.lock().unwrap().contains(&request.model)
        {
            request.temperature = None;
        }
        request
    }

    /// The request to send instead, if `error` is a refusal of its temperature.
    fn without_temperature(&self, mut request: LLMRequest, error: &anyhow::Error) -> Option<LLMRequest> {
        let refused = matches!(
            error.downcast_ref::<ProviderFailure>(),
            Some(ProviderFailure::Http { status, message, .. })
                if matches!(status.as_u16(), 400 | 422) && message.to_ascii_lowercase().contains("temperature")
        );
        let temperature = request.temperature.take()?;
        refused.then(|| {
            warn!("{} refused temperature {}; trying again without one", request.model, temperature);
            request
        })
    }

    /// Only a retry that worked shows that the temperature was the problem.
    fn remember_if_ok(&self, model: String, result: Result<LLMResponse>) -> Result<LLMResponse> {
        if result.is_ok() {
            self.refused_by.lock().unwrap().insert(model);
        }
        result
    }
}

#[async_trait]
impl<P: LLMProvider> LLMProvider for OptionalTemperature<P> {
    async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
        let request = self.prepare(request);
        let error = match self.inner.chat(request.clone()).await {
            Ok(response) => return Ok(response),
            Err(error) => error,
        };
        let Some(retry) = self.without_temperature(request, &error) else { return Err(error) };
        let model = retry.model.clone();
        self.remember_if_ok(model, self.inner.chat(retry).await)
    }

    /// A refusal comes before the stream starts, so nothing has reached `sink`.
    async fn chat_stream(
        &self,
        request: LLMRequest,
        sink: &mut (dyn TokenSink + Send),
    ) -> Result<LLMResponse> {
        let request = self.prepare(request);
        let error = match self.inner.chat_stream(request.clone(), &mut *sink).await {
            Ok(response) => return Ok(response),
            Err(error) => error,
        };
        let Some(retry) = self.without_temperature(request, &error) else { return Err(error) };
        let model = retry.model.clone();
        self.remember_if_ok(model, self.inner.chat_stream(retry, sink).await)
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    async fn is_available(&self) -> bool {
        self.inner.is_available().await
    }
}

/// Create a provider based on configuration
pub async fn create_provider(config: &Config) -> Result<Arc<dyn LLMProvider>> {
    // Bound only connection setup globally; per-request timeouts cap the
    // non-streaming calls, while streaming responses need to stay open.
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(config.timeout))
        .pool_idle_timeout(IDLE_CONNECTION_LIMIT)
        .build()
        .context("Failed to create HTTP client")?;

    let provider = match config.provider {
        Provider::Mistral => {
            let p = MistralProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(OptionalTemperature::new(p)) as Arc<dyn LLMProvider>
        }
        Provider::Openai => {
            let p = OpenAIProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(OptionalTemperature::new(p)) as Arc<dyn LLMProvider>
        }
        Provider::Ollama => {
            let p = OllamaProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
        Provider::Llamacpp => {
            let p = LlamacppProvider {
                client: client.clone(),
                config: config.clone(),
            };
            Arc::new(p) as Arc<dyn LLMProvider>
        }
    };

    Ok(provider)
}

fn extract_reasoning_field<'a>(
    obj: &'a serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| obj.get(*key).and_then(|v| v.as_str()).filter(|s| !s.is_empty()))
}

fn non_empty_string(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

/// Parse Mistral API response
/// The text and the thinking in a message's `content`. Usually it is a plain
/// string; Mistral's reasoning models send a list of `text` and `thinking`
/// parts, where a thinking part holds a list of its own.
fn split_content(content: Option<&Value>) -> (String, String) {
    let (mut text, mut thinking) = (String::new(), String::new());
    match content {
        Some(Value::String(plain)) => text.push_str(plain),
        Some(Value::Array(parts)) => {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => text.push_str(part.get("text").and_then(Value::as_str).unwrap_or_default()),
                    Some("thinking") => thinking.push_str(&split_content(part.get("thinking")).0),
                    _ => {}
                }
            }
        }
        _ => {}
    }
    (text, thinking)
}

fn parse_mistral_response(json: &Value, request: &LLMRequest) -> Result<LLMResponse> {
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

    let (content, thinking) = split_content(message.get("content"));
    let reasoning = extract_reasoning_field(message, &["reasoning_content", "reasoning"])
        .map(str::to_string)
        .or_else(|| non_empty_string(thinking));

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
        tool_calls = TextFallbackConfig::from_request(request).extract(&content);
    }

    Ok(LLMResponse {
        content,
        reasoning,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse OpenAI API response
fn parse_openai_response(json: &Value, request: &LLMRequest) -> Result<LLMResponse> {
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

    let (content, thinking) = split_content(message.get("content"));
    let reasoning = extract_reasoning_field(message, &["reasoning_content", "reasoning"])
        .map(str::to_string)
        .or_else(|| non_empty_string(thinking));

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
        tool_calls = TextFallbackConfig::from_request(request).extract(&content);
    }

    Ok(LLMResponse {
        content,
        reasoning,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Parse Ollama API response
/// Why the reply ended, or `None` while it is still going.
fn ollama_finish_reason(json: &Value) -> Option<String> {
    let done = json.get("done").and_then(Value::as_bool).unwrap_or(false);
    done.then(|| json.get("done_reason").and_then(Value::as_str).unwrap_or("stop").to_string())
}

fn parse_ollama_response(json: &Value, request: &LLMRequest) -> Result<LLMResponse> {
    let message = json
        .get("message")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow::anyhow!("Invalid Ollama response: missing message"))?;

    let content = message
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let reasoning =
        extract_reasoning_field(message, &["thinking", "reasoning_content", "reasoning"])
            .map(str::to_string);

    let finish_reason = ollama_finish_reason(json);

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
                    cached_tokens: 0,
                    reasoning_tokens: 0,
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
        tool_calls = TextFallbackConfig::from_request(request).extract(&content);
    }

    Ok(LLMResponse {
        content,
        reasoning,
        model,
        finish_reason,
        usage,
        tool_calls,
    })
}

/// Serialize conversation messages into the OpenAI/Mistral chat shape,
/// including assistant tool-call turns, interleaved `reasoning_content`, and
/// tool-result messages.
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
                let mut obj = json!({
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": calls,
                });
                if let Some(reasoning) = m.reasoning.as_deref().filter(|s| !s.is_empty()) {
                    obj["reasoning_content"] = json!(reasoning);
                }
                obj
            } else {
                let mut obj = json!({ "role": m.role, "content": m.content });
                if m.role == "assistant" {
                    if let Some(reasoning) = m.reasoning.as_deref().filter(|s| !s.is_empty()) {
                        obj["reasoning_content"] = json!(reasoning);
                    }
                }
                obj
            }
        })
        .collect()
}

/// Serialize conversation messages into Ollama's `/api/chat` shape, where
/// `tool_calls[].function.arguments` must be a JSON object rather than a string
/// and assistant reasoning is sent as `"thinking"`.
fn messages_to_ollama_json(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            if m.role == "tool" {
                json!({
                    "role": "tool",
                    "name": m.name.clone().unwrap_or_default(),
                    "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content,
                })
            } else if m.role == "assistant" && !m.tool_calls.is_empty() {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        let arguments = match &tc.arguments {
                            obj @ Value::Object(_) => obj.clone(),
                            Value::String(s) => serde_json::from_str::<Value>(s)
                                .ok()
                                .filter(Value::is_object)
                                .unwrap_or_else(|| json!({})),
                            _ => json!({}),
                        };
                        json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": arguments,
                            }
                        })
                    })
                    .collect();
                let mut obj = json!({
                    "role": "assistant",
                    "content": m.content,
                    "tool_calls": calls,
                });
                if let Some(reasoning) = m.reasoning.as_deref().filter(|s| !s.is_empty()) {
                    obj["thinking"] = json!(reasoning);
                }
                obj
            } else {
                let mut obj = json!({ "role": m.role, "content": m.content });
                if m.role == "assistant" {
                    if let Some(reasoning) = m.reasoning.as_deref().filter(|s| !s.is_empty()) {
                        obj["thinking"] = json!(reasoning);
                    }
                }
                obj
            }
        })
        .collect()
}

/// Returns true if a JSON Schema object node is open-ended (allows arbitrary
/// keys), such as `{"type": "object"}` without `"properties"` or an object
/// with explicit `"additionalProperties": true` or a subschema.
fn is_open_ended_object(map: &serde_json::Map<String, Value>) -> bool {
    let is_object = map.get("type").is_some_and(|t| match t {
        Value::String(s) => s == "object",
        Value::Array(arr) => arr.iter().any(|v| v.as_str() == Some("object")),
        _ => false,
    }) || map.contains_key("properties");

    if !is_object {
        return false;
    }

    match map.get("additionalProperties") {
        Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) | Some(Value::Object(_)) => true,
        _ => !map.contains_key("properties"),
    }
}

/// Returns true if `schema` contains any open-ended object node (recursively).
fn schema_has_open_ended_object(schema: &Value) -> bool {
    match schema {
        Value::Object(map) => {
            if is_open_ended_object(map) {
                return true;
            }
            if let Some(Value::Object(props)) = map.get("properties") {
                if props.values().any(schema_has_open_ended_object) {
                    return true;
                }
            }
            for key in ["items", "anyOf", "oneOf", "allOf", "additionalProperties"] {
                if let Some(sub) = map.get(key) {
                    if schema_has_open_ended_object(sub) {
                        return true;
                    }
                }
            }
            false
        }
        Value::Array(items) => items.iter().any(schema_has_open_ended_object),
        _ => false,
    }
}

/// Convert a JSON Schema to OpenAI-style strict mode recursively:
/// sets `additionalProperties: false` on closed object schemas, ensures every
/// property key appears in `required`, and wraps previously-optional
/// properties' `type` to include `"null"`. Open-ended object schemas are left
/// without `additionalProperties: false` so arbitrary keys remain valid.
fn strictify_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let is_object = map.get("type").is_some_and(|t| match t {
                Value::String(s) => s == "object",
                Value::Array(arr) => arr.iter().any(|v| v.as_str() == Some("object")),
                _ => false,
            }) || map.contains_key("properties");
            let open_ended = is_open_ended_object(map);

            let orig_required: std::collections::HashSet<&str> = map
                .get("required")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();

            let mut out = serde_json::Map::new();
            for (key, value) in map {
                let transformed = match key.as_str() {
                    "properties" => match value {
                        Value::Object(props) => {
                            let mut new_props = serde_json::Map::new();
                            for (prop_name, prop_schema) in props {
                                let mut prop_val = strictify_schema(prop_schema);
                                if !orig_required.contains(prop_name.as_str()) {
                                    make_schema_nullable(&mut prop_val);
                                }
                                new_props.insert(prop_name.clone(), prop_val);
                            }
                            Value::Object(new_props)
                        }
                        other => strictify_schema(other),
                    },
                    "items" | "anyOf" | "oneOf" | "allOf" => strictify_schema(value),
                    _ => value.clone(),
                };
                out.insert(key.clone(), transformed);
            }

            if is_object && !open_ended {
                out.insert("additionalProperties".to_string(), Value::Bool(false));
                if let Some(Value::Object(props)) = out.get("properties") {
                    let mut req: Vec<String> = props.keys().cloned().collect();
                    req.sort();
                    out.insert(
                        "required".to_string(),
                        Value::Array(req.into_iter().map(Value::String).collect()),
                    );
                }
            }

            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(strictify_schema).collect()),
        other => other.clone(),
    }
}

fn make_schema_nullable(schema: &mut Value) {
    let Some(map) = schema.as_object_mut() else {
        return;
    };
    match map.get_mut("type") {
        Some(Value::String(t)) => {
            if t != "null" {
                let orig = t.clone();
                map.insert(
                    "type".to_string(),
                    Value::Array(vec![Value::String(orig), Value::String("null".to_string())]),
                );
            }
        }
        Some(Value::Array(arr)) => {
            if !arr.iter().any(|v| v.as_str() == Some("null")) {
                arr.push(Value::String("null".to_string()));
            }
        }
        _ => {}
    }
}

/// Serialize tool specs into the OpenAI/Mistral `tools` array.
/// Tools whose schema contains an open-ended object (such as `mcp_call`'s
/// arbitrary `arguments` map) skip `"strict": true` so providers do not reject
/// the schema or forbid arbitrary keys.
fn tools_to_openai_json(tools: &[ToolSpec], strict: bool) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                let use_strict = strict && !schema_has_open_ended_object(&t.parameters);
                let mut function = json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": if use_strict {
                        strictify_schema(&t.parameters)
                    } else {
                        t.parameters.clone()
                    },
                });
                if use_strict {
                    function["strict"] = Value::Bool(true);
                }
                json!({
                    "type": "function",
                    "function": function,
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
        "stream": stream,
    });
    if let Some(temperature) = request.temperature {
        payload["temperature"] = json!(temperature);
    }
    if !request.tools.is_empty() {
        payload["tools"] = tools_to_openai_json(&request.tools, request.strict_tools);
        payload["tool_choice"] = match &request.tool_choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::Required => json!(force_token),
            ToolChoice::None => json!("none"),
            ToolChoice::Tool(name) => json!({
                "type": "function",
                "function": { "name": name }
            }),
        };
    }
    if stream {
        // Ask compatible servers to include a final usage chunk.
        payload["stream_options"] = json!({ "include_usage": true });
    }
    if let Some(key) = request.prompt_cache_key.as_deref() {
        payload["prompt_cache_key"] = json!(key);
    }
    payload
}

/// Build the Mistral chat payload. Mistral has no `reasoning_content` field and
/// rejects messages that carry one, so earlier reasoning is not sent back.
fn build_mistral_payload(request: &LLMRequest, stream: bool) -> Value {
    let mut payload = build_openai_payload(request, stream, "any");
    for message in payload["messages"].as_array_mut().into_iter().flatten() {
        if let Some(fields) = message.as_object_mut() {
            fields.remove("reasoning_content");
        }
    }
    payload
}

/// Build the `llama.cpp` (`llama-server`) chat payload: standard
/// OpenAI-compatible `/v1/chat/completions` body plus `"cache_prompt": true`
/// so local LCP KV-cache reuse stays active on both streaming and
/// non-streaming calls.
fn build_llamacpp_payload(request: &LLMRequest, stream: bool) -> Value {
    let mut payload = build_openai_payload(request, stream, "required");
    payload["cache_prompt"] = json!(true);
    payload
}

/// Build Ollama's `/api/chat` payload with explicit `options.num_ctx` (default
/// `16384`, preventing Ollama's 2k-4k default from silently truncating the
/// system prompt and pinned task) and clean `ToolChoice` handling without
/// sending unsupported OpenAI-only `tool_choice` fields.
fn build_ollama_payload(request: &LLMRequest, config: &Config, stream: bool) -> Value {
    let num_ctx = config
        .num_ctx
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_OLLAMA_NUM_CTX);

    let mut payload = json!({
        "model": request.model,
        "messages": messages_to_ollama_json(&request.messages),
        "options": {
            // A longer reply would push the conversation out of the window.
            "num_predict": request.max_tokens.min(num_ctx / 2),
            "num_ctx": num_ctx
        },
        "stream": stream
    });
    if let Some(temperature) = request.temperature {
        payload["options"]["temperature"] = json!(temperature);
    }

    if !request.tools.is_empty() {
        match &request.tool_choice {
            ToolChoice::None => {
                // Omit `tools` completely so Ollama cannot invoke any tool.
            }
            ToolChoice::Auto | ToolChoice::Required => {
                payload["tools"] = tools_to_openai_json(&request.tools, false);
            }
            ToolChoice::Tool(target_name) => {
                let matching: Vec<ToolSpec> = request
                    .tools
                    .iter()
                    .filter(|t| t.name == *target_name)
                    .cloned()
                    .collect();
                if !matching.is_empty() {
                    payload["tools"] = tools_to_openai_json(&matching, false);
                }
            }
        }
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

const MAX_TOOL_CALL_INDEX: usize = 256;

/// Merge OpenAI-style streamed `tool_calls` deltas into the accumulator,
/// indexed by the delta's `index` field when present.
fn accumulate_tool_call_deltas(deltas: &[Value], accum: &mut Vec<ToolAccum>) {
    for (delta_pos, d) in deltas.iter().enumerate() {
        let delta_id = d
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|id| !id.is_empty());
        let delta_name = d
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .filter(|n| !n.is_empty());

        let idx = match d.get("index").and_then(|v| v.as_u64()) {
            Some(raw_idx) => {
                if raw_idx >= MAX_TOOL_CALL_INDEX as u64 {
                    warn!("Ignoring tool call delta with out-of-range index {}", raw_idx);
                    continue;
                }
                let idx = raw_idx as usize;
                while accum.len() <= idx {
                    accum.push(ToolAccum::default());
                }
                idx
            }
            None => {
                let starts_new = match accum.last() {
                    None => false,
                    Some(last) => match delta_id {
                        Some(id) => match last.id.as_deref() {
                            Some(last_id) => last_id != id,
                            None => last.name.is_some() || !last.arguments.is_empty(),
                        },
                        None => match (delta_name, last.name.as_deref()) {
                            (Some(name), Some(last_name)) => {
                                let delta_has_obj_args = d
                                    .get("function")
                                    .and_then(|f| f.get("arguments"))
                                    .is_some_and(Value::is_object);
                                let last_args_complete = !last.arguments.trim().is_empty()
                                    && serde_json::from_str::<Value>(last.arguments.trim()).is_ok();
                                delta_pos > 0
                                    || name != last_name
                                    || last_args_complete
                                    || delta_has_obj_args
                            }
                            _ => false,
                        },
                    },
                };
                if starts_new {
                    if accum.len() >= MAX_TOOL_CALL_INDEX {
                        warn!(
                            "Ignoring tool call delta exceeding max tool call count {}",
                            MAX_TOOL_CALL_INDEX
                        );
                        continue;
                    }
                    accum.push(ToolAccum::default());
                } else if accum.is_empty() {
                    accum.push(ToolAccum::default());
                }
                accum.len() - 1
            }
        };

        let slot = &mut accum[idx];
        if let Some(id) = delta_id {
            slot.id = Some(id.to_string());
        }
        if let Some(f) = d.get("function") {
            if let Some(n) = delta_name {
                slot.name = Some(n.to_string());
            }
            match f.get("arguments") {
                Some(Value::String(a)) => slot.arguments.push_str(a),
                Some(other) if !other.is_null() => slot.arguments.push_str(&other.to_string()),
                _ => {}
            }
        }
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn parse_tool_arguments_str(raw: &str) -> (Value, Option<String>) {
    if raw.trim().is_empty() {
        return (json!({}), None);
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(obj @ Value::Object(_)) => (obj, None),
        Ok(other) => (
            json!({}),
            Some(format!("expected JSON object, got {}", json_type_name(&other))),
        ),
        Err(err) => (json!({}), Some(err.to_string())),
    }
}

/// Finalize accumulated tool calls into [`ToolCall`]s, parsing argument strings.
fn finalize_tool_accum(accum: Vec<ToolAccum>) -> Vec<ToolCall> {
    accum
        .into_iter()
        .enumerate()
        .filter_map(|(i, a)| {
            let name = a.name.filter(|n| !n.is_empty())?;
            let (arguments, parse_error) = parse_tool_arguments_str(&a.arguments);
            Some(ToolCall {
                id: a.id.unwrap_or_else(|| gen_call_id(i)),
                name,
                arguments,
                parse_error,
            })
        })
        .collect()
}

/// Configuration governing text-fallback tool-call extraction for a request.
#[derive(Debug, Clone)]
struct TextFallbackConfig {
    enabled: bool,
    /// When `Some`, only calls whose name appears in this list are kept.
    /// `None` keeps all extracted calls (used by default/unit decoders).
    allowed_names: Option<Vec<String>>,
}

impl Default for TextFallbackConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            allowed_names: None,
        }
    }
}

impl TextFallbackConfig {
    fn from_request(request: &LLMRequest) -> Self {
        let allow_text_fallback =
            !request.tools.is_empty() && request.tool_choice != ToolChoice::None;
        if !allow_text_fallback {
            return Self {
                enabled: false,
                allowed_names: Some(Vec::new()),
            };
        }
        let allowed_names: Vec<String> = match &request.tool_choice {
            ToolChoice::Tool(name) => request
                .tools
                .iter()
                .filter(|t| t.name == *name)
                .map(|t| t.name.clone())
                .collect(),
            _ => request.tools.iter().map(|t| t.name.clone()).collect(),
        };
        let enabled = !allowed_names.is_empty();
        Self {
            enabled,
            allowed_names: Some(allowed_names),
        }
    }

    fn extract(&self, content: &str) -> Vec<ToolCall> {
        if !self.enabled {
            return Vec::new();
        }
        let calls = extract_tool_calls_from_text(content);
        match &self.allowed_names {
            Some(allowed) => calls
                .into_iter()
                .filter(|c| allowed.iter().any(|name| name == &c.name))
                .collect(),
            None => calls,
        }
    }
}

/// Buffers leading streamed text while it could still turn out to be a
/// text-fallback tool call (`[`, `{`, or ``` fence). Once content is clearly
/// prose, the buffer is flushed and subsequent deltas stream live.
#[derive(Default)]
struct TextStreamGate {
    passthrough: bool,
    pending: String,
}

impl TextStreamGate {
    fn passthrough() -> Self {
        Self {
            passthrough: true,
            pending: String::new(),
        }
    }

    fn push(&mut self, delta: &str, sink: &mut (dyn TokenSink + Send)) {
        if delta.is_empty() {
            return;
        }
        if self.passthrough {
            sink.on_text(delta);
            return;
        }
        self.pending.push_str(delta);
        if !is_potential_fallback_prefix(self.pending.trim_start()) {
            self.passthrough = true;
            let buf = std::mem::take(&mut self.pending);
            sink.on_text(&buf);
        }
    }

    fn flush(&mut self, sink: &mut (dyn TokenSink + Send)) {
        if !self.pending.is_empty() {
            let buf = std::mem::take(&mut self.pending);
            sink.on_text(&buf);
        }
    }
}

fn is_potential_fallback_prefix(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.starts_with('[')
        || trimmed.starts_with('{')
        || trimmed.starts_with("```")
        || trimmed == "`"
        || trimmed == "``"
}

/// Extract an in-stream JSON error payload (`{"error": ...}`), handling both
/// error objects (`{"message": ..., "code": ...}`) and string errors while
/// ignoring `"error": null`.
fn extract_stream_error(json: &Value) -> Option<String> {
    let err = json.get("error")?;
    match err {
        Value::Null => None,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Object(map) => {
            let msg = map
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let code = map.get("code").and_then(|c| match c {
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            });
            match (msg, code) {
                (Some(m), Some(c)) => Some(format!("{} (code: {})", m, c)),
                (Some(m), None) => Some(m.to_string()),
                (None, Some(c)) => Some(format!("code: {}", c)),
                (None, None) => Some(err.to_string()),
            }
        }
        other => Some(other.to_string()),
    }
}

/// Stateful line-buffered decoder for OpenAI/Mistral SSE streams.
///
/// Buffers raw bytes until `\n` (which never appears inside a multi-byte UTF-8
/// sequence) so multi-byte characters split across TCP/HTTP chunks are never
/// corrupted, and flushes any trailing unterminated line at EOF.
#[derive(Default)]
struct OpenAiSseDecoder {
    buffer: Vec<u8>,
    content: String,
    reasoning: String,
    text_gate: TextStreamGate,
    text_fallback: TextFallbackConfig,
    model: Option<String>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
    pending_timings_cache_n: Option<usize>,
    tool_accum: Vec<ToolAccum>,
}

impl OpenAiSseDecoder {
    fn new(text_fallback: TextFallbackConfig) -> Self {
        let text_gate = if text_fallback.enabled {
            TextStreamGate::default()
        } else {
            TextStreamGate::passthrough()
        };
        Self {
            text_gate,
            text_fallback,
            ..Self::default()
        }
    }

    fn push_chunk(&mut self, chunk: &[u8], sink: &mut (dyn TokenSink + Send)) -> Result<()> {
        self.buffer.extend_from_slice(chunk);
        while let Some(nl) = self.buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, sink)?;
        }
        Ok(())
    }

    fn finish(mut self, sink: &mut (dyn TokenSink + Send)) -> Result<LLMResponse> {
        if !self.buffer.is_empty() {
            let line_bytes = std::mem::take(&mut self.buffer);
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, sink)?;
        }

        let mut tool_calls = finalize_tool_accum(self.tool_accum);
        let mut used_text_fallback = false;
        if tool_calls.is_empty() {
            tool_calls = self.text_fallback.extract(&self.content);
            used_text_fallback = !tool_calls.is_empty();
        }
        if !used_text_fallback {
            self.text_gate.flush(sink);
        }

        Ok(LLMResponse {
            content: self.content,
            reasoning: non_empty_string(self.reasoning),
            model: self.model.unwrap_or_else(|| "unknown".to_string()),
            finish_reason: self.finish_reason,
            usage: self.usage,
            tool_calls,
        })
    }

    fn process_line(&mut self, raw_line: &str, sink: &mut (dyn TokenSink + Send)) -> Result<()> {
        let line = raw_line.trim();
        let data = match line.strip_prefix("data:") {
            Some(d) => d.trim(),
            None => {
                // Some proxies emit a raw JSON error object on an HTTP 200 SSE stream.
                if line.starts_with('{') {
                    if let Ok(json) = serde_json::from_str::<Value>(line) {
                        if let Some(err_msg) = extract_stream_error(&json) {
                            anyhow::bail!(
                                "Stream error: {}",
                                crate::security::redact(&err_msg, None)
                            );
                        }
                    }
                }
                return Ok(());
            }
        };
        if data == "[DONE]" {
            return Ok(());
        }
        let json: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };

        if let Some(err_msg) = extract_stream_error(&json) {
            anyhow::bail!("Stream error: {}", crate::security::redact(&err_msg, None));
        }

        if let Some(m) = json.get("model").and_then(|v| v.as_str()) {
            self.model = Some(m.to_string());
        }

        let timings_cache_n = json
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        if let Some(mut u) = parse_openai_usage(&json) {
            if u.cached_tokens == 0 {
                if let Some(cached) = self.pending_timings_cache_n.take() {
                    u.cached_tokens = cached;
                }
            } else {
                self.pending_timings_cache_n = None;
            }
            self.usage = Some(u);
        } else if let Some(cached) = timings_cache_n {
            if let Some(ref mut u) = self.usage {
                if u.cached_tokens == 0 {
                    u.cached_tokens = cached;
                }
            } else {
                self.pending_timings_cache_n = Some(cached);
            }
        }

        if let Some(choice) = json
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|c| c.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                self.finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta").and_then(|v| v.as_object()) {
                if let Some(r) = extract_reasoning_field(delta, &["reasoning_content", "reasoning"])
                {
                    self.reasoning.push_str(r);
                    sink.on_reasoning(r);
                }
                let (text, thinking) = split_content(delta.get("content"));
                if !thinking.is_empty() {
                    self.reasoning.push_str(&thinking);
                    sink.on_reasoning(&thinking);
                }
                if !text.is_empty() {
                    self.content.push_str(&text);
                    self.text_gate.push(&text, sink);
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    accumulate_tool_call_deltas(tcs, &mut self.tool_accum);
                }
            }
        }
        Ok(())
    }
}

/// Stream an OpenAI/Mistral SSE response, emitting content deltas to `sink` and
/// assembling the final response (content, tool calls, usage).
async fn stream_openai_compatible(
    client: &Client,
    config: &Config,
    url: &str,
    payload: &Value,
    timeout: Duration,
    sink: &mut (dyn TokenSink + Send),
    provider: &str,
    model: &str,
    text_fallback: TextFallbackConfig,
) -> Result<LLMResponse> {
    let response =
        send_stream_response(client, config, url, payload, provider, model, timeout).await?;

    let mut stream = response.bytes_stream();
    let mut decoder = OpenAiSseDecoder::new(text_fallback);
    let explicit_key = config.api_key.as_deref();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| {
            safe_transport_error(error, url, explicit_key, "Error reading stream chunk")
        })?;
        decoder.push_chunk(&chunk, sink).map_err(|err| {
            anyhow::anyhow!(
                "{}",
                crate::security::redact(&err.to_string(), explicit_key)
            )
        })?;
    }

    decoder.finish(sink).map_err(|err| {
        anyhow::anyhow!(
            "{}",
            crate::security::redact(&err.to_string(), explicit_key)
        )
    })
}

/// Stateful line-buffered decoder for Ollama NDJSON streams.
#[derive(Default)]
struct OllamaNdjsonDecoder {
    buffer: Vec<u8>,
    content: String,
    reasoning: String,
    text_gate: TextStreamGate,
    text_fallback: TextFallbackConfig,
    model: Option<String>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
    tool_calls: Vec<ToolCall>,
}

impl OllamaNdjsonDecoder {
    fn new(text_fallback: TextFallbackConfig) -> Self {
        let text_gate = if text_fallback.enabled {
            TextStreamGate::default()
        } else {
            TextStreamGate::passthrough()
        };
        Self {
            text_gate,
            text_fallback,
            ..Self::default()
        }
    }

    fn push_chunk(&mut self, chunk: &[u8], sink: &mut (dyn TokenSink + Send)) -> Result<()> {
        self.buffer.extend_from_slice(chunk);
        while let Some(nl) = self.buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, sink)?;
        }
        Ok(())
    }

    fn finish(mut self, sink: &mut (dyn TokenSink + Send)) -> Result<LLMResponse> {
        if !self.buffer.is_empty() {
            let line_bytes = std::mem::take(&mut self.buffer);
            let line = String::from_utf8_lossy(&line_bytes);
            self.process_line(&line, sink)?;
        }

        let mut used_text_fallback = false;
        if self.tool_calls.is_empty() {
            self.tool_calls = self.text_fallback.extract(&self.content);
            used_text_fallback = !self.tool_calls.is_empty();
        }
        if !used_text_fallback {
            self.text_gate.flush(sink);
        }

        Ok(LLMResponse {
            content: self.content,
            reasoning: non_empty_string(self.reasoning),
            model: self.model.unwrap_or_else(|| "unknown".to_string()),
            finish_reason: self.finish_reason,
            usage: self.usage,
            tool_calls: self.tool_calls,
        })
    }

    fn process_line(&mut self, raw_line: &str, sink: &mut (dyn TokenSink + Send)) -> Result<()> {
        let line = raw_line.trim();
        if line.is_empty() {
            return Ok(());
        }
        let json: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };

        if let Some(err_msg) = extract_stream_error(&json) {
            anyhow::bail!(
                "Ollama stream error: {}",
                crate::security::redact(&err_msg, None)
            );
        }

        if let Some(m) = json.get("model").and_then(|v| v.as_str()) {
            self.model = Some(m.to_string());
        }
        if let Some(message) = json.get("message").and_then(|v| v.as_object()) {
            if let Some(r) =
                extract_reasoning_field(message, &["thinking", "reasoning_content", "reasoning"])
            {
                self.reasoning.push_str(r);
                sink.on_reasoning(r);
            }
            if let Some(text) = message.get("content").and_then(|v| v.as_str()) {
                if !text.is_empty() {
                    self.content.push_str(text);
                    self.text_gate.push(text, sink);
                }
            }
            let calls = parse_openai_tool_calls(message);
            if !calls.is_empty() {
                self.tool_calls.extend(calls);
            }
        }
        if let Some(reason) = ollama_finish_reason(&json) {
            self.finish_reason = Some(reason);
            let prompt = json.get("prompt_eval_count").and_then(|v| v.as_u64());
            let completion = json.get("eval_count").and_then(|v| v.as_u64());
            if prompt.is_some() || completion.is_some() {
                let prompt = prompt.unwrap_or(0) as usize;
                let completion = completion.unwrap_or(0) as usize;
                self.usage = Some(Usage {
                    prompt_tokens: prompt,
                    completion_tokens: completion,
                    total_tokens: prompt + completion,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                });
            }
        }
        Ok(())
    }
}

/// Stream an Ollama response (newline-delimited JSON objects), emitting content
/// deltas to `sink` and assembling the final response.
async fn stream_ollama(
    client: &Client,
    config: &Config,
    url: &str,
    payload: &Value,
    timeout: Duration,
    sink: &mut (dyn TokenSink + Send),
    model: &str,
    text_fallback: TextFallbackConfig,
) -> Result<LLMResponse> {
    let response =
        send_stream_response(client, config, url, payload, "Ollama", model, timeout).await?;

    let mut stream = response.bytes_stream();
    let mut decoder = OllamaNdjsonDecoder::new(text_fallback);
    let explicit_key = config.api_key.as_deref();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| {
            safe_transport_error(error, url, explicit_key, "Error reading stream chunk")
        })?;
        decoder.push_chunk(&chunk, sink).map_err(|err| {
            anyhow::anyhow!(
                "{}",
                crate::security::redact(&err.to_string(), explicit_key)
            )
        })?;
    }

    decoder.finish(sink).map_err(|err| {
        anyhow::anyhow!(
            "{}",
            crate::security::redact(&err.to_string(), explicit_key)
        )
    })
}

/// Parse the OpenAI-style `usage` object (also picking up llama-server's
/// `timings.cache_n` when standard cached token fields are absent).
fn parse_openai_usage(json: &Value) -> Option<Usage> {
    json.get("usage").and_then(|u| {
        let cached_tokens = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
            .or_else(|| u.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
            .or_else(|| {
                json.get("timings")
                    .and_then(|t| t.get("cache_n"))
                    .and_then(|v| v.as_u64())
            })
            .unwrap_or(0) as usize;
        let reasoning_tokens = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let prompt_tokens = u.get("prompt_tokens")?.as_u64()? as usize;
        let completion_tokens = u.get("completion_tokens")?.as_u64()? as usize;
        let total_tokens = u
            .get("total_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(prompt_tokens + completion_tokens);
        Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
            reasoning_tokens,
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
        let (arguments, parse_error) = match function.get("arguments") {
            Some(Value::String(s)) => parse_tool_arguments_str(s),
            Some(obj @ Value::Object(_)) => (obj.clone(), None),
            None | Some(Value::Null) => (json!({}), None),
            Some(other) => (
                json!({}),
                Some(format!("expected JSON object, got {}", json_type_name(other))),
            ),
        };
        let id = call
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| gen_call_id(i));
        out.push(ToolCall {
            id,
            name,
            arguments,
            parse_error,
        });
    }
    out
}

/// Recover tool calls emitted as text by cheaper open-weights models. Handles
/// Mistral's `[TOOL_CALLS]` marker, fenced ```json blocks, and bare JSON.
///
/// Recognizes objects shaped like `{"name": ..., "arguments": {...}}` (and the
/// `tool`/`args`/`parameters`/`input` aliases), either singly or in an array.
pub fn extract_tool_calls_from_text(content: &str) -> Vec<ToolCall> {
    let mut text = content.trim();
    let mut has_marker = false;

    // Strip Mistral's tool-call marker if present.
    if let Some(idx) = text.find("[TOOL_CALLS]") {
        text = text[idx + "[TOOL_CALLS]".len()..].trim();
        has_marker = true;
    }

    // 1. Scan all fenced code blocks (case-insensitive `json` or bare fences).
    let mut out = Vec::new();
    for candidate in extract_fenced_blocks(text) {
        if let Ok(parsed) = serde_json::from_str::<Value>(candidate) {
            for mut tc in parse_tool_calls_value(parsed, has_marker) {
                tc.id = gen_call_id(out.len());
                out.push(tc);
            }
        }
    }
    if !out.is_empty() {
        return out;
    }

    // 2. Scan bare text for JSON objects/arrays so earlier prose brackets like
    //    `[src/main.rs]` do not mask a valid tool call object after them.
    let mut pos = 0;
    while pos < text.len() {
        let Some(rel) = text[pos..].find(|c| c == '{' || c == '[') else {
            break;
        };
        let start = pos + rel;
        let mut stream = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
        if let Some(Ok(value)) = stream.next() {
            for mut tc in parse_tool_calls_value(value, has_marker) {
                tc.id = gen_call_id(out.len());
                out.push(tc);
            }
            pos = start + stream.byte_offset().max(1);
        } else {
            pos = start + 1;
        }
    }

    out
}

fn parse_tool_calls_value(parsed: Value, has_marker: bool) -> Vec<ToolCall> {
    let mut out = Vec::new();
    match parsed {
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if let Some(tc) = normalize_text_tool_call(item, i, has_marker) {
                    out.push(tc);
                }
            }
        }
        Value::Object(ref map) => {
            // Could be {"tool_calls": [...]} or a single call.
            if let Some(arr) = map.get("tool_calls").and_then(|v| v.as_array()) {
                for (i, item) in arr.iter().enumerate() {
                    if let Some(tc) = normalize_text_tool_call(item, i, true) {
                        out.push(tc);
                    }
                }
            } else if let Some(tc) = normalize_text_tool_call(&parsed, 0, has_marker) {
                out.push(tc);
            }
        }
        _ => {}
    }
    out
}

/// Return contents of all bare or `json`-fenced (case-insensitive) code blocks.
fn extract_fenced_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after_open = &rest[start + 3..];
        let Some(end) = after_open.find("```") else {
            break;
        };
        let block = &after_open[..end];
        rest = &after_open[end + 3..];

        let candidate = if let Some(nl) = block.find('\n') {
            let info = block[..nl].trim();
            if info.is_empty() || info.eq_ignore_ascii_case("json") {
                block[nl + 1..].trim()
            } else {
                continue;
            }
        } else {
            let trimmed = block.trim();
            if trimmed
                .get(..4)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("json"))
            {
                let after_lang = &trimmed[4..];
                if after_lang.starts_with(|c: char| c.is_whitespace()) {
                    after_lang.trim()
                } else {
                    continue;
                }
            } else {
                trimmed
            }
        };
        if !candidate.is_empty() {
            blocks.push(candidate);
        }
    }
    blocks
}

/// Normalize a loosely-shaped JSON object into a ToolCall.
///
/// Requires explicit tool-call structure so ordinary JSON objects that happen
/// to contain `"name"` (e.g. `package.json` or user records) are not hijacked:
/// either an explicit argument key whose value decodes to a JSON object, or an
/// explicit wrapper/marker (`[TOOL_CALLS]`, `{"tool_calls": ...}`, `"function"`,
/// or `"tool"`).
fn normalize_text_tool_call(
    value: &Value,
    index: usize,
    explicit_context: bool,
) -> Option<ToolCall> {
    let obj = value.as_object()?;

    // Some models nest under "function".
    let (has_function_wrapper, name_src, args_src) =
        if let Some(f) = obj.get("function").and_then(|v| v.as_object()) {
            (true, f, f)
        } else {
            (false, obj, obj)
        };

    let (name, has_tool_key) = if let Some(n) = name_src
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        (n.to_string(), false)
    } else if let Some(t) = name_src
        .get("tool")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        (t.to_string(), true)
    } else {
        return None;
    };

    let has_explicit_marker = explicit_context || has_function_wrapper || has_tool_key;

    let explicit_args = ["arguments", "args", "parameters", "input"]
        .iter()
        .find_map(|k| args_src.get(*k));

    let arguments = match explicit_args {
        Some(raw) => {
            let parsed = match raw {
                // Arguments may themselves be a JSON string.
                Value::String(s) => {
                    if s.trim().is_empty() && has_explicit_marker {
                        json!({})
                    } else {
                        serde_json::from_str::<Value>(s).ok()?
                    }
                }
                Value::Null if has_explicit_marker => json!({}),
                other => other.clone(),
            };
            if !parsed.is_object() {
                return None;
            }
            parsed
        }
        None => {
            if !has_explicit_marker {
                return None;
            }
            json!({})
        }
    };

    Some(ToolCall {
        id: gen_call_id(index),
        name,
        arguments,
        parse_error: None,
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
    } else if max_len <= 3 {
        chars.into_iter().take(max_len).collect()
    } else {
        let mut result: String = chars.into_iter().take(max_len - 3).collect();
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
    fn fallback_ignores_ordinary_json_with_name() {
        let package_json = "Here is package.json:\n```json\n{\"name\": \"my-app\", \"version\": \"1.0.0\"}\n```";
        assert!(extract_tool_calls_from_text(package_json).is_empty());

        let bare_record = r#"{"name": "Alice", "role": "admin"}"#;
        assert!(extract_tool_calls_from_text(bare_record).is_empty());

        let tool_name_without_args = r#"{"name": "bash", "version": "5.2"}"#;
        assert!(extract_tool_calls_from_text(tool_name_without_args).is_empty());

        let record_array = r#"[{"name": "Alice", "age": 30}, {"name": "Bob", "age": 25}]"#;
        assert!(extract_tool_calls_from_text(record_array).is_empty());

        // Non-object argument values should not be mistaken for tool calls.
        let non_object_args = r#"{"name": "cli", "args": ["--help"]}"#;
        assert!(extract_tool_calls_from_text(non_object_args).is_empty());

        let plain_string_input = r#"{"name": "search_box", "input": "hello"}"#;
        assert!(extract_tool_calls_from_text(plain_string_input).is_empty());

        let empty_string_input = r#"{"name": "search_box", "input": ""}"#;
        assert!(extract_tool_calls_from_text(empty_string_input).is_empty());
    }

    #[test]
    fn fallback_accepts_explicit_tool_call_shapes() {
        // Explicit [TOOL_CALLS] marker allows omitted arguments.
        let calls = extract_tool_calls_from_text(r#"[TOOL_CALLS][{"name": "git_status"}]"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "git_status");
        assert_eq!(calls[0].arguments, json!({}));

        // Explicit {"tool_calls": [...]} wrapper allows omitted arguments.
        let calls = extract_tool_calls_from_text(r#"{"tool_calls": [{"name": "git_status"}]}"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "git_status");
        assert_eq!(calls[0].arguments, json!({}));

        // Explicit "function" wrapper allows omitted arguments.
        let calls = extract_tool_calls_from_text(r#"{"function": {"name": "git_status"}}"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "git_status");
        assert_eq!(calls[0].arguments, json!({}));

        // Explicit "tool" key allows omitted arguments.
        let calls = extract_tool_calls_from_text(r#"{"tool": "git_status"}"#);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "git_status");
        assert_eq!(calls[0].arguments, json!({}));

        // Explicit "name" + object "arguments" works without outer markers.
        let calls = extract_tool_calls_from_text(
            r#"{"name": "read_file", "arguments": {"path": "Cargo.toml"}}"#,
        );
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "Cargo.toml");
    }

    #[test]
    fn openai_sse_decoder_preserves_multibyte_utf8_across_chunk_splits() {
        let sse = "data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"café — 🚀\"},\"finish_reason\":\"stop\"}]}\n";
        let bytes = sse.as_bytes();
        // Split right inside the 2-byte 'é', 3-byte '—', and 4-byte '🚀' sequences.
        let e_pos = sse.find('é').unwrap();
        let dash_pos = sse.find('—').unwrap();
        let rocket_pos = sse.find('🚀').unwrap();
        let cuts = [e_pos + 1, dash_pos + 1, dash_pos + 2, rocket_pos + 2];

        let mut decoder = OpenAiSseDecoder::default();
        let mut sink = crate::llm::BufferSink::default();
        let mut start = 0;
        for &cut in &cuts {
            decoder.push_chunk(&bytes[start..cut], &mut sink).unwrap();
            start = cut;
        }
        decoder.push_chunk(&bytes[start..], &mut sink).unwrap();
        let resp = decoder.finish(&mut sink).unwrap();

        assert_eq!(sink.text, "café — 🚀");
        assert_eq!(resp.content, "café — 🚀");
        assert!(!resp.content.contains('\u{FFFD}'));
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn ollama_ndjson_decoder_preserves_multibyte_utf8_across_chunk_splits() {
        let ndjson = "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"café — 🚀\"},\"done\":true,\"prompt_eval_count\":2,\"eval_count\":3}\n";
        let bytes = ndjson.as_bytes();
        let e_pos = ndjson.find('é').unwrap();
        let dash_pos = ndjson.find('—').unwrap();
        let rocket_pos = ndjson.find('🚀').unwrap();
        let cuts = [e_pos + 1, dash_pos + 2, rocket_pos + 1, rocket_pos + 3];

        let mut decoder = OllamaNdjsonDecoder::default();
        let mut sink = crate::llm::BufferSink::default();
        let mut start = 0;
        for &cut in &cuts {
            decoder.push_chunk(&bytes[start..cut], &mut sink).unwrap();
            start = cut;
        }
        decoder.push_chunk(&bytes[start..], &mut sink).unwrap();
        let resp = decoder.finish(&mut sink).unwrap();

        assert_eq!(sink.text, "café — 🚀");
        assert_eq!(resp.content, "café — 🚀");
        assert!(!resp.content.contains('\u{FFFD}'));
        assert_eq!(resp.usage.unwrap().total_tokens, 5);
    }

    #[test]
    fn stream_decoders_flush_unterminated_final_line_at_eof() {
        // OpenAI SSE without trailing newline on final usage/content line.
        let mut sse_decoder = OpenAiSseDecoder::default();
        let mut sse_sink = crate::llm::BufferSink::default();
        sse_decoder
            .push_chunk(
                b"data: {\"model\":\"gpt-4o\",\"choices\":[{\"delta\":{\"content\":\"Hi \"}}]}\n",
                &mut sse_sink,
            )
            .unwrap();
        sse_decoder
            .push_chunk(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"caf\xc3",
                &mut sse_sink,
            )
            .unwrap();
        sse_decoder
            .push_chunk(
                b"\xa9\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}",
                &mut sse_sink,
            )
            .unwrap();
        let sse_resp = sse_decoder.finish(&mut sse_sink).unwrap();
        assert_eq!(sse_sink.text, "Hi café");
        assert_eq!(sse_resp.content, "Hi café");
        assert_eq!(sse_resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(sse_resp.usage.unwrap().total_tokens, 15);

        // Ollama NDJSON without trailing newline on final done+usage line.
        let mut ollama_decoder = OllamaNdjsonDecoder::default();
        let mut ollama_sink = crate::llm::BufferSink::default();
        ollama_decoder
            .push_chunk(
                b"{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"Done\"},\"done\":false}\n",
                &mut ollama_sink,
            )
            .unwrap();
        ollama_decoder
            .push_chunk(
                b"{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"!\"},\"done\":true,\"prompt_eval_count\":6,\"eval_count\":4}",
                &mut ollama_sink,
            )
            .unwrap();
        let ollama_resp = ollama_decoder.finish(&mut ollama_sink).unwrap();
        assert_eq!(ollama_sink.text, "Done!");
        assert_eq!(ollama_resp.content, "Done!");
        assert_eq!(ollama_resp.finish_reason.as_deref(), Some("stop"));
        assert_eq!(ollama_resp.usage.unwrap().total_tokens, 10);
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
                reasoning: None,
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
        let arr = tools_to_openai_json(&specs, false);
        assert_eq!(arr[0]["type"], "function");
        assert_eq!(arr[0]["function"]["name"], "read_file");
        assert!(arr[0]["function"].get("strict").is_none());
    }

    #[test]
    fn strictify_schema_sets_additional_properties_required_and_nullable_recursively() {
        let input = json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "limit": { "type": "integer" },
                "tag": { "type": ["string", "integer"] },
                "already_null": { "type": ["boolean", "null"] },
                "nested": {
                    "properties": {
                        "flag": { "type": "boolean" },
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": { "type": "string" }
                                }
                            }
                        }
                    }
                }
            },
            "required": ["path"]
        });

        let out = strictify_schema(&input);
        assert_eq!(out["additionalProperties"], json!(false));
        assert_eq!(
            out["required"],
            json!(["already_null", "limit", "nested", "path", "tag"])
        );
        assert_eq!(out["properties"]["path"]["type"], json!("string"));
        assert_eq!(out["properties"]["limit"]["type"], json!(["integer", "null"]));
        assert_eq!(
            out["properties"]["tag"]["type"],
            json!(["string", "integer", "null"])
        );
        assert_eq!(
            out["properties"]["already_null"]["type"],
            json!(["boolean", "null"])
        );
        assert_eq!(out["properties"]["nested"]["additionalProperties"], json!(false));
        assert_eq!(
            out["properties"]["nested"]["required"],
            json!(["flag", "items"])
        );
        assert_eq!(
            out["properties"]["nested"]["properties"]["flag"]["type"],
            json!(["boolean", "null"])
        );
        assert_eq!(
            out["properties"]["nested"]["properties"]["items"]["type"],
            json!(["array", "null"])
        );
        assert_eq!(
            out["properties"]["nested"]["properties"]["items"]["items"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            out["properties"]["nested"]["properties"]["items"]["items"]["required"],
            json!(["name"])
        );
        assert_eq!(
            out["properties"]["nested"]["properties"]["items"]["items"]["properties"]["name"]["type"],
            json!(["string", "null"])
        );
    }

    #[test]
    fn build_openai_payload_forwards_strict_tools_flag() {
        let specs = vec![ToolSpec {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "offset": { "type": "integer" }
                },
                "required": ["path"]
            }),
        }];

        let non_strict_req = LLMRequest {
            tools: specs.clone(),
            strict_tools: false,
            ..Default::default()
        };
        let non_strict = build_openai_payload(&non_strict_req, false, "any");
        assert!(non_strict["tools"][0]["function"].get("strict").is_none());
        assert_eq!(
            non_strict["tools"][0]["function"]["parameters"],
            specs[0].parameters
        );

        let strict_req = LLMRequest {
            tools: specs,
            strict_tools: true,
            ..Default::default()
        };
        let strict = build_openai_payload(&strict_req, false, "required");
        assert_eq!(strict["tools"][0]["function"]["strict"], json!(true));
        assert_eq!(
            strict["tools"][0]["function"]["parameters"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            strict["tools"][0]["function"]["parameters"]["required"],
            json!(["offset", "path"])
        );
        assert_eq!(
            strict["tools"][0]["function"]["parameters"]["properties"]["offset"]["type"],
            json!(["integer", "null"])
        );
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

        /// Local servers close a connection left idle for 5 seconds, which is how
        /// long any build takes. This one answers once per connection and hangs
        /// up on a second request, as a server does when the two cross.
        #[tokio::test]
        async fn a_connection_left_idle_during_a_long_command_is_not_reused() {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move {
                while let Ok((mut socket, _)) = listener.accept().await {
                    tokio::spawn(async move {
                        let mut seen = Vec::new();
                        let mut chunk = [0u8; 4096];
                        loop {
                            let Ok(n) = socket.read(&mut chunk).await else { return };
                            if n == 0 { return; }
                            seen.extend_from_slice(&chunk[..n]);
                            let text = String::from_utf8_lossy(&seen).to_lowercase();
                            let Some((head, body)) = text.split_once("\r\n\r\n") else { continue };
                            let length: usize = head.lines()
                                .find_map(|line| line.strip_prefix("content-length:"))
                                .and_then(|value| value.trim().parse().ok())
                                .unwrap_or(0);
                            if body.len() >= length { break; }
                        }
                        let body = success_body(Provider::Llamacpp).to_string();
                        let reply = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        socket.write_all(reply.as_bytes()).await.unwrap();
                        let _ = socket.read(&mut chunk).await;
                    });
                }
            });
            let client = create_provider(&cfg(&url, Provider::Llamacpp)).await.unwrap();
            client.chat(LLMRequest::default()).await.unwrap();
            tokio::time::sleep(IDLE_CONNECTION_LIMIT + Duration::from_millis(200)).await;
            assert_eq!(client.chat(LLMRequest::default()).await.unwrap().content, "recovered");
        }

        #[tokio::test]
        async fn non_streaming_transient_statuses_recover_for_every_provider() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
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
            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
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
            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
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
            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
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

        #[tokio::test]
        async fn mistral_streaming_flushes_unterminated_final_sse_line() {
            let sse = concat!(
                "data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2,\"total_tokens\":10}}",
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

            assert_eq!(sink.text, "Hello world");
            assert_eq!(resp.content, "Hello world");
            assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
            assert_eq!(resp.usage.unwrap().total_tokens, 10);
        }

        #[tokio::test]
        async fn ollama_streaming_flushes_unterminated_final_line_and_accumulates_tool_calls() {
            let body = concat!(
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}}]},\"done\":false}\n",
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":\"call_2\",\"function\":{\"name\":\"grep\",\"arguments\":{\"pattern\":\"fn\"}}}]},\"done\":false}\n",
                "{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"prompt_eval_count\":9,\"eval_count\":4}",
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

            assert_eq!(resp.tool_calls.len(), 2);
            assert_eq!(resp.tool_calls[0].id, "call_1");
            assert_eq!(resp.tool_calls[0].name, "read_file");
            assert_eq!(resp.tool_calls[0].arguments["path"], "a.rs");
            assert_eq!(resp.tool_calls[1].id, "call_2");
            assert_eq!(resp.tool_calls[1].name, "grep");
            assert_eq!(resp.tool_calls[1].arguments["pattern"], "fn");
            assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
            assert_eq!(resp.usage.unwrap().total_tokens, 13);
        }

        #[tokio::test]
        async fn ollama_chat_forces_stream_false() {
            use wiremock::matchers::body_partial_json;

            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(body_partial_json(json!({"stream": false})))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "model": "llama3",
                    "message": { "role": "assistant", "content": "single json" },
                    "done": true
                })))
                .expect(1)
                .mount(&server)
                .await;

            let provider = OllamaProvider {
                client: Client::new(),
                config: cfg(&server.uri(), Provider::Ollama),
            };
            let mut req = LLMRequest::default();
            req.stream = true;
            let resp = provider.chat(req).await.unwrap();
            assert_eq!(resp.content, "single json");
        }

        #[tokio::test]
        async fn ollama_chat_and_stream_send_object_arguments_and_extra_headers() {
            use wiremock::matchers::{body_partial_json, header};

            let req = LLMRequest {
                messages: vec![
                    Message::new("user", "read Cargo.toml"),
                    Message::assistant_tool_calls(
                        "",
                        vec![
                            ToolCall {
                                id: "call_obj".into(),
                                name: "read_file".into(),
                                arguments: json!({"path": "Cargo.toml"}),
                                parse_error: None,
                            },
                            ToolCall {
                                id: "call_str".into(),
                                name: "grep".into(),
                                arguments: Value::String(r#"{"pattern":"fn"}"#.into()),
                                parse_error: None,
                            },
                            ToolCall {
                                id: "call_bad".into(),
                                name: "list_files".into(),
                                arguments: json!(["not", "an", "object"]),
                                parse_error: None,
                            },
                        ],
                    ),
                    Message::tool_result("call_obj", "read_file", "[package]"),
                ],
                ..Default::default()
            };

            let expected_messages = json!({
                "messages": [
                    { "role": "user", "content": "read Cargo.toml" },
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_obj",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": { "path": "Cargo.toml" }
                                }
                            },
                            {
                                "id": "call_str",
                                "type": "function",
                                "function": {
                                    "name": "grep",
                                    "arguments": { "pattern": "fn" }
                                }
                            },
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {
                                    "name": "list_files",
                                    "arguments": {}
                                }
                            }
                        ]
                    },
                    {
                        "role": "tool",
                        "name": "read_file",
                        "tool_call_id": "call_obj",
                        "content": "[package]"
                    }
                ]
            });

            // Non-streaming chat()
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(header("x-custom-ollama", "hello-ollama"))
                .and(header("content-type", "application/json"))
                .and(body_partial_json(expected_messages.clone()))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "model": "llama3",
                    "message": { "role": "assistant", "content": "ok chat" },
                    "done": true
                })))
                .expect(1)
                .mount(&server)
                .await;

            let mut config = cfg(&server.uri(), Provider::Ollama);
            config.api_key = None;
            config
                .extra_headers
                .push(("x-custom-ollama".into(), "hello-ollama".into()));
            let provider = OllamaProvider {
                client: Client::new(),
                config: config.clone(),
            };
            let resp = provider.chat(req.clone()).await.unwrap();
            assert_eq!(resp.content, "ok chat");

            // Ensure Ollama didn't attach an Authorization header when forwarding extra_headers.
            let received = server.received_requests().await.unwrap();
            assert!(received[0].headers.get("authorization").is_none());

            // Streaming chat_stream()
            let stream_server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(header("x-custom-ollama", "hello-ollama"))
                .and(header("content-type", "application/json"))
                .and(body_partial_json(expected_messages))
                .respond_with(
                    ResponseTemplate::new(200).set_body_raw(
                        b"{\"model\":\"llama3\",\"message\":{\"role\":\"assistant\",\"content\":\"ok stream\"},\"done\":true}\n"
                            .to_vec(),
                        "application/x-ndjson",
                    ),
                )
                .expect(1)
                .mount(&stream_server)
                .await;

            config.api_url = Some(stream_server.uri());
            let stream_provider = OllamaProvider {
                client: Client::new(),
                config,
            };
            let mut sink = BufferSink::default();
            let resp = stream_provider.chat_stream(req, &mut sink).await.unwrap();
            assert_eq!(resp.content, "ok stream");
            assert_eq!(sink.text, "ok stream");
            let stream_received = stream_server.received_requests().await.unwrap();
            assert!(stream_received[0].headers.get("authorization").is_none());
        }

        #[tokio::test]
        async fn streaming_503_recovers_for_every_provider() {
            use std::sync::atomic::{AtomicUsize, Ordering};

            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
                let server = MockServer::start().await;
                let count = Arc::new(AtomicUsize::new(0));
                let requests = count.clone();
                Mock::given(method("POST"))
                    .respond_with(move |_: &wiremock::Request| {
                        if requests.fetch_add(1, Ordering::SeqCst) == 0 {
                            ResponseTemplate::new(503).set_body_string("busy")
                        } else if provider == Provider::Ollama {
                            ResponseTemplate::new(200).set_body_raw(
                                b"{\"model\":\"m\",\"message\":{\"role\":\"assistant\",\"content\":\"recovered\"},\"done\":true}\n"
                                    .to_vec(),
                                "application/x-ndjson",
                            )
                        } else {
                            ResponseTemplate::new(200).set_body_raw(
                                b"data: {\"model\":\"m\",\"choices\":[{\"delta\":{\"content\":\"recovered\"},\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n"
                                    .to_vec(),
                                "text/event-stream",
                            )
                        }
                    })
                    .expect(2)
                    .mount(&server)
                    .await;

                let client = create_provider(&cfg(&server.uri(), provider))
                    .await
                    .unwrap();
                let mut sink = BufferSink::default();
                let resp = client
                    .chat_stream(LLMRequest::default(), &mut sink)
                    .await
                    .unwrap();
                assert_eq!(resp.content, "recovered");
                assert_eq!(sink.text, "recovered");
                assert_eq!(count.load(Ordering::SeqCst), 2);
            }
        }

        #[tokio::test]
        async fn streaming_non_retryable_400_returns_typed_http_error_with_redaction_and_headers() {
            for provider in [
                Provider::Mistral,
                Provider::Openai,
                Provider::Ollama,
                Provider::Llamacpp,
            ] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(
                        ResponseTemplate::new(400)
                            .insert_header("Retry-After", "5")
                            .insert_header("retry-after-ms", "5000")
                            .set_body_string("bad request echoing test-key"),
                    )
                    .expect(1)
                    .mount(&server)
                    .await;

                let client = create_provider(&cfg(&server.uri(), provider))
                    .await
                    .unwrap();
                let mut sink = BufferSink::default();
                let error = client
                    .chat_stream(LLMRequest::default(), &mut sink)
                    .await
                    .unwrap_err();
                assert!(!is_retryable_error(&error));
                assert!(sink.text.is_empty());
                let Some(ProviderFailure::Http {
                    status,
                    retry_after,
                    retry_after_ms,
                    ..
                }) = error.downcast_ref()
                else {
                    panic!("expected typed ProviderFailure::Http, got: {error}");
                };
                assert_eq!(*status, reqwest::StatusCode::BAD_REQUEST);
                assert_eq!(retry_after.as_deref(), Some("5"));
                assert_eq!(retry_after_ms.as_deref(), Some("5000"));
                assert!(error.to_string().contains("<redacted>"));
                assert!(!format!("{error:#?}").contains("test-key"));
            }
        }
    }

    #[derive(Default)]
    struct RecordingSink {
        events: Vec<String>,
    }

    impl TokenSink for RecordingSink {
        fn on_text(&mut self, delta: &str) {
            self.events.push(delta.to_string());
        }
    }

    #[test]
    fn decoders_stream_prose_incrementally_and_handle_partial_prefixes() {
        // OpenAI SSE: leading whitespace waits, prose streams before finish().
        let mut sse = OpenAiSseDecoder::default();
        let mut sink = RecordingSink::default();
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"  \\n\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert!(sink.events.is_empty());
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.events, vec!["  \nHel"]);
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.events, vec!["  \nHel", "lo"]);
        let resp = sse.finish(&mut sink).unwrap();
        assert_eq!(resp.content, "  \nHello");
        assert_eq!(sink.events, vec!["  \nHel", "lo"]);

        // Single backtick followed by inline code flushes before finish().
        let mut sse = OpenAiSseDecoder::default();
        let mut sink = RecordingSink::default();
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"`\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert!(sink.events.is_empty());
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"code`\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert_eq!(sink.events, vec!["`code`"]);
        let _ = sse.finish(&mut sink).unwrap();

        // Ollama NDJSON streams prose before finish().
        let mut ollama = OllamaNdjsonDecoder::default();
        let mut sink = RecordingSink::default();
        ollama
            .push_chunk(
                b"{\"model\":\"llama3\",\"message\":{\"content\":\"Hi\"},\"done\":false}\n",
                &mut sink,
            )
            .unwrap();
        assert_eq!(sink.events, vec!["Hi"]);
        ollama
            .push_chunk(
                b"{\"model\":\"llama3\",\"message\":{\"content\":\"!\"},\"done\":true}\n",
                &mut sink,
            )
            .unwrap();
        assert_eq!(sink.events, vec!["Hi", "!"]);
        let _ = ollama.finish(&mut sink).unwrap();

        // Ordinary text starting with '[' flushes on finish() when no tool call is extracted.
        let mut sse = OpenAiSseDecoder::default();
        let mut sink = RecordingSink::default();
        sse.push_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"[Note] ok\"}}]}\n",
            &mut sink,
        )
        .unwrap();
        assert!(sink.events.is_empty());
        let resp = sse.finish(&mut sink).unwrap();
        assert!(resp.tool_calls.is_empty());
        assert_eq!(sink.events, vec!["[Note] ok"]);
    }

    #[test]
    fn decoders_suppress_fallback_tool_call_json_from_sink() {
        let cases = [
            vec![r#"[TOOL_CALLS][{"name":"read_file","arguments":{"path":"a.rs"}}]"#],
            vec![r#"{"name":"read_file","#, r#""arguments":{"path":"a.rs"}}"#],
            vec![
                "`",
                "`",
                "`json\n",
                r#"{"name":"read_file","arguments":{"path":"a.rs"}}"#,
                "\n```",
            ],
        ];

        for deltas in cases {
            // OpenAI SSE
            let mut sse = OpenAiSseDecoder::default();
            let mut sse_sink = RecordingSink::default();
            for d in &deltas {
                let line = format!(
                    "data: {}\n",
                    json!({"choices": [{"delta": {"content": d}}]})
                );
                sse.push_chunk(line.as_bytes(), &mut sse_sink).unwrap();
                assert!(sse_sink.events.is_empty());
            }
            let sse_resp = sse.finish(&mut sse_sink).unwrap();
            assert_eq!(sse_resp.tool_calls.len(), 1);
            assert_eq!(sse_resp.tool_calls[0].name, "read_file");
            assert!(sse_sink.events.is_empty());

            // Ollama NDJSON
            let mut ollama = OllamaNdjsonDecoder::default();
            let mut ollama_sink = RecordingSink::default();
            for d in &deltas {
                let line = format!(
                    "{}\n",
                    json!({"model": "llama3", "message": {"content": d}, "done": false})
                );
                ollama.push_chunk(line.as_bytes(), &mut ollama_sink).unwrap();
                assert!(ollama_sink.events.is_empty());
            }
            let ollama_resp = ollama.finish(&mut ollama_sink).unwrap();
            assert_eq!(ollama_resp.tool_calls.len(), 1);
            assert_eq!(ollama_resp.tool_calls[0].name, "read_file");
            assert!(ollama_sink.events.is_empty());
        }
    }

    #[test]
    fn malformed_tool_arguments_record_parse_error() {
        // finalize_tool_accum: invalid JSON, non-object JSON, and empty/whitespace.
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[
                json!({"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": "{bad"}}),
                json!({"index": 1, "id": "c2", "function": {"name": "grep", "arguments": "[\"x\"]"}}),
                json!({"index": 2, "id": "c3", "function": {"name": "git_status", "arguments": "   "}}),
                json!({"index": 3, "id": "c4", "function": {"name": "git_status", "arguments": "null"}}),
            ],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 4);
        assert!(calls[0].parse_error.is_some());
        assert_eq!(calls[0].arguments, json!({}));
        assert!(calls[1].parse_error.as_deref().unwrap().contains("array"));
        assert_eq!(calls[2].parse_error, None);
        assert_eq!(calls[2].arguments, json!({}));
        assert!(calls[3].parse_error.as_deref().unwrap().contains("null"));

        // parse_openai_tool_calls: invalid string, non-object JSON value, and absent/null.
        let message = json!({
            "tool_calls": [
                { "id": "p1", "function": { "name": "read_file", "arguments": "{oops" } },
                { "id": "p2", "function": { "name": "grep", "arguments": [1, 2] } },
                { "id": "p3", "function": { "name": "git_status", "arguments": null } },
                { "id": "p4", "function": { "name": "git_status" } },
            ]
        });
        let parsed = parse_openai_tool_calls(message.as_object().unwrap());
        assert_eq!(parsed.len(), 4);
        assert!(parsed[0].parse_error.is_some());
        assert!(parsed[1].parse_error.as_deref().unwrap().contains("array"));
        assert_eq!(parsed[2].parse_error, None);
        assert_eq!(parsed[3].parse_error, None);
    }

    #[test]
    fn accumulate_tool_call_deltas_handles_missing_index_and_bounds() {
        let mut accum = Vec::new();
        // Two calls without index in the same chunk must not clobber slot 0.
        accumulate_tool_call_deltas(
            &[
                json!({"id": "c1", "function": {"name": "read_file", "arguments": "{\"path\":"}}),
                json!({"id": "c2", "function": {"name": "grep", "arguments": "{\"pattern\":"}}),
            ],
            &mut accum,
        );
        // Continuation without index or id appends to the last slot (slot 1).
        accumulate_tool_call_deltas(
            &[json!({"function": {"arguments": "\"fn\"}"}})],
            &mut accum,
        );
        // Out-of-range index must be ignored.
        accumulate_tool_call_deltas(
            &[
                json!({"index": 256, "id": "bad", "function": {"name": "bash", "arguments": "{}"}}),
                json!({"index": 99999, "id": "bad2", "function": {"name": "bash", "arguments": "{}"}}),
            ],
            &mut accum,
        );

        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "read_file");
        assert!(calls[0].parse_error.is_some());
        assert_eq!(calls[1].id, "c2");
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments["pattern"], "fn");
        assert_eq!(calls[1].parse_error, None);
    }

    #[test]
    fn fallback_scans_multiple_fences_and_prose_brackets() {
        // Non-json fence + non-tool-call json fence + uppercase JSON fence.
        let text = concat!(
            "```rust\nfn main() {}\n```\n",
            "```json\n{\"name\": \"my-app\", \"version\": \"1.0.0\"}\n```\n",
            "```JSON\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}\n```",
        );
        let calls = extract_tool_calls_from_text(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "src/main.rs");

        // Bare fence works too.
        let bare_fence = "```\n{\"name\": \"list_files\", \"arguments\": {\"path\": \".\"}}\n```";
        let calls = extract_tool_calls_from_text(bare_fence);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "list_files");

        // Prose bracket before a bare JSON object must not mask the tool call.
        let bracketed =
            "Checking [src/main.rs] now: {\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}";
        let calls = extract_tool_calls_from_text(bracketed);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "src/main.rs");

        // Prose bracket before a JSON array tool call with [TOOL_CALLS] marker.
        let bracketed_array =
            "Note [a] [TOOL_CALLS] [{\"name\": \"git_status\"}]";
        let calls = extract_tool_calls_from_text(bracketed_array);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "git_status");
    }

    #[test]
    fn truncate_string_handles_small_max_len() {
        assert_eq!(truncate_string("abcdef", 0), "");
        assert_eq!(truncate_string("abcdef", 1), "a");
        assert_eq!(truncate_string("abcdef", 2), "ab");
        assert_eq!(truncate_string("abcdef", 3), "abc");
        assert_eq!(truncate_string("abc", 3), "abc");
        assert_eq!(truncate_string("abcdef", 4), "a...");
        assert_eq!(truncate_string("ab", 5), "ab");
    }

    #[test]
    fn parse_openai_usage_extracts_cached_and_reasoning_tokens() {
        let standard = json!({
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 250,
                "total_tokens": 1250,
                "prompt_tokens_details": { "cached_tokens": 600 },
                "completion_tokens_details": { "reasoning_tokens": 80 }
            }
        });
        let u = parse_openai_usage(&standard).unwrap();
        assert_eq!(u.prompt_tokens, 1000);
        assert_eq!(u.completion_tokens, 250);
        assert_eq!(u.total_tokens, 1250);
        assert_eq!(u.cached_tokens, 600);
        assert_eq!(u.reasoning_tokens, 80);

        let fallback = json!({
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 100,
                "total_tokens": 600,
                "prompt_cache_hit_tokens": 320
            }
        });
        let u = parse_openai_usage(&fallback).unwrap();
        assert_eq!(u.cached_tokens, 320);
        assert_eq!(u.reasoning_tokens, 0);

        let plain = json!({
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        });
        let u = parse_openai_usage(&plain).unwrap();
        assert_eq!(u.cached_tokens, 0);
        assert_eq!(u.reasoning_tokens, 0);
    }

    #[test]
    fn build_openai_payload_sends_prompt_cache_key_only_when_set() {
        let mut req = LLMRequest::default();
        let default_payload = build_openai_payload(&req, false, "required");
        assert!(default_payload.get("prompt_cache_key").is_none());

        req.prompt_cache_key = Some("cricket-session-abc".to_string());
        let keyed_payload = build_openai_payload(&req, false, "required");
        assert_eq!(keyed_payload["prompt_cache_key"], "cricket-session-abc");
    }

    #[test]
    fn non_streaming_reasoning_is_isolated_from_content() {
        let req = LLMRequest::default();

        let mistral_json = json!({
            "model": "mistral-reasoner",
            "choices": [{
                "finish_reason": "stop",
                "message": { "content": "answer", "reasoning_content": "step 1" }
            }]
        });
        let resp = parse_mistral_response(&mistral_json, &req).unwrap();
        assert_eq!(resp.content, "answer");
        assert_eq!(resp.reasoning.as_deref(), Some("step 1"));

        let openai_json = json!({
            "model": "o3",
            "choices": [{
                "finish_reason": "stop",
                "message": { "content": "done", "reasoning": "thinking hard" }
            }]
        });
        let resp = parse_openai_response(&openai_json, &req).unwrap();
        assert_eq!(resp.content, "done");
        assert_eq!(resp.reasoning.as_deref(), Some("thinking hard"));

        let ollama_json = json!({
            "model": "qwen3",
            "done": true,
            "message": { "content": "ok", "thinking": "hmm" }
        });
        let resp = parse_ollama_response(&ollama_json, &req).unwrap();
        assert_eq!(resp.content, "ok");
        assert_eq!(resp.reasoning.as_deref(), Some("hmm"));

        let empty_json = json!({
            "model": "o3",
            "choices": [{
                "finish_reason": "stop",
                "message": { "content": "plain", "reasoning_content": "" }
            }]
        });
        let resp = parse_openai_response(&empty_json, &req).unwrap();
        assert_eq!(resp.content, "plain");
        assert!(resp.reasoning.is_none());
    }

    #[test]
    fn streaming_reasoning_is_isolated_from_content_and_sink() {
        let mut sink = crate::llm::BufferSink::default();
        let mut decoder = OpenAiSseDecoder::default();
        let sse = concat!(
            "data: {\"model\":\"r1\",\"choices\":[{\"delta\":{\"reasoning_content\":\"first \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"second\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        decoder.push_chunk(sse.as_bytes(), &mut sink).unwrap();
        let resp = decoder.finish(&mut sink).unwrap();
        assert_eq!(resp.reasoning.as_deref(), Some("first second"));
        assert_eq!(resp.content, "hello world");
        assert_eq!(sink.text, "hello world");
        assert!(!sink.text.contains("first"));
        assert!(!sink.text.contains("second"));

        let mut osink = crate::llm::BufferSink::default();
        let mut odecoder = OllamaNdjsonDecoder::default();
        let ndjson = concat!(
            "{\"model\":\"qwen3\",\"message\":{\"thinking\":\"plan \"}}\n",
            "{\"message\":{\"thinking\":\"more\"}}\n",
            "{\"message\":{\"content\":\"final\"},\"done\":true}\n"
        );
        odecoder.push_chunk(ndjson.as_bytes(), &mut osink).unwrap();
        let oresp = odecoder.finish(&mut osink).unwrap();
        assert_eq!(oresp.reasoning.as_deref(), Some("plan more"));
        assert_eq!(oresp.content, "final");
        assert_eq!(osink.text, "final");
        assert!(!osink.text.contains("plan"));
        assert!(!osink.text.contains("more"));
    }

    #[test]
    fn parse_retry_after_delay_handles_ms_seconds_http_dates_invalid_and_clamping() {
        // Epoch reference: Wed, 21 Oct 2015 07:28:00 GMT == 1445412480
        let now = UNIX_EPOCH + Duration::from_secs(1_445_412_480);

        // retry-after-ms (integer and float, wins over retry-after)
        assert_eq!(
            parse_retry_after_delay(Some("1500"), Some("9"), now),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(
            parse_retry_after_delay(Some("250.5"), None, now),
            Some(Duration::from_secs_f64(0.2505))
        );
        assert_eq!(
            parse_retry_after_delay(Some("60000"), None, now),
            Some(MAX_RETRY_DELAY)
        );
        // Invalid retry-after-ms falls through to retry-after.
        assert_eq!(
            parse_retry_after_delay(Some("not-a-number"), Some("2"), now),
            Some(Duration::from_secs(2))
        );

        // Numeric retry-after (int, float, clamping)
        assert_eq!(
            parse_retry_after_delay(None, Some("3"), now),
            Some(Duration::from_secs(3))
        );
        assert_eq!(
            parse_retry_after_delay(None, Some("1.25"), now),
            Some(Duration::from_millis(1250))
        );
        assert_eq!(
            parse_retry_after_delay(None, Some("120"), now),
            Some(MAX_RETRY_DELAY)
        );

        // HTTP-date: future within cap, future beyond cap, past.
        assert_eq!(
            parse_retry_after_delay(None, Some("Wed, 21 Oct 2015 07:28:05 GMT"), now),
            Some(Duration::from_secs(5))
        );
        assert_eq!(
            parse_retry_after_delay(None, Some("Wed, 21 Oct 2015 07:29:00 GMT"), now),
            Some(MAX_RETRY_DELAY)
        );
        assert_eq!(
            parse_retry_after_delay(None, Some("Wed, 21 Oct 2015 07:27:00 GMT"), now),
            Some(Duration::ZERO)
        );
        // Epoch + 1 day and leap-day check
        assert_eq!(
            parse_retry_after_delay(
                None,
                Some("Fri, 02 Jan 1970 00:00:04 GMT"),
                UNIX_EPOCH + Duration::from_secs(86_400),
            ),
            Some(Duration::from_secs(4))
        );
        assert!(parse_http_date("Tue, 29 Feb 2000 12:00:00 GMT").is_some());
        assert!(parse_http_date("Mon, 29 Feb 1900 12:00:00 GMT").is_none());

        // Invalid values
        for bad in ["-1", "NaN", "inf", "", "   ", "Wed, 32 Oct 2015 07:28:00 GMT", "Wed, 21 Oct 2015 07:28:00 UTC"] {
            assert_eq!(
                parse_retry_after_delay(None, Some(bad), now),
                None,
                "expected {bad:?} to be rejected"
            );
        }
        assert_eq!(parse_retry_after_delay(Some("-5"), None, now), None);
        assert_eq!(parse_retry_after_delay(None, None, now), None);
    }

    #[test]
    fn compute_retry_delay_applies_jitter_server_floor_and_deadline_cutoff() {
        let now = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let transport_err = anyhow::Error::new(ProviderFailure::Transport {
            kind: TransportKind::Connect,
            message: "connect failed".into(),
        });

        // Base backoff attempt 1 = 250ms ±25% => [187.5ms, 312.5ms]
        let low = compute_retry_delay(1, &transport_err, 0.0, Duration::from_secs(10), now).unwrap();
        let high =
            compute_retry_delay(1, &transport_err, 0.999, Duration::from_secs(10), now).unwrap();
        assert!(low >= Duration::from_micros(187_500) && low <= Duration::from_micros(188_000));
        assert!(high > Duration::from_millis(310) && high <= Duration::from_micros(312_500));

        // Attempt 2 doubles base to 500ms ±25%.
        let attempt2_low =
            compute_retry_delay(2, &transport_err, 0.0, Duration::from_secs(10), now).unwrap();
        assert_eq!(attempt2_low, Duration::from_millis(375));

        // Server Retry-After acts as a floor with up to 100ms jitter.
        let http_err = anyhow::Error::new(ProviderFailure::Http {
            status: reqwest::StatusCode::TOO_MANY_REQUESTS,
            retry_after: Some("2".into()),
            retry_after_ms: None,
            message: "rate limited".into(),
        });
        let floor_low = compute_retry_delay(1, &http_err, 0.0, Duration::from_secs(10), now).unwrap();
        let floor_high =
            compute_retry_delay(1, &http_err, 1.0, Duration::from_secs(10), now).unwrap();
        assert_eq!(floor_low, Duration::from_secs(2));
        assert_eq!(floor_high, Duration::from_millis(2100));

        // Retry-After exceeding MAX_RETRY_DELAY is clamped to 30s even with jitter.
        let huge_http_err = anyhow::Error::new(ProviderFailure::Http {
            status: reqwest::StatusCode::SERVICE_UNAVAILABLE,
            retry_after: Some("999".into()),
            retry_after_ms: None,
            message: "down".into(),
        });
        assert_eq!(
            compute_retry_delay(1, &huge_http_err, 0.99, Duration::from_secs(60), now),
            Some(MAX_RETRY_DELAY)
        );

        // Exceeding remaining deadline returns None.
        assert_eq!(
            compute_retry_delay(1, &http_err, 0.0, Duration::from_millis(1999), now),
            None
        );
    }

    #[tokio::test]
    async fn with_retry_aborts_immediately_on_cancel_token() {
        let token = CancelToken::new();
        let cancel_clone = token.clone();
        let err_template = || {
            anyhow::Error::new(ProviderFailure::Http {
                status: reqwest::StatusCode::SERVICE_UNAVAILABLE,
                retry_after: Some("10".into()),
                retry_after_ms: None,
                message: "busy".into(),
            })
        };

        let task = tokio::spawn(async move {
            with_retry(
                || async { Err::<(), _>(err_template()) },
                3,
                Duration::from_secs(30),
                Some(&cancel_clone),
                None,
            )
            .await
        });

        tokio::time::sleep(Duration::from_millis(50)).await;
        let start = tokio::time::Instant::now();
        token.cancel();
        let err = task.await.unwrap().unwrap_err();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(err.to_string().contains("Cancelled"), "got: {err}");
    }

    #[tokio::test]
    async fn large_retry_after_exceeding_deadline_stops_retrying_immediately() {
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("Retry-After", "15")
                    .set_body_string("overloaded"),
            )
            .expect(1)
            .mount(&server)
            .await;

        // timeout = 1 => retry_deadline = 10s, which is below Retry-After: 15.
        let config = crate::config::Config {
            provider: Provider::Mistral,
            api_url: Some(server.uri()),
            api_key: Some("test-key".into()),
            timeout: 1,
            ..Default::default()
        };
        let client = create_provider(&config).await.unwrap();
        let start = tokio::time::Instant::now();
        let err = client.chat(LLMRequest::default()).await.unwrap_err();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "should stop immediately instead of sleeping past deadline"
        );
        let Some(ProviderFailure::Http { status, retry_after, .. }) = err.downcast_ref() else {
            panic!("expected ProviderFailure::Http, got: {err}");
        };
        assert_eq!(*status, reqwest::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(retry_after.as_deref(), Some("15"));
    }

    #[test]
    fn ollama_payload_honors_num_ctx_and_all_tool_choice_variants() {
        let tools = vec![
            ToolSpec {
                name: "read_file".to_string(),
                description: "read".to_string(),
                parameters: json!({"type": "object", "properties": {}}),
            },
            ToolSpec {
                name: "grep".to_string(),
                description: "grep".to_string(),
                parameters: json!({"type": "object", "properties": {}}),
            },
        ];

        let mut config = Config::default();
        config.provider = Provider::Ollama;
        config.num_ctx = None;

        // Default num_ctx = 16384; ToolChoice::Auto sends all tools and no tool_choice key.
        let req_auto = LLMRequest {
            model: "qwen2.5-coder:7b".to_string(),
            tools: tools.clone(),
            tool_choice: ToolChoice::Auto,
            ..Default::default()
        };
        let p_auto = build_ollama_payload(&req_auto, &config, false);
        assert_eq!(p_auto["options"]["num_ctx"], json!(DEFAULT_OLLAMA_NUM_CTX));
        assert_eq!(p_auto["tools"].as_array().unwrap().len(), 2);
        assert!(p_auto.get("tool_choice").is_none());

        // Custom num_ctx = 32768; ToolChoice::None omits tools completely.
        config.num_ctx = Some(32_768);
        let req_none = LLMRequest {
            tools: tools.clone(),
            tool_choice: ToolChoice::None,
            ..Default::default()
        };
        let p_none = build_ollama_payload(&req_none, &config, true);
        assert_eq!(p_none["options"]["num_ctx"], json!(32_768));
        assert_eq!(p_none["stream"], json!(true));
        assert!(p_none.get("tools").is_none());
        assert!(p_none.get("tool_choice").is_none());

        // ToolChoice::Required includes tools without sending invalid tool_choice key.
        let req_req = LLMRequest {
            tools: tools.clone(),
            tool_choice: ToolChoice::Required,
            ..Default::default()
        };
        let p_req = build_ollama_payload(&req_req, &config, false);
        assert_eq!(p_req["tools"].as_array().unwrap().len(), 2);
        assert!(p_req.get("tool_choice").is_none());

        // ToolChoice::Tool(name) filters tools to only the named tool.
        let req_named = LLMRequest {
            tools: tools.clone(),
            tool_choice: ToolChoice::Tool("grep".to_string()),
            ..Default::default()
        };
        let p_named = build_ollama_payload(&req_named, &config, false);
        let named_tools = p_named["tools"].as_array().unwrap();
        assert_eq!(named_tools.len(), 1);
        assert_eq!(named_tools[0]["function"]["name"], "grep");
        assert!(p_named.get("tool_choice").is_none());

        // ToolChoice::Tool(missing) omits tools cleanly.
        let req_missing = LLMRequest {
            tools: tools.clone(),
            tool_choice: ToolChoice::Tool("nonexistent".to_string()),
            ..Default::default()
        };
        let p_missing = build_ollama_payload(&req_missing, &config, false);
        assert!(p_missing.get("tools").is_none());

        // OpenAI/llama.cpp payload honors ToolChoice::Tool(name) with structured tool_choice.
        let openai_named = build_openai_payload(&req_named, false, "required");
        assert_eq!(
            openai_named["tool_choice"],
            json!({ "type": "function", "function": { "name": "grep" } })
        );
    }

    #[tokio::test]
    async fn ollama_chat_and_stream_send_default_and_custom_num_ctx() {
        use crate::llm::BufferSink;
        use wiremock::matchers::{body_partial_json, method};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        // Default num_ctx (16384) on non-streaming and streaming calls
        let server_default = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_partial_json(json!({
                "stream": false,
                "options": { "num_ctx": 16384 }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "qwen2.5-coder:7b",
                "message": { "role": "assistant", "content": "default chat" },
                "done": true
            })))
            .expect(1)
            .mount(&server_default)
            .await;

        let mut cfg = Config {
            provider: Provider::Ollama,
            api_url: Some(server_default.uri()),
            num_ctx: None,
            timeout: 10,
            ..Default::default()
        };
        let provider = create_provider(&cfg).await.unwrap();
        let resp = provider.chat(LLMRequest::default()).await.unwrap();
        assert_eq!(resp.content, "default chat");

        // Custom num_ctx (32768) on streaming call + ToolChoice::None omitting tools
        let server_custom = MockServer::start().await;
        Mock::given(method("POST"))
            .and(body_partial_json(json!({
                "stream": true,
                "options": { "num_ctx": 32768 }
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(
                    b"{\"model\":\"qwen3:8b\",\"message\":{\"role\":\"assistant\",\"content\":\"stream ok\"},\"done\":true}\n"
                        .to_vec(),
                    "application/x-ndjson",
                ),
            )
            .expect(1)
            .mount(&server_custom)
            .await;

        cfg.api_url = Some(server_custom.uri());
        cfg.num_ctx = Some(32_768);
        let provider_custom = create_provider(&cfg).await.unwrap();
        let mut sink = BufferSink::default();
        let req = LLMRequest {
            tools: vec![ToolSpec {
                name: "read_file".into(),
                description: "read".into(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            tool_choice: ToolChoice::None,
            ..Default::default()
        };
        let resp = provider_custom.chat_stream(req, &mut sink).await.unwrap();
        assert_eq!(resp.content, "stream ok");
        assert_eq!(sink.text, "stream ok");

        let received = server_custom.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert!(body.get("tools").is_none(), "ToolChoice::None must omit tools");
        assert!(body.get("tool_choice").is_none(), "Ollama must not receive tool_choice");
    }

    #[tokio::test]
    async fn llamacpp_sends_cache_prompt_true_on_chat_and_stream_and_parses_timings_cache() {
        use crate::llm::BufferSink;
        use wiremock::matchers::{body_partial_json, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({
                "stream": false,
                "cache_prompt": true
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "qwen2.5-coder-7b.gguf",
                "choices": [{
                    "message": { "role": "assistant", "content": "local chat" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 120, "completion_tokens": 10, "total_tokens": 130 },
                "timings": { "cache_n": 96 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cfg = Config {
            provider: Provider::Llamacpp,
            api_url: Some(server.uri()),
            api_key: None,
            num_ctx: Some(16_384),
            timeout: 10,
            ..Default::default()
        };
        let provider = create_provider(&cfg).await.unwrap();
        assert_eq!(provider.name(), "llamacpp");
        assert!(provider.is_available().await);

        let resp = provider.chat(LLMRequest::default()).await.unwrap();
        assert_eq!(resp.content, "local chat");
        let usage = resp.usage.unwrap();
        assert_eq!(usage.cached_tokens, 96);

        // Verify no Authorization header was attached when api_key is None.
        let received = server.received_requests().await.unwrap();
        assert!(received[0].headers.get("authorization").is_none());

        // Streaming call must also send `"cache_prompt": true` to `/v1/chat/completions`.
        let stream_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({
                "stream": true,
                "cache_prompt": true
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_raw(
                    b"data: {\"model\":\"qwen2.5-coder-7b.gguf\",\"choices\":[{\"delta\":{\"content\":\"streamed local\"}}]}\ndata: {\"choices\":[{\"finish_reason\":\"stop\"}]}\ndata: [DONE]\n"
                        .to_vec(),
                    "text/event-stream",
                ),
            )
            .expect(1)
            .mount(&stream_server)
            .await;

        let stream_cfg = Config {
            provider: Provider::Llamacpp,
            api_url: Some(format!("{}/v1", stream_server.uri())),
            api_key: None,
            timeout: 10,
            ..Default::default()
        };
        let stream_provider = create_provider(&stream_cfg).await.unwrap();
        let mut sink = BufferSink::default();
        let stream_resp = stream_provider
            .chat_stream(LLMRequest::default(), &mut sink)
            .await
            .unwrap();
        assert_eq!(stream_resp.content, "streamed local");
        assert_eq!(sink.text, "streamed local");
    }

    #[tokio::test]
    async fn llamacpp_missing_jinja_error_fails_fast_with_actionable_diagnostic() {
        use crate::llm::BufferSink;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        // 1. Non-streaming HTTP 500 with `tools param requires --jinja flag` must NOT retry (expect(1)).
        let server_500 = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": {
                    "code": 500,
                    "message": "tools param requires --jinja flag",
                    "type": "server_error"
                }
            })))
            .expect(1)
            .mount(&server_500)
            .await;

        let cfg = Config {
            provider: Provider::Llamacpp,
            api_url: Some(server_500.uri()),
            num_ctx: Some(32_768),
            timeout: 10,
            ..Default::default()
        };
        let provider = create_provider(&cfg).await.unwrap();
        let req = LLMRequest {
            model: "qwen3-8b.gguf".to_string(),
            ..Default::default()
        };
        let err = provider.chat(req.clone()).await.unwrap_err();
        assert!(!is_retryable_error(&err));
        let msg = err.to_string();
        assert!(msg.contains("--jinja"), "got: {msg}");
        assert!(
            msg.contains("llama-server --jinja --ctx-size 32768 -m qwen3-8b.gguf"),
            "expected recommended launch command, got: {msg}"
        );

        // 2. Streaming HTTP 400 mentioning Jinja template engine not enabled also emits diagnostic.
        let server_400 = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                "Jinja chat template engine is not enabled for tool calling",
            ))
            .expect(1)
            .mount(&server_400)
            .await;

        let cfg_stream = Config {
            provider: Provider::Llamacpp,
            api_url: Some(server_400.uri()),
            num_ctx: None,
            timeout: 10,
            ..Default::default()
        };
        let stream_provider = create_provider(&cfg_stream).await.unwrap();
        let mut sink = BufferSink::default();
        let stream_err = stream_provider
            .chat_stream(
                LLMRequest {
                    model: "qwen3-8b".to_string(),
                    ..Default::default()
                },
                &mut sink,
            )
            .await
            .unwrap_err();
        let stream_msg = stream_err.to_string();
        assert!(
            stream_msg.contains("llama-server --jinja --ctx-size 16384 -m <model.gguf>"),
            "expected fallback placeholder launch command, got: {stream_msg}"
        );
    }

    #[test]
    fn interleaved_reasoning_serializes_for_openai_mistral_llamacpp_and_ollama() {
        let messages = vec![
            Message::new("user", "inspect src"),
            Message::assistant_tool_calls(
                "",
                vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "list_files".to_string(),
                    arguments: json!({"path": "src"}),
                    parse_error: None,
                }],
            )
            .with_reasoning(Some("First inspect src layout.".to_string())),
            Message::tool_result("call_1", "list_files", "main.rs"),
            Message::new("assistant", "Found main.rs.")
                .with_reasoning(Some("Now summarize clearly.".to_string())),
            Message::new("assistant", "No reasoning here."),
        ];

        // OpenAI / Mistral / OpenRouter / llama.cpp emit `reasoning_content`
        let req = LLMRequest {
            messages: messages.clone(),
            ..Default::default()
        };
        let openai_payload = build_openai_payload(&req, false, "required");
        let llama_payload = build_llamacpp_payload(&req, false);
        for payload in [&openai_payload, &llama_payload] {
            let msgs = payload["messages"].as_array().unwrap();
            assert!(msgs[0].get("reasoning_content").is_none());
            assert_eq!(msgs[1]["reasoning_content"], "First inspect src layout.");
            assert!(msgs[1]["tool_calls"].is_array());
            assert!(msgs[2].get("reasoning_content").is_none());
            assert_eq!(msgs[3]["reasoning_content"], "Now summarize clearly.");
            assert!(msgs[4].get("reasoning_content").is_none());
        }

        // Ollama emits `thinking`
        let ollama_payload = build_ollama_payload(&req, &Config::default(), false);
        let omsgs = ollama_payload["messages"].as_array().unwrap();
        assert!(omsgs[0].get("thinking").is_none());
        assert_eq!(omsgs[1]["thinking"], "First inspect src layout.");
        assert!(omsgs[1]["tool_calls"].is_array());
        assert!(omsgs[2].get("thinking").is_none());
        assert_eq!(omsgs[3]["thinking"], "Now summarize clearly.");
        assert!(omsgs[4].get("thinking").is_none());

        // Token estimation includes reasoning content length
        let without_r = vec![Message::new("assistant", "ok")];
        let with_r = vec![Message::new("assistant", "ok")
            .with_reasoning(Some("x".repeat(400)))];
        assert!(
            crate::llm::estimate_tokens(&with_r) >= crate::llm::estimate_tokens(&without_r) + 90
        );
    }

    /// Replies that end at the token limit, or take long to write.
    mod long_replies {
        use super::*;
        use crate::llm::BufferSink;

        #[test]
        fn ollama_says_when_a_reply_was_cut_off() {
            for (reason, expected) in [("length", true), ("stop", false)] {
                let reply = json!({ "message": { "content": "half" }, "done": true, "done_reason": reason });
                let response = parse_ollama_response(&reply, &LLMRequest::default()).unwrap();
                assert_eq!(response.was_cut_off(), expected);
                let mut decoder = OllamaNdjsonDecoder::default();
                let mut sink = BufferSink::default();
                decoder.push_chunk(format!("{reply}\n").as_bytes(), &mut sink).unwrap();
                assert_eq!(decoder.finish(&mut sink).unwrap().was_cut_off(), expected);
            }
        }

        #[test]
        fn ollama_reply_leaves_room_for_the_conversation() {
            let request = LLMRequest { max_tokens: 16_384, ..LLMRequest::default() };
            let config = Config { num_ctx: Some(8_192), ..Config::default() };
            assert_eq!(build_ollama_payload(&request, &config, false)["options"]["num_predict"], 4_096);
        }

        #[tokio::test]
        async fn long_reply_gets_longer_than_the_timeout() {
            use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(1_500))
                    .set_body_json(json!({ "choices": [{ "message": { "content": "a long file" } }] })))
                .mount(&server).await;
            for provider in [Provider::Mistral, Provider::Openai] {
                let config = Config { provider, api_url: Some(server.uri()), timeout: 1, ..Config::default() };
                let llm = create_provider(&config).await.unwrap();
                let request = LLMRequest { max_tokens: 1_000, ..LLMRequest::default() };
                assert_eq!(llm.chat(request).await.unwrap().content, "a long file", "{provider:?}");
            }
            assert_eq!(server.received_requests().await.unwrap().len(), 2, "a retry is billed again");
        }
    }

    /// Mistral's reasoning models send `content` as a list of typed parts.
    mod content_parts {
        use super::*;
        use crate::llm::BufferSink;

        fn thinking(text: &str) -> Value {
            json!({ "type": "thinking", "thinking": [{ "type": "text", "text": text }] })
        }

        #[test]
        fn text_and_thinking_are_read_from_a_whole_reply() {
            let reply = json!({ "choices": [{ "message": {
                "role": "assistant",
                "content": [thinking("Check the "), thinking("fee."), { "type": "text", "text": "`late_fee` is wrong." }],
                "tool_calls": [{ "id": "c1", "type": "function",
                    "function": { "name": "read_file", "arguments": "{\"path\": \"teak.py\"}" } }],
            }}]});
            for parse in [parse_mistral_response, parse_openai_response] {
                let response = parse(&reply, &LLMRequest::default()).unwrap();
                assert_eq!(response.content, "`late_fee` is wrong.");
                assert_eq!(response.reasoning.as_deref(), Some("Check the fee."));
                assert_eq!(response.tool_calls.len(), 1);
            }
            let only_thinking = json!({ "choices": [{ "message": { "content": [thinking("Hm.")] } }] });
            let response = parse_mistral_response(&only_thinking, &LLMRequest::default()).unwrap();
            assert_eq!((response.content.as_str(), response.reasoning.as_deref()), ("", Some("Hm.")));
        }

        #[test]
        fn stream_keeps_the_first_words_that_share_a_chunk_with_thinking() {
            // Lists while thinking, one list with both, then plain strings.
            let deltas = [
                json!([thinking("Check the ")]),
                json!([thinking("fee."), { "type": "text", "text": "`" }]),
                json!("late_fee"),
                json!("` is wrong."),
            ];
            let mut decoder = OpenAiSseDecoder::default();
            let mut sink = BufferSink::default();
            for content in deltas {
                let event = json!({ "choices": [{ "delta": { "content": content } }] });
                decoder.push_chunk(format!("data: {event}\n\n").as_bytes(), &mut sink).unwrap();
            }
            let response = decoder.finish(&mut sink).unwrap();
            assert_eq!(response.content, "`late_fee` is wrong.");
            assert_eq!(response.reasoning.as_deref(), Some("Check the fee."));
            assert_eq!(sink.text, "`late_fee` is wrong.");
        }

        #[tokio::test]
        async fn thinking_is_not_sent_back_to_mistral() {
            use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};
            for (provider, sent_back) in [(Provider::Mistral, false), (Provider::Openai, true)] {
                let server = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                        "choices": [{ "message": { "content": "ok" } }]
                    })))
                    .mount(&server).await;
                let config = Config { provider, api_url: Some(server.uri()), ..Config::default() };
                let llm = create_provider(&config).await.unwrap();
                let request = LLMRequest {
                    messages: vec![
                        Message::new("user", "hello"),
                        Message::new("assistant", "hi").with_reasoning(Some("They greeted me.".to_string())),
                        Message::new("user", "again"),
                    ],
                    ..LLMRequest::default()
                };
                llm.chat(request.clone()).await.unwrap();
                llm.chat_stream(request, &mut BufferSink::default()).await.unwrap();
                for seen in server.received_requests().await.unwrap() {
                    let body: Value = serde_json::from_slice(&seen.body).unwrap();
                    assert_eq!(body["messages"][1]["content"], "hi");
                    assert_eq!(body["messages"][1].get("reasoning_content").is_some(), sent_back, "{provider:?}");
                }
            }
        }
    }

    /// Models that insist on their own temperature.
    mod fixed_temperature {
        use super::*;
        use crate::config::Config;
        use crate::llm::BufferSink;
        use wiremock::matchers::method;
        use wiremock::{Mock, MockServer, Request, ResponseTemplate};

        fn sets_temperature(request: &Request) -> bool {
            serde_json::from_slice::<Value>(&request.body).unwrap().get("temperature").is_some()
        }

        /// A server whose model answers 400 whenever a request sets a temperature.
        async fn strict_server(refusal: Value) -> MockServer {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(sets_temperature)
                .respond_with(ResponseTemplate::new(400).set_body_json(refusal))
                .mount(&server)
                .await;
            Mock::given(method("POST"))
                .respond_with(|request: &Request| {
                    let body: Value = serde_json::from_slice(&request.body).unwrap();
                    if body["stream"] == true {
                        return ResponseTemplate::new(200).set_body_string(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n",
                        );
                    }
                    ResponseTemplate::new(200).set_body_json(json!({
                        "choices": [{ "message": { "role": "assistant", "content": "hi" } }]
                    }))
                })
                .mount(&server)
                .await;
            server
        }

        fn mistral_refusal() -> Value {
            json!({ "object": "error", "code": "3051", "message":
                "temperature is controlled by reasoning_effort for this model; omit it or use 1.0." })
        }

        async fn provider_for(server: &MockServer, provider: Provider) -> Arc<dyn LLMProvider> {
            let config = Config {
                provider,
                api_url: Some(format!("{}/v1/chat/completions", server.uri())),
                api_key: Some("test-key".to_string()),
                ..Config::default()
            };
            create_provider(&config).await.unwrap()
        }

        fn request(model: &str) -> LLMRequest {
            crate::llm::RequestBuilder::new()
                .with_model(model)
                .with_temperature(0.2)
                .add_user_message("hello")
                .build()
        }

        /// Whether each request the server saw set a temperature.
        async fn attempts(server: &MockServer) -> Vec<bool> {
            server.received_requests().await.unwrap().iter().map(sets_temperature).collect()
        }

        #[tokio::test]
        async fn refused_temperature_is_dropped_and_remembered() {
            let openai_refusal = json!({ "error": { "message":
                "Unsupported value: 'temperature' does not support 0.2 with this model." } });
            for (provider, refusal) in
                [(Provider::Mistral, mistral_refusal()), (Provider::Openai, openai_refusal)]
            {
                let server = strict_server(refusal).await;
                let llm = provider_for(&server, provider).await;
                assert_eq!(llm.chat(request("new-model")).await.unwrap().content, "hi");
                assert_eq!(attempts(&server).await, [true, false]);
                // The second request already knows, streamed or not.
                llm.chat(request("new-model")).await.unwrap();
                llm.chat_stream(request("new-model"), &mut BufferSink::default()).await.unwrap();
                assert_eq!(attempts(&server).await, [true, false, false, false]);
                // Another model may well accept one.
                llm.chat(request("other-model")).await.unwrap();
                assert_eq!(attempts(&server).await[4..], [true, false]);
            }
        }

        #[tokio::test]
        async fn refused_temperature_is_dropped_when_streaming() {
            let server = strict_server(mistral_refusal()).await;
            let llm = provider_for(&server, Provider::Mistral).await;
            let mut sink = BufferSink::default();
            let response = llm.chat_stream(request("new-model"), &mut sink).await.unwrap();
            assert_eq!(response.content, "hi");
            assert_eq!(attempts(&server).await, [true, false]);
        }

        #[tokio::test]
        async fn mistral_5_models_are_never_sent_a_temperature() {
            let server = strict_server(mistral_refusal()).await;
            let llm = provider_for(&server, Provider::Mistral).await;
            for model in ["mistral-5-nano", "mistral-5-0-nano", "mistral-5-flash", "mistral-5-0-flash"] {
                llm.chat(request(model)).await.unwrap();
            }
            assert_eq!(attempts(&server).await, [false; 4]);
        }

        #[tokio::test]
        async fn other_bad_requests_are_not_repeated() {
            let server = strict_server(json!({ "message": "max_tokens is too large" })).await;
            let llm = provider_for(&server, Provider::Mistral).await;
            let error = llm.chat(request("new-model")).await.unwrap_err().to_string();
            assert!(error.contains("max_tokens is too large"), "{error}");
            assert_eq!(attempts(&server).await, [true]);
        }
    }

    #[test]
    fn decoders_return_error_on_in_stream_error_frames_and_ignore_null_error() {
        // OpenAI SSE: object error with message & code.
        let mut sse = OpenAiSseDecoder::default();
        let mut sink = crate::llm::BufferSink::default();
        let err = sse
            .push_chunk(
                b"data: {\"error\":{\"message\":\"upstream overloaded\",\"code\":503}}\n\n",
                &mut sink,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("upstream overloaded"), "{err}");
        assert!(err.contains("503"), "{err}");

        // OpenAI SSE: string error in unterminated final chunk caught by finish().
        let mut sse = OpenAiSseDecoder::default();
        sse.push_chunk(b"data: {\"error\":\"gateway reset\"}", &mut sink)
            .unwrap();
        let err = sse.finish(&mut sink).unwrap_err().to_string();
        assert!(err.contains("gateway reset"), "{err}");

        // OpenAI SSE: `"error": null` is ignored.
        let mut sse = OpenAiSseDecoder::default();
        sse.push_chunk(
            b"data: {\"error\":null,\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            &mut sink,
        )
        .unwrap();
        assert_eq!(sse.finish(&mut sink).unwrap().content, "ok");

        // Ollama NDJSON: string error and object error.
        let mut ollama = OllamaNdjsonDecoder::default();
        let err = ollama
            .push_chunk(b"{\"error\":\"model runner terminated\"}\n", &mut sink)
            .unwrap_err()
            .to_string();
        assert!(err.contains("model runner terminated"), "{err}");

        let mut ollama = OllamaNdjsonDecoder::default();
        let err = ollama
            .push_chunk(
                b"{\"error\":{\"message\":\"cuda oom\",\"code\":\"oom\"}}\n",
                &mut sink,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("cuda oom"), "{err}");
        assert!(err.contains("oom"), "{err}");

        // Ollama NDJSON: `"error": null` is ignored.
        let mut ollama = OllamaNdjsonDecoder::default();
        ollama
            .push_chunk(
                b"{\"error\":null,\"message\":{\"content\":\"fine\"},\"done\":true}\n",
                &mut sink,
            )
            .unwrap();
        assert_eq!(ollama.finish(&mut sink).unwrap().content, "fine");
    }

    #[tokio::test]
    async fn streaming_providers_fail_and_redact_api_key_on_in_stream_error() {
        use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};

        let secret = "custom-secret-key-987654321";

        // OpenAI-compatible HTTP 200 SSE stream emitting an error frame containing the key.
        let sse_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"partial\"}}}}]}}\n\ndata: {{\"error\":{{\"message\":\"auth rejected for {secret}\",\"code\":\"invalid_key\"}}}}\n\n"
            )))
            .mount(&sse_server)
            .await;

        let openai_cfg = Config {
            provider: Provider::Openai,
            api_url: Some(format!("{}/v1/chat/completions", sse_server.uri())),
            api_key: Some(secret.to_string()),
            ..Config::default()
        };
        let openai = create_provider(&openai_cfg).await.unwrap();
        let err = openai
            .chat_stream(LLMRequest::default(), &mut crate::llm::BufferSink::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("auth rejected"), "{err}");
        assert!(err.contains("invalid_key"), "{err}");
        assert!(!err.contains(secret), "API key leaked in SSE error: {err}");

        // Ollama HTTP 200 NDJSON stream emitting an error frame containing the key.
        let ollama_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(format!(
                "{{\"model\":\"llama3\",\"message\":{{\"content\":\"hi\"}},\"done\":false}}\n{{\"error\":\"failed with token {secret}\"}}\n"
            )))
            .mount(&ollama_server)
            .await;

        let ollama_cfg = Config {
            provider: Provider::Ollama,
            api_url: Some(ollama_server.uri()),
            api_key: Some(secret.to_string()),
            ..Config::default()
        };
        let ollama = create_provider(&ollama_cfg).await.unwrap();
        let err = ollama
            .chat_stream(LLMRequest::default(), &mut crate::llm::BufferSink::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("failed with token"), "{err}");
        assert!(
            !err.contains(secret),
            "API key leaked in Ollama stream error: {err}"
        );
    }

    #[test]
    fn accumulate_tool_call_deltas_accepts_json_object_arguments() {
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[json!({
                "index": 0,
                "id": "call_obj_1",
                "function": {
                    "name": "read_file",
                    "arguments": {"path": "src/main.rs", "limit": 10}
                }
            })],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_obj_1");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].parse_error, None);
        assert_eq!(calls[0].arguments, json!({"path": "src/main.rs", "limit": 10}));
    }

    #[test]
    fn strict_tools_preserves_open_ended_objects_and_skips_strict_flag_only_for_them() {
        let closed_tool = ToolSpec {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"}
                },
                "required": ["path"]
            }),
        };
        let mcp_call_tool = ToolSpec {
            name: "mcp_call".to_string(),
            description: "Invoke MCP tool".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "tool": {"type": "string"},
                    "arguments": {
                        "type": "object",
                        "description": "Arbitrary MCP tool arguments"
                    }
                },
                "required": ["tool"]
            }),
        };
        let open_additional_props = ToolSpec {
            name: "custom_map".to_string(),
            description: "Explicit additionalProperties".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": true
            }),
        };

        // Direct strictify_schema must NOT inject additionalProperties: false into open-ended objects.
        let strict_mcp = strictify_schema(&mcp_call_tool.parameters);
        assert!(
            strict_mcp["properties"]["arguments"]
                .get("additionalProperties")
                .is_none(),
            "open-ended object must not receive additionalProperties: false: {strict_mcp}"
        );
        let strict_open = strictify_schema(&open_additional_props.parameters);
        assert_eq!(strict_open["additionalProperties"], json!(true));

        // tools_to_openai_json keeps strict:true on closed tools and skips it on open-ended tools.
        let out = tools_to_openai_json(
            &[closed_tool, mcp_call_tool.clone(), open_additional_props.clone()],
            true,
        );
        assert_eq!(out[0]["function"]["name"], "read_file");
        assert_eq!(out[0]["function"]["strict"], json!(true));
        assert_eq!(
            out[0]["function"]["parameters"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            out[0]["function"]["parameters"]["required"],
            json!(["offset", "path"])
        );

        assert_eq!(out[1]["function"]["name"], "mcp_call");
        assert!(out[1]["function"].get("strict").is_none());
        assert!(out[1]["function"]["parameters"]["properties"]["arguments"]
            .get("additionalProperties")
            .is_none());

        assert_eq!(out[2]["function"]["name"], "custom_map");
        assert!(out[2]["function"].get("strict").is_none());
        assert_eq!(
            out[2]["function"]["parameters"]["additionalProperties"],
            json!(true)
        );
    }

    #[test]
    fn accumulate_tool_call_deltas_splits_unindexed_idless_calls() {
        // 1. Unindexed ID-less call followed by unindexed call WITH an id -> 2 slots.
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[json!({"function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}})],
            &mut accum,
        );
        accumulate_tool_call_deltas(
            &[json!({"id": "c2", "function": {"name": "grep", "arguments": "{\"pattern\":\"x\"}"}})],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert_eq!(calls[1].id, "c2");
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments["pattern"], "x");

        // 2. Two unindexed ID-less calls in the same delta slice (even with the same name).
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[
                json!({"function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}}),
                json!({"function": {"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}}),
            ],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert_eq!(calls[1].arguments["path"], "b.rs");

        // 3. Separate chunks, unindexed & ID-less, same name after complete JSON args,
        //    plus a continuation chunk without name appending to the latest slot.
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[json!({"function": {"name": "read_file", "arguments": "{\"path\":\"one.rs\"}"}})],
            &mut accum,
        );
        accumulate_tool_call_deltas(
            &[json!({"function": {"name": "read_file", "arguments": "{\"path\":"}})],
            &mut accum,
        );
        accumulate_tool_call_deltas(
            &[json!({"function": {"arguments": "\"two.rs\"}"}})],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["path"], "one.rs");
        assert_eq!(calls[1].arguments["path"], "two.rs");
    }

    #[test]
    fn parse_openai_tool_calls_synthesizes_id_for_empty_string_id() {
        let message = json!({
            "tool_calls": [
                { "id": "", "function": { "name": "read_file", "arguments": "{\"path\":\"a.rs\"}" } },
                { "id": "", "function": { "name": "read_file", "arguments": "{\"path\":\"b.rs\"}" } },
                { "id": "real_id", "function": { "name": "git_status", "arguments": "{}" } }
            ]
        });
        let calls = parse_openai_tool_calls(message.as_object().unwrap());
        assert_eq!(calls.len(), 3);
        assert!(!calls[0].id.is_empty(), "empty id must synthesize a call id");
        assert!(!calls[1].id.is_empty(), "empty id must synthesize a call id");
        assert_ne!(calls[0].id, calls[1].id, "synthesized ids must be distinct");
        assert!(calls[0].id.chars().all(|c| c.is_ascii_alphanumeric()));
        assert_eq!(calls[2].id, "real_id");
    }

    #[test]
    fn parse_openai_usage_defaults_total_tokens_and_merges_separate_timings_cache_n() {
        // 1. Omitted total_tokens defaults to prompt_tokens + completion_tokens.
        let no_total = json!({
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30
            }
        });
        let u = parse_openai_usage(&no_total).unwrap();
        assert_eq!(u.prompt_tokens, 120);
        assert_eq!(u.completion_tokens, 30);
        assert_eq!(u.total_tokens, 150);

        // 2. Trailing timings.cache_n chunk arriving AFTER usage updates cached_tokens.
        let mut decoder = OpenAiSseDecoder::default();
        let mut sink = crate::llm::BufferSink::default();
        decoder
            .push_chunk(
                concat!(
                    "data: {\"model\":\"local\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: {\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":25}}\n\n",
                    "data: {\"usage\":null,\"timings\":{\"cache_n\":380}}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
                &mut sink,
            )
            .unwrap();
        let resp = decoder.finish(&mut sink).unwrap();
        let usage = resp.usage.expect("usage should be present");
        assert_eq!(usage.prompt_tokens, 500);
        assert_eq!(usage.completion_tokens, 25);
        assert_eq!(usage.total_tokens, 525);
        assert_eq!(usage.cached_tokens, 380);

        // 3. timings.cache_n chunk arriving BEFORE usage is preserved and applied.
        let mut decoder = OpenAiSseDecoder::default();
        decoder
            .push_chunk(
                concat!(
                    "data: {\"timings\":{\"cache_n\":210}}\n\n",
                    "data: {\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":40,\"total_tokens\":340}}\n\n",
                    "data: [DONE]\n\n"
                )
                .as_bytes(),
                &mut sink,
            )
            .unwrap();
        let resp = decoder.finish(&mut sink).unwrap();
        let usage = resp.usage.expect("usage should be present");
        assert_eq!(usage.cached_tokens, 210);
        assert_eq!(usage.total_tokens, 340);

        // 4. Explicit prompt_tokens_details.cached_tokens is not overwritten by trailing timings.
        let mut decoder = OpenAiSseDecoder::default();
        decoder
            .push_chunk(
                concat!(
                    "data: {\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":40,\"total_tokens\":340,\"prompt_tokens_details\":{\"cached_tokens\":250}}}\n\n",
                    "data: {\"timings\":{\"cache_n\":99}}\n\n"
                )
                .as_bytes(),
                &mut sink,
            )
            .unwrap();
        let resp = decoder.finish(&mut sink).unwrap();
        assert_eq!(resp.usage.unwrap().cached_tokens, 250);
    }

    #[test]
    fn text_fallback_respects_request_tools_and_tool_choice() {
        let tool_spec = |name: &str| ToolSpec {
            name: name.to_string(),
            description: format!("{name} tool"),
            parameters: json!({"type": "object"}),
        };
        let inline = r#"{"name": "read_file", "arguments": {"path": "a.rs"}} {"name": "bash", "arguments": {"command": "ls"}}"#;
        let mistral_json = json!({
            "model": "m",
            "choices": [{ "message": { "role": "assistant", "content": inline }, "finish_reason": "stop" }]
        });
        let openai_json = mistral_json.clone();
        let ollama_json = json!({
            "model": "llama3",
            "message": { "role": "assistant", "content": inline },
            "done": true
        });

        // 1. No tools advertised -> never extract text-fallback calls.
        let no_tools = LLMRequest::default();
        assert!(parse_mistral_response(&mistral_json, &no_tools).unwrap().tool_calls.is_empty());
        assert!(parse_openai_response(&openai_json, &no_tools).unwrap().tool_calls.is_empty());
        assert!(parse_ollama_response(&ollama_json, &no_tools).unwrap().tool_calls.is_empty());

        // 2. Tools advertised, but ToolChoice::None -> never extract text-fallback calls.
        let choice_none = LLMRequest {
            tools: vec![tool_spec("read_file"), tool_spec("bash")],
            tool_choice: ToolChoice::None,
            ..Default::default()
        };
        assert!(parse_mistral_response(&mistral_json, &choice_none).unwrap().tool_calls.is_empty());
        assert!(parse_openai_response(&openai_json, &choice_none).unwrap().tool_calls.is_empty());
        assert!(parse_ollama_response(&ollama_json, &choice_none).unwrap().tool_calls.is_empty());

        // 3. Tools advertised -> filter to advertised tool names only.
        let only_read = LLMRequest {
            tools: vec![tool_spec("read_file")],
            tool_choice: ToolChoice::Auto,
            ..Default::default()
        };
        for resp in [
            parse_mistral_response(&mistral_json, &only_read).unwrap(),
            parse_openai_response(&openai_json, &only_read).unwrap(),
            parse_ollama_response(&ollama_json, &only_read).unwrap(),
        ] {
            assert_eq!(resp.tool_calls.len(), 1);
            assert_eq!(resp.tool_calls[0].name, "read_file");
        }

        // 4. ToolChoice::Tool(name) narrows allowed tool names to `[name]`.
        let forced_bash = LLMRequest {
            tools: vec![tool_spec("read_file"), tool_spec("bash")],
            tool_choice: ToolChoice::Tool("bash".to_string()),
            ..Default::default()
        };
        for resp in [
            parse_mistral_response(&mistral_json, &forced_bash).unwrap(),
            parse_openai_response(&openai_json, &forced_bash).unwrap(),
            parse_ollama_response(&ollama_json, &forced_bash).unwrap(),
        ] {
            assert_eq!(resp.tool_calls.len(), 1);
            assert_eq!(resp.tool_calls[0].name, "bash");
        }
    }

    #[test]
    fn stream_decoders_passthrough_when_fallback_disabled_and_filter_allowed_tools() {
        let tool_spec = |name: &str| ToolSpec {
            name: name.to_string(),
            description: format!("{name} tool"),
            parameters: json!({"type": "object"}),
        };
        let disabled_requests = [
            LLMRequest::default(),
            LLMRequest {
                tools: vec![tool_spec("read_file")],
                tool_choice: ToolChoice::None,
                ..Default::default()
            },
        ];

        for req in &disabled_requests {
            for leading in [
                r#"{"name":"read_file","arguments":{"path":"a.rs"}}"#,
                "[1, 2, 3]",
                "```json\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}\n```",
            ] {
                // OpenAI SSE streams leading `{`, `[`, or ``` immediately without buffering.
                let mut sse = OpenAiSseDecoder::new(TextFallbackConfig::from_request(req));
                let mut sse_sink = RecordingSink::default();
                let line = format!(
                    "data: {}\n",
                    json!({"choices": [{"delta": {"content": leading}}]})
                );
                sse.push_chunk(line.as_bytes(), &mut sse_sink).unwrap();
                assert_eq!(sse_sink.events, vec![leading]);
                let resp = sse.finish(&mut sse_sink).unwrap();
                assert!(resp.tool_calls.is_empty());

                // Ollama NDJSON streams leading `{`, `[`, or ``` immediately without buffering.
                let mut ollama = OllamaNdjsonDecoder::new(TextFallbackConfig::from_request(req));
                let mut ollama_sink = RecordingSink::default();
                let line = format!(
                    "{}\n",
                    json!({"model": "llama3", "message": {"content": leading}, "done": false})
                );
                ollama.push_chunk(line.as_bytes(), &mut ollama_sink).unwrap();
                assert_eq!(ollama_sink.events, vec![leading]);
                let resp = ollama.finish(&mut ollama_sink).unwrap();
                assert!(resp.tool_calls.is_empty());
            }
        }

        // Disallowed tool call in stream is filtered out and flushed to sink rather than swallowed.
        let only_read = LLMRequest {
            tools: vec![tool_spec("read_file")],
            tool_choice: ToolChoice::Auto,
            ..Default::default()
        };
        let disallowed = r#"{"name":"bash","arguments":{"command":"ls"}}"#;
        let mut sse = OpenAiSseDecoder::new(TextFallbackConfig::from_request(&only_read));
        let mut sse_sink = RecordingSink::default();
        sse.push_chunk(
            format!("data: {}\n", json!({"choices": [{"delta": {"content": disallowed}}]})).as_bytes(),
            &mut sse_sink,
        )
        .unwrap();
        let resp = sse.finish(&mut sse_sink).unwrap();
        assert!(resp.tool_calls.is_empty());
        assert_eq!(sse_sink.events, vec![disallowed]);

        let mut ollama = OllamaNdjsonDecoder::new(TextFallbackConfig::from_request(&only_read));
        let mut ollama_sink = RecordingSink::default();
        ollama
            .push_chunk(
                format!("{}\n", json!({"model": "llama3", "message": {"content": disallowed}, "done": true}))
                    .as_bytes(),
                &mut ollama_sink,
            )
            .unwrap();
        let resp = ollama.finish(&mut ollama_sink).unwrap();
        assert!(resp.tool_calls.is_empty());
        assert_eq!(ollama_sink.events, vec![disallowed]);
    }

    #[test]
    fn fallback_accumulates_multiple_fenced_blocks_and_bare_json_values() {
        let multi_fenced = concat!(
            "First:\n```json\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n```\n",
            "Ignore this:\n```json\n{\"name\": \"not-a-tool\", \"version\": \"1.0\"}\n```\n",
            "Second:\n```JSON\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"fn\"}}\n```",
        );
        let calls = extract_tool_calls_from_text(multi_fenced);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "a.rs");
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[1].arguments["pattern"], "fn");
        assert_ne!(calls[0].id, calls[1].id);

        let multi_bare = concat!(
            "Check [a.rs] {\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}} ",
            "then [{\"name\": \"grep\", \"arguments\": {\"pattern\": \"TODO\"}}, ",
            "{\"name\": \"list_files\", \"arguments\": {\"path\": \"src\"}}]",
        );
        let calls = extract_tool_calls_from_text(multi_bare);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[1].name, "grep");
        assert_eq!(calls[2].name, "list_files");
        let unique_ids: std::collections::HashSet<&str> = calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(unique_ids.len(), 3);
    }

    #[test]
    fn accumulate_tool_call_deltas_records_parse_error_for_non_object_json_literals() {
        let mut accum = Vec::new();
        accumulate_tool_call_deltas(
            &[
                json!({"index": 0, "id": "c_arr", "function": {"name": "read_file", "arguments": ["a.rs"]}}),
                json!({"index": 1, "id": "c_num", "function": {"name": "grep", "arguments": 42}}),
                json!({"index": 2, "id": "c_bool", "function": {"name": "list_files", "arguments": true}}),
                json!({"index": 3, "id": "c_null", "function": {"name": "git_status", "arguments": null}}),
            ],
            &mut accum,
        );
        let calls = finalize_tool_accum(accum);
        assert_eq!(calls.len(), 4);
        assert_eq!(
            calls[0].parse_error.as_deref(),
            Some("expected JSON object, got array")
        );
        assert_eq!(
            calls[1].parse_error.as_deref(),
            Some("expected JSON object, got number")
        );
        assert_eq!(
            calls[2].parse_error.as_deref(),
            Some("expected JSON object, got boolean")
        );
        assert_eq!(calls[3].parse_error, None);
    }
}
