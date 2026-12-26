//! First-class local LLM runtime integration for Ollama and `llama.cpp`
//! (`llama-server`):
//!
//! - Ollama `GET /api/tags` + concurrent `POST /api/show` capability and
//!   maximum-context inspection.
//! - `llama-server` `/health`, `/props` (real active slot `n_ctx`, model path,
//!   and `--jinja`/tool-calling capabilities), and `/v1/models` probing.
//! - Real-context `compact_threshold` auto-scaling.
//! - Concurrent (`tokio::join!`) Ollama + `llama-server` discovery status and
//!   interactive selection wizard (`cricket local` / `/local`).

use anyhow::{Context, Result};
use futures_util::future::join_all;
use reqwest::Client;
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::catalog::{self, CatalogProvider, DiscoveredModel, ModelTarget};
use crate::config::{self, redact_url_for_debug, Provider};
use crate::llm::providers::{format_missing_jinja_diagnostic, DEFAULT_OLLAMA_NUM_CTX};

/// Default base URL for local Ollama server probing.
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434";

/// Default base URL for local `llama-server` probing.
pub const DEFAULT_LLAMACPP_BASE_URL: &str = "http://127.0.0.1:8080";

/// Cap on concurrent `POST /api/show` requests during a single Ollama discovery pass.
const MAX_CONCURRENT_OLLAMA_SHOW: usize = 24;

/// Normalize any Ollama URL (`http://127.0.0.1:11434`, `/api/chat`, `/api/tags`,
/// `/api/show`, `/v1/chat/completions`, etc.) down to its base origin.
pub fn ollama_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return DEFAULT_OLLAMA_BASE_URL.to_string();
    }
    for suffix in [
        "/api/chat",
        "/api/generate",
        "/api/tags",
        "/api/show",
        "/v1/chat/completions",
        "/v1/models",
        "/v1",
    ] {
        if let Some(prefix) = trimmed.strip_suffix(suffix) {
            return prefix.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// Normalize any `llama-server` URL (`http://127.0.0.1:8080`, `/v1`,
/// `/v1/chat/completions`, `/v1/models`, `/health`, `/props`) down to its base origin.
pub fn llamacpp_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return DEFAULT_LLAMACPP_BASE_URL.to_string();
    }
    for suffix in [
        "/v1/chat/completions",
        "/v1/models",
        "/v1",
        "/health",
        "/props",
    ] {
        if let Some(prefix) = trimmed.strip_suffix(suffix) {
            return prefix.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// Compute an auto-scaled `compact_threshold` from a local runtime's real
/// context window (`n_ctx` for `llama-server` or effective `num_ctx` for
/// Ollama).
///
/// - Small slots (`<= 4096`) compact at 50% (clamped >= 1000) so compaction
///   fires before the slot overflows.
/// - Larger slots scale via `catalog::auto_compact_threshold(n_ctx)` (capped
///   at 75% of `n_ctx` so intermediate values like `5000` still compact early).
pub fn compact_threshold_for_n_ctx(n_ctx: usize) -> usize {
    if n_ctx == 0 {
        return 6_000;
    }
    if n_ctx <= 4_096 {
        return (n_ctx / 2).max(1_000);
    }
    catalog::auto_compact_threshold(n_ctx).min((n_ctx * 3) / 4).max(1_000)
}

// ---------------------------------------------------------------------------
// Ollama `POST /api/show` capability & context inspection
// ---------------------------------------------------------------------------

/// Structured capability and context metadata for an Ollama model from
/// `GET /api/tags` + `POST /api/show`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaModelInfo {
    pub name: String,
    pub family: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization_level: Option<String>,
    pub size_bytes: Option<u64>,
    /// `Some(true)` if `capabilities` contains `"tools"` or `template`
    /// references `.Tools` / `tools`. `Some(false)` when `/api/show` returned
    /// metadata indicating no tool support. `None` when unknown.
    pub supports_tools: Option<bool>,
    pub supports_reasoning: bool,
    /// Maximum model context length from `model_info` (`*.context_length`).
    pub max_context_length: Option<usize>,
    /// Modelfile `parameters` `num_ctx`, if explicitly configured.
    pub configured_num_ctx: Option<usize>,
    pub capabilities: Vec<String>,
}

impl OllamaModelInfo {
    fn from_tag(tag: &DiscoveredModel) -> Self {
        Self {
            name: tag.id.clone(),
            family: tag.owned_by.clone(),
            parameter_size: None,
            quantization_level: None,
            size_bytes: tag.size_bytes,
            supports_tools: None,
            supports_reasoning: false,
            max_context_length: tag.context_window,
            configured_num_ctx: None,
            capabilities: Vec::new(),
        }
    }
}

/// Check whether an Ollama Go template references tool definitions (`.Tools`,
/// `$.Tools`, `.tools`, or `tools` inside a `{{ ... }}` template directive).
fn template_references_tools(template: &str) -> bool {
    if template.contains(".Tools")
        || template.contains("$.Tools")
        || template.contains(".tools")
        || template.contains("$.tools")
    {
        return true;
    }
    let mut rest = template;
    while let Some(open) = rest.find("{{") {
        let after = &rest[open + 2..];
        let Some(close) = after.find("}}") else {
            break;
        };
        let expr = &after[..close];
        if expr
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|tok| tok.eq_ignore_ascii_case("tools"))
        {
            return true;
        }
        rest = &after[close + 2..];
    }
    false
}

/// Parse `num_ctx <N>` from Ollama's `parameters` string in `/api/show`.
fn parse_parameters_num_ctx(parameters: &str) -> Option<usize> {
    for line in parameters.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        if key.eq_ignore_ascii_case("num_ctx") {
            if let Some(val) = parts.next().and_then(|s| s.parse::<usize>().ok()) {
                if val > 0 {
                    return Some(val);
                }
            }
        }
    }
    None
}

/// Extract the maximum context length from `model_info` in `/api/show`,
/// checking `<general.architecture>.context_length` first and then any key
/// ending in `.context_length` (or `context_length`).
fn parse_model_info_context_length(model_info: &serde_json::Map<String, Value>) -> Option<usize> {
    if let Some(arch) = model_info
        .get("general.architecture")
        .and_then(|v| v.as_str())
    {
        let exact = format!("{arch}.context_length");
        if let Some(n) = model_info
            .get(&exact)
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
        {
            return Some(n as usize);
        }
    }

    model_info
        .iter()
        .filter(|(k, _)| k.ends_with(".context_length") || k.as_str() == "context_length")
        .filter_map(|(_, v)| v.as_u64().filter(|&n| n > 0).map(|n| n as usize))
        .max()
}

/// Parse the JSON body returned by Ollama's `POST /api/show`.
pub fn parse_ollama_show_response(model: &str, json: &Value) -> OllamaModelInfo {
    let capabilities: Vec<String> = json
        .get("capabilities")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_ascii_lowercase()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let cap_tools = capabilities.iter().any(|c| c == "tools");
    let supports_reasoning = capabilities
        .iter()
        .any(|c| c == "thinking" || c == "reasoning");

    let template = json.get("template").and_then(|v| v.as_str());
    let template_tools = template.map(template_references_tools).unwrap_or(false);

    let supports_tools = if cap_tools || template_tools {
        Some(true)
    } else if !capabilities.is_empty() || template.is_some_and(|t| !t.trim().is_empty()) {
        Some(false)
    } else {
        None
    };

    let max_context_length = json
        .get("model_info")
        .and_then(|v| v.as_object())
        .and_then(parse_model_info_context_length);

    let configured_num_ctx = json
        .get("parameters")
        .and_then(|v| v.as_str())
        .and_then(parse_parameters_num_ctx);

    let details = json.get("details").and_then(|v| v.as_object());
    let family = details
        .and_then(|d| d.get("family"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let parameter_size = details
        .and_then(|d| d.get("parameter_size"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let quantization_level = details
        .and_then(|d| d.get("quantization_level"))
        .and_then(|v| v.as_str())
        .map(str::to_string);

    OllamaModelInfo {
        name: model.to_string(),
        family,
        parameter_size,
        quantization_level,
        size_bytes: None,
        supports_tools,
        supports_reasoning,
        max_context_length,
        configured_num_ctx,
        capabilities,
    }
}

fn bearer_headers(api_key: Option<&str>) -> Vec<(String, String)> {
    match api_key.map(str::trim).filter(|k| !k.is_empty()) {
        Some(key) => vec![("Authorization".to_string(), format!("Bearer {key}"))],
        None => Vec::new(),
    }
}

fn attach_bearer(
    req: reqwest::RequestBuilder,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        req.header("Authorization", format!("Bearer {key}"))
    } else {
        req
    }
}

/// Inspect a single Ollama model via `POST <base>/api/show`.
pub async fn inspect_ollama_model(
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
    timeout_secs: u64,
) -> Result<OllamaModelInfo> {
    let client = Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .build()
        .context("Failed to build HTTP client for Ollama /api/show")?;
    inspect_ollama_model_with_client(&client, base_url, model, api_key).await
}

async fn inspect_ollama_model_with_client(
    client: &Client,
    base_url: &str,
    model: &str,
    api_key: Option<&str>,
) -> Result<OllamaModelInfo> {
    let base = ollama_base_url(base_url);
    let show_url = format!("{base}/api/show");
    let safe_url = redact_url_for_debug(&show_url);

    let resp = attach_bearer(
        client.post(&show_url).json(&json!({ "model": model })),
        api_key,
    )
    .send()
    .await
    .map_err(|e| {
        let msg = crate::security::redact(&e.to_string(), api_key);
        anyhow::anyhow!("Failed to query Ollama model metadata from {safe_url}: {msg}")
    })?;

    let status = resp.status();
    let body = resp.text().await.map_err(|e| {
        let msg = crate::security::redact(&e.to_string(), api_key);
        anyhow::anyhow!("Failed to read Ollama /api/show response from {safe_url}: {msg}")
    })?;

    if !status.is_success() {
        let safe_body = crate::security::redact(&body, api_key);
        let snippet: String = safe_body.chars().take(200).collect();
        anyhow::bail!("Ollama /api/show for '{model}' returned {status}: {snippet}");
    }

    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("Invalid JSON returned by Ollama {safe_url}"))?;
    Ok(parse_ollama_show_response(model, &parsed))
}

/// Compute the effective context size for an Ollama model (clamping the
/// requested `num_ctx` to the model's reported `max_context_length` when smaller).
pub fn effective_ollama_ctx(requested_num_ctx: usize, info: Option<&OllamaModelInfo>) -> usize {
    let base = if requested_num_ctx > 0 {
        requested_num_ctx
    } else {
        DEFAULT_OLLAMA_NUM_CTX
    };
    match info.and_then(|i| i.max_context_length).filter(|&m| m > 0) {
        Some(max_ctx) if max_ctx < base => max_ctx,
        _ => base,
    }
}

/// Generate actionable warnings when an Ollama model lacks tool-calling
/// support or has a smaller context window than requested.
pub fn ollama_model_warnings(info: &OllamaModelInfo, requested_num_ctx: usize) -> Vec<String> {
    let mut warnings = Vec::new();
    if info.supports_tools == Some(false) {
        warnings.push(format!(
            "Ollama model '{}' does not advertise tool-calling support (no 'tools' capability or .Tools template); tool calls may fail or fall back to text parsing. Consider a tool-capable model such as qwen2.5-coder:7b or qwen3:8b.",
            info.name
        ));
    }
    if let Some(max_ctx) = info.max_context_length.filter(|&m| m > 0) {
        if requested_num_ctx > max_ctx {
            warnings.push(format!(
                "Requested num_ctx ({requested_num_ctx}) exceeds Ollama model '{}' max context length ({max_ctx}); pass --num-ctx {max_ctx} (or set num_ctx = {max_ctx} in config.toml).",
                info.name
            ));
        }
    }
    warnings
}

// ---------------------------------------------------------------------------
// Local probes: Ollama & `llama-server`
// ---------------------------------------------------------------------------

/// Probe result for a local Ollama server (`GET /api/tags` + concurrent `POST /api/show`).
#[derive(Debug, Clone)]
pub struct OllamaProbe {
    pub base_url: String,
    pub endpoint: String,
    pub reachable: bool,
    pub models: Vec<OllamaModelInfo>,
    pub error: Option<String>,
}

/// Health state reported by `llama-server`'s `GET /health`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LlamacppHealth {
    Ok,
    Loading(String),
    Unhealthy(String),
    Offline,
}

impl LlamacppHealth {
    pub fn label(&self) -> String {
        match self {
            LlamacppHealth::Ok => "ok".to_string(),
            LlamacppHealth::Loading(detail) => format!("loading ({detail})"),
            LlamacppHealth::Unhealthy(detail) => format!("unhealthy ({detail})"),
            LlamacppHealth::Offline => "offline".to_string(),
        }
    }
}

/// Metadata parsed from `llama-server`'s `GET /props`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlamacppProps {
    pub n_ctx: Option<usize>,
    pub total_slots: Option<usize>,
    pub model_path: Option<String>,
    pub model_alias: Option<String>,
    pub jinja_enabled: Option<bool>,
    pub supports_tools: Option<bool>,
}

/// Parse `llama-server`'s `GET /props` JSON payload.
pub fn parse_llamacpp_props(json: &Value) -> LlamacppProps {
    let n_ctx = json
        .get("default_generation_settings")
        .and_then(|s| s.get("n_ctx"))
        .and_then(|n| n.as_u64())
        .or_else(|| json.get("n_ctx").and_then(|n| n.as_u64()))
        .filter(|&n| n > 0)
        .map(|n| n as usize);

    let total_slots = json
        .get("total_slots")
        .and_then(|n| n.as_u64())
        .filter(|&n| n > 0)
        .map(|n| n as usize);

    let model_path = json
        .get("model_path")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let model_alias = json
        .get("model_alias")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let explicit_jinja = json
        .get("jinja")
        .or_else(|| json.get("use_jinja"))
        .or_else(|| json.get("has_jinja"))
        .and_then(|v| v.as_bool());

    let caps = json.get("chat_template_caps").and_then(|v| v.as_object());
    let caps_tools = caps.and_then(|c| {
        c.get("supports_tool_calls")
            .or_else(|| c.get("supports_tools"))
            .and_then(|v| v.as_bool())
    });

    let jinja_enabled = explicit_jinja.or(caps_tools);
    let supports_tools = caps_tools.or(explicit_jinja);

    LlamacppProps {
        n_ctx,
        total_slots,
        model_path,
        model_alias,
        jinja_enabled,
        supports_tools,
    }
}

/// Probe result for a local `llama.cpp` (`llama-server`) instance.
#[derive(Debug, Clone)]
pub struct LlamacppProbe {
    pub base_url: String,
    pub chat_endpoint: String,
    pub reachable: bool,
    pub health: LlamacppHealth,
    pub n_ctx: Option<usize>,
    pub total_slots: Option<usize>,
    pub model_path: Option<String>,
    pub model_alias: Option<String>,
    pub jinja_enabled: Option<bool>,
    pub supports_tools: Option<bool>,
    pub models: Vec<DiscoveredModel>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

impl LlamacppProbe {
    /// Primary model identifier reported by `/v1/models`, falling back to
    /// `/props` `model_alias` or the basename of `model_path`.
    pub fn primary_model_id(&self) -> Option<String> {
        if let Some(first) = self.models.first() {
            return Some(first.id.clone());
        }
        if let Some(ref alias) = self.model_alias {
            return Some(alias.clone());
        }
        self.model_path.as_deref().and_then(|p| {
            Path::new(p)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
        })
    }
}

/// Combined concurrent discovery result across Ollama and `llama-server`.
#[derive(Debug, Clone)]
pub struct LocalDiscovery {
    pub ollama: OllamaProbe,
    pub llamacpp: LlamacppProbe,
}

/// Probe a local or remote Ollama instance (`GET /api/tags` + concurrent `POST /api/show`).
pub async fn probe_ollama(base_url: &str, api_key: Option<&str>) -> OllamaProbe {
    let base = ollama_base_url(base_url);
    let tags_endpoint = format!("{base}/api/tags");
    let headers = bearer_headers(api_key);

    let discovered = match catalog::discover_models_at(
        Provider::Ollama,
        &tags_endpoint,
        &headers,
        api_key,
        2,
    )
    .await
    {
        Ok(models) => models,
        Err(e) => {
            return OllamaProbe {
                base_url: base,
                endpoint: tags_endpoint,
                reachable: false,
                models: Vec::new(),
                error: Some(e.to_string()),
            };
        }
    };

    let client = Client::builder().timeout(Duration::from_secs(2)).build().ok();

    let mut models = Vec::with_capacity(discovered.len());
    if let Some(ref client) = client {
        let inspect_count = discovered.len().min(MAX_CONCURRENT_OLLAMA_SHOW);
        let futs = discovered[..inspect_count].iter().map(|tag| {
            let base = base.clone();
            async move {
                match inspect_ollama_model_with_client(client, &base, &tag.id, api_key).await {
                    Ok(mut info) => {
                        info.size_bytes = tag.size_bytes;
                        if info.family.is_none() {
                            info.family = tag.owned_by.clone();
                        }
                        info
                    }
                    Err(_) => OllamaModelInfo::from_tag(tag),
                }
            }
        });
        models.extend(join_all(futs).await);
        for extra in &discovered[inspect_count..] {
            models.push(OllamaModelInfo::from_tag(extra));
        }
    } else {
        models.extend(discovered.iter().map(OllamaModelInfo::from_tag));
    }

    OllamaProbe {
        base_url: base,
        endpoint: tags_endpoint,
        reachable: true,
        models,
        error: None,
    }
}

/// Probe a local or remote `llama-server` instance (`/health`, `/props`, `/v1/models`).
pub async fn probe_llamacpp(base_url: &str, api_key: Option<&str>) -> LlamacppProbe {
    let base = llamacpp_base_url(base_url);
    let chat_endpoint = format!("{base}/v1/chat/completions");
    let health_url = format!("{base}/health");
    let props_url = format!("{base}/props");
    let models_url = format!("{base}/v1/models");
    let headers = bearer_headers(api_key);

    let client = match Client::builder().timeout(Duration::from_secs(2)).build() {
        Ok(c) => c,
        Err(e) => {
            return LlamacppProbe {
                base_url: base,
                chat_endpoint,
                reachable: false,
                health: LlamacppHealth::Offline,
                n_ctx: None,
                total_slots: None,
                model_path: None,
                model_alias: None,
                jinja_enabled: None,
                supports_tools: None,
                models: Vec::new(),
                warnings: Vec::new(),
                error: Some(e.to_string()),
            };
        }
    };

    let health = match attach_bearer(client.get(&health_url), api_key).send().await {
        Ok(resp) => {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            classify_llamacpp_health(status, &text)
        }
        Err(e) => {
            return LlamacppProbe {
                base_url: base,
                chat_endpoint,
                reachable: false,
                health: LlamacppHealth::Offline,
                n_ctx: None,
                total_slots: None,
                model_path: None,
                model_alias: None,
                jinja_enabled: None,
                supports_tools: None,
                models: Vec::new(),
                warnings: Vec::new(),
                error: Some(crate::security::redact(&e.to_string(), api_key)),
            };
        }
    };

    let props_fut = async {
        match attach_bearer(client.get(&props_url), api_key).send().await {
            Ok(r) if r.status().is_success() => r
                .json::<Value>()
                .await
                .ok()
                .map(|v| parse_llamacpp_props(&v))
                .unwrap_or_default(),
            _ => LlamacppProps::default(),
        }
    };
    let models_fut = async {
        catalog::discover_models_at(Provider::Llamacpp, &models_url, &headers, api_key, 2)
            .await
            .unwrap_or_default()
    };

    let (props, models) = tokio::join!(props_fut, models_fut);

    let mut warnings = Vec::new();
    if let LlamacppHealth::Loading(ref detail) = health {
        warnings.push(format!(
            "llama-server is still loading its model ({detail}); wait until /health returns ok."
        ));
    }
    if props.jinja_enabled == Some(false) || props.supports_tools == Some(false) {
        let model_hint = props
            .model_path
            .as_deref()
            .or_else(|| models.first().map(|m| m.id.as_str()))
            .unwrap_or("<model.gguf>");
        warnings.push(format_missing_jinja_diagnostic(
            model_hint,
            props.n_ctx,
            None,
            Some("/props reports Jinja/tool-calling disabled"),
        ));
    }

    LlamacppProbe {
        base_url: base,
        chat_endpoint,
        reachable: true,
        health,
        n_ctx: props.n_ctx,
        total_slots: props.total_slots,
        model_path: props.model_path,
        model_alias: props.model_alias,
        jinja_enabled: props.jinja_enabled,
        supports_tools: props.supports_tools,
        models,
        warnings,
        error: None,
    }
}

fn classify_llamacpp_health(status: reqwest::StatusCode, body: &str) -> LlamacppHealth {
    let parsed = serde_json::from_str::<Value>(body).ok();
    let status_field = parsed
        .as_ref()
        .and_then(|v| v.get("status"))
        .and_then(|v| v.as_str());
    let error_msg = parsed
        .as_ref()
        .and_then(|v| v.get("error"))
        .and_then(|e| e.get("message").and_then(|m| m.as_str()).or_else(|| e.as_str()));

    let detail = status_field
        .or(error_msg)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let lower_body = detail.unwrap_or(body).to_ascii_lowercase();

    if status == reqwest::StatusCode::SERVICE_UNAVAILABLE || lower_body.contains("loading") {
        return LlamacppHealth::Loading(
            detail
                .unwrap_or("loading model")
                .to_string(),
        );
    }
    if status.is_success() {
        return LlamacppHealth::Ok;
    }
    LlamacppHealth::Unhealthy(
        detail
            .map(|d| format!("{status}: {d}"))
            .unwrap_or_else(|| status.to_string()),
    )
}

/// Concurrently probe both Ollama and `llama-server` using `tokio::join!`.
pub async fn probe_all_local(ollama_base: &str, llamacpp_base: &str) -> LocalDiscovery {
    let (ollama, llamacpp) = tokio::join!(
        probe_ollama(ollama_base, None),
        probe_llamacpp(llamacpp_base, None)
    );
    LocalDiscovery { ollama, llamacpp }
}

// ---------------------------------------------------------------------------
// Status formatting
// ---------------------------------------------------------------------------

/// Format a human-readable status report for Ollama (including tool support,
/// max context, recommended compact threshold, and actionable warnings).
pub fn format_ollama_probe(probe: &OllamaProbe, requested_num_ctx: usize) -> String {
    let mut out = String::new();
    let safe_endpoint = redact_url_for_debug(&probe.endpoint);
    if probe.reachable {
        let _ = writeln!(out, "Ollama: reachable ({safe_endpoint})");
        if probe.models.is_empty() {
            out.push_str(
                "  Installed models: none (pull one with `ollama pull qwen2.5-coder:7b`)\n",
            );
        } else {
            let _ = writeln!(out, "  Installed models ({}):", probe.models.len());
            for m in probe.models.iter().take(15) {
                let mut meta = Vec::new();
                if let Some(bytes) = m.size_bytes {
                    meta.push(format!("{:.1} GB", bytes as f64 / 1_000_000_000.0));
                }
                if let Some(ref params) = m.parameter_size {
                    meta.push(params.clone());
                }
                if let Some(max_ctx) = m.max_context_length {
                    meta.push(format!("max_ctx={max_ctx}"));
                }
                match m.supports_tools {
                    Some(true) => meta.push("tools=yes".to_string()),
                    Some(false) => meta.push("tools=NO".to_string()),
                    None => meta.push("tools=unknown".to_string()),
                }
                if m.supports_reasoning {
                    meta.push("reasoning".to_string());
                }
                let eff_ctx = effective_ollama_ctx(requested_num_ctx, Some(m));
                meta.push(format!("compact~{}", compact_threshold_for_n_ctx(eff_ctx)));

                if meta.is_empty() {
                    let _ = writeln!(out, "    - {}", m.name);
                } else {
                    let _ = writeln!(out, "    - {:<28} ({})", m.name, meta.join(", "));
                }

                for warning in ollama_model_warnings(m, requested_num_ctx) {
                    let _ = writeln!(out, "      ! {warning}");
                }
            }
            if probe.models.len() > 15 {
                let _ = writeln!(out, "    ... and {} more", probe.models.len() - 15);
            }
            if let Some(first) = probe
                .models
                .iter()
                .find(|m| m.supports_tools != Some(false))
                .or_else(|| probe.models.first())
            {
                let eff_ctx = effective_ollama_ctx(requested_num_ctx, Some(first));
                let _ = write!(
                    out,
                    "  Use now: /model ollama:{}  or  cricket --provider ollama --model {} --num-ctx {}",
                    first.name, first.name, eff_ctx
                );
            }
        }
    } else {
        let _ = writeln!(out, "Ollama: not reachable ({safe_endpoint})");
        if let Some(ref err) = probe.error {
            log::debug!("Ollama probe error: {err}");
        }
        out.push_str(
            "  Start with `ollama serve` and pull a tool-capable coding model (e.g. `ollama pull qwen2.5-coder:7b`).",
        );
    }
    out.trim_end().to_string()
}

/// Format a human-readable status report for `llama-server` (health, real
/// `n_ctx`, active models, `--jinja` / tool status, recommended compact
/// threshold, and launch command tips).
pub fn format_llamacpp_probe(probe: &LlamacppProbe) -> String {
    let mut out = String::new();
    let safe_base = redact_url_for_debug(&probe.base_url);
    if probe.reachable {
        let _ = writeln!(
            out,
            "llama.cpp (llama-server): reachable ({safe_base}, health: {})",
            probe.health.label()
        );
        if let Some(n_ctx) = probe.n_ctx {
            let slots_note = probe
                .total_slots
                .map(|s| format!(", slots: {s}"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  Context window (n_ctx): {} tokens{} (recommended compact threshold: {})",
                n_ctx,
                slots_note,
                compact_threshold_for_n_ctx(n_ctx)
            );
        }
        if let Some(ref path) = probe.model_path {
            let _ = writeln!(out, "  Loaded model path: {path}");
        }
        let tools_status = match (probe.jinja_enabled, probe.supports_tools) {
            (Some(true), Some(false)) => {
                "DISABLED (--jinja enabled, but model template does not support tool calling)"
            }
            (Some(false), _) | (_, Some(false)) => {
                "DISABLED (restart with --jinja for tool calling)"
            }
            (Some(true), _) | (_, Some(true)) => "enabled (--jinja / tools supported)",
            (None, None) => {
                "not reported by /props (ensure llama-server was launched with --jinja)"
            }
        };
        let _ = writeln!(out, "  Tool calling / Jinja: {tools_status}");

        if probe.models.is_empty() {
            if let Some(id) = probe.primary_model_id() {
                let _ = writeln!(out, "  Active model: {id}");
            } else {
                out.push_str("  Active models: none reported via /v1/models\n");
            }
        } else {
            let _ = writeln!(out, "  Active models ({}):", probe.models.len());
            for m in probe.models.iter().take(10) {
                let _ = writeln!(out, "    - {}", m.id);
            }
        }

        for w in &probe.warnings {
            let _ = writeln!(out, "  ! {w}");
        }

        if let Some(first) = probe.primary_model_id() {
            let is_default = probe.base_url == DEFAULT_LLAMACPP_BASE_URL;
            if is_default {
                let _ = write!(
                    out,
                    "  Use now: /model llamacpp:{first}  or  cricket --provider llamacpp --model {first}"
                );
            } else {
                let _ = write!(
                    out,
                    "  Use now: /model llamacpp:{first}  or  cricket --provider llamacpp --api-url {}/v1 --model {first}",
                    safe_base
                );
            }
        }
    } else {
        let _ = writeln!(
            out,
            "llama.cpp (llama-server): not reachable ({safe_base})"
        );
        if let Some(ref err) = probe.error {
            log::debug!("llama.cpp probe error: {err}");
        }
        out.push_str(
            "  Start with `llama-server --jinja --ctx-size 16384 -m <model.gguf> --port 8080`.",
        );
    }
    out.trim_end().to_string()
}

/// Format combined concurrent discovery status across Ollama and `llama-server`.
pub fn format_local_status(discovery: &LocalDiscovery, requested_num_ctx: usize) -> String {
    format!(
        "{}\n\n{}",
        format_ollama_probe(&discovery.ollama, requested_num_ctx),
        format_llamacpp_probe(&discovery.llamacpp)
    )
}

// ---------------------------------------------------------------------------
// Interactive discovery wizard & persistence
// ---------------------------------------------------------------------------

/// One selectable local or self-hosted remote server/model entry built from
/// live probe results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalChoice {
    pub provider: Provider,
    pub catalog_provider: CatalogProvider,
    pub model: String,
    pub api_url: Option<String>,
    pub num_ctx: usize,
    pub compact_threshold: usize,
    pub supports_tools: Option<bool>,
    pub warnings: Vec<String>,
    pub summary_line: String,
    /// Optional saved endpoint name (`[endpoints.<name>]`) for remote/SSH GPUs.
    pub endpoint_name: Option<String>,
}

/// Completed interactive local wizard selection.
#[derive(Debug, Clone)]
pub struct LocalSelection {
    pub target: ModelTarget,
    pub warnings: Vec<String>,
    pub persist_to_config: bool,
}

/// Build the selectable menu entries from live Ollama and/or `llama-server`
/// probes.
pub fn build_local_choices(
    ollama: Option<&OllamaProbe>,
    llamacpp: Option<&LlamacppProbe>,
    default_num_ctx: usize,
) -> Vec<LocalChoice> {
    let base_num_ctx = if default_num_ctx > 0 {
        default_num_ctx
    } else {
        DEFAULT_OLLAMA_NUM_CTX
    };
    let mut choices = Vec::new();

    if let Some(ol) = ollama {
        if ol.reachable {
            let api_url = if ol.base_url == DEFAULT_OLLAMA_BASE_URL
                || ol.base_url == "http://localhost:11434"
            {
                None
            } else {
                Some(format!("{}/api/chat", ol.base_url))
            };
            for m in &ol.models {
                let eff_ctx = effective_ollama_ctx(base_num_ctx, Some(m));
                let compact = compact_threshold_for_n_ctx(eff_ctx);
                let warnings = ollama_model_warnings(m, base_num_ctx);
                let tool_tag = match m.supports_tools {
                    Some(true) => "tools",
                    Some(false) => "NO tools",
                    None => "tools?",
                };
                let summary_line = format!(
                    "ollama    {} (num_ctx={}, compact={}, {})",
                    m.name, eff_ctx, compact, tool_tag
                );
                choices.push(LocalChoice {
                    provider: Provider::Ollama,
                    catalog_provider: CatalogProvider::Ollama,
                    model: m.name.clone(),
                    api_url: api_url.clone(),
                    num_ctx: eff_ctx,
                    compact_threshold: compact,
                    supports_tools: m.supports_tools,
                    warnings,
                    summary_line,
                    endpoint_name: None,
                });
            }
        }
    }

    if let Some(lc) = llamacpp {
        if lc.reachable {
            let api_url = if lc.base_url == DEFAULT_LLAMACPP_BASE_URL
                || lc.base_url == "http://localhost:8080"
            {
                None
            } else {
                Some(lc.chat_endpoint.clone())
            };
            let n_ctx = lc.n_ctx.unwrap_or(base_num_ctx);
            let compact = compact_threshold_for_n_ctx(n_ctx);
            let tool_tag = match (lc.jinja_enabled, lc.supports_tools) {
                (Some(true), Some(false)) => "NO tools",
                (Some(false), _) | (_, Some(false)) => "NO --jinja",
                (Some(true), _) | (_, Some(true)) => "jinja/tools",
                (None, None) => "check --jinja",
            };

            let model_ids: Vec<String> = if !lc.models.is_empty() {
                lc.models.iter().map(|m| m.id.clone()).collect()
            } else {
                lc.primary_model_id().into_iter().collect()
            };

            for model_id in model_ids {
                let summary_line = format!(
                    "llamacpp  {} (n_ctx={}, compact={}, {})",
                    model_id, n_ctx, compact, tool_tag
                );
                choices.push(LocalChoice {
                    provider: Provider::Llamacpp,
                    catalog_provider: CatalogProvider::Llamacpp,
                    model: model_id,
                    api_url: api_url.clone(),
                    num_ctx: n_ctx,
                    compact_threshold: compact,
                    supports_tools: lc.supports_tools,
                    warnings: lc.warnings.clone(),
                    summary_line,
                    endpoint_name: None,
                });
            }
        }
    }

    choices
}

/// Convert a [`LocalChoice`] into a [`ModelTarget`] suitable for
/// `Agent::switch_model` or config persistence.
pub fn choice_to_model_target(choice: &LocalChoice) -> ModelTarget {
    let preset = catalog::find_preset_for_provider(choice.catalog_provider, &choice.model);
    ModelTarget {
        provider: choice.provider,
        catalog_provider: choice.catalog_provider,
        model: choice.model.clone(),
        api_url: choice.api_url.clone(),
        light_model: preset.and_then(|p| p.recommended_light_model.map(str::to_string)),
        compact_threshold: Some(choice.compact_threshold),
        num_ctx: Some(choice.num_ctx),
        preset,
        endpoint_name: choice.endpoint_name.clone(),
    }
}

/// Interactive TTY selector over discovered local models.
/// Returns `Ok(None)` if the user cancels (empty input / `q`).
pub async fn prompt_local_selection(choices: &[LocalChoice]) -> Result<Option<LocalSelection>> {
    if choices.is_empty() {
        return Ok(None);
    }

    println!("\nDiscovered local models:");
    for (idx, choice) in choices.iter().enumerate() {
        println!("  {}) {}", idx + 1, choice.summary_line);
    }

    let raw = crate::auth::prompt_tty_line(&format!(
        "Select a local model [1-{}, Enter to cancel]: ",
        choices.len()
    ))
    .await?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("q") || trimmed.eq_ignore_ascii_case("quit")
    {
        return Ok(None);
    }

    let index: usize = trimmed
        .parse::<usize>()
        .ok()
        .filter(|&n| n >= 1 && n <= choices.len())
        .ok_or_else(|| {
            anyhow::anyhow!("Invalid selection '{trimmed}' (expected 1-{})", choices.len())
        })?;
    let chosen = &choices[index - 1];

    let persist_raw = crate::auth::prompt_tty_line(
        "Save this selection as default in ~/.cricket/config.toml (0o600)? [y/N] ",
    )
    .await?;
    let persist_to_config = matches!(
        persist_raw.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    );

    Ok(Some(LocalSelection {
        target: choice_to_model_target(chosen),
        warnings: chosen.warnings.clone(),
        persist_to_config,
    }))
}

/// Persist a [`LocalSelection`] atomically into `$CRICKET_HOME/config.toml` (`0o600`).
pub fn persist_local_selection(selection: &LocalSelection) -> Result<PathBuf> {
    persist_local_selection_in(&crate::session::cricket_home(), selection)
}

/// Persist a [`LocalSelection`] atomically into `<dir>/config.toml` (`0o600`).
/// Preserves any existing explicit `compact_threshold` pin in `config.toml`
/// while leaving unpinned configs unpinned so future `n_ctx` changes continue
/// to auto-scale automatically.
pub fn persist_local_selection_in(dir: &Path, selection: &LocalSelection) -> Result<PathBuf> {
    let mut cfg = config::load_user_config_from(dir)?;
    cfg.provider = Some(selection.target.catalog_provider.as_str().to_string());
    cfg.model = Some(selection.target.model.clone());
    cfg.light_model = selection.target.light_model.clone();
    cfg.api_url = selection.target.api_url.clone();
    cfg.num_ctx = selection.target.num_ctx;
    config::save_user_config_in(dir, &cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn url_normalization_handles_all_local_endpoint_shapes() {
        assert_eq!(
            ollama_base_url("http://127.0.0.1:11434/api/chat"),
            "http://127.0.0.1:11434"
        );
        assert_eq!(
            ollama_base_url("http://localhost:11434/api/tags/"),
            "http://localhost:11434"
        );
        assert_eq!(
            ollama_base_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434"
        );
        assert_eq!(
            llamacpp_base_url("http://127.0.0.1:8080/v1/chat/completions"),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            llamacpp_base_url("http://127.0.0.1:8080/v1/"),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            llamacpp_base_url("http://127.0.0.1:8080"),
            "http://127.0.0.1:8080"
        );
    }

    #[test]
    fn compact_threshold_auto_scales_across_slot_sizes() {
        assert_eq!(compact_threshold_for_n_ctx(0), 6_000);
        assert_eq!(compact_threshold_for_n_ctx(2_048), 1_024);
        assert_eq!(compact_threshold_for_n_ctx(4_096), 2_048);
        assert_eq!(compact_threshold_for_n_ctx(8_192), 4_000);
        assert_eq!(compact_threshold_for_n_ctx(16_384), 4_096);
        assert_eq!(compact_threshold_for_n_ctx(32_768), 8_192);
        assert_eq!(compact_threshold_for_n_ctx(65_536), 16_384);
        assert_eq!(compact_threshold_for_n_ctx(262_144), 32_000);
    }

    #[test]
    fn parse_ollama_show_detects_capabilities_template_context_and_parameters() {
        // Model with explicit `capabilities: ["completion", "tools", "thinking"]` + model_info context.
        let with_caps = json!({
            "capabilities": ["completion", "tools", "thinking"],
            "parameters": "temperature 0.2\nnum_ctx 8192",
            "details": {
                "family": "qwen3",
                "parameter_size": "8.2B",
                "quantization_level": "Q4_K_M"
            },
            "model_info": {
                "general.architecture": "qwen3",
                "qwen3.context_length": 40960
            }
        });
        let info = parse_ollama_show_response("qwen3:8b", &with_caps);
        assert_eq!(info.supports_tools, Some(true));
        assert!(info.supports_reasoning);
        assert_eq!(info.max_context_length, Some(40_960));
        assert_eq!(info.configured_num_ctx, Some(8_192));
        assert_eq!(info.parameter_size.as_deref(), Some("8.2B"));
        assert!(ollama_model_warnings(&info, 16_384).is_empty());

        // Older Ollama model with no `capabilities` array, but `.Tools` in Go template.
        let with_template = json!({
            "template": "{{- if .Tools }}<tools>{{ range .Tools }}{{ . }}{{ end }}</tools>{{- end }}",
            "model_info": {
                "qwen2.context_length": 32768
            }
        });
        let info_tpl = parse_ollama_show_response("qwen2.5-coder:7b", &with_template);
        assert_eq!(info_tpl.supports_tools, Some(true));
        assert_eq!(info_tpl.max_context_length, Some(32_768));

        // Model without tools capability and without `.Tools` in template, plus small context.
        let no_tools = json!({
            "capabilities": ["completion"],
            "template": "{{ .System }}\n{{ .Prompt }}",
            "model_info": {
                "general.architecture": "llama",
                "llama.context_length": 8192
            }
        });
        let info_no = parse_ollama_show_response("tiny-chat:1b", &no_tools);
        assert_eq!(info_no.supports_tools, Some(false));
        assert_eq!(info_no.max_context_length, Some(8_192));

        let warnings = ollama_model_warnings(&info_no, 16_384);
        assert_eq!(warnings.len(), 2, "expected tool + context warnings: {warnings:?}");
        assert!(warnings[0].contains("does not advertise tool-calling"));
        assert!(warnings[1].contains("--num-ctx 8192"));
        assert_eq!(effective_ollama_ctx(16_384, Some(&info_no)), 8_192);
    }

    #[tokio::test]
    async fn inspect_ollama_model_posts_to_api_show() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(body_partial_json(json!({ "model": "qwen2.5-coder:7b" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "capabilities": ["completion", "tools"],
                "template": "{{- if .Tools }}...{{- end }}",
                "model_info": { "qwen2.context_length": 32768 },
                "parameters": "num_ctx 16384"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let info = inspect_ollama_model(
            &format!("{}/api/chat", server.uri()),
            "qwen2.5-coder:7b",
            None,
            5,
        )
        .await
        .unwrap();
        assert_eq!(info.supports_tools, Some(true));
        assert_eq!(info.max_context_length, Some(32_768));
        assert_eq!(info.configured_num_ctx, Some(16_384));
    }

    #[tokio::test]
    async fn probe_llamacpp_handles_healthy_missing_jinja_loading_and_offline() {
        // 1. Healthy server with n_ctx + chat_template_caps.supports_tools = false (missing --jinja)
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "status": "ok" })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "default_generation_settings": { "n_ctx": 32768 },
                "total_slots": 2,
                "model_path": "/models/qwen2.5-coder-7b-q4_k_m.gguf",
                "jinja": false,
                "chat_template_caps": { "supports_tool_calls": false }
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "id": "qwen2.5-coder-7b-q4_k_m.gguf" }]
            })))
            .mount(&server)
            .await;

        let probe = probe_llamacpp(&server.uri(), None).await;
        assert!(probe.reachable);
        assert_eq!(probe.health, LlamacppHealth::Ok);
        assert_eq!(probe.n_ctx, Some(32_768));
        assert_eq!(probe.total_slots, Some(2));
        assert_eq!(probe.jinja_enabled, Some(false));
        assert_eq!(probe.supports_tools, Some(false));
        assert_eq!(probe.models.len(), 1);
        assert!(
            probe
                .warnings
                .iter()
                .any(|w| w.contains("llama-server --jinja --ctx-size 32768 -m /models/qwen2.5-coder-7b-q4_k_m.gguf")),
            "expected actionable --jinja warning, got: {:?}",
            probe.warnings
        );
        let formatted = format_llamacpp_probe(&probe);
        assert!(formatted.contains("32768"));
        assert!(formatted.contains("8192")); // compact_threshold_for_n_ctx(32768)
        assert!(formatted.contains("--jinja"));

        // 2. Loading server (HTTP 503)
        let loading_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(503).set_body_json(json!({
                "error": { "code": 503, "message": "Loading model", "type": "unavailable_error" }
            })))
            .mount(&loading_server)
            .await;
        let loading = probe_llamacpp(&loading_server.uri(), None).await;
        assert!(loading.reachable);
        assert!(
            matches!(loading.health, LlamacppHealth::Loading(ref m) if m.contains("Loading model")),
            "expected Loading state, got {:?}",
            loading.health
        );
        assert!(loading.warnings.iter().any(|w| w.contains("loading")));

        // 3. Offline server (unused loopback port)
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);
        let offline = probe_llamacpp(&format!("http://127.0.0.1:{closed_port}"), None).await;
        assert!(!offline.reachable);
        assert_eq!(offline.health, LlamacppHealth::Offline);
        let offline_text = format_llamacpp_probe(&offline);
        assert!(offline_text.contains("not reachable"));
        assert!(offline_text.contains("llama-server --jinja --ctx-size 16384"));
    }

    #[tokio::test]
    async fn concurrent_discovery_probes_ollama_and_llamacpp_together() {
        let ollama_server = MockServer::start().await;
        let llama_server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    { "name": "qwen2.5-coder:7b", "size": 4_700_000_000u64, "details": { "family": "qwen2" } },
                    { "name": "tiny-chat:1b", "size": 900_000_000u64, "details": { "family": "llama" } }
                ]
            })))
            .mount(&ollama_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(body_partial_json(json!({ "model": "qwen2.5-coder:7b" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "capabilities": ["completion", "tools"],
                "model_info": { "qwen2.context_length": 32768 }
            })))
            .mount(&ollama_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(body_partial_json(json!({ "model": "tiny-chat:1b" })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "capabilities": ["completion"],
                "template": "{{ .Prompt }}",
                "model_info": { "llama.context_length": 4096 }
            })))
            .mount(&ollama_server)
            .await;

        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "status": "ok" })))
            .mount(&llama_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "default_generation_settings": { "n_ctx": 16384 },
                "jinja": true
            })))
            .mount(&llama_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "id": "devstral-small.gguf" }]
            })))
            .mount(&llama_server)
            .await;

        let discovery = probe_all_local(&ollama_server.uri(), &llama_server.uri()).await;
        assert!(discovery.ollama.reachable);
        assert_eq!(discovery.ollama.models.len(), 2);
        let qwen = discovery
            .ollama
            .models
            .iter()
            .find(|m| m.name == "qwen2.5-coder:7b")
            .unwrap();
        assert_eq!(qwen.supports_tools, Some(true));
        assert_eq!(qwen.max_context_length, Some(32_768));

        let tiny = discovery
            .ollama
            .models
            .iter()
            .find(|m| m.name == "tiny-chat:1b")
            .unwrap();
        assert_eq!(tiny.supports_tools, Some(false));
        assert_eq!(tiny.max_context_length, Some(4_096));

        assert!(discovery.llamacpp.reachable);
        assert_eq!(discovery.llamacpp.n_ctx, Some(16_384));
        assert_eq!(discovery.llamacpp.jinja_enabled, Some(true));
        assert_eq!(
            discovery.llamacpp.primary_model_id().as_deref(),
            Some("devstral-small.gguf")
        );

        let choices = build_local_choices(
            Some(&discovery.ollama),
            Some(&discovery.llamacpp),
            DEFAULT_OLLAMA_NUM_CTX,
        );
        assert_eq!(choices.len(), 3);
        let tiny_choice = choices
            .iter()
            .find(|c| c.model == "tiny-chat:1b")
            .unwrap();
        assert_eq!(tiny_choice.num_ctx, 4_096);
        assert!(
            tiny_choice
                .warnings
                .iter()
                .any(|w| w.contains("--num-ctx 4096")),
            "build_local_choices must warn when requested num_ctx exceeds max_context_length: {:?}",
            tiny_choice.warnings
        );
        let llama_choice = choices
            .iter()
            .find(|c| c.provider == Provider::Llamacpp)
            .unwrap();
        assert_eq!(llama_choice.num_ctx, 16_384);
        assert_eq!(llama_choice.compact_threshold, 4_096);

        let target = choice_to_model_target(llama_choice);
        assert_eq!(target.provider, Provider::Llamacpp);
        assert_eq!(target.model, "devstral-small.gguf");
        assert_eq!(target.compact_threshold, Some(4_096));

        // Verify config.toml persistence writes 0o600 and preserves unpinned compact_threshold.
        let tmp = tempfile::tempdir().unwrap();
        let selection = LocalSelection {
            target,
            warnings: Vec::new(),
            persist_to_config: true,
        };
        let saved = persist_local_selection_in(tmp.path(), &selection).unwrap();
        let loaded = config::load_user_config_from(tmp.path()).unwrap();
        assert_eq!(saved, tmp.path().join("config.toml"));
        assert_eq!(loaded.provider.as_deref(), Some("llamacpp"));
        assert_eq!(loaded.model.as_deref(), Some("devstral-small.gguf"));
        assert_eq!(loaded.num_ctx, Some(16_384));
        assert_eq!(loaded.compact_threshold, None);

        let status = format_local_status(&discovery, DEFAULT_OLLAMA_NUM_CTX);
        assert!(status.contains("tools=yes"));
        assert!(status.contains("tools=NO"));
        assert!(status.contains("devstral-small.gguf"));
    }

    #[test]
    fn format_llamacpp_probe_and_choices_report_disabled_when_jinja_true_but_tools_false() {
        let probe = LlamacppProbe {
            base_url: DEFAULT_LLAMACPP_BASE_URL.to_string(),
            chat_endpoint: format!("{DEFAULT_LLAMACPP_BASE_URL}/v1/chat/completions"),
            reachable: true,
            health: LlamacppHealth::Ok,
            n_ctx: Some(16_384),
            total_slots: Some(1),
            model_path: Some("/models/plain.gguf".to_string()),
            model_alias: Some("plain".to_string()),
            jinja_enabled: Some(true),
            supports_tools: Some(false),
            models: vec![DiscoveredModel {
                id: "plain".to_string(),
                owned_by: Some("llamacpp".to_string()),
                context_window: Some(16_384),
                size_bytes: None,
            }],
            warnings: Vec::new(),
            error: None,
        };

        let formatted = format_llamacpp_probe(&probe);
        assert!(
            formatted.contains("DISABLED (--jinja enabled, but model template does not support tool calling)"),
            "expected explicit DISABLED status, got:\n{formatted}"
        );
        assert!(
            !formatted.contains("enabled (--jinja / tools supported)"),
            "must not report tools enabled when supports_tools is false:\n{formatted}"
        );

        let choices = build_local_choices(None, Some(&probe), DEFAULT_OLLAMA_NUM_CTX);
        assert_eq!(choices.len(), 1);
        assert!(
            choices[0].summary_line.contains("NO tools"),
            "expected NO tools tag, got: {}",
            choices[0].summary_line
        );
        assert!(
            !choices[0].summary_line.contains("jinja/tools"),
            "must not tag jinja/tools when supports_tools is false: {}",
            choices[0].summary_line
        );
    }

    #[tokio::test]
    async fn ollama_and_llamacpp_probes_send_bearer_auth_when_provided() {
        // Auth-gated Ollama
        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .and(header("authorization", "Bearer ollama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [{ "name": "qwen2.5-coder:7b" }]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .and(header("authorization", "Bearer ollama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "capabilities": ["completion", "tools"],
                "model_info": { "qwen2.context_length": 32768 }
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&ollama)
            .await;

        assert!(inspect_ollama_model(&ollama.uri(), "qwen2.5-coder:7b", None, 2)
            .await
            .is_err());
        let info = inspect_ollama_model(&ollama.uri(), "qwen2.5-coder:7b", Some("ollama-secret"), 2)
            .await
            .unwrap();
        assert_eq!(info.max_context_length, Some(32_768));
        assert_eq!(info.supports_tools, Some(true));

        let unauth_ol = probe_ollama(&ollama.uri(), None).await;
        assert!(!unauth_ol.reachable);
        let auth_ol = probe_ollama(&ollama.uri(), Some("ollama-secret")).await;
        assert!(auth_ol.reachable);
        assert_eq!(auth_ol.models.len(), 1);
        assert_eq!(auth_ol.models[0].max_context_length, Some(32_768));

        // Auth-gated llama-server
        let llama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .and(header("authorization", "Bearer llama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "status": "ok" })))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .and(header("authorization", "Bearer llama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "default_generation_settings": { "n_ctx": 65536 },
                "jinja": true
            })))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer llama-secret"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "id": "qwen3-coder.gguf" }]
            })))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&llama)
            .await;

        let unauth_lc = probe_llamacpp(&llama.uri(), None).await;
        assert!(matches!(unauth_lc.health, LlamacppHealth::Unhealthy(_)));
        assert_eq!(unauth_lc.n_ctx, None);
        assert!(unauth_lc.models.is_empty());

        let auth_lc = probe_llamacpp(&llama.uri(), Some("llama-secret")).await;
        assert!(auth_lc.reachable);
        assert_eq!(auth_lc.health, LlamacppHealth::Ok);
        assert_eq!(auth_lc.n_ctx, Some(65_536));
        assert_eq!(auth_lc.models.len(), 1);
        assert_eq!(auth_lc.models[0].id, "qwen3-coder.gguf");
    }
}
