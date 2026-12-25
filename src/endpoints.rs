//! Self-hosted & remote GPU endpoint management:
//!
//! - Named `[endpoints.<name>]` profiles in `$CRICKET_HOME/config.toml` (never
//!   loaded from target repositories).
//! - URL-first auto-probing (`llama-server`, Ollama, and OpenAI-compatible
//!   servers such as vLLM, SGLang, LM Studio, `llama-swap`, and Tailscale
//!   Aperture) with `401`/`403` bearer-auth detection.
//! - Optional zero-dependency Tailscale peer discovery (`tailscale status --json`)
//!   when explicitly requested.
//! - Optional ephemeral `ssh -N -L` tunnel guard for SSH-only GPU servers,
//!   reusing process-group cleanup on drop while keeping `--sandbox` child
//!   tools network-unshared.

use anyhow::{bail, Context, Result};
use futures_util::future::join_all;
use reqwest::{Client, StatusCode};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::auth::{self, AuthMethod, AuthStore};
use crate::catalog::{self, DiscoveredModel, ModelTarget};
use crate::config::{
    self, endpoint_auth_key, normalize_endpoint_chat_url, redact_url_for_debug,
    resolve_endpoint_api_key_with_source, validate_endpoint_name, EndpointProfile, Provider,
};
use crate::llm::providers::DEFAULT_OLLAMA_NUM_CTX;
use crate::local::{self, compact_threshold_for_n_ctx, LocalChoice};

/// Default timeout (seconds) for remote self-hosted GPU probe requests.
pub const DEFAULT_PROBE_TIMEOUT_SECS: u64 = 3;

/// Fingerprint of a probed self-hosted or remote GPU server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectedBackend {
    Llamacpp,
    Ollama,
    OpenAiCompatible { server_hint: Option<String> },
}

impl DetectedBackend {
    pub fn provider(&self) -> Provider {
        match self {
            DetectedBackend::Llamacpp => Provider::Llamacpp,
            DetectedBackend::Ollama => Provider::Ollama,
            DetectedBackend::OpenAiCompatible { .. } => Provider::Openai,
        }
    }

    pub fn config_provider_str(&self) -> &'static str {
        match self {
            DetectedBackend::Llamacpp => "llamacpp",
            DetectedBackend::Ollama => "ollama",
            DetectedBackend::OpenAiCompatible { .. } => "openai",
        }
    }

    pub fn display_label(&self) -> String {
        match self {
            DetectedBackend::Llamacpp => "llama.cpp (llama-server)".to_string(),
            DetectedBackend::Ollama => "Ollama".to_string(),
            DetectedBackend::OpenAiCompatible {
                server_hint: Some(hint),
            } => format!("OpenAI-compatible ({hint})"),
            DetectedBackend::OpenAiCompatible { server_hint: None } => {
                "OpenAI-compatible".to_string()
            }
        }
    }
}

/// Result of fingerprinting a single self-hosted URL.
#[derive(Debug, Clone)]
pub struct RemoteProbe {
    pub base_url: String,
    pub reachable: bool,
    pub auth_required: bool,
    pub backend: Option<DetectedBackend>,
    pub models: Vec<DiscoveredModel>,
    pub n_ctx: Option<usize>,
    pub supports_tools: Option<bool>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

impl RemoteProbe {
    pub fn primary_model_id(&self) -> Option<String> {
        self.models.first().map(|m| m.id.clone())
    }

    pub fn chat_api_url(&self) -> Option<String> {
        let backend = self.backend.as_ref()?;
        Some(normalize_endpoint_chat_url(
            backend.provider(),
            &self.base_url,
        ))
    }
}

/// Strip known chat/models/health path suffixes to recover a server's base URL.
pub fn normalize_remote_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    for suffix in [
        "/v1/chat/completions",
        "/v1/models",
        "/v1",
        "/api/chat",
        "/api/generate",
        "/api/tags",
        "/api/show",
        "/health",
        "/props",
    ] {
        if let Some(prefix) = trimmed.strip_suffix(suffix) {
            return prefix.trim_end_matches('/').to_string();
        }
    }
    trimmed.to_string()
}

/// Expand a user-supplied host or URL into ordered candidate base URLs for
/// auto-probing:
///
/// - Full `http://` / `https://` URL -> `[normalized]`
/// - `host:port` -> `https://` first on port 443, else `http://` then `https://`
/// - Bare hostname / IP (e.g. `winpc-ts`, `gpu.tailnet.ts.net`, `192.168.1.42`)
///   -> `https://<host>`, `http://<host>:8080`, `http://<host>:11434`, `http://<host>:8000`
pub fn expand_candidate_urls(raw: &str) -> Result<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Host or URL cannot be empty");
    }
    if trimmed.contains(char::is_whitespace) {
        bail!("Host or URL must not contain whitespace: '{trimmed}'");
    }

    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        let base = normalize_remote_base_url(trimmed);
        let parsed = reqwest::Url::parse(&base)
            .with_context(|| format!("Invalid URL '{}'", redact_url_for_debug(trimmed)))?;
        anyhow::ensure!(
            parsed.host_str().is_some(),
            "URL '{}' is missing a hostname",
            redact_url_for_debug(trimmed)
        );
        return Ok(vec![base]);
    }

    if trimmed.contains("://") {
        bail!("Unsupported URL scheme in '{}' (use http:// or https://)", trimmed);
    }

    // Check if an explicit port was provided (`host:port` or `[ipv6]:port`).
    let stripped = trimmed.trim_end_matches('/');
    let explicit_port = parse_explicit_port(stripped);
    if let Some(port) = explicit_port {
        let http = format!("http://{stripped}");
        let https = format!("https://{stripped}");
        reqwest::Url::parse(&http)
            .with_context(|| format!("Invalid host:port '{stripped}'"))?;
        return if port == 443 {
            Ok(vec![https, http])
        } else {
            Ok(vec![http, https])
        };
    }

    // Bare hostname or IPv4 address (no scheme, no port).
    let host_only = stripped.split('/').next().unwrap_or(stripped);
    reqwest::Url::parse(&format!("https://{host_only}"))
        .with_context(|| format!("Invalid hostname '{stripped}'"))?;
    Ok(vec![
        format!("https://{stripped}"),
        format!("http://{host_only}:8080"),
        format!("http://{host_only}:11434"),
        format!("http://{host_only}:8000"),
    ])
}

fn parse_explicit_port(host_spec: &str) -> Option<u16> {
    let authority = host_spec.split('/').next()?;
    if let Some(rest) = authority.strip_prefix('[') {
        let after_bracket = rest.split_once("]:")?.1;
        after_bracket.parse::<u16>().ok()
    } else if authority.matches(':').count() == 1 {
        let (_, port_str) = authority.split_once(':')?;
        port_str.parse::<u16>().ok()
    } else {
        None
    }
}

/// Derive a clean default endpoint name from a host, URL, or SSH target
/// (e.g. `https://winpc-ts.tailnet.ts.net` -> `"winpc-ts"`,
/// `user@lab-gpu` -> `"lab-gpu"`, `192.168.1.42:8080` -> `"gpu-192-168-1-42"`).
pub fn suggest_endpoint_name(raw: &str) -> String {
    let trimmed = raw.trim();
    let host_part = if let Ok(url) = reqwest::Url::parse(trimmed) {
        url.host_str().unwrap_or("gpu").to_string()
    } else {
        let without_user = trimmed.rsplit('@').next().unwrap_or(trimmed);
        let authority = without_user.split('/').next().unwrap_or(without_user);
        authority
            .trim_start_matches('[')
            .split(']')
            .next()
            .unwrap_or(authority)
            .split(':')
            .next()
            .unwrap_or("gpu")
            .to_string()
    };

    // Prefer the leading hostname label for FQDNs like `winpc-ts.tail123.ts.net`,
    // while keeping full dashed octets for numeric IPv4 addresses.
    let is_ipv4 = host_part
        .split('.')
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()));
    let base = if is_ipv4 {
        format!("gpu-{}", host_part.replace('.', "-"))
    } else {
        host_part
            .split('.')
            .next()
            .unwrap_or("gpu")
            .to_ascii_lowercase()
    };

    let mut slug: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches(|c| c == '-' || c == '_').to_string();
    let candidate = if slug.is_empty() || !slug.as_bytes()[0].is_ascii_alphanumeric() {
        format!("gpu-{slug}")
    } else {
        slug
    };
    let candidate: String = candidate.chars().take(48).collect();
    if validate_endpoint_name(&candidate).is_ok() {
        candidate
    } else {
        format!("gpu-{candidate}")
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

fn infer_openai_server_hint(
    server_header: Option<&str>,
    models: &[DiscoveredModel],
    raw_json: &Value,
) -> Option<String> {
    if let Some(hdr) = server_header {
        let lower = hdr.to_ascii_lowercase();
        if lower.contains("vllm") {
            return Some("vLLM".to_string());
        }
        if lower.contains("sglang") {
            return Some("SGLang".to_string());
        }
        if lower.contains("aperture") {
            return Some("Tailscale Aperture".to_string());
        }
        if lower.contains("llama-swap") {
            return Some("llama-swap".to_string());
        }
        if lower.contains("lmstudio") || lower.contains("lm studio") {
            return Some("LM Studio".to_string());
        }
    }
    for m in models {
        if let Some(ref owner) = m.owned_by {
            let lower = owner.to_ascii_lowercase();
            if lower.contains("vllm") {
                return Some("vLLM".to_string());
            }
            if lower.contains("sglang") {
                return Some("SGLang".to_string());
            }
            if lower.contains("llama-swap") {
                return Some("llama-swap".to_string());
            }
            if lower.contains("lmstudio") || lower.contains("lm-studio") {
                return Some("LM Studio".to_string());
            }
            if lower.contains("aperture") {
                return Some("Tailscale Aperture".to_string());
            }
            if lower.contains("llamacpp") || lower.contains("llama.cpp") {
                return Some("llama.cpp".to_string());
            }
        }
    }
    if let Some(arr) = raw_json.get("data").and_then(|v| v.as_array()) {
        if arr.iter().any(|item| item.get("max_model_len").is_some()) {
            return Some("vLLM / SGLang".to_string());
        }
    }
    None
}

/// Probe a single base URL concurrently across `llama-server` (`/props`, `/health`),
/// Ollama (`/api/tags`), and OpenAI-compatible (`/v1/models`) endpoints to
/// fingerprint backend type, models, context length, and bearer-auth requirements.
pub async fn probe_remote_url(
    raw_base_url: &str,
    api_key: Option<&str>,
    timeout_secs: u64,
) -> RemoteProbe {
    let base = normalize_remote_base_url(raw_base_url);
    let client = match Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return RemoteProbe {
                base_url: base,
                reachable: false,
                auth_required: false,
                backend: None,
                models: Vec::new(),
                n_ctx: None,
                supports_tools: None,
                warnings: Vec::new(),
                error: Some(e.to_string()),
            };
        }
    };

    let props_url = format!("{base}/props");
    let health_url = format!("{base}/health");
    let tags_url = format!("{base}/api/tags");
    let models_url = format!("{base}/v1/models");

    let key = api_key.map(str::to_string);

    let props_fut = {
        let client = client.clone();
        let key = key.clone();
        async move {
            match attach_bearer(client.get(&props_url), key.as_deref())
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    Ok((status, body))
                }
                Err(e) => Err(e.to_string()),
            }
        }
    };
    let health_fut = {
        let client = client.clone();
        let key = key.clone();
        async move {
            match attach_bearer(client.get(&health_url), key.as_deref())
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    Ok((status, body))
                }
                Err(e) => Err(e.to_string()),
            }
        }
    };
    let tags_fut = {
        let client = client.clone();
        let key = key.clone();
        async move {
            match attach_bearer(client.get(&tags_url), key.as_deref())
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    Ok((status, body))
                }
                Err(e) => Err(e.to_string()),
            }
        }
    };
    let models_fut = {
        let client = client.clone();
        let key = key.clone();
        async move {
            match attach_bearer(client.get(&models_url), key.as_deref())
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let server_hdr = resp
                        .headers()
                        .get("server")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let body = resp.text().await.unwrap_or_default();
                    Ok((status, server_hdr, body))
                }
                Err(e) => Err(e.to_string()),
            }
        }
    };

    let (props_res, health_res, tags_res, models_res) =
        tokio::join!(props_fut, health_fut, tags_fut, models_fut);

    let any_http = props_res.is_ok() || health_res.is_ok() || tags_res.is_ok() || models_res.is_ok();
    if !any_http {
        let err = models_res
            .err()
            .or_else(|| tags_res.err())
            .or_else(|| props_res.err())
            .or_else(|| health_res.err());
        return RemoteProbe {
            base_url: base,
            reachable: false,
            auth_required: false,
            backend: None,
            models: Vec::new(),
            n_ctx: None,
            supports_tools: None,
            warnings: Vec::new(),
            error: err,
        };
    }

    let is_auth_status = |s: StatusCode| {
        s == StatusCode::UNAUTHORIZED || s == StatusCode::FORBIDDEN
    };
    let auth_required = props_res.as_ref().is_ok_and(|(s, _)| is_auth_status(*s))
        || tags_res.as_ref().is_ok_and(|(s, _)| is_auth_status(*s))
        || models_res
            .as_ref()
            .is_ok_and(|(s, _, _)| is_auth_status(*s));

    // Parse OpenAI `/v1/models` if it succeeded.
    let (openai_models, openai_hint, openai_max_ctx) = match &models_res {
        Ok((status, server_hdr, body)) if status.is_success() => {
            if let Ok(json) = serde_json::from_str::<Value>(body) {
                if json.get("data").and_then(|v| v.as_array()).is_some()
                    || json.get("models").and_then(|v| v.as_array()).is_some()
                {
                    let models = catalog::parse_discovered_models(Provider::Openai, &json);
                    let hint = infer_openai_server_hint(server_hdr.as_deref(), &models, &json);
                    let max_ctx = models.iter().filter_map(|m| m.context_window).max();
                    (Some(models), hint, max_ctx)
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            }
        }
        _ => (None, None, None),
    };

    // 1. Check for `llama-server`: `/props` returned recognizable llama.cpp metadata.
    if let Ok((status, body)) = &props_res {
        if status.is_success() {
            if let Ok(json) = serde_json::from_str::<Value>(body) {
                let props = local::parse_llamacpp_props(&json);
                if props.n_ctx.is_some()
                    || props.model_path.is_some()
                    || props.total_slots.is_some()
                    || props.jinja_enabled.is_some()
                {
                    let mut models = openai_models.unwrap_or_default();
                    if models.is_empty() {
                        if let Some(id) = props.model_alias.clone().or_else(|| {
                            props.model_path.as_deref().and_then(|p| {
                                Path::new(p)
                                    .file_name()
                                    .map(|n| n.to_string_lossy().into_owned())
                            })
                        }) {
                            models.push(DiscoveredModel {
                                id,
                                owned_by: Some("llamacpp".to_string()),
                                context_window: props.n_ctx,
                                size_bytes: None,
                            });
                        }
                    }
                    let mut warnings = Vec::new();
                    if props.jinja_enabled == Some(false) || props.supports_tools == Some(false) {
                        let model_hint = props
                            .model_path
                            .as_deref()
                            .or_else(|| models.first().map(|m| m.id.as_str()))
                            .unwrap_or("<model.gguf>");
                        warnings.push(crate::llm::providers::format_missing_jinja_diagnostic(
                            model_hint,
                            props.n_ctx,
                            None,
                            Some("/props reports Jinja/tool-calling disabled"),
                        ));
                    }
                    if let Ok((hs, hbody)) = &health_res {
                        if *hs == StatusCode::SERVICE_UNAVAILABLE
                            || hbody.to_ascii_lowercase().contains("loading")
                        {
                            warnings.push(
                                "llama-server /health reports model is still loading.".to_string(),
                            );
                        }
                    }
                    return RemoteProbe {
                        base_url: base,
                        reachable: true,
                        auth_required: false,
                        backend: Some(DetectedBackend::Llamacpp),
                        models,
                        n_ctx: props.n_ctx.or(openai_max_ctx),
                        supports_tools: props.supports_tools.or(props.jinja_enabled),
                        warnings,
                        error: None,
                    };
                }
            }
        }
    }

    // 2. Check for Ollama: `/api/tags` returned JSON with `"models"` array.
    if let Ok((status, body)) = &tags_res {
        if status.is_success() {
            if let Ok(json) = serde_json::from_str::<Value>(body) {
                if json.get("models").and_then(|v| v.as_array()).is_some() {
                    let models = catalog::parse_discovered_models(Provider::Ollama, &json);
                    // Optionally inspect the first model via `/api/show` for max_ctx & tools.
                    let mut n_ctx = None;
                    let mut supports_tools = None;
                    let mut warnings = Vec::new();
                    if let Some(first) = models.first() {
                        let show_url = format!("{base}/api/show");
                        if let Ok(resp) = attach_bearer(
                            client
                                .post(&show_url)
                                .json(&serde_json::json!({ "model": first.id })),
                            key.as_deref(),
                        )
                        .send()
                        .await
                        {
                            if resp.status().is_success() {
                                if let Ok(show_json) = resp.json::<Value>().await {
                                    let info = local::parse_ollama_show_response(&first.id, &show_json);
                                    n_ctx = info.max_context_length;
                                    supports_tools = info.supports_tools;
                                    warnings = local::ollama_model_warnings(
                                        &info,
                                        DEFAULT_OLLAMA_NUM_CTX,
                                    );
                                }
                            }
                        }
                    }
                    return RemoteProbe {
                        base_url: base,
                        reachable: true,
                        auth_required: false,
                        backend: Some(DetectedBackend::Ollama),
                        models,
                        n_ctx,
                        supports_tools,
                        warnings,
                        error: None,
                    };
                }
            }
        }
    }

    // 3. Check for OpenAI-compatible (`/v1/models`): vLLM, SGLang, llama-swap, LM Studio, Aperture.
    if let Some(models) = openai_models {
        let backend = if openai_hint.as_deref() == Some("llama.cpp") {
            DetectedBackend::Llamacpp
        } else {
            DetectedBackend::OpenAiCompatible {
                server_hint: openai_hint,
            }
        };
        return RemoteProbe {
            base_url: base,
            reachable: true,
            auth_required: false,
            backend: Some(backend),
            models,
            n_ctx: openai_max_ctx,
            supports_tools: None,
            warnings: Vec::new(),
            error: None,
        };
    }

    // 4. Server answered 401/403 — reachable but requires a bearer token.
    if auth_required {
        return RemoteProbe {
            base_url: base,
            reachable: true,
            auth_required: true,
            backend: None,
            models: Vec::new(),
            n_ctx: None,
            supports_tools: None,
            warnings: Vec::new(),
            error: Some("Server requires bearer authentication (HTTP 401/403)".to_string()),
        };
    }

    RemoteProbe {
        base_url: base,
        reachable: true,
        auth_required: false,
        backend: None,
        models: Vec::new(),
        n_ctx: None,
        supports_tools: None,
        warnings: Vec::new(),
        error: Some("Host responded over HTTP, but did not match llama-server (/props), Ollama (/api/tags), or OpenAI (/v1/models).".to_string()),
    }
}

/// Probe a host or URL (expanding bare hostnames across `https://`, `:8080`,
/// `:11434`, `:8000` concurrently) and return the best matching [`RemoteProbe`].
pub async fn probe_host_or_url(
    raw: &str,
    api_key: Option<&str>,
    timeout_secs: u64,
) -> Result<RemoteProbe> {
    let candidates = expand_candidate_urls(raw)?;
    let probes = join_all(
        candidates
            .iter()
            .map(|url| probe_remote_url(url, api_key, timeout_secs)),
    )
    .await;

    // 1. Prefer first candidate with a detected LLM backend.
    if let Some(best) = probes.iter().find(|p| p.backend.is_some()) {
        return Ok(best.clone());
    }
    // 2. Next prefer an auth-protected server (401/403) so caller can prompt for a token.
    if let Some(auth) = probes.iter().find(|p| p.auth_required) {
        return Ok(auth.clone());
    }
    // 3. Otherwise prefer any HTTP-reachable candidate, else the first offline probe.
    if let Some(reach) = probes.iter().find(|p| p.reachable) {
        return Ok(reach.clone());
    }
    Ok(probes.into_iter().next().unwrap_or(RemoteProbe {
        base_url: raw.to_string(),
        reachable: false,
        auth_required: false,
        backend: None,
        models: Vec::new(),
        n_ctx: None,
        supports_tools: None,
        warnings: Vec::new(),
        error: Some("No candidate URLs reachable".to_string()),
    }))
}

/// Status of a saved `[endpoints.<name>]` profile from `$CRICKET_HOME/config.toml`.
#[derive(Debug, Clone)]
pub struct SavedEndpointProbe {
    pub name: String,
    pub profile: EndpointProfile,
    pub probe: Option<RemoteProbe>,
    pub has_auth_token: bool,
}

/// Concurrently probe all saved `[endpoints.*]` profiles from `config.toml`.
/// SSH-tunnel endpoints are reported without spawning unsolicited SSH sessions.
pub async fn probe_saved_endpoints(
    endpoints: &BTreeMap<String, EndpointProfile>,
    cricket_home: &Path,
    timeout_secs: u64,
) -> Vec<SavedEndpointProbe> {
    let futs = endpoints.iter().map(|(name, profile)| {
        let name = name.clone();
        let profile = profile.clone();
        let home = cricket_home.to_path_buf();
        async move {
            let (token, _) = resolve_endpoint_api_key_with_source(&name, None, &home);
            let has_auth_token = token.is_some();
            if profile.uses_ssh_tunnel() {
                return SavedEndpointProbe {
                    name,
                    profile,
                    probe: None,
                    has_auth_token,
                };
            }
            let probe = if let Some(ref url) = profile.url {
                Some(probe_remote_url(url, token.as_deref(), timeout_secs).await)
            } else {
                None
            };
            SavedEndpointProbe {
                name,
                profile,
                probe,
                has_auth_token,
            }
        }
    });
    join_all(futs).await
}

/// Format a status summary for saved `[endpoints.*]` profiles.
pub fn format_saved_endpoints_status(results: &[SavedEndpointProbe]) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "Saved GPU endpoints ({}):", results.len());
    for item in results {
        let auth_note = if item.has_auth_token { ", auth" } else { "" };
        if item.profile.uses_ssh_tunnel() {
            let ssh = item.profile.ssh.as_deref().unwrap_or("?");
            let port = item.profile.remote_port.unwrap_or(8080);
            let model_note = item
                .profile
                .model
                .as_deref()
                .map(|m| format!(", model={m}"))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "  - {:<16} ssh://{ssh}:{port} ({}{}{})",
                item.name, item.profile.provider, model_note, auth_note
            );
            continue;
        }
        let url_display = item
            .profile
            .url
            .as_deref()
            .map(redact_url_for_debug)
            .unwrap_or_else(|| "(no url)".to_string());
        match &item.probe {
            Some(p) if p.reachable && p.backend.is_some() => {
                let backend = p.backend.as_ref().unwrap().display_label();
                let ctx_note = p
                    .n_ctx
                    .or(item.profile.num_ctx)
                    .map(|c| format!(", {}k ctx", c / 1000))
                    .unwrap_or_default();
                let models_note = if p.models.is_empty() {
                    item.profile
                        .model
                        .as_deref()
                        .map(|m| format!(", model={m}"))
                        .unwrap_or_default()
                } else {
                    let preview: Vec<&str> =
                        p.models.iter().take(3).map(|m| m.id.as_str()).collect();
                    let more = if p.models.len() > 3 {
                        format!(" +{}", p.models.len() - 3)
                    } else {
                        String::new()
                    };
                    format!(", models: {}{more}", preview.join(", "))
                };
                let _ = writeln!(
                    out,
                    "  - {:<16} ONLINE  {url_display} ({backend}{ctx_note}{models_note}{auth_note})",
                    item.name
                );
            }
            Some(p) if p.auth_required => {
                let _ = writeln!(
                    out,
                    "  - {:<16} AUTH REQUIRED  {url_display} (re-run `cricket local add {url_display} --name {}`)",
                    item.name, item.name
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "  - {:<16} offline {url_display} ({}{})",
                    item.name, item.profile.provider, auth_note
                );
            }
        }
    }
    out.push_str("  Connect: cricket -e <name>  or  /local use <name>");
    out
}

/// Convert saved endpoint probe results into [`LocalChoice`] entries suitable
/// for the `/local` picker modal and CLI wizard.
pub fn build_endpoint_choices(
    results: &[SavedEndpointProbe],
    default_num_ctx: usize,
) -> Vec<LocalChoice> {
    let mut choices = Vec::new();
    for item in results {
        let Ok(cp) = item.profile.catalog_provider() else {
            continue;
        };
        let provider = cp.to_runtime_provider();

        // SSH tunnel endpoint: selectable directly (tunnel opens on switch).
        if item.profile.uses_ssh_tunnel() {
            let model = item
                .profile
                .model
                .clone()
                .unwrap_or_else(|| "default".to_string());
            let num_ctx = item.profile.num_ctx.unwrap_or(default_num_ctx.max(16_384));
            let compact = item
                .profile
                .compact_threshold
                .unwrap_or_else(|| compact_threshold_for_n_ctx(num_ctx));
            let ssh = item.profile.ssh.as_deref().unwrap_or("?");
            let port = item.profile.remote_port.unwrap_or(8080);
            choices.push(LocalChoice {
                provider,
                catalog_provider: cp,
                model: model.clone(),
                api_url: None,
                num_ctx,
                compact_threshold: compact,
                supports_tools: None,
                warnings: Vec::new(),
                summary_line: format!(
                    "endpoint:{}  {} (ssh://{}:{}, {})",
                    item.name, model, ssh, port, item.profile.provider
                ),
                endpoint_name: Some(item.name.clone()),
            });
            continue;
        }

        let Some(ref probe) = item.probe else {
            continue;
        };
        if !probe.reachable || probe.auth_required {
            continue;
        }
        let chat_url = probe.chat_api_url().or_else(|| {
            item.profile
                .url
                .as_deref()
                .map(|u| normalize_endpoint_chat_url(provider, u))
        });
        let n_ctx = probe
            .n_ctx
            .or(item.profile.num_ctx)
            .unwrap_or(default_num_ctx.max(16_384));
        let compact = item
            .profile
            .compact_threshold
            .unwrap_or_else(|| compact_threshold_for_n_ctx(n_ctx));

        let mut model_ids: Vec<String> = probe.models.iter().map(|m| m.id.clone()).collect();
        if model_ids.is_empty() {
            if let Some(ref m) = item.profile.model {
                model_ids.push(m.clone());
            }
        }
        for model_id in model_ids.into_iter().take(12) {
            let backend_lbl = probe
                .backend
                .as_ref()
                .map(DetectedBackend::display_label)
                .unwrap_or_else(|| item.profile.provider.clone());
            choices.push(LocalChoice {
                provider,
                catalog_provider: cp,
                model: model_id.clone(),
                api_url: chat_url.clone(),
                num_ctx: n_ctx,
                compact_threshold: compact,
                supports_tools: probe.supports_tools,
                warnings: probe.warnings.clone(),
                summary_line: format!(
                    "endpoint:{}  {} ({}, ctx={}, compact={})",
                    item.name, model_id, backend_lbl, n_ctx, compact
                ),
                endpoint_name: Some(item.name.clone()),
            });
        }
    }
    choices
}

/// Build a [`ModelTarget`] for a named `[endpoints.<name>]` profile (using an
/// already-opened SSH tunnel base URL when applicable).
pub fn endpoint_profile_to_target(
    name: &str,
    profile: &EndpointProfile,
    tunnel_base_url: Option<&str>,
    fallback_model: Option<&str>,
) -> Result<ModelTarget> {
    let cp = profile.catalog_provider()?;
    let provider = cp.to_runtime_provider();
    let base = tunnel_base_url
        .or(profile.url.as_deref())
        .ok_or_else(|| anyhow::anyhow!("Endpoint '{name}' has neither 'url' nor an active SSH tunnel"))?;
    let api_url = Some(normalize_endpoint_chat_url(provider, base));
    let model = profile
        .model
        .clone()
        .or_else(|| fallback_model.map(str::to_string))
        .unwrap_or_else(|| "default".to_string());
    let preset = catalog::find_preset_for_provider(cp, &model);
    let compact_threshold = profile
        .compact_threshold
        .or_else(|| profile.num_ctx.map(compact_threshold_for_n_ctx))
        .or_else(|| preset.map(|p| p.compact_threshold));

    Ok(ModelTarget {
        provider,
        catalog_provider: cp,
        model,
        api_url,
        light_model: profile
            .light_model
            .clone()
            .or_else(|| preset.and_then(|p| p.recommended_light_model.map(str::to_string))),
        compact_threshold,
        num_ctx: profile.num_ctx.or_else(|| preset.and_then(|p| p.num_ctx)),
        preset,
        endpoint_name: Some(name.to_string()),
    })
}

/// Atomically save or update `[endpoints.<name>]` in `<dir>/config.toml` (`0o600`),
/// optionally storing a bearer token in `<dir>/auth.json` under `endpoint.<name>`.
pub fn save_endpoint_profile_in(
    dir: &Path,
    name: &str,
    profile: EndpointProfile,
    bearer_token: Option<&str>,
) -> Result<PathBuf> {
    let valid = validate_endpoint_name(name)?;
    let mut cfg = config::load_user_config_from(dir)?;
    cfg.endpoints.insert(valid.clone(), profile.clone());
    let path = config::save_user_config_in(dir, &cfg)?;

    if let Some(tok) = bearer_token.map(str::trim).filter(|t| !t.is_empty()) {
        let mut store = AuthStore::load_from(dir)?;
        let auth_key = endpoint_auth_key(&valid);
        store.set_credential(
            &auth_key,
            tok.to_string(),
            AuthMethod::ApiKey,
            profile.url.clone(),
        )?;
        store.save_in(dir)?;
    }
    Ok(path)
}

/// Remove `[endpoints.<name>]` from `<dir>/config.toml` and any associated
/// `endpoint.<name>` credential from `<dir>/auth.json`.
pub fn remove_endpoint_profile_in(dir: &Path, name: &str) -> Result<bool> {
    let valid = validate_endpoint_name(name)?;
    let mut cfg = config::load_user_config_from(dir)?;
    let existed = cfg.endpoints.remove(&valid).is_some();
    if existed {
        config::save_user_config_in(dir, &cfg)?;
    }
    if let Ok(mut store) = AuthStore::load_from(dir) {
        let auth_key = endpoint_auth_key(&valid);
        if store.remove_credential(&auth_key)? {
            let _ = store.save_in(dir);
        }
    }
    Ok(existed)
}

// ---------------------------------------------------------------------------
// Optional zero-dependency Tailscale peer discovery (`tailscale status --json`)
// ---------------------------------------------------------------------------

/// A peer discovered from `tailscale status --json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailscalePeer {
    pub hostname: String,
    pub dns_name: Option<String>,
    pub ipv4: Option<String>,
    pub os: Option<String>,
    pub online: bool,
}

impl TailscalePeer {
    /// Preferred host string for probing (`dns_name` if present, else `hostname` or IPv4).
    pub fn probe_host(&self) -> &str {
        self.dns_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| (!self.hostname.is_empty()).then_some(self.hostname.as_str()))
            .or(self.ipv4.as_deref())
            .unwrap_or("")
    }
}

/// Parse the output of `tailscale status --json`, returning peers sorted with
/// online peers first and then alphabetically by hostname.
pub fn parse_tailscale_status_json(raw: &str) -> Result<Vec<TailscalePeer>> {
    let json: Value =
        serde_json::from_str(raw).context("Failed to parse JSON from `tailscale status --json`")?;
    let mut peers = Vec::new();
    if let Some(peer_map) = json.get("Peer").and_then(|v| v.as_object()) {
        for (_, entry) in peer_map {
            let hostname = entry
                .get("HostName")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let dns_name = entry
                .get("DNSName")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().trim_end_matches('.').to_string())
                .filter(|s| !s.is_empty());
            let ipv4 = entry
                .get("TailscaleIPs")
                .and_then(|v| v.as_array())
                .and_then(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .find(|ip| !ip.contains(':'))
                })
                .map(str::to_string);
            let os = entry
                .get("OS")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let online = entry
                .get("Online")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if hostname.is_empty() && dns_name.is_none() && ipv4.is_none() {
                continue;
            }
            peers.push(TailscalePeer {
                hostname,
                dns_name,
                ipv4,
                os,
                online,
            });
        }
    }
    peers.sort_by(|a, b| {
        b.online
            .cmp(&a.online)
            .then_with(|| a.hostname.to_ascii_lowercase().cmp(&b.hostname.to_ascii_lowercase()))
    });
    Ok(peers)
}

/// Invoke `tailscale status --json` (only when explicitly requested by the user)
/// to list peers on the user's tailnet.
pub async fn discover_tailscale_peers() -> Result<Vec<TailscalePeer>> {
    let output = tokio::process::Command::new("tailscale")
        .args(["status", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .context("Could not run `tailscale status --json` (is Tailscale installed and running?)")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "`tailscale status --json` exited with {}: {}",
            output.status,
            stderr.trim()
        );
    }
    let stdout =
        String::from_utf8(output.stdout).context("Non-UTF-8 output from `tailscale status --json`")?;
    parse_tailscale_status_json(&stdout)
}

/// Format discovered Tailscale peers into a concise table.
pub fn format_tailscale_peers(peers: &[TailscalePeer]) -> String {
    if peers.is_empty() {
        return "No Tailscale peers found in `tailscale status --json`.".to_string();
    }
    let mut out = String::new();
    let online_count = peers.iter().filter(|p| p.online).count();
    let _ = writeln!(
        out,
        "Tailscale peers ({online_count} online / {} total):",
        peers.len()
    );
    for peer in peers.iter().take(25) {
        let state = if peer.online { "online " } else { "offline" };
        let host = peer.probe_host();
        let os_note = peer
            .os
            .as_deref()
            .map(|o| format!(" [{o}]"))
            .unwrap_or_default();
        let ip_note = peer
            .ipv4
            .as_deref()
            .map(|ip| format!(" ({ip})"))
            .unwrap_or_default();
        let _ = writeln!(out, "  - {state}  {:<32}{ip_note}{os_note}", host);
    }
    if peers.len() > 25 {
        let _ = writeln!(out, "  ... and {} more", peers.len() - 25);
    }
    out.push_str("  Probe & save one: cricket local add <peer-host>  or  /local add <peer-host>");
    out
}

// ---------------------------------------------------------------------------
// Optional ephemeral SSH port-forwarding tunnel (`ssh -N -L`)
// ---------------------------------------------------------------------------

/// Validate an SSH destination (`user@host` or `~/.ssh/config` Host alias)
/// against option injection (`-o ...`) and shell/control characters.
pub fn validate_ssh_target(raw: &str) -> Result<String> {
    let target = raw.trim();
    anyhow::ensure!(!target.is_empty(), "SSH destination cannot be empty");
    anyhow::ensure!(
        !target.starts_with('-'),
        "SSH destination '{}' must not start with '-'",
        target
    );
    anyhow::ensure!(
        target.len() <= 253,
        "SSH destination '{}' is too long",
        target
    );
    anyhow::ensure!(
        target.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'@' | b'.' | b'-' | b'_' | b':' | b'[' | b']')
        }),
        "SSH destination '{}' contains unsupported characters",
        target
    );
    Ok(target.to_string())
}

/// RAII handle for an ephemeral `ssh -N -L 127.0.0.1:<local>:127.0.0.1:<remote>`
/// tunnel bound to the lifetime of the active endpoint connection.
#[derive(Debug)]
pub struct SshTunnel {
    ssh_target: String,
    remote_port: u16,
    local_port: u16,
    child: Child,
}

impl SshTunnel {
    /// Open an ephemeral SSH tunnel to `127.0.0.1:<remote_port>` on `ssh_target`.
    /// Refuses to spawn `ssh` when `allow_shell` is false (`--no-shell`),
    /// returning the manual `ssh -N -L` command instead.
    pub async fn open(ssh_target: &str, remote_port: u16, allow_shell: bool) -> Result<Self> {
        let target = validate_ssh_target(ssh_target)?;
        anyhow::ensure!(remote_port > 0, "SSH remote_port must be greater than 0");
        if !allow_shell {
            bail!(
                "SSH tunnel to '{target}:{remote_port}' is blocked under --no-shell. \
                 Run manually instead: ssh -N -L 127.0.0.1:{remote_port}:127.0.0.1:{remote_port} {target}"
            );
        }

        // Reserve an ephemeral loopback port from the OS.
        let local_port = {
            let listener = TcpListener::bind("127.0.0.1:0")
                .context("Failed to bind ephemeral loopback port for SSH tunnel")?;
            listener.local_addr()?.port()
        };

        let forward_spec = format!("127.0.0.1:{local_port}:127.0.0.1:{remote_port}");
        let mut cmd = Command::new("ssh");
        cmd.args([
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-L",
            &forward_spec,
            "--",
            &target,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn `ssh` tunnel to '{target}'"))?;

        // Wait up to 8 seconds for the forwarded local port to accept TCP connections.
        let deadline = Instant::now() + Duration::from_secs(8);
        let addr = format!("127.0.0.1:{local_port}");
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                let mut stderr_buf = String::new();
                if let Some(mut se) = child.stderr.take() {
                    let _ = std::io::Read::read_to_string(&mut se, &mut stderr_buf);
                }
                let detail = stderr_buf.trim();
                bail!(
                    "SSH tunnel to '{target}:{remote_port}' exited immediately ({status}){}",
                    if detail.is_empty() {
                        String::new()
                    } else {
                        format!(": {detail}")
                    }
                );
            }
            if tokio::net::TcpStream::connect(&addr).await.is_ok() {
                return Ok(Self {
                    ssh_target: target,
                    remote_port,
                    local_port,
                    child,
                });
            }
            if Instant::now() >= deadline {
                kill_child_process_group(&mut child);
                bail!(
                    "Timed out waiting for SSH tunnel to '{target}:{remote_port}' on {addr}. \
                     Ensure non-interactive key auth (ssh-agent) works with `ssh -o BatchMode=yes {target}`."
                );
            }
            tokio::time::sleep(Duration::from_millis(80)).await;
        }
    }

    pub fn local_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.local_port)
    }

    pub fn summary(&self) -> String {
        format!(
            "ssh://{}:{} -> 127.0.0.1:{}",
            self.ssh_target, self.remote_port, self.local_port
        )
    }
}

fn kill_child_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        let _ = Command::new("kill")
            .args(["-TERM", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for SshTunnel {
    fn drop(&mut self) {
        kill_child_process_group(&mut self.child);
    }
}

/// Interactive helper for `cricket local add` / `/local add` when a server
/// returns HTTP `401`/`403` and needs a bearer token.
pub async fn probe_with_optional_auth_prompt(
    raw_host_or_url: &str,
    explicit_token: Option<&str>,
    allow_tty_prompt: bool,
) -> Result<(RemoteProbe, Option<String>)> {
    let mut probe = probe_host_or_url(raw_host_or_url, explicit_token, DEFAULT_PROBE_TIMEOUT_SECS).await?;
    if probe.auth_required && explicit_token.is_none() && allow_tty_prompt {
        println!(
            "Endpoint {} returned HTTP 401/403 (bearer token required).",
            redact_url_for_debug(&probe.base_url)
        );
        let token = auth::read_masked_secret("Enter bearer token (never echoed): ")?;
        if !token.trim().is_empty() {
            crate::security::register_secret(token.trim());
            probe = probe_remote_url(
                &probe.base_url,
                Some(token.trim()),
                DEFAULT_PROBE_TIMEOUT_SECS,
            )
            .await;
            return Ok((probe, Some(token.trim().to_string())));
        }
    }
    Ok((probe, explicit_token.map(str::to_string)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn expand_candidate_urls_handles_full_urls_ports_and_bare_hosts() {
        assert_eq!(
            expand_candidate_urls("https://winpc.tailnet.ts.net/v1/chat/completions").unwrap(),
            vec!["https://winpc.tailnet.ts.net"]
        );
        assert_eq!(
            expand_candidate_urls("192.168.1.42:8080").unwrap(),
            vec!["http://192.168.1.42:8080", "https://192.168.1.42:8080"]
        );
        assert_eq!(
            expand_candidate_urls("gpu.example.com:443").unwrap(),
            vec!["https://gpu.example.com:443", "http://gpu.example.com:443"]
        );
        assert_eq!(
            expand_candidate_urls("winpc-ts").unwrap(),
            vec![
                "https://winpc-ts",
                "http://winpc-ts:8080",
                "http://winpc-ts:11434",
                "http://winpc-ts:8000",
            ]
        );
        assert!(expand_candidate_urls("").is_err());
        assert!(expand_candidate_urls("ftp://host").is_err());
        assert!(expand_candidate_urls("host with spaces").is_err());
    }

    #[test]
    fn suggest_endpoint_name_and_ssh_validation_work() {
        assert_eq!(suggest_endpoint_name("https://winpc-ts.tail123.ts.net"), "winpc-ts");
        assert_eq!(suggest_endpoint_name("192.168.1.42:8080"), "gpu-192-168-1-42");
        assert_eq!(suggest_endpoint_name("alice@lab-gpu"), "lab-gpu");

        assert_eq!(validate_ssh_target("alice@lab-gpu.local").unwrap(), "alice@lab-gpu.local");
        assert!(validate_ssh_target("-oProxyCommand=bad").is_err());
        assert!(validate_ssh_target("host; rm -rf /").is_err());
        assert!(validate_ssh_target("").is_err());
    }

    #[test]
    fn parses_tailscale_status_json_sorting_online_peers_first() {
        let raw = r#"{
            "Peer": {
                "nodekey:1": {
                    "HostName": "z-offline",
                    "DNSName": "z-offline.tailnet.ts.net.",
                    "TailscaleIPs": ["100.64.0.10", "fd7a::10"],
                    "OS": "linux",
                    "Online": false
                },
                "nodekey:2": {
                    "HostName": "winpc-ts",
                    "DNSName": "winpc-ts.tailnet.ts.net.",
                    "TailscaleIPs": ["100.64.0.2", "fd7a::2"],
                    "OS": "windows",
                    "Online": true
                }
            }
        }"#;
        let peers = parse_tailscale_status_json(raw).unwrap();
        assert_eq!(peers.len(), 2);
        assert_eq!(peers[0].hostname, "winpc-ts");
        assert_eq!(peers[0].dns_name.as_deref(), Some("winpc-ts.tailnet.ts.net"));
        assert_eq!(peers[0].ipv4.as_deref(), Some("100.64.0.2"));
        assert!(peers[0].online);
        assert!(!peers[1].online);
    }

    #[tokio::test]
    async fn probe_remote_url_fingerprints_llamacpp_ollama_vllm_and_bearer_auth() {
        // 1. llama-server
        let llama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/props"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "default_generation_settings": { "n_ctx": 32768 },
                "model_alias": "qwen3-coder-30b",
                "jinja": true
            })))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"status": "ok"})))
            .mount(&llama)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{"id": "qwen3-coder-30b", "owned_by": "llamacpp"}]
            })))
            .mount(&llama)
            .await;

        let p_llama = probe_remote_url(&llama.uri(), None, 3).await;
        assert!(p_llama.reachable);
        assert_eq!(p_llama.backend, Some(DetectedBackend::Llamacpp));
        assert_eq!(p_llama.n_ctx, Some(32_768));
        assert_eq!(p_llama.primary_model_id().as_deref(), Some("qwen3-coder-30b"));

        // 2. vLLM (OpenAI-compatible with max_model_len + bearer auth)
        let vllm = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer secret-gpu-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{"id": "Qwen/Qwen3-Coder-30B", "owned_by": "vllm", "max_model_len": 65536}]
            })))
            .mount(&vllm)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&vllm)
            .await;

        let p_unauth = probe_remote_url(&vllm.uri(), None, 3).await;
        assert!(p_unauth.reachable);
        assert!(p_unauth.auth_required);
        assert!(p_unauth.backend.is_none());

        let p_auth = probe_remote_url(&vllm.uri(), Some("secret-gpu-token"), 3).await;
        assert!(p_auth.reachable);
        assert!(!p_auth.auth_required);
        assert_eq!(
            p_auth.backend,
            Some(DetectedBackend::OpenAiCompatible {
                server_hint: Some("vLLM".to_string())
            })
        );
        assert_eq!(p_auth.n_ctx, Some(65_536));
        assert_eq!(p_auth.primary_model_id().as_deref(), Some("Qwen/Qwen3-Coder-30B"));

        // 3. Remote Ollama
        let ollama = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [{"name": "qwen2.5-coder:14b"}]
            })))
            .mount(&ollama)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/show"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "capabilities": ["completion", "tools"],
                "model_info": { "qwen2.context_length": 32768 }
            })))
            .mount(&ollama)
            .await;

        let p_ollama = probe_remote_url(&ollama.uri(), None, 3).await;
        assert!(p_ollama.reachable);
        assert_eq!(p_ollama.backend, Some(DetectedBackend::Ollama));
        assert_eq!(p_ollama.n_ctx, Some(32_768));
        assert_eq!(p_ollama.supports_tools, Some(true));
    }

    #[test]
    fn save_and_remove_endpoint_profile_persists_config_and_auth_token() {
        let dir = tempfile::tempdir().unwrap();
        let profile = EndpointProfile {
            url: Some("https://winpc-ts.tailnet.ts.net".to_string()),
            provider: "llamacpp".to_string(),
            model: Some("qwen3-coder-30b".to_string()),
            light_model: None,
            num_ctx: Some(32_768),
            compact_threshold: None,
            ssh: None,
            remote_port: None,
        };
        save_endpoint_profile_in(dir.path(), "home-gpu", profile.clone(), Some("tok-123456")).unwrap();

        let loaded = config::load_user_config_from(dir.path()).unwrap();
        assert_eq!(loaded.endpoints.get("home-gpu"), Some(&profile));

        let (tok, _) = resolve_endpoint_api_key_with_source("home-gpu", None, dir.path());
        assert_eq!(tok.as_deref(), Some("tok-123456"));

        assert!(remove_endpoint_profile_in(dir.path(), "home-gpu").unwrap());
        let after = config::load_user_config_from(dir.path()).unwrap();
        assert!(!after.endpoints.contains_key("home-gpu"));
        let (tok_after, _) = resolve_endpoint_api_key_with_source("home-gpu", None, dir.path());
        assert!(tok_after.is_none());
    }

    #[tokio::test]
    async fn ssh_tunnel_is_blocked_under_no_shell() {
        let err = SshTunnel::open("alice@gpu-box", 8080, false).await.unwrap_err();
        assert!(err.to_string().contains("--no-shell"), "{err}");
        assert!(err.to_string().contains("ssh -N -L"), "{err}");
    }
}
