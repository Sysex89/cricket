//! Atomic `0o600` credential store (`~/.cricket/auth.json`), OpenRouter
//! OAuth 2.0 `S256` PKCE flow, guided raw-mode masked key paste, and live
//! `/v1/models` credential validation.

use anyhow::{Context, Result};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use log::warn;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::catalog::{self, CatalogProvider};
use crate::config::redact_url_for_debug;
use crate::security;
use crate::session;
use crate::Provider;

/// Filename for the global credential store inside `$CRICKET_HOME`.
pub const AUTH_FILE_NAME: &str = "auth.json";

/// OpenRouter OAuth 2.0 PKCE authorization endpoint.
pub const OPENROUTER_AUTH_URL: &str = "https://openrouter.ai/auth";

/// OpenRouter OAuth 2.0 PKCE code-to-key exchange endpoint.
pub const OPENROUTER_KEYS_EXCHANGE_URL: &str = "https://openrouter.ai/api/v1/auth/keys";

/// Fallback callback URL used in `--no-browser` manual copy/paste mode.
pub const OPENROUTER_MANUAL_CALLBACK_URL: &str = "http://localhost:3000/callback";

/// Default timeout waiting for the local loopback OAuth callback.
pub const DEFAULT_OAUTH_TIMEOUT_SECS: u64 = 300;

/// How a stored provider credential was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthMethod {
    ApiKey,
    OauthPkce,
}

impl Default for AuthMethod {
    fn default() -> Self {
        Self::ApiKey
    }
}

impl fmt::Display for AuthMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuthMethod::ApiKey => write!(f, "api_key"),
            AuthMethod::OauthPkce => write!(f, "oauth_pkce"),
        }
    }
}

/// Stored credential entry for a single provider in `auth.json`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCredential {
    pub api_key: String,
    #[serde(default)]
    pub auth_method: AuthMethod,
    #[serde(default)]
    pub updated_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
}

impl fmt::Debug for ProviderCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderCredential")
            .field("api_key", &"<redacted>")
            .field("auth_method", &self.auth_method)
            .field("updated_at", &self.updated_at)
            .field(
                "base_url",
                &self.base_url.as_deref().map(redact_url_for_debug),
            )
            .finish()
    }
}

fn default_store_version() -> u32 {
    1
}

/// Private `$CRICKET_HOME/auth.json` credential store.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthStore {
    #[serde(default = "default_store_version")]
    pub version: u32,
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderCredential>,
}

impl Default for AuthStore {
    fn default() -> Self {
        Self {
            version: default_store_version(),
            providers: BTreeMap::new(),
        }
    }
}

impl fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore")
            .field("version", &self.version)
            .field("providers", &self.providers)
            .finish()
    }
}

/// Path to `auth.json` inside an explicit directory.
pub fn auth_store_path_in(dir: &Path) -> PathBuf {
    dir.join(AUTH_FILE_NAME)
}

/// Normalize and validate a provider key name for `auth.json`.
pub fn normalize_provider_key(raw: &str) -> Result<String> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        anyhow::bail!("Provider name cannot be empty");
    }
    let canonical = match lower.as_str() {
        "mistral" => "mistral".to_string(),
        "openrouter" | "or" => "openrouter".to_string(),
        "openai" | "openai-compatible" => "openai".to_string(),
        "jev" | "typesafe" | "typesafe-jev" => "jev".to_string(),
        "ollama" => "ollama".to_string(),
        "llamacpp" | "llama.cpp" | "llama-cpp" | "llama-server" => "llamacpp".to_string(),
        other => {
            anyhow::ensure!(
                other.len() <= 64
                    && other
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.'))
                    && !other.starts_with('.')
                    && !other.contains(".."),
                "Invalid provider name '{raw}' (use alphanumeric, '-', '_', or '.')"
            );
            other.to_string()
        }
    };
    Ok(canonical)
}

/// Provider-specific environment variable names checked after `LLM_API_KEY`
/// (or standalone for Jev/TypeSafe).
pub fn provider_env_vars(provider_key: &str) -> Vec<String> {
    match provider_key.trim().to_ascii_lowercase().as_str() {
        "mistral" => vec!["MISTRAL_API_KEY".to_string()],
        "openrouter" | "or" => vec!["OPENROUTER_API_KEY".to_string()],
        "openai" | "openai-compatible" => vec!["OPENAI_API_KEY".to_string()],
        "jev" | "typesafe" | "typesafe-jev" => {
            vec!["JEV_API_KEY".to_string(), "TYPESAFE_API_KEY".to_string()]
        }
        "ollama" | "llamacpp" | "llama.cpp" | "llama-cpp" | "llama-server" => Vec::new(),
        other => {
            let prefix: String = other
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            if prefix.is_empty() {
                Vec::new()
            } else {
                vec![format!("{prefix}_API_KEY")]
            }
        }
    }
}

/// Return a non-secret masked preview of an API key suitable for status tables.
/// Never prints the full key.
pub fn mask_key_preview(key: &str) -> String {
    let trimmed = key.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() < 12 {
        return "****".to_string();
    }
    let head: String = chars[..4].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}...{tail}")
}

/// Default `/v1/models` validation endpoint for a provider, if supported.
pub fn default_models_url_for_provider(
    provider_key: &str,
    custom_base_url: Option<&str>,
) -> Option<String> {
    match provider_key {
        "mistral" => Some(catalog::models_endpoint_for(
            Provider::Mistral,
            custom_base_url,
        )),
        "openrouter" => Some(catalog::models_endpoint_for(
            Provider::Openai,
            Some(custom_base_url.unwrap_or(CatalogProvider::OpenRouter.default_api_url())),
        )),
        "openai" => Some(catalog::models_endpoint_for(
            Provider::Openai,
            custom_base_url,
        )),
        "jev" | "typesafe" => None,
        _ => custom_base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|url| catalog::models_endpoint_for(Provider::Openai, Some(url))),
    }
}

fn check_dir_for_load(dir: &Path) -> Result<bool> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to load auth store from symlinked directory: {}",
                    dir.display()
                );
            }
            if !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Auth store directory path is not a directory: {}",
                    dir.display()
                );
            }
            Ok(true)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(anyhow::anyhow!(e))
            .with_context(|| format!("Failed to inspect auth directory {}", dir.display())),
    }
}

fn ensure_safe_dir_for_save(dir: &Path) -> Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to save auth store inside symlinked directory: {}",
                    dir.display()
                );
            }
            if !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Auth store directory path is not a directory: {}",
                    dir.display()
                );
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::create_dir_all(dir)
                .with_context(|| format!("Failed to create auth directory {}", dir.display()))?;
            let meta = fs::symlink_metadata(dir).with_context(|| {
                format!("Failed to verify auth directory {}", dir.display())
            })?;
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Refusing to save auth store inside unsafe directory: {}",
                    dir.display()
                );
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
            }
        }
        Err(e) => {
            return Err(anyhow::anyhow!(e))
                .with_context(|| format!("Failed to inspect auth directory {}", dir.display()));
        }
    }
    Ok(())
}

impl AuthStore {
    /// Load `$CRICKET_HOME/auth.json` if present, rejecting symlinks and
    /// registering all loaded tokens with `security::redact`.
    pub fn load() -> Result<Self> {
        Self::load_from(&session::cricket_home())
    }

    /// Load `auth.json` from an explicit directory, rejecting symlinked parent
    /// directories and symlinked `auth.json`, and registering all loaded tokens
    /// with `security::redact`.
    pub fn load_from(dir: &Path) -> Result<Self> {
        if !check_dir_for_load(dir)? {
            return Ok(Self::default());
        }
        let path = auth_store_path_in(dir);
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => {
                return Err(anyhow::anyhow!(e))
                    .with_context(|| format!("Failed to inspect auth file {}", path.display()));
            }
        };

        if meta.file_type().is_symlink() {
            anyhow::bail!("Refusing to load symlinked auth file: {}", path.display());
        }
        if !meta.file_type().is_file() {
            anyhow::bail!("Auth path is not a regular file: {}", path.display());
        }

        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read auth file {}", path.display()))?;
        let mut parsed: AuthStore = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse JSON auth file {}", path.display()))?;

        // Trim keys and register all loaded secrets for redaction.
        let mut normalized = BTreeMap::new();
        for (k, mut cred) in parsed.providers {
            let trimmed_key = cred.api_key.trim().to_string();
            if trimmed_key.is_empty() {
                continue;
            }
            security::register_secret(&trimmed_key);
            cred.api_key = trimmed_key;
            cred.base_url = cred
                .base_url
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty());
            let key_name = k.trim().to_ascii_lowercase();
            if !key_name.is_empty() {
                normalized.insert(key_name, cred);
            }
        }
        parsed.providers = normalized;
        Ok(parsed)
    }

    /// Atomically save `auth.json` in an explicit directory using a
    /// same-directory `NamedTempFile` with `0o600` permissions, rejecting
    /// symlinks on both the directory and the destination file.
    pub fn save_in(&self, dir: &Path) -> Result<PathBuf> {
        ensure_safe_dir_for_save(dir)?;
        let path = auth_store_path_in(dir);

        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to overwrite symlinked auth file: {}",
                    path.display()
                );
            }
            if !meta.file_type().is_file() {
                anyhow::bail!(
                    "Refusing to overwrite non-file auth path: {}",
                    path.display()
                );
            }
        }

        let mut serialized =
            serde_json::to_string_pretty(self).context("Failed to serialize auth.json")?;
        serialized.push('\n');

        let mut temp = tempfile::Builder::new()
            .prefix(".auth-")
            .suffix(".tmp")
            .tempfile_in(dir)
            .with_context(|| format!("Failed to create temp file in {}", dir.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o600))
                .context("Failed to set 0o600 permissions on auth.json temp file")?;
        }

        temp.as_file_mut()
            .write_all(serialized.as_bytes())
            .context("Failed to write auth.json")?;
        temp.as_file()
            .sync_all()
            .context("Failed to sync auth.json")?;
        temp.persist(&path)
            .map_err(|e| e.error)
            .with_context(|| format!("Failed to persist auth file {}", path.display()))?;

        #[cfg(unix)]
        {
            let _ = File::open(dir).and_then(|d| d.sync_all());
        }

        security::register_secrets(self.providers.values().map(|c| c.api_key.as_str()));

        Ok(path)
    }

    /// Look up a provider credential (normalizing aliases like `typesafe` -> `jev`).
    pub fn get(&self, provider: &str) -> Option<(&str, &ProviderCredential)> {
        let lower = provider.trim().to_ascii_lowercase();
        let canonical = normalize_provider_key(&lower).unwrap_or(lower.clone());
        if let Some((k, v)) = self.providers.get_key_value(&canonical) {
            if !v.api_key.trim().is_empty() {
                return Some((k.as_str(), v));
            }
        }
        if canonical == "jev" {
            if let Some((k, v)) = self.providers.get_key_value("typesafe") {
                if !v.api_key.trim().is_empty() {
                    return Some((k.as_str(), v));
                }
            }
        }
        None
    }

    /// Insert or update a credential for `provider`, registering the secret
    /// with `security::redact`.
    pub fn set_credential(
        &mut self,
        provider: &str,
        api_key: String,
        auth_method: AuthMethod,
        base_url: Option<String>,
    ) -> Result<String> {
        let key_name = normalize_provider_key(provider)?;
        let trimmed_key = api_key.trim().to_string();
        anyhow::ensure!(!trimmed_key.is_empty(), "API key cannot be empty");
        security::register_secret(&trimmed_key);

        let clean_url = base_url
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty());
        if key_name == "jev" {
            // Avoid stale duplicate alias entries.
            self.providers.remove("typesafe");
        }
        self.providers.insert(
            key_name.clone(),
            ProviderCredential {
                api_key: trimmed_key,
                auth_method,
                updated_at: session::now_secs(),
                base_url: clean_url,
            },
        );
        Ok(key_name)
    }

    /// Remove stored credentials for `provider`. Returns `true` if removed.
    pub fn remove_credential(&mut self, provider: &str) -> Result<bool> {
        let key_name = normalize_provider_key(provider)?;
        let mut removed = self.providers.remove(&key_name).is_some();
        if key_name == "jev" {
            removed |= self.providers.remove("typesafe").is_some();
        }
        Ok(removed)
    }
}

/// Best-effort startup registration of all credentials stored in
/// `$CRICKET_HOME/auth.json` so `security::redact` scrubs them from the very
/// first log/tool output.
pub fn register_stored_secrets() {
    if let Err(e) = AuthStore::load() {
        warn!("Could not preload auth.json for secret redaction: {e}");
    }
}

// ---------------------------------------------------------------------------
// PKCE S256 & OpenRouter OAuth 2.0
// ---------------------------------------------------------------------------

/// PKCE `S256` verifier/challenge pair.
#[derive(Clone, PartialEq, Eq)]
pub struct PkceChallenge {
    pub code_verifier: String,
    pub code_challenge: String,
}

impl fmt::Debug for PkceChallenge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkceChallenge")
            .field("code_verifier", &"<redacted>")
            .field("code_challenge", &self.code_challenge)
            .finish()
    }
}

/// URL-safe Base64 encoding without padding (RFC 4648 §5, RFC 7636).
pub fn base64url_encode_no_pad(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

/// Compute RFC 7636 `S256` code challenge (`BASE64URL(SHA256(verifier))`).
pub fn compute_s256_challenge(code_verifier: &str) -> String {
    let digest = Sha256::digest(code_verifier.as_bytes());
    base64url_encode_no_pad(&digest)
}

/// Generate a cryptographically random RFC 7636 PKCE `S256` pair using OS
/// randomness (`getrandom`).
pub fn generate_pkce() -> Result<PkceChallenge> {
    let mut entropy = [0u8; 32];
    getrandom::getrandom(&mut entropy)
        .map_err(|e| anyhow::anyhow!("Failed to generate PKCE randomness: {e}"))?;
    let code_verifier = base64url_encode_no_pad(&entropy);
    let code_challenge = compute_s256_challenge(&code_verifier);
    Ok(PkceChallenge {
        code_verifier,
        code_challenge,
    })
}

/// Percent-encode a query parameter value per RFC 3986 unreserved characters.
pub fn percent_encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0f));
        }
    }
    out
}

fn hex_upper(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'A' + (nibble - 10)) as char,
        _ => '0',
    }
}

/// Percent-decode an HTTP query component (`+` treated as space).
pub fn percent_decode_query_component(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (from_hex(bytes[i + 1]), from_hex(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn from_hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Build the OpenRouter OAuth 2.0 PKCE authorization URL.
pub fn build_openrouter_auth_url(callback_url: &str, code_challenge: &str) -> String {
    format!(
        "{}?callback_url={}&code_challenge={}&code_challenge_method=S256",
        OPENROUTER_AUTH_URL,
        percent_encode_query_component(callback_url),
        percent_encode_query_component(code_challenge),
    )
}

/// Parse an OAuth callback query string (without leading `?`) and extract `code`.
pub fn parse_callback_query(query: &str) -> Result<String> {
    let mut code: Option<String> = None;
    let mut oauth_error: Option<String> = None;
    let mut oauth_error_desc: Option<String> = None;

    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        let key = percent_decode_query_component(raw_k);
        let val = percent_decode_query_component(raw_v);
        match key.as_str() {
            "code" if !val.trim().is_empty() => code = Some(val.trim().to_string()),
            "error" if !val.trim().is_empty() => oauth_error = Some(val.trim().to_string()),
            "error_description" if !val.trim().is_empty() => {
                oauth_error_desc = Some(val.trim().to_string());
            }
            _ => {}
        }
    }

    if let Some(err) = oauth_error {
        if let Some(desc) = oauth_error_desc {
            anyhow::bail!("OpenRouter OAuth denied ({err}): {desc}");
        }
        anyhow::bail!("OpenRouter OAuth denied: {err}");
    }

    code.ok_or_else(|| anyhow::anyhow!("Missing 'code' parameter in OAuth callback query"))
}

/// Parse user-pasted input from `--no-browser` manual OAuth mode.
/// Accepts a raw authorization code, a `?code=...` query string, or a full
/// callback URL (`http://localhost:3000/callback?code=...`).
pub fn parse_callback_code_input(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Authorization code cannot be empty");
    }

    // Strip any URL fragment (#...).
    let without_fragment = trimmed.split('#').next().unwrap_or(trimmed).trim();

    if let Some((_, query)) = without_fragment.split_once('?') {
        return parse_callback_query(query);
    }

    if without_fragment.starts_with("code=")
        || without_fragment.starts_with("error=")
        || without_fragment.contains("&code=")
        || without_fragment.contains("&error=")
    {
        return parse_callback_query(without_fragment);
    }

    if without_fragment.contains("://") {
        anyhow::bail!("Pasted URL does not contain a '?code=...' query parameter");
    }

    if without_fragment.chars().any(char::is_whitespace) {
        anyhow::bail!("Invalid authorization code (contains unexpected whitespace)");
    }

    Ok(without_fragment.to_string())
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn http_html_response(status_line: &str, title: &str, heading: &str, body: &str) -> String {
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{}</title>\
         <style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:520px;\
         margin:4rem auto;padding:0 1.5rem;line-height:1.5;color:#111}}\
         h1{{font-size:1.35rem}}p{{color:#444}}</style></head><body>\
         <h1>{}</h1><p>{}</p></body></html>",
        escape_html(title),
        escape_html(heading),
        escape_html(body),
    );
    format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n{}",
        html.len(),
        html
    )
}

/// Wait for an OAuth redirect on an ephemeral `127.0.0.1:0` loopback listener,
/// returning the extracted authorization `code`. Ignores unrelated browser
/// requests like `/favicon.ico` and supports timeout & Ctrl-C cancellation.
pub async fn await_loopback_callback(listener: TcpListener, timeout: Duration) -> Result<String> {
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);

    loop {
        let accepted = tokio::select! {
            res = listener.accept() => res.context("Failed to accept OAuth loopback connection")?,
            _ = &mut deadline => {
                anyhow::bail!(
                    "Timed out waiting for OpenRouter OAuth callback after {}s. \
                     Retry with `cricket auth login openrouter --no-browser` if running headless.",
                    timeout.as_secs()
                );
            }
            ctrl = tokio::signal::ctrl_c() => {
                if ctrl.is_ok() {
                    anyhow::bail!("OpenRouter login cancelled (^C)");
                }
                continue;
            }
        };

        let (mut stream, _) = accepted;
        let mut buf = [0u8; 8192];
        let n = match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => n,
            _ => continue,
        };

        let req_text = String::from_utf8_lossy(&buf[..n]);
        let first_line = req_text.lines().next().unwrap_or("");
        let mut parts = first_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");

        if !method.eq_ignore_ascii_case("GET") {
            let resp = http_html_response(
                "405 Method Not Allowed",
                "Cricket Auth",
                "Method not allowed",
                "Expected GET callback request.",
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
            continue;
        }

        let (req_path, query) = match target.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (target, None),
        };

        // Ignore browser auxiliary requests like /favicon.ico.
        if req_path != "/callback" && req_path != "/" {
            let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
            continue;
        }

        match query.map(parse_callback_query) {
            Some(Ok(code)) => {
                let resp = http_html_response(
                    "200 OK",
                    "Cricket Auth Complete",
                    "Cricket authentication complete",
                    "You can close this browser tab and return to your terminal.",
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.flush().await;
                let _ = stream.shutdown().await;
                return Ok(code);
            }
            Some(Err(err)) => {
                let resp = http_html_response(
                    "400 Bad Request",
                    "Cricket Auth Failed",
                    "Authentication failed",
                    &err.to_string(),
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.flush().await;
                let _ = stream.shutdown().await;
                return Err(err);
            }
            None => {
                let resp = http_html_response(
                    "400 Bad Request",
                    "Cricket Auth",
                    "Missing authorization code",
                    "The callback URL did not include a ?code= parameter.",
                );
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
                continue;
            }
        }
    }
}

/// Exchange an OpenRouter OAuth 2.0 PKCE authorization `code` + `code_verifier`
/// for an OpenRouter API key at `exchange_url` (default:
/// [`OPENROUTER_KEYS_EXCHANGE_URL`]).
pub async fn exchange_openrouter_code(
    exchange_url: &str,
    code: &str,
    code_verifier: &str,
) -> Result<String> {
    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .context("Failed to create HTTP client for OpenRouter OAuth exchange")?;

    let payload = json!({
        "code": code.trim(),
        "code_verifier": code_verifier.trim(),
        "code_challenge_method": "S256",
    });

    let safe_url = redact_url_for_debug(exchange_url);
    let resp = client
        .post(exchange_url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            let msg = sanitize_oauth_error(&e.to_string(), code, code_verifier);
            anyhow::anyhow!("Failed to exchange OpenRouter OAuth code at {safe_url}: {msg}")
        })?;

    let status = resp.status();
    let body = resp.text().await.map_err(|e| {
        let msg = sanitize_oauth_error(&e.to_string(), code, code_verifier);
        anyhow::anyhow!("Failed to read OpenRouter OAuth response from {safe_url}: {msg}")
    })?;

    if !status.is_success() {
        let clean_body = sanitize_oauth_error(&body, code, code_verifier);
        let snippet: String = clean_body.chars().take(240).collect();
        anyhow::bail!(
            "OpenRouter OAuth key exchange failed at {safe_url} (HTTP {status}): {snippet}"
        );
    }

    let parsed: Value = serde_json::from_str(&body)
        .with_context(|| format!("Invalid JSON returned by OpenRouter OAuth endpoint {safe_url}"))?;
    let key = parsed
        .get("key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("OpenRouter OAuth response did not include a non-empty 'key' field")
        })?;

    security::register_secret(key);
    Ok(key.to_string())
}

fn sanitize_oauth_error(text: &str, code: &str, verifier: &str) -> String {
    let mut out = security::redact(text, None);
    for secret in [code.trim(), verifier.trim()] {
        if !secret.is_empty() {
            out = out.replace(secret, "<redacted>");
        }
    }
    out
}

fn browser_launch_spec(target_os: &str, url: &str) -> Option<(&'static str, Vec<String>)> {
    match target_os {
        "linux" => Some(("xdg-open", vec![url.to_string()])),
        "macos" => Some(("open", vec![url.to_string()])),
        "windows" => Some((
            "rundll32",
            vec!["url.dll,FileProtocolHandler".to_string(), url.to_string()],
        )),
        _ => None,
    }
}

fn try_open_browser(url: &str) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("DISPLAY")
            .filter(|v| !v.is_empty())
            .is_some()
            || std::env::var_os("WAYLAND_DISPLAY")
                .filter(|v| !v.is_empty())
                .is_some();
        if !has_display {
            anyhow::bail!("No DISPLAY/WAYLAND_DISPLAY available");
        }
    }

    let Some((program, args)) = browser_launch_spec(std::env::consts::OS, url) else {
        anyhow::bail!("Browser launch unsupported on this platform");
    };

    StdCommand::new(program)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to launch {program}"))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Live `/v1/models` key validation
// ---------------------------------------------------------------------------

/// Result of live API key validation against an endpoint (typically `GET /v1/models`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyValidation {
    /// Endpoint returned 2xx; includes model count when reported.
    Valid { model_count: Option<usize> },
    /// Endpoint rejected the credential (HTTP 401 or 403).
    Unauthorized { status: u16, detail: String },
    /// Network, timeout, 404/405, or 5xx error; credential validity is unknown.
    Indeterminate { reason: String },
    /// Validation was skipped for this provider (e.g. TypeSafe Jev).
    Skipped { reason: String },
}

/// Validate a Bearer API key against a `/v1/models` (or compatible) endpoint.
pub async fn validate_api_key(
    models_url: &str,
    api_key: &str,
    timeout_secs: u64,
) -> KeyValidation {
    let trimmed_key = api_key.trim();
    if trimmed_key.is_empty() {
        return KeyValidation::Unauthorized {
            status: 401,
            detail: "API key is empty".to_string(),
        };
    }

    let client = match Client::builder()
        .timeout(Duration::from_secs(timeout_secs.clamp(1, 30)))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            return KeyValidation::Indeterminate {
                reason: security::redact(&e.to_string(), Some(trimmed_key)),
            };
        }
    };

    let safe_url = redact_url_for_debug(models_url);
    let resp = match client
        .get(models_url)
        .bearer_auth(trimmed_key)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let mut msg = e.to_string();
            if let Some(u) = e.url() {
                msg = msg.replace(u.as_str(), &redact_url_for_debug(u.as_str()));
            }
            return KeyValidation::Indeterminate {
                reason: format!(
                    "Request to {safe_url} failed: {}",
                    security::redact(&msg, Some(trimmed_key))
                ),
            };
        }
    };

    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();

    if status.is_success() {
        let model_count = serde_json::from_str::<Value>(&body).ok().and_then(|v| {
            v.get("data")
                .and_then(Value::as_array)
                .or_else(|| v.get("models").and_then(Value::as_array))
                .map(Vec::len)
        });
        return KeyValidation::Valid { model_count };
    }

    let safe_body = security::redact(&body, Some(trimmed_key));
    let snippet: String = safe_body.trim().chars().take(180).collect();

    if status.as_u16() == 401 || status.as_u16() == 403 {
        let detail = if snippet.is_empty() {
            status.canonical_reason().unwrap_or("Unauthorized").to_string()
        } else {
            snippet
        };
        return KeyValidation::Unauthorized {
            status: status.as_u16(),
            detail,
        };
    }

    if status.as_u16() == 404 || status.as_u16() == 405 {
        return KeyValidation::Indeterminate {
            reason: format!(
                "{safe_url} returned HTTP {} (endpoint may not expose /v1/models)",
                status.as_u16()
            ),
        };
    }

    KeyValidation::Indeterminate {
        reason: if snippet.is_empty() {
            format!("{safe_url} returned HTTP {}", status.as_u16())
        } else {
            format!("{safe_url} returned HTTP {}: {snippet}", status.as_u16())
        },
    }
}

// ---------------------------------------------------------------------------
// Raw-mode masked terminal input (crossterm)
// ---------------------------------------------------------------------------

/// Panic-safe guard that enables raw mode and bracketed paste, restoring the
/// terminal unconditionally on drop.
struct RawModeGuard {
    bracketed_paste: bool,
}

impl RawModeGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("Failed to enable raw terminal mode for masked input")?;
        let bracketed_paste = execute!(io::stdout(), EnableBracketedPaste).is_ok();
        Ok(Self { bracketed_paste })
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if self.bracketed_paste {
            let _ = execute!(io::stdout(), DisableBracketedPaste);
        }
        let _ = disable_raw_mode();
    }
}

/// Outcome of feeding one terminal event into [`MaskedInputState`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum MaskedAction {
    Continue {
        /// Number of `*` characters to echo.
        echo_stars: usize,
        /// Number of `*` characters to erase from the terminal.
        erase_stars: usize,
    },
    Submit,
    Cancel,
}

/// Pure, testable state machine for raw-mode masked secret input.
#[derive(Default)]
struct MaskedInputState {
    chars: Vec<char>,
}

impl MaskedInputState {
    fn handle_event(&mut self, ev: Event) -> MaskedAction {
        match ev {
            Event::Key(KeyEvent {
                code,
                modifiers,
                kind,
                ..
            }) => {
                if kind == KeyEventKind::Release {
                    return MaskedAction::Continue {
                        echo_stars: 0,
                        erase_stars: 0,
                    };
                }
                match code {
                    KeyCode::Enter => MaskedAction::Submit,
                    KeyCode::Esc => MaskedAction::Cancel,
                    KeyCode::Char('c') | KeyCode::Char('C')
                        if modifiers.contains(KeyModifiers::CONTROL) =>
                    {
                        MaskedAction::Cancel
                    }
                    KeyCode::Char('d') | KeyCode::Char('D')
                        if modifiers.contains(KeyModifiers::CONTROL) =>
                    {
                        if self.chars.is_empty() {
                            MaskedAction::Cancel
                        } else {
                            MaskedAction::Submit
                        }
                    }
                    KeyCode::Char('u') | KeyCode::Char('U')
                        if modifiers.contains(KeyModifiers::CONTROL) =>
                    {
                        let count = self.chars.len();
                        self.chars.clear();
                        MaskedAction::Continue {
                            echo_stars: 0,
                            erase_stars: count,
                        }
                    }
                    KeyCode::Backspace => {
                        if self.chars.pop().is_some() {
                            MaskedAction::Continue {
                                echo_stars: 0,
                                erase_stars: 1,
                            }
                        } else {
                            MaskedAction::Continue {
                                echo_stars: 0,
                                erase_stars: 0,
                            }
                        }
                    }
                    KeyCode::Char(c)
                        if !modifiers.contains(KeyModifiers::CONTROL)
                            && !modifiers.contains(KeyModifiers::ALT)
                            && !c.is_control() =>
                    {
                        self.chars.push(c);
                        MaskedAction::Continue {
                            echo_stars: 1,
                            erase_stars: 0,
                        }
                    }
                    _ => MaskedAction::Continue {
                        echo_stars: 0,
                        erase_stars: 0,
                    },
                }
            }
            Event::Paste(text) => {
                let mut added = 0;
                for c in text.chars() {
                    if !c.is_control() {
                        self.chars.push(c);
                        added += 1;
                    }
                }
                MaskedAction::Continue {
                    echo_stars: added,
                    erase_stars: 0,
                }
            }
            _ => MaskedAction::Continue {
                echo_stars: 0,
                erase_stars: 0,
            },
        }
    }

    fn into_secret(self) -> String {
        self.chars.into_iter().collect::<String>().trim().to_string()
    }
}

/// Read a secret from the terminal in raw mode, displaying `*` masks for each
/// character and NEVER echoing the secret or touching rustyline history.
///
/// Fails cleanly with an actionable message if stdin is not a TTY.
pub fn read_masked_secret(prompt: &str) -> Result<String> {
    if !io::stdin().is_terminal() {
        anyhow::bail!(
            "Interactive masked credential entry requires a TTY terminal. \
             In non-interactive environments, export LLM_API_KEY (or provider-specific env vars \
             such as MISTRAL_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY, or JEV_API_KEY) instead."
        );
    }

    let mut stdout = io::stdout();
    write!(stdout, "{prompt}")?;
    stdout.flush()?;

    let _guard = RawModeGuard::enter()?;
    let mut state = MaskedInputState::default();

    loop {
        let ev = event::read().context("Failed reading terminal input")?;
        match state.handle_event(ev) {
            MaskedAction::Continue {
                echo_stars,
                erase_stars,
            } => {
                if erase_stars > 0 {
                    for _ in 0..erase_stars {
                        stdout.write_all(b"\x08 \x08")?;
                    }
                    stdout.flush()?;
                }
                if echo_stars > 0 {
                    for _ in 0..echo_stars {
                        stdout.write_all(b"*")?;
                    }
                    stdout.flush()?;
                }
            }
            MaskedAction::Submit => {
                stdout.write_all(b"\r\n")?;
                stdout.flush()?;
                let secret = state.into_secret();
                if secret.is_empty() {
                    anyhow::bail!("No credential entered");
                }
                return Ok(secret);
            }
            MaskedAction::Cancel => {
                stdout.write_all(b"^C\r\n")?;
                stdout.flush()?;
                anyhow::bail!("Login cancelled");
            }
        }
    }
}

/// Read a non-secret interactive line from TTY stdin (used for menus/base URLs),
/// cancelling cleanly on Ctrl-C even after `tokio::signal::ctrl_c()` has been
/// installed.
pub(crate) async fn prompt_tty_line(prompt: &str) -> Result<String> {
    if !io::stdin().is_terminal() {
        anyhow::bail!(
            "Interactive prompt requires a TTY terminal. Pass a provider explicitly or configure via environment variables."
        );
    }
    print!("{prompt}");
    io::stdout().flush()?;
    match crate::ui::read_stdin_line_cancellable(tokio::signal::ctrl_c())
        .await
        .context("Failed to read input")?
    {
        crate::ui::ReadLineOutcome::Line(line) => Ok(line.trim().to_string()),
        crate::ui::ReadLineOutcome::Eof => anyhow::bail!("Input closed (EOF)"),
        crate::ui::ReadLineOutcome::Cancelled => {
            println!();
            anyhow::bail!("Cancelled (^C)")
        }
    }
}

async fn prompt_yes_no_tty(prompt: &str) -> Result<bool> {
    let answer = prompt_tty_line(&format!("{prompt} [y/N] ")).await?;
    Ok(matches!(answer.to_ascii_lowercase().as_str(), "y" | "yes"))
}

// ---------------------------------------------------------------------------
// High-level guided login & logout flows
// ---------------------------------------------------------------------------

/// Result of a completed authentication flow.
#[derive(Debug, Clone)]
pub struct LoginResult {
    pub provider: String,
    pub auth_method: AuthMethod,
    #[allow(dead_code)]
    pub base_url: Option<String>,
    pub store_path: PathBuf,
    pub summary: String,
}

/// Run the client-secret-free OpenRouter OAuth 2.0 `S256` PKCE flow and store
/// the resulting API key atomically in `<cricket_home>/auth.json`.
pub async fn run_openrouter_pkce_login(
    cricket_home: &Path,
    no_browser: bool,
) -> Result<LoginResult> {
    let pkce = generate_pkce()?;

    let code = if no_browser {
        run_openrouter_manual_code_step(&pkce.code_challenge)?
    } else {
        match TcpListener::bind("127.0.0.1:0").await {
            Ok(listener) => {
                let port = listener
                    .local_addr()
                    .context("Failed to inspect loopback listener port")?
                    .port();
                let callback_url = format!("http://127.0.0.1:{port}/callback");
                let auth_url = build_openrouter_auth_url(&callback_url, &pkce.code_challenge);

                match try_open_browser(&auth_url) {
                    Ok(()) => {
                        println!("Opened your browser for OpenRouter OAuth 2.0 PKCE login.");
                        println!("If it did not open, visit:\n  {auth_url}");
                        println!(
                            "Waiting for loopback callback on http://127.0.0.1:{port}/callback (Ctrl-C to cancel)..."
                        );
                        await_loopback_callback(
                            listener,
                            Duration::from_secs(DEFAULT_OAUTH_TIMEOUT_SECS),
                        )
                        .await?
                    }
                    Err(err) => {
                        println!(
                            "Could not open a browser automatically ({err}); falling back to manual code paste."
                        );
                        drop(listener);
                        run_openrouter_manual_code_step(&pkce.code_challenge)?
                    }
                }
            }
            Err(err) => {
                println!(
                    "Could not start local loopback listener ({err}); falling back to manual code paste."
                );
                run_openrouter_manual_code_step(&pkce.code_challenge)?
            }
        }
    };

    println!("Exchanging authorization code for OpenRouter API key...");
    let api_key =
        exchange_openrouter_code(OPENROUTER_KEYS_EXCHANGE_URL, &code, &pkce.code_verifier).await?;

    let mut store = AuthStore::load_from(cricket_home)?;
    store.set_credential(
        "openrouter",
        api_key.clone(),
        AuthMethod::OauthPkce,
        Some(CatalogProvider::OpenRouter.default_api_url().to_string()),
    )?;
    let store_path = store.save_in(cricket_home)?;

    let preview = mask_key_preview(&api_key);
    let summary = format!(
        "Authenticated with OpenRouter via OAuth 2.0 PKCE ({preview}).\n\
         Saved credential atomically to {} (0o600).",
        store_path.display()
    );

    Ok(LoginResult {
        provider: "openrouter".to_string(),
        auth_method: AuthMethod::OauthPkce,
        base_url: Some(CatalogProvider::OpenRouter.default_api_url().to_string()),
        store_path,
        summary,
    })
}

fn run_openrouter_manual_code_step(code_challenge: &str) -> Result<String> {
    let auth_url = build_openrouter_auth_url(OPENROUTER_MANUAL_CALLBACK_URL, code_challenge);
    println!("Open this URL in any browser to authorize Cricket with OpenRouter:");
    println!("  {auth_url}");
    println!(
        "\nAfter approving, your browser will redirect to {OPENROUTER_MANUAL_CALLBACK_URL}?code=..."
    );
    println!("Copy either the authorization code or the full redirect URL and paste it below.");
    let pasted = read_masked_secret("Authorization code or callback URL: ")?;
    parse_callback_code_input(&pasted)
}

/// Guided raw-mode masked API key login with live `/v1/models` validation for
/// Mistral, OpenAI, OpenRouter (manual key), TypeSafe Jev, or custom endpoints.
pub async fn run_masked_key_login(
    cricket_home: &Path,
    provider_raw: &str,
    custom_base_url: Option<String>,
) -> Result<LoginResult> {
    let provider_key = normalize_provider_key(provider_raw)?;

    if matches!(provider_key.as_str(), "ollama" | "llamacpp") {
        anyhow::bail!(
            "{provider_key} runs locally and does not require API authentication. \
             Run `cricket local {provider_key}` to inspect your local server."
        );
    }

    let base_url = match custom_base_url {
        Some(u) if !u.trim().is_empty() => Some(u.trim().to_string()),
        _ => match provider_key.as_str() {
            "mistral" | "openai" => None,
            "openrouter" => Some(CatalogProvider::OpenRouter.default_api_url().to_string()),
            "jev" => {
                let entered = prompt_tty_line(
                    "TypeSafe Jev API URL (optional, press Enter to skip / use TYPESAFE_API_URL): ",
                )
                .await?;
                if entered.is_empty() {
                    None
                } else {
                    Some(entered)
                }
            }
            _ => {
                let entered = prompt_tty_line(&format!(
                    "Base API URL for '{provider_key}' (e.g. https://api.example.com/v1): "
                ))
                .await?;
                if entered.is_empty() {
                    None
                } else {
                    Some(entered)
                }
            }
        },
    };

    let api_key = read_masked_secret(&format!("Enter API key for {provider_key}: "))?;
    security::register_secret(&api_key);

    let validation = match default_models_url_for_provider(&provider_key, base_url.as_deref()) {
        Some(models_url) => {
            println!(
                "Validating key against {}...",
                redact_url_for_debug(&models_url)
            );
            validate_api_key(&models_url, &api_key, 10).await
        }
        None => KeyValidation::Skipped {
            reason: format!(
                "Skipping /v1/models validation for '{provider_key}' (no standard /v1/models endpoint)."
            ),
        },
    };

    let validation_note = match validation {
        KeyValidation::Valid { model_count } => match model_count {
            Some(n) => format!("Key verified ({n} models accessible)."),
            None => "Key verified.".to_string(),
        },
        KeyValidation::Unauthorized { status, detail } => {
            anyhow::bail!(
                "Credential rejected by provider (HTTP {status}): {detail}. Credential was not saved."
            );
        }
        KeyValidation::Indeterminate { reason } => {
            println!("Warning: could not verify credential: {reason}");
            if !prompt_yes_no_tty("Save credential anyway?").await? {
                anyhow::bail!("Cancelled without saving unverified credential.");
            }
            format!("Saved without live verification ({reason}).")
        }
        KeyValidation::Skipped { reason } => reason,
    };

    let mut store = AuthStore::load_from(cricket_home)?;
    store.set_credential(
        &provider_key,
        api_key.clone(),
        AuthMethod::ApiKey,
        base_url.clone(),
    )?;
    let store_path = store.save_in(cricket_home)?;
    let preview = mask_key_preview(&api_key);

    let summary = format!(
        "{validation_note}\nSaved '{provider_key}' credential ({preview}) to {} (0o600).",
        store_path.display()
    );

    Ok(LoginResult {
        provider: provider_key,
        auth_method: AuthMethod::ApiKey,
        base_url,
        store_path,
        summary,
    })
}

/// Interactive entry point for `cricket auth login [<provider>] [--no-browser]`
/// and `/auth login [<provider>] [--no-browser]`.
pub async fn run_interactive_login(
    cricket_home: &Path,
    provider: Option<&str>,
    no_browser: bool,
) -> Result<LoginResult> {
    match provider {
        Some(raw) => {
            let trimmed = raw.trim().to_ascii_lowercase();
            if trimmed == "custom" {
                let name = prompt_tty_line("Custom provider name (e.g. deepseek, groq, custom): ")
                    .await?;
                let chosen = if name.is_empty() {
                    "custom".to_string()
                } else {
                    name
                };
                return run_masked_key_login(cricket_home, &chosen, None).await;
            }
            if trimmed == "openrouter-key" {
                return run_masked_key_login(cricket_home, "openrouter", None).await;
            }
            let normalized = normalize_provider_key(&trimmed)?;
            if normalized == "openrouter" {
                run_openrouter_pkce_login(cricket_home, no_browser).await
            } else {
                run_masked_key_login(cricket_home, &normalized, None).await
            }
        }
        None => {
            println!("Select a provider to authenticate:");
            println!("  1) OpenRouter (OAuth 2.0 PKCE — recommended)");
            println!("  2) OpenRouter (manual API key)");
            println!("  3) Mistral (API key)");
            println!("  4) OpenAI (API key)");
            println!("  5) TypeSafe Jev (claim checker API key)");
            println!("  6) Custom OpenAI-compatible endpoint");
            let choice = prompt_tty_line("Choose [1-6]: ").await?;
            match choice.to_ascii_lowercase().as_str() {
                "1" | "openrouter" | "or" => {
                    run_openrouter_pkce_login(cricket_home, no_browser).await
                }
                "2" | "openrouter-key" => {
                    run_masked_key_login(cricket_home, "openrouter", None).await
                }
                "3" | "mistral" => run_masked_key_login(cricket_home, "mistral", None).await,
                "4" | "openai" => run_masked_key_login(cricket_home, "openai", None).await,
                "5" | "jev" | "typesafe" => run_masked_key_login(cricket_home, "jev", None).await,
                "6" | "custom" => {
                    let name =
                        prompt_tty_line("Custom provider name (e.g. deepseek, groq, custom): ")
                            .await?;
                    let chosen = if name.is_empty() {
                        "custom".to_string()
                    } else {
                        name
                    };
                    run_masked_key_login(cricket_home, &chosen, None).await
                }
                other => anyhow::bail!("Invalid selection '{other}' (expected 1-6)."),
            }
        }
    }
}

/// Remove stored credentials for `provider` from `<cricket_home>/auth.json`
/// atomically (rejecting symlinks), and report any remaining env vars or legacy
/// key files that may still provide credentials.
pub fn logout_provider(
    cricket_home: &Path,
    provider_raw: &str,
    codebase_path: &Path,
) -> Result<String> {
    logout_provider_with_env(cricket_home, provider_raw, codebase_path, |name| {
        std::env::var(name).ok()
    })
}

pub(crate) fn logout_provider_with_env<F>(
    cricket_home: &Path,
    provider_raw: &str,
    codebase_path: &Path,
    env_lookup: F,
) -> Result<String>
where
    F: Fn(&str) -> Option<String>,
{
    let provider_key = normalize_provider_key(provider_raw)?;
    if matches!(provider_key.as_str(), "ollama" | "llamacpp") {
        return Ok(format!(
            "{provider_key} is a local provider and has no stored credentials to remove."
        ));
    }

    let mut store = AuthStore::load_from(cricket_home)?;
    let removed = store.remove_credential(&provider_key)?;
    let auth_path = auth_store_path_in(cricket_home);
    if removed {
        store.save_in(cricket_home)?;
    }

    let mut notes = Vec::new();
    if provider_key != "jev"
        && env_lookup("LLM_API_KEY")
            .filter(|v| !v.trim().is_empty())
            .is_some()
    {
        notes.push("LLM_API_KEY is still set in your environment.".to_string());
    }
    for var in provider_env_vars(&provider_key) {
        if env_lookup(&var).filter(|v| !v.trim().is_empty()).is_some() {
            notes.push(format!("{var} is still set in your environment."));
        }
    }

    let legacy_names: Vec<String> = if provider_key == "jev" {
        vec!["key.jev".to_string(), "key.typesafe".to_string()]
    } else {
        vec![format!("key.{provider_key}"), "key".to_string()]
    };
    for root in [codebase_path, cricket_home] {
        for name in &legacy_names {
            let p = root.join(name);
            if p.is_file() {
                notes.push(format!("Legacy key file still exists at {}.", p.display()));
            }
        }
    }
    notes.dedup();

    let mut message = if removed {
        format!(
            "Removed '{provider_key}' credentials from {}.",
            auth_path.display()
        )
    } else {
        format!(
            "No stored credentials found for '{provider_key}' in {}.",
            auth_path.display()
        )
    };

    for note in notes {
        message.push_str("\nNote: ");
        message.push_str(&note);
    }

    Ok(message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn pkce_s256_matches_rfc7636_appendix_b_vector() {
        // RFC 7636 Appendix B test vector:
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(compute_s256_challenge(verifier), expected);
    }

    #[test]
    fn generate_pkce_produces_valid_random_s256_pairs() {
        let a = generate_pkce().unwrap();
        let b = generate_pkce().unwrap();

        assert_eq!(a.code_verifier.len(), 43);
        assert_eq!(a.code_challenge.len(), 43);
        assert_ne!(a.code_verifier, b.code_verifier);
        assert_ne!(a.code_challenge, b.code_challenge);
        assert_eq!(compute_s256_challenge(&a.code_verifier), a.code_challenge);
        assert!(a
            .code_verifier
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')));

        // Debug must redact verifier.
        let dbg = format!("{a:?}");
        assert!(!dbg.contains(&a.code_verifier), "{dbg}");
        assert!(dbg.contains("<redacted>"), "{dbg}");
    }

    #[test]
    fn openrouter_auth_url_and_callback_parsing() {
        let url = build_openrouter_auth_url("http://127.0.0.1:43210/callback", "chal_ABC-123");
        assert!(url.starts_with("https://openrouter.ai/auth?"));
        assert!(url.contains("callback_url=http%3A%2F%2F127.0.0.1%3A43210%2Fcallback"));
        assert!(url.contains("code_challenge=chal_ABC-123"));
        assert!(url.contains("code_challenge_method=S256"));

        // Direct query parsing
        assert_eq!(
            parse_callback_query("code=or_auth_code_123&state=ok").unwrap(),
            "or_auth_code_123"
        );
        assert_eq!(
            parse_callback_query("foo=1&code=abc%2Bdef%3D").unwrap(),
            "abc+def="
        );

        // Error query handling
        let err = parse_callback_query("error=access_denied&error_description=User+cancelled")
            .unwrap_err()
            .to_string();
        assert!(err.contains("access_denied"), "{err}");
        assert!(err.contains("User cancelled"), "{err}");

        // Missing code
        assert!(parse_callback_query("foo=bar").is_err());

        // Full URL paste parsing (--no-browser)
        assert_eq!(
            parse_callback_code_input("http://localhost:3000/callback?code=pasted_code_99#frag")
                .unwrap(),
            "pasted_code_99"
        );
        assert_eq!(
            parse_callback_code_input("?code=query_only_code").unwrap(),
            "query_only_code"
        );
        assert_eq!(
            parse_callback_code_input("code=bare_kv_code&x=1").unwrap(),
            "bare_kv_code"
        );
        assert_eq!(
            parse_callback_code_input("  raw_oauth_code_42  ").unwrap(),
            "raw_oauth_code_42"
        );
        assert!(parse_callback_code_input("   ").is_err());
        assert!(parse_callback_code_input("http://localhost:3000/callback").is_err());
    }

    #[tokio::test]
    async fn loopback_callback_server_ignores_favicon_and_extracts_code() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            await_loopback_callback(listener, Duration::from_secs(5)).await
        });

        // 1. Browser requests /favicon.ico first -> server returns 404 and keeps waiting.
        let client = Client::new();
        let fav = client
            .get(format!("http://{addr}/favicon.ico"))
            .send()
            .await
            .unwrap();
        assert_eq!(fav.status().as_u16(), 404);

        // 2. OAuth provider redirects to /callback?code=...
        let cb = client
            .get(format!("http://{addr}/callback?code=pkce_loopback_code_77"))
            .send()
            .await
            .unwrap();
        assert_eq!(cb.status().as_u16(), 200);
        let html = cb.text().await.unwrap();
        assert!(html.contains("authentication complete"), "{html}");
        assert!(!html.contains("pkce_loopback_code_77"), "HTML must not echo code");

        let code = server.await.unwrap().unwrap();
        assert_eq!(code, "pkce_loopback_code_77");
    }

    #[tokio::test]
    async fn loopback_callback_server_returns_error_on_oauth_denial() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            await_loopback_callback(listener, Duration::from_secs(5)).await
        });

        let client = Client::new();
        let cb = client
            .get(format!(
                "http://{addr}/callback?error=access_denied&error_description=rejected"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(cb.status().as_u16(), 400);

        let err = server.await.unwrap().unwrap_err().to_string();
        assert!(err.contains("access_denied"), "{err}");
    }

    #[tokio::test]
    async fn wiremock_openrouter_pkce_code_exchange_success_and_error() {
        let server = MockServer::start().await;
        let issued_key = "sk-or-v1-wiremock-exchange-key-991122";

        Mock::given(method("POST"))
            .and(path("/api/v1/auth/keys"))
            .and(body_json(json!({
                "code": "auth-code-abc",
                "code_verifier": "verifier-xyz-123",
                "code_challenge_method": "S256"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "key": issued_key
            })))
            .expect(1)
            .mount(&server)
            .await;

        let url = format!("{}/api/v1/auth/keys", server.uri());
        let key = exchange_openrouter_code(&url, "auth-code-abc", "verifier-xyz-123")
            .await
            .unwrap();
        assert_eq!(key, issued_key);

        // Exchanged key must immediately be registered with security::redact.
        let redacted = security::redact(&format!("leaked={issued_key}"), None);
        security::unregister_secret(issued_key);
        assert_eq!(redacted, "leaked=<redacted>");

        // Error case: HTTP 400 must sanitize code & verifier from error text.
        let err_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/v1/auth/keys"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string("invalid code=secret-code-99 verifier=secret-ver-88"),
            )
            .mount(&err_server)
            .await;
        let err_url = format!("{}/api/v1/auth/keys", err_server.uri());
        let err = exchange_openrouter_code(&err_url, "secret-code-99", "secret-ver-88")
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("secret-code-99"), "{err}");
        assert!(!err.contains("secret-ver-88"), "{err}");
        assert!(err.contains("400"), "{err}");
    }

    #[tokio::test]
    async fn wiremock_live_models_key_validation_outcomes() {
        let secret = "sk-live-validate-dummy-887766";

        // 200 OK with models list
        let ok_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", format!("Bearer {secret}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "mistral-small-latest"}, {"id": "devstral-small-latest"}]
            })))
            .mount(&ok_server)
            .await;
        let ok_res =
            validate_api_key(&format!("{}/v1/models", ok_server.uri()), secret, 5).await;
        assert_eq!(ok_res, KeyValidation::Valid { model_count: Some(2) });

        // 401 Unauthorized (redacts echoed key if any)
        let unauth_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_string(format!("Invalid key: {secret}")),
            )
            .mount(&unauth_server)
            .await;
        let unauth_res =
            validate_api_key(&format!("{}/v1/models", unauth_server.uri()), secret, 5).await;
        match unauth_res {
            KeyValidation::Unauthorized { status, detail } => {
                assert_eq!(status, 401);
                assert!(!detail.contains(secret), "401 detail must redact secret: {detail}");
                assert!(detail.contains("<redacted>"), "{detail}");
            }
            other => panic!("expected Unauthorized, got {other:?}"),
        }

        // 503 Server error -> Indeterminate
        let err_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(503).set_body_string("upstream unavailable"))
            .mount(&err_server)
            .await;
        let err_res =
            validate_api_key(&format!("{}/v1/models", err_server.uri()), secret, 5).await;
        match err_res {
            KeyValidation::Indeterminate { reason } => {
                assert!(reason.contains("503"), "{reason}");
            }
            other => panic!("expected Indeterminate, got {other:?}"),
        }

        // Unreachable network address -> Indeterminate (never panics or leaks key)
        let net_res = validate_api_key("http://127.0.0.1:1/v1/models", secret, 1).await;
        match net_res {
            KeyValidation::Indeterminate { reason } => {
                assert!(!reason.contains(secret), "{reason}");
            }
            other => panic!("expected Indeterminate on network failure, got {other:?}"),
        }
    }

    #[test]
    fn auth_store_atomic_save_load_logout_permissions_and_redaction() {
        let dir = tempfile::tempdir().unwrap();
        let mistral_key = "sk-mistral-auth-store-test-554433";
        let jev_key = "ts-jev-auth-store-test-221100";

        let mut store = AuthStore::default();
        store
            .set_credential("mistral", mistral_key.to_string(), AuthMethod::ApiKey, None)
            .unwrap();
        store
            .set_credential(
                "typesafe",
                jev_key.to_string(),
                AuthMethod::ApiKey,
                Some("https://api.typesafe.example/v1/systemone".to_string()),
            )
            .unwrap();

        let saved_path = store.save_in(dir.path()).unwrap();
        assert_eq!(saved_path, dir.path().join("auth.json"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&saved_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "auth.json must have 0o600 permissions");
        }

        // Debug impl must never leak raw secrets.
        let dbg = format!("{store:?}");
        assert!(!dbg.contains(mistral_key), "{dbg}");
        assert!(!dbg.contains(jev_key), "{dbg}");
        assert!(dbg.contains("<redacted>"), "{dbg}");

        // Clear from registry then verify load_from re-registers all loaded tokens.
        security::unregister_secret(mistral_key);
        security::unregister_secret(jev_key);

        let loaded = AuthStore::load_from(dir.path()).unwrap();
        assert_eq!(loaded.get("mistral").unwrap().1.api_key, mistral_key);
        assert_eq!(loaded.get("jev").unwrap().1.api_key, jev_key);
        assert_eq!(loaded.get("typesafe").unwrap().1.api_key, jev_key);

        assert_eq!(
            security::redact(&format!("m={mistral_key} j={jev_key}"), None),
            "m=<redacted> j=<redacted>"
        );

        // Logout removes provider atomically and notes remaining env/legacy files.
        let legacy = dir.path().join("key.mistral");
        fs::write(&legacy, "legacy-secret").unwrap();
        let msg = logout_provider_with_env(dir.path(), "mistral", dir.path(), |var| {
            if var == "MISTRAL_API_KEY" {
                Some("env-val".to_string())
            } else {
                None
            }
        })
        .unwrap();
        assert!(msg.contains("Removed 'mistral'"), "{msg}");
        assert!(msg.contains("MISTRAL_API_KEY"), "{msg}");
        assert!(msg.contains("key.mistral"), "{msg}");
        assert!(!msg.contains(mistral_key), "{msg}");

        let reloaded = AuthStore::load_from(dir.path()).unwrap();
        assert!(reloaded.get("mistral").is_none());
        assert!(reloaded.get("jev").is_some());

        security::unregister_secret(mistral_key);
        security::unregister_secret(jev_key);
    }

    #[cfg(unix)]
    #[test]
    fn auth_store_rejects_symlinks_on_file_and_parent_dir() {
        let dir = tempfile::tempdir().unwrap();
        let real_file = dir.path().join("real.json");
        fs::write(&real_file, r#"{"version":1,"providers":{}}"#).unwrap();
        std::os::unix::fs::symlink(&real_file, dir.path().join("auth.json")).unwrap();

        let load_err = AuthStore::load_from(dir.path()).unwrap_err().to_string();
        assert!(load_err.contains("symlink"), "{load_err}");

        let save_err = AuthStore::default()
            .save_in(dir.path())
            .unwrap_err()
            .to_string();
        assert!(save_err.contains("symlink"), "{save_err}");

        // Symlinked parent directory must also be rejected on load and save.
        let real_home = dir.path().join("real_home");
        fs::create_dir_all(&real_home).unwrap();
        let link_home = dir.path().join("link_home");
        std::os::unix::fs::symlink(&real_home, &link_home).unwrap();

        let dir_load_err = AuthStore::load_from(&link_home).unwrap_err().to_string();
        assert!(dir_load_err.contains("symlink"), "{dir_load_err}");

        let dir_save_err = AuthStore::default()
            .save_in(&link_home)
            .unwrap_err()
            .to_string();
        assert!(dir_save_err.contains("symlink"), "{dir_save_err}");
    }

    #[test]
    fn masked_input_state_handles_typing_backspace_paste_ctrl_u_and_cancel() {
        let press = |code, modifiers| {
            Event::Key(KeyEvent {
                code,
                modifiers,
                kind: KeyEventKind::Press,
                state: event::KeyEventState::NONE,
            })
        };

        let mut st = MaskedInputState::default();
        assert_eq!(
            st.handle_event(press(KeyCode::Char('s'), KeyModifiers::NONE)),
            MaskedAction::Continue {
                echo_stars: 1,
                erase_stars: 0
            }
        );
        assert_eq!(
            st.handle_event(press(KeyCode::Char('k'), KeyModifiers::NONE)),
            MaskedAction::Continue {
                echo_stars: 1,
                erase_stars: 0
            }
        );
        assert_eq!(
            st.handle_event(press(KeyCode::Backspace, KeyModifiers::NONE)),
            MaskedAction::Continue {
                echo_stars: 0,
                erase_stars: 1
            }
        );
        assert_eq!(
            st.handle_event(Event::Paste("k-123\r\n".to_string())),
            MaskedAction::Continue {
                echo_stars: 5,
                erase_stars: 0
            }
        );
        assert_eq!(
            st.handle_event(press(KeyCode::Enter, KeyModifiers::NONE)),
            MaskedAction::Submit
        );
        assert_eq!(st.into_secret(), "sk-123");

        // Ctrl-U clears and Ctrl-C cancels.
        let mut st2 = MaskedInputState::default();
        st2.handle_event(Event::Paste("abcd".to_string()));
        assert_eq!(
            st2.handle_event(press(KeyCode::Char('u'), KeyModifiers::CONTROL)),
            MaskedAction::Continue {
                echo_stars: 0,
                erase_stars: 4
            }
        );
        assert_eq!(
            st2.handle_event(press(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            MaskedAction::Cancel
        );
    }

    #[test]
    fn mask_key_preview_never_exposes_raw_key() {
        assert_eq!(mask_key_preview("short"), "****");
        assert_eq!(mask_key_preview("12345678901"), "****");
        let full = "sk-or-v1-abcdef1234567890";
        let masked = mask_key_preview(full);
        assert_eq!(masked, "sk-o...7890");
        assert!(!masked.contains("abcdef"));
    }

    #[test]
    fn windows_browser_launch_avoids_cmd_and_preserves_ampersand_query_params() {
        let oauth_url = "https://openrouter.ai/auth?callback_url=http%3A%2F%2F127.0.0.1%3A3000%2Fcb&code_challenge=abc123&code_challenge_method=S256";
        let (prog, args) = browser_launch_spec("windows", oauth_url).unwrap();
        assert_eq!(prog, "rundll32");
        assert_ne!(prog, "cmd");
        assert_eq!(
            args,
            vec![
                "url.dll,FileProtocolHandler".to_string(),
                oauth_url.to_string(),
            ]
        );
        assert_eq!(
            browser_launch_spec("linux", oauth_url),
            Some(("xdg-open", vec![oauth_url.to_string()]))
        );
        assert_eq!(
            browser_launch_spec("macos", oauth_url),
            Some(("open", vec![oauth_url.to_string()]))
        );
        assert!(browser_launch_spec("plan9", oauth_url).is_none());
    }
}
