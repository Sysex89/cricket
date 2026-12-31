use anyhow::{Context, Result};
use log::debug;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::catalog::CatalogProvider;

/// Supported LLM provider transports.
#[derive(
    Copy,
    Clone,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    clap::ValueEnum,
    Debug,
    Serialize,
    Deserialize,
)]
pub enum Provider {
    /// Mistral AI API
    Mistral,
    /// OpenAI-compatible API
    Openai,
    /// Local Ollama instance
    Ollama,
    /// Local llama.cpp (`llama-server`) instance
    #[value(alias = "llama.cpp", alias = "llama-cpp", alias = "llama-server")]
    Llamacpp,
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Provider::Mistral => write!(f, "mistral"),
            Provider::Openai => write!(f, "openai"),
            Provider::Ollama => write!(f, "ollama"),
            Provider::Llamacpp => write!(f, "llamacpp"),
        }
    }
}

/// A named self-hosted or remote GPU endpoint stored under
/// `[endpoints.<name>]` in `$CRICKET_HOME/config.toml` (never loaded from target
/// repositories).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EndpointProfile {
    /// Base URL or chat endpoint URL (e.g. `https://gpu-box.tailnet.ts.net`,
    /// `http://192.168.1.42:8080`, `http://10.0.0.12:8000`).
    /// Optional when `ssh` + `remote_port` are configured (connects over the
    /// ephemeral local forwarded port).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Backend transport: `"llamacpp"`, `"ollama"`, or `"openai"` (covers
    /// vLLM, SGLang, LM Studio, `llama-swap`, Tailscale Aperture).
    pub provider: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_threshold: Option<usize>,
    /// Optional SSH target (`user@gpu-box` or `~/.ssh/config` Host alias) for
    /// opening an ephemeral `ssh -N -L` tunnel on demand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh: Option<String>,
    /// Remote loopback port to forward over `ssh` (e.g. `8080`, `11434`, `8000`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_port: Option<u16>,
}

impl EndpointProfile {
    /// Parse the profile's `provider` field into a [`CatalogProvider`].
    pub fn catalog_provider(&self) -> Result<CatalogProvider> {
        CatalogProvider::parse(&self.provider).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid provider '{}' in endpoint profile (expected: llamacpp, ollama, openai, mistral, openrouter)",
                self.provider
            )
        })
    }

    /// Whether this endpoint requires an ephemeral SSH tunnel to connect.
    pub fn uses_ssh_tunnel(&self) -> bool {
        self.ssh
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }
}

/// Normalize a self-hosted base URL (such as `https://gpu-box.ts.net` or
/// `http://10.0.0.12:8000`) into the provider's concrete chat endpoint URL.
pub fn normalize_endpoint_chat_url(provider: Provider, raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    match provider {
        Provider::Ollama => {
            if trimmed.ends_with("/api/chat") {
                trimmed.to_string()
            } else {
                format!("{}/api/chat", crate::local::ollama_base_url(trimmed))
            }
        }
        Provider::Llamacpp => normalize_llamacpp_chat_url(Some(trimmed)),
        Provider::Openai | Provider::Mistral => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_string()
            } else if trimmed.ends_with("/v1") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            }
        }
    }
}

/// Validate a named endpoint identifier for `[endpoints.<name>]` in `config.toml`.
pub fn validate_endpoint_name(raw: &str) -> Result<String> {
    let name = raw.trim().to_ascii_lowercase();
    anyhow::ensure!(!name.is_empty(), "Endpoint name cannot be empty");
    anyhow::ensure!(
        name.len() <= 48,
        "Endpoint name '{raw}' is too long (max 48 characters)"
    );
    let bytes = name.as_bytes();
    anyhow::ensure!(
        bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit(),
        "Endpoint name '{raw}' must start with a letter or digit"
    );
    anyhow::ensure!(
        bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_')),
        "Endpoint name '{raw}' may only contain lowercase letters, digits, '-' and '_'"
    );
    const RESERVED: &[&str] = &[
        "localhost",
        "status",
        "add",
        "remove",
        "rm",
        "use",
        "list",
        "ollama",
        "llamacpp",
        "tailscale",
        "wizard",
    ];
    anyhow::ensure!(
        !RESERVED.contains(&name.as_str()),
        "Endpoint name '{name}' is reserved; choose another name (e.g. 'home-gpu', 'gpu-box')"
    );
    Ok(name)
}

/// Canonical key used inside `$CRICKET_HOME/auth.json` for a named endpoint's
/// optional bearer token (`endpoint.<name>`).
pub fn endpoint_auth_key(endpoint_name: &str) -> String {
    format!("endpoint.{}", endpoint_name.trim().to_ascii_lowercase())
}

/// Resolve an optional bearer token for a named self-hosted endpoint.
///
/// Precedence: `--api-key` > `$CRICKET_HOME/auth.json["endpoint.<name>"]`.
/// Deliberately never falls back to `LLM_API_KEY` or generic `key` files so
/// cloud API keys are never sent to a self-hosted GPU server.
pub fn resolve_endpoint_api_key_with_source(
    endpoint_name: &str,
    explicit: Option<String>,
    cricket_home: &Path,
) -> (Option<String>, ApiKeySource) {
    if let Some(key) = explicit {
        let key = key.trim();
        if !key.is_empty() {
            crate::security::register_secret(key);
            return (Some(key.to_string()), ApiKeySource::ExplicitFlag);
        }
    }
    let auth_key = endpoint_auth_key(endpoint_name);
    match crate::auth::AuthStore::load_from(cricket_home) {
        Ok(store) => {
            if let Some((matched, cred)) = store.get(&auth_key) {
                let key = cred.api_key.trim();
                if !key.is_empty() {
                    crate::security::register_secret(key);
                    let path = crate::auth::auth_store_path_in(cricket_home);
                    return (
                        Some(key.to_string()),
                        ApiKeySource::AuthStore {
                            path,
                            provider: matched.to_string(),
                        },
                    );
                }
            }
        }
        Err(e) => {
            log::warn!("Skipping auth.json during endpoint key resolution: {e}");
        }
    }
    (None, ApiKeySource::None)
}

/// Persistent user configuration loaded from `$CRICKET_HOME/config.toml`
/// (default `~/.cricket/config.toml`).
///
/// Precedence is strictly: CLI flags > env vars > `config.toml` > compiled defaults.
/// Never store API keys in `config.toml` — credentials live in env vars,
/// `~/.cricket/auth.json` (Phase 2), or `key.<provider>` files.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UserConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_iterations: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_threshold: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict_tools: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_save: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verify_cmd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_tui: Option<bool>,
    /// Named self-hosted / remote GPU endpoint profiles (`[endpoints.<name>]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub endpoints: BTreeMap<String, EndpointProfile>,
}

/// Path to the user configuration file (`$CRICKET_HOME/config.toml`).
pub fn user_config_path() -> PathBuf {
    crate::session::cricket_home().join("config.toml")
}

/// Load `$CRICKET_HOME/config.toml` if present, rejecting symlinks.
pub fn load_user_config() -> Result<UserConfig> {
    load_user_config_from(&crate::session::cricket_home())
}

fn check_config_dir_for_load(dir: &Path) -> Result<bool> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to load config from symlinked directory: {}",
                    dir.display()
                );
            }
            if !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Config directory path is not a directory: {}",
                    dir.display()
                );
            }
            Ok(true)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(anyhow::anyhow!(e))
            .with_context(|| format!("Failed to inspect config directory {}", dir.display())),
    }
}

fn ensure_safe_config_dir_for_save(dir: &Path) -> Result<()> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to save config inside symlinked directory: {}",
                    dir.display()
                );
            }
            if !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Config directory path is not a directory: {}",
                    dir.display()
                );
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(dir)
                .with_context(|| format!("Failed to create config directory {}", dir.display()))?;
            let meta = fs::symlink_metadata(dir).with_context(|| {
                format!("Failed to verify config directory {}", dir.display())
            })?;
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                anyhow::bail!(
                    "Refusing to save config inside unsafe directory: {}",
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
                .with_context(|| format!("Failed to inspect config directory {}", dir.display()));
        }
    }
    Ok(())
}

/// Load `config.toml` from an explicit directory (rejecting symlinked parent
/// directories and symlinked `config.toml`).
pub fn load_user_config_from(dir: &Path) -> Result<UserConfig> {
    if !check_config_dir_for_load(dir)? {
        return Ok(UserConfig::default());
    }
    let path = dir.join("config.toml");
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(UserConfig::default()),
        Err(e) => {
            return Err(anyhow::anyhow!(e))
                .with_context(|| format!("Failed to inspect config file {}", path.display()));
        }
    };

    if meta.file_type().is_symlink() {
        anyhow::bail!(
            "Refusing to load symlinked config file: {}",
            path.display()
        );
    }
    if !meta.file_type().is_file() {
        anyhow::bail!(
            "Config path is not a regular file: {}",
            path.display()
        );
    }

    let raw = fs::read_to_string(&path)
        .with_context(|| format!("Failed to read config file {}", path.display()))?;
    let parsed: UserConfig = toml::from_str(&raw)
        .with_context(|| format!("Failed to parse TOML config file {}", path.display()))?;
    Ok(parsed)
}

/// Atomically save `config.toml` in an explicit directory with `0o600` permissions,
/// rejecting symlinked parent directories and symlink destinations.
pub fn save_user_config_in(dir: &Path, cfg: &UserConfig) -> Result<PathBuf> {
    ensure_safe_config_dir_for_save(dir)?;
    let path = dir.join("config.toml");
    if let Ok(meta) = fs::symlink_metadata(&path) {
        if meta.file_type().is_symlink() {
            anyhow::bail!(
                "Refusing to overwrite symlinked config file: {}",
                path.display()
            );
        }
        if !meta.file_type().is_file() {
            anyhow::bail!(
                "Refusing to overwrite non-file config path: {}",
                path.display()
            );
        }
    }

    let serialized =
        toml::to_string_pretty(cfg).context("Failed to serialize config.toml")?;

    let mut temp = tempfile::Builder::new()
        .prefix(".config-")
        .suffix(".tmp")
        .tempfile_in(dir)
        .with_context(|| format!("Failed to create temp file in {}", dir.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o600))
            .context("Failed to set 0o600 permissions on config.toml temp file")?;
    }

    temp.as_file_mut()
        .write_all(serialized.as_bytes())
        .context("Failed to write config.toml")?;
    temp.as_file()
        .sync_all()
        .context("Failed to sync config.toml")?;
    temp.persist(&path)
        .map_err(|e| e.error)
        .with_context(|| format!("Failed to persist config file {}", path.display()))?;

    #[cfg(unix)]
    {
        let _ = File::open(dir).and_then(|d| d.sync_all());
    }

    Ok(path)
}

/// Describes where an active API key was resolved from (never contains the secret).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApiKeySource {
    ExplicitFlag,
    EnvVar(String),
    AuthStore {
        path: PathBuf,
        provider: String,
    },
    ProjectKeyFile(PathBuf),
    HomeKeyFile(PathBuf),
    None,
}

impl fmt::Display for ApiKeySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ApiKeySource::ExplicitFlag => write!(f, "--api-key"),
            ApiKeySource::EnvVar(var) => write!(f, "env ({var})"),
            ApiKeySource::AuthStore { path, provider } => {
                write!(f, "auth.json [{provider}] ({})", path.display())
            }
            ApiKeySource::ProjectKeyFile(p) => write!(f, "project file ({})", p.display()),
            ApiKeySource::HomeKeyFile(p) => write!(f, "home file ({})", p.display()),
            ApiKeySource::None => write!(f, "not configured"),
        }
    }
}

/// Infer the canonical credential key name (e.g. `"mistral"`, `"openrouter"`,
/// `"openai"`, `"ollama"`, `"llamacpp"`) from a runtime [`Provider`] and
/// optional endpoint URL.
pub(crate) fn credential_provider_name(provider: Provider, api_url: Option<&str>) -> &'static str {
    CatalogProvider::from_config(provider, api_url).as_str()
}

/// Endpoint-aware API key resolver along with its non-secret source description
/// using the full Phase 2 precedence chain:
///
/// 1. `--api-key` (explicit CLI flag)
/// 2. Environment variables (`LLM_API_KEY`, then provider-specific env vars such
///    as `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`; for Jev:
///    `JEV_API_KEY`, `TYPESAFE_API_KEY`)
/// 3. `$CRICKET_HOME/auth.json` (`~/.cricket/auth.json`)
/// 4. Legacy `key.<provider>` / `key` files in the project root, then
///    `$CRICKET_HOME`
pub fn resolve_api_key_with_source_for_endpoint(
    provider: Provider,
    api_url: Option<&str>,
    explicit: Option<String>,
    codebase_path: &Path,
) -> (Option<String>, ApiKeySource) {
    let provider_name = credential_provider_name(provider, api_url);
    resolve_provider_api_key_with_source(
        provider_name,
        explicit,
        codebase_path,
        &crate::session::cricket_home(),
    )
}

/// Resolve an API key by canonical provider name (`mistral`, `openrouter`,
/// `openai`, `jev`, custom provider, etc.) using real process environment vars.
pub fn resolve_provider_api_key_with_source(
    provider_name: &str,
    explicit: Option<String>,
    codebase_path: &Path,
    cricket_home: &Path,
) -> (Option<String>, ApiKeySource) {
    resolve_provider_api_key_with_source_env(
        provider_name,
        explicit,
        codebase_path,
        cricket_home,
        |var| std::env::var(var).ok(),
    )
}

/// Resolve the TypeSafe Jev claim-checker API key using the exact precedence:
/// `--judge-api-key` > `JEV_API_KEY` > `TYPESAFE_API_KEY` >
/// `$CRICKET_HOME/auth.json` (`jev`/`typesafe`) > legacy `key.jev`/`key.typesafe`.
pub fn resolve_judge_api_key_with_source(
    explicit: Option<String>,
    codebase_path: &Path,
    cricket_home: &Path,
) -> (Option<String>, ApiKeySource) {
    resolve_provider_api_key_with_source("jev", explicit, codebase_path, cricket_home)
}

/// Core precedence resolver parameterized on environment lookup so unit tests
/// remain completely deterministic and hermetic.
pub(crate) fn resolve_provider_api_key_with_source_env<F>(
    provider_name: &str,
    explicit: Option<String>,
    codebase_path: &Path,
    cricket_home: &Path,
    env_lookup: F,
) -> (Option<String>, ApiKeySource)
where
    F: Fn(&str) -> Option<String>,
{
    let normalized = crate::auth::normalize_provider_key(provider_name)
        .unwrap_or_else(|_| provider_name.trim().to_ascii_lowercase());
    let is_jev = normalized == "jev";

    // 1. Explicit CLI flag (`--api-key` / `--judge-api-key`).
    if let Some(key) = explicit {
        let key = key.trim();
        if !key.is_empty() {
            crate::security::register_secret(key);
            return (Some(key.to_string()), ApiKeySource::ExplicitFlag);
        }
    }

    // 2. Environment variables (`LLM_API_KEY` for main LLM providers, then
    //    provider-specific env vars such as `MISTRAL_API_KEY`,
    //    `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `JEV_API_KEY`/`TYPESAFE_API_KEY`).
    let mut env_candidates = Vec::new();
    if !is_jev && !matches!(normalized.as_str(), "ollama" | "llamacpp") {
        env_candidates.push("LLM_API_KEY".to_string());
    }
    env_candidates.extend(crate::auth::provider_env_vars(&normalized));
    for var in env_candidates {
        if let Some(raw) = env_lookup(&var) {
            let key = raw.trim();
            if !key.is_empty() {
                crate::security::register_secret(key);
                debug!("Loaded API key for '{}' from env {}", normalized, var);
                return (Some(key.to_string()), ApiKeySource::EnvVar(var));
            }
        }
    }

    // 3. `$CRICKET_HOME/auth.json` (`0o600` credential store, symlink-safe).
    match crate::auth::AuthStore::load_from(cricket_home) {
        Ok(store) => {
            if let Some((matched_provider, cred)) = store.get(&normalized) {
                let key = cred.api_key.trim();
                if !key.is_empty() {
                    crate::security::register_secret(key);
                    let path = crate::auth::auth_store_path_in(cricket_home);
                    debug!(
                        "Loaded API key for '{}' from {}",
                        matched_provider,
                        path.display()
                    );
                    return (
                        Some(key.to_string()),
                        ApiKeySource::AuthStore {
                            path,
                            provider: matched_provider.to_string(),
                        },
                    );
                }
            }
        }
        Err(e) => {
            log::warn!("Skipping auth.json during key resolution: {e}");
        }
    }

    // 4. Legacy `key.<provider>` / `key` files in project root, then `$CRICKET_HOME`.
    // Local servers (`ollama`, `llamacpp`) never fall back to a generic `key` file
    // so cloud API keys are never accidentally sent to localhost.
    let legacy_names: Vec<String> = if is_jev {
        vec!["key.jev".to_string(), "key.typesafe".to_string()]
    } else if matches!(normalized.as_str(), "ollama" | "llamacpp") {
        vec![format!("key.{normalized}")]
    } else if normalized == "openrouter" {
        vec![
            "key.openrouter".to_string(),
            "key.openai".to_string(),
            "key".to_string(),
        ]
    } else {
        vec![format!("key.{normalized}"), "key".to_string()]
    };

    for (root, is_home) in [(codebase_path, false), (cricket_home, true)] {
        for name in &legacy_names {
            let path = root.join(name);
            if let Some(content) = read_regular_key_file(&path) {
                let key = content.trim();
                if !key.is_empty() {
                    crate::security::register_secret(key);
                    debug!("Loaded API key from {}", path.display());
                    let source = if is_home {
                        ApiKeySource::HomeKeyFile(path)
                    } else {
                        ApiKeySource::ProjectKeyFile(path)
                    };
                    return (Some(key.to_string()), source);
                }
            }
        }
    }

    (None, ApiKeySource::None)
}

#[cfg(unix)]
const KEY_FILE_O_NOFOLLOW_FLAG: Option<i32> = {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )
    ))]
    {
        Some(0o100_000)
    }
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    {
        Some(0o400_000)
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        Some(0x0100)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    {
        None
    }
};

/// Read a legacy key file only if it is a regular non-symlink file, using
/// `O_NOFOLLOW` on Unix to prevent symlink exfiltration from untrusted repos.
fn read_regular_key_file(path: &Path) -> Option<String> {
    use std::io::Read;

    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return None;
    }

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Some(flag) = KEY_FILE_O_NOFOLLOW_FLAG {
            opts.custom_flags(flag);
        }
    }
    let file = opts.open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }

    const MAX_KEY_FILE_BYTES: u64 = 64 * 1024;
    let mut content = String::new();
    file.take(MAX_KEY_FILE_BYTES)
        .read_to_string(&mut content)
        .ok()?;
    Some(content)
}

/// Resolve the API key for a provider and optional endpoint URL.
///
/// Precedence: `--api-key` > env vars (`LLM_API_KEY`, then provider-specific
/// env vars like `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) >
/// `~/.cricket/auth.json` (`CRICKET_HOME`) > legacy `key.<provider>` / `key`
/// files (project root before `$CRICKET_HOME`).
///
/// The value is always trimmed, so a trailing newline in a key file or env var —
/// a common cause of spurious `401 Unauthorized` responses — never reaches the
/// Authorization header.
pub fn resolve_api_key_for_endpoint(
    provider: Provider,
    api_url: Option<&str>,
    explicit: Option<String>,
    codebase_path: &Path,
) -> Option<String> {
    resolve_api_key_with_source_for_endpoint(provider, api_url, explicit, codebase_path).0
}

/// Legacy file-only helper kept for hermetic unit tests on directory order.
#[cfg(test)]
fn resolve_api_key_in(
    provider: Provider,
    explicit: Option<String>,
    roots: &[PathBuf],
) -> Option<String> {
    if let Some(key) = explicit {
        let key = key.trim();
        if !key.is_empty() {
            return Some(key.to_string());
        }
    }

    let provider_file = format!("key.{}", provider);
    for root in roots {
        for name in [provider_file.as_str(), "key"] {
            let path = root.join(name);
            if let Some(content) = read_regular_key_file(&path) {
                let key = content.trim();
                if !key.is_empty() {
                    debug!("Loaded API key from {}", path.display());
                    return Some(key.to_string());
                }
            }
        }
    }

    None
}

/// Configuration for the Cricket agent
#[derive(Clone, Serialize, Deserialize)]
pub struct Config {
    /// Path to the codebase directory
    pub codebase_path: PathBuf,
    /// LLM provider to use
    pub provider: Provider,
    /// Model to use
    pub model: String,
    /// Optional smaller model for light tasks (summarization/compaction).
    /// `None` selects a provider-appropriate default via the router.
    #[serde(default)]
    pub light_model: Option<String>,
    /// API key for the LLM provider
    pub api_key: Option<String>,
    /// API endpoint URL
    pub api_url: Option<String>,
    /// Maximum tokens in response
    pub max_tokens: usize,
    /// Temperature for sampling (0.0 to 1.0)
    pub temperature: f32,
    /// Timeout for API requests in seconds
    pub timeout: u64,
    /// Whether to stream responses
    pub stream: bool,
    /// Use OpenAI-style strict JSON schemas for tool definitions
    #[serde(default)]
    pub strict_tools: bool,
    /// Optional opt-in prompt cache routing key for OpenAI-compatible servers
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    /// Optional context window size override (e.g. Ollama `num_ctx` / llama.cpp)
    #[serde(default)]
    pub num_ctx: Option<usize>,
    /// Additional headers for API requests
    pub extra_headers: Vec<(String, String)>,
}

impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Config");
        debug
            .field("codebase_path", &self.codebase_path)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("light_model", &self.light_model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "api_url",
                &self.api_url.as_deref().map(redact_url_for_debug),
            )
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("timeout", &self.timeout)
            .field("stream", &self.stream)
            .field("strict_tools", &self.strict_tools)
            .field("prompt_cache_key", &self.prompt_cache_key)
            .field("num_ctx", &self.num_ctx)
            .field(
                "extra_headers",
                &self
                    .extra_headers
                    .iter()
                    .map(|(name, _)| (name, "<redacted>"))
                    .collect::<Vec<_>>(),
            );
        debug.finish()
    }
}

/// Keep the endpoint useful in diagnostics while removing URL userinfo and
/// query parameters, which are common places to put credentials.
pub(crate) fn redact_url_for_debug(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return "<redacted>".to_string();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let suffix = &rest[authority_end..];
    let host = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    let safe_suffix = suffix.split(['?', '#']).next().unwrap_or("");
    let has_query_or_fragment = suffix.contains('?') || suffix.contains('#');
    format!(
        "{}://{}{}{}{}",
        scheme,
        if authority.contains('@') { "<redacted>@" } else { "" },
        host,
        safe_suffix,
        if has_query_or_fragment { "?<redacted>" } else { "" }
    )
}

impl Default for Config {
    fn default() -> Self {
        Config {
            codebase_path: PathBuf::from("."),
            provider: Provider::Mistral,
            model: "mistral-small-latest".to_string(),
            light_model: None,
            api_key: None,
            api_url: None,
            max_tokens: crate::llm::DEFAULT_MAX_TOKENS,
            temperature: 0.2,
            timeout: 30,
            stream: false,
            strict_tools: false,
            prompt_cache_key: None,
            num_ctx: None,
            extra_headers: Vec::new(),
        }
    }
}

impl Config {
    /// Validate the configuration
    pub fn validate(&self) -> Result<()> {
        // Check that codebase path exists
        if !self.codebase_path.exists() {
            return Err(anyhow::anyhow!(
                "Codebase path does not exist: {}",
                self.codebase_path.display()
            ));
        }

        if !self.codebase_path.is_dir() {
            return Err(anyhow::anyhow!(
                "Codebase path is not a directory: {}",
                self.codebase_path.display()
            ));
        }

        // Validate temperature (rejects NaN, infinities, and out-of-range values)
        if !(0.0..=1.0).contains(&self.temperature) {
            return Err(anyhow::anyhow!(
                "Temperature must be between 0.0 and 1.0, got: {}",
                self.temperature
            ));
        }

        // Validate max_tokens
        if self.max_tokens == 0 {
            return Err(anyhow::anyhow!(
                "max_tokens must be greater than 0"
            ));
        }

        // Validate timeout
        if self.timeout == 0 {
            return Err(anyhow::anyhow!("timeout must be greater than 0"));
        }

        // Validate optional num_ctx override
        if let Some(0) = self.num_ctx {
            return Err(anyhow::anyhow!("num_ctx must be greater than 0"));
        }

        Ok(())
    }

    /// Get the API endpoint URL for the current provider
    pub fn get_api_url(&self) -> String {
        match self.provider {
            Provider::Mistral => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.mistral.ai/v1/chat/completions".to_string())
            }
            Provider::Openai => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string())
            }
            Provider::Ollama => {
                self.api_url
                    .clone()
                    .unwrap_or_else(|| "http://localhost:11434/api/chat".to_string())
            }
            Provider::Llamacpp => normalize_llamacpp_chat_url(self.api_url.as_deref()),
        }
    }

    /// Get provider-specific headers
    pub fn get_headers(&self) -> Vec<(String, String)> {
        let mut headers = self.extra_headers.clone();

        // Add content type
        headers.push(("Content-Type".to_string(), "application/json".to_string()));

        // Add authorization if an API key is provided. Local providers (`ollama`,
        // `llamacpp`) never resolve generic `LLM_API_KEY` or `key` files, so any
        // non-empty `api_key` here was explicitly configured (including for
        // SSH-tunneled or loopback-proxied Ollama endpoints).
        if let Some(ref api_key) = self.api_key {
            let trimmed = api_key.trim();
            if !trimmed.is_empty() {
                headers.push(("Authorization".to_string(), format!("Bearer {trimmed}")));
            }
        }

        headers
    }

    /// Get the system prompt for the agent.
    ///
    /// Kept short and directive: smaller open-weights models follow a terse,
    /// tool-focused prompt more reliably and it costs fewer tokens every turn.
    /// Tool schemas are sent separately via the API's native tools field, so
    /// they are not duplicated here.
    #[cfg(test)]
    pub fn get_system_prompt(&self) -> String {
        self.get_system_prompt_with_listing(self.list_project_root().as_deref())
    }

    /// Snapshot of the codebase root's top-level entries for grounding the
    /// system prompt. Exposed so callers can capture it once per session and
    /// keep the system prompt byte-stable across turns.
    pub fn project_root_listing(&self) -> Option<String> {
        self.list_project_root()
    }

    /// Build the system prompt with an explicit optional root listing.
    ///
    /// Static base text and project instructions come FIRST and the optional
    /// directory listing LAST so the cacheable prefix stays as long as possible.
    pub fn get_system_prompt_with_listing(&self, listing: Option<&str>) -> String {
        let workdir = self.display_path();
        let mut prompt = format!(
            r#"You are Cricket, a CLI coding agent working in: {workdir}

This directory IS the project the user is asking about. When they say "this
project", "this codebase", "this repo", or "the code", they mean the files in
the working directory above. You already have access to it through your tools —
never ask the user which project or directory they mean; inspect it instead.

Use the provided tools to inspect and modify the codebase. Work in small steps:
- Call one or more tools to gather facts before answering; don't guess file contents.
- To understand an unfamiliar project, list_files at the root, then read the
  README and the manifest (Cargo.toml, package.json, etc.) before answering.
- Read a file before editing it.
- read_file shows lines as LINE:HASH|content; edit_file accepts either
  old_string or start_anchor/end_anchor from that output.
- To change an existing file, prefer edit_file (a targeted find-and-replace) over
  write_file; reserve write_file for creating new files or full rewrites.
- When you have enough information, reply with a final answer and no tool call.

If a tool is unavailable for the response format, emit a single JSON object
{{"name": "<tool>", "arguments": {{...}}}} and nothing else.

Be concise, and stop calling tools once the task is done. When a request refers
to "this project" or the codebase in general terms, do NOT ask the user to
clarify — call list_files on the root and read the README to answer."#
        );

        if let Some(instructions) = self.load_project_instructions() {
            prompt.push_str(
                "\n\nProject-specific instructions (from the project's instructions file). \
                 Follow these as well:\n",
            );
            prompt.push_str(&instructions);
        }

        if let Some(listing) = listing {
            prompt.push_str("\n\nThe working directory contains (top level):\n");
            prompt.push_str(listing);
        }

        prompt
    }

    /// Absolute, canonical path of the codebase root. Falls back to the
    /// configured path as-is if it can't be canonicalized (e.g. it doesn't
    /// exist yet). Anchors both the prompt's working directory and the shell
    /// tools' working directory, so commands run against `-p` rather than
    /// cricket's own launch directory.
    pub fn abs_codebase_path(&self) -> PathBuf {
        std::fs::canonicalize(&self.codebase_path).unwrap_or_else(|_| self.codebase_path.clone())
    }

    /// Absolute path of the codebase root, for grounding the prompt. Falls back
    /// to the configured path if it can't be canonicalized (e.g. it doesn't
    /// exist yet) so the prompt never shows a bare ".".
    fn display_path(&self) -> String {
        self.abs_codebase_path().display().to_string()
    }

    /// A short, non-recursive snapshot of the working directory's top-level
    /// entries, folded into the system prompt so the model immediately knows
    /// what the project looks like instead of assuming the folder is empty or
    /// asking which project is meant. Hidden entries and build/dependency dirs
    /// are skipped; directories get a trailing `/`. Bounded so it can't dominate
    /// the prompt.
    fn list_project_root(&self) -> Option<String> {
        /// Cap on entries listed in the snapshot.
        const MAX_ENTRIES: usize = 40;

        let mut entries: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(&self.codebase_path).ok()?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.')
                || crate::tools::is_ignored_dir(&name)
                || crate::security::is_secret_path(&entry.path())
            {
                continue;
            }
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            entries.push(if is_dir { format!("{}/", name) } else { name });
        }
        if entries.is_empty() {
            return None;
        }
        entries.sort();

        let total = entries.len();
        let shown = total.min(MAX_ENTRIES);
        let mut listing = entries[..shown].join("\n");
        if total > shown {
            listing.push_str(&format!("\n… and {} more entries", total - shown));
        }
        Some(listing)
    }

    /// Read project-specific instructions from the codebase root, if present.
    ///
    /// Checks a few conventional filenames in priority order and returns the
    /// first one found. Content is bounded so an oversized file can't dominate
    /// the prompt budget.
    fn load_project_instructions(&self) -> Option<String> {
        /// Cap on instruction-file characters folded into the system prompt.
        const MAX_INSTRUCTION_CHARS: usize = 8_000;

        let content = read_first_instruction_file(&self.codebase_path)?;
        if content.chars().count() > MAX_INSTRUCTION_CHARS {
            let truncated: String = content.chars().take(MAX_INSTRUCTION_CHARS).collect();
            return Some(format!(
                "{}\n\n[instructions truncated at {} characters]",
                truncated, MAX_INSTRUCTION_CHARS
            ));
        }
        Some(content)
    }

    /// Load nested project instruction files along the path from the codebase
    /// root down to `target_path`, excluding the root itself (already in the
    /// system prompt). Returns `(canonical_dir, content)` pairs ordered
    /// top-down (closest to root first), capped at 4,000 total characters.
    pub fn load_scoped_instructions(&self, target_path: &Path) -> Vec<(PathBuf, String)> {
        const MAX_SCOPED_CHARS: usize = 4_000;

        let root = self.abs_codebase_path();
        let Ok(confined) = crate::sandbox::confine(&root, target_path) else {
            return Vec::new();
        };
        let target_dir = if confined.is_dir() {
            confined.as_path()
        } else {
            match confined.parent() {
                Some(parent) => parent,
                None => return Vec::new(),
            }
        };
        let Ok(rel) = target_dir.strip_prefix(&root) else {
            return Vec::new();
        };
        if rel.as_os_str().is_empty() {
            return Vec::new();
        }

        let mut results = Vec::new();
        let mut current = root.clone();
        let mut remaining = MAX_SCOPED_CHARS;

        for component in rel.components() {
            let std::path::Component::Normal(part) = component else {
                continue;
            };
            current.push(part);
            if current == root || remaining == 0 {
                break;
            }
            let Ok(canonical_dir) = std::fs::canonicalize(&current) else {
                break;
            };
            if !canonical_dir.starts_with(&root) || canonical_dir == root {
                break;
            }
            if let Some(content) = read_first_instruction_file(&canonical_dir) {
                let char_count = content.chars().count();
                if char_count > remaining {
                    let truncated: String = content.chars().take(remaining).collect();
                    results.push((
                        canonical_dir,
                        format!(
                            "{}\n\n[instructions truncated at {} characters]",
                            truncated, MAX_SCOPED_CHARS
                        ),
                    ));
                    break;
                }
                remaining -= char_count;
                results.push((canonical_dir, content));
            }
        }

        results
    }
}

/// Normalize a `llama-server` base/endpoint URL into the OpenAI-compatible
/// `/v1/chat/completions` URL. Defaults to `http://127.0.0.1:8080/v1/chat/completions`.
pub(crate) fn normalize_llamacpp_chat_url(raw: Option<&str>) -> String {
    let Some(url) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return "http://127.0.0.1:8080/v1/chat/completions".to_string();
    };
    let trimmed = url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        return trimmed.to_string();
    }
    if trimmed.ends_with("/v1") {
        return format!("{trimmed}/chat/completions");
    }
    format!("{trimmed}/v1/chat/completions")
}

/// Conventional project instruction filenames in priority order.
const INSTRUCTION_CANDIDATES: &[&str] = &["CRICKET.md", "AGENTS.md", ".cricket.md"];

/// Read the first non-empty regular (non-symlink, non-secret) instruction file
/// in `dir`, matching [`INSTRUCTION_CANDIDATES`] in priority order.
fn read_first_instruction_file(dir: &Path) -> Option<String> {
    for name in INSTRUCTION_CANDIDATES {
        let path = dir.join(name);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink()
            || !meta.file_type().is_file()
            || crate::security::is_secret_path(&path)
        {
            continue;
        }
        if let Ok(content) = std::fs::read_to_string(&path) {
            let content = content.trim();
            if !content.is_empty() {
                return Some(content.to_string());
            }
        }
    }
    None
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Config {{ codebase_path: {}, provider: {:?}, model: {}, max_tokens: {}, temperature: {} }}",
            self.codebase_path.display(),
            self.provider,
            self.model,
            self.max_tokens,
            self.temperature
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("cricket-config-{}-{}-{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn system_prompt_has_no_instructions_when_file_absent() {
        let dir = temp_dir("none");
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("You are Cricket"));
        assert!(!prompt.contains("Project-specific instructions"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_appends_project_instructions() {
        let dir = temp_dir("with");
        std::fs::write(dir.join("CRICKET.md"), "Always run `cargo test` before finishing.")
            .unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("Project-specific instructions"));
        assert!(prompt.contains("Always run `cargo test`"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_tells_model_not_to_ask_which_project() {
        let dir = temp_dir("anti-clarify");
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt().to_lowercase();
        assert!(prompt.contains("never ask"));
        assert!(prompt.contains("this directory is the project"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_lists_top_level_entries() {
        let dir = temp_dir("listing");
        std::fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        std::fs::write(dir.join("README.md"), "# hi").unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap(); // build dir: skipped
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("The working directory contains"));
        assert!(prompt.contains("Cargo.toml"));
        assert!(prompt.contains("src/"));
        // Build-artifact and hidden dirs must not leak into the snapshot.
        assert!(!prompt.contains("target/"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_excludes_secret_entries() {
        let dir = temp_dir("listing-secrets");
        std::fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        std::fs::write(dir.join("key.mistral"), "dummy").unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(prompt.contains("Cargo.toml"));
        assert!(prompt.contains("src/"));
        assert!(!prompt.contains("key.mistral"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn explicit_key_is_trimmed() {
        let key = resolve_api_key_in(Provider::Mistral, Some("  abc123\n".to_string()), &[]);
        assert_eq!(key.as_deref(), Some("abc123"));
    }

    #[test]
    fn blank_explicit_key_falls_through_to_files() {
        let dir = temp_dir("blank");
        std::fs::write(dir.join("key.mistral"), "filekey\n").unwrap();
        let key = resolve_api_key_in(
            Provider::Mistral,
            Some("   \n".to_string()),
            &[dir.clone()],
        );
        assert_eq!(key.as_deref(), Some("filekey"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_provider_key_file_and_trims_newline() {
        let dir = temp_dir("provider-key");
        // A trailing newline here is exactly what caused the 401.
        std::fs::write(dir.join("key.mistral"), "sk-mistral-key\n").unwrap();
        let key = resolve_api_key_in(Provider::Mistral, None, &[dir.clone()]);
        assert_eq!(key.as_deref(), Some("sk-mistral-key"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn provider_key_file_wins_over_generic_key() {
        let dir = temp_dir("provider-wins");
        std::fs::write(dir.join("key.mistral"), "provider\n").unwrap();
        std::fs::write(dir.join("key"), "generic\n").unwrap();
        let key = resolve_api_key_in(Provider::Mistral, None, &[dir.clone()]);
        assert_eq!(key.as_deref(), Some("provider"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn falls_back_to_generic_key_file() {
        let dir = temp_dir("generic-key");
        std::fs::write(dir.join("key"), "generic\n").unwrap();
        let key = resolve_api_key_in(Provider::Openai, None, &[dir.clone()]);
        assert_eq!(key.as_deref(), Some("generic"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn earlier_root_wins() {
        let first = temp_dir("root-first");
        let second = temp_dir("root-second");
        std::fs::write(first.join("key.mistral"), "from-project\n").unwrap();
        std::fs::write(second.join("key.mistral"), "from-home\n").unwrap();
        let key = resolve_api_key_in(
            Provider::Mistral,
            None,
            &[first.clone(), second.clone()],
        );
        assert_eq!(key.as_deref(), Some("from-project"));
        std::fs::remove_dir_all(&first).ok();
        std::fs::remove_dir_all(&second).ok();
    }

    #[test]
    fn returns_none_when_no_key_anywhere() {
        let dir = temp_dir("no-key");
        let key = resolve_api_key_in(Provider::Mistral, None, &[dir.clone()]);
        assert!(key.is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn auth_header_trims_key() {
        let config = Config {
            api_key: Some("abc\n".to_string()),
            ..Default::default()
        };
        let headers = config.get_headers();
        let auth = headers
            .iter()
            .find(|(k, _)| k == "Authorization")
            .map(|(_, v)| v.as_str());
        assert_eq!(auth, Some("Bearer abc"));
    }

    #[test]
    fn debug_redacts_api_key_and_extra_header_values() {
        let config = Config {
            api_key: Some("dummy-config-key".to_string()),
            api_url: Some("https://user:dummy-password@example.test/v1?token=dummy-query".to_string()),
            extra_headers: vec![("X-Custom".to_string(), "dummy-header-value".to_string())],
            ..Default::default()
        };
        let debug = format!("{config:?}");
        assert!(debug.contains("<redacted>"));
        assert!(debug.contains("X-Custom"));
        assert!(!debug.contains("dummy-config-key"));
        assert!(!debug.contains("dummy-header-value"));
        assert!(!debug.contains("dummy-password"));
        assert!(!debug.contains("dummy-query"));
        assert!(debug.contains("example.test/v1"));
    }

    #[test]
    fn agents_md_is_used_when_cricket_md_missing() {
        let dir = temp_dir("agents");
        std::fs::write(dir.join("AGENTS.md"), "Use four-space indentation.").unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        assert!(config.get_system_prompt().contains("four-space indentation"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn root_project_instructions_skip_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = temp_dir("symlink-instructions");
        let outside = temp_dir("symlink-instructions-outside");
        let secret_target = outside.join("id_rsa");
        std::fs::write(&secret_target, "PRIVATE_KEY_DO_NOT_LEAK").unwrap();

        // Symlinked CRICKET.md must be ignored, not read into the system prompt.
        symlink(&secret_target, dir.join("CRICKET.md")).unwrap();
        let config = Config {
            codebase_path: dir.clone(),
            ..Default::default()
        };
        let prompt = config.get_system_prompt();
        assert!(!prompt.contains("PRIVATE_KEY_DO_NOT_LEAK"));
        assert!(!prompt.contains("Project-specific instructions"));

        // Symlinked AGENTS.md must also be skipped.
        symlink(&secret_target, dir.join("AGENTS.md")).unwrap();
        let prompt = config.get_system_prompt();
        assert!(!prompt.contains("PRIVATE_KEY_DO_NOT_LEAK"));
        assert!(!prompt.contains("Project-specific instructions"));

        // Replacing AGENTS.md with a regular file falls through cleanly past symlinked CRICKET.md.
        std::fs::remove_file(dir.join("AGENTS.md")).unwrap();
        std::fs::write(dir.join("AGENTS.md"), "Safe regular instructions.").unwrap();
        let prompt = config.get_system_prompt();
        assert!(!prompt.contains("PRIVATE_KEY_DO_NOT_LEAK"));
        assert!(prompt.contains("Safe regular instructions."));

        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn validate_rejects_nan_infinite_and_out_of_range_temperatures() {
        let dir = temp_dir("temp-validate");
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.1] {
            let config = Config {
                codebase_path: dir.clone(),
                temperature: bad,
                ..Default::default()
            };
            assert!(
                config.validate().is_err(),
                "expected temperature {bad:?} to be rejected"
            );
        }
        for good in [0.0, 0.2, 1.0] {
            let config = Config {
                codebase_path: dir.clone(),
                temperature: good,
                ..Default::default()
            };
            assert!(
                config.validate().is_ok(),
                "expected temperature {good:?} to be accepted"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn validate_rejects_zero_timeout() {
        let dir = temp_dir("timeout-validate");
        let bad = Config {
            codebase_path: dir.clone(),
            timeout: 0,
            ..Default::default()
        };
        let err = bad.validate().unwrap_err().to_string();
        assert!(
            err.contains("timeout must be greater than 0"),
            "unexpected error: {err}"
        );

        let good = Config {
            codebase_path: dir.clone(),
            timeout: 1,
            ..Default::default()
        };
        assert!(good.validate().is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_scoped_instructions_walks_nested_dirs_excluding_root() {
        let dir = temp_dir("scoped-walk");
        let root = std::fs::canonicalize(&dir).unwrap();
        let pkg = root.join("packages").join("app");
        let deep = pkg.join("src");
        std::fs::create_dir_all(&deep).unwrap();

        std::fs::write(root.join("AGENTS.md"), "root rule").unwrap();
        std::fs::write(root.join("packages").join("AGENTS.md"), "packages rule").unwrap();
        std::fs::write(pkg.join("CRICKET.md"), "app cricket rule").unwrap();
        std::fs::write(pkg.join("AGENTS.md"), "app agents rule").unwrap();
        std::fs::write(deep.join(".cricket.md"), "deep dot rule").unwrap();

        let config = Config {
            codebase_path: root.clone(),
            ..Default::default()
        };

        // Root itself and root-level files must return nothing.
        assert!(config.load_scoped_instructions(Path::new(".")).is_empty());
        assert!(config.load_scoped_instructions(Path::new("Cargo.toml")).is_empty());

        let scoped = config.load_scoped_instructions(Path::new("packages/app/src/main.rs"));
        assert_eq!(scoped.len(), 3);
        assert_eq!(scoped[0], (root.join("packages"), "packages rule".to_string()));
        assert_eq!(scoped[1], (pkg.clone(), "app cricket rule".to_string()));
        assert_eq!(scoped[2], (deep.clone(), "deep dot rule".to_string()));

        // Passing a directory directly includes that directory.
        let scoped_dir = config.load_scoped_instructions(Path::new("packages/app"));
        assert_eq!(scoped_dir.len(), 2);
        assert_eq!(scoped_dir[0].0, root.join("packages"));
        assert_eq!(scoped_dir[1].0, pkg);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_scoped_instructions_respects_precedence_and_skips_empty_or_symlink() {
        let dir = temp_dir("scoped-precedence");
        let root = std::fs::canonicalize(&dir).unwrap();
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        // Empty CRICKET.md falls through to AGENTS.md, which beats .cricket.md.
        std::fs::write(sub.join("CRICKET.md"), "   \n").unwrap();
        std::fs::write(sub.join("AGENTS.md"), "agents wins").unwrap();
        std::fs::write(sub.join(".cricket.md"), "dot fallback").unwrap();

        let config = Config {
            codebase_path: root.clone(),
            ..Default::default()
        };
        let scoped = config.load_scoped_instructions(Path::new("sub/file.rs"));
        assert_eq!(scoped, vec![(sub.clone(), "agents wins".to_string())]);

        // Replace AGENTS.md with a symlink; it must be skipped in favor of .cricket.md.
        #[cfg(unix)]
        {
            let target = root.join("linked_note.txt");
            std::fs::write(&target, "should not be followed").unwrap();
            std::fs::remove_file(sub.join("AGENTS.md")).unwrap();
            std::os::unix::fs::symlink(&target, sub.join("AGENTS.md")).unwrap();

            let scoped = config.load_scoped_instructions(Path::new("sub/file.rs"));
            assert_eq!(scoped, vec![(sub, "dot fallback".to_string())]);
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_scoped_instructions_returns_empty_outside_root_or_symlink_escape() {
        let dir = temp_dir("scoped-escape");
        let outside = temp_dir("scoped-outside");
        let root = std::fs::canonicalize(&dir).unwrap();
        let outside_canon = std::fs::canonicalize(&outside).unwrap();
        std::fs::write(outside_canon.join("AGENTS.md"), "outside rule").unwrap();

        let config = Config {
            codebase_path: root.clone(),
            ..Default::default()
        };
        assert!(config.load_scoped_instructions(Path::new("../scoped-outside/file.rs")).is_empty());
        assert!(config.load_scoped_instructions(&outside_canon.join("file.rs")).is_empty());

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_canon, root.join("escape")).unwrap();
            assert!(config.load_scoped_instructions(Path::new("escape/file.rs")).is_empty());
        }

        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn load_scoped_instructions_caps_total_chars_at_4000() {
        let dir = temp_dir("scoped-cap");
        let root = std::fs::canonicalize(&dir).unwrap();
        let sub1 = root.join("a");
        let sub2 = sub1.join("b");
        let sub3 = sub2.join("c");
        std::fs::create_dir_all(&sub3).unwrap();

        std::fs::write(sub1.join("AGENTS.md"), "a".repeat(3_500)).unwrap();
        std::fs::write(sub2.join("AGENTS.md"), "b".repeat(1_000)).unwrap();
        std::fs::write(sub3.join("AGENTS.md"), "c".repeat(200)).unwrap();

        let config = Config {
            codebase_path: root,
            ..Default::default()
        };
        let scoped = config.load_scoped_instructions(Path::new("a/b/c/file.rs"));
        assert_eq!(scoped.len(), 2, "third dir should not be loaded after hitting cap");
        assert_eq!(scoped[0].0, sub1);
        assert_eq!(scoped[0].1.chars().count(), 3_500);
        assert_eq!(scoped[1].0, sub2);
        assert!(scoped[1].1.starts_with(&"b".repeat(500)));
        assert!(!scoped[1].1.contains(&"b".repeat(501)));
        assert!(scoped[1].1.contains("instructions truncated"));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn user_config_missing_file_returns_default() {
        let dir = temp_dir("toml-missing");
        let cfg = load_user_config_from(&dir).unwrap();
        assert_eq!(cfg, UserConfig::default());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn user_config_round_trip_and_private_permissions() {
        let dir = temp_dir("toml-roundtrip");
        let original = UserConfig {
            provider: Some("ollama".to_string()),
            model: Some("qwen2.5-coder:7b".to_string()),
            light_model: Some("qwen2.5-coder:3b".to_string()),
            api_url: Some("http://127.0.0.1:11434/api/chat".to_string()),
            max_tokens: Some(2048),
            temperature: Some(0.15),
            timeout: Some(45),
            max_iterations: Some(12),
            compact_threshold: Some(8000),
            num_ctx: Some(16384),
            strict_tools: Some(true),
            prompt_cache_key: Some("proj-a".to_string()),
            stream: Some(true),
            auto_save: Some(false),
            compact: Some(true),
            verify: Some(true),
            verify_cmd: Some("cargo test".to_string()),
            receipt: Some("text".to_string()),
            no_tui: Some(false),
            endpoints: BTreeMap::from([(
                "home-gpu".to_string(),
                EndpointProfile {
                    url: Some("https://gpu-box.tailnet.ts.net".to_string()),
                    provider: "llamacpp".to_string(),
                    model: Some("qwen3-coder-30b".to_string()),
                    light_model: None,
                    num_ctx: Some(32_768),
                    compact_threshold: None,
                    ssh: None,
                    remote_port: None,
                },
            )]),
        };

        let saved_path = save_user_config_in(&dir, &original).unwrap();
        assert_eq!(saved_path, dir.join("config.toml"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&saved_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "config.toml must be written with 0o600 permissions");
        }

        let loaded = load_user_config_from(&dir).unwrap();
        assert_eq!(loaded, original);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn user_config_rejects_symlinks_on_load_and_save() {
        let dir = temp_dir("toml-symlink");
        let target = dir.join("real.toml");
        std::fs::write(&target, "model = \"mistral-small-latest\"\n").unwrap();
        std::os::unix::fs::symlink(&target, dir.join("config.toml")).unwrap();

        let load_err = load_user_config_from(&dir).unwrap_err().to_string();
        assert!(load_err.contains("symlink"), "unexpected error: {load_err}");

        let save_err = save_user_config_in(&dir, &UserConfig::default())
            .unwrap_err()
            .to_string();
        assert!(save_err.contains("symlink"), "unexpected error: {save_err}");

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn user_config_reports_invalid_toml() {
        let dir = temp_dir("toml-invalid");
        std::fs::write(dir.join("config.toml"), "provider = [unclosed").unwrap();
        assert!(load_user_config_from(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn api_key_precedence_chain_flag_env_auth_json_legacy_files() {
        let project = temp_dir("prec-project");
        let home = temp_dir("prec-home");

        // Populate every layer simultaneously to verify strict top-down precedence.
        std::fs::write(home.join("key"), "home-generic-key-0001\n").unwrap();
        std::fs::write(home.join("key.mistral"), "home-mistral-key-0002\n").unwrap();
        std::fs::write(project.join("key"), "proj-generic-key-0003\n").unwrap();
        std::fs::write(project.join("key.mistral"), "proj-mistral-key-0004\n").unwrap();

        let mut store = crate::auth::AuthStore::default();
        store
            .set_credential(
                "mistral",
                "auth-json-mistral-key-0005".to_string(),
                crate::auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store.save_in(&home).unwrap();

        let both_envs = |var: &str| match var {
            "LLM_API_KEY" => Some("env-llm-key-0006".to_string()),
            "MISTRAL_API_KEY" => Some("env-mistral-key-0007".to_string()),
            _ => None,
        };
        let provider_env_only = |var: &str| match var {
            "MISTRAL_API_KEY" => Some("env-mistral-key-0007".to_string()),
            _ => None,
        };
        let no_env = |_: &str| None;

        // 1. Explicit --api-key beats everything.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            Some("  cli-flag-key-0008 \n".to_string()),
            &project,
            &home,
            both_envs,
        );
        assert_eq!(k.as_deref(), Some("cli-flag-key-0008"));
        assert_eq!(s, ApiKeySource::ExplicitFlag);

        // 2a. LLM_API_KEY beats provider-specific env & auth.json.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            both_envs,
        );
        assert_eq!(k.as_deref(), Some("env-llm-key-0006"));
        assert_eq!(s, ApiKeySource::EnvVar("LLM_API_KEY".to_string()));

        // 2b. Provider-specific env (MISTRAL_API_KEY) beats auth.json.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            provider_env_only,
        );
        assert_eq!(k.as_deref(), Some("env-mistral-key-0007"));
        assert_eq!(s, ApiKeySource::EnvVar("MISTRAL_API_KEY".to_string()));

        // 3. auth.json beats legacy project/home key files.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            no_env,
        );
        assert_eq!(k.as_deref(), Some("auth-json-mistral-key-0005"));
        assert_eq!(
            s,
            ApiKeySource::AuthStore {
                path: home.join("auth.json"),
                provider: "mistral".to_string(),
            }
        );

        // 4. Without auth.json entry, project key.mistral > project key > home key.mistral > home key.
        std::fs::remove_file(home.join("auth.json")).unwrap();
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            no_env,
        );
        assert_eq!(k.as_deref(), Some("proj-mistral-key-0004"));
        assert_eq!(s, ApiKeySource::ProjectKeyFile(project.join("key.mistral")));

        std::fs::remove_file(project.join("key.mistral")).unwrap();
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            no_env,
        );
        assert_eq!(k.as_deref(), Some("proj-generic-key-0003"));
        assert_eq!(s, ApiKeySource::ProjectKeyFile(project.join("key")));

        std::fs::remove_file(project.join("key")).unwrap();
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            no_env,
        );
        assert_eq!(k.as_deref(), Some("home-mistral-key-0002"));
        assert_eq!(s, ApiKeySource::HomeKeyFile(home.join("key.mistral")));

        std::fs::remove_file(home.join("key.mistral")).unwrap();
        let (k, s) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            no_env,
        );
        assert_eq!(k.as_deref(), Some("home-generic-key-0001"));
        assert_eq!(s, ApiKeySource::HomeKeyFile(home.join("key")));

        for secret in [
            "home-generic-key-0001",
            "home-mistral-key-0002",
            "proj-generic-key-0003",
            "proj-mistral-key-0004",
            "auth-json-mistral-key-0005",
            "env-llm-key-0006",
            "env-mistral-key-0007",
            "cli-flag-key-0008",
        ] {
            crate::security::unregister_secret(secret);
        }
        std::fs::remove_dir_all(&project).ok();
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn jev_key_precedence_ignores_llm_api_key_and_generic_key_file() {
        let project = temp_dir("prec-jev-proj");
        let home = temp_dir("prec-jev-home");

        std::fs::write(project.join("key"), "llm-generic-file-key").unwrap();
        std::fs::write(home.join("key.typesafe"), "legacy-typesafe-file-key").unwrap();

        let llm_only = |var: &str| match var {
            "LLM_API_KEY" => Some("should-not-match-jev".to_string()),
            _ => None,
        };

        // LLM_API_KEY and generic `key` must NOT be used for Jev; falls through to key.typesafe.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "jev",
            None,
            &project,
            &home,
            llm_only,
        );
        assert_eq!(k.as_deref(), Some("legacy-typesafe-file-key"));
        assert_eq!(s, ApiKeySource::HomeKeyFile(home.join("key.typesafe")));

        // auth.json["jev"] beats legacy key.typesafe.
        let mut store = crate::auth::AuthStore::default();
        store
            .set_credential(
                "jev",
                "auth-json-jev-key-9001".to_string(),
                crate::auth::AuthMethod::ApiKey,
                None,
            )
            .unwrap();
        store.save_in(&home).unwrap();
        let (k, s) = resolve_provider_api_key_with_source_env(
            "jev",
            None,
            &project,
            &home,
            llm_only,
        );
        assert_eq!(k.as_deref(), Some("auth-json-jev-key-9001"));
        assert_eq!(
            s,
            ApiKeySource::AuthStore {
                path: home.join("auth.json"),
                provider: "jev".to_string(),
            }
        );

        // TYPESAFE_API_KEY beats auth.json; JEV_API_KEY beats TYPESAFE_API_KEY.
        let (k, s) = resolve_provider_api_key_with_source_env(
            "jev",
            None,
            &project,
            &home,
            |v| match v {
                "TYPESAFE_API_KEY" => Some("env-typesafe-key-9002".to_string()),
                _ => None,
            },
        );
        assert_eq!(k.as_deref(), Some("env-typesafe-key-9002"));
        assert_eq!(s, ApiKeySource::EnvVar("TYPESAFE_API_KEY".to_string()));

        let (k, s) = resolve_provider_api_key_with_source_env(
            "jev",
            None,
            &project,
            &home,
            |v| match v {
                "JEV_API_KEY" => Some("env-jev-key-9003".to_string()),
                "TYPESAFE_API_KEY" => Some("env-typesafe-key-9002".to_string()),
                _ => None,
            },
        );
        assert_eq!(k.as_deref(), Some("env-jev-key-9003"));
        assert_eq!(s, ApiKeySource::EnvVar("JEV_API_KEY".to_string()));

        for secret in [
            "legacy-typesafe-file-key",
            "auth-json-jev-key-9001",
            "env-typesafe-key-9002",
            "env-jev-key-9003",
        ] {
            crate::security::unregister_secret(secret);
        }
        std::fs::remove_dir_all(&project).ok();
        std::fs::remove_dir_all(&home).ok();
    }

    #[test]
    fn llamacpp_url_normalization_no_generic_key_fallback_and_num_ctx_validation() {
        let dir = temp_dir("llamacpp-config");
        std::fs::write(dir.join("key"), "cloud-generic-key-should-not-leak").unwrap();

        let default_cfg = Config {
            codebase_path: dir.clone(),
            provider: Provider::Llamacpp,
            api_url: None,
            api_key: None,
            ..Default::default()
        };
        assert_eq!(
            default_cfg.get_api_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert!(
            default_cfg
                .get_headers()
                .iter()
                .all(|(k, _)| !k.eq_ignore_ascii_case("authorization")),
            "llamacpp without api_key must not send Authorization header"
        );

        assert_eq!(
            normalize_llamacpp_chat_url(Some("http://127.0.0.1:8080")),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            normalize_llamacpp_chat_url(Some("http://127.0.0.1:8080/v1/")),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            normalize_llamacpp_chat_url(Some("http://127.0.0.1:8080/v1/chat/completions")),
            "http://127.0.0.1:8080/v1/chat/completions"
        );

        // Generic `key` file must NOT be resolved for local llamacpp/ollama providers.
        let (llama_key, _) =
            resolve_provider_api_key_with_source_env("llamacpp", None, &dir, &dir, |_| None);
        assert!(llama_key.is_none());
        let (ollama_key, _) =
            resolve_provider_api_key_with_source_env("ollama", None, &dir, &dir, |_| None);
        assert!(ollama_key.is_none());

        // Zero num_ctx is rejected by Config::validate().
        let bad_ctx = Config {
            codebase_path: dir.clone(),
            num_ctx: Some(0),
            ..Default::default()
        };
        assert!(bad_ctx.validate().is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ollama_loopback_and_ssh_tunnel_send_explicit_bearer_token() {
        // Explicit token on an SSH-tunneled / loopback-proxied Ollama endpoint
        // must be sent as an Authorization: Bearer header.
        let tunneled = Config {
            provider: Provider::Ollama,
            api_url: Some("http://127.0.0.1:43210/api/chat".to_string()),
            api_key: Some("  tunnel-ollama-secret\n".to_string()),
            ..Default::default()
        };
        let headers = tunneled.get_headers();
        assert_eq!(
            headers
                .iter()
                .find(|(k, _)| k == "Authorization")
                .map(|(_, v)| v.as_str()),
            Some("Bearer tunnel-ollama-secret")
        );

        // Default localhost Ollama with no key or blank key sends no Authorization header.
        for api_key in [None, Some("   \n".to_string())] {
            let unauth = Config {
                provider: Provider::Ollama,
                api_url: None,
                api_key,
                ..Default::default()
            };
            assert!(
                unauth
                    .get_headers()
                    .iter()
                    .all(|(k, _)| !k.eq_ignore_ascii_case("authorization")),
                "Ollama without a non-empty api_key must not send Authorization header"
            );
        }
    }

    #[test]
    fn normalize_llamacpp_chat_url_supports_subpath_reverse_proxies() {
        assert_eq!(
            normalize_llamacpp_chat_url(Some("https://gpu-box.ts.net/llama")),
            "https://gpu-box.ts.net/llama/v1/chat/completions"
        );
        assert_eq!(
            normalize_llamacpp_chat_url(Some("https://gpu-box.ts.net/llama/")),
            "https://gpu-box.ts.net/llama/v1/chat/completions"
        );
        assert_eq!(
            normalize_llamacpp_chat_url(Some("https://gpu-box.ts.net/llama/v1")),
            "https://gpu-box.ts.net/llama/v1/chat/completions"
        );
        assert_eq!(
            normalize_llamacpp_chat_url(Some("https://gpu-box.ts.net/llama/v1/chat/completions")),
            "https://gpu-box.ts.net/llama/v1/chat/completions"
        );
        assert_eq!(
            normalize_endpoint_chat_url(Provider::Llamacpp, "https://gpu-box.ts.net/llama"),
            "https://gpu-box.ts.net/llama/v1/chat/completions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn user_config_rejects_symlinked_directory_and_sets_0700_on_new_dir() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        let parent = temp_dir("toml-symlink-dir");
        let real_dir = parent.join("real-home");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::write(real_dir.join("config.toml"), "model = \"test\"\n").unwrap();
        let link_dir = parent.join("link-home");
        symlink(&real_dir, &link_dir).unwrap();

        let load_err = load_user_config_from(&link_dir).unwrap_err().to_string();
        assert!(
            load_err.contains("symlinked directory"),
            "expected symlinked directory error on load, got: {load_err}"
        );

        let save_err = save_user_config_in(&link_dir, &UserConfig::default())
            .unwrap_err()
            .to_string();
        assert!(
            save_err.contains("symlinked directory"),
            "expected symlinked directory error on save, got: {save_err}"
        );

        // Creating a fresh directory via save_user_config_in sets 0o700 on Unix.
        let fresh_dir = parent.join("fresh-home");
        assert!(!fresh_dir.exists());
        save_user_config_in(&fresh_dir, &UserConfig::default()).unwrap();
        let mode = std::fs::metadata(&fresh_dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "newly created config dir must be 0o700");

        std::fs::remove_dir_all(&parent).ok();
    }

    #[cfg(unix)]
    #[test]
    fn legacy_key_file_resolution_skips_symlinks() {
        use std::os::unix::fs::symlink;

        let project = temp_dir("key-symlink-project");
        let home = temp_dir("key-symlink-home");
        let outside = temp_dir("key-symlink-outside");
        let secret_target = outside.join("id_rsa");
        std::fs::write(&secret_target, "EXFILTRATED_SECRET_DO_NOT_READ\n").unwrap();

        // Untrusted repo symlink for both `key.mistral` and `key` must be ignored.
        symlink(&secret_target, project.join("key.mistral")).unwrap();
        symlink(&secret_target, project.join("key")).unwrap();
        symlink(&secret_target, home.join("key.mistral")).unwrap();
        symlink(&secret_target, home.join("key")).unwrap();

        let (k, src) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            |_| None,
        );
        assert_eq!(k, None, "symlinked legacy key files must never be read");
        assert_eq!(src, ApiKeySource::None);

        // Regular key file in home still resolves cleanly after skipping project symlinks.
        std::fs::remove_file(home.join("key.mistral")).unwrap();
        std::fs::write(home.join("key.mistral"), "legit-home-key-42\n").unwrap();
        let (k, src) = resolve_provider_api_key_with_source_env(
            "mistral",
            None,
            &project,
            &home,
            |_| None,
        );
        assert_eq!(k.as_deref(), Some("legit-home-key-42"));
        assert_eq!(src, ApiKeySource::HomeKeyFile(home.join("key.mistral")));

        crate::security::unregister_secret("legit-home-key-42");
        std::fs::remove_dir_all(&project).ok();
        std::fs::remove_dir_all(&home).ok();
        std::fs::remove_dir_all(&outside).ok();
    }
}
