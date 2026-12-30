//! Shared helpers for keeping credentials out of child processes and tool output.

use std::collections::{BTreeSet, VecDeque};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use tokio::process::Command;

static REGISTERED_SECRETS: OnceLock<RwLock<BTreeSet<String>>> = OnceLock::new();

fn secret_registry() -> &'static RwLock<BTreeSet<String>> {
    REGISTERED_SECRETS.get_or_init(|| RwLock::new(BTreeSet::new()))
}

/// Register a runtime credential (e.g., loaded from `~/.cricket/auth.json` or
/// resolved at startup) so [`redact`] scrubs it from tool output, receipts,
/// logs, and error messages even when not passed as `explicit_key`.
pub fn register_secret(secret: &str) {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut guard) = secret_registry().write() {
        guard.insert(trimmed.to_owned());
    }
}

/// Register multiple runtime credentials with [`redact`].
pub fn register_secrets<'a, I>(secrets: I)
where
    I: IntoIterator<Item = &'a str>,
{
    let items: Vec<String> = secrets
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if items.is_empty() {
        return;
    }
    if let Ok(mut guard) = secret_registry().write() {
        for item in items {
            guard.insert(item);
        }
    }
}

/// Remove a secret from the runtime redaction registry (test cleanup helper).
#[cfg(test)]
pub(crate) fn unregister_secret(secret: &str) {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Ok(mut guard) = secret_registry().write() {
        guard.remove(trimmed);
    }
}

/// Give child processes only the environment needed for ordinary shell work and
/// Rust builds. In particular, API tokens and provider-specific settings are
/// not inherited by arbitrary commands.
pub fn configure_child(command: &mut Command) {
    const ALLOWED: &[&str] = &[
        "PATH",
        "HOME",
        "TERM",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "TMP",
        "TEMP",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "CARGO_TARGET_DIR",
        "RUSTUP_TOOLCHAIN",
        "RUSTC",
        "RUSTDOC",
        // Required by Windows process creation and common command-line tools.
        "SYSTEMROOT",
        "WINDIR",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
    ];

    let inherited: Vec<_> = std::env::vars_os()
        .filter(|(name, _)| {
            ALLOWED
                .iter()
                .any(|allowed| name.eq_ignore_ascii_case(allowed))
        })
        .collect();
    command.env_clear();
    command.envs(inherited);
}

/// Replace exact known API key values in output. This deliberately avoids
/// guessing based on token shape: ordinary long strings are not credentials.
pub fn redact(text: &str, explicit_key: Option<&str>) -> String {
    let mut secrets = Vec::<String>::new();
    let mut push_unique = |raw: &str| {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !secrets.iter().any(|known| known == trimmed) {
            secrets.push(trimmed.to_owned());
        }
        if raw != trimmed && !raw.is_empty() && !secrets.iter().any(|known| known == raw) {
            secrets.push(raw.to_owned());
        }
    };

    if let Some(key) = explicit_key {
        push_unique(key);
    }
    for name in [
        "LLM_API_KEY",
        "MISTRAL_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "TYPESAFE_API_KEY",
        "JEV_API_KEY",
    ] {
        if let Ok(key) = std::env::var(name) {
            push_unique(&key);
        }
    }
    if let Ok(guard) = secret_registry().read() {
        for key in guard.iter() {
            push_unique(key);
        }
    }

    // Replace longer values first in case one secret is a prefix of another.
    secrets.sort_by_key(|key| std::cmp::Reverse(key.len()));
    secrets
        .iter()
        .fold(text.to_owned(), |output, secret| {
            output.replace(secret, "<redacted>")
        })
}

/// Whether a path names a likely credential file. Check both the spelling the
/// caller supplied and its canonical target so a symlink cannot bypass checks.
/// Example and sample dotenv files are intentionally safe to inspect.
pub fn is_secret_path(path: &Path) -> bool {
    if is_secret_name(path) {
        return true;
    }
    canonicalize_with_missing_in(None, path)
        .map(|canonical| is_secret_name(&canonical))
        .unwrap_or(true)
}

/// Like [`is_secret_path`], but anchors relative `path` arguments to `root`
/// instead of the process's current working directory before checking
/// `is_secret_name` (which inspects `symlink_metadata` for `"key"`) and
/// resolving symlinks.
pub fn is_secret_path_in(root: &Path, path: &Path) -> bool {
    let anchored = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    if is_secret_name(&anchored) {
        return true;
    }
    canonicalize_with_missing_in(Some(root), path)
        .map(|canonical| is_secret_name(&canonical))
        .unwrap_or(true)
}

const MAX_SYMLINK_EXPANSIONS: usize = 40;

enum PendingComp {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

impl PendingComp {
    fn from_component(comp: Component<'_>) -> Self {
        match comp {
            Component::Prefix(p) => Self::Prefix(p.as_os_str().to_os_string()),
            Component::RootDir => Self::RootDir,
            Component::CurDir => Self::CurDir,
            Component::ParentDir => Self::ParentDir,
            Component::Normal(s) => Self::Normal(s.to_os_string()),
        }
    }
}

/// Resolve existing symlink prefixes left-to-right while allowing missing tails
/// (for example, write targets or `..` over nonexistent directories).
/// `canonicalize` alone misses a dangling symlink whose target has a secret
/// filename and fails on `..` over a nonexistent directory.
fn canonicalize_with_missing_in(base: Option<&Path>, path: &Path) -> std::io::Result<PathBuf> {
    let start = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(root) = base {
        if root.is_absolute() {
            root.join(path)
        } else {
            std::env::current_dir()?.join(root).join(path)
        }
    } else {
        std::env::current_dir()?.join(path)
    };

    let mut queue: VecDeque<PendingComp> = start
        .components()
        .map(PendingComp::from_component)
        .collect();
    let mut resolved = PathBuf::new();
    let mut missing_depth = 0usize;
    let mut symlinks_followed = 0usize;

    while let Some(comp) = queue.pop_front() {
        match comp {
            PendingComp::Prefix(p) => resolved.push(p),
            PendingComp::RootDir => resolved.push(Component::RootDir.as_os_str()),
            PendingComp::CurDir => {}
            PendingComp::ParentDir => {
                if missing_depth > 0 {
                    resolved.pop();
                    missing_depth -= 1;
                } else if matches!(resolved.components().next_back(), Some(Component::Normal(_))) {
                    let meta = std::fs::metadata(&resolved)?;
                    if !meta.is_dir() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::NotADirectory,
                            format!("'{}' is not a directory", resolved.display()),
                        ));
                    }
                    resolved.pop();
                }
            }
            PendingComp::Normal(name) => {
                resolved.push(&name);
                if missing_depth > 0 {
                    missing_depth += 1;
                    continue;
                }
                match std::fs::symlink_metadata(&resolved) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            symlinks_followed += 1;
                            if symlinks_followed > MAX_SYMLINK_EXPANSIONS {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::InvalidInput,
                                    "too many levels of symbolic links",
                                ));
                            }
                            let target = std::fs::read_link(&resolved)?;
                            resolved.pop();
                            if target.is_absolute() {
                                resolved.clear();
                            }
                            let target_comps: Vec<PendingComp> = target
                                .components()
                                .map(PendingComp::from_component)
                                .collect();
                            for tc in target_comps.into_iter().rev() {
                                queue.push_front(tc);
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        missing_depth = 1;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }

    if resolved.as_os_str().is_empty() {
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "could not resolve path",
        ))
    } else {
        Ok(resolved)
    }
}

pub(crate) fn is_secret_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();

    if name.ends_with(".example") || name.ends_with(".sample") {
        return false;
    }

    if name == "key" {
        return !std::fs::symlink_metadata(path)
            .map(|m| m.is_dir())
            .unwrap_or(false);
    }

    if let Some(suffix) = name.strip_prefix("key.") {
        const SECRET_KEY_SUFFIXES: &[&str] = &[
            "mistral",
            "openai",
            "openrouter",
            "jev",
            "typesafe",
            "ollama",
            "llamacpp",
            "anthropic",
            "claude",
            "gemini",
            "google",
            "deepseek",
            "groq",
            "cohere",
            "xai",
            "together",
            "fireworks",
            "perplexity",
            "huggingface",
            "hf",
            "azure",
            "aws",
            "gcp",
            "api",
            "secret",
            "token",
            "local",
            "prod",
            "production",
            "dev",
            "staging",
            "env",
            "priv",
            "private",
            "pem",
            "key",
            "p12",
            "pfx",
            "jks",
        ];
        if SECRET_KEY_SUFFIXES.contains(&suffix) {
            return true;
        }
    }

    matches!(
        name.as_str(),
        "auth.json"
            | ".env"
            | ".envrc"
            | ".netrc"
            | ".npmrc"
            | ".pypirc"
            | "id_rsa"
            | "id_ed25519"
            | "id_ecdsa"
            | "id_dsa"
    ) || name.starts_with(".env.")
        || name.starts_with(".env-")
        || name.ends_with(".pem")
        || name.ends_with(".key")
}

/// Folders a single command can lead to, so that a long one stays cheap to check.
const MAX_COMMAND_FOLDERS: usize = 32;

/// The word of a shell command that leads to a secret file, if one does.
///
/// Words count only if such a file exists, seen from `cwd` or from a folder the
/// command names (`cd deploy && cat key`): `key` and `event.key` are ordinary
/// words in code. In `git show HEAD:.env` the name alone counts, because the
/// file may be only in the history.
///
/// This stops a model that was refused a file from reaching for `cat`. It can't
/// stop a program that finds the file by itself; the OS sandbox does that.
pub fn secret_named_in_command(command: &str, cwd: &Path) -> Option<String> {
    // Quotes and backslashes don't change which file a word names.
    let mut plain: String = command.chars().filter(|c| !matches!(c, '"' | '\'' | '\\')).collect();
    let home = std::env::var("HOME").unwrap_or_default();
    if !home.is_empty() {
        plain = plain.replace("${HOME}", &home).replace("$HOME", &home);
    }
    let in_word = |c: char| c.is_alphanumeric() || matches!(c, '.' | '_' | '-' | '/' | '~' | '*' | '?' | '+' | '%');

    let mut folders = vec![cwd.to_path_buf()];
    let mut before = ' ';
    let mut rest = plain.as_str();
    while let Some(start) = rest.find(in_word) {
        before = rest[..start].chars().next_back().unwrap_or(before);
        let end = rest[start..].find(|c| !in_word(c)).map_or(rest.len(), |len| start + len);
        let word = &rest[start..end];
        rest = &rest[end..];

        if before == ':' && is_secret_name(Path::new(word)) {
            return Some(word.to_owned());
        }
        let path = match word.strip_prefix("~/") {
            Some(inside) if !home.is_empty() => Path::new(&home).join(inside),
            _ => PathBuf::from(word),
        };
        let mut found = Vec::new();
        for folder in &folders {
            let path = folder.join(&path);
            if leads_to_secret_file(&path) {
                return Some(word.to_owned());
            }
            if path.is_dir() && !folders.contains(&path) {
                found.push(path);
            }
        }
        folders.extend(found);
        folders.truncate(MAX_COMMAND_FOLDERS);
    }
    None
}

/// Whether `path`, whose parts may contain `*` and `?`, is a secret file.
fn leads_to_secret_file(path: &Path) -> bool {
    let is_pattern = |part: &std::ffi::OsStr| part.to_string_lossy().contains(['*', '?']);
    let Some(name) = path.file_name() else { return false };
    let folder = path.parent().unwrap_or(Path::new(""));
    if folder.iter().any(is_pattern) {
        // Which folders it means is the shell's business; the name decides.
        return is_secret_name(path);
    }
    if !is_pattern(name) {
        return path.is_file() && is_secret_path(path);
    }
    let pattern = name.to_string_lossy();
    let Ok(entries) = std::fs::read_dir(folder) else { return false };
    entries.flatten().any(|entry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        (pattern.starts_with('.') || !name.starts_with('.'))
            && crate::permissions::glob_match(&pattern, &name, false)
            && entry.path().is_file()
            && is_secret_path(&entry.path())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    #[test]
    fn redacts_only_known_exact_values() {
        let rendered = redact(
            "token=dummy-secret-value and long ordinary value 12345678901234567890",
            Some("dummy-secret-value"),
        );
        assert!(!rendered.contains("dummy-secret-value"));
        assert!(rendered.contains("12345678901234567890"));
    }

    #[test]
    fn redacts_typesafe_api_key_from_env() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("TYPESAFE_API_KEY");
        let secret = "ts-dummy-test-key-987654";
        std::env::set_var("TYPESAFE_API_KEY", secret);
        let rendered = redact(&format!("Authorization: Bearer {secret}"), None);
        match prev {
            Some(val) => std::env::set_var("TYPESAFE_API_KEY", val),
            None => std::env::remove_var("TYPESAFE_API_KEY"),
        }
        assert_eq!(rendered, "Authorization: Bearer <redacted>");
    }

    #[test]
    fn child_environment_filters_parent_credentials() {
        let mut child = Command::new("sh");
        child.env("OPENAI_API_KEY", "dummy-child-secret");
        configure_child(&mut child);
        let vars: Vec<_> = child.as_std().get_envs().collect();
        assert!(vars
            .iter()
            .any(|(name, _)| *name == std::ffi::OsStr::new("PATH")));
        assert!(!vars
            .iter()
            .any(|(name, _)| *name == std::ffi::OsStr::new("OPENAI_API_KEY")));
    }

    #[test]
    fn recognizes_credential_paths_and_safe_templates() {
        for name in [
            "key",
            "key.mistral",
            "key.openai",
            "key.openrouter",
            "key.jev",
            "key.typesafe",
            "auth.json",
            ".cricket/auth.json",
            "server.key",
            "cert.pem",
            "id_rsa",
            ".netrc",
            ".env",
            ".envrc",
            ".env.local",
            ".env-production",
        ] {
            assert!(is_secret_path(Path::new(name)), "{name}");
        }
        for name in [
            "src/key.rs",
            "key.py",
            "key.ts",
            "key.js",
            "key.c",
            "key.h",
            "key.go",
            "key.md",
            "key.json",
            "key.toml",
            "key.yaml",
            ".env.example",
            ".env.sample",
            ".env.production.example",
            "config.env",
        ] {
            assert!(!is_secret_path(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn allows_real_key_directory_and_blocks_key_file() {
        let dir = std::env::temp_dir().join(format!("cricket-security-keydir-{}", std::process::id()));
        let key_dir = dir.join("src").join("key");
        std::fs::create_dir_all(&key_dir).unwrap();
        assert!(!is_secret_path(&key_dir));
        assert!(!is_secret_path(&dir.join("src").join("key/")));

        let key_file = dir.join("key");
        std::fs::write(&key_file, "dummy").unwrap();
        assert!(is_secret_path(&key_file));

        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn blocks_symlink_to_key_file() {
        let dir = std::env::temp_dir().join(format!("cricket-security-keylink-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("key");
        let alias = dir.join("public.txt");
        let named_key_link = dir.join("sub").join("key");
        let ordinary_file = dir.join("ordinary.txt");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(&target, "dummy").unwrap();
        std::fs::write(&ordinary_file, "dummy").unwrap();
        symlink(&target, &alias).unwrap();
        symlink(&ordinary_file, &named_key_link).unwrap();
        assert!(is_secret_path(&alias));
        assert!(is_secret_path(&named_key_link));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(unix)]
    #[test]
    fn recognizes_secret_symlink_target() {
        let dir = std::env::temp_dir().join(format!("cricket-security-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join(".env.local");
        let alias = dir.join("public.txt");
        std::fs::write(&target, "DUMMY=not-a-real-secret").unwrap();
        symlink(&target, &alias).unwrap();
        assert!(is_secret_path(&alias));
        let _ = std::fs::remove_file(alias);
        let _ = std::fs::remove_file(target);
        let _ = std::fs::remove_dir(dir);
    }

    #[cfg(unix)]
    #[test]
    fn recognizes_dangling_secret_symlink_target() {
        let dir = std::env::temp_dir().join(format!("cricket-security-dangling-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let alias = dir.join("ordinary-name");
        symlink("key.openai", &alias).unwrap();
        assert!(is_secret_path(&alias));
        let alias_auth = dir.join("ordinary-auth-alias");
        symlink("auth.json", &alias_auth).unwrap();
        assert!(is_secret_path(&alias_auth));
        let _ = std::fs::remove_file(alias);
        let _ = std::fs::remove_file(alias_auth);
        let _ = std::fs::remove_dir(dir);
    }

    #[test]
    fn redacts_registered_runtime_secrets_without_explicit_key() {
        let secret = "sk-registered-runtime-secret-token-77419";
        register_secret(secret);
        let rendered = redact(
            &format!("error: bearer {secret} failed with status 401"),
            None,
        );
        unregister_secret(secret);
        assert_eq!(rendered, "error: bearer <redacted> failed with status 401");
        assert!(!rendered.contains(secret));
    }

    #[test]
    fn redacts_jev_api_key_from_env() {
        static JEV_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = JEV_ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("JEV_API_KEY");
        let secret = "jev-dummy-test-key-441122";
        std::env::set_var("JEV_API_KEY", secret);
        let rendered = redact(&format!("Authorization: Bearer {secret}"), None);
        match prev {
            Some(val) => std::env::set_var("JEV_API_KEY", val),
            None => std::env::remove_var("JEV_API_KEY"),
        }
        assert_eq!(rendered, "Authorization: Bearer <redacted>");
    }

    #[test]
    fn is_secret_path_in_anchors_relative_paths_to_root() {
        let root = std::env::temp_dir().join(format!(
            "cricket-security-root-anchor-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src/key")).unwrap();
        std::fs::write(root.join("key"), "secret-value").unwrap();
        std::fs::write(root.join(".env"), "API_KEY=1").unwrap();

        // Relative "src/key" is a directory under `root`, even though it does not exist in cwd.
        assert!(!is_secret_path_in(&root, Path::new("src/key")));
        // Relative "key" is a file under `root`.
        assert!(is_secret_path_in(&root, Path::new("key")));

        #[cfg(unix)]
        {
            symlink(".env", root.join("public_alias.txt")).unwrap();
            symlink("auth.json", root.join("dangling_alias.txt")).unwrap();
            assert!(is_secret_path_in(&root, Path::new("public_alias.txt")));
            assert!(is_secret_path_in(&root, Path::new("dangling_alias.txt")));
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn is_secret_path_handles_dotdot_over_missing_dirs_and_symlink_dotdot() {
        let root = std::env::temp_dir().join(format!(
            "cricket-security-dotdot-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // `..` over a nonexistent directory must not falsely fail closed as secret.
        assert!(!is_secret_path_in(&root, Path::new("missing/..")));
        assert!(!is_secret_path_in(&root, Path::new("missing/../safe.rs")));
        assert!(!is_secret_path(&root.join("missing/..")));
        assert!(!is_secret_path(&root.join("missing/../safe.rs")));
        assert!(is_secret_path_in(&root, Path::new("missing/../.env")));

        #[cfg(unix)]
        {
            let outside = std::env::temp_dir().join(format!(
                "cricket-security-dotdot-out-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&outside);
            std::fs::create_dir_all(outside.join("sub")).unwrap();
            std::fs::write(outside.join(".env"), "SECRET=1").unwrap();
            symlink(outside.join("sub"), root.join("link")).unwrap();

            assert!(is_secret_path_in(&root, Path::new("link/../.env")));
            assert!(!is_secret_path_in(&root, Path::new("link/../safe.txt")));

            // Symlink loop must fail closed as secret.
            symlink(root.join("loop_b"), root.join("loop_a")).unwrap();
            symlink(root.join("loop_a"), root.join("loop_b")).unwrap();
            assert!(is_secret_path_in(&root, Path::new("loop_a")));

            let _ = std::fs::remove_dir_all(&outside);
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
