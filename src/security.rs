//! Shared helpers for keeping credentials out of child processes and tool output.

use std::path::Path;
use tokio::process::Command;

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
    if let Some(key) = explicit_key.filter(|key| !key.is_empty()) {
        secrets.push(key.to_owned());
    }
    for name in [
        "LLM_API_KEY",
        "MISTRAL_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
    ] {
        if let Ok(key) = std::env::var(name) {
            if !key.is_empty() && !secrets.iter().any(|known| known == &key) {
                secrets.push(key);
            }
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
    canonicalize_with_missing(path)
        .map(|canonical| is_secret_name(&canonical))
        .unwrap_or(true)
}

/// Resolve existing symlink prefixes while allowing the final path not to
/// exist yet (for example, a write target). `canonicalize` alone misses a
/// dangling symlink whose target has a secret filename.
fn canonicalize_with_missing(path: &Path) -> std::io::Result<std::path::PathBuf> {
    let mut current = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut suffix = Vec::new();
    let mut seen_links = std::collections::HashSet::new();

    for _ in 0..40 {
        if let Ok(canonical) = std::fs::canonicalize(&current) {
            let mut resolved = canonical;
            for component in suffix.iter().rev() {
                resolved.push(component);
            }
            return Ok(resolved);
        }

        if let Ok(metadata) = std::fs::symlink_metadata(&current) {
            if metadata.file_type().is_symlink() {
                if !seen_links.insert(current.clone()) {
                    break;
                }
                let target = std::fs::read_link(&current)?;
                current = if target.is_absolute() {
                    target
                } else {
                    current
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(target)
                };
                continue;
            }
        }

        let Some(name) = current.file_name() else {
            break;
        };
        suffix.push(name.to_os_string());
        let Some(parent) = current.parent() else {
            break;
        };
        current = parent.to_path_buf();
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "could not resolve path",
    ))
}

fn is_secret_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();

    if name == "key" || name.starts_with("key.") {
        return true;
    }

    if name.ends_with(".example") || name.ends_with(".sample") {
        return false;
    }
    name == ".env"
        || name == ".envrc"
        || name.starts_with(".env.")
        || name.starts_with(".env-")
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
            ".env",
            ".envrc",
            ".env.local",
            ".env-production",
        ] {
            assert!(is_secret_path(Path::new(name)), "{name}");
        }
        for name in [
            ".env.example",
            ".env.sample",
            ".env.production.example",
            "config.env",
        ] {
            assert!(!is_secret_path(Path::new(name)), "{name}");
        }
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
        let _ = std::fs::remove_file(alias);
        let _ = std::fs::remove_dir(dir);
    }
}
