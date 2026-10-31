//! Path confinement for `--confine` mode.
//!
//! When confinement is on, every filesystem path a tool is about to touch is run
//! through [`confine`], which resolves it against the codebase root and rejects
//! anything that would escape — via an absolute path, `..`, or a symlink that
//! points out of the tree. This is an in-process guard (no OS sandbox), so it
//! only constrains the tools that route paths through it; arbitrary shells are
//! handled separately by disabling them (`--no-shell`).

use anyhow::{anyhow, Result};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

/// Lexically resolve `.` and `..` without touching the filesystem. For an
/// absolute path, a `..` that climbs past the root simply leaves the root in
/// place (so it can never produce something above `/`); the resulting path is
/// then checked against the confinement root by the caller.
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Resolve symlinks on the longest existing prefix of `path`, then re-attach the
/// (not-yet-existing) remainder. This means a symlink pointing outside the root
/// is caught even when the final path component doesn't exist yet (e.g. the
/// target of a `write_file` that creates a new file under a symlinked dir).
fn resolve_existing_prefix(path: &Path) -> Result<PathBuf> {
    let mut existing = path.to_path_buf();
    let mut tail: Vec<OsString> = Vec::new();
    while match std::fs::symlink_metadata(&existing) {
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(e) => return Err(e.into()),
    } {
        match existing.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                if !existing.pop() {
                    break;
                }
            }
            None => break,
        }
    }
    // Fail closed for dangling symlinks and inaccessible prefixes.
    let mut resolved = std::fs::canonicalize(&existing)?;
    for name in tail.iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

/// Resolve `candidate` (possibly relative) against `root` and ensure it stays
/// inside `root`. Returns the safe absolute path, or an error if it escapes.
pub fn confine(root: &Path, candidate: &Path) -> Result<PathBuf> {
    let root = std::fs::canonicalize(root)
        .map_err(|e| anyhow!("cannot resolve confinement root '{}': {}", root.display(), e))?;

    let absolute = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    let resolved = resolve_existing_prefix(&normalize_lexical(&absolute))?;

    if resolved == root || resolved.starts_with(&root) {
        Ok(resolved)
    } else {
        Err(anyhow!(
            "path '{}' is outside the allowed directory '{}'",
            candidate.display(),
            root.display()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_root(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("cricket-sandbox-{}-{}-{}", tag, std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        // Canonicalize so comparisons aren't tripped up by /tmp -> /private/tmp etc.
        std::fs::canonicalize(&dir).unwrap()
    }

    #[test]
    fn relative_path_resolves_inside_root() {
        let root = temp_root("inside");
        let got = confine(&root, Path::new("src/main.rs")).unwrap();
        assert_eq!(got, root.join("src/main.rs"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn dot_resolves_to_root() {
        let root = temp_root("dot");
        assert_eq!(confine(&root, Path::new(".")).unwrap(), root);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn interior_parent_dir_is_allowed() {
        let root = temp_root("interior");
        // a/../b stays within the root.
        assert_eq!(confine(&root, Path::new("a/../b")).unwrap(), root.join("b"));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn parent_escape_is_rejected() {
        let root = temp_root("escape");
        assert!(confine(&root, Path::new("../secret")).is_err());
        assert!(confine(&root, Path::new("../../etc/passwd")).is_err());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn absolute_outside_is_rejected() {
        let root = temp_root("abs");
        assert!(confine(&root, Path::new("/etc/passwd")).is_err());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn absolute_inside_is_allowed() {
        let root = temp_root("abs-in");
        let inside = root.join("sub/file.txt");
        assert_eq!(confine(&root, &inside).unwrap(), inside);
        std::fs::remove_dir_all(&root).ok();
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_rejected() {
        use std::os::unix::fs::symlink;
        let root = temp_root("symlink");
        let outside = temp_root("symlink-target");
        std::fs::write(outside.join("secret.txt"), "shh").unwrap();
        symlink(&outside, root.join("escape")).unwrap();
        // Following the symlink out of the root must be rejected.
        assert!(confine(&root, Path::new("escape/secret.txt")).is_err());
        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[cfg(unix)]
    #[test]
    fn dangling_symlink_cannot_redirect_a_new_file() {
        let root = temp_root("dangling");
        let outside = temp_root("dangling-outside");
        std::os::unix::fs::symlink(outside.join("not-created"), root.join("alias")).unwrap();
        assert!(confine(&root, Path::new("alias")).is_err());
        assert!(confine(&root, Path::new("alias/new.txt")).is_err());
        std::fs::remove_dir_all(root).unwrap();
        std::fs::remove_dir_all(outside).unwrap();
    }
}
