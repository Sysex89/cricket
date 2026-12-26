//! Path confinement for `--confine` mode and bubblewrap (`bwrap`) OS sandbox
//! configuration for `--sandbox` mode.
//!
//! When confinement is on, every filesystem path a tool is about to touch is run
//! through [`confine`], which resolves it against the codebase root and rejects
//! anything that would escape — via an absolute path, `..`, or a symlink that
//! points out of the tree. When `--sandbox` is enabled on Linux, shell and git
//! tools are additionally wrapped with `bwrap` via [`sandboxed_command`].

use anyhow::{anyhow, Context, Result};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock};

/// Shared handle allowing `Agent` to configure the OS sandbox once probed while
/// shell and git tools observe the active configuration on each execution.
pub type SharedSandbox = Arc<RwLock<Option<OsSandboxConfig>>>;

/// Runtime configuration for bubblewrap (`bwrap`) process isolation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsSandboxConfig {
    /// Resolved path to the `bwrap` binary verified by [`probe_os_sandbox`].
    pub bwrap_path: PathBuf,
    /// Canonical codebase root, mounted read-write inside the sandbox.
    pub root: PathBuf,
    /// Allow network access (`--share-net`). Defaults to `false` (unshared via `--unshare-all`).
    pub allow_network: bool,
    /// Optional extra read-write mounts outside `root` (e.g. `CARGO_TARGET_DIR`).
    pub writable_paths: Vec<PathBuf>,
}

/// Host system paths bound read-only into the sandbox when present.
/// Deliberately omits `/etc/shadow` and the host user's `$HOME`.
const SYSTEM_RO_PATHS: &[&str] = &[
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/etc/pki",
    "/etc/passwd",
    "/etc/group",
    "/etc/nsswitch.conf",
    "/nix",
];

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

/// Return `CARGO_TARGET_DIR` when it is set, exists on disk, and points outside
/// `canonical_root` (and does not contain `canonical_root`).
pub(crate) fn cargo_target_dir_outside_root(canonical_root: &Path) -> Option<PathBuf> {
    let val = std::env::var_os("CARGO_TARGET_DIR")?;
    if val.is_empty() {
        return None;
    }
    let path = PathBuf::from(val);
    let abs = if path.is_absolute() {
        path
    } else {
        canonical_root.join(path)
    };
    let canon = std::fs::canonicalize(&abs).ok()?;
    if !canon.exists()
        || canon == Path::new("/")
        || canon.starts_with(canonical_root)
        || canonical_root.starts_with(&canon)
    {
        return None;
    }
    Some(canon)
}

#[cfg(target_os = "linux")]
fn find_bwrap_binary() -> Result<PathBuf> {
    use std::os::unix::fs::PermissionsExt;

    let is_exec = |p: &Path| {
        std::fs::metadata(p)
            .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
            .unwrap_or(false)
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("bwrap");
            if is_exec(&candidate) {
                return Ok(candidate);
            }
        }
    }

    let fallback = PathBuf::from("/usr/bin/bwrap");
    if is_exec(&fallback) {
        return Ok(fallback);
    }

    Err(anyhow!(
        "OS sandbox (--sandbox) requires bubblewrap ('bwrap'), which was not found in PATH or /usr/bin/bwrap. Install bubblewrap and try again."
    ))
}

/// Verify that a specific `bwrap` binary can create an isolated namespace.
#[cfg(any(target_os = "linux", test))]
fn probe_bwrap_binary(binary: &Path) -> Result<PathBuf> {
    let output = std::process::Command::new(binary)
        .args([
            "--ro-bind",
            "/",
            "/",
            "--unshare-pid",
            "--die-with-parent",
            "--",
            "/bin/true",
        ])
        .output()
        .map_err(|e| {
            anyhow!(
                "OS sandbox (--sandbox) failed to execute bubblewrap at '{}': {}. Install bubblewrap and ensure unprivileged user namespaces are enabled.",
                binary.display(),
                e
            )
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        if detail.is_empty() {
            return Err(anyhow!(
                "OS sandbox (--sandbox) probe using '{}' exited with status {}. Ensure unprivileged user namespaces are enabled (e.g., kernel.unprivileged_userns_clone=1 or AppArmor profile).",
                binary.display(),
                output.status
            ));
        }
        return Err(anyhow!(
            "OS sandbox (--sandbox) probe using '{}' failed ({}): {}. Ensure unprivileged user namespaces are enabled (e.g., kernel.unprivileged_userns_clone=1 or AppArmor profile).",
            binary.display(),
            output.status,
            detail
        ));
    }

    Ok(binary.to_path_buf())
}

/// Locate and probe bubblewrap (`bwrap`), failing closed if unavailable or
/// unusable (for example when unprivileged user namespaces are disabled).
pub fn probe_os_sandbox() -> Result<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let bin = find_bwrap_binary()?;
        probe_bwrap_binary(&bin)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(anyhow!(
            "OS sandbox (--sandbox) requires Linux with bubblewrap (bwrap)."
        ))
    }
}

fn push_env_ro_bind(args: &mut Vec<OsString>, var_name: &str, canonical_root: &Path) {
    let val = std::env::var_os(var_name);
    push_env_ro_bind_value(args, var_name, val.as_deref(), canonical_root);
}

fn push_env_ro_bind_value(
    args: &mut Vec<OsString>,
    var_name: &str,
    val: Option<&std::ffi::OsStr>,
    canonical_root: &Path,
) {
    let Some(val) = val else {
        return;
    };
    if val.is_empty() {
        return;
    }
    let path = PathBuf::from(val);
    let abs = if path.is_absolute() {
        path
    } else {
        canonical_root.join(path)
    };
    let Ok(canon) = std::fs::canonicalize(&abs) else {
        return;
    };
    if canon == Path::new("/")
        || canon.starts_with(canonical_root)
        || canonical_root.starts_with(&canon)
    {
        return;
    }
    args.push(OsString::from("--ro-bind"));
    args.push(canon.as_os_str().to_os_string());
    args.push(canon.as_os_str().to_os_string());

    if var_name == "CARGO_HOME" {
        for cred_name in ["credentials", "credentials.toml"] {
            let cred_path = canon.join(cred_name);
            if let Ok(meta) = std::fs::symlink_metadata(&cred_path) {
                let ft = meta.file_type();
                if ft.is_file() || ft.is_symlink() {
                    args.push(OsString::from("--ro-bind"));
                    args.push(OsString::from("/dev/null"));
                    args.push(cred_path.into_os_string());
                }
            }
        }
    }
}

/// Maximum directory recursion depth when scanning for secret files to mask in `bwrap`.
const MAX_SECRET_SCAN_DEPTH: usize = 16;
/// Maximum total filesystem entries inspected while scanning for secret files.
const MAX_SECRET_SCAN_ENTRIES: usize = 20_000;
/// Maximum number of secret file bind-mounts added to a single `bwrap` command.
const MAX_SECRET_MASKS: usize = 512;

/// Directories skipped during recursive secret scanning inside the project root.
const SECRET_SCAN_SKIP_DIRS: &[&str] = &[".git", "target", "node_modules"];

/// Recursively scan `canonical_root` for regular secret files matching
/// [`crate::security::is_secret_name`] without following symlinks and skipping
/// `.git`, `target`, and `node_modules`, subject to depth and entry bounds.
fn collect_sandbox_secret_files(canonical_root: &Path) -> Result<Vec<PathBuf>> {
    let mut secret_files = Vec::new();
    let mut entries_seen = 0usize;

    fn visit(
        dir: &Path,
        depth: usize,
        is_root: bool,
        entries_seen: &mut usize,
        secret_files: &mut Vec<PathBuf>,
    ) -> Result<()> {
        if depth > MAX_SECRET_SCAN_DEPTH
            || *entries_seen >= MAX_SECRET_SCAN_ENTRIES
            || secret_files.len() >= MAX_SECRET_MASKS
        {
            return Ok(());
        }

        let read_dir = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(e) if is_root => {
                return Err(e).with_context(|| {
                    format!(
                        "cannot scan sandbox root '{}' for secret files",
                        dir.display()
                    )
                });
            }
            Err(_) => return Ok(()),
        };

        let mut children: Vec<PathBuf> = Vec::new();
        for entry in read_dir {
            let entry = match entry {
                Ok(e) => e,
                Err(e) if is_root => {
                    return Err(e).with_context(|| {
                        format!(
                            "cannot read directory entry in sandbox root '{}'",
                            dir.display()
                        )
                    });
                }
                Err(_) => continue,
            };
            children.push(entry.path());
        }
        // Sort for deterministic traversal when bounds are reached.
        children.sort();

        for path in children {
            if *entries_seen >= MAX_SECRET_SCAN_ENTRIES
                || secret_files.len() >= MAX_SECRET_MASKS
            {
                break;
            }
            *entries_seen += 1;

            let meta = match std::fs::symlink_metadata(&path) {
                Ok(m) => m,
                Err(_) => continue,
            };
            let ft = meta.file_type();
            // Never follow symlinks when scanning or masking secret files.
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                let skip = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| SECRET_SCAN_SKIP_DIRS.contains(&name));
                if !skip && depth < MAX_SECRET_SCAN_DEPTH {
                    visit(&path, depth + 1, false, entries_seen, secret_files)?;
                }
            } else if ft.is_file() && crate::security::is_secret_name(&path) {
                secret_files.push(path);
            }
        }
        Ok(())
    }

    visit(canonical_root, 0, true, &mut entries_seen, &mut secret_files)?;
    secret_files.sort();
    Ok(secret_files)
}

/// Build the `bwrap` argument list for running `program` with `program_args`
/// confined to `cfg.root` at working directory `cwd`.
pub fn build_bwrap_args(
    cfg: &OsSandboxConfig,
    cwd: &Path,
    program: &str,
    program_args: &[&str],
) -> Result<Vec<OsString>> {
    let canonical_root = std::fs::canonicalize(&cfg.root)
        .map_err(|e| anyhow!("cannot resolve sandbox root '{}': {}", cfg.root.display(), e))?;
    let confined_cwd = confine(&canonical_root, cwd)
        .with_context(|| format!("sandbox cwd '{}' escapes root", cwd.display()))?;

    let mut args = Vec::new();
    args.push(OsString::from("--unshare-all"));
    if cfg.allow_network {
        args.push(OsString::from("--share-net"));
    }
    args.push(OsString::from("--die-with-parent"));
    args.push(OsString::from("--new-session"));

    args.push(OsString::from("--proc"));
    args.push(OsString::from("/proc"));
    args.push(OsString::from("--dev"));
    args.push(OsString::from("/dev"));
    args.push(OsString::from("--tmpfs"));
    args.push(OsString::from("/tmp"));

    for sys_path in SYSTEM_RO_PATHS {
        let p = Path::new(sys_path);
        if p.exists() {
            args.push(OsString::from("--ro-bind"));
            args.push(OsString::from(sys_path));
            args.push(OsString::from(sys_path));
        }
    }

    // Isolated empty home directory so host dotfiles and credentials are hidden.
    args.push(OsString::from("--tmpfs"));
    args.push(OsString::from("/sandbox-home"));
    args.push(OsString::from("--setenv"));
    args.push(OsString::from("HOME"));
    args.push(OsString::from("/sandbox-home"));
    args.push(OsString::from("--setenv"));
    args.push(OsString::from("TMPDIR"));
    args.push(OsString::from("/tmp"));
    args.push(OsString::from("--setenv"));
    args.push(OsString::from("TMP"));
    args.push(OsString::from("/tmp"));
    args.push(OsString::from("--setenv"));
    args.push(OsString::from("TEMP"));
    args.push(OsString::from("/tmp"));
    args.push(OsString::from("--unsetenv"));
    args.push(OsString::from("USERPROFILE"));

    // Read-only toolchain mounts.
    push_env_ro_bind(&mut args, "CARGO_HOME", &canonical_root);
    push_env_ro_bind(&mut args, "RUSTUP_HOME", &canonical_root);

    let mut mounted_writable: Vec<PathBuf> = Vec::new();
    let mut push_writable = |path: &Path, target_args: &mut Vec<OsString>| {
        if !path.is_absolute() {
            return;
        }
        let Ok(canon) = std::fs::canonicalize(path) else {
            return;
        };
        if !canon.exists()
            || canon == Path::new("/")
            || canon.starts_with(&canonical_root)
            || canonical_root.starts_with(&canon)
        {
            return;
        }
        if mounted_writable.contains(&canon) {
            return;
        }
        target_args.push(OsString::from("--bind"));
        target_args.push(canon.as_os_str().to_os_string());
        target_args.push(canon.as_os_str().to_os_string());
        mounted_writable.push(canon);
    };

    if let Some(target_dir) = cargo_target_dir_outside_root(&canonical_root) {
        push_writable(&target_dir, &mut args);
    }

    // Read-write project root mount; must precede secret file masks.
    args.push(OsString::from("--bind"));
    args.push(canonical_root.as_os_str().to_os_string());
    args.push(canonical_root.as_os_str().to_os_string());

    for extra in &cfg.writable_paths {
        push_writable(extra, &mut args);
    }

    // Mask existing secret regular files inside the project root and any
    // mounted extra writable directories (recursively). Uses symlink_metadata
    // so symlinks are never followed outside those trees.
    let mut secret_files = collect_sandbox_secret_files(&canonical_root)?;
    for writable_dir in &mounted_writable {
        if writable_dir.is_dir() {
            secret_files.extend(collect_sandbox_secret_files(writable_dir)?);
        } else if crate::security::is_secret_name(writable_dir) {
            secret_files.push(writable_dir.clone());
        }
    }
    secret_files.sort();
    secret_files.dedup();
    for path in secret_files {
        args.push(OsString::from("--ro-bind"));
        args.push(OsString::from("/dev/null"));
        args.push(path.into_os_string());
    }

    args.push(OsString::from("--chdir"));
    args.push(confined_cwd.into_os_string());
    args.push(OsString::from("--"));
    args.push(OsString::from(program));
    for arg in program_args {
        args.push(OsString::from(arg));
    }

    Ok(args)
}

/// Construct a `tokio::process::Command` running `program` inside `bwrap` with
/// the filtered child environment from [`crate::security::configure_child`].
pub fn sandboxed_command(
    cfg: &OsSandboxConfig,
    cwd: &Path,
    program: &str,
    program_args: &[&str],
) -> Result<tokio::process::Command> {
    let args = build_bwrap_args(cfg, cwd, program, program_args)?;
    let mut cmd = tokio::process::Command::new(&cfg.bwrap_path);
    cmd.args(args);
    crate::security::configure_child(&mut cmd);
    Ok(cmd)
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

    fn find_subsequence(haystack: &[OsString], needle: &[OsString]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    #[test]
    fn build_bwrap_args_unshares_and_toggles_network() {
        let root = temp_root("bwrap-net");
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();

        let mut cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };

        let offline = build_bwrap_args(&cfg, Path::new("sub"), "sh", &["-c", "echo hi"]).unwrap();
        assert!(offline.contains(&OsString::from("--unshare-all")));
        assert!(!offline.contains(&OsString::from("--share-net")));
        assert!(find_subsequence(
            &offline,
            &[OsString::from("--tmpfs"), OsString::from("/sandbox-home")]
        )
        .is_some());
        assert!(find_subsequence(
            &offline,
            &[
                OsString::from("--setenv"),
                OsString::from("HOME"),
                OsString::from("/sandbox-home"),
            ]
        )
        .is_some());
        assert!(find_subsequence(
            &offline,
            &[
                OsString::from("--bind"),
                root.clone().into_os_string(),
                root.clone().into_os_string(),
            ]
        )
        .is_some());
        assert!(find_subsequence(
            &offline,
            &[OsString::from("--chdir"), sub.into_os_string()]
        )
        .is_some());
        assert!(find_subsequence(
            &offline,
            &[
                OsString::from("--"),
                OsString::from("sh"),
                OsString::from("-c"),
                OsString::from("echo hi"),
            ]
        )
        .is_some());
        assert!(!offline.contains(&OsString::from("/etc/shadow")));

        cfg.allow_network = true;
        let online = build_bwrap_args(&cfg, Path::new("."), "true", &[]).unwrap();
        assert!(online.contains(&OsString::from("--unshare-all")));
        assert!(online.contains(&OsString::from("--share-net")));

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn build_bwrap_args_masks_top_level_secrets_after_root_bind() {
        let root = temp_root("bwrap-secrets");
        let outside = temp_root("bwrap-secrets-outside");
        let env_file = root.join(".env");
        let key_file = root.join("key.mistral");
        let auth_file = root.join("auth.json");
        let cargo_toml = root.join("Cargo.toml");
        let key_rs = root.join("key.rs");
        std::fs::write(&env_file, "DUMMY=1").unwrap();
        std::fs::write(&key_file, "dummy-key").unwrap();
        std::fs::write(&auth_file, r#"{"version":1,"providers":{}}"#).unwrap();
        std::fs::write(&cargo_toml, "[package]").unwrap();
        std::fs::write(&key_rs, "pub fn key() {}").unwrap();

        #[cfg(unix)]
        let secret_link = {
            let outside_env = outside.join("real.env");
            std::fs::write(&outside_env, "OUTSIDE=1").unwrap();
            let link = root.join(".env.local");
            std::os::unix::fs::symlink(&outside_env, &link).unwrap();
            link
        };

        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };

        let args = build_bwrap_args(&cfg, Path::new("."), "sh", &["-c", "true"]).unwrap();
        let root_bind_idx = find_subsequence(
            &args,
            &[
                OsString::from("--bind"),
                root.clone().into_os_string(),
                root.clone().into_os_string(),
            ],
        )
        .expect("root bind mount must be present");

        for secret in [&env_file, &key_file, &auth_file] {
            let mask_idx = find_subsequence(
                &args,
                &[
                    OsString::from("--ro-bind"),
                    OsString::from("/dev/null"),
                    secret.clone().into_os_string(),
                ],
            )
            .unwrap_or_else(|| panic!("expected /dev/null mask for {}", secret.display()));
            assert!(
                mask_idx > root_bind_idx,
                "mask for {} must come after writable root bind",
                secret.display()
            );
        }

        for normal in [&cargo_toml, &key_rs] {
            assert!(
                find_subsequence(
                    &args,
                    &[
                        OsString::from("--ro-bind"),
                        OsString::from("/dev/null"),
                        normal.clone().into_os_string(),
                    ],
                )
                .is_none(),
                "ordinary file {} must not be masked",
                normal.display()
            );
        }

        #[cfg(unix)]
        assert!(
            find_subsequence(
                &args,
                &[
                    OsString::from("--ro-bind"),
                    OsString::from("/dev/null"),
                    secret_link.into_os_string(),
                ],
            )
            .is_none(),
            "symlinks must not be followed when masking secret regular files"
        );

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn build_bwrap_args_rejects_escaping_cwd() {
        let root = temp_root("bwrap-escape");
        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };

        assert!(build_bwrap_args(&cfg, Path::new(".."), "sh", &["-c", "true"]).is_err());
        assert!(build_bwrap_args(&cfg, Path::new("../outside"), "sh", &["-c", "true"]).is_err());
        assert!(build_bwrap_args(&cfg, Path::new("/etc"), "sh", &["-c", "true"]).is_err());

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn build_bwrap_args_deduplicates_writable_paths() {
        let root = temp_root("bwrap-rw-root");
        let extra = temp_root("bwrap-rw-extra");
        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: vec![root.clone(), extra.clone(), extra.clone()],
        };

        let args = build_bwrap_args(&cfg, Path::new("."), "true", &[]).unwrap();
        let extra_bind = [
            OsString::from("--bind"),
            extra.clone().into_os_string(),
            extra.clone().into_os_string(),
        ];
        let root_bind = [
            OsString::from("--bind"),
            root.clone().into_os_string(),
            root.clone().into_os_string(),
        ];
        assert_eq!(
            args.windows(3).filter(|w| *w == extra_bind).count(),
            1,
            "extra writable path should be bound once"
        );
        assert_eq!(
            args.windows(3).filter(|w| *w == root_bind).count(),
            1,
            "root should be bound once"
        );

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&extra).ok();
    }

    #[test]
    fn probe_bwrap_binary_fails_closed_for_missing_binary() {
        let err = probe_bwrap_binary(Path::new("/nonexistent/bwrap")).unwrap_err();
        assert!(err.to_string().contains("bubblewrap"), "got: {err}");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn live_bwrap_sandbox_isolates_root_and_masks_secrets() {
        let bwrap_path = match probe_os_sandbox() {
            Ok(path) => path,
            Err(e) => {
                eprintln!("skipping live bwrap test: {e}");
                return;
            }
        };

        let root = temp_root("bwrap-live-root");
        let outside = temp_root("bwrap-live-outside");
        std::fs::write(root.join("visible.txt"), "hello-root").unwrap();
        std::fs::write(root.join(".env"), "DUMMY_ENV_VALUE=should-be-masked").unwrap();

        let cfg = OsSandboxConfig {
            bwrap_path,
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };

        let outside_file = outside.join("escaped.txt");
        let script = format!(
            "printf inside > created.txt && cat visible.txt && printf '|env=' && {{ cat .env 2>/dev/null; printf '|'; }} && if touch '{}' 2>/dev/null; then echo WROTE_OUTSIDE; else echo BLOCKED_OUTSIDE; fi",
            outside_file.display()
        );
        let output = sandboxed_command(&cfg, &root, "sh", &["-c", &script])
            .unwrap()
            .output()
            .await
            .unwrap();
        assert!(
            output.status.success(),
            "bwrap command failed: stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("hello-root"), "got: {stdout}");
        // Depending on the system, reading the mask gives nothing or is refused.
        // Either way none of the file's contents may come through.
        assert!(
            stdout.contains("|env=|"),
            "nothing should be readable from the masked .env, got: {stdout}"
        );
        assert!(stdout.contains("BLOCKED_OUTSIDE"), "got: {stdout}");
        assert_eq!(std::fs::read_to_string(root.join("created.txt")).unwrap(), "inside");
        assert!(!outside_file.exists(), "sandbox must not write outside root");

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn build_bwrap_args_masks_nested_secrets_and_skips_ignored_dirs_and_symlinks() {
        let root = temp_root("bwrap-nested-secrets");
        let outside = temp_root("bwrap-nested-outside");

        // Nested secrets that MUST be masked
        let sub_env = root.join("sub/.env");
        let cfg_auth = root.join("config/auth.json");
        let keys_rsa = root.join("keys/id_rsa");
        let deep_pem = root.join("a/b/c/server.pem");
        for p in [&sub_env, &cfg_auth, &keys_rsa, &deep_pem] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "SECRET").unwrap();
        }

        // Ordinary nested files + sample files that MUST NOT be masked
        let normal_rs = root.join("sub/app.rs");
        let env_example = root.join("config/.env.example");
        std::fs::write(&normal_rs, "fn main() {}").unwrap();
        std::fs::write(&env_example, "KEY=placeholder").unwrap();

        // Ignored dirs (.git, target, node_modules) that MUST be skipped
        let git_env = root.join(".git/.env");
        let target_auth = root.join("target/auth.json");
        let nm_env = root.join("node_modules/pkg/.env");
        for p in [&git_env, &target_auth, &nm_env] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "IGNORED").unwrap();
        }

        // Symlinked directory & symlinked secret file pointing outside MUST NOT be followed
        #[cfg(unix)]
        let (linked_dir_secret, linked_file_secret) = {
            let outside_sub = outside.join("ext");
            std::fs::create_dir_all(&outside_sub).unwrap();
            let outside_env = outside_sub.join(".env");
            std::fs::write(&outside_env, "OUTSIDE").unwrap();
            std::os::unix::fs::symlink(&outside_sub, root.join("linked_dir")).unwrap();
            let file_link = root.join("sub/linked.pem");
            std::os::unix::fs::symlink(&outside_env, &file_link).unwrap();
            (root.join("linked_dir/.env"), file_link)
        };

        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };
        let args = build_bwrap_args(&cfg, Path::new("."), "sh", &["-c", "true"]).unwrap();
        let root_bind_idx = find_subsequence(
            &args,
            &[
                OsString::from("--bind"),
                root.clone().into_os_string(),
                root.clone().into_os_string(),
            ],
        )
        .expect("root bind mount must be present");

        for secret in [&sub_env, &cfg_auth, &keys_rsa, &deep_pem] {
            let mask_idx = find_subsequence(
                &args,
                &[
                    OsString::from("--ro-bind"),
                    OsString::from("/dev/null"),
                    secret.clone().into_os_string(),
                ],
            )
            .unwrap_or_else(|| panic!("expected nested /dev/null mask for {}", secret.display()));
            assert!(mask_idx > root_bind_idx);
        }

        for unmasked in [&normal_rs, &env_example, &git_env, &target_auth, &nm_env] {
            assert!(
                find_subsequence(
                    &args,
                    &[
                        OsString::from("--ro-bind"),
                        OsString::from("/dev/null"),
                        unmasked.clone().into_os_string(),
                    ],
                )
                .is_none(),
                "path {} must not be masked",
                unmasked.display()
            );
        }

        #[cfg(unix)]
        for link_target in [&linked_dir_secret, &linked_file_secret] {
            assert!(
                find_subsequence(
                    &args,
                    &[
                        OsString::from("--ro-bind"),
                        OsString::from("/dev/null"),
                        link_target.clone().into_os_string(),
                    ],
                )
                .is_none(),
                "symlink path {} must not be followed or masked",
                link_target.display()
            );
        }

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&outside).ok();
    }

    #[test]
    fn push_env_ro_bind_rejects_root_via_dotdot_and_masks_cargo_credentials() {
        let root = temp_root("bwrap-cargo-home-root");

        // CARGO_HOME="/usr/.." canonicalizes to "/" and must never be mounted.
        {
            let mut args = Vec::new();
            push_env_ro_bind_value(
                &mut args,
                "CARGO_HOME",
                Some(std::ffi::OsStr::new("/usr/..")),
                &root,
            );
            assert!(
                args.is_empty(),
                "host '/' must never be ro-bound via CARGO_HOME=/usr/.., got: {args:?}"
            );
        }

        // CARGO_HOME pointing inside or containing canonical_root must be skipped.
        {
            let inside = root.join(".cargo");
            std::fs::create_dir_all(&inside).unwrap();
            let mut args = Vec::new();
            push_env_ro_bind_value(&mut args, "CARGO_HOME", Some(inside.as_os_str()), &root);
            assert!(args.is_empty(), "CARGO_HOME inside root must be skipped");

            if let Some(parent) = root.parent() {
                let mut parent_args = Vec::new();
                push_env_ro_bind_value(
                    &mut parent_args,
                    "CARGO_HOME",
                    Some(parent.as_os_str()),
                    &root,
                );
                assert!(
                    parent_args.is_empty(),
                    "CARGO_HOME containing root must be skipped"
                );
            }
        }

        // Valid CARGO_HOME mounts canonical path and masks credentials & credentials.toml.
        {
            let cargo_home = temp_root("bwrap-cargo-home-valid");
            let sub = cargo_home.join("sub");
            std::fs::create_dir_all(&sub).unwrap();
            let creds = cargo_home.join("credentials");
            let creds_toml = cargo_home.join("credentials.toml");
            std::fs::write(&creds, "[registry]\ntoken = \"secret\"").unwrap();
            std::fs::write(&creds_toml, "[registry]\ntoken = \"secret\"").unwrap();

            // Supply an uncanonicalized path (`sub/..`) to verify canonicalization.
            let uncanon = sub.join("..");
            let mut args = Vec::new();
            push_env_ro_bind_value(&mut args, "CARGO_HOME", Some(uncanon.as_os_str()), &root);

            let ro_bind_idx = find_subsequence(
                &args,
                &[
                    OsString::from("--ro-bind"),
                    cargo_home.clone().into_os_string(),
                    cargo_home.clone().into_os_string(),
                ],
            )
            .expect("CARGO_HOME should be ro-bound using canonical path");

            for cred in [&creds, &creds_toml] {
                let mask_idx = find_subsequence(
                    &args,
                    &[
                        OsString::from("--ro-bind"),
                        OsString::from("/dev/null"),
                        cred.clone().into_os_string(),
                    ],
                )
                .unwrap_or_else(|| panic!("expected mask for {}", cred.display()));
                assert!(mask_idx > ro_bind_idx);
            }

            std::fs::remove_dir_all(&cargo_home).ok();
        }

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn build_bwrap_args_scrubs_tmp_temp_and_userprofile() {
        let root = temp_root("bwrap-env-scrub");
        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: Vec::new(),
        };

        let args = build_bwrap_args(&cfg, Path::new("."), "true", &[]).unwrap();
        for var in ["TMPDIR", "TMP", "TEMP"] {
            assert!(
                find_subsequence(
                    &args,
                    &[
                        OsString::from("--setenv"),
                        OsString::from(var),
                        OsString::from("/tmp"),
                    ],
                )
                .is_some(),
                "expected --setenv {var} /tmp"
            );
        }
        assert!(
            find_subsequence(
                &args,
                &[OsString::from("--unsetenv"), OsString::from("USERPROFILE")],
            )
            .is_some(),
            "expected --unsetenv USERPROFILE"
        );

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn build_bwrap_args_binds_canonical_writable_paths_and_masks_their_secrets() {
        let root = temp_root("bwrap-writable-canon-root");
        let extra = temp_root("bwrap-writable-canon-extra");
        let extra_sub = extra.join("sub");
        std::fs::create_dir_all(&extra_sub).unwrap();
        let extra_secret = extra.join(".env");
        std::fs::write(&extra_secret, "EXTRA_SECRET=1").unwrap();

        // Supply an uncanonicalized path with `..` that resolves to `extra`.
        let uncanon = extra_sub.join("..");
        let cfg = OsSandboxConfig {
            bwrap_path: PathBuf::from("/usr/bin/bwrap"),
            root: root.clone(),
            allow_network: false,
            writable_paths: vec![uncanon.clone()],
        };

        let args = build_bwrap_args(&cfg, Path::new("."), "true", &[]).unwrap();
        let extra_bind_idx = find_subsequence(
            &args,
            &[
                OsString::from("--bind"),
                extra.clone().into_os_string(),
                extra.clone().into_os_string(),
            ],
        )
        .expect("writable path should be bound using its canonical path");
        assert!(
            find_subsequence(
                &args,
                &[
                    OsString::from("--bind"),
                    uncanon.clone().into_os_string(),
                    uncanon.into_os_string(),
                ],
            )
            .is_none(),
            "uncanonicalized writable path must not be passed to --bind"
        );

        let mask_idx = find_subsequence(
            &args,
            &[
                OsString::from("--ro-bind"),
                OsString::from("/dev/null"),
                extra_secret.clone().into_os_string(),
            ],
        )
        .expect("secret file inside writable_paths must be masked");
        assert!(mask_idx > extra_bind_idx);

        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&extra).ok();
    }
}
