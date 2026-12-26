//! Automatic isolated `git worktree` sessions for `--worktree [NAME]`.
//!
//! Creates a dedicated branch (`cricket/<slug>`) and sibling worktree directory
//! outside the main checkout so the primary working tree stays untouched and
//! concurrent Cricket sessions cannot clobber each other.

use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

const WORKTREES_DIR_NAME: &str = ".cricket-worktrees";
const BRANCH_PREFIX: &str = "cricket/";

/// Active isolated worktree created for this Cricket process.
#[derive(Debug, Clone)]
pub struct WorktreeSession {
    pub repo_root: PathBuf,
    pub worktree_path: PathBuf,
    pub git_common_dir: Option<PathBuf>,
    pub branch: String,
    pub base_commit: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeStatus {
    pub dirty_files: usize,
    pub new_commits: usize,
}

impl WorktreeSession {
    /// Create a new linked git worktree branched from `HEAD`.
    ///
    /// `requested_name` of `None` or `"auto"` generates a short OS-random slug.
    /// Existing branches or directories are never overwritten.
    pub fn create(start_dir: &Path, requested_name: Option<&str>) -> Result<Self> {
        let repo_root_str = git_output(start_dir, &["rev-parse", "--show-toplevel"])
            .context("--worktree requires a git repository")?;
        let repo_root = PathBuf::from(repo_root_str.trim());
        let repo_root = std::fs::canonicalize(&repo_root).unwrap_or(repo_root);

        let base_commit = git_output(&repo_root, &["rev-parse", "--verify", "HEAD"])
            .context("--worktree requires at least one commit (HEAD)")?
            .trim()
            .to_string();

        let git_common_dir = git_output(&repo_root, &["rev-parse", "--path-format=absolute", "--git-common-dir"])
            .ok()
            .map(|s| PathBuf::from(s.trim()))
            .filter(|p| p.is_dir());

        let slug = match requested_name.map(str::trim).filter(|s| !s.is_empty() && *s != "auto") {
            Some(raw) => validate_slug(raw)?,
            None => random_slug()?,
        };
        let branch = format!("{BRANCH_PREFIX}{slug}");

        let repo_name = repo_root
            .file_name()
            .and_then(|n| n.to_str())
            .map(sanitize_repo_name)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "repo".to_string());
        let parent = repo_root
            .parent()
            .context("Cannot place worktree beside filesystem root")?;
        let base_dir = parent.join(WORKTREES_DIR_NAME);
        std::fs::create_dir_all(&base_dir)
            .with_context(|| format!("Failed to create {}", base_dir.display()))?;
        let worktree_path = base_dir.join(format!("{repo_name}-{slug}"));
        ensure!(
            !worktree_path.exists(),
            "Worktree path already exists: {}",
            worktree_path.display()
        );

        let branch_ref = format!("refs/heads/{branch}");
        if git_status_ok(&repo_root, &["show-ref", "--verify", "--quiet", &branch_ref]) {
            bail!("Branch '{}' already exists", branch);
        }

        let wt_str = worktree_path
            .to_str()
            .context("Worktree path must be valid UTF-8")?;
        git_output(
            &repo_root,
            &["worktree", "add", "-b", &branch, wt_str, "HEAD"],
        )
        .with_context(|| format!("Failed to create git worktree at {}", worktree_path.display()))?;

        let worktree_path = std::fs::canonicalize(&worktree_path).unwrap_or(worktree_path);

        Ok(Self {
            repo_root,
            worktree_path,
            git_common_dir,
            branch,
            base_commit,
        })
    }

    /// Inspect uncommitted files and new commits inside the worktree.
    pub fn status(&self) -> Result<WorktreeStatus> {
        let porcelain = git_output(&self.worktree_path, &["status", "--porcelain"])?;
        let dirty_files = porcelain.lines().filter(|l| !l.trim().is_empty()).count();
        let range = format!("{}..HEAD", self.base_commit);
        let count_str = git_output(&self.worktree_path, &["rev-list", "--count", &range])?;
        let new_commits = count_str.trim().parse::<usize>().unwrap_or(0);
        Ok(WorktreeStatus {
            dirty_files,
            new_commits,
        })
    }

    /// Finalize the worktree on exit: auto-remove only if completely clean and
    /// at the base commit; otherwise preserve it and return human guidance.
    pub fn finish(&self) -> String {
        let status = match self.status() {
            Ok(s) => s,
            Err(e) => {
                return format!(
                    "Kept worktree {} (branch {}): could not inspect status ({})",
                    self.worktree_path.display(),
                    self.branch,
                    e
                );
            }
        };

        if status.dirty_files == 0 && status.new_commits == 0 {
            let wt_str = self.worktree_path.to_string_lossy().into_owned();
            let rm_ok = git_status_ok(&self.repo_root, &["worktree", "remove", &wt_str]);
            if rm_ok {
                let _ = git_status_ok(&self.repo_root, &["branch", "-d", &self.branch]);
                if let Some(parent) = self.worktree_path.parent() {
                    let _ = std::fs::remove_dir(parent);
                }
                return format!(
                    "Removed clean worktree {} (branch {}).",
                    self.worktree_path.display(),
                    self.branch
                );
            }
        }

        let wt = self.worktree_path.display();
        format!(
            "Worktree kept: {wt}\n  branch: {} ({} dirty file(s), {} new commit(s))\n  \
             inspect: git -C '{wt}' status\n  \
             remove:  git -C '{}' worktree remove '{wt}' && git -C '{}' branch -D '{}'",
            self.branch,
            status.dirty_files,
            status.new_commits,
            self.repo_root.display(),
            self.repo_root.display(),
            self.branch
        )
    }
}

fn validate_slug(raw: &str) -> Result<String> {
    ensure!(
        !raw.is_empty()
            && raw.len() <= 64
            && !raw.starts_with('-')
            && !raw.starts_with('.')
            && !raw.ends_with('.')
            && !raw.ends_with(".lock")
            && !raw.contains("..")
            && raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
        "Invalid worktree name '{}': use 1..=64 characters from [A-Za-z0-9._-] without leading/trailing '.', '..', or '.lock'",
        raw
    );
    Ok(raw.to_string())
}

fn sanitize_repo_name(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(40)
        .collect()
}

fn random_slug() -> Result<String> {
    let mut bytes = [0u8; 4];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| anyhow::anyhow!("Failed to generate worktree name: {}", e))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

fn scrubbed_git(dir: &Path, args: &[&str]) -> Command {
    const ALLOWED: &[&str] = &[
        "PATH", "HOME", "TERM", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP",
        "SYSTEMROOT", "WINDIR", "USERPROFILE",
    ];
    let inherited: Vec<_> = std::env::vars_os()
        .filter(|(k, _)| ALLOWED.iter().any(|a| k.eq_ignore_ascii_case(a)))
        .collect();
    let mut cmd = Command::new("git");
    cmd.env_clear()
        .envs(inherited)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_COUNT", "2")
        .env("GIT_CONFIG_KEY_0", "commit.gpgsign")
        .env("GIT_CONFIG_VALUE_0", "false")
        .env("GIT_CONFIG_KEY_1", "core.hooksPath")
        .env("GIT_CONFIG_VALUE_1", if cfg!(windows) { "NUL" } else { "/dev/null" })
        .current_dir(dir)
        .args(args);
    cmd
}

fn git_output(dir: &Path, args: &[&str]) -> Result<String> {
    let out = scrubbed_git(dir, args)
        .output()
        .context("Failed to execute git")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("git {} failed: {}", args.join(" "), stderr.trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn git_status_ok(dir: &Path, args: &[&str]) -> bool {
    scrubbed_git(dir, args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_temp_repo() -> (tempfile::TempDir, PathBuf) {
        let parent = tempfile::tempdir().unwrap();
        let repo = parent.path().join("demo");
        std::fs::create_dir_all(&repo).unwrap();
        assert!(git_status_ok(&repo, &["init", "--quiet"]));
        assert!(git_status_ok(&repo, &["config", "user.name", "Test"]));
        assert!(git_status_ok(&repo, &["config", "user.email", "test@example.com"]));
        std::fs::write(repo.join("README.md"), "hello\n").unwrap();
        assert!(git_status_ok(&repo, &["add", "README.md"]));
        assert!(git_status_ok(&repo, &["commit", "--quiet", "-m", "init"]));
        (parent, repo)
    }

    #[test]
    fn clean_worktree_creates_and_auto_cleans() {
        let (_tmp, repo) = init_temp_repo();
        let wt = WorktreeSession::create(&repo, Some("clean-test")).unwrap();
        assert!(wt.worktree_path.is_dir());
        assert_eq!(wt.branch, "cricket/clean-test");
        assert!(wt.worktree_path.join("README.md").is_file());
        assert!(wt.worktree_path != wt.repo_root);
        let msg = wt.finish();
        assert!(msg.contains("Removed clean worktree"), "got: {msg}");
        assert!(!wt.worktree_path.exists());
    }

    #[test]
    fn dirty_worktree_is_preserved_and_main_checkout_stays_clean() {
        let (_tmp, repo) = init_temp_repo();
        let wt = WorktreeSession::create(&repo, Some("dirty-test")).unwrap();
        std::fs::write(wt.worktree_path.join("new.txt"), "work\n").unwrap();
        assert!(!repo.join("new.txt").exists());
        let msg = wt.finish();
        assert!(msg.contains("Worktree kept"), "got: {msg}");
        assert!(msg.contains("1 dirty file"), "got: {msg}");
        assert!(wt.worktree_path.exists());
        // Cleanup test artifact
        let _ = git_status_ok(
            &wt.repo_root,
            &["worktree", "remove", "--force", &wt.worktree_path.to_string_lossy()],
        );
    }

    #[test]
    fn rejects_unsafe_names_and_existing_branch() {
        let (tmp, repo) = init_temp_repo();
        for bad in [
            "../escape",
            "a/b",
            "-flag",
            "a..b",
            "bad name",
            "",
            ".",
            "..",
            ".hidden",
            "trailing.",
            "foo.lock",
            "a.b.lock",
        ] {
            assert!(validate_slug(bad).is_err(), "expected error for {bad:?}");
        }
        // Git-invalid ref names must fail early before creating `.cricket-worktrees/`.
        for bad in [".hidden", "trailing.", "foo.lock"] {
            assert!(
                WorktreeSession::create(&repo, Some(bad)).is_err(),
                "expected create() error for {bad:?}"
            );
            assert!(
                !tmp.path().join(WORKTREES_DIR_NAME).exists(),
                ".cricket-worktrees should not be created when slug {bad:?} is rejected"
            );
        }
        // Valid slugs containing interior dots still work.
        assert_eq!(validate_slug("v1.2.3-fix").unwrap(), "v1.2.3-fix");
        assert_eq!(validate_slug("lock.foo").unwrap(), "lock.foo");

        let wt = WorktreeSession::create(&repo, Some("dup")).unwrap();
        assert!(WorktreeSession::create(&repo, Some("dup")).is_err());
        let _ = wt.finish();
    }
}
