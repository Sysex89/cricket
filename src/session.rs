use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::llm::Message;

/// Seconds since the Unix epoch.
pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Base directory for Cricket data. Honors `CRICKET_HOME` if set, otherwise
/// `~/.cricket`.
pub(crate) fn cricket_home() -> PathBuf {
    if let Some(dir) = std::env::var_os("CRICKET_HOME") {
        return PathBuf::from(dir);
    }
    let base = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join(".cricket")
}

/// Directory where sessions are stored (`~/.cricket/sessions`).
pub fn sessions_dir() -> PathBuf {
    cricket_home().join("sessions")
}

/// Directory for the user's personal, cross-project notes and documentation
/// (`~/.cricket/docs`). Created by `make dist`; the agent greps it for the
/// user's conventions and frequently-used snippets when not confined.
pub(crate) fn docs_dir() -> PathBuf {
    cricket_home().join("docs")
}

/// Supported on-disk verification formats. Reject unknown versions rather than
/// interpreting them as version 1 or silently discarding their pending work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub enum VerificationVersion {
    V1,
    V2,
}

impl TryFrom<u32> for VerificationVersion {
    type Error = String;

    fn try_from(version: u32) -> std::result::Result<Self, Self::Error> {
        match version {
            1 => Ok(Self::V1),
            2 => Ok(Self::V2),
            _ => Err(format!("Unsupported verification version: {}", version)),
        }
    }
}

impl From<VerificationVersion> for u32 {
    fn from(version: VerificationVersion) -> Self {
        match version {
            VerificationVersion::V1 => 1,
            VerificationVersion::V2 => 2,
        }
    }
}

/// An interrupted operation is recorded by name only, never replayed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationCheckpoint {
    pub tool: String,
}

/// Persistent verification bookkeeping, maintained by the agent. Saved paths
/// and fingerprints must be checked against the current workspace on resume.
/// There are deliberately no defaults for missing fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationState {
    pub version: VerificationVersion,
    /// Canonical project root at the time the record was captured.
    pub project_root: PathBuf,
    /// Paths relative to project_root that still require a covering check.
    pub pending_files: Vec<PathBuf>,
    /// Project-relative source paths mapped to stable SHA-256 hex digests.
    pub source_hashes: BTreeMap<PathBuf, String>,
    /// True when the source snapshot could not be collected completely.
    pub scan_incomplete: bool,
    /// V2 operation marker, published durably before any mutating tool runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<VerificationCheckpoint>,
    /// A project rescan cannot establish coverage of changes outside its scope.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub untracked_changes: bool,
}

/// Status of a single item in a persisted plan checklist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanItemStatus {
    Pending,
    InProgress,
    Done,
}

/// One actionable step in a persisted [`PlanChecklist`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanItem {
    pub task: String,
    pub status: PlanItemStatus,
}

/// Structured multi-step plan checklist persisted across Stage 2 compaction
/// and `--resume`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanChecklist {
    #[serde(default)]
    pub items: Vec<PlanItem>,
}

impl PlanChecklist {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn has_unfinished(&self) -> bool {
        self.items
            .iter()
            .any(|item| item.status != PlanItemStatus::Done)
    }

    pub fn done_count(&self) -> usize {
        self.items
            .iter()
            .filter(|item| item.status == PlanItemStatus::Done)
            .count()
    }

    /// Render a compact markdown checklist suitable for pinning across compaction.
    pub fn render(&self) -> String {
        let mut out = format!(
            "[Active plan checklist ({}/{} done)]",
            self.done_count(),
            self.items.len()
        );
        for item in &self.items {
            let mark = match item.status {
                PlanItemStatus::Done => "x",
                PlanItemStatus::InProgress => "~",
                PlanItemStatus::Pending => " ",
            };
            out.push_str(&format!("\n- [{}] {}", mark, item.task));
        }
        out
    }
}

/// Off-index git tree snapshot captured before and after a mutating turn so
/// `/undo` can revert shell/codegen changes cleanly and survive `--resume`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitUndoEntry {
    pub before_tree: String,
    pub after_tree: String,
}

/// Validate a git object SHA (40 hex chars for SHA-1 or 64 hex chars for SHA-256).
pub fn is_valid_git_sha(sha: &str) -> bool {
    matches!(sha.len(), 40 | 64)
        && sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A saved conversation that can be resumed later. The base system prompt is
/// not stored (it is rebuilt per request), only the actual exchange.
#[derive(Debug, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    /// Optional user-assigned session title (`/sessions rename`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub model: String,
    pub messages: Vec<Message>,
    /// None means unknown/unrecorded verification, never a verified workspace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<VerificationState>,
    /// Active structured plan checklist persisted across compaction and resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanChecklist>,
    /// Persisted off-index git tree undo entries (most recent last).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub git_undo_stack: Vec<GitUndoEntry>,
    #[serde(skip)]
    storage: Option<SessionStorage>,
}

/// The lock uses a separate, stable inode: replacing the JSON must not
/// release ownership. Keep the lock file on disk after closing it.
#[derive(Debug)]
struct SessionStorage {
    id: String,
    dir: PathBuf,
    _lock: File,
}

impl Drop for SessionStorage {
    fn drop(&mut self) {
        // Release ownership explicitly. A concurrently spawning child can
        // briefly inherit the descriptor until exec closes it; waiting for the
        // last descriptor to close would leave a spurious lock after drop.
        let _ = self._lock.unlock();
    }
}

fn validate_id(id: &str) -> Result<()> {
    anyhow::ensure!(
        !id.is_empty()
            && id.len() <= 128
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "Invalid session ID"
    );
    Ok(())
}

impl SessionStorage {
    fn acquire(dir: &Path, id: &str) -> Result<Self> {
        validate_id(id)?;
        fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create sessions directory: {}", dir.display()))?;
        let lock_path = dir.join(format!("{}.lock", id));
        anyhow::ensure!(
            !lock_path.is_symlink(),
            "Session lock must not be a symlink"
        );
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let lock = options
            .open(&lock_path)
            .context("Failed to open session lock")?;
        lock.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => {
                anyhow::anyhow!("Session '{}' is already in use by another writer", id)
            }
            std::fs::TryLockError::Error(e) => anyhow::anyhow!(e).context("Failed to lock session"),
        })?;
        Ok(Self {
            id: id.to_owned(),
            dir: dir.to_path_buf(),
            _lock: lock,
        })
    }
}

/// Write a complete replacement beside the destination, then publish it in one
/// rename. Failed serialization/writes leave the previous JSON untouched.
fn atomic_write(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let dir = path.parent().context("Session path has no parent")?;
    let mut temp = tempfile::Builder::new()
        .prefix(".session-")
        .suffix(".tmp")
        .tempfile_in(dir)?;
    write(temp.as_file_mut())?;
    temp.as_file()
        .sync_all()
        .context("Failed to sync session contents")?;
    temp.persist(path)
        .map_err(|e| e.error)
        .context("Failed to replace session file")?;
    // Persisting a file does not itself synchronize the directory entry.
    #[cfg(unix)]
    File::open(dir)?
        .sync_all()
        .context("Failed to sync sessions directory")?;
    Ok(())
}

impl Session {
    /// Random 128-bit IDs do not depend on clock resolution or process IDs.
    pub fn new(model: &str) -> Result<Self> {
        let mut random = [0u8; 16];
        getrandom::getrandom(&mut random)
            .map_err(|e| anyhow::anyhow!("Failed to generate session ID: {}", e))?;
        let now = now_secs();
        Ok(Session {
            id: random.iter().map(|byte| format!("{:02x}", byte)).collect(),
            title: None,
            created_at: now,
            updated_at: now,
            model: model.to_string(),
            messages: Vec::new(),
            verification: None,
            plan: None,
            git_undo_stack: Vec::new(),
            storage: None,
        })
    }

    pub fn path(&self) -> PathBuf {
        let dir = self
            .storage
            .as_ref()
            .map(|s| s.dir.clone())
            .unwrap_or_else(sessions_dir);
        dir.join(format!("{}.json", self.id))
    }

    pub fn save(&mut self) -> Result<PathBuf> {
        let dir = self
            .storage
            .as_ref()
            .map(|s| s.dir.clone())
            .unwrap_or_else(sessions_dir);
        self.save_in(&dir)
    }

    fn save_in(&mut self, dir: &Path) -> Result<PathBuf> {
        validate_id(&self.id)?;
        if self.storage.is_none() {
            let storage = SessionStorage::acquire(dir, &self.id)?;
            anyhow::ensure!(
                !dir.join(format!("{}.json", self.id)).try_exists()?,
                "Session already exists; load it before updating it"
            );
            self.storage = Some(storage);
        }
        let storage = self.storage.as_ref().unwrap();
        anyhow::ensure!(
            storage.id == self.id && storage.dir == dir,
            "Session identity or storage directory changed"
        );
        let path = self.path();
        anyhow::ensure!(!path.is_symlink(), "Session file must not be a symlink");
        atomic_write(&path, |file| {
            serde_json::to_writer_pretty(&mut *file, &self)
                .context("Failed to serialize session")?;
            file.write_all(b"\n")?;
            Ok(())
        })
        .with_context(|| format!("Failed to save session: {}", path.display()))?;
        Ok(path)
    }

    pub fn load(id: &str) -> Result<Session> {
        Self::load_in(&sessions_dir(), id)
    }

    fn load_in(dir: &Path, id: &str) -> Result<Session> {
        validate_id(id)?;
        let path = dir.join(format!("{}.json", id));
        anyhow::ensure!(!path.is_symlink(), "Session file must not be a symlink");
        anyhow::ensure!(path.try_exists()?, "Session '{}' not found", id);
        let storage = SessionStorage::acquire(dir, id)?;
        anyhow::ensure!(!path.is_symlink(), "Session file must not be a symlink");
        let data = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read session: {}", path.display()))?;
        let mut session: Session = serde_json::from_str(&data)
            .with_context(|| format!("Failed to parse session: {}", path.display()))?;
        anyhow::ensure!(session.id == id, "Session ID does not match its filename");
        session.storage = Some(storage);
        Ok(session)
    }
}

/// Normalize an optional user-provided session title (trim whitespace, collapse
/// newlines, cap length, treat empty as `None`).
pub fn normalize_title(raw: Option<&str>) -> Option<String> {
    let cleaned: String = raw?
        .replace(['\r', '\n'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.chars().take(80).collect())
    }
}

/// Rename a saved session atomically while holding its exclusive lock.
pub fn rename_session(id: &str, title: Option<&str>) -> Result<Option<String>> {
    rename_session_in(&sessions_dir(), id, title)
}

pub(crate) fn rename_session_in(
    dir: &Path,
    id: &str,
    title: Option<&str>,
) -> Result<Option<String>> {
    let mut session = Session::load_in(dir, id)?;
    let normalized = normalize_title(title);
    session.title = normalized.clone();
    session.updated_at = now_secs();
    session.save_in(dir)?;
    Ok(normalized)
}

/// Delete a saved session while holding its exclusive lock (refuses symlinks
/// and active sessions locked by another writer).
pub fn delete_session(id: &str) -> Result<()> {
    delete_session_in(&sessions_dir(), id)
}

pub(crate) fn delete_session_in(dir: &Path, id: &str) -> Result<()> {
    validate_id(id)?;
    let path = dir.join(format!("{}.json", id));
    anyhow::ensure!(!path.is_symlink(), "Session file must not be a symlink");
    anyhow::ensure!(path.try_exists()?, "Session '{}' not found", id);
    let storage = SessionStorage::acquire(dir, id)?;
    anyhow::ensure!(!path.is_symlink(), "Session file must not be a symlink");
    fs::remove_file(&path)
        .with_context(|| format!("Failed to delete session: {}", path.display()))?;
    let lock_path = dir.join(format!("{}.lock", id));
    #[cfg(unix)]
    {
        // Unlink the lock file while still holding the exclusive lock so no
        // concurrent writer can acquire the lock between unlock and unlink.
        if !lock_path.is_symlink() {
            let _ = fs::remove_file(&lock_path);
        }
        drop(storage);
    }
    #[cfg(not(unix))]
    {
        drop(storage);
        if !lock_path.is_symlink() {
            let _ = fs::remove_file(&lock_path);
        }
    }
    Ok(())
}

/// Summary metadata for listing sessions without loading everything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionMeta {
    pub id: String,
    pub title: Option<String>,
    pub model: String,
    pub updated_at: u64,
    pub message_count: usize,
    pub preview: String,
}

impl SessionMeta {
    /// Display title if set, otherwise the session ID.
    pub fn display_label(&self) -> String {
        match self.title.as_deref().filter(|t| !t.trim().is_empty()) {
            Some(t) => format!("{t} ({})", &self.id[..self.id.len().min(8)]),
            None => self.id.clone(),
        }
    }

    /// Case-insensitive substring match across title, id, model, and preview.
    pub fn matches_query(&self, query: &str) -> bool {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return true;
        }
        self.id.to_ascii_lowercase().contains(&q)
            || self
                .title
                .as_deref()
                .is_some_and(|t| t.to_ascii_lowercase().contains(&q))
            || self.model.to_ascii_lowercase().contains(&q)
            || self.preview.to_ascii_lowercase().contains(&q)
    }
}

/// List saved sessions, most recently updated first.
pub fn list_sessions() -> Result<Vec<SessionMeta>> {
    list_sessions_in(&sessions_dir())
}

fn list_sessions_in(dir: &Path) -> Result<Vec<SessionMeta>> {
    let mut out = Vec::new();
    if !dir.exists() {
        return Ok(Vec::new());
    }

    for entry in fs::read_dir(&dir)? {
        let path = entry?.path();
        if path.is_symlink() || path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(data) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(session) = serde_json::from_str::<Session>(&data) else {
            continue;
        };
        if validate_id(&session.id).is_err()
            || path.file_stem().and_then(|s| s.to_str()) != Some(&session.id)
        {
            continue;
        }
        let preview = session
            .messages
            .iter()
            .find(|m| m.role == "user")
            .map(|m| {
                m.content
                    .chars()
                    .take(60)
                    .collect::<String>()
                    .replace('\n', " ")
            })
            .unwrap_or_default();
        let modified = fs::metadata(&path).and_then(|m| m.modified()).ok();
        out.push((
            modified,
            SessionMeta {
                id: session.id,
                title: session.title,
                model: session.model,
                updated_at: session.updated_at,
                message_count: session.messages.len(),
                preview,
            },
        ));
    }

    // Legacy timestamps have second resolution. Use file modification time to
    // distinguish saves within that second, then ID for a deterministic tie.
    out.sort_by(|(am, a), (bm, b)| {
        b.updated_at
            .cmp(&a.updated_at)
            .then_with(|| bm.cmp(am))
            .then_with(|| b.id.cmp(&a.id))
    });
    Ok(out.into_iter().map(|(_, session)| session).collect())
}

/// Id of the most recently updated session, if any.
pub fn latest_session_id() -> Option<String> {
    list_sessions()
        .ok()
        .and_then(|mut v| v.drain(..).next())
        .map(|m| m.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{Message, ToolCall};
    use serde_json::json;

    fn verification_fixture(project_root: &Path) -> VerificationState {
        VerificationState {
            version: VerificationVersion::V1,
            project_root: project_root.to_path_buf(),
            pending_files: vec![PathBuf::from("src/main.rs"), PathBuf::from("run.sh")],
            source_hashes: BTreeMap::from([
                (PathBuf::from("src/main.rs"), "a".repeat(64)),
                (PathBuf::from("run.sh"), "b".repeat(64)),
                (PathBuf::from("src/config.rs"), "c".repeat(64)),
            ]),
            scan_incomplete: true,
            checkpoint: None,
            untracked_changes: false,
        }
    }

    #[test]
    fn verification_state_round_trips_with_session_messages() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        session
            .messages
            .push(Message::new("user", "fix the script"));
        session.verification = Some(verification_fixture(dir.path()));
        let value = serde_json::to_value(&session).unwrap();
        assert_eq!(value["verification"]["version"], 1);
        assert_eq!(
            value["verification"]["pending_files"],
            json!(["src/main.rs", "run.sh"])
        );
        assert!(!value.as_object().unwrap().contains_key("storage"));
        let restored: Session = serde_json::from_value(value).unwrap();
        assert_eq!(restored.verification, session.verification);
        assert_eq!(restored.messages[0].content, "fix the script");
    }

    #[test]
    fn version_two_checkpoint_round_trips_and_version_one_defaults_are_safe() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = verification_fixture(dir.path());
        state.version = VerificationVersion::V2;
        state.checkpoint = Some(VerificationCheckpoint {
            tool: "bash".into(),
        });
        state.untracked_changes = true;
        let value = serde_json::to_value(&state).unwrap();
        assert_eq!(value["version"], 2);
        assert_eq!(
            serde_json::from_value::<VerificationState>(value).unwrap(),
            state
        );
        let mut legacy = serde_json::to_value(verification_fixture(dir.path())).unwrap();
        legacy.as_object_mut().unwrap().remove("checkpoint");
        legacy.as_object_mut().unwrap().remove("untracked_changes");
        let restored: VerificationState = serde_json::from_value(legacy).unwrap();
        assert_eq!(restored.version, VerificationVersion::V1);
        assert!(restored.checkpoint.is_none());
        assert!(!restored.untracked_changes);
        assert!(restored.scan_incomplete);
    }

    #[test]
    fn verification_metadata_survives_atomic_save_load_and_update() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        let id = session.id.clone();
        let expected = verification_fixture(dir.path());
        session.verification = Some(expected.clone());
        session.save_in(dir.path()).unwrap();
        drop(session);
        let mut restored = Session::load_in(dir.path(), &id).unwrap();
        assert_eq!(restored.verification, Some(expected));
        restored
            .messages
            .push(Message::new("assistant", "still pending"));
        restored.save_in(dir.path()).unwrap();
        drop(restored);
        let restored = Session::load_in(dir.path(), &id).unwrap();
        assert_eq!(
            restored.verification,
            Some(verification_fixture(dir.path()))
        );
        assert_eq!(list_sessions_in(dir.path()).unwrap()[0].id, id);
    }

    #[test]
    fn absent_or_null_verification_is_unknown_and_not_serialized_as_clean() {
        let session = Session::new("test").unwrap();
        assert!(session.verification.is_none());
        let mut value = serde_json::to_value(&session).unwrap();
        assert!(!value.as_object().unwrap().contains_key("verification"));
        value["verification"] = serde_json::Value::Null;
        let restored: Session = serde_json::from_value(value).unwrap();
        assert!(restored.verification.is_none());
        assert!(!serde_json::to_value(restored)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("verification"));
    }

    #[test]
    fn unsupported_or_incomplete_verification_record_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        session.verification = Some(verification_fixture(dir.path()));
        let value = serde_json::to_value(&session).unwrap();
        for version in [0, 3] {
            let mut invalid = value.clone();
            invalid["verification"]["version"] = json!(version);
            let error = serde_json::from_value::<Session>(invalid).unwrap_err();
            assert!(error
                .to_string()
                .contains("Unsupported verification version"));
        }
        for field in [
            "version",
            "project_root",
            "pending_files",
            "source_hashes",
            "scan_incomplete",
        ] {
            let mut invalid = value.clone();
            invalid["verification"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert!(
                serde_json::from_value::<Session>(invalid).is_err(),
                "missing {field}"
            );
        }
    }

    #[test]
    fn session_round_trips_through_json() {
        let mut session = Session::new("mistral-small-latest").unwrap();
        session
            .messages
            .push(Message::new("user", "read Cargo.toml"));
        session.messages.push(
            Message::assistant_tool_calls(
                "",
                vec![ToolCall {
                    id: "call00001".to_string(),
                    name: "read_file".to_string(),
                    arguments: json!({ "path": "Cargo.toml" }),
                    parse_error: None,
                }],
            )
            .with_reasoning(Some("Check manifest first.".to_string())),
        );
        session.messages.push(Message::tool_result(
            "call00001",
            "read_file",
            "[package]...",
        ));
        session.plan = Some(PlanChecklist {
            items: vec![
                PlanItem {
                    task: "Inspect Cargo.toml".to_string(),
                    status: PlanItemStatus::Done,
                },
                PlanItem {
                    task: "Run tests".to_string(),
                    status: PlanItemStatus::InProgress,
                },
            ],
        });
        session.git_undo_stack.push(GitUndoEntry {
            before_tree: "a".repeat(40),
            after_tree: "b".repeat(40),
        });

        let serialized = serde_json::to_string_pretty(&session).unwrap();
        let restored: Session = serde_json::from_str(&serialized).unwrap();

        assert_eq!(restored.id, session.id);
        assert_eq!(restored.model, "mistral-small-latest");
        assert_eq!(restored.messages.len(), 3);
        assert_eq!(restored.messages[1].tool_calls[0].name, "read_file");
        assert_eq!(
            restored.messages[1].reasoning.as_deref(),
            Some("Check manifest first.")
        );
        assert_eq!(
            restored.messages[2].tool_call_id.as_deref(),
            Some("call00001")
        );
        assert_eq!(restored.plan, session.plan);
        assert_eq!(restored.git_undo_stack, session.git_undo_stack);
    }

    #[test]
    fn save_load_and_list_without_global_environment_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let mut session = Session::new("test-model").unwrap();
        session.messages.push(Message::new("user", "hello"));
        let id = session.id.clone();
        let path = session.save_in(tmp.path()).unwrap();
        assert!(path.exists());
        assert!(list_sessions_in(tmp.path())
            .unwrap()
            .iter()
            .any(|m| m.id == id));
        drop(session);
        let mut loaded = Session::load_in(tmp.path(), &id).unwrap();
        assert_eq!(loaded.messages[0].content, "hello");
        loaded.messages.push(Message::new("assistant", "world"));
        loaded.save_in(tmp.path()).unwrap();
        assert_eq!(
            serde_json::from_slice::<Session>(&fs::read(path).unwrap())
                .unwrap()
                .messages
                .len(),
            2
        );
    }

    #[test]
    fn rapid_concurrent_creation_uses_unique_ids() {
        let workers: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..256)
                        .map(|_| Session::new("test").unwrap().id)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let ids: Vec<_> = workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect();
        assert!(ids
            .iter()
            .all(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())));
        assert_eq!(
            ids.iter().collect::<std::collections::HashSet<_>>().len(),
            ids.len()
        );
    }

    #[test]
    fn legacy_sessions_load_and_update_without_migration() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1718531200.json");
        fs::write(&path, r#"{"id":"1718531200","created_at":1718531200,"updated_at":1718531200,"messages":[{"role":"user","content":"legacy task"}]}"#).unwrap();
        let mut session = Session::load_in(dir.path(), "1718531200").unwrap();
        assert_eq!(session.model, "");
        assert!(session.verification.is_none());
        assert_eq!(session.messages[0].content, "legacy task");
        session
            .messages
            .push(Message::new("assistant", "continued"));
        session.save_in(dir.path()).unwrap();
        drop(session);
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(!saved.as_object().unwrap().contains_key("verification"));
        let restored = Session::load_in(dir.path(), "1718531200").unwrap();
        assert!(restored.verification.is_none());
        drop(restored);
        assert_eq!(
            Session::load_in(dir.path(), "1718531200")
                .unwrap()
                .messages
                .len(),
            2
        );
    }

    #[test]
    fn failed_partial_write_preserves_previous_file_and_cleans_temp() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        let path = session.save_in(dir.path()).unwrap();
        let before = fs::read(&path).unwrap();
        let error = atomic_write(&path, |file| {
            file.write_all(b"{partial")?;
            anyhow::bail!("injected write failure")
        })
        .unwrap_err();
        assert!(error.to_string().contains("injected"));
        assert_eq!(fs::read(path).unwrap(), before);
        assert!(!fs::read_dir(dir.path()).unwrap().any(|e| e
            .unwrap()
            .path()
            .extension()
            .is_some_and(|ext| ext == "tmp")));
    }

    #[test]
    fn replacement_failure_does_not_remove_existing_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("occupied.json");
        fs::create_dir(&target).unwrap();
        fs::write(target.join("marker"), "intact").unwrap();
        assert!(atomic_write(&target, |file| {
            file.write_all(b"{}").map_err(Into::into)
        })
        .is_err());
        assert_eq!(fs::read_to_string(target.join("marker")).unwrap(), "intact");
    }

    #[test]
    fn readers_see_only_complete_sessions_during_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        session.messages.push(Message::new("user", "initial"));
        let path = session.save_in(dir.path()).unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let ready = barrier.clone();
        let reader = std::thread::spawn(move || {
            ready.wait();
            for _ in 0..200 {
                let bytes = fs::read(&path).unwrap();
                let read: Session = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(read.messages.len(), 1);
            }
        });
        barrier.wait();
        for n in 0..30 {
            session.messages[0].content = format!("{}:{}", n, "x".repeat(32_768));
            session.save_in(dir.path()).unwrap();
        }
        reader.join().unwrap();
    }

    #[test]
    fn invalid_or_mismatched_ids_and_corrupt_files_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        for id in ["", "../escape", "/tmp/escape", "a/b", "a\\b", ".", ".."] {
            assert!(Session::load_in(dir.path(), id).is_err());
        }
        let mut session = Session::new("test").unwrap();
        session.id = "../escape".into();
        assert!(session.save_in(dir.path()).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        fs::write(dir.path().join("bad.json"), "{partial").unwrap();
        assert!(Session::load_in(dir.path(), "bad").is_err());
        session.id = "different".into();
        fs::write(
            dir.path().join("mismatch.json"),
            serde_json::to_vec(&session).unwrap(),
        )
        .unwrap();
        assert!(Session::load_in(dir.path(), "mismatch").is_err());
        assert!(list_sessions_in(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn new_session_cannot_overwrite_an_existing_id() {
        let dir = tempfile::tempdir().unwrap();
        let mut original = Session::new("original").unwrap();
        let path = original.save_in(dir.path()).unwrap();
        let mut collision = Session::new("collision").unwrap();
        collision.id = original.id.clone();
        drop(original);
        assert!(collision.save_in(dir.path()).is_err());
        assert_eq!(
            Session::load_in(dir.path(), &collision.id).unwrap().model,
            "original"
        );
        assert!(path.exists());
    }

    #[test]
    fn session_lock_probe_subprocess() {
        let Some(dir) = std::env::var_os("CRICKET_SESSION_PROBE_DIR") else {
            return;
        };
        let id = std::env::var("CRICKET_SESSION_PROBE_ID").unwrap();
        let result = Session::load_in(Path::new(&dir), &id);
        if std::env::var("CRICKET_SESSION_PROBE_BLOCKED").unwrap() == "yes" {
            assert!(result.unwrap_err().to_string().contains("already in use"));
        } else {
            let session = result.unwrap();
            assert_eq!(session.id, id);
            if std::env::var("CRICKET_SESSION_PROBE_HOLD").as_deref() == Ok("yes") {
                fs::write(Path::new(&dir).join("ready"), "ready").unwrap();
                std::thread::sleep(std::time::Duration::from_secs(30));
            }
        }
    }

    #[test]
    fn session_lock_excludes_other_processes_and_releases_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        session.save_in(dir.path()).unwrap();
        let id = session.id.clone();
        let probe = |blocked: &str| {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "session::tests::session_lock_probe_subprocess",
                    "--nocapture",
                ])
                .env("CRICKET_SESSION_PROBE_DIR", dir.path())
                .env("CRICKET_SESSION_PROBE_ID", &id)
                .env("CRICKET_SESSION_PROBE_BLOCKED", blocked)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        };
        probe("yes");
        // Replacing JSON must not release the stable lock.
        session.save_in(dir.path()).unwrap();
        probe("yes");
        drop(session);
        probe("no");
    }

    #[cfg(unix)]
    #[test]
    fn saved_sessions_and_locks_have_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        let path = session.save_in(dir.path()).unwrap();
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(dir.path().join(format!("{}.lock", session.id)))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    #[test]
    fn process_termination_releases_session_lock() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = Session::new("test").unwrap();
        session.save_in(dir.path()).unwrap();
        let id = session.id.clone();
        drop(session);
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "session::tests::session_lock_probe_subprocess"])
            .env("CRICKET_SESSION_PROBE_DIR", dir.path())
            .env("CRICKET_SESSION_PROBE_ID", &id)
            .env("CRICKET_SESSION_PROBE_BLOCKED", "no")
            .env("CRICKET_SESSION_PROBE_HOLD", "yes")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !dir.path().join("ready").exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let ready = dir.path().join("ready").exists();
        let blocked = Session::load_in(dir.path(), &id).is_err();
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(ready, "child did not acquire session lock");
        assert!(blocked);
        assert!(Session::load_in(dir.path(), &id).is_ok());
    }

    #[test]
    fn listing_orders_same_second_saves_by_modification_time() {
        let dir = tempfile::tempdir().unwrap();
        let mut first = Session::new("first").unwrap();
        let mut second = Session::new("second").unwrap();
        first.updated_at = 1;
        second.updated_at = 1;
        for (session, seconds) in [(&mut first, 1), (&mut second, 2)] {
            let path = session.save_in(dir.path()).unwrap();
            File::options()
                .write(true)
                .open(path)
                .unwrap()
                .set_times(
                    fs::FileTimes::new()
                        .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(seconds)),
                )
                .unwrap();
        }
        assert_eq!(list_sessions_in(dir.path()).unwrap()[0].id, second.id);
    }

    #[test]
    fn rename_search_and_delete_sessions_work_and_respect_locks() {
        let dir = tempfile::tempdir().unwrap();
        let mut s1 = Session::new("mistral-small-latest").unwrap();
        s1.messages.push(Message::new("user", "Fix parser bug"));
        s1.save_in(dir.path()).unwrap();
        let id1 = s1.id.clone();

        let mut s2 = Session::new("devstral-small-latest").unwrap();
        s2.messages.push(Message::new("user", "Add TUI diff modal"));
        s2.save_in(dir.path()).unwrap();
        let id2 = s2.id.clone();
        drop(s2);

        // Locked session s1 cannot be deleted externally while held open.
        assert!(delete_session_in(dir.path(), &id1).is_err());

        // Rename unlocked session s2 and verify title persists and is searchable.
        let saved_title = rename_session_in(dir.path(), &id2, Some("  TUI   Polish \n")).unwrap();
        assert_eq!(saved_title.as_deref(), Some("TUI Polish"));
        let listed = list_sessions_in(dir.path()).unwrap();
        let meta2 = listed.iter().find(|m| m.id == id2).unwrap();
        assert_eq!(meta2.title.as_deref(), Some("TUI Polish"));
        assert!(meta2.display_label().starts_with("TUI Polish ("));
        assert!(meta2.matches_query("polish"));
        assert!(meta2.matches_query("devstral"));
        assert!(!meta2.matches_query("unrelated-xyz"));

        // Clearing title via None removes the custom title.
        assert_eq!(rename_session_in(dir.path(), &id2, None).unwrap(), None);
        let listed = list_sessions_in(dir.path()).unwrap();
        let meta2 = listed.iter().find(|m| m.id == id2).unwrap();
        assert!(meta2.title.is_none());

        // Delete unlocked session s2 removes its JSON and lock file.
        delete_session_in(dir.path(), &id2).unwrap();
        assert!(!dir.path().join(format!("{id2}.json")).exists());
        assert!(!dir.path().join(format!("{id2}.lock")).exists());
        assert_eq!(list_sessions_in(dir.path()).unwrap().len(), 1);
        drop(s1);
    }

    #[test]
    fn load_nonexistent_session_does_not_create_orphan_lock_or_dir() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("missing_sessions_dir");
        assert!(Session::load_in(&nested, "does-not-exist").is_err());
        assert!(!nested.exists(), "loading missing session must not create sessions dir");

        fs::create_dir(&nested).unwrap();
        assert!(Session::load_in(&nested, "does-not-exist").is_err());
        assert!(
            !nested.join("does-not-exist.lock").exists(),
            "loading missing session must not leave an orphan .lock file"
        );
    }
}
