use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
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

/// A saved conversation that can be resumed later. The base system prompt is
/// not stored (it is rebuilt per request), only the actual exchange.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub model: String,
    pub messages: Vec<Message>,
}

impl Session {
    /// Create a fresh, empty session with a timestamp-based id.
    pub fn new(model: &str) -> Self {
        let now = now_secs();
        Session {
            id: now.to_string(),
            created_at: now,
            updated_at: now,
            model: model.to_string(),
            messages: Vec::new(),
        }
    }

    pub fn path(&self) -> PathBuf {
        sessions_dir().join(format!("{}.json", self.id))
    }

    /// Persist the session to disk, creating the sessions directory if needed.
    pub fn save(&self) -> Result<PathBuf> {
        let dir = sessions_dir();
        fs::create_dir_all(&dir)
            .with_context(|| format!("Failed to create sessions directory: {}", dir.display()))?;
        let path = self.path();
        let json = serde_json::to_string_pretty(self).context("Failed to serialize session")?;
        fs::write(&path, json)
            .with_context(|| format!("Failed to write session: {}", path.display()))?;
        Ok(path)
    }

    /// Load a session by id.
    pub fn load(id: &str) -> Result<Session> {
        let path = sessions_dir().join(format!("{}.json", id));
        let data = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read session: {}", path.display()))?;
        serde_json::from_str(&data)
            .with_context(|| format!("Failed to parse session: {}", path.display()))
    }
}

/// Summary metadata for listing sessions without loading everything.
pub struct SessionMeta {
    pub id: String,
    pub updated_at: u64,
    pub message_count: usize,
    pub preview: String,
}

/// List saved sessions, most recently updated first.
pub fn list_sessions() -> Result<Vec<SessionMeta>> {
    let dir = sessions_dir();
    let mut out = Vec::new();
    if !dir.exists() {
        return Ok(out);
    }

    for entry in fs::read_dir(&dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(data) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(session) = serde_json::from_str::<Session>(&data) else {
            continue;
        };
        let preview = session
            .messages
            .iter()
            .find(|m| m.role == "user")
            .map(|m| m.content.chars().take(60).collect::<String>().replace('\n', " "))
            .unwrap_or_default();
        out.push(SessionMeta {
            id: session.id,
            updated_at: session.updated_at,
            message_count: session.messages.len(),
            preview,
        });
    }

    out.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    Ok(out)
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

    #[test]
    fn session_round_trips_through_json() {
        let mut session = Session::new("mistral-small-latest");
        session.messages.push(Message::new("user", "read Cargo.toml"));
        session.messages.push(Message::assistant_tool_calls(
            "",
            vec![ToolCall {
                id: "call00001".to_string(),
                name: "read_file".to_string(),
                arguments: json!({ "path": "Cargo.toml" }),
            }],
        ));
        session
            .messages
            .push(Message::tool_result("call00001", "read_file", "[package]..."));

        let serialized = serde_json::to_string_pretty(&session).unwrap();
        let restored: Session = serde_json::from_str(&serialized).unwrap();

        assert_eq!(restored.id, session.id);
        assert_eq!(restored.model, "mistral-small-latest");
        assert_eq!(restored.messages.len(), 3);
        assert_eq!(restored.messages[1].tool_calls[0].name, "read_file");
        assert_eq!(restored.messages[2].tool_call_id.as_deref(), Some("call00001"));
    }

    #[test]
    fn save_and_load_via_cricket_home() {
        let tmp = std::env::temp_dir().join(format!("cricket-test-{}", now_secs()));
        std::env::set_var("CRICKET_HOME", &tmp);

        let mut session = Session::new("test-model");
        session.messages.push(Message::new("user", "hello"));
        let path = session.save().unwrap();
        assert!(path.exists());

        let loaded = Session::load(&session.id).unwrap();
        assert_eq!(loaded.messages.len(), 1);
        assert_eq!(loaded.messages[0].content, "hello");

        let listed = list_sessions().unwrap();
        assert!(listed.iter().any(|m| m.id == session.id));

        std::env::remove_var("CRICKET_HOME");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
