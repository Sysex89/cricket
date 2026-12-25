//! Explicit KV-cache prefix stability auditing.
//!
//! Tracks SHA-256 fingerprints of `(system_prompt, tools)` across LLM requests
//! alongside harness-triggered history rewrites (observation masking,
//! compaction, session reset) so cache busts and hit rates are observable.

use serde_json::json;
use sha2::{Digest, Sha256};

use crate::llm::ToolSpec;
use crate::obs;

const MAX_RECORDED_BUSTS: usize = 32;

/// Outcome of inspecting one outgoing request's cacheable prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCheck {
    pub system_hash: String,
    pub tools_hash: String,
    pub bust_reasons: Vec<String>,
}

#[cfg(test)]
impl PrefixCheck {
    pub fn is_stable(&self) -> bool {
        self.bust_reasons.is_empty()
    }
}

/// Session-scoped auditor for prompt/KV-cache prefix stability.
#[derive(Debug, Default)]
pub struct PrefixAuditor {
    prev_system_hash: Option<String>,
    prev_tools_hash: Option<String>,
    prev_tool_names: Vec<String>,
    pending_mutation: Option<&'static str>,
    requests: usize,
    total_prompt_tokens: usize,
    total_cached_tokens: usize,
    session_busts: Vec<String>,
    turn_busts: Vec<String>,
}

impl PrefixAuditor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a history-rewriting event (`observations_masked`,
    /// `history_compacted`, `manual_compact`, `new_session`, `resume`).
    pub fn record_mutation(&mut self, reason: &'static str) {
        self.pending_mutation = Some(reason);
    }

    /// Inspect the outgoing `(system_prompt, tools)` prefix and emit an
    /// observability event when `CRICKET_OBS` is enabled.
    pub fn check_request(&mut self, system_prompt: &str, tools: &[ToolSpec]) -> PrefixCheck {
        let system_hash = short_sha256(system_prompt.as_bytes());
        let tools_json = serde_json::to_string(tools).unwrap_or_default();
        let tools_hash = short_sha256(tools_json.as_bytes());
        let tool_names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();

        let mut bust_reasons = Vec::new();
        let is_first = self.prev_system_hash.is_none();

        if let Some(reason) = self.pending_mutation.take() {
            if !is_first {
                bust_reasons.push(reason.to_string());
            }
        }
        if let Some(prev) = &self.prev_system_hash {
            if prev != &system_hash {
                bust_reasons.push("system_prompt_changed".to_string());
            }
        }
        if let Some(prev) = &self.prev_tools_hash {
            if prev != &tools_hash {
                let added: Vec<&str> = tool_names
                    .iter()
                    .filter(|n| !self.prev_tool_names.contains(n))
                    .map(String::as_str)
                    .collect();
                let removed: Vec<&str> = self
                    .prev_tool_names
                    .iter()
                    .filter(|n| !tool_names.contains(n))
                    .map(String::as_str)
                    .collect();
                let mut detail = String::from("tools_changed");
                if !added.is_empty() || !removed.is_empty() {
                    let mut parts = Vec::new();
                    if !added.is_empty() {
                        parts.push(format!("+{}", added.join(",")));
                    }
                    if !removed.is_empty() {
                        parts.push(format!("-{}", removed.join(",")));
                    }
                    detail.push_str(&format!(" ({})", parts.join(" ")));
                }
                bust_reasons.push(detail);
            }
        }

        self.prev_system_hash = Some(system_hash.clone());
        self.prev_tools_hash = Some(tools_hash.clone());
        self.prev_tool_names = tool_names;
        self.requests += 1;

        if !bust_reasons.is_empty() {
            for r in &bust_reasons {
                if self.session_busts.len() < MAX_RECORDED_BUSTS {
                    self.session_busts.push(r.clone());
                }
                if self.turn_busts.len() < MAX_RECORDED_BUSTS {
                    self.turn_busts.push(r.clone());
                }
            }
            log::debug!("KV-cache prefix bust: {}", bust_reasons.join(", "));
        }

        if obs::enabled() {
            obs::log_cache_check(
                bust_reasons.is_empty(),
                json!({
                    "system_hash": system_hash,
                    "tools_hash": tools_hash,
                    "bust_reasons": bust_reasons,
                }),
            );
        }

        PrefixCheck {
            system_hash,
            tools_hash,
            bust_reasons,
        }
    }

    /// Accumulate provider-reported prompt and cached token counts.
    pub fn record_usage(&mut self, prompt_tokens: usize, cached_tokens: usize) {
        self.total_prompt_tokens += prompt_tokens;
        self.total_cached_tokens += cached_tokens;
    }

    /// Fraction of prompt tokens served from cache (`0.0..=1.0`), if known.
    pub fn hit_rate(&self) -> Option<f64> {
        if self.total_prompt_tokens == 0 {
            None
        } else {
            Some((self.total_cached_tokens as f64 / self.total_prompt_tokens as f64).min(1.0))
        }
    }

    /// Clear per-turn bust tracking at the start of a new turn.
    pub fn reset_turn(&mut self) {
        self.turn_busts.clear();
    }

    /// Drain bust reasons accumulated during the current turn.
    pub fn take_turn_busts(&mut self) -> Vec<String> {
        std::mem::take(&mut self.turn_busts)
    }

    /// Clear session counters (while keeping `pending_mutation` if set).
    pub fn reset_session(&mut self) {
        self.prev_system_hash = None;
        self.prev_tools_hash = None;
        self.prev_tool_names.clear();
        self.pending_mutation = None;
        self.requests = 0;
        self.total_prompt_tokens = 0;
        self.total_cached_tokens = 0;
        self.session_busts.clear();
        self.turn_busts.clear();
    }

    /// Human-readable report for the REPL `/cache` command.
    pub fn format_report(&self) -> String {
        let mut lines = Vec::new();
        let hit = match self.hit_rate() {
            Some(rate) => format!("{:.1}% ({}/{})", rate * 100.0, self.total_cached_tokens, self.total_prompt_tokens),
            None => "n/a (no usage reported yet)".to_string(),
        };
        lines.push(format!("KV-cache audit: {} request(s), hit rate: {}", self.requests, hit));
        if let (Some(sh), Some(th)) = (&self.prev_system_hash, &self.prev_tools_hash) {
            lines.push(format!("  prefix hashes: system={} tools={}", sh, th));
        }
        if self.session_busts.is_empty() {
            lines.push("  prefix busts:  0".to_string());
        } else {
            lines.push(format!(
                "  prefix busts:  {} ({})",
                self.session_busts.len(),
                self.session_busts.join("; ")
            ));
        }
        lines.join("\n")
    }
}

fn short_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest[..6].iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec(name: &str) -> ToolSpec {
        ToolSpec {
            name: name.to_string(),
            description: format!("tool {name}"),
            parameters: json!({"type": "object", "properties": {}}),
        }
    }

    #[test]
    fn identical_prefix_reports_stable_and_tracks_hit_rate() {
        let mut auditor = PrefixAuditor::new();
        let tools = vec![spec("read_file"), spec("grep")];

        let first = auditor.check_request("sys", &tools);
        assert!(first.is_stable());
        let second = auditor.check_request("sys", &tools);
        assert!(second.is_stable());
        assert_eq!(first.system_hash, second.system_hash);
        assert_eq!(first.tools_hash, second.tools_hash);

        auditor.record_usage(1000, 750);
        assert!((auditor.hit_rate().unwrap() - 0.75).abs() < 1e-6);
        assert!(auditor.take_turn_busts().is_empty());
    }

    #[test]
    fn detects_system_tools_and_history_mutation_busts() {
        let mut auditor = PrefixAuditor::new();
        let base_tools = vec![spec("read_file")];
        let _ = auditor.check_request("sys-v1", &base_tools);

        auditor.record_mutation("observations_masked");
        let tools_v2 = vec![spec("read_file"), spec("mcp_foo")];
        let check = auditor.check_request("sys-v2", &tools_v2);
        assert!(!check.is_stable());
        assert!(check.bust_reasons.iter().any(|r| r == "observations_masked"));
        assert!(check.bust_reasons.iter().any(|r| r == "system_prompt_changed"));
        assert!(check.bust_reasons.iter().any(|r| r.contains("tools_changed (+mcp_foo)")));

        let busts = auditor.take_turn_busts();
        assert_eq!(busts.len(), 3);
        let report = auditor.format_report();
        assert!(report.contains("prefix busts:  3"));
    }
}
