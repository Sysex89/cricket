pub mod providers;

pub use providers::LLMProvider;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::watch;

/// Cooperative cancellation token shared across a single agent turn.
#[derive(Clone, Debug)]
pub struct CancelToken {
    tx: Arc<watch::Sender<bool>>,
}

impl CancelToken {
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self { tx: Arc::new(tx) }
    }

    pub fn cancel(&self) {
        self.tx.send_replace(true);
    }

    pub fn reset(&self) {
        self.tx.send_replace(false);
    }

    pub fn is_cancelled(&self) -> bool {
        *self.tx.borrow()
    }

    pub async fn cancelled(&self) {
        let mut rx = self.tx.subscribe();
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }
}

pub fn cancelled_error() -> anyhow::Error {
    anyhow::anyhow!("Cancelled by user (Ctrl-C)")
}

/// Receives streamed assistant text (and optional reasoning deltas) as they
/// arrive from a provider.
pub trait TokenSink: Send {
    fn on_text(&mut self, delta: &str);
    fn on_reasoning(&mut self, _delta: &str) {}
}

/// A [`TokenSink`] that writes deltas straight to stdout, flushing each one so
/// output appears live.
#[allow(dead_code)]
pub struct StdoutSink;

impl TokenSink for StdoutSink {
    fn on_text(&mut self, delta: &str) {
        use std::io::Write;
        print!("{}", delta);
        let _ = std::io::stdout().flush();
    }
}

/// A [`TokenSink`] that just collects everything into a string. Handy in tests.
#[cfg(test)]
#[derive(Default)]
pub struct BufferSink {
    pub text: String,
}

#[cfg(test)]
impl TokenSink for BufferSink {
    fn on_text(&mut self, delta: &str) {
        self.text.push_str(delta);
    }
}

/// A tool call requested by the model
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned id (used to correlate the result). May be synthesized
    /// for providers/models that don't return one (e.g. the text fallback).
    pub id: String,
    /// Name of the tool to invoke
    pub name: String,
    /// Arguments as a JSON object
    pub arguments: Value,
    /// Argument JSON parse/validation error from the provider, if any
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parse_error: Option<String>,
}

/// A tool definition advertised to the model
#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema object describing the parameters
    pub parameters: Value,
}

/// Message in a conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String, // "system", "user", "assistant", "tool"
    pub content: String,
    /// Optional assistant reasoning / thinking trace preserved across tool-call loops.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tool calls requested by an assistant message (empty otherwise)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For "tool" role messages: the id of the call this result answers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// For "tool" role messages: the name of the tool that produced this result
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Message {
            role: role.to_string(),
            content: content.to_string(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Attach optional assistant reasoning/thinking text (ignoring empty strings).
    pub fn with_reasoning(mut self, reasoning: Option<String>) -> Self {
        self.reasoning = reasoning.filter(|s| !s.is_empty());
        self
    }

    /// An assistant message that requests one or more tool calls
    pub fn assistant_tool_calls(content: &str, tool_calls: Vec<ToolCall>) -> Self {
        Message {
            role: "assistant".to_string(),
            content: content.to_string(),
            reasoning: None,
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    /// The result of executing a tool call, fed back to the model
    pub fn tool_result(tool_call_id: &str, name: &str, content: &str) -> Self {
        Message {
            role: "tool".to_string(),
            content: content.to_string(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.to_string()),
            name: Some(name.to_string()),
        }
    }
}

/// How the model should decide whether to call a tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// Model decides freely (the usual case).
    Auto,
    /// Model must call at least one tool this turn. Used to stop cheap models
    /// from hedging instead of inspecting the codebase.
    Required,
    /// Model must not call any tool.
    #[allow(dead_code)]
    None,
    /// Model must call a specific named tool.
    #[allow(dead_code)]
    Tool(String),
}

impl Default for ToolChoice {
    fn default() -> Self {
        ToolChoice::Auto
    }
}

/// Request to send to the LLM
#[derive(Debug, Clone)]
pub struct LLMRequest {
    pub messages: Vec<Message>,
    pub model: String,
    pub max_tokens: usize,
    /// `None` leaves it out of the request: some models only accept their own.
    pub temperature: Option<f32>,
    pub stream: bool,
    /// Tools advertised to the model (empty = no tool calling)
    pub tools: Vec<ToolSpec>,
    /// Whether the model may, must, or must not call a tool this turn.
    pub tool_choice: ToolChoice,
    /// Use OpenAI-style strict JSON schemas for tool definitions.
    pub strict_tools: bool,
    /// Optional opt-in prompt cache routing key for OpenAI-compatible servers.
    pub prompt_cache_key: Option<String>,
}

impl Default for LLMRequest {
    fn default() -> Self {
        LLMRequest {
            messages: Vec::new(),
            model: "mistral-small-latest".to_string(),
            max_tokens: DEFAULT_MAX_TOKENS,
            temperature: Some(0.7),
            stream: false,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            strict_tools: false,
            prompt_cache_key: None,
        }
    }
}

/// Longest reply to ask for, thinking included. Enough to write a long file.
pub const DEFAULT_MAX_TOKENS: usize = 16_384;

/// Response from the LLM
#[derive(Debug, Clone)]
pub struct LLMResponse {
    pub content: String,
    #[allow(dead_code)]
    pub reasoning: Option<String>,
    #[allow(dead_code)]
    pub model: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
    /// Tool calls the model wants to make (empty = final answer)
    pub tool_calls: Vec<ToolCall>,
}

impl LLMResponse {
    /// Whether the model had more to say but reached the token limit.
    pub fn was_cut_off(&self) -> bool {
        matches!(self.finish_reason.as_deref(), Some("length" | "model_length"))
    }
}

/// Token usage information
#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: usize,
}

/// Conversation history for context
#[derive(Debug, Clone)]
pub struct Conversation {
    messages: Vec<Message>,
    max_history: usize,
}

impl Conversation {
    pub fn new(max_history: usize) -> Self {
        Conversation {
            messages: Vec::new(),
            max_history,
        }
    }

    pub fn add_message(&mut self, role: &str, content: &str) {
        self.push(Message::new(role, content));
    }

    /// Push a fully-formed message (e.g. an assistant tool-call turn)
    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
        self.trim();
    }

    /// Trim history if it exceeds max, keeping system messages and the opening
    /// user message: it holds the task, and without it the model is left with
    /// half-finished work and no goal.
    ///
    /// Care is taken not to orphan a "tool" result from the assistant
    /// tool-call message that introduced it: if the oldest kept message is a
    /// dangling tool result, drop it too so providers don't reject the payload.
    fn trim(&mut self) {
        if self.messages.len() <= self.max_history {
            return;
        }

        let system_messages: Vec<_> = self
            .messages
            .iter()
            .filter(|m| m.role == "system")
            .cloned()
            .collect();

        let non_system: Vec<_> = self
            .messages
            .iter()
            .filter(|m| m.role != "system")
            .cloned()
            .collect();

        // Two places are reserved: the task, and the reply that may follow it.
        let task = non_system.first().filter(|m| m.role == "user").cloned();
        let min_start = usize::from(task.is_some());
        let reserved = system_messages.len() + if task.is_some() { 2 } else { 0 };
        let to_keep = self.max_history.saturating_sub(reserved);
        let mut start = non_system.len().saturating_sub(to_keep).max(min_start);

        // Avoid leading orphaned tool results from older turns.
        while start < non_system.len() && non_system[start].role == "tool" {
            start += 1;
        }

        // Never wipe out the latest turn or trailing tool-result group (e.g.
        // when `to_keep` sliced inside a multi-tool batch or `to_keep == 0`).
        if start >= non_system.len() && non_system.len() > min_start {
            if non_system.last().is_some_and(|m| m.role == "tool") {
                let mut group_start = non_system.len();
                while group_start > min_start && non_system[group_start - 1].role == "tool" {
                    group_start -= 1;
                }
                if group_start > min_start && non_system[group_start - 1].role == "assistant" {
                    group_start -= 1;
                }
                start = group_start;
            } else {
                start = non_system.len() - 1;
            }
        }

        let recent: Vec<_> = non_system.into_iter().skip(start).collect();

        self.messages = system_messages;
        if let Some(task) = task {
            self.messages.push(task);
            // Providers reject two user messages in a row.
            if recent.first().is_some_and(|m| m.role == "user") {
                self.messages.push(Message::new("assistant", "Understood. Continuing the task."));
            }
        }
        self.messages.extend(recent);
    }

    /// Add text to the end of the newest message.
    pub fn append_to_last(&mut self, text: &str) {
        if let Some(last) = self.messages.last_mut() {
            last.content.push_str(text);
        }
    }

    pub fn get_messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    /// Replace all messages (used when resuming a session or after compaction).
    pub fn set_messages(&mut self, messages: Vec<Message>) {
        self.messages = messages;
    }

    /// Append a user message, merging into the trailing `user` message if one
    /// is already present (e.g. after a failed turn before any assistant reply)
    /// so providers never receive consecutive `user` messages.
    pub fn add_user_message(&mut self, content: &str) {
        if let Some(last) = self.messages.last_mut().filter(|m| m.role == "user") {
            if !last.content.is_empty() {
                last.content.push_str("\n\n");
            }
            last.content.push_str(content);
        } else {
            self.add_message("user", content);
        }
    }

    /// Rough token estimate for the whole conversation (~4 chars per token),
    /// used to decide when to compact.
    pub fn estimated_tokens(&self) -> usize {
        estimate_tokens(&self.messages)
    }

    pub fn clear(&mut self) {
        // Keep system message if present
        let system_messages: Vec<_> = self
            .messages
            .iter()
            .filter(|m| m.role == "system")
            .cloned()
            .collect();
        self.messages = system_messages;
    }
}

/// Rough token estimate for a slice of messages (~4 chars per token).
pub fn estimate_tokens(messages: &[Message]) -> usize {
    let chars: usize = messages
        .iter()
        .map(|m| {
            m.content.len()
                + m.reasoning.as_deref().map_or(0, str::len)
                + m.tool_calls
                    .iter()
                    .map(|t| t.name.len() + t.arguments.to_string().len())
                    .sum::<usize>()
        })
        .sum();
    chars / 4
}

/// Builder for creating LLM requests
pub struct RequestBuilder {
    request: LLMRequest,
}

impl RequestBuilder {
    pub fn new() -> Self {
        RequestBuilder {
            request: LLMRequest::default(),
        }
    }

    pub fn with_model(mut self, model: &str) -> Self {
        self.request.model = model.to_string();
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.request.max_tokens = max_tokens;
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.request.temperature = Some(temperature);
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.request.stream = stream;
        self
    }

    /// Append messages to the request, preserving any messages already added
    /// (such as a leading system prompt from [`Self::add_system_message`]).
    /// If the builder already has a system message, any system messages in
    /// `messages` are skipped to avoid duplicate system prompts.
    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        let has_system = self.request.messages.iter().any(|m| m.role == "system");
        self.request
            .messages
            .extend(messages.into_iter().filter(|m| !(has_system && m.role == "system")));
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.request.tools = tools;
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.request.tool_choice = tool_choice;
        self
    }

    pub fn with_strict_tools(mut self, strict_tools: bool) -> Self {
        self.request.strict_tools = strict_tools;
        self
    }

    pub fn with_prompt_cache_key(mut self, key: Option<String>) -> Self {
        self.request.prompt_cache_key = key.filter(|k| !k.trim().is_empty());
        self
    }

    pub fn add_system_message(mut self, content: &str) -> Self {
        self.request
            .messages
            .push(Message::new("system", content));
        self
    }

    pub fn add_user_message(mut self, content: &str) -> Self {
        self.request.messages.push(Message::new("user", content));
        self
    }

    pub fn build(self) -> LLMRequest {
        self.request
    }
}

impl Default for RequestBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::{Conversation, Message, RequestBuilder};

    #[test]
    fn trimming_keeps_the_task_and_a_valid_message_order() {
        let step = |conv: &mut Conversation, n: usize| {
            conv.push(Message::new("assistant", &format!("step {n}")));
            conv.push(Message::tool_result(&format!("c{n}"), "read_file", "ok"));
        };
        // With and without a later user message, which can end up first in the tail.
        for interrupt in [None, Some(5), Some(8)] {
            let mut conv = Conversation::new(8);
            conv.add_user_message("fix the parser");
            for n in 0..10 {
                if interrupt == Some(n) {
                    conv.push(Message::new("assistant", "done"));
                    conv.push(Message::new("user", "[verify] it fails"));
                }
                step(&mut conv, n);
                let kept = conv.get_messages();
                assert!(kept.len() <= 8, "{kept:?}");
                assert_eq!(kept[0].content, "fix the parser", "step {n}");
                for pair in kept.windows(2) {
                    assert!(!(pair[0].role == "user" && pair[1].role != "assistant"), "{kept:?}");
                }
            }
            assert_eq!(conv.get_messages().last().unwrap().role, "tool");
        }
    }

    #[test]
    fn request_builder_preserves_system_message_before_conversation_messages() {
        let history = vec![
            Message::new("user", "first question"),
            Message::new("assistant", "first answer"),
            Message::new("user", "follow-up"),
        ];

        let req = RequestBuilder::new()
            .add_system_message("You are Cricket.")
            .with_messages(history)
            .build();

        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, "You are Cricket.");
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(req.messages[1].content, "first question");
        assert_eq!(req.messages[2].role, "assistant");
        assert_eq!(req.messages[2].content, "first answer");
        assert_eq!(req.messages[3].role, "user");
        assert_eq!(req.messages[3].content, "follow-up");
    }

    #[test]
    fn request_builder_skips_duplicate_system_messages_from_conversation() {
        let history = vec![
            Message::new("system", "stale system prompt"),
            Message::new("user", "hello"),
            Message::new("assistant", "hi"),
        ];

        let req = RequestBuilder::new()
            .add_system_message("fresh system prompt")
            .with_messages(history)
            .build();

        assert_eq!(req.messages.len(), 3);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, "fresh system prompt");
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(req.messages[1].content, "hello");
        assert_eq!(req.messages[2].role, "assistant");
        assert_eq!(req.messages[2].content, "hi");
    }

    #[test]
    fn request_builder_with_messages_keeps_system_message_when_none_added_yet() {
        let history = vec![
            Message::new("system", "only system prompt"),
            Message::new("user", "hello"),
        ];

        let req = RequestBuilder::new().with_messages(history).build();

        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, "only system prompt");
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(req.messages[1].content, "hello");
    }

    #[test]
    fn trim_preserves_trailing_tool_result_group_and_owning_assistant() {
        // Slicing right after an assistant tool-call message must not wipe out
        // the newly pushed tool results.
        let mut conv = Conversation::new(6);
        conv.add_user_message("inspect workspace");
        conv.push(Message::new("assistant", "step 0"));
        conv.push(Message::tool_result("c0", "read_file", "old result"));
        conv.push(Message::new("assistant", "step 1 batch"));
        for i in 1..=4 {
            conv.push(Message::tool_result(
                &format!("b{i}"),
                "read_file",
                &format!("batch result {i}"),
            ));
        }

        let kept = conv.get_messages();
        let roles: Vec<&str> = kept.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            vec!["user", "assistant", "tool", "tool", "tool", "tool"]
        );
        assert_eq!(kept[0].content, "inspect workspace");
        assert_eq!(kept[1].content, "step 1 batch");
        assert_eq!(kept[5].content, "batch result 4");

        // Even when the trailing tool-result group exceeds `to_keep`, keep the
        // owning assistant and all results of the active batch.
        conv.push(Message::tool_result("b5", "read_file", "batch result 5"));
        let kept = conv.get_messages();
        assert_eq!(kept[1].content, "step 1 batch");
        assert_eq!(kept.last().unwrap().content, "batch result 5");
        assert_eq!(kept.iter().filter(|m| m.role == "tool").count(), 5);

        // When `to_keep == 0` (system + reserved == max_history), do not wipe out
        // the latest turn either.
        let mut tight = Conversation::new(3);
        tight.add_message("system", "sys");
        tight.add_user_message("main task");
        tight.push(Message::new("assistant", "calling tool"));
        tight.push(Message::tool_result("t1", "read_file", "fresh output"));
        let kept = tight.get_messages();
        let roles: Vec<&str> = kept.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool"]);
        assert_eq!(kept.last().unwrap().content, "fresh output");

        // Genuinely orphaned earlier tool results are still dropped when newer
        // turns exist in the kept tail.
        let mut older_orphan = Conversation::new(5);
        older_orphan.add_user_message("task");
        older_orphan.push(Message::new("assistant", "a0"));
        older_orphan.push(Message::tool_result("old1", "read_file", "r1"));
        older_orphan.push(Message::tool_result("old2", "read_file", "r2"));
        older_orphan.push(Message::new("assistant", "a1"));
        older_orphan.push(Message::tool_result("new1", "read_file", "r3"));
        let kept = older_orphan.get_messages();
        let contents: Vec<&str> = kept.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(contents, vec!["task", "a1", "r3"]);
    }
}
