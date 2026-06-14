pub mod providers;

use serde_json::Value;

/// A single tool/function call requested by the model (OpenAI shape).
#[derive(Debug, Clone)]
pub struct ToolCall {
    /// Provider-issued id; must be echoed back on the matching tool result message.
    pub id: String,
    /// Name of the tool/function to invoke.
    pub name: String,
    /// Parsed JSON object of arguments (already de-stringified).
    pub arguments: Value,
}

/// Message in a conversation
#[derive(Debug, Clone)]
pub struct Message {
    pub role: String, // "system", "user", "assistant", "tool"
    pub content: String,
    /// Tool calls requested by an assistant message (empty otherwise).
    pub tool_calls: Vec<ToolCall>,
    /// Set on role=="tool" result messages to link back to the originating call.
    pub tool_call_id: Option<String>,
    /// Tool name on role=="tool" messages (some APIs use it).
    pub name: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Message {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Build an assistant message that carries one or more tool calls.
    pub fn assistant_with_tool_calls(content: &str, tool_calls: Vec<ToolCall>) -> Self {
        Message {
            role: "assistant".to_string(),
            content: content.to_string(),
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    /// Build a tool-result message answering a specific tool call.
    pub fn tool_result(tool_call_id: &str, name: &str, content: &str) -> Self {
        Message {
            role: "tool".to_string(),
            content: content.to_string(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.to_string()),
            name: Some(name.to_string()),
        }
    }
}

/// Request to send to the LLM
#[derive(Debug, Clone)]
pub struct LLMRequest {
    pub messages: Vec<Message>,
    pub model: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub stream: bool,
    /// OpenAI-style tool definitions; empty when no tools are offered.
    pub tools: Vec<Value>,
}

impl Default for LLMRequest {
    fn default() -> Self {
        LLMRequest {
            messages: Vec::new(),
            model: "mistral-small-latest".to_string(),
            max_tokens: 4096,
            temperature: 0.7,
            stream: false,
            tools: Vec::new(),
        }
    }
}

/// Response from the LLM
#[derive(Debug, Clone)]
pub struct LLMResponse {
    pub content: String,
    #[allow(dead_code)]
    pub model: String,
    #[allow(dead_code)]
    pub finish_reason: Option<String>,
    #[allow(dead_code)]
    pub usage: Option<Usage>,
    /// Tool calls requested by the model; empty when it returned only text.
    pub tool_calls: Vec<ToolCall>,
}

/// Token usage information
#[derive(Debug, Clone)]
pub struct Usage {
    #[allow(dead_code)]
    pub prompt_tokens: usize,
    #[allow(dead_code)]
    pub completion_tokens: usize,
    #[allow(dead_code)]
    pub total_tokens: usize,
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
        let message = Message::new(role, content);
        self.messages.push(message);

        // Trim history if it exceeds max
        if self.messages.len() > self.max_history {
            // Keep system message if present, otherwise remove oldest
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

            let to_keep = self.max_history.saturating_sub(system_messages.len());
            let recent: Vec<_> = non_system.into_iter().rev().take(to_keep).rev().collect();

            self.messages = system_messages;
            self.messages.extend(recent);
        }
    }

    pub fn get_messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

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
        self.request.temperature = temperature;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.request.stream = stream;
        self
    }

    pub fn with_tools(mut self, tools: Vec<Value>) -> Self {
        self.request.tools = tools;
        self
    }

    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        self.request.messages = messages;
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
