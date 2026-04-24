pub mod providers;

pub use providers::{create_provider, LLMProvider};

/// Message in a conversation
#[derive(Debug, Clone)]
pub struct Message {
    pub role: String, // "system", "user", "assistant"
    pub content: String,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Self {
        Message {
            role: role.to_string(),
            content: content.to_string(),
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
}

impl Default for LLMRequest {
    fn default() -> Self {
        LLMRequest {
            messages: Vec::new(),
            model: "mistral-tiny".to_string(),
            max_tokens: 4096,
            temperature: 0.7,
            stream: false,
        }
    }
}

/// Response from the LLM
#[derive(Debug, Clone)]
pub struct LLMResponse {
    pub content: String,
    pub model: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

/// Token usage information
#[derive(Debug, Clone)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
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

    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        self.request.messages = messages;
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
