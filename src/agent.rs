use anyhow::{Context, Result};
use log::{debug, info};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::config::Config;
use crate::llm::providers::LLMProvider;
use crate::llm::{Conversation, Message, RequestBuilder};
use crate::rag::{RetrievalEngine, DEFAULT_TOP_K};
use crate::tools::parse_tool_call;
use crate::tools::ToolRegistry;

/// Maximum number of tool-call iterations before the agentic loop gives up.
const MAX_TOOL_ITERATIONS: usize = 10;

/// Decides whether a destructive tool call may proceed. The agent consults this
/// before autonomously running any tool whose `is_destructive()` is true.
pub trait Confirmer: Send + Sync {
    /// Return `true` to allow the action. `prompt` describes what will run.
    fn confirm(&self, prompt: &str) -> bool;
}

/// Approves every action (used by the `--yes` flag).
pub struct AllowAll;
impl Confirmer for AllowAll {
    fn confirm(&self, _prompt: &str) -> bool {
        true
    }
}

/// Declines every action — the safe default for non-interactive runs.
pub struct DenyAll;
impl Confirmer for DenyAll {
    fn confirm(&self, _prompt: &str) -> bool {
        false
    }
}

/// Prompts the user on the terminal for a yes/no answer (interactive mode).
pub struct StdinConfirmer;
impl Confirmer for StdinConfirmer {
    fn confirm(&self, prompt: &str) -> bool {
        use std::io::Write;
        print!("{} [y/N] ", prompt);
        let _ = std::io::stdout().flush();
        let mut input = String::new();
        if std::io::stdin().read_line(&mut input).is_err() {
            return false;
        }
        matches!(input.trim().to_lowercase().as_str(), "y" | "yes")
    }
}

/// The main agent that orchestrates tool usage and LLM interaction
pub struct Agent {
    config: Config,
    tool_registry: ToolRegistry,
    llm_provider: Arc<dyn LLMProvider + Send + Sync>,
    conversation: Conversation,
    history_enabled: bool,
    confirmer: Arc<dyn Confirmer>,
    /// Project-scoped retrieval index (T2), driving the retrieve-then-reason
    /// pass (A2). Shared with the `search_api` tool so the index is built once.
    retrieval: Arc<RetrievalEngine>,
}

impl Agent {
    /// Create a new agent
    pub fn new(
        config: Config,
        llm_provider: Arc<dyn LLMProvider>,
    ) -> Result<Self> {
        let mut tool_registry = ToolRegistry::new();

        // Build the retrieval engine first so it can be shared with the tools.
        let retrieval = Arc::new(RetrievalEngine::new(config.codebase_path.clone()));

        // Register all tools
        Self::register_default_tools(&mut tool_registry, &config.codebase_path, retrieval.clone());

        Ok(Agent {
            config: config.clone(),
            tool_registry,
            llm_provider,
            conversation: Conversation::new(50), // Keep 50 messages in history
            history_enabled: true,
            // Default to approving actions; the binary overrides this per run mode.
            confirmer: Arc::new(AllowAll),
            retrieval,
        })
    }

    /// Set the confirmation policy for destructive tool calls.
    pub fn with_confirmer(mut self, confirmer: Arc<dyn Confirmer>) -> Self {
        self.confirmer = confirmer;
        self
    }

    /// Get the agent's configuration
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// List all available tools
    pub fn list_tools(&self) -> Vec<(String, String)> {
        let mut tools = self.tool_registry.list_tools();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        tools
    }

    /// Execute a command: explicit `tool(name=val)` syntax runs directly and
    /// offline; everything else is routed through the LLM tool-calling loop.
    pub async fn execute_command(&mut self, input: &str) -> Result<String> {
        // Backward-compatible fast path: explicit tool-call syntax bypasses the LLM.
        if let Some((tool_name, args)) = parse_tool_call(input) {
            debug!("Parsed as explicit tool call: {} with args {:?}", tool_name, args);
            return self.execute_tool(&tool_name, args).await;
        }

        // Otherwise, let the model decide which tools to call.
        self.run_agentic_loop(input).await
    }

    /// Drive the LLM in a loop: send the conversation plus tool specs, execute any
    /// requested tool calls, feed the results back, and repeat until the model
    /// answers with plain text (or the iteration cap is reached).
    pub async fn run_agentic_loop(&mut self, input: &str) -> Result<String> {
        info!("Running agentic loop for request: {}", input);

        // Persist the user's input to durable history as a single clean message.
        if self.history_enabled {
            self.conversation.add_message("user", input);
        }

        // Build the working message vector for this turn. It is kept local rather
        // than routed through `Conversation`, whose trimming could separate an
        // assistant tool-call message from its required tool-result follow-up.
        let mut messages = vec![Message::new("system", &self.config.get_system_prompt())];

        // A2 — retrieve-then-reason: query the project index with the user's
        // input and inject the version-pinned context bundle as a system message
        // at index 1, BEFORE any generation step. This is the only LLM entry
        // point, so retrieval is structurally guaranteed to precede reasoning.
        // The bundle is always non-empty (it states when nothing matched), which
        // keeps the pass auditable. It sits ahead of any tool-call/result pair,
        // so it can never split one.
        let bundle = self.retrieval.bundle_for(input, DEFAULT_TOP_K);
        messages.push(Message::new("system", &bundle));

        messages.extend(self.conversation.get_messages());

        let specs = self.tool_registry.tool_specs();

        for iteration in 0..MAX_TOOL_ITERATIONS {
            let request = RequestBuilder::new()
                .with_model(&self.config.model)
                .with_max_tokens(self.config.max_tokens)
                .with_temperature(self.config.temperature)
                .with_stream(false) // tool calling requires non-streaming responses
                .with_messages(messages.clone())
                .with_tools(specs.clone())
                .build();

            let response = self
                .llm_provider
                .chat(request)
                .await
                .context("Failed to get response from LLM")?;

            if response.tool_calls.is_empty() {
                // Final answer: record it in durable history and return.
                if self.history_enabled {
                    self.conversation.add_message("assistant", &response.content);
                }
                return Ok(response.content);
            }

            debug!(
                "Iteration {}: model requested {} tool call(s)",
                iteration,
                response.tool_calls.len()
            );

            // The assistant message carrying the tool calls must precede the results.
            messages.push(Message::assistant_with_tool_calls(
                &response.content,
                response.tool_calls.clone(),
            ));

            // Execute each requested tool and append its result. Tool errors are fed
            // back as content so the model can self-correct rather than aborting.
            for call in &response.tool_calls {
                let result = self
                    .execute_tool_for_loop(&call.name, &call.arguments)
                    .await
                    .unwrap_or_else(|e| format!("Error: {}", e));
                messages.push(Message::tool_result(&call.id, &call.name, &result));
            }
        }

        let msg = format!(
            "Reached the maximum of {} tool iterations without a final answer; stopping to avoid a loop.",
            MAX_TOOL_ITERATIONS
        );
        if self.history_enabled {
            self.conversation.add_message("assistant", &msg);
        }
        Ok(msg)
    }

    /// Convert a tool call's JSON arguments into the registry's argument map,
    /// resolve relative paths, and execute the tool. Used by the agentic loop.
    async fn execute_tool_for_loop(&self, name: &str, arguments: &Value) -> Result<String> {
        let mut args: HashMap<String, Value> = arguments
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        self.absolutize_path_args(&mut args);

        // Safety gate: destructive tools require confirmation before running. A
        // decline is fed back as a normal result so the model can adapt.
        let is_destructive = self
            .tool_registry
            .get(name)
            .map(|t| t.is_destructive())
            .unwrap_or(false);
        if is_destructive {
            let prompt = format!(
                "Cricket wants to run the destructive tool '{}' with arguments {:?}. Allow?",
                name, args
            );
            if !self.confirmer.confirm(&prompt) {
                return Ok(format!(
                    "Action declined: the user did not approve running the '{}' tool.",
                    name
                ));
            }
        }

        self.tool_registry.execute(name, args).await
    }

    /// Resolve a relative `path` argument against the configured codebase path.
    fn absolutize_path_args(&self, args: &mut HashMap<String, Value>) {
        if let Some(path_val) = args.get_mut("path") {
            if let Some(path_str) = path_val.as_str() {
                let path = std::path::PathBuf::from(path_str);
                if !path.is_absolute() {
                    let absolute = self.config.codebase_path.join(path);
                    if let Some(abs_str) = absolute.to_str() {
                        *path_val = Value::String(abs_str.to_string());
                    }
                }
            }
        }
    }

    /// Execute a tool by name with arguments (explicit-call path).
    pub async fn execute_tool(
        &mut self,
        tool_name: &str,
        args: HashMap<String, Value>,
    ) -> Result<String> {
        debug!("Executing tool: {} with args {:?}", tool_name, args);

        // Convert relative paths to absolute if needed
        let mut args_clone = args.clone();
        self.absolutize_path_args(&mut args_clone);

        // Add to conversation history first (with original args)
        if self.history_enabled {
            let user_content = format!("Tool call: {}({:?})", tool_name, args);
            self.conversation.add_message("user", &user_content);
        }

        // Execute the tool
        let result = self
            .tool_registry
            .execute(tool_name, args_clone)
            .await
            .context(format!("Failed to execute tool: {}", tool_name))?;

        // Add to conversation history
        if self.history_enabled {
            self.conversation.add_message("assistant", &result);
        }

        Ok(result)
    }

    /// Register all default tools. `codebase_path` fixes the build/test working
    /// directory; `retrieval` is the shared index for the `search_api` tool.
    fn register_default_tools(
        tool_registry: &mut ToolRegistry,
        codebase_path: &Path,
        retrieval: Arc<RetrievalEngine>,
    ) {
        use std::sync::Arc;

        // File tools
        tool_registry.register(Arc::new(crate::tools::file_tools::ReadFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::WriteFileTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::ListFilesTool));
        tool_registry.register(Arc::new(crate::tools::file_tools::DeleteFileTool));

        // Shell tool
        tool_registry.register(Arc::new(crate::tools::shell_tools::ShellTool));

        // Grep tool
        tool_registry.register(Arc::new(crate::tools::grep_tools::GrepTool));

        // Git tools
        tool_registry.register(Arc::new(crate::tools::git_tools::GitTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitStatusTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitDiffTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitLogTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitAddTool));
        tool_registry.register(Arc::new(crate::tools::git_tools::GitCommitTool));

        // Build/test harness (T1)
        tool_registry.register(Arc::new(
            crate::tools::build_test_tool::BuildTestTool::new(codebase_path.to_path_buf()),
        ));

        // Project retrieval — explicit query path (T2)
        tool_registry.register(Arc::new(crate::tools::retrieve_tool::RetrieveTool::new(
            retrieval,
        )));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{LLMRequest, LLMResponse, ToolCall};
    use async_trait::async_trait;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    /// A scripted LLM provider for testing the agentic loop offline. It returns
    /// queued responses in order and records every request it receives.
    struct MockProvider {
        responses: Mutex<VecDeque<LLMResponse>>,
        requests: Mutex<Vec<LLMRequest>>,
    }

    impl MockProvider {
        fn new(responses: Vec<LLMResponse>) -> Self {
            MockProvider {
                responses: Mutex::new(responses.into_iter().collect()),
                requests: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl LLMProvider for MockProvider {
        async fn chat(&self, request: LLMRequest) -> Result<LLMResponse> {
            self.requests.lock().unwrap().push(request);
            let resp = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| text_response("(no more scripted responses)"));
            Ok(resp)
        }

        fn name(&self) -> &str {
            "mock"
        }

        async fn is_available(&self) -> bool {
            true
        }
    }

    fn text_response(content: &str) -> LLMResponse {
        LLMResponse {
            content: content.to_string(),
            model: "mock".to_string(),
            finish_reason: Some("stop".to_string()),
            usage: None,
            tool_calls: Vec::new(),
        }
    }

    fn tool_call_response(id: &str, name: &str, arguments: Value) -> LLMResponse {
        LLMResponse {
            content: String::new(),
            model: "mock".to_string(),
            finish_reason: Some("tool_calls".to_string()),
            usage: None,
            tool_calls: vec![ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments,
            }],
        }
    }

    fn test_agent(provider: Arc<dyn LLMProvider>) -> Agent {
        Agent::new(Config::default(), provider).unwrap()
    }

    /// A confirmer that returns a fixed answer and counts how often it is asked.
    struct RecordingConfirmer {
        answer: bool,
        calls: AtomicUsize,
    }

    impl RecordingConfirmer {
        fn new(answer: bool) -> Self {
            RecordingConfirmer {
                answer,
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl Confirmer for RecordingConfirmer {
        fn confirm(&self, _prompt: &str) -> bool {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.answer
        }
    }

    #[tokio::test]
    async fn returns_text_when_no_tool_calls() {
        let provider = Arc::new(MockProvider::new(vec![text_response("hello there")]));
        let mut agent = test_agent(provider.clone());
        let out = agent.run_agentic_loop("hi").await.unwrap();
        assert_eq!(out, "hello there");
        // The tool registry must not have been touched: a single request was made.
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn executes_tool_then_returns_final_text() {
        let provider = Arc::new(MockProvider::new(vec![
            tool_call_response("call_1", "read_file", json!({"path": "Cargo.toml"})),
            text_response("done reading"),
        ]));
        let mut agent = test_agent(provider.clone());
        let out = agent.run_agentic_loop("read the manifest").await.unwrap();
        assert_eq!(out, "done reading");

        // Two round-trips, and the second must carry a tool-role result that echoes
        // the originating call id and contains the file's contents.
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let tool_msg = requests[1]
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .expect("a tool-role message should be present in the follow-up request");
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("call_1"));
        assert!(tool_msg.content.contains("[package]"));
    }

    #[tokio::test]
    async fn unknown_tool_error_is_fed_back() {
        let provider = Arc::new(MockProvider::new(vec![
            tool_call_response("call_1", "does_not_exist", json!({})),
            text_response("recovered"),
        ]));
        let mut agent = test_agent(provider.clone());
        let out = agent.run_agentic_loop("do a thing").await.unwrap();
        assert_eq!(out, "recovered");

        let requests = provider.requests.lock().unwrap();
        let tool_msg = requests[1]
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .expect("the failed tool call should still produce a tool-role result");
        assert!(tool_msg.content.contains("not found"));
    }

    #[tokio::test]
    async fn stops_after_max_iterations() {
        // Always request a tool call so the model never produces a final answer.
        let responses: Vec<LLMResponse> = (0..MAX_TOOL_ITERATIONS + 5)
            .map(|i| tool_call_response(&format!("call_{}", i), "does_not_exist", json!({})))
            .collect();
        let provider = Arc::new(MockProvider::new(responses));
        let mut agent = test_agent(provider.clone());
        let out = agent.run_agentic_loop("loop forever").await.unwrap();

        assert!(out.contains("maximum"));
        assert_eq!(
            provider.requests.lock().unwrap().len(),
            MAX_TOOL_ITERATIONS
        );
    }

    #[tokio::test]
    async fn destructive_tool_declined_is_not_run() {
        let target = std::env::temp_dir().join("cricket_test_declined_write.txt");
        let _ = std::fs::remove_file(&target);

        let provider = Arc::new(MockProvider::new(vec![
            tool_call_response(
                "call_1",
                "write_file",
                json!({"path": target.to_string_lossy(), "content": "nope", "overwrite": true}),
            ),
            text_response("ok"),
        ]));
        let confirmer = Arc::new(RecordingConfirmer::new(false));
        let mut agent = Agent::new(Config::default(), provider.clone())
            .unwrap()
            .with_confirmer(confirmer.clone());

        let out = agent.run_agentic_loop("write a file").await.unwrap();
        assert_eq!(out, "ok");
        assert_eq!(confirmer.calls(), 1, "the destructive tool should prompt once");
        assert!(!target.exists(), "declined write must not create the file");

        let requests = provider.requests.lock().unwrap();
        let tool_msg = requests[1]
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .unwrap();
        assert!(tool_msg.content.contains("declined"));
    }

    #[tokio::test]
    async fn destructive_tool_approved_runs() {
        let target = std::env::temp_dir().join("cricket_test_approved_write.txt");
        let _ = std::fs::remove_file(&target);

        let provider = Arc::new(MockProvider::new(vec![
            tool_call_response(
                "call_1",
                "write_file",
                json!({"path": target.to_string_lossy(), "content": "yes", "overwrite": true}),
            ),
            text_response("ok"),
        ]));
        let confirmer = Arc::new(RecordingConfirmer::new(true));
        let mut agent = Agent::new(Config::default(), provider.clone())
            .unwrap()
            .with_confirmer(confirmer.clone());

        let out = agent.run_agentic_loop("write a file").await.unwrap();
        assert_eq!(out, "ok");
        assert_eq!(confirmer.calls(), 1);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "yes");

        let _ = std::fs::remove_file(&target);
    }

    #[tokio::test]
    async fn read_only_tool_never_prompts() {
        let provider = Arc::new(MockProvider::new(vec![
            tool_call_response("call_1", "read_file", json!({"path": "Cargo.toml"})),
            text_response("done"),
        ]));
        let confirmer = Arc::new(RecordingConfirmer::new(true));
        let mut agent = Agent::new(Config::default(), provider.clone())
            .unwrap()
            .with_confirmer(confirmer.clone());

        let out = agent.run_agentic_loop("read the manifest").await.unwrap();
        assert_eq!(out, "done");
        assert_eq!(confirmer.calls(), 0, "read-only tools must not prompt");
    }

    /// A2: the retrieve-then-reason pass must populate the context bundle before
    /// the very first generation call, with the relevant project snippet in it.
    #[tokio::test]
    async fn retrieval_runs_before_generation() {
        let dir = std::env::temp_dir().join(format!("cricket_rag_a2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src").join("lib.rs"),
            "/// Telemetry counter.\npub fn zzqq_unique_symbol(x: i32) -> i32 { x + 1 }\n",
        )
        .unwrap();

        let provider = Arc::new(MockProvider::new(vec![text_response("done")]));
        let config = Config {
            codebase_path: dir.clone(),
            ..Config::default()
        };
        let mut agent = Agent::new(config, provider.clone()).unwrap();
        let _ = agent
            .run_agentic_loop("where is zzqq_unique_symbol defined?")
            .await
            .unwrap();

        let requests = provider.requests.lock().unwrap();
        assert!(!requests.is_empty());
        let first = &requests[0];
        assert!(
            first
                .messages
                .iter()
                .any(|m| m.role == "system" && m.content.contains("Retrieved project context")),
            "the retrieval bundle must be injected before generation"
        );
        assert!(
            first
                .messages
                .iter()
                .any(|m| m.content.contains("zzqq_unique_symbol")),
            "the retrieved snippet for the queried symbol should be present"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
