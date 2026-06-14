//! `search_api` tool — the explicit, mid-loop query path into the T2 index.
//!
//! Complements the automatic A2 retrieve-then-reason pass: when the model
//! discovers a new symbol mid-task, it can look up the relevant signatures and
//! their pinned versions on demand. Shares the same [`RetrievalEngine`] instance
//! the automatic pass uses, so the index is built once.

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;

use super::Tool;
use crate::rag::{RetrievalEngine, DEFAULT_TOP_K};

pub struct RetrieveTool {
    engine: Arc<RetrievalEngine>,
}

impl RetrieveTool {
    pub fn new(engine: Arc<RetrievalEngine>) -> Self {
        RetrieveTool { engine }
    }
}

#[async_trait]
impl Tool for RetrieveTool {
    fn name(&self) -> &str {
        "search_api"
    }

    fn description(&self) -> &str {
        "Search the project's indexed source for the signatures and code most relevant to a query \
         (functions, structs, traits, impls), returned with file:line and pinned dependency \
         versions. Use this to look up an API before writing code that calls it."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look up: a symbol, concept, or task description"},
                "k": {"type": "integer", "description": "Number of snippets to return", "default": DEFAULT_TOP_K}
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: query"))?;
        let k = args
            .get("k")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_TOP_K);

        Ok(self.engine.bundle_for(query, k))
    }
}
