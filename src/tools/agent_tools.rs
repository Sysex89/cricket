//! Tool specifications for agent-managed meta-tools (`explore` and `update_plan`).
//!
//! Both tools are registered in [`crate::tools::ToolRegistry`] so schema
//! advertising, `--list-tools`, and permission checks work uniformly, while
//! [`crate::agent::Agent`] intercepts their execution to run the bounded
//! depth-1 read-only sub-loop or update the persisted [`PlanChecklist`].

use anyhow::{bail, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;

use crate::session::{PlanItem, PlanItemStatus};

use super::Tool;

/// Maximum number of checklist items accepted in a single `update_plan` call.
pub const MAX_PLAN_ITEMS: usize = 50;

/// Bounded depth-1 read-only codebase explorer subagent.
#[derive(Debug, Clone)]
pub struct ExploreTool;

#[async_trait]
impl Tool for ExploreTool {
    fn name(&self) -> &str {
        "explore"
    }

    fn description(&self) -> &str {
        "Run a bounded, read-only codebase exploration subagent to answer a focused question with file:line references while keeping multi-file search noise out of the main context."
    }

    fn parameters(&self) -> &str {
        r#"{"question": "string (required) - Focused question to investigate in the codebase", "path": "string (optional) - Optional relative file or directory path to focus the search"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Focused question about the codebase to investigate"
                },
                "path": {
                    "type": "string",
                    "description": "Optional directory or file path within the workspace to focus on"
                }
            },
            "required": ["question"]
        })
    }

    fn is_destructive(&self) -> bool {
        false
    }

    async fn execute(&self, _args: HashMap<String, Value>) -> Result<String> {
        bail!("Tool 'explore' must be executed through Agent")
    }
}

/// Structured plan checklist tool persisted across Stage 2 compaction and `--resume`.
#[derive(Debug, Clone)]
pub struct UpdatePlanTool;

#[async_trait]
impl Tool for UpdatePlanTool {
    fn name(&self) -> &str {
        "update_plan"
    }

    fn description(&self) -> &str {
        "Create or update the active multi-step plan checklist (persisted across compaction and session resume). Pass an ordered list of {task, status} items with status in pending | in_progress | done."
    }

    fn parameters(&self) -> &str {
        r#"{"items": "array (required) - Ordered checklist items: [{task: string, status: 'pending'|'in_progress'|'done'}]"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "Ordered checklist items representing the current plan (empty array clears the plan)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "Short actionable step description"
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done"],
                                "description": "Current status of this step"
                            }
                        },
                        "required": ["task", "status"]
                    }
                }
            },
            "required": ["items"]
        })
    }

    fn is_destructive(&self) -> bool {
        false
    }

    async fn execute(&self, _args: HashMap<String, Value>) -> Result<String> {
        bail!("Tool 'update_plan' must be executed through Agent")
    }
}

/// Parse and validate the `items` argument for `update_plan`.
pub fn parse_plan_items(args: &HashMap<String, Value>) -> Result<Vec<PlanItem>> {
    let raw_items = args
        .get("items")
        .ok_or_else(|| anyhow::anyhow!("Missing required parameter: items"))?
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Parameter 'items' must be an array"))?;

    if raw_items.len() > MAX_PLAN_ITEMS {
        bail!(
            "Plan checklist cannot exceed {} items (got {})",
            MAX_PLAN_ITEMS,
            raw_items.len()
        );
    }

    let mut out = Vec::with_capacity(raw_items.len());
    for (idx, entry) in raw_items.iter().enumerate() {
        let obj = entry
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("items[{}] must be an object", idx))?;
        let task = obj
            .get("task")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("items[{}].task must be a non-empty string", idx))?;
        let status_str = match obj.get("status") {
            None | Some(Value::Null) => "pending",
            Some(Value::String(s)) => s.trim(),
            Some(_) => bail!(
                "items[{}].status must be a string ('pending', 'in_progress', or 'done')",
                idx
            ),
        };
        let status = match status_str {
            "pending" => PlanItemStatus::Pending,
            "in_progress" => PlanItemStatus::InProgress,
            "done" => PlanItemStatus::Done,
            other => bail!(
                "items[{}].status must be 'pending', 'in_progress', or 'done' (got '{}')",
                idx,
                other
            ),
        };
        out.push(PlanItem {
            task: task.to_string(),
            status,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args_with(items: Value) -> HashMap<String, Value> {
        let mut map = HashMap::new();
        map.insert("items".to_string(), items);
        map
    }

    #[test]
    fn parse_plan_items_defaults_only_missing_or_null_status() {
        let items = parse_plan_items(&args_with(json!([
            {"task": "Step 1"},
            {"task": "Step 2", "status": null},
            {"task": "Step 3", "status": " in_progress "},
            {"task": "Step 4", "status": "done"}
        ])))
        .unwrap();
        assert_eq!(items.len(), 4);
        assert_eq!(items[0].status, PlanItemStatus::Pending);
        assert_eq!(items[1].status, PlanItemStatus::Pending);
        assert_eq!(items[2].status, PlanItemStatus::InProgress);
        assert_eq!(items[3].status, PlanItemStatus::Done);
    }

    #[test]
    fn parse_plan_items_rejects_non_string_status() {
        for bad in [json!(123), json!(true), json!({}), json!(["pending"])] {
            let err = parse_plan_items(&args_with(json!([
                {"task": "Step 1", "status": bad}
            ])))
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("items[0].status must be a string"),
                "unexpected error for {bad}: {err}"
            );
        }
    }
}
