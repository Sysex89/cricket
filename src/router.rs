use crate::Provider;

/// Categories of LLM work. Lets the agent send lightweight tasks to a smaller,
/// cheaper model while reserving the main model for reasoning and tool use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskKind {
    /// The main agent loop: planning and tool use.
    Reasoning,
    /// Auxiliary work a small model handles well, e.g. summarizing history
    /// during compaction.
    Light,
}

/// Cheapest capable small model per provider for light tasks. Falls back to the
/// main model where there is no safe small default (so we never send an unknown
/// model id to a provider that wouldn't recognize it).
fn default_light_model(provider: Provider, main_model: &str) -> String {
    match provider {
        // Ministral 3 3B: smallest Mistral model with function calling.
        Provider::Mistral => "ministral-3b-2512".to_string(),
        _ => main_model.to_string(),
    }
}

/// Routes tasks to model ids, downgrading light work to a smaller model.
#[derive(Debug, Clone)]
pub struct ModelRouter {
    main_model: String,
    light_model: String,
}

impl ModelRouter {
    /// Build a router. `light_override` (e.g. from `--light-model`) wins;
    /// otherwise a provider-appropriate small default is used.
    pub fn new(provider: Provider, main_model: String, light_override: Option<String>) -> Self {
        let light_model =
            light_override.unwrap_or_else(|| default_light_model(provider, &main_model));
        ModelRouter {
            main_model,
            light_model,
        }
    }

    /// The model id to use for a given kind of task.
    pub fn model_for(&self, kind: TaskKind) -> &str {
        match kind {
            TaskKind::Reasoning => &self.main_model,
            TaskKind::Light => &self.light_model,
        }
    }

    pub fn main_model(&self) -> &str {
        &self.main_model
    }

    #[allow(dead_code)]
    pub fn light_model(&self) -> &str {
        &self.light_model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral_defaults_light_to_ministral() {
        let r = ModelRouter::new(Provider::Mistral, "mistral-small-latest".to_string(), None);
        assert_eq!(r.model_for(TaskKind::Reasoning), "mistral-small-latest");
        assert_eq!(r.model_for(TaskKind::Light), "ministral-3b-2512");
    }

    #[test]
    fn explicit_override_wins() {
        let r = ModelRouter::new(
            Provider::Mistral,
            "mistral-small-latest".to_string(),
            Some("ministral-8b-2512".to_string()),
        );
        assert_eq!(r.model_for(TaskKind::Light), "ministral-8b-2512");
    }

    #[test]
    fn non_mistral_falls_back_to_main() {
        let r = ModelRouter::new(Provider::Openai, "gpt-4o-mini".to_string(), None);
        // No small default for OpenAI, so light reuses the main model.
        assert_eq!(r.model_for(TaskKind::Light), "gpt-4o-mini");

        let local = ModelRouter::new(
            Provider::Llamacpp,
            "qwen2.5-coder-7b-instruct".to_string(),
            None,
        );
        assert_eq!(local.model_for(TaskKind::Reasoning), "qwen2.5-coder-7b-instruct");
        assert_eq!(local.model_for(TaskKind::Light), "qwen2.5-coder-7b-instruct");
    }
}
