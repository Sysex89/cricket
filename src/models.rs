use crate::Provider;

#[derive(Debug, Clone, Copy)]
pub struct Model {
    pub name: &'static str,
    pub provider: Provider,
    pub model_id: &'static str,
}

pub const MODELS: &[Model] = &[
    Model {
        name: "devstral",
        provider: Provider::Mistral,
        model_id: "devstral-latest",
    },
    Model {
        name: "devstral-latest",
        provider: Provider::Mistral,
        model_id: "devstral-latest",
    },
    Model {
        name: "mistral-small",
        provider: Provider::Mistral,
        model_id: "mistral-small-latest",
    },
    Model {
        name: "mistral-small-latest",
        provider: Provider::Mistral,
        model_id: "mistral-small-latest",
    },
    Model {
        name: "qwen-9b",
        provider: Provider::Openrouter,
        model_id: "qwen/qwen3.5-9b",
    },
    Model {
        name: "qwen/qwen3.5-9b",
        provider: Provider::Openrouter,
        model_id: "qwen/qwen3.5-9b",
    },
];

pub fn lookup(name: &str) -> Option<&'static Model> {
    MODELS.iter().find(|m| m.name == name)
}
