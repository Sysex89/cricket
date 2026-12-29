//! Curated model preset registry, live model discovery (`GET /v1/models` and
//! Ollama `GET /api/tags`), local server probing, and `/model` hot-swap helpers.

use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write as _;
use std::time::Duration;

use crate::config::{redact_url_for_debug, Config};
use crate::security::redact;
use crate::Provider;

/// Provider family in the curated model catalog.
///
/// OpenRouter routes through the OpenAI-compatible transport (`Provider::Openai`)
/// with its canonical base URL; `llama.cpp` routes through dedicated
/// `Provider::Llamacpp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CatalogProvider {
    Mistral,
    OpenRouter,
    Openai,
    Ollama,
    Llamacpp,
}

impl CatalogProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            CatalogProvider::Mistral => "mistral",
            CatalogProvider::OpenRouter => "openrouter",
            CatalogProvider::Openai => "openai",
            CatalogProvider::Ollama => "ollama",
            CatalogProvider::Llamacpp => "llamacpp",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            CatalogProvider::Mistral => "Mistral",
            CatalogProvider::OpenRouter => "OpenRouter",
            CatalogProvider::Openai => "OpenAI-compatible",
            CatalogProvider::Ollama => "Ollama (local)",
            CatalogProvider::Llamacpp => "llama.cpp (local)",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mistral" => Some(CatalogProvider::Mistral),
            "openrouter" | "or" => Some(CatalogProvider::OpenRouter),
            "openai" | "openai-compatible" => Some(CatalogProvider::Openai),
            "ollama" => Some(CatalogProvider::Ollama),
            "llamacpp" | "llama.cpp" | "llama-cpp" | "llama-server" => {
                Some(CatalogProvider::Llamacpp)
            }
            _ => None,
        }
    }

    pub fn to_runtime_provider(self) -> Provider {
        match self {
            CatalogProvider::Mistral => Provider::Mistral,
            CatalogProvider::OpenRouter | CatalogProvider::Openai => Provider::Openai,
            CatalogProvider::Ollama => Provider::Ollama,
            CatalogProvider::Llamacpp => Provider::Llamacpp,
        }
    }

    pub fn default_api_url(self) -> &'static str {
        match self {
            CatalogProvider::Mistral => "https://api.mistral.ai/v1/chat/completions",
            CatalogProvider::OpenRouter => "https://openrouter.ai/api/v1/chat/completions",
            CatalogProvider::Openai => "https://api.openai.com/v1/chat/completions",
            CatalogProvider::Ollama => "http://localhost:11434/api/chat",
            CatalogProvider::Llamacpp => "http://127.0.0.1:8080/v1/chat/completions",
        }
    }

    /// Infer the catalog provider from runtime [`Provider`] + optional custom URL.
    pub fn from_config(provider: Provider, api_url: Option<&str>) -> Self {
        match provider {
            Provider::Mistral => CatalogProvider::Mistral,
            Provider::Ollama => CatalogProvider::Ollama,
            Provider::Llamacpp => CatalogProvider::Llamacpp,
            Provider::Openai => {
                if let Some(url) = api_url {
                    let lower = url.to_ascii_lowercase();
                    if lower.contains("openrouter.ai") {
                        return CatalogProvider::OpenRouter;
                    }
                    if lower.contains("127.0.0.1:8080") || lower.contains("localhost:8080") {
                        return CatalogProvider::Llamacpp;
                    }
                }
                CatalogProvider::Openai
            }
        }
    }
}

/// Curated model preset metadata for small/open-weights and coding models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub provider: CatalogProvider,
    /// Native model context window in tokens.
    pub context_window: usize,
    /// Recommended auto-compaction trigger threshold (Stage 1 masks at 75%).
    pub compact_threshold: usize,
    /// Explicit local context size (`num_ctx` / `--ctx-size`) for local runners.
    pub num_ctx: Option<usize>,
    pub supports_tools: bool,
    pub supports_strict_tools: bool,
    pub supports_reasoning: bool,
    pub recommended_light_model: Option<&'static str>,
    pub notes: &'static str,
}

/// Compute a sensible default compaction threshold from a model's context window,
/// keeping small-LLM prompt attention crisp while scaling with larger windows.
pub fn auto_compact_threshold(context_window: usize) -> usize {
    if context_window == 0 {
        return 6_000;
    }
    let scaled = context_window / 4;
    scaled.clamp(4_000, 32_000)
}

/// The name a model has in [`PRESETS`]. Mistral serves its 5 models under two.
fn preset_id(id: &str) -> &str {
    match id {
        "mistral-5-0-nano" => "mistral-5-nano",
        "mistral-5-0-flash" => "mistral-5-flash",
        _ => id,
    }
}

/// Whether a model answers only at its own temperature, making any other an
/// error. Models missing here are found out on their first request.
pub fn has_fixed_temperature(model: &str) -> bool {
    matches!(preset_id(model), "mistral-5-nano" | "mistral-5-flash")
}

/// Approximate published per-million-token USD pricing for a hosted model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricing {
    pub input_per_million_usd: f64,
    pub output_per_million_usd: f64,
    pub cached_input_per_million_usd: Option<f64>,
}

/// Look up approximate USD pricing for a known hosted model.
///
/// Returns `None` for unknown custom models so the UI never displays fabricated
/// numbers. Local providers (`Ollama`, `Llamacpp`) are handled directly by
/// [`estimate_cost_usd`] as `$0.00`.
pub fn pricing_for_model(provider: CatalogProvider, model: &str) -> Option<ModelPricing> {
    if matches!(provider, CatalogProvider::Ollama | CatalogProvider::Llamacpp) {
        return Some(ModelPricing {
            input_per_million_usd: 0.0,
            output_per_million_usd: 0.0,
            cached_input_per_million_usd: Some(0.0),
        });
    }
    let normalized = preset_id(model.trim()).to_ascii_lowercase();
    let p = |input: f64, output: f64, cached: Option<f64>| ModelPricing {
        input_per_million_usd: input,
        output_per_million_usd: output,
        cached_input_per_million_usd: cached,
    };
    match normalized.as_str() {
        // Mistral API & OpenRouter Mistral models
        "mistral-small-latest" | "mistral-small-2503" | "mistralai/mistral-small" => {
            Some(p(0.10, 0.30, None))
        }
        "devstral-small-latest" | "devstral-small-2505" | "mistralai/devstral-small" => {
            Some(p(0.10, 0.30, None))
        }
        "codestral-latest" | "mistralai/codestral-2501" => Some(p(0.30, 0.90, None)),
        "mistral-medium-latest" | "mistral-medium-2505" => Some(p(0.40, 2.00, None)),
        "mistral-large-latest" => Some(p(2.00, 6.00, None)),
        "ministral-8b-2512" | "mistralai/ministral-8b" => Some(p(0.10, 0.10, None)),
        "ministral-3b-2512" | "mistralai/ministral-3b" => Some(p(0.04, 0.04, None)),
        "mistral-5-nano" => Some(p(0.05, 0.20, Some(0.01))),
        "mistral-5-flash" => Some(p(0.15, 0.60, Some(0.03))),
        // OpenRouter & OpenAI popular coding models
        "qwen/qwen3-coder" | "qwen/qwen3-coder-30b-a3b-instruct" => Some(p(0.20, 0.80, None)),
        "deepseek/deepseek-chat-v3-0324" | "deepseek/deepseek-chat" => {
            Some(p(0.27, 1.10, Some(0.07)))
        }
        "deepseek/deepseek-r1" => Some(p(0.55, 2.19, Some(0.14))),
        "openai/gpt-4o-mini" | "gpt-4o-mini" => Some(p(0.15, 0.60, Some(0.075))),
        "openai/gpt-4o" | "gpt-4o" => Some(p(2.50, 10.00, Some(1.25))),
        "openai/gpt-4.1-mini" | "gpt-4.1-mini" => Some(p(0.40, 1.60, Some(0.10))),
        "openai/gpt-4.1-nano" | "gpt-4.1-nano" => Some(p(0.10, 0.40, Some(0.025))),
        "openai/gpt-4.1" | "gpt-4.1" => Some(p(2.00, 8.00, Some(0.50))),
        _ => None,
    }
}

/// Estimate USD cost for a single call or cumulative token counts.
///
/// Returns `Some(0.0)` for local providers (`Ollama`, `Llamacpp`), `Some(usd)`
/// when the model is in [`pricing_for_model`], and `None` for unknown hosted
/// models.
pub fn estimate_cost_usd(
    provider: CatalogProvider,
    model: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) -> Option<f64> {
    if matches!(provider, CatalogProvider::Ollama | CatalogProvider::Llamacpp) {
        return Some(0.0);
    }
    let pricing = pricing_for_model(provider, model)?;
    let cached = cached_tokens.min(prompt_tokens);
    let uncached = prompt_tokens.saturating_sub(cached);
    let cached_rate = pricing
        .cached_input_per_million_usd
        .unwrap_or(pricing.input_per_million_usd);
    let usd = (uncached as f64 * pricing.input_per_million_usd
        + cached as f64 * cached_rate
        + completion_tokens as f64 * pricing.output_per_million_usd)
        / 1_000_000.0;
    Some(usd)
}

/// Format an estimated USD cost compactly for the TUI footer and receipts.
pub fn format_cost_usd(usd: f64) -> String {
    if usd <= 0.0 {
        "$0.00".to_string()
    } else if usd < 0.0001 {
        "<$0.0001".to_string()
    } else if usd < 0.01 {
        format!("${usd:.4}")
    } else if usd < 1.0 {
        format!("${usd:.3}")
    } else {
        format!("${usd:.2}")
    }
}

/// Curated catalog of recommended small and coding models across Mistral,
/// OpenRouter, Ollama, and `llama.cpp`.
pub const PRESETS: &[ModelPreset] = &[
    // --- Mistral ---
    ModelPreset {
        id: "mistral-small-latest",
        label: "Mistral Small",
        provider: CatalogProvider::Mistral,
        context_window: 128_000,
        compact_threshold: 16_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Default fast coding & tool-use model on Mistral",
    },
    ModelPreset {
        id: "devstral-small-latest",
        label: "Devstral Small",
        provider: CatalogProvider::Mistral,
        context_window: 128_000,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Agentic software-engineering tuned small model",
    },
    ModelPreset {
        id: "codestral-latest",
        label: "Codestral",
        provider: CatalogProvider::Mistral,
        context_window: 256_000,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Code-specialized Mistral model with 256k context",
    },
    ModelPreset {
        id: "mistral-medium-latest",
        label: "Mistral Medium",
        provider: CatalogProvider::Mistral,
        context_window: 128_000,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Stronger reasoning for complex multi-file edits",
    },
    ModelPreset {
        id: "ministral-8b-2512",
        label: "Ministral 8B",
        provider: CatalogProvider::Mistral,
        context_window: 128_000,
        compact_threshold: 12_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Ultra-cheap 8B model with native function calling",
    },
    ModelPreset {
        id: "ministral-3b-2512",
        label: "Ministral 3B",
        provider: CatalogProvider::Mistral,
        context_window: 128_000,
        compact_threshold: 8_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Smallest Mistral model with tool calling (default light model)",
    },
    ModelPreset {
        id: "mistral-5-nano",
        label: "Mistral 5 Nano",
        provider: CatalogProvider::Mistral,
        context_window: 1_048_576,
        compact_threshold: 32_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: true,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Cheap open-weights model with 1M context",
    },
    ModelPreset {
        id: "mistral-5-flash",
        label: "Mistral 5 Flash",
        provider: CatalogProvider::Mistral,
        context_window: 1_048_576,
        compact_threshold: 32_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: true,
        recommended_light_model: Some("ministral-3b-2512"),
        notes: "Larger sibling of Mistral 5 Nano with 1M context",
    },
    // --- OpenRouter ---
    ModelPreset {
        id: "qwen/qwen3-coder",
        label: "Qwen3 Coder (OpenRouter)",
        provider: CatalogProvider::OpenRouter,
        context_window: 262_144,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("qwen/qwen3-8b"),
        notes: "Open-weights coding flagship via OpenRouter",
    },
    ModelPreset {
        id: "mistralai/devstral-small",
        label: "Devstral Small (OpenRouter)",
        provider: CatalogProvider::OpenRouter,
        context_window: 131_072,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: Some("mistralai/ministral-8b"),
        notes: "Agentic coding model routed via OpenRouter",
    },
    ModelPreset {
        id: "deepseek/deepseek-chat-v3-0324",
        label: "DeepSeek V3 (OpenRouter)",
        provider: CatalogProvider::OpenRouter,
        context_window: 163_840,
        compact_threshold: 24_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: Some("mistralai/ministral-8b"),
        notes: "Low-cost strong general & coding model",
    },
    ModelPreset {
        id: "deepseek/deepseek-r1",
        label: "DeepSeek R1 (OpenRouter)",
        provider: CatalogProvider::OpenRouter,
        context_window: 163_840,
        compact_threshold: 20_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: true,
        recommended_light_model: Some("deepseek/deepseek-chat-v3-0324"),
        notes: "Reasoning-capable open-weights model",
    },
    ModelPreset {
        id: "openai/gpt-4o-mini",
        label: "GPT-4o Mini (OpenRouter)",
        provider: CatalogProvider::OpenRouter,
        context_window: 128_000,
        compact_threshold: 16_000,
        num_ctx: None,
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Fast strict-schema baseline via OpenRouter",
    },
    // --- Ollama (local) ---
    ModelPreset {
        id: "qwen2.5-coder:7b",
        label: "Qwen2.5-Coder 7B (Ollama)",
        provider: CatalogProvider::Ollama,
        context_window: 32_768,
        compact_threshold: 8_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: Some("qwen2.5-coder:3b"),
        notes: "Compact local coding model; recommends 16k num_ctx",
    },
    ModelPreset {
        id: "qwen2.5-coder:14b",
        label: "Qwen2.5-Coder 14B (Ollama)",
        provider: CatalogProvider::Ollama,
        context_window: 32_768,
        compact_threshold: 10_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: Some("qwen2.5-coder:7b"),
        notes: "Stronger local coding model for 12-16 GB VRAM",
    },
    ModelPreset {
        id: "qwen3:8b",
        label: "Qwen3 8B (Ollama)",
        provider: CatalogProvider::Ollama,
        context_window: 32_768,
        compact_threshold: 10_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: true,
        recommended_light_model: Some("qwen3:4b"),
        notes: "Local hybrid-reasoning & tool-calling model",
    },
    ModelPreset {
        id: "devstral:24b",
        label: "Devstral 24B (Ollama)",
        provider: CatalogProvider::Ollama,
        context_window: 131_072,
        compact_threshold: 16_000,
        num_ctx: Some(32_768),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: Some("qwen2.5-coder:7b"),
        notes: "Local SWE-focused model for 24 GB VRAM workstations",
    },
    ModelPreset {
        id: "llama3.2:3b",
        label: "Llama 3.2 3B (Ollama)",
        provider: CatalogProvider::Ollama,
        context_window: 131_072,
        compact_threshold: 6_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Lightweight local CPU/laptop-friendly model",
    },
    // --- llama.cpp (`llama-server`) ---
    ModelPreset {
        id: "qwen2.5-coder-7b-instruct",
        label: "Qwen2.5-Coder 7B (llama.cpp)",
        provider: CatalogProvider::Llamacpp,
        context_window: 32_768,
        compact_threshold: 8_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Launch llama-server with --jinja --ctx-size 16384",
    },
    ModelPreset {
        id: "qwen3-8b",
        label: "Qwen3 8B (llama.cpp)",
        provider: CatalogProvider::Llamacpp,
        context_window: 32_768,
        compact_threshold: 10_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: true,
        recommended_light_model: None,
        notes: "Reasoning + tool calling via llama-server --jinja",
    },
    ModelPreset {
        id: "devstral-small-2505",
        label: "Devstral Small (llama.cpp)",
        provider: CatalogProvider::Llamacpp,
        context_window: 131_072,
        compact_threshold: 16_000,
        num_ctx: Some(32_768),
        supports_tools: true,
        supports_strict_tools: true,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Agentic coding GGUF with --jinja --ctx-size 32768",
    },
    ModelPreset {
        id: "gemma-3-12b-it",
        label: "Gemma 3 12B (llama.cpp)",
        provider: CatalogProvider::Llamacpp,
        context_window: 131_072,
        compact_threshold: 10_000,
        num_ctx: Some(16_384),
        supports_tools: true,
        supports_strict_tools: false,
        supports_reasoning: false,
        recommended_light_model: None,
        notes: "Balanced local 12B model via llama-server",
    },
];

/// Look up a preset by exact (case-insensitive) model ID, optionally scoped by
/// `<provider>:<id>`.
pub fn find_preset(spec: &str) -> Option<&'static ModelPreset> {
    let trimmed = spec.trim();
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        if let Some(provider) = CatalogProvider::parse(prefix) {
            return find_preset_for_provider(provider, rest);
        }
    }
    PRESETS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(preset_id(trimmed)))
}

/// Look up a preset for a specific provider.
pub fn find_preset_for_provider(
    provider: CatalogProvider,
    id: &str,
) -> Option<&'static ModelPreset> {
    let trimmed = id.trim();
    PRESETS
        .iter()
        .find(|p| p.provider == provider && p.id.eq_ignore_ascii_case(preset_id(trimmed)))
}

/// Return all curated presets for a given provider family.
pub fn presets_for_provider(provider: CatalogProvider) -> Vec<&'static ModelPreset> {
    PRESETS.iter().filter(|p| p.provider == provider).collect()
}

/// Target model configuration resolved for `/model <spec>` hot-swap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelTarget {
    pub provider: Provider,
    pub catalog_provider: CatalogProvider,
    pub model: String,
    /// `Some(url)` updates `Config.api_url`; `None` clears custom URL (uses provider default).
    pub api_url: Option<String>,
    pub light_model: Option<String>,
    pub compact_threshold: Option<usize>,
    pub num_ctx: Option<usize>,
    pub preset: Option<&'static ModelPreset>,
    /// Optional named endpoint from `[endpoints.<name>]` in `config.toml`
    /// (used for `auth.json["endpoint.<name>"]` lookup and SSH tunnel setup).
    pub endpoint_name: Option<String>,
}

/// Resolve a `/model <spec>` argument into a concrete [`ModelTarget`].
///
/// Accepts either `<provider>:<model>` (e.g. `ollama:qwen2.5-coder:7b`,
/// `openrouter:qwen/qwen3-coder`, `llamacpp:qwen3-8b`) or a bare `<model>` ID.
pub fn resolve_model_target(
    spec: &str,
    current_provider: Provider,
    current_api_url: Option<&str>,
) -> Result<ModelTarget> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Model name cannot be empty");
    }

    let current_catalog = CatalogProvider::from_config(current_provider, current_api_url);

    // Check for explicit `<provider>:<model>` prefix (careful: Ollama models
    // like `qwen2.5-coder:7b` contain a colon where the prefix is NOT a provider).
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        if let Some(target_cp) = CatalogProvider::parse(prefix) {
            let model_id = rest.trim();
            if model_id.is_empty() {
                anyhow::bail!("Missing model name after '{prefix}:'");
            }
            let preset = find_preset_for_provider(target_cp, model_id);
            let api_url = if target_cp == current_catalog {
                current_api_url.map(str::to_string)
            } else {
                default_override_url(target_cp)
            };
            return Ok(ModelTarget {
                provider: target_cp.to_runtime_provider(),
                catalog_provider: target_cp,
                model: preset.map(|p| p.id.to_string()).unwrap_or_else(|| model_id.to_string()),
                api_url,
                light_model: preset.and_then(|p| p.recommended_light_model.map(str::to_string)),
                compact_threshold: preset.map(|p| p.compact_threshold),
                num_ctx: preset.and_then(|p| p.num_ctx),
                preset,
                endpoint_name: None,
            });
        }
    }

    // Prefer a preset matching the current provider first.
    if let Some(preset) = find_preset_for_provider(current_catalog, trimmed) {
        return Ok(ModelTarget {
            provider: preset.provider.to_runtime_provider(),
            catalog_provider: preset.provider,
            model: preset.id.to_string(),
            api_url: current_api_url.map(str::to_string),
            light_model: preset.recommended_light_model.map(str::to_string),
            compact_threshold: Some(preset.compact_threshold),
            num_ctx: preset.num_ctx,
            preset: Some(preset),
            endpoint_name: None,
        });
    }

    // Otherwise check presets across all providers (cross-provider hot-swap).
    if let Some(preset) = find_preset(trimmed) {
        let api_url = if preset.provider == current_catalog {
            current_api_url.map(str::to_string)
        } else {
            default_override_url(preset.provider)
        };
        return Ok(ModelTarget {
            provider: preset.provider.to_runtime_provider(),
            catalog_provider: preset.provider,
            model: preset.id.to_string(),
            api_url,
            light_model: preset.recommended_light_model.map(str::to_string),
            compact_threshold: Some(preset.compact_threshold),
            num_ctx: preset.num_ctx,
            preset: Some(preset),
            endpoint_name: None,
        });
    }

    // Fallback: custom or live-discovered model on the current provider.
    Ok(ModelTarget {
        provider: current_provider,
        catalog_provider: current_catalog,
        model: trimmed.to_string(),
        api_url: current_api_url.map(str::to_string),
        light_model: None,
        compact_threshold: None,
        num_ctx: None,
        preset: None,
        endpoint_name: None,
    })
}

fn default_override_url(cp: CatalogProvider) -> Option<String> {
    match cp {
        CatalogProvider::OpenRouter => Some(cp.default_api_url().to_string()),
        CatalogProvider::Mistral
        | CatalogProvider::Openai
        | CatalogProvider::Ollama
        | CatalogProvider::Llamacpp => None,
    }
}

/// Model metadata discovered live from an API endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub id: String,
    pub owned_by: Option<String>,
    pub context_window: Option<usize>,
    pub size_bytes: Option<u64>,
}

/// Compute the live model-discovery endpoint URL for a provider and optional
/// custom chat endpoint (`--api-url`).
pub fn models_endpoint_for(provider: Provider, api_url: Option<&str>) -> String {
    match provider {
        Provider::Ollama => {
            let base = api_url.unwrap_or("http://localhost:11434/api/chat");
            format!("{}/api/tags", crate::local::ollama_base_url(base))
        }
        Provider::Mistral | Provider::Openai | Provider::Llamacpp => {
            let default_url = match provider {
                Provider::Mistral => "https://api.mistral.ai/v1/chat/completions",
                Provider::Openai => "https://api.openai.com/v1/chat/completions",
                Provider::Llamacpp => "http://127.0.0.1:8080/v1/chat/completions",
                Provider::Ollama => unreachable!(),
            };
            let base = api_url.unwrap_or(default_url).trim().trim_end_matches('/');
            if let Some(prefix) = base.strip_suffix("/chat/completions") {
                return format!("{prefix}/models");
            }
            if let Some(prefix) = base.strip_suffix("/completions") {
                return format!("{prefix}/models");
            }
            if base.ends_with("/models") {
                return base.to_string();
            }
            if base.ends_with("/v1") {
                return format!("{base}/models");
            }
            format!("{base}/v1/models")
        }
    }
}

/// Query the active provider's live model catalog (`GET /v1/models` or Ollama
/// `GET /api/tags`).
pub async fn discover_models(config: &Config) -> Result<Vec<DiscoveredModel>> {
    let endpoint = models_endpoint_for(config.provider, config.api_url.as_deref());
    let headers = config.get_headers();
    let timeout = config.timeout.clamp(1, 10);
    discover_models_at(
        config.provider,
        &endpoint,
        &headers,
        config.api_key.as_deref(),
        timeout,
    )
    .await
}

pub(crate) async fn discover_models_at(
    provider: Provider,
    endpoint: &str,
    headers: &[(String, String)],
    explicit_key: Option<&str>,
    timeout_secs: u64,
) -> Result<Vec<DiscoveredModel>> {
    let client = Client::builder()
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .build()
        .context("Failed to build HTTP client for model discovery")?;

    let mut req = client.get(endpoint);
    for (k, v) in headers {
        if !k.eq_ignore_ascii_case("content-type") {
            req = req.header(k, v);
        }
    }

    let safe_url = redact_url_for_debug(endpoint);
    let resp = req.send().await.map_err(|e| {
        let msg = redact(&e.to_string(), explicit_key);
        anyhow::anyhow!("Failed to query models from {safe_url}: {msg}")
    })?;

    let status = resp.status();
    let body = resp.text().await.map_err(|e| {
        let msg = redact(&e.to_string(), explicit_key);
        anyhow::anyhow!("Failed to read model list from {safe_url}: {msg}")
    })?;

    if !status.is_success() {
        let safe_body = redact(&body, explicit_key);
        let snippet: String = safe_body.chars().take(200).collect();
        anyhow::bail!("Model discovery at {safe_url} returned {status}: {snippet}");
    }

    let json: Value = serde_json::from_str(&body)
        .with_context(|| format!("Invalid JSON returned by {safe_url}"))?;

    Ok(parse_discovered_models(provider, &json))
}

pub(crate) fn parse_discovered_models(provider: Provider, json: &Value) -> Vec<DiscoveredModel> {
    let mut models = Vec::new();
    match provider {
        Provider::Ollama => {
            if let Some(arr) = json.get("models").and_then(|v| v.as_array()) {
                for item in arr {
                    let Some(id) = item
                        .get("name")
                        .or_else(|| item.get("model"))
                        .and_then(|v| v.as_str())
                    else {
                        continue;
                    };
                    models.push(DiscoveredModel {
                        id: id.to_string(),
                        owned_by: item
                            .get("details")
                            .and_then(|d| d.get("family"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        context_window: None,
                        size_bytes: item.get("size").and_then(|v| v.as_u64()),
                    });
                }
            }
        }
        Provider::Mistral | Provider::Openai | Provider::Llamacpp => {
            let entries = json
                .get("data")
                .and_then(|v| v.as_array())
                .or_else(|| json.get("models").and_then(|v| v.as_array()));
            if let Some(arr) = entries {
                for item in arr {
                    let Some(id) = item
                        .get("id")
                        .or_else(|| item.get("name"))
                        .and_then(|v| v.as_str())
                    else {
                        continue;
                    };
                    let ctx = [
                        "context_length",
                        "max_model_len",
                        "max_context_length",
                        "context_window",
                    ]
                    .iter()
                    .find_map(|key| {
                        item.get(*key)
                            .and_then(|v| v.as_u64())
                            .filter(|&n| n > 0)
                            .map(|n| n as usize)
                    });
                    models.push(DiscoveredModel {
                        id: id.to_string(),
                        owned_by: item
                            .get("owned_by")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        context_window: ctx,
                        size_bytes: None,
                    });
                }
            }
        }
    }
    models.sort_by(|a, b| a.id.cmp(&b.id));
    models
}

/// Format all curated presets grouped by provider (for `/model list`).
pub fn format_presets_table(active_provider: CatalogProvider, active_model: &str) -> String {
    let mut out = String::new();
    for provider in [
        CatalogProvider::Mistral,
        CatalogProvider::OpenRouter,
        CatalogProvider::Ollama,
        CatalogProvider::Llamacpp,
    ] {
        let presets = presets_for_provider(provider);
        if presets.is_empty() {
            continue;
        }
        let _ = writeln!(out, "{}:", provider.display_name());
        for p in presets {
            let marker = if p.provider == active_provider && p.id == active_model {
                "*"
            } else {
                " "
            };
            let mut flags = Vec::new();
            if p.supports_strict_tools {
                flags.push("strict");
            }
            if p.supports_reasoning {
                flags.push("reasoning");
            }
            if let Some(nc) = p.num_ctx {
                flags.push(match nc {
                    16_384 => "num_ctx=16k",
                    32_768 => "num_ctx=32k",
                    _ => "num_ctx",
                });
            }
            let flag_str = if flags.is_empty() {
                String::new()
            } else {
                format!(" [{}]", flags.join(", "))
            };
            let _ = writeln!(
                out,
                " {marker} {:<32} ctx {:>4}k  compact {:>2}k{flag_str}",
                p.id,
                p.context_window / 1000,
                p.compact_threshold / 1000
            );
        }
    }
    out.push_str("\nSwitch with: /model <id> or /model <provider>:<id>  (discover live: /model discover)");
    out
}

/// Format live discovered models cleanly.
pub fn format_discovered_models(endpoint: &str, models: &[DiscoveredModel], active_model: &str) -> String {
    let mut out = String::new();
    let safe = redact_url_for_debug(endpoint);
    if models.is_empty() {
        let _ = write!(out, "No models reported by {safe}.");
        return out;
    }
    let _ = writeln!(out, "Discovered {} model(s) from {safe}:", models.len());
    const MAX_DISPLAY: usize = 40;
    for m in models.iter().take(MAX_DISPLAY) {
        let marker = if m.id == active_model { "*" } else { " " };
        let mut meta = Vec::new();
        if let Some(ctx) = m.context_window {
            meta.push(format!("ctx {}k", ctx / 1000));
        }
        if let Some(bytes) = m.size_bytes {
            meta.push(format!("{:.1} GB", bytes as f64 / 1_000_000_000.0));
        }
        if let Some(ref owner) = m.owned_by {
            meta.push(owner.clone());
        }
        if meta.is_empty() {
            let _ = writeln!(out, " {marker} {}", m.id);
        } else {
            let _ = writeln!(out, " {marker} {:<36} ({})", m.id, meta.join(", "));
        }
    }
    if models.len() > MAX_DISPLAY {
        let _ = writeln!(out, "  ... and {} more", models.len() - MAX_DISPLAY);
    }
    out.push_str("Switch with: /model <id>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn curated_catalog_covers_all_four_provider_families() {
        assert!(!presets_for_provider(CatalogProvider::Mistral).is_empty());
        assert!(!presets_for_provider(CatalogProvider::OpenRouter).is_empty());
        assert!(!presets_for_provider(CatalogProvider::Ollama).is_empty());
        assert!(!presets_for_provider(CatalogProvider::Llamacpp).is_empty());

        for preset in PRESETS {
            assert!(preset.context_window >= 8_000);
            assert!(preset.compact_threshold >= 4_000);
            assert!(preset.compact_threshold < preset.context_window);
            if matches!(
                preset.provider,
                CatalogProvider::Ollama | CatalogProvider::Llamacpp
            ) {
                assert!(
                    preset.num_ctx.is_some(),
                    "local preset {} must define num_ctx",
                    preset.id
                );
            }
        }
    }

    #[test]
    fn mistral_5_models_have_presets_under_both_of_their_names() {
        for id in ["mistral-5-nano", "mistral-5-0-nano", "mistral-5-flash", "mistral-5-0-flash"] {
            let preset = find_preset_for_provider(CatalogProvider::Mistral, id)
                .unwrap_or_else(|| panic!("no preset for {id}"));
            assert_eq!(preset.context_window, 1_048_576);
            assert_eq!(preset.compact_threshold, auto_compact_threshold(preset.context_window));
            let target = resolve_model_target(id, Provider::Mistral, None).unwrap();
            assert_eq!(target.model, preset.id);
            assert_eq!(target.compact_threshold, Some(32_000));
        }
    }

    #[test]
    fn auto_compact_threshold_scales_and_clamps() {
        assert_eq!(auto_compact_threshold(0), 6_000);
        assert_eq!(auto_compact_threshold(8_192), 4_000);
        assert_eq!(auto_compact_threshold(32_768), 8_192);
        assert_eq!(auto_compact_threshold(256_000), 32_000);
    }

    #[test]
    fn resolve_model_target_handles_presets_cross_provider_and_ollama_tags() {
        // Ollama model with tag colon is NOT mistaken for a provider prefix.
        let t = resolve_model_target("qwen2.5-coder:7b", Provider::Mistral, None).unwrap();
        assert_eq!(t.provider, Provider::Ollama);
        assert_eq!(t.catalog_provider, CatalogProvider::Ollama);
        assert_eq!(t.model, "qwen2.5-coder:7b");
        assert_eq!(t.num_ctx, Some(16_384));
        assert_eq!(t.compact_threshold, Some(8_000));
        assert_eq!(t.light_model.as_deref(), Some("qwen2.5-coder:3b"));

        // Explicit `<provider>:<model>` prefix for OpenRouter sets OpenRouter api_url.
        let or = resolve_model_target("openrouter:qwen/qwen3-coder", Provider::Mistral, None)
            .unwrap();
        assert_eq!(or.provider, Provider::Openai);
        assert_eq!(or.catalog_provider, CatalogProvider::OpenRouter);
        assert_eq!(
            or.api_url.as_deref(),
            Some("https://openrouter.ai/api/v1/chat/completions")
        );

        // Explicit `ollama:<model:tag>` works with two colons.
        let ol = resolve_model_target("ollama:custom-model:14b", Provider::Mistral, None).unwrap();
        assert_eq!(ol.provider, Provider::Ollama);
        assert_eq!(ol.model, "custom-model:14b");
        assert!(ol.preset.is_none());

        // Unknown bare model stays on current provider and api_url.
        let custom = resolve_model_target(
            "my-finetune-v2",
            Provider::Openai,
            Some("http://localhost:9000/v1/chat/completions"),
        )
        .unwrap();
        assert_eq!(custom.provider, Provider::Openai);
        assert_eq!(custom.model, "my-finetune-v2");
        assert_eq!(
            custom.api_url.as_deref(),
            Some("http://localhost:9000/v1/chat/completions")
        );
    }

    #[test]
    fn models_endpoint_derivation_handles_all_providers() {
        assert_eq!(
            models_endpoint_for(Provider::Mistral, None),
            "https://api.mistral.ai/v1/models"
        );
        assert_eq!(
            models_endpoint_for(
                Provider::Openai,
                Some("https://openrouter.ai/api/v1/chat/completions")
            ),
            "https://openrouter.ai/api/v1/models"
        );
        assert_eq!(
            models_endpoint_for(
                Provider::Ollama,
                Some("http://127.0.0.1:11434/api/chat")
            ),
            "http://127.0.0.1:11434/api/tags"
        );
        assert_eq!(
            models_endpoint_for(
                Provider::Ollama,
                Some("  http://gpu:11434/v1/  ")
            ),
            "http://gpu:11434/api/tags"
        );
        assert_eq!(
            models_endpoint_for(
                Provider::Ollama,
                Some("http://gpu:11434/v1/models")
            ),
            "http://gpu:11434/api/tags"
        );
        assert_eq!(
            models_endpoint_for(
                Provider::Ollama,
                Some("http://gpu:11434/api/show")
            ),
            "http://gpu:11434/api/tags"
        );
        assert_eq!(
            models_endpoint_for(Provider::Ollama, None),
            "http://localhost:11434/api/tags"
        );
        assert_eq!(
            models_endpoint_for(Provider::Llamacpp, None),
            "http://127.0.0.1:8080/v1/models"
        );
        assert_eq!(
            models_endpoint_for(Provider::Llamacpp, Some("http://127.0.0.1:9090/v1")),
            "http://127.0.0.1:9090/v1/models"
        );
    }

    #[tokio::test]
    async fn discover_models_parses_openai_and_ollama_responses() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": "devstral-small-latest", "owned_by": "mistralai", "max_context_length": 128000},
                    {"id": "codestral-latest", "owned_by": "mistralai", "max_context_length": 256000}
                ]
            })))
            .mount(&server)
            .await;

        let openai_models = discover_models_at(
            Provider::Mistral,
            &format!("{}/v1/models", server.uri()),
            &[],
            None,
            5,
        )
        .await
        .unwrap();
        assert_eq!(openai_models.len(), 2);
        assert_eq!(openai_models[0].id, "codestral-latest");
        assert_eq!(openai_models[0].context_window, Some(256_000));
        assert_eq!(openai_models[1].id, "devstral-small-latest");

        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    {"name": "qwen2.5-coder:7b", "size": 4_700_000_000u64, "details": {"family": "qwen2"}}
                ]
            })))
            .mount(&server)
            .await;

        let ollama_models = discover_models_at(
            Provider::Ollama,
            &format!("{}/api/tags", server.uri()),
            &[],
            None,
            5,
        )
        .await
        .unwrap();
        assert_eq!(ollama_models.len(), 1);
        assert_eq!(ollama_models[0].id, "qwen2.5-coder:7b");
        assert_eq!(ollama_models[0].size_bytes, Some(4_700_000_000));
    }

    #[test]
    fn parse_discovered_models_ignores_zero_context_length() {
        let json = serde_json::json!({
            "data": [
                { "id": "zero-ctx", "context_length": 0 },
                { "id": "zero-max-len", "max_model_len": 0 },
                { "id": "fallback-nonzero", "context_length": 0, "max_model_len": 32768 },
                { "id": "valid-ctx", "context_length": 65536 }
            ]
        });
        let models = parse_discovered_models(Provider::Openai, &json);
        let by_id = |id: &str| models.iter().find(|m| m.id == id).unwrap();
        assert_eq!(by_id("zero-ctx").context_window, None);
        assert_eq!(by_id("zero-max-len").context_window, None);
        assert_eq!(by_id("fallback-nonzero").context_window, Some(32_768));
        assert_eq!(by_id("valid-ctx").context_window, Some(65_536));
    }

    #[test]
    fn estimate_cost_usd_handles_hosted_cached_local_and_unknown_models() {
        // Mistral Small: $0.10 / 1M in, $0.30 / 1M out
        let cost = estimate_cost_usd(
            CatalogProvider::Mistral,
            "mistral-small-latest",
            1_000_000,
            0,
            1_000_000,
        )
        .unwrap();
        assert!((cost - 0.40).abs() < 1e-9, "got {cost}");

        // Cached input discount on mistral-5-nano ($0.05 in, $0.01 cached, $0.20 out)
        let cached_cost = estimate_cost_usd(
            CatalogProvider::Mistral,
            "mistral-5-0-nano",
            1_000_000,
            800_000,
            500_000,
        )
        .unwrap();
        // 0.2M * 0.05 + 0.8M * 0.01 + 0.5M * 0.20 = 0.01 + 0.008 + 0.10 = 0.118
        assert!((cached_cost - 0.118).abs() < 1e-9, "got {cached_cost}");

        // Local models always cost $0.00
        assert_eq!(
            estimate_cost_usd(CatalogProvider::Ollama, "any-local", 50_000, 0, 5_000),
            Some(0.0)
        );
        assert_eq!(
            estimate_cost_usd(CatalogProvider::Llamacpp, "custom.gguf", 50_000, 0, 5_000),
            Some(0.0)
        );

        // Unknown hosted models return None (no fabricated pricing)
        assert_eq!(
            estimate_cost_usd(CatalogProvider::Openai, "mystery-model-9000", 10_000, 0, 1_000),
            None
        );

        assert_eq!(format_cost_usd(0.0), "$0.00");
        assert_eq!(format_cost_usd(0.00001), "<$0.0001");
        assert_eq!(format_cost_usd(0.0042), "$0.0042");
        assert_eq!(format_cost_usd(0.125), "$0.125");
        assert_eq!(format_cost_usd(2.5), "$2.50");
    }
}
