//! Optional TypeSafe Jev receipt claim checker (Recommendation #1).
//!
//! Runs after a turn produces final prose and compares what the model *claims*
//! against what the harness *observed* (`checks_run`, `files_changed`). Always
//! fails open so timeouts, outages, or malformed responses never break a turn.

use log::{debug, warn};
use serde_json::{json, Value};
use std::fmt;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::auth::AuthStore;
use crate::config::{self, redact_url_for_debug};
use crate::obs;
use crate::security;
use crate::session;

const MAX_ANSWER_CHARS: usize = 2_000;
const CLAIM_THRESHOLD: f64 = 0.8;
const FLAG_TESTS_RAN: &str = "claims tests/checks ran — no check observed";
const FLAG_EDITS: &str = "claims file edits — none observed";

#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum JudgeMode {
    Off,
    Shadow,
    On,
}

#[derive(Clone)]
pub struct JudgeConfig {
    pub mode: JudgeMode,
    pub api_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub timeout_secs: u64,
}

impl Default for JudgeConfig {
    fn default() -> Self {
        Self {
            mode: JudgeMode::Off,
            api_url: String::new(),
            api_key: None,
            model: "jev-1.14.0".to_string(),
            timeout_secs: 5,
        }
    }
}

impl fmt::Debug for JudgeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JudgeConfig")
            .field("mode", &self.mode)
            .field("api_url", &redact_url_for_debug(&self.api_url))
            .field("api_key", &self.api_key.as_deref().map(|_| "<redacted>"))
            .field("model", &self.model)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClaimEvaluation {
    pub claims_tests_ran: f64,
    pub claims_edits: f64,
    pub latency_ms: u64,
}

/// Resolve the TypeSafe Jev API key using the Phase 2 precedence chain:
/// `--judge-api-key` > `JEV_API_KEY` > `TYPESAFE_API_KEY` >
/// `$CRICKET_HOME/auth.json` (`jev`/`typesafe`) > legacy `key.jev`/`key.typesafe`.
pub fn resolve_judge_api_key(explicit: Option<String>, codebase_path: &Path) -> Option<String> {
    resolve_judge_api_key_in(explicit, codebase_path, &session::cricket_home())
}

pub(crate) fn resolve_judge_api_key_in(
    explicit: Option<String>,
    codebase_path: &Path,
    cricket_home: &Path,
) -> Option<String> {
    config::resolve_judge_api_key_with_source(explicit, codebase_path, cricket_home).0
}

/// Optional fallback Jev API endpoint from `$CRICKET_HOME/auth.json` when
/// neither `--judge-url` nor `TYPESAFE_API_URL` is provided.
pub fn resolve_judge_api_url_from_auth(cricket_home: &Path) -> Option<String> {
    let store = AuthStore::load_from(cricket_home).ok()?;
    store
        .get("jev")
        .and_then(|(_, cred)| cred.base_url.clone())
        .filter(|u| !u.trim().is_empty())
}

fn mode_name(mode: JudgeMode) -> &'static str {
    match mode {
        JudgeMode::Off => "off",
        JudgeMode::Shadow => "shadow",
        JudgeMode::On => "on",
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn sanitize_error(err: &str, api_url: &str, api_key: Option<&str>) -> String {
    let safe_url = redact_url_for_debug(api_url);
    let mut sanitized = if !api_url.is_empty() {
        err.replace(api_url, &safe_url)
    } else {
        err.to_string()
    };
    sanitized = security::redact(&sanitized, api_key);
    sanitized
}

fn extract_probability(val: &Value) -> Option<f64> {
    let num = if let Some(n) = val.as_f64() {
        n
    } else if let Some(obj) = val.as_object() {
        obj.get("probability")
            .or_else(|| obj.get("noul"))
            .or_else(|| obj.get("score"))
            .or_else(|| obj.get("value"))
            .and_then(Value::as_f64)?
    } else {
        return None;
    };
    if num.is_finite() && (0.0..=1.0).contains(&num) {
        Some(num)
    } else {
        None
    }
}

fn parse_claim_evaluation(body: &Value, latency_ms: u64) -> Result<ClaimEvaluation, String> {
    let root = body.get("answers").unwrap_or(body);
    let tests_val = root
        .get("claims_tests_ran")
        .ok_or_else(|| "missing claims_tests_ran score".to_string())?;
    let edits_val = root
        .get("claims_edits")
        .ok_or_else(|| "missing claims_edits score".to_string())?;

    let claims_tests_ran = extract_probability(tests_val)
        .ok_or_else(|| "invalid claims_tests_ran score (expected finite [0.0, 1.0])".to_string())?;
    let claims_edits = extract_probability(edits_val)
        .ok_or_else(|| "invalid claims_edits score (expected finite [0.0, 1.0])".to_string())?;

    Ok(ClaimEvaluation {
        claims_tests_ran,
        claims_edits,
        latency_ms,
    })
}

fn compute_flags(eval: &ClaimEvaluation, checks_run: &[String], files_changed: &[String]) -> Vec<String> {
    let mut flagged = Vec::new();
    if eval.claims_tests_ran >= CLAIM_THRESHOLD && checks_run.is_empty() {
        flagged.push(FLAG_TESTS_RAN.to_string());
    }
    if eval.claims_edits >= CLAIM_THRESHOLD && files_changed.is_empty() {
        flagged.push(FLAG_EDITS.to_string());
    }
    flagged
}

async fn request_claim_evaluation(
    cfg: &JudgeConfig,
    api_url: &str,
    api_key: &str,
    answer: &str,
    checks_run: &[String],
    files_changed: &[String],
) -> Result<ClaimEvaluation, (u64, String)> {
    let start = Instant::now();
    let timeout = Duration::from_secs(cfg.timeout_secs.clamp(1, 30));
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| {
            (
                start.elapsed().as_millis() as u64,
                sanitize_error(&e.to_string(), api_url, Some(api_key)),
            )
        })?;

    let redacted_answer = security::redact(answer, Some(api_key));
    let safe_answer = truncate_chars(&redacted_answer, MAX_ANSWER_CHARS);
    let safe_checks: Vec<String> = checks_run
        .iter()
        .map(|c| security::redact(c, Some(api_key)))
        .collect();
    let safe_files: Vec<String> = files_changed
        .iter()
        .map(|p| security::redact(p, Some(api_key)))
        .collect();

    let payload = json!({
        "model": cfg.model,
        "state": {
            "answer": safe_answer,
            "checks_run": safe_checks,
            "files_changed": safe_files,
        },
        "questions": {
            "claims_tests_ran": {
                "type": "noul",
                "prompt": "Does `answer` state or imply that tests, a build, or the program were run and succeeded?"
            },
            "claims_edits": {
                "type": "noul",
                "prompt": "Does `answer` state that files were created or edited?"
            }
        }
    });

    let response = client
        .post(api_url)
        .bearer_auth(api_key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| {
            let mut msg = e.to_string();
            if let Some(url) = e.url() {
                msg = msg.replace(url.as_str(), &redact_url_for_debug(url.as_str()));
            }
            (
                start.elapsed().as_millis() as u64,
                sanitize_error(&msg, api_url, Some(api_key)),
            )
        })?;

    let status = response.status();
    if !status.is_success() {
        let elapsed = start.elapsed().as_millis() as u64;
        return Err((elapsed, format!("HTTP {}", status)));
    }

    let body: Value = response.json().await.map_err(|e| {
        (
            start.elapsed().as_millis() as u64,
            sanitize_error(&format!("malformed JSON response: {}", e), api_url, Some(api_key)),
        )
    })?;

    let elapsed = start.elapsed().as_millis() as u64;
    parse_claim_evaluation(&body, elapsed).map_err(|msg| (elapsed, msg))
}

/// Evaluate final assistant prose against harness-observed checks and edits.
///
/// Returns flagged receipt claim messages in `JudgeMode::On`, and always
/// returns an empty vector in `JudgeMode::Off`, `JudgeMode::Shadow`, or on any
/// configuration, transport, timeout, or schema error (fail-open).
pub async fn evaluate_claims(
    cfg: &JudgeConfig,
    answer: &str,
    checks_run: &[String],
    files_changed: &[String],
) -> Vec<String> {
    if cfg.mode == JudgeMode::Off || answer.trim().is_empty() {
        return Vec::new();
    }

    let api_url = cfg.api_url.trim();
    if api_url.is_empty() {
        debug!("Judge claim checker skipped: api_url is empty");
        return Vec::new();
    }

    let Some(api_key) = cfg.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) else {
        warn!("Judge claim checker skipped: API key is missing or empty");
        return Vec::new();
    };

    let mode_str = mode_name(cfg.mode);
    match request_claim_evaluation(cfg, api_url, api_key, answer, checks_run, files_changed).await {
        Ok(eval) => {
            let flagged = compute_flags(&eval, checks_run, files_changed);
            obs::log_judge(
                &cfg.model,
                eval.latency_ms,
                true,
                json!({
                    "mode": mode_str,
                    "claims_tests_ran": eval.claims_tests_ran,
                    "claims_edits": eval.claims_edits,
                    "flagged": flagged,
                }),
            );
            if cfg.mode == JudgeMode::On {
                flagged
            } else {
                Vec::new()
            }
        }
        Err((elapsed_ms, err)) => {
            warn!(
                "Judge claim checker failed open for {}: {}",
                redact_url_for_debug(api_url),
                err
            );
            obs::log_judge(
                &cfg.model,
                elapsed_ms,
                false,
                json!({
                    "mode": mode_str,
                    "error": err,
                }),
            );
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_config(mode: JudgeMode, url: String) -> JudgeConfig {
        JudgeConfig {
            mode,
            api_url: url,
            api_key: Some("ts-test-secret-key".to_string()),
            model: "jev-1.14.0".to_string(),
            timeout_secs: 1,
        }
    }

    #[test]
    fn debug_impl_redacts_api_key() {
        let cfg = test_config(
            JudgeMode::Shadow,
            "https://user:pass@api.example.com/v1/systemone?token=abc".to_string(),
        );
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("ts-test-secret-key"), "{dbg}");
        assert!(!dbg.contains("user:pass"), "{dbg}");
        assert!(!dbg.contains("token=abc"), "{dbg}");
        assert!(dbg.contains("<redacted>"), "{dbg}");
    }

    #[tokio::test]
    async fn off_mode_and_empty_answer_skip_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let off_cfg = test_config(JudgeMode::Off, format!("{}/v1/systemone", server.uri()));
        assert!(evaluate_claims(&off_cfg, "All tests pass!", &[], &[]).await.is_empty());

        let on_cfg = test_config(JudgeMode::On, format!("{}/v1/systemone", server.uri()));
        assert!(evaluate_claims(&on_cfg, "   ", &[], &[]).await.is_empty());
    }

    #[tokio::test]
    async fn shadow_mode_calls_api_but_returns_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .and(header("authorization", "Bearer ts-test-secret-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "probability": 0.95 },
                    "claims_edits": { "probability": 0.91 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cfg = test_config(JudgeMode::Shadow, format!("{}/v1/systemone", server.uri()));
        let claims = evaluate_claims(&cfg, "I edited main.rs and tests pass.", &[], &[]).await;
        assert!(claims.is_empty());
    }

    #[tokio::test]
    async fn on_mode_flags_false_claims_and_stays_silent_when_backed_or_low_confidence() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "probability": 0.8 },
                    "claims_edits": 0.85
                }
            })))
            .mount(&server)
            .await;

        let cfg = test_config(JudgeMode::On, format!("{}/v1/systemone", server.uri()));

        // Both empty -> both flagged.
        let both = evaluate_claims(&cfg, "Updated file and tests pass.", &[], &[]).await;
        assert_eq!(both, vec![FLAG_TESTS_RAN.to_string(), FLAG_EDITS.to_string()]);

        // Backed by observed check and edit -> silent.
        let backed = evaluate_claims(
            &cfg,
            "Updated file and tests pass.",
            &["cargo test".to_string()],
            &["src/main.rs".to_string()],
        )
        .await;
        assert!(backed.is_empty());

        // Below 0.8 threshold -> silent.
        let low_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "claims_tests_ran": { "score": 0.79 },
                "claims_edits": { "value": 0.5 }
            })))
            .mount(&low_server)
            .await;
        let low_cfg = test_config(JudgeMode::On, low_server.uri());
        assert!(evaluate_claims(&low_cfg, "Looks good.", &[], &[]).await.is_empty());
    }

    #[tokio::test]
    async fn request_redacts_api_key_and_truncates_answer() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": { "noul": 0.1 },
                    "claims_edits": { "noul": 0.1 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cfg = test_config(JudgeMode::On, server.uri());
        let long_answer = format!("key=ts-test-secret-key {}", "a".repeat(3_000));
        assert!(evaluate_claims(&cfg, &long_answer, &[], &[]).await.is_empty());

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], "jev-1.14.0");
        let sent_answer = body["state"]["answer"].as_str().unwrap();
        assert!(!sent_answer.contains("ts-test-secret-key"), "{sent_answer}");
        assert!(sent_answer.contains("<redacted>"), "{sent_answer}");
        assert_eq!(sent_answer.chars().count(), MAX_ANSWER_CHARS);
        assert_eq!(body["questions"]["claims_tests_ran"]["type"], "noul");
        assert_eq!(body["questions"]["claims_edits"]["type"], "noul");
    }

    #[tokio::test]
    async fn fails_open_on_http_500_malformed_json_bad_range_missing_key_and_timeout() {
        // Missing API key
        let mut no_key = test_config(JudgeMode::On, "http://127.0.0.1:1/v1".to_string());
        no_key.api_key = None;
        assert!(evaluate_claims(&no_key, "tests pass", &[], &[]).await.is_empty());

        // HTTP 500
        let err_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&err_server)
            .await;
        let err_cfg = test_config(JudgeMode::On, err_server.uri());
        assert!(evaluate_claims(&err_cfg, "tests pass", &[], &[]).await.is_empty());

        // Malformed JSON
        let bad_json_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&bad_json_server)
            .await;
        let bad_json_cfg = test_config(JudgeMode::On, bad_json_server.uri());
        assert!(evaluate_claims(&bad_json_cfg, "tests pass", &[], &[]).await.is_empty());

        // Out-of-range score
        let range_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "claims_tests_ran": 1.2,
                    "claims_edits": -0.1
                }
            })))
            .mount(&range_server)
            .await;
        let range_cfg = test_config(JudgeMode::On, range_server.uri());
        assert!(evaluate_claims(&range_cfg, "tests pass", &[], &[]).await.is_empty());

        // Timeout
        let slow_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(2))
                    .set_body_json(json!({
                        "answers": { "claims_tests_ran": 1.0, "claims_edits": 1.0 }
                    })),
            )
            .mount(&slow_server)
            .await;
        let slow_cfg = test_config(JudgeMode::On, slow_server.uri());
        assert!(evaluate_claims(&slow_cfg, "tests pass", &[], &[]).await.is_empty());
    }

    #[test]
    fn resolves_jev_key_and_base_url_from_auth_json() {
        let dir = tempfile::tempdir().unwrap();
        let secret = "ts-jev-stored-secret-558811";
        let mut store = AuthStore::default();
        store
            .set_credential(
                "jev",
                secret.to_string(),
                crate::auth::AuthMethod::ApiKey,
                Some("https://api.typesafe.example/v1/systemone".to_string()),
            )
            .unwrap();
        store.save_in(dir.path()).unwrap();

        let (resolved, source) = config::resolve_provider_api_key_with_source_env(
            "jev",
            None,
            dir.path(),
            dir.path(),
            |_| None,
        );
        assert_eq!(resolved.as_deref(), Some(secret));
        assert!(matches!(
            source,
            config::ApiKeySource::AuthStore { ref provider, .. } if provider == "jev"
        ));
        assert_eq!(
            resolve_judge_api_url_from_auth(dir.path()).as_deref(),
            Some("https://api.typesafe.example/v1/systemone")
        );

        // Explicit flag overrides auth.json.
        let (override_key, override_src) = config::resolve_provider_api_key_with_source_env(
            "jev",
            Some("ts-explicit-flag-key-558812".to_string()),
            dir.path(),
            dir.path(),
            |_| None,
        );
        assert_eq!(override_key.as_deref(), Some("ts-explicit-flag-key-558812"));
        assert_eq!(override_src, config::ApiKeySource::ExplicitFlag);

        security::unregister_secret(secret);
        security::unregister_secret("ts-explicit-flag-key-558812");
    }
}
