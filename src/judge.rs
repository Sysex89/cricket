//! Optional TypeSafe Jev classifiers:
//! - Candidate #1: receipt claim checker (`evaluate_claims`), comparing final
//!   assistant prose against harness-observed checks and file edits.
//! - Candidate #2: verify-gate failure triage (`triage_verify_failure`),
//!   distinguishing `code` defects from `environment` issues on failing checks
//!   and test runs.
//!
//! Both classifiers always fail open so timeouts, outages, or malformed
//! responses never break a turn.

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
const MAX_FAILURE_OUTPUT_CHARS: usize = 3_000;
const CLAIM_THRESHOLD: f64 = 0.8;
const ENV_FAILURE_THRESHOLD: f64 = 0.8;
const CODE_DEFECT_GUARD_THRESHOLD: f64 = 0.5;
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FailureClass {
    Code,
    Environment,
}

impl FailureClass {
    pub fn as_str(self) -> &'static str {
        match self {
            FailureClass::Code => "code",
            FailureClass::Environment => "environment",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FailureTriage {
    pub class: FailureClass,
    pub environment_probability: f64,
    pub code_probability: f64,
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

/// What `--judge` still needs before it can run, for a warning at startup.
/// Without it every check is skipped, which looks like Jev finding nothing.
pub fn missing_setting(cfg: &JudgeConfig) -> Option<&'static str> {
    if cfg.mode == JudgeMode::Off {
        None
    } else if cfg.api_key.as_deref().map_or(true, |k| k.trim().is_empty()) {
        Some("an API key (JEV_API_KEY, or `cricket auth login jev`)")
    } else if cfg.api_url.trim().is_empty() {
        Some("an endpoint (TYPESAFE_API_URL=https://api.typesafe.ai/v1/systemone, or --judge-url)")
    } else {
        None
    }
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

fn truncate_head_tail(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    const MARKER: &str = "\n...[truncated]...\n";
    let marker_len = MARKER.chars().count();
    if max_chars <= marker_len + 2 {
        return truncate_chars(text, max_chars);
    }
    let keep = max_chars - marker_len;
    let head_len = keep / 3;
    let tail_len = keep - head_len;
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total - tail_len).collect();
    format!("{head}{MARKER}{tail}")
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

/// Claims with nothing observed behind them. A commit counts as evidence of
/// edits: "committed README.md" is true even if no file changed this turn.
fn compute_flags(
    eval: &ClaimEvaluation,
    checks_run: &[String],
    files_changed: &[String],
    commits: &[String],
) -> Vec<String> {
    let mut flagged = Vec::new();
    if eval.claims_tests_ran >= CLAIM_THRESHOLD && checks_run.is_empty() {
        flagged.push(FLAG_TESTS_RAN.to_string());
    }
    if eval.claims_edits >= CLAIM_THRESHOLD && files_changed.is_empty() && commits.is_empty() {
        flagged.push(FLAG_EDITS.to_string());
    }
    flagged
}

fn parse_failure_triage(body: &Value, latency_ms: u64) -> Result<FailureTriage, String> {
    let root = body.get("answers").unwrap_or(body);
    let env_val = root
        .get("is_environment_failure")
        .ok_or_else(|| "missing is_environment_failure score".to_string())?;
    let code_val = root
        .get("is_code_defect")
        .ok_or_else(|| "missing is_code_defect score".to_string())?;

    let environment_probability = extract_probability(env_val).ok_or_else(|| {
        "invalid is_environment_failure score (expected finite [0.0, 1.0])".to_string()
    })?;
    let code_probability = extract_probability(code_val).ok_or_else(|| {
        "invalid is_code_defect score (expected finite [0.0, 1.0])".to_string()
    })?;

    let class = if environment_probability >= ENV_FAILURE_THRESHOLD
        && code_probability < CODE_DEFECT_GUARD_THRESHOLD
    {
        FailureClass::Environment
    } else {
        FailureClass::Code
    };

    Ok(FailureTriage {
        class,
        environment_probability,
        code_probability,
        latency_ms,
    })
}

async fn post_systemone_request(
    cfg: &JudgeConfig,
    api_url: &str,
    api_key: &str,
    payload: &Value,
) -> Result<(Value, u64), (u64, String)> {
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

    let response = client
        .post(api_url)
        .bearer_auth(api_key)
        .json(payload)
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
            sanitize_error(
                &format!("malformed JSON response: {}", e),
                api_url,
                Some(api_key),
            ),
        )
    })?;

    Ok((body, start.elapsed().as_millis() as u64))
}

async fn request_claim_evaluation(
    cfg: &JudgeConfig,
    api_url: &str,
    api_key: &str,
    answer: &str,
    checks_run: &[String],
    files_changed: &[String],
) -> Result<ClaimEvaluation, (u64, String)> {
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
                "instructions": "Does `answer` state or imply that tests, a build, or the program were run and succeeded?"
            },
            "claims_edits": {
                "type": "noul",
                "instructions": "Does `answer` state that files were created or edited?"
            }
        }
    });

    let (body, elapsed) = post_systemone_request(cfg, api_url, api_key, &payload).await?;
    parse_claim_evaluation(&body, elapsed).map_err(|msg| (elapsed, msg))
}

async fn request_failure_triage(
    cfg: &JudgeConfig,
    api_url: &str,
    api_key: &str,
    command: &str,
    output: &str,
    changed_files: &[String],
) -> Result<FailureTriage, (u64, String)> {
    let safe_command = security::redact(command, Some(api_key));
    let redacted_output = security::redact(output, Some(api_key));
    let safe_output = truncate_head_tail(&redacted_output, MAX_FAILURE_OUTPUT_CHARS);
    let safe_files: Vec<String> = changed_files
        .iter()
        .map(|p| security::redact(p, Some(api_key)))
        .collect();

    let payload = json!({
        "model": cfg.model,
        "state": {
            "command": safe_command,
            "output": safe_output,
            "changed_files": safe_files,
        },
        "questions": {
            "is_environment_failure": {
                "type": "noul",
                "instructions": "Is this verification failure primarily caused by the host environment or external tooling (such as a missing binary/toolchain/system library, network or registry outage, filesystem/sandbox permission or lock contention, missing display/service, or flaky infrastructure) rather than a defect in the edited source code?"
            },
            "is_code_defect": {
                "type": "noul",
                "instructions": "Is this verification failure caused by a bug, syntax error, type/compile error, import/symbol error, or failing test assertion in the project's source code?"
            }
        }
    });

    let (body, elapsed) = post_systemone_request(cfg, api_url, api_key, &payload).await?;
    parse_failure_triage(&body, elapsed).map_err(|msg| (elapsed, msg))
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
    commits: &[String],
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
            let flagged = compute_flags(&eval, checks_run, files_changed, commits);
            obs::log_judge(
                &cfg.model,
                eval.latency_ms,
                true,
                json!({
                    "kind": "claim_check",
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
                    "kind": "claim_check",
                    "mode": mode_str,
                    "error": err,
                }),
            );
            Vec::new()
        }
    }
}

/// Classify a failing verify-gate command output as a `code` defect or an
/// `environment` issue (Candidate #2).
///
/// Returns `Some(FailureTriage)` only in `JudgeMode::On` when Jev returns a
/// valid response. In `JudgeMode::Shadow`, queries Jev and logs telemetry but
/// returns `None` so agent behavior is unchanged. Always fails open (`None`) on
/// `JudgeMode::Off`, empty output, missing credentials/URL, HTTP errors,
/// timeouts, or malformed responses.
pub async fn triage_verify_failure(
    cfg: &JudgeConfig,
    command: &str,
    output: &str,
    changed_files: &[String],
) -> Option<FailureTriage> {
    if cfg.mode == JudgeMode::Off || output.trim().is_empty() {
        return None;
    }

    let api_url = cfg.api_url.trim();
    if api_url.is_empty() {
        debug!("Judge verify triage skipped: api_url is empty");
        return None;
    }

    let Some(api_key) = cfg.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) else {
        warn!("Judge verify triage skipped: API key is missing or empty");
        return None;
    };

    let mode_str = mode_name(cfg.mode);
    match request_failure_triage(cfg, api_url, api_key, command, output, changed_files).await {
        Ok(triage) => {
            obs::log_judge(
                &cfg.model,
                triage.latency_ms,
                true,
                json!({
                    "kind": "verify_triage",
                    "mode": mode_str,
                    "class": triage.class.as_str(),
                    "is_environment_failure": triage.environment_probability,
                    "is_code_defect": triage.code_probability,
                }),
            );
            if cfg.mode == JudgeMode::On {
                Some(triage)
            } else {
                None
            }
        }
        Err((elapsed_ms, err)) => {
            warn!(
                "Judge verify triage failed open for {}: {}",
                redact_url_for_debug(api_url),
                err
            );
            obs::log_judge(
                &cfg.model,
                elapsed_ms,
                false,
                json!({
                    "kind": "verify_triage",
                    "mode": mode_str,
                    "error": err,
                }),
            );
            None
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

    /// The live API answers HTTP 400 to a question without `instructions`.
    fn assert_questions_have_instructions(body: &Value) {
        for (name, question) in body["questions"].as_object().unwrap() {
            let text = question["instructions"].as_str().unwrap_or_default();
            assert!(!text.is_empty(), "{name} has no instructions: {question}");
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

    #[test]
    fn missing_settings_are_named_unless_the_judge_is_off() {
        let ready = test_config(JudgeMode::Shadow, "https://jev.example/v1".to_string());
        assert_eq!(missing_setting(&ready), None);
        let no_url = JudgeConfig { api_url: " ".into(), ..ready.clone() };
        assert!(missing_setting(&no_url).unwrap().contains("TYPESAFE_API_URL"));
        let no_key = JudgeConfig { api_key: None, ..ready.clone() };
        assert!(missing_setting(&no_key).unwrap().contains("JEV_API_KEY"));
        assert_eq!(missing_setting(&JudgeConfig { mode: JudgeMode::Off, ..no_key }), None);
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
        assert!(evaluate_claims(&off_cfg, "All tests pass!", &[], &[], &[]).await.is_empty());

        let on_cfg = test_config(JudgeMode::On, format!("{}/v1/systemone", server.uri()));
        assert!(evaluate_claims(&on_cfg, "   ", &[], &[], &[]).await.is_empty());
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
        let claims = evaluate_claims(&cfg, "I edited main.rs and tests pass.", &[], &[], &[]).await;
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
        let both = evaluate_claims(&cfg, "Updated file and tests pass.", &[], &[], &[]).await;
        assert_eq!(both, vec![FLAG_TESTS_RAN.to_string(), FLAG_EDITS.to_string()]);

        // Backed by observed check and edit -> silent.
        let backed = evaluate_claims(
            &cfg,
            "Updated file and tests pass.",
            &["cargo test".to_string()],
            &["src/main.rs".to_string()],
            &[],
        )
        .await;
        assert!(backed.is_empty());

        // A commit is evidence for the edit claim, but not that tests ran.
        let committed =
            evaluate_claims(&cfg, "Committed README.md.", &[], &[], &["1a2b3c4 tidy".to_string()]).await;
        assert_eq!(committed, vec![FLAG_TESTS_RAN.to_string()]);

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
        assert!(evaluate_claims(&low_cfg, "Looks good.", &[], &[], &[]).await.is_empty());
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
        assert!(evaluate_claims(&cfg, &long_answer, &[], &[], &[]).await.is_empty());

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], "jev-1.14.0");
        let sent_answer = body["state"]["answer"].as_str().unwrap();
        assert!(!sent_answer.contains("ts-test-secret-key"), "{sent_answer}");
        assert!(sent_answer.contains("<redacted>"), "{sent_answer}");
        assert_eq!(sent_answer.chars().count(), MAX_ANSWER_CHARS);
        assert_eq!(body["questions"]["claims_tests_ran"]["type"], "noul");
        assert_eq!(body["questions"]["claims_edits"]["type"], "noul");
        assert_questions_have_instructions(&body);
    }

    #[tokio::test]
    async fn fails_open_on_http_500_malformed_json_bad_range_missing_key_and_timeout() {
        // Missing API key
        let mut no_key = test_config(JudgeMode::On, "http://127.0.0.1:1/v1".to_string());
        no_key.api_key = None;
        assert!(evaluate_claims(&no_key, "tests pass", &[], &[], &[]).await.is_empty());

        // HTTP 500
        let err_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&err_server)
            .await;
        let err_cfg = test_config(JudgeMode::On, err_server.uri());
        assert!(evaluate_claims(&err_cfg, "tests pass", &[], &[], &[]).await.is_empty());

        // Malformed JSON
        let bad_json_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&bad_json_server)
            .await;
        let bad_json_cfg = test_config(JudgeMode::On, bad_json_server.uri());
        assert!(evaluate_claims(&bad_json_cfg, "tests pass", &[], &[], &[]).await.is_empty());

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
        assert!(evaluate_claims(&range_cfg, "tests pass", &[], &[], &[]).await.is_empty());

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
        assert!(evaluate_claims(&slow_cfg, "tests pass", &[], &[], &[]).await.is_empty());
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

    #[tokio::test]
    async fn triage_off_mode_and_empty_output_skip_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let off_cfg = test_config(JudgeMode::Off, format!("{}/v1/systemone", server.uri()));
        assert!(triage_verify_failure(&off_cfg, "cargo check", "error: boom", &[])
            .await
            .is_none());

        let on_cfg = test_config(JudgeMode::On, format!("{}/v1/systemone", server.uri()));
        assert!(triage_verify_failure(&on_cfg, "cargo check", "   \n ", &[])
            .await
            .is_none());
    }

    #[tokio::test]
    async fn triage_shadow_mode_calls_api_but_returns_none() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .and(header("authorization", "Bearer ts-test-secret-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "probability": 0.96 },
                    "is_code_defect": { "probability": 0.04 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cfg = test_config(JudgeMode::Shadow, format!("{}/v1/systemone", server.uri()));
        let result = triage_verify_failure(
            &cfg,
            "npm test",
            "ERR! network EAI_AGAIN registry.npmjs.org",
            &["src/index.js".to_string()],
        )
        .await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn triage_on_mode_classifies_environment_vs_code_with_guard() {
        // High environment probability + low code probability -> Environment.
        let env_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "probability": 0.92 },
                    "is_code_defect": { "probability": 0.08 }
                }
            })))
            .mount(&env_server)
            .await;
        let env_cfg = test_config(JudgeMode::On, env_server.uri());
        let env_triage = triage_verify_failure(
            &env_cfg,
            "cargo test",
            "error: failed to get `serde` from crates.io: Could not resolve host",
            &["src/lib.rs".to_string()],
        )
        .await
        .expect("triage returned");
        assert_eq!(env_triage.class, FailureClass::Environment);
        assert!((env_triage.environment_probability - 0.92).abs() < 1e-9);
        assert!((env_triage.code_probability - 0.08).abs() < 1e-9);

        // Exact boundary (env == 0.80, code == 0.49) -> Environment.
        let boundary_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "is_environment_failure": 0.8,
                "is_code_defect": 0.49
            })))
            .mount(&boundary_server)
            .await;
        let boundary_cfg = test_config(JudgeMode::On, boundary_server.uri());
        assert_eq!(
            triage_verify_failure(&boundary_cfg, "pytest", "ConnectionRefusedError", &[])
                .await
                .unwrap()
                .class,
            FailureClass::Environment
        );

        // Guard: high env score BUT code defect score >= 0.5 -> stays Code.
        let guarded_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "noul": 0.9 },
                    "is_code_defect": { "noul": 0.5 }
                }
            })))
            .mount(&guarded_server)
            .await;
        let guarded_cfg = test_config(JudgeMode::On, guarded_server.uri());
        assert_eq!(
            triage_verify_failure(&guarded_cfg, "cargo check", "ambiguous failure", &[])
                .await
                .unwrap()
                .class,
            FailureClass::Code
        );

        // Below env threshold -> Code.
        let low_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": { "score": 0.79 },
                    "is_code_defect": { "value": 0.1 }
                }
            })))
            .mount(&low_server)
            .await;
        let low_cfg = test_config(JudgeMode::On, low_server.uri());
        assert_eq!(
            triage_verify_failure(&low_cfg, "cargo check", "error[E0308]: mismatched types", &[])
                .await
                .unwrap()
                .class,
            FailureClass::Code
        );
    }

    #[tokio::test]
    async fn triage_redacts_secrets_and_truncates_head_tail() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": 0.1,
                    "is_code_defect": 0.9
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cfg = test_config(JudgeMode::On, server.uri());
        let long_output = format!(
            "HEAD_START token=ts-test-secret-key {}\nFINAL_ERROR: AssertionError: 1 != 2",
            "x".repeat(5_000)
        );
        let res = triage_verify_failure(
            &cfg,
            "pytest --token=ts-test-secret-key",
            &long_output,
            &["src/ts-test-secret-key.py".to_string()],
        )
        .await;
        assert_eq!(res.unwrap().class, FailureClass::Code);

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], "jev-1.14.0");
        assert_questions_have_instructions(&body);
        let sent_cmd = body["state"]["command"].as_str().unwrap();
        let sent_out = body["state"]["output"].as_str().unwrap();
        let sent_file = body["state"]["changed_files"][0].as_str().unwrap();
        assert!(!sent_cmd.contains("ts-test-secret-key"), "{sent_cmd}");
        assert!(!sent_out.contains("ts-test-secret-key"), "{sent_out}");
        assert!(!sent_file.contains("ts-test-secret-key"), "{sent_file}");
        assert!(sent_out.starts_with("HEAD_START"), "{sent_out}");
        assert!(sent_out.contains("...[truncated]..."), "{sent_out}");
        assert!(
            sent_out.ends_with("FINAL_ERROR: AssertionError: 1 != 2"),
            "{sent_out}"
        );
        assert!(sent_out.chars().count() <= MAX_FAILURE_OUTPUT_CHARS);
        assert_eq!(body["questions"]["is_environment_failure"]["type"], "noul");
        assert_eq!(body["questions"]["is_code_defect"]["type"], "noul");
    }

    #[tokio::test]
    async fn triage_fails_open_on_errors_and_timeout() {
        // Missing key
        let mut no_key = test_config(JudgeMode::On, "http://127.0.0.1:1/v1".to_string());
        no_key.api_key = None;
        assert!(triage_verify_failure(&no_key, "cargo test", "error", &[])
            .await
            .is_none());

        // HTTP 500
        let err_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&err_server)
            .await;
        let err_cfg = test_config(JudgeMode::On, err_server.uri());
        assert!(triage_verify_failure(&err_cfg, "cargo test", "error", &[])
            .await
            .is_none());

        // Malformed JSON
        let bad_json_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not-json"))
            .mount(&bad_json_server)
            .await;
        let bad_json_cfg = test_config(JudgeMode::On, bad_json_server.uri());
        assert!(triage_verify_failure(&bad_json_cfg, "cargo test", "error", &[])
            .await
            .is_none());

        // Missing is_code_defect field
        let missing_field_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": { "is_environment_failure": 0.95 }
            })))
            .mount(&missing_field_server)
            .await;
        let missing_cfg = test_config(JudgeMode::On, missing_field_server.uri());
        assert!(triage_verify_failure(&missing_cfg, "cargo test", "error", &[])
            .await
            .is_none());

        // Out-of-range probability
        let range_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "answers": {
                    "is_environment_failure": 1.5,
                    "is_code_defect": 0.1
                }
            })))
            .mount(&range_server)
            .await;
        let range_cfg = test_config(JudgeMode::On, range_server.uri());
        assert!(triage_verify_failure(&range_cfg, "cargo test", "error", &[])
            .await
            .is_none());

        // Timeout
        let slow_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(2))
                    .set_body_json(json!({
                        "answers": {
                            "is_environment_failure": 0.99,
                            "is_code_defect": 0.01
                        }
                    })),
            )
            .mount(&slow_server)
            .await;
        let slow_cfg = test_config(JudgeMode::On, slow_server.uri());
        assert!(triage_verify_failure(&slow_cfg, "cargo test", "error", &[])
            .await
            .is_none());
    }
}
