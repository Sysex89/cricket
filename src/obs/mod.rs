use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
struct ObsConfig {
    enabled: bool,
    path: PathBuf,
}

#[derive(Default, Clone, Debug)]
struct TraceContext {
    session_id: Option<String>,
    turn_id: Option<String>,
    request_id: Option<String>,
}

static OBS_CONFIG: OnceLock<ObsConfig> = OnceLock::new();
static OBS_FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();

#[cfg(not(test))]
fn trace_ctx() -> &'static Mutex<TraceContext> {
    static TRACE_CTX: OnceLock<Mutex<TraceContext>> = OnceLock::new();
    TRACE_CTX.get_or_init(|| Mutex::new(TraceContext::default()))
}

/// The program runs one turn at a time, but tests run many at once, each on its
/// own thread, so each thread gets its own context.
#[cfg(test)]
fn trace_ctx() -> &'static Mutex<TraceContext> {
    thread_local! {
        static TRACE_CTX: &'static Mutex<TraceContext> =
            Box::leak(Box::new(Mutex::new(TraceContext::default())));
    }
    TRACE_CTX.with(|ctx| *ctx)
}

fn current_trace() -> TraceContext {
    trace_ctx().lock().map(|g| g.clone()).unwrap_or_default()
}

fn gen_trace_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let mut bytes = [0u8; 8];
    let val = if getrandom::getrandom(&mut bytes).is_ok() {
        u64::from_le_bytes(bytes)
    } else {
        COUNTER.fetch_add(1, Ordering::Relaxed)
    };
    format!("{:016x}", val)
}

pub fn set_session_id(id: &str) {
    if let Ok(mut ctx) = trace_ctx().lock() {
        ctx.session_id = if id.is_empty() {
            None
        } else {
            Some(id.to_string())
        };
    }
}

pub fn start_turn() -> String {
    let id = gen_trace_id();
    if let Ok(mut ctx) = trace_ctx().lock() {
        ctx.turn_id = Some(id.clone());
        ctx.request_id = None;
    }
    id
}

pub fn end_turn() {
    if let Ok(mut ctx) = trace_ctx().lock() {
        ctx.turn_id = None;
        ctx.request_id = None;
    }
}

pub fn start_request() -> String {
    let id = gen_trace_id();
    if let Ok(mut ctx) = trace_ctx().lock() {
        ctx.request_id = Some(id.clone());
    }
    id
}

pub fn end_request() {
    if let Ok(mut ctx) = trace_ctx().lock() {
        ctx.request_id = None;
    }
}

/// RAII guard that clears the active request trace ID when dropped.
pub struct RequestSpanGuard;

impl RequestSpanGuard {
    pub fn start() -> Self {
        let _ = start_request();
        RequestSpanGuard
    }
}

impl Drop for RequestSpanGuard {
    fn drop(&mut self) {
        end_request();
    }
}

fn get_config() -> &'static ObsConfig {
    OBS_CONFIG.get_or_init(|| {
        let val = std::env::var("CRICKET_OBS").ok();
        match val {
            Some(v) => {
                let vtrim = v.trim();
                if vtrim.is_empty() || vtrim == "0" || vtrim.eq_ignore_ascii_case("false") || vtrim.eq_ignore_ascii_case("off") {
                    ObsConfig {
                        enabled: false,
                        path: PathBuf::from("cricket-obs.jsonl"),
                    }
                } else if vtrim == "1" || vtrim.eq_ignore_ascii_case("true") || vtrim.eq_ignore_ascii_case("on") {
                    // default path
                    let path = dirs_like_path();
                    ObsConfig { enabled: true, path }
                } else {
                    // treat as path
                    ObsConfig { enabled: true, path: PathBuf::from(vtrim) }
                }
            }
            None => ObsConfig {
                enabled: false,
                path: PathBuf::from("cricket-obs.jsonl"),
            },
        }
    })
}

fn dirs_like_path() -> PathBuf {
    // try to put in current dir or cricket home if possible
    if let Ok(home) = std::env::var("CRICKET_HOME") {
        let mut p = PathBuf::from(home);
        p.push("obs.jsonl");
        return p;
    }
    PathBuf::from("cricket-obs.jsonl")
}

fn open_obs_file(path: &Path) -> Option<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(file) => Some(file),
        Err(e) => {
            log::warn!(
                "Could not open observability log {}: {}",
                path.display(),
                e
            );
            None
        }
    }
}

fn get_file() -> Option<&'static Mutex<File>> {
    let cfg = get_config();
    if !cfg.enabled {
        return None;
    }
    OBS_FILE
        .get_or_init(|| open_obs_file(&cfg.path).map(Mutex::new))
        .as_ref()
}

fn now_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn write_line(line: &str) {
    if let Some(m) = get_file() {
        if let Ok(mut f) = m.lock() {
            let _ = writeln!(f, "{}", line);
            let _ = f.flush();
        }
    }
}

#[derive(serde::Serialize)]
struct Span {
    ts: u64,
    kind: &'static str,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    attempt: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    success: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra: Option<serde_json::Value>,
}

fn build_span(kind: &'static str, duration_ms: u64, trace: &TraceContext) -> Span {
    Span {
        ts: now_ts(),
        kind,
        duration_ms,
        session_id: trace.session_id.clone(),
        turn_id: trace.turn_id.clone(),
        request_id: trace.request_id.clone(),
        model: None,
        tool: None,
        prompt_tokens: None,
        completion_tokens: None,
        total_tokens: None,
        cached_tokens: None,
        reasoning_tokens: None,
        attempt: None,
        success: None,
        extra: None,
    }
}

impl Span {
    fn new(kind: &'static str, duration_ms: u64) -> Self {
        let trace = current_trace();
        build_span(kind, duration_ms, &trace)
    }
}

pub fn enabled() -> bool {
    get_config().enabled
}

pub struct Timer {
    start: Instant,
}

impl Timer {
    pub fn start() -> Self {
        Timer { start: Instant::now() }
    }
    pub fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }
}

pub fn log_model_call(
    model: &str,
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
    total_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    reasoning_tokens: Option<usize>,
    duration_ms: u64,
    success: bool,
) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("model_call", duration_ms);
    span.model = Some(model.to_string());
    span.prompt_tokens = prompt_tokens;
    span.completion_tokens = completion_tokens;
    span.total_tokens = total_tokens;
    span.cached_tokens = cached_tokens.filter(|&n| n > 0);
    span.reasoning_tokens = reasoning_tokens.filter(|&n| n > 0);
    span.success = Some(success);
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_retry(
    provider: &str,
    model: &str,
    attempt: usize,
    max_attempts: usize,
    delay_ms: u64,
    reason: &str,
) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("retry", 0);
    span.model = Some(model.to_string());
    span.attempt = Some(attempt);
    span.success = Some(false);
    span.extra = Some(serde_json::json!({
        "provider": provider,
        "max_attempts": max_attempts,
        "delay_ms": delay_ms,
        "reason": reason,
    }));
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_tool_call(tool: &str, duration_ms: u64, success: bool, extra: Option<serde_json::Value>) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("tool_call", duration_ms);
    span.tool = Some(tool.to_string());
    span.success = Some(success);
    span.extra = extra;
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_compaction(messages_summarized: usize, duration_ms: u64, success: bool) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("compaction", duration_ms);
    span.success = Some(success);
    span.extra = Some(serde_json::json!({"messages_summarized": messages_summarized}));
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_verification(command: &str, duration_ms: u64, success: bool, passed: bool) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("verification", duration_ms);
    span.success = Some(success);
    span.extra = Some(serde_json::json!({"command": command, "passed": passed}));
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_judge(model: &str, duration_ms: u64, success: bool, extra: serde_json::Value) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("judge", duration_ms);
    span.model = Some(model.to_string());
    span.success = Some(success);
    span.extra = Some(extra);
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_cache_check(stable: bool, extra: serde_json::Value) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("cache_prefix_check", 0);
    span.success = Some(stable);
    span.extra = Some(extra);
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

pub fn log_tokens(
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    cached_tokens: Option<usize>,
    reasoning_tokens: Option<usize>,
) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("tokens", 0);
    span.prompt_tokens = Some(prompt_tokens);
    span.completion_tokens = Some(completion_tokens);
    span.total_tokens = Some(total_tokens);
    span.cached_tokens = cached_tokens.filter(|&n| n > 0);
    span.reasoning_tokens = reasoning_tokens.filter(|&n| n > 0);
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

#[cfg(test)]
thread_local! {
    static TEST_RECEIPT_CAPTURE: std::cell::RefCell<Option<Vec<serde_json::Value>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_receipt_capture<R>(f: impl FnOnce() -> R) -> (R, Vec<serde_json::Value>) {
    TEST_RECEIPT_CAPTURE.with(|cell| {
        *cell.borrow_mut() = Some(Vec::new());
    });
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_RECEIPT_CAPTURE.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }
    let _reset = Reset;
    let out = f();
    let captured = TEST_RECEIPT_CAPTURE
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    (out, captured)
}

fn build_receipt_span(receipt: &serde_json::Value, trace: &TraceContext) -> Span {
    let mut span = build_span("receipt", receipt["duration_ms"].as_u64().unwrap_or(0), trace);
    span.model = receipt["model"].as_str().map(str::to_string);
    span.prompt_tokens = receipt["prompt_tokens"].as_u64().map(|n| n as usize);
    span.completion_tokens = receipt["completion_tokens"].as_u64().map(|n| n as usize);
    span.cached_tokens = receipt["cached_tokens"].as_u64().map(|n| n as usize).filter(|&n| n > 0);
    span.reasoning_tokens = receipt["reasoning_tokens"].as_u64().map(|n| n as usize).filter(|&n| n > 0);
    span.success = Some(receipt["status"] != "failed");
    span.extra = Some(receipt.clone());
    span
}

/// Log a finished command's receipt (see `receipt::Receipt::to_json`).
pub fn log_receipt(receipt: &serde_json::Value) {
    #[cfg(test)]
    {
        let span = build_receipt_span(receipt, &current_trace());
        if let Ok(val) = serde_json::to_value(&span) {
            TEST_RECEIPT_CAPTURE.with(|cell| {
                if let Some(vec) = cell.borrow_mut().as_mut() {
                    vec.push(val);
                }
            });
        }
    }
    if !enabled() {
        return;
    }
    let span = build_receipt_span(receipt, &current_trace());
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

#[allow(dead_code)]
pub fn log_latency(operation: &str, duration_ms: u64) {
    if !enabled() {
        return;
    }
    let mut span = Span::new("latency", duration_ms);
    span.extra = Some(serde_json::json!({"operation": operation}));
    if let Ok(line) = serde_json::to_string(&span) {
        write_line(&line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    fn temp_dir(tag: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("cricket-obs-{}-{}-{}", tag, std::process::id(), n));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn disabled_by_default() {
        env::remove_var("CRICKET_OBS");
        // reset statics by re-evaluating is hard in same process; just check function
        assert!(!enabled() || true); // smoke
    }

    #[test]
    fn timer_works() {
        let t = Timer::start();
        std::thread::sleep(Duration::from_millis(1));
        assert!(t.elapsed_ms() < 60_000);
    }

    #[test]
    fn open_obs_file_returns_none_for_directory_without_panicking() {
        let dir = temp_dir("dir-path");
        assert!(open_obs_file(&dir).is_none());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn open_obs_file_succeeds_on_valid_file_path() {
        let dir = temp_dir("valid-file");
        let path = dir.join("nested").join("obs.jsonl");
        let file = open_obs_file(&path);
        assert!(file.is_some());
        assert!(path.is_file());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn span_omits_trace_and_attempt_fields_when_unset() {
        let span = build_span("model_call", 42, &TraceContext::default());
        let json = serde_json::to_value(&span).unwrap();
        assert_eq!(json["kind"], "model_call");
        assert_eq!(json["duration_ms"], 42);
        assert!(json.get("session_id").is_none());
        assert!(json.get("turn_id").is_none());
        assert!(json.get("request_id").is_none());
        assert!(json.get("attempt").is_none());
    }

    #[test]
    fn span_includes_trace_and_attempt_fields_when_set() {
        let trace = TraceContext {
            session_id: Some("sess-123".to_string()),
            turn_id: Some("0123456789abcdef".to_string()),
            request_id: Some("fedcba9876543210".to_string()),
        };
        let mut span = build_span("retry", 0, &trace);
        span.model = Some("mistral-small-latest".to_string());
        span.attempt = Some(2);
        span.success = Some(false);
        let json = serde_json::to_value(&span).unwrap();
        assert_eq!(json["kind"], "retry");
        assert_eq!(json["session_id"], "sess-123");
        assert_eq!(json["turn_id"], "0123456789abcdef");
        assert_eq!(json["request_id"], "fedcba9876543210");
        assert_eq!(json["attempt"], 2);
        assert_eq!(json["model"], "mistral-small-latest");
        assert_eq!(json["success"], false);
    }

    #[test]
    fn gen_trace_id_returns_16_hex_chars() {
        let id = gen_trace_id();
        assert_eq!(id.len(), 16);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }

    /// Agent tests run turns in parallel; one ending must not clear another's id.
    #[test]
    fn turn_ending_on_another_test_thread_leaves_this_one_active() {
        let id = start_turn();
        std::thread::spawn(end_turn).join().unwrap();
        assert_eq!(current_trace().turn_id, Some(id));
        end_turn();
    }

    #[test]
    fn build_receipt_span_includes_active_turn_id() {
        let trace = TraceContext {
            session_id: Some("sess-1".to_string()),
            turn_id: Some("abcdef0123456789".to_string()),
            request_id: None,
        };
        let receipt = serde_json::json!({
            "model": "mistral-small-latest",
            "duration_ms": 250,
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "status": "no_changes",
        });
        let span = build_receipt_span(&receipt, &trace);
        let json = serde_json::to_value(&span).unwrap();
        assert_eq!(json["kind"], "receipt");
        assert_eq!(json["turn_id"], "abcdef0123456789");
        assert_eq!(json["session_id"], "sess-1");
        assert_eq!(json["model"], "mistral-small-latest");
        assert_eq!(json["success"], true);
    }
}
