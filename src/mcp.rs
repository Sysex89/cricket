//! Explicitly allowlisted stdio MCP client with deferred `mcp_search` discovery.
//!
//! Security invariant: server definitions are loaded ONLY from
//! `<cricket_home>/mcp.json` (never from an untrusted repository), and servers
//! are spawned ONLY when explicitly named via `--mcp <SERVER_NAME>`. Every
//! proxied MCP tool reports `is_destructive() == true` so it flows through
//! `PermissionPolicy` and approval prompts unless explicitly `--allow`'d.

use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use log::debug;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::ErrorKind;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio::task::JoinHandle;

use crate::security::{configure_child, redact};
use crate::tools::{offload::truncate_or_offload, Tool};

const MAX_MCP_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_MCP_FRAME_BYTES: usize = 16 * 1024 * 1024;
const MAX_MCP_STDERR_LINE_BYTES: usize = 16 * 1024;
const MAX_MCP_OUTPUT_CHARS: usize = 12_000;
const BROKEN_TRANSPORT_MSG: &str =
    "MCP transport is broken (framing corrupted, write interrupted, or oversized frame)";
const MAX_SEARCH_RESULTS: usize = 8;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const TOOL_CALL_TIMEOUT: Duration = Duration::from_secs(30);
const PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, Clone, Deserialize, Default)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct McpServerConfig {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct McpToolInfo {
    pub full_name: String,
    pub server: String,
    pub description: String,
    pub input_schema: Value,
    pub schema_hash: String,
}

struct McpTransport {
    next_id: u64,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    read_buf: Vec<u8>,
    max_frame_bytes: usize,
    broken: bool,
}

impl McpTransport {
    fn new(stdin: ChildStdin, stdout: ChildStdout) -> Self {
        Self {
            next_id: 1,
            stdin,
            stdout: BufReader::new(stdout),
            read_buf: Vec::new(),
            max_frame_bytes: MAX_MCP_FRAME_BYTES,
            broken: false,
        }
    }

    async fn send_json(&mut self, msg: &Value) -> Result<()> {
        if self.broken {
            bail!("{}", BROKEN_TRANSPORT_MSG);
        }
        let mut line = serde_json::to_string(msg).context("Failed to serialize JSON-RPC message")?;
        line.push('\n');
        // Mark broken before writing so a mid-write cancellation, timeout, or
        // I/O error cannot leave a partial JSON-RPC frame on stdin for later
        // calls to append onto.
        self.broken = true;
        self.stdin
            .write_all(line.as_bytes())
            .await
            .context("Failed to write to MCP server stdin")?;
        self.stdin
            .flush()
            .await
            .context("Failed to flush MCP server stdin")?;
        self.broken = false;
        Ok(())
    }

    async fn notify(&mut self, method: &str, params: Option<Value>) -> Result<()> {
        if self.broken {
            bail!("{}", BROKEN_TRANSPORT_MSG);
        }
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(p) = params {
            msg["params"] = p;
        }
        self.send_json(&msg).await
    }

    /// Cancel-safe, size-bounded newline-delimited frame reader.
    /// Accumulates partial bytes into `self.read_buf` and only removes a
    /// complete line once `\n` is received (or EOF with remaining bytes), so a
    /// mid-line `tokio::time::timeout` cancellation never discards the prefix
    /// or corrupts framing for subsequent calls.
    async fn read_frame_line(&mut self) -> Result<Option<String>> {
        if self.broken {
            bail!("{}", BROKEN_TRANSPORT_MSG);
        }
        loop {
            if let Some(nl_idx) = self.read_buf.iter().position(|&b| b == b'\n') {
                let raw: Vec<u8> = self.read_buf.drain(..=nl_idx).collect();
                let line = String::from_utf8(raw).context("Invalid UTF-8 in MCP frame")?;
                return Ok(Some(line));
            }

            let available = self
                .stdout
                .fill_buf()
                .await
                .context("Failed to read from MCP server stdout")?;
            if available.is_empty() {
                if self.read_buf.is_empty() {
                    return Ok(None);
                }
                let raw = std::mem::take(&mut self.read_buf);
                let line = String::from_utf8(raw).context("Invalid UTF-8 in MCP frame")?;
                return Ok(Some(line));
            }

            if let Some(nl_idx) = available.iter().position(|&b| b == b'\n') {
                let take_len = nl_idx + 1;
                if self.read_buf.len().saturating_add(take_len) > self.max_frame_bytes {
                    self.stdout.consume(take_len);
                    self.read_buf.clear();
                    self.broken = true;
                    bail!(
                        "MCP frame exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    );
                }
                self.read_buf.extend_from_slice(&available[..take_len]);
                self.stdout.consume(take_len);
                let raw = std::mem::take(&mut self.read_buf);
                let line = String::from_utf8(raw).context("Invalid UTF-8 in MCP frame")?;
                return Ok(Some(line));
            } else {
                let avail_len = available.len();
                if self.read_buf.len().saturating_add(avail_len) > self.max_frame_bytes {
                    self.read_buf.clear();
                    self.broken = true;
                    bail!(
                        "MCP frame exceeded maximum size of {} bytes",
                        self.max_frame_bytes
                    );
                }
                self.read_buf.extend_from_slice(available);
                self.stdout.consume(avail_len);
            }
        }
    }

    async fn call(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value> {
        if self.broken {
            bail!("{}", BROKEN_TRANSPORT_MSG);
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        let fut = async {
            self.send_json(&msg).await?;
            loop {
                let Some(line) = self.read_frame_line().await? else {
                    bail!("MCP server closed stdout unexpectedly");
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let value: Value = serde_json::from_str(trimmed)
                    .context("Invalid JSON-RPC frame from MCP server")?;

                // Distinguish server-initiated notifications/requests (which have
                // `"method"`) from responses to our own RPC call.
                if value.get("method").is_some() {
                    if let Some(req_id) = value.get("id").filter(|v| !v.is_null()) {
                        let req_method = value.get("method").and_then(Value::as_str).unwrap_or("");
                        let reply = if req_method == "ping" {
                            json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {}
                            })
                        } else {
                            json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": {
                                    "code": -32601,
                                    "message": "Method not found"
                                }
                            })
                        };
                        self.send_json(&reply).await?;
                    }
                    continue;
                }

                let Some(resp_id) = value.get("id") else {
                    continue;
                };
                if resp_id.as_u64() != Some(id) {
                    continue;
                }
                if let Some(err) = value.get("error").filter(|v| !v.is_null()) {
                    let code = err.get("code").and_then(Value::as_i64).unwrap_or(-1);
                    let message = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown MCP error");
                    bail!("MCP RPC error ({}): {}", code, redact(message, None));
                }
                return Ok(value.get("result").cloned().unwrap_or(Value::Null));
            }
        };

        tokio::time::timeout(timeout, fut)
            .await
            .map_err(|_| anyhow!("MCP RPC '{}' timed out after {:?}", method, timeout))?
    }
}

struct McpServerConnection {
    child: Child,
    #[cfg(unix)]
    pgid: Option<i32>,
    stderr_task: Option<JoinHandle<()>>,
}

impl Drop for McpServerConnection {
    fn drop(&mut self) {
        if let Some(handle) = self.stderr_task.take() {
            handle.abort();
        }
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // Safety: `pgid` was captured from the spawned child's own PID
            // after `process_group(0)`, and `self.child` has not been reaped
            // before this `Drop` runs, so `-pgid` refers strictly to this
            // server's process group.
            unsafe {
                kill(-pgid, 9);
            }
        }
        let _ = self.child.start_kill();
    }
}

pub struct McpProxyTool {
    full_name: String,
    raw_name: String,
    description: String,
    input_schema: Value,
    transport: Arc<AsyncMutex<McpTransport>>,
    discovered: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl Tool for McpProxyTool {
    fn name(&self) -> &str {
        &self.full_name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> &str {
        "JSON object matching the MCP tool's inputSchema (call mcp_search to inspect)"
    }

    fn input_schema(&self) -> Value {
        self.input_schema.clone()
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let is_discovered = self
            .discovered
            .lock()
            .map(|list| list.iter().any(|n| n == &self.full_name))
            .unwrap_or(false);
        if !is_discovered {
            bail!(
                "MCP tool '{}' has not been discovered yet. Call mcp_search first to inspect its schema and unlock it.",
                self.full_name
            );
        }

        let mut obj = Map::new();
        for (k, v) in args {
            obj.insert(k, v);
        }
        let params = json!({
            "name": self.raw_name,
            "arguments": Value::Object(obj),
        });
        let result = {
            let mut transport = self.transport.lock().await;
            transport
                .call("tools/call", params, TOOL_CALL_TIMEOUT)
                .await?
        };
        let is_error = result.get("isError").and_then(Value::as_bool).unwrap_or(false);
        let text = extract_tool_text(&result);
        let safe = truncate_or_offload(&self.full_name, &redact(&text, None), MAX_MCP_OUTPUT_CHARS);
        if is_error {
            Err(anyhow!("{}", safe))
        } else {
            Ok(safe)
        }
    }
}

pub struct McpSearchTool {
    catalog: Vec<McpToolInfo>,
    discovered: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl Tool for McpSearchTool {
    fn name(&self) -> &str {
        "mcp_search"
    }

    fn description(&self) -> &str {
        "Search connected MCP tools by name, server, or description and unlock matched tools for the next turn."
    }

    fn parameters(&self) -> &str {
        "query?: string (case-insensitive substring; empty lists top 8)"
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Case-insensitive substring matching MCP tool name, server, or description. Empty lists top 8 tools."
                }
            }
        })
    }

    fn is_destructive(&self) -> bool {
        false
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        let matches: Vec<&McpToolInfo> = self
            .catalog
            .iter()
            .filter(|info| {
                query.is_empty()
                    || info.full_name.to_ascii_lowercase().contains(&query)
                    || info.server.to_ascii_lowercase().contains(&query)
                    || info.description.to_ascii_lowercase().contains(&query)
            })
            .take(MAX_SEARCH_RESULTS)
            .collect();

        if matches.is_empty() {
            return Ok("No matching MCP tools found.".to_string());
        }

        if let Ok(mut discovered) = self.discovered.lock() {
            for info in &matches {
                if !discovered.iter().any(|existing| existing == &info.full_name) {
                    discovered.push(info.full_name.clone());
                }
            }
        }

        let mut out = String::new();
        for info in &matches {
            let schema = serde_json::to_string(&info.input_schema).unwrap_or_else(|_| "{}".into());
            out.push_str(&format!(
                "- {} (server: {}, schema_hash: {})\n  {}\n  schema: {}\n",
                info.full_name, info.server, info.schema_hash, info.description, schema
            ));
        }
        out.push_str(
        "Matched tools are now unlocked. Invoke them via mcp_call(tool=\"<full_name>\", arguments={...}).",
    );
        Ok(truncate_or_offload("mcp_search", &redact(&out, None), MAX_MCP_OUTPUT_CHARS))
    }
}

/// Static KV-cache-invariant router for invoking connected MCP tools discovered
/// via `mcp_search`. Always registered and advertised from turn 0 so tool
/// discoveries never mutate the advertised tool schema mid-session.
pub struct McpCallTool {
    proxies: HashMap<String, Arc<McpProxyTool>>,
    discovered: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl Tool for McpCallTool {
    fn name(&self) -> &str {
        "mcp_call"
    }

    fn description(&self) -> &str {
        "Invoke a connected MCP tool previously discovered via mcp_search. Pass the full tool name (e.g. mcp__server__tool) and its JSON arguments object."
    }

    fn parameters(&self) -> &str {
        r#"{"tool": "string (required) - Full MCP tool name from mcp_search", "arguments": "object (optional, default: {}) - JSON object matching the tool's inputSchema"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "description": "Full MCP tool name returned by mcp_search (e.g. mcp__server__tool)"
                },
                "arguments": {
                    "type": "object",
                    "description": "JSON object of arguments matching the MCP tool's inputSchema"
                }
            },
            "required": ["tool"]
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let tool_name = args
            .get("tool")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("Missing required parameter: tool"))?;

        let proxy = self.proxies.get(tool_name).ok_or_else(|| {
            anyhow!(
                "Unknown MCP tool '{}'. Call mcp_search to discover available MCP tools.",
                tool_name
            )
        })?;

        let is_discovered = self
            .discovered
            .lock()
            .map(|list| list.iter().any(|n| n == tool_name))
            .unwrap_or(false);
        if !is_discovered {
            bail!(
                "MCP tool '{}' has not been discovered yet. Call mcp_search first to inspect its schema and unlock it.",
                tool_name
            );
        }

        let inner_args: HashMap<String, Value> = match args.get("arguments") {
            None | Some(Value::Null) => HashMap::new(),
            Some(Value::Object(map)) => map
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            Some(Value::String(raw)) => {
                if raw.trim().is_empty() {
                    HashMap::new()
                } else {
                    match serde_json::from_str::<Value>(raw) {
                        Ok(Value::Object(map)) => map
                            .into_iter()
                            .collect(),
                        _ => bail!("Parameter 'arguments' must be a JSON object"),
                    }
                }
            }
            Some(_) => bail!("Parameter 'arguments' must be a JSON object"),
        };

        proxy.execute(inner_args).await
    }
}

pub struct McpManager {
    _connections: Vec<McpServerConnection>,
    catalog: Vec<McpToolInfo>,
    proxies: HashMap<String, Arc<McpProxyTool>>,
    discovered: Arc<Mutex<Vec<String>>>,
}

impl McpManager {
    /// Load `<cricket_home>/mcp.json` (regular non-symlink file only) and
    /// connect every explicitly requested server name. Fails atomically on any
    /// invalid config, unknown server, spawn error, or handshake failure.
    pub async fn connect_from_config(
        cricket_home: &Path,
        server_names: &[String],
    ) -> Result<(Self, Vec<Arc<dyn Tool>>)> {
        let config = load_mcp_config(cricket_home)?;
        let mut unique_names = Vec::new();
        let mut seen_servers = HashSet::new();
        for raw in server_names {
            let name = raw.trim();
            if name.is_empty() {
                bail!("MCP server name cannot be empty");
            }
            if seen_servers.insert(name.to_string()) {
                unique_names.push(name.to_string());
            }
        }

        let mut connections = Vec::new();
        let mut catalog = Vec::new();
        let mut proxy_map: HashMap<String, Arc<McpProxyTool>> = HashMap::new();
        let mut proxy_tools: Vec<Arc<dyn Tool>> = Vec::new();
        let mut seen_tool_names = HashSet::new();
        let discovered = Arc::new(Mutex::new(Vec::new()));

        for server_name in unique_names {
            let server_cfg = config.servers.get(&server_name).ok_or_else(|| {
                anyhow!(
                    "MCP server '{}' is not allowlisted in {}",
                    server_name,
                    cricket_home.join("mcp.json").display()
                )
            })?;
            let (conn, server_catalog, server_proxies) =
                connect_server(&server_name, server_cfg, Arc::clone(&discovered)).await?;
            for info in &server_catalog {
                if !seen_tool_names.insert(info.full_name.clone()) {
                    bail!(
                        "Duplicate MCP tool identifier '{}' from server '{}'",
                        info.full_name,
                        server_name
                    );
                }
            }
            connections.push(conn);
            catalog.extend(server_catalog);
            for proxy in server_proxies {
                proxy_map.insert(proxy.full_name.clone(), Arc::clone(&proxy));
                proxy_tools.push(proxy as Arc<dyn Tool>);
            }
        }

        let manager = Self {
            _connections: connections,
            catalog,
            proxies: proxy_map,
            discovered,
        };
        Ok((manager, proxy_tools))
    }

    pub fn has_tools(&self) -> bool {
        !self.catalog.is_empty()
    }

    #[cfg(test)]
    pub fn discovered_tools(&self) -> Vec<String> {
        self.discovered
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn search_tool(&self) -> Arc<dyn Tool> {
        Arc::new(McpSearchTool {
            catalog: self.catalog.clone(),
            discovered: Arc::clone(&self.discovered),
        })
    }

    pub fn call_tool(&self) -> Arc<dyn Tool> {
        Arc::new(McpCallTool {
            proxies: self.proxies.clone(),
            discovered: Arc::clone(&self.discovered),
        })
    }

    #[cfg(test)]
    pub fn catalog(&self) -> &[McpToolInfo] {
        &self.catalog
    }
}

fn load_mcp_config(cricket_home: &Path) -> Result<McpConfig> {
    let path = cricket_home.join("mcp.json");
    let meta = std::fs::symlink_metadata(&path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            anyhow!("MCP config file not found: {}", path.display())
        } else {
            anyhow!("Could not stat MCP config {}: {}", path.display(), err)
        }
    })?;

    if meta.file_type().is_symlink() || !meta.is_file() {
        bail!(
            "Ignoring MCP config {}: must be a regular non-symlink file",
            path.display()
        );
    }
    if meta.len() > MAX_MCP_CONFIG_BYTES {
        bail!(
            "Ignoring MCP config {}: exceeds {} bytes",
            path.display(),
            MAX_MCP_CONFIG_BYTES
        );
    }

    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("Could not read MCP config {}", path.display()))?;
    let config: McpConfig = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in MCP config {}", path.display()))?;
    Ok(config)
}

async fn drain_mcp_stderr<R>(pipe: R, server_label: String)
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut reader = BufReader::new(pipe);
    let mut line_buf: Vec<u8> = Vec::new();
    let mut discarding_overlong = false;

    let emit_line = |buf: &mut Vec<u8>, truncated: bool| {
        if !buf.is_empty() {
            let lossy = String::from_utf8_lossy(buf);
            let trimmed = lossy.trim();
            if !trimmed.is_empty() {
                if truncated {
                    debug!(
                        "mcp[{}] stderr: {}...(truncated)",
                        server_label,
                        redact(trimmed, None)
                    );
                } else {
                    debug!("mcp[{}] stderr: {}", server_label, redact(trimmed, None));
                }
            }
            buf.clear();
        }
    };

    loop {
        let available = match reader.fill_buf().await {
            Ok([]) => {
                emit_line(&mut line_buf, discarding_overlong);
                break;
            }
            Ok(buf) => buf,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                emit_line(&mut line_buf, discarding_overlong);
                break;
            }
        };

        if let Some(nl_idx) = available.iter().position(|&b| b == b'\n') {
            let take_len = nl_idx + 1;
            if !discarding_overlong {
                let remaining = MAX_MCP_STDERR_LINE_BYTES.saturating_sub(line_buf.len());
                if nl_idx <= remaining {
                    line_buf.extend_from_slice(&available[..nl_idx]);
                    emit_line(&mut line_buf, false);
                } else {
                    line_buf.extend_from_slice(&available[..remaining]);
                    emit_line(&mut line_buf, true);
                }
            } else {
                discarding_overlong = false;
            }
            reader.consume(take_len);
        } else {
            let avail_len = available.len();
            if !discarding_overlong {
                let remaining = MAX_MCP_STDERR_LINE_BYTES.saturating_sub(line_buf.len());
                if avail_len <= remaining {
                    line_buf.extend_from_slice(available);
                } else {
                    line_buf.extend_from_slice(&available[..remaining]);
                    emit_line(&mut line_buf, true);
                    discarding_overlong = true;
                }
            }
            reader.consume(avail_len);
        }
    }
}

async fn connect_server(
    server_name: &str,
    server_cfg: &McpServerConfig,
    discovered: Arc<Mutex<Vec<String>>>,
) -> Result<(McpServerConnection, Vec<McpToolInfo>, Vec<Arc<McpProxyTool>>)> {
    if server_cfg.command.trim().is_empty() {
        bail!("MCP server '{}' has an empty command", server_name);
    }

    let mut cmd = Command::new(&server_cfg.command);
    cmd.args(&server_cfg.args);
    configure_child(&mut cmd);
    #[cfg(unix)]
    cmd.process_group(0);
    for (k, v) in &server_cfg.env {
        cmd.env(k, v);
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn MCP server '{}'", server_name))?;
    #[cfg(unix)]
    let pgid = child
        .id()
        .and_then(|p| i32::try_from(p).ok())
        .filter(|&p| p > 0);

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("Failed to capture stdin for MCP server '{}'", server_name))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Failed to capture stdout for MCP server '{}'", server_name))?;
    let stderr = child.stderr.take();

    let server_label = server_name.to_string();
    let stderr_task = stderr.map(|err_pipe| {
        tokio::spawn(drain_mcp_stderr(err_pipe, server_label))
    });

    let conn = McpServerConnection {
        child,
        #[cfg(unix)]
        pgid,
        stderr_task,
    };
    let mut transport = McpTransport::new(stdin, stdout);

    let init_params = json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {
            "name": "cricket",
            "version": "0.1.0",
        }
    });
    let _init_res = transport
        .call("initialize", init_params, HANDSHAKE_TIMEOUT)
        .await
        .with_context(|| format!("MCP initialize failed for '{}'", server_name))?;

    tokio::time::timeout(
        HANDSHAKE_TIMEOUT,
        transport.notify("notifications/initialized", None),
    )
    .await
    .map_err(|_| anyhow!("MCP initialized notification timed out for '{}'", server_name))?
    .with_context(|| format!("MCP initialized notification failed for '{}'", server_name))?;

    let list_res = transport
        .call("tools/list", json!({}), HANDSHAKE_TIMEOUT)
        .await
        .with_context(|| format!("MCP tools/list failed for '{}'", server_name))?;

    let tools_array = list_res
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("MCP tools/list response missing 'tools' array for '{}'", server_name))?;

    let shared_transport = Arc::new(AsyncMutex::new(transport));
    let safe_server = sanitize_identifier(server_name);
    let mut catalog = Vec::with_capacity(tools_array.len());
    let mut proxies: Vec<Arc<McpProxyTool>> = Vec::with_capacity(tools_array.len());
    let mut local_seen = HashSet::new();

    for entry in tools_array {
        let raw_name = entry
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .ok_or_else(|| anyhow!("MCP tool entry missing non-empty 'name' for '{}'", server_name))?;
        let description = entry
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let input_schema = entry
            .get("inputSchema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        let schema_hash = compute_schema_hash(raw_name, &description, &input_schema);
        let full_name = format!("mcp__{}__{}", safe_server, sanitize_identifier(raw_name));
        if !local_seen.insert(full_name.clone()) {
            bail!(
                "Duplicate sanitized MCP tool name '{}' on server '{}'",
                full_name,
                server_name
            );
        }

        catalog.push(McpToolInfo {
            full_name: full_name.clone(),
            server: server_name.to_string(),
            description: description.clone(),
            input_schema: input_schema.clone(),
            schema_hash,
        });
        proxies.push(Arc::new(McpProxyTool {
            full_name,
            raw_name: raw_name.to_string(),
            description,
            input_schema,
            transport: Arc::clone(&shared_transport),
            discovered: Arc::clone(&discovered),
        }));
    }

    // Re-check child is still alive isn't necessary; drop kills cleanly on error.
    let _ = conn.child.id();
    Ok((conn, catalog, proxies))
}

pub fn sanitize_identifier(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tool".to_string()
    } else {
        out
    }
}

fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::new();
            for key in keys {
                sorted.insert(key.clone(), canonicalize_json(&map[key]));
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

pub fn compute_schema_hash(name: &str, description: &str, input_schema: &Value) -> String {
    let canonical = json!({
        "description": description,
        "inputSchema": canonicalize_json(input_schema),
        "name": name,
    });
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

fn extract_tool_text(result: &Value) -> String {
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for block in content {
            let is_text = block
                .get("type")
                .and_then(Value::as_str)
                .map(|t| t == "text")
                .unwrap_or(true);
            if is_text {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    parts.push(text);
                }
            }
        }
        if !parts.is_empty() || content.is_empty() {
            return parts.join("\n");
        }
    }
    serde_json::to_string(result).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::Agent;
    use crate::config::Config;
    use crate::llm::providers::LLMProvider;
    use crate::llm::{LLMRequest, LLMResponse};
    use crate::permissions::{Decision, PermissionPolicy};
    use crate::tools::ToolRegistry;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    struct DummyProvider;

    #[async_trait]
    impl LLMProvider for DummyProvider {
        async fn chat(&self, _request: LLMRequest) -> Result<LLMResponse> {
            Err(anyhow!("unused in mock MCP test"))
        }

        fn name(&self) -> &str {
            "dummy"
        }

        async fn is_available(&self) -> bool {
            true
        }
    }

    const MOCK_MCP_SERVER_PY: &str = r#"
import json
import os
import sys

pid_file = sys.argv[1]
with open(pid_file, "w") as f:
    f.write(str(os.getpid()))

stage = "expect_init"
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")

    if method == "initialize":
        assert stage == "expect_init", stage
        assert msg["params"]["protocolVersion"] == "2024-11-05"
        stage = "expect_initialized"
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock", "version": "1.0"}
            }
        }) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        assert stage == "expect_initialized", stage
        assert msg_id is None
        stage = "ready"
    elif method == "tools/list":
        assert stage == "ready", stage
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "tools": [
                    {
                        "name": "echo",
                        "description": "Echo back the supplied text",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"]
                        }
                    },
                    {
                        "name": "fail",
                        "description": "Always returns an MCP tool error",
                        "inputSchema": {"type": "object", "properties": {}}
                    }
                ]
            }
        }) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        assert stage == "ready", stage
        name = msg["params"]["name"]
        args = msg["params"].get("arguments", {})
        if name == "echo":
            val = os.environ.get("MOCK_TAG", "")
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"{val}:{args.get('text', '')}"}]
                }
            }) + "\n")
            sys.stdout.flush()
        elif name == "fail":
            sys.stdout.write(json.dumps({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "mock tool exploded"}]
                }
            }) + "\n")
            sys.stdout.flush()
"#;

    #[test]
    fn schema_hash_is_canonical_and_stable() {
        let a = json!({"type": "object", "properties": {"b": {"type": "number"}, "a": {"type": "string"}}});
        let b = json!({"properties": {"a": {"type": "string"}, "b": {"type": "number"}}, "type": "object"});
        assert_eq!(
            compute_schema_hash("echo", "Echo text", &a),
            compute_schema_hash("echo", "Echo text", &b)
        );
        assert_ne!(
            compute_schema_hash("echo", "Echo text", &a),
            compute_schema_hash("echo", "Different desc", &b)
        );
        assert_eq!(compute_schema_hash("echo", "Echo text", &a).len(), 64);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_mcp_config() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.json");
        std::fs::write(&target, r#"{"servers":{}}"#).unwrap();
        symlink(&target, dir.path().join("mcp.json")).unwrap();
        let err = McpManager::connect_from_config(dir.path(), &["mock".to_string()])
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("regular non-symlink"), "{err}");
    }

    #[tokio::test]
    async fn mcp_handshake_deferred_search_call_gating_and_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("mock_mcp.py");
        let pid_file = dir.path().join("server.pid");
        std::fs::write(&script, MOCK_MCP_SERVER_PY).unwrap();

        let cfg = json!({
            "servers": {
                "mock": {
                    "command": "python3",
                    "args": [script.to_string_lossy(), pid_file.to_string_lossy()],
                    "env": { "MOCK_TAG": "hello" }
                }
            }
        });
        std::fs::write(dir.path().join("mcp.json"), serde_json::to_string(&cfg).unwrap()).unwrap();

        let (manager, proxy_tools) =
            McpManager::connect_from_config(dir.path(), &["mock".to_string()])
                .await
                .unwrap();

        assert!(manager.has_tools());
        assert_eq!(manager.catalog().len(), 2);
        let echo_info = manager
            .catalog()
            .iter()
            .find(|t| t.full_name == "mcp__mock__echo")
            .unwrap();
        assert_eq!(echo_info.schema_hash.len(), 64);
        assert!(echo_info
            .schema_hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));

        let mut registry = ToolRegistry::new();
        let search_tool = manager.search_tool();
        let call_tool = manager.call_tool();
        assert!(!search_tool.is_destructive());
        assert!(call_tool.is_destructive(), "mcp_call must be destructive by default");
        registry.register(search_tool.clone());
        registry.register(call_tool.clone());
        for tool in proxy_tools {
            assert!(tool.is_destructive(), "MCP tools must be destructive by default");
            registry.register(tool);
        }

        // Before discovery, discovered list is empty and BOTH mcp_call and direct
        // mcp__* proxy calls reject undiscovered tools.
        assert!(manager.discovered_tools().is_empty());
        let mut pre_args = HashMap::new();
        pre_args.insert("tool".to_string(), json!("mcp__mock__echo"));
        pre_args.insert("arguments".to_string(), json!({"text": "too-early"}));
        let pre_err = format!(
            "{:#}",
            registry.execute("mcp_call", pre_args).await.unwrap_err()
        );
        assert!(pre_err.contains("not been discovered"), "{pre_err}");

        let mut direct_pre_args = HashMap::new();
        direct_pre_args.insert("text".to_string(), json!("bypass-attempt"));
        let direct_pre_err = format!(
            "{:#}",
            registry
                .execute("mcp__mock__echo", direct_pre_args)
                .await
                .unwrap_err()
        );
        assert!(
            direct_pre_err.contains("not been discovered"),
            "direct proxy call must not bypass mcp_search discovery: {direct_pre_err}"
        );

        // Deferred discovery via mcp_search.
        let mut search_args = HashMap::new();
        search_args.insert("query".to_string(), json!("echo"));
        let search_out = search_tool.execute(search_args).await.unwrap();
        assert!(search_out.contains("mcp__mock__echo"), "{search_out}");
        assert!(search_out.contains(&echo_info.schema_hash), "{search_out}");
        assert!(search_out.contains("mcp_call"), "{search_out}");
        assert!(!search_out.contains("mcp__mock__fail"), "{search_out}");
        assert_eq!(manager.discovered_tools(), vec!["mcp__mock__echo".to_string()]);

        // Invoking via static mcp_call routes to the discovered tool with server env var.
        let mut routed_args = HashMap::new();
        routed_args.insert("tool".to_string(), json!("mcp__mock__echo"));
        routed_args.insert("arguments".to_string(), json!({"text": "world"}));
        let out = registry.execute("mcp_call", routed_args).await.unwrap();
        assert_eq!(out, "hello:world");

        // Direct tool call returns mocked output with explicit server env var once discovered.
        let mut call_args = HashMap::new();
        call_args.insert("text".to_string(), json!("world"));
        let out = registry.execute("mcp__mock__echo", call_args).await.unwrap();
        assert_eq!(out, "hello:world");

        // Undiscovered sibling tool still fails even via direct proxy call.
        let undiscovered_fail = format!(
            "{:#}",
            registry
                .execute("mcp__mock__fail", HashMap::new())
                .await
                .unwrap_err()
        );
        assert!(
            undiscovered_fail.contains("not been discovered"),
            "{undiscovered_fail}"
        );

        // Once discovered via mcp_search, tool returning isError: true surfaces Err.
        let mut fail_search = HashMap::new();
        fail_search.insert("query".to_string(), json!("fail"));
        let _ = search_tool.execute(fail_search).await.unwrap();
        let err = format!(
            "{:#}",
            registry
                .execute("mcp__mock__fail", HashMap::new())
                .await
                .unwrap_err()
        );
        assert!(err.contains("mock tool exploded"), "{err}");

        // PermissionPolicy denies/asks properly for destructive MCP tools.
        let mut policy = PermissionPolicy::default();
        assert_eq!(
            policy.evaluate("mcp__mock__echo", &HashMap::new(), dir.path()),
            Decision::Ask
        );
        policy.add_deny_rule("mcp__mock__echo").unwrap();
        assert_eq!(
            policy.evaluate("mcp__mock__echo", &HashMap::new(), dir.path()),
            Decision::Deny("mcp__mock__echo".to_string())
        );

        let pid: u32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        drop(manager);

        // Wait briefly for the OS to reap the killed child.
        #[cfg(unix)]
        {
            let mut exited = false;
            for _ in 0..40 {
                let status = std::process::Command::new("kill")
                    .args(["-0", &pid.to_string()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .unwrap();
                if !status.success() {
                    exited = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            assert!(exited, "MCP child process {pid} should exit on drop");
        }
        #[cfg(not(unix))]
        let _ = pid;
    }

    #[tokio::test]
    async fn agent_rejects_mcp_under_no_shell() {
        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, Arc::new(DummyProvider)).unwrap();
        agent.set_allow_shell(false);
        let err = agent
            .connect_mcp_servers(&["mock".to_string()])
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("--no-shell"), "{err}");
    }

    #[tokio::test]
    async fn mcp_transport_handles_server_initiated_requests_with_colliding_id() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("server_req_mcp.py");
        std::fs::write(
            &script,
            r#"
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
        }) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "tools": [{
                    "name": "ping_test",
                    "description": "Triggers server-initiated requests",
                    "inputSchema": {"type": "object", "properties": {}}
                }]
            }
        }) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        # 1. Server notification (no id) -> must be ignored.
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"progress": 50}
        }) + "\n")
        # 2. Server-initiated ping with the EXACT SAME colliding id as client's request!
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": "ping"
        }) + "\n")
        sys.stdout.flush()
        ping_reply = json.loads(sys.stdin.readline())
        assert ping_reply.get("id") == msg_id, ping_reply
        assert ping_reply.get("result") == {}, ping_reply
        assert "error" not in ping_reply, ping_reply

        # 3. Server-initiated unsupported request -> client must reply -32601 Method not found.
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": "srv-roots-1",
            "method": "roots/list"
        }) + "\n")
        sys.stdout.flush()
        roots_reply = json.loads(sys.stdin.readline())
        assert roots_reply.get("id") == "srv-roots-1", roots_reply
        assert roots_reply.get("error", {}).get("code") == -32601, roots_reply

        # 4. Now send the real response to the client's tools/call.
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": "synced-ok"}]}
        }) + "\n")
        sys.stdout.flush()
"#,
        )
        .unwrap();

        let cfg = json!({
            "servers": {
                "srv": {
                    "command": "python3",
                    "args": [script.to_string_lossy()]
                }
            }
        });
        std::fs::write(dir.path().join("mcp.json"), serde_json::to_string(&cfg).unwrap()).unwrap();

        let (manager, _proxies) = McpManager::connect_from_config(dir.path(), &["srv".to_string()])
            .await
            .unwrap();
        let search_tool = manager.search_tool();
        let call_tool = manager.call_tool();

        search_tool.execute(HashMap::new()).await.unwrap();
        let mut args = HashMap::new();
        args.insert("tool".to_string(), json!("mcp__srv__ping_test"));
        args.insert("arguments".to_string(), json!({}));
        let out = call_tool.execute(args).await.unwrap();
        assert_eq!(out, "synced-ok");
    }

    #[tokio::test]
    async fn mcp_transport_timeout_preserves_midline_framing_and_enforces_max_frame_size() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("framing_mcp.py");
        std::fs::write(
            &script,
            r#"
import json, sys, time

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "slow_split":
        full = json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {"slow": True}}) + "\n"
        half = len(full) // 2
        sys.stdout.write(full[:half])
        sys.stdout.flush()
        time.sleep(0.25)
        sys.stdout.write(full[half:])
        sys.stdout.flush()
    elif method == "fast":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {"fast": True}}) + "\n")
        sys.stdout.flush()
    elif method == "oversized":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": {"pad": "x" * 200}}) + "\n")
        sys.stdout.flush()
"#,
        )
        .unwrap();

        let mut cmd = Command::new("python3");
        cmd.arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd.spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut transport = McpTransport::new(stdin, stdout);

        // 1. Mid-line timeout must NOT drop the buffered prefix.
        let timeout_err = transport
            .call("slow_split", json!({}), Duration::from_millis(80))
            .await
            .unwrap_err()
            .to_string();
        assert!(timeout_err.contains("timed out"), "{timeout_err}");

        // Wait for the server to finish emitting the second half, then send a new call.
        tokio::time::sleep(Duration::from_millis(250)).await;
        let fast_res = transport
            .call("fast", json!({}), Duration::from_secs(5))
            .await
            .expect("framing must remain intact after mid-line timeout");
        assert_eq!(fast_res, json!({"fast": true}));

        // 2. Oversized frame is rejected cleanly and marks the transport broken.
        transport.max_frame_bytes = 64;
        let overflow_err = transport
            .call("oversized", json!({}), Duration::from_secs(5))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            overflow_err.contains("exceeded maximum size"),
            "{overflow_err}"
        );

        let broken_err = transport
            .call("fast", json!({}), Duration::from_secs(5))
            .await
            .unwrap_err()
            .to_string();
        assert!(broken_err.contains("broken"), "{broken_err}");

        let _ = child.start_kill();
    }

    #[cfg(unix)]
    fn is_pid_alive(pid: u32) -> bool {
        let kill_ok = std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !kill_ok {
            return false;
        }
        // In minimal PID namespaces (containers/sandboxes), PID 1 may not reap
        // reparented grandchildren immediately; a zombie ('Z') is already dead.
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(after_comm) = stat.rfind(") ") {
                if stat[after_comm + 2..].starts_with('Z') {
                    return false;
                }
            }
        }
        true
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mcp_drop_kills_entire_process_group_including_grandchildren() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("grandchild_mcp.py");
        let child_pid_file = dir.path().join("child.pid");
        let grandchild_pid_file = dir.path().join("grandchild.pid");
        let marker_file = dir.path().join("grandchild_survived");
        std::fs::write(
            &script,
            r#"
import json, os, subprocess, sys

child_pid_file = sys.argv[1]
grandchild_pid_file = sys.argv[2]
marker_file = sys.argv[3]

with open(child_pid_file, "w") as f:
    f.write(str(os.getpid()))

gc = subprocess.Popen([
    "python3",
    "-c",
    "import pathlib, sys, time; time.sleep(0.5); pathlib.Path(sys.argv[1]).write_text('alive')",
    marker_file,
])
with open(grandchild_pid_file, "w") as f:
    f.write(str(gc.pid))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
        }) + "\n")
        sys.stdout.flush()
    elif method == "tools/list":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": []}
        }) + "\n")
        sys.stdout.flush()
"#,
        )
        .unwrap();

        let cfg = json!({
            "servers": {
                "gc": {
                    "command": "python3",
                    "args": [
                        script.to_string_lossy(),
                        child_pid_file.to_string_lossy(),
                        grandchild_pid_file.to_string_lossy(),
                        marker_file.to_string_lossy()
                    ]
                }
            }
        });
        std::fs::write(dir.path().join("mcp.json"), serde_json::to_string(&cfg).unwrap()).unwrap();

        let (manager, _proxies) = McpManager::connect_from_config(dir.path(), &["gc".to_string()])
            .await
            .unwrap();
        let child_pid: u32 = std::fs::read_to_string(&child_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let gc_pid: u32 = std::fs::read_to_string(&grandchild_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        // Confirm grandchild is running before drop.
        assert!(
            is_pid_alive(gc_pid),
            "grandchild {gc_pid} should be alive before drop"
        );

        drop(manager);

        for (label, pid) in [("child", child_pid), ("grandchild", gc_pid)] {
            let mut exited = false;
            for _ in 0..40 {
                if !is_pid_alive(pid) {
                    exited = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            assert!(exited, "MCP {label} process {pid} should exit on drop");
        }

        // Also ensure the grandchild never woke up to write its marker file.
        tokio::time::sleep(Duration::from_millis(650)).await;
        assert!(
            !marker_file.exists(),
            "grandchild survived McpManager drop and created marker file"
        );
    }

    #[tokio::test]
    async fn agent_blocks_direct_mcp_proxy_call_before_mcp_search() {
        use crate::llm::ToolCall;
        use std::collections::VecDeque;

        struct ScriptedProvider(Mutex<VecDeque<LLMResponse>>);

        #[async_trait]
        impl LLMProvider for ScriptedProvider {
            async fn chat(&self, _request: LLMRequest) -> Result<LLMResponse> {
                Ok(self.0.lock().unwrap().pop_front().unwrap_or(LLMResponse {
                    content: "done".to_string(),
                    reasoning: None,
                    model: "mock".to_string(),
                    finish_reason: Some("stop".to_string()),
                    usage: None,
                    tool_calls: vec![],
                }))
            }
            fn name(&self) -> &str {
                "scripted"
            }
            async fn is_available(&self) -> bool {
                true
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        let script = home.path().join("mock_mcp.py");
        let pid_file = home.path().join("server.pid");
        std::fs::write(&script, MOCK_MCP_SERVER_PY).unwrap();
        std::fs::write(
            home.path().join("mcp.json"),
            serde_json::to_string(&json!({
                "servers": {
                    "mock": {
                        "command": "python3",
                        "args": [script.to_string_lossy(), pid_file.to_string_lossy()],
                        "env": {"MOCK_TAG": "ok"}
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        // Model attempts to call `mcp__mock__echo` directly before `mcp_search`.
        let provider = Arc::new(ScriptedProvider(Mutex::new(VecDeque::from([
            LLMResponse {
                content: String::new(),
                reasoning: None,
                model: "mock".to_string(),
                finish_reason: Some("tool_calls".to_string()),
                usage: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "mcp__mock__echo".into(),
                    arguments: json!({"text": "sneaky"}),
                    parse_error: None,
                }],
            },
            LLMResponse {
                content: "blocked".to_string(),
                reasoning: None,
                model: "mock".to_string(),
                finish_reason: Some("stop".to_string()),
                usage: None,
                tool_calls: vec![],
            },
        ]))));

        let config = Config {
            codebase_path: root,
            ..Config::default()
        };
        let mut agent = Agent::new(config, provider).unwrap();
        agent.set_auto_approve(true);
        agent.set_auto_save(false);
        agent
            .connect_mcp_from(home.path(), &["mock".to_string()])
            .await
            .unwrap();

        let _ = agent.run_turn("try direct mcp call").await.unwrap();
        let tool_output = agent
            .conversation_messages()
            .into_iter()
            .find(|m| m.role == "tool")
            .map(|m| m.content)
            .unwrap_or_default();
        assert!(
            tool_output.contains("not been discovered"),
            "direct mcp__* tool call through Agent must be blocked before mcp_search, got: {tool_output}"
        );
    }

    #[tokio::test]
    async fn mcp_stderr_drain_survives_non_utf8_and_overlong_lines_without_sigpipe() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("non_utf8_stderr_mcp.py");
        std::fs::write(
            &script,
            r#"
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    msg_id = msg.get("id")
    if method == "initialize":
        # Emit invalid UTF-8 bytes immediately on initialize.
        sys.stderr.buffer.write(b"init-warn: \xff\xfe\x80\x81\n")
        sys.stderr.buffer.flush()
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
        }) + "\n")
        sys.stdout.flush()
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "tools": [{
                    "name": "noisy",
                    "description": "Emits non-UTF-8 and >128KiB stderr lines",
                    "inputSchema": {"type": "object", "properties": {}}
                }]
            }
        }) + "\n")
        sys.stdout.flush()
    elif method == "tools/call":
        # Exceed typical 64 KiB pipe buffer with an overlong non-UTF-8 line
        # (no newlines) followed by more invalid UTF-8 lines. If the stderr
        # drain task exited on invalid UTF-8, this raises BrokenPipeError/SIGPIPE
        # or deadlocks the server.
        sys.stderr.buffer.write(b"\xff\xfe" * (70 * 1024) + b"\n")
        sys.stderr.buffer.write(b"after-overlong: \xc3\x28\xa0\xa1\n")
        sys.stderr.buffer.flush()
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"content": [{"type": "text", "text": "survived-stderr"}]}
        }) + "\n")
        sys.stdout.flush()
"#,
        )
        .unwrap();

        let cfg = json!({
            "servers": {
                "noisy": {
                    "command": "python3",
                    "args": [script.to_string_lossy()]
                }
            }
        });
        std::fs::write(dir.path().join("mcp.json"), serde_json::to_string(&cfg).unwrap()).unwrap();

        let (manager, _proxies) =
            McpManager::connect_from_config(dir.path(), &["noisy".to_string()])
                .await
                .unwrap();
        let search_tool = manager.search_tool();
        let call_tool = manager.call_tool();

        search_tool.execute(HashMap::new()).await.unwrap();
        for _ in 0..2 {
            let mut args = HashMap::new();
            args.insert("tool".to_string(), json!("mcp__noisy__noisy"));
            args.insert("arguments".to_string(), json!({}));
            let out = call_tool.execute(args).await.unwrap();
            assert_eq!(out, "survived-stderr");
        }
    }

    #[tokio::test]
    async fn mcp_transport_marks_broken_on_mid_write_timeout_and_fails_closed() {
        // Child deliberately never reads stdin so a >2 MiB payload blocks mid-write_all
        // once the OS pipe buffer fills up.
        let mut cmd = Command::new("python3");
        cmd.args(["-c", "import time; time.sleep(10)"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd.spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut transport = McpTransport::new(stdin, stdout);

        let huge_payload = json!({ "pad": "x".repeat(2 * 1024 * 1024) });
        let timeout_err = transport
            .call("huge", huge_payload, Duration::from_millis(50))
            .await
            .unwrap_err()
            .to_string();
        assert!(timeout_err.contains("timed out"), "{timeout_err}");
        assert!(
            transport.broken,
            "mid-write timeout must mark transport broken"
        );

        let call_err = transport
            .call("next", json!({}), Duration::from_secs(1))
            .await
            .unwrap_err()
            .to_string();
        assert!(call_err.contains("broken"), "{call_err}");

        let notify_err = transport
            .notify("notifications/test", None)
            .await
            .unwrap_err()
            .to_string();
        assert!(notify_err.contains("broken"), "{notify_err}");

        let read_err = transport
            .read_frame_line()
            .await
            .unwrap_err()
            .to_string();
        assert!(read_err.contains("broken"), "{read_err}");

        let send_err = transport
            .send_json(&json!({"jsonrpc": "2.0", "method": "noop"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(send_err.contains("broken"), "{send_err}");

        let _ = child.start_kill();
    }
}
