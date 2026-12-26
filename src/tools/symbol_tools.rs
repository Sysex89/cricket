use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::ast::{
    display_source_path, resolve_source_targets, ParsedFile, Reference, Symbol, SymbolKind,
    SUPPORTED_EXTENSIONS_HELP,
};
use super::file_tools::line_hash;
use super::{offload::truncate_or_offload, Tool};

const DEFAULT_MAX_RESULTS: usize = 20;
const MAX_INLINE_BODIES: usize = 3;
const MAX_BODY_LINES: usize = 120;
const MAX_SYMBOL_OUTPUT_CHARS: usize = 14_000;
const MAX_SUGGESTIONS: usize = 5;

/// Read-only AST navigation tool for jumping directly to symbol definitions
/// (with `LINE:HASH|content` anchors compatible with `edit_file`) or finding
/// AST identifier references (excluding comments and string literals).
#[derive(Debug, Clone, Default)]
pub struct FindSymbolTool {
    codebase_root: Option<PathBuf>,
}

impl FindSymbolTool {
    pub fn with_root(codebase_root: PathBuf) -> Self {
        Self {
            codebase_root: Some(codebase_root),
        }
    }
}

#[async_trait]
impl Tool for FindSymbolTool {
    fn name(&self) -> &str {
        "find_symbol"
    }

    fn description(&self) -> &str {
        "Find symbol definitions (returning full bodies in LINE:HASH|content format for edit_file) or AST identifier references (excluding comments and strings)"
    }

    fn parameters(&self) -> &str {
        r#"{"name": "string (required) - Symbol name or qualified name (e.g. 'run_turn' or 'Agent::run_turn')", "mode": "string (optional, default: 'definition') - 'definition' or 'references'", "path": "string (optional, default: '.') - File or directory to search", "max_results": "integer (optional, default: 20) - Maximum matches to return"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Symbol name or qualified name (e.g. 'execute' or 'Runner::execute')"
                },
                "mode": {
                    "type": "string",
                    "enum": ["definition", "references"],
                    "description": "'definition' (default) returns symbol bodies with LINE:HASH anchors; 'references' returns AST usages"
                },
                "path": {
                    "type": "string",
                    "description": "File or directory to search (default: '.')"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matches to return (default: 20)"
                }
            },
            "required": ["name"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let name = args
            .get("name")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: name"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'name' must be a string"))?;

        let mode = match args.get("mode") {
            None => "definition",
            Some(v) => v
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Parameter 'mode' must be a string"))?,
        };

        let path = match args.get("path") {
            None => ".",
            Some(v) => v
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?,
        };

        let max_results = match args.get("max_results") {
            None => DEFAULT_MAX_RESULTS,
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("Parameter 'max_results' must be a non-negative integer")
                })?;
                usize::try_from(n).unwrap_or(usize::MAX)
            }
        };

        find_symbol_in(name, mode, path, max_results, self.codebase_root.as_deref())
    }
}

fn normalize_qualified(s: &str) -> String {
    s.trim().replace("::", ".")
}

fn leaf_identifier(name: &str) -> &str {
    name.trim()
        .rsplit(|c| c == ':' || c == '.')
        .find(|part| !part.is_empty())
        .unwrap_or(name.trim())
}

fn symbol_matches_query(sym: &Symbol, query: &str, query_is_qualified: bool) -> bool {
    if query_is_qualified {
        let norm_query = normalize_qualified(query);
        let norm_sym = normalize_qualified(&sym.qualified_name);
        norm_sym == norm_query
            || norm_sym
                .strip_suffix(&norm_query)
                .is_some_and(|prefix| prefix.ends_with('.'))
    } else {
        sym.name == query
    }
}

fn format_anchored_body(
    content: &str,
    start_line: usize,
    end_line: usize,
    read_path: &str,
) -> String {
    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    if total == 0 || start_line == 0 || start_line > total {
        return String::new();
    }
    let start_idx = start_line - 1;
    let end_idx = end_line.min(total);
    let shown_end = (start_idx + MAX_BODY_LINES).min(end_idx);

    let mut out = String::new();
    for (idx, line) in lines[start_idx..shown_end].iter().enumerate() {
        let line_no = start_idx + idx + 1;
        out.push_str(&format!("{}:{}|{}\n", line_no, line_hash(line), line));
    }
    if shown_end < end_idx {
        let omitted = end_idx - shown_end;
        out.push_str(&format!(
            "... ({} more lines omitted; use read_file(path='{}', offset={}, limit={}) to read the rest)\n",
            omitted, read_path, shown_end, omitted
        ));
    }
    out
}

fn normalize_slash_path(path: &Path) -> String {
    let mut s = path.to_string_lossy().replace('\\', "/");
    while let Some(stripped) = s.strip_prefix("./") {
        s = stripped.to_string();
    }
    s
}

/// Produce a caller-usable path (normalized with `/`) suitable for passing back
/// to `read_file(path='...')`. Prefers a path relative to `codebase_root` when
/// available, otherwise returns the normalized path to the matched file.
fn read_hint_path(file_path: &Path, codebase_root: Option<&Path>) -> String {
    if let Some(root) = codebase_root {
        if let Ok(rel) = file_path.strip_prefix(root) {
            return normalize_slash_path(rel);
        }
        if let Ok(canon_root) = fs::canonicalize(root) {
            if let Ok(rel) = file_path.strip_prefix(&canon_root) {
                return normalize_slash_path(rel);
            }
        }
    }
    normalize_slash_path(file_path)
}

/// Look up symbol definitions or AST identifier references under `path`.
#[cfg(test)]
pub fn find_symbol(name: &str, mode: &str, path: &str, max_results: usize) -> Result<String> {
    find_symbol_in(name, mode, path, max_results, None)
}

fn find_symbol_in(
    name: &str,
    mode: &str,
    path: &str,
    max_results: usize,
    codebase_root: Option<&Path>,
) -> Result<String> {
    let query = name.trim();
    if query.is_empty() {
        anyhow::bail!("Parameter 'name' cannot be empty");
    }

    match mode {
        "definition" | "definitions" | "def" => {
            find_definitions(query, path, max_results, codebase_root)
        }
        "references" | "reference" | "refs" | "ref" => find_references(query, path, max_results),
        other => anyhow::bail!(
            "Invalid mode '{}': expected 'definition' or 'references'",
            other
        ),
    }
}

struct DefMatch {
    display_path: String,
    read_path: String,
    symbol: Symbol,
    content: String,
}

fn find_definitions(
    query: &str,
    path: &str,
    max_results: usize,
    codebase_root: Option<&Path>,
) -> Result<String> {
    let target = Path::new(path);
    let targets = resolve_source_targets(path)?;

    if targets.unsupported_single_file {
        return Ok(format!(
            "=== Symbol Definition: {} (0 matches) ===\nUnsupported file type (supported: {}).",
            query, SUPPORTED_EXTENSIONS_HELP
        ));
    }

    if targets.files.is_empty() {
        return Ok(format!(
            "=== Symbol Definition: {} (0 matches) ===\nNo supported source files found under '{}'.",
            query, path
        ));
    }

    let query_is_qualified = query.contains("::") || query.contains('.');
    let query_lower = normalize_qualified(query).to_ascii_lowercase();

    let mut primary_matches: Vec<DefMatch> = Vec::new();
    let mut impl_fallback: Vec<DefMatch> = Vec::new();
    let mut suggestions: Vec<(String, String, usize)> = Vec::new();

    for (file_path, lang) in &targets.files {
        let content = match fs::read_to_string(file_path) {
            Ok(c) => c,
            Err(e) if targets.is_single_file => {
                return Err(e).with_context(|| format!("Failed to read file: {}", path));
            }
            Err(e) => {
                log::warn!("Failed to read file {}: {}", file_path.display(), e);
                continue;
            }
        };

        let parsed = ParsedFile::parse(*lang, &content);
        let display = display_source_path(target, file_path, targets.is_single_file);
        let read_path = read_hint_path(file_path, codebase_root);

        for sym in parsed.symbols {
            if symbol_matches_query(&sym, query, query_is_qualified) {
                if sym.kind == SymbolKind::Impl {
                    impl_fallback.push(DefMatch {
                        display_path: display.clone(),
                        read_path: read_path.clone(),
                        symbol: sym,
                        content: content.clone(),
                    });
                } else {
                    primary_matches.push(DefMatch {
                        display_path: display.clone(),
                        read_path: read_path.clone(),
                        symbol: sym,
                        content: content.clone(),
                    });
                }
            } else if sym.kind != SymbolKind::Impl && suggestions.len() < MAX_SUGGESTIONS * 2 {
                let sym_lower = normalize_qualified(&sym.qualified_name).to_ascii_lowercase();
                let short_lower = sym.name.to_ascii_lowercase();
                if sym_lower.contains(&query_lower) || short_lower.contains(&query_lower) {
                    suggestions.push((sym.qualified_name, display.clone(), sym.start_line));
                }
            }
        }
    }

    let matches = if !primary_matches.is_empty() {
        primary_matches
    } else {
        impl_fallback
    };

    if matches.is_empty() {
        let mut out = format!(
            "=== Symbol Definition: {} (0 matches) ===\nNo definition found for '{}' under '{}'.",
            query, query, path
        );
        if !suggestions.is_empty() {
            out.push_str("\nSimilar symbols:");
            for (qname, file, line) in suggestions.into_iter().take(MAX_SUGGESTIONS) {
                out.push_str(&format!("\n  {} ({}:L{})", qname, file, line));
            }
        }
        return Ok(out);
    }

    let total = matches.len();
    let shown = total.min(max_results);
    let match_word = if total == 1 { "match" } else { "matches" };
    let mut output = format!(
        "=== Symbol Definition: {} ({} {}) ===\n",
        query, total, match_word
    );

    if shown == 0 {
        output.push_str(&format!(
            "... ({} {} omitted; max_results=0)",
            total, match_word
        ));
        return Ok(output);
    }

    let inline_count = shown.min(MAX_INLINE_BODIES);
    for m in &matches[..inline_count] {
        let start = m.symbol.outer_start_line;
        let end = m.symbol.end_line;
        output.push_str(&format!(
            "\n--- {}:L{}-L{} ({} {}) ---\n",
            m.display_path,
            start,
            end,
            m.symbol.kind.label(),
            m.symbol.qualified_name
        ));
        output.push_str(&format_anchored_body(&m.content, start, end, &m.read_path));
    }

    if shown > inline_count {
        output.push_str(
            "\nAdditional definitions (narrow 'path' or use a qualified name to view bodies):\n",
        );
        for m in &matches[inline_count..shown] {
            output.push_str(&format!(
                "  {}:L{}-L{} ({} {}): {}\n",
                m.display_path,
                m.symbol.start_line,
                m.symbol.end_line,
                m.symbol.kind.label(),
                m.symbol.qualified_name,
                m.symbol.signature
            ));
        }
    }

    let omitted = total - shown;
    if omitted > 0 {
        let word = if omitted == 1 { "match" } else { "matches" };
        output.push_str(&format!(
            "... ({} more {} omitted; max_results={})",
            omitted, word, max_results
        ));
    }

    if targets.walk_capped {
        output.push_str("\n(Note: directory scan reached file limit; narrow 'path' for full coverage)");
    }

    Ok(truncate_or_offload("find_symbol", &output, MAX_SYMBOL_OUTPUT_CHARS))
}

fn find_references(query: &str, path: &str, max_results: usize) -> Result<String> {
    let target = Path::new(path);
    let targets = resolve_source_targets(path)?;

    let ident = leaf_identifier(query);
    let stripped_qualifier = ident != query;

    if targets.unsupported_single_file {
        return Ok(format!(
            "=== Symbol References: {} (0 matches) ===\nUnsupported file type (supported: {}).",
            query, SUPPORTED_EXTENSIONS_HELP
        ));
    }

    if targets.files.is_empty() {
        return Ok(format!(
            "=== Symbol References: {} (0 matches) ===\nNo supported source files found under '{}'.",
            query, path
        ));
    }

    let mut grouped: Vec<(String, Vec<Reference>)> = Vec::new();
    let mut total_matches: usize = 0;

    for (file_path, lang) in &targets.files {
        let content = match fs::read_to_string(file_path) {
            Ok(c) => c,
            Err(e) if targets.is_single_file => {
                return Err(e).with_context(|| format!("Failed to read file: {}", path));
            }
            Err(e) => {
                log::warn!("Failed to read file {}: {}", file_path.display(), e);
                continue;
            }
        };

        // Fast precheck: skip parsing files that don't even contain the identifier substring.
        if !content.contains(ident) {
            continue;
        }

        let parsed = ParsedFile::parse(*lang, &content);
        let refs = parsed.find_references(&content, ident);
        if !refs.is_empty() {
            total_matches += refs.len();
            let display = display_source_path(target, file_path, targets.is_single_file);
            grouped.push((display, refs));
        }
    }

    if total_matches == 0 {
        return Ok(format!(
            "=== Symbol References: {} (0 matches) ===\nNo AST references found for '{}' under '{}'.",
            query, ident, path
        ));
    }

    let match_word = if total_matches == 1 { "match" } else { "matches" };
    let file_word = if grouped.len() == 1 { "file" } else { "files" };
    let mut output = if stripped_qualifier {
        format!(
            "=== Symbol References: {} ({} {} across {} {}; matching AST identifier '{}') ===\n",
            query,
            total_matches,
            match_word,
            grouped.len(),
            file_word,
            ident
        )
    } else {
        format!(
            "=== Symbol References: {} ({} {} across {} {}) ===\n",
            query,
            total_matches,
            match_word,
            grouped.len(),
            file_word
        )
    };

    let mut emitted = 0usize;
    for (display, refs) in &grouped {
        if emitted >= max_results {
            break;
        }
        output.push_str(&format!("{}:\n", display));
        for r in refs {
            if emitted >= max_results {
                break;
            }
            output.push_str(&format!("  L{}:{}: {}\n", r.line, r.column, r.text));
            emitted += 1;
        }
    }

    let omitted = total_matches.saturating_sub(emitted);
    if omitted > 0 {
        let word = if omitted == 1 { "reference" } else { "references" };
        output.push_str(&format!(
            "... ({} more {} omitted; max_results={})",
            omitted, word, max_results
        ));
    }

    if targets.walk_capped {
        output.push_str("\n(Note: directory scan reached file limit; narrow 'path' for full coverage)");
    }

    Ok(truncate_or_offload("find_symbol", &output, MAX_SYMBOL_OUTPUT_CHARS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_qualified_and_unqualified_definitions_with_edit_anchors() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::write(
            root.join("worker.rs"),
            "\
#[derive(Debug)]
pub struct Worker {
    id: usize,
}

impl Worker {
    pub fn run(&self) -> usize {
        self.id + 1
    }
}
",
        )
        .unwrap();

        fs::write(
            root.join("other.rs"),
            "\
pub struct Other;
impl Other {
    pub fn run(&self) -> usize {
        42
    }
}
",
        )
        .unwrap();

        // Qualified lookup hits only Worker::run with exact LINE:HASH|content anchors.
        let out = find_symbol("Worker::run", "definition", &root.to_string_lossy(), 20).unwrap();
        assert!(out.contains("(1 match)"), "got:\n{out}");
        assert!(out.contains("worker.rs:L7-L9 (method Worker::run)"), "got:\n{out}");
        let expected_line = format!("7:{}|    pub fn run(&self) -> usize {{", line_hash("    pub fn run(&self) -> usize {"));
        assert!(out.contains(&expected_line), "got:\n{out}");
        assert!(!out.contains("Other::run"), "got:\n{out}");

        // Struct lookup returns struct Worker (including #[derive(Debug)]), not impl Worker.
        let struct_out = find_symbol("Worker", "definition", &root.to_string_lossy(), 20).unwrap();
        assert!(struct_out.contains("(1 match)"), "got:\n{struct_out}");
        assert!(struct_out.contains("worker.rs:L1-L4 (struct Worker)"), "got:\n{struct_out}");
        assert!(struct_out.contains("#[derive(Debug)]"), "got:\n{struct_out}");

        // Unqualified lookup returns both `run` methods.
        let both = find_symbol("run", "definition", &root.to_string_lossy(), 20).unwrap();
        assert!(both.contains("(2 matches)"), "got:\n{both}");
        assert!(both.contains("Worker::run"), "got:\n{both}");
        assert!(both.contains("Other::run"), "got:\n{both}");
    }

    #[test]
    fn suggests_similar_symbols_when_missing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("lib.rs"), "pub fn compute_score() -> i32 { 7 }\n").unwrap();

        let out = find_symbol("compute", "definition", &root.to_string_lossy(), 20).unwrap();
        assert!(out.contains("(0 matches)"), "got:\n{out}");
        assert!(out.contains("Similar symbols:"), "got:\n{out}");
        assert!(out.contains("compute_score (lib.rs:L1)"), "got:\n{out}");
    }

    #[test]
    fn finds_ast_references_excluding_comments_strings_and_definitions() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::write(
            root.join("core.rs"),
            "\
// Engine is mentioned in a comment
pub struct Engine {
    label: &'static str,
}
impl Engine {
    pub fn start(&self) {
        let _ = \"Engine\";
    }
}
",
        )
        .unwrap();

        fs::write(
            root.join("main.rs"),
            "\
fn boot(e: &Engine) {
    // e.start() in comment
    let s = \"start\";
    e.start();
}
",
        )
        .unwrap();

        let eng_refs = find_symbol("Engine", "references", &root.to_string_lossy(), 20).unwrap();
        assert!(eng_refs.contains("(2 matches across 2 files)"), "got:\n{eng_refs}");
        assert!(eng_refs.contains("L5:6: impl Engine {"), "got:\n{eng_refs}");
        assert!(eng_refs.contains("L1:13: fn boot(e: &Engine) {"), "got:\n{eng_refs}");
        assert!(!eng_refs.contains("mentioned in a comment"), "got:\n{eng_refs}");
        assert!(!eng_refs.contains("pub struct Engine"), "got:\n{eng_refs}");

        let start_refs =
            find_symbol("Engine::start", "references", &root.to_string_lossy(), 20).unwrap();
        assert!(start_refs.contains("(1 match across 1 file; matching AST identifier 'start')"), "got:\n{start_refs}");
        assert!(start_refs.contains("L4:7: e.start();"), "got:\n{start_refs}");
        assert!(!start_refs.contains("in comment"), "got:\n{start_refs}");
        assert!(!start_refs.contains("let s ="), "got:\n{start_refs}");
    }

    #[test]
    fn blocks_secrets_and_symlinks_and_validates_args() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::write(root.join("key.mistral"), "secret\n").unwrap();

        assert!(find_symbol("foo", "definition", &root.join("key.mistral").to_string_lossy(), 20).is_err());
        assert!(find_symbol("", "definition", &root.to_string_lossy(), 20).is_err());
        assert!(find_symbol("foo", "invalid_mode", &root.to_string_lossy(), 20).is_err());
    }

    #[test]
    fn respects_max_results_and_caps_inline_bodies() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        for i in 0..5 {
            fs::write(
                root.join(format!("m{}.rs", i)),
                format!("pub struct S{i};\nimpl S{i} {{\n    pub fn ping(&self) -> usize {{ {i} }}\n}}\n"),
            )
            .unwrap();
        }

        let out = find_symbol("ping", "definition", &root.to_string_lossy(), 4).unwrap();
        assert!(out.contains("(5 matches)"), "got:\n{out}");
        assert!(out.contains("Additional definitions"), "got:\n{out}");
        assert!(out.contains("... (1 more match omitted; max_results=4)"), "got:\n{out}");
    }

    #[test]
    fn truncated_body_read_file_hint_uses_caller_usable_path_for_subdir_and_single_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src/tools")).unwrap();

        let mut body = String::from("pub fn big_func() -> usize {\n    let mut x = 0;\n");
        for i in 0..150 {
            body.push_str(&format!("    x += {};\n", i));
        }
        body.push_str("    x\n}\n");

        let file = root.join("src/tools/big.rs");
        fs::write(&file, &body).unwrap();

        // With codebase_root (as Agent invokes FindSymbolTool after resolving path),
        // both subdirectory and single-file queries emit workspace-relative paths.
        let sub_out = find_symbol_in(
            "big_func",
            "definition",
            &root.join("src/tools").to_string_lossy(),
            20,
            Some(root),
        )
        .unwrap();
        assert!(
            sub_out.contains("use read_file(path='src/tools/big.rs', offset=120,"),
            "expected workspace-relative subdir read_file hint, got:\n{sub_out}"
        );

        let file_out = find_symbol_in(
            "big_func",
            "definition",
            &file.to_string_lossy(),
            20,
            Some(root),
        )
        .unwrap();
        assert!(
            file_out.contains("use read_file(path='src/tools/big.rs', offset=120,"),
            "expected workspace-relative single-file read_file hint, got:\n{file_out}"
        );

        // Without codebase_root, the hint still contains the full usable path
        // (not the stripped basename `big.rs`).
        let direct_out =
            find_symbol("big_func", "definition", &root.join("src/tools").to_string_lossy(), 20)
                .unwrap();
        let expected_full = file.to_string_lossy().replace('\\', "/");
        assert!(
            direct_out.contains(&format!("use read_file(path='{expected_full}', offset=120,")),
            "expected usable full path hint, got:\n{direct_out}"
        );
    }
}
