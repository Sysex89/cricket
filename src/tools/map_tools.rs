use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use super::ast::{
    display_source_path, resolve_source_targets, ParsedFile, Symbol, SymbolKind,
    SUPPORTED_EXTENSIONS_HELP,
};
use super::{offload::truncate_or_offload, Tool};

const DEFAULT_MAX_FILES: usize = 40;
const DEFAULT_MAX_SYMBOLS_PER_FILE: usize = 25;
const MAX_MAP_OUTPUT_CHARS: usize = 12_000;

/// Read-only tool that produces a compact, AST-based line-numbered outline of
/// symbol declarations across a file or directory.
#[derive(Debug, Clone)]
pub struct RepoMapTool;

#[async_trait]
impl Tool for RepoMapTool {
    fn name(&self) -> &str {
        "repo_map"
    }

    fn description(&self) -> &str {
        "Return an AST outline of functions, methods, types, and classes with line numbers and spans (ranked by cross-file references when truncated)"
    }

    fn parameters(&self) -> &str {
        r#"{"path": "string (optional, default: '.') - File or directory to map", "max_files": "integer (optional, default: 40) - Maximum files to include", "max_symbols_per_file": "integer (optional, default: 25) - Maximum symbols per file"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File or directory to map (default: '.')"},
                "max_files": {"type": "integer", "description": "Maximum files to include (default: 40)"},
                "max_symbols_per_file": {"type": "integer", "description": "Maximum symbols per file (default: 25)"}
            }
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let path = match args.get("path") {
            None => ".",
            Some(v) => v
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("Parameter 'path' must be a string"))?,
        };

        let max_files = match args.get("max_files") {
            None => DEFAULT_MAX_FILES,
            Some(v) => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("Parameter 'max_files' must be a non-negative integer"))?;
                usize::try_from(n).unwrap_or(usize::MAX)
            }
        };

        let max_symbols_per_file = match args.get("max_symbols_per_file") {
            None => DEFAULT_MAX_SYMBOLS_PER_FILE,
            Some(v) => {
                let n = v.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("Parameter 'max_symbols_per_file' must be a non-negative integer")
                })?;
                usize::try_from(n).unwrap_or(usize::MAX)
            }
        };

        build_repo_map(path, max_files, max_symbols_per_file)
    }
}

struct MappedFile {
    path: PathBuf,
    display: String,
    parsed: ParsedFile,
    content: String,
    score: usize,
}

fn format_symbol_line(sym: &Symbol) -> String {
    let indent = "  ".repeat(1 + sym.depth.min(3));
    if sym.end_line > sym.start_line {
        format!(
            "{}L{}: {} [L{}-L{}]\n",
            indent, sym.start_line, sym.signature, sym.start_line, sym.end_line
        )
    } else {
        format!("{}L{}: {}\n", indent, sym.start_line, sym.signature)
    }
}

/// Rank files by how many *other* files reference their defined symbols so that
/// central definitions surface first when a repo exceeds `max_files`.
fn compute_cross_file_scores(mapped: &mut [MappedFile]) -> bool {
    // Map each defined symbol name (len >= 3 to ignore noise like `id`/`fn`) to
    // the file indices that define it.
    let mut definers: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, file) in mapped.iter().enumerate() {
        let mut local_defs: HashSet<&str> = HashSet::new();
        for sym in &file.parsed.symbols {
            if sym.kind == SymbolKind::Impl || sym.name.len() < 3 {
                continue;
            }
            if local_defs.insert(sym.name.as_str()) {
                definers.entry(sym.name.clone()).or_default().push(idx);
            }
        }
    }

    // For each file, collect distinct identifiers it references and credit each
    // defining file (other than itself) once per referencing file per symbol.
    let mut any_nonzero = false;
    let mut scores = vec![0usize; mapped.len()];
    for (ref_idx, file) in mapped.iter().enumerate() {
        let refs = file.parsed.referenced_identifiers(&file.content);
        for ident in refs {
            let Some(def_files) = definers.get(&ident) else {
                continue;
            };
            // Skip ubiquitous names defined in many files (e.g. `new`, `default`).
            if def_files.len() > 8 {
                continue;
            }
            for &def_idx in def_files {
                if def_idx != ref_idx {
                    scores[def_idx] += 1;
                    any_nonzero = true;
                }
            }
        }
    }

    for (file, score) in mapped.iter_mut().zip(scores) {
        file.score = score;
    }
    any_nonzero
}

/// Build a compact AST symbol map for a file or directory.
pub fn build_repo_map(
    path: &str,
    max_files: usize,
    max_symbols_per_file: usize,
) -> Result<String> {
    let target = Path::new(path);
    let targets = resolve_source_targets(path)?;

    if targets.unsupported_single_file {
        return Ok(format!(
            "=== Repo Map: {} (0 files) ===\nUnsupported file type (supported: {}).",
            path, SUPPORTED_EXTENSIONS_HELP
        ));
    }

    if targets.files.is_empty() {
        return Ok(format!(
            "=== Repo Map: {} (0 files) ===\nNo supported source files found.",
            path
        ));
    }

    let mut mapped: Vec<MappedFile> = Vec::new();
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
        if parsed.symbols.is_empty() {
            continue;
        }

        let display = display_source_path(target, file_path, targets.is_single_file);
        mapped.push(MappedFile {
            path: file_path.clone(),
            display,
            parsed,
            content,
            score: 0,
        });
    }

    let total_with_symbols = mapped.len();
    let mut ranked = false;
    let omitted_files = total_with_symbols.saturating_sub(max_files);

    if max_files == 0 {
        mapped.clear();
    } else if total_with_symbols > max_files {
        ranked = compute_cross_file_scores(&mut mapped);
        if ranked {
            mapped.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.path.cmp(&b.path)));
        }
        mapped.truncate(max_files);
    }

    let mut sections: Vec<String> = Vec::with_capacity(mapped.len());
    for file in &mapped {
        let mut section = format!("{}:\n", file.display);
        let shown = file.parsed.symbols.len().min(max_symbols_per_file);
        for sym in &file.parsed.symbols[..shown] {
            section.push_str(&format_symbol_line(sym));
        }
        let omitted_syms = file.parsed.symbols.len() - shown;
        if omitted_syms > 0 {
            let word = if omitted_syms == 1 { "symbol" } else { "symbols" };
            section.push_str(&format!("  ... ({} more {} omitted)\n", omitted_syms, word));
        }
        sections.push(section);
    }

    let file_word = if sections.len() == 1 { "file" } else { "files" };
    let mut output = format!(
        "=== Repo Map: {} ({} {}) ===\n",
        path,
        sections.len(),
        file_word
    );

    if sections.is_empty() && omitted_files == 0 {
        output.push_str("No symbols found.");
    } else {
        for section in &sections {
            output.push_str(section);
        }
        if omitted_files > 0 {
            let word = if omitted_files == 1 { "file" } else { "files" };
            if ranked {
                output.push_str(&format!(
                    "... ({} more {} omitted; max_files={}, ranked by cross-file references)",
                    omitted_files, word, max_files
                ));
            } else {
                output.push_str(&format!(
                    "... ({} more {} omitted; max_files={})",
                    omitted_files, word, max_files
                ));
            }
        }
        if targets.walk_capped {
            output.push_str("\n(Note: directory scan reached file limit; narrow 'path' for full coverage)");
        }
    }

    Ok(truncate_or_offload("repo_map", &output, MAX_MAP_OUTPUT_CHARS))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_symbols_across_supported_languages() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::write(
            root.join("lib.rs"),
            "\
pub enum TaskKind { A, B }
pub(crate) struct Runner {
    id: usize,
}
pub trait Worker: Send {
    fn step(&self);
}
impl Runner {
    pub async fn execute(&self) -> Result<()> {
        Ok(())
    }
}
impl<T> Worker for Box<T> {}
unsafe extern \"C\" fn ffi_hook() {}
pub const MAX_ITEMS: usize = 8;
pub type Alias = usize;
mod inner;
const { let _ = 1; }
",
        )
        .unwrap();

        fs::write(
            root.join("app.py"),
            "\
class Service:
    def start(self):
        pass

    async def stop(self) -> None:
        pass

def helper(x):
    return x
",
        )
        .unwrap();

        fs::write(
            root.join("web.ts"),
            "\
export interface Config {
    host: string;
}
export type Mode = 'dev' | 'prod';
export class Client {}
export function connect(url: string) {
    return url;
}
export const handler = (req: Request) => {};
export let count = 0;
const localVar = 1;
function helper() {}
",
        )
        .unwrap();

        fs::write(
            root.join("main.go"),
            "\
package main

type Server struct {
    addr string
}
type Handler interface {
    Serve()
}
func (s *Server) Start() error {
    return nil
}
func main() {}
",
        )
        .unwrap();

        fs::write(
            root.join("engine.cpp"),
            "\
struct Vec2 {
    float x, y;
};
class Engine : public Base {
};
enum class State {
    Idle,
};
int main(int argc, char** argv) {
    if (argc > 1) {
        return 1;
    }
    for (int i = 0; i < argc; ++i) {}
    while (false) {}
    switch (argc) {}
    int x = compute(argc);
    return x;
}
const char* get_name() {
    return \"ok\";
}
",
        )
        .unwrap();

        fs::write(
            root.join("player.gd"),
            "\
class_name Player
signal health_changed(value: int)
class Inner:
    pass
func _ready() -> void:
    pass
",
        )
        .unwrap();

        let out = build_repo_map(&root.to_string_lossy(), 40, 25).unwrap();
        assert!(out.contains("=== Repo Map:"), "got:\n{out}");
        assert!(out.contains("(6 files)"), "got:\n{out}");

        // Rust
        assert!(out.contains("L1: pub enum TaskKind"), "got:\n{out}");
        assert!(out.contains("L2: pub(crate) struct Runner [L2-L4]"), "got:\n{out}");
        assert!(out.contains("L5: pub trait Worker: Send [L5-L7]"), "got:\n{out}");
        assert!(out.contains("    L6: fn step(&self)"), "got:\n{out}");
        assert!(out.contains("L8: impl Runner [L8-L12]"), "got:\n{out}");
        assert!(
            out.contains("    L9: pub async fn execute(&self) -> Result<()> [L9-L11]"),
            "got:\n{out}"
        );
        assert!(out.contains("L13: impl<T> Worker for Box<T>"), "got:\n{out}");
        assert!(!out.contains("L13: impl<T> Worker for Box<T> {}"), "got:\n{out}");
        assert!(out.contains("L14: unsafe extern \"C\" fn ffi_hook()"), "got:\n{out}");
        assert!(out.contains("L15: pub const MAX_ITEMS: usize = 8"), "got:\n{out}");
        assert!(out.contains("L16: pub type Alias = usize"), "got:\n{out}");
        assert!(out.contains("L17: mod inner"), "got:\n{out}");
        assert!(!out.contains("const {"), "got:\n{out}");

        // Python
        assert!(out.contains("L1: class Service [L1-L6]"), "got:\n{out}");
        assert!(out.contains("    L2: def start(self) [L2-L3]"), "got:\n{out}");
        assert!(out.contains("    L5: async def stop(self) -> None [L5-L6]"), "got:\n{out}");
        assert!(out.contains("L8: def helper(x) [L8-L9]"), "got:\n{out}");

        // TypeScript
        assert!(out.contains("L1: export interface Config [L1-L3]"), "got:\n{out}");
        assert!(out.contains("L4: export type Mode = 'dev' | 'prod'"), "got:\n{out}");
        assert!(out.contains("L5: export class Client"), "got:\n{out}");
        assert!(!out.contains("L5: export class Client {}"), "got:\n{out}");
        assert!(out.contains("L6: export function connect(url: string) [L6-L8]"), "got:\n{out}");
        assert!(out.contains("L9: export const handler = (req: Request) =>"), "got:\n{out}");
        assert!(out.contains("L10: export let count = 0"), "got:\n{out}");
        assert!(!out.contains("localVar"), "got:\n{out}");
        assert!(out.contains("L12: function helper()"), "got:\n{out}");

        // Go
        assert!(out.contains("L3: type Server struct [L3-L5]"), "got:\n{out}");
        assert!(out.contains("L6: type Handler interface [L6-L8]"), "got:\n{out}");
        assert!(out.contains("L9: func (s *Server) Start() error [L9-L11]"), "got:\n{out}");
        assert!(out.contains("L12: func main()"), "got:\n{out}");

        // C++
        assert!(out.contains("L1: struct Vec2 [L1-L3]"), "got:\n{out}");
        assert!(out.contains("L4: class Engine : public Base [L4-L5]"), "got:\n{out}");
        assert!(out.contains("L6: enum class State [L6-L8]"), "got:\n{out}");
        assert!(out.contains("L9: int main(int argc, char** argv) [L9-L18]"), "got:\n{out}");
        assert!(out.contains("L19: const char* get_name() [L19-L21]"), "got:\n{out}");
        assert!(!out.contains("if (argc"));
        assert!(!out.contains("for (int"));
        assert!(!out.contains("while (false)"));
        assert!(!out.contains("switch (argc)"));
        assert!(!out.contains("int x = compute"));
        assert!(!out.contains("return x"));

        // GDScript
        assert!(out.contains("L1: class_name Player"), "got:\n{out}");
        assert!(out.contains("L2: signal health_changed(value: int)"), "got:\n{out}");
        assert!(out.contains("L3: class Inner [L3-L4]"), "got:\n{out}");
        assert!(out.contains("L5: func _ready() -> void [L5-L6]"), "got:\n{out}");
    }

    #[test]
    fn ranks_most_referenced_files_first_when_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::write(
            root.join("a_leaf.rs"),
            "pub fn a_entry(c: &CoreEngine) { c.boot(); }\n",
        )
        .unwrap();
        fs::write(
            root.join("b_leaf.rs"),
            "pub fn b_entry(c: &CoreEngine) { c.boot(); }\n",
        )
        .unwrap();
        fs::write(
            root.join("c_leaf.rs"),
            "pub fn c_entry(c: &CoreEngine) { c.boot(); }\n",
        )
        .unwrap();
        fs::write(
            root.join("z_core.rs"),
            "pub struct CoreEngine;\nimpl CoreEngine {\n    pub fn boot(&self) {}\n}\n",
        )
        .unwrap();

        let out = build_repo_map(&root.to_string_lossy(), 2, 25).unwrap();
        assert!(out.contains("z_core.rs:"), "expected z_core.rs to rank first:\n{out}");
        assert!(out.contains("ranked by cross-file references"), "got:\n{out}");
    }

    #[test]
    fn skips_secrets_hidden_ignored_dirs_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();
        fs::create_dir_all(root.join("node_modules")).unwrap();
        fs::create_dir_all(root.join(".hidden")).unwrap();

        fs::write(root.join("src/good.rs"), "pub fn visible() {}\n").unwrap();
        fs::write(root.join("target/gen.rs"), "pub fn ignored_target() {}\n").unwrap();
        fs::write(root.join("node_modules/mod.js"), "function ignored_nm() {}\n").unwrap();
        fs::write(root.join(".hidden/secret.rs"), "pub fn hidden_fn() {}\n").unwrap();
        fs::write(root.join(".secret.rs"), "pub fn hidden_file_fn() {}\n").unwrap();
        fs::write(root.join(".env"), "KEY=val\n").unwrap();
        fs::write(root.join("key.mistral"), "dummy\n").unwrap();

        #[cfg(unix)]
        let _outside = {
            let outside = tempfile::tempdir().unwrap();
            fs::write(outside.path().join("ext.rs"), "pub fn outside_fn() {}\n").unwrap();
            std::os::unix::fs::symlink(outside.path().join("ext.rs"), root.join("src/link.rs"))
                .unwrap();
            outside
        };

        let out = build_repo_map(&root.to_string_lossy(), 40, 25).unwrap();
        assert!(out.contains("visible"));
        assert!(!out.contains("ignored_target"));
        assert!(!out.contains("ignored_nm"));
        assert!(!out.contains("hidden_fn"));
        assert!(!out.contains("hidden_file_fn"));
        assert!(!out.contains("outside_fn"));

        // Explicitly targeting a hidden file still maps it.
        let hidden_out =
            build_repo_map(&root.join(".secret.rs").to_string_lossy(), 40, 25).unwrap();
        assert!(hidden_out.contains("hidden_file_fn"));

        // Secret path is explicitly blocked.
        assert!(build_repo_map(&root.join("key.mistral").to_string_lossy(), 40, 25).is_err());
    }

    #[test]
    fn enforces_max_files_and_max_symbols_per_file() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        for i in 0..4 {
            let mut body = String::new();
            for j in 0..5 {
                body.push_str(&format!("pub fn f{}_{}() {{}}\n", i, j));
            }
            fs::write(root.join(format!("m{}.rs", i)), body).unwrap();
        }

        let out = build_repo_map(&root.to_string_lossy(), 2, 3).unwrap();
        assert!(out.contains("(2 files)"), "got:\n{out}");
        assert!(out.contains("m0.rs:"), "got:\n{out}");
        assert!(out.contains("m1.rs:"), "got:\n{out}");
        assert!(!out.contains("m2.rs:"), "got:\n{out}");
        assert!(out.contains("... (2 more symbols omitted)"), "got:\n{out}");
        assert!(out.contains("... (2 more files omitted; max_files=2)"), "got:\n{out}");
    }

    #[test]
    fn single_file_and_empty_dir() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        let empty_out = build_repo_map(&root.to_string_lossy(), 40, 25).unwrap();
        assert!(empty_out.contains("No supported source files found"));

        let file = root.join("solo.py");
        fs::write(&file, "def greet():\n    pass\n").unwrap();
        let single_out = build_repo_map(&file.to_string_lossy(), 40, 25).unwrap();
        assert!(single_out.contains("(1 file)"));
        assert!(single_out.contains("solo.py:"));
        assert!(single_out.contains("L1: def greet()"));

        let no_syms = root.join("comments.rs");
        fs::write(&no_syms, "// just a comment\n").unwrap();
        let no_syms_out = build_repo_map(&no_syms.to_string_lossy(), 40, 25).unwrap();
        assert!(no_syms_out.contains("No symbols found"));
    }
}
