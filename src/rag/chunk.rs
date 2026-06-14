//! Filesystem walker + item-level Rust chunker for the retrieval index (spec T2).
//!
//! Walks the project for `.rs` files (skipping build output, VCS, and key files)
//! and splits each into item-level snippets: a signature plus its preceding doc
//! comments and attributes. Detection is regex-based (no `syn`), which is
//! approximate but dependency-free; a parser backend can replace this later
//! without touching the index.

use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};

/// One indexed unit of source: an item signature with its docs/attributes.
#[derive(Debug, Clone)]
pub struct Snippet {
    pub text: String,
    pub source_path: String,
    pub line: usize,
    pub kind: String,
    pub symbol: String,
    /// "local" for first-party source; a pinned "crate version" for deps (future).
    pub version_tag: String,
}

const MAX_FILES: usize = 5000;
const MAX_FILE_BYTES: u64 = 512 * 1024;
const MAX_CHUNKS: usize = 20_000;
const MAX_SNIPPET_CHARS: usize = 2000;
const SKIP_DIRS: &[&str] = &["target", ".git", "node_modules", ".cricket"];
const SKIP_FILES: &[&str] = &["key", "key.mistral", "key.openrouter"];

/// Matches the start of a Rust item, capturing its `kind` keyword. The trailing
/// class lets `impl<T>` and `macro_rules!` match while rejecting identifiers that
/// merely start with a keyword (e.g. `static_assertions`).
const ITEM_PATTERN: &str = r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:default\s+)?(?P<kind>fn|struct|enum|trait|impl|type|const|static|mod|macro_rules!)(?:[\s<({!]|$)";

/// Walk `root` for `.rs` files and chunk them into item-level snippets.
pub fn chunk_project(root: &Path) -> Vec<Snippet> {
    let item_re = Regex::new(ITEM_PATTERN).expect("valid item regex");

    let mut files = Vec::new();
    collect_rs_files(root, &mut files);

    let mut snippets = Vec::new();
    for path in files {
        if snippets.len() >= MAX_CHUNKS {
            break;
        }
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue, // binary / non-UTF8 — skip, like the grep tool
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .to_string();
        chunk_rust_source(&content, &rel, &item_re, &mut snippets);
    }

    snippets.truncate(MAX_CHUNKS);
    snippets
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if out.len() >= MAX_FILES {
        return;
    }
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_FILES {
            return;
        }
        let path = entry.path();
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n,
            None => continue,
        };

        if path.is_dir() {
            // Skip build output, VCS, and any hidden directory.
            if SKIP_DIRS.contains(&name) || name.starts_with('.') {
                continue;
            }
            collect_rs_files(&path, out);
        } else if path.is_file() {
            if SKIP_FILES.contains(&name) || !name.ends_with(".rs") {
                continue;
            }
            if let Ok(meta) = path.metadata() {
                if meta.len() > MAX_FILE_BYTES {
                    continue;
                }
            }
            out.push(path);
        }
    }
}

/// Split one Rust source file into item-level snippets.
fn chunk_rust_source(content: &str, rel_path: &str, item_re: &Regex, out: &mut Vec<Snippet>) {
    let lines: Vec<&str> = content.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let Some(caps) = item_re.captures(lines[i]) else {
            i += 1;
            continue;
        };
        let kind = caps.name("kind").unwrap().as_str().to_string();

        // Walk backward over the item's doc comments and attributes.
        let mut start = i;
        while start > 0 {
            let prev = lines[start - 1].trim_start();
            if prev.starts_with("///")
                || prev.starts_with("//!")
                || prev.starts_with("#[")
                || prev.starts_with("#![")
            {
                start -= 1;
            } else {
                break;
            }
        }

        // Walk forward to the end of the signature (first `{` or trailing `;`).
        let mut last = i;
        for (offset, line) in lines[i..].iter().enumerate() {
            last = i + offset;
            if line.contains('{') || line.trim_end().ends_with(';') {
                break;
            }
            if offset >= 40 {
                break; // safety cap against a runaway signature
            }
        }

        let mut text = lines[start..=last].join("\n");
        if text.chars().count() > MAX_SNIPPET_CHARS {
            text = text.chars().take(MAX_SNIPPET_CHARS).collect();
        }

        out.push(Snippet {
            text,
            source_path: rel_path.to_string(),
            line: i + 1,
            symbol: extract_symbol(&kind, lines[i]),
            kind,
            version_tag: "local".to_string(),
        });

        if out.len() >= MAX_CHUNKS {
            return;
        }
        i = last + 1;
    }
}

/// Best-effort symbol name for an item line. For `impl`, returns the header
/// (e.g. "Backend for CargoBackend"); otherwise the identifier after the keyword.
fn extract_symbol(kind: &str, line: &str) -> String {
    if kind == "impl" {
        let after = line.split_once("impl").map(|(_, r)| r).unwrap_or("");
        return after.split('{').next().unwrap_or(after).trim().to_string();
    }
    let rest = match line.find(kind) {
        Some(idx) => &line[idx + kind.len()..],
        None => return String::new(),
    };
    rest.trim_start()
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_items_with_docs_and_symbols() {
        let src = concat!(
            "/// Adds two numbers.\n",
            "pub fn add(a: i32, b: i32) -> i32 {\n",
            "    a + b\n",
            "}\n",
            "\n",
            "pub struct Point {\n",
            "    x: i32,\n",
            "}\n",
        );
        let re = Regex::new(ITEM_PATTERN).unwrap();
        let mut out = Vec::new();
        chunk_rust_source(src, "src/lib.rs", &re, &mut out);

        let f = out.iter().find(|s| s.kind == "fn").expect("a fn chunk");
        assert_eq!(f.symbol, "add");
        assert_eq!(f.line, 2);
        assert!(
            f.text.contains("Adds two numbers"),
            "the preceding doc comment should be captured"
        );
        assert!(out.iter().any(|s| s.kind == "struct" && s.symbol == "Point"));
    }

    #[test]
    fn captures_impl_and_macro() {
        let src = "impl<T> Backend for Cargo<T> {\nmacro_rules! boom { () => {} }\n";
        let re = Regex::new(ITEM_PATTERN).unwrap();
        let mut out = Vec::new();
        chunk_rust_source(src, "x.rs", &re, &mut out);
        assert!(out.iter().any(|s| s.kind == "impl"));
        assert!(out.iter().any(|s| s.kind == "macro_rules!" && s.symbol == "boom"));
    }

    #[test]
    fn walker_skips_target_and_key_files() {
        let dir = std::env::temp_dir().join(format!("cricket_chunk_walk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join("src").join("lib.rs"), "pub fn keep_me() {}\n").unwrap();
        std::fs::write(dir.join("target").join("gen.rs"), "pub fn skip_me() {}\n").unwrap();
        std::fs::write(dir.join("key.mistral"), "secret").unwrap();

        let snips = chunk_project(&dir);
        assert!(snips.iter().any(|s| s.symbol == "keep_me"));
        assert!(
            !snips.iter().any(|s| s.symbol == "skip_me"),
            "files under target/ must be skipped"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
