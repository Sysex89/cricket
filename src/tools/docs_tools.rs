use anyhow::Result;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::grep_tools::grep_search;
use super::Tool;

/// Default cap on matches returned from a docs search. Lower than the generic
/// grep tool's default: doc lookups want a focused hit list, not a dump.
const DEFAULT_MAX_MATCHES: usize = 40;

/// Searches the user's vendored reference docs in `~/.cricket/docs`.
///
/// This exists as a first-class, purpose-named tool rather than relying on a
/// system-prompt hint: empirically, cheap models ignore "grep your docs" prose
/// and reach for system `find`/`curl` instead, but they *will* pick a tool whose
/// name and description match the task. The search is case-insensitive so the
/// model doesn't have to get casing right, and it can be narrowed to a subfolder.
#[derive(Debug, Clone)]
pub struct SearchDocsTool;

#[async_trait]
impl Tool for SearchDocsTool {
    fn name(&self) -> &str {
        "search_docs"
    }

    fn description(&self) -> &str {
        "Search the user's local library/API documentation (e.g. SDL, Godot) stored \
         in ~/.cricket/docs. Use it FIRST whenever you touch a library, framework, or \
         API: to answer a documentation question, to confirm a function/class \
         signature or return value BEFORE writing code against it, and — especially — \
         the moment a build error, a compiler warning, or unexpected runtime behavior \
         mentions a library symbol, BEFORE guessing or blaming the environment (do not \
         assume the library is mis-installed). Prefer this over searching the system, \
         running a doc generator, or fetching the web. Keep the query a single short \
         term (a function or class name like \"SDL_Init\" or \"Sprite2D\"); matching is \
         case-insensitive. Optionally narrow to a subfolder such as \"sdl3\" or \"godot4\" \
         — an approximate name is fine (\"godot4\" finds \"godot4.7\")."
    }

    fn parameters(&self) -> &str {
        r#"{"query": "string (required) - A single short term to search for (function/class/keyword, e.g. \"haptic\")", "subdir": "string (optional) - Narrow to a subfolder, e.g. \"sdl3\" or \"godot4\"", "max_matches": "number (optional, default: 40)"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A single short term to search for (function/class/keyword)"},
                "subdir": {"type": "string", "description": "Optional subfolder to narrow to (e.g. sdl3, godot4)"},
                "max_matches": {"type": "integer", "description": "Maximum matches to return"}
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: query"))?;

        let subdir = args.get("subdir").and_then(|v| v.as_str());

        let max_matches = args
            .get("max_matches")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(DEFAULT_MAX_MATCHES);

        search_docs_in(&crate::session::docs_dir(), query, subdir, max_matches).await
    }
}

/// Pure core of [`SearchDocsTool::execute`], parameterized on the docs root so it
/// can be tested without touching `CRICKET_HOME`.
///
/// A given `subdir` is resolved fuzzily against the real top-level subfolders
/// (see [`resolve_subdir`]), so a model asking for "godot4" still lands in
/// "godot4.7" with the focused context that produces. Only a genuine no-match
/// falls back to the whole tree (and says so) rather than erroring.
pub async fn search_docs_in(
    docs: &Path,
    query: &str,
    subdir: Option<&str>,
    max_matches: usize,
) -> Result<String> {
    if !docs.is_dir() {
        return Ok(format!(
            "No docs directory at {} yet. Create it with `make dist` and drop notes \
             or vendored library docs (e.g. SDL/Godot) there, then this tool can \
             search them.",
            docs.display()
        ));
    }

    let (search_root, note) = match subdir.map(str::trim).filter(|s| !s.is_empty()) {
        Some(sub) => resolve_subdir(docs, sub),
        None => (docs.to_path_buf(), String::new()),
    };

    // Reuse the generic grep engine: recursive, case-insensitive. A plain term
    // behaves like a substring match; a bare class/function name (the guidance we
    // give the model) avoids the over-constrained-regex misses we saw with the
    // raw grep tool.
    let path = search_root.to_string_lossy();
    let result = grep_search(query, &path, max_matches, true, false, None, None).await?;
    Ok(format!("{}{}", note, result))
}

/// Resolve a requested subfolder name against the docs dir's actual top-level
/// subfolders, tolerating near-misses so a model that asks for `"godot4"` still
/// lands in `"godot4.7"`. Returns the directory to search plus a human note
/// describing any fuzzy resolution (empty string on an exact hit).
///
/// Matching is tiered, most-precise first: exact (case-sensitive) →
/// case-insensitive exact → prefix in either direction (`godot4` ⊂ `godot4.7`,
/// or a too-long `godot4.7.2` ⊃ `godot4.7`) → substring. A unique match is used;
/// an ambiguous or absent one searches the whole tree and says why, so the model
/// can retry with a precise name instead of silently getting broad results.
fn resolve_subdir(docs: &Path, requested: &str) -> (PathBuf, String) {
    let dirs = top_level_dirs(docs);

    // 1. Exact, case-sensitive — the common, no-note path.
    if dirs.iter().any(|d| d == requested) {
        return (docs.join(requested), String::new());
    }

    let req = requested.to_lowercase();
    let note = |matched: &str| format!("(subfolder '{}' → matched '{}')\n", requested, matched);

    // 2. Case-insensitive exact.
    if let Some(d) = dirs.iter().find(|d| d.to_lowercase() == req) {
        return (docs.join(d), note(d));
    }

    // 3. Prefix in either direction, then 4. substring — each a looser net.
    let mut cands: Vec<&String> = dirs
        .iter()
        .filter(|d| {
            let dl = d.to_lowercase();
            dl.starts_with(&req) || req.starts_with(&dl)
        })
        .collect();
    if cands.is_empty() {
        cands = dirs
            .iter()
            .filter(|d| {
                let dl = d.to_lowercase();
                dl.contains(&req) || req.contains(&dl)
            })
            .collect();
    }

    match cands.len() {
        1 => (docs.join(cands[0]), note(cands[0])),
        0 => (
            docs.to_path_buf(),
            format!(
                "(subfolder '{}' not found; available: {}; searched all docs instead)\n",
                requested,
                if dirs.is_empty() { "<none>".into() } else { dirs.join(", ") },
            ),
        ),
        _ => {
            let mut names: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
            names.sort();
            (
                docs.to_path_buf(),
                format!(
                    "(subfolder '{}' matched multiple: {}; searched all docs — pass an \
                     exact subfolder to narrow)\n",
                    requested,
                    names.join(", "),
                ),
            )
        }
    }
}

/// Non-hidden top-level subdirectory names of `docs`, sorted. Empty if `docs`
/// can't be read.
fn top_level_dirs(docs: &Path) -> Vec<String> {
    let mut dirs: Vec<String> = match std::fs::read_dir(docs) {
        Ok(rd) => rd
            .flatten()
            .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| !n.starts_with('.'))
            .collect(),
        Err(_) => Vec::new(),
    };
    dirs.sort();
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fixture() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("cricket-docs-{}-{}", std::process::id(), n));
        fs::create_dir_all(dir.join("sdl3")).unwrap();
        // Versioned name on purpose, to exercise fuzzy "godot4" -> "godot4.7".
        fs::create_dir_all(dir.join("godot4.7")).unwrap();
        fs::write(
            dir.join("sdl3/haptic.md"),
            "SDL_OpenHaptic opens a haptic device.\nSDL_PlayHapticRumble plays rumble.\n",
        )
        .unwrap();
        fs::write(
            dir.join("godot4.7/Sprite2D.xml"),
            "<class name=\"Sprite2D\" inherits=\"Node2D\">\n",
        )
        .unwrap();
        dir
    }

    #[tokio::test]
    async fn finds_term_across_docs() {
        let dir = fixture();
        let out = search_docs_in(&dir, "haptic", None, 40).await.unwrap();
        assert!(out.contains("haptic.md"), "got: {out}");
        assert!(out.contains("SDL_OpenHaptic"));
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn case_insensitive_by_default() {
        let dir = fixture();
        // Lowercase query must still find the CamelCase class name.
        let out = search_docs_in(&dir, "sprite2d", None, 40).await.unwrap();
        assert!(out.contains("Sprite2D.xml"), "got: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn subdir_narrows_the_search() {
        let dir = fixture();
        // "Node2D" exists only in the godot4 subtree; searching sdl3 must miss it.
        let out = search_docs_in(&dir, "Node2D", Some("sdl3"), 40).await.unwrap();
        assert!(out.contains("No matches found"), "got: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn fuzzy_subdir_matches_version_suffix() {
        let dir = fixture();
        // The model asks for "godot4"; the real folder is "godot4.7".
        let out = search_docs_in(&dir, "Sprite2D", Some("godot4"), 40).await.unwrap();
        assert!(out.contains("matched 'godot4.7'"), "should note the fuzzy resolution: {out}");
        assert!(out.contains("Sprite2D.xml"), "and find the match: {out}");
        // A fuzzy hit narrows: an SDL term must NOT leak in from the other subtree.
        assert!(!out.contains("haptic.md"), "fuzzy match should still narrow scope: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn case_insensitive_subdir_resolves() {
        let dir = fixture();
        let out = search_docs_in(&dir, "haptic", Some("SDL3"), 40).await.unwrap();
        assert!(out.contains("matched 'sdl3'"), "should resolve case-insensitively: {out}");
        assert!(out.contains("haptic.md"), "got: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn no_subdir_match_falls_back_and_lists_available() {
        let dir = fixture();
        let out = search_docs_in(&dir, "Sprite2D", Some("unity"), 40).await.unwrap();
        assert!(out.contains("not found"), "should note the bad subfolder: {out}");
        // The note must list real subfolders so the model can retry precisely.
        assert!(out.contains("godot4.7") && out.contains("sdl3"), "should list available: {out}");
        assert!(out.contains("Sprite2D.xml"), "and still find the match: {out}");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ambiguous_subdir_searches_all_and_explains() {
        // Two folders both prefixed by "godot" -> ambiguous, so search everything
        // and name the candidates rather than guessing.
        let dir = std::env::temp_dir().join(format!("cricket-docs-amb-{}", std::process::id()));
        fs::create_dir_all(dir.join("godot4.7")).unwrap();
        fs::create_dir_all(dir.join("godot3.5")).unwrap();
        let (root, note) = super::resolve_subdir(&dir, "godot");
        assert_eq!(root, dir, "ambiguous match must search the whole tree");
        assert!(note.contains("matched multiple"), "got: {note}");
        assert!(note.contains("godot3.5") && note.contains("godot4.7"), "got: {note}");
        fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn missing_docs_dir_is_explained_not_errored() {
        let missing = std::env::temp_dir().join("cricket-docs-nope-zzz");
        fs::remove_dir_all(&missing).ok();
        let out = search_docs_in(&missing, "anything", None, 40).await.unwrap();
        assert!(out.contains("No docs directory"), "got: {out}");
    }
}
