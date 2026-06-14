//! Project-scoped retrieval (spec T2) and the retrieve-then-reason bundle (A2).
//!
//! [`RetrievalEngine`] lazily builds a BM25 index over the project's source and
//! serves the snippets most relevant to a query. The agent injects a formatted
//! bundle into context *before every* generation step (A2), so the model reasons
//! against real, version-pinned signatures instead of parametric recall.

pub mod chunk;
pub mod index;
pub mod lockfile;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use chunk::Snippet;
use index::Index;

/// Default number of snippets injected into the retrieve-then-reason bundle.
pub const DEFAULT_TOP_K: usize = 8;

/// Lazily-built, process-cached retrieval index over a project's source,
/// version-pinned via `Cargo.lock`.
pub struct RetrievalEngine {
    root: PathBuf,
    lockfile: HashMap<String, String>,
    index: OnceLock<Arc<Index>>,
}

impl RetrievalEngine {
    /// Construct an engine rooted at `root`. The `Cargo.lock` pin map is read
    /// eagerly (cheap); the source index is built lazily on first query.
    pub fn new(root: PathBuf) -> Self {
        let lockfile = lockfile::parse_lockfile(&root);
        RetrievalEngine {
            root,
            lockfile,
            index: OnceLock::new(),
        }
    }

    fn index(&self) -> &Arc<Index> {
        self.index
            .get_or_init(|| Arc::new(Index::build(chunk::chunk_project(&self.root))))
    }

    /// Top-`k` snippets relevant to `query`.
    pub fn search(&self, query: &str, k: usize) -> Vec<Snippet> {
        self.index()
            .search(query, k)
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    }

    /// Pinned `(name, version)` pairs whose crate name relates to the query.
    fn pinned_versions_matching(&self, query: &str) -> Vec<(String, String)> {
        let ql = query.to_lowercase();
        let mut hits: Vec<(String, String)> = self
            .lockfile
            .iter()
            .filter(|(name, _)| {
                let n = name.to_lowercase();
                ql.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                    .any(|tok| tok == n)
            })
            .map(|(n, v)| (n.clone(), v.clone()))
            .collect();
        hits.sort();
        hits.truncate(10);
        hits
    }

    /// Build the retrieve-then-reason context bundle for `query` (A2). Always
    /// returns a non-empty, clearly-labelled string — even when nothing matches —
    /// so the retrieval pass is auditable in the request that follows.
    pub fn bundle_for(&self, query: &str, k: usize) -> String {
        let snippets = self.search(query, k);
        let mut out = format_bundle(&snippets);

        let deps = self.pinned_versions_matching(query);
        if !deps.is_empty() {
            out.push_str("\nPinned dependency versions referenced:\n");
            for (name, version) in deps {
                out.push_str(&format!("  {} = \"{}\"\n", name, version));
            }
        }
        out
    }
}

/// Render snippets into a labelled context block.
pub fn format_bundle(snippets: &[Snippet]) -> String {
    let mut out = String::from("Retrieved project context (version-pinned):\n");
    if snippets.is_empty() {
        out.push_str("(none relevant found)\n");
        return out;
    }
    for s in snippets {
        out.push_str(&format!(
            "\n● {} {} [{}:{}] ({})\n",
            s.kind, s.symbol, s.source_path, s.line, s.version_tag
        ));
        out.push_str(&s.text);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_is_always_present_even_when_empty() {
        let dir = std::env::temp_dir().join(format!("cricket_rag_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let engine = RetrievalEngine::new(dir.clone());
        let bundle = engine.bundle_for("anything", DEFAULT_TOP_K);
        assert!(bundle.contains("Retrieved project context"));
        assert!(bundle.contains("none relevant found"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_includes_matching_snippet_and_pinned_dep() {
        let dir = std::env::temp_dir().join(format!("cricket_rag_hit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src").join("lib.rs"),
            "/// Resizes the ring.\npub fn ring_resize(n: usize) {}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("Cargo.lock"),
            "[[package]]\nname = \"tokio\"\nversion = \"1.35.1\"\nsource = \"registry+x\"\n",
        )
        .unwrap();

        let engine = RetrievalEngine::new(dir.clone());
        let bundle = engine.bundle_for("ring_resize using tokio", DEFAULT_TOP_K);
        assert!(bundle.contains("ring_resize"));
        assert!(bundle.contains("tokio = \"1.35.1\""));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
