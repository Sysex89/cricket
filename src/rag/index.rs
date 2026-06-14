//! Lexical BM25 index over source chunks (spec T2).
//!
//! A dependency-free, deterministic inverted index. Identifiers are indexed both
//! whole and split into snake_case / camelCase subwords, so `AudioBuffer` is
//! retrievable by `audio`, `buffer`, or the full name. Chosen over semantic
//! embeddings to stay offline, reproducible, and version-exact.

use std::collections::{HashMap, HashSet};

use super::chunk::Snippet;

const K1: f32 = 1.2;
const B: f32 = 0.75;

/// A built BM25 index. Immutable after construction.
pub struct Index {
    snippets: Vec<Snippet>,
    /// term -> list of (doc_id, term frequency)
    postings: HashMap<String, Vec<(usize, u32)>>,
    doc_len: Vec<u32>,
    avg_len: f32,
    doc_count: usize,
}

impl Index {
    pub fn build(snippets: Vec<Snippet>) -> Self {
        let mut postings: HashMap<String, HashMap<usize, u32>> = HashMap::new();
        let mut doc_len: Vec<u32> = Vec::with_capacity(snippets.len());

        for (doc_id, snip) in snippets.iter().enumerate() {
            let mut local: HashMap<String, u32> = HashMap::new();
            let mut len = 0u32;
            // Index the body, then the symbol again to weight identifier matches.
            for token in tokenize(&snip.text).into_iter().chain(tokenize(&snip.symbol)) {
                *local.entry(token).or_insert(0) += 1;
                len += 1;
            }
            doc_len.push(len);
            for (term, tf) in local {
                postings.entry(term).or_default().insert(doc_id, tf);
            }
        }

        let doc_count = snippets.len();
        let total_len: u64 = doc_len.iter().map(|&l| l as u64).sum();
        let avg_len = if doc_count > 0 {
            total_len as f32 / doc_count as f32
        } else {
            0.0
        };

        let postings = postings
            .into_iter()
            .map(|(term, docs)| {
                let mut v: Vec<(usize, u32)> = docs.into_iter().collect();
                v.sort_by_key(|(d, _)| *d);
                (term, v)
            })
            .collect();

        Index {
            snippets,
            postings,
            doc_len,
            avg_len,
            doc_count,
        }
    }

    /// Return the top-`k` snippets for `query`, ranked by BM25 score. Ties break
    /// deterministically on (score desc, source_path, line).
    pub fn search(&self, query: &str, k: usize) -> Vec<(Snippet, f32)> {
        let query_terms = tokenize(query);
        if query_terms.is_empty() || self.doc_count == 0 {
            return Vec::new();
        }

        let mut scores: HashMap<usize, f32> = HashMap::new();
        let mut seen = HashSet::new();
        for term in query_terms {
            if !seen.insert(term.clone()) {
                continue;
            }
            let Some(plist) = self.postings.get(&term) else {
                continue;
            };
            let df = plist.len() as f32;
            let idf = (((self.doc_count as f32 - df + 0.5) / (df + 0.5)) + 1.0).ln();
            for &(doc_id, tf) in plist {
                let tf = tf as f32;
                let dl = self.doc_len[doc_id] as f32;
                let denom = tf + K1 * (1.0 - B + B * dl / self.avg_len.max(1.0));
                *scores.entry(doc_id).or_insert(0.0) += idf * (tf * (K1 + 1.0)) / denom.max(1e-6);
            }
        }

        let mut scored: Vec<(usize, f32)> = scores.into_iter().collect();
        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.snippets[a.0].source_path.cmp(&self.snippets[b.0].source_path))
                .then_with(|| self.snippets[a.0].line.cmp(&self.snippets[b.0].line))
        });

        scored
            .into_iter()
            .take(k)
            .map(|(id, score)| (self.snippets[id].clone(), score))
            .collect()
    }

    /// Number of indexed snippets (used in tests / future diagnostics).
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.snippets.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.snippets.is_empty()
    }
}

/// Tokenize text into lowercase whole-identifier tokens plus their subwords.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            push_token(&cur, &mut tokens);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        push_token(&cur, &mut tokens);
    }
    tokens
}

fn push_token(raw: &str, out: &mut Vec<String>) {
    let lower = raw.to_lowercase();
    out.push(lower.clone());
    for sub in split_subwords(raw) {
        let s = sub.to_lowercase();
        if s != lower && s.len() > 1 {
            out.push(s);
        }
    }
}

/// Split an identifier on `_` and camelCase boundaries.
fn split_subwords(s: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for piece in s.split('_') {
        if piece.is_empty() {
            continue;
        }
        let chars: Vec<char> = piece.chars().collect();
        let mut cur = String::new();
        for (i, &c) in chars.iter().enumerate() {
            if c.is_uppercase() && i > 0 && chars[i - 1].is_lowercase() && !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            parts.push(cur);
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::chunk::Snippet;

    fn snip(text: &str, sym: &str, line: usize) -> Snippet {
        Snippet {
            text: text.to_string(),
            source_path: "x.rs".to_string(),
            line,
            kind: "fn".to_string(),
            symbol: sym.to_string(),
            version_tag: "local".to_string(),
        }
    }

    #[test]
    fn ranks_relevant_chunk_first() {
        let snippets = vec![
            snip("fn unrelated_helper() does arithmetic on integers", "unrelated_helper", 1),
            snip("fn audio_buffer_resize() resizes the audio ring buffer", "audio_buffer_resize", 2),
        ];
        let idx = Index::build(snippets);
        let hits = idx.search("audio buffer", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0.symbol, "audio_buffer_resize");
    }

    #[test]
    fn subword_match_on_camel_case() {
        let idx = Index::build(vec![snip("struct AudioBuffer", "AudioBuffer", 1)]);
        // Query by a subword that never appears as a whole token.
        let hits = idx.search("buffer", 5);
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn empty_query_returns_empty() {
        let idx = Index::build(vec![snip("fn foo() {}", "foo", 1)]);
        assert!(idx.search("", 5).is_empty());
        assert!(idx.search("   ", 5).is_empty());
    }
}
