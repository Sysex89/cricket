//! Minimal `Cargo.lock` parser for version pinning (spec T2).
//!
//! Hand-rolled rather than pulling in the `toml` crate: the lockfile's
//! `[[package]]` blocks are simple enough to scan line-by-line. Only packages
//! that carry a `source` line (i.e. come from a registry) are returned, which
//! excludes the root crate and local path dependencies.

use std::collections::HashMap;
use std::path::Path;

/// Parse `<root>/Cargo.lock` into a `crate name -> pinned version` map.
/// Returns an empty map if the lockfile is absent or unreadable.
pub fn parse_lockfile(root: &Path) -> HashMap<String, String> {
    match std::fs::read_to_string(root.join("Cargo.lock")) {
        Ok(content) => parse_lockfile_str(&content),
        Err(_) => HashMap::new(),
    }
}

/// Parse the contents of a `Cargo.lock`.
pub fn parse_lockfile_str(content: &str) -> HashMap<String, String> {
    fn flush(
        name: &mut Option<String>,
        version: &mut Option<String>,
        has_source: &mut bool,
        map: &mut HashMap<String, String>,
    ) {
        if let (Some(n), Some(v)) = (name.take(), version.take()) {
            if *has_source {
                map.insert(n, v);
            }
        }
        *name = None;
        *version = None;
        *has_source = false;
    }

    let mut map = HashMap::new();
    let mut name: Option<String> = None;
    let mut version: Option<String> = None;
    let mut has_source = false;

    for line in content.lines() {
        let line = line.trim();
        if line == "[[package]]" {
            flush(&mut name, &mut version, &mut has_source, &mut map);
        } else if let Some(v) = line.strip_prefix("name = ") {
            name = Some(unquote(v));
        } else if let Some(v) = line.strip_prefix("version = ") {
            version = Some(unquote(v));
        } else if line.starts_with("source = ") {
            has_source = true;
        }
    }
    flush(&mut name, &mut version, &mut has_source, &mut map);
    map
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('"').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_registry_packages_and_skips_root() {
        let lock = r#"
version = 4

[[package]]
name = "cricket"
version = "0.1.0"

[[package]]
name = "serde"
version = "1.0.197"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "deadbeef"
"#;
        let map = parse_lockfile_str(lock);
        assert_eq!(map.get("serde").map(String::as_str), Some("1.0.197"));
        assert!(
            !map.contains_key("cricket"),
            "the root crate has no source line and must be excluded"
        );
    }
}
