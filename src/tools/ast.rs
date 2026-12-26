//! Tree-sitter AST extraction for structural code navigation (`repo_map` and `find_symbol`).
//!
//! Uses official `tree-sitter` grammars for Rust, Python, JavaScript, TypeScript/TSX,
//! Go, C, and C++, with a lightweight regex fallback for GDScript.

use anyhow::{Context, Result};
use regex::Regex;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tree_sitter::{Node, Parser, Tree};

/// Supported source extensions summary for user-facing messages.
pub const SUPPORTED_EXTENSIONS_HELP: &str =
    ".rs, .py, .js, .jsx, .ts, .tsx, .mjs, .cjs, .mts, .cts, .go, .c, .cc, .cpp, .cxx, .h, .hh, .hpp, .hxx, .gd";

/// Maximum source files collected in a single recursive walk to keep AST scans fast.
pub const MAX_WALK_FILES: usize = 600;

/// Maximum size of a single source file (in bytes) we will parse with tree-sitter.
pub const MAX_PARSE_FILE_BYTES: u64 = 1024 * 1024;

/// Maximum characters kept in a single collapsed symbol signature.
const MAX_SIGNATURE_CHARS: usize = 140;

/// Maximum recursion depth for Tree-sitter AST symbol extractors.
const MAX_AST_RECURSION_DEPTH: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Language {
    Rust,
    Python,
    JavaScript,
    TypeScript,
    Tsx,
    Go,
    C,
    Cpp,
    GdScript,
}

impl Language {
    /// Detect supported source language from file extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" => Some(Self::Python),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" => Some(Self::Tsx),
            "go" => Some(Self::Go),
            "c" => Some(Self::C),
            "cc" | "cpp" | "cxx" | "h" | "hh" | "hpp" | "hxx" => Some(Self::Cpp),
            "gd" => Some(Self::GdScript),
            _ => None,
        }
    }

    pub fn scope_separator(self) -> &'static str {
        match self {
            Self::Rust | Self::C | Self::Cpp => "::",
            Self::Python
            | Self::JavaScript
            | Self::TypeScript
            | Self::Tsx
            | Self::Go
            | Self::GdScript => ".",
        }
    }

    fn ts_language(self) -> Option<tree_sitter::Language> {
        match self {
            Self::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
            Self::Python => Some(tree_sitter_python::LANGUAGE.into()),
            Self::JavaScript => Some(tree_sitter_javascript::LANGUAGE.into()),
            Self::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
            Self::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
            Self::Go => Some(tree_sitter_go::LANGUAGE.into()),
            Self::C => Some(tree_sitter_c::LANGUAGE.into()),
            Self::Cpp => Some(tree_sitter_cpp::LANGUAGE.into()),
            Self::GdScript => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Enum,
    Trait,
    Impl,
    Class,
    Interface,
    Type,
    Const,
    Module,
    Variable,
    Signal,
    Namespace,
    Macro,
}

impl SymbolKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Function => "fn",
            Self::Method => "method",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Impl => "impl",
            Self::Class => "class",
            Self::Interface => "interface",
            Self::Type => "type",
            Self::Const => "const",
            Self::Module => "mod",
            Self::Variable => "var",
            Self::Signal => "signal",
            Self::Namespace => "namespace",
            Self::Macro => "macro",
        }
    }
}

/// A symbol declaration extracted from a source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Symbol {
    /// Short identifier name (e.g. `execute`, `Runner`).
    pub name: String,
    /// Scope-qualified name (e.g. `Runner::execute`, `Service.start`).
    pub qualified_name: String,
    pub kind: SymbolKind,
    /// Compact single-line signature with body stripped.
    pub signature: String,
    /// 1-based line number of the declaration itself (for concise `repo_map` output).
    pub start_line: usize,
    /// 1-based start line including attached decorators/templates (for `find_symbol` bodies).
    pub outer_start_line: usize,
    /// 1-based inclusive end line of the symbol definition.
    pub end_line: usize,
    /// Nesting depth (0 = top-level, 1 = inside class/impl/trait/mod/namespace).
    pub depth: usize,
    /// Byte range of the defining identifier token (used to distinguish definitions from references).
    pub name_span: Option<(usize, usize)>,
}

/// An AST identifier reference location inside a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number (byte offset on line + 1).
    pub column: usize,
    /// Trimmed source line containing the reference.
    pub text: String,
}

/// Parsed analysis of a single source file (symbols + optional tree for identifier queries).
pub struct ParsedFile {
    pub lang: Language,
    tree: Option<Tree>,
    pub symbols: Vec<Symbol>,
}

impl ParsedFile {
    /// Parse `content` in `lang` and extract its symbol table.
    pub fn parse(lang: Language, content: &str) -> Self {
        if let Some(ts_lang) = lang.ts_language() {
            let mut parser = Parser::new();
            if parser.set_language(&ts_lang).is_ok() {
                if let Some(tree) = parser.parse(content, None) {
                    let mut symbols = Vec::new();
                    let mut scope = Vec::new();
                    extract_ts_symbols(lang, tree.root_node(), content, &mut scope, &mut symbols);
                    return ParsedFile {
                        lang,
                        tree: Some(tree),
                        symbols,
                    };
                }
            }
        }
        let symbols = extract_gdscript_symbols(content);
        ParsedFile {
            lang,
            tree: None,
            symbols,
        }
    }

    /// Return the distinct identifier names referenced in this file (excluding comments/strings
    /// and excluding this file's own symbol definitions). Used to weight cross-file references
    /// in `repo_map`.
    pub fn referenced_identifiers(&self, content: &str) -> HashSet<String> {
        let def_spans: HashSet<(usize, usize)> = self
            .symbols
            .iter()
            .filter(|s| s.kind != SymbolKind::Impl)
            .filter_map(|s| s.name_span)
            .collect();

        let mut names = HashSet::new();
        if let Some(tree) = &self.tree {
            walk_identifiers(self.lang, tree.root_node(), content, |node, ident| {
                if !def_spans.contains(&(node.start_byte(), node.end_byte())) {
                    names.insert(ident.to_string());
                }
            });
        } else {
            // GDScript fallback: collect word tokens outside `#` comments and simple strings.
            let def_names: HashSet<&str> = self.symbols.iter().map(|s| s.name.as_str()).collect();
            for line in content.lines() {
                let code = strip_gdscript_comment_and_strings(line);
                for tok in gdscript_ident_tokens(&code) {
                    if !def_names.contains(tok) {
                        names.insert(tok.to_string());
                    }
                }
            }
        }
        names
    }

    /// Find all identifier references matching `target_name` in this file, excluding
    /// comments, string literals, and non-`impl` symbol definition sites.
    pub fn find_references(&self, content: &str, target_name: &str) -> Vec<Reference> {
        let def_spans: HashSet<(usize, usize)> = self
            .symbols
            .iter()
            .filter(|s| s.kind != SymbolKind::Impl)
            .filter_map(|s| s.name_span)
            .collect();

        let lines: Vec<&str> = content.lines().collect();
        let mut refs = Vec::new();

        if let Some(tree) = &self.tree {
            walk_identifiers(self.lang, tree.root_node(), content, |node, ident| {
                if ident != target_name {
                    return;
                }
                if def_spans.contains(&(node.start_byte(), node.end_byte())) {
                    return;
                }
                let pos = node.start_position();
                let line_idx = pos.row;
                let text = lines
                    .get(line_idx)
                    .map(|l| l.trim().to_string())
                    .unwrap_or_default();
                refs.push(Reference {
                    line: line_idx + 1,
                    column: pos.column + 1,
                    text,
                });
            });
        } else {
            // GDScript fallback: skip lines that define `target_name`.
            let def_lines: HashSet<usize> = self
                .symbols
                .iter()
                .filter(|s| s.name == target_name)
                .map(|s| s.start_line)
                .collect();
            for (idx, line) in lines.iter().enumerate() {
                let line_num = idx + 1;
                if def_lines.contains(&line_num) {
                    continue;
                }
                let code = strip_gdscript_comment_and_strings(line);
                for (col, tok) in gdscript_ident_tokens_with_col(&code) {
                    if tok == target_name {
                        refs.push(Reference {
                            line: line_num,
                            column: col + 1,
                            text: line.trim().to_string(),
                        });
                    }
                }
            }
        }
        refs
    }
}

/// Target files resolved from a user-supplied file or directory path.
pub struct SourceTargets {
    pub is_single_file: bool,
    pub unsupported_single_file: bool,
    pub files: Vec<(PathBuf, Language)>,
    pub walk_capped: bool,
}

/// Recursively collect supported source files under `dir`, skipping symlinks,
/// secret paths, hidden entries, and ignored build/dependency directories.
pub fn collect_source_files(
    dir: &Path,
    files: &mut Vec<(PathBuf, Language)>,
    max_files: usize,
    capped: &mut bool,
) -> Result<()> {
    if files.len() >= max_files {
        *capped = true;
        return Ok(());
    }
    let entries = fs::read_dir(dir)?;
    let mut children: Vec<fs::DirEntry> = Vec::new();
    for entry in entries {
        match entry {
            Ok(e) => children.push(e),
            Err(e) => {
                log::warn!("Failed to read directory entry in {}: {}", dir.display(), e);
            }
        }
    }
    // Sort directory entries so a walk cap always produces deterministic results.
    children.sort_by_key(|e| e.file_name());

    for entry in children {
        if files.len() >= max_files {
            *capped = true;
            return Ok(());
        }
        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(ft) => ft,
            Err(e) => {
                log::warn!("Failed to inspect {}: {}", path.display(), e);
                continue;
            }
        };
        if file_type.is_symlink() || crate::security::is_secret_path(&path) {
            continue;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        if !name.is_empty()
            && (name.starts_with('.') || (file_type.is_dir() && super::is_ignored_dir(&name)))
        {
            continue;
        }
        if file_type.is_dir() {
            collect_source_files(&path, files, max_files, capped)?;
        } else if file_type.is_file() {
            if let Some(lang) = Language::from_path(&path) {
                if fs::metadata(&path)
                    .map(|m| m.len() <= MAX_PARSE_FILE_BYTES)
                    .unwrap_or(false)
                {
                    files.push((path, lang));
                }
            }
        }
    }
    Ok(())
}

/// Validate `path` (blocking secrets and symlinks) and collect supported source files.
pub fn resolve_source_targets(path: &str) -> Result<SourceTargets> {
    let target = Path::new(path);
    if crate::security::is_secret_path(target) {
        anyhow::bail!("Access to secrets/keys is blocked");
    }

    let meta = fs::symlink_metadata(target)
        .with_context(|| format!("Path not found: {}", path))?;
    if meta.file_type().is_symlink() {
        anyhow::bail!("Refusing to follow symlink: {}", path);
    }

    let mut files = Vec::new();
    let mut walk_capped = false;
    let is_single_file = meta.file_type().is_file();

    if is_single_file {
        let Some(lang) = Language::from_path(target) else {
            return Ok(SourceTargets {
                is_single_file: true,
                unsupported_single_file: true,
                files,
                walk_capped: false,
            });
        };
        files.push((target.to_path_buf(), lang));
    } else if meta.file_type().is_dir() {
        collect_source_files(target, &mut files, MAX_WALK_FILES, &mut walk_capped)?;
        files.sort_by(|a, b| a.0.cmp(&b.0));
    }

    Ok(SourceTargets {
        is_single_file,
        unsupported_single_file: false,
        files,
        walk_capped,
    })
}

/// Format a display path relative to `target` (or filename for a single file).
pub fn display_source_path(target: &Path, file_path: &Path, is_single_file: bool) -> String {
    if is_single_file {
        file_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| target.to_string_lossy().into_owned())
    } else {
        file_path
            .strip_prefix(target)
            .unwrap_or(file_path)
            .to_string_lossy()
            .replace('\\', "/")
    }
}

fn is_identifier_kind(lang: Language, kind: &str) -> bool {
    match lang {
        Language::Rust => matches!(kind, "identifier" | "type_identifier" | "field_identifier"),
        Language::Python => kind == "identifier",
        Language::JavaScript | Language::TypeScript | Language::Tsx => matches!(
            kind,
            "identifier"
                | "property_identifier"
                | "type_identifier"
                | "shorthand_property_identifier"
                | "shorthand_property_identifier_pattern"
        ),
        Language::Go => matches!(kind, "identifier" | "type_identifier" | "field_identifier"),
        Language::C | Language::Cpp => matches!(
            kind,
            "identifier" | "type_identifier" | "field_identifier" | "namespace_identifier"
        ),
        Language::GdScript => false,
    }
}

fn walk_identifiers<'a>(
    lang: Language,
    root: Node<'a>,
    source: &'a str,
    mut visit: impl FnMut(Node<'a>, &'a str),
) {
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        if node.child_count() == 0 && is_identifier_kind(lang, node.kind()) {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                if !text.is_empty() {
                    visit(node, text);
                }
            }
        }
        if cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() {
                return;
            }
        }
    }
}

fn node_end_line(node: Node) -> usize {
    let start = node.start_position().row;
    let end = node.end_position();
    let row = if end.column == 0 && end.row > start {
        end.row - 1
    } else {
        end.row
    };
    row + 1
}

fn node_text<'a>(node: Node, source: &'a str) -> &'a str {
    source.get(node.start_byte()..node.end_byte()).unwrap_or("")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScopeKind {
    Type,
    Namespace,
}

#[derive(Clone, Debug)]
struct ScopeEntry {
    name: String,
    kind: ScopeKind,
}

impl ScopeEntry {
    fn type_scope(name: String) -> Self {
        Self {
            name,
            kind: ScopeKind::Type,
        }
    }

    fn namespace(name: String) -> Self {
        Self {
            name,
            kind: ScopeKind::Namespace,
        }
    }

    fn is_type(&self) -> bool {
        self.kind == ScopeKind::Type
    }
}

fn build_qualified(lang: Language, scope: &[ScopeEntry], name: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else {
        let sep = lang.scope_separator();
        let prefix = scope
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>()
            .join(sep);
        format!("{}{}{}", prefix, sep, name)
    }
}

fn clean_signature(raw: &str) -> String {
    // Collapse whitespace and newlines into single spaces while keeping tokens readable.
    let mut collapsed = String::with_capacity(raw.len().min(MAX_SIGNATURE_CHARS + 16));
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    let mut s = collapsed
        .trim()
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '{' | ':' | ';'));
    while let Some(stripped) = s.strip_suffix("{}") {
        s = stripped.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '{' | ':' | ';'));
    }
    // Tidy spaces right after '(' and before ')' / ',' introduced by multiline arg lists.
    let tidy = s
        .replace("( ", "(")
        .replace(", )", ")")
        .replace(" )", ")")
        .replace(" ,", ",");

    if tidy.chars().count() <= MAX_SIGNATURE_CHARS {
        tidy
    } else {
        let truncated: String = tidy.chars().take(MAX_SIGNATURE_CHARS.saturating_sub(3)).collect();
        format!("{}...", truncated.trim_end())
    }
}

fn slice_before(source: &str, start_byte: usize, end_byte: usize) -> String {
    let end = end_byte.clamp(start_byte, source.len());
    clean_signature(source.get(start_byte..end).unwrap_or(""))
}

fn extract_ts_symbols(
    lang: Language,
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
) {
    match lang {
        Language::Rust => visit_rust(node, source, scope, out, 0),
        Language::Python => visit_python(node, source, scope, out, 0),
        Language::JavaScript | Language::TypeScript | Language::Tsx => {
            visit_jsts(lang, node, source, scope, out, None, None, 0)
        }
        Language::Go => visit_go(node, source, scope, out, 0),
        Language::C | Language::Cpp => visit_c_cpp(lang, node, source, scope, out, None, None, 0),
        Language::GdScript => {}
    }
}

// ---------------------------------------------------------------------------
// Rust
// ---------------------------------------------------------------------------

fn rust_base_type_name(mut node: Node, source: &str) -> String {
    loop {
        match node.kind() {
            "type_identifier" | "identifier" | "primitive_type" => {
                return node_text(node, source).to_string();
            }
            "generic_type" | "reference_type" | "pointer_type" => {
                if let Some(inner) = node.child_by_field_name("type") {
                    node = inner;
                } else {
                    return node_text(node, source).to_string();
                }
            }
            "scoped_type_identifier" => {
                return node
                    .child_by_field_name("name")
                    .map(|n| node_text(n, source).to_string())
                    .unwrap_or_else(|| node_text(node, source).to_string());
            }
            _ => return clean_signature(node_text(node, source)),
        }
    }
}

/// Find the earliest line of immediately contiguous `#[...]` attribute siblings before `node`.
fn rust_outer_start_line(node: Node) -> usize {
    let mut start_line = node.start_position().row + 1;
    let mut cur = node;
    while let Some(prev) = cur.prev_sibling() {
        if prev.kind() == "attribute_item" {
            start_line = prev.start_position().row + 1;
            cur = prev;
        } else {
            break;
        }
    }
    start_line
}

fn visit_rust(
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "function_item" | "function_signature_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    let kind = if scope.last().is_some_and(ScopeEntry::is_type) {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name,
                        kind,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "struct_item" | "enum_item" | "union_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    let kind = match child.kind() {
                        "enum_item" => SymbolKind::Enum,
                        _ => SymbolKind::Struct,
                    };
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name,
                        kind,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "trait_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body = child.child_by_field_name("body");
                    let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name: name.clone(),
                        kind: SymbolKind::Trait,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                    if let Some(body_node) = body {
                        scope.push(ScopeEntry::type_scope(name));
                        visit_rust(body_node, source, scope, out, depth + 1);
                        scope.pop();
                    }
                }
            }
            "impl_item" => {
                let body = child.child_by_field_name("body");
                let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| child.end_byte());
                let sig = slice_before(source, child.start_byte(), body_start);
                let type_name = child
                    .child_by_field_name("type")
                    .map(|t| rust_base_type_name(t, source))
                    .unwrap_or_else(|| sig.clone());
                out.push(Symbol {
                    qualified_name: build_qualified(Language::Rust, scope, &type_name),
                    name: type_name.clone(),
                    kind: SymbolKind::Impl,
                    signature: sig,
                    start_line: child.start_position().row + 1,
                    outer_start_line: rust_outer_start_line(child),
                    end_line: node_end_line(child),
                    depth: scope.len(),
                    name_span: None,
                });
                if let Some(body_node) = body {
                    scope.push(ScopeEntry::type_scope(type_name));
                    visit_rust(body_node, source, scope, out, depth + 1);
                    scope.pop();
                }
            }
            "mod_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body = child.child_by_field_name("body");
                    let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name: name.clone(),
                        kind: SymbolKind::Module,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                    if let Some(body_node) = body {
                        scope.push(ScopeEntry::namespace(name));
                        visit_rust(body_node, source, scope, out, depth + 1);
                        scope.pop();
                    }
                }
            }
            "type_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let sig = slice_before(source, child.start_byte(), child.end_byte());
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name,
                        kind: SymbolKind::Type,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "const_item" | "static_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let sig = slice_before(source, child.start_byte(), child.end_byte());
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name,
                        kind: SymbolKind::Const,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "macro_definition" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let sig = format!("macro_rules! {}", name);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Rust, scope, &name),
                        name,
                        kind: SymbolKind::Macro,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: rust_outer_start_line(child),
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "foreign_mod_item" => {
                if let Some(body) = child.child_by_field_name("body") {
                    visit_rust(body, source, scope, out, depth + 1);
                }
            }
            "ERROR" => {
                visit_rust(child, source, scope, out, depth + 1);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Python
// ---------------------------------------------------------------------------

fn visit_python(
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        let (target, outer_start_line) = if child.kind() == "decorated_definition" {
            let Some(def) = child.child_by_field_name("definition") else {
                continue;
            };
            (def, child.start_position().row + 1)
        } else {
            (child, child.start_position().row + 1)
        };

        match target.kind() {
            "class_definition" => {
                if let Some(name_node) = target.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body = target.child_by_field_name("body");
                    let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| target.end_byte());
                    let sig = slice_before(source, target.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Python, scope, &name),
                        name: name.clone(),
                        kind: SymbolKind::Class,
                        signature: sig,
                        start_line: target.start_position().row + 1,
                        outer_start_line,
                        end_line: node_end_line(target),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                    if let Some(body_node) = body {
                        scope.push(ScopeEntry::type_scope(name));
                        visit_python(body_node, source, scope, out, depth + 1);
                        scope.pop();
                    }
                }
            }
            "function_definition" => {
                if let Some(name_node) = target.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body_start = target
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| target.end_byte());
                    let sig = slice_before(source, target.start_byte(), body_start);
                    let kind = if scope.last().is_some_and(ScopeEntry::is_type) {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Python, scope, &name),
                        name,
                        kind,
                        signature: sig,
                        start_line: target.start_position().row + 1,
                        outer_start_line,
                        end_line: node_end_line(target),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "ERROR" => {
                visit_python(target, source, scope, out, depth + 1);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// JavaScript / TypeScript / TSX
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn visit_jsts(
    lang: Language,
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    export_start_byte: Option<usize>,
    export_start_line: Option<usize>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "export_statement" => {
                if let Some(decl) = child.child_by_field_name("declaration") {
                    handle_jsts_decl(
                        lang,
                        decl,
                        source,
                        scope,
                        out,
                        Some(child.start_byte()),
                        Some(child.start_position().row + 1),
                        depth + 1,
                    );
                }
            }
            "ambient_declaration" => {
                visit_jsts(
                    lang,
                    child,
                    source,
                    scope,
                    out,
                    export_start_byte.or(Some(child.start_byte())),
                    export_start_line.or(Some(child.start_position().row + 1)),
                    depth + 1,
                );
            }
            "ERROR" => {
                visit_jsts(lang, child, source, scope, out, None, None, depth + 1);
            }
            _ => {
                handle_jsts_decl(
                    lang,
                    child,
                    source,
                    scope,
                    out,
                    export_start_byte,
                    export_start_line,
                    depth + 1,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_jsts_decl(
    lang: Language,
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    prefix_start_byte: Option<usize>,
    prefix_start_line: Option<usize>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let sig_start = prefix_start_byte.unwrap_or_else(|| node.start_byte());
    let outer_start = prefix_start_line.unwrap_or_else(|| node.start_position().row + 1);
    let is_exported = prefix_start_byte.is_some();

    match node.kind() {
        "ambient_declaration" => {
            visit_jsts(
                lang,
                node,
                source,
                scope,
                out,
                prefix_start_byte.or(Some(node.start_byte())),
                prefix_start_line.or(Some(node.start_position().row + 1)),
                depth + 1,
            );
        }
        "function_declaration" | "generator_function_declaration" | "function_signature" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let body_start = node
                    .child_by_field_name("body")
                    .map(|b| b.start_byte())
                    .unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, body_start);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name,
                    kind: SymbolKind::Function,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
            }
        }
        "class_declaration" | "abstract_class_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let body = node.child_by_field_name("body");
                let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, body_start);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name: name.clone(),
                    kind: SymbolKind::Class,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
                if let Some(body_node) = body {
                    scope.push(ScopeEntry::type_scope(name));
                    visit_jsts_class_body(lang, body_node, source, scope, out);
                    scope.pop();
                }
            }
        }
        "interface_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let body_start = node
                    .child_by_field_name("body")
                    .map(|b| b.start_byte())
                    .unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, body_start);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name,
                    kind: SymbolKind::Interface,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
            }
        }
        "type_alias_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let sig = slice_before(source, sig_start, node.end_byte());
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name,
                    kind: SymbolKind::Type,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
            }
        }
        "enum_declaration" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let body_start = node
                    .child_by_field_name("body")
                    .map(|b| b.start_byte())
                    .unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, body_start);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name,
                    kind: SymbolKind::Enum,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
            }
        }
        "internal_module" | "module" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let name = node_text(name_node, source).to_string();
                let body = node.child_by_field_name("body");
                let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, body_start);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name: name.clone(),
                    kind: SymbolKind::Namespace,
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
                if let Some(body_node) = body {
                    scope.push(ScopeEntry::namespace(name));
                    visit_jsts(lang, body_node, source, scope, out, None, None, depth + 1);
                    scope.pop();
                }
            }
        }
        "lexical_declaration" | "variable_declaration" => {
            let mut cursor = node.walk();
            for decl in node.children(&mut cursor) {
                if decl.kind() != "variable_declarator" {
                    continue;
                }
                let Some(name_node) = decl.child_by_field_name("name") else {
                    continue;
                };
                if name_node.kind() != "identifier" {
                    continue;
                }
                let value = decl.child_by_field_name("value");
                let is_fn_value = value.is_some_and(|v| {
                    matches!(
                        v.kind(),
                        "arrow_function" | "function_expression" | "function" | "generator_function"
                    )
                });
                if !is_exported && !is_fn_value {
                    continue;
                }
                let name = node_text(name_node, source).to_string();
                let sig_end = value
                    .filter(|_| is_fn_value)
                    .and_then(|v| v.child_by_field_name("body"))
                    .filter(|b| b.kind() == "statement_block")
                    .map(|b| b.start_byte())
                    .unwrap_or_else(|| node.end_byte());
                let sig = slice_before(source, sig_start, sig_end);
                out.push(Symbol {
                    qualified_name: build_qualified(lang, scope, &name),
                    name,
                    kind: if is_fn_value {
                        SymbolKind::Function
                    } else {
                        SymbolKind::Variable
                    },
                    signature: sig,
                    start_line: node.start_position().row + 1,
                    outer_start_line: outer_start,
                    end_line: node_end_line(node),
                    depth: scope.len(),
                    name_span: Some((name_node.start_byte(), name_node.end_byte())),
                });
            }
        }
        _ => {}
    }
}

fn visit_jsts_class_body(
    lang: Language,
    body: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
) {
    let mut cursor = body.walk();
    for child in body.children(&mut cursor) {
        match child.kind() {
            "method_definition" | "abstract_method_signature" | "method_signature" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name: build_qualified(lang, scope, &name),
                        name,
                        kind: SymbolKind::Method,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: child.start_position().row + 1,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "public_field_definition" | "field_definition" => {
                let value = child.child_by_field_name("value");
                let is_fn = value.is_some_and(|v| {
                    matches!(v.kind(), "arrow_function" | "function_expression" | "function")
                });
                if !is_fn {
                    continue;
                }
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let sig_end = value
                        .and_then(|v| v.child_by_field_name("body"))
                        .filter(|b| b.kind() == "statement_block")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), sig_end);
                    out.push(Symbol {
                        qualified_name: build_qualified(lang, scope, &name),
                        name,
                        kind: SymbolKind::Method,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: child.start_position().row + 1,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Go
// ---------------------------------------------------------------------------

fn go_receiver_type_name(receiver: Node, source: &str) -> Option<String> {
    let mut cursor = receiver.walk();
    for child in receiver.children(&mut cursor) {
        if child.kind() == "parameter_declaration" {
            if let Some(ty) = child.child_by_field_name("type") {
                return Some(go_unwrap_type(ty, source));
            }
        }
    }
    None
}

fn go_unwrap_type(mut node: Node, source: &str) -> String {
    loop {
        match node.kind() {
            "pointer_type" => {
                if let Some(inner) = node.named_child(0) {
                    node = inner;
                } else {
                    return node_text(node, source).to_string();
                }
            }
            "generic_type" => {
                if let Some(inner) = node.child_by_field_name("type") {
                    node = inner;
                } else {
                    return node_text(node, source).to_string();
                }
            }
            _ => return node_text(node, source).to_string(),
        }
    }
}

fn visit_go(
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "function_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Go, scope, &name),
                        name,
                        kind: SymbolKind::Function,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: child.start_position().row + 1,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "method_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(name_node, source).to_string();
                    let recv = child
                        .child_by_field_name("receiver")
                        .and_then(|r| go_receiver_type_name(r, source));
                    let qualified_name = match recv {
                        Some(r) => format!("{}.{}", r, name),
                        None => build_qualified(Language::Go, scope, &name),
                    };
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, child.start_byte(), body_start);
                    out.push(Symbol {
                        qualified_name,
                        name,
                        kind: SymbolKind::Method,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: child.start_position().row + 1,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "type_declaration" => {
                let mut tc = child.walk();
                for spec in child.children(&mut tc) {
                    if !matches!(spec.kind(), "type_spec" | "type_alias") {
                        continue;
                    }
                    let Some(name_node) = spec.child_by_field_name("name") else {
                        continue;
                    };
                    let name = node_text(name_node, source).to_string();
                    let ty = spec.child_by_field_name("type");
                    let (kind, sig_end) = match ty.map(|t| t.kind()) {
                        Some("struct_type") => {
                            let body_start = ty
                                .and_then(|t| {
                                    let mut sc = t.walk();
                                    let res = t
                                        .children(&mut sc)
                                        .find(|c| c.kind() == "field_declaration_list")
                                        .map(|c| c.start_byte());
                                    res
                                })
                                .unwrap_or_else(|| spec.end_byte());
                            (SymbolKind::Struct, body_start)
                        }
                        Some("interface_type") => {
                            let body_start = ty
                                .and_then(|t| {
                                    let text = node_text(t, source);
                                    text.find('{').map(|off| t.start_byte() + off)
                                })
                                .unwrap_or_else(|| spec.end_byte());
                            (SymbolKind::Interface, body_start)
                        }
                        _ => (SymbolKind::Type, spec.end_byte()),
                    };
                    let raw_spec = slice_before(source, spec.start_byte(), sig_end);
                    let sig = format!("type {}", raw_spec);
                    out.push(Symbol {
                        qualified_name: build_qualified(Language::Go, scope, &name),
                        name: name.clone(),
                        kind,
                        signature: sig,
                        start_line: spec.start_position().row + 1,
                        outer_start_line: child.start_position().row + 1,
                        end_line: node_end_line(spec),
                        depth: scope.len(),
                        name_span: Some((name_node.start_byte(), name_node.end_byte())),
                    });
                }
            }
            "ERROR" => {
                visit_go(child, source, scope, out, depth + 1);
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// C / C++
// ---------------------------------------------------------------------------

/// Unwrap C/C++ declarators to recover `(short_name, qualified_override, name_span)`.
fn c_cpp_declarator_name(
    root: Node,
    source: &str,
) -> Option<(String, Option<String>, (usize, usize))> {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node.kind() {
            "identifier" | "type_identifier" | "field_identifier" | "destructor_name"
            | "operator_name" => {
                let text = node_text(node, source).to_string();
                return Some((text, None, (node.start_byte(), node.end_byte())));
            }
            "qualified_identifier" => {
                let full = clean_signature(node_text(node, source));
                if let Some(name_node) = node.child_by_field_name("name") {
                    let short = node_text(name_node, source).to_string();
                    return Some((
                        short,
                        Some(full),
                        (name_node.start_byte(), name_node.end_byte()),
                    ));
                }
            }
            "function_declarator"
            | "pointer_declarator"
            | "reference_declarator"
            | "parenthesized_declarator"
            | "attributed_declarator" => {
                if let Some(inner) = node
                    .child_by_field_name("declarator")
                    .or_else(|| node.named_child(0))
                {
                    stack.push(inner);
                }
            }
            _ => {
                let mut cursor = node.walk();
                let children: Vec<Node> = node.named_children(&mut cursor).collect();
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn visit_c_cpp(
    lang: Language,
    node: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    template_start_byte: Option<usize>,
    template_start_line: Option<usize>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        handle_c_cpp_node(
            lang,
            child,
            source,
            scope,
            out,
            template_start_byte,
            template_start_line,
            depth + 1,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_c_cpp_node(
    lang: Language,
    child: Node,
    source: &str,
    scope: &mut Vec<ScopeEntry>,
    out: &mut Vec<Symbol>,
    template_start_byte: Option<usize>,
    template_start_line: Option<usize>,
    depth: usize,
) {
    if depth >= MAX_AST_RECURSION_DEPTH {
        return;
    }
    let sig_start = template_start_byte.unwrap_or_else(|| child.start_byte());
    let outer_start = template_start_line.unwrap_or_else(|| child.start_position().row + 1);

    match child.kind() {
        "template_declaration" => {
            let mut tc = child.walk();
            for inner in child.named_children(&mut tc) {
                if inner.kind() == "template_parameter_list" {
                    continue;
                }
                handle_c_cpp_node(
                    lang,
                    inner,
                    source,
                    scope,
                    out,
                    Some(child.start_byte()),
                    Some(child.start_position().row + 1),
                    depth + 1,
                );
            }
        }
        "linkage_specification" => {
            if let Some(body) = child.child_by_field_name("body") {
                visit_c_cpp(lang, body, source, scope, out, None, None, depth + 1);
            }
        }
        "namespace_definition" => {
            let name_node = child.child_by_field_name("name");
            let name = name_node
                .map(|n| node_text(n, source).to_string())
                .unwrap_or_else(|| "<anonymous>".to_string());
            let body = child.child_by_field_name("body");
            let body_start = body.map(|b| b.start_byte()).unwrap_or_else(|| child.end_byte());
            let sig = slice_before(source, sig_start, body_start);
            out.push(Symbol {
                qualified_name: build_qualified(lang, scope, &name),
                name: name.clone(),
                kind: SymbolKind::Namespace,
                signature: sig,
                start_line: child.start_position().row + 1,
                outer_start_line: outer_start,
                end_line: node_end_line(child),
                depth: scope.len(),
                name_span: name_node.map(|n| (n.start_byte(), n.end_byte())),
            });
            if let Some(body_node) = body {
                scope.push(ScopeEntry::namespace(name));
                visit_c_cpp(lang, body_node, source, scope, out, None, None, depth + 1);
                scope.pop();
            }
        }
        "function_definition" => {
            if let Some(decl) = child.child_by_field_name("declarator") {
                if let Some((short, qual_override, span)) = c_cpp_declarator_name(decl, source) {
                    let body_start = child
                        .child_by_field_name("body")
                        .map(|b| b.start_byte())
                        .unwrap_or_else(|| child.end_byte());
                    let sig = slice_before(source, sig_start, body_start);
                    let in_type_scope = scope.last().is_some_and(ScopeEntry::is_type);
                    let has_qual_override = qual_override.is_some();
                    let qualified_name =
                        qual_override.unwrap_or_else(|| build_qualified(lang, scope, &short));
                    let kind = if in_type_scope || has_qual_override {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    out.push(Symbol {
                        qualified_name,
                        name: short,
                        kind,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: outer_start,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some(span),
                    });
                }
            }
        }
        "struct_specifier" | "class_specifier" | "enum_specifier" | "union_specifier" => {
            // Only emit actual definitions (with a body), not forward-ref type mentions.
            let Some(body) = child.child_by_field_name("body") else {
                return;
            };
            let Some(name_node) = child.child_by_field_name("name") else {
                return;
            };
            let name = node_text(name_node, source).to_string();
            let sig = slice_before(source, sig_start, body.start_byte());
            let kind = match child.kind() {
                "class_specifier" => SymbolKind::Class,
                "enum_specifier" => SymbolKind::Enum,
                _ => SymbolKind::Struct,
            };
            out.push(Symbol {
                qualified_name: build_qualified(lang, scope, &name),
                name: name.clone(),
                kind,
                signature: sig,
                start_line: child.start_position().row + 1,
                outer_start_line: outer_start,
                end_line: node_end_line(child),
                depth: scope.len(),
                name_span: Some((name_node.start_byte(), name_node.end_byte())),
            });
            if matches!(
                child.kind(),
                "struct_specifier" | "class_specifier" | "union_specifier"
            ) {
                scope.push(ScopeEntry::type_scope(name));
                visit_c_cpp(lang, body, source, scope, out, None, None, depth + 1);
                scope.pop();
            }
        }
        "declaration" => {
            // Top-level struct/class/enum definitions in C/C++ are often wrapped in a `declaration`
            // (e.g. `struct Vec2 { float x; };`).
            let mut dc = child.walk();
            for sub in child.named_children(&mut dc) {
                if matches!(
                    sub.kind(),
                    "struct_specifier" | "class_specifier" | "enum_specifier" | "union_specifier"
                ) && sub.child_by_field_name("body").is_some()
                {
                    handle_c_cpp_node(
                        lang,
                        sub,
                        source,
                        scope,
                        out,
                        template_start_byte,
                        template_start_line,
                        depth + 1,
                    );
                }
            }
        }
        "type_definition" => {
            if let Some(decl) = child.child_by_field_name("declarator") {
                if let Some((name, _, span)) = c_cpp_declarator_name(decl, source) {
                    let type_node = child.child_by_field_name("type");
                    let body = type_node.and_then(|t| t.child_by_field_name("body"));
                    let sig = match body {
                        Some(body_node) => {
                            let header = slice_before(source, sig_start, body_node.start_byte());
                            if header.is_empty() {
                                clean_signature(&format!("typedef {}", name))
                            } else {
                                clean_signature(&format!("{} {}", header, name))
                            }
                        }
                        None => slice_before(source, sig_start, child.end_byte()),
                    };
                    out.push(Symbol {
                        qualified_name: build_qualified(lang, scope, &name),
                        name: name.clone(),
                        kind: SymbolKind::Type,
                        signature: sig,
                        start_line: child.start_position().row + 1,
                        outer_start_line: outer_start,
                        end_line: node_end_line(child),
                        depth: scope.len(),
                        name_span: Some(span),
                    });

                    if let (Some(type_node), Some(body_node)) = (type_node, body) {
                        let tag_node = type_node.child_by_field_name("name");
                        let tag_name = tag_node
                            .map(|n| node_text(n, source).to_string())
                            .filter(|s| !s.is_empty());

                        if let (Some(tn), Some(tag)) = (tag_node, tag_name.as_ref()) {
                            if tag != &name
                                && matches!(
                                    type_node.kind(),
                                    "struct_specifier"
                                        | "class_specifier"
                                        | "enum_specifier"
                                        | "union_specifier"
                                )
                            {
                                let tag_kind = match type_node.kind() {
                                    "class_specifier" => SymbolKind::Class,
                                    "enum_specifier" => SymbolKind::Enum,
                                    _ => SymbolKind::Struct,
                                };
                                let tag_sig = slice_before(
                                    source,
                                    type_node.start_byte(),
                                    body_node.start_byte(),
                                );
                                out.push(Symbol {
                                    qualified_name: build_qualified(lang, scope, tag),
                                    name: tag.clone(),
                                    kind: tag_kind,
                                    signature: tag_sig,
                                    start_line: type_node.start_position().row + 1,
                                    outer_start_line: outer_start,
                                    end_line: node_end_line(type_node),
                                    depth: scope.len(),
                                    name_span: Some((tn.start_byte(), tn.end_byte())),
                                });
                            }
                        }

                        if matches!(
                            type_node.kind(),
                            "struct_specifier" | "class_specifier" | "union_specifier"
                        ) {
                            let scope_name = tag_name.unwrap_or(name);
                            scope.push(ScopeEntry::type_scope(scope_name));
                            visit_c_cpp(lang, body_node, source, scope, out, None, None, depth + 1);
                            scope.pop();
                        }
                    }
                }
            }
        }
        "preproc_ifdef" | "preproc_if" | "preproc_else" | "preproc_elif" | "ERROR" => {
            visit_c_cpp(lang, child, source, scope, out, None, None, depth + 1);
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// GDScript regex fallback
// ---------------------------------------------------------------------------

fn gdscript_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(\s*)(class_name|class|static\s+func|func|signal)\s+([A-Za-z_][A-Za-z0-9_]*)",
        )
        .unwrap()
    })
}

fn extract_gdscript_symbols(content: &str) -> Vec<Symbol> {
    let lines: Vec<&str> = content.lines().collect();
    let mut symbols = Vec::new();
    let mut class_stack: Vec<(usize, String)> = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        let Some(caps) = gdscript_regex().captures(line) else {
            continue;
        };
        let indent = caps.get(1).map(|m| m.as_str().len()).unwrap_or(0);
        let kw = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let name = caps.get(3).map(|m| m.as_str()).unwrap_or("").to_string();

        while class_stack
            .last()
            .is_some_and(|(class_indent, _)| indent <= *class_indent)
        {
            class_stack.pop();
        }

        let depth = class_stack.len();
        let scope: Vec<ScopeEntry> = class_stack
            .iter()
            .map(|(_, c)| ScopeEntry::type_scope(c.clone()))
            .collect();
        let qualified_name = build_qualified(Language::GdScript, &scope, &name);

        let kind = match kw {
            "class_name" | "class" => SymbolKind::Class,
            "signal" => SymbolKind::Signal,
            _ if depth > 0 => SymbolKind::Method,
            _ => SymbolKind::Function,
        };

        // Estimate indentation-scoped block end line for `class` / `func`.
        let end_line = if matches!(kw, "class" | "func" | "static func") || kw.starts_with("static")
        {
            let mut end = idx + 1;
            for (j, next) in lines.iter().enumerate().skip(idx + 1) {
                let trimmed = next.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let next_indent = next.len() - next.trim_start().len();
                if next_indent <= indent {
                    break;
                }
                end = j + 1;
            }
            end
        } else {
            idx + 1
        };

        symbols.push(Symbol {
            name: name.clone(),
            qualified_name,
            kind,
            signature: clean_signature(line),
            start_line: idx + 1,
            outer_start_line: idx + 1,
            end_line,
            depth,
            name_span: None,
        });

        if kw == "class" {
            class_stack.push((indent, name));
        }
    }
    symbols
}

fn strip_gdscript_comment_and_strings(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    let mut in_quote: Option<char> = None;
    while let Some(ch) = chars.next() {
        if let Some(q) = in_quote {
            if ch == '\\' {
                chars.next();
            } else if ch == q {
                in_quote = None;
            }
            out.push(' ');
        } else if ch == '#' {
            break;
        } else if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

fn gdscript_ident_tokens(code: &str) -> impl Iterator<Item = &str> {
    gdscript_ident_tokens_with_col(code).map(|(_, tok)| tok)
}

fn gdscript_ident_tokens_with_col(code: &str) -> impl Iterator<Item = (usize, &str)> {
    let bytes = code.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push((start, &code[start..i]));
        } else {
            i += 1;
        }
    }
    out.into_iter()
}

/// Maximum number of syntax issues included in a post-edit warning.
const MAX_SYNTAX_ISSUES: usize = 5;

/// A syntax error or missing token reported by Tree-sitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxIssue {
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number (byte offset on line + 1).
    pub column: usize,
    /// Short description (e.g. `syntax error` or `missing ';'`).
    pub detail: String,
}

/// Collect bounded, deduplicated 1-indexed syntax errors (`ERROR` / `MISSING`
/// nodes) for a supported Tree-sitter language. Returns `(issues, total_found)`.
pub fn find_syntax_issues(
    lang: Language,
    content: &str,
    max_issues: usize,
) -> (Vec<SyntaxIssue>, usize) {
    if content.len() as u64 > MAX_PARSE_FILE_BYTES {
        return (Vec::new(), 0);
    }
    let Some(ts_lang) = lang.ts_language() else {
        return (Vec::new(), 0);
    };
    let mut parser = Parser::new();
    if parser.set_language(&ts_lang).is_err() {
        return (Vec::new(), 0);
    }
    let Some(tree) = parser.parse(content, None) else {
        return (Vec::new(), 0);
    };
    let root = tree.root_node();
    if !root.has_error() {
        return (Vec::new(), 0);
    }

    let mut issues = Vec::new();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    let mut total_found = 0usize;

    let mut cursor = root.walk();
    'walk: loop {
        let node = cursor.node();
        let mut descend = node.has_error();

        if node.is_missing() {
            let pos = node.start_position();
            let line = pos.row + 1;
            let column = pos.column + 1;
            if seen.insert((line, column)) {
                total_found += 1;
                if issues.len() < max_issues {
                    let kind = node.kind().replace('\n', "\\n");
                    let detail = if kind.is_empty() {
                        "missing token".to_string()
                    } else {
                        format!("missing '{}'", kind)
                    };
                    issues.push(SyntaxIssue {
                        line,
                        column,
                        detail,
                    });
                }
            }
            descend = false;
        } else if node.is_error() {
            let pos = node.start_position();
            let line = pos.row + 1;
            let column = pos.column + 1;
            if seen.insert((line, column)) {
                total_found += 1;
                if issues.len() < max_issues {
                    issues.push(SyntaxIssue {
                        line,
                        column,
                        detail: "syntax error".to_string(),
                    });
                }
            }
            // Skip descending into an ERROR node's children to prevent cascading noise.
            descend = false;
        }

        if descend && cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() {
                break 'walk;
            }
        }
    }

    if total_found == 0 {
        total_found = 1;
        if max_issues > 0 {
            issues.push(SyntaxIssue {
                line: 1,
                column: 1,
                detail: "syntax error".to_string(),
            });
        }
    }

    (issues, total_found)
}

/// Parse post-edit file content with Tree-sitter for supported languages and
/// return a concise, line-numbered actionable warning if syntax errors exist.
pub fn check_syntax(path: &Path, content: &str) -> Option<String> {
    let lang = Language::from_path(path)?;
    let (issues, total_found) = find_syntax_issues(lang, content, MAX_SYNTAX_ISSUES);
    if issues.is_empty() {
        return None;
    }

    let lines: Vec<&str> = content.lines().collect();
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_else(|| path.to_str().unwrap_or("file"));

    let mut out = format!(
        "[syntax warning] Tree-sitter detected syntax error(s) in {}:",
        display_name
    );
    for issue in &issues {
        let snippet = lines
            .get(issue.line.saturating_sub(1))
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|l| {
                if l.chars().count() > 80 {
                    let cut: String = l.chars().take(77).collect();
                    format!(" (`{}...`)", cut)
                } else {
                    format!(" (`{}`)", l)
                }
            })
            .unwrap_or_default();
        out.push_str(&format!(
            "\n  - line {}, col {}: {}{}",
            issue.line, issue.column, issue.detail, snippet
        ));
    }
    if total_found > issues.len() {
        out.push_str(&format!("\n  ... (+{} more)", total_found - issues.len()));
    }
    out.push_str("\nFix the syntax error(s) before finishing.");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_multiline_signature_nested_methods_and_references() {
        let src = r#"
// Mention Runner in a comment and "Runner" in a string
#[derive(Debug)]
pub struct Runner {
    id: usize,
}

impl Runner {
    pub async fn execute(
        &self,
        retries: usize,
    ) -> Result<(), String> {
        let note = "execute";
        self.helper(retries);
        Ok(())
    }

    fn helper(&self, n: usize) {
        let _ = n;
    }
}

pub fn run(r: &Runner) {
    let _ = r.execute(3);
}
"#;
        let parsed = ParsedFile::parse(Language::Rust, src);
        let names: Vec<(&str, &str, SymbolKind, usize)> = parsed
            .symbols
            .iter()
            .map(|s| (s.name.as_str(), s.qualified_name.as_str(), s.kind, s.depth))
            .collect();
        assert_eq!(
            names,
            vec![
                ("Runner", "Runner", SymbolKind::Struct, 0),
                ("Runner", "Runner", SymbolKind::Impl, 0),
                ("execute", "Runner::execute", SymbolKind::Method, 1),
                ("helper", "Runner::helper", SymbolKind::Method, 1),
                ("run", "run", SymbolKind::Function, 0),
            ]
        );

        let runner = &parsed.symbols[0];
        assert_eq!(runner.start_line, 4);
        assert_eq!(runner.outer_start_line, 3); // includes #[derive(Debug)]
        assert_eq!(runner.end_line, 6);

        let exec = &parsed.symbols[2];
        assert_eq!(
            exec.signature,
            "pub async fn execute(&self, retries: usize) -> Result<(), String>"
        );
        assert_eq!(exec.start_line, 9);
        assert_eq!(exec.end_line, 16);

        // Comments and string literals must NOT appear in AST references.
        let runner_refs = parsed.find_references(src, "Runner");
        assert_eq!(
            runner_refs.iter().map(|r| r.line).collect::<Vec<_>>(),
            vec![8, 23] // `impl Runner` and `r: &Runner`, NOT line 2 comment/string or line 4 def
        );

        let exec_refs = parsed.find_references(src, "execute");
        assert_eq!(
            exec_refs.iter().map(|r| r.line).collect::<Vec<_>>(),
            vec![24] // `r.execute(3)`, NOT line 9 def or line 13 string literal
        );
    }

    #[test]
    fn python_decorators_nested_methods_and_references() {
        let src = r#"
# Service comment
class Service:
    @staticmethod
    def build(name: str) -> "Service":
        return Service()

    async def stop(self) -> None:
        pass

def boot():
    s = Service.build("api")
    return s
"#;
        let parsed = ParsedFile::parse(Language::Python, src);
        let qnames: Vec<&str> = parsed
            .symbols
            .iter()
            .map(|s| s.qualified_name.as_str())
            .collect();
        assert_eq!(qnames, vec!["Service", "Service.build", "Service.stop", "boot"]);
        assert_eq!(parsed.symbols[1].outer_start_line, 4);
        assert_eq!(parsed.symbols[1].start_line, 5);

        let refs = parsed.find_references(src, "Service");
        assert_eq!(
            refs.iter().map(|r| r.line).collect::<Vec<_>>(),
            vec![6, 12] // excludes comment on line 2, def on line 3, and string "Service" on line 5
        );
    }

    #[test]
    fn typescript_classes_methods_arrows_and_references() {
        let src = r#"
export interface Config {
    host: string;
}
export class Client {
    constructor(private cfg: Config) {}
    async send(payload: string): Promise<void> {
        // send comment
        const label = "send";
    }
}
const internal = (c: Client) => {
    return c.send("hi");
};
const scalar = 42;
"#;
        let parsed = ParsedFile::parse(Language::TypeScript, src);
        let qnames: Vec<&str> = parsed
            .symbols
            .iter()
            .map(|s| s.qualified_name.as_str())
            .collect();
        assert_eq!(
            qnames,
            vec!["Config", "Client", "Client.constructor", "Client.send", "internal"]
        );
        let send_refs = parsed.find_references(src, "send");
        assert_eq!(send_refs.iter().map(|r| r.line).collect::<Vec<_>>(), vec![13]);
    }

    #[test]
    fn go_and_cpp_symbols_and_references() {
        let go_src = r#"
package main

type Server struct {
    addr string
}

func (s *Server) Start() error {
    return nil
}

func main() {
    s := &Server{}
    _ = s.Start()
}
"#;
        let go_parsed = ParsedFile::parse(Language::Go, go_src);
        let go_qnames: Vec<&str> = go_parsed
            .symbols
            .iter()
            .map(|s| s.qualified_name.as_str())
            .collect();
        assert_eq!(go_qnames, vec!["Server", "Server.Start", "main"]);
        assert_eq!(
            go_parsed
                .find_references(go_src, "Start")
                .iter()
                .map(|r| r.line)
                .collect::<Vec<_>>(),
            vec![14]
        );

        let cpp_src = r#"
namespace app {
class Engine {
public:
    void tick(int dt) {}
};
}
int main() {
    app::Engine e;
    e.tick(16);
}
"#;
        let cpp_parsed = ParsedFile::parse(Language::Cpp, cpp_src);
        let cpp_qnames: Vec<&str> = cpp_parsed
            .symbols
            .iter()
            .map(|s| s.qualified_name.as_str())
            .collect();
        assert_eq!(
            cpp_qnames,
            vec!["app", "app::Engine", "app::Engine::tick", "main"]
        );
        assert_eq!(
            cpp_parsed
                .find_references(cpp_src, "tick")
                .iter()
                .map(|r| r.line)
                .collect::<Vec<_>>(),
            vec![10]
        );
    }

    #[test]
    fn c_javascript_tsx_gdscript_and_syntax_error_recovery() {
        // C
        let c_src = r#"
typedef struct Point {
    int x;
    int y;
} Point;

int add_points(Point a, Point b) {
    return a.x + b.x;
}
"#;
        let c_parsed = ParsedFile::parse(Language::C, c_src);
        assert!(c_parsed.symbols.iter().any(|s| s.name == "Point" && s.kind == SymbolKind::Type));
        assert!(c_parsed
            .symbols
            .iter()
            .any(|s| s.name == "add_points" && s.kind == SymbolKind::Function));

        // JavaScript
        let js_src = r#"
export class Store {
    get(key) { return key; }
}
const helper = (s) => s.get("k");
"#;
        let js_parsed = ParsedFile::parse(Language::JavaScript, js_src);
        let js_qnames: Vec<&str> = js_parsed.symbols.iter().map(|s| s.qualified_name.as_str()).collect();
        assert_eq!(js_qnames, vec!["Store", "Store.get", "helper"]);
        assert_eq!(
            js_parsed.find_references(js_src, "get").iter().map(|r| r.line).collect::<Vec<_>>(),
            vec![5]
        );

        // TSX
        let tsx_src = r#"
export interface Props { title: string; }
export function Banner({ title }: Props) {
    return <h1>{title}</h1>;
}
"#;
        let tsx_parsed = ParsedFile::parse(Language::Tsx, tsx_src);
        let tsx_names: Vec<&str> = tsx_parsed.symbols.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(tsx_names, vec!["Props", "Banner"]);

        // GDScript fallback
        let gd_src = r#"
class_name Hero
signal damaged(amount: int)
func take_hit(n: int) -> void:
    # damaged comment
    var label = "damaged"
    damaged.emit(n)
"#;
        let gd_parsed = ParsedFile::parse(Language::GdScript, gd_src);
        assert!(gd_parsed.symbols.iter().any(|s| s.name == "take_hit"));
        assert_eq!(
            gd_parsed.find_references(gd_src, "damaged").iter().map(|r| r.line).collect::<Vec<_>>(),
            vec![7]
        );

        // Tree-sitter gracefully recovers symbols around a syntax error.
        let broken_rs = r#"
pub fn valid_before() -> i32 { 1 }
pub fn broken() { let x = ; }
???
pub fn valid_after() -> i32 { 2 }
"#;
        let broken_parsed = ParsedFile::parse(Language::Rust, broken_rs);
        let broken_names: Vec<&str> = broken_parsed.symbols.iter().map(|s| s.name.as_str()).collect();
        assert!(broken_names.contains(&"valid_before"), "got: {broken_names:?}");
        assert!(broken_names.contains(&"valid_after"), "got: {broken_names:?}");
    }

    #[test]
    fn namespace_and_mod_free_functions_are_functions_while_type_members_are_methods() {
        let rs_src = r#"
mod sub {
    pub fn helper() -> i32 { 1 }

    pub struct Widget;
    impl Widget {
        pub fn render(&self) {}
    }

    pub trait Draw {
        fn paint(&self);
    }
}
"#;
        let rs_parsed = ParsedFile::parse(Language::Rust, rs_src);
        let rs_kinds: Vec<(&str, SymbolKind)> = rs_parsed
            .symbols
            .iter()
            .map(|s| (s.qualified_name.as_str(), s.kind))
            .collect();
        assert_eq!(
            rs_kinds,
            vec![
                ("sub", SymbolKind::Module),
                ("sub::helper", SymbolKind::Function),
                ("sub::Widget", SymbolKind::Struct),
                ("sub::Widget", SymbolKind::Impl),
                ("sub::Widget::render", SymbolKind::Method),
                ("sub::Draw", SymbolKind::Trait),
                ("sub::Draw::paint", SymbolKind::Method),
            ]
        );

        let cpp_src = r#"
namespace app {
void helper() {}
class Engine {
public:
    void tick(int dt) {}
};
}
void Engine::stop() {}
"#;
        let cpp_parsed = ParsedFile::parse(Language::Cpp, cpp_src);
        let cpp_kinds: Vec<(&str, SymbolKind)> = cpp_parsed
            .symbols
            .iter()
            .map(|s| (s.qualified_name.as_str(), s.kind))
            .collect();
        assert_eq!(
            cpp_kinds,
            vec![
                ("app", SymbolKind::Namespace),
                ("app::helper", SymbolKind::Function),
                ("app::Engine", SymbolKind::Class),
                ("app::Engine::tick", SymbolKind::Method),
                ("Engine::stop", SymbolKind::Method),
            ]
        );
    }

    #[test]
    fn check_syntax_reports_errors_for_all_supported_languages_and_is_silent_on_valid_code() {
        let valid_cases = [
            ("ok.rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }\n"),
            ("ok.py", "def add(a, b):\n    return a + b\n"),
            ("ok.js", "export function add(a, b) { return a + b; }\n"),
            ("ok.ts", "export function add(a: number, b: number): number { return a + b; }\n"),
            ("ok.tsx", "export const El = () => <div>ok</div>;\n"),
            ("ok.go", "package main\nfunc add(a, b int) int { return a + b }\n"),
            ("ok.c", "int add(int a, int b) { return a + b; }\n"),
            ("ok.cpp", "int add(int a, int b) { return a + b; }\n"),
            ("notes.txt", "not a source file {{(\n"),
        ];
        for (name, src) in valid_cases {
            assert!(
                check_syntax(Path::new(name), src).is_none(),
                "expected no syntax warning for valid {name}"
            );
        }

        let broken_cases = [
            ("bad.rs", "fn main() {\n    let x = ;\n}\n"),
            ("bad.py", "def broken(\n    return 1\n"),
            ("bad.js", "function f(a, ) {\n    const x = ;\n}\n"),
            ("bad.ts", "function f(a: number): {\n    return a;\n}\n"),
            ("bad.go", "package main\nfunc main() {\n    x := (\n}\n"),
            ("bad.c", "int main( { return 0; }\n"),
            ("bad.cpp", "class Foo { int x = ; };\n"),
        ];
        for (name, src) in broken_cases {
            let warn = check_syntax(Path::new(name), src)
                .unwrap_or_else(|| panic!("expected syntax warning for broken {name}"));
            assert!(warn.contains("[syntax warning]"), "{name}: {warn}");
            assert!(warn.contains(name), "{name}: {warn}");
            assert!(warn.contains("line "), "{name}: {warn}");
            assert!(warn.contains("col "), "{name}: {warn}");
        }
    }

    #[test]
    fn deep_nesting_does_not_overflow_stack() {
        // Deeply nested Rust modules + deeply nested reference/generic types in impl.
        let mut rs_mods = String::new();
        for i in 0..400 {
            rs_mods.push_str(&format!("mod m{i} {{ "));
        }
        rs_mods.push_str("pub fn leaf() {}");
        for _ in 0..400 {
            rs_mods.push_str(" }");
        }
        let rs_parsed = ParsedFile::parse(Language::Rust, &rs_mods);
        assert!(rs_parsed.symbols.iter().any(|s| s.name == "m0"));
        assert!(rs_parsed.symbols.len() <= MAX_AST_RECURSION_DEPTH);

        let rs_refs = format!("impl {}Target {{ fn f(&self) {{}} }}", "&".repeat(400));
        let rs_refs_parsed = ParsedFile::parse(Language::Rust, &rs_refs);
        assert!(rs_refs_parsed
            .symbols
            .iter()
            .any(|s| s.kind == SymbolKind::Impl && s.name == "Target"));

        // Deeply nested Python classes (and malformed nested ERROR nodes).
        let mut py_classes = String::new();
        for i in 0..200 {
            for _ in 0..i {
                py_classes.push_str("  ");
            }
            py_classes.push_str(&format!("class C{i}:\n"));
        }
        for _ in 0..200 {
            py_classes.push_str("  ");
        }
        py_classes.push_str("def leaf(self): pass\n");
        let py_parsed = ParsedFile::parse(Language::Python, &py_classes);
        assert!(py_parsed.symbols.iter().any(|s| s.name == "C0"));
        assert!(py_parsed.symbols.len() <= MAX_AST_RECURSION_DEPTH);

        // Deeply nested TypeScript namespaces (exercises visit_jsts <-> handle_jsts_decl recursion).
        let mut ts_ns = String::new();
        for i in 0..300 {
            ts_ns.push_str(&format!("export namespace n{i} {{ "));
        }
        ts_ns.push_str("export function leaf(): void {}");
        for _ in 0..300 {
            ts_ns.push_str(" }");
        }
        let ts_parsed = ParsedFile::parse(Language::TypeScript, &ts_ns);
        assert!(ts_parsed.symbols.iter().any(|s| s.name == "n0"));
        assert!(ts_parsed.symbols.len() >= 10 && ts_parsed.symbols.len() <= MAX_AST_RECURSION_DEPTH);

        // Deeply nested Go pointer receiver type.
        let go_ptrs = format!("package p\nfunc (s {}Srv) Run() {{}}\n", "*".repeat(400));
        let go_parsed = ParsedFile::parse(Language::Go, &go_ptrs);
        assert!(go_parsed
            .symbols
            .iter()
            .any(|s| s.qualified_name == "Srv.Run" && s.kind == SymbolKind::Method));

        // Deeply nested C++ namespaces + deeply nested pointer declarator.
        let mut cpp_ns = String::new();
        for i in 0..400 {
            cpp_ns.push_str(&format!("namespace ns{i} {{ "));
        }
        cpp_ns.push_str("void leaf() {}");
        for _ in 0..400 {
            cpp_ns.push_str(" }");
        }
        let cpp_parsed = ParsedFile::parse(Language::Cpp, &cpp_ns);
        assert!(cpp_parsed.symbols.iter().any(|s| s.name == "ns0"));
        assert!(cpp_parsed.symbols.len() <= MAX_AST_RECURSION_DEPTH);

        let c_ptrs = format!("int {}deep_fn(void) {{ return 0; }}\n", "*".repeat(400));
        let c_parsed = ParsedFile::parse(Language::C, &c_ptrs);
        assert!(c_parsed
            .symbols
            .iter()
            .any(|s| s.name == "deep_fn" && s.kind == SymbolKind::Function));
    }

    #[test]
    fn typescript_export_declare_ambient_symbols() {
        let src = r#"
export declare function greet(name: string): void;
export declare class Service {
    start(): void;
}
export declare const VERSION: string;
export declare interface Options {
    debug: boolean;
}
export declare namespace Helpers {
    function format(v: number): string;
}
export declare type ID = string;
export declare enum Mode {
    Fast,
    Slow,
}
"#;
        let parsed = ParsedFile::parse(Language::TypeScript, src);
        let items: Vec<(&str, SymbolKind)> = parsed
            .symbols
            .iter()
            .map(|s| (s.qualified_name.as_str(), s.kind))
            .collect();
        assert_eq!(
            items,
            vec![
                ("greet", SymbolKind::Function),
                ("Service", SymbolKind::Class),
                ("Service.start", SymbolKind::Method),
                ("VERSION", SymbolKind::Variable),
                ("Options", SymbolKind::Interface),
                ("Helpers", SymbolKind::Namespace),
                ("Helpers.format", SymbolKind::Function),
                ("ID", SymbolKind::Type),
                ("Mode", SymbolKind::Enum),
            ]
        );
        assert_eq!(
            parsed.symbols[0].signature,
            "export declare function greet(name: string): void"
        );
        assert_eq!(parsed.symbols[1].signature, "export declare class Service");
        assert_eq!(
            parsed.symbols[3].signature,
            "export declare const VERSION: string"
        );
        assert_eq!(
            parsed.symbols[5].signature,
            "export declare namespace Helpers"
        );
    }

    #[test]
    fn c_cpp_typedef_struct_enum_union_signatures_tags_and_methods() {
        let c_src = r#"
typedef struct Point {
    int x;
    int y;
} Point;

typedef struct NodeTag {
    int value;
} Node;

typedef enum ColorTag {
    RED,
    BLUE,
} Color;

typedef union {
    int i;
    float f;
} Value;
"#;
        let c_parsed = ParsedFile::parse(Language::C, c_src);
        let c_summary: Vec<(&str, SymbolKind, &str)> = c_parsed
            .symbols
            .iter()
            .map(|s| (s.qualified_name.as_str(), s.kind, s.signature.as_str()))
            .collect();
        assert_eq!(
            c_summary,
            vec![
                ("Point", SymbolKind::Type, "typedef struct Point Point"),
                ("Node", SymbolKind::Type, "typedef struct NodeTag Node"),
                ("NodeTag", SymbolKind::Struct, "struct NodeTag"),
                ("Color", SymbolKind::Type, "typedef enum ColorTag Color"),
                ("ColorTag", SymbolKind::Enum, "enum ColorTag"),
                ("Value", SymbolKind::Type, "typedef union Value"),
            ]
        );

        let cpp_src = r#"
typedef struct {
    void method() {}
} Alias;

typedef struct ImplTag {
    void run() {}
} Handle;
"#;
        let cpp_parsed = ParsedFile::parse(Language::Cpp, cpp_src);
        let cpp_summary: Vec<(&str, SymbolKind, usize, &str)> = cpp_parsed
            .symbols
            .iter()
            .map(|s| (s.qualified_name.as_str(), s.kind, s.depth, s.signature.as_str()))
            .collect();
        assert_eq!(
            cpp_summary,
            vec![
                ("Alias", SymbolKind::Type, 0, "typedef struct Alias"),
                ("Alias::method", SymbolKind::Method, 1, "void method()"),
                ("Handle", SymbolKind::Type, 0, "typedef struct ImplTag Handle"),
                ("ImplTag", SymbolKind::Struct, 0, "struct ImplTag"),
                ("ImplTag::run", SymbolKind::Method, 1, "void run()"),
            ]
        );
    }
}
