//! Progressive-disclosure instruction-only `SKILL.md` catalog and loader tool.

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use log::warn;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::security::is_secret_path;
use crate::tools::Tool;

/// Maximum number of skills indexed in the catalog.
pub const MAX_SKILLS: usize = 30;

/// Maximum number of characters returned in a loaded skill body.
pub const MAX_SKILL_BODY_CHARS: usize = 8_000;

/// Maximum length of a fallback description derived from the skill body.
const MAX_DESCRIPTION_CHARS: usize = 160;

/// Hard upper bound on bytes read from a single `SKILL.md` file.
const MAX_SKILL_FILE_BYTES: u64 = 1024 * 1024;

/// Shared, dynamically refreshable skill catalog held by `Agent` and `LoadSkillTool`.
pub type SharedSkills = Arc<RwLock<SkillCatalog>>;

#[derive(Debug, Clone)]
struct SkillEntry {
    name: String,
    description: String,
    skills_dir: PathBuf,
    dir: PathBuf,
    path: PathBuf,
}

/// Catalog of discovered instruction-only `SKILL.md` files.
#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    entries: BTreeMap<String, SkillEntry>,
}

impl SkillCatalog {
    /// Discover skills from:
    /// 1. `<cricket_home>/skills/<dir>/SKILL.md` (user-global),
    /// 2. `<codebase_root>/.cricket/skills/<dir>/SKILL.md` (project-local; overrides global on duplicate `name`).
    ///
    /// Symlinks and secret paths are skipped. Never executes any files or scripts.
    pub fn discover(cricket_home: &Path, codebase_root: &Path) -> Self {
        let mut entries = BTreeMap::new();

        let global_skills = cricket_home.join("skills");
        scan_skills_root(&global_skills, &mut entries);

        let project_dot = codebase_root.join(".cricket");
        if is_real_dir(&project_dot) {
            let project_skills = project_dot.join("skills");
            scan_skills_root(&project_skills, &mut entries);
        } else if is_symlink(&project_dot) {
            warn!(
                "Skipping symlinked project .cricket directory for skills: {}",
                project_dot.display()
            );
        }

        if entries.len() > MAX_SKILLS {
            let dropped = entries.len() - MAX_SKILLS;
            warn!(
                "Skill catalog exceeded MAX_SKILLS ({}); dropping {} skill(s)",
                MAX_SKILLS, dropped
            );
            let keep: BTreeMap<String, SkillEntry> =
                entries.into_iter().take(MAX_SKILLS).collect();
            entries = keep;
        }

        Self { entries }
    }

    /// Returns `true` when no skills are indexed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Compact system-prompt index listing `name: description` lines, or `None` when empty.
    pub fn prompt_index(&self) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }

        let mut out = String::from(
            "\n\nAvailable skills (call `load_skill(name=\"...\")` when relevant):\n",
        );
        for entry in self.entries.values() {
            out.push_str(&format!("- {}: {}\n", entry.name, entry.description));
        }
        out.pop();
        Some(out)
    }

    /// Load and return the markdown body of the named skill.
    ///
    /// Re-validates symlink and secret-path guards before reading from disk.
    pub fn load(&self, name: &str) -> Result<String> {
        let trimmed = name.trim();
        let Some(entry) = self.entries.get(trimmed) else {
            if self.entries.is_empty() {
                bail!("Unknown skill '{}'. No skills are available.", trimmed);
            }
            let available: Vec<&str> = self.entries.keys().map(String::as_str).collect();
            bail!(
                "Unknown skill '{}'. Available skills: {}",
                trimmed,
                available.join(", ")
            );
        };

        validate_skill_paths(&entry.skills_dir, &entry.dir, &entry.path)?;

        let raw = read_skill_file(&entry.path)
            .with_context(|| format!("Failed to read skill '{}' from {}", entry.name, entry.path.display()))?;
        let (_meta, body) = parse_frontmatter(&raw);
        let body = body.trim();
        Ok(truncate_body(body, MAX_SKILL_BODY_CHARS))
    }
}

/// Read-only tool that loads the full markdown instructions for a named skill.
#[derive(Debug, Clone)]
pub struct LoadSkillTool {
    skills: SharedSkills,
}

impl LoadSkillTool {
    pub fn new(skills: SharedSkills) -> Self {
        Self { skills }
    }
}

#[async_trait]
impl Tool for LoadSkillTool {
    fn name(&self) -> &str {
        "load_skill"
    }

    fn description(&self) -> &str {
        "Load the full instructions for a named skill listed in the system prompt."
    }

    fn parameters(&self) -> &str {
        r#"{"name": "string (required) - Name of the skill to load"}"#
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name of the skill to load"
                }
            },
            "required": ["name"]
        })
    }

    fn is_destructive(&self) -> bool {
        false
    }

    async fn execute(&self, args: HashMap<String, Value>) -> Result<String> {
        let name = args
            .get("name")
            .ok_or_else(|| anyhow::anyhow!("Missing required parameter: name"))?
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("Parameter 'name' must be a string"))?;

        let catalog = self
            .skills
            .read()
            .map_err(|_| anyhow::anyhow!("Skill catalog lock poisoned"))?;
        catalog.load(name)
    }
}

#[derive(Debug, Default)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
}

fn scan_skills_root(skills_dir: &Path, entries: &mut BTreeMap<String, SkillEntry>) {
    let meta = match std::fs::symlink_metadata(skills_dir) {
        Ok(meta) => meta,
        Err(_) => return,
    };
    if meta.file_type().is_symlink() {
        warn!("Skipping symlinked skills directory: {}", skills_dir.display());
        return;
    }
    if !meta.is_dir() {
        return;
    }

    let rd = match std::fs::read_dir(skills_dir) {
        Ok(rd) => rd,
        Err(err) => {
            warn!("Could not read skills directory {}: {}", skills_dir.display(), err);
            return;
        }
    };

    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    dirs.sort();

    for dir_path in dirs {
        let dir_meta = match std::fs::symlink_metadata(&dir_path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
            continue;
        }
        if is_secret_path(&dir_path) {
            continue;
        }

        let skill_md = dir_path.join("SKILL.md");
        let file_meta = match std::fs::symlink_metadata(&skill_md) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if file_meta.file_type().is_symlink() || !file_meta.is_file() {
            continue;
        }
        if is_secret_path(&skill_md) {
            continue;
        }

        let raw = match read_skill_file(&skill_md) {
            Ok(text) => text,
            Err(err) => {
                warn!("Skipping unreadable skill file {}: {}", skill_md.display(), err);
                continue;
            }
        };

        let (fm, body) = parse_frontmatter(&raw);
        let fallback_name = match dir_path.file_name().and_then(|n| n.to_str()) {
            Some(n) => n,
            None => continue,
        };
        let name = fm
            .name
            .as_deref()
            .map(normalize_single_line)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| normalize_single_line(fallback_name));
        if name.is_empty() {
            continue;
        }

        let description = fm
            .description
            .as_deref()
            .map(normalize_single_line)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| fallback_description(body));

        entries.insert(
            name.clone(),
            SkillEntry {
                name,
                description,
                skills_dir: skills_dir.to_path_buf(),
                dir: dir_path,
                path: skill_md,
            },
        );
    }
}

fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn is_real_dir(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| !m.file_type().is_symlink() && m.is_dir())
        .unwrap_or(false)
}

fn validate_skill_paths(skills_dir: &Path, dir: &Path, path: &Path) -> Result<()> {
    let skills_meta = std::fs::symlink_metadata(skills_dir)
        .with_context(|| format!("Skills directory no longer accessible: {}", skills_dir.display()))?;
    if skills_meta.file_type().is_symlink() || !skills_meta.is_dir() {
        bail!("Skills directory is a symlink or not a directory: {}", skills_dir.display());
    }

    let dir_meta = std::fs::symlink_metadata(dir)
        .with_context(|| format!("Skill directory no longer accessible: {}", dir.display()))?;
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        bail!("Skill directory is a symlink or not a directory: {}", dir.display());
    }
    if is_secret_path(dir) {
        bail!("Refusing to load skill from secret path: {}", dir.display());
    }

    let file_meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("Skill file no longer accessible: {}", path.display()))?;
    if file_meta.file_type().is_symlink() || !file_meta.is_file() {
        bail!("Skill file is a symlink or not a regular file: {}", path.display());
    }
    if is_secret_path(path) {
        bail!("Refusing to load secret skill path: {}", path.display());
    }
    Ok(())
}

#[cfg(unix)]
const O_NOFOLLOW_FLAG: Option<i32> = {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        )
    ))]
    {
        Some(0o100_000)
    }
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ))
    ))]
    {
        Some(0o400_000)
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        Some(0x0100)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )))]
    {
        None
    }
};

fn read_skill_file(path: &Path) -> Result<String> {
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Some(flag) = O_NOFOLLOW_FLAG {
            opts.custom_flags(flag);
        }
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        bail!("Skill file is not a regular file: {}", path.display());
    }
    let mut buf = Vec::new();
    file.take(MAX_SKILL_FILE_BYTES).read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn parse_frontmatter(raw: &str) -> (Frontmatter, &str) {
    let after_open = if let Some(rest) = raw.strip_prefix("---\n") {
        rest
    } else if let Some(rest) = raw.strip_prefix("---\r\n") {
        rest
    } else {
        return (Frontmatter::default(), raw);
    };

    let mut offset = 0;
    let mut closing = None;
    for chunk in after_open.split_inclusive('\n') {
        let line = chunk.strip_suffix('\n').unwrap_or(chunk);
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line == "---" {
            closing = Some((offset, offset + chunk.len()));
            break;
        }
        offset += chunk.len();
    }

    let Some((fm_end, body_start)) = closing else {
        return (Frontmatter::default(), raw);
    };

    let fm_text = &after_open[..fm_end];
    let body = &after_open[body_start..];
    let mut fm = Frontmatter::default();

    for line in fm_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = strip_matching_quotes(value.trim());
        match key {
            "name" if !value.is_empty() => fm.name = Some(value.to_string()),
            "description" if !value.is_empty() => fm.description = Some(value.to_string()),
            _ => {}
        }
    }

    (fm, body)
}

fn strip_matching_quotes(s: &str) -> &str {
    if s.len() >= 2 {
        if let Some(inner) = s.strip_prefix('"').and_then(|r| r.strip_suffix('"')) {
            return inner.trim();
        }
        if let Some(inner) = s.strip_prefix('\'').and_then(|r| r.strip_suffix('\'')) {
            return inner.trim();
        }
    }
    s
}

fn normalize_single_line(s: &str) -> String {
    s.replace(['\r', '\n'], " ").trim().to_string()
}

fn fallback_description(body: &str) -> String {
    let line = body
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .unwrap_or("Skill instructions");
    truncate_with_ellipsis(line, MAX_DESCRIPTION_CHARS)
}

fn truncate_with_ellipsis(text: &str, max_chars: usize) -> String {
    let Some((idx, _)) = text.char_indices().nth(max_chars) else {
        return text.to_string();
    };
    let head_len = max_chars.saturating_sub(3);
    let head_end = text
        .char_indices()
        .nth(head_len)
        .map(|(i, _)| i)
        .unwrap_or(idx);
    format!("{}...", &text[..head_end])
}

fn truncate_body(body: &str, max_chars: usize) -> String {
    let Some((cut_byte, _)) = body.char_indices().nth(max_chars) else {
        return body.to_string();
    };
    format!(
        "{}\n\n... [skill body truncated to {} characters]",
        &body[..cut_byte],
        max_chars
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    fn write_skill(base: &Path, dir_name: &str, content: &str) -> PathBuf {
        let dir = base.join(dir_name);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("SKILL.md");
        std::fs::write(&path, content).unwrap();
        path
    }

    #[test]
    fn empty_catalog_has_no_prompt_index_and_errors_on_load() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        assert!(catalog.is_empty());
        assert_eq!(catalog.prompt_index(), None);

        let err = catalog.load("missing").unwrap_err().to_string();
        assert!(err.contains("Unknown skill 'missing'"), "got: {err}");
        assert!(err.contains("No skills are available"), "got: {err}");
    }

    #[test]
    fn discovers_global_and_project_override_with_frontmatter_parsing() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();

        write_skill(
            &home.path().join("skills"),
            "alpha",
            "---\nname: \"alpha\"\ndescription: \"Global alpha\"\n---\n# Alpha\nGlobal body.\n",
        );
        write_skill(
            &home.path().join("skills"),
            "beta",
            "---\nname: 'beta'\ndescription: 'Single quoted'\n---\nBeta body.\n",
        );
        write_skill(
            &home.path().join("skills"),
            "gamma",
            "---\nname: gamma\ndescription: Unquoted desc\n---\nGamma body.\n",
        );
        write_skill(
            &repo.path().join(".cricket/skills"),
            "alpha-local",
            "---\nname: alpha\ndescription: Project override alpha\n---\nProject body.\n",
        );

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        assert!(!catalog.is_empty());

        let index = catalog.prompt_index().unwrap();
        assert!(index.contains("load_skill(name="), "got: {index}");
        let lines: Vec<&str> = index.lines().filter(|l| l.starts_with("- ")).collect();
        assert_eq!(
            lines,
            vec![
                "- alpha: Project override alpha",
                "- beta: Single quoted",
                "- gamma: Unquoted desc",
            ]
        );

        assert_eq!(catalog.load("alpha").unwrap(), "Project body.");
        assert_eq!(catalog.load("beta").unwrap(), "Beta body.");
        assert_eq!(catalog.load("gamma").unwrap(), "Gamma body.");

        let err = catalog.load("nope").unwrap_err().to_string();
        assert!(err.contains("Unknown skill 'nope'"), "got: {err}");
        assert!(err.contains("alpha, beta, gamma"), "got: {err}");
    }

    #[test]
    fn fallback_name_and_description_without_frontmatter() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();

        let long_line = "x".repeat(MAX_DESCRIPTION_CHARS + 50);
        write_skill(
            &repo.path().join(".cricket/skills"),
            "fallback-skill",
            &format!("# Heading Ignored\n\n{}\nSecond line.\n", long_line),
        );

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        let index = catalog.prompt_index().unwrap();
        let line = index.lines().find(|l| l.starts_with("- ")).unwrap();
        assert!(line.starts_with("- fallback-skill: "));
        let desc = line.strip_prefix("- fallback-skill: ").unwrap();
        assert!(desc.ends_with("..."), "got: {desc}");
        assert_eq!(desc.chars().count(), MAX_DESCRIPTION_CHARS);

        let body = catalog.load("fallback-skill").unwrap();
        assert!(body.starts_with("# Heading Ignored"));
    }

    #[test]
    fn handles_crlf_and_unclosed_frontmatter() {
        let (fm, body) = parse_frontmatter("---\r\nname: win\r\ndescription: \"CRLF desc\"\r\n---\r\nBody line\r\n");
        assert_eq!(fm.name.as_deref(), Some("win"));
        assert_eq!(fm.description.as_deref(), Some("CRLF desc"));
        assert_eq!(body, "Body line\r\n");

        let raw = "---\nname: unclosed\nNo closing fence\n";
        let (fm, body) = parse_frontmatter(raw);
        assert!(fm.name.is_none());
        assert_eq!(body, raw);
    }

    #[cfg(unix)]
    #[test]
    fn skips_symlink_dir_and_symlink_file_and_blocks_post_discovery_swap() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();

        let real_skill_dir = outside.path().join("outside-skill");
        std::fs::create_dir_all(&real_skill_dir).unwrap();
        let outside_md = real_skill_dir.join("SKILL.md");
        std::fs::write(&outside_md, "---\nname: outside\ndescription: nope\n---\nsecret\n").unwrap();

        let skills_root = repo.path().join(".cricket/skills");
        std::fs::create_dir_all(&skills_root).unwrap();

        // Symlinked directory
        symlink(&real_skill_dir, skills_root.join("linked-dir")).unwrap();

        // Real directory with symlinked SKILL.md
        let linked_file_dir = skills_root.join("linked-file");
        std::fs::create_dir_all(&linked_file_dir).unwrap();
        symlink(&outside_md, linked_file_dir.join("SKILL.md")).unwrap();

        // Valid skill later swapped to a symlink
        let good_md = write_skill(
            &skills_root,
            "swapped",
            "---\nname: swapped\ndescription: initially ok\n---\nOriginal body.\n",
        );

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        assert!(catalog.load("outside").is_err());
        assert!(catalog.load("linked-dir").is_err());
        assert!(catalog.load("linked-file").is_err());
        assert_eq!(catalog.load("swapped").unwrap(), "Original body.");

        std::fs::remove_file(&good_md).unwrap();
        symlink(&outside_md, &good_md).unwrap();
        let err = catalog.load("swapped").unwrap_err().to_string();
        assert!(err.contains("symlink"), "got: {err}");
    }

    #[test]
    fn skips_secret_directory_names() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        let skills_root = repo.path().join(".cricket/skills");

        write_skill(
            &skills_root,
            ".env",
            "---\nname: env-skill\ndescription: must skip\n---\nno\n",
        );
        write_skill(
            &skills_root,
            "key.openai",
            "---\nname: key-skill\ndescription: must skip\n---\nno\n",
        );
        write_skill(
            &skills_root,
            "safe",
            "---\nname: safe\ndescription: ok\n---\nSafe body.\n",
        );

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        assert!(catalog.load("env-skill").is_err());
        assert!(catalog.load("key-skill").is_err());
        assert_eq!(catalog.load("safe").unwrap(), "Safe body.");
    }

    #[test]
    fn caps_max_skills_and_body_chars() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        let skills_root = home.path().join("skills");

        for i in 0..(MAX_SKILLS + 5) {
            write_skill(
                &skills_root,
                &format!("skill-{i:02}"),
                &format!("---\nname: skill-{i:02}\ndescription: desc {i}\n---\nbody {i}\n"),
            );
        }
        let long_body = "é".repeat(MAX_SKILL_BODY_CHARS + 500);
        write_skill(
            &skills_root,
            "skill-00",
            &format!("---\nname: skill-00\ndescription: long\n---\n{}\n", long_body),
        );

        let catalog = SkillCatalog::discover(home.path(), repo.path());
        let index = catalog.prompt_index().unwrap();
        let count = index.lines().filter(|l| l.starts_with("- ")).count();
        assert_eq!(count, MAX_SKILLS);
        assert!(catalog.load("skill-34").is_err());

        let loaded = catalog.load("skill-00").unwrap();
        assert!(loaded.contains("truncated to 8000 characters"), "got len {}", loaded.chars().count());
        assert!(loaded.starts_with(&"é".repeat(MAX_SKILL_BODY_CHARS)));
    }

    #[tokio::test]
    async fn load_skill_tool_returns_body_and_errors_for_unknown() {
        let home = tempfile::tempdir().unwrap();
        let repo = tempfile::tempdir().unwrap();
        write_skill(
            &repo.path().join(".cricket/skills"),
            "rust",
            "---\nname: rust\ndescription: Rust tips\n---\nUse cargo test.\n",
        );

        let shared: SharedSkills = Arc::new(RwLock::new(SkillCatalog::discover(
            home.path(),
            repo.path(),
        )));
        let tool = LoadSkillTool::new(shared);
        assert_eq!(tool.name(), "load_skill");
        assert!(!tool.is_destructive());

        let mut args = HashMap::new();
        args.insert("name".to_string(), Value::String("rust".to_string()));
        assert_eq!(tool.execute(args).await.unwrap(), "Use cargo test.");

        let mut bad = HashMap::new();
        bad.insert("name".to_string(), Value::String("unknown".to_string()));
        let err = tool.execute(bad).await.unwrap_err().to_string();
        assert!(err.contains("Unknown skill 'unknown'"), "got: {err}");
        assert!(err.contains("rust"), "got: {err}");
    }

    #[test]
    fn read_skill_file_rejects_symlinks_non_regular_files_and_bounds_size() {
        let dir = tempfile::tempdir().unwrap();

        let regular = dir.path().join("SKILL.md");
        std::fs::write(&regular, "hello skill").unwrap();
        assert_eq!(read_skill_file(&regular).unwrap(), "hello skill");

        // Directory is rejected via opened descriptor metadata check.
        let subdir = dir.path().join("subdir");
        std::fs::create_dir_all(&subdir).unwrap();
        assert!(read_skill_file(&subdir).is_err());

        // Oversized file is bounded to MAX_SKILL_FILE_BYTES.
        let big = dir.path().join("BIG.md");
        let oversized = vec![b'a'; (MAX_SKILL_FILE_BYTES as usize) + 128];
        std::fs::write(&big, &oversized).unwrap();
        let read_back = read_skill_file(&big).unwrap();
        assert_eq!(read_back.len(), MAX_SKILL_FILE_BYTES as usize);

        // Calling read_skill_file directly on a symlink fails atomically via O_NOFOLLOW.
        #[cfg(unix)]
        {
            let link = dir.path().join("LINK.md");
            symlink(&regular, &link).unwrap();
            assert!(
                read_skill_file(&link).is_err(),
                "read_skill_file must refuse to open symlinks via O_NOFOLLOW"
            );
        }
    }
}
