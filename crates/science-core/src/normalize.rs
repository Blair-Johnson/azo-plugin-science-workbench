use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::model::{ScienceConfig, SourceRecord};

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn count_lines(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    let nl = text.bytes().filter(|&b| b == b'\n').count() as i64;
    if text.ends_with('\n') { nl } else { nl + 1 }
}

/// Validates a path-safe segment (`corpus_key`, `project_name`, `session_id`):
/// 1..=128 ASCII chars starting with `[A-Za-z0-9]`, containing only `[A-Za-z0-9._-]`,
/// and never `.` or `..` or containing `..` traversal.
pub fn validate_corpus_segment(raw: &str, field_name: &str) -> Result<String, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(format!("{field_name} must not be empty"));
    }
    if s.len() > 128 {
        return Err(format!("{field_name} must be at most 128 characters"));
    }
    if s == "." || s == ".." || s.contains("..") || s.contains('/') || s.contains('\\') {
        return Err(format!(
            "invalid {field_name} '{s}': must not contain path separators or '..'"
        ));
    }
    let bytes = s.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(format!(
            "invalid {field_name} '{s}': must start with an ASCII letter or digit"
        ));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(format!(
            "invalid {field_name} '{s}': only ASCII letters, digits, '.', '_', '-' are allowed"
        ));
    }
    Ok(s.to_string())
}

/// Numeric suffix sort key for `src_NN` / `span_NN` / `note_NN` IDs.
pub fn id_numeric_suffix(id: &str) -> Option<i64> {
    let suffix = id.rsplit('_').next()?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    suffix.parse::<i64>().ok()
}

pub fn source_id_sort_key(id: &str) -> (i64, String) {
    (
        id_numeric_suffix(id).unwrap_or(1_000_000_000),
        id.to_string(),
    )
}

pub fn format_source_id(n: i64) -> String {
    format!("src_{n:02}")
}

pub fn format_span_id(n: i64) -> String {
    format!("span_{n:02}")
}

pub fn format_note_id(n: i64) -> String {
    format!("note_{n:02}")
}

pub fn format_artifact_id(n: i64) -> String {
    format!("art_{n:02}")
}

pub fn ref_fulltext_buffer_id(source_id: &str) -> String {
    format!("ref_{source_id}_fulltext")
}

pub fn ref_abstract_buffer_id(source_id: &str) -> String {
    format!("ref_{source_id}_abstract")
}

pub fn span_buffer_id(span_id: &str) -> String {
    format!("scispan_{span_id}")
}

pub fn note_buffer_id(note_id: &str) -> String {
    format!("scinote_{note_id}")
}

/// Canonicalizes a DOI string: strips URL/prefix wrappers repeatedly and lowercases.
pub fn normalize_doi(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    loop {
        let lower = s.to_ascii_lowercase();
        let next = if lower.starts_with("https://doi.org/") {
            s[16..].trim().to_string()
        } else if lower.starts_with("http://doi.org/") {
            s[15..].trim().to_string()
        } else if lower.starts_with("https://dx.doi.org/") {
            s[19..].trim().to_string()
        } else if lower.starts_with("http://dx.doi.org/") {
            s[18..].trim().to_string()
        } else if lower.starts_with("doi:") {
            s[4..].trim().to_string()
        } else {
            break;
        };
        if next == s {
            break;
        }
        s = next;
    }
    s.trim().to_ascii_lowercase()
}

fn strip_arxiv_version(s: &str) -> &str {
    if let Some(pos) = s.rfind('v') {
        let tail = &s[pos + 1..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            return &s[..pos];
        }
    }
    s
}

fn is_valid_new_arxiv_id(s: &str) -> bool {
    let Some((left, right)) = s.split_once('.') else {
        return false;
    };
    left.len() == 4
        && left.bytes().all(|b| b.is_ascii_digit())
        && (4..=5).contains(&right.len())
        && right.bytes().all(|b| b.is_ascii_digit())
}

fn is_valid_old_arxiv_id(s: &str) -> bool {
    let Some((cat, num)) = s.split_once('/') else {
        return false;
    };
    !cat.is_empty()
        && cat
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'-' || b == b'.')
        && num.len() == 7
        && num.bytes().all(|b| b.is_ascii_digit())
}

fn clean_arxiv_candidate(cand: &str) -> Option<String> {
    let trimmed = cand
        .trim()
        .trim_end_matches(".pdf")
        .trim_matches(|c: char| matches!(c, ')' | ']' | ',' | ';' | '.' | '"' | '\'' | '>'));
    let lower = trimmed.to_ascii_lowercase();
    let base = strip_arxiv_version(&lower);
    if is_valid_new_arxiv_id(base) || is_valid_old_arxiv_id(base) {
        Some(base.to_string())
    } else {
        None
    }
}

/// Extracts base version-stripped arXiv ID from URLs, arXiv DOIs (`10.48550/arxiv.*`),
/// `arXiv:` prefixes, or bare IDs.
pub fn extract_arxiv_id(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(id) = clean_arxiv_candidate(s) {
        return Some(id);
    }
    let lower = s.to_ascii_lowercase();
    for marker in [
        "arxiv.org/abs/",
        "arxiv.org/pdf/",
        "arxiv.org/html/",
        "10.48550/arxiv.",
        "arxiv:",
    ] {
        if let Some(pos) = lower.find(marker) {
            let rest = &s[pos + marker.len()..];
            let token = rest
                .split(|c: char| c.is_whitespace() || matches!(c, '?' | '#' | '|' | ')' | ']'))
                .next()
                .unwrap_or("");
            if let Some(id) = clean_arxiv_candidate(token) {
                return Some(id);
            }
        }
    }
    None
}

pub fn extract_source_arxiv_id(src: &SourceRecord) -> Option<String> {
    extract_arxiv_id(&src.doi)
        .or_else(|| extract_arxiv_id(&src.url))
        .or_else(|| extract_arxiv_id(&src.venue))
        .or_else(|| {
            // Look specifically for structured `arXiv:` in notes
            let lower = src.notes.to_ascii_lowercase();
            let pos = lower.find("arxiv:")?;
            extract_arxiv_id(&src.notes[pos..])
        })
}

pub fn extract_openalex_id(notes: &str) -> Option<String> {
    for part in notes.split('|') {
        let trimmed = part.trim();
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("openalex:") {
            let token = rest.trim().split_whitespace().next().unwrap_or("");
            let up = token.to_ascii_uppercase();
            if up.starts_with('W')
                && up.len() > 1
                && up[1..].bytes().all(|b| b.is_ascii_digit())
            {
                return Some(up);
            }
        }
    }
    None
}

/// NFKD diacritic strip, dashes -> space, punctuation stripped (preserving Unicode letters/digits),
/// lowercase, collapsed whitespace.
pub fn normalize_title_key(title: &str) -> String {
    let mut buf = String::with_capacity(title.len());
    for ch in title.nfkd() {
        // Skip combining marks (Mn / Mc / Me rough filter: unicode_normalization handles combining marks via char::is_alphanumeric)
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                buf.push(lc);
            }
        } else if ch.is_whitespace()
            || matches!(
                ch,
                '-' | '\u{2010}'
                    | '\u{2011}'
                    | '\u{2012}'
                    | '\u{2013}'
                    | '\u{2014}'
                    | '\u{2015}'
                    | '\u{2212}'
                    | '_'
                    | '/'
            )
        {
            buf.push(' ');
        }
    }
    buf.split_whitespace().collect::<Vec<_>>().join(" ")
}

const ROMAN_NUMERALS: &[&str] = &[
    "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv",
];

pub fn extract_numeral_signature(title: &str) -> Vec<String> {
    let norm = normalize_title_key(title);
    let mut sig = Vec::new();
    for tok in norm.split_whitespace() {
        if tok.bytes().all(|b| b.is_ascii_digit()) || ROMAN_NUMERALS.contains(&tok) {
            sig.push(tok.to_string());
        } else {
            // Also extract embedded Arabic digit runs (e.g., "gpt4" -> "4")
            let mut cur = String::new();
            for ch in tok.chars() {
                if ch.is_ascii_digit() {
                    cur.push(ch);
                } else if !cur.is_empty() {
                    sig.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                sig.push(cur);
            }
        }
    }
    sig.sort();
    sig
}

pub fn titles_match_conservatively(a: &str, b: &str) -> bool {
    let ka = normalize_title_key(a);
    let kb = normalize_title_key(b);
    if ka.is_empty() || ka != kb {
        return false;
    }
    extract_numeral_signature(a) == extract_numeral_signature(b)
}

pub fn is_ephemeral_temp_path(path: &str) -> bool {
    let lower = path.trim().replace('\\', "/").to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower.starts_with("/tmp/")
        || lower == "/tmp"
        || lower.starts_with("/private/tmp/")
        || lower.starts_with("/var/tmp/")
        || lower.starts_with("/private/var/tmp/")
        || lower.starts_with("/var/folders/")
        || lower.starts_with("/private/var/folders/")
        || lower.starts_with("/dev/shm/")
        || lower.contains("/appdata/local/temp")
}

pub fn clean_local_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || is_ephemeral_temp_path(trimmed) {
        String::new()
    } else {
        trimmed.to_string()
    }
}

pub fn normalize_tags(raw: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for item in raw {
        for part in item.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = trimmed.to_ascii_lowercase();
            if seen.insert(key) {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

pub fn merge_tags(existing: &[String], add: &[String], remove: &[String]) -> Vec<String> {
    let remove_lower: BTreeSet<String> = remove
        .iter()
        .flat_map(|s| s.split(','))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut combined = Vec::new();
    for t in existing {
        if !remove_lower.contains(&t.trim().to_ascii_lowercase()) {
            combined.push(t.clone());
        }
    }
    for t in add {
        if !remove_lower.contains(&t.trim().to_ascii_lowercase()) {
            combined.push(t.clone());
        }
    }
    normalize_tags(&combined)
}

pub fn sanitize_field_value(v: &Value, depth: usize) -> Value {
    if depth > 8 {
        return Value::Null;
    }
    match v {
        Value::Null | Value::Bool(_) | Value::String(_) => v.clone(),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f.is_finite() {
                    v.clone()
                } else {
                    Value::Null
                }
            } else {
                v.clone()
            }
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|x| sanitize_field_value(x, depth + 1))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                let kt = k.trim();
                if kt.is_empty() || kt.starts_with('_') {
                    continue;
                }
                out.insert(kt.to_string(), sanitize_field_value(val, depth + 1));
            }
            Value::Object(out)
        }
    }
}

pub fn merge_source_fields(
    existing: &mut BTreeMap<String, Value>,
    updates: &BTreeMap<String, Value>,
    clear_keys: &[String],
) -> Result<Vec<String>, String> {
    let mut changed = Vec::new();
    for ck in clear_keys {
        let kt = ck.trim();
        if existing.remove(kt).is_some() {
            changed.push(format!("fields.{kt}"));
        }
    }
    for (k, v) in updates {
        let kt = k.trim();
        if kt.is_empty() || kt.starts_with('_') {
            return Err(format!(
                "invalid custom field key '{k}': must be non-empty and must not start with '_'"
            ));
        }
        if v.is_null() {
            if existing.remove(kt).is_some() {
                changed.push(format!("fields.{kt}"));
            }
        } else {
            let clean = sanitize_field_value(v, 0);
            if existing.get(kt) != Some(&clean) {
                existing.insert(kt.to_string(), clean);
                changed.push(format!("fields.{kt}"));
            }
        }
    }
    Ok(changed)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CorpusPolarity {
    Positive,
    Negative,
    Neutral,
}

const NEGATIVE_TAGS: &[&str] = &["excluded", "screened_out", "irrelevant", "rejected"];
const NEGATIVE_FIELD_KEYS: &[&str] = &["focus_area", "priority_tier", "idea_category", "category"];
const NEGATIVE_FIELD_VALUES: &[&str] = &["exclude", "drop"];

pub fn classify_corpus_polarity(src: &SourceRecord) -> CorpusPolarity {
    if src
        .tags
        .iter()
        .any(|t| NEGATIVE_TAGS.contains(&t.trim().to_ascii_lowercase().as_str()))
    {
        return CorpusPolarity::Negative;
    }
    for k in NEGATIVE_FIELD_KEYS {
        if let Some(Value::String(s)) = src.fields.get(*k)
            && NEGATIVE_FIELD_VALUES.contains(&s.trim().to_ascii_lowercase().as_str())
        {
            return CorpusPolarity::Negative;
        }
    }
    if src.pinned || src.verification_status == "verified" {
        return CorpusPolarity::Positive;
    }
    CorpusPolarity::Neutral
}

pub fn sanitize_md_inline(raw: &str, max_len: usize) -> String {
    let collapsed = raw
        .replace('`', "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let trimmed = collapsed.trim_start_matches('#').trim();
    if max_len == 0 || trimmed.chars().count() <= max_len {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_len.saturating_sub(1)).collect();
    out.push('…');
    out
}

pub fn format_local_tools_guidance(cfg: &ScienceConfig) -> String {
    let pdf = if cfg.pdf_text_command.trim().is_empty() {
        "pdftotext -layout"
    } else {
        cfg.pdf_text_command.trim()
    };
    let ocr = if cfg.ocr_command.trim().is_empty() {
        "marker_single"
    } else {
        cfg.ocr_command.trim()
    };
    let mut out = format!(
        "Configured local document-extraction commands:\n- PDF text extraction: `{pdf}`\n- OCR / rich PDF-to-Markdown: `{ocr}`"
    );
    if !cfg.local_tools_guidance.trim().is_empty() {
        out.push('\n');
        out.push_str(cfg.local_tools_guidance.trim());
    }
    if cfg.blobs.track_binary_artifacts {
        out.push_str("\n- Binary artifact tracking is ENABLED (`blobs.track_binary_artifacts = true`): attach original PDFs/figures via `attach_artifact` or pass `source_artifact_path` to `set_source_text`.");
    }
    out
}

fn bibtex_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('{', "\\{")
        .replace('}', "\\}")
        .replace('\n', " ")
}

fn bibtex_cite_key(src: &SourceRecord) -> String {
    let first_author = src
        .authors
        .split([',', ';'])
        .next()
        .unwrap_or("")
        .split_whitespace()
        .last()
        .unwrap_or("unknown");
    let author_slug: String = first_author
        .nfkd()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    let year_part = src
        .year
        .map(|y| y.to_string())
        .unwrap_or_else(|| String::from("nd"));
    let prefix = if author_slug.is_empty() {
        String::from("ref")
    } else {
        author_slug
    };
    format!("{prefix}_{year_part}_{}", src.id)
}

pub fn generate_bibtex_entry(src: &SourceRecord) -> String {
    let key = bibtex_cite_key(src);
    let venue_lower = src.venue.to_ascii_lowercase();
    let entry_type = if venue_lower.contains("proceedings")
        || venue_lower.contains("conference")
        || venue_lower.contains("neurips")
        || venue_lower.contains("icml")
        || venue_lower.contains("iclr")
        || venue_lower.contains("acl")
        || venue_lower.contains("cvpr")
        || venue_lower.contains("aaai")
        || venue_lower.contains("workshop")
    {
        "inproceedings"
    } else if !src.venue.trim().is_empty() && !venue_lower.contains("arxiv") {
        "article"
    } else {
        "misc"
    };

    let mut lines = Vec::new();
    lines.push(format!("@{entry_type}{{{key},"));
    if !src.title.trim().is_empty() {
        lines.push(format!("  title = {{{{{}}}}},", bibtex_escape(src.title.trim())));
    }
    if !src.authors.trim().is_empty() {
        lines.push(format!("  author = {{{}}},", bibtex_escape(src.authors.trim())));
    }
    if let Some(y) = src.year {
        lines.push(format!("  year = {{{y}}},"));
    }
    if !src.venue.trim().is_empty() {
        let field = match entry_type {
            "inproceedings" => "booktitle",
            "article" => "journal",
            _ => "howpublished",
        };
        lines.push(format!("  {field} = {{{}}},", bibtex_escape(src.venue.trim())));
    }
    if !src.doi.trim().is_empty() {
        lines.push(format!("  doi = {{{}}},", bibtex_escape(src.doi.trim())));
    }
    if !src.url.trim().is_empty() {
        lines.push(format!("  url = {{{}}},", bibtex_escape(src.url.trim())));
    }
    lines.push(format!("  note = {{Science Workbench ID: {}}},", src.id));
    lines.push(String::from("}"));
    lines.join("\n")
}

pub fn generate_bibtex_document(sources: &[SourceRecord]) -> String {
    sources
        .iter()
        .map(generate_bibtex_entry)
        .collect::<Vec<_>>()
        .join("\n\n")
}

pub fn format_bytes_human(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

/// Extract syntactically valid `src_N` / `span_N` / `note_N` IDs referenced inside arbitrary text,
/// so `detail_snapshot` can return O(1) referenced IDs instead of all N corpus IDs.
pub fn extract_referenced_ids(text: &str) -> (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>) {
    let mut sources = BTreeSet::new();
    let mut spans = BTreeSet::new();
    let mut notes = BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let mut matched = false;
        for (prefix, target) in [
            (b"src_".as_slice(), 0u8),
            (b"span_".as_slice(), 1u8),
            (b"note_".as_slice(), 2u8),
        ] {
            if bytes[i..].starts_with(prefix) {
                let start_digits = i + prefix.len();
                let mut end = start_digits;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end > start_digits {
                    let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
                    let next_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
                    if prev_ok && next_ok {
                        let id = String::from_utf8_lossy(&bytes[i..end]).to_string();
                        match target {
                            0 => {
                                sources.insert(id);
                            }
                            1 => {
                                spans.insert(id);
                            }
                            _ => {
                                notes.insert(id);
                            }
                        }
                        i = end;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            i += 1;
        }
    }
    (sources, spans, notes)
}
