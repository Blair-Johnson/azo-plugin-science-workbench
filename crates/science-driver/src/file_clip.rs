use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::tempfile;

const CHUNK_BYTES: usize = 1024 * 1024;
const MAX_ANCHOR_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug)]
pub struct FileSpanResult {
    pub file_path: String,
    pub file_sha256: String,
    pub text: String,
    pub byte_start: i64,
    pub byte_end: i64,
    pub char_start: i64,
    pub char_end: i64,
    pub line_start: i64,
    pub line_end: i64,
    pub buffer_json: String,
}

#[derive(Clone, Debug)]
pub struct FileClipError {
    pub code: &'static str,
    pub message: String,
}

impl FileClipError {
    pub fn new(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code,
            message: msg.into(),
        }
    }
}

impl std::fmt::Display for FileClipError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

pub fn resolve_user_path(raw: &str, cwd: &str) -> PathBuf {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    let p = PathBuf::from(trimmed);
    if p.is_absolute() || cwd.trim().is_empty() {
        p
    } else {
        PathBuf::from(cwd.trim()).join(p)
    }
}

pub fn guess_media_type(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("pdf") => "application/pdf",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("svg") => "image/svg+xml",
        Some("tif" | "tiff") => "image/tiff",
        Some("html" | "htm") => "text/html",
        Some("tex" | "latex") => "application/x-tex",
        Some("md" | "markdown") => "text/markdown",
        Some("json") => "application/json",
        Some("xml") => "application/xml",
        Some("csv") => "text/csv",
        Some("txt") => "text/plain",
        Some("zip") => "application/zip",
        Some("tar") => "application/x-tar",
        Some("gz" | "tgz") => "application/gzip",
        _ => "application/octet-stream",
    }
}

/// Validates and reads a plain-text / Markdown / LaTeX source file (rejecting raw PDFs or binary
/// files with actionable extraction commands, matching legacy `corpus_driver.py`).
pub fn read_validated_text_file(
    raw_path: &str,
    cwd: &str,
    pdf_cmd: &str,
    ocr_cmd: &str,
) -> Result<(String, PathBuf), String> {
    let p = resolve_user_path(raw_path, cwd);
    let canon = fs::canonicalize(&p)
        .map_err(|e| format!("cannot open text file '{}': {e}", p.display()))?;
    let meta = fs::metadata(&canon)
        .map_err(|e| format!("stat '{}': {e}", canon.display()))?;
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", canon.display()));
    }
    let pdf_hint = if pdf_cmd.trim().is_empty() {
        "pdftotext -layout"
    } else {
        pdf_cmd.trim()
    };
    let ocr_hint = if ocr_cmd.trim().is_empty() {
        "marker_single"
    } else {
        ocr_cmd.trim()
    };
    let ext_lower = canon
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = fs::read(&canon).map_err(|e| format!("read '{}': {e}", canon.display()))?;
    if ext_lower == "pdf" || bytes.starts_with(b"%PDF-") {
        return Err(format!(
            "'{}' is a binary PDF file, not extracted UTF-8 text. Extract text first via `{pdf_hint}` (or `{ocr_hint}` for scanned PDFs) and pass the extracted UTF-8 Markdown/text file to `set_source_text`. (To also track the original PDF blob, enable `blobs.track_binary_artifacts` and use `attach_artifact` or pass `source_artifact_path`.)",
            canon.display()
        ));
    }
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return Err(format!(
            "'{}' appears to be a binary file (contains NUL bytes), not UTF-8 text. Extract text first via `{pdf_hint}` or `{ocr_hint}`.",
            canon.display()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("'{}' is not valid UTF-8 text: {e}", canon.display()))?;
    Ok((text, canon))
}

#[cfg(unix)]
fn stat_sig(meta: &fs::Metadata) -> (u64, u64, u64, i64, i64) {
    use std::os::unix::fs::MetadataExt;
    (meta.dev(), meta.ino(), meta.size(), meta.mtime_nsec(), meta.ctime_nsec())
}

#[cfg(not(unix))]
fn stat_sig(meta: &fs::Metadata) -> (u64, u64, u64, i64, i64) {
    (0, 0, meta.len(), 0, 0)
}

fn build_kmp_lps(needle: &[u8]) -> Vec<usize> {
    let mut lps = vec![0usize; needle.len()];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < needle.len() {
        if needle[i] == needle[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len != 0 {
            len = lps[len - 1];
        } else {
            lps[i] = 0;
            i += 1;
        }
    }
    lps
}

fn find_all_subslice(hay: &[u8], needle: &[u8], base_offset: u64, out_starts: &mut Vec<u64>, max_keep: usize) {
    if needle.is_empty() || hay.len() < needle.len() || out_starts.len() >= max_keep {
        return;
    }
    let lps = build_kmp_lps(needle);
    let mut i = 0usize;
    let mut j = 0usize;
    while i < hay.len() {
        if hay[i] == needle[j] {
            i += 1;
            j += 1;
            if j == needle.len() {
                let abs = base_offset + (i - j) as u64;
                if out_starts.last().copied() != Some(abs) {
                    out_starts.push(abs);
                    if out_starts.len() >= max_keep {
                        return;
                    }
                }
                j = lps[j - 1];
            }
        } else if j != 0 {
            j = lps[j - 1];
        } else {
            i += 1;
        }
    }
}

fn find_last_two_subslice(hay: &[u8], needle: &[u8], base_offset: u64, ends: &mut VecDeque<u64>) {
    if needle.is_empty() || hay.len() < needle.len() {
        return;
    }
    let lps = build_kmp_lps(needle);
    let mut i = 0usize;
    let mut j = 0usize;
    while i < hay.len() {
        if hay[i] == needle[j] {
            i += 1;
            j += 1;
            if j == needle.len() {
                let abs = base_offset + (i - j) as u64;
                if ends.back().copied() != Some(abs) {
                    if ends.len() == 2 {
                        ends.pop_front();
                    }
                    ends.push_back(abs);
                }
                j = lps[j - 1];
            }
        } else if j != 0 {
            j = lps[j - 1];
        } else {
            i += 1;
        }
    }
}

/// Streaming single-pass exact file span clipper with SHA-256 + UTF-8 verification and
/// concurrent modification detection (100% parity with legacy `span_driver.py`).
pub fn extract_file_span(
    raw_path: &str,
    prefix: &str,
    suffix: &str,
    cwd: &str,
    max_span_chars: usize,
) -> Result<FileSpanResult, FileClipError> {
    if prefix.is_empty() || suffix.is_empty() {
        return Err(FileClipError::new(
            "invalid_file",
            "both prefix and suffix anchors must be non-empty",
        ));
    }
    let prefix_bytes = prefix.as_bytes();
    let suffix_bytes = suffix.as_bytes();
    if prefix_bytes.len() > MAX_ANCHOR_BYTES || suffix_bytes.len() > MAX_ANCHOR_BYTES {
        return Err(FileClipError::new(
            "invalid_file",
            format!("anchor exceeds {MAX_ANCHOR_BYTES} bytes"),
        ));
    }

    let resolved = fs::canonicalize(resolve_user_path(raw_path, cwd))
        .map_err(|e| FileClipError::new("invalid_file", format!("resolve path '{raw_path}': {e}")))?;
    let before_meta = fs::metadata(&resolved)
        .map_err(|e| FileClipError::new("invalid_file", format!("stat '{}': {e}", resolved.display())))?;
    if !before_meta.is_file() {
        return Err(FileClipError::new(
            "invalid_file",
            format!("'{}' is not a regular file", resolved.display()),
        ));
    }
    let before_sig = stat_sig(&before_meta);

    let mut f = File::open(&resolved)
        .map_err(|e| FileClipError::new("io_error", format!("open '{}': {e}", resolved.display())))?;
    let open_meta = f
        .metadata()
        .map_err(|e| FileClipError::new("io_error", format!("fstat '{}': {e}", resolved.display())))?;
    if !open_meta.is_file() || stat_sig(&open_meta) != before_sig {
        return Err(FileClipError::new(
            "file_changed",
            "file changed while opening",
        ));
    }

    let mut snap = tempfile()
        .map_err(|e| FileClipError::new("io_error", format!("create temp snapshot: {e}")))?;
    let mut hasher = Sha256::new();
    let overlap_len = prefix_bytes.len().max(suffix_bytes.len()).saturating_sub(1);
    let mut tail: Vec<u8> = Vec::new();
    let mut starts: Vec<u64> = Vec::new();
    let mut ends: VecDeque<u64> = VecDeque::with_capacity(2);
    let mut total_size: u64 = 0;
    let mut buf = vec![0u8; CHUNK_BYTES];
    let mut utf8_pending: Vec<u8> = Vec::new();

    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| FileClipError::new("io_error", format!("read file: {e}")))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        hasher.update(chunk);
        snap.write_all(chunk)
            .map_err(|e| FileClipError::new("io_error", format!("write snapshot: {e}")))?;

        // Incremental strict UTF-8 validation
        utf8_pending.extend_from_slice(chunk);
        match std::str::from_utf8(&utf8_pending) {
            Ok(_) => utf8_pending.clear(),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(FileClipError::new(
                        "invalid_utf8",
                        format!("file '{}' is not valid UTF-8", resolved.display()),
                    ));
                }
                let valid_up_to = e.valid_up_to();
                let rem = utf8_pending[valid_up_to..].to_vec();
                utf8_pending = rem;
            }
        }

        let base_offset = total_size.saturating_sub(tail.len() as u64);
        let mut window = Vec::with_capacity(tail.len() + n);
        window.extend_from_slice(&tail);
        window.extend_from_slice(chunk);

        find_all_subslice(&window, prefix_bytes, base_offset, &mut starts, 2);
        find_last_two_subslice(&window, suffix_bytes, base_offset, &mut ends);

        if overlap_len > 0 {
            let keep = window.len().min(overlap_len);
            tail.clear();
            tail.extend_from_slice(&window[window.len() - keep..]);
        }
        total_size += n as u64;
    }

    if !utf8_pending.is_empty() {
        return Err(FileClipError::new(
            "invalid_utf8",
            format!("file '{}' ends with truncated UTF-8 sequence", resolved.display()),
        ));
    }

    // Verify file stability
    let after_meta = fs::metadata(&resolved)
        .map_err(|e| FileClipError::new("file_changed", format!("restat file: {e}")))?;
    if stat_sig(&after_meta) != before_sig || total_size != before_meta.len() {
        return Err(FileClipError::new(
            "file_changed",
            "file changed during read",
        ));
    }

    let min_gap = prefix_bytes.len().saturating_sub(suffix_bytes.len()) as u64;
    if starts.is_empty() || ends.is_empty() || *ends.back().unwrap() < starts[0] + min_gap {
        return Err(FileClipError::new(
            "no_match",
            "prefix/suffix anchors did not match a valid span in file",
        ));
    }
    let last_end = *ends.back().unwrap();
    let ambiguous = (starts.len() > 1 && last_end >= starts[1] + min_gap)
        || (ends.len() > 1 && ends[0] >= starts[0] + min_gap);
    if ambiguous {
        return Err(FileClipError::new(
            "ambiguous",
            "prefix/suffix anchors matched multiple spans in file; tighten anchors",
        ));
    }

    let byte_start = starts[0];
    let byte_end = last_end + suffix_bytes.len() as u64;

    // Rewind snapshot to compute char_start, line_start, and extract span text
    snap.seek(SeekFrom::Start(0))
        .map_err(|e| FileClipError::new("io_error", format!("seek snapshot: {e}")))?;
    let mut remaining = byte_start;
    let mut char_start: i64 = 0;
    let mut line_start: i64 = 1;
    let mut carry: Vec<u8> = Vec::new();
    while remaining > 0 {
        let to_read = (remaining as usize).min(CHUNK_BYTES);
        let n = snap
            .read(&mut buf[..to_read])
            .map_err(|e| FileClipError::new("io_error", format!("read snapshot prefix: {e}")))?;
        if n == 0 {
            break;
        }
        line_start += buf[..n].iter().filter(|&&b| b == b'\n').count() as i64;
        carry.extend_from_slice(&buf[..n]);
        match std::str::from_utf8(&carry) {
            Ok(s) => {
                char_start += s.chars().count() as i64;
                carry.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let s = std::str::from_utf8(&carry[..valid]).unwrap();
                char_start += s.chars().count() as i64;
                carry = carry[valid..].to_vec();
            }
        }
        remaining -= n as u64;
    }

    let span_byte_len = byte_end.saturating_sub(byte_start);
    let max_utf8_bytes = (max_span_chars as u64).saturating_mul(4);
    if span_byte_len > max_utf8_bytes {
        return Err(FileClipError::new(
            "span_too_large",
            format!(
                "clipped span is {span_byte_len} bytes, exceeding max_span_chars={max_span_chars}"
            ),
        ));
    }
    let span_len = span_byte_len as usize;
    let mut span_bytes = vec![0u8; span_len];
    snap.read_exact(&mut span_bytes)
        .map_err(|e| FileClipError::new("io_error", format!("read span bytes: {e}")))?;
    let text = String::from_utf8(span_bytes)
        .map_err(|_| FileClipError::new("invalid_utf8", "clipped span is not valid UTF-8"))?;
    let text_chars = text.chars().count();
    if text_chars > max_span_chars {
        return Err(FileClipError::new(
            "span_too_large",
            format!("clipped span is {text_chars} chars, exceeding max_span_chars={max_span_chars}"),
        ));
    }

    let char_end = char_start + text_chars as i64;
    let trimmed = text.strip_suffix('\n').unwrap_or(&text);
    let line_end = line_start + trimmed.bytes().filter(|&b| b == b'\n').count() as i64;

    let digest = hasher.finalize();
    let mut sha = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut sha, "{b:02x}");
    }

    let resolved_str = resolved.to_string_lossy().to_string();
    let obj: Value = json!({
        "schema": "azo.science-span",
        "version": 1,
        "file": {
            "path": resolved_str,
            "encoding": "utf-8",
            "size_bytes": total_size,
            "hash": { "algorithm": "sha256", "hex": sha }
        },
        "match": {
            "mode": "exact",
            "prefix": prefix,
            "suffix": suffix,
            "anchors_included": true
        },
        "span": {
            "text": text,
            "byte_start": byte_start,
            "byte_end": byte_end,
            "char_start": char_start,
            "char_end": char_end,
            "line_start": line_start,
            "line_end": line_end
        }
    });
    let buffer_json = serde_json::to_string_pretty(&obj).unwrap_or_default();

    Ok(FileSpanResult {
        file_path: resolved_str,
        file_sha256: sha,
        text,
        byte_start: byte_start as i64,
        byte_end: byte_end as i64,
        char_start,
        char_end,
        line_start,
        line_end,
        buffer_json,
    })
}
