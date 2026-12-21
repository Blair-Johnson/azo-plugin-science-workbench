use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const VALID_VERIFICATION_STATUSES: &[&str] = &[
    "unverified",
    "verifying",
    "verified",
    "partial",
    "unverifiable",
    "conflict",
    "failed",
];

pub const VALID_ACCESS_TIERS: &[&str] = &["none", "abstract_only", "full_text"];

pub const VALID_CLAIM_STATUSES: &[&str] = &["unverified", "supported", "disputed", "stale"];

pub const VALID_TARGET_BUFFERS: &[&str] = &["fulltext", "abstract"];

pub const SUBSTANTIVE_METADATA_FIELDS: &[&str] = &[
    "title",
    "authors",
    "year",
    "venue",
    "doi",
    "url",
    "local_path",
];

pub const SUBSTANTIVE_TEXT_FIELDS: &[&str] = &["abstract", "fulltext"];

pub const DOWNGRADE_ELIGIBLE_STATUSES: &[&str] = &[
    "verified",
    "partial",
    "conflict",
    "unverifiable",
    "failed",
];

pub const CORE_METADATA_FIELDS: &[&str] = &["authors", "year", "venue", "doi", "abstract"];

pub const RETRIEVAL_ONLY_FIELD_KEYS: &[&str] = &[
    "seed_overlap",
    "corpus_links",
    "shared_refs",
    "corpus_affinity",
];

pub const DEFAULT_LOCAL_TOOLS_GUIDANCE: &str = "- For local PDF text extraction, prefer the configured `pdf_text_command` first (fast text-layer extraction).\n- If extracted text is empty, garbled, or scanned, fall back to the configured `ocr_command`.\n- Always save extracted UTF-8 Markdown/text to a file and ingest it with `set_source_text(source_id=..., kind=\"fulltext\", path=...)`.";

pub fn normalize_verification_status(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed == "reading" || trimmed.is_empty() {
        return String::from("unverified");
    }
    if VALID_VERIFICATION_STATUSES.contains(&trimmed.as_str()) {
        trimmed
    } else {
        String::from("unverified")
    }
}

pub fn normalize_claim_status(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if VALID_CLAIM_STATUSES.contains(&trimmed.as_str()) {
        trimmed
    } else {
        String::from("unverified")
    }
}

pub fn normalize_target_buffer(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fulltext" | "full_text" | "full" => Some("fulltext"),
        "abstract" | "abs" => Some("abstract"),
        _ => None,
    }
}

pub fn compute_access_tier(
    fulltext_sha256: &str,
    abstract_sha256: &str,
    abstract_text: &str,
) -> String {
    if !fulltext_sha256.trim().is_empty() {
        String::from("full_text")
    } else if !abstract_sha256.trim().is_empty() || !abstract_text.trim().is_empty() {
        String::from("abstract_only")
    } else {
        String::from("none")
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct VerificationEvent {
    #[serde(default)]
    pub id: i64,
    #[serde(default)]
    pub timestamp: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub access_tier: String,
    #[serde(default)]
    pub actor: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed_fields: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources_consulted: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub blob_sha256: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ReaderRunRecord {
    #[serde(default)]
    pub id: i64,
    #[serde(default)]
    pub timestamp: String,
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub buffer_kind: String,
    #[serde(default)]
    pub question_count: i64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub buffer_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub summary: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub error: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactRole {
    #[default]
    Pdf,
    Figure,
    Supplement,
    RawHtml,
    LatexSource,
    ExtractedText,
    Other,
}

impl ArtifactRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Figure => "figure",
            Self::Supplement => "supplement",
            Self::RawHtml => "raw_html",
            Self::LatexSource => "latex_source",
            Self::ExtractedText => "extracted_text",
            Self::Other => "other",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pdf" => Self::Pdf,
            "figure" | "image" | "img" | "fig" => Self::Figure,
            "supplement" | "supplementary" | "appendix" => Self::Supplement,
            "raw_html" | "html" => Self::RawHtml,
            "latex_source" | "latex" | "tex" => Self::LatexSource,
            "extracted_text" | "text" | "markdown" => Self::ExtractedText,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BlobStorageState {
    #[default]
    Local,
    RemoteOnly,
    LocalAndRemote,
    PointerOnly,
}

impl BlobStorageState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::RemoteOnly => "remote_only",
            Self::LocalAndRemote => "local_and_remote",
            Self::PointerOnly => "pointer_only",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "remote_only" => Self::RemoteOnly,
            "local_and_remote" => Self::LocalAndRemote,
            "pointer_only" => Self::PointerOnly,
            _ => Self::Local,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ArtifactRecord {
    pub id: String,
    pub source_id: String,
    pub role: ArtifactRole,
    #[serde(default)]
    pub media_type: String,
    #[serde(default)]
    pub filename: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub byte_len: u64,
    #[serde(default)]
    pub storage_state: BlobStorageState,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub remote_backend: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub remote_uri: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub external_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_from_artifact_id: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    #[serde(default)]
    pub created_at: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SourceRecord {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub authors: String,
    #[serde(default)]
    pub year: Option<i64>,
    #[serde(default)]
    pub venue: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub doi: String,
    #[serde(default)]
    pub local_path: String,
    #[serde(default, rename = "abstract", alias = "abstract_text")]
    pub abstract_text: String,
    #[serde(default)]
    pub findings: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub fields: BTreeMap<String, Value>,
    #[serde(default)]
    pub verification_status: String,
    #[serde(default)]
    pub access_tier: String,
    #[serde(default)]
    pub source_format: String,
    #[serde(default)]
    pub abstract_sha256: String,
    #[serde(default)]
    pub abstract_chars: i64,
    #[serde(default)]
    pub abstract_lines: i64,
    #[serde(default)]
    pub fulltext_sha256: String,
    #[serde(default)]
    pub fulltext_chars: i64,
    #[serde(default)]
    pub fulltext_lines: i64,
    #[serde(default)]
    pub verification_sources: Vec<String>,
    #[serde(default)]
    pub verification_summary: String,
    #[serde(default)]
    pub verification_log: Vec<VerificationEvent>,
    #[serde(default)]
    pub reader_log: Vec<ReaderRunRecord>,
    #[serde(default)]
    pub last_reader_session_id: String,
    #[serde(default)]
    pub last_reader_text_sha256: String,
    #[serde(default)]
    pub last_reader_buffer: String,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub citations: Option<i64>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub row_version: i64,
    #[serde(default)]
    pub artifacts: Vec<ArtifactRecord>,
}

impl SourceRecord {
    pub fn has_abstract(&self) -> bool {
        !self.abstract_text.trim().is_empty() || !self.abstract_sha256.trim().is_empty()
    }

    pub fn has_fulltext(&self) -> bool {
        self.access_tier == "full_text" || !self.fulltext_sha256.trim().is_empty()
    }

    pub fn missing_core_fields(&self) -> Vec<&'static str> {
        let mut missing = Vec::new();
        if self.authors.trim().is_empty() {
            missing.push("authors");
        }
        if self.year.is_none() {
            missing.push("year");
        }
        if self.venue.trim().is_empty() {
            missing.push("venue");
        }
        if self.doi.trim().is_empty() {
            missing.push("doi");
        }
        if !self.has_abstract() {
            missing.push("abstract");
        }
        missing
    }

    pub fn is_scanned(&self) -> bool {
        self.fields
            .keys()
            .any(|k| !RETRIEVAL_ONLY_FIELD_KEYS.contains(&k.as_str()))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SpanRecord {
    pub id: String,
    pub source_id: String,
    #[serde(default)]
    pub claim: String,
    #[serde(default)]
    pub quote: String,
    #[serde(default)]
    pub location: String,
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub target_buffer: String,
    #[serde(default)]
    pub start_regex: String,
    #[serde(default)]
    pub end_regex: String,
    #[serde(default)]
    pub occurrence: Option<i64>,
    #[serde(default)]
    pub buffer_sha256: String,
    #[serde(default)]
    pub match_status: String,
    #[serde(default)]
    pub stale_reason: String,
    #[serde(default)]
    pub char_start: Option<i64>,
    #[serde(default)]
    pub char_end: Option<i64>,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub file_sha256: Option<String>,
    #[serde(default)]
    pub byte_start: Option<i64>,
    #[serde(default)]
    pub byte_end: Option<i64>,
    #[serde(default)]
    pub line_start: Option<i64>,
    #[serde(default)]
    pub line_end: Option<i64>,
    #[serde(default)]
    pub verification_status: String,
    #[serde(default)]
    pub verifier_notes: String,
    #[serde(default)]
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_buffer_json: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ResearchNoteRecord {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub source_ids: Vec<String>,
    #[serde(default)]
    pub created_at: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusStats {
    #[serde(default)]
    pub sources: i64,
    #[serde(default)]
    pub verified_sources: i64,
    #[serde(default)]
    pub verifying_sources: i64,
    #[serde(default)]
    pub fulltext_sources: i64,
    #[serde(default)]
    pub pinned_sources: i64,
    #[serde(default)]
    pub spans: i64,
    #[serde(default)]
    pub supported_spans: i64,
    #[serde(default)]
    pub disputed_spans: i64,
    #[serde(default)]
    pub stale_spans: i64,
    #[serde(default)]
    pub notes: i64,
    #[serde(default)]
    pub artifacts: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusMeta {
    pub corpus_key: String,
    pub project_name: String,
    pub cas_version: i64,
    pub next_source_num: i64,
    pub next_span_num: i64,
    pub next_note_num: i64,
    pub next_artifact_num: i64,
    pub updated_at: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ListCorporaEntry {
    pub corpus_key: String,
    pub updated_at: String,
    pub sources: i64,
    pub verified_sources: i64,
    pub fulltext_sources: i64,
    pub spans: i64,
    pub notes: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CorpusSummary {
    pub corpus_key: String,
    pub cas_version: i64,
    pub stats: CorpusStats,
    /// Compact highest numeric IDs so optimistic/known-ID checks stay O(1) in WASM slices.
    #[serde(default)]
    pub max_source_num: i64,
    #[serde(default)]
    pub max_span_num: i64,
    #[serde(default)]
    pub max_note_num: i64,
    /// For moderate corpora (or explicit tombstones), optional exact IDs; when omitted,
    /// WASM uses `known_ids` / referenced IDs returned by queries.
    #[serde(default)]
    pub source_ids: Vec<String>,
    #[serde(default)]
    pub span_ids: Vec<String>,
    #[serde(default)]
    pub note_ids: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SourceSummaryRow {
    pub id: String,
    pub title: String,
    pub authors: String,
    pub year: Option<i64>,
    pub venue: String,
    pub citations: Option<i64>,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub access_tier: String,
    pub verification_status: String,
    pub span_count: i64,
    #[serde(default)]
    pub artifact_count: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SpanSummaryRow {
    pub id: String,
    pub source_id: String,
    pub claim: String,
    pub location: String,
    pub line_start: Option<i64>,
    pub line_end: Option<i64>,
    pub mode: String,
    pub target_buffer: String,
    pub verification_status: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct NoteSummaryRow {
    pub id: String,
    pub title: String,
    pub source_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BlobConfig {
    /// When true, binary artifacts (PDFs, figures, supplements, raw HTML/LaTeX) can be
    /// stored and tracked in the BlobStore alongside plain-text fulltext/abstracts.
    #[serde(default)]
    pub track_binary_artifacts: bool,
    /// Optional remote bulk storage backend type: "" | "rclone" | "rsync" | "command".
    #[serde(default)]
    pub remote_backend: String,
    /// Remote target root (e.g. "box:science-workbench/blobs" or "host:/data/blobs").
    #[serde(default)]
    pub remote_root: String,
    /// Optional custom command template for push/pull when `remote_backend = "command"`.
    #[serde(default)]
    pub push_command: String,
    #[serde(default)]
    pub pull_command: String,
    /// Compress plain-text blobs on disk with zlib/deflate (default true).
    #[serde(default = "default_true")]
    pub compress_text: bool,
}

fn default_true() -> bool {
    true
}

impl Default for BlobConfig {
    fn default() -> Self {
        Self {
            track_binary_artifacts: false,
            remote_backend: String::new(),
            remote_root: String::new(),
            push_command: String::new(),
            pull_command: String::new(),
            compress_text: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StorageConfig {
    /// SQLite journal mode: "wal" (default, best local multi-process concurrency)
    /// or "delete" (fallback if corpus ever resides on NFS/SMB).
    #[serde(default = "default_journal_mode")]
    pub journal_mode: String,
}

fn default_journal_mode() -> String {
    String::from("wal")
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            journal_mode: default_journal_mode(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScienceConfig {
    #[serde(default)]
    pub profile_verifier: String,
    #[serde(default)]
    pub profile_reader: String,
    #[serde(default)]
    pub profile_interactive_reader: String,
    #[serde(default)]
    pub profile_scanner: String,
    #[serde(default)]
    pub contact_email: String,
    #[serde(default = "default_pdf_text_cmd")]
    pub pdf_text_command: String,
    #[serde(default = "default_ocr_cmd")]
    pub ocr_command: String,
    #[serde(default = "default_local_tools_guidance")]
    pub local_tools_guidance: String,
    #[serde(default = "default_corpus_scope")]
    pub default_scope: String,
    #[serde(default = "default_max_batch_questions")]
    pub max_batch_questions: i64,
    #[serde(default = "default_max_span_chars")]
    pub max_span_chars: i64,
    #[serde(default = "default_max_concurrent_verifiers")]
    pub max_concurrent_verifiers: i64,
    #[serde(default = "default_max_concurrent_scanners")]
    pub max_concurrent_scanners: i64,
    #[serde(default = "default_tool_preview_chars")]
    pub tool_preview_chars: i64,
    #[serde(default = "default_max_reader_inline_chars")]
    pub max_reader_inline_chars: i64,
    #[serde(default)]
    pub blobs: BlobConfig,
    #[serde(default)]
    pub storage: StorageConfig,
}

fn default_pdf_text_cmd() -> String {
    String::from("pdftotext -layout")
}
fn default_ocr_cmd() -> String {
    String::from("marker_single")
}
fn default_local_tools_guidance() -> String {
    String::from(DEFAULT_LOCAL_TOOLS_GUIDANCE)
}
fn default_corpus_scope() -> String {
    String::from("session")
}
fn default_max_batch_questions() -> i64 {
    12
}
fn default_max_span_chars() -> i64 {
    16_000
}
fn default_max_concurrent_verifiers() -> i64 {
    4
}
fn default_max_concurrent_scanners() -> i64 {
    8
}
fn default_tool_preview_chars() -> i64 {
    1_500
}
fn default_max_reader_inline_chars() -> i64 {
    1_200_000
}

impl Default for ScienceConfig {
    fn default() -> Self {
        Self {
            profile_verifier: String::new(),
            profile_reader: String::new(),
            profile_interactive_reader: String::new(),
            profile_scanner: String::new(),
            contact_email: String::new(),
            pdf_text_command: default_pdf_text_cmd(),
            ocr_command: default_ocr_cmd(),
            local_tools_guidance: default_local_tools_guidance(),
            default_scope: default_corpus_scope(),
            max_batch_questions: default_max_batch_questions(),
            max_span_chars: default_max_span_chars(),
            max_concurrent_verifiers: default_max_concurrent_verifiers(),
            max_concurrent_scanners: default_max_concurrent_scanners(),
            tool_preview_chars: default_tool_preview_chars(),
            max_reader_inline_chars: default_max_reader_inline_chars(),
            blobs: BlobConfig::default(),
            storage: StorageConfig::default(),
        }
    }
}

impl ScienceConfig {
    pub fn clamp_inplace(&mut self) {
        self.profile_verifier = self.profile_verifier.trim().to_string();
        self.profile_reader = self.profile_reader.trim().to_string();
        self.profile_interactive_reader = self.profile_interactive_reader.trim().to_string();
        self.profile_scanner = self.profile_scanner.trim().to_string();
        self.contact_email = self.contact_email.trim().to_string();
        self.pdf_text_command = self.pdf_text_command.trim().to_string();
        self.ocr_command = self.ocr_command.trim().to_string();
        if self.default_scope != "session" && self.default_scope != "project" {
            self.default_scope = String::from("session");
        }
        self.max_batch_questions = self.max_batch_questions.clamp(1, 64);
        self.max_span_chars = self.max_span_chars.clamp(256, 100_000);
        self.max_concurrent_verifiers = self.max_concurrent_verifiers.clamp(0, 64);
        self.max_concurrent_scanners = self.max_concurrent_scanners.clamp(1, 64);
        if self.tool_preview_chars > 0 {
            self.tool_preview_chars = self.tool_preview_chars.max(120);
        } else {
            self.tool_preview_chars = 0;
        }
        if self.max_reader_inline_chars > 0 {
            self.max_reader_inline_chars = self.max_reader_inline_chars.max(16_000);
        } else {
            self.max_reader_inline_chars = 0;
        }
        let jm = self.storage.journal_mode.trim().to_ascii_lowercase();
        self.storage.journal_mode = if jm == "delete" || jm == "truncate" {
            jm
        } else {
            String::from("wal")
        };
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ActiveVerifierEntry {
    pub job_id: String,
    pub source_id: String,
    pub owner_session_id: String,
    pub child_session_id: String,
    pub started_at: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct QueuedVerifierEntry {
    pub job_id: String,
    pub source_id: String,
    pub owner_session_id: String,
    pub child_session_id: String,
    #[serde(default)]
    pub notes: String,
    pub enqueued_at: String,
    #[serde(default)]
    pub first_free_ts: f64,
}
