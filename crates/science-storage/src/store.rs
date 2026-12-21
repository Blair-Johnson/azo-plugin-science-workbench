use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use science_core::model::{
    ActiveVerifierEntry, ArtifactRecord, ArtifactRole, BlobStorageState, CorpusMeta, CorpusStats,
    CorpusSummary, ListCorporaEntry, NoteSummaryRow, QueuedVerifierEntry, ReaderRunRecord,
    ResearchNoteRecord, SourceRecord, SourceSummaryRow, SpanRecord, SpanSummaryRow,
    VerificationEvent, compute_access_tier, normalize_claim_status, normalize_verification_status,
};
use science_core::normalize::{
    extract_openalex_id, extract_source_arxiv_id, format_artifact_id, format_note_id,
    format_source_id, format_span_id, id_numeric_suffix, normalize_doi, normalize_tags,
    normalize_title_key, source_id_sort_key, titles_match_conservatively,
};
use science_core::protocol::{PagedListResult, PanelPageQuery};
use science_core::scanner::ScanItemResultRow;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::blob::BlobStore;

pub fn now_iso8601() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn now_unix_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BindingRecord {
    pub root_session_id: String,
    pub mode: String,
    pub corpus_key: String,
    pub updated_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScanPlanRecord {
    pub plan_id: String,
    pub corpus_key: String,
    pub prompt: String,
    pub schema_json: Value,
    pub filter_field: String,
    pub tag_matches: String,
    pub save_fields: bool,
    pub field_prefix: String,
    pub status: String,
    pub total_items: usize,
    pub created_at: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifierPoolDecision {
    pub action: String, // "launch" | "queued" | "duplicate" | "not_found" | "empty" | "ok"
    pub job_id: String,
    pub source_id: String,
    pub child_session_id: String,
    pub notes: String,
    pub queue_position: usize,
    pub active_count: usize,
    pub queued_count: usize,
    #[serde(default)]
    pub owner_has_queued: bool,
    pub effective_limit: i64,
    pub claimed: Option<QueuedVerifierEntry>,
    pub message: String,
}

/// Pluggable corpus metadata, index, provenance, and coordination store seam.
/// Implementations can back this with local SQLite (default), Postgres, an HTTP service,
/// or an NFS-safe store without changing driver dispatch or WASM logic.
pub trait CorpusStore: Send + Sync + 'static {
    fn project_name(&self) -> &str;
    fn ensure_corpus(&self, corpus_key: &str) -> Result<CorpusMeta, String>;
    fn list_corpora(&self) -> Result<Vec<ListCorporaEntry>, String>;
    fn corpus_stats(&self, corpus_key: &str) -> Result<CorpusStats, String>;
    fn corpus_summary(&self, corpus_key: &str, include_id_lists: bool) -> Result<CorpusSummary, String>;
    fn existing_ids_in_set(
        &self,
        corpus_key: &str,
        sources: &BTreeSet<String>,
        spans: &BTreeSet<String>,
        notes: &BTreeSet<String>,
    ) -> Result<(Vec<String>, Vec<String>, Vec<String>), String>;

    fn list_sources(&self, corpus_key: &str) -> Result<Vec<SourceRecord>, String>;
    fn get_source(&self, corpus_key: &str, source_id: &str) -> Result<Option<SourceRecord>, String>;
    fn find_duplicate_source(
        &self,
        corpus_key: &str,
        doi: &str,
        arxiv_id: Option<&str>,
        title: &str,
    ) -> Result<Option<SourceRecord>, String>;
    fn insert_source(&self, corpus_key: &str, source: &mut SourceRecord) -> Result<(), String>;
    fn update_source(&self, corpus_key: &str, source: &SourceRecord) -> Result<(), String>;
    fn delete_source(&self, corpus_key: &str, source_id: &str) -> Result<bool, String>;

    fn query_sources_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<SourceSummaryRow>, String>;
    fn query_spans_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<SpanSummaryRow>, String>;
    fn query_notes_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<NoteSummaryRow>, String>;

    fn fts_search_source_ids(&self, corpus_key: &str, query: &str) -> Result<Vec<String>, String>;

    fn list_spans(&self, corpus_key: &str) -> Result<Vec<SpanRecord>, String>;
    fn list_spans_for_source(&self, corpus_key: &str, source_id: &str) -> Result<Vec<SpanRecord>, String>;
    fn get_span(&self, corpus_key: &str, span_id: &str) -> Result<Option<SpanRecord>, String>;
    fn insert_span(&self, corpus_key: &str, span: &mut SpanRecord) -> Result<(), String>;
    fn update_span(&self, corpus_key: &str, span: &SpanRecord) -> Result<(), String>;
    fn delete_span(&self, corpus_key: &str, span_id: &str) -> Result<bool, String>;
    fn span_counts_by_source(&self, corpus_key: &str) -> Result<BTreeMap<String, i64>, String>;

    fn list_notes(&self, corpus_key: &str) -> Result<Vec<ResearchNoteRecord>, String>;
    fn list_notes_for_source(
        &self,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<ResearchNoteRecord>, String>;
    fn get_note(&self, corpus_key: &str, note_id: &str) -> Result<Option<ResearchNoteRecord>, String>;
    fn insert_note(&self, corpus_key: &str, note: &mut ResearchNoteRecord) -> Result<(), String>;
    fn note_counts_by_source(&self, corpus_key: &str) -> Result<BTreeMap<String, i64>, String>;

    fn append_verification_event(
        &self,
        corpus_key: &str,
        source_id: &str,
        event: &VerificationEvent,
    ) -> Result<(), String>;
    fn append_reader_run(
        &self,
        corpus_key: &str,
        source_id: &str,
        run: &ReaderRunRecord,
    ) -> Result<(), String>;

    fn insert_artifact(&self, corpus_key: &str, artifact: &mut ArtifactRecord) -> Result<(), String>;
    fn list_artifacts_for_source(
        &self,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<ArtifactRecord>, String>;
    fn list_all_artifacts(&self, corpus_key: &str) -> Result<Vec<ArtifactRecord>, String>;
    fn get_artifact(&self, corpus_key: &str, artifact_id: &str) -> Result<Option<ArtifactRecord>, String>;
    fn update_artifact_storage_state(
        &self,
        corpus_key: &str,
        artifact_id: &str,
        state: BlobStorageState,
        remote_backend: &str,
        remote_uri: &str,
    ) -> Result<bool, String>;
    fn update_artifacts_storage_state_by_sha256(
        &self,
        sha256: &str,
        state: BlobStorageState,
        remote_backend: &str,
        remote_uri: &str,
    ) -> Result<usize, String>;
    fn sha256_referenced_by_source_text(&self, sha256: &str) -> Result<bool, String>;
    fn delete_artifact(&self, corpus_key: &str, artifact_id: &str) -> Result<bool, String>;

    fn set_corpus_counters(
        &self,
        corpus_key: &str,
        cas_version: Option<i64>,
        next_source_num: Option<i64>,
        next_span_num: Option<i64>,
        next_note_num: Option<i64>,
    ) -> Result<(), String>;
    fn clear_corpus_contents(&self, corpus_key: &str) -> Result<(), String>;

    fn copy_corpus(&self, src_key: &str, dst_key: &str) -> Result<CorpusStats, String>;
    fn export_jsonl_bundle(&self, corpus_key: &str, dest_path: &Path) -> Result<usize, String>;

    fn verifier_pool_submit(
        &self,
        root_session_id: &str,
        corpus_key: &str,
        job_id: &str,
        source_id: &str,
        owner_session_id: &str,
        child_session_id: &str,
        notes: &str,
        max_concurrent: i64,
    ) -> Result<VerifierPoolDecision, String>;
    fn verifier_pool_claim_next(
        &self,
        root_session_id: &str,
        corpus_key: &str,
        owner_session_id: &str,
        max_concurrent: i64,
    ) -> Result<VerifierPoolDecision, String>;
    fn verifier_pool_release(
        &self,
        root_session_id: &str,
        job_id: &str,
    ) -> Result<VerifierPoolDecision, String>;
    fn verifier_pool_reconcile(
        &self,
        root_session_id: &str,
        owner_session_id: &str,
        live_job_ids: &[String],
    ) -> Result<VerifierPoolDecision, String>;
    fn verifier_pool_status(&self, root_session_id: &str) -> Result<VerifierPoolDecision, String>;
    fn verifier_pool_set_limit(
        &self,
        root_session_id: &str,
        limit: i64,
    ) -> Result<VerifierPoolDecision, String>;

    fn resolve_binding(&self, root_session_id: &str) -> Result<Option<BindingRecord>, String>;
    fn write_binding(
        &self,
        root_session_id: &str,
        mode: &str,
        corpus_key: &str,
    ) -> Result<BindingRecord, String>;

    fn write_transcript(
        &self,
        session_id: &str,
        text: &str,
        sha256: &str,
        seq: i64,
    ) -> Result<(), String>;
    fn read_transcript(&self, session_id: &str) -> Result<Option<String>, String>;

    fn create_scan_plan(
        &self,
        plan: &ScanPlanRecord,
        source_ids: &[String],
    ) -> Result<(), String>;
    fn get_scan_plan(&self, plan_id: &str) -> Result<Option<ScanPlanRecord>, String>;
    fn fetch_pending_scan_source_ids(
        &self,
        plan_id: &str,
        limit: usize,
    ) -> Result<Vec<String>, String>;
    fn record_scan_item_result(
        &self,
        plan_id: &str,
        row: &ScanItemResultRow,
    ) -> Result<(), String>;
    fn list_scan_results(&self, plan_id: &str) -> Result<Vec<ScanItemResultRow>, String>;
    fn set_scan_plan_status(&self, plan_id: &str, status: &str) -> Result<(), String>;

    fn is_legacy_migrated(&self, marker_key: &str) -> Result<bool, String>;
    fn mark_legacy_migrated(&self, marker_key: &str) -> Result<(), String>;
}

fn escape_like(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS corpora (
    corpus_key TEXT PRIMARY KEY,
    project_name TEXT NOT NULL,
    cas_version INTEGER NOT NULL DEFAULT 1,
    next_source_num INTEGER NOT NULL DEFAULT 1,
    next_span_num INTEGER NOT NULL DEFAULT 1,
    next_note_num INTEGER NOT NULL DEFAULT 1,
    next_artifact_num INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    corpus_key TEXT NOT NULL,
    id TEXT NOT NULL,
    num_order INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL,
    title_norm TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '',
    year INTEGER,
    venue TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    doi TEXT NOT NULL DEFAULT '',
    doi_norm TEXT NOT NULL DEFAULT '',
    arxiv_id TEXT NOT NULL DEFAULT '',
    openalex_id TEXT NOT NULL DEFAULT '',
    local_path TEXT NOT NULL DEFAULT '',
    abstract_text TEXT NOT NULL DEFAULT '',
    findings TEXT NOT NULL DEFAULT '',
    fields_json TEXT NOT NULL DEFAULT '{}',
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    access_tier TEXT NOT NULL DEFAULT 'none',
    source_format TEXT NOT NULL DEFAULT '',
    abstract_sha256 TEXT NOT NULL DEFAULT '',
    abstract_chars INTEGER NOT NULL DEFAULT 0,
    abstract_lines INTEGER NOT NULL DEFAULT 0,
    fulltext_sha256 TEXT NOT NULL DEFAULT '',
    fulltext_chars INTEGER NOT NULL DEFAULT 0,
    fulltext_lines INTEGER NOT NULL DEFAULT 0,
    verification_sources_json TEXT NOT NULL DEFAULT '[]',
    verification_summary TEXT NOT NULL DEFAULT '',
    last_reader_session_id TEXT NOT NULL DEFAULT '',
    last_reader_text_sha256 TEXT NOT NULL DEFAULT '',
    last_reader_buffer TEXT NOT NULL DEFAULT '',
    pinned INTEGER NOT NULL DEFAULT 0,
    citations INTEGER,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    row_version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (corpus_key, id),
    FOREIGN KEY (corpus_key) REFERENCES corpora(corpus_key) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sources_doi ON sources(corpus_key, doi_norm);
CREATE INDEX IF NOT EXISTS idx_sources_arxiv ON sources(corpus_key, arxiv_id);
CREATE INDEX IF NOT EXISTS idx_sources_title_norm ON sources(corpus_key, title_norm);
CREATE INDEX IF NOT EXISTS idx_sources_year ON sources(corpus_key, year DESC, num_order ASC);
CREATE INDEX IF NOT EXISTS idx_sources_pinned ON sources(corpus_key, pinned, year DESC, num_order ASC);
CREATE INDEX IF NOT EXISTS idx_sources_status ON sources(corpus_key, verification_status);

CREATE TABLE IF NOT EXISTS source_tags (
    corpus_key TEXT NOT NULL,
    source_id TEXT NOT NULL,
    tag_lower TEXT NOT NULL,
    tag_display TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (corpus_key, source_id, tag_lower),
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_source_tags_lookup ON source_tags(corpus_key, tag_lower);

CREATE TABLE IF NOT EXISTS spans (
    corpus_key TEXT NOT NULL,
    id TEXT NOT NULL,
    num_order INTEGER NOT NULL DEFAULT 0,
    source_id TEXT NOT NULL,
    claim TEXT NOT NULL DEFAULT '',
    quote TEXT NOT NULL DEFAULT '',
    location TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'regex_buffer',
    target_buffer TEXT NOT NULL DEFAULT '',
    start_regex TEXT NOT NULL DEFAULT '',
    end_regex TEXT NOT NULL DEFAULT '',
    occurrence INTEGER,
    buffer_sha256 TEXT NOT NULL DEFAULT '',
    match_status TEXT NOT NULL DEFAULT 'matched',
    stale_reason TEXT NOT NULL DEFAULT '',
    char_start INTEGER,
    char_end INTEGER,
    file_path TEXT,
    file_sha256 TEXT,
    byte_start INTEGER,
    byte_end INTEGER,
    line_start INTEGER,
    line_end INTEGER,
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    verifier_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    raw_buffer_json TEXT,
    PRIMARY KEY (corpus_key, id),
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_spans_source ON spans(corpus_key, source_id);

CREATE TABLE IF NOT EXISTS notes (
    corpus_key TEXT NOT NULL,
    id TEXT NOT NULL,
    num_order INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (corpus_key, id),
    FOREIGN KEY (corpus_key) REFERENCES corpora(corpus_key) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS note_sources (
    corpus_key TEXT NOT NULL,
    note_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (corpus_key, note_id, source_id),
    FOREIGN KEY (corpus_key, note_id) REFERENCES notes(corpus_key, id) ON DELETE CASCADE,
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_note_sources_source ON note_sources(corpus_key, source_id);

CREATE TABLE IF NOT EXISTS artifacts (
    corpus_key TEXT NOT NULL,
    id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'pdf',
    media_type TEXT NOT NULL DEFAULT '',
    filename TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL DEFAULT '',
    byte_len INTEGER NOT NULL DEFAULT 0,
    storage_state TEXT NOT NULL DEFAULT 'local',
    remote_backend TEXT NOT NULL DEFAULT '',
    remote_uri TEXT NOT NULL DEFAULT '',
    external_path TEXT NOT NULL DEFAULT '',
    extracted_from_artifact_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    PRIMARY KEY (corpus_key, id),
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_artifacts_source ON artifacts(corpus_key, source_id);
CREATE INDEX IF NOT EXISTS idx_artifacts_sha ON artifacts(sha256);

CREATE TABLE IF NOT EXISTS verification_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corpus_key TEXT NOT NULL,
    source_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    status TEXT NOT NULL,
    access_tier TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    changed_fields_json TEXT NOT NULL DEFAULT '[]',
    sources_consulted_json TEXT NOT NULL DEFAULT '[]',
    blob_sha256 TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_verif_events_source ON verification_events(corpus_key, source_id, id);

CREATE TABLE IF NOT EXISTS reader_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    corpus_key TEXT NOT NULL,
    source_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,
    buffer_kind TEXT NOT NULL,
    question_count INTEGER NOT NULL DEFAULT 0,
    buffer_id TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (corpus_key, source_id) REFERENCES sources(corpus_key, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_reader_runs_source ON reader_runs(corpus_key, source_id, id);

CREATE TABLE IF NOT EXISTS verifier_pool_meta (
    root_session_id TEXT PRIMARY KEY,
    cas_version INTEGER NOT NULL DEFAULT 1,
    limit_override INTEGER,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verifier_pool_active (
    root_session_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    owner_session_id TEXT NOT NULL,
    child_session_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    PRIMARY KEY (root_session_id, job_id)
);

CREATE TABLE IF NOT EXISTS verifier_pool_queue (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    root_session_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    owner_session_id TEXT NOT NULL,
    child_session_id TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    enqueued_at TEXT NOT NULL,
    first_free_ts REAL NOT NULL DEFAULT 0.0,
    UNIQUE (root_session_id, job_id)
);

CREATE TABLE IF NOT EXISTS bindings (
    root_session_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    corpus_key TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS transcripts (
    session_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    seq INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scan_plans (
    plan_id TEXT PRIMARY KEY,
    corpus_key TEXT NOT NULL,
    prompt TEXT NOT NULL,
    schema_json TEXT NOT NULL,
    filter_field TEXT NOT NULL DEFAULT '',
    tag_matches TEXT NOT NULL DEFAULT '',
    save_fields INTEGER NOT NULL DEFAULT 1,
    field_prefix TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned',
    total_items INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scan_items (
    plan_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    result_ok INTEGER NOT NULL DEFAULT 0,
    data_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (plan_id, source_id),
    FOREIGN KEY (plan_id) REFERENCES scan_plans(plan_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_scan_items_status ON scan_items(plan_id, status, position);

CREATE TABLE IF NOT EXISTS legacy_migrations (
    marker_key TEXT PRIMARY KEY,
    migrated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS sources_fts USING fts5(
    corpus_key UNINDEXED,
    source_id UNINDEXED,
    title,
    authors,
    venue,
    abstract_text,
    findings,
    notes
);
"#;

pub struct SqliteCorpusStore {
    project: String,
    db_path: PathBuf,
    conn: Mutex<Connection>,
}

impl SqliteCorpusStore {
    pub fn open(db_path: PathBuf, project_name: &str, journal_mode: &str) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create db parent dir '{}': {e}", parent.display()))?;
        }
        let conn = Connection::open(&db_path)
            .map_err(|e| format!("open sqlite '{}': {e}", db_path.display()))?;
        conn.busy_timeout(Duration::from_millis(5000))
            .map_err(|e| format!("set sqlite busy_timeout: {e}"))?;
        let jm = match journal_mode.trim().to_ascii_lowercase().as_str() {
            "delete" => "DELETE",
            "truncate" => "TRUNCATE",
            _ => "WAL",
        };
        let pragma_sql = format!(
            "PRAGMA journal_mode={jm}; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA temp_store=MEMORY;"
        );
        conn.execute_batch(&pragma_sql)
            .map_err(|e| format!("configure sqlite pragmas: {e}"))?;
        conn.execute_batch(SCHEMA_SQL)
            .map_err(|e| format!("initialize sqlite schema: {e}"))?;
        let user_ver: i64 = conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap_or(0);
        if user_ver == 0 {
            conn.execute_batch("PRAGMA user_version = 1;")
                .map_err(|e| format!("set user_version: {e}"))?;
        }
        Ok(Self {
            project: project_name.to_string(),
            db_path,
            conn: Mutex::new(conn),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn vacuum_into(&self, dest: &Path) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let dest_str = dest.to_string_lossy().replace('\'', "''");
        conn.execute_batch(&format!("VACUUM INTO '{dest_str}';"))
            .map_err(|e| format!("VACUUM INTO '{}': {e}", dest.display()))
    }

    fn owner_has_queued_tx(
        tx: &rusqlite::Transaction<'_>,
        root_session_id: &str,
        owner_session_id: &str,
    ) -> Result<bool, String> {
        if owner_session_id.trim().is_empty() {
            return Ok(false);
        }
        let found: Option<i64> = tx
            .query_row(
                "SELECT 1 FROM verifier_pool_queue WHERE root_session_id = ?1 AND owner_session_id = ?2 LIMIT 1",
                params![root_session_id, owner_session_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("query owner_has_queued: {e}"))?;
        Ok(found.is_some())
    }

    fn ensure_corpus_tx(
        tx: &rusqlite::Transaction<'_>,
        corpus_key: &str,
        project: &str,
    ) -> Result<CorpusMeta, String> {
        let existing: Option<CorpusMeta> = tx
            .query_row(
                "SELECT corpus_key, project_name, cas_version, next_source_num, next_span_num, next_note_num, next_artifact_num, updated_at
                 FROM corpora WHERE corpus_key = ?1",
                params![corpus_key],
                |r| {
                    Ok(CorpusMeta {
                        corpus_key: r.get(0)?,
                        project_name: r.get(1)?,
                        cas_version: r.get(2)?,
                        next_source_num: r.get(3)?,
                        next_span_num: r.get(4)?,
                        next_note_num: r.get(5)?,
                        next_artifact_num: r.get(6)?,
                        updated_at: r.get(7)?,
                    })
                },
            )
            .optional()
            .map_err(|e| format!("query corpus meta: {e}"))?;
        if let Some(m) = existing {
            return Ok(m);
        }
        let now = now_iso8601();
        tx.execute(
            "INSERT INTO corpora (corpus_key, project_name, cas_version, next_source_num, next_span_num, next_note_num, next_artifact_num, updated_at)
             VALUES (?1, ?2, 1, 1, 1, 1, 1, ?3)",
            params![corpus_key, project, now],
        )
        .map_err(|e| format!("insert corpus '{corpus_key}': {e}"))?;
        Ok(CorpusMeta {
            corpus_key: corpus_key.to_string(),
            project_name: project.to_string(),
            cas_version: 1,
            next_source_num: 1,
            next_span_num: 1,
            next_note_num: 1,
            next_artifact_num: 1,
            updated_at: now,
        })
    }

    fn bump_cas_version(tx: &rusqlite::Transaction<'_>, corpus_key: &str) -> Result<(), String> {
        let now = now_iso8601();
        tx.execute(
            "UPDATE corpora SET cas_version = cas_version + 1, updated_at = ?2 WHERE corpus_key = ?1",
            params![corpus_key, now],
        )
        .map_err(|e| format!("bump cas_version: {e}"))?;
        Ok(())
    }

    fn sync_source_fts(
        tx: &rusqlite::Transaction<'_>,
        corpus_key: &str,
        src: &SourceRecord,
    ) -> Result<(), String> {
        tx.execute(
            "DELETE FROM sources_fts WHERE corpus_key = ?1 AND source_id = ?2",
            params![corpus_key, src.id],
        )
        .map_err(|e| format!("delete sources_fts: {e}"))?;
        tx.execute(
            "INSERT INTO sources_fts (corpus_key, source_id, title, authors, venue, abstract_text, findings, notes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                corpus_key,
                src.id,
                src.title,
                src.authors,
                src.venue,
                src.abstract_text,
                src.findings,
                src.notes,
            ],
        )
        .map_err(|e| format!("insert sources_fts: {e}"))?;
        Ok(())
    }

    fn replace_source_tags(
        tx: &rusqlite::Transaction<'_>,
        corpus_key: &str,
        source_id: &str,
        tags: &[String],
    ) -> Result<(), String> {
        tx.execute(
            "DELETE FROM source_tags WHERE corpus_key = ?1 AND source_id = ?2",
            params![corpus_key, source_id],
        )
        .map_err(|e| format!("delete source_tags: {e}"))?;
        let norm = normalize_tags(tags);
        for (idx, t) in norm.iter().enumerate() {
            tx.execute(
                "INSERT INTO source_tags (corpus_key, source_id, tag_lower, tag_display, position)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![corpus_key, source_id, t.to_ascii_lowercase(), t, idx as i64],
            )
            .map_err(|e| format!("insert source_tag: {e}"))?;
        }
        Ok(())
    }

    fn load_tags_for_source(
        conn: &Connection,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<String>, String> {
        let mut stmt = conn
            .prepare(
                "SELECT tag_display FROM source_tags WHERE corpus_key = ?1 AND source_id = ?2 ORDER BY position ASC",
            )
            .map_err(|e| format!("prepare tags: {e}"))?;
        let rows = stmt
            .query_map(params![corpus_key, source_id], |r| r.get::<_, String>(0))
            .map_err(|e| format!("query tags: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("read tag: {e}"))?);
        }
        Ok(out)
    }

    fn load_tags_map(
        conn: &Connection,
        corpus_key: &str,
    ) -> Result<BTreeMap<String, Vec<String>>, String> {
        let mut stmt = conn
            .prepare(
                "SELECT source_id, tag_display FROM source_tags WHERE corpus_key = ?1 ORDER BY source_id ASC, position ASC",
            )
            .map_err(|e| format!("prepare tags map: {e}"))?;
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let rows = stmt
            .query_map(params![corpus_key], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| format!("query tags map: {e}"))?;
        for r in rows {
            let (sid, tag) = r.map_err(|e| format!("read tags map: {e}"))?;
            map.entry(sid).or_default().push(tag);
        }
        Ok(map)
    }

    fn load_verification_events(
        conn: &Connection,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<VerificationEvent>, String> {
        let mut stmt = conn
            .prepare(
                "SELECT id, timestamp, status, access_tier, actor, reason, changed_fields_json, sources_consulted_json, blob_sha256
                 FROM verification_events WHERE corpus_key = ?1 AND source_id = ?2 ORDER BY id ASC",
            )
            .map_err(|e| format!("prepare verification_events: {e}"))?;
        let rows = stmt
            .query_map(params![corpus_key, source_id], |r| {
                let cf_raw: String = r.get(6)?;
                let sc_raw: String = r.get(7)?;
                Ok(VerificationEvent {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    status: r.get(2)?,
                    access_tier: r.get(3)?,
                    actor: r.get(4)?,
                    reason: r.get(5)?,
                    changed_fields: serde_json::from_str(&cf_raw).unwrap_or_default(),
                    sources_consulted: serde_json::from_str(&sc_raw).unwrap_or_default(),
                    blob_sha256: r.get(8)?,
                })
            })
            .map_err(|e| format!("query verification_events: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("read verification_event: {e}"))?);
        }
        Ok(out)
    }

    fn load_reader_runs(
        conn: &Connection,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<ReaderRunRecord>, String> {
        let mut stmt = conn
            .prepare(
                "SELECT id, timestamp, job_id, status, buffer_kind, question_count, buffer_id, summary, error
                 FROM reader_runs WHERE corpus_key = ?1 AND source_id = ?2 ORDER BY id ASC",
            )
            .map_err(|e| format!("prepare reader_runs: {e}"))?;
        let rows = stmt
            .query_map(params![corpus_key, source_id], |r| {
                Ok(ReaderRunRecord {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    job_id: r.get(2)?,
                    status: r.get(3)?,
                    buffer_kind: r.get(4)?,
                    question_count: r.get(5)?,
                    buffer_id: r.get(6)?,
                    summary: r.get(7)?,
                    error: r.get(8)?,
                })
            })
            .map_err(|e| format!("query reader_runs: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("read reader_run: {e}"))?);
        }
        Ok(out)
    }

    fn load_artifacts_inner(
        conn: &Connection,
        corpus_key: &str,
        source_id: Option<&str>,
    ) -> Result<Vec<ArtifactRecord>, String> {
        let mut out = Vec::new();
        let sql = if source_id.is_some() {
            "SELECT id, source_id, role, media_type, filename, sha256, byte_len, storage_state, remote_backend, remote_uri, external_path, extracted_from_artifact_id, metadata_json, created_at
             FROM artifacts WHERE corpus_key = ?1 AND source_id = ?2 ORDER BY created_at ASC, id ASC"
        } else {
            "SELECT id, source_id, role, media_type, filename, sha256, byte_len, storage_state, remote_backend, remote_uri, external_path, extracted_from_artifact_id, metadata_json, created_at
             FROM artifacts WHERE corpus_key = ?1 ORDER BY created_at ASC, id ASC"
        };
        let mut stmt = conn.prepare(sql).map_err(|e| format!("prepare artifacts: {e}"))?;
        let map_row = |r: &rusqlite::Row<'_>| -> rusqlite::Result<ArtifactRecord> {
            let role_s: String = r.get(2)?;
            let state_s: String = r.get(7)?;
            let meta_s: String = r.get(12)?;
            Ok(ArtifactRecord {
                id: r.get(0)?,
                source_id: r.get(1)?,
                role: ArtifactRole::parse(&role_s),
                media_type: r.get(3)?,
                filename: r.get(4)?,
                sha256: r.get(5)?,
                byte_len: r.get::<_, i64>(6)?.max(0) as u64,
                storage_state: BlobStorageState::parse(&state_s),
                remote_backend: r.get(8)?,
                remote_uri: r.get(9)?,
                external_path: r.get(10)?,
                extracted_from_artifact_id: r.get(11)?,
                metadata: serde_json::from_str(&meta_s).unwrap_or_default(),
                created_at: r.get(13)?,
            })
        };
        if let Some(sid) = source_id {
            let rows = stmt
                .query_map(params![corpus_key, sid], map_row)
                .map_err(|e| format!("query artifacts: {e}"))?;
            for r in rows {
                out.push(r.map_err(|e| format!("read artifact: {e}"))?);
            }
        } else {
            let rows = stmt
                .query_map(params![corpus_key], map_row)
                .map_err(|e| format!("query artifacts: {e}"))?;
            for r in rows {
                out.push(r.map_err(|e| format!("read artifact: {e}"))?);
            }
        }
        Ok(out)
    }

    fn row_to_source(r: &rusqlite::Row<'_>) -> rusqlite::Result<SourceRecord> {
        let fields_s: String = r.get(11)?;
        let vs_s: String = r.get(21)?;
        Ok(SourceRecord {
            id: r.get(0)?,
            title: r.get(1)?,
            authors: r.get(2)?,
            year: r.get(3)?,
            venue: r.get(4)?,
            url: r.get(5)?,
            doi: r.get(6)?,
            local_path: r.get(7)?,
            abstract_text: r.get(8)?,
            findings: r.get(9)?,
            tags: Vec::new(),
            fields: serde_json::from_str(&fields_s).unwrap_or_default(),
            verification_status: r.get(12)?,
            access_tier: r.get(13)?,
            source_format: r.get(14)?,
            abstract_sha256: r.get(15)?,
            abstract_chars: r.get(16)?,
            abstract_lines: r.get(17)?,
            fulltext_sha256: r.get(18)?,
            fulltext_chars: r.get(19)?,
            fulltext_lines: r.get(20)?,
            verification_sources: serde_json::from_str(&vs_s).unwrap_or_default(),
            verification_summary: r.get(22)?,
            verification_log: Vec::new(),
            reader_log: Vec::new(),
            last_reader_session_id: r.get(23)?,
            last_reader_text_sha256: r.get(24)?,
            last_reader_buffer: r.get(25)?,
            pinned: r.get::<_, i64>(26)? != 0,
            citations: r.get(27)?,
            notes: r.get(28)?,
            created_at: r.get(29)?,
            updated_at: r.get(30)?,
            row_version: r.get(31)?,
            artifacts: Vec::new(),
        })
    }

    const SOURCE_SELECT_COLS: &'static str = "id, title, authors, year, venue, url, doi, local_path, abstract_text, findings, num_order, fields_json, verification_status, access_tier, source_format, abstract_sha256, abstract_chars, abstract_lines, fulltext_sha256, fulltext_chars, fulltext_lines, verification_sources_json, verification_summary, last_reader_session_id, last_reader_text_sha256, last_reader_buffer, pinned, citations, notes, created_at, updated_at, row_version";

    fn row_to_span(r: &rusqlite::Row<'_>) -> rusqlite::Result<SpanRecord> {
        Ok(SpanRecord {
            id: r.get(0)?,
            source_id: r.get(1)?,
            claim: r.get(2)?,
            quote: r.get(3)?,
            location: r.get(4)?,
            mode: r.get(5)?,
            target_buffer: r.get(6)?,
            start_regex: r.get(7)?,
            end_regex: r.get(8)?,
            occurrence: r.get(9)?,
            buffer_sha256: r.get(10)?,
            match_status: r.get(11)?,
            stale_reason: r.get(12)?,
            char_start: r.get(13)?,
            char_end: r.get(14)?,
            file_path: r.get(15)?,
            file_sha256: r.get(16)?,
            byte_start: r.get(17)?,
            byte_end: r.get(18)?,
            line_start: r.get(19)?,
            line_end: r.get(20)?,
            verification_status: r.get(21)?,
            verifier_notes: r.get(22)?,
            created_at: r.get(23)?,
            raw_buffer_json: r.get(24)?,
        })
    }

    const SPAN_SELECT_COLS: &'static str = "id, source_id, claim, quote, location, mode, target_buffer, start_regex, end_regex, occurrence, buffer_sha256, match_status, stale_reason, char_start, char_end, file_path, file_sha256, byte_start, byte_end, line_start, line_end, verification_status, verifier_notes, created_at, raw_buffer_json";

    fn pool_effective_limit(
        tx: &rusqlite::Transaction<'_>,
        root_session_id: &str,
        req_max: i64,
    ) -> Result<i64, String> {
        let ovr: Option<Option<i64>> = tx
            .query_row(
                "SELECT limit_override FROM verifier_pool_meta WHERE root_session_id = ?1",
                params![root_session_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("query verifier_pool_meta: {e}"))?;
        if let Some(Some(v)) = ovr {
            return Ok(v.max(0));
        }
        if req_max >= 0 {
            Ok(req_max)
        } else {
            Ok(4)
        }
    }

    fn pool_counts(
        tx: &rusqlite::Transaction<'_>,
        root_session_id: &str,
    ) -> Result<(usize, usize), String> {
        let active: i64 = tx
            .query_row(
                "SELECT COUNT(*) FROM verifier_pool_active WHERE root_session_id = ?1",
                params![root_session_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let queued: i64 = tx
            .query_row(
                "SELECT COUNT(*) FROM verifier_pool_queue WHERE root_session_id = ?1",
                params![root_session_id],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok((active.max(0) as usize, queued.max(0) as usize))
    }

    fn bump_pool_meta(
        tx: &rusqlite::Transaction<'_>,
        root_session_id: &str,
        limit_override: Option<i64>,
    ) -> Result<(), String> {
        let now = now_iso8601();
        if let Some(lim) = limit_override {
            tx.execute(
                "INSERT INTO verifier_pool_meta (root_session_id, cas_version, limit_override, updated_at)
                 VALUES (?1, 1, ?2, ?3)
                 ON CONFLICT(root_session_id) DO UPDATE SET cas_version = cas_version + 1, limit_override = ?2, updated_at = ?3",
                params![root_session_id, lim, now],
            )
            .map_err(|e| format!("upsert pool meta: {e}"))?;
        } else {
            tx.execute(
                "INSERT INTO verifier_pool_meta (root_session_id, cas_version, limit_override, updated_at)
                 VALUES (?1, 1, NULL, ?2)
                 ON CONFLICT(root_session_id) DO UPDATE SET cas_version = cas_version + 1, updated_at = ?2",
                params![root_session_id, now],
            )
            .map_err(|e| format!("bump pool meta: {e}"))?;
        }
        Ok(())
    }
}

impl CorpusStore for SqliteCorpusStore {
    fn project_name(&self) -> &str {
        &self.project
    }

    fn ensure_corpus(&self, corpus_key: &str) -> Result<CorpusMeta, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin tx: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        tx.commit().map_err(|e| format!("commit tx: {e}"))?;
        Ok(meta)
    }

    fn list_corpora(&self) -> Result<Vec<ListCorporaEntry>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare(
                "SELECT c.corpus_key, c.updated_at,
                    (SELECT COUNT(*) FROM sources s WHERE s.corpus_key = c.corpus_key),
                    (SELECT COUNT(*) FROM sources s WHERE s.corpus_key = c.corpus_key AND s.verification_status = 'verified'),
                    (SELECT COUNT(*) FROM sources s WHERE s.corpus_key = c.corpus_key AND s.access_tier = 'full_text'),
                    (SELECT COUNT(*) FROM spans sp WHERE sp.corpus_key = c.corpus_key),
                    (SELECT COUNT(*) FROM notes n WHERE n.corpus_key = c.corpus_key)
                 FROM corpora c
                 ORDER BY c.updated_at DESC, c.corpus_key DESC",
            )
            .map_err(|e| format!("prepare list_corpora: {e}"))?;
        let rows = stmt
            .query_map([], |r| {
                Ok(ListCorporaEntry {
                    corpus_key: r.get(0)?,
                    updated_at: r.get(1)?,
                    sources: r.get(2)?,
                    verified_sources: r.get(3)?,
                    fulltext_sources: r.get(4)?,
                    spans: r.get(5)?,
                    notes: r.get(6)?,
                })
            })
            .map_err(|e| format!("query list_corpora: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(|e| format!("read list_corpora: {e}"))?);
        }
        Ok(out)
    }

    fn corpus_stats(&self, corpus_key: &str) -> Result<CorpusStats, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let (sources, verified, verifying, fulltext, pinned): (i64, i64, i64, i64, i64) = conn
            .query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(CASE WHEN verification_status = 'verified' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN verification_status = 'verifying' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN access_tier = 'full_text' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN pinned != 0 THEN 1 ELSE 0 END), 0)
                 FROM sources WHERE corpus_key = ?1",
                params![corpus_key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .map_err(|e| format!("query source stats: {e}"))?;
        let (spans, supported, disputed, stale): (i64, i64, i64, i64) = conn
            .query_row(
                "SELECT COUNT(*),
                        COALESCE(SUM(CASE WHEN verification_status = 'supported' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN verification_status = 'disputed' THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN verification_status = 'stale' OR match_status = 'stale' THEN 1 ELSE 0 END), 0)
                 FROM spans WHERE corpus_key = ?1",
                params![corpus_key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .map_err(|e| format!("query span stats: {e}"))?;
        let notes: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM notes WHERE corpus_key = ?1",
                params![corpus_key],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let artifacts: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM artifacts WHERE corpus_key = ?1",
                params![corpus_key],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok(CorpusStats {
            sources,
            verified_sources: verified,
            verifying_sources: verifying,
            fulltext_sources: fulltext,
            pinned_sources: pinned,
            spans,
            supported_spans: supported,
            disputed_spans: disputed,
            stale_spans: stale,
            notes,
            artifacts,
        })
    }

    fn corpus_summary(&self, corpus_key: &str, include_id_lists: bool) -> Result<CorpusSummary, String> {
        let meta = self.ensure_corpus(corpus_key)?;
        let stats = self.corpus_stats(corpus_key)?;
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut source_ids = Vec::new();
        let mut span_ids = Vec::new();
        let mut note_ids = Vec::new();
        if include_id_lists {
            let mut st = conn
                .prepare("SELECT id FROM sources WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC")
                .map_err(|e| format!("prepare source_ids: {e}"))?;
            for r in st
                .query_map(params![corpus_key], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query source_ids: {e}"))?
            {
                source_ids.push(r.map_err(|e| format!("read source_id: {e}"))?);
            }
            let mut st = conn
                .prepare("SELECT id FROM spans WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC")
                .map_err(|e| format!("prepare span_ids: {e}"))?;
            for r in st
                .query_map(params![corpus_key], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query span_ids: {e}"))?
            {
                span_ids.push(r.map_err(|e| format!("read span_id: {e}"))?);
            }
            let mut st = conn
                .prepare("SELECT id FROM notes WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC")
                .map_err(|e| format!("prepare note_ids: {e}"))?;
            for r in st
                .query_map(params![corpus_key], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query note_ids: {e}"))?
            {
                note_ids.push(r.map_err(|e| format!("read note_id: {e}"))?);
            }
        }
        Ok(CorpusSummary {
            corpus_key: corpus_key.to_string(),
            cas_version: meta.cas_version,
            stats,
            max_source_num: (meta.next_source_num - 1).max(0),
            max_span_num: (meta.next_span_num - 1).max(0),
            max_note_num: (meta.next_note_num - 1).max(0),
            source_ids,
            span_ids,
            note_ids,
        })
    }

    fn existing_ids_in_set(
        &self,
        corpus_key: &str,
        sources: &BTreeSet<String>,
        spans: &BTreeSet<String>,
        notes: &BTreeSet<String>,
    ) -> Result<(Vec<String>, Vec<String>, Vec<String>), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut found_src = Vec::new();
        for sid in sources {
            let exists: bool = conn
                .query_row(
                    "SELECT 1 FROM sources WHERE corpus_key = ?1 AND id = ?2",
                    params![corpus_key, sid],
                    |_| Ok(true),
                )
                .optional()
                .map_err(|e| format!("check source id: {e}"))?
                .unwrap_or(false);
            if exists {
                found_src.push(sid.clone());
            }
        }
        let mut found_sp = Vec::new();
        for spid in spans {
            let exists: bool = conn
                .query_row(
                    "SELECT 1 FROM spans WHERE corpus_key = ?1 AND id = ?2",
                    params![corpus_key, spid],
                    |_| Ok(true),
                )
                .optional()
                .map_err(|e| format!("check span id: {e}"))?
                .unwrap_or(false);
            if exists {
                found_sp.push(spid.clone());
            }
        }
        let mut found_n = Vec::new();
        for nid in notes {
            let exists: bool = conn
                .query_row(
                    "SELECT 1 FROM notes WHERE corpus_key = ?1 AND id = ?2",
                    params![corpus_key, nid],
                    |_| Ok(true),
                )
                .optional()
                .map_err(|e| format!("check note id: {e}"))?
                .unwrap_or(false);
            if exists {
                found_n.push(nid.clone());
            }
        }
        Ok((found_src, found_sp, found_n))
    }

    fn list_sources(&self, corpus_key: &str) -> Result<Vec<SourceRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tags_map = Self::load_tags_map(&conn, corpus_key)?;
        let sql = format!(
            "SELECT {} FROM sources WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC",
            Self::SOURCE_SELECT_COLS
        );
        let mut stmt = conn.prepare(&sql).map_err(|e| format!("prepare list_sources: {e}"))?;
        let rows = stmt
            .query_map(params![corpus_key], Self::row_to_source)
            .map_err(|e| format!("query list_sources: {e}"))?;
        let mut out = Vec::new();
        for r in rows {
            let mut src = r.map_err(|e| format!("read source: {e}"))?;
            if let Some(t) = tags_map.get(&src.id) {
                src.tags = t.clone();
            }
            out.push(src);
        }
        // Populate reader_log summary counts only when needed via direct fetch; load reader_runs grouped for where `reader_count`
        let mut rr_stmt = conn
            .prepare(
                "SELECT source_id, id, timestamp, job_id, status, buffer_kind, question_count, buffer_id, summary, error
                 FROM reader_runs WHERE corpus_key = ?1 ORDER BY source_id ASC, id ASC",
            )
            .map_err(|e| format!("prepare reader_runs bulk: {e}"))?;
        let mut rr_map: BTreeMap<String, Vec<ReaderRunRecord>> = BTreeMap::new();
        for r in rr_stmt
            .query_map(params![corpus_key], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    ReaderRunRecord {
                        id: r.get(1)?,
                        timestamp: r.get(2)?,
                        job_id: r.get(3)?,
                        status: r.get(4)?,
                        buffer_kind: r.get(5)?,
                        question_count: r.get(6)?,
                        buffer_id: r.get(7)?,
                        summary: r.get(8)?,
                        error: r.get(9)?,
                    },
                ))
            })
            .map_err(|e| format!("query reader_runs bulk: {e}"))?
        {
            let (sid, rec) = r.map_err(|e| format!("read reader_run bulk: {e}"))?;
            rr_map.entry(sid).or_default().push(rec);
        }
        for src in &mut out {
            if let Some(rr) = rr_map.remove(&src.id) {
                src.reader_log = rr;
            }
        }
        Ok(out)
    }

    fn get_source(&self, corpus_key: &str, source_id: &str) -> Result<Option<SourceRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let sql = format!(
            "SELECT {} FROM sources WHERE corpus_key = ?1 AND id = ?2",
            Self::SOURCE_SELECT_COLS
        );
        let mut src = match conn
            .query_row(&sql, params![corpus_key, source_id], Self::row_to_source)
            .optional()
            .map_err(|e| format!("query source: {e}"))?
        {
            Some(s) => s,
            None => return Ok(None),
        };
        src.tags = Self::load_tags_for_source(&conn, corpus_key, source_id)?;
        src.verification_log = Self::load_verification_events(&conn, corpus_key, source_id)?;
        src.reader_log = Self::load_reader_runs(&conn, corpus_key, source_id)?;
        src.artifacts = Self::load_artifacts_inner(&conn, corpus_key, Some(source_id))?;
        Ok(Some(src))
    }

    fn find_duplicate_source(
        &self,
        corpus_key: &str,
        doi: &str,
        arxiv_id: Option<&str>,
        title: &str,
    ) -> Result<Option<SourceRecord>, String> {
        let doi_norm = normalize_doi(doi);
        let title_norm = normalize_title_key(title);
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let candidate_id: Option<String> = if !doi_norm.is_empty() {
            conn.query_row(
                "SELECT id FROM sources WHERE corpus_key = ?1 AND doi_norm = ?2 LIMIT 1",
                params![corpus_key, doi_norm],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("dedup doi query: {e}"))?
        } else {
            None
        };
        let candidate_id = if candidate_id.is_some() {
            candidate_id
        } else if let Some(ax) = arxiv_id.filter(|s| !s.is_empty()) {
            conn.query_row(
                "SELECT id FROM sources WHERE corpus_key = ?1 AND arxiv_id = ?2 LIMIT 1",
                params![corpus_key, ax],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("dedup arxiv query: {e}"))?
        } else {
            None
        };
        let candidate_id = if candidate_id.is_some() {
            candidate_id
        } else if !title_norm.is_empty() {
            let mut stmt = conn
                .prepare("SELECT id, title FROM sources WHERE corpus_key = ?1 AND title_norm = ?2")
                .map_err(|e| format!("dedup title prepare: {e}"))?;
            let mut found = None;
            for r in stmt
                .query_map(params![corpus_key, title_norm], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| format!("dedup title query: {e}"))?
            {
                let (id, existing_title) = r.map_err(|e| format!("dedup title row: {e}"))?;
                if titles_match_conservatively(title, &existing_title) {
                    found = Some(id);
                    break;
                }
            }
            found
        } else {
            None
        };
        drop(conn);
        match candidate_id {
            Some(id) => self.get_source(corpus_key, &id),
            None => Ok(None),
        }
    }

    fn insert_source(&self, corpus_key: &str, source: &mut SourceRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin insert_source: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        let now = now_iso8601();
        if source.id.trim().is_empty() {
            source.id = format_source_id(meta.next_source_num);
            tx.execute(
                "UPDATE corpora SET next_source_num = next_source_num + 1 WHERE corpus_key = ?1",
                params![corpus_key],
            )
            .map_err(|e| format!("bump next_source_num: {e}"))?;
        } else if let Some(n) = id_numeric_suffix(&source.id)
            && n >= meta.next_source_num
        {
            tx.execute(
                "UPDATE corpora SET next_source_num = ?2 WHERE corpus_key = ?1",
                params![corpus_key, n + 1],
            )
            .map_err(|e| format!("advance next_source_num: {e}"))?;
        }
        if source.created_at.trim().is_empty() {
            source.created_at = now.clone();
        }
        source.updated_at = now;
        source.verification_status = normalize_verification_status(&source.verification_status);
        source.access_tier = compute_access_tier(
            &source.fulltext_sha256,
            &source.abstract_sha256,
            &source.abstract_text,
        );
        source.row_version = source.row_version.max(1);

        let num_order = id_numeric_suffix(&source.id).unwrap_or(1_000_000_000);
        let doi_norm = normalize_doi(&source.doi);
        let arxiv_id = extract_source_arxiv_id(source).unwrap_or_default();
        let openalex_id = extract_openalex_id(&source.notes).unwrap_or_default();
        let title_norm = normalize_title_key(&source.title);
        let fields_json = serde_json::to_string(&source.fields).unwrap_or_else(|_| "{}".into());
        let vs_json =
            serde_json::to_string(&source.verification_sources).unwrap_or_else(|_| "[]".into());

        tx.execute(
            "INSERT INTO sources (
                corpus_key, id, num_order, title, title_norm, authors, year, venue, url, doi,
                doi_norm, arxiv_id, openalex_id, local_path, abstract_text, findings, fields_json,
                verification_status, access_tier, source_format, abstract_sha256, abstract_chars,
                abstract_lines, fulltext_sha256, fulltext_chars, fulltext_lines,
                verification_sources_json, verification_summary, last_reader_session_id,
                last_reader_text_sha256, last_reader_buffer, pinned, citations, notes,
                created_at, updated_at, row_version
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10,
                ?11, ?12, ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20, ?21, ?22,
                ?23, ?24, ?25, ?26,
                ?27, ?28, ?29,
                ?30, ?31, ?32, ?33, ?34,
                ?35, ?36, ?37
             )",
            params![
                corpus_key,
                source.id,
                num_order,
                source.title,
                title_norm,
                source.authors,
                source.year,
                source.venue,
                source.url,
                source.doi,
                doi_norm,
                arxiv_id,
                openalex_id,
                source.local_path,
                source.abstract_text,
                source.findings,
                fields_json,
                source.verification_status,
                source.access_tier,
                source.source_format,
                source.abstract_sha256,
                source.abstract_chars,
                source.abstract_lines,
                source.fulltext_sha256,
                source.fulltext_chars,
                source.fulltext_lines,
                vs_json,
                source.verification_summary,
                source.last_reader_session_id,
                source.last_reader_text_sha256,
                source.last_reader_buffer,
                i64::from(source.pinned),
                source.citations,
                source.notes,
                source.created_at,
                source.updated_at,
                source.row_version,
            ],
        )
        .map_err(|e| format!("insert source '{}': {e}", source.id))?;
        Self::replace_source_tags(&tx, corpus_key, &source.id, &source.tags)?;
        Self::sync_source_fts(&tx, corpus_key, source)?;
        for ev in &source.verification_log {
            tx.execute(
                "INSERT INTO verification_events (corpus_key, source_id, timestamp, status, access_tier, actor, reason, changed_fields_json, sources_consulted_json, blob_sha256)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    corpus_key,
                    source.id,
                    ev.timestamp,
                    ev.status,
                    ev.access_tier,
                    ev.actor,
                    ev.reason,
                    serde_json::to_string(&ev.changed_fields).unwrap_or_else(|_| "[]".into()),
                    serde_json::to_string(&ev.sources_consulted).unwrap_or_else(|_| "[]".into()),
                    ev.blob_sha256,
                ],
            )
            .map_err(|e| format!("insert verification_event: {e}"))?;
        }
        for rr in &source.reader_log {
            tx.execute(
                "INSERT INTO reader_runs (corpus_key, source_id, timestamp, job_id, status, buffer_kind, question_count, buffer_id, summary, error)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    corpus_key,
                    source.id,
                    rr.timestamp,
                    rr.job_id,
                    rr.status,
                    rr.buffer_kind,
                    rr.question_count,
                    rr.buffer_id,
                    rr.summary,
                    rr.error,
                ],
            )
            .map_err(|e| format!("insert reader_run: {e}"))?;
        }
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit insert_source: {e}"))?;
        Ok(())
    }

    fn update_source(&self, corpus_key: &str, source: &SourceRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin update_source: {e}"))?;
        let now = now_iso8601();
        let doi_norm = normalize_doi(&source.doi);
        let arxiv_id = extract_source_arxiv_id(source).unwrap_or_default();
        let openalex_id = extract_openalex_id(&source.notes).unwrap_or_default();
        let title_norm = normalize_title_key(&source.title);
        let fields_json = serde_json::to_string(&source.fields).unwrap_or_else(|_| "{}".into());
        let vs_json =
            serde_json::to_string(&source.verification_sources).unwrap_or_else(|_| "[]".into());
        let status = normalize_verification_status(&source.verification_status);
        let access_tier = compute_access_tier(
            &source.fulltext_sha256,
            &source.abstract_sha256,
            &source.abstract_text,
        );

        let updated = tx
            .execute(
                "UPDATE sources SET
                    title = ?3, title_norm = ?4, authors = ?5, year = ?6, venue = ?7, url = ?8,
                    doi = ?9, doi_norm = ?10, arxiv_id = ?11, openalex_id = ?12, local_path = ?13,
                    abstract_text = ?14, findings = ?15, fields_json = ?16,
                    verification_status = ?17, access_tier = ?18, source_format = ?19,
                    abstract_sha256 = ?20, abstract_chars = ?21, abstract_lines = ?22,
                    fulltext_sha256 = ?23, fulltext_chars = ?24, fulltext_lines = ?25,
                    verification_sources_json = ?26, verification_summary = ?27,
                    last_reader_session_id = ?28, last_reader_text_sha256 = ?29,
                    last_reader_buffer = ?30, pinned = ?31, citations = ?32, notes = ?33,
                    updated_at = ?34, row_version = row_version + 1
                 WHERE corpus_key = ?1 AND id = ?2",
                params![
                    corpus_key,
                    source.id,
                    source.title,
                    title_norm,
                    source.authors,
                    source.year,
                    source.venue,
                    source.url,
                    source.doi,
                    doi_norm,
                    arxiv_id,
                    openalex_id,
                    source.local_path,
                    source.abstract_text,
                    source.findings,
                    fields_json,
                    status,
                    access_tier,
                    source.source_format,
                    source.abstract_sha256,
                    source.abstract_chars,
                    source.abstract_lines,
                    source.fulltext_sha256,
                    source.fulltext_chars,
                    source.fulltext_lines,
                    vs_json,
                    source.verification_summary,
                    source.last_reader_session_id,
                    source.last_reader_text_sha256,
                    source.last_reader_buffer,
                    i64::from(source.pinned),
                    source.citations,
                    source.notes,
                    now,
                ],
            )
            .map_err(|e| format!("update source '{}': {e}", source.id))?;
        if updated == 0 {
            return Err(format!("source '{}' not found in corpus '{corpus_key}'", source.id));
        }
        Self::replace_source_tags(&tx, corpus_key, &source.id, &source.tags)?;
        Self::sync_source_fts(&tx, corpus_key, source)?;
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit update_source: {e}"))?;
        Ok(())
    }

    fn delete_source(&self, corpus_key: &str, source_id: &str) -> Result<bool, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin delete_source: {e}"))?;
        let n = tx
            .execute(
                "DELETE FROM sources WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, source_id],
            )
            .map_err(|e| format!("delete source: {e}"))?;
        if n > 0 {
            tx.execute(
                "DELETE FROM sources_fts WHERE corpus_key = ?1 AND source_id = ?2",
                params![corpus_key, source_id],
            )
            .map_err(|e| format!("delete source fts: {e}"))?;
            Self::bump_cas_version(&tx, corpus_key)?;
        }
        tx.commit().map_err(|e| format!("commit delete_source: {e}"))?;
        Ok(n > 0)
    }

    fn query_sources_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<SourceSummaryRow>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tags_map = Self::load_tags_map(&conn, corpus_key)?;
        let filter_lc = q.query.trim().to_ascii_lowercase();
        let like_pat = format!("%{}%", escape_like(&filter_lc));

        let order_sql = match (
            q.sort_col.trim().to_ascii_lowercase().as_str(),
            q.sort_dir.trim().to_ascii_lowercase().as_str(),
        ) {
            ("id", "desc") => "num_order DESC, id DESC",
            ("id", _) => "num_order ASC, id ASC",
            ("year", "asc") => "CASE WHEN year IS NULL THEN 1 ELSE 0 END ASC, year ASC, num_order ASC",
            ("year", _) => "CASE WHEN year IS NULL THEN 1 ELSE 0 END ASC, year DESC, num_order ASC",
            ("author", "desc") => "LOWER(authors) DESC, num_order ASC",
            ("author", _) => "LOWER(authors) ASC, num_order ASC",
            ("title", "desc") => "LOWER(title) DESC, num_order ASC",
            ("title", _) => "LOWER(title) ASC, num_order ASC",
            ("venue", "desc") => "LOWER(venue) DESC, num_order ASC",
            ("venue", _) => "LOWER(venue) ASC, num_order ASC",
            ("cites", "asc") => "CASE WHEN citations IS NULL THEN 1 ELSE 0 END ASC, citations ASC, num_order ASC",
            ("cites", _) => "CASE WHEN citations IS NULL THEN 1 ELSE 0 END ASC, citations DESC, num_order ASC",
            ("spans", "asc") => "span_cnt ASC, num_order ASC",
            ("spans", _) => "span_cnt DESC, num_order ASC",
            ("access", "desc") => "access_tier DESC, num_order ASC",
            ("access", _) => "access_tier ASC, num_order ASC",
            ("verify", "desc") => "verification_status DESC, num_order ASC",
            ("verify", _) => "verification_status ASC, num_order ASC",
            ("tags", "desc") => "tags_sort DESC, num_order ASC",
            ("tags", _) => "tags_sort ASC, num_order ASC",
            _ => "CASE WHEN year IS NULL THEN 1 ELSE 0 END ASC, year DESC, num_order ASC",
        };

        let mut where_parts = vec![String::from("s.corpus_key = ?1")];
        if q.pinned_only {
            where_parts.push(String::from("s.pinned != 0"));
        }
        if !filter_lc.is_empty() {
            where_parts.push(String::from(
                "(LOWER(s.id) LIKE ?2 ESCAPE '\\' OR LOWER(s.title) LIKE ?2 ESCAPE '\\' OR LOWER(s.authors) LIKE ?2 ESCAPE '\\' OR LOWER(s.venue) LIKE ?2 ESCAPE '\\' OR LOWER(s.verification_status) LIKE ?2 ESCAPE '\\' OR LOWER(s.access_tier) LIKE ?2 ESCAPE '\\' OR LOWER(COALESCE(CAST(s.year AS TEXT), '')) LIKE ?2 ESCAPE '\\' OR EXISTS (SELECT 1 FROM source_tags st WHERE st.corpus_key = s.corpus_key AND st.source_id = s.id AND st.tag_lower LIKE ?2 ESCAPE '\\'))",
            ));
        }
        let where_sql = where_parts.join(" AND ");

        let count_sql = format!("SELECT COUNT(*) FROM sources s WHERE {where_sql}");
        let total_matched: usize = if filter_lc.is_empty() {
            conn.query_row(&count_sql, params![corpus_key], |r| r.get::<_, i64>(0))
                .map_err(|e| format!("count sources page: {e}"))?
                .max(0) as usize
        } else {
            conn.query_row(&count_sql, params![corpus_key, like_pat], |r| {
                r.get::<_, i64>(0)
            })
            .map_err(|e| format!("count sources page filtered: {e}"))?
            .max(0) as usize
        };

        let limit = q.limit.max(1);
        let mut offset = q.offset;

        // CTE materializes `span_cnt` and `tags_sort` before ROW_NUMBER() / ORDER BY.
        let base_cte = format!(
            "WITH base AS (
                SELECT s.id, s.num_order, s.title, s.authors, s.year, s.venue, s.citations,
                       s.pinned, s.access_tier, s.verification_status,
                       (SELECT COUNT(*) FROM spans sp WHERE sp.corpus_key = s.corpus_key AND sp.source_id = s.id) AS span_cnt,
                       (SELECT COUNT(*) FROM artifacts a WHERE a.corpus_key = s.corpus_key AND a.source_id = s.id) AS art_cnt,
                       LOWER(COALESCE((SELECT GROUP_CONCAT(tag_display, ', ') FROM source_tags st WHERE st.corpus_key = s.corpus_key AND st.source_id = s.id), '')) AS tags_sort
                FROM sources s
                WHERE {where_sql}
             )"
        );

        // If ensure_item_id falls past the initial window, shift offset to center around it (O(limit), never unbounded)
        let effective_limit = limit;
        if let Some(ref ensure_id) = q.ensure_item_id
            && !ensure_id.is_empty()
            && offset == 0
        {
            let pos_sql = format!(
                "{base_cte}
                 SELECT idx FROM (
                    SELECT id, (ROW_NUMBER() OVER (ORDER BY {order_sql})) - 1 AS idx
                    FROM base
                 ) WHERE id = ?3"
            );
            let pos: Option<i64> = if filter_lc.is_empty() {
                conn.query_row(
                    &pos_sql.replace("?3", "?2"),
                    params![corpus_key, ensure_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
            } else {
                conn.query_row(&pos_sql, params![corpus_key, like_pat, ensure_id], |r| {
                    r.get(0)
                })
                .optional()
                .ok()
                .flatten()
            };
            if let Some(p) = pos
                && (p as usize) >= effective_limit
            {
                offset = (p as usize).saturating_sub(effective_limit / 2);
            }
        }

        let select_sql = format!(
            "{base_cte}
             SELECT id, title, authors, year, venue, citations, pinned, access_tier, verification_status, span_cnt, art_cnt
             FROM base
             ORDER BY {order_sql}
             LIMIT ?3 OFFSET ?4"
        );
        let mut items = Vec::new();
        if filter_lc.is_empty() {
            let sql_no_pat = select_sql.replace("?3", "?2").replace("?4", "?3");
            let mut stmt = conn
                .prepare(&sql_no_pat)
                .map_err(|e| format!("prepare sources page: {e}"))?;
            for r in stmt
                .query_map(
                    params![corpus_key, effective_limit as i64, offset as i64],
                    |r| {
                        let id: String = r.get(0)?;
                        Ok(SourceSummaryRow {
                            id,
                            title: r.get(1)?,
                            authors: r.get(2)?,
                            year: r.get(3)?,
                            venue: r.get(4)?,
                            citations: r.get(5)?,
                            tags: Vec::new(),
                            pinned: r.get::<_, i64>(6)? != 0,
                            access_tier: r.get(7)?,
                            verification_status: r.get(8)?,
                            span_count: r.get(9)?,
                            artifact_count: r.get(10)?,
                        })
                    },
                )
                .map_err(|e| format!("query sources page: {e}"))?
            {
                let mut row = r.map_err(|e| format!("read source page row: {e}"))?;
                if let Some(t) = tags_map.get(&row.id) {
                    row.tags = t.clone();
                }
                items.push(row);
            }
        } else {
            let mut stmt = conn
                .prepare(&select_sql)
                .map_err(|e| format!("prepare sources page filtered: {e}"))?;
            for r in stmt
                .query_map(
                    params![corpus_key, like_pat, effective_limit as i64, offset as i64],
                    |r| {
                        let id: String = r.get(0)?;
                        Ok(SourceSummaryRow {
                            id,
                            title: r.get(1)?,
                            authors: r.get(2)?,
                            year: r.get(3)?,
                            venue: r.get(4)?,
                            citations: r.get(5)?,
                            tags: Vec::new(),
                            pinned: r.get::<_, i64>(6)? != 0,
                            access_tier: r.get(7)?,
                            verification_status: r.get(8)?,
                            span_count: r.get(9)?,
                            artifact_count: r.get(10)?,
                        })
                    },
                )
                .map_err(|e| format!("query sources page filtered: {e}"))?
            {
                let mut row = r.map_err(|e| format!("read source page filtered row: {e}"))?;
                if let Some(t) = tags_map.get(&row.id) {
                    row.tags = t.clone();
                }
                items.push(row);
            }
        }

        let has_more = offset + items.len() < total_matched;
        Ok(PagedListResult {
            items,
            offset,
            total_matched,
            has_more,
        })
    }

    fn query_spans_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<SpanSummaryRow>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let filter_lc = q.query.trim().to_ascii_lowercase();
        let like_pat = format!("%{}%", escape_like(&filter_lc));
        let order_sql = match (
            q.sort_col.trim().to_ascii_lowercase().as_str(),
            q.sort_dir.trim().to_ascii_lowercase().as_str(),
        ) {
            ("id", "desc") => "num_order DESC, id DESC",
            ("source", "desc") => "CAST(SUBSTR(source_id, 5) AS INTEGER) DESC, source_id DESC, num_order ASC",
            ("source", _) => "CAST(SUBSTR(source_id, 5) AS INTEGER) ASC, source_id ASC, num_order ASC",
            ("status", "desc") => "verification_status DESC, num_order ASC",
            ("status", _) => "verification_status ASC, num_order ASC",
            ("claim", "desc") => "LOWER(claim) DESC, num_order ASC",
            ("claim", _) => "LOWER(claim) ASC, num_order ASC",
            ("location", "desc") => "LOWER(location) DESC, num_order ASC",
            ("location", _) => "LOWER(location) ASC, num_order ASC",
            ("mode", "desc") => "LOWER(target_buffer) DESC, num_order ASC",
            ("mode", _) => "LOWER(target_buffer) ASC, num_order ASC",
            _ => "num_order ASC, id ASC",
        };
        let where_sql = if filter_lc.is_empty() {
            "corpus_key = ?1"
        } else {
            "corpus_key = ?1 AND (LOWER(id) LIKE ?2 ESCAPE '\\' OR LOWER(source_id) LIKE ?2 ESCAPE '\\' OR LOWER(claim) LIKE ?2 ESCAPE '\\' OR LOWER(location) LIKE ?2 ESCAPE '\\' OR LOWER(verification_status) LIKE ?2 ESCAPE '\\')"
        };
        let count_sql = format!("SELECT COUNT(*) FROM spans WHERE {where_sql}");
        let total_matched: usize = if filter_lc.is_empty() {
            conn.query_row(&count_sql, params![corpus_key], |r| r.get::<_, i64>(0))
                .map_err(|e| format!("count spans page: {e}"))?
                .max(0) as usize
        } else {
            conn.query_row(&count_sql, params![corpus_key, like_pat], |r| {
                r.get::<_, i64>(0)
            })
            .map_err(|e| format!("count spans page filtered: {e}"))?
            .max(0) as usize
        };

        let limit = q.limit.max(1);
        let mut offset = q.offset;
        if let Some(ref ensure_id) = q.ensure_item_id
            && !ensure_id.is_empty()
            && offset == 0
        {
            let pos_sql = format!(
                "SELECT idx FROM (
                    SELECT id, (ROW_NUMBER() OVER (ORDER BY {order_sql})) - 1 AS idx
                    FROM spans WHERE {where_sql}
                 ) WHERE id = ?3"
            );
            let pos: Option<i64> = if filter_lc.is_empty() {
                conn.query_row(
                    &pos_sql.replace("?3", "?2"),
                    params![corpus_key, ensure_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
            } else {
                conn.query_row(&pos_sql, params![corpus_key, like_pat, ensure_id], |r| {
                    r.get(0)
                })
                .optional()
                .ok()
                .flatten()
            };
            if let Some(p) = pos
                && (p as usize) >= limit
            {
                offset = (p as usize).saturating_sub(limit / 2);
            }
        }
        let select_sql = format!(
            "SELECT id, source_id, claim, location, line_start, line_end, mode, target_buffer, verification_status
             FROM spans WHERE {where_sql} ORDER BY {order_sql} LIMIT ?3 OFFSET ?4"
        );
        let mut items = Vec::new();
        if filter_lc.is_empty() {
            let sql_no_pat = select_sql.replace("?3", "?2").replace("?4", "?3");
            let mut stmt = conn
                .prepare(&sql_no_pat)
                .map_err(|e| format!("prepare spans page: {e}"))?;
            for r in stmt
                .query_map(params![corpus_key, limit as i64, offset as i64], |r| {
                    Ok(SpanSummaryRow {
                        id: r.get(0)?,
                        source_id: r.get(1)?,
                        claim: r.get(2)?,
                        location: r.get(3)?,
                        line_start: r.get(4)?,
                        line_end: r.get(5)?,
                        mode: r.get(6)?,
                        target_buffer: r.get(7)?,
                        verification_status: r.get(8)?,
                    })
                })
                .map_err(|e| format!("query spans page: {e}"))?
            {
                items.push(r.map_err(|e| format!("read span page: {e}"))?);
            }
        } else {
            let mut stmt = conn
                .prepare(&select_sql)
                .map_err(|e| format!("prepare spans page filtered: {e}"))?;
            for r in stmt
                .query_map(
                    params![corpus_key, like_pat, limit as i64, offset as i64],
                    |r| {
                        Ok(SpanSummaryRow {
                            id: r.get(0)?,
                            source_id: r.get(1)?,
                            claim: r.get(2)?,
                            location: r.get(3)?,
                            line_start: r.get(4)?,
                            line_end: r.get(5)?,
                            mode: r.get(6)?,
                            target_buffer: r.get(7)?,
                            verification_status: r.get(8)?,
                        })
                    },
                )
                .map_err(|e| format!("query spans page filtered: {e}"))?
            {
                items.push(r.map_err(|e| format!("read span page filtered: {e}"))?);
            }
        }
        let has_more = offset + items.len() < total_matched;
        Ok(PagedListResult {
            items,
            offset,
            total_matched,
            has_more,
        })
    }

    fn query_notes_page(
        &self,
        corpus_key: &str,
        q: &PanelPageQuery,
    ) -> Result<PagedListResult<NoteSummaryRow>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let filter_lc = q.query.trim().to_ascii_lowercase();
        let like_pat = format!("%{}%", escape_like(&filter_lc));
        let order_sql = match (
            q.sort_col.trim().to_ascii_lowercase().as_str(),
            q.sort_dir.trim().to_ascii_lowercase().as_str(),
        ) {
            ("id", "desc") => "n.num_order DESC, n.id DESC",
            ("title", "desc") => "LOWER(n.title) DESC, n.num_order ASC",
            ("title", _) => "LOWER(n.title) ASC, n.num_order ASC",
            _ => "n.num_order ASC, n.id ASC",
        };
        let where_sql = if filter_lc.is_empty() {
            "n.corpus_key = ?1"
        } else {
            "n.corpus_key = ?1 AND (LOWER(n.id) LIKE ?2 ESCAPE '\\' OR LOWER(n.title) LIKE ?2 ESCAPE '\\' OR LOWER(n.body) LIKE ?2 ESCAPE '\\' OR EXISTS (SELECT 1 FROM note_sources ns WHERE ns.corpus_key = n.corpus_key AND ns.note_id = n.id AND LOWER(ns.source_id) LIKE ?2 ESCAPE '\\'))"
        };
        let count_sql = format!("SELECT COUNT(*) FROM notes n WHERE {where_sql}");
        let total_matched: usize = if filter_lc.is_empty() {
            conn.query_row(&count_sql, params![corpus_key], |r| r.get::<_, i64>(0))
                .map_err(|e| format!("count notes page: {e}"))?
                .max(0) as usize
        } else {
            conn.query_row(&count_sql, params![corpus_key, like_pat], |r| {
                r.get::<_, i64>(0)
            })
            .map_err(|e| format!("count notes page filtered: {e}"))?
            .max(0) as usize
        };

        let limit = q.limit.max(1);
        let mut offset = q.offset;
        if let Some(ref ensure_id) = q.ensure_item_id
            && !ensure_id.is_empty()
            && offset == 0
        {
            let pos_sql = format!(
                "SELECT idx FROM (
                    SELECT n.id, (ROW_NUMBER() OVER (ORDER BY {order_sql})) - 1 AS idx
                    FROM notes n WHERE {where_sql}
                 ) WHERE id = ?3"
            );
            let pos: Option<i64> = if filter_lc.is_empty() {
                conn.query_row(
                    &pos_sql.replace("?3", "?2"),
                    params![corpus_key, ensure_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten()
            } else {
                conn.query_row(&pos_sql, params![corpus_key, like_pat, ensure_id], |r| {
                    r.get(0)
                })
                .optional()
                .ok()
                .flatten()
            };
            if let Some(p) = pos
                && (p as usize) >= limit
            {
                offset = (p as usize).saturating_sub(limit / 2);
            }
        }
        let select_sql = format!(
            "SELECT n.id, n.title FROM notes n WHERE {where_sql} ORDER BY {order_sql} LIMIT ?3 OFFSET ?4"
        );
        let mut raw_notes = Vec::new();
        if filter_lc.is_empty() {
            let sql_no_pat = select_sql.replace("?3", "?2").replace("?4", "?3");
            let mut stmt = conn
                .prepare(&sql_no_pat)
                .map_err(|e| format!("prepare notes page: {e}"))?;
            for r in stmt
                .query_map(params![corpus_key, limit as i64, offset as i64], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })
                .map_err(|e| format!("query notes page: {e}"))?
            {
                raw_notes.push(r.map_err(|e| format!("read note page: {e}"))?);
            }
        } else {
            let mut stmt = conn
                .prepare(&select_sql)
                .map_err(|e| format!("prepare notes page filtered: {e}"))?;
            for r in stmt
                .query_map(
                    params![corpus_key, like_pat, limit as i64, offset as i64],
                    |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                )
                .map_err(|e| format!("query notes page filtered: {e}"))?
            {
                raw_notes.push(r.map_err(|e| format!("read note page filtered: {e}"))?);
            }
        }
        let mut items = Vec::with_capacity(raw_notes.len());
        let mut ns_stmt = conn
            .prepare(
                "SELECT source_id FROM note_sources WHERE corpus_key = ?1 AND note_id = ?2 ORDER BY position ASC",
            )
            .map_err(|e| format!("prepare note_sources: {e}"))?;
        for (nid, title) in raw_notes {
            let mut sids = Vec::new();
            for r in ns_stmt
                .query_map(params![corpus_key, nid], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query note_sources: {e}"))?
            {
                sids.push(r.map_err(|e| format!("read note_source: {e}"))?);
            }
            items.push(NoteSummaryRow {
                id: nid,
                title,
                source_ids: sids,
            });
        }
        let has_more = offset + items.len() < total_matched;
        Ok(PagedListResult {
            items,
            offset,
            total_matched,
            has_more,
        })
    }

    fn fts_search_source_ids(&self, corpus_key: &str, query: &str) -> Result<Vec<String>, String> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        // Quote literal phrase safely for FTS5
        let escaped = format!("\"{}\"", trimmed.replace('"', "\"\""));
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare("SELECT source_id FROM sources_fts WHERE corpus_key = ?1 AND sources_fts MATCH ?2")
            .map_err(|e| format!("prepare fts search: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![corpus_key, escaped], |r| r.get::<_, String>(0))
            .map_err(|e| format!("query fts search: {e}"))?
        {
            out.push(r.map_err(|e| format!("read fts row: {e}"))?);
        }
        Ok(out)
    }

    fn list_spans(&self, corpus_key: &str) -> Result<Vec<SpanRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let sql = format!(
            "SELECT {} FROM spans WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC",
            Self::SPAN_SELECT_COLS
        );
        let mut stmt = conn.prepare(&sql).map_err(|e| format!("prepare list_spans: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![corpus_key], Self::row_to_span)
            .map_err(|e| format!("query list_spans: {e}"))?
        {
            out.push(r.map_err(|e| format!("read span: {e}"))?);
        }
        Ok(out)
    }

    fn list_spans_for_source(&self, corpus_key: &str, source_id: &str) -> Result<Vec<SpanRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let sql = format!(
            "SELECT {} FROM spans WHERE corpus_key = ?1 AND source_id = ?2 ORDER BY num_order ASC, id ASC",
            Self::SPAN_SELECT_COLS
        );
        let mut stmt = conn
            .prepare(&sql)
            .map_err(|e| format!("prepare list_spans_for_source: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![corpus_key, source_id], Self::row_to_span)
            .map_err(|e| format!("query list_spans_for_source: {e}"))?
        {
            out.push(r.map_err(|e| format!("read span: {e}"))?);
        }
        Ok(out)
    }

    fn get_span(&self, corpus_key: &str, span_id: &str) -> Result<Option<SpanRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let sql = format!(
            "SELECT {} FROM spans WHERE corpus_key = ?1 AND id = ?2",
            Self::SPAN_SELECT_COLS
        );
        conn.query_row(&sql, params![corpus_key, span_id], Self::row_to_span)
            .optional()
            .map_err(|e| format!("get_span: {e}"))
    }

    fn insert_span(&self, corpus_key: &str, span: &mut SpanRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin insert_span: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        if span.id.trim().is_empty() {
            span.id = format_span_id(meta.next_span_num);
            tx.execute(
                "UPDATE corpora SET next_span_num = next_span_num + 1 WHERE corpus_key = ?1",
                params![corpus_key],
            )
            .map_err(|e| format!("bump next_span_num: {e}"))?;
        } else if let Some(n) = id_numeric_suffix(&span.id)
            && n >= meta.next_span_num
        {
            tx.execute(
                "UPDATE corpora SET next_span_num = ?2 WHERE corpus_key = ?1",
                params![corpus_key, n + 1],
            )
            .map_err(|e| format!("advance next_span_num: {e}"))?;
        }
        if span.created_at.trim().is_empty() {
            span.created_at = now_iso8601();
        }
        span.verification_status = normalize_claim_status(&span.verification_status);
        let num_order = id_numeric_suffix(&span.id).unwrap_or(1_000_000_000);
        tx.execute(
            "INSERT INTO spans (
                corpus_key, id, num_order, source_id, claim, quote, location, mode, target_buffer,
                start_regex, end_regex, occurrence, buffer_sha256, match_status, stale_reason,
                char_start, char_end, file_path, file_sha256, byte_start, byte_end,
                line_start, line_end, verification_status, verifier_notes, created_at, raw_buffer_json
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9,
                ?10, ?11, ?12, ?13, ?14, ?15,
                ?16, ?17, ?18, ?19, ?20, ?21,
                ?22, ?23, ?24, ?25, ?26, ?27
             )",
            params![
                corpus_key,
                span.id,
                num_order,
                span.source_id,
                span.claim,
                span.quote,
                span.location,
                span.mode,
                span.target_buffer,
                span.start_regex,
                span.end_regex,
                span.occurrence,
                span.buffer_sha256,
                span.match_status,
                span.stale_reason,
                span.char_start,
                span.char_end,
                span.file_path,
                span.file_sha256,
                span.byte_start,
                span.byte_end,
                span.line_start,
                span.line_end,
                span.verification_status,
                span.verifier_notes,
                span.created_at,
                span.raw_buffer_json,
            ],
        )
        .map_err(|e| format!("insert span '{}': {e}", span.id))?;
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit insert_span: {e}"))?;
        Ok(())
    }

    fn update_span(&self, corpus_key: &str, span: &SpanRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin update_span: {e}"))?;
        let status = normalize_claim_status(&span.verification_status);
        let n = tx
            .execute(
                "UPDATE spans SET
                    claim = ?3, quote = ?4, location = ?5, start_regex = ?6, end_regex = ?7,
                    occurrence = ?8, buffer_sha256 = ?9, match_status = ?10, stale_reason = ?11,
                    char_start = ?12, char_end = ?13, line_start = ?14, line_end = ?15,
                    verification_status = ?16, verifier_notes = ?17, raw_buffer_json = ?18,
                    byte_start = ?19, byte_end = ?20, target_buffer = ?21, mode = ?22,
                    file_path = ?23, file_sha256 = ?24
                 WHERE corpus_key = ?1 AND id = ?2",
                params![
                    corpus_key,
                    span.id,
                    span.claim,
                    span.quote,
                    span.location,
                    span.start_regex,
                    span.end_regex,
                    span.occurrence,
                    span.buffer_sha256,
                    span.match_status,
                    span.stale_reason,
                    span.char_start,
                    span.char_end,
                    span.line_start,
                    span.line_end,
                    status,
                    span.verifier_notes,
                    span.raw_buffer_json,
                    span.byte_start,
                    span.byte_end,
                    span.target_buffer,
                    span.mode,
                    span.file_path,
                    span.file_sha256,
                ],
            )
            .map_err(|e| format!("update span '{}': {e}", span.id))?;
        if n == 0 {
            return Err(format!("span '{}' not found", span.id));
        }
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit update_span: {e}"))?;
        Ok(())
    }

    fn delete_span(&self, corpus_key: &str, span_id: &str) -> Result<bool, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin delete_span: {e}"))?;
        let n = tx
            .execute(
                "DELETE FROM spans WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, span_id],
            )
            .map_err(|e| format!("delete span: {e}"))?;
        if n > 0 {
            Self::bump_cas_version(&tx, corpus_key)?;
        }
        tx.commit().map_err(|e| format!("commit delete_span: {e}"))?;
        Ok(n > 0)
    }

    fn span_counts_by_source(&self, corpus_key: &str) -> Result<BTreeMap<String, i64>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare("SELECT source_id, COUNT(*) FROM spans WHERE corpus_key = ?1 GROUP BY source_id")
            .map_err(|e| format!("prepare span_counts: {e}"))?;
        let mut map = BTreeMap::new();
        for r in stmt
            .query_map(params![corpus_key], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })
            .map_err(|e| format!("query span_counts: {e}"))?
        {
            let (sid, cnt) = r.map_err(|e| format!("read span_count: {e}"))?;
            map.insert(sid, cnt);
        }
        Ok(map)
    }

    fn list_notes(&self, corpus_key: &str) -> Result<Vec<ResearchNoteRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare(
                "SELECT id, title, body, created_at FROM notes WHERE corpus_key = ?1 ORDER BY num_order ASC, id ASC",
            )
            .map_err(|e| format!("prepare list_notes: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![corpus_key], |r| {
                Ok(ResearchNoteRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    body: r.get(2)?,
                    source_ids: Vec::new(),
                    created_at: r.get(3)?,
                })
            })
            .map_err(|e| format!("query list_notes: {e}"))?
        {
            out.push(r.map_err(|e| format!("read note: {e}"))?);
        }
        let mut ns_stmt = conn
            .prepare(
                "SELECT note_id, source_id FROM note_sources WHERE corpus_key = ?1 ORDER BY note_id ASC, position ASC",
            )
            .map_err(|e| format!("prepare note_sources bulk: {e}"))?;
        let mut map: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for r in ns_stmt
            .query_map(params![corpus_key], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| format!("query note_sources bulk: {e}"))?
        {
            let (nid, sid) = r.map_err(|e| format!("read note_sources bulk: {e}"))?;
            map.entry(nid).or_default().push(sid);
        }
        for n in &mut out {
            if let Some(sids) = map.remove(&n.id) {
                n.source_ids = sids;
            }
        }
        Ok(out)
    }

    fn list_notes_for_source(
        &self,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<ResearchNoteRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare(
                "SELECT n.id, n.title, n.body, n.created_at
                 FROM notes n
                 JOIN note_sources ns ON ns.corpus_key = n.corpus_key AND ns.note_id = n.id
                 WHERE n.corpus_key = ?1 AND ns.source_id = ?2
                 ORDER BY n.num_order ASC, n.id ASC",
            )
            .map_err(|e| format!("prepare list_notes_for_source: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![corpus_key, source_id], |r| {
                Ok(ResearchNoteRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    body: r.get(2)?,
                    source_ids: Vec::new(),
                    created_at: r.get(3)?,
                })
            })
            .map_err(|e| format!("query list_notes_for_source: {e}"))?
        {
            out.push(r.map_err(|e| format!("read note for source: {e}"))?);
        }
        let mut ns_stmt = conn
            .prepare(
                "SELECT source_id FROM note_sources WHERE corpus_key = ?1 AND note_id = ?2 ORDER BY position ASC",
            )
            .map_err(|e| format!("prepare note_sources: {e}"))?;
        for n in &mut out {
            for r in ns_stmt
                .query_map(params![corpus_key, n.id], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query note_sources: {e}"))?
            {
                n.source_ids.push(r.map_err(|e| format!("read note_source: {e}"))?);
            }
        }
        Ok(out)
    }

    fn get_note(&self, corpus_key: &str, note_id: &str) -> Result<Option<ResearchNoteRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut note = match conn
            .query_row(
                "SELECT id, title, body, created_at FROM notes WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, note_id],
                |r| {
                    Ok(ResearchNoteRecord {
                        id: r.get(0)?,
                        title: r.get(1)?,
                        body: r.get(2)?,
                        source_ids: Vec::new(),
                        created_at: r.get(3)?,
                    })
                },
            )
            .optional()
            .map_err(|e| format!("get_note: {e}"))?
        {
            Some(n) => n,
            None => return Ok(None),
        };
        let mut stmt = conn
            .prepare(
                "SELECT source_id FROM note_sources WHERE corpus_key = ?1 AND note_id = ?2 ORDER BY position ASC",
            )
            .map_err(|e| format!("prepare note_sources: {e}"))?;
        for r in stmt
            .query_map(params![corpus_key, note_id], |r| r.get::<_, String>(0))
            .map_err(|e| format!("query note_sources: {e}"))?
        {
            note.source_ids.push(r.map_err(|e| format!("read note_source: {e}"))?);
        }
        Ok(Some(note))
    }

    fn insert_note(&self, corpus_key: &str, note: &mut ResearchNoteRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin insert_note: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        if note.id.trim().is_empty() {
            note.id = format_note_id(meta.next_note_num);
            tx.execute(
                "UPDATE corpora SET next_note_num = next_note_num + 1 WHERE corpus_key = ?1",
                params![corpus_key],
            )
            .map_err(|e| format!("bump next_note_num: {e}"))?;
        } else if let Some(n) = id_numeric_suffix(&note.id)
            && n >= meta.next_note_num
        {
            tx.execute(
                "UPDATE corpora SET next_note_num = ?2 WHERE corpus_key = ?1",
                params![corpus_key, n + 1],
            )
            .map_err(|e| format!("advance next_note_num: {e}"))?;
        }
        if note.created_at.trim().is_empty() {
            note.created_at = now_iso8601();
        }
        let num_order = id_numeric_suffix(&note.id).unwrap_or(1_000_000_000);
        tx.execute(
            "INSERT INTO notes (corpus_key, id, num_order, title, body, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![corpus_key, note.id, num_order, note.title, note.body, note.created_at],
        )
        .map_err(|e| format!("insert note: {e}"))?;
        let mut seen = BTreeSet::new();
        for (pos, sid) in note.source_ids.iter().enumerate() {
            if seen.insert(sid.clone()) {
                tx.execute(
                    "INSERT INTO note_sources (corpus_key, note_id, source_id, position)
                     VALUES (?1, ?2, ?3, ?4)",
                    params![corpus_key, note.id, sid, pos as i64],
                )
                .map_err(|e| format!("insert note_source '{sid}': {e}"))?;
            }
        }
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit insert_note: {e}"))?;
        Ok(())
    }

    fn note_counts_by_source(&self, corpus_key: &str) -> Result<BTreeMap<String, i64>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare(
                "SELECT source_id, COUNT(*) FROM note_sources WHERE corpus_key = ?1 GROUP BY source_id",
            )
            .map_err(|e| format!("prepare note_counts: {e}"))?;
        let mut map = BTreeMap::new();
        for r in stmt
            .query_map(params![corpus_key], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })
            .map_err(|e| format!("query note_counts: {e}"))?
        {
            let (sid, cnt) = r.map_err(|e| format!("read note_count: {e}"))?;
            map.insert(sid, cnt);
        }
        Ok(map)
    }

    fn append_verification_event(
        &self,
        corpus_key: &str,
        source_id: &str,
        event: &VerificationEvent,
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin append_verification_event: {e}"))?;
        let ts = if event.timestamp.trim().is_empty() {
            now_iso8601()
        } else {
            event.timestamp.clone()
        };
        tx.execute(
            "INSERT INTO verification_events (corpus_key, source_id, timestamp, status, access_tier, actor, reason, changed_fields_json, sources_consulted_json, blob_sha256)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                corpus_key,
                source_id,
                ts,
                event.status,
                event.access_tier,
                event.actor,
                event.reason,
                serde_json::to_string(&event.changed_fields).unwrap_or_else(|_| "[]".into()),
                serde_json::to_string(&event.sources_consulted).unwrap_or_else(|_| "[]".into()),
                event.blob_sha256,
            ],
        )
        .map_err(|e| format!("append verification_event: {e}"))?;
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit append_verification_event: {e}"))?;
        Ok(())
    }

    fn append_reader_run(
        &self,
        corpus_key: &str,
        source_id: &str,
        run: &ReaderRunRecord,
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin append_reader_run: {e}"))?;
        let ts = if run.timestamp.trim().is_empty() {
            now_iso8601()
        } else {
            run.timestamp.clone()
        };
        tx.execute(
            "INSERT INTO reader_runs (corpus_key, source_id, timestamp, job_id, status, buffer_kind, question_count, buffer_id, summary, error)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                corpus_key,
                source_id,
                ts,
                run.job_id,
                run.status,
                run.buffer_kind,
                run.question_count,
                run.buffer_id,
                run.summary,
                run.error,
            ],
        )
        .map_err(|e| format!("append reader_run: {e}"))?;
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit append_reader_run: {e}"))?;
        Ok(())
    }

    fn insert_artifact(&self, corpus_key: &str, artifact: &mut ArtifactRecord) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin insert_artifact: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        if artifact.id.trim().is_empty() {
            artifact.id = format_artifact_id(meta.next_artifact_num);
            tx.execute(
                "UPDATE corpora SET next_artifact_num = next_artifact_num + 1 WHERE corpus_key = ?1",
                params![corpus_key],
            )
            .map_err(|e| format!("bump next_artifact_num: {e}"))?;
        } else if let Some(n) = id_numeric_suffix(&artifact.id)
            && n >= meta.next_artifact_num
        {
            tx.execute(
                "UPDATE corpora SET next_artifact_num = ?2 WHERE corpus_key = ?1",
                params![corpus_key, n + 1],
            )
            .map_err(|e| format!("advance next_artifact_num: {e}"))?;
        }
        if artifact.created_at.trim().is_empty() {
            artifact.created_at = now_iso8601();
        }
        let meta_json = serde_json::to_string(&artifact.metadata).unwrap_or_else(|_| "{}".into());
        tx.execute(
            "INSERT INTO artifacts (
                corpus_key, id, source_id, role, media_type, filename, sha256, byte_len,
                storage_state, remote_backend, remote_uri, external_path,
                extracted_from_artifact_id, metadata_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                corpus_key,
                artifact.id,
                artifact.source_id,
                artifact.role.as_str(),
                artifact.media_type,
                artifact.filename,
                artifact.sha256,
                artifact.byte_len as i64,
                artifact.storage_state.as_str(),
                artifact.remote_backend,
                artifact.remote_uri,
                artifact.external_path,
                artifact.extracted_from_artifact_id,
                meta_json,
                artifact.created_at,
            ],
        )
        .map_err(|e| format!("insert artifact '{}': {e}", artifact.id))?;
        Self::bump_cas_version(&tx, corpus_key)?;
        tx.commit().map_err(|e| format!("commit insert_artifact: {e}"))?;
        Ok(())
    }

    fn list_artifacts_for_source(
        &self,
        corpus_key: &str,
        source_id: &str,
    ) -> Result<Vec<ArtifactRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        Self::load_artifacts_inner(&conn, corpus_key, Some(source_id))
    }

    fn list_all_artifacts(&self, corpus_key: &str) -> Result<Vec<ArtifactRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        Self::load_artifacts_inner(&conn, corpus_key, None)
    }

    fn get_artifact(&self, corpus_key: &str, artifact_id: &str) -> Result<Option<ArtifactRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        conn.query_row(
            "SELECT id, source_id, role, media_type, filename, sha256, byte_len, storage_state, remote_backend, remote_uri, external_path, extracted_from_artifact_id, metadata_json, created_at
             FROM artifacts WHERE corpus_key = ?1 AND id = ?2",
            params![corpus_key, artifact_id],
            |r| {
                let role_s: String = r.get(2)?;
                let state_s: String = r.get(7)?;
                let meta_s: String = r.get(12)?;
                Ok(ArtifactRecord {
                    id: r.get(0)?,
                    source_id: r.get(1)?,
                    role: ArtifactRole::parse(&role_s),
                    media_type: r.get(3)?,
                    filename: r.get(4)?,
                    sha256: r.get(5)?,
                    byte_len: r.get::<_, i64>(6)?.max(0) as u64,
                    storage_state: BlobStorageState::parse(&state_s),
                    remote_backend: r.get(8)?,
                    remote_uri: r.get(9)?,
                    external_path: r.get(10)?,
                    extracted_from_artifact_id: r.get(11)?,
                    metadata: serde_json::from_str(&meta_s).unwrap_or_default(),
                    created_at: r.get(13)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("get_artifact: {e}"))
    }

    fn update_artifact_storage_state(
        &self,
        corpus_key: &str,
        artifact_id: &str,
        state: BlobStorageState,
        remote_backend: &str,
        remote_uri: &str,
    ) -> Result<bool, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin update_artifact_storage_state: {e}"))?;
        let n = tx
            .execute(
                "UPDATE artifacts SET storage_state = ?3, remote_backend = ?4, remote_uri = ?5
                 WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, artifact_id, state.as_str(), remote_backend, remote_uri],
            )
            .map_err(|e| format!("update artifact storage_state: {e}"))?;
        if n > 0 {
            Self::bump_cas_version(&tx, corpus_key)?;
        }
        tx.commit().map_err(|e| format!("commit update_artifact: {e}"))?;
        Ok(n > 0)
    }

    fn update_artifacts_storage_state_by_sha256(
        &self,
        sha256: &str,
        state: BlobStorageState,
        remote_backend: &str,
        remote_uri: &str,
    ) -> Result<usize, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin update_artifacts_by_sha256: {e}"))?;
        let affected_corpora: Vec<String> = {
            let mut stmt = tx
                .prepare("SELECT DISTINCT corpus_key FROM artifacts WHERE sha256 = ?1")
                .map_err(|e| format!("select affected corpora: {e}"))?;
            stmt.query_map(params![sha256], |r| r.get::<_, String>(0))
                .map_err(|e| format!("query affected corpora: {e}"))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("read affected corpora: {e}"))?
        };
        let n = tx
            .execute(
                "UPDATE artifacts SET storage_state = ?2, remote_backend = ?3, remote_uri = ?4
                 WHERE sha256 = ?1",
                params![sha256, state.as_str(), remote_backend, remote_uri],
            )
            .map_err(|e| format!("update artifacts by sha256: {e}"))?;
        for ck in affected_corpora {
            let _ = Self::bump_cas_version(&tx, &ck);
        }
        tx.commit().map_err(|e| format!("commit update_artifacts_by_sha256: {e}"))?;
        Ok(n)
    }

    fn sha256_referenced_by_source_text(&self, sha256: &str) -> Result<bool, String> {
        if sha256.trim().is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM sources WHERE fulltext_sha256 = ?1 OR abstract_sha256 = ?1 LIMIT 1",
                params![sha256],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("check source text sha256: {e}"))?;
        Ok(found.is_some())
    }

    fn set_corpus_counters(
        &self,
        corpus_key: &str,
        cas_version: Option<i64>,
        next_source_num: Option<i64>,
        next_span_num: Option<i64>,
        next_note_num: Option<i64>,
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin set_corpus_counters: {e}"))?;
        let meta = Self::ensure_corpus_tx(&tx, corpus_key, &self.project)?;
        tx.execute(
            "UPDATE corpora SET
                cas_version = MAX(cas_version, ?2),
                next_source_num = MAX(next_source_num, ?3),
                next_span_num = MAX(next_span_num, ?4),
                next_note_num = MAX(next_note_num, ?5)
             WHERE corpus_key = ?1",
            params![
                corpus_key,
                cas_version.unwrap_or(meta.cas_version),
                next_source_num.unwrap_or(meta.next_source_num),
                next_span_num.unwrap_or(meta.next_span_num),
                next_note_num.unwrap_or(meta.next_note_num),
            ],
        )
        .map_err(|e| format!("set_corpus_counters: {e}"))?;
        tx.commit().map_err(|e| format!("commit set_corpus_counters: {e}"))?;
        Ok(())
    }

    fn clear_corpus_contents(&self, corpus_key: &str) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin clear_corpus_contents: {e}"))?;
        tx.execute("DELETE FROM corpora WHERE corpus_key = ?1", params![corpus_key])
            .map_err(|e| format!("clear corpus: {e}"))?;
        tx.execute("DELETE FROM sources_fts WHERE corpus_key = ?1", params![corpus_key])
            .map_err(|e| format!("clear corpus fts: {e}"))?;
        tx.commit().map_err(|e| format!("commit clear_corpus_contents: {e}"))?;
        Ok(())
    }

    fn delete_artifact(&self, corpus_key: &str, artifact_id: &str) -> Result<bool, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin delete_artifact: {e}"))?;
        let n = tx
            .execute(
                "DELETE FROM artifacts WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, artifact_id],
            )
            .map_err(|e| format!("delete artifact: {e}"))?;
        if n > 0 {
            Self::bump_cas_version(&tx, corpus_key)?;
        }
        tx.commit().map_err(|e| format!("commit delete_artifact: {e}"))?;
        Ok(n > 0)
    }

    fn copy_corpus(&self, src_key: &str, dst_key: &str) -> Result<CorpusStats, String> {
        if src_key == dst_key {
            return self.corpus_stats(src_key);
        }
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin copy_corpus: {e}"))?;
        let src_meta = Self::ensure_corpus_tx(&tx, src_key, &self.project)?;
        tx.execute("DELETE FROM corpora WHERE corpus_key = ?1", params![dst_key])
            .map_err(|e| format!("clear dst corpus: {e}"))?;
        tx.execute("DELETE FROM sources_fts WHERE corpus_key = ?1", params![dst_key])
            .map_err(|e| format!("clear dst fts: {e}"))?;
        let now = now_iso8601();
        tx.execute(
            "INSERT INTO corpora (corpus_key, project_name, cas_version, next_source_num, next_span_num, next_note_num, next_artifact_num, updated_at)
             VALUES (?1, ?2, 1, ?3, ?4, ?5, ?6, ?7)",
            params![
                dst_key,
                self.project,
                src_meta.next_source_num,
                src_meta.next_span_num,
                src_meta.next_note_num,
                src_meta.next_artifact_num,
                now
            ],
        )
        .map_err(|e| format!("insert dst corpus: {e}"))?;

        tx.execute(
            "INSERT INTO sources (
                corpus_key, id, num_order, title, title_norm, authors, year, venue, url, doi,
                doi_norm, arxiv_id, openalex_id, local_path, abstract_text, findings, fields_json,
                verification_status, access_tier, source_format, abstract_sha256, abstract_chars,
                abstract_lines, fulltext_sha256, fulltext_chars, fulltext_lines,
                verification_sources_json, verification_summary, last_reader_session_id,
                last_reader_text_sha256, last_reader_buffer, pinned, citations, notes,
                created_at, updated_at, row_version
             )
             SELECT ?2, id, num_order, title, title_norm, authors, year, venue, url, doi,
                    doi_norm, arxiv_id, openalex_id, local_path, abstract_text, findings, fields_json,
                    verification_status, access_tier, source_format, abstract_sha256, abstract_chars,
                    abstract_lines, fulltext_sha256, fulltext_chars, fulltext_lines,
                    verification_sources_json, verification_summary, '', '', '', pinned, citations, notes,
                    created_at, updated_at, 1
             FROM sources WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy sources: {e}"))?;

        tx.execute(
            "INSERT INTO source_tags (corpus_key, source_id, tag_lower, tag_display, position)
             SELECT ?2, source_id, tag_lower, tag_display, position FROM source_tags WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy source_tags: {e}"))?;

        tx.execute(
            "INSERT INTO spans (
                corpus_key, id, num_order, source_id, claim, quote, location, mode, target_buffer,
                start_regex, end_regex, occurrence, buffer_sha256, match_status, stale_reason,
                char_start, char_end, file_path, file_sha256, byte_start, byte_end,
                line_start, line_end, verification_status, verifier_notes, created_at, raw_buffer_json
             )
             SELECT ?2, id, num_order, source_id, claim, quote, location, mode, target_buffer,
                    start_regex, end_regex, occurrence, buffer_sha256, match_status, stale_reason,
                    char_start, char_end, file_path, file_sha256, byte_start, byte_end,
                    line_start, line_end, verification_status, verifier_notes, created_at, raw_buffer_json
             FROM spans WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy spans: {e}"))?;

        tx.execute(
            "INSERT INTO notes (corpus_key, id, num_order, title, body, created_at)
             SELECT ?2, id, num_order, title, body, created_at FROM notes WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy notes: {e}"))?;

        tx.execute(
            "INSERT INTO note_sources (corpus_key, note_id, source_id, position)
             SELECT ?2, note_id, source_id, position FROM note_sources WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy note_sources: {e}"))?;

        tx.execute(
            "INSERT INTO artifacts (
                corpus_key, id, source_id, role, media_type, filename, sha256, byte_len,
                storage_state, remote_backend, remote_uri, external_path,
                extracted_from_artifact_id, metadata_json, created_at
             )
             SELECT ?2, id, source_id, role, media_type, filename, sha256, byte_len,
                    storage_state, remote_backend, remote_uri, external_path,
                    extracted_from_artifact_id, metadata_json, created_at
             FROM artifacts WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy artifacts: {e}"))?;

        tx.execute(
            "INSERT INTO verification_events (corpus_key, source_id, timestamp, status, access_tier, actor, reason, changed_fields_json, sources_consulted_json, blob_sha256)
             SELECT ?2, source_id, timestamp, status, access_tier, actor, reason, changed_fields_json, sources_consulted_json, blob_sha256
             FROM verification_events WHERE corpus_key = ?1 ORDER BY id ASC",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy verification_events: {e}"))?;

        tx.execute(
            "INSERT INTO sources_fts (corpus_key, source_id, title, authors, venue, abstract_text, findings, notes)
             SELECT ?2, source_id, title, authors, venue, abstract_text, findings, notes
             FROM sources_fts WHERE corpus_key = ?1",
            params![src_key, dst_key],
        )
        .map_err(|e| format!("copy sources_fts: {e}"))?;

        tx.commit().map_err(|e| format!("commit copy_corpus: {e}"))?;
        drop(conn);
        self.corpus_stats(dst_key)
    }

    fn export_jsonl_bundle(&self, corpus_key: &str, dest_path: &Path) -> Result<usize, String> {
        let meta = self.ensure_corpus(corpus_key)?;
        let sources = self.list_sources(corpus_key)?;
        let spans = self.list_spans(corpus_key)?;
        let notes = self.list_notes(corpus_key)?;
        let artifacts = self.list_all_artifacts(corpus_key)?;

        if let Some(parent) = dest_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create export dir '{}': {e}", parent.display()))?;
        }
        let parent = dest_path.parent().unwrap_or_else(|| Path::new("."));
        let tmp = parent.join(format!(".bundle-{}-{}.tmp", std::process::id(), now_unix_secs_f64() as u64));
        let write_res = (|| -> Result<usize, String> {
            let mut f = File::create(&tmp)
                .map_err(|e| format!("create temp bundle '{}': {e}", tmp.display()))?;
            let mut count = 0usize;
            writeln!(
                f,
                "{}",
                json!({"record_type": "corpus_meta", "data": meta})
            )
            .map_err(|e| format!("write bundle meta: {e}"))?;
            count += 1;
            for s in &sources {
                let mut full = self.get_source(corpus_key, &s.id)?.unwrap_or_else(|| s.clone());
                full.artifacts.clear(); // emitted once as standalone "artifact" records below
                writeln!(f, "{}", json!({"record_type": "source", "data": full}))
                    .map_err(|e| format!("write bundle source: {e}"))?;
                count += 1;
            }
            for sp in &spans {
                writeln!(f, "{}", json!({"record_type": "span", "data": sp}))
                    .map_err(|e| format!("write bundle span: {e}"))?;
                count += 1;
            }
            for n in &notes {
                writeln!(f, "{}", json!({"record_type": "note", "data": n}))
                    .map_err(|e| format!("write bundle note: {e}"))?;
                count += 1;
            }
            for a in &artifacts {
                writeln!(f, "{}", json!({"record_type": "artifact", "data": a}))
                    .map_err(|e| format!("write bundle artifact: {e}"))?;
                count += 1;
            }
            f.sync_all().map_err(|e| format!("fsync bundle: {e}"))?;
            Ok(count)
        })();
        match write_res {
            Ok(count) => {
                fs::rename(&tmp, dest_path).map_err(|e| {
                    let _ = fs::remove_file(&tmp);
                    format!("commit bundle '{}': {e}", dest_path.display())
                })?;
                Ok(count)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    fn verifier_pool_submit(
        &self,
        root_session_id: &str,
        corpus_key: &str,
        job_id: &str,
        source_id: &str,
        owner_session_id: &str,
        child_session_id: &str,
        notes: &str,
        max_concurrent: i64,
    ) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin pool submit: {e}"))?;

        // Check source exists
        let exists: bool = tx
            .query_row(
                "SELECT 1 FROM sources WHERE corpus_key = ?1 AND id = ?2",
                params![corpus_key, source_id],
                |_| Ok(true),
            )
            .optional()
            .map_err(|e| format!("check source for verifier: {e}"))?
            .unwrap_or(false);
        let lim = Self::pool_effective_limit(&tx, root_session_id, max_concurrent)?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        let owner_has_queued = Self::owner_has_queued_tx(&tx, root_session_id, owner_session_id)?;
        if !exists {
            return Ok(VerifierPoolDecision {
                action: String::from("not_found"),
                job_id: job_id.into(),
                source_id: source_id.into(),
                child_session_id: child_session_id.into(),
                notes: notes.into(),
                queue_position: 0,
                active_count: active_cnt,
                queued_count: queued_cnt,
                owner_has_queued,
                effective_limit: lim,
                claimed: None,
                message: format!("Source '{source_id}' not found in corpus '{corpus_key}'."),
            });
        }

        // Duplicate check in active or queue for this source_id
        let dup_active: Option<String> = tx
            .query_row(
                "SELECT job_id FROM verifier_pool_active WHERE root_session_id = ?1 AND source_id = ?2 LIMIT 1",
                params![root_session_id, source_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("check dup active: {e}"))?;
        let dup_queue: Option<String> = tx
            .query_row(
                "SELECT job_id FROM verifier_pool_queue WHERE root_session_id = ?1 AND source_id = ?2 LIMIT 1",
                params![root_session_id, source_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("check dup queue: {e}"))?;
        if let Some(existing) = dup_active.or(dup_queue) {
            return Ok(VerifierPoolDecision {
                action: String::from("duplicate"),
                job_id: existing.clone(),
                source_id: source_id.into(),
                child_session_id: child_session_id.into(),
                notes: notes.into(),
                queue_position: 0,
                active_count: active_cnt,
                queued_count: queued_cnt,
                owner_has_queued,
                effective_limit: lim,
                claimed: None,
                message: format!("Verification for {source_id} is already in progress/queued ({existing})."),
            });
        }

        let now = now_iso8601();
        // ACID: mark source as verifying inside the EXACT SAME transaction!
        tx.execute(
            "UPDATE sources SET verification_status = 'verifying', updated_at = ?3 WHERE corpus_key = ?1 AND id = ?2",
            params![corpus_key, source_id, now],
        )
        .map_err(|e| format!("mark source verifying: {e}"))?;
        Self::bump_cas_version(&tx, corpus_key)?;

        let has_slot = lim == 0 || (active_cnt as i64) < lim;
        let decision = if has_slot && queued_cnt == 0 {
            tx.execute(
                "INSERT INTO verifier_pool_active (root_session_id, job_id, source_id, owner_session_id, child_session_id, started_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![root_session_id, job_id, source_id, owner_session_id, child_session_id, now],
            )
            .map_err(|e| format!("insert pool active: {e}"))?;
            Self::bump_pool_meta(&tx, root_session_id, None)?;
            VerifierPoolDecision {
                action: String::from("launch"),
                job_id: job_id.into(),
                source_id: source_id.into(),
                child_session_id: child_session_id.into(),
                notes: notes.into(),
                queue_position: 0,
                active_count: active_cnt + 1,
                queued_count: queued_cnt,
                owner_has_queued,
                effective_limit: lim,
                claimed: None,
                message: format!("Launching verifier {job_id} for {source_id}."),
            }
        } else {
            tx.execute(
                "INSERT INTO verifier_pool_queue (root_session_id, job_id, source_id, owner_session_id, child_session_id, notes, enqueued_at, first_free_ts)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0.0)",
                params![root_session_id, job_id, source_id, owner_session_id, child_session_id, notes, now],
            )
            .map_err(|e| format!("insert pool queue: {e}"))?;
            Self::bump_pool_meta(&tx, root_session_id, None)?;
            let pos = queued_cnt + 1;
            VerifierPoolDecision {
                action: String::from("queued"),
                job_id: job_id.into(),
                source_id: source_id.into(),
                child_session_id: child_session_id.into(),
                notes: notes.into(),
                queue_position: pos,
                active_count: active_cnt,
                queued_count: pos,
                owner_has_queued: true,
                effective_limit: lim,
                claimed: None,
                message: format!(
                    "Queued verification {job_id} for {source_id} (position #{pos}; {active_cnt}/{lim} active)."
                ),
            }
        };
        tx.commit().map_err(|e| format!("commit pool submit: {e}"))?;
        Ok(decision)
    }

    fn verifier_pool_claim_next(
        &self,
        root_session_id: &str,
        corpus_key: &str,
        owner_session_id: &str,
        max_concurrent: i64,
    ) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin pool claim_next: {e}"))?;
        let lim = Self::pool_effective_limit(&tx, root_session_id, max_concurrent)?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        let has_slot = lim == 0 || (active_cnt as i64) < lim;
        if !has_slot || queued_cnt == 0 {
            let owner_has_queued = Self::owner_has_queued_tx(&tx, root_session_id, owner_session_id)?;
            return Ok(VerifierPoolDecision {
                action: String::from("empty"),
                job_id: String::new(),
                source_id: String::new(),
                child_session_id: String::new(),
                notes: String::new(),
                queue_position: 0,
                active_count: active_cnt,
                queued_count: queued_cnt,
                owner_has_queued,
                effective_limit: lim,
                claimed: None,
                message: String::new(),
            });
        }

        let now_ts = now_unix_secs_f64();
        let mut stmt = tx
            .prepare(
                "SELECT seq, job_id, source_id, owner_session_id, child_session_id, notes, enqueued_at, first_free_ts
                 FROM verifier_pool_queue WHERE root_session_id = ?1 ORDER BY seq ASC",
            )
            .map_err(|e| format!("prepare queue scan: {e}"))?;
        let rows: Vec<(i64, QueuedVerifierEntry)> = stmt
            .query_map(params![root_session_id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    QueuedVerifierEntry {
                        job_id: r.get(1)?,
                        source_id: r.get(2)?,
                        owner_session_id: r.get(3)?,
                        child_session_id: r.get(4)?,
                        notes: r.get(5)?,
                        enqueued_at: r.get(6)?,
                        first_free_ts: r.get(7)?,
                    },
                ))
            })
            .map_err(|e| format!("query queue scan: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read queue scan: {e}"))?;
        drop(stmt);

        let mut chosen: Option<(i64, QueuedVerifierEntry)> = None;
        for (idx, (seq, entry)) in rows.iter().enumerate() {
            if entry.owner_session_id == owner_session_id {
                chosen = Some((*seq, entry.clone()));
                break;
            }
            if idx == 0 {
                // Head belongs to another owner: stamp first_free_ts; only skip past it after 3.0s
                if entry.first_free_ts <= 0.0 {
                    tx.execute(
                        "UPDATE verifier_pool_queue SET first_free_ts = ?2 WHERE seq = ?1",
                        params![seq, now_ts],
                    )
                    .map_err(|e| format!("stamp first_free_ts: {e}"))?;
                    break;
                } else if now_ts - entry.first_free_ts < 3.0 {
                    break;
                }
            }
        }

        let Some((seq, entry)) = chosen else {
            let owner_has_queued = Self::owner_has_queued_tx(&tx, root_session_id, owner_session_id)?;
            tx.commit().map_err(|e| format!("commit claim_next noop: {e}"))?;
            return Ok(VerifierPoolDecision {
                action: String::from("empty"),
                job_id: String::new(),
                source_id: String::new(),
                child_session_id: String::new(),
                notes: String::new(),
                queue_position: 0,
                active_count: active_cnt,
                queued_count: queued_cnt,
                owner_has_queued,
                effective_limit: lim,
                claimed: None,
                message: String::new(),
            });
        };

        let now = now_iso8601();
        tx.execute("DELETE FROM verifier_pool_queue WHERE seq = ?1", params![seq])
            .map_err(|e| format!("delete claimed queue row: {e}"))?;
        tx.execute(
            "INSERT INTO verifier_pool_active (root_session_id, job_id, source_id, owner_session_id, child_session_id, started_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                root_session_id,
                entry.job_id,
                entry.source_id,
                entry.owner_session_id,
                entry.child_session_id,
                now
            ],
        )
        .map_err(|e| format!("promote claimed job to active: {e}"))?;
        let _ = tx.execute(
            "UPDATE sources SET verification_status = 'verifying', updated_at = ?3 WHERE corpus_key = ?1 AND id = ?2",
            params![corpus_key, entry.source_id, now],
        );
        let owner_has_queued = Self::owner_has_queued_tx(&tx, root_session_id, owner_session_id)?;
        Self::bump_pool_meta(&tx, root_session_id, None)?;
        tx.commit().map_err(|e| format!("commit claim_next: {e}"))?;

        Ok(VerifierPoolDecision {
            action: String::from("launch"),
            job_id: entry.job_id.clone(),
            source_id: entry.source_id.clone(),
            child_session_id: entry.child_session_id.clone(),
            notes: entry.notes.clone(),
            queue_position: 0,
            active_count: active_cnt + 1,
            queued_count: queued_cnt.saturating_sub(1),
            owner_has_queued,
            effective_limit: lim,
            claimed: Some(entry),
            message: String::from("claimed queued verifier job"),
        })
    }

    fn verifier_pool_release(
        &self,
        root_session_id: &str,
        job_id: &str,
    ) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin pool release: {e}"))?;
        tx.execute(
            "DELETE FROM verifier_pool_active WHERE root_session_id = ?1 AND job_id = ?2",
            params![root_session_id, job_id],
        )
        .map_err(|e| format!("delete pool active: {e}"))?;
        tx.execute(
            "DELETE FROM verifier_pool_queue WHERE root_session_id = ?1 AND job_id = ?2",
            params![root_session_id, job_id],
        )
        .map_err(|e| format!("delete pool queue: {e}"))?;
        Self::bump_pool_meta(&tx, root_session_id, None)?;
        let lim = Self::pool_effective_limit(&tx, root_session_id, -1)?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        tx.commit().map_err(|e| format!("commit pool release: {e}"))?;
        Ok(VerifierPoolDecision {
            action: String::from("ok"),
            job_id: job_id.into(),
            source_id: String::new(),
            child_session_id: String::new(),
            notes: String::new(),
            queue_position: 0,
            active_count: active_cnt,
            queued_count: queued_cnt,
            owner_has_queued: queued_cnt > 0,
            effective_limit: lim,
            claimed: None,
            message: String::from("released"),
        })
    }

    fn verifier_pool_reconcile(
        &self,
        root_session_id: &str,
        owner_session_id: &str,
        live_job_ids: &[String],
    ) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin pool reconcile: {e}"))?;
        let live: BTreeSet<&str> = live_job_ids.iter().map(String::as_str).collect();
        let mut active_rows = Vec::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT job_id FROM verifier_pool_active WHERE root_session_id = ?1 AND owner_session_id = ?2",
                )
                .map_err(|e| format!("prepare reconcile active: {e}"))?;
            for r in stmt
                .query_map(params![root_session_id, owner_session_id], |r| {
                    r.get::<_, String>(0)
                })
                .map_err(|e| format!("query reconcile active: {e}"))?
            {
                active_rows.push(r.map_err(|e| format!("read reconcile active: {e}"))?);
            }
        }
        for jid in active_rows {
            if !live.contains(jid.as_str()) {
                tx.execute(
                    "DELETE FROM verifier_pool_active WHERE root_session_id = ?1 AND job_id = ?2",
                    params![root_session_id, jid],
                )
                .map_err(|e| format!("prune dead active job: {e}"))?;
            }
        }
        let mut queue_rows = Vec::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT job_id FROM verifier_pool_queue WHERE root_session_id = ?1 AND owner_session_id = ?2",
                )
                .map_err(|e| format!("prepare reconcile queue: {e}"))?;
            for r in stmt
                .query_map(params![root_session_id, owner_session_id], |r| {
                    r.get::<_, String>(0)
                })
                .map_err(|e| format!("query reconcile queue: {e}"))?
            {
                queue_rows.push(r.map_err(|e| format!("read reconcile queue: {e}"))?);
            }
        }
        for jid in queue_rows {
            if !live.contains(jid.as_str()) {
                tx.execute(
                    "DELETE FROM verifier_pool_queue WHERE root_session_id = ?1 AND job_id = ?2",
                    params![root_session_id, jid],
                )
                .map_err(|e| format!("prune dead queued job: {e}"))?;
            }
        }
        Self::bump_pool_meta(&tx, root_session_id, None)?;
        let lim = Self::pool_effective_limit(&tx, root_session_id, -1)?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        let owner_has_queued = Self::owner_has_queued_tx(&tx, root_session_id, owner_session_id)?;
        tx.commit().map_err(|e| format!("commit reconcile: {e}"))?;
        Ok(VerifierPoolDecision {
            action: String::from("ok"),
            job_id: String::new(),
            source_id: String::new(),
            child_session_id: String::new(),
            notes: String::new(),
            queue_position: 0,
            active_count: active_cnt,
            queued_count: queued_cnt,
            owner_has_queued,
            effective_limit: lim,
            claimed: None,
            message: String::from("reconciled"),
        })
    }

    fn verifier_pool_status(&self, root_session_id: &str) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .map_err(|e| format!("begin pool status: {e}"))?;
        let lim = Self::pool_effective_limit(&tx, root_session_id, -1)?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        Ok(VerifierPoolDecision {
            action: String::from("ok"),
            job_id: String::new(),
            source_id: String::new(),
            child_session_id: String::new(),
            notes: String::new(),
            queue_position: 0,
            active_count: active_cnt,
            queued_count: queued_cnt,
            owner_has_queued: queued_cnt > 0,
            effective_limit: lim,
            claimed: None,
            message: format!("active={active_cnt}, queued={queued_cnt}, limit={lim}"),
        })
    }

    fn verifier_pool_set_limit(
        &self,
        root_session_id: &str,
        limit: i64,
    ) -> Result<VerifierPoolDecision, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin pool set_limit: {e}"))?;
        let clean = limit.clamp(0, 64);
        Self::bump_pool_meta(&tx, root_session_id, Some(clean))?;
        let (active_cnt, queued_cnt) = Self::pool_counts(&tx, root_session_id)?;
        tx.commit().map_err(|e| format!("commit pool set_limit: {e}"))?;
        Ok(VerifierPoolDecision {
            action: String::from("ok"),
            job_id: String::new(),
            source_id: String::new(),
            child_session_id: String::new(),
            notes: String::new(),
            queue_position: 0,
            active_count: active_cnt,
            queued_count: queued_cnt,
            owner_has_queued: queued_cnt > 0,
            effective_limit: clean,
            claimed: None,
            message: format!("limit set to {clean}"),
        })
    }

    fn resolve_binding(&self, root_session_id: &str) -> Result<Option<BindingRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        conn.query_row(
            "SELECT root_session_id, mode, corpus_key, updated_at FROM bindings WHERE root_session_id = ?1",
            params![root_session_id],
            |r| {
                Ok(BindingRecord {
                    root_session_id: r.get(0)?,
                    mode: r.get(1)?,
                    corpus_key: r.get(2)?,
                    updated_at: r.get(3)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("resolve binding: {e}"))
    }

    fn write_binding(
        &self,
        root_session_id: &str,
        mode: &str,
        corpus_key: &str,
    ) -> Result<BindingRecord, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let now = now_iso8601();
        conn.execute(
            "INSERT INTO bindings (root_session_id, mode, corpus_key, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(root_session_id) DO UPDATE SET mode = ?2, corpus_key = ?3, updated_at = ?4",
            params![root_session_id, mode, corpus_key, now],
        )
        .map_err(|e| format!("write binding: {e}"))?;
        Ok(BindingRecord {
            root_session_id: root_session_id.into(),
            mode: mode.into(),
            corpus_key: corpus_key.into(),
            updated_at: now,
        })
    }

    fn write_transcript(
        &self,
        session_id: &str,
        text: &str,
        sha256: &str,
        seq: i64,
    ) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let now = now_iso8601();
        conn.execute(
            "INSERT INTO transcripts (session_id, text, sha256, seq, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(session_id) DO UPDATE SET text = ?2, sha256 = ?3, seq = ?4, updated_at = ?5
             WHERE excluded.seq >= transcripts.seq",
            params![session_id, text, sha256, seq, now],
        )
        .map_err(|e| format!("write transcript: {e}"))?;
        Ok(())
    }

    fn read_transcript(&self, session_id: &str) -> Result<Option<String>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        conn.query_row(
            "SELECT text FROM transcripts WHERE session_id = ?1",
            params![session_id],
            |r| r.get(0),
        )
        .optional()
        .map_err(|e| format!("read transcript: {e}"))
    }

    fn create_scan_plan(
        &self,
        plan: &ScanPlanRecord,
        source_ids: &[String],
    ) -> Result<(), String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin create_scan_plan: {e}"))?;
        let schema_str = serde_json::to_string(&plan.schema_json).unwrap_or_else(|_| "{}".into());
        let mut dedup_sids = Vec::with_capacity(source_ids.len());
        let mut seen_sids = BTreeSet::new();
        for sid in source_ids {
            if seen_sids.insert(sid.clone()) {
                dedup_sids.push(sid.clone());
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO scan_plans (plan_id, corpus_key, prompt, schema_json, filter_field, tag_matches, save_fields, field_prefix, status, total_items, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                plan.plan_id,
                plan.corpus_key,
                plan.prompt,
                schema_str,
                plan.filter_field,
                plan.tag_matches,
                i64::from(plan.save_fields),
                plan.field_prefix,
                plan.status,
                dedup_sids.len() as i64,
                plan.created_at,
            ],
        )
        .map_err(|e| format!("insert scan_plan: {e}"))?;
        tx.execute(
            "DELETE FROM scan_items WHERE plan_id = ?1",
            params![plan.plan_id],
        )
        .map_err(|e| format!("clear scan_items: {e}"))?;
        for (pos, sid) in dedup_sids.iter().enumerate() {
            tx.execute(
                "INSERT INTO scan_items (plan_id, position, source_id, status) VALUES (?1, ?2, ?3, 'pending')",
                params![plan.plan_id, pos as i64, sid],
            )
            .map_err(|e| format!("insert scan_item: {e}"))?;
        }
        tx.commit().map_err(|e| format!("commit create_scan_plan: {e}"))?;
        Ok(())
    }

    fn get_scan_plan(&self, plan_id: &str) -> Result<Option<ScanPlanRecord>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        conn.query_row(
            "SELECT plan_id, corpus_key, prompt, schema_json, filter_field, tag_matches, save_fields, field_prefix, status, total_items, created_at
             FROM scan_plans WHERE plan_id = ?1",
            params![plan_id],
            |r| {
                let s_raw: String = r.get(3)?;
                Ok(ScanPlanRecord {
                    plan_id: r.get(0)?,
                    corpus_key: r.get(1)?,
                    prompt: r.get(2)?,
                    schema_json: serde_json::from_str(&s_raw).unwrap_or(Value::Null),
                    filter_field: r.get(4)?,
                    tag_matches: r.get(5)?,
                    save_fields: r.get::<_, i64>(6)? != 0,
                    field_prefix: r.get(7)?,
                    status: r.get(8)?,
                    total_items: r.get::<_, i64>(9)?.max(0) as usize,
                    created_at: r.get(10)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("get_scan_plan: {e}"))
    }

    fn fetch_pending_scan_source_ids(
        &self,
        plan_id: &str,
        limit: usize,
    ) -> Result<Vec<String>, String> {
        let mut conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| format!("begin fetch_pending_scan: {e}"))?;
        let mut sids = Vec::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT source_id FROM scan_items WHERE plan_id = ?1 AND status = 'pending' ORDER BY position ASC LIMIT ?2",
                )
                .map_err(|e| format!("prepare pending scan items: {e}"))?;
            for r in stmt
                .query_map(params![plan_id, limit.max(1) as i64], |r| {
                    r.get::<_, String>(0)
                })
                .map_err(|e| format!("query pending scan items: {e}"))?
            {
                sids.push(r.map_err(|e| format!("read pending scan item: {e}"))?);
            }
        }
        for sid in &sids {
            tx.execute(
                "UPDATE scan_items SET status = 'dispatched' WHERE plan_id = ?1 AND source_id = ?2",
                params![plan_id, sid],
            )
            .map_err(|e| format!("mark scan item dispatched: {e}"))?;
        }
        tx.commit().map_err(|e| format!("commit fetch_pending_scan: {e}"))?;
        Ok(sids)
    }

    fn record_scan_item_result(
        &self,
        plan_id: &str,
        row: &ScanItemResultRow,
    ) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let data_json = serde_json::to_string(&row.data).unwrap_or_else(|_| "{}".into());
        conn.execute(
            "UPDATE scan_items SET status = 'done', result_ok = ?3, data_json = ?4, error = ?5
             WHERE plan_id = ?1 AND source_id = ?2",
            params![plan_id, row.source_id, i64::from(row.ok), data_json, row.error],
        )
        .map_err(|e| format!("record scan item result: {e}"))?;
        Ok(())
    }

    fn list_scan_results(&self, plan_id: &str) -> Result<Vec<ScanItemResultRow>, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let mut stmt = conn
            .prepare(
                "SELECT si.source_id, COALESCE(s.title, ''), si.result_ok, si.data_json, si.error
                 FROM scan_items si
                 JOIN scan_plans sp ON sp.plan_id = si.plan_id
                 LEFT JOIN sources s ON s.corpus_key = sp.corpus_key AND s.id = si.source_id
                 WHERE si.plan_id = ?1 AND si.status = 'done'
                 ORDER BY si.position ASC",
            )
            .map_err(|e| format!("prepare list_scan_results: {e}"))?;
        let mut out = Vec::new();
        for r in stmt
            .query_map(params![plan_id], |r| {
                let dj: String = r.get(3)?;
                Ok(ScanItemResultRow {
                    source_id: r.get(0)?,
                    title: r.get(1)?,
                    ok: r.get::<_, i64>(2)? != 0,
                    data: serde_json::from_str(&dj).unwrap_or_default(),
                    error: r.get(4)?,
                })
            })
            .map_err(|e| format!("query list_scan_results: {e}"))?
        {
            out.push(r.map_err(|e| format!("read scan result: {e}"))?);
        }
        Ok(out)
    }

    fn set_scan_plan_status(&self, plan_id: &str, status: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        conn.execute(
            "UPDATE scan_plans SET status = ?2 WHERE plan_id = ?1",
            params![plan_id, status],
        )
        .map_err(|e| format!("set scan_plan status: {e}"))?;
        Ok(())
    }

    fn is_legacy_migrated(&self, marker_key: &str) -> Result<bool, String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM legacy_migrations WHERE marker_key = ?1",
                params![marker_key],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| format!("check legacy_migrations: {e}"))?;
        Ok(found.is_some())
    }

    fn mark_legacy_migrated(&self, marker_key: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|_| String::from("db mutex poisoned"))?;
        let now = now_iso8601();
        conn.execute(
            "INSERT OR REPLACE INTO legacy_migrations (marker_key, migrated_at) VALUES (?1, ?2)",
            params![marker_key, now],
        )
        .map_err(|e| format!("mark legacy_migrated: {e}"))?;
        Ok(())
    }
}

/// Imports a portable JSONL bundle produced by `export_jsonl_bundle` into `target_corpus_key`.
pub fn import_jsonl_bundle(
    store: &dyn CorpusStore,
    target_corpus_key: &str,
    bundle_path: &Path,
) -> Result<(usize, usize, usize), String> {
    let f = File::open(bundle_path)
        .map_err(|e| format!("open bundle '{}': {e}", bundle_path.display()))?;
    let reader = BufReader::new(f);
    store.ensure_corpus(target_corpus_key)?;
    let mut src_count = 0usize;
    let mut span_count = 0usize;
    let mut note_count = 0usize;
    let mut id_map: BTreeMap<String, String> = BTreeMap::new();
    let mut art_id_map: BTreeMap<String, String> = BTreeMap::new();

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("read bundle line: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("parse bundle line: {e}"))?;
        let rtype = val.get("record_type").and_then(Value::as_str).unwrap_or("");
        let data = val.get("data").cloned().unwrap_or(Value::Null);
        match rtype {
            "source" => {
                let mut src: SourceRecord =
                    serde_json::from_value(data).map_err(|e| format!("decode source: {e}"))?;
                let old_id = src.id.clone();
                let arxiv = extract_source_arxiv_id(&src);
                if let Some(dup) = store.find_duplicate_source(
                    target_corpus_key,
                    &src.doi,
                    arxiv.as_deref(),
                    &src.title,
                )? {
                    id_map.insert(old_id, dup.id);
                } else {
                    src.id.clear();
                    src.last_reader_session_id.clear();
                    src.last_reader_text_sha256.clear();
                    src.last_reader_buffer.clear();
                    store.insert_source(target_corpus_key, &mut src)?;
                    id_map.insert(old_id, src.id);
                    src_count += 1;
                }
            }
            "span" => {
                let mut sp: SpanRecord =
                    serde_json::from_value(data).map_err(|e| format!("decode span: {e}"))?;
                if let Some(mapped) = id_map.get(&sp.source_id) {
                    sp.source_id = mapped.clone();
                    sp.id.clear();
                    store.insert_span(target_corpus_key, &mut sp)?;
                    span_count += 1;
                }
            }
            "note" => {
                let mut note: ResearchNoteRecord =
                    serde_json::from_value(data).map_err(|e| format!("decode note: {e}"))?;
                note.source_ids = note
                    .source_ids
                    .iter()
                    .filter_map(|sid| id_map.get(sid).cloned())
                    .collect();
                note.id.clear();
                store.insert_note(target_corpus_key, &mut note)?;
                note_count += 1;
            }
            "artifact" => {
                let mut art: ArtifactRecord =
                    serde_json::from_value(data).map_err(|e| format!("decode artifact: {e}"))?;
                let old_aid = art.id.clone();
                if let Some(mapped) = id_map.get(&art.source_id) {
                    art.source_id = mapped.clone();
                    if let Some(ref ext_from) = art.extracted_from_artifact_id {
                        art.extracted_from_artifact_id = art_id_map.get(ext_from).cloned();
                    }
                    art.id.clear();
                    store.insert_artifact(target_corpus_key, &mut art)?;
                    if !old_aid.is_empty() {
                        art_id_map.insert(old_aid, art.id);
                    }
                }
            }
            _ => {}
        }
    }
    Ok((src_count, span_count, note_count))
}

/// Helper to read a source's tracked fulltext or abstract text directly via `BlobStore`.
pub fn read_source_tracked_text(
    blobs: &Arc<dyn BlobStore>,
    src: &SourceRecord,
    kind: &str,
) -> Result<Option<String>, String> {
    if kind == "fulltext" {
        if src.fulltext_sha256.trim().is_empty() {
            return Ok(None);
        }
        blobs.get_text(&src.fulltext_sha256)
    } else {
        if !src.abstract_sha256.trim().is_empty()
            && let Some(t) = blobs.get_text(&src.abstract_sha256)?
        {
            return Ok(Some(t));
        }
        if !src.abstract_text.trim().is_empty() {
            return Ok(Some(src.abstract_text.clone()));
        }
        Ok(None)
    }
}

pub fn sort_sources_by_id(sources: &mut [SourceRecord]) {
    sources.sort_by(|a, b| source_id_sort_key(&a.id).cmp(&source_id_sort_key(&b.id)));
}

#[allow(dead_code)]
fn _unused_active_verifier_marker(_: ActiveVerifierEntry) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_queries_support_ensure_item_id_spans_sort_and_escaped_like() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.db"), "test", "wal").unwrap();
        let ck = "test-corpus";
        store.ensure_corpus(ck).unwrap();

        for i in 1..=6 {
            let mut src = SourceRecord::default();
            src.id = format!("src_{i:02}");
            src.title = if i == 5 {
                String::from("100% literal_underscore paper")
            } else {
                format!("Paper number {i}")
            };
            src.year = Some(2020 + i);
            store.insert_source(ck, &mut src).unwrap();
        }
        for i in 1..=4 {
            let mut sp = SpanRecord::default();
            sp.source_id = if i <= 3 {
                String::from("src_02")
            } else {
                String::from("src_05")
            };
            sp.quote = format!("Span quote {i}");
            store.insert_span(ck, &mut sp).unwrap();
        }
        for i in 1..=4 {
            let mut note = ResearchNoteRecord::default();
            note.body = format!("Note body {i}");
            store.insert_note(ck, &mut note).unwrap();
        }

        // Sort sources by `spans` + `ensure_item_id` past page 1 must succeed and include `src_05`
        let page = store
            .query_sources_page(
                ck,
                &PanelPageQuery {
                    offset: 0,
                    limit: 2,
                    sort_col: String::from("spans"),
                    sort_dir: String::from("desc"),
                    query: String::new(),
                    pinned_only: false,
                    ensure_item_id: Some(String::from("src_05")),
                },
            )
            .unwrap();
        assert!(page.items.iter().any(|r| r.id == "src_05"));

        // Literal `%` and `_` in filter must not act as wildcards matching every paper
        let lit_pct = store
            .query_sources_page(
                ck,
                &PanelPageQuery {
                    offset: 0,
                    limit: 20,
                    sort_col: String::from("id"),
                    sort_dir: String::from("asc"),
                    query: String::from("100%"),
                    pinned_only: false,
                    ensure_item_id: None,
                },
            )
            .unwrap();
        assert_eq!(lit_pct.total_matched, 1);
        assert_eq!(lit_pct.items[0].id, "src_05");

        let lit_us = store
            .query_sources_page(
                ck,
                &PanelPageQuery {
                    offset: 0,
                    limit: 20,
                    sort_col: String::from("id"),
                    sort_dir: String::from("asc"),
                    query: String::from("literal_underscore"),
                    pinned_only: false,
                    ensure_item_id: None,
                },
            )
            .unwrap();
        assert_eq!(lit_us.total_matched, 1);

        // Spans & notes pages also respect `ensure_item_id`
        let sp_page = store
            .query_spans_page(
                ck,
                &PanelPageQuery {
                    offset: 0,
                    limit: 2,
                    sort_col: String::from("id"),
                    sort_dir: String::from("asc"),
                    query: String::new(),
                    pinned_only: false,
                    ensure_item_id: Some(String::from("span_04")),
                },
            )
            .unwrap();
        assert!(sp_page.items.iter().any(|r| r.id == "span_04"));

        let note_page = store
            .query_notes_page(
                ck,
                &PanelPageQuery {
                    offset: 0,
                    limit: 2,
                    sort_col: String::from("id"),
                    sort_dir: String::from("asc"),
                    query: String::new(),
                    pinned_only: false,
                    ensure_item_id: Some(String::from("note_04")),
                },
            )
            .unwrap();
        assert!(note_page.items.iter().any(|r| r.id == "note_04"));
    }
}
