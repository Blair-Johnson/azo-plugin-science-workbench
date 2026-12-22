#![forbid(unsafe_code)]

//! Durable & ephemeral Sans-I/O state slices and shared constants for Science Workbench.

use std::collections::{BTreeMap, BTreeSet};

use azo_plugin_sdk::{
    JsonValue, UniqueId, json_i64, json_obj, json_str, json_u64, query_json, session_id,
    sessions::{ManagedRun, ManagedSessionLedger, RunStatus, SessionMetaCodec},
    state_get_json, state_put_json,
};

// --- Slice IDs ---
pub const SLICE_STATE: &str = "science_workbench.state";
pub const SLICE_JOBS: &str = "science_workbench.jobs";
pub const SLICE_RUNTIME: &str = "science_workbench.runtime";

// --- Custom Native Rust IPC Driver Effect IDs (3 cohesive effects) ---
pub const EFFECT_SCIENCE_STORE: &str = science_core::protocol::EFFECT_SCIENCE_STORE;
pub const EFFECT_SCIENCE_SEARCH: &str = science_core::protocol::EFFECT_SCIENCE_SEARCH;
pub const EFFECT_SCIENCE_FS: &str = science_core::protocol::EFFECT_SCIENCE_FS;

pub const ALL_CUSTOM_EFFECTS: &[&str] = &[
    EFFECT_SCIENCE_STORE,
    EFFECT_SCIENCE_SEARCH,
    EFFECT_SCIENCE_FS,
];

// --- Modes & Panels ---
pub const MODE_SCIENCE: &str = "science";
pub const MODE_VERIFIER: &str = "science-verifier";
pub const MODE_READER: &str = "science-reader";
pub const MODE_SUBAGENT: &str = "subagent";
pub const MODE_SUBAGENT_READONLY: &str = "subagent_readonly";

pub const PANEL_SOURCES_ID: &str = "science.sources";
pub const PANEL_CATALOG_ID: &str = "science.catalog";
pub const PARENT_TRANSCRIPT_BUFFER_ID: &str = "parent_transcript";
pub const CHANNEL_READER_REPORT: &str = "science_reader_report";
pub const CHANNEL_SCIENCE: &str = "science_workbench";
pub const PARAM_READER_SOURCE: &str = "science.reader_source";
pub const QUERY_ID_REQUIRED_RELOAD_TAGS: &str = "l1.session.required_reload_tags";
pub const TAG_SCIENCE_WORKBENCH_COORDINATOR: &str = "science_workbench.coordinator";
pub const TAG_SCIENCE_RLM_BRIDGE_COORDINATOR: &str = "science_rlm_bridge.coordinator";
pub const DIRECT_LAUNCH_INLINE_BYTES: usize = 600_000;
pub const MAX_TERMINAL_JOBS: usize = 25;

// --- Config Struct (mirrors science_core::model::ScienceConfig & config.yaml) ---

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScienceConfig {
    pub profile_verifier: String,
    pub profile_reader: String,
    pub profile_interactive_reader: String,
    pub profile_scanner: String,
    pub contact_email: String,
    pub pdf_text_command: String,
    pub ocr_command: String,
    pub local_tools_guidance: String,
    pub default_scope: String,
    pub max_batch_questions: i64,
    pub max_span_chars: i64,
    pub max_concurrent_verifiers: i64,
    pub max_concurrent_scanners: i64,
    pub tool_preview_chars: i64,
    pub max_reader_inline_chars: i64,
    pub blobs_track_binary_artifacts: bool,
    pub blobs_remote_backend: String,
    pub blobs_remote_root: String,
    pub blobs_push_command: String,
    pub blobs_pull_command: String,
    pub blobs_compress_text: bool,
    pub storage_journal_mode: String,
}

impl Default for ScienceConfig {
    fn default() -> Self {
        let core = science_core::model::ScienceConfig::default();
        Self {
            profile_verifier: core.profile_verifier,
            profile_reader: core.profile_reader,
            profile_interactive_reader: core.profile_interactive_reader,
            profile_scanner: core.profile_scanner,
            contact_email: core.contact_email,
            pdf_text_command: core.pdf_text_command,
            ocr_command: core.ocr_command,
            local_tools_guidance: core.local_tools_guidance,
            default_scope: core.default_scope,
            max_batch_questions: core.max_batch_questions,
            max_span_chars: core.max_span_chars,
            max_concurrent_verifiers: core.max_concurrent_verifiers,
            max_concurrent_scanners: core.max_concurrent_scanners,
            tool_preview_chars: core.tool_preview_chars,
            max_reader_inline_chars: core.max_reader_inline_chars,
            blobs_track_binary_artifacts: core.blobs.track_binary_artifacts,
            blobs_remote_backend: core.blobs.remote_backend,
            blobs_remote_root: core.blobs.remote_root,
            blobs_push_command: core.blobs.push_command,
            blobs_pull_command: core.blobs.pull_command,
            blobs_compress_text: core.blobs.compress_text,
            storage_journal_mode: core.storage.journal_mode,
        }
    }
}

impl ScienceConfig {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("profile_verifier", json_str(&self.profile_verifier)),
            ("profile_reader", json_str(&self.profile_reader)),
            (
                "profile_interactive_reader",
                json_str(&self.profile_interactive_reader),
            ),
            ("profile_scanner", json_str(&self.profile_scanner)),
            ("contact_email", json_str(&self.contact_email)),
            ("pdf_text_command", json_str(&self.pdf_text_command)),
            ("ocr_command", json_str(&self.ocr_command)),
            ("local_tools_guidance", json_str(&self.local_tools_guidance)),
            ("default_scope", json_str(&self.default_scope)),
            ("max_batch_questions", json_i64(self.max_batch_questions)),
            ("max_span_chars", json_i64(self.max_span_chars)),
            (
                "max_concurrent_verifiers",
                json_i64(self.max_concurrent_verifiers),
            ),
            (
                "max_concurrent_scanners",
                json_i64(self.max_concurrent_scanners),
            ),
            ("tool_preview_chars", json_i64(self.tool_preview_chars)),
            (
                "max_reader_inline_chars",
                json_i64(self.max_reader_inline_chars),
            ),
            (
                "blobs",
                json_obj([
                    (
                        "track_binary_artifacts",
                        JsonValue::Bool(self.blobs_track_binary_artifacts),
                    ),
                    ("remote_backend", json_str(&self.blobs_remote_backend)),
                    ("remote_root", json_str(&self.blobs_remote_root)),
                    ("push_command", json_str(&self.blobs_push_command)),
                    ("pull_command", json_str(&self.blobs_pull_command)),
                    (
                        "compress_text",
                        JsonValue::Bool(self.blobs_compress_text),
                    ),
                ]),
            ),
            (
                "storage",
                json_obj([("journal_mode", json_str(&self.storage_journal_mode))]),
            ),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Self {
        let mut cfg = Self::default();
        // Flat fields (`science_core::model::ScienceConfig` wire shape)
        if let Some(s) = v.get("profile_verifier").and_then(JsonValue::as_str) {
            cfg.profile_verifier = s.trim().to_string();
        }
        if let Some(s) = v.get("profile_reader").and_then(JsonValue::as_str) {
            cfg.profile_reader = s.trim().to_string();
        }
        if let Some(s) = v.get("profile_interactive_reader").and_then(JsonValue::as_str) {
            cfg.profile_interactive_reader = s.trim().to_string();
        }
        if let Some(s) = v.get("profile_scanner").and_then(JsonValue::as_str) {
            cfg.profile_scanner = s.trim().to_string();
        }
        if let Some(s) = v.get("contact_email").and_then(JsonValue::as_str) {
            cfg.contact_email = s.trim().to_string();
        }
        if let Some(s) = v.get("pdf_text_command").and_then(JsonValue::as_str) {
            cfg.pdf_text_command = s.trim().to_string();
        }
        if let Some(s) = v.get("ocr_command").and_then(JsonValue::as_str) {
            cfg.ocr_command = s.trim().to_string();
        }
        if let Some(s) = v.get("local_tools_guidance").and_then(JsonValue::as_str) {
            cfg.local_tools_guidance = s.trim().to_string();
        }
        if let Some(s) = v.get("default_scope").and_then(JsonValue::as_str) {
            cfg.default_scope = s.trim().to_string();
        }
        if let Some(n) = v.get("max_batch_questions").and_then(JsonValue::as_i64) {
            cfg.max_batch_questions = n.clamp(1, 64);
        }
        if let Some(n) = v.get("max_span_chars").and_then(JsonValue::as_i64) {
            cfg.max_span_chars = n.clamp(256, 100_000);
        }
        if let Some(n) = v.get("max_concurrent_verifiers").and_then(JsonValue::as_i64) {
            cfg.max_concurrent_verifiers = n.clamp(0, 64);
        }
        if let Some(n) = v.get("max_concurrent_scanners").and_then(JsonValue::as_i64) {
            cfg.max_concurrent_scanners = n.clamp(1, 64);
        }
        if let Some(n) = v.get("tool_preview_chars").and_then(JsonValue::as_i64)
            && n > 0
        {
            cfg.tool_preview_chars = n;
        }
        if let Some(n) = v.get("max_reader_inline_chars").and_then(JsonValue::as_i64)
            && n > 0
        {
            cfg.max_reader_inline_chars = n;
        }
        // Nested compatibility (`profiles`, `databases`, `local_tools`, `limits`, `blobs`, `storage`)
        if let Some(p) = v.get("profiles") {
            if let Some(s) = p.get("verifier").and_then(JsonValue::as_str) {
                cfg.profile_verifier = s.trim().to_string();
            }
            if let Some(s) = p.get("reader").and_then(JsonValue::as_str) {
                cfg.profile_reader = s.trim().to_string();
            }
            if let Some(s) = p.get("interactive_reader").and_then(JsonValue::as_str) {
                cfg.profile_interactive_reader = s.trim().to_string();
            }
            if let Some(s) = p.get("scanner").and_then(JsonValue::as_str) {
                cfg.profile_scanner = s.trim().to_string();
            }
        }
        if let Some(d) = v.get("databases")
            && let Some(s) = d.get("contact_email").and_then(JsonValue::as_str)
        {
            cfg.contact_email = s.trim().to_string();
        }
        if let Some(lt) = v.get("local_tools") {
            if let Some(s) = lt.get("pdf_text_command").and_then(JsonValue::as_str) {
                cfg.pdf_text_command = s.trim().to_string();
            }
            if let Some(s) = lt.get("ocr_command").and_then(JsonValue::as_str) {
                cfg.ocr_command = s.trim().to_string();
            }
            if let Some(s) = lt.get("guidance").and_then(JsonValue::as_str) {
                cfg.local_tools_guidance = s.trim().to_string();
            }
        }
        if let Some(lim) = v.get("limits") {
            if let Some(n) = lim.get("max_batch_questions").and_then(JsonValue::as_i64) {
                cfg.max_batch_questions = n.clamp(1, 64);
            }
            if let Some(n) = lim.get("max_span_chars").and_then(JsonValue::as_i64) {
                cfg.max_span_chars = n.clamp(256, 100_000);
            }
            if let Some(n) = lim
                .get("max_concurrent_verifiers")
                .and_then(JsonValue::as_i64)
            {
                cfg.max_concurrent_verifiers = n.clamp(0, 64);
            }
            if let Some(n) = lim
                .get("max_concurrent_scanners")
                .and_then(JsonValue::as_i64)
            {
                cfg.max_concurrent_scanners = n.clamp(1, 64);
            }
            if let Some(n) = lim.get("tool_preview_chars").and_then(JsonValue::as_i64)
                && n > 0
            {
                cfg.tool_preview_chars = n;
            }
            if let Some(n) = lim
                .get("max_reader_inline_chars")
                .and_then(JsonValue::as_i64)
                && n > 0
            {
                cfg.max_reader_inline_chars = n;
            }
        }
        if let Some(bl) = v.get("blobs") {
            if let Some(b) = bl.get("track_binary_artifacts").and_then(JsonValue::as_bool) {
                cfg.blobs_track_binary_artifacts = b;
            }
            if let Some(s) = bl.get("remote_backend").and_then(JsonValue::as_str) {
                cfg.blobs_remote_backend = s.trim().to_string();
            }
            if let Some(s) = bl.get("remote_root").and_then(JsonValue::as_str) {
                cfg.blobs_remote_root = s.trim().to_string();
            }
            if let Some(s) = bl.get("push_command").and_then(JsonValue::as_str) {
                cfg.blobs_push_command = s.trim().to_string();
            }
            if let Some(s) = bl.get("pull_command").and_then(JsonValue::as_str) {
                cfg.blobs_pull_command = s.trim().to_string();
            }
            if let Some(b) = bl.get("compress_text").and_then(JsonValue::as_bool) {
                cfg.blobs_compress_text = b;
            }
        }
        if let Some(st) = v.get("storage")
            && let Some(s) = st.get("journal_mode").and_then(JsonValue::as_str)
        {
            cfg.storage_journal_mode = s.trim().to_string();
        }
        cfg
    }
}

// --- Durable Slice 1: `science_workbench.state` (`on_fork: "clone"`) ---

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CorpusStats {
    pub sources: u64,
    pub verified_sources: u64,
    pub verifying_sources: u64,
    pub fulltext_sources: u64,
    pub pinned_sources: u64,
    pub spans: u64,
    pub supported_spans: u64,
    pub disputed_spans: u64,
    pub stale_spans: u64,
    pub notes: u64,
}

impl CorpusStats {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("sources", json_u64(self.sources)),
            ("verified_sources", json_u64(self.verified_sources)),
            ("verifying_sources", json_u64(self.verifying_sources)),
            ("fulltext_sources", json_u64(self.fulltext_sources)),
            ("pinned_sources", json_u64(self.pinned_sources)),
            ("spans", json_u64(self.spans)),
            ("supported_spans", json_u64(self.supported_spans)),
            ("disputed_spans", json_u64(self.disputed_spans)),
            ("stale_spans", json_u64(self.stale_spans)),
            ("notes", json_u64(self.notes)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Self {
        Self {
            sources: v.get("sources").and_then(JsonValue::as_u64).unwrap_or(0),
            verified_sources: v
                .get("verified_sources")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            verifying_sources: v
                .get("verifying_sources")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            fulltext_sources: v
                .get("fulltext_sources")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            pinned_sources: v
                .get("pinned_sources")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            spans: v.get("spans").and_then(JsonValue::as_u64).unwrap_or(0),
            supported_spans: v
                .get("supported_spans")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            disputed_spans: v
                .get("disputed_spans")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            stale_spans: v
                .get("stale_spans")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            notes: v.get("notes").and_then(JsonValue::as_u64).unwrap_or(0),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LastReaderRecord {
    pub session_id: String,
    pub text_sha256: String,
    pub buffer_kind: String,
    pub contract_seq: u64,
}

impl LastReaderRecord {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("session_id", json_str(&self.session_id)),
            ("text_sha256", json_str(&self.text_sha256)),
            ("buffer_kind", json_str(&self.buffer_kind)),
            ("contract_seq", json_u64(self.contract_seq.max(1))),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let sid = v.get("session_id")?.as_str()?.to_string();
        Some(Self {
            session_id: sid,
            text_sha256: v
                .get("text_sha256")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string(),
            buffer_kind: v
                .get("buffer_kind")
                .and_then(JsonValue::as_str)
                .unwrap_or("fulltext")
                .to_string(),
            contract_seq: v
                .get("contract_seq")
                .and_then(JsonValue::as_u64)
                .unwrap_or(1)
                .max(1),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkbenchState {
    pub corpus_key: String,
    pub active_view: String,
    pub last_docked_view: String,
    pub active_sources_tab: String,
    pub active_catalog_tab: String,
    pub job_seq: u64,
    pub cas_version: u64,
    pub source_ids: Vec<String>,
    pub span_ids: Vec<String>,
    pub note_ids: Vec<String>,
    pub id_lists_complete: bool,
    pub max_source_num: u64,
    pub max_span_num: u64,
    pub max_note_num: u64,
    pub stats: CorpusStats,
    pub last_reader_by_source: BTreeMap<String, LastReaderRecord>,
}

impl Default for WorkbenchState {
    fn default() -> Self {
        Self {
            corpus_key: String::new(),
            active_view: String::from("split"),
            last_docked_view: String::from("split"),
            active_sources_tab: String::from("sources"),
            active_catalog_tab: String::from("all"),
            job_seq: 0,
            cas_version: 0,
            source_ids: Vec::new(),
            span_ids: Vec::new(),
            note_ids: Vec::new(),
            id_lists_complete: true,
            max_source_num: 0,
            max_span_num: 0,
            max_note_num: 0,
            stats: CorpusStats::default(),
            last_reader_by_source: BTreeMap::new(),
        }
    }
}

impl WorkbenchState {
    pub fn load() -> Self {
        state_get_json(SLICE_STATE)
            .map(|v| Self::from_json(&v))
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let _ = state_put_json(SLICE_STATE, &self.to_json());
    }

    pub fn effective_corpus_key(&self) -> String {
        if !self.corpus_key.trim().is_empty() {
            return self.corpus_key.trim().to_string();
        }
        if let Some(sid) = session_id()
            && !sid.trim().is_empty()
        {
            return sid;
        }
        String::from("default")
    }

    /// Apply a driver `summary` object; returns `true` iff registered citation ID sets changed.
    pub fn apply_summary(&mut self, summary: &JsonValue) -> bool {
        if let Some(ck) = summary.get("corpus_key").and_then(JsonValue::as_str)
            && !ck.trim().is_empty()
            && self.corpus_key.trim().is_empty()
        {
            self.corpus_key = ck.trim().to_string();
        }
        if let Some(v) = summary.get("cas_version").and_then(JsonValue::as_u64) {
            self.cas_version = v;
        }
        if let Some(st) = summary.get("stats") {
            self.stats = CorpusStats::from_json(st);
        }
        let new_src = str_vec_from_field(summary, "source_ids");
        let new_span = str_vec_from_field(summary, "span_ids");
        let new_note = str_vec_from_field(summary, "note_ids");
        let max_src = summary
            .get("max_source_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let max_sp = summary
            .get("max_span_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let max_nt = summary
            .get("max_note_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        // When corpus exceeds 2,000 sources, driver omits full ID arrays (`source_ids: []`)
        // and provides `max_*_num` so citation auto-linking stays O(1) without losing links.
        let complete = !(new_src.is_empty() && (max_src > 0 || self.stats.sources > 0));
        let changed = new_src != self.source_ids
            || new_span != self.span_ids
            || new_note != self.note_ids
            || complete != self.id_lists_complete
            || max_src != self.max_source_num
            || max_sp != self.max_span_num
            || max_nt != self.max_note_num;
        self.source_ids = new_src;
        self.span_ids = new_span;
        self.note_ids = new_note;
        self.id_lists_complete = complete;
        self.max_source_num = max_src;
        self.max_span_num = max_sp;
        self.max_note_num = max_nt;
        changed
    }

    pub fn to_json(&self) -> JsonValue {
        let mut readers = BTreeMap::new();
        for (k, v) in &self.last_reader_by_source {
            readers.insert(k.clone(), v.to_json());
        }
        json_obj([
            ("corpus_key", json_str(&self.corpus_key)),
            ("active_view", json_str(&self.active_view)),
            ("last_docked_view", json_str(&self.last_docked_view)),
            ("active_sources_tab", json_str(&self.active_sources_tab)),
            ("active_catalog_tab", json_str(&self.active_catalog_tab)),
            ("job_seq", json_u64(self.job_seq)),
            ("cas_version", json_u64(self.cas_version)),
            (
                "source_ids",
                JsonValue::Array(self.source_ids.iter().map(json_str).collect()),
            ),
            (
                "span_ids",
                JsonValue::Array(self.span_ids.iter().map(json_str).collect()),
            ),
            (
                "note_ids",
                JsonValue::Array(self.note_ids.iter().map(json_str).collect()),
            ),
            ("id_lists_complete", JsonValue::Bool(self.id_lists_complete)),
            ("max_source_num", json_u64(self.max_source_num)),
            ("max_span_num", json_u64(self.max_span_num)),
            ("max_note_num", json_u64(self.max_note_num)),
            ("stats", self.stats.to_json()),
            ("last_reader_by_source", JsonValue::Object(readers)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Self {
        let mut st = Self::default();
        if let Some(s) = v.get("corpus_key").and_then(JsonValue::as_str) {
            st.corpus_key = s.to_string();
        }
        if let Some(s) = v.get("active_view").and_then(JsonValue::as_str) {
            st.active_view = s.to_string();
        }
        if let Some(s) = v.get("last_docked_view").and_then(JsonValue::as_str) {
            st.last_docked_view = s.to_string();
        }
        if let Some(s) = v.get("active_sources_tab").and_then(JsonValue::as_str) {
            st.active_sources_tab = s.to_string();
        }
        if let Some(s) = v.get("active_catalog_tab").and_then(JsonValue::as_str) {
            st.active_catalog_tab = s.to_string();
        }
        st.job_seq = v.get("job_seq").and_then(JsonValue::as_u64).unwrap_or(0);
        st.cas_version = v
            .get("cas_version")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        st.source_ids = str_vec_from_field(v, "source_ids");
        st.span_ids = str_vec_from_field(v, "span_ids");
        st.note_ids = str_vec_from_field(v, "note_ids");
        st.id_lists_complete = v
            .get("id_lists_complete")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        st.max_source_num = v
            .get("max_source_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        st.max_span_num = v
            .get("max_span_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        st.max_note_num = v
            .get("max_note_num")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        if let Some(stats) = v.get("stats") {
            st.stats = CorpusStats::from_json(stats);
        }
        if let Some(obj) = v
            .get("last_reader_by_source")
            .and_then(JsonValue::as_object)
        {
            for (k, rv) in obj {
                if let Some(rec) = LastReaderRecord::from_json(rv) {
                    st.last_reader_by_source.insert(k.clone(), rec);
                }
            }
        }
        st
    }
}

// --- Durable Slice 2: `science_workbench.jobs` (`on_fork: "reset"`) ---

/// Typed durable metadata stored per owned `ms.session.run` worker inside
/// [`ManagedSessionLedger<WorkerMeta>`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkerMeta {
    pub job_type: String, // "verify" | "ask"
    pub source_id: String,
    pub source_label: String,
    pub notes: String,
    pub profile: String,
    pub buffer_kind: String,
    pub text_sha256: String,
    pub question_count: u64,
    pub is_resume: bool,
    pub contract_seq: u64,
    pub summary: String,
    pub created_seq: u64,
    pub finished_seq: Option<u64>,
}

impl SessionMetaCodec for WorkerMeta {
    fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("job_type".into(), json_str(&self.job_type));
        m.insert("source_id".into(), json_str(&self.source_id));
        m.insert("source_label".into(), json_str(&self.source_label));
        if !self.notes.is_empty() {
            m.insert("notes".into(), json_str(&self.notes));
        }
        if !self.profile.is_empty() {
            m.insert("profile".into(), json_str(&self.profile));
        }
        if !self.buffer_kind.is_empty() {
            m.insert("buffer_kind".into(), json_str(&self.buffer_kind));
        }
        if !self.text_sha256.is_empty() {
            m.insert("text_sha256".into(), json_str(&self.text_sha256));
        }
        if self.question_count > 0 {
            m.insert("question_count".into(), json_u64(self.question_count));
        }
        if self.is_resume {
            m.insert("is_resume".into(), JsonValue::Bool(true));
        }
        m.insert("contract_seq".into(), json_u64(self.contract_seq.max(1)));
        if !self.summary.is_empty() {
            m.insert("summary".into(), json_str(&self.summary));
        }
        m.insert("created_seq".into(), json_u64(self.created_seq));
        if let Some(fs) = self.finished_seq {
            m.insert("finished_seq".into(), json_u64(fs));
        }
        JsonValue::Object(m)
    }

    fn from_json(v: &JsonValue) -> Result<Self, String> {
        if matches!(v, JsonValue::Null) {
            return Ok(Self::default());
        }
        if v.as_object().is_none() {
            return Err(String::from("WorkerMeta must be a JSON object"));
        }
        Ok(Self {
            job_type: v
                .get("job_type")
                .and_then(JsonValue::as_str)
                .unwrap_or("verify")
                .to_string(),
            source_id: str_field(v, "source_id"),
            source_label: str_field(v, "source_label"),
            notes: str_field(v, "notes"),
            profile: str_field(v, "profile"),
            buffer_kind: str_field(v, "buffer_kind"),
            text_sha256: str_field(v, "text_sha256"),
            question_count: v
                .get("question_count")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            is_resume: v
                .get("is_resume")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
            contract_seq: v
                .get("contract_seq")
                .and_then(JsonValue::as_u64)
                .unwrap_or(1)
                .max(1),
            summary: str_field(v, "summary"),
            created_seq: v
                .get("created_seq")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
            finished_seq: v.get("finished_seq").and_then(JsonValue::as_u64),
        })
    }
}

/// Pre-launch verifier job waiting in the SQLite `verifier_pool` FIFO queue before
/// `ms.session.run` is submitted and tracked in [`WorkbenchJobsState::ledger`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueuedVerifierJob {
    pub job_id: String,
    pub source_id: String,
    pub source_label: String,
    pub child_session_id: String,
    pub notes: String,
    pub profile: String,
    pub summary: String,
    pub created_seq: u64,
}

impl QueuedVerifierJob {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("job_id".into(), json_str(&self.job_id));
        m.insert("source_id".into(), json_str(&self.source_id));
        m.insert("source_label".into(), json_str(&self.source_label));
        m.insert("child_session_id".into(), json_str(&self.child_session_id));
        if !self.notes.is_empty() {
            m.insert("notes".into(), json_str(&self.notes));
        }
        if !self.profile.is_empty() {
            m.insert("profile".into(), json_str(&self.profile));
        }
        if !self.summary.is_empty() {
            m.insert("summary".into(), json_str(&self.summary));
        }
        m.insert("created_seq".into(), json_u64(self.created_seq));
        JsonValue::Object(m)
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let job_id = v.get("job_id")?.as_str()?.to_string();
        let source_id = str_field(v, "source_id");
        let source_label = v
            .get("source_label")
            .and_then(JsonValue::as_str)
            .map(String::from)
            .unwrap_or_else(|| source_id.clone());
        Some(Self {
            job_id,
            source_id,
            source_label,
            child_session_id: str_field(v, "child_session_id"),
            notes: str_field(v, "notes"),
            profile: str_field(v, "profile"),
            summary: str_field(v, "summary"),
            created_seq: v
                .get("created_seq")
                .and_then(JsonValue::as_u64)
                .unwrap_or(0),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkbenchJobsState {
    pub ledger: ManagedSessionLedger<WorkerMeta>,
    pub queued_verifiers: BTreeMap<String, QueuedVerifierJob>,
    pub scan_plans: BTreeMap<String, JsonValue>,
    pub scan_seq: u64,
    pub pending_reader_reports: BTreeMap<String, String>,
}

impl WorkbenchJobsState {
    pub fn load() -> Self {
        state_get_json(SLICE_JOBS)
            .map(|v| Self::from_json(&v))
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let _ = state_put_json(SLICE_JOBS, &self.to_json());
    }

    pub fn prune_terminal_jobs(&mut self) {
        let mut terminal: Vec<(String, u64)> = self
            .ledger
            .runs()
            .iter()
            .filter(|(_, run)| run.status.is_terminal())
            .map(|(k, run)| (k.clone(), run.meta.finished_seq.unwrap_or(run.meta.created_seq)))
            .collect();
        if terminal.len() <= MAX_TERMINAL_JOBS {
            return;
        }
        terminal.sort_by_key(|(_, seq)| *seq);
        let remove_count = terminal.len() - MAX_TERMINAL_JOBS;
        let to_drop: BTreeSet<String> = terminal
            .into_iter()
            .take(remove_count)
            .map(|(jid, _)| jid)
            .collect();
        self.ledger
            .prune_terminal(|run| !to_drop.contains(&run.handle));
    }

    pub fn prune_scan_plans(&mut self, max_plans: usize) {
        if self.scan_plans.len() <= max_plans {
            return;
        }
        let mut keys: Vec<(String, u64)> = self
            .scan_plans
            .iter()
            .map(|(k, v)| {
                let seq = v.get("saved_seq").and_then(JsonValue::as_u64).unwrap_or(0);
                (k.clone(), seq)
            })
            .collect();
        keys.sort_by_key(|(_, seq)| *seq);
        let remove_count = keys.len().saturating_sub(max_plans);
        for (k, _) in keys.into_iter().take(remove_count) {
            self.scan_plans.remove(&k);
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut queued = BTreeMap::new();
        for (k, v) in &self.queued_verifiers {
            queued.insert(k.clone(), v.to_json());
        }
        let mut reports = BTreeMap::new();
        for (k, v) in &self.pending_reader_reports {
            reports.insert(k.clone(), json_str(v));
        }
        json_obj([
            ("ledger", self.ledger.to_json()),
            ("queued_verifiers", JsonValue::Object(queued)),
            ("scan_plans", JsonValue::Object(self.scan_plans.clone())),
            ("scan_seq", json_u64(self.scan_seq)),
            ("pending_reader_reports", JsonValue::Object(reports)),
        ])
    }

    /// Decodes `WorkbenchJobsState` from JSON, including backward-compatible migration of legacy
    /// `"active_jobs"` entries from pre-`ManagedSessionLedger` saved sessions.
    pub fn from_json(v: &JsonValue) -> Self {
        let mut st = Self::default();
        if let Some(lv) = v.get("ledger")
            && let Ok(ledger) = ManagedSessionLedger::from_json(lv)
        {
            st.ledger = ledger;
        }
        if let Some(obj) = v.get("queued_verifiers").and_then(JsonValue::as_object) {
            for (k, qv) in obj {
                if let Some(q) = QueuedVerifierJob::from_json(qv) {
                    st.queued_verifiers.insert(k.clone(), q);
                }
            }
        }
        // Backward-compatible migration of legacy `"active_jobs"` saved-session format.
        if let Some(obj) = v.get("active_jobs").and_then(JsonValue::as_object) {
            for (k, jv) in obj {
                migrate_legacy_active_job(k, jv, &mut st);
            }
        }
        if let Some(obj) = v.get("scan_plans").and_then(JsonValue::as_object) {
            st.scan_plans = obj.clone();
        }
        st.scan_seq = v.get("scan_seq").and_then(JsonValue::as_u64).unwrap_or(0);
        if let Some(obj) = v
            .get("pending_reader_reports")
            .and_then(JsonValue::as_object)
        {
            for (k, rv) in obj {
                if let Some(s) = rv.as_str() {
                    st.pending_reader_reports.insert(k.clone(), s.to_string());
                }
            }
        }
        st
    }
}

fn migrate_legacy_active_job(map_key: &str, jv: &JsonValue, st: &mut WorkbenchJobsState) {
    if jv.as_object().is_none() {
        return;
    }
    let job_id = jv
        .get("job_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(map_key)
        .to_string();
    if job_id.is_empty()
        || st.ledger.runs.contains_key(&job_id)
        || st.queued_verifiers.contains_key(&job_id)
    {
        return;
    }
    let job_type = jv
        .get("job_type")
        .and_then(JsonValue::as_str)
        .unwrap_or("verify")
        .to_string();
    // Interactive readers are detached peer sessions (`ms.session.spawn`), not managed runs.
    if matches!(job_type.as_str(), "interactive" | "interactive_reader") {
        return;
    }
    let source_id = str_field(jv, "source_id");
    let source_label = jv
        .get("source_label")
        .and_then(JsonValue::as_str)
        .map(String::from)
        .unwrap_or_else(|| source_id.clone());
    let child_session_id = str_field(jv, "child_session_id");
    let legacy_status = jv
        .get("status")
        .and_then(JsonValue::as_str)
        .unwrap_or("running");
    let active_op_id = jv
        .get("active_op_id")
        .and_then(JsonValue::as_str)
        .and_then(UniqueId::from_wire);
    let notes = str_field(jv, "notes");
    let profile = str_field(jv, "profile");
    let summary = str_field(jv, "summary");
    let created_seq = jv
        .get("created_seq")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);

    // Only pre-launch queued verifiers migrate into `queued_verifiers`.
    // Legacy `launching` verifiers (even with `active_op_id == None`) already acquired a
    // `verifier_pool` slot, so migrate them into `ledger` as `RunStatus::Running` (`op_id: None`)
    // so `SessionStarted(Restored)` -> `ledger.reconcile_with_ops` settles them to `Orphaned`,
    // releasing the SQLite slot and resetting source status to `unverified`.
    if job_type == "verify" && legacy_status == "queued" {
        st.queued_verifiers.insert(
            job_id.clone(),
            QueuedVerifierJob {
                job_id,
                source_id,
                source_label,
                child_session_id,
                notes,
                profile,
                summary,
                created_seq,
            },
        );
        return;
    }

    let status = match legacy_status {
        "running" | "launching" => RunStatus::Running,
        "cancelling" => RunStatus::Cancelling,
        "completed" => RunStatus::Completed,
        "exited" => RunStatus::Exited,
        "failed" => RunStatus::Failed,
        "cancelled" => RunStatus::Cancelled,
        "orphaned" => RunStatus::Orphaned,
        _ => RunStatus::Orphaned,
    };
    let error = str_field(jv, "error");
    let meta = WorkerMeta {
        job_type,
        source_id,
        source_label,
        notes,
        profile,
        buffer_kind: str_field(jv, "buffer_kind"),
        text_sha256: str_field(jv, "text_sha256"),
        question_count: jv
            .get("question_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        is_resume: jv
            .get("is_resume")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        contract_seq: jv
            .get("contract_seq")
            .and_then(JsonValue::as_u64)
            .unwrap_or(1)
            .max(1),
        summary,
        created_seq,
        finished_seq: jv.get("finished_seq").and_then(JsonValue::as_u64),
    };
    st.ledger.next_seq = st.ledger.next_seq.max(created_seq);
    st.ledger.runs.insert(
        job_id.clone(),
        ManagedRun {
            handle: job_id,
            session_id: child_session_id,
            placement: None,
            op_id: active_op_id,
            status,
            last_event_seq: 0,
            exit_reason: None,
            error: if error.is_empty() { None } else { Some(error) },
            persisted: false,
            meta,
        },
    );
}

// --- Ephemeral Slice 3: `science_workbench.runtime` (`durable: false`) ---

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingToolCall {
    pub batch_id: String,
    pub call_id: String,
    pub call_index: usize,
    pub tool_name: String,
    pub op_id: String,
    pub extra: JsonValue,
}

impl PendingToolCall {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("batch_id", json_str(&self.batch_id)),
            ("call_id", json_str(&self.call_id)),
            ("call_index", json_u64(self.call_index as u64)),
            ("tool_name", json_str(&self.tool_name)),
            ("op_id", json_str(&self.op_id)),
            ("extra", self.extra.clone()),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            batch_id: v.get("batch_id")?.as_str()?.to_string(),
            call_id: v.get("call_id")?.as_str()?.to_string(),
            call_index: v.get("call_index")?.as_u64()? as usize,
            tool_name: v.get("tool_name")?.as_str()?.to_string(),
            op_id: v.get("op_id")?.as_str()?.to_string(),
            extra: v.get("extra").cloned().unwrap_or(JsonValue::Null),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorkbenchRuntime {
    pub stopping: bool,
    pub stopping_mode: Option<String>,
    pub mode: String,
    pub root_session_id: String,
    pub is_rlm_bridge: bool,
    pub rlm_readonly: bool,
    pub rlm_binding_checked: bool,
    pub rlm_science_bound: bool,
    pub config_loaded: bool,
    pub config: ScienceConfig,
    pub config_path: String,
    pub config_warning: String,
    pub local_tools_guidance: String,
    /// Map of wire `op_id` -> JSON descriptor `{kind, ...}` for background/async ops.
    pub in_flight_ops: BTreeMap<String, JsonValue>,
    /// Active foreground tool calls keyed by `op_id` (or `call_id` for scanner).
    pub active_tool_calls: Vec<PendingToolCall>,
    /// Cached virtual buffer contents for `l3.buffers.specials.resolve`.
    pub virtual_buffers: BTreeMap<String, String>,
    /// Tool call IDs already refreshed via `cas_sync`/`query`/`transcript` before `view`/`grep`.
    pub synced_tool_calls: Vec<String>,
    /// Active `scan_abstracts` runs keyed by `run_key` (e.g. `scan_abstracts_1`).
    pub active_scans: BTreeMap<String, JsonValue>,
    /// Map of `l1.llm.start` wire `call_id` -> `[run_key, source_id]`.
    pub llm_call_to_scan: BTreeMap<String, JsonValue>,
    /// Active verifier queue drain timer `op_id`.
    pub verifier_drain_timer_op: Option<String>,
    /// Parent transcript mirror coalescing state.
    pub parent_transcript_sha: String,
    pub parent_transcript_seq: u64,
    pub parent_transcript_inflight_op: Option<String>,
    pub parent_transcript_inflight_sha: String,
    pub parent_transcript_dirty: bool,
    /// Reader-mode inline source hydration & live `parent_transcript` text.
    pub reader_hydrating: bool,
    pub reader_hydrated: bool,
    pub reader_hydrated_source_text: String,
    pub reader_hydrated_header: String,
    pub reader_interactive: bool,
    pub reader_parent_transcript_text: String,
    /// On-demand UI detail hydration tracking: `slot_id` -> last selected `item_id` / active `op_id`.
    pub last_selected_by_slot: BTreeMap<String, String>,
    pub detail_inflight_by_slot: BTreeMap<String, String>,
    /// Server-side list paging/filter/sort state keyed by list `widget_id`.
    pub widget_query: BTreeMap<String, String>,
    pub widget_sort_col: BTreeMap<String, String>,
    pub widget_sort_dir: BTreeMap<String, String>,
    pub widget_loaded_ids: BTreeMap<String, Vec<String>>,
    pub widget_has_more: BTreeMap<String, bool>,
    pub widget_page_inflight: BTreeMap<String, String>,
}

impl WorkbenchRuntime {
    pub fn load() -> Self {
        state_get_json(SLICE_RUNTIME)
            .map(|v| Self::from_json(&v))
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let _ = state_put_json(SLICE_RUNTIME, &self.to_json());
    }

    pub fn put_virtual_buffer(&mut self, id: &str, text: &str) {
        const MAX_CACHED_ITEM_VBUFS: usize = 24;
        self.virtual_buffers.insert(id.to_string(), text.to_string());
        let is_index = |k: &str| matches!(k, "science_sources" | "science_spans" | "science_notes");
        let item_keys: Vec<String> = self
            .virtual_buffers
            .keys()
            .filter(|k| !is_index(k) && k.as_str() != id)
            .cloned()
            .collect();
        if item_keys.len() >= MAX_CACHED_ITEM_VBUFS {
            let remove_n = item_keys.len() + 1 - MAX_CACHED_ITEM_VBUFS;
            for old_k in item_keys.into_iter().take(remove_n) {
                self.virtual_buffers.remove(&old_k);
            }
        }
    }

    pub fn tools_available(&self, write: bool) -> bool {
        if self.is_rlm_bridge {
            if !self.rlm_science_bound {
                return false;
            }
            if write && self.rlm_readonly {
                return false;
            }
            return true;
        }
        true
    }

    pub fn mark_tool_synced(&mut self, call_id: &str) {
        if self.synced_tool_calls.len() > 256 {
            self.synced_tool_calls.clear();
        }
        if !self.synced_tool_calls.iter().any(|s| s == call_id) {
            self.synced_tool_calls.push(call_id.to_string());
        }
    }

    pub fn is_tool_synced(&self, call_id: &str) -> bool {
        self.synced_tool_calls.iter().any(|s| s == call_id)
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("stopping".into(), JsonValue::Bool(self.stopping));
        if let Some(ref mode) = self.stopping_mode {
            m.insert("stopping_mode".into(), json_str(mode));
        }
        m.insert("mode".into(), json_str(&self.mode));
        m.insert("root_session_id".into(), json_str(&self.root_session_id));
        m.insert("is_rlm_bridge".into(), JsonValue::Bool(self.is_rlm_bridge));
        m.insert("rlm_readonly".into(), JsonValue::Bool(self.rlm_readonly));
        m.insert(
            "rlm_binding_checked".into(),
            JsonValue::Bool(self.rlm_binding_checked),
        );
        m.insert(
            "rlm_science_bound".into(),
            JsonValue::Bool(self.rlm_science_bound),
        );
        m.insert("config_loaded".into(), JsonValue::Bool(self.config_loaded));
        m.insert("config".into(), self.config.to_json());
        m.insert("config_path".into(), json_str(&self.config_path));
        m.insert("config_warning".into(), json_str(&self.config_warning));
        m.insert(
            "local_tools_guidance".into(),
            json_str(&self.local_tools_guidance),
        );
        m.insert(
            "in_flight_ops".into(),
            JsonValue::Object(self.in_flight_ops.clone()),
        );
        m.insert(
            "active_tool_calls".into(),
            JsonValue::Array(
                self.active_tool_calls
                    .iter()
                    .map(PendingToolCall::to_json)
                    .collect(),
            ),
        );
        let mut vbufs = BTreeMap::new();
        for (k, v) in &self.virtual_buffers {
            vbufs.insert(k.clone(), json_str(v));
        }
        m.insert("virtual_buffers".into(), JsonValue::Object(vbufs));
        m.insert(
            "synced_tool_calls".into(),
            JsonValue::Array(self.synced_tool_calls.iter().map(json_str).collect()),
        );
        m.insert(
            "active_scans".into(),
            JsonValue::Object(self.active_scans.clone()),
        );
        m.insert(
            "llm_call_to_scan".into(),
            JsonValue::Object(self.llm_call_to_scan.clone()),
        );
        if let Some(ref op) = self.verifier_drain_timer_op {
            m.insert("verifier_drain_timer_op".into(), json_str(op));
        }
        m.insert(
            "parent_transcript_sha".into(),
            json_str(&self.parent_transcript_sha),
        );
        m.insert(
            "parent_transcript_seq".into(),
            json_u64(self.parent_transcript_seq),
        );
        if let Some(ref op) = self.parent_transcript_inflight_op {
            m.insert("parent_transcript_inflight_op".into(), json_str(op));
        }
        m.insert(
            "parent_transcript_inflight_sha".into(),
            json_str(&self.parent_transcript_inflight_sha),
        );
        m.insert(
            "parent_transcript_dirty".into(),
            JsonValue::Bool(self.parent_transcript_dirty),
        );
        m.insert(
            "reader_hydrating".into(),
            JsonValue::Bool(self.reader_hydrating),
        );
        m.insert(
            "reader_hydrated".into(),
            JsonValue::Bool(self.reader_hydrated),
        );
        m.insert(
            "reader_hydrated_source_text".into(),
            json_str(&self.reader_hydrated_source_text),
        );
        m.insert(
            "reader_hydrated_header".into(),
            json_str(&self.reader_hydrated_header),
        );
        m.insert(
            "reader_interactive".into(),
            JsonValue::Bool(self.reader_interactive),
        );
        m.insert(
            "reader_parent_transcript_text".into(),
            json_str(&self.reader_parent_transcript_text),
        );
        let mut last_sel = BTreeMap::new();
        for (k, v) in &self.last_selected_by_slot {
            last_sel.insert(k.clone(), json_str(v));
        }
        m.insert("last_selected_by_slot".into(), JsonValue::Object(last_sel));
        let mut det_in = BTreeMap::new();
        for (k, v) in &self.detail_inflight_by_slot {
            det_in.insert(k.clone(), json_str(v));
        }
        m.insert("detail_inflight_by_slot".into(), JsonValue::Object(det_in));
        let mut wq = BTreeMap::new();
        for (k, v) in &self.widget_query {
            wq.insert(k.clone(), json_str(v));
        }
        m.insert("widget_query".into(), JsonValue::Object(wq));
        let mut wsc = BTreeMap::new();
        for (k, v) in &self.widget_sort_col {
            wsc.insert(k.clone(), json_str(v));
        }
        m.insert("widget_sort_col".into(), JsonValue::Object(wsc));
        let mut wsd = BTreeMap::new();
        for (k, v) in &self.widget_sort_dir {
            wsd.insert(k.clone(), json_str(v));
        }
        m.insert("widget_sort_dir".into(), JsonValue::Object(wsd));
        let mut wli = BTreeMap::new();
        for (k, v) in &self.widget_loaded_ids {
            wli.insert(k.clone(), JsonValue::Array(v.iter().map(json_str).collect()));
        }
        m.insert("widget_loaded_ids".into(), JsonValue::Object(wli));
        let mut whm = BTreeMap::new();
        for (k, v) in &self.widget_has_more {
            whm.insert(k.clone(), JsonValue::Bool(*v));
        }
        m.insert("widget_has_more".into(), JsonValue::Object(whm));
        let mut wpi = BTreeMap::new();
        for (k, v) in &self.widget_page_inflight {
            wpi.insert(k.clone(), json_str(v));
        }
        m.insert("widget_page_inflight".into(), JsonValue::Object(wpi));
        JsonValue::Object(m)
    }

    pub fn from_json(v: &JsonValue) -> Self {
        let mut rt = Self::default();
        rt.stopping = v.get("stopping").and_then(JsonValue::as_bool).unwrap_or(false);
        rt.stopping_mode = v
            .get("stopping_mode")
            .and_then(JsonValue::as_str)
            .map(String::from);
        rt.mode = str_field(v, "mode");
        rt.root_session_id = str_field(v, "root_session_id");
        rt.is_rlm_bridge = v
            .get("is_rlm_bridge")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.rlm_readonly = v
            .get("rlm_readonly")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.rlm_binding_checked = v
            .get("rlm_binding_checked")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.rlm_science_bound = v
            .get("rlm_science_bound")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.config_loaded = v
            .get("config_loaded")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        if let Some(cfg) = v.get("config") {
            rt.config = ScienceConfig::from_json(cfg);
        }
        rt.config_path = str_field(v, "config_path");
        rt.config_warning = str_field(v, "config_warning");
        rt.local_tools_guidance = str_field(v, "local_tools_guidance");
        if let Some(obj) = v.get("in_flight_ops").and_then(JsonValue::as_object) {
            rt.in_flight_ops = obj.clone();
        }
        if let Some(arr) = v.get("active_tool_calls").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(p) = PendingToolCall::from_json(item) {
                    rt.active_tool_calls.push(p);
                }
            }
        }
        if let Some(obj) = v.get("virtual_buffers").and_then(JsonValue::as_object) {
            for (k, bv) in obj {
                if let Some(s) = bv.as_str() {
                    rt.virtual_buffers.insert(k.clone(), s.to_string());
                }
            }
        }
        rt.synced_tool_calls = str_vec_from_field(v, "synced_tool_calls");
        if let Some(obj) = v.get("active_scans").and_then(JsonValue::as_object) {
            rt.active_scans = obj.clone();
        }
        if let Some(obj) = v.get("llm_call_to_scan").and_then(JsonValue::as_object) {
            rt.llm_call_to_scan = obj.clone();
        }
        rt.verifier_drain_timer_op = v
            .get("verifier_drain_timer_op")
            .and_then(JsonValue::as_str)
            .map(String::from);
        rt.parent_transcript_sha = str_field(v, "parent_transcript_sha");
        rt.parent_transcript_seq = v
            .get("parent_transcript_seq")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        rt.parent_transcript_inflight_op = v
            .get("parent_transcript_inflight_op")
            .and_then(JsonValue::as_str)
            .map(String::from);
        rt.parent_transcript_inflight_sha = str_field(v, "parent_transcript_inflight_sha");
        rt.parent_transcript_dirty = v
            .get("parent_transcript_dirty")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.reader_hydrating = v
            .get("reader_hydrating")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.reader_hydrated = v
            .get("reader_hydrated")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.reader_hydrated_source_text = str_field(v, "reader_hydrated_source_text");
        rt.reader_hydrated_header = str_field(v, "reader_hydrated_header");
        rt.reader_interactive = v
            .get("reader_interactive")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        rt.reader_parent_transcript_text = str_field(v, "reader_parent_transcript_text");
        if let Some(obj) = v.get("last_selected_by_slot").and_then(JsonValue::as_object) {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.last_selected_by_slot.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(obj) = v
            .get("detail_inflight_by_slot")
            .and_then(JsonValue::as_object)
        {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.detail_inflight_by_slot.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(obj) = v.get("widget_query").and_then(JsonValue::as_object) {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.widget_query.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(obj) = v.get("widget_sort_col").and_then(JsonValue::as_object) {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.widget_sort_col.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(obj) = v.get("widget_sort_dir").and_then(JsonValue::as_object) {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.widget_sort_dir.insert(k.clone(), s.to_string());
                }
            }
        }
        if let Some(obj) = v.get("widget_loaded_ids").and_then(JsonValue::as_object) {
            for (k, arr) in obj {
                if let Some(a) = arr.as_array() {
                    rt.widget_loaded_ids.insert(
                        k.clone(),
                        a.iter()
                            .filter_map(JsonValue::as_str)
                            .map(String::from)
                            .collect(),
                    );
                }
            }
        }
        if let Some(obj) = v.get("widget_has_more").and_then(JsonValue::as_object) {
            for (k, bv) in obj {
                if let Some(b) = bv.as_bool() {
                    rt.widget_has_more.insert(k.clone(), b);
                }
            }
        }
        if let Some(obj) = v.get("widget_page_inflight").and_then(JsonValue::as_object) {
            for (k, sv) in obj {
                if let Some(s) = sv.as_str() {
                    rt.widget_page_inflight.insert(k.clone(), s.to_string());
                }
            }
        }
        rt
    }
}

// --- Host Query Helpers ---

pub fn current_pipeline_id() -> String {
    if let Ok(meta) = query_json("ms.current_meta", &JsonValue::Null)
        && let Some(pid) = meta.get("pipeline_id").and_then(JsonValue::as_str)
        && !pid.trim().is_empty()
    {
        return pid.trim().to_ascii_lowercase();
    }
    String::from(MODE_SCIENCE)
}

pub fn current_session_cwd() -> String {
    if let Ok(info) = query_json("l3.cwd.resolve", &JsonValue::Null)
        && let Some(cwd) = info.get("cwd").and_then(JsonValue::as_str)
    {
        return cwd.to_string();
    }
    String::new()
}

pub fn str_field(v: &JsonValue, key: &str) -> String {
    v.get(key)
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string()
}

pub fn str_vec_from_field(v: &JsonValue, key: &str) -> Vec<String> {
    v.get(key)
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

pub fn validate_corpus_segment(raw: &str) -> Result<String, String> {
    science_core::normalize::validate_corpus_segment(raw, "corpus_key")
}

pub fn id_set(ids: &[String]) -> BTreeSet<String> {
    ids.iter().cloned().collect()
}

pub fn sha256_hex(data: &[u8]) -> String {
    science_core::normalize::sha256_hex(data)
}
