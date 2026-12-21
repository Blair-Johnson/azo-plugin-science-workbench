#![forbid(unsafe_code)]

//! Clean `ui:panels-v2` implementation for Science Workbench (`science.sources` & `science.catalog`).
//!
//! Uses `azo_plugin_sdk::ui` typed builders exclusively to compose the docked bottom workbench
//! (`science.sources`) and fullscreen catalog (`science.catalog`) out of the 7 `ui:panels-v2`
//! primitives (`box`, `text`, `markdown`, `list`, `tabs`, `detail`), plus sequenced `ui.effects`
//! (`l3.ui_panels.effect`) and `l3.frontend.ui_action` handling.

use std::collections::{BTreeMap, BTreeSet};

use azo_plugin_sdk::ui::{
    self, Action, ActionSpec, Effect, ListItem, Panel, Patch, SpanBuilder, TabItem, UiBox, UiList,
    UiMarkdown, UiTabs, UiText, stateful,
};
use azo_plugin_sdk::{
    JsonValue, UniqueId, cancel, json_i64, json_obj, json_str, json_u64, stringify_json,
    submit_json,
};

use crate::citations::{CitationTarget, expand_science_citations_for_target};
use crate::state::{
    CorpusStats, EFFECT_SCIENCE_STORE, PANEL_CATALOG_ID, PANEL_SOURCES_ID, WorkbenchJobsState,
    WorkbenchRuntime, WorkbenchState, current_session_cwd,
};

pub const PLUGIN_ID: &str = "science_workbench";
pub const VALID_SOURCES_TABS: &[&str] = &["sources", "claims", "notes"];
pub const VALID_CATALOG_TABS: &[&str] = &["all", "pinned", "claims", "bibtex"];

/// Named detail slots patched in-place via `ui::patch` on selection change (0 truncation, O(1) per row).
pub const SLOT_SOURCES: &str = "detail_slot.sources";
pub const SLOT_CLAIMS: &str = "detail_slot.claims";
pub const SLOT_NOTES: &str = "detail_slot.notes";
pub const SLOT_CATALOG_ALL: &str = "detail_slot.catalog_all";
pub const SLOT_CATALOG_PINNED: &str = "detail_slot.catalog_pinned";
pub const SLOT_CATALOG_CLAIMS: &str = "detail_slot.catalog_claims";

/// Safety headroom under `azo_ui_panels::MAX_UI_EFFECT_BYTES` (64 KiB) leaving room for `"seq"`.
const EFFECT_JSON_BUDGET_BYTES: usize = 65_480;

const EPHEMERAL_TEMP_PREFIXES: &[&str] = &[
    "/tmp/",
    "/private/tmp/",
    "/var/tmp/",
    "/private/var/tmp/",
    "/var/folders/",
    "/private/var/folders/",
    "/dev/shm/",
];

// =========================================================================
// JSON / Formatting Helpers
// =========================================================================

fn insert_field(mut val: JsonValue, key: &str, field_val: JsonValue) -> JsonValue {
    if let JsonValue::Object(ref mut map) = val {
        map.insert(String::from(key), field_val);
    }
    val
}

fn str_field<'a>(obj: &'a JsonValue, key: &str) -> &'a str {
    obj.get(key).and_then(JsonValue::as_str).unwrap_or("")
}

fn bool_field(obj: &JsonValue, key: &str) -> bool {
    obj.get(key).and_then(JsonValue::as_bool).unwrap_or(false)
}

fn opt_i64_field(obj: &JsonValue, key: &str) -> Option<i64> {
    let v = obj.get(key)?;
    if let Some(n) = v.as_i64() {
        return Some(n);
    }
    v.as_str().and_then(|s| s.trim().parse::<i64>().ok())
}

fn opt_u64_field(obj: &JsonValue, key: &str) -> Option<u64> {
    let v = obj.get(key)?;
    if let Some(n) = v.as_u64() {
        return Some(n);
    }
    v.as_str().and_then(|s| s.trim().parse::<u64>().ok())
}

fn str_list_field(obj: &JsonValue, key: &str) -> Vec<String> {
    match obj.get(key) {
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        _ => Vec::new(),
    }
}

fn authors_display(src: &JsonValue) -> String {
    match src.get("authors") {
        Some(JsonValue::Array(arr)) => arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        Some(JsonValue::String(s)) => s.trim().to_string(),
        _ => String::new(),
    }
}

pub fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn format_line_range(line_start: Option<i64>, line_end: Option<i64>) -> Option<String> {
    let ls = line_start?;
    match line_end {
        Some(le) if le >= ls => Some(format!("L{ls}-L{le}")),
        _ => Some(format!("L{ls}")),
    }
}

pub fn is_ephemeral_temp_path(path: &str) -> bool {
    let raw = path.trim();
    if raw.is_empty() {
        return false;
    }
    let lower = raw.replace('\\', "/").to_ascii_lowercase();
    for prefix in EPHEMERAL_TEMP_PREFIXES {
        if lower.starts_with(prefix) || lower == prefix.trim_end_matches('/') {
            return true;
        }
    }
    lower.contains("/appdata/local/temp/") || lower.ends_with("/appdata/local/temp")
}

pub fn verify_status_tone(status: &str) -> &'static str {
    match status.trim().to_ascii_lowercase().as_str() {
        "verified" => "ok",
        "verifying" | "partial" => "warn",
        "conflict" | "failed" | "unverifiable" => "error",
        _ => "muted",
    }
}

pub fn access_tier_label(tier: &str) -> (&'static str, &'static str) {
    match tier.trim().to_ascii_lowercase().as_str() {
        "full_text" => ("full", "ok"),
        "abstract_only" => ("abs", "warn"),
        _ => ("—", "muted"),
    }
}

pub fn claim_status_tone(status: &str) -> &'static str {
    match status.trim().to_ascii_lowercase().as_str() {
        "supported" => "ok",
        "disputed" | "stale" => "error",
        _ => "warn",
    }
}

pub fn claim_marker(status: &str) -> (&'static str, &'static str) {
    match status.trim().to_ascii_lowercase().as_str() {
        "supported" => ("✓", "ok"),
        "disputed" => ("✗", "error"),
        "stale" => ("!", "error"),
        _ => ("○", "muted"),
    }
}

pub fn short_author(authors: &str) -> String {
    let raw = authors.trim();
    if raw.is_empty() {
        return String::from("—");
    }
    let parts: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() <= 1 {
        raw.chars().take(18).collect()
    } else {
        format!("{} et al.", parts[0])
    }
}

pub fn truncate_text(text: &str, limit: usize) -> String {
    let clean = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= limit {
        return clean;
    }
    let take = limit.saturating_sub(1).max(1);
    let prefix: String = clean.chars().take(take).collect();
    format!("{}…", prefix.trim_end())
}

fn source_link_for(sid: &str, target: CitationTarget) -> String {
    match target {
        CitationTarget::Docked => {
            format!("[{sid}](azo://panel/{PANEL_SOURCES_ID}/tab/sources/item/{sid})")
        }
        CitationTarget::Catalog => {
            format!("[{sid}](azo://panel/{PANEL_CATALOG_ID}/tab/all/item/{sid})")
        }
    }
}

fn span_link_for(sp_id: &str, target: CitationTarget) -> String {
    match target {
        CitationTarget::Docked => {
            format!("[{sp_id}](azo://panel/{PANEL_SOURCES_ID}/tab/claims/item/{sp_id})")
        }
        CitationTarget::Catalog => {
            format!("[{sp_id}](azo://panel/{PANEL_CATALOG_ID}/tab/claims/item/{sp_id})")
        }
    }
}

fn note_link_for(nid: &str, target: CitationTarget) -> String {
    match target {
        CitationTarget::Docked => {
            format!("[{nid}](azo://panel/{PANEL_SOURCES_ID}/tab/notes/item/{nid})")
        }
        CitationTarget::Catalog => {
            format!("[{nid}](azo://action/{PANEL_CATALOG_ID}/open_note?item={nid})")
        }
    }
}

fn ref_fulltext_buffer_id(sid: &str) -> String {
    format!("ref_{sid}_fulltext")
}

fn ref_abstract_buffer_id(sid: &str) -> String {
    format!("ref_{sid}_abstract")
}

fn span_buffer_id(sp_id: &str) -> String {
    format!("scispan_{sp_id}")
}

fn active_worker_count(jobs: &WorkbenchJobsState) -> usize {
    jobs.active_jobs
        .values()
        .filter(|rec| {
            rec.job_type != "interactive"
                && rec.job_type != "interactive_reader"
                && (rec.is_active() || rec.status == "spawning")
        })
        .count()
}

pub fn header_badge_summary(stats: &CorpusStats, jobs: &WorkbenchJobsState) -> String {
    if stats.sources == 0 {
        return String::from("0 sources");
    }
    let mut bits = vec![
        format!("{}/{} verified", stats.verified_sources, stats.sources),
        format!("{} full text", stats.fulltext_sources),
    ];
    if stats.stale_spans > 0 {
        bits.push(format!("{} stale", stats.stale_spans));
    }
    let active_workers = active_worker_count(jobs);
    if active_workers > 0 {
        bits.push(format!("{active_workers} active"));
    }
    bits.join(" · ")
}

/// Collapsed bottom bar summary rendered right after `▸ Science Workbench ` in `azo-tui` v2.
/// Includes the live badge summary plus span/note counts so collapsed rendering reproduces
/// v1's `▸ Science Workbench (<badge>) · <N> spans · <M> notes` bar faithfully.
pub fn collapsed_summary_text(stats: &CorpusStats, badge: &str) -> String {
    let sp_s = if stats.spans == 1 { "" } else { "s" };
    let nt_s = if stats.notes == 1 { "" } else { "s" };
    format!(
        "({badge}) · {} span{sp_s} · {} note{nt_s}",
        stats.spans, stats.notes
    )
}

// =========================================================================
// Structured Corpus Snapshot View
// =========================================================================

pub struct PanelSnapshot<'a> {
    pub corpus_key: String,
    pub stats: CorpusStats,
    pub source_ids: BTreeSet<String>,
    pub span_ids: BTreeSet<String>,
    pub note_ids: BTreeSet<String>,
    pub sources: Vec<&'a JsonValue>,
    pub sources_has_more: bool,
    pub pinned_sources: Vec<&'a JsonValue>,
    pub pinned_has_more: bool,
    pub sources_by_id: BTreeMap<String, &'a JsonValue>,
    pub detail_sources: BTreeMap<String, &'a JsonValue>,
    pub spans: Vec<&'a JsonValue>,
    pub spans_has_more: bool,
    pub spans_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub detail_spans: BTreeMap<String, &'a JsonValue>,
    pub detail_spans_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub notes: Vec<&'a JsonValue>,
    pub notes_has_more: bool,
    pub notes_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub detail_notes: BTreeMap<String, &'a JsonValue>,
    pub detail_notes_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub detail_artifacts_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub bibtex_by_source: BTreeMap<String, String>,
    pub bibtex_document: String,
    pub bibtex_hydrated: bool,
}

fn extract_page_items<'a>(raw: &'a JsonValue, key: &str) -> (Vec<&'a JsonValue>, bool) {
    match raw.get(key) {
        Some(JsonValue::Array(arr)) => (arr.iter().collect(), false),
        Some(JsonValue::Object(obj)) => {
            let items = obj
                .get("items")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            let has_more = obj
                .get("has_more")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            (items, has_more)
        }
        _ => (Vec::new(), false),
    }
}

impl<'a> PanelSnapshot<'a> {
    pub fn from_json(raw: &'a JsonValue, fallback_corpus_key: &str) -> Self {
        let raw = raw
            .get("panel_snapshot")
            .filter(|v| v.as_object().is_some())
            .unwrap_or(raw);
        let corpus_key = raw
            .get("corpus_key")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_corpus_key)
            .to_string();

        let stats = raw
            .get("stats")
            .map(CorpusStats::from_json)
            .unwrap_or_default();

        let (raw_sources, sources_has_more) = extract_page_items(raw, "sources");
        let mut sources: Vec<&'a JsonValue> = Vec::new();
        let mut sources_by_id: BTreeMap<String, &'a JsonValue> = BTreeMap::new();
        let mut source_ids: BTreeSet<String> = BTreeSet::new();
        for src in raw_sources {
            let sid = str_field(src, "id");
            if !sid.is_empty() {
                sources.push(src);
                sources_by_id.insert(sid.to_string(), src);
                source_ids.insert(sid.to_string());
            }
        }
        let (pinned_sources, pinned_has_more) = if raw.get("pinned_sources").is_some() {
            let (raw_pinned, has_more) = extract_page_items(raw, "pinned_sources");
            let mut out = Vec::new();
            for src in raw_pinned {
                let sid = str_field(src, "id");
                if !sid.is_empty() {
                    out.push(src);
                    sources_by_id.entry(sid.to_string()).or_insert(src);
                    source_ids.insert(sid.to_string());
                }
            }
            (out, has_more)
        } else {
            let derived = sources
                .iter()
                .copied()
                .filter(|s| bool_field(s, "pinned"))
                .collect();
            (derived, false)
        };
        if let Some(arr) = raw.get("source_ids").and_then(JsonValue::as_array) {
            for v in arr {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                {
                    source_ids.insert(s.to_string());
                }
            }
        }

        let mut detail_sources: BTreeMap<String, &'a JsonValue> = BTreeMap::new();
        if let Some(obj) = raw.get("detail_sources").and_then(JsonValue::as_object) {
            for (k, v) in obj {
                detail_sources.insert(k.clone(), v);
            }
        }

        let (raw_spans, spans_has_more) = extract_page_items(raw, "spans");
        let mut spans: Vec<&'a JsonValue> = Vec::new();
        let mut spans_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        let mut span_ids: BTreeSet<String> = BTreeSet::new();
        for sp in raw_spans {
            let sp_id = str_field(sp, "id");
            if !sp_id.is_empty() {
                spans.push(sp);
                span_ids.insert(sp_id.to_string());
                let sid = str_field(sp, "source_id");
                if !sid.is_empty() {
                    spans_by_source.entry(sid.to_string()).or_default().push(sp);
                }
            }
        }
        if let Some(arr) = raw.get("span_ids").and_then(JsonValue::as_array) {
            for v in arr {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                {
                    span_ids.insert(s.to_string());
                }
            }
        }

        let mut detail_spans: BTreeMap<String, &'a JsonValue> = BTreeMap::new();
        let mut detail_spans_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        if let Some(obj) = raw.get("detail_spans_by_source").and_then(JsonValue::as_object) {
            for (sid, arr_val) in obj {
                if let Some(arr) = arr_val.as_array() {
                    let mut list = Vec::with_capacity(arr.len());
                    for sp in arr {
                        let sp_id = str_field(sp, "id");
                        if !sp_id.is_empty() {
                            detail_spans.insert(sp_id.to_string(), sp);
                        }
                        list.push(sp);
                    }
                    detail_spans_by_source.insert(sid.clone(), list);
                }
            }
        }
        if let Some(obj) = raw.get("detail_spans").and_then(JsonValue::as_object) {
            for (k, v) in obj {
                detail_spans.insert(k.clone(), v);
                let sid = str_field(v, "source_id");
                if !sid.is_empty() {
                    let entry = detail_spans_by_source.entry(sid.to_string()).or_default();
                    if !entry.iter().any(|existing| str_field(existing, "id") == k) {
                        entry.push(v);
                    }
                }
            }
        }

        let (raw_notes, notes_has_more) = extract_page_items(raw, "notes");
        let mut notes: Vec<&'a JsonValue> = Vec::new();
        let mut notes_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        let mut note_ids: BTreeSet<String> = BTreeSet::new();
        for nt in raw_notes {
            let nid = str_field(nt, "id");
            if !nid.is_empty() {
                notes.push(nt);
                note_ids.insert(nid.to_string());
                for sid in str_list_field(nt, "source_ids") {
                    notes_by_source.entry(sid).or_default().push(nt);
                }
            }
        }
        if let Some(arr) = raw.get("note_ids").and_then(JsonValue::as_array) {
            for v in arr {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                {
                    note_ids.insert(s.to_string());
                }
            }
        }

        let mut detail_notes: BTreeMap<String, &'a JsonValue> = BTreeMap::new();
        let mut detail_notes_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        if let Some(obj) = raw.get("detail_notes_by_source").and_then(JsonValue::as_object) {
            for (sid, arr_val) in obj {
                if let Some(arr) = arr_val.as_array() {
                    let mut list = Vec::with_capacity(arr.len());
                    for nt in arr {
                        let nid = str_field(nt, "id");
                        if !nid.is_empty() {
                            detail_notes.insert(nid.to_string(), nt);
                        }
                        list.push(nt);
                    }
                    detail_notes_by_source.insert(sid.clone(), list);
                }
            }
        }
        if let Some(obj) = raw.get("detail_notes").and_then(JsonValue::as_object) {
            for (k, v) in obj {
                detail_notes.insert(k.clone(), v);
                for sid in str_list_field(v, "source_ids") {
                    let entry = detail_notes_by_source.entry(sid).or_default();
                    if !entry.iter().any(|existing| str_field(existing, "id") == k) {
                        entry.push(v);
                    }
                }
            }
        }

        let mut detail_artifacts_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        if let Some(obj) = raw
            .get("detail_artifacts_by_source")
            .and_then(JsonValue::as_object)
        {
            for (sid, arr_val) in obj {
                if let Some(arr) = arr_val.as_array() {
                    detail_artifacts_by_source.insert(sid.clone(), arr.iter().collect());
                }
            }
        }

        let mut bibtex_by_source: BTreeMap<String, String> = BTreeMap::new();
        if let Some(obj) = raw.get("bibtex_by_source").and_then(JsonValue::as_object) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    bibtex_by_source.insert(k.clone(), s.to_string());
                }
            }
        }
        let bibtex_document = raw
            .get("bibtex_document")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let bibtex_hydrated = raw
            .get("bibtex_hydrated")
            .and_then(JsonValue::as_bool)
            .unwrap_or(!bibtex_document.is_empty() || sources.is_empty());

        Self {
            corpus_key,
            stats,
            source_ids,
            span_ids,
            note_ids,
            sources,
            sources_has_more,
            pinned_sources,
            pinned_has_more,
            sources_by_id,
            detail_sources,
            spans,
            spans_has_more,
            spans_by_source,
            detail_spans,
            detail_spans_by_source,
            notes,
            notes_has_more,
            notes_by_source,
            detail_notes,
            detail_notes_by_source,
            detail_artifacts_by_source,
            bibtex_by_source,
            bibtex_document,
            bibtex_hydrated,
        }
    }

    fn effective_sources_count(&self) -> usize {
        if self.stats.sources > 0 {
            self.stats.sources as usize
        } else {
            self.sources.len()
        }
    }

    fn effective_pinned_count(&self) -> usize {
        if self.stats.pinned_sources > 0 {
            self.stats.pinned_sources as usize
        } else {
            self.pinned_sources.len()
        }
    }

    fn effective_spans_count(&self) -> usize {
        if self.stats.spans > 0 {
            self.stats.spans as usize
        } else {
            self.spans.len()
        }
    }

    fn effective_notes_count(&self) -> usize {
        if self.stats.notes > 0 {
            self.stats.notes as usize
        } else {
            self.notes.len()
        }
    }

    fn has_pinned_sources(&self) -> bool {
        self.stats.pinned_sources > 0
            || !self.pinned_sources.is_empty()
            || self.sources.iter().any(|s| bool_field(s, "pinned"))
    }

    fn artifacts_for_source(&self, sid: &str) -> &[&'a JsonValue] {
        self.detail_artifacts_by_source
            .get(sid)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn full_source(&self, sid: &str) -> Option<&'a JsonValue> {
        self.detail_sources
            .get(sid)
            .or_else(|| self.sources_by_id.get(sid))
            .copied()
    }

    fn full_span(&self, sp_id: &str) -> Option<&'a JsonValue> {
        self.detail_spans.get(sp_id).copied().or_else(|| {
            self.spans
                .iter()
                .copied()
                .find(|sp| str_field(sp, "id") == sp_id)
        })
    }

    fn full_note(&self, nid: &str) -> Option<&'a JsonValue> {
        self.detail_notes.get(nid).copied().or_else(|| {
            self.notes
                .iter()
                .copied()
                .find(|nt| str_field(nt, "id") == nid)
        })
    }

    fn spans_for_source(&self, sid: &str) -> &[&'a JsonValue] {
        self.detail_spans_by_source
            .get(sid)
            .or_else(|| self.spans_by_source.get(sid))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn notes_for_source(&self, sid: &str) -> &[&'a JsonValue] {
        self.detail_notes_by_source
            .get(sid)
            .or_else(|| self.notes_by_source.get(sid))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    fn default_top_source_id(sources: &[&JsonValue]) -> Option<String> {
        let mut best: Option<(String, Option<i64>)> = None;
        for src in sources {
            let sid = str_field(src, "id");
            if sid.is_empty() {
                continue;
            }
            let yr = opt_i64_field(src, "year");
            match &best {
                None => best = Some((sid.to_string(), yr)),
                Some((_, by)) => {
                    if let Some(y) = yr
                        && by.is_none_or(|b| y > b)
                    {
                        best = Some((sid.to_string(), Some(y)));
                    }
                }
            }
        }
        best.map(|(s, _)| s)
    }

    fn first_linked_source_for_note(&self, note_id: &str) -> Option<String> {
        for nt in &self.notes {
            if str_field(nt, "id") == note_id {
                for sid in str_list_field(nt, "source_ids") {
                    if self.sources_by_id.contains_key(&sid) {
                        return Some(sid);
                    }
                }
            }
        }
        None
    }
}

// =========================================================================
// `ui:panels-v2` Detail Card Builders
// =========================================================================

fn build_detail_header(
    badge: &str,
    badge_tone: &str,
    meta: &str,
    title: &str,
    subtitle: Option<&str>,
    caption: Option<&str>,
) -> JsonValue {
    let mut lines: Vec<JsonValue> = Vec::new();

    // Row 1: inverted badge pill + 2-space gap + muted meta (matches v1 HeaderNode)
    let mut row1_spans = vec![
        SpanBuilder::text(badge)
            .tone("canvas")
            .bg(badge_tone)
            .bold()
            .pill()
            .into_json(),
    ];
    if !meta.trim().is_empty() {
        row1_spans.push(SpanBuilder::text("  ").into_json());
        row1_spans.push(SpanBuilder::text(meta).tone("muted").into_json());
    }
    lines.push(UiText::spans(row1_spans).wrap(true).into_json());

    if !title.trim().is_empty() {
        lines.push(
            UiText::spans(vec![SpanBuilder::text(title).tone("text").bold().into_json()])
                .wrap(true)
                .into_json(),
        );
    }
    if let Some(sub) = subtitle
        && !sub.trim().is_empty()
    {
        lines.push(
            UiText::spans(vec![SpanBuilder::text(sub).tone("title").into_json()])
                .wrap(true)
                .into_json(),
        );
    }
    if let Some(cap) = caption
        && !cap.trim().is_empty()
    {
        lines.push(
            UiText::spans(vec![SpanBuilder::text(cap).tone("muted").into_json()])
                .wrap(true)
                .into_json(),
        );
    }

    // Clean 1-row blank gap below header (no horizontal divider line), matching original v1 style
    insert_field(
        UiBox::col(lines).size(json_str("fit")).into_json(),
        "pad",
        JsonValue::Array(vec![json_u64(0), json_u64(0), json_u64(1), json_u64(0)]),
    )
}

fn pill_node(label: &str, action: JsonValue) -> JsonValue {
    UiText::spans(vec![
        SpanBuilder::text(label)
            .tone("text")
            .bold()
            .pill()
            .action(action)
            .into_json(),
    ])
    .wrap(false)
    .into_json()
}

/// Responsive action bar replicating v1's 1-to-2-row wrapping `ActionBarNode`:
/// renders as a single row when wide enough, and automatically wraps into 2 rows
/// on narrow split panes so rightmost buttons (`pin`, `mark disputed`) never clip off.
fn build_detail_action_bar(buttons: Vec<(&str, JsonValue)>) -> JsonValue {
    if buttons.len() <= 2 {
        let pills = buttons
            .into_iter()
            .map(|(l, a)| pill_node(l, a))
            .collect();
        return UiBox::row(pills).size(json_str("fit")).gap(1).into_json();
    }

    let single_row: Vec<JsonValue> = buttons
        .iter()
        .map(|(l, a)| pill_node(l, a.clone()))
        .collect();
    let split_at = buttons.len().div_ceil(2);
    let row1: Vec<JsonValue> = buttons[..split_at]
        .iter()
        .map(|(l, a)| pill_node(l, a.clone()))
        .collect();
    let row2: Vec<JsonValue> = buttons[split_at..]
        .iter()
        .map(|(l, a)| pill_node(l, a.clone()))
        .collect();

    let wrapped_two_rows = UiBox::col(vec![
        UiBox::row(row1).size(json_str("fit")).gap(1).into_json(),
        UiBox::row(row2).size(json_str("fit")).gap(1).into_json(),
    ])
    .size(json_str("fit"))
    .into_json();

    UiBox::first_fit(vec![
        UiBox::row(single_row).size(json_str("fit")).gap(1).into_json(),
        wrapped_two_rows,
    ])
    .size(json_str("fit"))
    .into_json()
}

/// Compose a detail card with a single scrollable container for `[header, markdown]`
/// (matching v1 `render_scrollable_vstack` so wrapped headers never crush the body to 0 rows!)
/// and the per-item pinned `action_bar` at the bottom.
fn build_scrollable_detail_card(
    item_id: &str,
    header: JsonValue,
    markdown_content: String,
    action_bar: JsonValue,
) -> JsonValue {
    let scroll_body = UiBox::col(vec![
        header,
        UiMarkdown::new(markdown_content).scroll(false).into_json(),
    ])
    .id(format!("detail_md.{item_id}"))
    .scroll(true)
    .into_json();

    UiBox::col(vec![scroll_body, action_bar])
        .size(json_str("fill"))
        .into_json()
}

fn build_detail_slot(slot_id: &str, child: JsonValue) -> JsonValue {
    UiBox::col(vec![child])
        .id(slot_id)
        .size(json_str("fill"))
        .into_json()
}

fn parse_id_set(raw: &JsonValue, key: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    if let Some(arr) = raw.get(key).and_then(JsonValue::as_array) {
        for v in arr {
            if let Some(s) = v.as_str()
                && !s.is_empty()
            {
                set.insert(s.to_string());
            }
        }
    }
    set
}

fn format_bytes_human(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn build_source_detail_card(
    src: &JsonValue,
    spans: &[&JsonValue],
    notes: &[&JsonValue],
    artifacts: &[&JsonValue],
    bibtex: Option<&str>,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    detailed: bool,
) -> JsonValue {
    let target = if detailed {
        CitationTarget::Catalog
    } else {
        CitationTarget::Docked
    };
    let sid = str_field(src, "id");

    let venue_raw = str_field(src, "venue").trim();
    let venue = if venue_raw.is_empty() { "—" } else { venue_raw };
    let year_opt = opt_i64_field(src, "year");
    let cites_opt = opt_i64_field(src, "citations");
    let vstatus = {
        let s = str_field(src, "verification_status");
        if s.is_empty() { "unverified" } else { s }
    };
    let access = {
        let s = str_field(src, "access_tier");
        if s.is_empty() { "none" } else { s }
    };
    let doi = str_field(src, "doi").trim();
    let tags = str_list_field(src, "tags").join(", ");
    let pinned = bool_field(src, "pinned");

    let mut meta_parts: Vec<String> = vec![venue.to_string()];
    if let Some(yr) = year_opt {
        let yr_s = yr.to_string();
        if !venue.contains(&yr_s) {
            meta_parts.push(yr_s);
        }
    }
    if let Some(c) = cites_opt {
        meta_parts.push(format!("{c} cites"));
    }
    meta_parts.push(vstatus.to_string());
    let access_display = match access {
        "full_text" => "full text",
        "abstract_only" => "abstract only",
        other => other,
    };
    meta_parts.push(access_display.to_string());
    if pinned {
        meta_parts.push(String::from("★"));
    }

    let mut caption_parts: Vec<String> = Vec::new();
    if !doi.is_empty() {
        caption_parts.push(format!("DOI: {doi}"));
    }
    if !tags.is_empty() {
        caption_parts.push(format!("Tags: {tags}"));
    }
    let caption = if caption_parts.is_empty() {
        None
    } else {
        Some(caption_parts.join("  ·  "))
    };

    let authors_text = authors_display(src);
    let header = build_detail_header(
        &format!("@{sid}"),
        verify_status_tone(vstatus),
        &meta_parts.join(" · "),
        str_field(src, "title"),
        if authors_text.is_empty() {
            None
        } else {
            Some(&authors_text)
        },
        caption.as_deref(),
    );

    let action_bar = build_detail_action_bar(vec![
        (
            "ask paper",
            ActionSpec::emit("ask_interactive", json_obj([("item_id", json_str(sid))])),
        ),
        (
            "verify",
            ActionSpec::emit("verify_source", json_obj([("item_id", json_str(sid))])),
        ),
        ("insert cite", ActionSpec::insert_text(format!("[{sid}]"), false)),
        (
            "copy BibTeX",
            ActionSpec::emit("copy_bib", json_obj([("item_id", json_str(sid))])),
        ),
        (
            if pinned { "unpin" } else { "pin" },
            ActionSpec::emit("toggle_pin", json_obj([("item_id", json_str(sid))])),
        ),
    ]);

    // Human-first section order matching original Science Workbench — 100% untruncated:
    // 1. Reading & synthesis (URL, Abstract, Key Findings, Spans, Linked Notes, Notes)
    // 2. Divider + audit plumbing (Verification Provenance, Reader Runs, Tracked Buffers, BibTeX)
    let mut lines: Vec<String> = Vec::new();
    let url = str_field(src, "url").trim();
    if !url.is_empty() {
        lines.push(format!("**URL:** [{url}]({url})"));
    }

    let abstract_text = str_field(src, "abstract");
    if !abstract_text.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(String::from("### Abstract"));
        lines.push(abstract_text.to_string());
    }

    let findings = str_field(src, "findings");
    if !findings.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(String::from("### Key Findings"));
        lines.push(expand_science_citations_for_target(
            findings,
            source_ids,
            span_ids,
            note_ids,
            target,
        ));
    }

    if !spans.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(format!("### Attributed Claims & Spans ({})", spans.len()));
        for sp in spans {
            let sp_id = str_field(sp, "id");
            let sp_status = {
                let s = str_field(sp, "verification_status");
                if s.is_empty() { "unverified" } else { s }
            };
            let loc_raw = str_field(sp, "location");
            let loc = if loc_raw.is_empty() {
                String::new()
            } else {
                format!(" · _{loc_raw}_")
            };
            lines.push(format!(
                "- {} (`{sp_status}`){loc}: {}",
                span_link_for(sp_id, target),
                str_field(sp, "claim")
            ));
            let stale_reason = str_field(sp, "stale_reason");
            let quote = str_field(sp, "quote");
            if sp_status == "stale" && !stale_reason.is_empty() {
                lines.push(format!("  - *Stale:* {stale_reason}"));
            } else if detailed && !quote.is_empty() {
                let quote_lines: Vec<String> =
                    quote.lines().map(|ln| format!("  > {ln}")).collect();
                if !quote_lines.is_empty() {
                    lines.push(quote_lines.join("\n"));
                }
            }
        }
    }

    if !notes.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(format!("### Linked Notes ({})", notes.len()));
        for nt in notes {
            let nid = str_field(nt, "id");
            lines.push(format!(
                "- {} — {}",
                note_link_for(nid, target),
                str_field(nt, "title")
            ));
        }
    }

    let notes_text = str_field(src, "notes");
    if !notes_text.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(String::from("### Notes"));
        lines.push(expand_science_citations_for_target(
            notes_text,
            source_ids,
            span_ids,
            note_ids,
            target,
        ));
    }

    // Audit, verification provenance, reader runs, tracked buffers, BibTeX
    let mut audit_lines: Vec<String> = Vec::new();
    let vsum = str_field(src, "verification_summary");
    let vsources = str_list_field(src, "verification_sources");
    let vlog = src
        .get("verification_log")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if !vsum.is_empty() || !vsources.is_empty() || !vlog.is_empty() {
        audit_lines.push(String::from("### Verification Provenance"));
        if !vsum.is_empty() {
            audit_lines.push(vsum.to_string());
        }
        if !vsources.is_empty() {
            let rendered: Vec<String> = vsources
                .iter()
                .map(|u| {
                    if u.starts_with("http") {
                        format!("[{u}]({u})")
                    } else {
                        format!("`{u}`")
                    }
                })
                .collect();
            audit_lines.push(format!(
                "**Independent sources checked:** {}",
                rendered.join(", ")
            ));
        }
        for entry in vlog.iter().rev() {
            let ts = str_field(entry, "timestamp");
            let actor = str_field(entry, "actor");
            let st = str_field(entry, "status");
            let reason = str_field(entry, "reason");
            let suffix = if reason.is_empty() {
                String::new()
            } else {
                format!(": {reason}")
            };
            audit_lines.push(format!("- `{ts}` · `{st}` ({actor}){suffix}"));
        }
    }

    let rlog = src
        .get("reader_log")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    if !rlog.is_empty() {
        if !audit_lines.is_empty() {
            audit_lines.push(String::new());
        }
        audit_lines.push(format!("### Reader Runs ({})", rlog.len()));
        for entry in rlog.iter().rev() {
            let ts = str_field(entry, "timestamp");
            let st = str_field(entry, "status");
            let jid = str_field(entry, "job_id");
            let buf_id = str_field(entry, "buffer_id");
            let summary = {
                let s = str_field(entry, "summary");
                if !s.is_empty() {
                    s
                } else {
                    str_field(entry, "error")
                }
            };
            let mut parts: Vec<String> = Vec::new();
            if !ts.is_empty() {
                parts.push(format!("`{ts}`"));
            }
            if !st.is_empty() {
                parts.push(format!("`{st}`"));
            }
            if !jid.is_empty() {
                parts.push(format!("`{jid}`"));
            }
            let mut head = parts.join(" · ");
            if !buf_id.is_empty() {
                if !head.is_empty() {
                    head.push_str(" · ");
                }
                head.push_str(&format!("buffer `{buf_id}`"));
            }
            let suffix = if summary.is_empty() {
                String::new()
            } else {
                format!(": {summary}")
            };
            audit_lines.push(format!("- {head}{suffix}"));
        }
    }

    let mut buf_lines: Vec<String> = Vec::new();
    if !str_field(src, "fulltext_sha256").is_empty() {
        let sfmt = str_field(src, "source_format");
        let fmt_tag = if sfmt.is_empty() {
            String::new()
        } else {
            format!(" ({sfmt})")
        };
        let ft_chars = opt_u64_field(src, "fulltext_chars").unwrap_or(0);
        let ft_lines = opt_u64_field(src, "fulltext_lines").unwrap_or(0);
        buf_lines.push(format!(
            "- **Full text:** `{}`{fmt_tag} — {} chars, {} lines",
            ref_fulltext_buffer_id(sid),
            format_with_commas(ft_chars),
            format_with_commas(ft_lines),
        ));
    }
    if !str_field(src, "abstract_sha256").is_empty() || !abstract_text.is_empty() {
        let abs_chars = opt_u64_field(src, "abstract_chars")
            .filter(|&n| n > 0)
            .unwrap_or_else(|| abstract_text.chars().count() as u64);
        buf_lines.push(format!(
            "- **Abstract:** `{}` — {} chars",
            ref_abstract_buffer_id(sid),
            format_with_commas(abs_chars),
        ));
    }
    let local_path = str_field(src, "local_path");
    if !local_path.is_empty() && !is_ephemeral_temp_path(local_path) {
        buf_lines.push(format!("- **Local file:** `{local_path}`"));
    }
    if !buf_lines.is_empty() {
        if !audit_lines.is_empty() {
            audit_lines.push(String::new());
        }
        audit_lines.push(String::from("### Tracked Text Buffers"));
        audit_lines.extend(buf_lines);
    }

    if !artifacts.is_empty() {
        if !audit_lines.is_empty() {
            audit_lines.push(String::new());
        }
        audit_lines.push(format!("### Tracked Artifacts ({})", artifacts.len()));
        for art in artifacts {
            let aid = str_field(art, "id");
            let role = str_field(art, "role");
            let fname = str_field(art, "filename");
            let state = str_field(art, "storage_state");
            let bytes = opt_u64_field(art, "byte_len").unwrap_or(0);
            let remote = str_field(art, "remote_uri");
            let ext = str_field(art, "external_path");
            let mut line = format!(
                "- `{aid}` ({role}) **{fname}** — {}, `{state}`",
                format_bytes_human(bytes)
            );
            if !remote.is_empty() {
                line.push_str(&format!(" · `{remote}`"));
            } else if !ext.is_empty() && !is_ephemeral_temp_path(ext) {
                line.push_str(&format!(" · `{ext}`"));
            }
            audit_lines.push(line);
        }
    }

    if detailed
        && let Some(bib) = bibtex
        && !bib.trim().is_empty()
    {
        if !audit_lines.is_empty() {
            audit_lines.push(String::new());
        }
        audit_lines.push(String::from("### BibTeX"));
        audit_lines.push(String::from("```bibtex"));
        audit_lines.push(bib.trim_end_matches('\n').to_string());
        audit_lines.push(String::from("```"));
    }

    if !audit_lines.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
            lines.push(String::from("---"));
            lines.push(String::new());
        }
        lines.extend(audit_lines);
    }

    build_scrollable_detail_card(sid, header, lines.join("\n"), action_bar)
}

fn build_source_detail(snap: &PanelSnapshot<'_>, sid: &str, detailed: bool) -> Option<JsonValue> {
    let src = snap.full_source(sid)?;
    let spans = snap.spans_for_source(sid);
    let notes = snap.notes_for_source(sid);
    let artifacts = snap.artifacts_for_source(sid);
    let bib = snap.bibtex_by_source.get(sid).map(String::as_str);
    Some(build_source_detail_card(
        src,
        spans,
        notes,
        artifacts,
        bib,
        &snap.source_ids,
        &snap.span_ids,
        &snap.note_ids,
        detailed,
    ))
}

fn build_claim_detail_card(
    sp: &JsonValue,
    parent_src: Option<&JsonValue>,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
    detailed: bool,
) -> JsonValue {
    let target = if detailed {
        CitationTarget::Catalog
    } else {
        CitationTarget::Docked
    };
    let sp_id = str_field(sp, "id");
    let sid = str_field(sp, "source_id");
    let src_title = parent_src.map(|s| str_field(s, "title")).unwrap_or("");
    let status = {
        let s = str_field(sp, "verification_status");
        if s.is_empty() { "unverified" } else { s }
    };
    let mode = {
        let s = str_field(sp, "mode");
        if s.is_empty() { "regex_buffer" } else { s }
    };
    let loc = str_field(sp, "location").trim();

    let status_upper = status.to_ascii_uppercase();
    let meta = if loc.is_empty() {
        status_upper
    } else {
        format!("{status_upper} · {loc}")
    };
    let subtitle = if !src_title.is_empty() {
        Some(format!("Source: @{sid} — {src_title}"))
    } else if !sid.is_empty() {
        Some(format!("Source: @{sid}"))
    } else {
        None
    };

    let header = build_detail_header(
        &format!("@{sp_id}"),
        claim_status_tone(status),
        &meta,
        str_field(sp, "claim"),
        subtitle.as_deref(),
        None,
    );

    let mut lines: Vec<String> = vec![
        format!(
            "**Source:** {}{}",
            source_link_for(sid, target),
            if src_title.is_empty() {
                String::new()
            } else {
                format!(" — {src_title}")
            }
        ),
        format!(
            "**Mode:** `{mode}`{}",
            if loc.is_empty() {
                String::new()
            } else {
                format!(" · **Location:** {loc}")
            }
        ),
    ];

    if status == "stale" {
        let reason = {
            let r = str_field(sp, "stale_reason");
            if r.is_empty() {
                "Regex anchor no longer matches updated tracked buffer."
            } else {
                r
            }
        };
        lines.push(String::new());
        lines.push(String::from("### Stale Span (Out-of-Date Quote Cleared)"));
        lines.push(reason.to_string());
    } else {
        lines.push(String::new());
        lines.push(String::from("### Verbatim Span"));
        let quote = str_field(sp, "quote");
        let quote_lines: Vec<String> = quote.lines().map(|ln| format!("> {ln}")).collect();
        if quote_lines.is_empty() {
            lines.push(String::from("> *(empty)*"));
        } else {
            lines.push(quote_lines.join("\n"));
        }
    }

    let vnotes = str_field(sp, "verifier_notes");
    if !vnotes.is_empty() {
        lines.push(String::new());
        lines.push(String::from("### Verifier Notes"));
        lines.push(expand_science_citations_for_target(
            vnotes,
            source_ids,
            span_ids,
            note_ids,
            target,
        ));
    }

    let line_range = format_line_range(
        opt_i64_field(sp, "line_start"),
        opt_i64_field(sp, "line_end"),
    );
    if mode == "regex_buffer" {
        let tbuf = {
            let t = str_field(sp, "target_buffer");
            if t.is_empty() { "fulltext" } else { t }
        };
        let buf_id = if tbuf == "fulltext" {
            ref_fulltext_buffer_id(sid)
        } else {
            ref_abstract_buffer_id(sid)
        };
        lines.push(String::new());
        lines.push(String::from("---"));
        lines.push(String::new());
        lines.push(String::from("### Regex Anchor Provenance"));
        lines.push(format!("- **Buffer:** `{buf_id}`"));
        lines.push(format!("- **Start regex:** `{}`", str_field(sp, "start_regex")));
        lines.push(format!("- **End regex:** `{}`", str_field(sp, "end_regex")));
        if let Some(lr) = line_range {
            lines.push(format!("- **Lines:** `{lr}`"));
        }
        if status != "stale" {
            lines.push(format!("- **Span buffer:** `{}`", span_buffer_id(sp_id)));
        }
    } else if mode == "exact_file" {
        lines.push(String::new());
        lines.push(String::from("---"));
        lines.push(String::new());
        lines.push(String::from("### File Provenance"));
        lines.push(format!("- **Path:** `{}`", str_field(sp, "file_path")));
        if let Some(lr) = line_range {
            lines.push(format!("- **Lines:** `{lr}`"));
        }
        lines.push(format!("- **Readonly Buffer:** `{}`", span_buffer_id(sp_id)));
    }

    let mut buttons: Vec<(&str, JsonValue)> = vec![(
        "insert cite",
        ActionSpec::insert_text(format!("[{sp_id}]"), false),
    )];
    if parent_src.is_some() {
        buttons.push((
            "copy BibTeX",
            ActionSpec::emit("copy_bib", json_obj([("item_id", json_str(sp_id))])),
        ));
    }
    buttons.push((
        "mark supported",
        ActionSpec::emit(
            "mark_supported",
            json_obj([("item_id", json_str(sp_id)), ("span_id", json_str(sp_id))]),
        ),
    ));
    buttons.push((
        "mark disputed",
        ActionSpec::emit(
            "mark_disputed",
            json_obj([("item_id", json_str(sp_id)), ("span_id", json_str(sp_id))]),
        ),
    ));
    let action_bar = build_detail_action_bar(buttons);

    build_scrollable_detail_card(sp_id, header, lines.join("\n"), action_bar)
}

fn build_claim_detail(snap: &PanelSnapshot<'_>, sp_id: &str, detailed: bool) -> Option<JsonValue> {
    let sp = snap.full_span(sp_id)?;
    let sid = str_field(sp, "source_id");
    let parent_src = snap.full_source(sid);
    Some(build_claim_detail_card(
        sp,
        parent_src,
        &snap.source_ids,
        &snap.span_ids,
        &snap.note_ids,
        detailed,
    ))
}

fn build_note_detail_card(
    nt: &JsonValue,
    source_ids: &BTreeSet<String>,
    span_ids: &BTreeSet<String>,
    note_ids: &BTreeSet<String>,
) -> JsonValue {
    let nid = str_field(nt, "id");
    let linked_source_ids = str_list_field(nt, "source_ids");
    let linked_md: Vec<String> = linked_source_ids
        .iter()
        .filter(|sid| source_ids.contains(sid.as_str()))
        .map(|sid| source_link_for(sid, CitationTarget::Docked))
        .collect();
    let links = if linked_md.is_empty() {
        String::from("*None*")
    } else {
        linked_md.join(", ")
    };

    let created = str_field(nt, "created_at").trim();
    let mut meta_parts = vec![format!(
        "{} linked source{}",
        linked_source_ids.len(),
        if linked_source_ids.len() == 1 { "" } else { "s" }
    )];
    if !created.is_empty() {
        meta_parts.push(created.to_string());
    }

    let header = build_detail_header(
        &format!("@{nid}"),
        "accent",
        &meta_parts.join(" · "),
        str_field(nt, "title"),
        None,
        None,
    );

    let body = expand_science_citations_for_target(
        str_field(nt, "body"),
        source_ids,
        span_ids,
        note_ids,
        CitationTarget::Docked,
    );

    let mut lines = vec![format!("**Linked Sources:** {links}")];
    if !created.is_empty() {
        lines.push(format!("**Created:** `{created}`"));
    }
    lines.push(String::new());
    lines.push(body);

    let action_bar = build_detail_action_bar(vec![(
        "insert cite",
        ActionSpec::insert_text(format!("[{nid}]"), false),
    )]);

    build_scrollable_detail_card(nid, header, lines.join("\n"), action_bar)
}

fn build_note_detail(snap: &PanelSnapshot<'_>, nid: &str) -> Option<JsonValue> {
    let nt = snap.full_note(nid)?;
    Some(build_note_detail_card(
        nt,
        &snap.source_ids,
        &snap.span_ids,
        &snap.note_ids,
    ))
}

// =========================================================================
// `ui:panels-v2` Table (UiList + Columns) Builders
// =========================================================================

fn col_spec(
    id: &str,
    label: &str,
    width: Option<u16>,
    sortable: bool,
    sort_type: &str,
    tone: Option<&str>,
    bold: bool,
) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(String::from("id"), json_str(id));
    map.insert(String::from("label"), json_str(label));
    if let Some(w) = width {
        map.insert(String::from("width"), json_u64(u64::from(w)));
    }
    map.insert(String::from("sortable"), JsonValue::Bool(sortable));
    map.insert(String::from("sort_type"), json_str(sort_type));
    if let Some(t) = tone {
        map.insert(String::from("tone"), json_str(t));
    }
    if bold {
        map.insert(String::from("bold"), JsonValue::Bool(true));
    }
    JsonValue::Object(map)
}

fn toned_cell(text: impl Into<String>, tone: &str) -> JsonValue {
    UiText::content(text).tone(tone).wrap(false).into_json()
}

fn marker_cell(symbol: &str, tone: &str) -> JsonValue {
    UiText::spans(vec![SpanBuilder::text(symbol).tone(tone).into_json()])
        .wrap(false)
        .into_json()
}

fn build_sources_items_raw(
    sources: &[&JsonValue],
    spans_by_source: Option<&BTreeMap<String, Vec<&JsonValue>>>,
    detailed: bool,
    include_mark_col: bool,
) -> Vec<JsonValue> {
    let mut items = Vec::with_capacity(sources.len());
    for src in sources {
        let sid = str_field(src, "id");
        let vstatus = {
            let s = str_field(src, "verification_status");
            if s.is_empty() { "unverified" } else { s }
        };
        let access = {
            let s = str_field(src, "access_tier");
            if s.is_empty() { "none" } else { s }
        };
        let (access_label, access_tone) = access_tier_label(access);
        let span_count = opt_u64_field(src, "span_count").unwrap_or_else(|| {
            spans_by_source
                .and_then(|m| m.get(sid))
                .map(|v| v.len() as u64)
                .unwrap_or(0)
        });
        let year_str = opt_i64_field(src, "year")
            .map(|y| y.to_string())
            .unwrap_or_default();
        let venue_raw = str_field(src, "venue").trim();
        let venue = if venue_raw.is_empty() { "—" } else { venue_raw };
        let pinned = bool_field(src, "pinned");

        let mut cells = BTreeMap::new();
        if include_mark_col {
            cells.insert(
                String::from("mark"),
                if pinned {
                    marker_cell("★", "warn")
                } else {
                    json_str("")
                },
            );
        }
        cells.insert(String::from("id"), json_str(sid));
        cells.insert(String::from("year"), json_str(&year_str));
        cells.insert(
            String::from("author"),
            json_str(short_author(&authors_display(src))),
        );
        cells.insert(String::from("title"), json_str(str_field(src, "title")));
        cells.insert(String::from("venue"), json_str(venue));
        cells.insert(String::from("spans"), json_str(span_count.to_string()));
        cells.insert(String::from("access"), toned_cell(access_label, access_tone));
        cells.insert(
            String::from("verify"),
            toned_cell(vstatus, verify_status_tone(vstatus)),
        );
        if detailed {
            let cites_str = opt_i64_field(src, "citations")
                .map(|c| c.to_string())
                .unwrap_or_else(|| String::from("—"));
            cells.insert(String::from("cites"), json_str(cites_str));
            cells.insert(
                String::from("tags"),
                json_str(str_list_field(src, "tags").join(", ")),
            );
        }

        let mut meta = BTreeMap::new();
        meta.insert(String::from("cite"), json_str(format!("[{sid}]")));

        items.push(ListItem::new(sid).cells(cells).meta(meta).into_json());
    }
    items
}

fn build_sources_items(
    snap: &PanelSnapshot<'_>,
    sources: &[&JsonValue],
    detailed: bool,
    include_mark_col: bool,
) -> Vec<JsonValue> {
    build_sources_items_raw(sources, Some(&snap.spans_by_source), detailed, include_mark_col)
}

fn build_claims_items_raw(spans: &[&JsonValue], detailed: bool) -> Vec<JsonValue> {
    let mut items = Vec::with_capacity(spans.len());
    for sp in spans {
        let sp_id = str_field(sp, "id");
        let sid = str_field(sp, "source_id");
        let status = {
            let s = str_field(sp, "verification_status");
            if s.is_empty() { "unverified" } else { s }
        };
        let (marker, marker_tone) = claim_marker(status);
        let mut loc = str_field(sp, "location").trim().to_string();
        if loc.is_empty()
            && let Some(lr) = format_line_range(
                opt_i64_field(sp, "line_start"),
                opt_i64_field(sp, "line_end"),
            )
        {
            loc = lr;
        }
        if loc.is_empty() {
            loc = String::from("—");
        }

        let mut cells = BTreeMap::new();
        cells.insert(String::from("mark"), marker_cell(marker, marker_tone));
        cells.insert(String::from("id"), json_str(sp_id));
        cells.insert(String::from("source"), json_str(sid));
        cells.insert(
            String::from("status"),
            toned_cell(status, claim_status_tone(status)),
        );
        cells.insert(
            String::from("claim"),
            json_str(truncate_text(str_field(sp, "claim"), 96)),
        );
        cells.insert(String::from("location"), json_str(loc));
        if detailed {
            let mode_val = {
                let tb = str_field(sp, "target_buffer");
                if !tb.is_empty() {
                    tb
                } else {
                    let m = str_field(sp, "mode");
                    if !m.is_empty() { m } else { "regex" }
                }
            };
            cells.insert(String::from("mode"), json_str(mode_val));
        }

        let mut meta = BTreeMap::new();
        meta.insert(String::from("cite"), json_str(format!("[{sp_id}]")));

        items.push(ListItem::new(sp_id).cells(cells).meta(meta).into_json());
    }
    items
}

fn build_claims_items(snap: &PanelSnapshot<'_>, detailed: bool) -> Vec<JsonValue> {
    build_claims_items_raw(&snap.spans, detailed)
}

fn build_notes_items_raw(notes: &[&JsonValue]) -> Vec<JsonValue> {
    let mut items = Vec::with_capacity(notes.len());
    for nt in notes {
        let nid = str_field(nt, "id");
        let raw_sids = str_list_field(nt, "source_ids");
        let sids_str = if raw_sids.is_empty() {
            String::from("—")
        } else {
            raw_sids.join(", ")
        };

        let mut cells = BTreeMap::new();
        cells.insert(String::from("id"), json_str(nid));
        cells.insert(String::from("title"), json_str(str_field(nt, "title")));
        cells.insert(String::from("sources"), json_str(sids_str));

        let mut meta = BTreeMap::new();
        meta.insert(String::from("cite"), json_str(format!("[{nid}]")));

        items.push(ListItem::new(nid).cells(cells).meta(meta).into_json());
    }
    items
}

fn build_notes_items(snap: &PanelSnapshot<'_>) -> Vec<JsonValue> {
    build_notes_items_raw(&snap.notes)
}

fn build_table_list(
    id: &str,
    slot_id: &str,
    columns: Vec<JsonValue>,
    items: Vec<JsonValue>,
    selectable: &str,
    filter_placeholder: &str,
    default_sort: Option<(&str, &str)>,
) -> JsonValue {
    let mut list = UiList::new(id, items)
        .columns(columns)
        .selectable(selectable)
        .searchable(true)
        .filter_mode("server")
        .sort_mode("server")
        .on_select(ActionSpec::emit(
            "select_item",
            json_obj([("slot", json_str(slot_id)), ("widget_id", json_str(id))]),
        ))
        .on_activate(ActionSpec::insert_text("{{meta.cite}}", false))
        .into_json();
    list = insert_field(list, "filter_placeholder", json_str(filter_placeholder));
    if let Some((col, dir)) = default_sort {
        list = insert_field(
            list,
            "default_sort",
            json_obj([("column", json_str(col)), ("direction", json_str(dir))]),
        );
    }
    list
}

fn build_split_tab_body(
    list: JsonValue,
    slot_id: &str,
    ratio_pct: u16,
    initial_detail: Option<JsonValue>,
    empty_md: &str,
) -> JsonValue {
    let left = insert_field(
        UiBox::col(vec![list])
            .size(json_obj([("pct", json_u64(u64::from(ratio_pct)))]))
            .into_json(),
        "pad",
        JsonValue::Array(vec![json_u64(0), json_u64(1), json_u64(0), json_u64(1)]),
    );
    let slot_child = initial_detail.unwrap_or_else(|| UiMarkdown::new(empty_md).into_json());
    let slot = build_detail_slot(slot_id, slot_child);
    let right = insert_field(
        UiBox::col(vec![slot])
            .size(json_str("fill"))
            .border("left")
            .border_tone("dock_border")
            .into_json(),
        "pad",
        JsonValue::Array(vec![json_u64(0), json_u64(0), json_u64(0), json_u64(1)]),
    );
    UiBox::row(vec![left, right]).into_json()
}

// =========================================================================
// Panel Footer Bar (reproduces v1 clickable action & hint footer)
// =========================================================================

struct FooterActionDef {
    key: Option<&'static str>,
    full_label: &'static str,
    compact_label: &'static str,
    spec: JsonValue,
}

fn footer_action_row(
    actions: &[FooterActionDef],
    key_tone: &JsonValue,
    label_tone: &JsonValue,
    compact: bool,
    tight: bool,
) -> JsonValue {
    let nodes: Vec<JsonValue> = actions
        .iter()
        .map(|a| {
            let lbl = if compact { a.compact_label } else { a.full_label };
            let mut spans = Vec::new();
            if let Some(k) = a.key {
                spans.push(
                    SpanBuilder::text(format!("[{k}]"))
                        .tone(key_tone.clone())
                        .bold()
                        .action(a.spec.clone())
                        .into_json(),
                );
                let text = if tight {
                    lbl.to_string()
                } else {
                    format!(" {lbl}")
                };
                spans.push(
                    SpanBuilder::text(text)
                        .tone(label_tone.clone())
                        .action(a.spec.clone())
                        .into_json(),
                );
            } else {
                spans.push(
                    SpanBuilder::text(lbl)
                        .tone(label_tone.clone())
                        .action(a.spec.clone())
                        .into_json(),
                );
            }
            UiText::spans(spans).wrap(false).into_json()
        })
        .collect();

    UiBox::row(nodes).size(json_str("fit")).gap(1).into_json()
}

fn build_panel_footer(actions: &[FooterActionDef], is_overlay: bool) -> JsonValue {
    let key_tone = if is_overlay {
        json_str("accent")
    } else {
        stateful(Some(json_str("muted")), Some(json_str("accent")), None)
    };
    let label_tone = if is_overlay {
        json_str("text")
    } else {
        stateful(Some(json_str("muted")), Some(json_str("text")), None)
    };

    // Progressive first_fit so `[p] pin` NEVER drops on 80-col terminals while keeping full labels on wide ones
    let left = UiBox::first_fit(vec![
        footer_action_row(actions, &key_tone, &label_tone, false, false),
        footer_action_row(actions, &key_tone, &label_tone, true, false),
        footer_action_row(actions, &key_tone, &label_tone, true, true),
    ])
    .size(json_str("fit"))
    .into_json();

    let hints = if is_overlay {
        UiBox::first_fit(vec![
            UiText::spans(vec![
                SpanBuilder::text(
                    "· j/k move · Space select · h/l tab · Enter open · / filter · s sort · Esc close",
                )
                .tone("muted")
                .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· Space select · h/l tab · / filter · s sort · Esc close")
                    .tone("muted")
                    .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· / filter · s sort · Esc close")
                    .tone("muted")
                    .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· Esc close").tone("muted").into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::content("").wrap(false).into_json(),
        ])
        .size(json_str("fill"))
        .into_json()
    } else {
        UiBox::first_fit(vec![
            UiText::spans(vec![
                SpanBuilder::text(
                    "· j/k move · h/l tab · Enter open · / filter · s sort · c collapse · Esc back · i insert",
                )
                .tone("muted")
                .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· j/k move · h/l tab · / filter · s sort · c collapse")
                    .tone("muted")
                    .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· / filter · s sort · c collapse")
                    .tone("muted")
                    .into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::spans(vec![
                SpanBuilder::text("· c collapse").tone("muted").into_json(),
            ])
            .wrap(false)
            .into_json(),
            UiText::content("").wrap(false).into_json(),
        ])
        .size(json_str("fill"))
        .into_json()
    };

    insert_field(
        UiBox::row(vec![left, hints])
            .justify("start")
            .gap(1)
            .size(json_str("fit"))
            .into_json(),
        "pad",
        JsonValue::Array(vec![json_u64(0), json_u64(1), json_u64(0), json_u64(1)]),
    )
}

// =========================================================================
// Panel 1: `science.sources` (Docked Bottom Split)
// =========================================================================

fn pick_initial_source_id(
    snap: &PanelSnapshot<'_>,
    sources: &[&JsonValue],
    preferred: Option<&str>,
) -> Option<String> {
    if let Some(pref) = preferred
        && sources.iter().any(|s| str_field(s, "id") == pref)
    {
        return Some(pref.to_string());
    }
    sources
        .first()
        .map(|s| str_field(s, "id").to_string())
        .or_else(|| PanelSnapshot::default_top_source_id(sources))
        .filter(|s| !s.is_empty() && snap.sources_by_id.contains_key(s))
}

fn pick_initial_span_id(snap: &PanelSnapshot<'_>, preferred: Option<&str>) -> Option<String> {
    if let Some(pref) = preferred
        && snap.span_ids.contains(pref)
    {
        return Some(pref.to_string());
    }
    snap.spans
        .first()
        .map(|sp| str_field(sp, "id").to_string())
        .filter(|s| !s.is_empty())
}

fn pick_initial_note_id(snap: &PanelSnapshot<'_>, preferred: Option<&str>) -> Option<String> {
    if let Some(pref) = preferred
        && snap.note_ids.contains(pref)
    {
        return Some(pref.to_string());
    }
    snap.notes
        .first()
        .map(|nt| str_field(nt, "id").to_string())
        .filter(|s| !s.is_empty())
}

pub fn build_sources_panel(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_sources_tab: &str,
    focus_on_open: bool,
    reopen: bool,
) -> JsonValue {
    let empty_sel = BTreeMap::new();
    build_sources_panel_with_selection(
        snap,
        jobs,
        active_sources_tab,
        focus_on_open,
        reopen,
        &empty_sel,
    )
}

pub fn build_sources_panel_with_selection(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_sources_tab: &str,
    focus_on_open: bool,
    reopen: bool,
    selected_by_slot: &BTreeMap<String, String>,
) -> JsonValue {
    let has_pinned = snap.has_pinned_sources();
    let mut sources_cols = Vec::with_capacity(9);
    if has_pinned {
        sources_cols.push(col_spec("mark", "", Some(2), false, "text", None, false));
    }
    sources_cols.extend([
        col_spec("id", "ID", Some(8), true, "text", Some("tool"), true),
        col_spec("year", "Year", Some(6), true, "number", Some("muted"), false),
        col_spec("author", "Author", Some(14), true, "text", Some("title"), false),
        col_spec("title", "Title", None, true, "text", Some("text"), false),
        col_spec("venue", "Venue", Some(13), true, "text", Some("muted"), false),
        col_spec("spans", "Spans", Some(5), true, "number", Some("info"), false),
        col_spec("access", "Text", Some(5), true, "text", None, false),
        col_spec("verify", "Verify", Some(10), true, "text", None, false),
    ]);
    let sources_table = build_table_list(
        "sources_table",
        SLOT_SOURCES,
        sources_cols,
        build_sources_items(snap, &snap.sources, false, has_pinned),
        "single",
        "filter sources...",
        Some(("year", "desc")),
    );

    let claims_cols = vec![
        col_spec("mark", "", Some(2), false, "text", None, false),
        col_spec("id", "ID", Some(8), true, "text", Some("tool"), true),
        col_spec("source", "Source", Some(7), true, "text", Some("title"), false),
        col_spec("status", "Status", Some(10), true, "text", None, false),
        col_spec("claim", "Claim", None, true, "text", Some("text"), false),
        col_spec("location", "Location", Some(14), true, "text", Some("muted"), false),
    ];
    let claims_table = build_table_list(
        "claims_table",
        SLOT_CLAIMS,
        claims_cols,
        build_claims_items(snap, false),
        "single",
        "filter claims & spans...",
        None,
    );

    let notes_cols = vec![
        col_spec("id", "ID", Some(8), true, "text", Some("tool"), true),
        col_spec("title", "Title", None, true, "text", Some("text"), false),
        col_spec("sources", "Sources", Some(16), true, "text", Some("title"), false),
    ];
    let notes_table = build_table_list(
        "notes_table",
        SLOT_NOTES,
        notes_cols,
        build_notes_items(snap),
        "single",
        "filter notes...",
        None,
    );

    let active_tab = if VALID_SOURCES_TABS.contains(&active_sources_tab) {
        active_sources_tab
    } else {
        "sources"
    };

    let init_src_detail = pick_initial_source_id(
        snap,
        &snap.sources,
        selected_by_slot.get(SLOT_SOURCES).map(String::as_str),
    )
    .and_then(|sid| build_source_detail(snap, &sid, false));
    let init_claim_detail = pick_initial_span_id(
        snap,
        selected_by_slot.get(SLOT_CLAIMS).map(String::as_str),
    )
    .and_then(|sp_id| build_claim_detail(snap, &sp_id, false));
    let init_note_detail = pick_initial_note_id(
        snap,
        selected_by_slot.get(SLOT_NOTES).map(String::as_str),
    )
    .and_then(|nid| build_note_detail(snap, &nid));

    // Single-row combined header + tabs bar reproducing original Science Workbench exactly:
    // ` ▾ Science Workbench (N) │ Sources (N) │ Claims & Spans (M) │ Notes (K)     [flash]  ▾  × `
    let title_tone = stateful(Some(json_str("title")), Some(json_str("accent")), None);
    let active_workers = active_worker_count(jobs);
    let src_total = snap.effective_sources_count();
    let count_label = if active_workers > 0 {
        format!(" ({src_total} · {active_workers} active)")
    } else {
        format!(" ({src_total})")
    };
    let toggle_act = ActionSpec::toggle_collapse(None);
    let header_leading = UiText::spans(vec![
        SpanBuilder::text(" ▾ Science Workbench")
            .tone(title_tone)
            .bold()
            .action(toggle_act.clone())
            .into_json(),
        SpanBuilder::text(count_label)
            .tone("muted")
            .action(toggle_act.clone())
            .into_json(),
    ])
    .wrap(false)
    .into_json();
    let header_trailing = UiText::spans(vec![
        SpanBuilder::flash(Some("· "), Some("  ")),
        SpanBuilder::text(" ▾ ")
            .tone("muted")
            .action(toggle_act)
            .into_json(),
        SpanBuilder::text(" × ")
            .tone("muted")
            .action(ActionSpec::close_panel(None))
            .into_json(),
    ])
    .wrap(false)
    .into_json();

    let tabs = UiTabs::new(
        "workbench_tabs",
        vec![
            TabItem::new(
                "sources",
                format!("Sources ({src_total})"),
                build_split_tab_body(
                    sources_table,
                    SLOT_SOURCES,
                    62,
                    init_src_detail,
                    "*No sources yet. Register papers with `register_source` or import a saved corpus via `/sources corpus import <key>`.*",
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "claims",
                format!("Claims & Spans ({})", snap.effective_spans_count()),
                build_split_tab_body(
                    claims_table,
                    SLOT_CLAIMS,
                    58,
                    init_claim_detail,
                    "*No attributed spans yet. Ground claims with `attribute_span`.*",
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "notes",
                format!("Notes ({})", snap.effective_notes_count()),
                build_split_tab_body(
                    notes_table,
                    SLOT_NOTES,
                    50,
                    init_note_detail,
                    "*No research notes yet. Synthesize findings with `add_research_note`.*",
                ),
            )
            .lazy(true)
            .into_json(),
        ],
    )
    .active_tab(active_tab)
    .leading(header_leading)
    .trailing(header_trailing)
    .separator("│")
    .active_bg("popup")
    .active_tone("accent")
    .into_json();

    // Note: on docked bottom panels (`!is_overlay()`), `azo-tui` reserves lowercase `i` for
    // `PanelCompose` (unfocus & enter insert mode). Matching v1's `resolved_action_key` behavior,
    // `insert cite` stays clickable in the footer (and `Enter` activates row citation insertion),
    // without advertising a shadowed `[i]` key cap.
    let footer_defs = vec![
        FooterActionDef {
            key: Some("a"),
            full_label: "ask paper",
            compact_label: "ask",
            spec: ActionSpec::emit("ask_interactive", json_obj([])),
        },
        FooterActionDef {
            key: Some("v"),
            full_label: "verify",
            compact_label: "ver",
            spec: ActionSpec::emit("verify_source", json_obj([])),
        },
        FooterActionDef {
            key: Some("V"),
            full_label: "mark",
            compact_label: "mrk",
            spec: ActionSpec::emit("manual_verify", json_obj([])),
        },
        FooterActionDef {
            key: None,
            full_label: "insert cite",
            compact_label: "cite",
            spec: ActionSpec::emit("insert_cite", json_obj([])),
        },
        FooterActionDef {
            key: Some("y"),
            full_label: "copy bibtex",
            compact_label: "bib",
            spec: ActionSpec::emit("copy_bib", json_obj([])),
        },
        FooterActionDef {
            key: Some("f"),
            full_label: "full view",
            compact_label: "full",
            spec: ActionSpec::emit("open_full", json_obj([])),
        },
        FooterActionDef {
            key: Some("p"),
            full_label: "pin",
            compact_label: "pin",
            spec: ActionSpec::emit("toggle_pin", json_obj([])),
        },
    ];

    let panel_actions = vec![
        Action::new("ask", "ask paper", ActionSpec::emit("ask_interactive", json_obj([])))
            .key("a")
            .into_json(),
        Action::new("verify", "verify", ActionSpec::emit("verify_source", json_obj([])))
            .key("v")
            .into_json(),
        Action::new("mark_status", "mark", ActionSpec::emit("manual_verify", json_obj([])))
            .key("V")
            .into_json(),
        Action::new("insert_cite", "insert cite", ActionSpec::emit("insert_cite", json_obj([])))
            .into_json(),
        Action::new("copy_bibtex", "copy bibtex", ActionSpec::emit("copy_bib", json_obj([])))
            .key("y")
            .into_json(),
        Action::new("full_view", "full view", ActionSpec::emit("open_full", json_obj([])))
            .key("f")
            .global(true)
            .into_json(),
        Action::new("full_view_shift", "full view", ActionSpec::emit("open_full", json_obj([])))
            .key("F")
            .global(true)
            .into_json(),
        Action::new("pin", "pin", ActionSpec::emit("toggle_pin", json_obj([])))
            .key("p")
            .into_json(),
    ];

    let root = UiBox::col(vec![tabs, build_panel_footer(&footer_defs, false)]).into_json();
    let badge = header_badge_summary(&snap.stats, jobs);
    let collapsed = collapsed_summary_text(&snap.stats, &badge);

    let mut panel = Panel::new(PANEL_SOURCES_ID, "bottom", root)
        .title("Science Workbench")
        .badge(badge)
        .accent_tone("accent")
        .focus_on_open(focus_on_open)
        .size(json_obj([
            ("unit", json_str("percent")),
            ("value", json_u64(34)),
        ]))
        .chrome(json_obj([
            ("border", json_str("lip")),
            (
                "border_tone",
                stateful(Some(json_str("dock_border")), Some(json_str("accent")), None),
            ),
            ("show_header", JsonValue::Bool(false)),
            ("collapsible", JsonValue::Bool(true)),
            ("closable", JsonValue::Bool(true)),
            ("close_on_esc", JsonValue::Bool(false)),
        ]))
        .actions(panel_actions)
        .into_json();

    panel = insert_field(panel, "plugin_id", json_str(PLUGIN_ID));
    panel = insert_field(panel, "collapsed_summary", json_str(collapsed));
    if reopen {
        panel = insert_field(panel, "reopen", JsonValue::Bool(true));
    }
    panel
}

// =========================================================================
// Panel 2: `science.catalog` (Maximized Fullscreen View)
// =========================================================================

fn catalog_source_columns() -> Vec<JsonValue> {
    vec![
        col_spec("mark", "", Some(5), false, "text", None, false),
        col_spec("id", "ID", Some(7), true, "text", Some("tool"), true),
        col_spec("year", "Year", Some(6), true, "number", Some("muted"), false),
        col_spec("author", "Author", Some(10), true, "text", Some("title"), false),
        col_spec("title", "Title", None, true, "text", Some("text"), false),
        col_spec("venue", "Venue", Some(8), true, "text", Some("muted"), false),
        col_spec("cites", "Cites", Some(5), true, "number", Some("info"), false),
        col_spec("spans", "Spans", Some(5), true, "number", Some("info"), false),
        col_spec("access", "Text", Some(4), true, "text", None, false),
        col_spec("verify", "Verify", Some(10), true, "text", None, false),
        col_spec("tags", "Tags", Some(8), true, "text", Some("muted"), false),
    ]
}

fn build_bibtex_markdown(bib_doc: &str) -> String {
    let body = bib_doc.trim_end_matches('\n');
    format!(
        "### Generated BibTeX Catalog\n\n\
         Press `[y]` to copy all BibTeX entries to clipboard, or run `/sources export [path]` to save to disk.\n\n\
         ```bibtex\n{body}\n```"
    )
}

pub fn build_catalog_panel(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_catalog_tab: &str,
    focus_on_open: bool,
    reopen: bool,
) -> JsonValue {
    let empty_sel = BTreeMap::new();
    build_catalog_panel_with_selection(
        snap,
        jobs,
        active_catalog_tab,
        focus_on_open,
        reopen,
        &empty_sel,
    )
}

pub fn build_catalog_panel_with_selection(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_catalog_tab: &str,
    focus_on_open: bool,
    reopen: bool,
    selected_by_slot: &BTreeMap<String, String>,
) -> JsonValue {
    let pinned_sources: &[&JsonValue] = &snap.pinned_sources;

    let catalog_table = build_table_list(
        "catalog_table",
        SLOT_CATALOG_ALL,
        catalog_source_columns(),
        build_sources_items(snap, &snap.sources, true, true),
        "multi",
        "filter all sources...",
        Some(("year", "desc")),
    );

    let pinned_table = build_table_list(
        "pinned_table",
        SLOT_CATALOG_PINNED,
        catalog_source_columns(),
        build_sources_items(snap, pinned_sources, true, true),
        "multi",
        "filter pinned sources...",
        Some(("year", "desc")),
    );

    let catalog_claims_cols = vec![
        col_spec("mark", "", Some(6), false, "text", None, false),
        col_spec("id", "ID", Some(8), true, "text", Some("tool"), true),
        col_spec("source", "Source", Some(7), true, "text", Some("title"), false),
        col_spec("mode", "Buffer", Some(9), true, "text", Some("muted"), false),
        col_spec("status", "Status", Some(10), true, "text", None, false),
        col_spec("claim", "Claim", None, true, "text", Some("text"), false),
        col_spec("location", "Location", Some(14), true, "text", Some("muted"), false),
    ];
    let catalog_claims_table = build_table_list(
        "catalog_claims_table",
        SLOT_CATALOG_CLAIMS,
        catalog_claims_cols,
        build_claims_items(snap, true),
        "multi",
        "filter claims & provenance...",
        None,
    );

    let init_all_detail = pick_initial_source_id(
        snap,
        &snap.sources,
        selected_by_slot.get(SLOT_CATALOG_ALL).map(String::as_str),
    )
    .and_then(|sid| build_source_detail(snap, &sid, true));
    let init_pinned_detail = pick_initial_source_id(
        snap,
        pinned_sources,
        selected_by_slot.get(SLOT_CATALOG_PINNED).map(String::as_str),
    )
    .and_then(|sid| build_source_detail(snap, &sid, true));
    let init_claims_detail = pick_initial_span_id(
        snap,
        selected_by_slot.get(SLOT_CATALOG_CLAIMS).map(String::as_str),
    )
    .and_then(|sp_id| build_claim_detail(snap, &sp_id, true));

    let bib_md = if snap.bibtex_hydrated {
        build_bibtex_markdown(&snap.bibtex_document)
    } else {
        String::from(
            "### Generated BibTeX Catalog\n\n*Loading full BibTeX catalog...*",
        )
    };

    let active_tab = if VALID_CATALOG_TABS.contains(&active_catalog_tab) {
        active_catalog_tab
    } else {
        "all"
    };

    let badge = header_badge_summary(&snap.stats, jobs);
    let collapsed = collapsed_summary_text(&snap.stats, &badge);
    let title = if snap.corpus_key.is_empty() {
        String::from("Science Catalog")
    } else {
        format!("Science Catalog ({})", snap.corpus_key)
    };

    let catalog_leading = UiText::spans(vec![
        SpanBuilder::text(format!(" {title}"))
            .tone("accent")
            .bold()
            .into_json(),
        SpanBuilder::text(format!(" ({badge})"))
            .tone("muted")
            .into_json(),
    ])
    .wrap(false)
    .into_json();
    let catalog_trailing = UiText::spans(vec![
        SpanBuilder::flash(Some("· "), Some("  ")),
        SpanBuilder::text(" × ")
            .tone("muted")
            .action(ActionSpec::close_panel(None))
            .into_json(),
    ])
    .wrap(false)
    .into_json();

    let tabs = UiTabs::new(
        "catalog_tabs",
        vec![
            TabItem::new(
                "all",
                format!("All ({})", snap.effective_sources_count()),
                build_split_tab_body(
                    catalog_table,
                    SLOT_CATALOG_ALL,
                    62,
                    init_all_detail,
                    "*Select a source to inspect provenance, buffers, and BibTeX.*",
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "pinned",
                format!("Pinned ({})", snap.effective_pinned_count()),
                build_split_tab_body(
                    pinned_table,
                    SLOT_CATALOG_PINNED,
                    62,
                    init_pinned_detail,
                    "*No pinned sources yet. Press `[p]` on any source to pin it.*",
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "claims",
                format!("Spans ({})", snap.effective_spans_count()),
                build_split_tab_body(
                    catalog_claims_table,
                    SLOT_CATALOG_CLAIMS,
                    54,
                    init_claims_detail,
                    "*No attributed claims yet. Use `attribute_span` to anchor verbatim spans.*",
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "bibtex",
                "BibTeX",
                UiMarkdown::new(bib_md)
                    .id("catalog_bibtex_md")
                    .scroll(true)
                    .into_json(),
            )
            .lazy(true)
            .into_json(),
        ],
    )
    .active_tab(active_tab)
    .leading(catalog_leading)
    .trailing(catalog_trailing)
    .separator("│")
    .active_bg("popup")
    .active_tone("accent")
    .into_json();

    let footer_defs = vec![
        FooterActionDef {
            key: Some("a"),
            full_label: "ask paper",
            compact_label: "ask",
            spec: ActionSpec::emit("ask_interactive", json_obj([])),
        },
        FooterActionDef {
            key: Some("v"),
            full_label: "verify",
            compact_label: "ver",
            spec: ActionSpec::emit("verify_source", json_obj([])),
        },
        FooterActionDef {
            key: Some("V"),
            full_label: "mark",
            compact_label: "mrk",
            spec: ActionSpec::emit("manual_verify", json_obj([])),
        },
        FooterActionDef {
            key: Some("i"),
            full_label: "insert cite",
            compact_label: "cite",
            spec: ActionSpec::emit("insert_cite", json_obj([])),
        },
        FooterActionDef {
            key: Some("y"),
            full_label: "copy bibtex",
            compact_label: "bib",
            spec: ActionSpec::emit("copy_bib", json_obj([])),
        },
        FooterActionDef {
            key: Some("d"),
            full_label: "dispute",
            compact_label: "disp",
            spec: ActionSpec::emit("mark_disputed", json_obj([])),
        },
        FooterActionDef {
            key: Some("p"),
            full_label: "pin",
            compact_label: "pin",
            spec: ActionSpec::emit("toggle_pin", json_obj([])),
        },
    ];

    let panel_actions = vec![
        Action::new("ask", "ask paper", ActionSpec::emit("ask_interactive", json_obj([])))
            .key("a")
            .into_json(),
        Action::new("verify", "verify", ActionSpec::emit("verify_source", json_obj([])))
            .key("v")
            .into_json(),
        Action::new("mark_status", "mark", ActionSpec::emit("manual_verify", json_obj([])))
            .key("V")
            .into_json(),
        Action::new("insert_cite", "insert cite", ActionSpec::emit("insert_cite", json_obj([])))
            .key("i")
            .into_json(),
        Action::new("copy_bib", "copy bibtex", ActionSpec::emit("copy_bib", json_obj([])))
            .key("y")
            .into_json(),
        Action::new("dispute", "dispute", ActionSpec::emit("mark_disputed", json_obj([])))
            .key("d")
            .into_json(),
        Action::new("pin", "pin", ActionSpec::emit("toggle_pin", json_obj([])))
            .key("p")
            .into_json(),
    ];

    let root = UiBox::col(vec![tabs, build_panel_footer(&footer_defs, true)]).into_json();

    let mut panel = Panel::new(PANEL_CATALOG_ID, "fullscreen", root)
        .title(title)
        .badge(badge)
        .accent_tone("accent")
        .focus_on_open(focus_on_open)
        .chrome(json_obj([
            ("show_header", JsonValue::Bool(false)),
            ("collapsible", JsonValue::Bool(false)),
            ("closable", JsonValue::Bool(true)),
            ("close_on_esc", JsonValue::Bool(true)),
        ]))
        .actions(panel_actions)
        .into_json();

    panel = insert_field(panel, "plugin_id", json_str(PLUGIN_ID));
    panel = insert_field(panel, "collapsed_summary", json_str(collapsed));
    if reopen {
        panel = insert_field(panel, "reopen", JsonValue::Bool(true));
    }
    panel
}

// =========================================================================
// `ui:panels-v2` Emission & Queued Client Effects (`l3.ui_panels.*`)
// =========================================================================

fn non_empty_opt(s: &str) -> Option<&str> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

pub fn emit_panel_notice(panel_id: &str, text: &str) {
    emit_panel_notice_with_severity(panel_id, text, "info");
}

pub fn emit_panel_notice_with_severity(panel_id: &str, text: &str, severity: &str) {
    let eff = Effect::notice(text, Some(severity), non_empty_opt(panel_id));
    let _ = ui::emit_effect(&eff);
}

/// Build a `copy_text` effect if it fits within `MAX_UI_EFFECT_BYTES` (64 KiB);
/// otherwise returns `Err(warning_message)` so callers never silently drop large copies.
pub fn build_checked_copy_effect(
    panel_id: &str,
    text: &str,
    label: &str,
) -> Result<JsonValue, String> {
    let mut eff = Effect::copy_text(text, non_empty_opt(panel_id));
    if !label.trim().is_empty() {
        eff = insert_field(eff, "label", json_str(label));
    }
    if stringify_json(&eff).len() > EFFECT_JSON_BUDGET_BYTES {
        return Err(String::from(
            "BibTeX exceeds 64 KiB clipboard limit; run `/sources export sources.bib` or select fewer sources.",
        ));
    }
    Ok(eff)
}

pub fn emit_panel_copy(panel_id: &str, text: &str, label: &str) {
    match build_checked_copy_effect(panel_id, text, label) {
        Ok(eff) => {
            let _ = ui::emit_effect(&eff);
        }
        Err(warn_msg) => {
            emit_panel_notice_with_severity(panel_id, &warn_msg, "warn");
        }
    }
}

pub fn emit_panel_insert(panel_id: &str, text: &str, enter_insert: bool) {
    let mut eff = Effect::insert_text(text, non_empty_opt(panel_id));
    eff = insert_field(eff, "enter_insert", JsonValue::Bool(enter_insert));
    let _ = ui::emit_effect(&eff);
}

pub fn emit_panel_navigate(panel_id: &str, tab_id: Option<&str>, item_id: Option<&str>) {
    let pid = panel_id.trim();
    if pid.is_empty() {
        return;
    }
    let mut fields = BTreeMap::new();
    fields.insert(String::from("type"), json_str("navigate"));
    fields.insert(String::from("panel_id"), json_str(pid));
    if let Some(t) = tab_id.and_then(non_empty_opt) {
        fields.insert(String::from("tab_id"), json_str(t));
    }
    if let Some(i) = item_id.and_then(non_empty_opt) {
        fields.insert(String::from("item_id"), json_str(i));
    }
    let _ = ui::emit_effect(&JsonValue::Object(fields));
}

pub fn close_panel(panel_id: &str) {
    let _ = ui::close(panel_id);
}

pub fn hide_all_panels(st: &mut WorkbenchState) {
    st.active_view = String::from("none");
    st.last_docked_view = String::from("none");
    st.save();
    close_panel(PANEL_CATALOG_ID);
    close_panel(PANEL_SOURCES_ID);
}

// =========================================================================
// Refresh Request, Snapshot Publication & On-Demand Detail Patching
// =========================================================================

fn collect_selected_ids_for_snapshot(
    rt: &WorkbenchRuntime,
    extra_item: Option<&str>,
) -> Vec<JsonValue> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for val in rt.last_selected_by_slot.values() {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            seen.insert(trimmed.to_string());
        }
    }
    if let Some(extra) = extra_item.and_then(non_empty_opt) {
        seen.insert(extra.to_string());
    }
    seen.into_iter().map(json_str).collect()
}

fn slot_for_panel_tab(panel_id: &str, tab_id: Option<&str>, item_id: &str) -> Option<&'static str> {
    if panel_id == PANEL_CATALOG_ID {
        match tab_id {
            Some("pinned") => Some(SLOT_CATALOG_PINNED),
            Some("claims") => Some(SLOT_CATALOG_CLAIMS),
            Some("all") => Some(SLOT_CATALOG_ALL),
            _ if item_id.starts_with("span_") => Some(SLOT_CATALOG_CLAIMS),
            _ if item_id.starts_with("src_") => Some(SLOT_CATALOG_ALL),
            _ => None,
        }
    } else {
        match tab_id {
            Some("claims") => Some(SLOT_CLAIMS),
            Some("notes") => Some(SLOT_NOTES),
            Some("sources") => Some(SLOT_SOURCES),
            _ if item_id.starts_with("span_") => Some(SLOT_CLAIMS),
            _ if item_id.starts_with("note_") => Some(SLOT_NOTES),
            _ if item_id.starts_with("src_") => Some(SLOT_SOURCES),
            _ => None,
        }
    }
}

fn widget_meta_for_id(widget_id: &str) -> Option<(&'static str, &'static str, bool, bool)> {
    match widget_id {
        "sources_table" => Some((PANEL_SOURCES_ID, SLOT_SOURCES, false, false)),
        "claims_table" => Some((PANEL_SOURCES_ID, SLOT_CLAIMS, false, false)),
        "notes_table" => Some((PANEL_SOURCES_ID, SLOT_NOTES, false, false)),
        "catalog_table" => Some((PANEL_CATALOG_ID, SLOT_CATALOG_ALL, true, false)),
        "pinned_table" => Some((PANEL_CATALOG_ID, SLOT_CATALOG_PINNED, true, true)),
        "catalog_claims_table" => Some((PANEL_CATALOG_ID, SLOT_CATALOG_CLAIMS, true, false)),
        _ => None,
    }
}

fn widget_id_for_slot(slot: &str) -> Option<&'static str> {
    match slot {
        SLOT_SOURCES => Some("sources_table"),
        SLOT_CLAIMS => Some("claims_table"),
        SLOT_NOTES => Some("notes_table"),
        SLOT_CATALOG_ALL => Some("catalog_table"),
        SLOT_CATALOG_PINNED => Some("pinned_table"),
        SLOT_CATALOG_CLAIMS => Some("catalog_claims_table"),
        _ => None,
    }
}

fn default_sort_for_widget(widget_id: &str) -> (&'static str, &'static str) {
    match widget_id {
        "sources_table" | "catalog_table" | "pinned_table" => ("year", "desc"),
        _ => ("", ""),
    }
}

fn page_query_for_widget(
    rt: &WorkbenchRuntime,
    widget_id: &str,
    pinned_only: bool,
    offset: usize,
    ensure_item_id: Option<&str>,
) -> JsonValue {
    let query = rt
        .widget_query
        .get(widget_id)
        .map(String::as_str)
        .unwrap_or("");
    let (def_col, def_dir) = default_sort_for_widget(widget_id);
    let sort_col = rt
        .widget_sort_col
        .get(widget_id)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(def_col);
    let sort_dir = rt
        .widget_sort_dir
        .get(widget_id)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(def_dir);
    let mut map = BTreeMap::new();
    map.insert(String::from("query"), json_str(query));
    map.insert(String::from("sort_col"), json_str(sort_col));
    map.insert(String::from("sort_dir"), json_str(sort_dir));
    map.insert(String::from("offset"), json_u64(offset as u64));
    map.insert(String::from("limit"), json_u64(200));
    map.insert(String::from("pinned_only"), JsonValue::Bool(pinned_only));
    if let Some(eid) = ensure_item_id.and_then(non_empty_opt) {
        map.insert(String::from("ensure_item_id"), json_str(eid));
    }
    JsonValue::Object(map)
}

fn sync_widget_pages_from_snapshot(
    snap: &PanelSnapshot<'_>,
    active_view: &str,
    rt: &mut WorkbenchRuntime,
) {
    let src_ids: Vec<String> = snap
        .sources
        .iter()
        .map(|s| str_field(s, "id").to_string())
        .collect();
    let pin_ids: Vec<String> = snap
        .pinned_sources
        .iter()
        .map(|s| str_field(s, "id").to_string())
        .collect();
    let sp_ids: Vec<String> = snap
        .spans
        .iter()
        .map(|s| str_field(s, "id").to_string())
        .collect();
    let nt_ids: Vec<String> = snap
        .notes
        .iter()
        .map(|n| str_field(n, "id").to_string())
        .collect();

    let (primary_src_wid, other_src_wid) = if active_view == "full" {
        ("catalog_table", "sources_table")
    } else {
        ("sources_table", "catalog_table")
    };
    rt.widget_loaded_ids
        .insert(primary_src_wid.to_string(), src_ids.clone());
    rt.widget_has_more
        .insert(primary_src_wid.to_string(), snap.sources_has_more);
    if rt.widget_query.get(other_src_wid) == rt.widget_query.get(primary_src_wid)
        && rt.widget_sort_col.get(other_src_wid) == rt.widget_sort_col.get(primary_src_wid)
        && rt.widget_sort_dir.get(other_src_wid) == rt.widget_sort_dir.get(primary_src_wid)
    {
        rt.widget_loaded_ids
            .insert(other_src_wid.to_string(), src_ids);
        rt.widget_has_more
            .insert(other_src_wid.to_string(), snap.sources_has_more);
    }

    rt.widget_loaded_ids
        .insert(String::from("pinned_table"), pin_ids);
    rt.widget_has_more
        .insert(String::from("pinned_table"), snap.pinned_has_more);

    let (primary_sp_wid, other_sp_wid) = if active_view == "full" {
        ("catalog_claims_table", "claims_table")
    } else {
        ("claims_table", "catalog_claims_table")
    };
    rt.widget_loaded_ids
        .insert(primary_sp_wid.to_string(), sp_ids.clone());
    rt.widget_has_more
        .insert(primary_sp_wid.to_string(), snap.spans_has_more);
    if rt.widget_query.get(other_sp_wid) == rt.widget_query.get(primary_sp_wid)
        && rt.widget_sort_col.get(other_sp_wid) == rt.widget_sort_col.get(primary_sp_wid)
        && rt.widget_sort_dir.get(other_sp_wid) == rt.widget_sort_dir.get(primary_sp_wid)
    {
        rt.widget_loaded_ids
            .insert(other_sp_wid.to_string(), sp_ids);
        rt.widget_has_more
            .insert(other_sp_wid.to_string(), snap.spans_has_more);
    }

    rt.widget_loaded_ids
        .insert(String::from("notes_table"), nt_ids);
    rt.widget_has_more
        .insert(String::from("notes_table"), snap.notes_has_more);
}

pub fn request_panel_refresh(
    st: &mut WorkbenchState,
    rt: &mut WorkbenchRuntime,
    reopen: bool,
    focus_sources: bool,
    focus_catalog: bool,
) {
    request_panel_refresh_with_navigate(st, rt, reopen, focus_sources, focus_catalog, None);
}

pub fn request_panel_refresh_with_navigate(
    st: &mut WorkbenchState,
    rt: &mut WorkbenchRuntime,
    reopen: bool,
    focus_sources: bool,
    focus_catalog: bool,
    pending_navigate: Option<(&str, Option<&str>, Option<&str>)>,
) {
    if rt.is_rlm_bridge || st.active_view == "none" {
        return;
    }
    let nav_item = pending_navigate.and_then(|(_, _, i)| i);
    if let Some((nav_panel, nav_tab, Some(iid))) = pending_navigate
        && !iid.trim().is_empty()
        && let Some(slot) = slot_for_panel_tab(nav_panel, nav_tab, iid.trim())
    {
        rt.last_selected_by_slot
            .insert(slot.to_string(), iid.trim().to_string());
    }
    let selected_ids = collect_selected_ids_for_snapshot(rt, nav_item);
    let include_bib = st.active_view == "full" && st.active_catalog_tab == "bibtex";
    let src_wid = if st.active_view == "full" {
        "catalog_table"
    } else {
        "sources_table"
    };
    let sp_wid = if st.active_view == "full" {
        "catalog_claims_table"
    } else {
        "claims_table"
    };
    let ensure_src = nav_item.filter(|i| i.starts_with("src_"));
    let ensure_span = nav_item.filter(|i| i.starts_with("span_"));
    let ensure_note = nav_item.filter(|i| i.starts_with("note_"));
    let req = json_obj([
        ("action", json_str("panel_snapshot")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("selected_ids", JsonValue::Array(selected_ids)),
        ("include_bibtex_doc", JsonValue::Bool(include_bib)),
        (
            "sources_page",
            page_query_for_widget(rt, src_wid, false, 0, ensure_src),
        ),
        (
            "pinned_page",
            page_query_for_widget(rt, "pinned_table", true, 0, ensure_src),
        ),
        (
            "spans_page",
            page_query_for_widget(rt, sp_wid, false, 0, ensure_span),
        ),
        (
            "notes_page",
            page_query_for_widget(rt, "notes_table", false, 0, ensure_note),
        ),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        let mut meta = BTreeMap::new();
        meta.insert(String::from("kind"), json_str("render_panels"));
        meta.insert(String::from("reopen"), JsonValue::Bool(reopen));
        meta.insert(String::from("focus_sources"), JsonValue::Bool(focus_sources));
        meta.insert(String::from("focus_catalog"), JsonValue::Bool(focus_catalog));
        if let Some((nav_panel, nav_tab, nav_item)) = pending_navigate {
            let mut nav = BTreeMap::new();
            nav.insert(String::from("panel_id"), json_str(nav_panel));
            if let Some(t) = nav_tab.and_then(non_empty_opt) {
                nav.insert(String::from("tab_id"), json_str(t));
            }
            if let Some(i) = nav_item.and_then(non_empty_opt) {
                nav.insert(String::from("item_id"), json_str(i));
            }
            meta.insert(String::from("pending_navigate"), JsonValue::Object(nav));
        }
        rt.in_flight_ops
            .insert(op_id.to_wire(), JsonValue::Object(meta));
        rt.save();
    }
}

/// Sync citation ID sets from a `panel_snapshot` response and publish active `ui:panels-v2` panels.
pub fn publish_panel_snapshot_result(
    raw_snapshot: &JsonValue,
    st: &mut WorkbenchState,
    rt: &mut WorkbenchRuntime,
    reopen: bool,
    focus_sources: bool,
    focus_catalog: bool,
) -> Option<String> {
    let raw_snapshot = raw_snapshot
        .get("panel_snapshot")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(raw_snapshot);
    if let Some(stats_val) = raw_snapshot.get("stats") {
        st.stats = CorpusStats::from_json(stats_val);
        if let Some(ck) = raw_snapshot
            .get("corpus_key")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            st.corpus_key = ck.trim().to_string();
        }
        if let Some(v) = raw_snapshot.get("cas_version").and_then(JsonValue::as_u64) {
            st.cas_version = v;
        }
        st.save();
    }

    // Cancel any stale in-flight page or detail patches so they cannot overwrite this fresh snapshot
    for (_, prev_op) in std::mem::take(&mut rt.widget_page_inflight) {
        rt.in_flight_ops.remove(&prev_op);
        if let Some(uid) = UniqueId::from_wire(&prev_op) {
            let _ = cancel(uid);
        }
    }
    for (_, prev_op) in std::mem::take(&mut rt.detail_inflight_by_slot) {
        rt.in_flight_ops.remove(&prev_op);
        if let Some(uid) = UniqueId::from_wire(&prev_op) {
            let _ = cancel(uid);
        }
    }

    if st.active_view == "none" {
        close_panel(PANEL_CATALOG_ID);
        close_panel(PANEL_SOURCES_ID);
        return None;
    }

    let snap = PanelSnapshot::from_json(raw_snapshot, &st.effective_corpus_key());
    sync_widget_pages_from_snapshot(&snap, &st.active_view, rt);
    let jobs = WorkbenchJobsState::load();

    if st.active_view == "full" {
        if st.last_docked_view == "split" {
            let docked = build_sources_panel_with_selection(
                &snap,
                &jobs,
                &st.active_sources_tab,
                false,
                false,
                &rt.last_selected_by_slot,
            );
            let _ = ui::publish(&docked);
        }
        let catalog = build_catalog_panel_with_selection(
            &snap,
            &jobs,
            &st.active_catalog_tab,
            focus_catalog,
            reopen,
            &rt.last_selected_by_slot,
        );
        let _ = ui::publish(&catalog);
    } else {
        close_panel(PANEL_CATALOG_ID);
        let docked = build_sources_panel_with_selection(
            &snap,
            &jobs,
            &st.active_sources_tab,
            focus_sources,
            reopen,
            &rt.last_selected_by_slot,
        );
        let _ = ui::publish(&docked);
    }

    Some(snap.corpus_key)
}

/// Dispatch a server-side `panel_page` query for filter, sort, or scroll-append paging.
fn submit_panel_page(
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
    panel_id: &str,
    widget_id: &str,
    offset: usize,
    ensure_item_id: Option<&str>,
) {
    let Some((_, _, _, pinned_only)) = widget_meta_for_id(widget_id) else {
        return;
    };
    if let Some(prev_op) = rt.widget_page_inflight.remove(widget_id) {
        rt.in_flight_ops.remove(&prev_op);
        if let Some(uid) = UniqueId::from_wire(&prev_op) {
            let _ = cancel(uid);
        }
    }
    let page = page_query_for_widget(rt, widget_id, pinned_only, offset, ensure_item_id);
    let req = json_obj([
        ("action", json_str("panel_page")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("widget_id", json_str(widget_id)),
        ("page", page),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        let wire = op_id.to_wire();
        rt.widget_page_inflight
            .insert(widget_id.to_string(), wire.clone());
        rt.in_flight_ops.insert(
            wire,
            json_obj([
                ("kind", json_str("panel_page")),
                ("panel_id", json_str(panel_id)),
                ("widget_id", json_str(widget_id)),
                ("offset", json_u64(offset as u64)),
            ]),
        );
        rt.save();
    }
}

/// Handle terminal `science.store` response for `"panel_page"` (filter, sort, or page append).
pub fn handle_panel_page_io(
    op_wire: &str,
    meta: &JsonValue,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) {
    let widget_id = meta
        .get("widget_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let panel_id = meta
        .get("panel_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if widget_id.is_empty() || panel_id.is_empty() {
        return;
    }
    if rt
        .widget_page_inflight
        .get(widget_id)
        .map(String::as_str)
        != Some(op_wire)
    {
        return;
    }
    rt.widget_page_inflight.remove(widget_id);

    let outcome = frame.get("outcome");
    if outcome.and_then(|o| o.get("status")).and_then(JsonValue::as_str) != Some("completed") {
        return;
    }
    let Some(res) = outcome.and_then(|o| o.get("res")) else {
        return;
    };
    let Some(page) = res.get("page") else {
        return;
    };
    let Some((_, slot_id, detailed, _)) = widget_meta_for_id(widget_id) else {
        return;
    };

    let offset = page
        .get("offset")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as usize;
    let has_more = page
        .get("has_more")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let raw_items: Vec<&JsonValue> = page
        .get("items")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().collect())
        .unwrap_or_default();

    let has_pinned = res
        .get("stats")
        .map(CorpusStats::from_json)
        .map(|s| s.pinned_sources > 0)
        .unwrap_or(false)
        || raw_items.iter().any(|s| bool_field(s, "pinned"));

    let rendered = match widget_id {
        "sources_table" => build_sources_items_raw(&raw_items, None, false, has_pinned),
        "catalog_table" | "pinned_table" => build_sources_items_raw(&raw_items, None, true, true),
        "claims_table" => build_claims_items_raw(&raw_items, false),
        "catalog_claims_table" => build_claims_items_raw(&raw_items, true),
        "notes_table" => build_notes_items_raw(&raw_items),
        _ => return,
    };

    let item_ids: Vec<String> = raw_items
        .iter()
        .map(|it| str_field(it, "id").to_string())
        .filter(|s| !s.is_empty())
        .collect();

    if offset == 0 {
        if let Some(prev_detail) = rt.detail_inflight_by_slot.remove(slot_id) {
            rt.in_flight_ops.remove(&prev_detail);
            if let Some(uid) = UniqueId::from_wire(&prev_detail) {
                let _ = cancel(uid);
            }
        }
        rt.widget_loaded_ids
            .insert(widget_id.to_string(), item_ids.clone());
        rt.widget_has_more.insert(widget_id.to_string(), has_more);

        let mut patch = Patch::new(panel_id).set_fields(
            widget_id,
            json_obj([("items", JsonValue::Array(rendered))]),
        );

        if let Some(first_id) = item_ids.first() {
            rt.last_selected_by_slot
                .insert(slot_id.to_string(), first_id.clone());
            if let Some(top_detail) = res.get("top_detail").filter(|v| v.as_object().is_some())
                && let Some(card) = build_detail_card_from_response(detailed, top_detail)
            {
                patch = patch.replace_node(slot_id, build_detail_slot(slot_id, card));
            }
        } else {
            patch = patch.replace_node(
                slot_id,
                build_detail_slot(slot_id, UiMarkdown::new("*No matching items.*").into_json()),
            );
        }
        let _ = ui::patch(&patch.into_json());
    } else {
        let loaded = rt
            .widget_loaded_ids
            .entry(widget_id.to_string())
            .or_default();
        let existing: BTreeSet<String> = loaded.iter().cloned().collect();
        let mut append_items = Vec::new();
        for (id, item_json) in item_ids.into_iter().zip(rendered.into_iter()) {
            if !existing.contains(&id) {
                loaded.push(id);
                append_items.push(item_json);
            }
        }
        rt.widget_has_more.insert(widget_id.to_string(), has_more);
        if !append_items.is_empty() {
            let patch = Patch::new(panel_id).list_append(widget_id, append_items);
            let _ = ui::patch(&patch.into_json());
        }
    }
}

/// Dispatch an on-demand, single-item `detail_snapshot` query and cancel any superseded
/// in-flight hydration for the same detail slot so rapid scrolling never flickers.
fn submit_detail_snapshot(
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
    panel_id: &str,
    slot: &str,
    item_id: &str,
    detailed: bool,
) {
    let clean_item = item_id.trim();
    if clean_item.is_empty() || slot.is_empty() {
        return;
    }
    if let Some(prev_op) = rt.detail_inflight_by_slot.remove(slot) {
        rt.in_flight_ops.remove(&prev_op);
        if let Some(uid) = UniqueId::from_wire(&prev_op) {
            let _ = cancel(uid);
        }
    }
    let kind = if clean_item == "__bibtex__" {
        "bibtex"
    } else if clean_item.starts_with("span_") {
        "span"
    } else if clean_item.starts_with("note_") {
        "note"
    } else {
        "source"
    };
    let req = json_obj([
        ("action", json_str("detail_snapshot")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("item_id", json_str(clean_item)),
        ("kind", json_str(kind)),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        let wire = op_id.to_wire();
        rt.detail_inflight_by_slot
            .insert(slot.to_string(), wire.clone());
        rt.in_flight_ops.insert(
            wire,
            json_obj([
                ("kind", json_str("panel_detail_patch")),
                ("panel_id", json_str(panel_id)),
                ("slot", json_str(slot)),
                ("item_id", json_str(clean_item)),
                ("detailed", JsonValue::Bool(detailed)),
            ]),
        );
        rt.save();
    }
}

fn build_detail_card_from_response(detailed: bool, raw_res: &JsonValue) -> Option<JsonValue> {
    let res = raw_res
        .get("detail")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(raw_res);
    let kind = res.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    if !res.get("found").and_then(JsonValue::as_bool).unwrap_or(false) {
        return None;
    }
    let source_ids = parse_id_set(res, "source_ids");
    let span_ids = parse_id_set(res, "span_ids");
    let note_ids = parse_id_set(res, "note_ids");

    let card = match kind {
        "source" => {
            let src = res.get("source")?;
            let spans: Vec<&JsonValue> = res
                .get("spans")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            let notes: Vec<&JsonValue> = res
                .get("notes")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            let artifacts: Vec<&JsonValue> = res
                .get("artifacts")
                .and_then(JsonValue::as_array)
                .map(|a| a.iter().collect())
                .unwrap_or_default();
            let bib = res.get("bibtex").and_then(JsonValue::as_str);
            build_source_detail_card(
                src,
                &spans,
                &notes,
                &artifacts,
                bib,
                &source_ids,
                &span_ids,
                &note_ids,
                detailed,
            )
        }
        "span" => {
            let sp = res.get("span")?;
            let parent_src = res.get("source").filter(|v| v.as_object().is_some());
            build_claim_detail_card(
                sp,
                parent_src,
                &source_ids,
                &span_ids,
                &note_ids,
                detailed,
            )
        }
        "note" => {
            let nt = res.get("note")?;
            build_note_detail_card(nt, &source_ids, &span_ids, &note_ids)
        }
        _ => return None,
    };
    Some(card)
}

/// Build an in-place `ui::patch` document from a `detail_snapshot` query response.
pub fn build_detail_patch_from_response(
    panel_id: &str,
    slot: &str,
    detailed: bool,
    raw_res: &JsonValue,
) -> Option<JsonValue> {
    let res = raw_res
        .get("detail")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(raw_res);
    let kind = res.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    if kind == "bibtex" {
        let bib_doc = res
            .get("bibtex_document")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let md = build_bibtex_markdown(bib_doc);
        return Some(
            Patch::new(panel_id)
                .set_fields(slot, json_obj([("content", json_str(md))]))
                .into_json(),
        );
    }

    let card = build_detail_card_from_response(detailed, res)?;
    Some(
        Patch::new(panel_id)
            .replace_node(slot, build_detail_slot(slot, card))
            .into_json(),
    )
}

/// Handle terminal `science.corpus.query` response for `"panel_detail_patch"`.
pub fn handle_detail_patch_io(
    op_wire: &str,
    meta: &JsonValue,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) {
    let slot = meta.get("slot").and_then(JsonValue::as_str).unwrap_or("");
    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
    let detailed = meta
        .get("detailed")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    if slot.is_empty() || panel_id.is_empty() {
        return;
    }
    // Discard stale responses if a newer selection already superseded this slot.
    if rt
        .detail_inflight_by_slot
        .get(slot)
        .map(String::as_str)
        != Some(op_wire)
    {
        return;
    }
    rt.detail_inflight_by_slot.remove(slot);

    let outcome = frame.get("outcome");
    if outcome.and_then(|o| o.get("status")).and_then(JsonValue::as_str) != Some("completed") {
        return;
    }
    let Some(res) = outcome.and_then(|o| o.get("res")) else {
        return;
    };
    if let Some(patch_doc) = build_detail_patch_from_response(panel_id, slot, detailed, res) {
        let _ = ui::patch(&patch_doc);
    }
}

/// Resolve an item ID for a pending navigation (maps `note_XX` -> first linked source when
/// navigating into `science.catalog`, matching v1 `meta.full_uri`).
pub fn resolve_pending_nav_item(
    raw_snapshot: &JsonValue,
    nav_panel: &str,
    raw_item: Option<&str>,
) -> Option<String> {
    let item = raw_item.and_then(non_empty_opt)?;
    let snap = PanelSnapshot::from_json(raw_snapshot, "");
    if nav_panel == PANEL_CATALOG_ID {
        if item.starts_with("note_") {
            return snap.first_linked_source_for_note(item);
        }
        if snap.sources_by_id.contains_key(item) || snap.span_ids.contains(item) {
            return Some(item.to_string());
        }
        return None;
    }
    if snap.sources_by_id.contains_key(item)
        || snap.span_ids.contains(item)
        || snap.note_ids.contains(item)
    {
        return Some(item.to_string());
    }
    None
}

// =========================================================================
// `l3.frontend.ui_action` Handler (`science.*` panels)
// =========================================================================

pub fn target_ids_from_action(payload: &JsonValue) -> Vec<String> {
    if let Some(inner) = payload.get("payload") {
        for k in ["span_id", "source_id", "item_id"] {
            if let Some(s) = inner.get(k).and_then(JsonValue::as_str)
                && !s.trim().is_empty()
            {
                return vec![s.trim().to_string()];
            }
        }
    }
    if let Some(arr) = payload.get("selected_ids").and_then(JsonValue::as_array) {
        let ids: Vec<String> = arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if !ids.is_empty() {
            return ids;
        }
    }
    if let Some(iid) = payload.get("item_id").and_then(JsonValue::as_str)
        && !iid.trim().is_empty()
    {
        return vec![iid.trim().to_string()];
    }
    // Fallback when user focused the detail pane (`detail_md.<item_id>`) before pressing a shortcut
    if let Some(wid) = payload.get("widget_id").and_then(JsonValue::as_str)
        && let Some(item_id) = wid.trim().strip_prefix("detail_md.")
        && !item_id.is_empty()
    {
        return vec![item_id.to_string()];
    }
    Vec::new()
}

fn submit_panel_mutation(
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
    panel_id: &str,
    mut_payload: JsonValue,
    severity: &str,
) {
    let selected_ids = collect_selected_ids_for_snapshot(rt, None);
    let include_bib = st.active_view == "full" && st.active_catalog_tab == "bibtex";
    let src_wid = if st.active_view == "full" {
        "catalog_table"
    } else {
        "sources_table"
    };
    let sp_wid = if st.active_view == "full" {
        "catalog_claims_table"
    } else {
        "claims_table"
    };
    let req = json_obj([
        ("action", json_str("mutate")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("op", json_str("panel_mutation")),
        ("payload", mut_payload),
        ("max_span_chars", json_i64(rt.config.max_span_chars)),
        ("include_panel_snapshot", JsonValue::Bool(true)),
        ("selected_ids", JsonValue::Array(selected_ids)),
        ("include_bibtex_doc", JsonValue::Bool(include_bib)),
        (
            "sources_page",
            page_query_for_widget(rt, src_wid, false, 0, None),
        ),
        (
            "pinned_page",
            page_query_for_widget(rt, "pinned_table", true, 0, None),
        ),
        (
            "spans_page",
            page_query_for_widget(rt, sp_wid, false, 0, None),
        ),
        (
            "notes_page",
            page_query_for_widget(rt, "notes_table", false, 0, None),
        ),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            let mut meta = BTreeMap::new();
            meta.insert(String::from("kind"), json_str("panel_mutation"));
            meta.insert(String::from("panel_id"), json_str(panel_id));
            meta.insert(String::from("severity"), json_str(severity));
            rt.in_flight_ops
                .insert(op_id.to_wire(), JsonValue::Object(meta));
            rt.save();
        }
        Err(_) => {
            emit_panel_notice_with_severity(
                panel_id,
                "Corpus driver unavailable; panel mutation not applied.",
                "error",
            );
        }
    }
}

/// Handle `l3.frontend.ui_action` messages targeting `science.*` panels.
/// Returns `true` if handled (belongs to `science.`).
pub fn handle_ui_panel_action(payload: &JsonValue) -> bool {
    let panel_id = payload
        .get("panel_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !panel_id.starts_with("science.") {
        return false;
    }

    let kind = payload.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let tab_id = payload
        .get("tab_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let item_id = payload
        .get("item_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let mut st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();

    match kind {
        "tab" | "tab_changed" => {
            if panel_id == PANEL_SOURCES_ID && VALID_SOURCES_TABS.contains(&tab_id) {
                st.active_sources_tab = tab_id.to_string();
                st.save();
            } else if panel_id == PANEL_CATALOG_ID && VALID_CATALOG_TABS.contains(&tab_id) {
                st.active_catalog_tab = tab_id.to_string();
                st.save();
                if tab_id == "bibtex" {
                    submit_detail_snapshot(
                        &st,
                        &mut rt,
                        PANEL_CATALOG_ID,
                        "catalog_bibtex_md",
                        "__bibtex__",
                        true,
                    );
                }
            }
            return true;
        }
        "closed" => {
            if panel_id == PANEL_CATALOG_ID {
                close_panel(PANEL_CATALOG_ID);
                if st.last_docked_view == "split" {
                    st.active_view = String::from("split");
                    st.save();
                    request_panel_refresh(&mut st, &mut rt, true, false, false);
                } else {
                    st.active_view = String::from("none");
                    st.save();
                }
            } else if panel_id == PANEL_SOURCES_ID {
                close_panel(PANEL_SOURCES_ID);
                st.last_docked_view = String::from("none");
                if st.active_view == "split" {
                    st.active_view = String::from("none");
                }
                st.save();
            }
            return true;
        }
        "navigate" => {
            let nav_item = non_empty_opt(item_id);
            if panel_id == PANEL_CATALOG_ID {
                if VALID_CATALOG_TABS.contains(&tab_id) {
                    st.active_catalog_tab = tab_id.to_string();
                } else if item_id.starts_with("span_") {
                    st.active_catalog_tab = String::from("claims");
                } else if item_id.starts_with("src_") || item_id.starts_with("note_") {
                    st.active_catalog_tab = String::from("all");
                }
                st.active_view = String::from("full");
                st.save();
                let target_tab = st.active_catalog_tab.clone();
                request_panel_refresh_with_navigate(
                    &mut st,
                    &mut rt,
                    true,
                    false,
                    true,
                    Some((PANEL_CATALOG_ID, Some(&target_tab), nav_item)),
                );
            } else {
                if VALID_SOURCES_TABS.contains(&tab_id) {
                    st.active_sources_tab = tab_id.to_string();
                } else if item_id.starts_with("span_") {
                    st.active_sources_tab = String::from("claims");
                } else if item_id.starts_with("note_") {
                    st.active_sources_tab = String::from("notes");
                } else if item_id.starts_with("src_") {
                    st.active_sources_tab = String::from("sources");
                }
                st.active_view = String::from("split");
                st.last_docked_view = String::from("split");
                st.save();
                let target_tab = st.active_sources_tab.clone();
                request_panel_refresh_with_navigate(
                    &mut st,
                    &mut rt,
                    true,
                    true,
                    false,
                    Some((PANEL_SOURCES_ID, Some(&target_tab), nav_item)),
                );
            }
            return true;
        }
        "filter" => {
            let widget_id = payload
                .get("widget_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .trim();
            if widget_meta_for_id(widget_id).is_some() {
                let query = payload
                    .get("payload")
                    .and_then(|p| p.get("query"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let prev = rt
                    .widget_query
                    .get(widget_id)
                    .map(String::as_str)
                    .unwrap_or("");
                if prev != query {
                    rt.widget_query.insert(widget_id.to_string(), query);
                    submit_panel_page(&st, &mut rt, panel_id, widget_id, 0, None);
                }
            }
            return true;
        }
        "sort" => {
            let widget_id = payload
                .get("widget_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .trim();
            if widget_meta_for_id(widget_id).is_some() {
                let sort_obj = payload.get("payload").and_then(|p| p.get("sort"));
                let col = sort_obj
                    .and_then(|s| s.get("column"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let dir = sort_obj
                    .and_then(|s| s.get("direction"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("asc")
                    .trim()
                    .to_string();
                let prev_col = rt
                    .widget_sort_col
                    .get(widget_id)
                    .map(String::as_str)
                    .unwrap_or("");
                let prev_dir = rt
                    .widget_sort_dir
                    .get(widget_id)
                    .map(String::as_str)
                    .unwrap_or("");
                if prev_col != col || prev_dir != dir {
                    rt.widget_sort_col.insert(widget_id.to_string(), col);
                    rt.widget_sort_dir.insert(widget_id.to_string(), dir);
                    submit_panel_page(&st, &mut rt, panel_id, widget_id, 0, None);
                }
            }
            return true;
        }
        "action" => {}
        _ => return true,
    }

    let action_id = payload
        .get("action_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let targets = target_ids_from_action(payload);
    let source_targets: Vec<String> = targets
        .iter()
        .filter(|t| t.starts_with("src_"))
        .cloned()
        .collect();
    let span_targets: Vec<String> = targets
        .iter()
        .filter(|t| t.starts_with("span_"))
        .cloned()
        .collect();

    match action_id {
        "select_item" => {
            let slot = payload
                .get("payload")
                .and_then(|p| p.get("slot"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .trim();
            let widget_id = payload
                .get("payload")
                .and_then(|p| p.get("widget_id"))
                .and_then(JsonValue::as_str)
                .or_else(|| payload.get("widget_id").and_then(JsonValue::as_str))
                .or_else(|| widget_id_for_slot(slot))
                .unwrap_or("")
                .trim();
            let chosen = non_empty_opt(item_id).or_else(|| targets.first().map(String::as_str));
            if let Some(chosen_id) = chosen
                && !slot.is_empty()
            {
                let detailed = panel_id == PANEL_CATALOG_ID;
                rt.last_selected_by_slot
                    .insert(slot.to_string(), chosen_id.to_string());
                submit_detail_snapshot(&st, &mut rt, panel_id, slot, chosen_id, detailed);
                // Tail-proximity auto-append: prefetch next 200-row page when nearing end
                if !widget_id.is_empty()
                    && rt.widget_has_more.get(widget_id).copied().unwrap_or(false)
                    && !rt.widget_page_inflight.contains_key(widget_id)
                    && let Some(loaded) = rt.widget_loaded_ids.get(widget_id)
                    && let Some(pos) = loaded.iter().position(|id| id == chosen_id)
                    && pos + 20 >= loaded.len()
                {
                    let next_offset = loaded.len();
                    submit_panel_page(&st, &mut rt, panel_id, widget_id, next_offset, None);
                }
            }
        }
        "open_full" => {
            let first_target = targets.first().map(String::as_str).or(non_empty_opt(item_id));
            let target_tab =
                if tab_id == "claims" || first_target.is_some_and(|t| t.starts_with("span_")) {
                    "claims"
                } else {
                    "all"
                };
            st.active_catalog_tab = target_tab.to_string();
            st.active_view = String::from("full");
            st.save();
            let pending_nav = Some((PANEL_CATALOG_ID, Some(target_tab), first_target));
            request_panel_refresh_with_navigate(&mut st, &mut rt, true, false, true, pending_nav);
        }
        "open_split" | "show_sources" => {
            close_panel(PANEL_CATALOG_ID);
            st.active_view = String::from("split");
            st.last_docked_view = String::from("split");
            st.save();
            request_panel_refresh(&mut st, &mut rt, true, true, false);
        }
        "open_note" => {
            // Safely transition from fullscreen `science.catalog` to docked `science.sources` notes tab
            close_panel(PANEL_CATALOG_ID);
            st.active_sources_tab = String::from("notes");
            st.active_view = String::from("split");
            st.last_docked_view = String::from("split");
            st.save();
            let target_note = targets
                .first()
                .map(String::as_str)
                .or(non_empty_opt(item_id));
            request_panel_refresh_with_navigate(
                &mut st,
                &mut rt,
                true,
                true,
                false,
                Some((PANEL_SOURCES_ID, Some("notes"), target_note)),
            );
        }
        "insert_cite" => {
            if targets.is_empty() {
                let msg = "Select a source, span, or note to insert a citation.";
                emit_panel_notice_with_severity(panel_id, msg, "warn");
                return true;
            }
            let cite = format!("[{}]", targets.join(", "));
            emit_panel_insert(panel_id, &cite, false);
        }
        "toggle_pin" => {
            if source_targets.is_empty() {
                emit_panel_notice_with_severity(panel_id, "Select a source to pin or unpin.", "warn");
                return true;
            }
            submit_panel_mutation(
                &st,
                &mut rt,
                panel_id,
                json_obj([
                    ("action", json_str("toggle_pin")),
                    (
                        "target_ids",
                        JsonValue::Array(source_targets.iter().map(json_str).collect()),
                    ),
                ]),
                "info",
            );
        }
        "verify_source" => {
            if !source_targets.is_empty() {
                for sid in &source_targets {
                    crate::workers::launch_verify_from_panel(sid, panel_id);
                }
            } else if !span_targets.is_empty() {
                submit_panel_mutation(
                    &st,
                    &mut rt,
                    panel_id,
                    json_obj([
                        ("action", json_str("cycle_status")),
                        (
                            "target_ids",
                            JsonValue::Array(span_targets.iter().map(json_str).collect()),
                        ),
                    ]),
                    "info",
                );
            } else {
                emit_panel_notice_with_severity(
                    panel_id,
                    "Select a source to dispatch verification.",
                    "warn",
                );
            }
        }
        "manual_verify" | "cycle_verify" => {
            if !source_targets.is_empty() {
                if source_targets.len() == 1 {
                    submit_panel_mutation(
                        &st,
                        &mut rt,
                        panel_id,
                        json_obj([
                            ("action", json_str("cycle_status")),
                            (
                                "target_ids",
                                JsonValue::Array(source_targets.iter().map(json_str).collect()),
                            ),
                            ("actor", json_str("human")),
                            (
                                "reason",
                                json_str("Manual status override from workbench panel."),
                            ),
                        ]),
                        "info",
                    );
                } else {
                    submit_panel_mutation(
                        &st,
                        &mut rt,
                        panel_id,
                        json_obj([
                            ("action", json_str("batch_toggle_verified")),
                            (
                                "target_ids",
                                JsonValue::Array(source_targets.iter().map(json_str).collect()),
                            ),
                            ("actor", json_str("human")),
                            (
                                "reason",
                                json_str("Manual batch status override from workbench panel."),
                            ),
                        ]),
                        "info",
                    );
                }
            } else if !span_targets.is_empty() {
                submit_panel_mutation(
                    &st,
                    &mut rt,
                    panel_id,
                    json_obj([
                        ("action", json_str("cycle_status")),
                        (
                            "target_ids",
                            JsonValue::Array(span_targets.iter().map(json_str).collect()),
                        ),
                    ]),
                    "info",
                );
            } else {
                emit_panel_notice_with_severity(
                    panel_id,
                    "Select a source or claim to manually override status.",
                    "warn",
                );
            }
        }
        "ask_interactive" => {
            let target_id = source_targets
                .first()
                .or_else(|| span_targets.first())
                .cloned()
                .unwrap_or_default();
            if target_id.is_empty() {
                emit_panel_notice_with_severity(
                    panel_id,
                    "Select a source with tracked full text or abstract to open an interactive reader.",
                    "warn",
                );
                return true;
            }
            crate::workers::launch_interactive_reader(&target_id, panel_id);
        }
        "mark_supported" => {
            if span_targets.is_empty() {
                emit_panel_notice_with_severity(panel_id, "Select a claim to mark supported.", "warn");
                return true;
            }
            let mut statuses = BTreeMap::new();
            for tid in &span_targets {
                statuses.insert(tid.clone(), json_str("supported"));
            }
            submit_panel_mutation(
                &st,
                &mut rt,
                panel_id,
                json_obj([
                    ("action", json_str("set_span_status")),
                    ("statuses", JsonValue::Object(statuses)),
                ]),
                "info",
            );
        }
        "mark_disputed" => {
            if !span_targets.is_empty() {
                let mut statuses = BTreeMap::new();
                for tid in &span_targets {
                    statuses.insert(tid.clone(), json_str("disputed"));
                }
                submit_panel_mutation(
                    &st,
                    &mut rt,
                    panel_id,
                    json_obj([
                        ("action", json_str("set_span_status")),
                        ("statuses", JsonValue::Object(statuses)),
                    ]),
                    "warn",
                );
            } else if !source_targets.is_empty() {
                submit_panel_mutation(
                    &st,
                    &mut rt,
                    panel_id,
                    json_obj([
                        ("action", json_str("set_source_status")),
                        (
                            "target_ids",
                            JsonValue::Array(source_targets.iter().map(json_str).collect()),
                        ),
                        ("status", json_str("conflict")),
                        ("actor", json_str("human")),
                        ("reason", json_str("Marked conflict from panel.")),
                    ]),
                    "warn",
                );
            } else {
                emit_panel_notice_with_severity(
                    panel_id,
                    "Select a claim or source to mark disputed/conflict.",
                    "warn",
                );
            }
        }
        "copy_bib" => {
            let on_bib_tab = tab_id == "bibtex"
                || (tab_id.is_empty()
                    && panel_id == PANEL_CATALOG_ID
                    && st.active_catalog_tab == "bibtex");
            let mut req_map = BTreeMap::new();
            req_map.insert(String::from("action"), json_str("export_bibtex"));
            req_map.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !on_bib_tab && !bib_targets.is_empty() {
                req_map.insert(
                    String::from("source_ids"),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            match submit_json(EFFECT_SCIENCE_STORE, &JsonValue::Object(req_map)) {
                Ok(op_id) => {
                    rt.in_flight_ops.insert(
                        op_id.to_wire(),
                        json_obj([
                            ("kind", json_str("panel_copy_bib")),
                            ("panel_id", json_str(panel_id)),
                        ]),
                    );
                    rt.save();
                }
                Err(_) => {
                    emit_panel_notice_with_severity(
                        panel_id,
                        "Failed to copy BibTeX: corpus driver unavailable.",
                        "error",
                    );
                }
            }
        }
        "export_bib" => {
            let raw_path = payload
                .get("payload")
                .and_then(|p| p.get("path"))
                .and_then(JsonValue::as_str)
                .unwrap_or("sources.bib");
            let export_path = resolve_export_path(raw_path);
            let mut req_map = BTreeMap::new();
            req_map.insert(String::from("action"), json_str("export_bibtex"));
            req_map.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
            req_map.insert(String::from("export_path"), json_str(&export_path));
            req_map.insert(String::from("cwd"), json_str(current_session_cwd()));
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !bib_targets.is_empty() {
                req_map.insert(
                    String::from("source_ids"),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            match submit_json(EFFECT_SCIENCE_STORE, &JsonValue::Object(req_map)) {
                Ok(op_id) => {
                    rt.in_flight_ops.insert(
                        op_id.to_wire(),
                        json_obj([
                            ("kind", json_str("panel_export_bib")),
                            ("panel_id", json_str(panel_id)),
                            ("export_path", json_str(&export_path)),
                        ]),
                    );
                    rt.save();
                    let msg = format!("Exporting BibTeX to {export_path}...");
                    emit_panel_notice_with_severity(panel_id, &msg, "info");
                }
                Err(_) => {
                    emit_panel_notice_with_severity(
                        panel_id,
                        "Failed to export BibTeX: corpus driver unavailable.",
                        "error",
                    );
                }
            }
        }
        _ => {}
    }

    true
}

pub fn resolve_export_path(raw: &str) -> String {
    let clean = raw.trim();
    let file = if clean.is_empty() {
        "sources.bib"
    } else {
        clean
    };
    if file.starts_with('/') || file.starts_with('~') {
        return file.to_string();
    }
    let cwd = current_session_cwd();
    if cwd.is_empty() {
        file.to_string()
    } else {
        format!("{}/{}", cwd.trim_end_matches('/'), file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use azo_plugin_sdk::parse_json_str;

    fn sample_snapshot_json() -> JsonValue {
        parse_json_str(
            r#"{
                "corpus_key": "scaling-2026",
                "stats": {
                    "sources": 2,
                    "verified_sources": 1,
                    "verifying_sources": 0,
                    "fulltext_sources": 1,
                    "pinned_sources": 1,
                    "spans": 2,
                    "supported_spans": 1,
                    "disputed_spans": 0,
                    "stale_spans": 1,
                    "notes": 1
                },
                "source_ids": ["src_01", "src_02"],
                "span_ids": ["span_01", "span_02"],
                "note_ids": ["note_01"],
                "sources": [
                    {
                        "id": "src_01",
                        "title": "Human-First Card Layout Paper",
                        "authors": "Alice Smith, Bob Jones",
                        "year": 2026,
                        "venue": "ACL 2026",
                        "citations": 42,
                        "doi": "10.1234/acl.2026.1",
                        "tags": ["scaling", "eval"],
                        "pinned": true,
                        "verification_status": "verified",
                        "access_tier": "full_text",
                        "url": "https://example.org/paper",
                        "abstract": "This abstract explains the core contribution clearly.",
                        "abstract_chars": 0,
                        "findings": "Main empirical finding referencing [src_02].",
                        "notes": "Researcher takeaway referencing [span_01] and [note_01].",
                        "fulltext_sha256": "abc123",
                        "fulltext_chars": 50000,
                        "fulltext_lines": 800,
                        "source_format": "pdf_text",
                        "local_path": "/Users/researcher/papers/p1.pdf",
                        "verification_summary": "Cross-checked across OpenAlex and Crossref.",
                        "verification_sources": ["https://openalex.org/W1", "crossref"],
                        "verification_log": [
                            {"timestamp": "2026-12-16", "actor": "science-verifier", "status": "verified", "reason": "ok"}
                        ],
                        "reader_log": [
                            {"timestamp": "2026-12-16", "status": "completed", "job_id": "sciask_1", "buffer_id": "buf_1", "summary": "Read."}
                        ]
                    },
                    {
                        "id": "src_02",
                        "title": "Second Unverified Paper",
                        "authors": "Carol Lee",
                        "year": 2024,
                        "venue": "   ",
                        "pinned": false,
                        "verification_status": "unverified",
                        "access_tier": "abstract_only",
                        "abstract": "Short abstract.",
                        "local_path": "/tmp/scratch_p2.pdf"
                    }
                ],
                "spans": [
                    {
                        "id": "span_01",
                        "source_id": "src_01",
                        "claim": "Core quantitative claim.",
                        "quote": "Verbatim paragraph proving the claim in full.",
                        "location": "Section 3",
                        "mode": "regex_buffer",
                        "target_buffer": "fulltext",
                        "start_regex": "Verbatim",
                        "end_regex": "full\\.",
                        "line_start": 10,
                        "line_end": 12,
                        "verification_status": "supported",
                        "verifier_notes": "Confirmed directly against [src_01]."
                    },
                    {
                        "id": "span_02",
                        "source_id": "src_01",
                        "claim": "Stale claim.",
                        "quote": "",
                        "location": "",
                        "mode": "regex_buffer",
                        "target_buffer": "fulltext",
                        "line_start": 25,
                        "verification_status": "stale",
                        "stale_reason": "Text changed after re-ingestion."
                    }
                ],
                "notes": [
                    {
                        "id": "note_01",
                        "title": "Cross-Paper Note",
                        "body": "Links [src_01] and [src_02].",
                        "source_ids": ["src_01"],
                        "created_at": "2026-12-16T00:00:00Z"
                    }
                ],
                "bibtex_by_source": {
                    "src_01": "@inproceedings{smith2026human,\n  title={Human-First Card Layout Paper}\n}",
                    "src_02": "@inproceedings{lee2024second,\n  title={Second Unverified Paper}\n}"
                },
                "bibtex_document": "@inproceedings{smith2026human,\n  title={Human-First Card Layout Paper}\n}\n\n@inproceedings{lee2024second,\n  title={Second Unverified Paper}\n}\n"
            }"#,
        )
        .unwrap()
    }

    fn slot_card(tab_obj: &JsonValue) -> &JsonValue {
        // tab.body = row([left(col([list])), right(col([slot(col([card]))]))])
        let right = &tab_obj
            .get("body")
            .unwrap()
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[1];
        let slot = &right.get("children").unwrap().as_array().unwrap()[0];
        &slot.get("children").unwrap().as_array().unwrap()[0]
    }

    fn tab_slot(tab_obj: &JsonValue) -> &JsonValue {
        let right = &tab_obj
            .get("body")
            .unwrap()
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[1];
        &right.get("children").unwrap().as_array().unwrap()[0]
    }

    fn detail_markdown(detail_card: &JsonValue) -> &str {
        // detail_card = col([scroll_body(col([header, markdown])), action_bar])
        let scroll_body = &detail_card.get("children").unwrap().as_array().unwrap()[0];
        assert_eq!(scroll_body.get("scroll").and_then(JsonValue::as_bool), Some(true));
        scroll_body.get("children").unwrap().as_array().unwrap()[1]
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap()
    }

    #[test]
    fn sources_panel_v2_single_row_header_tabs_slot_and_detail_order() {
        let raw = sample_snapshot_json();
        let snap = PanelSnapshot::from_json(&raw, "scaling-2026");
        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs.insert(
            String::from("sciver_1"),
            crate::state::WorkerJobRecord {
                job_id: String::from("sciver_1"),
                job_type: String::from("verify"),
                source_id: String::from("src_02"),
                source_label: String::from("src_02"),
                child_session_id: String::from("child_1"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::new(),
                text_sha256: String::new(),
                question_count: 0,
                is_resume: false,
                contract_seq: 1,
                active_op_id: None,
                summary: String::new(),
                error: String::new(),
                created_seq: 1,
                finished_seq: None,
            },
        );
        // Interactive reader must NOT count as active background worker in badge
        jobs.active_jobs.insert(
            String::from("sciread_int"),
            crate::state::WorkerJobRecord {
                job_id: String::from("sciread_int"),
                job_type: String::from("interactive"),
                source_id: String::from("src_01"),
                source_label: String::from("src_01"),
                child_session_id: String::from("child_2"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::new(),
                text_sha256: String::new(),
                question_count: 0,
                is_resume: false,
                contract_seq: 1,
                active_op_id: None,
                summary: String::new(),
                error: String::new(),
                created_seq: 2,
                finished_seq: None,
            },
        );

        let panel = build_sources_panel(&snap, &jobs, "sources", false, true);
        assert_eq!(panel.get("panel_id").and_then(JsonValue::as_str), Some("science.sources"));
        assert_eq!(panel.get("surface").and_then(JsonValue::as_str), Some("bottom"));
        assert_eq!(panel.get("title").and_then(JsonValue::as_str), Some("Science Workbench"));
        assert_eq!(panel.get("reopen").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            panel.get("badge").and_then(JsonValue::as_str),
            Some("1/2 verified · 1 full text · 1 stale · 1 active")
        );
        assert_eq!(
            panel.get("collapsed_summary").and_then(JsonValue::as_str),
            Some("(1/2 verified · 1 full text · 1 stale · 1 active) · 2 spans · 1 note")
        );
        // Combined single-row header+tabs hides built-in chrome header while keeping flush top lip
        // that highlights with `accent` when focused.
        let chrome = panel.get("chrome").unwrap();
        assert_eq!(chrome.get("border").and_then(JsonValue::as_str), Some("lip"));
        assert_eq!(
            chrome
                .get("border_tone")
                .and_then(|t| t.get("default"))
                .and_then(JsonValue::as_str),
            Some("dock_border")
        );
        assert_eq!(
            chrome
                .get("border_tone")
                .and_then(|t| t.get("focused"))
                .and_then(JsonValue::as_str),
            Some("accent")
        );
        assert_eq!(chrome.get("show_header").and_then(JsonValue::as_bool), Some(false));
        assert_eq!(chrome.get("collapsible").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(chrome.get("closable").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(chrome.get("close_on_esc").and_then(JsonValue::as_bool), Some(false));

        // `insert_cite` on docked bottom panel must NOT bind shadowed `i` key;
        // `full_view` (`f`/`F`) is marked `global: true` so it works from NORMAL mode without Tab.
        let actions = panel.get("actions").unwrap().as_array().unwrap();
        assert_eq!(actions.len(), 8);
        let ins_act = actions
            .iter()
            .find(|a| a.get("id").and_then(JsonValue::as_str) == Some("insert_cite"))
            .unwrap();
        assert!(ins_act.get("key").is_none());
        let full_act = actions
            .iter()
            .find(|a| a.get("id").and_then(JsonValue::as_str) == Some("full_view"))
            .unwrap();
        assert_eq!(full_act.get("key").and_then(JsonValue::as_str), Some("f"));
        assert_eq!(full_act.get("global").and_then(JsonValue::as_bool), Some(true));

        // Tabs carry leading title, trailing flash+collapse+close, separator "│", flat active_bg
        let root_children = panel.get("root").unwrap().get("children").unwrap().as_array().unwrap();
        let tabs = &root_children[0];
        assert_eq!(tabs.get("separator").and_then(JsonValue::as_str), Some("│"));
        assert_eq!(tabs.get("active_bg").and_then(JsonValue::as_str), Some("popup"));
        assert_eq!(tabs.get("active_tone").and_then(JsonValue::as_str), Some("accent"));
        let leading_str = stringify_json(tabs.get("leading").unwrap());
        assert!(leading_str.contains("Science Workbench"));
        assert!(leading_str.contains("toggle_collapse"));
        let trailing_str = stringify_json(tabs.get("trailing").unwrap());
        assert!(trailing_str.contains("\"flash\""));
        assert!(trailing_str.contains("toggle_collapse"));
        assert!(trailing_str.contains("close_panel"));

        let tab_arr = tabs.get("tabs").unwrap().as_array().unwrap();
        assert_eq!(tab_arr.len(), 3);
        for t in tab_arr {
            assert_eq!(t.get("lazy").and_then(JsonValue::as_bool), Some(true));
        }

        // List rows carry ZERO inline detail trees; selection triggers on_select -> slot hydration
        let sources_list = &tab_arr[0].get("body").unwrap().get("children").unwrap().as_array().unwrap()[0]
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0];
        let on_sel = sources_list.get("on_select").unwrap();
        assert_eq!(on_sel.get("action_id").and_then(JsonValue::as_str), Some("select_item"));
        assert_eq!(
            on_sel.get("payload").and_then(|p| p.get("slot")).and_then(JsonValue::as_str),
            Some(SLOT_SOURCES)
        );
        let items = sources_list.get("items").unwrap().as_array().unwrap();
        for it in items {
            assert!(it.get("detail").is_none(), "list items must not embed inline detail trees");
        }

        // Initial detail card lives inside named `detail_slot.sources` for top-sorted `src_01`
        assert_eq!(tab_slot(&tab_arr[0]).get("id").and_then(JsonValue::as_str), Some(SLOT_SOURCES));
        let src1_detail = slot_card(&tab_arr[0]);
        let scroll_body = &src1_detail.get("children").unwrap().as_array().unwrap()[0];
        assert_eq!(scroll_body.get("id").and_then(JsonValue::as_str), Some("detail_md.src_01"));
        let action_bar = &src1_detail.get("children").unwrap().as_array().unwrap()[1];
        assert_eq!(action_bar.get("dir").and_then(JsonValue::as_str), Some("first_fit"));
        // Pinned source shows exact per-item "unpin" button
        assert!(stringify_json(action_bar).contains("\"unpin\""));

        let md = detail_markdown(src1_detail);
        let pos_abs = md.find("### Abstract").unwrap();
        let pos_find = md.find("### Key Findings").unwrap();
        let pos_spans = md.find("### Attributed Claims & Spans").unwrap();
        let pos_lnotes = md.find("### Linked Notes").unwrap();
        let pos_notes = md.find("### Notes").unwrap();
        let pos_prov = md.find("### Verification Provenance").unwrap();
        let pos_runs = md.find("### Reader Runs").unwrap();
        let pos_bufs = md.find("### Tracked Text Buffers").unwrap();
        assert!(pos_abs < pos_find && pos_find < pos_spans && pos_spans < pos_lnotes);
        assert!(pos_lnotes < pos_notes && pos_notes < pos_prov && pos_prov < pos_runs && pos_runs < pos_bufs);
        assert!(md.contains("50,000 chars, 800 lines"));
        assert!(md.contains("53 chars"));
        assert!(md.contains("/Users/researcher/papers/p1.pdf"));
        assert!(md.contains("azo://panel/science.sources/tab/sources/item/src_02"));
        assert!(md.contains("azo://panel/science.sources/tab/claims/item/span_01"));
        assert!(md.contains("azo://panel/science.sources/tab/notes/item/note_01"));

        // Whitespace-only venue displays as "—" and ephemeral /tmp path is hidden on src_02
        assert_eq!(
            items[1].get("cells").unwrap().get("venue").and_then(JsonValue::as_str),
            Some("—")
        );
        let src2_detail = build_source_detail(&snap, "src_02", false).unwrap();
        let src2_md = detail_markdown(&src2_detail);
        assert!(!src2_md.contains("/tmp/scratch_p2.pdf"));

        // Claim with line_start=25, line_end=None formats cleanly as "L25" (never "L25-L")
        let claims_list = &tab_arr[1].get("body").unwrap().get("children").unwrap().as_array().unwrap()[0]
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0];
        let claim2 = &claims_list.get("items").unwrap().as_array().unwrap()[1];
        assert_eq!(
            claim2.get("cells").unwrap().get("location").and_then(JsonValue::as_str),
            Some("L25")
        );
    }

    #[test]
    fn catalog_panel_v2_in_place_links_multi_checkbox_and_detail_patch() {
        let raw = sample_snapshot_json();
        let snap = PanelSnapshot::from_json(&raw, "scaling-2026");
        let jobs = WorkbenchJobsState::default();

        let cat = build_catalog_panel(&snap, &jobs, "pinned", true, true);
        assert_eq!(cat.get("panel_id").and_then(JsonValue::as_str), Some("science.catalog"));
        assert_eq!(cat.get("surface").and_then(JsonValue::as_str), Some("fullscreen"));
        assert_eq!(
            cat.get("title").and_then(JsonValue::as_str),
            Some("Science Catalog (scaling-2026)")
        );
        assert_eq!(
            cat.get("chrome").unwrap().get("show_header").and_then(JsonValue::as_bool),
            Some(false)
        );

        // Fullscreen catalog keeps `key: "i"` for insert_cite (is_overlay() == true)
        let actions = cat.get("actions").unwrap().as_array().unwrap();
        let ins_act = actions
            .iter()
            .find(|a| a.get("id").and_then(JsonValue::as_str) == Some("insert_cite"))
            .unwrap();
        assert_eq!(ins_act.get("key").and_then(JsonValue::as_str), Some("i"));

        let root_children = cat.get("root").unwrap().get("children").unwrap().as_array().unwrap();
        let tabs = &root_children[0];
        assert_eq!(tabs.get("active_tab").and_then(JsonValue::as_str), Some("pinned"));
        let tab_arr = tabs.get("tabs").unwrap().as_array().unwrap();
        assert_eq!(tab_arr.len(), 4);
        for t in tab_arr {
            assert_eq!(t.get("lazy").and_then(JsonValue::as_bool), Some(true));
        }

        // Multi-select tables MUST have col 0 width >= 4 so `[ ] ` checkbox renders
        let all_list = &tab_arr[0].get("body").unwrap().get("children").unwrap().as_array().unwrap()[0]
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0];
        let col0_w = all_list.get("columns").unwrap().as_array().unwrap()[0]
            .get("width")
            .and_then(JsonValue::as_u64)
            .unwrap();
        assert!(col0_w >= 5);

        // Catalog detail links stay in-place in `science.catalog` (and route notes via `open_note` action)
        let src1_md = detail_markdown(slot_card(&tab_arr[0]));
        assert!(src1_md.contains("### BibTeX"));
        assert!(src1_md.contains("azo://panel/science.catalog/tab/all/item/src_02"));
        assert!(src1_md.contains("azo://panel/science.catalog/tab/claims/item/span_01"));
        assert!(src1_md.contains("azo://action/science.catalog/open_note?item=note_01"));
        assert!(!src1_md.contains("azo://panel/science.sources/"));

        // On-demand `detail_snapshot` patch builds 100% untruncated replacement node
        let huge_abstract = "Long scientific abstract sentence with empirical results. ".repeat(120);
        let detail_res = json_obj([
            ("kind", json_str("source")),
            ("found", JsonValue::Bool(true)),
            ("source_ids", JsonValue::Array(vec![json_str("src_99")])),
            ("span_ids", JsonValue::Array(Vec::new())),
            ("note_ids", JsonValue::Array(Vec::new())),
            (
                "source",
                json_obj([
                    ("id", json_str("src_99")),
                    ("title", json_str("Huge Abstract Paper")),
                    ("abstract", json_str(&huge_abstract)),
                    ("verification_status", json_str("verified")),
                    ("access_tier", json_str("full_text")),
                ]),
            ),
            ("spans", JsonValue::Array(Vec::new())),
            ("notes", JsonValue::Array(Vec::new())),
            ("bibtex", json_str("@article{src_99, title={Huge Abstract Paper}}")),
        ]);
        let patch = build_detail_patch_from_response(
            PANEL_SOURCES_ID,
            SLOT_SOURCES,
            false,
            &detail_res,
        )
        .unwrap();
        let patch_str = stringify_json(&patch);
        assert!(patch_str.contains("\"replace_node\""));
        assert!(patch_str.contains(SLOT_SOURCES));
        assert!(patch_str.contains(&huge_abstract), "detail patch must never truncate abstracts");
        assert!(!patch_str.contains("truncated"));
        assert!(!patch_str.contains("view(buffer"));

        // BibTeX on-demand patch updates `catalog_bibtex_md` content untruncated
        let bib_res = json_obj([
            ("kind", json_str("bibtex")),
            ("bibtex_document", json_str("@article{a, title={Alpha}}\n")),
        ]);
        let bib_patch = build_detail_patch_from_response(
            PANEL_CATALOG_ID,
            "catalog_bibtex_md",
            true,
            &bib_res,
        )
        .unwrap();
        let bib_patch_str = stringify_json(&bib_patch);
        assert!(bib_patch_str.contains("\"set_fields\""));
        assert!(bib_patch_str.contains("@article{a, title={Alpha}}"));

        // Note -> catalog navigation resolves to note's first linked source
        assert_eq!(
            resolve_pending_nav_item(&raw, PANEL_CATALOG_ID, Some("note_01")).as_deref(),
            Some("src_01")
        );

        // Detail pane widget_id fallback recovers target ID when list is not focused
        let detail_focused_action = json_obj([
            ("panel_id", json_str("science.sources")),
            ("kind", json_str("action")),
            ("action_id", json_str("verify_source")),
            ("widget_id", json_str("detail_md.src_02")),
        ]);
        assert_eq!(target_ids_from_action(&detail_focused_action), vec!["src_02"]);

        // 64 KiB clipboard effect guard refuses oversized copy cleanly instead of silent drop
        let huge_bib = "a".repeat(70_000);
        assert!(build_checked_copy_effect(PANEL_CATALOG_ID, &huge_bib, "BibTeX (200)").is_err());
        assert!(build_checked_copy_effect(PANEL_CATALOG_ID, "@article{a}", "BibTeX (1)").is_ok());

        // Dynamic `mark` column omitted on `sources_table` when no source is pinned
        let unpinned_raw = parse_json_str(
            r#"{"corpus_key":"k","stats":{"sources":1},"source_ids":["src_01"],"span_ids":[],"note_ids":[],"sources":[{"id":"src_01","title":"Paper","pinned":false}],"spans":[],"notes":[]}"#,
        )
        .unwrap();
        let unpinned_snap = PanelSnapshot::from_json(&unpinned_raw, "k");
        let unpinned_panel = build_sources_panel(&unpinned_snap, &jobs, "sources", false, false);
        let u_tabs = &unpinned_panel.get("root").unwrap().get("children").unwrap().as_array().unwrap()[0];
        let u_list = &u_tabs.get("tabs").unwrap().as_array().unwrap()[0]
            .get("body")
            .unwrap()
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0];
        assert_eq!(
            u_list.get("columns").unwrap().as_array().unwrap()[0]
                .get("id")
                .and_then(JsonValue::as_str),
            Some("id")
        );
    }

    #[test]
    fn large_corpus_2000_sources_fits_under_2mib_with_zero_truncation() {
        let full_abstract = "This paper evaluates large-scale language model harnesses across multi-turn scientific literature review benchmarks, comparing citation grounding accuracy, full-text verification latency, and span-anchored claim attribution. ".repeat(20);
        let mut sources = Vec::with_capacity(2000);
        let mut source_ids = Vec::with_capacity(2000);
        for i in 1..=2000 {
            let sid = format!("src_{i:04}");
            source_ids.push(json_str(&sid));
            sources.push(json_obj([
                ("id", json_str(&sid)),
                ("title", json_str(format!("Evaluating Agentic Literature Review Harness #{i}"))),
                ("authors", json_str(format!("Researcher {i}, Coauthor B"))),
                ("year", json_i64(2026)),
                ("venue", json_str("ICML 2026")),
                ("citations", json_i64(i as i64)),
                ("span_count", json_u64(2)),
                ("verification_status", json_str(if i % 3 == 0 { "verified" } else { "unverified" })),
                ("access_tier", json_str(if i % 3 == 0 { "full_text" } else { "abstract_only" })),
                ("pinned", JsonValue::Bool(i <= 20)),
                ("tags", JsonValue::Array(vec![json_str("eval")])),
            ]));
        }
        let mut detail_sources = BTreeMap::new();
        detail_sources.insert(
            String::from("src_0001"),
            json_obj([
                ("id", json_str("src_0001")),
                ("title", json_str("Evaluating Agentic Literature Review Harness #1")),
                ("authors", json_str("Researcher 1, Coauthor B")),
                ("year", json_i64(2026)),
                ("venue", json_str("ICML 2026")),
                ("abstract", json_str(&full_abstract)),
                ("verification_status", json_str("verified")),
                ("access_tier", json_str("full_text")),
                ("pinned", JsonValue::Bool(true)),
            ]),
        );
        let raw = json_obj([
            ("corpus_key", json_str("stress-2000")),
            (
                "stats",
                json_obj([
                    ("sources", json_u64(2000)),
                    ("verified_sources", json_u64(666)),
                    ("fulltext_sources", json_u64(666)),
                    ("pinned_sources", json_u64(20)),
                ]),
            ),
            ("source_ids", JsonValue::Array(source_ids)),
            ("span_ids", JsonValue::Array(Vec::new())),
            ("note_ids", JsonValue::Array(Vec::new())),
            ("sources", JsonValue::Array(sources)),
            ("spans", JsonValue::Array(Vec::new())),
            ("notes", JsonValue::Array(Vec::new())),
            ("detail_sources", JsonValue::Object(detail_sources)),
            ("bibtex_hydrated", JsonValue::Bool(false)),
        ]);
        let snap = PanelSnapshot::from_json(&raw, "stress-2000");
        let jobs = WorkbenchJobsState::default();

        let sources_panel = build_sources_panel(&snap, &jobs, "sources", false, false);
        let sources_json = stringify_json(&sources_panel);
        assert!(
            sources_json.len() <= 1_800_000,
            "2000-source docked panel {}B too large",
            sources_json.len()
        );
        assert!(sources_json.contains(&full_abstract), "top source detail must be 100% untruncated");
        assert!(!sources_json.contains("truncated"));
        assert!(!sources_json.contains("view(buffer"));

        let catalog_panel = build_catalog_panel(&snap, &jobs, "all", false, false);
        let catalog_json = stringify_json(&catalog_panel);
        assert!(
            catalog_json.len() <= 1_800_000,
            "2000-source catalog panel {}B too large",
            catalog_json.len()
        );
        assert!(catalog_json.contains(&full_abstract), "catalog top source detail must be 100% untruncated");
        assert!(!catalog_json.contains("truncated"));
        assert!(!catalog_json.contains("view(buffer"));
    }
}
