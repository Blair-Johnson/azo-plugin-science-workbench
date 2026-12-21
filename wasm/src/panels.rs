#![forbid(unsafe_code)]

//! Clean `ui:panels-v2` implementation for Science Workbench (`science.sources` & `science.catalog`).
//!
//! Uses `azo_plugin_sdk::ui` typed builders exclusively to compose the docked bottom workbench
//! (`science.sources`) and fullscreen catalog (`science.catalog`) out of the 7 `ui:panels-v2`
//! primitives (`box`, `text`, `markdown`, `list`, `tabs`, `detail`), plus sequenced `ui.effects`
//! (`l3.ui_panels.effect`) and `l3.frontend.ui_action` handling.

use std::collections::{BTreeMap, BTreeSet};

use azo_plugin_sdk::ui::{
    self, Action, ActionSpec, Effect, ListItem, Panel, SpanBuilder, TabItem, UiBox, UiDetail,
    UiList, UiMarkdown, UiTabs, UiText, stateful,
};
use azo_plugin_sdk::{
    JsonValue, json_i64, json_obj, json_str, json_u64, stringify_json, submit_json,
};

use crate::citations::{
    CitationTarget, expand_science_citations_for_target, sync_summary_and_reproject,
};
use crate::state::{
    CorpusStats, EFFECT_CAS_MUTATE, EFFECT_QUERY, PANEL_CATALOG_ID, PANEL_SOURCES_ID,
    WorkbenchJobsState, WorkbenchRuntime, WorkbenchState, current_session_cwd,
};

pub const PLUGIN_ID: &str = "science_workbench";
pub const VALID_SOURCES_TABS: &[&str] = &["sources", "claims", "notes"];
pub const VALID_CATALOG_TABS: &[&str] = &["all", "pinned", "claims", "bibtex"];

/// Safety headroom under `azo_ui_panels::MAX_UI_PANEL_BYTES` (2 MiB) leaving room for server
/// envelope fields (`opened_seq`, `panel_rev`).
const PANEL_JSON_BUDGET_BYTES: usize = 1_950_000;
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

/// Progressive detail-rendering budget preventing `azo-ui-panels` 2 MiB silent drop on huge corpora.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DetailBudget {
    /// 100% untruncated detail cards with per-item action bars (default for normal corpora).
    Full,
    /// Shared per-tab action bar + capped prose/quote/BibTeX fields with `view(buffer=...)` pointers.
    Compact { max_field_chars: usize },
    /// Shared per-tab action bar + lightweight summary cards for large corpora.
    Minimal,
    /// Single-markdown detail stub for extreme corpora (1,000+ sources).
    UltraMinimal,
}

impl DetailBudget {
    #[inline]
    fn uses_shared_action_bar(self) -> bool {
        !matches!(self, Self::Full)
    }
}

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

fn clip_multiline_for_budget(text: &str, max_chars: usize, hint: &str) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let prefix: String = text.chars().take(max_chars).collect();
    format!("{}\n\n*… [truncated for panel size budget; {hint}]*", prefix.trim_end())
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
    pub sources_by_id: BTreeMap<String, &'a JsonValue>,
    pub spans: Vec<&'a JsonValue>,
    pub spans_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub notes: Vec<&'a JsonValue>,
    pub notes_by_source: BTreeMap<String, Vec<&'a JsonValue>>,
    pub bibtex_by_source: BTreeMap<String, String>,
    pub bibtex_document: String,
}

impl<'a> PanelSnapshot<'a> {
    pub fn from_json(raw: &'a JsonValue, fallback_corpus_key: &str) -> Self {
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

        let mut sources: Vec<&'a JsonValue> = Vec::new();
        let mut sources_by_id: BTreeMap<String, &'a JsonValue> = BTreeMap::new();
        let mut source_ids: BTreeSet<String> = BTreeSet::new();
        if let Some(arr) = raw.get("sources").and_then(JsonValue::as_array) {
            for src in arr {
                let sid = str_field(src, "id");
                if !sid.is_empty() {
                    sources.push(src);
                    sources_by_id.insert(sid.to_string(), src);
                    source_ids.insert(sid.to_string());
                }
            }
        }
        if let Some(arr) = raw.get("source_ids").and_then(JsonValue::as_array) {
            for v in arr {
                if let Some(s) = v.as_str()
                    && !s.is_empty()
                {
                    source_ids.insert(s.to_string());
                }
            }
        }

        let mut spans: Vec<&'a JsonValue> = Vec::new();
        let mut spans_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        let mut span_ids: BTreeSet<String> = BTreeSet::new();
        if let Some(arr) = raw.get("spans").and_then(JsonValue::as_array) {
            for sp in arr {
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

        let mut notes: Vec<&'a JsonValue> = Vec::new();
        let mut notes_by_source: BTreeMap<String, Vec<&'a JsonValue>> = BTreeMap::new();
        let mut note_ids: BTreeSet<String> = BTreeSet::new();
        if let Some(arr) = raw.get("notes").and_then(JsonValue::as_array) {
            for nt in arr {
                let nid = str_field(nt, "id");
                if !nid.is_empty() {
                    notes.push(nt);
                    note_ids.insert(nid.to_string());
                    for sid in str_list_field(nt, "source_ids") {
                        notes_by_source.entry(sid).or_default().push(nt);
                    }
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

        Self {
            corpus_key,
            stats,
            source_ids,
            span_ids,
            note_ids,
            sources,
            sources_by_id,
            spans,
            spans_by_source,
            notes,
            notes_by_source,
            bibtex_by_source,
            bibtex_document,
        }
    }

    fn link_citations(&self, text: &str, target: CitationTarget) -> String {
        expand_science_citations_for_target(
            text,
            &self.source_ids,
            &self.span_ids,
            &self.note_ids,
            target,
        )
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

fn shared_source_detail_action_bar() -> JsonValue {
    build_detail_action_bar(vec![
        ("ask paper", ActionSpec::emit("ask_interactive", json_obj([]))),
        ("verify", ActionSpec::emit("verify_source", json_obj([]))),
        ("insert cite", ActionSpec::emit("insert_cite", json_obj([]))),
        ("copy BibTeX", ActionSpec::emit("copy_bib", json_obj([]))),
        ("pin", ActionSpec::emit("toggle_pin", json_obj([]))),
    ])
}

fn shared_claim_detail_action_bar() -> JsonValue {
    build_detail_action_bar(vec![
        ("insert cite", ActionSpec::emit("insert_cite", json_obj([]))),
        ("copy BibTeX", ActionSpec::emit("copy_bib", json_obj([]))),
        (
            "mark supported",
            ActionSpec::emit("mark_supported", json_obj([])),
        ),
        (
            "mark disputed",
            ActionSpec::emit("mark_disputed", json_obj([])),
        ),
    ])
}

fn shared_note_detail_action_bar() -> JsonValue {
    build_detail_action_bar(vec![(
        "insert cite",
        ActionSpec::emit("insert_cite", json_obj([])),
    )])
}

/// Compose a detail card with a single scrollable container for `[header, markdown]`
/// (matching v1 `render_scrollable_vstack` so wrapped headers never crush the body to 0 rows!)
/// and an optional per-item pinned `action_bar` at the bottom (omitted when hoisted per-tab).
fn build_scrollable_detail_card(
    item_id: &str,
    header: JsonValue,
    markdown_content: String,
    action_bar: Option<JsonValue>,
) -> JsonValue {
    let scroll_body = UiBox::col(vec![
        header,
        UiMarkdown::new(markdown_content).scroll(false).into_json(),
    ])
    .id(format!("detail_md.{item_id}"))
    .scroll(true)
    .into_json();

    match action_bar {
        Some(bar) => UiBox::col(vec![scroll_body, bar]).into_json(),
        None => scroll_body,
    }
}

fn build_source_detail(
    snap: &PanelSnapshot<'_>,
    src: &JsonValue,
    detailed: bool,
    budget: DetailBudget,
) -> JsonValue {
    let target = if detailed {
        CitationTarget::Catalog
    } else {
        CitationTarget::Docked
    };
    let sid = str_field(src, "id");
    let spans = snap
        .spans_by_source
        .get(sid)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let notes = snap
        .notes_by_source
        .get(sid)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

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
    if budget == DetailBudget::UltraMinimal {
        let mut md = format!(
            "**@{sid}** · {}\n\n**{}**",
            meta_parts.join(" · "),
            str_field(src, "title")
        );
        if !authors_text.is_empty() {
            md.push_str(&format!("\n{authors_text}"));
        }
        if let Some(cap) = caption.as_deref() {
            md.push_str(&format!("\n{cap}"));
        }
        let url = str_field(src, "url").trim();
        if !url.is_empty() {
            md.push_str(&format!("\n\n**URL:** [{url}]({url})"));
        }
        md.push_str(&format!(
            "\n\n*Compact index view (large corpus). Call `get_source(\"{sid}\")` or `view(buffer=\"{}\")` for full details.*",
            ref_fulltext_buffer_id(sid)
        ));
        return UiMarkdown::new(md)
            .id(format!("detail_md.{sid}"))
            .scroll(true)
            .into_json();
    }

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

    let action_bar = if budget.uses_shared_action_bar() {
        None
    } else {
        Some(build_detail_action_bar(vec![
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
        ]))
    };

    if budget == DetailBudget::Minimal {
        let mut minimal = Vec::new();
        let url = str_field(src, "url").trim();
        if !url.is_empty() {
            minimal.push(format!("**URL:** [{url}]({url})"));
        }
        let abs = str_field(src, "abstract");
        if !abs.is_empty() {
            minimal.push(format!("### Abstract\n{}", truncate_text(abs, 240)));
        }
        minimal.push(format!(
            "*Compact view active (large corpus). Call `get_source(\"{sid}\")` or `view(buffer=\"{}\")` for full details.*",
            ref_fulltext_buffer_id(sid)
        ));
        return build_scrollable_detail_card(sid, header, minimal.join("\n\n"), action_bar);
    }

    let max_field = match budget {
        DetailBudget::Full => usize::MAX,
        DetailBudget::Compact { max_field_chars } => max_field_chars,
        DetailBudget::Minimal | DetailBudget::UltraMinimal => 240,
    };

    // Human-first section order matching panels.py:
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
        let abs_rendered = clip_multiline_for_budget(
            abstract_text,
            max_field,
            &format!("use `view(buffer=\"{}\")`", ref_abstract_buffer_id(sid)),
        );
        lines.push(abs_rendered);
    }

    let findings = str_field(src, "findings");
    if !findings.is_empty() {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push(String::from("### Key Findings"));
        let linked = snap.link_citations(findings, target);
        lines.push(clip_multiline_for_budget(
            &linked,
            max_field,
            &format!("use `get_source(\"{sid}\")`"),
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
            } else if detailed && !quote.is_empty() && budget == DetailBudget::Full {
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
        let linked = snap.link_citations(notes_text, target);
        lines.push(clip_multiline_for_budget(
            &linked,
            max_field,
            &format!("use `get_source(\"{sid}\")`"),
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
            audit_lines.push(clip_multiline_for_budget(
                vsum,
                max_field,
                &format!("use `get_source(\"{sid}\")`"),
            ));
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
        let log_limit = if budget == DetailBudget::Full {
            vlog.len()
        } else {
            2
        };
        for entry in vlog.iter().rev().take(log_limit) {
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
        let rlog_limit = if budget == DetailBudget::Full {
            rlog.len()
        } else {
            2
        };
        for entry in rlog.iter().rev().take(rlog_limit) {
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

    if detailed
        && budget == DetailBudget::Full
        && let Some(bib) = snap.bibtex_by_source.get(sid)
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

fn build_claim_detail(
    snap: &PanelSnapshot<'_>,
    sp: &JsonValue,
    detailed: bool,
    budget: DetailBudget,
) -> JsonValue {
    let target = if detailed {
        CitationTarget::Catalog
    } else {
        CitationTarget::Docked
    };
    let sp_id = str_field(sp, "id");
    let sid = str_field(sp, "source_id");
    let src = snap.sources_by_id.get(sid).copied();
    let src_title = src.map(|s| str_field(s, "title")).unwrap_or("");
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

    let max_quote = match budget {
        DetailBudget::Full => usize::MAX,
        DetailBudget::Compact { max_field_chars } => max_field_chars,
        DetailBudget::Minimal | DetailBudget::UltraMinimal => 240,
    };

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
        let quote = clip_multiline_for_budget(
            str_field(sp, "quote"),
            max_quote,
            &format!("use `view(buffer=\"{}\")`", span_buffer_id(sp_id)),
        );
        let quote_lines: Vec<String> = quote.lines().map(|ln| format!("> {ln}")).collect();
        if quote_lines.is_empty() {
            lines.push(String::from("> *(empty)*"));
        } else {
            lines.push(quote_lines.join("\n"));
        }
    }

    let vnotes = str_field(sp, "verifier_notes");
    if !vnotes.is_empty()
        && !matches!(budget, DetailBudget::Minimal | DetailBudget::UltraMinimal)
    {
        lines.push(String::new());
        lines.push(String::from("### Verifier Notes"));
        lines.push(snap.link_citations(vnotes, target));
    }

    if budget != DetailBudget::Minimal {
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
    }

    let action_bar = if budget.uses_shared_action_bar() {
        None
    } else {
        let mut buttons: Vec<(&str, JsonValue)> = vec![(
            "insert cite",
            ActionSpec::insert_text(format!("[{sp_id}]"), false),
        )];
        if src.is_some() {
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
        Some(build_detail_action_bar(buttons))
    };

    build_scrollable_detail_card(sp_id, header, lines.join("\n"), action_bar)
}

fn build_note_detail(
    snap: &PanelSnapshot<'_>,
    nt: &JsonValue,
    budget: DetailBudget,
) -> JsonValue {
    let nid = str_field(nt, "id");
    let source_ids = str_list_field(nt, "source_ids");
    let linked_md: Vec<String> = source_ids
        .iter()
        .filter(|sid| snap.sources_by_id.contains_key(sid.as_str()))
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
        source_ids.len(),
        if source_ids.len() == 1 { "" } else { "s" }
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

    let max_body = match budget {
        DetailBudget::Full => usize::MAX,
        DetailBudget::Compact { max_field_chars } => max_field_chars,
        DetailBudget::Minimal | DetailBudget::UltraMinimal => 240,
    };
    let linked_body = snap.link_citations(str_field(nt, "body"), CitationTarget::Docked);
    let body = clip_multiline_for_budget(
        &linked_body,
        max_body,
        &format!("use `view(buffer=\"scinote_{nid}\")`"),
    );

    let mut lines = vec![format!("**Linked Sources:** {links}")];
    if !created.is_empty() {
        lines.push(format!("**Created:** `{created}`"));
    }
    lines.push(String::new());
    lines.push(body);

    let action_bar = if budget.uses_shared_action_bar() {
        None
    } else {
        Some(build_detail_action_bar(vec![(
            "insert cite",
            ActionSpec::insert_text(format!("[{nid}]"), false),
        )]))
    };

    build_scrollable_detail_card(nid, header, lines.join("\n"), action_bar)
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

fn build_sources_items(
    snap: &PanelSnapshot<'_>,
    sources: &[&JsonValue],
    detailed: bool,
    include_mark_col: bool,
    budget: DetailBudget,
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
        let span_count = snap
            .spans_by_source
            .get(sid)
            .map(Vec::len)
            .unwrap_or(0);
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
        if budget == DetailBudget::Full {
            meta.insert(
                String::from("link"),
                json_str(source_link_for(sid, CitationTarget::Docked)),
            );
            meta.insert(
                String::from("full_uri"),
                json_str(format!("azo://panel/{PANEL_CATALOG_ID}/tab/all/item/{sid}")),
            );
        }

        items.push(
            ListItem::new(sid)
                .cells(cells)
                .meta(meta)
                .detail(build_source_detail(snap, src, detailed, budget))
                .into_json(),
        );
    }
    items
}

fn build_claims_items(
    snap: &PanelSnapshot<'_>,
    detailed: bool,
    budget: DetailBudget,
) -> Vec<JsonValue> {
    let mut items = Vec::with_capacity(snap.spans.len());
    for sp in &snap.spans {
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
        if budget == DetailBudget::Full {
            meta.insert(
                String::from("link"),
                json_str(span_link_for(sp_id, CitationTarget::Docked)),
            );
            meta.insert(
                String::from("full_uri"),
                json_str(format!(
                    "azo://panel/{PANEL_CATALOG_ID}/tab/claims/item/{sp_id}"
                )),
            );
        }

        items.push(
            ListItem::new(sp_id)
                .cells(cells)
                .meta(meta)
                .detail(build_claim_detail(snap, sp, detailed, budget))
                .into_json(),
        );
    }
    items
}

fn build_notes_items(snap: &PanelSnapshot<'_>, budget: DetailBudget) -> Vec<JsonValue> {
    let mut items = Vec::with_capacity(snap.notes.len());
    for nt in &snap.notes {
        let nid = str_field(nt, "id");
        let raw_sids = str_list_field(nt, "source_ids");
        let sids_str = if raw_sids.is_empty() {
            String::from("—")
        } else {
            raw_sids.join(", ")
        };
        let full_uri = match snap.first_linked_source_for_note(nid) {
            Some(first_sid) => {
                format!("azo://panel/{PANEL_CATALOG_ID}/tab/all/item/{first_sid}")
            }
            None => format!("azo://panel/{PANEL_CATALOG_ID}/tab/all"),
        };

        let mut cells = BTreeMap::new();
        cells.insert(String::from("id"), json_str(nid));
        cells.insert(String::from("title"), json_str(str_field(nt, "title")));
        cells.insert(String::from("sources"), json_str(sids_str));

        let mut meta = BTreeMap::new();
        meta.insert(String::from("cite"), json_str(format!("[{nid}]")));
        if budget == DetailBudget::Full {
            meta.insert(
                String::from("link"),
                json_str(note_link_for(nid, CitationTarget::Docked)),
            );
            meta.insert(String::from("full_uri"), json_str(full_uri));
        }

        items.push(
            ListItem::new(nid)
                .cells(cells)
                .meta(meta)
                .detail(build_note_detail(snap, nt, budget))
                .into_json(),
        );
    }
    items
}

fn build_table_list(
    id: &str,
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
        .filter_mode("local")
        .sort_mode("local")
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
    list_id: &str,
    ratio_pct: u16,
    empty_md: &str,
    shared_action_bar: Option<JsonValue>,
) -> JsonValue {
    let left = insert_field(
        UiBox::col(vec![list])
            .size(json_obj([("pct", json_u64(u64::from(ratio_pct)))]))
            .into_json(),
        "pad",
        JsonValue::Array(vec![json_u64(0), json_u64(1), json_u64(0), json_u64(1)]),
    );
    let detail = UiDetail::from_list(list_id)
        .scroll(false)
        .empty(UiMarkdown::new(empty_md).into_json())
        .into_json();
    let right_children = match shared_action_bar {
        Some(bar) => vec![detail, bar],
        None => vec![detail],
    };
    let right = insert_field(
        UiBox::col(right_children)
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

pub fn build_sources_panel(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_sources_tab: &str,
    focus_on_open: bool,
    reopen: bool,
) -> JsonValue {
    build_sources_panel_with_budget(
        snap,
        jobs,
        active_sources_tab,
        focus_on_open,
        reopen,
        DetailBudget::Full,
    )
}

pub fn build_sources_panel_with_budget(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_sources_tab: &str,
    focus_on_open: bool,
    reopen: bool,
    budget: DetailBudget,
) -> JsonValue {
    let has_pinned = snap.sources.iter().any(|s| bool_field(s, "pinned"));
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
        sources_cols,
        build_sources_items(snap, &snap.sources, false, has_pinned, budget),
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
        claims_cols,
        build_claims_items(snap, false, budget),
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
        notes_cols,
        build_notes_items(snap, budget),
        "single",
        "filter notes...",
        None,
    );

    let active_tab = if VALID_SOURCES_TABS.contains(&active_sources_tab) {
        active_sources_tab
    } else {
        "sources"
    };

    let shared_src_bar = if budget.uses_shared_action_bar() && !snap.sources.is_empty() {
        Some(shared_source_detail_action_bar())
    } else {
        None
    };
    let shared_claim_bar = if budget.uses_shared_action_bar() && !snap.spans.is_empty() {
        Some(shared_claim_detail_action_bar())
    } else {
        None
    };
    let shared_note_bar = if budget.uses_shared_action_bar() && !snap.notes.is_empty() {
        Some(shared_note_detail_action_bar())
    } else {
        None
    };

    let tabs = UiTabs::new(
        "workbench_tabs",
        vec![
            TabItem::new(
                "sources",
                format!("Sources ({})", snap.sources.len()),
                build_split_tab_body(
                    sources_table,
                    "sources_table",
                    62,
                    "*No sources yet. Register papers with `register_source` or import a saved corpus via `/sources corpus import <key>`.*",
                    shared_src_bar,
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "claims",
                format!("Claims & Spans ({})", snap.spans.len()),
                build_split_tab_body(
                    claims_table,
                    "claims_table",
                    58,
                    "*No attributed spans yet. Ground claims with `attribute_span`.*",
                    shared_claim_bar,
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "notes",
                format!("Notes ({})", snap.notes.len()),
                build_split_tab_body(
                    notes_table,
                    "notes_table",
                    50,
                    "*No research notes yet. Synthesize findings with `add_research_note`.*",
                    shared_note_bar,
                ),
            )
            .lazy(true)
            .into_json(),
        ],
    )
    .active_tab(active_tab)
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
            ("border", json_str("rule")),
            ("show_header", JsonValue::Bool(true)),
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
        col_spec("verify", "Verify", Some(9), true, "text", None, false),
        col_spec("tags", "Tags", Some(8), true, "text", Some("muted"), false),
    ]
}

pub fn build_catalog_panel(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_catalog_tab: &str,
    focus_on_open: bool,
    reopen: bool,
) -> JsonValue {
    build_catalog_panel_with_budget(
        snap,
        jobs,
        active_catalog_tab,
        focus_on_open,
        reopen,
        DetailBudget::Full,
    )
}

pub fn build_catalog_panel_with_budget(
    snap: &PanelSnapshot<'_>,
    jobs: &WorkbenchJobsState,
    active_catalog_tab: &str,
    focus_on_open: bool,
    reopen: bool,
    budget: DetailBudget,
) -> JsonValue {
    let pinned_sources: Vec<&JsonValue> = snap
        .sources
        .iter()
        .copied()
        .filter(|s| bool_field(s, "pinned"))
        .collect();

    let catalog_table = build_table_list(
        "catalog_table",
        catalog_source_columns(),
        build_sources_items(snap, &snap.sources, true, true, budget),
        "multi",
        "filter all sources...",
        Some(("year", "desc")),
    );

    let pinned_table = build_table_list(
        "pinned_table",
        catalog_source_columns(),
        build_sources_items(snap, &pinned_sources, true, true, budget),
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
        catalog_claims_cols,
        build_claims_items(snap, true, budget),
        "multi",
        "filter claims & provenance...",
        None,
    );

    let bib_raw = snap.bibtex_document.trim_end_matches('\n');
    let bib_body = match budget {
        DetailBudget::Full => bib_raw.to_string(),
        DetailBudget::Compact { .. } => {
            clip_multiline_for_budget(bib_raw, 40_000, "run `/sources export sources.bib` for full file")
        }
        DetailBudget::Minimal | DetailBudget::UltraMinimal => {
            clip_multiline_for_budget(bib_raw, 8_000, "run `/sources export sources.bib` for full file")
        }
    };
    let bib_md = format!(
        "### Generated BibTeX Catalog\n\n\
         Press `[y]` to copy all BibTeX entries to clipboard, or run `/sources export [path]` to save to disk.\n\n\
         ```bibtex\n{bib_body}\n```"
    );

    let active_tab = if VALID_CATALOG_TABS.contains(&active_catalog_tab) {
        active_catalog_tab
    } else {
        "all"
    };

    let shared_all_bar = if budget.uses_shared_action_bar() && !snap.sources.is_empty() {
        Some(shared_source_detail_action_bar())
    } else {
        None
    };
    let shared_pinned_bar = if budget.uses_shared_action_bar() && !pinned_sources.is_empty() {
        Some(shared_source_detail_action_bar())
    } else {
        None
    };
    let shared_claims_bar = if budget.uses_shared_action_bar() && !snap.spans.is_empty() {
        Some(shared_claim_detail_action_bar())
    } else {
        None
    };

    let tabs = UiTabs::new(
        "catalog_tabs",
        vec![
            TabItem::new(
                "all",
                format!("All ({})", snap.sources.len()),
                build_split_tab_body(
                    catalog_table,
                    "catalog_table",
                    62,
                    "*Select a source to inspect provenance, buffers, and BibTeX.*",
                    shared_all_bar,
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "pinned",
                format!("Pinned ({})", pinned_sources.len()),
                build_split_tab_body(
                    pinned_table,
                    "pinned_table",
                    62,
                    "*No pinned sources yet. Press `[p]` on any source to pin it.*",
                    shared_pinned_bar,
                ),
            )
            .lazy(true)
            .into_json(),
            TabItem::new(
                "claims",
                format!("Spans ({})", snap.spans.len()),
                build_split_tab_body(
                    catalog_claims_table,
                    "catalog_claims_table",
                    54,
                    "*No attributed claims yet. Use `attribute_span` to anchor verbatim spans.*",
                    shared_claims_bar,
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
    let badge = header_badge_summary(&snap.stats, jobs);
    let collapsed = collapsed_summary_text(&snap.stats, &badge);
    let title = if snap.corpus_key.is_empty() {
        String::from("Science Catalog")
    } else {
        format!("Science Catalog ({})", snap.corpus_key)
    };

    let mut panel = Panel::new(PANEL_CATALOG_ID, "fullscreen", root)
        .title(title)
        .badge(badge)
        .accent_tone("accent")
        .focus_on_open(focus_on_open)
        .chrome(json_obj([
            ("show_header", JsonValue::Bool(true)),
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

/// Build a panel within `PANEL_JSON_BUDGET_BYTES` (2 MiB cap), choosing an intelligent
/// starting tier from `source_count` to avoid wasted WASM fuel and progressively degrading
/// through `Full` -> `Compact` -> `Minimal` -> `UltraMinimal` so large corpora never get
/// silently dropped by `azo-ui-panels`.
pub fn fit_panel_to_budget_for_count<F>(
    source_count: usize,
    mut build_fn: F,
) -> (JsonValue, DetailBudget)
where
    F: FnMut(DetailBudget) -> JsonValue,
{
    let tiers: &[DetailBudget] = if source_count <= 160 {
        &[
            DetailBudget::Full,
            DetailBudget::Compact {
                max_field_chars: 800,
            },
            DetailBudget::Compact {
                max_field_chars: 250,
            },
            DetailBudget::Minimal,
            DetailBudget::UltraMinimal,
        ]
    } else if source_count <= 450 {
        &[
            DetailBudget::Compact {
                max_field_chars: 800,
            },
            DetailBudget::Compact {
                max_field_chars: 250,
            },
            DetailBudget::Minimal,
            DetailBudget::UltraMinimal,
        ]
    } else if source_count <= 900 {
        &[
            DetailBudget::Compact {
                max_field_chars: 600,
            },
            DetailBudget::Compact {
                max_field_chars: 250,
            },
            DetailBudget::Minimal,
            DetailBudget::UltraMinimal,
        ]
    } else {
        &[DetailBudget::Minimal, DetailBudget::UltraMinimal]
    };

    let mut last: Option<(JsonValue, DetailBudget)> = None;
    for &budget in tiers {
        let panel = build_fn(budget);
        if stringify_json(&panel).len() <= PANEL_JSON_BUDGET_BYTES {
            return (panel, budget);
        }
        last = Some((panel, budget));
    }
    last.expect("budget tiers non-empty")
}

pub fn fit_panel_to_budget<F>(build_fn: F) -> (JsonValue, DetailBudget)
where
    F: FnMut(DetailBudget) -> JsonValue,
{
    fit_panel_to_budget_for_count(0, build_fn)
}

// =========================================================================
// Refresh Request & Snapshot Publication
// =========================================================================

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
    let req = json_obj([
        ("action", json_str("panel_snapshot")),
        ("corpus_key", json_str(st.effective_corpus_key())),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_QUERY, &req) {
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
    reopen: bool,
    focus_sources: bool,
    focus_catalog: bool,
) -> Option<String> {
    if let Some(src_ids) = raw_snapshot.get("source_ids").and_then(JsonValue::as_array) {
        let summary = json_obj([
            (
                "corpus_key",
                json_str(
                    raw_snapshot
                        .get("corpus_key")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&st.corpus_key),
                ),
            ),
            (
                "cas_version",
                json_u64(
                    raw_snapshot
                        .get("cas_version")
                        .and_then(JsonValue::as_u64)
                        .unwrap_or(st.cas_version),
                ),
            ),
            (
                "stats",
                raw_snapshot
                    .get("stats")
                    .cloned()
                    .unwrap_or_else(|| st.stats.to_json()),
            ),
            ("source_ids", JsonValue::Array(src_ids.clone())),
            (
                "span_ids",
                raw_snapshot
                    .get("span_ids")
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Array(Vec::new())),
            ),
            (
                "note_ids",
                raw_snapshot
                    .get("note_ids")
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Array(Vec::new())),
            ),
        ]);
        sync_summary_and_reproject(st, &summary);
    }

    if st.active_view == "none" {
        close_panel(PANEL_CATALOG_ID);
        close_panel(PANEL_SOURCES_ID);
        return None;
    }

    let snap = PanelSnapshot::from_json(raw_snapshot, &st.effective_corpus_key());
    let jobs = WorkbenchJobsState::load();

    let n_sources = snap.sources.len();
    if st.active_view == "full" {
        // Keep the background docked panel synchronized on normal corpora; on large corpora
        // (>160 sources) avoid doubling WASM work/fuel while hidden behind the fullscreen overlay
        // (closing `science.catalog` triggers an immediate refresh of `science.sources`).
        if st.last_docked_view == "split" && n_sources <= 160 {
            let (docked, _) = fit_panel_to_budget_for_count(n_sources, |b| {
                build_sources_panel_with_budget(&snap, &jobs, &st.active_sources_tab, false, false, b)
            });
            let _ = ui::publish(&docked);
        }
        let (catalog, _) = fit_panel_to_budget_for_count(n_sources, |b| {
            build_catalog_panel_with_budget(
                &snap,
                &jobs,
                &st.active_catalog_tab,
                focus_catalog,
                reopen,
                b,
            )
        });
        let _ = ui::publish(&catalog);
    } else {
        close_panel(PANEL_CATALOG_ID);
        let (docked, _) = fit_panel_to_budget_for_count(n_sources, |b| {
            build_sources_panel_with_budget(
                &snap,
                &jobs,
                &st.active_sources_tab,
                focus_sources,
                reopen,
                b,
            )
        });
        let _ = ui::publish(&docked);
    }

    Some(snap.corpus_key)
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
    let req = json_obj([
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("op", json_str("panel_mutation")),
        ("payload", mut_payload),
        ("max_span_chars", json_i64(rt.config.max_span_chars)),
        ("include_panel_snapshot", JsonValue::Bool(true)),
    ]);
    match submit_json(EFFECT_CAS_MUTATE, &req) {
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
            let mut req_args = BTreeMap::new();
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !on_bib_tab && !bib_targets.is_empty() {
                req_args.insert(
                    String::from("source_ids"),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            let req = json_obj([
                ("action", json_str("export_bibtex")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("args", JsonValue::Object(req_args)),
            ]);
            match submit_json(EFFECT_QUERY, &req) {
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
            let mut req_args = BTreeMap::new();
            req_args.insert(String::from("export_path"), json_str(&export_path));
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !bib_targets.is_empty() {
                req_args.insert(
                    String::from("source_ids"),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            let req = json_obj([
                ("action", json_str("export_bibtex")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("args", JsonValue::Object(req_args)),
            ]);
            match submit_json(EFFECT_QUERY, &req) {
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
    fn sources_panel_v2_structure_chrome_scrollable_header_and_detail_order() {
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
        let chrome = panel.get("chrome").unwrap();
        assert_eq!(chrome.get("show_header").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(chrome.get("collapsible").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(chrome.get("closable").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(chrome.get("close_on_esc").and_then(JsonValue::as_bool), Some(false));

        // `insert_cite` on docked bottom panel must NOT bind shadowed `i` key
        let actions = panel.get("actions").unwrap().as_array().unwrap();
        assert_eq!(actions.len(), 7);
        let ins_act = actions
            .iter()
            .find(|a| a.get("id").and_then(JsonValue::as_str) == Some("insert_cite"))
            .unwrap();
        assert!(ins_act.get("key").is_none());

        // Tabs must be `lazy: true` so tab switches persist active_sources_tab
        let root_children = panel.get("root").unwrap().get("children").unwrap().as_array().unwrap();
        let tabs = &root_children[0];
        let tab_arr = tabs.get("tabs").unwrap().as_array().unwrap();
        assert_eq!(tab_arr.len(), 3);
        for t in tab_arr {
            assert_eq!(t.get("lazy").and_then(JsonValue::as_bool), Some(true));
        }

        // Source detail card scrolls header+markdown together, keeps responsive 2-row action bar pinned
        let sources_list = &tab_arr[0].get("body").unwrap().get("children").unwrap().as_array().unwrap()[0]
            .get("children")
            .unwrap()
            .as_array()
            .unwrap()[0];
        let items = sources_list.get("items").unwrap().as_array().unwrap();
        let src1_detail = items[0].get("detail").unwrap();
        let scroll_body = &src1_detail.get("children").unwrap().as_array().unwrap()[0];
        assert_eq!(scroll_body.get("id").and_then(JsonValue::as_str), Some("detail_md.src_01"));
        let action_bar = &src1_detail.get("children").unwrap().as_array().unwrap()[1];
        assert_eq!(action_bar.get("dir").and_then(JsonValue::as_str), Some("first_fit"));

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
        // abstract_chars == 0 falls back to abstract length (53 chars)
        assert!(md.contains("53 chars"));
        assert!(md.contains("/Users/researcher/papers/p1.pdf"));
        // Docked detail links point to science.sources
        assert!(md.contains("azo://panel/science.sources/tab/sources/item/src_02"));
        assert!(md.contains("azo://panel/science.sources/tab/claims/item/span_01"));
        assert!(md.contains("azo://panel/science.sources/tab/notes/item/note_01"));

        // Whitespace-only venue displays as "—" and ephemeral /tmp path is hidden
        assert_eq!(
            items[1].get("cells").unwrap().get("venue").and_then(JsonValue::as_str),
            Some("—")
        );
        let src2_md = detail_markdown(items[1].get("detail").unwrap());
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
    fn catalog_panel_v2_in_place_links_multi_checkbox_and_budget_guards() {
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
        let src1_md = detail_markdown(all_list.get("items").unwrap().as_array().unwrap()[0].get("detail").unwrap());
        assert!(src1_md.contains("### BibTeX"));
        assert!(src1_md.contains("azo://panel/science.catalog/tab/all/item/src_02"));
        assert!(src1_md.contains("azo://panel/science.catalog/tab/claims/item/span_01"));
        assert!(src1_md.contains("azo://action/science.catalog/open_note?item=note_01"));
        assert!(!src1_md.contains("azo://panel/science.sources/"));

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
    fn large_corpus_600_sources_fits_under_2mib_panel_budget() {
        let abstract_sample = "This paper evaluates large-scale language model harnesses across multi-turn scientific literature review benchmarks, comparing citation grounding accuracy, full-text verification latency, and span-anchored claim attribution under constrained memory and context budgets. ".repeat(6);
        let mut sources = Vec::with_capacity(600);
        let mut source_ids = Vec::with_capacity(600);
        let mut bib_map = BTreeMap::new();
        for i in 1..=600 {
            let sid = format!("src_{i:03}");
            source_ids.push(json_str(&sid));
            bib_map.insert(
                sid.clone(),
                json_str(format!(
                    "@inproceedings{{{sid}, title={{Benchmark Paper {i}}}, author={{Author {i}}}, year={{2026}}}}"
                )),
            );
            sources.push(json_obj([
                ("id", json_str(&sid)),
                ("title", json_str(format!("Evaluating Agentic Literature Review Harness #{i}"))),
                ("authors", JsonValue::Array(vec![json_str(format!("Researcher {i}")), json_str("Coauthor B")])),
                ("year", json_i64(2026)),
                ("venue", json_str("ICML 2026")),
                ("url", json_str(format!("https://arxiv.org/abs/2607.{i:05}"))),
                ("doi", json_str(format!("10.48550/arXiv.2607.{i:05}"))),
                ("abstract", json_str(&abstract_sample)),
                ("verification_status", json_str(if i % 3 == 0 { "verified" } else { "unverified" })),
                ("access_tier", json_str(if i % 3 == 0 { "full_text" } else { "abstract_only" })),
                ("pinned", JsonValue::Bool(i <= 10)),
            ]));
        }
        let raw = json_obj([
            ("corpus_key", json_str("stress-600")),
            (
                "stats",
                json_obj([
                    ("sources", json_u64(600)),
                    ("verified_sources", json_u64(200)),
                    ("fulltext_sources", json_u64(200)),
                    ("pinned_sources", json_u64(10)),
                ]),
            ),
            ("source_ids", JsonValue::Array(source_ids)),
            ("span_ids", JsonValue::Array(Vec::new())),
            ("note_ids", JsonValue::Array(Vec::new())),
            ("sources", JsonValue::Array(sources)),
            ("spans", JsonValue::Array(Vec::new())),
            ("notes", JsonValue::Array(Vec::new())),
            ("bibtex_by_source", JsonValue::Object(bib_map)),
            ("bibtex_document", json_str("% bibtex\n".repeat(4000))),
        ]);
        let snap = PanelSnapshot::from_json(&raw, "stress-600");
        let jobs = WorkbenchJobsState::default();

        let (sources_panel, sb) = fit_panel_to_budget_for_count(snap.sources.len(), |b| {
            build_sources_panel_with_budget(&snap, &jobs, "sources", false, false, b)
        });
        let sources_bytes = stringify_json(&sources_panel).len();
        assert!(
            sources_bytes <= PANEL_JSON_BUDGET_BYTES,
            "600-source docked panel {sources_bytes}B exceeded budget (tier={sb:?})"
        );

        let (catalog_panel, cb) = fit_panel_to_budget_for_count(snap.sources.len(), |b| {
            build_catalog_panel_with_budget(&snap, &jobs, "all", false, false, b)
        });
        let catalog_bytes = stringify_json(&catalog_panel).len();
        assert!(
            catalog_bytes <= PANEL_JSON_BUDGET_BYTES,
            "600-source catalog panel {catalog_bytes}B exceeded budget (tier={cb:?})"
        );
    }
}
