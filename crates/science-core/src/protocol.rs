use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{
    ArtifactRecord, CorpusStats, CorpusSummary, NoteSummaryRow, ResearchNoteRecord, ScienceConfig,
    SourceRecord, SourceSummaryRow, SpanRecord, SpanSummaryRow,
};

pub const EFFECT_SCIENCE_STORE: &str = "science.store";
pub const EFFECT_SCIENCE_SEARCH: &str = "science.search";
pub const EFFECT_SCIENCE_FS: &str = "science.fs";

/// Server-side list paging, filtering, and sorting parameters for `ui:panels-v2`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct PanelPageQuery {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub sort_col: String,
    #[serde(default)]
    pub sort_dir: String,
    #[serde(default)]
    pub offset: usize,
    #[serde(default = "default_page_limit")]
    pub limit: usize,
    #[serde(default)]
    pub pinned_only: bool,
    #[serde(default)]
    pub ensure_item_id: Option<String>,
}

fn default_page_limit() -> usize {
    200
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PagedListResult<T> {
    pub items: Vec<T>,
    pub offset: usize,
    pub total_matched: usize,
    pub has_more: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PanelSnapshotPayload {
    pub corpus_key: String,
    pub cas_version: i64,
    pub stats: CorpusStats,
    /// Optional compact referenced IDs for citation expansion of pre-hydrated detail cards.
    #[serde(default)]
    pub source_ids: Vec<String>,
    #[serde(default)]
    pub span_ids: Vec<String>,
    #[serde(default)]
    pub note_ids: Vec<String>,
    #[serde(default)]
    pub sources: PagedListResult<SourceSummaryRow>,
    #[serde(default)]
    pub pinned_sources: PagedListResult<SourceSummaryRow>,
    #[serde(default)]
    pub spans: PagedListResult<SpanSummaryRow>,
    #[serde(default)]
    pub notes: PagedListResult<NoteSummaryRow>,
    #[serde(default)]
    pub detail_sources: BTreeMap<String, SourceRecord>,
    #[serde(default)]
    pub detail_spans: BTreeMap<String, SpanRecord>,
    #[serde(default)]
    pub detail_notes: BTreeMap<String, ResearchNoteRecord>,
    #[serde(default)]
    pub detail_spans_by_source: BTreeMap<String, Vec<SpanRecord>>,
    #[serde(default)]
    pub detail_notes_by_source: BTreeMap<String, Vec<ResearchNoteRecord>>,
    #[serde(default)]
    pub detail_artifacts_by_source: BTreeMap<String, Vec<ArtifactRecord>>,
    #[serde(default)]
    pub bibtex_by_source: BTreeMap<String, String>,
    #[serde(default)]
    pub bibtex_document: String,
    #[serde(default)]
    pub bibtex_hydrated: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DetailSnapshotPayload {
    pub kind: String,
    #[serde(default)]
    pub found: bool,
    #[serde(default)]
    pub source_ids: Vec<String>,
    #[serde(default)]
    pub span_ids: Vec<String>,
    #[serde(default)]
    pub note_ids: Vec<String>,
    #[serde(default)]
    pub source: Option<SourceRecord>,
    #[serde(default)]
    pub spans: Vec<SpanRecord>,
    #[serde(default)]
    pub notes: Vec<ResearchNoteRecord>,
    #[serde(default)]
    pub artifacts: Vec<ArtifactRecord>,
    #[serde(default)]
    pub span: Option<SpanRecord>,
    #[serde(default)]
    pub note: Option<ResearchNoteRecord>,
    #[serde(default)]
    pub bibtex: String,
    #[serde(default)]
    pub bibtex_document: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct StoreMutationOutcome {
    pub ok: bool,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub mutated: bool,
    #[serde(default)]
    pub result_text: String,
    #[serde(default)]
    pub summary: Option<CorpusSummary>,
    #[serde(default)]
    pub panel_snapshot: Option<PanelSnapshotPayload>,
    #[serde(default)]
    pub extra: Value,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ConfigPayload {
    pub config: ScienceConfig,
    #[serde(default)]
    pub config_path: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ReaderSourcePayload {
    pub ok: bool,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub source_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub buffer_kind: String,
    #[serde(default)]
    pub text_sha256: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub header: String,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default)]
    pub total_chars: i64,
    #[serde(default)]
    pub access_tier: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ScanItemWork {
    pub source_id: String,
    pub title: String,
    pub user_prompt: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ArtifactListPayload {
    pub source_id: String,
    pub artifacts: Vec<ArtifactRecord>,
}
