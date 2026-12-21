#![forbid(unsafe_code)]

//! All 18 Science Workbench research tools + virtual readonly buffer guard component.

use azo_plugin_sdk::{
    CONTROL_CONTINUE, CONTROL_STOP, JsonValue, UniqueId, cancel, emit_json, json_i64, json_obj,
    json_str, json_u64, parse_json_str, query_json, submit_json,
};

use crate::citations::sync_summary_and_reproject;
use crate::panels::request_panel_refresh;
use crate::scanner;
use crate::state::{
    EFFECT_SCIENCE_SEARCH, EFFECT_SCIENCE_STORE, MODE_READER, PARENT_TRANSCRIPT_BUFFER_ID,
    PendingToolCall, WorkbenchRuntime, WorkbenchState, current_session_cwd,
};
use crate::workers;

pub const READONLY_TOOL_NAMES: &[&str] = &[
    "list_sources",
    "get_source",
    "search_corpus",
    "list_corpora",
    "scan_abstracts",
];

pub const ALL_TOOL_NAMES: &[&str] = &[
    "register_source",
    "update_source",
    "set_source_text",
    "list_sources",
    "get_source",
    "search_corpus",
    "remove_source",
    "attribute_span",
    "update_claim_status",
    "add_research_note",
    "save_corpus",
    "list_corpora",
    "import_corpus",
    "search_databases",
    "search_doi",
    "scan_abstracts",
    "verify_source",
    "ask_source",
    "attach_artifact",
    "manage_artifacts",
];

fn tool_spec(name: &str, desc: &str, params_json: &str, access: &str) -> JsonValue {
    json_obj([
        ("name", json_str(name)),
        ("description", json_str(desc)),
        ("parameters_json", json_str(params_json)),
        ("default_access", json_str(access)),
    ])
}

/// Build the `l1.tools.catalog` list respecting `science` vs `science_rlm_bridge` (RW vs RO).
pub fn build_tools_catalog(rt: &WorkbenchRuntime) -> JsonValue {
    if !rt.tools_available(false) {
        return JsonValue::Array(Vec::new());
    }
    let allow_write = rt.tools_available(true);
    let mut specs = Vec::with_capacity(18);

    // --- Read-only subset (always available when tools are active) ---
    specs.push(tool_spec(
        "list_sources",
        "List registered sources in a compact index (use get_source for full details). Supports zero-cost where=\"...\", sort_by, group_by, and value breakdowns over metadata and persisted scan fields.",
        r#"{"type":"object","properties":{"verification_status":{"type":"string"},"access_tier":{"type":"string"},"pinned_only":{"type":"boolean"},"incomplete_only":{"type":"boolean"},"tag":{"type":"string"},"exclude_tags":{"type":"array","items":{"type":"string"}},"query":{"type":"string"},"where":{"type":"string"},"sort_by":{"type":"string"},"group_by":{"type":"string"},"limit":{"type":"integer","minimum":0,"maximum":500}}}"#,
        "read_only",
    ));
    specs.push(tool_spec(
        "get_source",
        "Inspect complete metadata, verification status, readonly buffer IDs, spans, and notes for one source.",
        r#"{"type":"object","required":["source_id"],"properties":{"source_id":{"type":"string"}}}"#,
        "read_only",
    ));
    specs.push(tool_spec(
        "search_corpus",
        "Search across the durable in-harness Science Workbench corpus (tracked fulltext/abstract buffers, metadata, spans, notes) with exact buffer IDs and line numbers.",
        r#"{"type":"object","required":["pattern"],"properties":{"pattern":{"type":"string"},"scope":{"type":"string"},"source_ids":{"type":"array","items":{"type":"string"}},"verification_status":{"type":"string"},"access_tier":{"type":"string"},"where":{"type":"string"},"case_sensitive":{"type":"boolean"},"literal":{"type":"boolean"},"context_lines":{"type":"integer","minimum":0,"maximum":5},"max_matches_per_item":{"type":"integer","minimum":1,"maximum":25},"max_items":{"type":"integer","minimum":1,"maximum":200}}}"#,
        "read_only",
    ));
    specs.push(tool_spec(
        "list_corpora",
        "List all saved corpora in the active project (keyed by project + corpus_key).",
        r#"{"type":"object","properties":{}}"#,
        "read_only",
    ));
    specs.push(tool_spec(
        "scan_abstracts",
        "Plan, execute, or cancel a single-abstract-per-call structured scan over corpus abstracts. Omit plan_id for a zero-LLM-call dry run with cost estimate; pass plan_id to execute.",
        r#"{"type":"object","properties":{"prompt":{"type":"string"},"schema":{"type":"object"},"plan_id":{"type":"string"},"cancel_job":{"type":"string"},"source_ids":{"type":"array","items":{"type":"string"}},"tags":{"type":"array","items":{"type":"string"}},"exclude_tags":{"type":"array","items":{"type":"string"}},"year_from":{"type":"integer"},"year_to":{"type":"integer"},"min_citations":{"type":"integer"},"verification_status":{"type":"string"},"access_tier":{"type":"string"},"pinned_only":{"type":"boolean"},"query":{"type":"string"},"where":{"type":"string"},"limit":{"type":"integer","minimum":1},"filter_field":{"type":"string"},"tag_matches":{"type":"string"},"sort_by":{"type":"string"},"group_by":{"type":"string"},"save_fields":{"type":"boolean"},"field_prefix":{"type":"string"}}}"#,
        if allow_write { "exclusive" } else { "read_only" },
    ));

    if !allow_write {
        return JsonValue::Array(specs);
    }

    // --- Write & orchestration tools (science mode + RW science-bound subagents) ---
    specs.push(tool_spec(
        "register_source",
        "Register a research source to obtain a stable ID (e.g. src_01). New sources always start unverified; run verify_source(source_id) to independently verify.",
        r#"{"type":"object","required":["title"],"properties":{"title":{"type":"string"},"authors":{"type":"string"},"year":{"type":"integer"},"venue":{"type":"string"},"url":{"type":"string"},"doi":{"type":"string"},"local_path":{"type":"string"},"abstract":{"type":"string"},"findings":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}},"pinned":{"type":"boolean"},"citations":{"type":"integer"},"notes":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "update_source",
        "Correct or enrich fields on one source (source_id) or batch-annotate many sources (source_ids or where). Substantive metadata edits downgrade verification_status to unverified; cannot set verified directly.",
        r#"{"type":"object","properties":{"source_id":{"type":"string"},"source_ids":{"type":"array","items":{"type":"string"}},"where":{"type":"string"},"verification_status":{"type":"string"},"status_reason":{"type":"string"},"pinned":{"type":"boolean"},"notes":{"type":"string"},"append_notes":{"type":"string"},"findings":{"type":"string"},"append_findings":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}},"add_tags":{"type":"array","items":{"type":"string"}},"remove_tags":{"type":"array","items":{"type":"string"}},"fields":{"type":"string"},"clear_fields":{"type":"array","items":{"type":"string"}},"dry_run":{"type":"boolean"},"citations":{"type":"integer"},"venue":{"type":"string"},"doi":{"type":"string"},"url":{"type":"string"},"abstract":{"type":"string"},"local_path":{"type":"string"},"title":{"type":"string"},"authors":{"type":"string"},"year":{"type":"integer"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "set_source_text",
        "Store or replace tracked fulltext or abstract text for a registered source via exactly one of path, buffer_id, or text. Optionally pass source_artifact_path (when blobs.track_binary_artifacts=true) to also track the source PDF/binary blob. Re-validates spans and downgrades verification_status if changed.",
        r#"{"type":"object","required":["source_id"],"properties":{"source_id":{"type":"string"},"kind":{"type":"string","enum":["fulltext","abstract"]},"text":{"type":"string"},"path":{"type":"string"},"buffer_id":{"type":"string"},"source_format":{"type":"string"},"source_artifact_path":{"type":"string"},"reason":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "remove_source",
        "Delete one or many registered sources and attached spans atomically. Batch removal protects verified/partial/verifying and span/note-linked sources unless force=true.",
        r#"{"type":"object","properties":{"source_id":{"type":"string"},"source_ids":{"type":"array","items":{"type":"string"}},"where":{"type":"string"},"dry_run":{"type":"boolean"},"force":{"type":"boolean"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "attribute_span",
        "Attribute a factual claim to an exact verbatim, self-healing span on a source's tracked buffer (start_text+end_text, quote, start_regex+end_regex) or auxiliary local file (path+prefix+suffix).",
        r#"{"type":"object","required":["source_id","claim"],"properties":{"source_id":{"type":"string"},"claim":{"type":"string"},"quote":{"type":"string"},"start_text":{"type":"string"},"end_text":{"type":"string"},"start_regex":{"type":"string"},"end_regex":{"type":"string"},"expand_paragraphs":{"type":"boolean"},"target_buffer":{"type":"string","enum":["fulltext","abstract"]},"occurrence":{"type":"integer","minimum":1},"location":{"type":"string"},"path":{"type":"string"},"prefix":{"type":"string"},"suffix":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "update_claim_status",
        "Update the provenance verification status (unverified, supported, disputed, stale) and notes for an attributed span/claim.",
        r#"{"type":"object","required":["span_id","verification_status"],"properties":{"span_id":{"type":"string"},"verification_status":{"type":"string","enum":["unverified","supported","disputed","stale"]},"verifier_notes":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "add_research_note",
        "Add a linked synthesis note or hypothesis to the Science Workbench.",
        r#"{"type":"object","required":["title","body"],"properties":{"title":{"type":"string"},"body":{"type":"string"},"source_ids":{"type":"array","items":{"type":"string"}}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "save_corpus",
        "Save the current workbench corpus under project + corpus_key for later import into fresh sessions.",
        r#"{"type":"object","properties":{"corpus_key":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "import_corpus",
        "Import a saved corpus from this project into the current session (merge or replace).",
        r#"{"type":"object","required":["corpus_key"],"properties":{"corpus_key":{"type":"string"},"mode":{"type":"string","enum":["merge","replace"]}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "search_databases",
        "Search keyless scholarly databases (OpenAlex, arXiv, Crossref) with optional OpenAlex citation snowballing and corpus-guided RRF reranking, and auto-ingest into the corpus.",
        r#"{"type":"object","properties":{"query":{"type":"string"},"queries":{"type":"array","items":{"type":"string"}},"sources":{"type":"array","items":{"type":"string"}},"max_results_per_source":{"type":"integer","minimum":1,"maximum":200},"year_from":{"type":"integer"},"year_to":{"type":"integer"},"sort":{"type":"string","enum":["relevance","corpus","date","citations"]},"rerank_weights":{"type":"string"},"snowball_from":{"type":"array","items":{"type":"string"}},"snowball_direction":{"type":"string","enum":["both","backward","forward"]},"snowball_max_per_seed":{"type":"integer","minimum":1,"maximum":100},"tags":{"type":"array","items":{"type":"string"}},"ingest":{"type":"boolean"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "search_doi",
        "Look up a DOI via Crossref (with automatic DataCite fallback for arXiv/Zenodo DOIs) or search Crossref, and auto-ingest into the corpus.",
        r#"{"type":"object","properties":{"doi":{"type":"string"},"query":{"type":"string"},"max_results":{"type":"integer","minimum":1,"maximum":100},"year_from":{"type":"integer"},"year_to":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}},"ingest":{"type":"boolean"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "verify_source",
        "Dispatch a visible science-verifier worker to independently cross-check metadata across >=2 authoritative sources and acquire full text/abstract (respects max_concurrent_verifiers).",
        r#"{"type":"object","required":["source_id"],"properties":{"source_id":{"type":"string"},"notes":{"type":"string"},"profile":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "ask_source",
        "Dispatch a visible science-reader worker with 100% of the paper's full unabbreviated text in context (no grep/glob/search shortcuts). Batch up to 12 questions in one pass.",
        r#"{"type":"object","required":["source_id","questions"],"properties":{"source_id":{"type":"string"},"questions":{"oneOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]},"allow_abstract_only":{"type":"boolean"},"resume_last":{"type":"boolean"},"profile":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "attach_artifact",
        "Attach a binary or auxiliary artifact (PDF, figure image, supplement, raw HTML/LaTeX) to a source. Stores blob in content-addressed BlobStore when blobs.track_binary_artifacts=true (or store_blob=true), else records a lightweight pointer.",
        r#"{"type":"object","required":["source_id"],"properties":{"source_id":{"type":"string"},"role":{"type":"string","enum":["pdf","figure","supplement","raw_html","latex_source","extracted_text","other"]},"path":{"type":"string"},"remote_uri":{"type":"string"},"filename":{"type":"string"},"media_type":{"type":"string"},"store_blob":{"type":"boolean"},"extracted_from_artifact_id":{"type":"string"}}}"#,
        "exclusive",
    ));
    specs.push(tool_spec(
        "manage_artifacts",
        "List tracked artifacts, sync local blobs to a configured remote backend (e.g. Box via rclone/rsync), hydrate remote blobs locally, or evict local copies after remote confirmation.",
        r#"{"type":"object","required":["action"],"properties":{"action":{"type":"string","enum":["list","sync","hydrate","evict"]},"source_id":{"type":"string"},"artifact_id":{"type":"string"},"evict_local":{"type":"boolean"}}}"#,
        "exclusive",
    ));

    JsonValue::Array(specs)
}

pub fn tool_access_for_name(name: &str, rt: &WorkbenchRuntime) -> Option<&'static str> {
    if !rt.tools_available(false) {
        return None;
    }
    let allow_write = rt.tools_available(true);
    match name {
        "list_sources" | "get_source" | "search_corpus" | "list_corpora" => Some("read_only"),
        "scan_abstracts" => Some(if allow_write { "exclusive" } else { "read_only" }),
        "register_source"
        | "update_source"
        | "set_source_text"
        | "remove_source"
        | "attribute_span"
        | "update_claim_status"
        | "add_research_note"
        | "save_corpus"
        | "import_corpus"
        | "search_databases"
        | "search_doi"
        | "verify_source"
        | "ask_source"
        | "attach_artifact"
        | "manage_artifacts" => {
            if allow_write {
                Some("exclusive")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn emit_tool_accepted(batch_id: &str, call_index: usize) {
    let _ = emit_json(
        "l1.tools.accepted",
        &json_obj([
            ("batch_id", json_str(batch_id)),
            ("call_index", json_u64(call_index as u64)),
        ]),
    );
}

fn emit_tool_output(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    text: &str,
    is_error: bool,
) {
    let _ = emit_json(
        "l1.tools.finished",
        &json_obj([
            ("batch_id", json_str(batch_id)),
            ("call_id", json_str(call_id)),
            ("call_index", json_u64(call_index as u64)),
            (
                "outcome",
                json_obj([
                    ("kind", json_str("output")),
                    (
                        "content",
                        JsonValue::Array(vec![json_obj([
                            ("kind", json_str("text")),
                            ("text", json_str(text)),
                        ])]),
                    ),
                    ("is_error", JsonValue::Bool(is_error)),
                ]),
            ),
            ("meta", json_obj([])),
        ]),
    );
}

/// Dispatch `l1.tools.start` for the 18 Science Workbench research tools.
pub fn handle_tool_start(payload: &JsonValue) -> i32 {
    let name = payload.get("name").and_then(JsonValue::as_str).unwrap_or("");
    let rt = WorkbenchRuntime::load();
    if tool_access_for_name(name, &rt).is_none() {
        return CONTROL_CONTINUE;
    }

    let batch_id = payload
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_id = payload
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_index = payload
        .get("call_index")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as usize;
    let args_raw = payload
        .get("arguments_json")
        .and_then(JsonValue::as_str)
        .unwrap_or("{}");

    emit_tool_accepted(batch_id, call_index);

    let args = match parse_json_str(if args_raw.trim().is_empty() {
        "{}"
    } else {
        args_raw
    }) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => {
            emit_tool_output(
                batch_id,
                call_id,
                call_index,
                "ERROR: Tool arguments must be a JSON object.",
                true,
            );
            return CONTROL_STOP;
        }
        Err(e) => {
            emit_tool_output(
                batch_id,
                call_id,
                call_index,
                &format!("ERROR: Invalid JSON arguments: {e}"),
                true,
            );
            return CONTROL_STOP;
        }
    };

    match name {
        "scan_abstracts" => {
            scanner::start_scan_abstracts(batch_id, call_id, call_index, &args);
        }
        "verify_source" => {
            workers::start_verify_source_tool(batch_id, call_id, call_index, &args);
        }
        "ask_source" => {
            workers::start_ask_source_tool(batch_id, call_id, call_index, &args);
        }
        "list_sources" | "get_source" | "search_corpus" | "list_corpora" => {
            dispatch_query_tool(name, batch_id, call_id, call_index, &args);
        }
        "search_databases" | "search_doi" => {
            dispatch_db_search_tool(name, batch_id, call_id, call_index, &args);
        }
        "register_source"
        | "update_source"
        | "set_source_text"
        | "remove_source"
        | "attribute_span"
        | "update_claim_status"
        | "add_research_note"
        | "save_corpus"
        | "import_corpus"
        | "attach_artifact" => {
            dispatch_cas_mutate_tool(name, batch_id, call_id, call_index, &args);
        }
        "manage_artifacts" => {
            dispatch_manage_artifacts_tool(batch_id, call_id, call_index, &args);
        }
        _ => return CONTROL_CONTINUE,
    }

    CONTROL_STOP
}

fn dispatch_query_tool(
    name: &str,
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let mut req_map = args.as_object().cloned().unwrap_or_default();
    if name == "get_source" {
        req_map.insert(
            String::from("tool_preview_chars"),
            json_i64(rt.config.tool_preview_chars),
        );
    }
    req_map.insert(String::from("action"), json_str(name));
    req_map.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
    let req = JsonValue::Object(req_map);
    submit_tool_effect(
        EFFECT_SCIENCE_STORE,
        "tool_query",
        name,
        batch_id,
        call_id,
        call_index,
        &req,
        &mut rt,
    );
}

fn dispatch_manage_artifacts_tool(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let action = args
        .get("action")
        .and_then(JsonValue::as_str)
        .unwrap_or("list")
        .trim()
        .to_ascii_lowercase();
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let mut payload = args.as_object().cloned().unwrap_or_default();
    payload.remove("action");
    match action.as_str() {
        "list" => {
            payload.insert(String::from("action"), json_str("list_artifacts"));
            payload.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
            let req = JsonValue::Object(payload);
            submit_tool_effect(
                EFFECT_SCIENCE_STORE,
                "tool_list_artifacts",
                "manage_artifacts",
                batch_id,
                call_id,
                call_index,
                &req,
                &mut rt,
            );
        }
        "sync" | "hydrate" | "evict" => {
            let op = match action.as_str() {
                "sync" => "sync_blobs",
                "hydrate" => "hydrate_artifact",
                _ => "evict_artifact",
            };
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str(op)),
                ("payload", JsonValue::Object(payload)),
            ]);
            submit_tool_effect(
                EFFECT_SCIENCE_STORE,
                "tool_cas_mutate",
                "manage_artifacts",
                batch_id,
                call_id,
                call_index,
                &req,
                &mut rt,
            );
        }
        other => {
            emit_tool_output(
                batch_id,
                call_id,
                call_index,
                &format!("ERROR: Unknown manage_artifacts action '{other}' (expected list|sync|hydrate|evict)."),
                true,
            );
        }
    }
}

fn dispatch_db_search_tool(
    name: &str,
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let mut req_map = args.as_object().cloned().unwrap_or_default();
    if !rt.config.contact_email.is_empty() && !req_map.contains_key("contact_email") {
        req_map.insert(
            String::from("contact_email"),
            json_str(&rt.config.contact_email),
        );
    }
    let buf_id = format!("db_{}_{}", name, &crate::state::sha256_hex(call_id.as_bytes())[..6]);
    req_map.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
    req_map.insert(String::from("op"), json_str(name));
    req_map.insert(String::from("results_buffer_id"), json_str(&buf_id));
    let req = JsonValue::Object(req_map);
    submit_tool_effect(
        EFFECT_SCIENCE_SEARCH,
        "tool_db_search",
        name,
        batch_id,
        call_id,
        call_index,
        &req,
        &mut rt,
    );
}

fn dispatch_cas_mutate_tool(
    name: &str,
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let mut payload = args.as_object().cloned().unwrap_or_default();

    if name == "set_source_text" {
        // Resolve `buffer_id` inline via `l3.buffers.get` if provided
        if let Some(bid) = payload
            .remove("buffer_id")
            .and_then(|v| v.as_str().map(String::from))
            .filter(|s| !s.trim().is_empty())
        {
            match query_json("l3.buffers.get", &json_str(bid.trim())) {
                Ok(buf_rec) if buf_rec.as_object().is_some() => {
                    let txt = buf_rec
                        .get("text")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("");
                    payload.insert(String::from("text"), json_str(txt));
                }
                _ => {
                    emit_tool_output(
                        batch_id,
                        call_id,
                        call_index,
                        &format!("ERROR: Buffer '{bid}' not found."),
                        true,
                    );
                    return;
                }
            }
        }
        let cwd = current_session_cwd();
        if !cwd.is_empty() {
            payload.insert(String::from("cwd"), json_str(&cwd));
        }
        payload.insert(String::from("ocr_command"), json_str(&rt.config.ocr_command));
        payload.insert(
            String::from("pdf_text_command"),
            json_str(&rt.config.pdf_text_command),
        );
    } else if name == "attribute_span" || name == "attach_artifact" {
        let cwd = current_session_cwd();
        if !cwd.is_empty() {
            payload.insert(String::from("cwd"), json_str(&cwd));
        }
    } else if name == "save_corpus" {
        let target = payload
            .get("corpus_key")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !target.is_empty() {
            if let Err(e) = crate::state::validate_corpus_segment(&target) {
                emit_tool_output(batch_id, call_id, call_index, &format!("ERROR: {e}"), true);
                return;
            }
            payload.insert(String::from("target_corpus_key"), json_str(&target));
        }
    }

    let req = json_obj([
        ("action", json_str("mutate")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("op", json_str(name)),
        ("payload", JsonValue::Object(payload)),
        ("max_span_chars", json_i64(rt.config.max_span_chars)),
    ]);
    submit_tool_effect(
        EFFECT_SCIENCE_STORE,
        "tool_cas_mutate",
        name,
        batch_id,
        call_id,
        call_index,
        &req,
        &mut rt,
    );
}

#[allow(clippy::too_many_arguments)]
fn submit_tool_effect(
    effect_id: &str,
    op_kind: &str,
    tool_name: &str,
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    req: &JsonValue,
    rt: &mut WorkbenchRuntime,
) {
    match submit_json(effect_id, req) {
        Ok(op_id) => {
            let op_wire = op_id.to_wire();
            rt.in_flight_ops.insert(
                op_wire.clone(),
                json_obj([
                    ("kind", json_str(op_kind)),
                    ("tool_name", json_str(tool_name)),
                    ("batch_id", json_str(batch_id)),
                    ("call_id", json_str(call_id)),
                    ("call_index", json_u64(call_index as u64)),
                    (
                        "results_buffer_id",
                        json_str(
                            req.get("results_buffer_id")
                                .and_then(JsonValue::as_str)
                                .unwrap_or(""),
                        ),
                    ),
                ]),
            );
            rt.active_tool_calls.push(PendingToolCall {
                batch_id: batch_id.to_string(),
                call_id: call_id.to_string(),
                call_index,
                tool_name: tool_name.to_string(),
                op_id: op_wire,
                extra: JsonValue::Null,
            });
            rt.save();
        }
        Err(_) => {
            emit_tool_output(
                batch_id,
                call_id,
                call_index,
                "ERROR: Science Workbench corpus driver unavailable.",
                true,
            );
        }
    }
}

pub fn handle_tool_cancel(payload: &JsonValue, rt: &mut WorkbenchRuntime) {
    let batch_id = payload
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_index = payload
        .get("call_index")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as usize;
    let reason = payload
        .get("reason")
        .and_then(JsonValue::as_str)
        .unwrap_or("cancelled");

    if let Some(pos) = rt
        .active_tool_calls
        .iter()
        .position(|c| c.batch_id == batch_id && c.call_index == call_index)
    {
        let call = rt.active_tool_calls.remove(pos);
        if call.tool_name == "scan_abstracts" && rt.active_scans.contains_key(&call.op_id) {
            if let Some(run) = rt.active_scans.get_mut(&call.op_id)
                && let Some(o) = run.as_object_mut()
            {
                o.insert("tool_finished".into(), JsonValue::Bool(true));
            }
            let _ = scanner::cancel_scan_jobs(rt, &call.op_id);
        } else {
            rt.in_flight_ops.remove(&call.op_id);
            if let Some(uid) = UniqueId::from_wire(&call.op_id) {
                let _ = cancel(uid);
            }
        }
        rt.save();
        let _ = emit_json(
            "l1.tools.finished",
            &json_obj([
                ("batch_id", json_str(&call.batch_id)),
                ("call_id", json_str(&call.call_id)),
                ("call_index", json_u64(call.call_index as u64)),
                (
                    "outcome",
                    json_obj([("kind", json_str("cancelled")), ("reason", json_str(reason))]),
                ),
                ("meta", json_obj([])),
            ]),
        );
    }
}

/// Complete standard `tool_query`, `tool_cas_mutate`, or `tool_db_search` I/O frames.
pub fn handle_tool_io_complete(
    op_id_str: &str,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    if !matches!(
        kind,
        "tool_query" | "tool_cas_mutate" | "tool_db_search" | "tool_list_artifacts"
    ) {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }

    rt.active_tool_calls.retain(|c| c.op_id != op_id_str);
    let batch_id = meta.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_id = meta.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    let tool_name = meta
        .get("tool_name")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let outcome = frame.get("outcome");
    let status = outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    if status == "cancelled" {
        rt.save();
        let _ = emit_json(
            "l1.tools.finished",
            &json_obj([
                ("batch_id", json_str(batch_id)),
                ("call_id", json_str(call_id)),
                ("call_index", json_u64(call_index as u64)),
                (
                    "outcome",
                    json_obj([("kind", json_str("cancelled")), ("reason", json_str("cancelled"))]),
                ),
                ("meta", json_obj([])),
            ]),
        );
        return true;
    }

    if status != "completed" {
        let err = outcome
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("driver operation failed");
        rt.save();
        emit_tool_output(
            batch_id,
            call_id,
            call_index,
            &format!("ERROR: {tool_name} failed: {err}"),
            true,
        );
        return true;
    }

    let Some(res) = outcome.and_then(|o| o.get("res")) else {
        rt.save();
        emit_tool_output(
            batch_id,
            call_id,
            call_index,
            "ERROR: Empty driver response.",
            true,
        );
        return true;
    };

    let is_err = res
        .get("is_error")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let mut st = WorkbenchState::load();
    if let Some(summary) = res.get("summary") {
        sync_summary_and_reproject(&mut st, summary);
    }

    if kind == "tool_db_search" {
        let mut stored_buf_id: Option<String> = None;
        if let Some(md) = res
            .get("results_buffer_markdown")
            .and_then(JsonValue::as_str)
            && !md.is_empty()
        {
            let buf_id = meta
                .get("results_buffer_id")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("db_search_results");
            let _ = emit_json(
                "l3.buffers.mutate",
                &json_obj([
                    ("op", json_str("put_scratch")),
                    ("id", json_str(buf_id)),
                    ("text", json_str(md)),
                    ("source_label", json_str(format!("science://{tool_name}"))),
                    ("editable", JsonValue::Bool(false)),
                    ("mirrorable", JsonValue::Bool(true)),
                    ("live", JsonValue::Null),
                ]),
            );
            stored_buf_id = Some(buf_id.to_string());
        }
        if !is_err && res.get("mutated").and_then(JsonValue::as_bool).unwrap_or(false) {
            request_panel_refresh(&mut st, rt, false, false, false);
        }
        let base_text = res
            .get("summary_text")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| res.get("result_text").and_then(JsonValue::as_str))
            .unwrap_or("Search complete.");
        let full_text = if let Some(bid) = stored_buf_id {
            format!("{base_text}\n\nFull results buffer: `{bid}` (inspect via `view(buffer_id=\"{bid}\")`).")
        } else {
            base_text.to_string()
        };
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, &full_text, is_err);
        return true;
    }

    if kind == "tool_cas_mutate" {
        if !is_err && res.get("mutated").and_then(JsonValue::as_bool).unwrap_or(false) {
            request_panel_refresh(&mut st, rt, false, false, false);
        }
        let text = res
            .get("result_text")
            .and_then(JsonValue::as_str)
            .unwrap_or("OK");
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, text, is_err);
        return true;
    }

    if kind == "tool_list_artifacts" {
        let arts = res
            .get("artifacts")
            .and_then(JsonValue::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let text = if arts.is_empty() {
            String::from("No tracked artifacts found.")
        } else {
            let mut lines = vec![format!("Tracked artifacts ({}):", arts.len())];
            for a in arts {
                let aid = a.get("id").and_then(JsonValue::as_str).unwrap_or("");
                let sid = a.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
                let role = a.get("role").and_then(JsonValue::as_str).unwrap_or("");
                let fname = a.get("filename").and_then(JsonValue::as_str).unwrap_or("");
                let state = a.get("storage_state").and_then(JsonValue::as_str).unwrap_or("");
                let bytes = a.get("byte_len").and_then(JsonValue::as_u64).unwrap_or(0);
                let uri = a.get("remote_uri").and_then(JsonValue::as_str).unwrap_or("");
                let rem = if uri.is_empty() {
                    String::new()
                } else {
                    format!(" · remote: `{uri}`")
                };
                lines.push(format!(
                    "- `{aid}` ({sid}) [{role}] `{fname}` ({}, state=`{state}`{rem})",
                    science_core::normalize::format_bytes_human(bytes)
                ));
            }
            lines.join("\n")
        };
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, &text, is_err);
        return true;
    }

    // tool_query
    let text = res.get("text").and_then(JsonValue::as_str).unwrap_or("");
    rt.save();
    emit_tool_output(batch_id, call_id, call_index, text, is_err);
    true
}

// =========================================================================
// Buffer Guard Component (`comp_idx = 0`): Virtual Readonly Buffers +
// `close_buffer` / `view` / `grep` Interception
// =========================================================================

pub fn is_science_virtual_buffer(buf_id: &str) -> bool {
    matches!(buf_id, "science_sources" | "science_spans" | "science_notes")
        || (buf_id.starts_with("ref_")
            && (buf_id.ends_with("_fulltext") || buf_id.ends_with("_abstract")))
        || buf_id.starts_with("scispan_")
        || buf_id.starts_with("scinote_")
}

pub fn collect_special_buffers(mode: &str, _st: &WorkbenchState, rt: &WorkbenchRuntime) -> JsonValue {
    if mode == MODE_READER {
        return JsonValue::Array(vec![json_obj([
            ("id", json_str(PARENT_TRANSCRIPT_BUFFER_ID)),
            (
                "description",
                json_str(
                    "Live read-only chronological prose transcript of the parent session (user messages and final assistant replies only).",
                ),
            ),
        ])]);
    }
    if !rt.tools_available(false) {
        return JsonValue::Array(Vec::new());
    }
    // Register ONLY the 3 top-level index buffers; per-item buffers (`ref_<sid>_{fulltext,abstract}`,
    // `scispan_<sp>`, `scinote_<nid>`) resolve lazily on demand via `l3.buffers.specials.resolve`
    // and `handle_buffer_guard_tool_start`, avoiding O(N) enumeration storms at 10k-50k+ sources.
    JsonValue::Array(vec![
        json_obj([
            ("id", json_str("science_sources")),
            (
                "description",
                json_str("Live read-only Science Workbench sources index (IDs, status, access tier, buffer IDs)."),
            ),
        ]),
        json_obj([
            ("id", json_str("science_spans")),
            (
                "description",
                json_str("Live read-only Science Workbench attributed spans & verbatim quotes index."),
            ),
        ]),
        json_obj([
            ("id", json_str("science_notes")),
            (
                "description",
                json_str("Live read-only Science Workbench research notes index."),
            ),
        ]),
    ])
}

pub fn resolve_special_buffer(
    fold_env: &JsonValue,
    mode: &str,
    rt: &WorkbenchRuntime,
) -> JsonValue {
    if let Some(acc) = fold_env.get("acc")
        && !matches!(acc, JsonValue::Null)
    {
        return acc.clone();
    }
    let bid = fold_env
        .get("input")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if mode == MODE_READER && bid == PARENT_TRANSCRIPT_BUFFER_ID {
        let text = if !rt.reader_parent_transcript_text.is_empty() {
            rt.reader_parent_transcript_text.clone()
        } else {
            String::from(
                "# Parent Session Transcript (Prose Only — Chronological)\n\n(No parent transcript is currently available.)\n",
            )
        };
        return json_obj([
            ("id", json_str(PARENT_TRANSCRIPT_BUFFER_ID)),
            ("label", json_str("science://parent_transcript")),
            ("text", json_str(text)),
        ]);
    }
    if is_science_virtual_buffer(bid) && rt.tools_available(false) {
        if let Some(text) = rt.virtual_buffers.get(bid) {
            return json_obj([
                ("id", json_str(bid)),
                ("label", json_str(format!("science://{bid}"))),
                ("text", json_str(text)),
            ]);
        }
        if matches!(bid, "science_sources" | "science_spans" | "science_notes") {
            return json_obj([
                ("id", json_str(bid)),
                ("label", json_str(format!("science://{bid}"))),
                ("text", json_str(format!("# {bid}\n\n(Corpus index empty or syncing.)\n"))),
            ]);
        }
    }
    JsonValue::Null
}

/// Intercept `close_buffer`, `view`, and `grep` on Science Workbench virtual buffers (or `parent_transcript` on `science-reader`).
pub fn handle_buffer_guard_tool_start(payload: &JsonValue, mode: &str) -> i32 {
    let name = payload.get("name").and_then(JsonValue::as_str).unwrap_or("");
    if !matches!(name, "close_buffer" | "view" | "grep") {
        return CONTROL_CONTINUE;
    }
    let args_raw = payload
        .get("arguments_json")
        .and_then(JsonValue::as_str)
        .unwrap_or("{}");
    let Ok(args) = parse_json_str(args_raw) else {
        return CONTROL_CONTINUE;
    };
    let mut target = args
        .get("buffer")
        .or_else(|| args.get("buffer_id"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if target.is_empty()
        && name == "close_buffer"
        && let Some(arr) = args.get("buffers").and_then(JsonValue::as_array)
    {
        for item in arr {
            if let Some(bid) = item.as_str().map(str::trim)
                && ((mode == MODE_READER && bid == PARENT_TRANSCRIPT_BUFFER_ID)
                    || is_science_virtual_buffer(bid))
            {
                target = bid.to_string();
                break;
            }
        }
    }
    let target = target.as_str();
    if target.is_empty() {
        return CONTROL_CONTINUE;
    }

    let batch_id = payload
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_id = payload
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_index = payload
        .get("call_index")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as usize;

    let mut rt = WorkbenchRuntime::load();

    // 1. Reader mode `parent_transcript`
    if mode == MODE_READER && target == PARENT_TRANSCRIPT_BUFFER_ID {
        if name == "close_buffer" {
            emit_tool_accepted(batch_id, call_index);
            emit_tool_output(
                batch_id,
                call_id,
                call_index,
                "ERROR: parent_transcript is a live read-only buffer and cannot be closed.",
                true,
            );
            return CONTROL_STOP;
        }
        if rt.is_tool_synced(call_id) {
            return CONTROL_CONTINUE;
        }
        let (parent_sid, root_sid) = resolve_reader_parent_and_root_sids();
        if parent_sid.is_empty() {
            return CONTROL_CONTINUE;
        }
        let req = json_obj([
            ("action", json_str("transcript_read")),
            ("parent_session_id", json_str(&parent_sid)),
            ("root_session_id", json_str(&root_sid)),
        ]);
        if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
            emit_tool_accepted(batch_id, call_index);
            let op_wire = op_id.to_wire();
            rt.in_flight_ops.insert(
                op_wire.clone(),
                json_obj([
                    ("kind", json_str("guard_read_parent_transcript")),
                    ("orig_payload", payload.clone()),
                ]),
            );
            rt.active_tool_calls.push(PendingToolCall {
                batch_id: batch_id.to_string(),
                call_id: call_id.to_string(),
                call_index,
                tool_name: name.to_string(),
                op_id: op_wire,
                extra: JsonValue::Null,
            });
            rt.save();
            return CONTROL_STOP;
        }
        return CONTROL_CONTINUE;
    }

    // 2. Science / RLM-bridge virtual buffers
    if !is_science_virtual_buffer(target) || !rt.tools_available(false) {
        return CONTROL_CONTINUE;
    }

    if name == "close_buffer" {
        emit_tool_accepted(batch_id, call_index);
        if target.starts_with("scispan_") && rt.tools_available(true) {
            let st = WorkbenchState::load();
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str("delete_span_buffer")),
                ("payload", json_obj([("buffer_id", json_str(target))])),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                let op_wire = op_id.to_wire();
                rt.in_flight_ops.insert(
                    op_wire.clone(),
                    json_obj([
                        ("kind", json_str("guard_delete_span")),
                        ("buffer_id", json_str(target)),
                        ("batch_id", json_str(batch_id)),
                        ("call_id", json_str(call_id)),
                        ("call_index", json_u64(call_index as u64)),
                    ]),
                );
                rt.active_tool_calls.push(PendingToolCall {
                    batch_id: batch_id.to_string(),
                    call_id: call_id.to_string(),
                    call_index,
                    tool_name: String::from("close_buffer"),
                    op_id: op_wire,
                    extra: JsonValue::Null,
                });
                rt.save();
                return CONTROL_STOP;
            }
        }
        emit_tool_output(
            batch_id,
            call_id,
            call_index,
            &format!(
                "ERROR: {target} is a live read-only Science Workbench buffer and cannot be closed."
            ),
            true,
        );
        return CONTROL_STOP;
    }

    // `view` / `grep`: refresh from CAS once per `call_id`, then re-emit `l1.tools.start`!
    if rt.is_tool_synced(call_id) {
        return CONTROL_CONTINUE;
    }
    let st = WorkbenchState::load();
    let req = json_obj([
        ("action", json_str("render_virtual_buffer")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("buffer_id", json_str(target)),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        emit_tool_accepted(batch_id, call_index);
        let op_wire = op_id.to_wire();
        rt.in_flight_ops.insert(
            op_wire.clone(),
            json_obj([
                ("kind", json_str("guard_refresh_vbuf")),
                ("buffer_id", json_str(target)),
                ("orig_payload", payload.clone()),
            ]),
        );
        rt.active_tool_calls.push(PendingToolCall {
            batch_id: batch_id.to_string(),
            call_id: call_id.to_string(),
            call_index,
            tool_name: name.to_string(),
            op_id: op_wire,
            extra: JsonValue::Null,
        });
        rt.save();
        return CONTROL_STOP;
    }

    CONTROL_CONTINUE
}

pub fn handle_buffer_guard_io(
    op_id_str: &str,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    rt.active_tool_calls.retain(|c| c.op_id != op_id_str);
    let op_status = frame
        .get("outcome")
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if op_status == "cancelled" {
        rt.save();
        return true;
    }
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));

    match kind {
        "guard_refresh_vbuf" => {
            let bid = meta.get("buffer_id").and_then(JsonValue::as_str).unwrap_or("");
            let found = res
                .and_then(|r| r.get("found"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            if op_status == "completed"
                && found
                && let Some(txt) = res.and_then(|r| r.get("text")).and_then(JsonValue::as_str)
            {
                rt.put_virtual_buffer(bid, txt);
            } else {
                rt.virtual_buffers.remove(bid);
            }
            if let Some(orig) = meta.get("orig_payload") {
                let cid = orig.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
                rt.mark_tool_synced(cid);
                rt.save();
                let _ = emit_json("l1.tools.start", orig);
            } else {
                rt.save();
            }
            true
        }
        "guard_read_parent_transcript" => {
            if op_status == "completed"
                && let Some(txt) = res.and_then(|r| r.get("text")).and_then(JsonValue::as_str)
                && !txt.is_empty()
            {
                rt.reader_parent_transcript_text = txt.to_string();
            }
            if let Some(orig) = meta.get("orig_payload") {
                let cid = orig.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
                rt.mark_tool_synced(cid);
                rt.save();
                let _ = emit_json("l1.tools.start", orig);
            } else {
                rt.save();
            }
            true
        }
        "guard_delete_span" => {
            let bid = meta.get("buffer_id").and_then(JsonValue::as_str).unwrap_or("");
            let batch_id = meta.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
            let call_id = meta.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
            let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
            if op_status != "completed" {
                rt.save();
                let err = frame
                    .get("outcome")
                    .and_then(|o| o.get("error"))
                    .and_then(JsonValue::as_str)
                    .unwrap_or("Failed to delete span buffer.");
                emit_tool_output(batch_id, call_id, call_index, &format!("ERROR: {err}"), true);
                return true;
            }
            rt.virtual_buffers.remove(bid);
            let mut st = WorkbenchState::load();
            if let Some(summary) = res.and_then(|r| r.get("summary")) {
                sync_summary_and_reproject(&mut st, summary);
            }
            request_panel_refresh(&mut st, rt, false, false, false);
            rt.save();
            let text = res
                .and_then(|r| r.get("result_text"))
                .and_then(JsonValue::as_str)
                .unwrap_or("Deleted span.");
            let is_err = res
                .and_then(|r| r.get("is_error"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            emit_tool_output(batch_id, call_id, call_index, text, is_err);
            true
        }
        "render_panels" => {
            let reopen = meta.get("reopen").and_then(JsonValue::as_bool).unwrap_or(false);
            let focus_sources = meta
                .get("focus_sources")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let focus_catalog = meta
                .get("focus_catalog")
                .and_then(JsonValue::as_bool)
                .unwrap_or(true);
            if op_status == "completed"
                && let Some(r) = res
            {
                let snap_raw = r
                    .get("panel_snapshot")
                    .filter(|v| v.as_object().is_some())
                    .unwrap_or(r);
                let mut st = WorkbenchState::load();
                crate::panels::publish_panel_snapshot_result(
                    snap_raw,
                    &mut st,
                    rt,
                    reopen,
                    focus_sources,
                    focus_catalog,
                );
            }
            rt.save();
            true
        }
        _ => {
            rt.in_flight_ops.insert(op_id_str.to_string(), meta);
            false
        }
    }
}

pub fn resolve_reader_parent_and_root_sids() -> (String, String) {
    // 1. Prefer Track A L3 `SessionContext` (`l3.session.context`)
    if let Ok(ctx) = azo_plugin_sdk::session_context() {
        let p = ctx.parent_session_id.unwrap_or_default();
        let r = ctx.root_session_id;
        if !p.trim().is_empty() || (!r.trim().is_empty() && r != ctx.session_id) {
            return (
                if !p.trim().is_empty() { p.clone() } else { r.clone() },
                if !r.trim().is_empty() { r } else { p },
            );
        }
    }
    let Ok(meta) = query_json("ms.current_meta", &JsonValue::Null) else {
        return (String::new(), String::new());
    };
    // 2. Check science.reader_source param (interactive reader spawned without subagent contract)
    if let Some(b64) = meta
        .get("params")
        .and_then(|p| p.get(crate::state::PARAM_READER_SOURCE))
        .and_then(JsonValue::as_str)
        && let Ok(bytes) = azo_plugin_sdk::decode_base64(b64)
        && let Ok(val) = azo_plugin_sdk::parse_json(&bytes)
    {
        let p = val
            .get("parent_session_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let r = val
            .get("root_session_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !p.is_empty() || !r.is_empty() {
            return (
                if !p.is_empty() { p.clone() } else { r.clone() },
                if !r.is_empty() { r } else { p },
            );
        }
    }
    // 3. Check subagent.contract param (JSON or legacy binary)
    if let Some(b64) = meta
        .get("params")
        .and_then(|p| p.get(crate::subagent_wire::PARAM_KEY_SUBAGENT_CONTRACT))
        .and_then(JsonValue::as_str)
        && let Ok(bytes) = azo_plugin_sdk::decode_base64(b64)
        && let Ok(contract) = crate::subagent_wire::decode_child_contract(&bytes)
    {
        let p = contract.parent_session_id;
        let r = contract.root_session_id;
        return (
            if !p.is_empty() { p.clone() } else { r.clone() },
            if !r.is_empty() { r } else { p },
        );
    }
    // 4. Fallback to created_by
    if let Some(cb) = meta.get("created_by").and_then(JsonValue::as_str)
        && !cb.trim().is_empty()
    {
        return (cb.trim().to_string(), cb.trim().to_string());
    }
    (String::new(), String::new())
}
