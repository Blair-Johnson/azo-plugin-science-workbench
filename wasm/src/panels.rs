#![forbid(unsafe_code)]

//! `ui:panels-v1` publishing (`science.sources` + `science.catalog`) and `l3.frontend.ui_action` handler.
//!
//! Heavy table/detail `PanelSpec` JSON construction is delegated to `science.corpus.query`
//! (`render_panel_data`) so WASM stays compact and 100% consistent with the CAS corpus.

use azo_plugin_sdk::{
    JsonValue, emit_json, json_i64, json_obj, json_str, json_u64, submit_json,
};

use crate::citations::sync_summary_and_reproject;
use crate::state::{
    EFFECT_CAS_MUTATE, EFFECT_QUERY, PANEL_CATALOG_ID, PANEL_SOURCES_ID, WorkbenchJobsState,
    WorkbenchRuntime, WorkbenchState, current_session_cwd,
};

const VALID_SOURCES_TABS: &[&str] = &["sources", "claims", "notes"];
const VALID_CATALOG_TABS: &[&str] = &["all", "claims", "bibtex", "notes"];

pub fn emit_panel_notice(panel_id: &str, text: &str) {
    let _ = emit_json(
        "l3.ui_panels.emit_effect",
        &json_obj([
            ("panel_id", json_str(panel_id)),
            (
                "effect",
                json_obj([("type", json_str("notice")), ("text", json_str(text))]),
            ),
        ]),
    );
}

pub fn emit_panel_copy(panel_id: &str, text: &str, label: &str) {
    let _ = emit_json(
        "l3.ui_panels.emit_effect",
        &json_obj([
            ("panel_id", json_str(panel_id)),
            (
                "effect",
                json_obj([
                    ("type", json_str("copy_text")),
                    ("text", json_str(text)),
                    ("label", json_str(label)),
                ]),
            ),
        ]),
    );
}

pub fn emit_panel_navigate(panel_id: &str, tab_id: Option<&str>, item_id: Option<&str>) {
    let mut eff = std::collections::BTreeMap::new();
    eff.insert("type".into(), json_str("navigate"));
    if let Some(t) = tab_id {
        eff.insert("tab_id".into(), json_str(t));
    }
    if let Some(i) = item_id {
        eff.insert("item_id".into(), json_str(i));
    }
    let _ = emit_json(
        "l3.ui_panels.emit_effect",
        &json_obj([
            ("panel_id", json_str(panel_id)),
            ("effect", JsonValue::Object(eff)),
        ]),
    );
}

pub fn close_panel(panel_id: &str) {
    let _ = emit_json("l3.ui_panels.close", &json_str(panel_id));
}

pub fn hide_all_panels(st: &mut WorkbenchState) {
    st.active_view = String::from("none");
    st.last_docked_view = String::from("none");
    st.save();
    close_panel(PANEL_CATALOG_ID);
    close_panel(PANEL_SOURCES_ID);
}

/// Request a fresh `render_panel_data` render from the IPC driver and publish active panels.
pub fn request_panel_refresh(
    st: &mut WorkbenchState,
    rt: &mut WorkbenchRuntime,
    bump_seq: bool,
    focus_sources: bool,
    focus_catalog: bool,
) {
    request_panel_refresh_with_navigate(
        st,
        rt,
        bump_seq,
        focus_sources,
        focus_catalog,
        None,
    );
}

pub fn request_panel_refresh_with_navigate(
    st: &mut WorkbenchState,
    rt: &mut WorkbenchRuntime,
    bump_seq: bool,
    focus_sources: bool,
    focus_catalog: bool,
    pending_navigate: Option<(&str, Option<&str>, Option<&str>)>,
) {
    if rt.is_rlm_bridge || st.active_view == "none" {
        return;
    }
    if bump_seq {
        st.opened_seq = st.opened_seq.saturating_add(1);
        st.save();
    }
    let jobs = WorkbenchJobsState::load();
    let panels = if st.active_view == "full" {
        vec![json_str(PANEL_CATALOG_ID)]
    } else {
        vec![json_str(PANEL_SOURCES_ID)]
    };
    let req = json_obj([
        ("action", json_str("render_panel_data")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("active_view", json_str(&st.active_view)),
        ("active_sources_tab", json_str(&st.active_sources_tab)),
        ("active_catalog_tab", json_str(&st.active_catalog_tab)),
        ("opened_seq", json_u64(st.opened_seq)),
        ("focus_sources", JsonValue::Bool(focus_sources)),
        ("focus_catalog", JsonValue::Bool(focus_catalog)),
        ("active_jobs", jobs.active_jobs_panel_map()),
        ("panels", JsonValue::Array(panels)),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_QUERY, &req) {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("kind".into(), json_str("render_panels"));
        meta.insert("active_view".into(), json_str(&st.active_view));
        if let Some((nav_panel, nav_tab, nav_item)) = pending_navigate {
            let mut nav = std::collections::BTreeMap::new();
            nav.insert("panel_id".into(), json_str(nav_panel));
            if let Some(t) = nav_tab {
                nav.insert("tab_id".into(), json_str(t));
            }
            if let Some(i) = nav_item {
                nav.insert("item_id".into(), json_str(i));
            }
            meta.insert("pending_navigate".into(), JsonValue::Object(nav));
        }
        rt.in_flight_ops
            .insert(op_id.to_wire(), JsonValue::Object(meta));
        rt.save();
    }
}

/// Publish `sources_panel` / `catalog_panel` from a `render_panel_data` response object.
pub fn publish_panel_data_result(res: &JsonValue, st: &mut WorkbenchState) {
    if let Some(src_ids) = res.get("source_ids").and_then(JsonValue::as_array) {
        let summary = json_obj([
            (
                "corpus_key",
                json_str(
                    res.get("corpus_key")
                        .and_then(JsonValue::as_str)
                        .unwrap_or(&st.corpus_key),
                ),
            ),
            (
                "cas_version",
                json_u64(res.get("cas_version").and_then(JsonValue::as_u64).unwrap_or(st.cas_version)),
            ),
            (
                "stats",
                res.get("stats").cloned().unwrap_or_else(|| st.stats.to_json()),
            ),
            ("source_ids", JsonValue::Array(src_ids.clone())),
            (
                "span_ids",
                res.get("span_ids")
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Array(Vec::new())),
            ),
            (
                "note_ids",
                res.get("note_ids")
                    .cloned()
                    .unwrap_or_else(|| JsonValue::Array(Vec::new())),
            ),
        ]);
        sync_summary_and_reproject(st, &summary);
    }

    if st.active_view == "none" {
        close_panel(PANEL_CATALOG_ID);
        close_panel(PANEL_SOURCES_ID);
        return;
    }

    if st.active_view == "full" {
        if let Some(cat) = res.get("catalog_panel")
            && !matches!(cat, JsonValue::Null)
        {
            let _ = emit_json("l3.ui_panels.publish", cat);
        }
    } else {
        close_panel(PANEL_CATALOG_ID);
        if let Some(src_panel) = res.get("sources_panel")
            && !matches!(src_panel, JsonValue::Null)
        {
            let _ = emit_json("l3.ui_panels.publish", src_panel);
        }
    }
}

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
    Vec::new()
}

fn submit_panel_mutation(
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
    panel_id: &str,
    mut_payload: JsonValue,
    notice_override: Option<&str>,
) {
    let req = json_obj([
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("op", json_str("panel_mutation")),
        ("payload", mut_payload),
        ("max_span_chars", json_i64(rt.config.max_span_chars)),
        ("include_panel_data", JsonValue::Bool(true)),
        ("active_view", json_str(&st.active_view)),
        ("active_sources_tab", json_str(&st.active_sources_tab)),
        ("active_catalog_tab", json_str(&st.active_catalog_tab)),
        ("opened_seq", json_u64(st.opened_seq)),
        ("active_jobs", WorkbenchJobsState::load().active_jobs_panel_map()),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_CAS_MUTATE, &req) {
        let mut meta = std::collections::BTreeMap::new();
        meta.insert("kind".into(), json_str("panel_mutation"));
        meta.insert("panel_id".into(), json_str(panel_id));
        if let Some(n) = notice_override {
            meta.insert("notice".into(), json_str(n));
        }
        rt.in_flight_ops
            .insert(op_id.to_wire(), JsonValue::Object(meta));
        rt.save();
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
        "tab_changed" => {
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
            if panel_id == PANEL_CATALOG_ID {
                if VALID_CATALOG_TABS.contains(&tab_id) {
                    st.active_catalog_tab = tab_id.to_string();
                } else if item_id.starts_with("span_") {
                    st.active_catalog_tab = String::from("claims");
                } else if item_id.starts_with("src_") {
                    st.active_catalog_tab = String::from("all");
                }
                st.active_view = String::from("full");
                st.save();
                request_panel_refresh(&mut st, &mut rt, true, false, true);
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
                request_panel_refresh(&mut st, &mut rt, true, true, false);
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
            let target_tab = if tab_id == "claims" { "claims" } else { "all" };
            st.active_catalog_tab = target_tab.to_string();
            st.active_view = String::from("full");
            st.save();
            let pending_nav = if !item_id.trim().is_empty() {
                Some((PANEL_CATALOG_ID, Some(target_tab), Some(item_id.trim())))
            } else {
                None
            };
            request_panel_refresh_with_navigate(&mut st, &mut rt, true, false, true, pending_nav);
        }
        "open_split" | "show_sources" => {
            close_panel(PANEL_CATALOG_ID);
            st.active_view = String::from("split");
            st.last_docked_view = String::from("split");
            st.save();
            request_panel_refresh(&mut st, &mut rt, true, true, false);
        }
        "toggle_pin" => {
            if source_targets.is_empty() {
                let msg = "Select a source to pin or unpin.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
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
                None,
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
                    None,
                );
            } else {
                let msg = "Select a source to dispatch verification.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
            }
        }
        "manual_verify" | "cycle_verify" => {
            let tlist = if !source_targets.is_empty() {
                source_targets
            } else {
                span_targets
            };
            if tlist.is_empty() {
                let msg = "Select a source or claim to manually override status.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
                return true;
            }
            submit_panel_mutation(
                &st,
                &mut rt,
                panel_id,
                json_obj([
                    ("action", json_str("cycle_status")),
                    (
                        "target_ids",
                        JsonValue::Array(tlist.iter().map(json_str).collect()),
                    ),
                    ("actor", json_str("human")),
                    (
                        "reason",
                        json_str("Manual status override from workbench panel."),
                    ),
                ]),
                None,
            );
        }
        "ask_interactive" => {
            let target_id = source_targets
                .first()
                .or_else(|| span_targets.first())
                .cloned()
                .unwrap_or_default();
            if target_id.is_empty() {
                let msg = "Select a source or claim with tracked full text or abstract to open an interactive reader.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
                return true;
            }
            crate::workers::launch_interactive_reader(&target_id, panel_id);
        }
        "mark_supported" => {
            if span_targets.is_empty() {
                let msg = "Select a claim to mark supported.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
                return true;
            }
            let mut statuses = std::collections::BTreeMap::new();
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
                None,
            );
        }
        "mark_disputed" => {
            if !span_targets.is_empty() {
                let mut statuses = std::collections::BTreeMap::new();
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
                    None,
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
                    None,
                );
            } else {
                let msg = "Select a claim or source to mark disputed/conflict.";
                emit_panel_notice(panel_id, msg);
                let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
            }
        }
        "copy_bib" => {
            let on_bib_tab = tab_id == "bibtex"
                || (tab_id.is_empty()
                    && panel_id == PANEL_CATALOG_ID
                    && st.active_catalog_tab == "bibtex");
            let mut req_args = std::collections::BTreeMap::new();
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !on_bib_tab && !bib_targets.is_empty() {
                req_args.insert(
                    "source_ids".into(),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            let req = json_obj([
                ("action", json_str("export_bibtex")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("args", JsonValue::Object(req_args)),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_QUERY, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([
                        ("kind", json_str("panel_copy_bib")),
                        ("panel_id", json_str(panel_id)),
                    ]),
                );
                rt.save();
            }
        }
        "export_bib" => {
            let raw_path = payload
                .get("payload")
                .and_then(|p| p.get("path"))
                .and_then(JsonValue::as_str)
                .unwrap_or("sources.bib");
            let export_path = resolve_export_path(raw_path);
            let mut req_args = std::collections::BTreeMap::new();
            req_args.insert("export_path".into(), json_str(&export_path));
            let bib_targets: Vec<String> = if !source_targets.is_empty() {
                source_targets.clone()
            } else {
                span_targets.clone()
            };
            if !bib_targets.is_empty() {
                req_args.insert(
                    "source_ids".into(),
                    JsonValue::Array(bib_targets.iter().map(json_str).collect()),
                );
            }
            let req = json_obj([
                ("action", json_str("export_bibtex")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("args", JsonValue::Object(req_args)),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_QUERY, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([
                        ("kind", json_str("panel_export_bib")),
                        ("panel_id", json_str(panel_id)),
                        ("export_path", json_str(&export_path)),
                    ]),
                );
                rt.save();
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
