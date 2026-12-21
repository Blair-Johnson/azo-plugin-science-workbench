#![forbid(unsafe_code)]

//! `/sources` slash command family (`l3.frontend.slash_commands.list` & `.input`).

use azo_plugin_sdk::{
    JsonValue, emit_json, json_i64, json_obj, json_str, submit_json,
};

use crate::panels::{close_panel, hide_all_panels, request_panel_refresh, resolve_export_path};
use crate::state::{
    EFFECT_SCIENCE_STORE, PANEL_CATALOG_ID, WorkbenchRuntime, WorkbenchState,
    current_session_cwd, validate_corpus_segment,
};

pub fn build_slash_command_specs() -> JsonValue {
    let choice = |val: &str, desc: &str| {
        json_obj([
            ("value", json_str(val)),
            ("display_value", json_str(val)),
            ("description", json_str(desc)),
        ])
    };
    JsonValue::Array(vec![json_obj([
        ("name", json_str("sources")),
        (
            "summary",
            json_str("Open Science Workbench panels, export BibTeX, or manage project corpora."),
        ),
        ("section", json_str("Science Workbench")),
        ("argument_name", json_str("subcommand")),
        (
            "usage",
            json_str("/sources [full|hide|export [path]|corpus [save [key]|import <key>|sync [--evict]|export-bundle [path]|import-bundle <path>]]"),
        ),
        ("raw", JsonValue::Bool(false)),
        ("aliases", JsonValue::Array(Vec::new())),
        (
            "choices",
            JsonValue::Array(vec![
                choice("full", "Open maximized fullscreen Science Workbench catalog"),
                choice("hide", "Close Science Workbench panels"),
                choice("export", "Export registered sources to BibTeX (default: sources.bib)"),
                choice("corpus", "Inspect active corpus stats and saved project corpora"),
                choice("corpus save", "Snapshot current workbench corpus under project + key"),
                choice("corpus import", "Import a saved project corpus into this session"),
                choice("corpus sync", "Push local artifact blobs to configured remote backend"),
                choice("corpus export-bundle", "Export portable JSONL corpus bundle"),
                choice("corpus import-bundle", "Import a portable JSONL corpus bundle"),
            ]),
        ),
        ("available", JsonValue::Bool(true)),
    ])])
}

/// Handle `l3.frontend.slash_commands.input`. Returns `true` if claimed.
pub fn handle_slash_command_input(payload: &JsonValue) -> bool {
    let cmd = payload
        .get("command")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if cmd != "sources" {
        return false;
    }
    let dispatch_id = payload
        .get("dispatch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let args = payload
        .get("args")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();

    let _ = emit_json("l3.frontend.slash_commands.claimed", &json_str(dispatch_id));

    let mut st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();

    let mut parts = args.splitn(2, char::is_whitespace);
    let sub = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let rest = parts.next().unwrap_or("").trim();

    match sub.as_str() {
        "" | "open" | "show" => {
            close_panel(PANEL_CATALOG_ID);
            st.active_view = String::from("split");
            st.last_docked_view = String::from("split");
            st.save();
            request_panel_refresh(&mut st, &mut rt, true, true, false);
            let _ = emit_json(
                "l3.frontend.set_notice",
                &json_str(format!(
                    "Science Workbench opened ({} sources, {} spans).",
                    st.stats.sources, st.stats.spans
                )),
            );
        }
        "full" => {
            st.active_view = String::from("full");
            st.save();
            request_panel_refresh(&mut st, &mut rt, true, false, true);
            let _ = emit_json(
                "l3.frontend.set_notice",
                &json_str(format!(
                    "Opened full Science Workbench catalog ({} sources).",
                    st.stats.sources
                )),
            );
        }
        "hide" | "close" => {
            hide_all_panels(&mut st);
            let _ = emit_json(
                "l3.frontend.set_notice",
                &json_str("Science Workbench panels hidden."),
            );
        }
        "export" => {
            let export_path = resolve_export_path(if rest.is_empty() { "sources.bib" } else { rest });
            let req = json_obj([
                ("action", json_str("export_bibtex")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("export_path", json_str(&export_path)),
                ("cwd", json_str(current_session_cwd())),
            ]);
            match submit_json(EFFECT_SCIENCE_STORE, &req) {
                Ok(op_id) => {
                    rt.in_flight_ops.insert(
                        op_id.to_wire(),
                        json_obj([
                            ("kind", json_str("cmd_export_bib")),
                            ("export_path", json_str(&export_path)),
                        ]),
                    );
                    rt.save();
                    let _ = emit_json(
                        "l3.frontend.set_notice",
                        &json_str(format!("Exporting BibTeX to {export_path}...")),
                    );
                }
                Err(_) => {
                    let _ = emit_json(
                        "l3.frontend.set_notice",
                        &json_str("Failed to export BibTeX: corpus driver unavailable."),
                    );
                }
            }
        }
        "corpus" => {
            handle_corpus_subcommand(rest, &mut st, &mut rt);
        }
        _ => {
            let _ = emit_json(
                "l3.frontend.set_notice",
                &json_str(
                    "Usage: /sources [full|hide|export [path]|corpus [save [key]|import <key>]]",
                ),
            );
        }
    }

    true
}

fn handle_corpus_subcommand(rest: &str, st: &mut WorkbenchState, rt: &mut WorkbenchRuntime) {
    let mut parts = rest.splitn(2, char::is_whitespace);
    let action = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let arg = parts.next().unwrap_or("").trim();

    match action.as_str() {
        "" | "list" | "info" => {
            let req = json_obj([
                ("action", json_str("export_corpus_inspector")),
                ("corpus_key", json_str(st.effective_corpus_key())),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([("kind", json_str("cmd_corpus_inspector"))]),
                );
                rt.save();
            }
        }
        "save" => {
            let raw_key = if arg.is_empty() {
                st.effective_corpus_key()
            } else {
                arg.to_string()
            };
            let clean_key = match validate_corpus_segment(&raw_key) {
                Ok(k) => k,
                Err(e) => {
                    let _ = emit_json("l3.frontend.set_notice", &json_str(e));
                    return;
                }
            };
            let cur_key = st.effective_corpus_key();
            st.corpus_key = clean_key.clone();
            st.save();
            if !rt.root_session_id.is_empty() {
                let _ = submit_json(
                    EFFECT_SCIENCE_STORE,
                    &json_obj([
                        ("action", json_str("binding_write")),
                        ("root_session_id", json_str(&rt.root_session_id)),
                        ("corpus_key", json_str(&clean_key)),
                        ("mode", json_str("science")),
                    ]),
                );
            }
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(cur_key)),
                ("op", json_str("save_corpus")),
                ("payload", json_obj([("target_corpus_key", json_str(&clean_key))])),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([
                        ("kind", json_str("cmd_corpus_save")),
                        ("corpus_key", json_str(&clean_key)),
                    ]),
                );
                rt.save();
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str(format!("Saving corpus '{clean_key}'...")),
                );
            }
        }
        "import" => {
            if arg.is_empty() {
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str("Usage: /sources corpus import <key>"),
                );
                return;
            }
            let src_key = match validate_corpus_segment(arg) {
                Ok(k) => k,
                Err(e) => {
                    let _ = emit_json("l3.frontend.set_notice", &json_str(e));
                    return;
                }
            };
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str("import_corpus")),
                (
                    "payload",
                    json_obj([
                        ("source_corpus_key", json_str(&src_key)),
                        ("mode", json_str("merge")),
                    ]),
                ),
                ("max_span_chars", json_i64(rt.config.max_span_chars)),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([
                        ("kind", json_str("cmd_corpus_import")),
                        ("source_corpus_key", json_str(&src_key)),
                    ]),
                );
                rt.save();
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str(format!("Importing corpus '{src_key}'...")),
                );
            }
        }
        "sync" => {
            let evict = arg.split_whitespace().any(|a| a == "--evict");
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str("sync_blobs")),
                ("payload", json_obj([("evict_local", JsonValue::Bool(evict))])),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([("kind", json_str("cmd_corpus_save"))]),
                );
                rt.save();
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str("Syncing artifact blobs to remote backend..."),
                );
            }
        }
        "export-bundle" => {
            let path = if arg.is_empty() {
                format!("{}.jsonl", st.effective_corpus_key())
            } else {
                arg.to_string()
            };
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str("export_bundle")),
                (
                    "payload",
                    json_obj([
                        ("path", json_str(&path)),
                        ("cwd", json_str(current_session_cwd())),
                    ]),
                ),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([("kind", json_str("cmd_corpus_save"))]),
                );
                rt.save();
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str(format!("Exporting JSONL bundle to {path}...")),
                );
            }
        }
        "import-bundle" => {
            if arg.is_empty() {
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str("Usage: /sources corpus import-bundle <path>"),
                );
                return;
            }
            let req = json_obj([
                ("action", json_str("mutate")),
                ("corpus_key", json_str(st.effective_corpus_key())),
                ("op", json_str("import_bundle")),
                (
                    "payload",
                    json_obj([
                        ("path", json_str(arg)),
                        ("cwd", json_str(current_session_cwd())),
                    ]),
                ),
            ]);
            if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([("kind", json_str("cmd_corpus_import"))]),
                );
                rt.save();
                let _ = emit_json(
                    "l3.frontend.set_notice",
                    &json_str(format!("Importing JSONL bundle '{arg}'...")),
                );
            }
        }
        _ => {
            let _ = emit_json(
                "l3.frontend.set_notice",
                &json_str("Usage: /sources corpus [save [key]|import <key>|sync [--evict]|export-bundle [path]|import-bundle <path>]"),
            );
        }
    }
}
