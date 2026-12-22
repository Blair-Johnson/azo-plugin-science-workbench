#![deny(unsafe_code)]

//! Agent Zoo WASM Sans-I/O plugin crate for Science Workbench.
//!
//! Supports all 5 modes with 100% functional parity to the Python Science Workbench:
//! - `science`: full research workbench (18 tools, CAS corpus, panels, `/sources`, 11 `/config`
//!   settings, citation auto-linking, scanner, verifier/reader workers, transcript mirror, virtual buffers)
//! - `science-verifier`: verifier worker prompt block (keeps full subagent toolset, no RLM bridge)
//! - `science-reader`: full-text paper reader prompt block + inline CAS source hydration before
//!   turn 1 + live `parent_transcript` readonly virtual buffer
//! - `subagent` / `subagent_readonly`: conditional `science_rlm_bridge` that resolves root
//!   `science` binding under a turn-1 blocker and activates RW/RO corpus tools only inside a
//!   `science` session tree.

pub mod citations;
pub mod commands;
pub mod panels;
pub mod prompts;
pub mod scanner;
pub mod settings;
pub mod state;
pub mod subagent_wire;
pub mod tools;
pub mod transcript;
pub mod workers;

use azo_plugin_sdk::{
    ABI_VERSION, CONTROL_CONTINUE, CONTROL_STOP, HOST_CAP_TRANSFORM_PROJECTED_ITEMS_BATCH,
    JsonValue, UniqueId, cancel, decode_base64, emit_json, json_obj, json_str, json_u64,
    ops_json, parse_json, query_json, read_input, register_input_has_capability, session_context,
    session_id, submit_json, write_error, write_output_json,
};

use state::{
    ALL_CUSTOM_EFFECTS, EFFECT_SCIENCE_FS, EFFECT_SCIENCE_SEARCH, EFFECT_SCIENCE_STORE,
    MODE_READER, MODE_SCIENCE, MODE_SUBAGENT, MODE_SUBAGENT_READONLY, MODE_VERIFIER,
    PARAM_READER_SOURCE, QUERY_ID_REQUIRED_RELOAD_TAGS, SLICE_JOBS, SLICE_RUNTIME, SLICE_STATE,
    ScienceConfig, TAG_SCIENCE_RLM_BRIDGE_COORDINATOR, TAG_SCIENCE_WORKBENCH_COORDINATOR,
    WorkbenchJobsState, WorkbenchRuntime, WorkbenchState, current_pipeline_id, id_set,
};

// =========================================================================
// Mode-Aware Declarative DAG Registration (`azo_register`)
// =========================================================================

fn custom_effects_json() -> JsonValue {
    JsonValue::Array(
        ALL_CUSTOM_EFFECTS
            .iter()
            .map(|id| {
                json_obj([
                    ("id", json_str(*id)),
                    ("survivable", JsonValue::Bool(false)),
                ])
            })
            .collect(),
    )
}

fn buffer_guard_ordering(guard_comp_id: &str) -> JsonValue {
    let targets = [
        "l3.buffers.read.view",
        "l3.buffers.edit.tools",
        "l3.buffers.scratch_edit.tools",
        "l3.buffers.grep.tool",
    ];
    JsonValue::Array(
        targets
            .iter()
            .map(|target| {
                json_obj([
                    ("before_kind", json_str("component")),
                    ("before_id", json_str(guard_comp_id)),
                    ("after_kind", json_str("component")),
                    ("after_id", json_str(*target)),
                    ("optional", JsonValue::Bool(true)),
                ])
            })
            .collect(),
    )
}

fn standard_slices_json() -> JsonValue {
    JsonValue::Array(vec![
        json_obj([
            ("id", json_str(SLICE_STATE)),
            ("durable", JsonValue::Bool(true)),
            ("schema_version", json_u64(1)),
            ("on_fork", json_str("clone")),
        ]),
        json_obj([
            ("id", json_str(SLICE_JOBS)),
            ("durable", JsonValue::Bool(true)),
            ("schema_version", json_u64(1)),
            ("on_fork", json_str("reset")),
        ]),
        json_obj([
            ("id", json_str(SLICE_RUNTIME)),
            ("durable", JsonValue::Bool(false)),
            ("schema_version", json_u64(1)),
            ("on_fork", json_str("reset")),
        ]),
    ])
}

fn coordinator_emits_and_io() -> JsonValue {
    JsonValue::Array(vec![
        json_str("l1.timer.sleep"),        // 0
        json_str(EFFECT_SCIENCE_STORE),    // 1
        json_str(EFFECT_SCIENCE_SEARCH),   // 2
        json_str(EFFECT_SCIENCE_FS),       // 3
        json_str("ms.session.run"),        // 4
        json_str("ms.session.spawn"),      // 5
        json_str("ms.session.control"),    // 6
        json_str("ms.session.send"),       // 7
        json_str("ms.session.watch"),      // 8
        json_str("ms.session.inspect"),    // 9
    ])
}

pub fn build_registration_for_mode(mode: &str) -> JsonValue {
    build_registration_for_mode_with_caps(mode, false)
}

pub fn build_registration_for_mode_with_caps(
    mode: &str,
    supports_batch_projection: bool,
) -> JsonValue {
    let norm = mode.trim().to_ascii_lowercase();
    match norm.as_str() {
        MODE_VERIFIER => {
            let prompt_comp = json_obj([
                ("id", json_str("science_verifier.prompt")),
                ("tags", JsonValue::Array(Vec::new())),
                ("emits", JsonValue::Array(Vec::new())),
                ("on_messages", JsonValue::Array(Vec::new())),
                ("on_io", JsonValue::Array(Vec::new())),
                (
                    "on_queries",
                    JsonValue::Array(vec![json_obj([
                        ("kind", json_str("collect")),
                        ("id", json_str("l1.prompt.blocks")),
                    ])]),
                ),
            ]);
            let feature = json_obj([
                ("id", json_str("science_verifier")),
                ("requires", JsonValue::Array(Vec::new())),
                ("unique_tags", JsonValue::Array(Vec::new())),
                ("slices", JsonValue::Array(Vec::new())),
                ("ordering", JsonValue::Array(Vec::new())),
                ("components", JsonValue::Array(vec![prompt_comp])),
            ]);
            json_obj([
                ("features", JsonValue::Array(vec![feature])),
                ("custom_messages", JsonValue::Array(Vec::new())),
                ("custom_queries", JsonValue::Array(Vec::new())),
                ("custom_effects", JsonValue::Array(Vec::new())),
            ])
        }
        MODE_READER => {
            let reader_comp = json_obj([
                ("id", json_str("science_reader.guard")),
                ("tags", JsonValue::Array(vec![json_str("l3.buffers.specials")])),
                (
                    "emits",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                (
                    "on_messages",
                    JsonValue::Array(vec![
                        json_str("kernel.session_started"),
                        json_str("kernel.session_stopping"),
                        json_str("l1.tools.start"),
                        json_str("l1.tools.cancel"),
                        json_str("kernel.pipeline_reloaded"),
                    ]),
                ),
                (
                    "on_io",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                (
                    "on_queries",
                    JsonValue::Array(vec![
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.prompt.blocks")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.turn.blockers")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l3.buffers.specials.list")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("l3.buffers.specials.resolve")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.tools.active_calls")),
                        ]),
                    ]),
                ),
            ]);
            let feature = json_obj([
                ("id", json_str("science_reader")),
                ("requires", JsonValue::Array(Vec::new())),
                ("unique_tags", JsonValue::Array(Vec::new())),
                (
                    "slices",
                    JsonValue::Array(vec![json_obj([
                        ("id", json_str(SLICE_RUNTIME)),
                        ("durable", JsonValue::Bool(false)),
                        ("schema_version", json_u64(1)),
                        ("on_fork", json_str("reset")),
                    ])]),
                ),
                ("ordering", buffer_guard_ordering("science_reader.guard")),
                ("components", JsonValue::Array(vec![reader_comp])),
            ]);
            json_obj([
                ("features", JsonValue::Array(vec![feature])),
                ("custom_messages", JsonValue::Array(Vec::new())),
                ("custom_queries", JsonValue::Array(Vec::new())),
                ("custom_effects", custom_effects_json()),
            ])
        }
        MODE_SUBAGENT | MODE_SUBAGENT_READONLY => {
            let guard_comp = json_obj([
                ("id", json_str("science_rlm_bridge.buffer_guard")),
                ("tags", JsonValue::Array(vec![json_str("l3.buffers.specials")])),
                (
                    "emits",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                ("on_messages", JsonValue::Array(vec![json_str("l1.tools.start")])),
                (
                    "on_io",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                (
                    "on_queries",
                    JsonValue::Array(vec![
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l3.buffers.specials.list")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("l3.buffers.specials.resolve")),
                        ]),
                    ]),
                ),
            ]);

            let coord_comp = json_obj([
                ("id", json_str("science_rlm_bridge.coordinator")),
                (
                    "tags",
                    JsonValue::Array(vec![
                        json_str("l1.tools"),
                        json_str("l2.session_control.cancel_hooks"),
                        json_str(TAG_SCIENCE_RLM_BRIDGE_COORDINATOR),
                    ]),
                ),
                ("emits", coordinator_emits_and_io()),
                (
                    "on_messages",
                    JsonValue::Array(vec![
                        json_str("kernel.session_started"),
                        json_str("kernel.session_stopping"),
                        json_str("l1.tools.start"),
                        json_str("l1.tools.cancel"),
                        json_str("l1.llm.finished"),
                        json_str("l1.transcript.updated"),
                        json_str("l2.session_control.cancel_session"),
                        json_str("kernel.pipeline_reloaded"),
                    ]),
                ),
                ("on_io", coordinator_emits_and_io()),
                (
                    "on_queries",
                    JsonValue::Array(vec![
                        json_obj([("kind", json_str("collect")), ("id", json_str("l1.tools.catalog"))]),
                        json_obj([("kind", json_str("fold")), ("id", json_str("l1.tools.access"))]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.tools.active_calls")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.prompt.blocks")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.turn.blockers")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.interrupts.format_channel")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.interrupts.active_sources")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.context.working_set")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l2.session_control.collect_sessions")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("ms.resolve_owned_child")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("l3.frontend.status_extras")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str(QUERY_ID_REQUIRED_RELOAD_TAGS)),
                        ]),
                    ]),
                ),
            ]);

            let feature = json_obj([
                ("id", json_str("science_rlm_bridge")),
                ("requires", JsonValue::Array(Vec::new())),
                (
                    "unique_tags",
                    JsonValue::Array(vec![json_str(TAG_SCIENCE_RLM_BRIDGE_COORDINATOR)]),
                ),
                ("slices", standard_slices_json()),
                (
                    "ordering",
                    buffer_guard_ordering("science_rlm_bridge.buffer_guard"),
                ),
                ("components", JsonValue::Array(vec![guard_comp, coord_comp])),
            ]);

            json_obj([
                ("features", JsonValue::Array(vec![feature])),
                ("custom_messages", JsonValue::Array(Vec::new())),
                ("custom_queries", JsonValue::Array(Vec::new())),
                ("custom_effects", custom_effects_json()),
            ])
        }
        // `science` (and `default` when `azo-plugin check` validates the module)
        _ => {
            let guard_comp = json_obj([
                ("id", json_str("science_workbench.buffer_guard")),
                ("tags", JsonValue::Array(vec![json_str("l3.buffers.specials")])),
                (
                    "emits",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                ("on_messages", JsonValue::Array(vec![json_str("l1.tools.start")])),
                (
                    "on_io",
                    JsonValue::Array(vec![json_str(EFFECT_SCIENCE_STORE)]),
                ),
                (
                    "on_queries",
                    JsonValue::Array(vec![
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l3.buffers.specials.list")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("l3.buffers.specials.resolve")),
                        ]),
                    ]),
                ),
            ]);

            let coord_comp = json_obj([
                ("id", json_str("science_workbench.coordinator")),
                (
                    "tags",
                    JsonValue::Array(vec![
                        json_str("l1.tools"),
                        json_str("l2.session_control.cancel_hooks"),
                        json_str(TAG_SCIENCE_WORKBENCH_COORDINATOR),
                    ]),
                ),
                ("emits", coordinator_emits_and_io()),
                (
                    "on_messages",
                    JsonValue::Array(vec![
                        json_str("kernel.session_started"),
                        json_str("kernel.session_stopping"),
                        json_str("l1.tools.start"),
                        json_str("l1.tools.cancel"),
                        json_str("l1.llm.finished"),
                        json_str("l1.transcript.updated"),
                        json_str("l3.frontend.slash_commands.input"),
                        json_str("l3.frontend.ui_action"),
                        json_str("l3.frontend.plugin_settings.intercept"),
                        json_str("l2.session_control.cancel_session"),
                        json_str("kernel.pipeline_reloaded"),
                    ]),
                ),
                ("on_io", coordinator_emits_and_io()),
                (
                    "on_queries",
                    JsonValue::Array(vec![
                        json_obj([("kind", json_str("collect")), ("id", json_str("l1.tools.catalog"))]),
                        json_obj([("kind", json_str("fold")), ("id", json_str("l1.tools.access"))]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.tools.active_calls")),
                        ]),
                        json_obj([("kind", json_str("collect")), ("id", json_str("l1.config.specs"))]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.config.validate")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.prompt.blocks")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.interrupts.format_channel")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.interrupts.active_sources")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l1.context.working_set")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l2.session_control.collect_sessions")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("ms.resolve_owned_child")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l3.frontend.slash_commands.list")),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str("l3.frontend.plugin_settings.ui_meta")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            ("id", json_str("l3.frontend.status_extras")),
                        ]),
                        json_obj([
                            ("kind", json_str("fold")),
                            (
                                "id",
                                json_str(if supports_batch_projection {
                                    "l3.frontend.transform_projected_items"
                                } else {
                                    "l3.frontend.transform_projected_item"
                                }),
                            ),
                        ]),
                        json_obj([
                            ("kind", json_str("collect")),
                            ("id", json_str(QUERY_ID_REQUIRED_RELOAD_TAGS)),
                        ]),
                    ]),
                ),
            ]);

            let feature = json_obj([
                ("id", json_str("science_workbench")),
                ("requires", JsonValue::Array(Vec::new())),
                (
                    "unique_tags",
                    JsonValue::Array(vec![json_str(TAG_SCIENCE_WORKBENCH_COORDINATOR)]),
                ),
                ("slices", standard_slices_json()),
                (
                    "ordering",
                    buffer_guard_ordering("science_workbench.buffer_guard"),
                ),
                ("components", JsonValue::Array(vec![guard_comp, coord_comp])),
            ]);

            json_obj([
                ("features", JsonValue::Array(vec![feature])),
                ("custom_messages", JsonValue::Array(Vec::new())),
                ("custom_queries", JsonValue::Array(Vec::new())),
                ("custom_effects", custom_effects_json()),
            ])
        }
    }
}

// =========================================================================
// Lifecycle Handlers (`science`, `science-reader`, `science_rlm_bridge`)
// =========================================================================

fn on_science_session_started(payload: &JsonValue) {
    let origin = payload
        .get("kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("fresh");
    bootstrap_science_coordinator(origin);
}

fn submit_science_binding_write(rt: &mut WorkbenchRuntime, corpus_key: &str) {
    if !rt.root_session_id.is_empty()
        && let Ok(op_id) = submit_json(
            EFFECT_SCIENCE_STORE,
            &json_obj([
                ("action", json_str("binding_write")),
                ("root_session_id", json_str(&rt.root_session_id)),
                ("corpus_key", json_str(corpus_key)),
                ("mode", json_str("science")),
            ]),
        )
    {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([("kind", json_str("binding_write"))]),
        );
    }
}

fn submit_science_startup_cas_sync(
    rt: &mut WorkbenchRuntime,
    corpus_key: &str,
    want_panel: bool,
) {
    if let Ok(op_id) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("sync")),
            ("corpus_key", json_str(corpus_key)),
            ("include_panel_snapshot", JsonValue::Bool(want_panel)),
        ]),
    ) {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([("kind", json_str("startup_cas_sync"))]),
        );
    }
}

/// Returns `true` for `rt.in_flight_ops` kinds backed by survivable `ms.session.run` effects.
pub fn is_survivable_in_flight_kind(kind: &str) -> bool {
    matches!(kind, "verify_session_run" | "ask_session_run")
}

/// Extracts the `kernel.session_stopping` shutdown mode (`"leave"` vs `"terminate"`) from the
/// WASM message payload (which `azo-core` serializes as a JSON string `"leave"` / `"terminate"`,
/// with defensive fallback for `{"mode": "..."}` objects).
pub fn stopping_mode_from_payload(payload: &JsonValue) -> &str {
    payload
        .as_str()
        .or_else(|| payload.get("mode").and_then(JsonValue::as_str))
        .unwrap_or("terminate")
}

/// Determines which ops to cancel during `kernel.session_stopping` and updates `rt.in_flight_ops`.
///
/// Under `mode == "leave"` (parent `/suspend` or binary `/reload`), survivable `ms.session.run`
/// ops (`verify_session_run`, `ask_session_run`) are NOT cancelled so running `science-verifier`
/// and `science-reader` children detach and re-attach cleanly. Volatile ops are still cancelled.
/// Under `mode == "terminate"` (or unknown), all in-flight ops and any active durable job
/// `active_op_id`s are returned for cancellation.
pub fn collect_ops_to_cancel_on_stopping(
    rt: &mut WorkbenchRuntime,
    jobs: Option<&WorkbenchJobsState>,
    mode: &str,
) -> Vec<UniqueId> {
    let is_leave = mode == "leave";
    let mut to_cancel = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    let all_ops: Vec<(String, JsonValue)> = rt
        .in_flight_ops
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    if is_leave {
        rt.in_flight_ops.retain(|_, meta| {
            let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
            is_survivable_in_flight_kind(kind)
        });
    } else {
        rt.in_flight_ops.clear();
    }

    for (op_wire, meta) in all_ops {
        let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
        if is_leave && is_survivable_in_flight_kind(kind) {
            continue;
        }
        if let Some(uid) = UniqueId::from_wire(&op_wire)
            && seen.insert(uid)
        {
            to_cancel.push(uid);
        }
    }

    if !is_leave
        && let Some(jobs) = jobs
    {
        for job in jobs.active_jobs.values() {
            if job.is_active()
                && let Some(op_wire) = job.active_op_id.as_deref()
                && let Some(uid) = UniqueId::from_wire(op_wire)
                && seen.insert(uid)
            {
                to_cancel.push(uid);
            }
        }
    }

    to_cancel
}

/// Retains only `rt.in_flight_ops` entries that are still genuinely live in the host kernel
/// (e.g., `verify_ingest_cas` / `verify_pool_release` / `record_reader_run` submitted during
/// reconciled `ms.session.run` terminal pumping right before `SessionStarted(Restored)` or
/// `PipelineReloaded`).
pub fn prune_stale_in_flight_ops_with(
    rt: &mut WorkbenchRuntime,
    live_ops: Option<&std::collections::BTreeSet<String>>,
) {
    if let Some(live) = live_ops {
        rt.in_flight_ops.retain(|op_wire, _| live.contains(op_wire));
    } else {
        rt.in_flight_ops.retain(|_, meta| {
            let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
            matches!(
                kind,
                "verify_session_run"
                    | "ask_session_run"
                    | "verify_ingest_cas"
                    | "verify_pool_release"
                    | "record_reader_run"
            )
        });
    }
}

fn prune_stale_in_flight_ops(rt: &mut WorkbenchRuntime) {
    let live_ops = ops_json().ok().map(|v| {
        let mut set = std::collections::BTreeSet::new();
        if let Some(arr) = v.as_array() {
            for entry in arr {
                if let Some(op_id) = entry.get("op_id").and_then(JsonValue::as_str)
                    && !op_id.is_empty()
                {
                    set.insert(op_id.to_string());
                }
            }
        }
        set
    });
    prune_stale_in_flight_ops_with(rt, live_ops.as_ref());
}

/// Refreshes RLM bridge mode flags (`mode`, `is_rlm_bridge`, `rlm_readonly`) on start or live
/// `/mode` switch (`subagent` <-> `subagent_readonly`) via `kernel.pipeline_reloaded`.
pub fn apply_rlm_bridge_mode_refresh(rt: &mut WorkbenchRuntime, mode: &str) {
    rt.stopping = false;
    rt.stopping_mode = None;
    rt.mode = mode.to_string();
    rt.is_rlm_bridge = true;
    rt.rlm_readonly = mode == MODE_SUBAGENT_READONLY;
    rt.rlm_binding_checked = false;
    rt.rlm_science_bound = false;
}

fn bootstrap_science_coordinator(origin: &str) {
    let mut st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();

    rt.stopping = false;
    rt.stopping_mode = None;
    rt.mode = String::from(MODE_SCIENCE);
    rt.is_rlm_bridge = false;
    rt.rlm_readonly = false;
    prune_stale_in_flight_ops(&mut rt);
    rt.active_tool_calls.clear();
    rt.active_scans.clear();
    rt.llm_call_to_scan.clear();
    rt.verifier_drain_timer_op = None;
    rt.parent_transcript_inflight_op = None;
    rt.detail_inflight_by_slot.clear();
    rt.widget_page_inflight.clear();

    let had_explicit_corpus =
        !st.corpus_key.trim().is_empty() && st.corpus_key.trim() != "default";
    let needs_binding_lookup = origin != "forked" && !had_explicit_corpus;

    let resolved_sid = session_context()
        .ok()
        .map(|ctx| ctx.session_id)
        .filter(|s| !s.trim().is_empty())
        .or_else(session_id);
    if let Some(sid) = resolved_sid
        && !sid.trim().is_empty()
    {
        rt.root_session_id = sid.clone();
        if !had_explicit_corpus || origin == "forked" {
            st.corpus_key = sid;
        }
    }
    let ckey = st.effective_corpus_key();
    let want_panel = st.active_view != "none";
    st.save();

    // Load config.yaml and mirror parent transcript immediately (corpus-key independent).
    if let Ok(op_id) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([("action", json_str("config_load"))]),
    ) {
        rt.in_flight_ops
            .insert(op_id.to_wire(), json_obj([("kind", json_str("load_config"))]));
    }
    transcript::submit_parent_transcript_mirror(&mut rt);

    // When entering science mode without a saved durable corpus_key (e.g. a migrated
    // legacy session switching from `default` to `science`), check for a pre-existing
    // binding on disk/SQLite before defaulting to `root_session_id` so named corpora
    // (e.g. `ai-crypto-feasibility`) are preserved rather than overwritten.
    let mut deferred_sync = false;
    if needs_binding_lookup
        && !rt.root_session_id.is_empty()
        && let Ok(op_id) = submit_json(
            EFFECT_SCIENCE_STORE,
            &json_obj([
                ("action", json_str("binding_resolve")),
                ("root_session_id", json_str(&rt.root_session_id)),
            ]),
        )
    {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([
                ("kind", json_str("science_startup_resolve_binding")),
                ("want_panel", JsonValue::Bool(want_panel)),
                ("reconcile_workers", JsonValue::Bool(origin == "restored")),
            ]),
        );
        deferred_sync = true;
    }

    if !deferred_sync {
        submit_science_binding_write(&mut rt, &ckey);
        submit_science_startup_cas_sync(&mut rt, &ckey, want_panel);
        if origin == "restored" {
            workers::reconcile_workers_on_restore(&mut rt);
        }
    }

    if origin == "reloaded" {
        workers::rehydrate_live_run_ops(&mut rt);
        let jobs = WorkbenchJobsState::load();
        if jobs
            .active_jobs
            .values()
            .any(|j| j.job_type == "verify" && j.status == "queued")
        {
            workers::arm_verifier_drain_timer(&mut rt, true);
        }
    }

    rt.save();
}

fn on_rlm_bridge_session_started(mode: &str, payload: &JsonValue) {
    let origin = payload
        .get("kind")
        .and_then(JsonValue::as_str)
        .or_else(|| {
            payload
                .get("origin")
                .and_then(|o| o.get("kind"))
                .and_then(JsonValue::as_str)
        })
        .unwrap_or("fresh");
    bootstrap_rlm_bridge(mode, origin);
}

fn bootstrap_rlm_bridge(mode: &str, origin: &str) {
    let mut rt = WorkbenchRuntime::load();
    apply_rlm_bridge_mode_refresh(&mut rt, mode);
    prune_stale_in_flight_ops(&mut rt);
    rt.active_tool_calls.clear();
    rt.active_scans.clear();
    rt.llm_call_to_scan.clear();
    rt.verifier_drain_timer_op = None;
    rt.parent_transcript_inflight_op = None;
    if origin == "reloaded" {
        workers::rehydrate_live_run_ops(&mut rt);
    }

    let (_parent_sid, root_sid) = tools::resolve_reader_parent_and_root_sids();
    if root_sid.is_empty() {
        rt.rlm_binding_checked = true;
        rt.rlm_science_bound = false;
        rt.save();
        if origin == "reloaded" {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    }

    rt.root_session_id = root_sid.clone();
    match submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("binding_resolve")),
            ("root_session_id", json_str(&root_sid)),
        ]),
    ) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([
                    ("kind", json_str("bridge_resolve_binding")),
                    ("restored", JsonValue::Bool(origin == "restored")),
                    ("reloaded", JsonValue::Bool(origin == "reloaded")),
                ]),
            );
            rt.save();
        }
        Err(_) => {
            rt.rlm_binding_checked = true;
            rt.rlm_science_bound = false;
            rt.save();
            if origin == "reloaded" {
                let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
            }
        }
    }
}

fn on_reader_session_started(is_reload: bool) {
    let mut rt = WorkbenchRuntime::load();
    rt.stopping = false;
    rt.stopping_mode = None;
    rt.mode = String::from(MODE_READER);
    prune_stale_in_flight_ops(&mut rt);
    rt.active_tool_calls.clear();
    rt.reader_hydrating = false;
    rt.reader_hydrated = false;
    rt.reader_hydrated_header.clear();
    rt.reader_hydrated_source_text.clear();
    rt.reader_interactive = false;

    let Ok(meta) = query_json("ms.current_meta", &JsonValue::Null) else {
        rt.save();
        if is_reload {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    };
    let Some(b64) = meta
        .get("params")
        .and_then(|p| p.get(PARAM_READER_SOURCE))
        .and_then(JsonValue::as_str)
    else {
        rt.save();
        if is_reload {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    };
    let Ok(bytes) = decode_base64(b64) else {
        rt.save();
        if is_reload {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    };
    let Ok(spec) = parse_json(&bytes) else {
        rt.save();
        if is_reload {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    };

    let ckey = spec
        .get("corpus_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("default");
    let source_id = spec
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let allow_abs = spec
        .get("allow_abstract_only")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    rt.reader_interactive = spec
        .get("interactive")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    if !is_reload
        && let Some(profile) = spec
            .get("profile")
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let _ = emit_json(
            "l1.config.set",
            &json_obj([
                ("key", json_str("llm.profile")),
                (
                    "value",
                    json_obj([("type", json_str("str")), ("v", json_str(profile))]),
                ),
                ("scope", json_str("session")),
            ]),
        );
    }

    if source_id.is_empty() {
        rt.save();
        if is_reload {
            let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
        }
        return;
    }

    rt.reader_hydrating = true;
    match submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("get_source_for_reader")),
            ("corpus_key", json_str(ckey)),
            ("source_id", json_str(source_id)),
            ("allow_abstract_only", JsonValue::Bool(allow_abs)),
        ]),
    ) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([("kind", json_str("reader_hydrate_source"))]),
            );
            rt.save();
        }
        Err(_) => {
            rt.reader_hydrating = false;
            rt.save();
            if is_reload {
                let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
            }
        }
    }
}

fn on_session_stopping(payload: &JsonValue) {
    let mode = stopping_mode_from_payload(payload);
    let mut rt = WorkbenchRuntime::load();
    rt.stopping = true;
    rt.stopping_mode = Some(mode.to_string());
    let jobs = if mode == "leave" {
        None
    } else {
        Some(WorkbenchJobsState::load())
    };
    let ops_to_cancel = collect_ops_to_cancel_on_stopping(&mut rt, jobs.as_ref(), mode);
    for uid in ops_to_cancel {
        let _ = cancel(uid);
    }
    let scan_keys: Vec<String> = rt.active_scans.keys().cloned().collect();
    for rk in scan_keys {
        let _ = scanner::cancel_scan_jobs(&mut rt, &rk);
    }
    rt.verifier_drain_timer_op = None;
    rt.parent_transcript_inflight_op = None;
    rt.detail_inflight_by_slot.clear();
    rt.widget_page_inflight.clear();
    rt.save();
}

// =========================================================================
// Unified Coordinator I/O Dispatch
// =========================================================================

fn dispatch_coordinator_io(eff_idx: i32, op_id: UniqueId, frame: &JsonValue) -> i32 {
    let op_wire = op_id.to_wire();
    let mut rt = WorkbenchRuntime::load();

    match eff_idx {
        // 0: l1.timer.sleep
        0 => {
            if frame.get("kind").and_then(JsonValue::as_str) == Some("terminal") {
                if scanner::handle_scan_deadline_timer(&op_wire, &mut rt) {
                    return CONTROL_CONTINUE;
                }
                if workers::handle_verifier_drain_timer(&op_wire, &mut rt) {
                    return CONTROL_CONTINUE;
                }
            }
            CONTROL_CONTINUE
        }
        // 1: science.store
        1 => {
            if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
                return CONTROL_CONTINUE;
            }
            let kind = rt
                .in_flight_ops
                .get(&op_wire)
                .and_then(|m| m.get("kind"))
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            match kind.as_str() {
                "startup_cas_sync" => {
                    rt.in_flight_ops.remove(&op_wire);
                    if let Some(res) = frame.get("outcome").and_then(|o| o.get("res")) {
                        let mut st = WorkbenchState::load();
                        if let Some(summary) = res.get("summary") {
                            citations::sync_summary_and_reproject(&mut st, summary);
                        }
                        if let Some(panel_snapshot) = res.get("panel_snapshot")
                            && panel_snapshot.as_object().is_some()
                        {
                            panels::publish_panel_snapshot_result(
                                panel_snapshot,
                                &mut st,
                                &mut rt,
                                true,
                                false,
                                false,
                            );
                        }
                    }
                    rt.save();
                }
                "load_config" | "save_config" => {
                    let _ = settings::handle_config_io(&op_wire, frame, &mut rt);
                }
                "parent_transcript_write" => {
                    let _ = transcript::handle_transcript_write_io(&op_wire, frame, &mut rt);
                }
                "verify_pool_acquire"
                | "verify_pool_release"
                | "verify_pool_claim"
                | "verify_pool_reconcile"
                | "verifier_pool_set_limit" => {
                    let _ = workers::handle_verifier_pool_io(&op_wire, frame, &mut rt);
                }
                "tool_cas_mutate" | "tool_query" | "tool_list_artifacts" => {
                    let _ = tools::handle_tool_io_complete(&op_wire, frame, &mut rt);
                }
                "scan_plan" => {
                    let _ = scanner::handle_scan_plan_io(&op_wire, frame, &mut rt);
                }
                "scan_fetch_batch" => {
                    let _ = scanner::handle_scan_fetch_batch_io(&op_wire, frame, &mut rt);
                }
                "scan_record_result" => {
                    let _ = scanner::handle_scan_record_result_io(&op_wire, frame, &mut rt);
                }
                "scan_finalize" => {
                    let _ = scanner::handle_scan_finalize_io(&op_wire, frame, &mut rt);
                }
                "verify_fetch_source" => {
                    let _ = workers::handle_verify_fetch_source_io(&op_wire, frame, &mut rt);
                }
                "verify_ingest_cas" => {
                    let _ = workers::handle_verify_ingest_cas_io(&op_wire, frame, &mut rt);
                }
                "ask_prepare" | "interactive_reader_prepare" => {
                    let _ = workers::handle_ask_prepare_io(&op_wire, frame, &mut rt);
                }
                "panel_mutation" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
                    let base_severity = meta
                        .get("severity")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("info");
                    let outcome = frame.get("outcome");
                    let completed = outcome
                        .and_then(|o| o.get("status"))
                        .and_then(JsonValue::as_str)
                        == Some("completed");
                    if completed
                        && let Some(res) = outcome.and_then(|o| o.get("res"))
                    {
                        let mut st = WorkbenchState::load();
                        if let Some(summary) = res.get("summary") {
                            citations::sync_summary_and_reproject(&mut st, summary);
                        }
                        if let Some(panel_snapshot) = res.get("panel_snapshot")
                            && panel_snapshot.as_object().is_some()
                        {
                            panels::publish_panel_snapshot_result(
                                panel_snapshot,
                                &mut st,
                                &mut rt,
                                false,
                                false,
                                false,
                            );
                        } else {
                            panels::request_panel_refresh(&mut st, &mut rt, false, false, false);
                        }
                        if let Some(txt) = res.get("result_text").and_then(JsonValue::as_str)
                            && !txt.is_empty()
                        {
                            let is_err = res
                                .get("is_error")
                                .and_then(JsonValue::as_bool)
                                .unwrap_or(false);
                            let mutated = res
                                .get("mutated")
                                .and_then(JsonValue::as_bool)
                                .unwrap_or(true);
                            let severity = if is_err {
                                "error"
                            } else if !mutated {
                                "warn"
                            } else {
                                base_severity
                            };
                            panels::emit_panel_notice_with_severity(panel_id, txt, severity);
                        }
                    } else {
                        let err = outcome
                            .and_then(|o| o.get("error"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("Panel mutation failed.");
                        panels::emit_panel_notice_with_severity(panel_id, err, "error");
                    }
                    rt.save();
                }
                "record_reader_run" => {
                    rt.in_flight_ops.remove(&op_wire);
                    let mut st = WorkbenchState::load();
                    if let Some(res) = frame.get("outcome").and_then(|o| o.get("res")) {
                        if let Some(summary) = res.get("summary") {
                            citations::sync_summary_and_reproject(&mut st, summary);
                        }
                        if let Some(panel_snapshot) = res.get("panel_snapshot")
                            && panel_snapshot.as_object().is_some()
                        {
                            panels::publish_panel_snapshot_result(
                                panel_snapshot,
                                &mut st,
                                &mut rt,
                                false,
                                false,
                                false,
                            );
                        } else {
                            panels::request_panel_refresh(&mut st, &mut rt, false, false, false);
                        }
                    } else {
                        panels::request_panel_refresh(&mut st, &mut rt, false, false, false);
                    }
                    rt.save();
                }
                "cmd_corpus_save" | "cmd_corpus_import" => {
                    rt.in_flight_ops.remove(&op_wire);
                    let outcome = frame.get("outcome");
                    let completed = outcome
                        .and_then(|o| o.get("status"))
                        .and_then(JsonValue::as_str)
                        == Some("completed");
                    let mut st = WorkbenchState::load();
                    if completed
                        && let Some(res) = outcome.and_then(|o| o.get("res"))
                    {
                        if let Some(summary) = res.get("summary") {
                            citations::sync_summary_and_reproject(&mut st, summary);
                        }
                        panels::request_panel_refresh(&mut st, &mut rt, false, false, false);
                        let msg = res
                            .get("result_text")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("Corpus operation complete.");
                        let _ = emit_json("l3.frontend.set_notice", &json_str(msg));
                    } else {
                        let err = outcome
                            .and_then(|o| o.get("error"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("Corpus operation failed.");
                        let _ = emit_json(
                            "l3.frontend.set_notice",
                            &json_str(format!("Corpus operation failed: {err}")),
                        );
                    }
                    rt.save();
                }
                "render_panels" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    let reopen = meta.get("reopen").and_then(JsonValue::as_bool).unwrap_or(false);
                    let focus_sources = meta
                        .get("focus_sources")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    let focus_catalog = meta
                        .get("focus_catalog")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true);
                    if let Some(res) = frame.get("outcome").and_then(|o| o.get("res")) {
                        let snap_raw = res
                            .get("panel_snapshot")
                            .filter(|v| v.as_object().is_some())
                            .unwrap_or(res);
                        let mut st = WorkbenchState::load();
                        panels::publish_panel_snapshot_result(
                            snap_raw,
                            &mut st,
                            &mut rt,
                            reopen,
                            focus_sources,
                            focus_catalog,
                        );
                        if let Some(nav) = meta.get("pending_navigate") {
                            let nav_panel = nav
                                .get("panel_id")
                                .and_then(JsonValue::as_str)
                                .unwrap_or("");
                            if !nav_panel.is_empty() {
                                let nav_tab = nav.get("tab_id").and_then(JsonValue::as_str);
                                let raw_item = nav.get("item_id").and_then(JsonValue::as_str);
                                let resolved_item =
                                    panels::resolve_pending_nav_item(snap_raw, nav_panel, raw_item);
                                panels::emit_panel_navigate(
                                    nav_panel,
                                    nav_tab,
                                    resolved_item.as_deref(),
                                );
                            }
                        }
                    }
                    rt.save();
                }
                "panel_page" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    panels::handle_panel_page_io(&op_wire, &meta, frame, &mut rt);
                    rt.save();
                }
                "panel_detail_patch" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    panels::handle_detail_patch_io(&op_wire, &meta, frame, &mut rt);
                    rt.save();
                }
                "panel_copy_bib" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
                    let outcome = frame.get("outcome");
                    let completed = outcome
                        .and_then(|o| o.get("status"))
                        .and_then(JsonValue::as_str)
                        == Some("completed");
                    if completed
                        && let Some(res) = outcome.and_then(|o| o.get("res"))
                    {
                        let bib = res.get("bibtex").and_then(JsonValue::as_str).unwrap_or("");
                        let cnt = res.get("count").and_then(JsonValue::as_u64).unwrap_or(0);
                        if cnt == 0 || bib.is_empty() {
                            panels::emit_panel_notice_with_severity(
                                panel_id,
                                "No sources available to copy as BibTeX.",
                                "warn",
                            );
                        } else {
                            panels::emit_panel_copy(panel_id, bib, &format!("BibTeX ({cnt})"));
                        }
                    } else {
                        let err = outcome
                            .and_then(|o| o.get("error"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("Failed to generate BibTeX.");
                        panels::emit_panel_notice_with_severity(panel_id, err, "error");
                    }
                    rt.save();
                }
                "panel_export_bib" | "cmd_export_bib" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
                    let path = meta
                        .get("export_path")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("sources.bib");
                    let outcome = frame.get("outcome");
                    let ok = outcome
                        .and_then(|o| o.get("status"))
                        .and_then(JsonValue::as_str)
                        == Some("completed");
                    let msg = if ok {
                        let cnt = outcome
                            .and_then(|o| o.get("res"))
                            .and_then(|r| r.get("count"))
                            .and_then(JsonValue::as_u64)
                            .unwrap_or(0);
                        format!("Exported {cnt} BibTeX source(s) to {path}")
                    } else {
                        let err = outcome
                            .and_then(|o| o.get("error"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("export failed");
                        format!("Failed to export BibTeX to {path}: {err}")
                    };
                    if !panel_id.is_empty() {
                        panels::emit_panel_notice_with_severity(
                            panel_id,
                            &msg,
                            if ok { "info" } else { "error" },
                        );
                    } else {
                        let _ = emit_json("l3.frontend.set_notice", &json_str(&msg));
                    }
                    rt.save();
                }
                "cmd_corpus_inspector" => {
                    rt.in_flight_ops.remove(&op_wire);
                    if let Some(res) = frame.get("outcome").and_then(|o| o.get("res")) {
                        let body = res
                            .get("markdown")
                            .or_else(|| res.get("body"))
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        let doc = json_obj([
                            (
                                "title",
                                json_str(
                                    res.get("title")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or("Science Workbench · Corpora"),
                                ),
                            ),
                            (
                                "subtitle",
                                json_str(
                                    res.get("subtitle")
                                        .and_then(JsonValue::as_str)
                                        .unwrap_or(""),
                                ),
                            ),
                            ("body", json_str(body)),
                            ("format", json_str("markdown")),
                        ]);
                        let _ = emit_json("l3.frontend.set_inspector", &doc);
                    }
                    rt.save();
                }
                "science_startup_resolve_binding" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    let want_panel = meta
                        .get("want_panel")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(true);
                    let reconcile_workers = meta
                        .get("reconcile_workers")
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false);
                    let mut st = WorkbenchState::load();
                    let res = frame.get("outcome").and_then(|o| o.get("res"));
                    let bound_ckey = res
                        .filter(|r| r.get("bound").and_then(JsonValue::as_bool).unwrap_or(false))
                        .and_then(|r| r.get("corpus_key").and_then(JsonValue::as_str))
                        .map(str::trim)
                        .filter(|s| !s.is_empty());

                    if let Some(ck) = bound_ckey {
                        st.corpus_key = ck.to_string();
                        if let Some(r) = res {
                            if !rt.config_loaded
                                && let Some(cfg) = r.get("config")
                            {
                                rt.config = ScienceConfig::from_json(cfg);
                                rt.config_loaded = true;
                            }
                            if rt.config_path.is_empty()
                                && let Some(p) = r.get("config_path").and_then(JsonValue::as_str)
                            {
                                rt.config_path = p.to_string();
                            }
                            if let Some(summary) = r.get("summary") {
                                citations::sync_summary_and_reproject(&mut st, summary);
                            }
                        }
                        st.save();
                    } else {
                        let fallback_ckey = st.effective_corpus_key();
                        submit_science_binding_write(&mut rt, &fallback_ckey);
                    }

                    let resolved_ckey = st.effective_corpus_key();
                    submit_science_startup_cas_sync(&mut rt, &resolved_ckey, want_panel);
                    if reconcile_workers {
                        workers::reconcile_workers_on_restore(&mut rt);
                    }
                    rt.save();
                }
                "bridge_resolve_binding" => {
                    let meta = rt.in_flight_ops.remove(&op_wire).unwrap_or(JsonValue::Null);
                    rt.rlm_binding_checked = true;
                    let res = frame.get("outcome").and_then(|o| o.get("res"));
                    if res
                        .and_then(|r| r.get("bound"))
                        .and_then(JsonValue::as_bool)
                        .unwrap_or(false)
                    {
                        let r = res.unwrap();
                        rt.rlm_science_bound = true;
                        if let Some(rs) = r.get("root_session_id").and_then(JsonValue::as_str)
                            && !rs.is_empty()
                        {
                            rt.root_session_id = rs.to_string();
                        }
                        if let Some(cfg) = r.get("config") {
                            rt.config = ScienceConfig::from_json(cfg);
                            rt.config_loaded = true;
                        }
                        if let Some(p) = r.get("config_path").and_then(JsonValue::as_str) {
                            rt.config_path = p.to_string();
                        }
                        let mut st = WorkbenchState::load();
                        if let Some(ck) = r.get("corpus_key").and_then(JsonValue::as_str)
                            && !ck.trim().is_empty()
                        {
                            st.corpus_key = ck.trim().to_string();
                        }
                        if let Some(summary) = r.get("summary") {
                            st.apply_summary(summary);
                        }
                        st.save();
                        if meta
                            .get("restored")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false)
                        {
                            workers::reconcile_workers_on_restore(&mut rt);
                        } else if meta
                            .get("reloaded")
                            .and_then(JsonValue::as_bool)
                            .unwrap_or(false)
                        {
                            workers::rehydrate_live_run_ops(&mut rt);
                            let jobs = WorkbenchJobsState::load();
                            if jobs
                                .active_jobs
                                .values()
                                .any(|j| j.job_type == "verify" && j.status == "queued")
                            {
                                workers::arm_verifier_drain_timer(&mut rt, true);
                            }
                        }
                    } else {
                        rt.rlm_science_bound = false;
                    }
                    rt.save();
                    let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
                }
                _ => {
                    rt.in_flight_ops.remove(&op_wire);
                    rt.save();
                }
            }
            CONTROL_CONTINUE
        }
        // 2: science.search
        2 => {
            let _ = tools::handle_tool_io_complete(&op_wire, frame, &mut rt);
            CONTROL_CONTINUE
        }
        // 3: science.fs
        3 => {
            if !tools::handle_tool_io_complete(&op_wire, frame, &mut rt) {
                rt.in_flight_ops.remove(&op_wire);
                rt.save();
            }
            CONTROL_CONTINUE
        }
        // 4: ms.session.run
        4 => {
            let _ = workers::handle_session_run_io(&op_wire, frame, &mut rt);
            CONTROL_CONTINUE
        }
        // 5: ms.session.spawn
        5 => {
            let _ = workers::handle_session_spawn_io(&op_wire, frame, &mut rt);
            CONTROL_CONTINUE
        }
        // 8: ms.session.watch
        8 => {
            let _ = workers::handle_reconcile_watch_io(&op_wire, frame, &mut rt);
            CONTROL_CONTINUE
        }
        // 9: ms.session.inspect
        9 => {
            let _ = workers::handle_reconcile_inspect_io(&op_wire, frame, &mut rt);
            CONTROL_CONTINUE
        }
        _ => CONTROL_CONTINUE,
    }
}

fn dispatch_reader_io(eff_idx: i32, op_id: UniqueId, frame: &JsonValue) -> i32 {
    let op_wire = op_id.to_wire();
    let mut rt = WorkbenchRuntime::load();
    if eff_idx != 0 {
        return CONTROL_CONTINUE;
    }
    let kind = rt
        .in_flight_ops
        .get(&op_wire)
        .and_then(|m| m.get("kind"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    if kind == "reader_hydrate_source" {
        if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
            return CONTROL_CONTINUE;
        }
        rt.in_flight_ops.remove(&op_wire);
        rt.reader_hydrating = false;
        rt.reader_hydrated = true;
        if let Some(res) = frame.get("outcome").and_then(|o| o.get("res"))
            && !res.get("is_error").and_then(JsonValue::as_bool).unwrap_or(false)
        {
            let text = res.get("text").and_then(JsonValue::as_str).unwrap_or("");
            let buffer_kind = res
                .get("buffer_kind")
                .and_then(JsonValue::as_str)
                .unwrap_or("fulltext");
            let src = res.get("source").cloned().unwrap_or(JsonValue::Null);
            rt.reader_hydrated_header =
                workers::build_reader_header(&src, buffer_kind, text.len());
            rt.reader_hydrated_source_text = text.to_string();
        }
        rt.save();
        let _ = emit_json("l1.turn.pacing_check", &JsonValue::Null);
    } else {
        let _ = tools::handle_buffer_guard_io(&op_wire, frame, &mut rt);
    }
    CONTROL_CONTINUE
}

fn query_active_tool_calls(rt: &WorkbenchRuntime) -> JsonValue {
    JsonValue::Array(
        rt.active_tool_calls
            .iter()
            .map(|c| {
                JsonValue::Array(vec![
                    json_str(&c.batch_id),
                    json_u64(c.call_index as u64),
                ])
            })
            .collect(),
    )
}

fn query_tools_access(fold_env: &JsonValue, rt: &WorkbenchRuntime) -> (JsonValue, i32) {
    if let Some(acc) = fold_env.get("acc")
        && !matches!(acc, JsonValue::Null)
    {
        return (acc.clone(), CONTROL_CONTINUE);
    }
    let name = fold_env
        .get("input")
        .and_then(|i| i.get("name"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if let Some(access) = tools::tool_access_for_name(name, rt) {
        (json_str(access), CONTROL_STOP)
    } else {
        (JsonValue::Null, CONTROL_CONTINUE)
    }
}

pub fn turn_blockers_for_bridge(rt: &WorkbenchRuntime) -> JsonValue {
    if rt.is_rlm_bridge && !rt.rlm_binding_checked {
        JsonValue::Array(vec![json_obj([
            ("source", json_str("science_rlm_binding")),
            (
                "reason",
                json_str("Resolving Science Workbench root session binding"),
            ),
        ])])
    } else {
        JsonValue::Array(Vec::new())
    }
}

pub fn turn_blockers_for_reader(rt: &WorkbenchRuntime) -> JsonValue {
    if rt.reader_hydrating {
        JsonValue::Array(vec![json_obj([
            ("source", json_str("science_reader_hydrate")),
            (
                "reason",
                json_str("Hydrating full paper text into reader context"),
            ),
        ])])
    } else {
        JsonValue::Array(Vec::new())
    }
}

// =========================================================================
// WASM ABI v1 Exports
// =========================================================================

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn azo_abi_version() -> i32 {
    ABI_VERSION
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn azo_register(input_len: i32) -> i32 {
    let raw = read_input(input_len);
    let reg_input = parse_json(&raw).unwrap_or(JsonValue::Null);
    let mode = reg_input
        .get("mode")
        .and_then(JsonValue::as_str)
        .map(String::from)
        .unwrap_or_else(|| String::from(MODE_SCIENCE));
    let batch_proj =
        register_input_has_capability(&reg_input, HOST_CAP_TRANSFORM_PROJECTED_ITEMS_BATCH);
    let reg = build_registration_for_mode_with_caps(&mode, batch_proj);
    let rc = write_output_json(&reg);
    if rc < 0 { rc } else { 0 }
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn azo_on_message(comp_idx: i32, msg_idx: i32, input_len: i32) -> i32 {
    let raw = read_input(input_len);
    let payload = if raw.is_empty() {
        JsonValue::Null
    } else {
        match parse_json(&raw) {
            Ok(v) => v,
            Err(e) => return write_error(&format!("invalid message json: {e}")),
        }
    };

    let mode = current_pipeline_id();
    match mode.as_str() {
        MODE_VERIFIER => CONTROL_CONTINUE,
        MODE_READER => match (comp_idx, msg_idx) {
            (0, 0) => {
                on_reader_session_started(false);
                CONTROL_CONTINUE
            }
            (0, 1) => {
                on_session_stopping(&payload);
                CONTROL_CONTINUE
            }
            (0, 2) => tools::handle_buffer_guard_tool_start(&payload, MODE_READER),
            (0, 3) => {
                let mut rt = WorkbenchRuntime::load();
                tools::handle_tool_cancel(&payload, &mut rt);
                CONTROL_CONTINUE
            }
            (0, 4) => {
                on_reader_session_started(true);
                CONTROL_CONTINUE
            }
            _ => CONTROL_CONTINUE,
        },
        MODE_SUBAGENT | MODE_SUBAGENT_READONLY => match (comp_idx, msg_idx) {
            (0, 0) => tools::handle_buffer_guard_tool_start(&payload, &mode),
            (1, 0) => {
                on_rlm_bridge_session_started(&mode, &payload);
                CONTROL_CONTINUE
            }
            (1, 1) => {
                on_session_stopping(&payload);
                CONTROL_CONTINUE
            }
            (1, 2) => tools::handle_tool_start(&payload),
            (1, 3) => {
                let mut rt = WorkbenchRuntime::load();
                tools::handle_tool_cancel(&payload, &mut rt);
                CONTROL_CONTINUE
            }
            (1, 4) => {
                let mut rt = WorkbenchRuntime::load();
                let _ = scanner::handle_llm_finished(&payload, &mut rt);
                // `l1.llm.finished` is a Broadcast message; always return CONTROL_CONTINUE (0).
                CONTROL_CONTINUE
            }
            (1, 5) => {
                let mut rt = WorkbenchRuntime::load();
                transcript::submit_parent_transcript_mirror(&mut rt);
                CONTROL_CONTINUE
            }
            (1, 6) => {
                if workers::handle_cancel_controllable_session(&payload) {
                    CONTROL_STOP
                } else {
                    CONTROL_CONTINUE
                }
            }
            (1, 7) => {
                bootstrap_rlm_bridge(&mode, "reloaded");
                CONTROL_CONTINUE
            }
            _ => CONTROL_CONTINUE,
        },
        // science / default
        _ => match (comp_idx, msg_idx) {
            (0, 0) => tools::handle_buffer_guard_tool_start(&payload, MODE_SCIENCE),
            (1, 0) => {
                on_science_session_started(&payload);
                CONTROL_CONTINUE
            }
            (1, 1) => {
                on_session_stopping(&payload);
                CONTROL_CONTINUE
            }
            (1, 2) => tools::handle_tool_start(&payload),
            (1, 3) => {
                let mut rt = WorkbenchRuntime::load();
                tools::handle_tool_cancel(&payload, &mut rt);
                CONTROL_CONTINUE
            }
            (1, 4) => {
                let mut rt = WorkbenchRuntime::load();
                let _ = scanner::handle_llm_finished(&payload, &mut rt);
                // `l1.llm.finished` is a Broadcast message; always return CONTROL_CONTINUE (0).
                CONTROL_CONTINUE
            }
            (1, 5) => {
                let mut rt = WorkbenchRuntime::load();
                transcript::submit_parent_transcript_mirror(&mut rt);
                CONTROL_CONTINUE
            }
            (1, 6) => {
                if commands::handle_slash_command_input(&payload) {
                    CONTROL_STOP
                } else {
                    CONTROL_CONTINUE
                }
            }
            (1, 7) => {
                if panels::handle_ui_panel_action(&payload) {
                    CONTROL_STOP
                } else {
                    CONTROL_CONTINUE
                }
            }
            (1, 8) => {
                if settings::handle_setting_write_intercept(&payload) {
                    CONTROL_STOP
                } else {
                    CONTROL_CONTINUE
                }
            }
            (1, 9) => {
                if workers::handle_cancel_controllable_session(&payload) {
                    CONTROL_STOP
                } else {
                    CONTROL_CONTINUE
                }
            }
            (1, 10) => {
                bootstrap_science_coordinator("reloaded");
                CONTROL_CONTINUE
            }
            _ => CONTROL_CONTINUE,
        },
    }
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn azo_on_io(
    comp_idx: i32,
    eff_idx: i32,
    op_gen: i64,
    op_seq: i64,
    input_len: i32,
) -> i32 {
    let raw = read_input(input_len);
    let frame = match parse_json(&raw) {
        Ok(v) => v,
        Err(e) => return write_error(&format!("invalid io frame json: {e}")),
    };
    let op_id = UniqueId {
        generation: op_gen as u64,
        seq: op_seq as u64,
    };

    let mode = current_pipeline_id();
    match mode.as_str() {
        MODE_VERIFIER => CONTROL_CONTINUE,
        MODE_READER => dispatch_reader_io(eff_idx, op_id, &frame),
        _ => match comp_idx {
            0 => {
                let mut rt = WorkbenchRuntime::load();
                let _ = tools::handle_buffer_guard_io(&op_id.to_wire(), &frame, &mut rt);
                CONTROL_CONTINUE
            }
            1 => dispatch_coordinator_io(eff_idx, op_id, &frame),
            _ => CONTROL_CONTINUE,
        },
    }
}

#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn azo_on_query(comp_idx: i32, query_idx: i32, input_len: i32) -> i32 {
    let raw = read_input(input_len);
    let input = if raw.is_empty() {
        JsonValue::Null
    } else {
        match parse_json(&raw) {
            Ok(v) => v,
            Err(e) => return write_error(&format!("invalid query input json: {e}")),
        }
    };

    let mode = current_pipeline_id();
    match mode.as_str() {
        MODE_VERIFIER => {
            if comp_idx == 0 && query_idx == 0 {
                let rt = WorkbenchRuntime::load();
                write_output_json(&prompts::build_prompt_blocks(MODE_VERIFIER, &rt));
            }
            CONTROL_CONTINUE
        }
        MODE_READER => {
            let rt = WorkbenchRuntime::load();
            match (comp_idx, query_idx) {
                (0, 0) => {
                    write_output_json(&prompts::build_prompt_blocks(MODE_READER, &rt));
                    CONTROL_CONTINUE
                }
                (0, 1) => {
                    write_output_json(&turn_blockers_for_reader(&rt));
                    CONTROL_CONTINUE
                }
                (0, 2) => {
                    let st = WorkbenchState::load();
                    write_output_json(&tools::collect_special_buffers(MODE_READER, &st, &rt));
                    CONTROL_CONTINUE
                }
                (0, 3) => {
                    let out = tools::resolve_special_buffer(&input, MODE_READER, &rt);
                    let stop = !matches!(out, JsonValue::Null);
                    write_output_json(&out);
                    if stop { CONTROL_STOP } else { CONTROL_CONTINUE }
                }
                (0, 4) => {
                    write_output_json(&query_active_tool_calls(&rt));
                    CONTROL_CONTINUE
                }
                _ => CONTROL_CONTINUE,
            }
        }
        MODE_SUBAGENT | MODE_SUBAGENT_READONLY => {
            let rt = WorkbenchRuntime::load();
            let st = WorkbenchState::load();
            let jobs = WorkbenchJobsState::load();
            match (comp_idx, query_idx) {
                (0, 0) => {
                    write_output_json(&tools::collect_special_buffers(&mode, &st, &rt));
                    CONTROL_CONTINUE
                }
                (0, 1) => {
                    let out = tools::resolve_special_buffer(&input, &mode, &rt);
                    let stop = !matches!(out, JsonValue::Null);
                    write_output_json(&out);
                    if stop { CONTROL_STOP } else { CONTROL_CONTINUE }
                }
                (1, 0) => {
                    write_output_json(&tools::build_tools_catalog(&rt));
                    CONTROL_CONTINUE
                }
                (1, 1) => {
                    let (out, cf) = query_tools_access(&input, &rt);
                    write_output_json(&out);
                    cf
                }
                (1, 2) => {
                    write_output_json(&query_active_tool_calls(&rt));
                    CONTROL_CONTINUE
                }
                (1, 3) => {
                    write_output_json(&prompts::build_prompt_blocks(&mode, &rt));
                    CONTROL_CONTINUE
                }
                (1, 4) => {
                    write_output_json(&turn_blockers_for_bridge(&rt));
                    CONTROL_CONTINUE
                }
                (1, 5) => {
                    write_output_json(&workers::format_interrupt_channel(&input));
                    CONTROL_CONTINUE
                }
                (1, 6) => {
                    write_output_json(&workers::active_interrupt_sources(&jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 7) => {
                    write_output_json(&workers::collect_working_set_sections(&st, &jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 8) => {
                    write_output_json(&workers::collect_controllable_sessions(&jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 9) => {
                    let out = workers::resolve_owned_child(&input, &jobs);
                    let stop = !matches!(out, JsonValue::Null);
                    write_output_json(&out);
                    if stop { CONTROL_STOP } else { CONTROL_CONTINUE }
                }
                (1, 10) => {
                    write_output_json(&scanner::fold_status_extras(&input, &rt));
                    CONTROL_CONTINUE
                }
                (1, 11) => {
                    write_output_json(&workers::collect_required_reload_tags(
                        TAG_SCIENCE_RLM_BRIDGE_COORDINATOR,
                        &jobs,
                    ));
                    CONTROL_CONTINUE
                }
                _ => CONTROL_CONTINUE,
            }
        }
        // science / default
        _ => {
            let rt = WorkbenchRuntime::load();
            let st = WorkbenchState::load();
            let jobs = WorkbenchJobsState::load();
            match (comp_idx, query_idx) {
                (0, 0) => {
                    write_output_json(&tools::collect_special_buffers(MODE_SCIENCE, &st, &rt));
                    CONTROL_CONTINUE
                }
                (0, 1) => {
                    let out = tools::resolve_special_buffer(&input, MODE_SCIENCE, &rt);
                    let stop = !matches!(out, JsonValue::Null);
                    write_output_json(&out);
                    if stop { CONTROL_STOP } else { CONTROL_CONTINUE }
                }
                (1, 0) => {
                    write_output_json(&tools::build_tools_catalog(&rt));
                    CONTROL_CONTINUE
                }
                (1, 1) => {
                    let (out, cf) = query_tools_access(&input, &rt);
                    write_output_json(&out);
                    cf
                }
                (1, 2) => {
                    write_output_json(&query_active_tool_calls(&rt));
                    CONTROL_CONTINUE
                }
                (1, 3) => {
                    write_output_json(&settings::build_config_specs());
                    CONTROL_CONTINUE
                }
                (1, 4) => {
                    let errs: Vec<JsonValue> = settings::validate_setting_req(&input)
                        .into_iter()
                        .map(json_str)
                        .collect();
                    write_output_json(&JsonValue::Array(errs));
                    CONTROL_CONTINUE
                }
                (1, 5) => {
                    write_output_json(&prompts::build_prompt_blocks(MODE_SCIENCE, &rt));
                    CONTROL_CONTINUE
                }
                (1, 6) => {
                    write_output_json(&workers::format_interrupt_channel(&input));
                    CONTROL_CONTINUE
                }
                (1, 7) => {
                    write_output_json(&workers::active_interrupt_sources(&jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 8) => {
                    write_output_json(&workers::collect_working_set_sections(&st, &jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 9) => {
                    write_output_json(&workers::collect_controllable_sessions(&jobs, &rt));
                    CONTROL_CONTINUE
                }
                (1, 10) => {
                    let out = workers::resolve_owned_child(&input, &jobs);
                    let stop = !matches!(out, JsonValue::Null);
                    write_output_json(&out);
                    if stop { CONTROL_STOP } else { CONTROL_CONTINUE }
                }
                (1, 11) => {
                    write_output_json(&commands::build_slash_command_specs());
                    CONTROL_CONTINUE
                }
                (1, 12) => {
                    let choices = settings::discover_model_profile_choices();
                    write_output_json(&settings::build_setting_ui_meta(&rt.config, &choices));
                    CONTROL_CONTINUE
                }
                (1, 13) => {
                    write_output_json(&scanner::fold_status_extras(&input, &rt));
                    CONTROL_CONTINUE
                }
                (1, 14) => {
                    let src_set = id_set(&st.source_ids);
                    let span_set = id_set(&st.span_ids);
                    let note_set = id_set(&st.note_ids);
                    let bounds = citations::CitationBounds::from_state(&st);
                    let out = if input.get("acc").and_then(JsonValue::as_array).is_some()
                        || input
                            .get("input")
                            .and_then(|i| i.get("items"))
                            .and_then(JsonValue::as_array)
                            .is_some()
                    {
                        citations::transform_projected_items_batch_bounded(
                            &input, &src_set, &span_set, &note_set, bounds,
                        )
                    } else {
                        citations::transform_projected_item_bounded(
                            &input, &src_set, &span_set, &note_set, bounds,
                        )
                    };
                    write_output_json(&out);
                    CONTROL_CONTINUE
                }
                (1, 15) => {
                    write_output_json(&workers::collect_required_reload_tags(
                        TAG_SCIENCE_WORKBENCH_COORDINATOR,
                        &jobs,
                    ));
                    CONTROL_CONTINUE
                }
                _ => CONTROL_CONTINUE,
            }
        }
    }
}

// =========================================================================
// Comprehensive Unit Tests (`cargo test -p science_workbench_wasm`)
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use azo_plugin_sdk::{json_i64, parse_json_str};

    #[test]
    fn registration_ir_covers_all_5_modes_cleanly() {
        // 1. science
        let reg_sci = build_registration_for_mode(MODE_SCIENCE);
        let feats = reg_sci.get("features").unwrap().as_array().unwrap();
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].get("id").unwrap().as_str(), Some("science_workbench"));
        let slices = feats[0].get("slices").unwrap().as_array().unwrap();
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].get("on_fork").unwrap().as_str(), Some("clone"));
        assert_eq!(slices[1].get("on_fork").unwrap().as_str(), Some("reset"));
        assert_eq!(slices[2].get("durable").unwrap().as_bool(), Some(false));
        let comps = feats[0].get("components").unwrap().as_array().unwrap();
        assert_eq!(comps.len(), 2);
        assert_eq!(
            comps[0].get("id").unwrap().as_str(),
            Some("science_workbench.buffer_guard")
        );
        assert_eq!(
            comps[1].get("id").unwrap().as_str(),
            Some("science_workbench.coordinator")
        );
        let sci_utags: Vec<&str> = feats[0]
            .get("unique_tags")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(JsonValue::as_str)
            .collect();
        assert!(sci_utags.contains(&TAG_SCIENCE_WORKBENCH_COORDINATOR));
        let sci_ctags: Vec<&str> = comps[1]
            .get("tags")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(JsonValue::as_str)
            .collect();
        assert!(sci_ctags.contains(&TAG_SCIENCE_WORKBENCH_COORDINATOR));
        let sci_qids: Vec<(&str, &str)> = comps[1]
            .get("on_queries")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|q| {
                Some((
                    q.get("kind").and_then(JsonValue::as_str)?,
                    q.get("id").and_then(JsonValue::as_str)?,
                ))
            })
            .collect();
        assert!(sci_qids.contains(&("collect", QUERY_ID_REQUIRED_RELOAD_TAGS)));
        assert_eq!(
            reg_sci.get("custom_effects").unwrap().as_array().unwrap().len(),
            3
        );
        // Capability-gated batch projection registration
        let reg_batch = build_registration_for_mode_with_caps(MODE_SCIENCE, true);
        let batch_qids: Vec<&str> = reg_batch
            .get("features")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("components")
            .unwrap()
            .as_array()
            .unwrap()[1]
            .get("on_queries")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|q| q.get("id").and_then(JsonValue::as_str))
            .collect();
        assert!(batch_qids.contains(&"l3.frontend.transform_projected_items"));

        // 2. science-verifier
        let reg_ver = build_registration_for_mode(MODE_VERIFIER);
        let v_feats = reg_ver.get("features").unwrap().as_array().unwrap();
        assert_eq!(v_feats[0].get("id").unwrap().as_str(), Some("science_verifier"));
        assert_eq!(
            v_feats[0].get("components").unwrap().as_array().unwrap().len(),
            1
        );

        // 3. science-reader
        let reg_rdr = build_registration_for_mode(MODE_READER);
        let r_feats = reg_rdr.get("features").unwrap().as_array().unwrap();
        assert_eq!(r_feats[0].get("id").unwrap().as_str(), Some("science_reader"));
        let r_comp = &r_feats[0].get("components").unwrap().as_array().unwrap()[0];
        assert_eq!(r_comp.get("on_queries").unwrap().as_array().unwrap().len(), 5);
        let r_msgs: Vec<&str> = r_comp
            .get("on_messages")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(JsonValue::as_str)
            .collect();
        assert_eq!(r_msgs.len(), 5);
        assert!(r_msgs.contains(&"kernel.pipeline_reloaded"));

        // 4 & 5. subagent & subagent_readonly
        for sub_mode in [MODE_SUBAGENT, MODE_SUBAGENT_READONLY] {
            let reg_sub = build_registration_for_mode(sub_mode);
            let s_feats = reg_sub.get("features").unwrap().as_array().unwrap();
            assert_eq!(
                s_feats[0].get("id").unwrap().as_str(),
                Some("science_rlm_bridge")
            );
            let s_comps = s_feats[0].get("components").unwrap().as_array().unwrap();
            assert_eq!(s_comps.len(), 2);
            let s_msgs: Vec<&str> = s_comps[1]
                .get("on_messages")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .filter_map(JsonValue::as_str)
                .collect();
            assert!(s_msgs.contains(&"kernel.pipeline_reloaded"));
            // Must include l1.turn.blockers for cache-safe turn-1 binding resolution
            // and l1.session.required_reload_tags + coordinator unique tag for safe /mode guards
            let s_utags: Vec<&str> = s_feats[0]
                .get("unique_tags")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .filter_map(JsonValue::as_str)
                .collect();
            assert!(s_utags.contains(&TAG_SCIENCE_RLM_BRIDGE_COORDINATOR));
            let s_ctags: Vec<&str> = s_comps[1]
                .get("tags")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .filter_map(JsonValue::as_str)
                .collect();
            assert!(s_ctags.contains(&TAG_SCIENCE_RLM_BRIDGE_COORDINATOR));
            let qids: Vec<&str> = s_comps[1]
                .get("on_queries")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|q| q.get("id").and_then(JsonValue::as_str))
                .collect();
            assert!(qids.contains(&"l1.turn.blockers"));
            assert!(qids.contains(&QUERY_ID_REQUIRED_RELOAD_TAGS));
        }
    }

    #[test]
    fn citation_autolinking_handles_all_markdown_edge_cases() {
        let srcs = BTreeSet::from(["src_01".to_string(), "src_04".to_string()]);
        let spans = BTreeSet::from(["span_02".to_string()]);
        let notes = BTreeSet::from(["note_01".to_string()]);

        // Bracketed single + comma list + mixed registered/unregistered
        let s1 = citations::expand_science_citations(
            "See [src_01] and [src_01, span_02, src_99] and [src_88].",
            &srcs,
            &spans,
            &notes,
        );
        assert_eq!(
            s1,
            "See [src_01](azo://panel/science.sources/tab/sources/item/src_01) and \
             [src_01](azo://panel/science.sources/tab/sources/item/src_01), \
             [span_02](azo://panel/science.sources/tab/claims/item/span_02), [src_99] and [src_88]."
        );

        // @-handles and bare prose IDs
        let s2 = citations::expand_science_citations(
            "Compare @src_01 with src_04 and note_01 (not src_99).",
            &srcs,
            &spans,
            &notes,
        );
        assert_eq!(
            s2,
            "Compare [@src_01](azo://panel/science.sources/tab/sources/item/src_01) with \
             [src_04](azo://panel/science.sources/tab/sources/item/src_04) and \
             [note_01](azo://panel/science.sources/tab/notes/item/note_01) (not src_99)."
        );

        // Standalone backticked citation tokens expand, multi-token inline code preserved
        let s3 = citations::expand_science_citations(
            "Token `src_01` and `[span_02]` and `@note_01` vs `get_source(\"src_01\")` and `ref_src_01_fulltext`.",
            &srcs,
            &spans,
            &notes,
        );
        assert_eq!(
            s3,
            "Token [src_01](azo://panel/science.sources/tab/sources/item/src_01) and \
             [span_02](azo://panel/science.sources/tab/claims/item/span_02) and \
             [@note_01](azo://panel/science.sources/tab/notes/item/note_01) vs \
             `get_source(\"src_01\")` and `ref_src_01_fulltext`."
        );

        // Fenced code blocks, existing markdown links, raw URLs, buffer names, paths preserved
        let s4 = citations::expand_science_citations(
            "Before [src_01]\n```python\nprint('src_01', '[src_04]')\n```\n\
             Existing [label](https://example.com/src_01) and https://example.com/@src_01 \
             and ref_src_01_fulltext and /src_01 and src_01.json",
            &srcs,
            &spans,
            &notes,
        );
        assert!(s4.starts_with("Before [src_01](azo://panel/science.sources/tab/sources/item/src_01)\n```python\nprint('src_01', '[src_04]')\n```"));
        assert!(s4.contains("Existing [label](https://example.com/src_01)"));
        assert!(s4.contains("https://example.com/@src_01"));
        assert!(s4.contains("ref_src_01_fulltext"));
        assert!(s4.contains("/src_01"));
        assert!(s4.contains("src_01.json"));

        // TransformProjectedItem only rewrites user/assistant roles, skips system/interrupt
        let env_asst = json_obj([
            ("input", json_obj([("role", json_str("assistant")), ("body", json_str("[src_01]"))])),
            ("acc", json_str("[src_01]")),
        ]);
        assert_eq!(
            citations::transform_projected_item(&env_asst, &srcs, &spans, &notes).as_str(),
            Some("[src_01](azo://panel/science.sources/tab/sources/item/src_01)")
        );
        let env_sys = json_obj([
            ("input", json_obj([("role", json_str("system")), ("body", json_str("[src_01]"))])),
            ("acc", json_str("[src_01]")),
        ]);
        assert_eq!(
            citations::transform_projected_item(&env_sys, &srcs, &spans, &notes).as_str(),
            Some("[src_01]")
        );

        // Large corpus (>2,000 sources): range-fallback bounds keep O(1) auto-linking accurate
        let mut big_st = WorkbenchState::default();
        big_st.id_lists_complete = false;
        big_st.max_source_num = 5000;
        big_st.max_span_num = 1200;
        big_st.max_note_num = 300;
        let bounds = citations::CitationBounds::from_state(&big_st);
        let env_big = json_obj([
            (
                "input",
                json_obj([
                    ("role", json_str("assistant")),
                    ("body", json_str("Valid [src_2500] and [span_1200], out-of-range [src_9999].")),
                ]),
            ),
            ("acc", json_str("Valid [src_2500] and [span_1200], out-of-range [src_9999].")),
        ]);
        let empty_set = BTreeSet::new();
        let linked = citations::transform_projected_item_bounded(
            &env_big,
            &empty_set,
            &empty_set,
            &empty_set,
            bounds,
        );
        let linked_str = linked.as_str().unwrap();
        assert!(linked_str.contains("[src_2500](azo://panel/science.sources/tab/sources/item/src_2500)"));
        assert!(linked_str.contains("[span_1200](azo://panel/science.sources/tab/claims/item/span_1200)"));
        assert!(linked_str.contains("out-of-range [src_9999]."));
    }

    #[test]
    fn settings_specs_validation_and_ui_meta_cover_all_12_keys() {
        let specs = settings::build_config_specs();
        let spec_arr = specs.as_array().unwrap();
        assert_eq!(spec_arr.len(), 12);

        let cfg = ScienceConfig::default();
        let ui = settings::build_setting_ui_meta(&cfg, &[String::new(), String::from("fast-model")]);
        let ui_arr = ui.as_array().unwrap();
        assert_eq!(ui_arr.len(), 12);

        let spec_keys: BTreeSet<&str> = spec_arr
            .iter()
            .map(|s| s.get("key").unwrap().as_str().unwrap())
            .collect();
        let ui_keys: BTreeSet<&str> = ui_arr
            .iter()
            .map(|u| u.get("setting_key").unwrap().as_str().unwrap())
            .collect();
        assert_eq!(spec_keys, ui_keys);

        let req = |k: &str, v: JsonValue| json_obj([("key", json_str(k)), ("value", v)]);
        let s_val = |s: &str| json_obj([("type", json_str("str")), ("v", json_str(s))]);
        let i_val = |n: i64| json_obj([("type", json_str("int")), ("v", json_i64(n))]);

        assert!(settings::validate_setting_req(&req(settings::KEY_CONTACT_EMAIL, s_val(""))).is_empty());
        assert!(settings::validate_setting_req(&req(settings::KEY_CONTACT_EMAIL, s_val("me@uni.edu"))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_CONTACT_EMAIL, s_val("not-an-email"))).is_empty());

        assert!(settings::validate_setting_req(&req(settings::KEY_MAX_BATCH_QUESTIONS, i_val(12))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_MAX_BATCH_QUESTIONS, i_val(0))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_MAX_BATCH_QUESTIONS, i_val(65))).is_empty());

        assert!(settings::validate_setting_req(&req(settings::KEY_MAX_SPAN_CHARS, i_val(16000))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_MAX_SPAN_CHARS, i_val(100))).is_empty());

        assert!(settings::validate_setting_req(&req(settings::KEY_MAX_CONCURRENT_VERIFIERS, i_val(0))).is_empty());
        assert!(settings::validate_setting_req(&req(settings::KEY_MAX_CONCURRENT_VERIFIERS, i_val(64))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_MAX_CONCURRENT_VERIFIERS, i_val(-1))).is_empty());

        assert!(settings::validate_setting_req(&req(settings::KEY_MAX_CONCURRENT_SCANNERS, i_val(8))).is_empty());
        assert!(!settings::validate_setting_req(&req(settings::KEY_MAX_CONCURRENT_SCANNERS, i_val(0))).is_empty());

        // Wire config mutation triggers cap_changed ONLY on max_concurrent_verifiers change
        let mut c2 = ScienceConfig::default();
        assert_eq!(
            settings::apply_wire_setting_to_config(&mut c2, settings::KEY_MAX_CONCURRENT_VERIFIERS, &json_i64(8)).unwrap(),
            true
        );
        assert_eq!(c2.max_concurrent_verifiers, 8);
    }

    #[test]
    fn tool_catalog_gating_and_rlm_bridge_isolation() {
        // 1. Science mode: all 20 tools with valid JSON schemas
        let rt_sci = WorkbenchRuntime::default();
        let sci_tools = tools::build_tools_catalog(&rt_sci);
        let arr = sci_tools.as_array().unwrap();
        assert_eq!(arr.len(), 20);
        let names: BTreeSet<&str> = arr
            .iter()
            .map(|t| {
                let pj = t.get("parameters_json").unwrap().as_str().unwrap();
                assert!(parse_json_str(pj).is_ok(), "invalid schema JSON for {t}");
                t.get("name").unwrap().as_str().unwrap()
            })
            .collect();
        for expected in tools::ALL_TOOL_NAMES {
            assert!(names.contains(expected), "missing tool {expected}");
        }

        // 2. Unbound subagent: 0 tools + 0 prompt blocks
        let mut rt_unbound = WorkbenchRuntime::default();
        rt_unbound.is_rlm_bridge = true;
        rt_unbound.rlm_binding_checked = false;
        rt_unbound.rlm_science_bound = false;
        assert!(tools::build_tools_catalog(&rt_unbound).as_array().unwrap().is_empty());
        assert!(prompts::build_prompt_blocks(MODE_SUBAGENT, &rt_unbound).as_array().unwrap().is_empty());
        assert_eq!(turn_blockers_for_bridge(&rt_unbound).as_array().unwrap().len(), 1);

        rt_unbound.rlm_binding_checked = true;
        assert!(turn_blockers_for_bridge(&rt_unbound).as_array().unwrap().is_empty());

        // 3. Bound subagent_readonly: exactly 5 read-only tools, scan_abstracts is read_only
        let mut rt_ro = WorkbenchRuntime::default();
        rt_ro.is_rlm_bridge = true;
        rt_ro.rlm_readonly = true;
        rt_ro.rlm_binding_checked = true;
        rt_ro.rlm_science_bound = true;
        let ro_tools = tools::build_tools_catalog(&rt_ro);
        assert_eq!(ro_tools.as_array().unwrap().len(), 5);
        assert_eq!(tools::tool_access_for_name("scan_abstracts", &rt_ro), Some("read_only"));
        assert_eq!(tools::tool_access_for_name("register_source", &rt_ro), None);
        assert_eq!(prompts::build_prompt_blocks(MODE_SUBAGENT_READONLY, &rt_ro).as_array().unwrap().len(), 1);

        // 4. Bound RW subagent: all 20 tools
        let mut rt_rw = rt_ro.clone();
        rt_rw.rlm_readonly = false;
        assert_eq!(tools::build_tools_catalog(&rt_rw).as_array().unwrap().len(), 20);
        assert_eq!(tools::tool_access_for_name("scan_abstracts", &rt_rw), Some("exclusive"));
        assert_eq!(tools::tool_access_for_name("verify_source", &rt_rw), Some("exclusive"));
    }

    #[test]
    fn scanner_structured_schema_strips_server_tools_and_circuit_breaks_at_4() {
        let schema = parse_json_str(
            r#"{"type":"object","properties":{"relevant":{"type":"boolean"},"score":{"type":"number"}}}"#,
        )
        .unwrap();

        let base_anthropic = parse_json_str(
            r#"{"target":{"provider":"anthropic","api":"anthropic","endpoint":"https://api.anthropic.com","model":"claude-haiku"},"extra_json":"{\"params\":{\"tools\":[{\"type\":\"web_search_20250305\"}],\"temperature\":0.1}}"}"#,
        )
        .unwrap();
        let cfg_a = scanner::build_scanner_llm_config(&base_anthropic, &schema);
        let ej_a = parse_json_str(cfg_a.get("extra_json").unwrap().as_str().unwrap()).unwrap();
        let params_a = ej_a.get("params").unwrap();
        assert!(params_a.get("tools").is_none(), "server tools must be stripped");
        assert!(params_a.get("output_config").is_some());

        let base_oai = parse_json_str(
            r#"{"target":{"provider":"openai","api":"openai_responses","endpoint":"https://api.openai.com","model":"gpt-5-mini"},"extra_json":"{\"params\":{\"tools\":[{\"type\":\"web_search\"}]}}"}"#,
        )
        .unwrap();
        let cfg_o = scanner::build_scanner_llm_config(&base_oai, &schema);
        let ej_o = parse_json_str(cfg_o.get("extra_json").unwrap().as_str().unwrap()).unwrap();
        assert!(ej_o.get("params").unwrap().get("tools").is_none());
        assert_eq!(
            ej_o.get("params")
                .unwrap()
                .get("text")
                .unwrap()
                .get("format")
                .unwrap()
                .get("strict")
                .unwrap()
                .as_bool(),
            Some(true)
        );

        let base_gem = parse_json_str(
            r#"{"target":{"provider":"gemini","api":"gemini","endpoint":"https://generativelanguage.googleapis.com","model":"gemini-2.5-flash"},"extra_json":"{\"params\":{\"tools\":[{\"googleSearch\":{}}]}}"}"#,
        )
        .unwrap();
        let cfg_g = scanner::build_scanner_llm_config(&base_gem, &schema);
        let ej_g = parse_json_str(cfg_g.get("extra_json").unwrap().as_str().unwrap()).unwrap();
        assert!(ej_g.get("params").unwrap().get("tools").is_none());
        assert_eq!(
            ej_g.get("params")
                .unwrap()
                .get("generationConfig")
                .unwrap()
                .get("responseMimeType")
                .unwrap()
                .as_str(),
            Some("application/json")
        );

        // Circuit breaker trips at 4 consecutive failures with 0 successes
        assert!(scanner::check_circuit_breaker(3, 0, "err").is_none());
        assert!(scanner::check_circuit_breaker(4, 0, "401 Unauthorized").is_some());
        assert!(scanner::check_circuit_breaker(5, 1, "transient").is_none());
    }

    #[test]
    fn subagent_wire_contract_and_worker_session_control_roundtrip() {
        let contract = subagent_wire::ChildContractWire {
            job_id: String::from("sciver_001_abcd1234"),
            contract_seq: 1,
            parent_session_id: String::from("sess_parent"),
            root_session_id: String::from("sess_root"),
            tree_depth: 1,
            task_name: Some(String::from("Verify src_01")),
            expected_outputs: vec![String::from("verification_report")],
            working_directory: Some(String::from("/tmp/work")),
            model_profile_override: Some(String::from("fast")),
            system_prompt_override: None,
            is_resume: false,
            lifecycle: subagent_wire::FinishLifecycleWire::Terminate,
        };
        let enc = subagent_wire::encode_child_contract(&contract);
        let dec = subagent_wire::decode_child_contract(&enc).unwrap();
        assert_eq!(dec, contract);

        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs.insert(
            String::from("sciver_001"),
            state::WorkerJobRecord {
                job_id: String::from("sciver_001"),
                job_type: String::from("verify"),
                source_id: String::from("src_01"),
                source_label: String::from("src_01"),
                child_session_id: String::from("verif_12345678"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::from("fast"),
                buffer_kind: String::new(),
                text_sha256: String::new(),
                question_count: 0,
                is_resume: false,
                contract_seq: 1,
                active_op_id: Some(String::from("1:42")),
                summary: String::from("Verifying src_01"),
                error: String::new(),
                created_seq: 1,
                finished_seq: None,
            },
        );
        let rt = WorkbenchRuntime::default();
        let ctrl = workers::collect_controllable_sessions(&jobs, &rt);
        let ctrl_arr = ctrl.as_array().unwrap();
        assert_eq!(ctrl_arr.len(), 1);
        assert_eq!(ctrl_arr[0].get("owner_kind").unwrap().as_str(), Some("science_verifier"));
        assert_eq!(ctrl_arr[0].get("handle").unwrap().as_str(), Some("sciver_001"));

        let srcs = workers::active_interrupt_sources(&jobs, &rt);
        assert_eq!(srcs.as_array().unwrap().len(), 1);

        let owned = workers::resolve_owned_child(
            &json_obj([("input", json_str("1:42")), ("acc", JsonValue::Null)]),
            &jobs,
        );
        assert_eq!(owned.get("session_id").unwrap().as_str(), Some("verif_12345678"));

        // Claimed reader report channel returns untruncated parts
        let big_report = "Evidence ".repeat(5000);
        let ch_req = json_obj([
            ("channel", json_str(state::CHANNEL_READER_REPORT)),
            (
                "items",
                JsonValue::Array(vec![json_obj([("body", json_str(&big_report))])]),
            ),
        ]);
        let formatted = workers::format_interrupt_channel(&ch_req);
        let part_txt = formatted.as_array().unwrap()[0]
            .get("parts")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("text")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(part_txt.len(), big_report.len());
    }

    #[test]
    fn transcript_prose_cleaning_and_state_slices_roundtrip() {
        assert_eq!(
            transcript::clean_user_prose("--- USER ---\nHello paper\n--- END USER ---"),
            "Hello paper"
        );
        assert_eq!(
            transcript::clean_user_prose("[System notice] ignored"),
            ""
        );
        assert_eq!(
            transcript::clean_user_prose(
                "--- AGENT MESSAGES ---\nnoise\n--- END AGENT MESSAGES ---\nReal question"
            ),
            "Real question"
        );

        let mut st = WorkbenchState::default();
        st.corpus_key = String::from("scaling-2026");
        st.source_ids = vec![String::from("src_01")];
        st.span_ids = vec![String::from("span_01")];
        st.note_ids = vec![String::from("note_01")];
        assert_eq!(WorkbenchState::from_json(&st.to_json()), st);

        let mut rt = WorkbenchRuntime::default();
        rt.stopping = true;
        rt.stopping_mode = Some(String::from("leave"));
        rt.reader_hydrated = true;
        rt.reader_hydrated_source_text = String::from("Full text body");
        rt.reader_interactive = true;
        assert_eq!(WorkbenchRuntime::from_json(&rt.to_json()), rt);
        assert_eq!(prompts::build_prompt_blocks(MODE_READER, &rt).as_array().unwrap().len(), 2);
    }

    #[test]
    fn slash_commands_and_special_buffers_match_contract() {
        let cmds = commands::build_slash_command_specs();
        let arr = cmds.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0].get("name").unwrap().as_str(), Some("sources"));
        assert_eq!(arr[0].get("choices").unwrap().as_array().unwrap().len(), 9);

        let mut st = WorkbenchState::default();
        st.source_ids = vec![String::from("src_01")];
        st.span_ids = vec![String::from("span_01")];
        st.note_ids = vec![String::from("note_01")];
        let rt = WorkbenchRuntime::default();
        let specials = tools::collect_special_buffers(MODE_SCIENCE, &st, &rt);
        let ids: Vec<&str> = specials
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.get("id").unwrap().as_str().unwrap())
            .collect();
        // O(1) index buffers only; per-source/span/note buffers resolve lazily on demand!
        assert_eq!(ids, vec!["science_sources", "science_spans", "science_notes"]);

        let reader_specials = tools::collect_special_buffers(MODE_READER, &st, &rt);
        assert_eq!(
            reader_specials.as_array().unwrap()[0].get("id").unwrap().as_str(),
            Some("parent_transcript")
        );
    }

    #[test]
    fn panel_action_target_extraction_and_prompts_cover_all_modes() {
        let p1 = json_obj([
            ("panel_id", json_str("science.sources")),
            ("kind", json_str("action")),
            ("action_id", json_str("verify_source")),
            ("payload", json_obj([("source_id", json_str("src_04"))])),
            ("selected_ids", JsonValue::Array(vec![json_str("src_01")])),
        ]);
        assert_eq!(panels::target_ids_from_action(&p1), vec!["src_04"]);

        let p2 = json_obj([
            ("panel_id", json_str("science.catalog")),
            ("kind", json_str("action")),
            ("action_id", json_str("toggle_pin")),
            (
                "selected_ids",
                JsonValue::Array(vec![json_str("src_01"), json_str("src_02")]),
            ),
            ("item_id", json_str("src_03")),
        ]);
        assert_eq!(panels::target_ids_from_action(&p2), vec!["src_01", "src_02"]);

        let p3 = json_obj([
            ("panel_id", json_str("science.sources")),
            ("kind", json_str("action")),
            ("action_id", json_str("mark_disputed")),
            ("item_id", json_str("span_07")),
        ]);
        assert_eq!(panels::target_ids_from_action(&p3), vec!["span_07"]);

        assert_eq!(panels::resolve_export_path("/tmp/out.bib"), "/tmp/out.bib");
        assert!(tools::is_science_virtual_buffer("science_sources"));
        assert!(tools::is_science_virtual_buffer("ref_src_01_fulltext"));
        assert!(tools::is_science_virtual_buffer("scispan_span_01"));
        assert!(tools::is_science_virtual_buffer("scinote_note_01"));
        assert!(!tools::is_science_virtual_buffer("notes.md"));

        // Prompts across all 5 modes
        let rt_sci = WorkbenchRuntime::default();
        assert_eq!(
            prompts::build_prompt_blocks(MODE_SCIENCE, &rt_sci)
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            prompts::build_prompt_blocks(MODE_VERIFIER, &rt_sci)
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            prompts::build_prompt_blocks(MODE_READER, &rt_sci)
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let mut rt_bridge = WorkbenchRuntime::default();
        rt_bridge.is_rlm_bridge = true;
        rt_bridge.rlm_binding_checked = true;
        rt_bridge.rlm_science_bound = false;
        assert!(
            prompts::build_prompt_blocks(MODE_SUBAGENT, &rt_bridge)
                .as_array()
                .unwrap()
                .is_empty()
        );
        rt_bridge.rlm_science_bound = true;
        rt_bridge.rlm_readonly = true;
        let ro_blocks = prompts::build_prompt_blocks(MODE_SUBAGENT_READONLY, &rt_bridge);
        assert_eq!(ro_blocks.as_array().unwrap().len(), 1);
        assert!(
            ro_blocks.as_array().unwrap()[0]
                .get("content")
                .unwrap()
                .get("text")
                .unwrap()
                .as_str()
                .unwrap()
                .contains("read-only")
        );
    }

    #[test]
    fn verification_report_extraction_and_interrupt_formatting_regressions() {
        // Raw JSON object
        let raw = r#"{"verification_status":"verified","reason":"Matched Crossref + arXiv"}"#;
        let v1 = workers::extract_verification_report_json(raw).unwrap();
        assert_eq!(
            v1.get("verification_status").and_then(JsonValue::as_str),
            Some("verified")
        );

        // Markdown fenced JSON
        let fenced = "```json\n{\"verification_status\":\"partial\",\"reason\":\"Abstract only\"}\n```";
        let v2 = workers::extract_verification_report_json(fenced).unwrap();
        assert_eq!(
            v2.get("verification_status").and_then(JsonValue::as_str),
            Some("partial")
        );

        // Prose-wrapped JSON
        let wrapped = "Here is the report:\n{\"verification_status\":\"conflict\",\"reason\":\"Year mismatch\"}\nDone.";
        let v3 = workers::extract_verification_report_json(wrapped).unwrap();
        assert_eq!(
            v3.get("verification_status").and_then(JsonValue::as_str),
            Some("conflict")
        );

        // Malformed / non-object rejected
        assert!(workers::extract_verification_report_json("").is_none());
        assert!(workers::extract_verification_report_json("[1,2,3]").is_none());
        assert!(workers::extract_verification_report_json("not json").is_none());

        // Rich interrupt formatting from `ingest_verification` extra payload
        let extra = parse_json_str(
            r#"{
                "source_id": "src_01",
                "job_id": "sciver_001",
                "status": "verified",
                "updated_meta": ["doi", "venue"],
                "stale_spans": ["span_01"],
                "reason": "Confirmed on Crossref and arXiv",
                "source": {
                    "id": "src_01",
                    "title": "Scaling Laws",
                    "year": 2020,
                    "verification_status": "verified",
                    "access_tier": "full_text",
                    "fulltext_chars": 42000,
                    "fulltext_lines": 800
                }
            }"#,
        )
        .unwrap();
        let body = workers::format_verification_interrupt(Some(&extra), "sciver_001", "src_01", "");
        assert!(body.contains("[Science verification: [src_01] \"Scaling Laws\" (2020) -> verified | access=full_text | job=sciver_001]"));
        assert!(body.contains("Full text ready: ref_src_01_fulltext (42000 chars, 800 lines)"));
        assert!(body.contains("Metadata updated: doi, venue"));
        assert!(body.contains("WARNING: Stale spans invalidated"));
        assert!(body.contains("Evidence: Confirmed on Crossref and arXiv"));
    }

    #[test]
    fn scanner_api_matching_bounded_caches_and_last_reader_contract_seq() {
        let schema = parse_json_str(
            r#"{"type":"object","properties":{"match":{"type":"boolean"}}}"#,
        )
        .unwrap();

        // anthropic_messages & empty-api provider fallback
        for raw in [
            r#"{"target":{"provider":"anthropic","api":"anthropic_messages","model":"claude-haiku"}}"#,
            r#"{"target":{"provider":"anthropic","api":"","model":"claude-haiku"}}"#,
        ] {
            let cfg = scanner::build_scanner_llm_config(&parse_json_str(raw).unwrap(), &schema);
            let ej = parse_json_str(cfg.get("extra_json").unwrap().as_str().unwrap()).unwrap();
            assert!(ej.get("params").unwrap().get("output_config").is_some(), "failed for {raw}");
        }

        // google / google_genai / empty-api provider fallback
        for raw in [
            r#"{"target":{"provider":"google","api":"google_genai","model":"gemini-2.5-flash"}}"#,
            r#"{"target":{"provider":"google","api":"google","model":"gemini-2.5-flash"}}"#,
            r#"{"target":{"provider":"google","api":"","model":"gemini-2.5-flash"}}"#,
        ] {
            let cfg = scanner::build_scanner_llm_config(&parse_json_str(raw).unwrap(), &schema);
            let ej = parse_json_str(cfg.get("extra_json").unwrap().as_str().unwrap()).unwrap();
            assert!(ej.get("params").unwrap().get("generationConfig").is_some(), "failed for {raw}");
        }

        // openai empty-api provider fallback -> Responses API `text.format`
        let cfg_oai = scanner::build_scanner_llm_config(
            &parse_json_str(r#"{"target":{"provider":"openai","api":"","model":"gpt-5-mini"}}"#)
                .unwrap(),
            &schema,
        );
        let ej_oai = parse_json_str(cfg_oai.get("extra_json").unwrap().as_str().unwrap()).unwrap();
        assert!(ej_oai.get("params").unwrap().get("text").is_some());

        // LastReaderRecord contract_seq round-trip + backward-compat default=1
        let old = parse_json_str(
            r#"{"session_id":"read_1","text_sha256":"abc","buffer_kind":"fulltext"}"#,
        )
        .unwrap();
        let rec_old = state::LastReaderRecord::from_json(&old).unwrap();
        assert_eq!(rec_old.contract_seq, 1);

        let rec_resumed = state::LastReaderRecord {
            session_id: String::from("read_1"),
            text_sha256: String::from("abc"),
            buffer_kind: String::from("fulltext"),
            contract_seq: 3,
        };
        assert_eq!(
            state::LastReaderRecord::from_json(&rec_resumed.to_json()).unwrap(),
            rec_resumed
        );

        // Bounded scan_plans & virtual_buffers
        let mut jobs = WorkbenchJobsState::default();
        for i in 1..=25u64 {
            jobs.scan_plans
                .insert(format!("plan_{i:02}"), json_obj([("saved_seq", json_u64(i))]));
        }
        jobs.prune_scan_plans(16);
        assert_eq!(jobs.scan_plans.len(), 16);
        assert!(!jobs.scan_plans.contains_key("plan_01"));
        assert!(jobs.scan_plans.contains_key("plan_25"));

        let mut rt = WorkbenchRuntime::default();
        rt.put_virtual_buffer("science_sources", "idx");
        for i in 1..=35 {
            rt.put_virtual_buffer(&format!("ref_src_{i:02}_fulltext"), "body");
        }
        assert!(rt.virtual_buffers.contains_key("science_sources"));
        assert!(rt.virtual_buffers.len() <= 25);

        // list_sources limit schema allows minimum: 0
        let cat = tools::build_tools_catalog(&WorkbenchRuntime::default());
        let list_spec = cat
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t.get("name").and_then(JsonValue::as_str) == Some("list_sources"))
            .unwrap();
        let ls_schema =
            parse_json_str(list_spec.get("parameters_json").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(
            ls_schema
                .get("properties")
                .unwrap()
                .get("limit")
                .unwrap()
                .get("minimum")
                .and_then(JsonValue::as_i64),
            Some(0)
        );
    }

    #[test]
    fn session_stopping_leave_preserves_survivable_runs_and_terminate_cancels_all() {
        assert_eq!(stopping_mode_from_payload(&json_str("leave")), "leave");
        assert_eq!(
            stopping_mode_from_payload(&json_str("terminate")),
            "terminate"
        );
        assert_eq!(
            stopping_mode_from_payload(&json_obj([("mode", json_str("leave"))])),
            "leave"
        );
        assert_eq!(
            stopping_mode_from_payload(&JsonValue::Null),
            "terminate"
        );

        let mut rt = WorkbenchRuntime::default();
        rt.in_flight_ops.insert(
            String::from("1:10"),
            json_obj([("kind", json_str("verify_session_run")), ("job_id", json_str("sciver_001"))]),
        );
        rt.in_flight_ops.insert(
            String::from("1:11"),
            json_obj([("kind", json_str("ask_session_run")), ("job_id", json_str("sciask_002"))]),
        );
        rt.in_flight_ops.insert(
            String::from("1:12"),
            json_obj([("kind", json_str("startup_cas_sync"))]),
        );
        rt.in_flight_ops.insert(
            String::from("1:13"),
            json_obj([("kind", json_str("verifier_drain_timer"))]),
        );

        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs.insert(
            String::from("sciver_001"),
            state::WorkerJobRecord {
                job_id: String::from("sciver_001"),
                job_type: String::from("verify"),
                source_id: String::from("src_01"),
                source_label: String::from("src_01"),
                child_session_id: String::from("verif_001"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::new(),
                text_sha256: String::new(),
                question_count: 0,
                is_resume: false,
                contract_seq: 1,
                active_op_id: Some(String::from("1:10")),
                summary: String::new(),
                error: String::new(),
                created_seq: 1,
                finished_seq: None,
            },
        );
        // Reconciled job present only in durable state (not in ephemeral rt.in_flight_ops)
        jobs.active_jobs.insert(
            String::from("sciask_003"),
            state::WorkerJobRecord {
                job_id: String::from("sciask_003"),
                job_type: String::from("ask"),
                source_id: String::from("src_03"),
                source_label: String::from("src_03"),
                child_session_id: String::from("read_003"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::from("fulltext"),
                text_sha256: String::from("deadbeef"),
                question_count: 2,
                is_resume: false,
                contract_seq: 1,
                active_op_id: Some(String::from("2:99")),
                summary: String::new(),
                error: String::new(),
                created_seq: 2,
                finished_seq: None,
            },
        );

        // 1. Leave: cancel ONLY volatile ops; preserve survivable ms.session.run ops!
        let mut rt_leave = rt.clone();
        let cancelled_leave =
            collect_ops_to_cancel_on_stopping(&mut rt_leave, Some(&jobs), "leave");
        let leave_wires: BTreeSet<String> = cancelled_leave.iter().map(UniqueId::to_wire).collect();
        assert_eq!(
            leave_wires,
            BTreeSet::from([String::from("1:12"), String::from("1:13")])
        );
        assert!(rt_leave.in_flight_ops.contains_key("1:10"));
        assert!(rt_leave.in_flight_ops.contains_key("1:11"));
        assert!(!rt_leave.in_flight_ops.contains_key("1:12"));
        assert!(!rt_leave.in_flight_ops.contains_key("1:13"));

        // 2. Terminate: cancel EVERY in-flight op PLUS durable reconciled job active_op_ids!
        let mut rt_term = rt.clone();
        let cancelled_term =
            collect_ops_to_cancel_on_stopping(&mut rt_term, Some(&jobs), "terminate");
        let term_wires: BTreeSet<String> = cancelled_term.iter().map(UniqueId::to_wire).collect();
        assert_eq!(
            term_wires,
            BTreeSet::from([
                String::from("1:10"),
                String::from("1:11"),
                String::from("1:12"),
                String::from("1:13"),
                String::from("2:99"),
            ])
        );
        assert!(rt_term.in_flight_ops.is_empty());

        // 3. Post-reconcile bootstrap keeps live post-reconcile ops while pruning stale ops
        let mut rt_prune = WorkbenchRuntime::default();
        rt_prune.in_flight_ops.insert(
            String::from("3:1"),
            json_obj([("kind", json_str("verify_ingest_cas"))]),
        );
        rt_prune.in_flight_ops.insert(
            String::from("3:2"),
            json_obj([("kind", json_str("render_panels"))]),
        );
        let live = BTreeSet::from([String::from("3:1")]);
        prune_stale_in_flight_ops_with(&mut rt_prune, Some(&live));
        assert!(rt_prune.in_flight_ops.contains_key("3:1"));
        assert!(!rt_prune.in_flight_ops.contains_key("3:2"));
    }

    #[test]
    fn session_run_io_falls_back_to_durable_jobs_state_after_reload_or_restore() {
        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs.insert(
            String::from("sciver_001"),
            state::WorkerJobRecord {
                job_id: String::from("sciver_001"),
                job_type: String::from("verify"),
                source_id: String::from("src_01"),
                source_label: String::from("src_01"),
                child_session_id: String::from("verif_aaa"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::new(),
                text_sha256: String::new(),
                question_count: 0,
                is_resume: false,
                contract_seq: 1,
                active_op_id: Some(String::from("4:10")),
                summary: String::new(),
                error: String::new(),
                created_seq: 1,
                finished_seq: None,
            },
        );
        jobs.active_jobs.insert(
            String::from("sciask_002"),
            state::WorkerJobRecord {
                job_id: String::from("sciask_002"),
                job_type: String::from("ask"),
                source_id: String::from("src_02"),
                source_label: String::from("src_02"),
                child_session_id: String::from("read_bbb"),
                status: String::from("running"),
                notes: String::new(),
                profile: String::new(),
                buffer_kind: String::from("fulltext"),
                text_sha256: String::from("sha256_abc"),
                question_count: 3,
                is_resume: true,
                contract_seq: 2,
                active_op_id: Some(String::from("4:11")),
                summary: String::new(),
                error: String::new(),
                created_seq: 2,
                finished_seq: None,
            },
        );

        // Ephemeral rt.in_flight_ops is empty after /reload or /suspend -> --resume
        let mut rt = WorkbenchRuntime::default();

        let ver_meta = workers::resolve_session_run_meta("4:10", &mut rt, &jobs)
            .expect("verify job must resolve from durable WorkbenchJobsState");
        assert_eq!(ver_meta.get("kind").and_then(JsonValue::as_str), Some("verify_session_run"));
        assert_eq!(ver_meta.get("job_id").and_then(JsonValue::as_str), Some("sciver_001"));
        assert_eq!(ver_meta.get("source_id").and_then(JsonValue::as_str), Some("src_01"));
        assert_eq!(ver_meta.get("child_session_id").and_then(JsonValue::as_str), Some("verif_aaa"));

        let ask_meta = workers::resolve_session_run_meta("4:11", &mut rt, &jobs)
            .expect("ask job must resolve from durable WorkbenchJobsState");
        assert_eq!(ask_meta.get("kind").and_then(JsonValue::as_str), Some("ask_session_run"));
        assert_eq!(ask_meta.get("job_id").and_then(JsonValue::as_str), Some("sciask_002"));
        assert_eq!(ask_meta.get("source_id").and_then(JsonValue::as_str), Some("src_02"));
        assert_eq!(ask_meta.get("child_session_id").and_then(JsonValue::as_str), Some("read_bbb"));
        assert_eq!(ask_meta.get("buffer_kind").and_then(JsonValue::as_str), Some("fulltext"));
        assert_eq!(ask_meta.get("text_sha256").and_then(JsonValue::as_str), Some("sha256_abc"));
        assert_eq!(ask_meta.get("question_count").and_then(JsonValue::as_u64), Some(3));
        assert_eq!(ask_meta.get("contract_seq").and_then(JsonValue::as_u64), Some(2));

        // Unknown op still returns None
        assert!(workers::resolve_session_run_meta("9:99", &mut rt, &jobs).is_none());
    }

    #[test]
    fn reconcile_workers_preserves_reconciled_runs_and_persisted_children() {
        let ops_val = parse_json_str(
            r#"[
                {"op_id": "1:50", "owner": "science_workbench.coordinator", "effect_id": "ms.session.run", "cancelling": false},
                {"op_id": "1:51", "owner": "science_workbench.coordinator", "effect_id": "science.store", "cancelling": false}
            ]"#,
        )
        .unwrap();
        let live_run_ops = workers::live_run_op_ids_from_ops_json(&ops_val);
        assert_eq!(live_run_ops, BTreeSet::from([String::from("1:50")]));

        let reconciled_job = state::WorkerJobRecord {
            job_id: String::from("sciver_050"),
            job_type: String::from("verify"),
            source_id: String::from("src_50"),
            source_label: String::from("src_50"),
            child_session_id: String::from("verif_50"),
            status: String::from("running"),
            notes: String::new(),
            profile: String::new(),
            buffer_kind: String::new(),
            text_sha256: String::new(),
            question_count: 0,
            is_resume: false,
            contract_seq: 1,
            active_op_id: Some(String::from("1:50")),
            summary: String::new(),
            error: String::new(),
            created_seq: 1,
            finished_seq: None,
        };
        let legacy_job = state::WorkerJobRecord {
            job_id: String::from("sciask_052"),
            job_type: String::from("ask"),
            source_id: String::from("src_52"),
            source_label: String::from("src_52"),
            child_session_id: String::from("read_52"),
            status: String::from("running"),
            notes: String::new(),
            profile: String::new(),
            buffer_kind: String::from("fulltext"),
            text_sha256: String::from("abc"),
            question_count: 1,
            is_resume: false,
            contract_seq: 1,
            active_op_id: Some(String::from("1:52")),
            summary: String::new(),
            error: String::new(),
            created_seq: 2,
            finished_seq: None,
        };

        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs
            .insert(reconciled_job.job_id.clone(), reconciled_job.clone());
        jobs.active_jobs
            .insert(legacy_job.job_id.clone(), legacy_job.clone());

        // Reconciled job is rehydrated into rt.in_flight_ops and skipped from ms.session.inspect
        let mut rt = WorkbenchRuntime::default();
        assert_eq!(workers::rehydrate_live_run_ops_with(&mut rt, &jobs, &live_run_ops), 1);
        assert_eq!(
            rt.in_flight_ops
                .get("1:50")
                .and_then(|m| m.get("kind"))
                .and_then(JsonValue::as_str),
            Some("verify_session_run")
        );
        let to_inspect = workers::jobs_needing_restore_inspect(&jobs, &live_run_ops);
        assert_eq!(to_inspect.len(), 1);
        assert_eq!(to_inspect[0].job_id, "sciask_052");

        // Inspect decision matrix:
        let empty_ops = BTreeSet::new();
        let make_status = |session_json: &str| {
            parse_json_str(&format!(
                r#"{{"kind":"terminal","outcome":{{"status":"completed","res":{{"ok":{{"kind":"status","session":{session_json}}}}}}}}}"#
            ))
            .unwrap()
        };

        // 1. `"persisted"` and outcome-less `"closed"` without a live run op MUST orphan (releasing slots)
        let f_persisted = make_status(r#"{"session_id":"read_52","status":{"kind":"persisted"}}"#);
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_persisted, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::MarkOrphaned
        );
        let f_respawning = make_status(
            r#"{"session_id":"read_52","persisted":true,"active_owner":{"parent_id":"p","op_id":"1:52"},"status":{"kind":"closed","persisted":true}}"#,
        );
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_respawning, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::MarkOrphaned
        );

        // 2. `ops_json()` error (`None`) fails safe to Preserve
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_persisted, &legacy_job, None),
            workers::ReconcileInspectDecision::Preserve
        );
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_respawning, &legacy_job, None),
            workers::ReconcileInspectDecision::Preserve
        );

        // 3. Live reconciled ms.session.run op MUST ALWAYS be preserved (even if inspect sees running/persisted/closed/null)
        let f_running = make_status(r#"{"session_id":"verif_50","status":{"kind":"running"}}"#);
        assert_eq!(
            workers::classify_reconcile_inspect_frame(
                &f_running,
                &reconciled_job,
                Some(&live_run_ops)
            ),
            workers::ReconcileInspectDecision::Preserve
        );
        assert_eq!(
            workers::classify_reconcile_inspect_frame(
                &f_persisted,
                &reconciled_job,
                Some(&live_run_ops)
            ),
            workers::ReconcileInspectDecision::Preserve
        );
        let f_null = make_status("null");
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_null, &reconciled_job, Some(&live_run_ops)),
            workers::ReconcileInspectDecision::Preserve
        );

        // 4. Legacy running/stopping child (not in live_run_ops) watches without overwriting active_op_id
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_running, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::WatchRunning
        );
        let f_stopping = make_status(r#"{"session_id":"read_52","status":{"kind":"stopping"}}"#);
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_stopping, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::WatchRunning
        );
        assert_eq!(
            workers::resolve_owned_child(
                &json_obj([("input", json_str("1:50")), ("acc", JsonValue::Null)]),
                &jobs
            )
            .get("session_id")
            .and_then(JsonValue::as_str),
            Some("verif_50")
        );

        // 5. Truly closed child with outcome (no live run op) finalizes; truly absent child orphans
        let f_done = make_status(
            r#"{"session_id":"read_52","status":{"kind":"closed","persisted":true,"outcome":{"output_base64":"AA=="}}}"#,
        );
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_done, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::FinalizeClosed
        );
        assert_eq!(
            workers::classify_reconcile_inspect_frame(&f_null, &legacy_job, Some(&empty_ops)),
            workers::ReconcileInspectDecision::MarkOrphaned
        );
    }

    #[test]
    fn ask_source_resume_preserves_reader_param_and_bridge_mode_switch_refreshes_readonly() {
        // Large paper (> DIRECT_LAUNCH_INLINE_BYTES): !inline_in_prompt -> ALWAYS includes PARAM_READER_SOURCE
        let (inline_large, params_large) = workers::build_ask_session_params(
            "Y29udHJhY3Q=",
            "my-corpus",
            "src_07",
            "fulltext",
            state::DIRECT_LAUNCH_INLINE_BYTES + 1,
            "sess_parent",
            "sess_root",
        );
        assert!(!inline_large);
        assert!(params_large.contains_key(subagent_wire::PARAM_KEY_SUBAGENT_CONTRACT));
        let b64 = params_large
            .get(PARAM_READER_SOURCE)
            .and_then(JsonValue::as_str)
            .expect("PARAM_READER_SOURCE must be present when !inline_in_prompt");
        let decoded = parse_json(&decode_base64(b64).unwrap()).unwrap();
        assert_eq!(decoded.get("corpus_key").and_then(JsonValue::as_str), Some("my-corpus"));
        assert_eq!(decoded.get("source_id").and_then(JsonValue::as_str), Some("src_07"));
        assert_eq!(decoded.get("buffer_kind").and_then(JsonValue::as_str), Some("fulltext"));
        assert_eq!(decoded.get("allow_abstract_only").and_then(JsonValue::as_bool), Some(false));

        // Small paper (<= DIRECT_LAUNCH_INLINE_BYTES): inline_in_prompt -> omits PARAM_READER_SOURCE
        let (inline_small, params_small) = workers::build_ask_session_params(
            "Y29udHJhY3Q=",
            "my-corpus",
            "src_08",
            "fulltext",
            1024,
            "sess_parent",
            "sess_root",
        );
        assert!(inline_small);
        assert!(params_small.contains_key(subagent_wire::PARAM_KEY_SUBAGENT_CONTRACT));
        assert!(!params_small.contains_key(PARAM_READER_SOURCE));

        // Live /mode switch on science_rlm_bridge refreshes rlm_readonly and resets binding state
        let mut rt = WorkbenchRuntime::default();
        apply_rlm_bridge_mode_refresh(&mut rt, MODE_SUBAGENT_READONLY);
        assert!(rt.is_rlm_bridge);
        assert!(rt.rlm_readonly);
        assert!(!rt.rlm_binding_checked);
        assert!(!rt.rlm_science_bound);
        rt.rlm_binding_checked = true;
        rt.rlm_science_bound = true;
        assert_eq!(tools::build_tools_catalog(&rt).as_array().unwrap().len(), 5);

        apply_rlm_bridge_mode_refresh(&mut rt, MODE_SUBAGENT);
        assert!(rt.is_rlm_bridge);
        assert!(!rt.rlm_readonly);
        assert!(!rt.rlm_binding_checked);
        assert!(!rt.rlm_science_bound);
        rt.rlm_binding_checked = true;
        rt.rlm_science_bound = true;
        assert_eq!(tools::build_tools_catalog(&rt).as_array().unwrap().len(), 20);
    }
}
