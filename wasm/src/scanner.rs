#![forbid(unsafe_code)]

//! Two-phase (`plan_id` dry-run -> execute) single-abstract-per-call scanner.
//!
//! Architecture upgrades (Track B):
//! - Frozen plan targets and per-item results live in SQLite (`scan_plans` / `scan_items`),
//!   keeping `SLICE_JOBS` and `SLICE_RUNTIME` at O(concurrency) (<4 KB even for 50k sources).
//! - Every `l1.llm.finished` response is validated **synchronously inside WASM** via
//!   `science_core::scanner::validate_scan_output`, eliminating 200+ IPC round-trips per scan.

use std::collections::BTreeMap;

use azo_plugin_sdk::{
    JsonValue, UniqueId, cancel, emit_json, json_obj, json_str, json_u64, parse_json_str,
    query_json, stringify_json, submit_json,
};
use science_core::scanner::{
    NormalizedScanSchema, ScanItemResultRow, make_strict_json_schema, validate_scan_output,
};

use crate::citations::sync_summary_and_reproject;
use crate::panels::request_panel_refresh;
use crate::state::{
    CHANNEL_SCIENCE, EFFECT_SCIENCE_STORE, PendingToolCall, WorkbenchJobsState, WorkbenchRuntime,
    WorkbenchState,
};

pub const SCAN_FOREGROUND_DEADLINE_MS: u64 = 20_000;
pub const SYSTEMIC_ERROR_CIRCUIT_BREAKER: u64 = 4;
const MAX_STORED_PLANS: usize = 16;

const SCANNER_SYSTEM_PROMPT: &str = "You are a precise scientific literature screening assistant. \
Evaluate ONLY the single research paper abstract provided by the user against the requested task \
and return a single valid JSON object matching the exact output schema. Do not include commentary \
outside the JSON object.";

fn emit_tool_output(batch_id: &str, call_id: &str, call_index: usize, text: &str, is_error: bool) {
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

fn put_scratch_buffer(id: &str, text: &str, label: &str) {
    let _ = emit_json(
        "l3.buffers.mutate",
        &json_obj([
            ("op", json_str("put_scratch")),
            ("id", json_str(id)),
            ("text", json_str(text)),
            ("source_label", json_str(label)),
            ("editable", JsonValue::Bool(false)),
            ("mirrorable", JsonValue::Bool(true)),
            ("live", JsonValue::Null),
        ]),
    );
}

fn mark_status_dirty() {
    let _ = emit_json("l3.frontend.mark_status_dirty", &JsonValue::Null);
}

fn to_serde(v: &JsonValue) -> serde_json::Value {
    serde_json::from_str(&stringify_json(v)).unwrap_or(serde_json::Value::Null)
}

fn from_serde(v: &serde_json::Value) -> JsonValue {
    let s = serde_json::to_string(v).unwrap_or_else(|_| String::from("null"));
    parse_json_str(&s).unwrap_or(JsonValue::Null)
}

/// Checks whether consecutive failures with zero successes should trip the systemic circuit breaker.
pub fn check_circuit_breaker(
    consecutive_failures: u64,
    succeeded: u64,
    last_error: &str,
) -> Option<String> {
    if succeeded == 0 && consecutive_failures >= SYSTEMIC_ERROR_CIRCUIT_BREAKER {
        Some(format!(
            "Aborted scan after {consecutive_failures} consecutive failures with 0 successes (last error: {last_error})."
        ))
    } else {
        None
    }
}

/// Rewrites an LLM target config for isolated structured-output single-abstract scanning
/// (strips server tools from `extra_json.params`, clamps `max_output_tokens <= 2048`, and injects
/// provider-native JSON schema into `extra_json.params`).
pub fn build_scanner_llm_config(base_cfg: &JsonValue, raw_schema: &JsonValue) -> JsonValue {
    let mut cfg = base_cfg.as_object().cloned().unwrap_or_default();
    let target = cfg.get("target");
    let api = target
        .and_then(|t| t.get("api"))
        .or_else(|| cfg.get("api"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let provider = target
        .and_then(|t| t.get("provider"))
        .or_else(|| cfg.get("provider"))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let mut extra_obj = cfg
        .get("extra_json")
        .and_then(JsonValue::as_str)
        .and_then(|s| parse_json_str(s).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let mut params = extra_obj
        .get("params")
        .and_then(JsonValue::as_object)
        .cloned()
        .unwrap_or_default();

    for k in [
        "tools",
        "tool_choice",
        "toolConfig",
        "tool_config",
        "includeServerSideToolInvocations",
        "include_server_side_tool_invocations",
    ] {
        params.remove(k);
        extra_obj.remove(k);
    }

    if let Some(max_tok) = cfg.get("max_output_tokens").and_then(JsonValue::as_u64) {
        cfg.insert(
            String::from("max_output_tokens"),
            json_u64(max_tok.clamp(128, 2048)),
        );
    } else {
        cfg.insert(String::from("max_output_tokens"), json_u64(1024));
    }

    let strict_schema = from_serde(&make_strict_json_schema(&to_serde(raw_schema)));

    if matches!(api.as_str(), "anthropic" | "anthropic_messages")
        || (api.is_empty() && provider == "anthropic")
    {
        params.insert(
            String::from("output_config"),
            json_obj([(
                "format",
                json_obj([
                    ("type", json_str("json_schema")),
                    ("schema", strict_schema),
                ]),
            )]),
        );
    } else if matches!(api.as_str(), "openai_responses" | "openai" | "responses")
        || (api.is_empty() && provider == "openai")
    {
        params.insert(
            String::from("text"),
            json_obj([(
                "format",
                json_obj([
                    ("type", json_str("json_schema")),
                    ("name", json_str("abstract_scan")),
                    ("strict", JsonValue::Bool(true)),
                    ("schema", strict_schema),
                ]),
            )]),
        );
    } else if matches!(api.as_str(), "gemini" | "google_genai" | "google")
        || (api.is_empty() && matches!(provider.as_str(), "gemini" | "google"))
    {
        let mut gen_cfg = params
            .get("generationConfig")
            .and_then(JsonValue::as_object)
            .cloned()
            .unwrap_or_default();
        gen_cfg.insert(
            String::from("responseMimeType"),
            json_str("application/json"),
        );
        gen_cfg.insert(String::from("responseJsonSchema"), raw_schema.clone());
        params.insert(String::from("generationConfig"), JsonValue::Object(gen_cfg));
    } else {
        params.insert(
            String::from("response_format"),
            json_obj([
                ("type", json_str("json_schema")),
                (
                    "json_schema",
                    json_obj([
                        ("name", json_str("abstract_scan")),
                        ("strict", JsonValue::Bool(true)),
                        ("schema", strict_schema),
                    ]),
                ),
            ]),
        );
    }

    extra_obj.insert(String::from("params"), JsonValue::Object(params));
    cfg.insert(
        String::from("extra_json"),
        json_str(stringify_json(&JsonValue::Object(extra_obj))),
    );
    JsonValue::Object(cfg)
}

fn resolve_scanner_llm_config(rt: &WorkbenchRuntime) -> Result<JsonValue, String> {
    let want = rt.config.profile_scanner.trim();
    if !want.is_empty() {
        if let Ok(JsonValue::Array(items)) = query_json("l3.models.list", &JsonValue::Null) {
            for item in items {
                if let Some(arr) = item.as_array()
                    && arr.first().and_then(JsonValue::as_str) == Some(want)
                    && let Some(cfg) = arr.get(1)
                    && cfg.as_object().is_some()
                {
                    return Ok(cfg.clone());
                }
            }
        }
        return Err(format!(
            "Configured profiles.scanner='{want}' was not found in available model profiles."
        ));
    }
    query_json("l1.llm.config", &JsonValue::Null)
        .map_err(|_| String::from("Could not resolve active LLM config for scan_abstracts."))
}

pub fn start_scan_abstracts(batch_id: &str, call_id: &str, call_index: usize, args: &JsonValue) {
    let mut rt = WorkbenchRuntime::load();

    // Branch 1: cancel_job
    if let Some(cancel_target) = args
        .get("cancel_job")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let msg = cancel_scan_jobs(&mut rt, cancel_target);
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, &msg, false);
        return;
    }

    // Branch 2: execute frozen plan_id
    if let Some(plan_id) = args
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        start_execute_plan(batch_id, call_id, call_index, plan_id, &mut rt);
        return;
    }

    // Branch 3: zero-LLM-call dry-run plan via SQLite driver
    let st = WorkbenchState::load();
    let mut req_map = args.as_object().cloned().unwrap_or_default();
    req_map.insert(String::from("action"), json_str("plan_scan"));
    req_map.insert(String::from("corpus_key"), json_str(st.effective_corpus_key()));
    req_map.insert(String::from("rlm_readonly"), JsonValue::Bool(rt.rlm_readonly));
    let req = JsonValue::Object(req_map);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            let op_wire = op_id.to_wire();
            rt.in_flight_ops.insert(
                op_wire.clone(),
                json_obj([
                    ("kind", json_str("scan_plan")),
                    ("batch_id", json_str(batch_id)),
                    ("call_id", json_str(call_id)),
                    ("call_index", json_u64(call_index as u64)),
                ]),
            );
            rt.active_tool_calls.push(PendingToolCall {
                batch_id: batch_id.to_string(),
                call_id: call_id.to_string(),
                call_index,
                tool_name: String::from("scan_abstracts"),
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
                "ERROR: Science Workbench driver unavailable.",
                true,
            );
        }
    }
}

fn start_execute_plan(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    plan_id: &str,
    rt: &mut WorkbenchRuntime,
) {
    let mut jobs = WorkbenchJobsState::load();
    let Some(plan_meta) = jobs.scan_plans.remove(plan_id) else {
        emit_tool_output(
            batch_id,
            call_id,
            call_index,
            &format!("ERROR: Scan plan '{plan_id}' not found. Run scan_abstracts without plan_id first."),
            true,
        );
        return;
    };
    let base_llm = match resolve_scanner_llm_config(rt) {
        Ok(c) => c,
        Err(e) => {
            jobs.scan_plans.insert(plan_id.to_string(), plan_meta);
            jobs.save();
            emit_tool_output(batch_id, call_id, call_index, &format!("ERROR: {e}"), true);
            return;
        }
    };

    let total_items = plan_meta
        .get("total_items")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    if total_items == 0 {
        jobs.save();
        emit_tool_output(
            batch_id,
            call_id,
            call_index,
            "Scan plan contains 0 papers with abstracts.",
            false,
        );
        return;
    }

    jobs.scan_seq = jobs.scan_seq.saturating_add(1);
    let seq = jobs.scan_seq;
    jobs.save();

    let run_key = format!("scan_abstracts_{seq}");
    let raw_schema = plan_meta
        .get("schema")
        .and_then(|s| s.get("json_schema"))
        .cloned()
        .unwrap_or(JsonValue::Null);
    let llm_cfg = build_scanner_llm_config(&base_llm, &raw_schema);
    let st = WorkbenchState::load();

    let mut run_obj = BTreeMap::new();
    run_obj.insert("run_key".into(), json_str(&run_key));
    run_obj.insert("plan_id".into(), json_str(plan_id));
    run_obj.insert("corpus_key".into(), json_str(st.effective_corpus_key()));
    run_obj.insert("batch_id".into(), json_str(batch_id));
    run_obj.insert("call_id".into(), json_str(call_id));
    run_obj.insert("call_index".into(), json_u64(call_index as u64));
    run_obj.insert("results_buf_id".into(), json_str(format!("scan_results_{seq}")));
    run_obj.insert("total".into(), json_u64(total_items));
    run_obj.insert("done".into(), json_u64(0));
    run_obj.insert("succeeded".into(), json_u64(0));
    run_obj.insert("failed".into(), json_u64(0));
    run_obj.insert("consecutive_failures".into(), json_u64(0));
    run_obj.insert("schema".into(), plan_meta.get("schema").cloned().unwrap_or(JsonValue::Null));
    run_obj.insert("llm_cfg".into(), llm_cfg);
    run_obj.insert("in_flight".into(), json_obj([]));
    run_obj.insert("retry_queue".into(), JsonValue::Array(Vec::new()));
    run_obj.insert("attempts".into(), json_obj([]));
    run_obj.insert("call_seq".into(), json_u64(0));
    run_obj.insert("pending_writes".into(), json_u64(0));
    run_obj.insert("batch_fetching".into(), JsonValue::Bool(false));
    run_obj.insert("exhausted".into(), JsonValue::Bool(false));
    run_obj.insert("finalizing".into(), JsonValue::Bool(false));
    run_obj.insert("detached".into(), JsonValue::Bool(false));
    run_obj.insert("tool_finished".into(), JsonValue::Bool(false));
    run_obj.insert("cancelled".into(), JsonValue::Bool(false));
    run_obj.insert("abort_reason".into(), json_str(""));

    if let Ok(timer_op) = submit_json("l1.timer.sleep", &json_u64(SCAN_FOREGROUND_DEADLINE_MS)) {
        let tw = timer_op.to_wire();
        run_obj.insert("deadline_op".into(), json_str(&tw));
        rt.in_flight_ops.insert(
            tw,
            json_obj([
                ("kind", json_str("scan_deadline")),
                ("run_key", json_str(&run_key)),
            ]),
        );
    }

    rt.active_scans.insert(run_key.clone(), JsonValue::Object(run_obj));
    rt.active_tool_calls.push(PendingToolCall {
        batch_id: batch_id.to_string(),
        call_id: call_id.to_string(),
        call_index,
        tool_name: String::from("scan_abstracts"),
        op_id: run_key.clone(),
        extra: JsonValue::Null,
    });

    pump_scan_queue(rt, &run_key);
    rt.save();
    mark_status_dirty();
}

fn pump_scan_queue(rt: &mut WorkbenchRuntime, run_key: &str) {
    let cap = rt.config.max_concurrent_scanners.clamp(1, 64) as usize;
    let Some(run) = rt.active_scans.get_mut(run_key) else {
        return;
    };
    if run.get("cancelled").and_then(JsonValue::as_bool).unwrap_or(false)
        || run.get("finalizing").and_then(JsonValue::as_bool).unwrap_or(false)
    {
        return;
    }

    // 1. Drain any local retry items first
    let llm_cfg = run.get("llm_cfg").cloned().unwrap_or(JsonValue::Null);
    let mut to_launch: Vec<(String, String, String)> = Vec::new();
    let in_flight_len = run
        .get("in_flight")
        .and_then(JsonValue::as_object)
        .map(|m| m.len())
        .unwrap_or(0);
    let mut avail = cap.saturating_sub(in_flight_len);

    if avail > 0
        && let Some(rq) = run.get_mut("retry_queue").and_then(JsonValue::as_array_mut)
    {
        while avail > 0 && !rq.is_empty() {
            let item = rq.remove(0);
            let sid = item.get("source_id").and_then(JsonValue::as_str).unwrap_or("").to_string();
            let title = item.get("title").and_then(JsonValue::as_str).unwrap_or("").to_string();
            let prompt = item.get("user_prompt").and_then(JsonValue::as_str).unwrap_or("").to_string();
            if !sid.is_empty() {
                to_launch.push((sid, title, prompt));
                avail -= 1;
            }
        }
    }

    for (sid, title, user_prompt) in to_launch {
        launch_single_scan_llm(rt, run_key, &sid, &title, &user_prompt, &llm_cfg);
    }

    // 2. If more slots are free and DB still has pending items, fetch next batch from SQLite!
    let Some(run) = rt.active_scans.get_mut(run_key) else {
        return;
    };
    let in_flight_len = run
        .get("in_flight")
        .and_then(JsonValue::as_object)
        .map(|m| m.len())
        .unwrap_or(0);
    let need = cap.saturating_sub(in_flight_len);
    let fetching = run
        .get("batch_fetching")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let exhausted = run
        .get("exhausted")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let pending_writes = run
        .get("pending_writes")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let plan_id = run
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();

    if need > 0 && !fetching && !exhausted {
        let req = json_obj([
            ("action", json_str("fetch_scan_batch")),
            ("plan_id", json_str(&plan_id)),
            ("limit", json_u64(need as u64)),
        ]);
        if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
            if let Some(o) = run.as_object_mut() {
                o.insert("batch_fetching".into(), JsonValue::Bool(true));
            }
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([
                    ("kind", json_str("scan_fetch_batch")),
                    ("run_key", json_str(run_key)),
                ]),
            );
        } else {
            if let Some(o) = run.as_object_mut() {
                o.insert("exhausted".into(), JsonValue::Bool(true));
                o.insert(
                    "abort_reason".into(),
                    json_str("Corpus driver unavailable while fetching next scan batch."),
                );
            }
            if in_flight_len == 0 && pending_writes == 0 {
                maybe_finalize_scan(rt, run_key);
            }
        }
    } else if in_flight_len == 0 && exhausted && !fetching && pending_writes == 0 {
        maybe_finalize_scan(rt, run_key);
    }
}

fn launch_single_scan_llm(
    rt: &mut WorkbenchRuntime,
    run_key: &str,
    source_id: &str,
    title: &str,
    user_prompt: &str,
    llm_cfg: &JsonValue,
) {
    let call_seq = rt
        .active_scans
        .get_mut(run_key)
        .and_then(JsonValue::as_object_mut)
        .map(|o| {
            let next = o.get("call_seq").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
            o.insert("call_seq".into(), json_u64(next));
            next
        })
        .unwrap_or(1);
    let call_id = format!(
        "sciscan_{}_{}_{}",
        run_key,
        call_seq,
        &crate::state::sha256_hex(format!("{run_key}:{source_id}:{call_seq}").as_bytes())[..8]
    );
    let start_payload = json_obj([
        ("call_id", json_str(&call_id)),
        ("config", llm_cfg.clone()),
        ("system", json_str(SCANNER_SYSTEM_PROMPT)),
        (
            "messages",
            JsonValue::Array(vec![json_obj([
                ("role", json_str("user")),
                (
                    "parts",
                    JsonValue::Array(vec![json_obj([
                        ("kind", json_str("text")),
                        ("text", json_str(user_prompt)),
                    ])]),
                ),
            ])]),
        ),
        ("tools", JsonValue::Array(Vec::new())),
    ]);
    let _ = emit_json("l1.llm.start", &start_payload);

    if let Some(run) = rt.active_scans.get_mut(run_key) {
        if let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut) {
            inf.insert(
                call_id.clone(),
                json_obj([
                    ("source_id", json_str(source_id)),
                    ("title", json_str(title)),
                    ("user_prompt", json_str(user_prompt)),
                ]),
            );
        }
        if let Some(att) = run.get_mut("attempts").and_then(JsonValue::as_object_mut) {
            let prev = att.get(source_id).and_then(JsonValue::as_u64).unwrap_or(0);
            att.insert(source_id.to_string(), json_u64(prev + 1));
        }
    }
    rt.llm_call_to_scan.insert(
        call_id,
        JsonValue::Array(vec![json_str(run_key), json_str(source_id)]),
    );
}

pub fn handle_scan_plan_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    if kind != "scan_plan" {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }
    rt.active_tool_calls.retain(|c| c.op_id != op_id_str);
    let batch_id = meta.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_id = meta.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    let outcome = frame.get("outcome");
    let status = outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if status != "completed" {
        let err = outcome
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("plan_scan failed");
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, &format!("ERROR: {err}"), true);
        return true;
    }
    let Some(res) = outcome.and_then(|o| o.get("res")) else {
        rt.save();
        emit_tool_output(batch_id, call_id, call_index, "ERROR: empty plan_scan response", true);
        return true;
    };
    let plan_id = res.get("plan_id").and_then(JsonValue::as_str).unwrap_or("");
    let preview = res
        .get("preview_markdown")
        .and_then(JsonValue::as_str)
        .unwrap_or("Scan plan ready.");

    let mut jobs = WorkbenchJobsState::load();
    jobs.scan_seq = jobs.scan_seq.saturating_add(1);
    jobs.scan_plans.insert(
        plan_id.to_string(),
        json_obj([
            ("plan_id", json_str(plan_id)),
            ("saved_seq", json_u64(jobs.scan_seq)),
            ("total_items", res.get("total_items").cloned().unwrap_or(json_u64(0))),
            ("schema", res.get("schema").cloned().unwrap_or(JsonValue::Null)),
        ]),
    );
    while jobs.scan_plans.len() > MAX_STORED_PLANS {
        if let Some(oldest) = jobs
            .scan_plans
            .iter()
            .min_by_key(|(_, v)| v.get("saved_seq").and_then(JsonValue::as_u64).unwrap_or(0))
            .map(|(k, _)| k.clone())
        {
            jobs.scan_plans.remove(&oldest);
        } else {
            break;
        }
    }
    jobs.save();
    put_scratch_buffer(&format!("scan_plan_{plan_id}"), preview, "science://scan_plan");
    rt.save();
    emit_tool_output(batch_id, call_id, call_index, preview, false);
    true
}

pub fn handle_scan_fetch_batch_io(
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
    if meta.get("kind").and_then(JsonValue::as_str) != Some("scan_fetch_batch") {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let Some(run) = rt.active_scans.get_mut(&run_key) else {
        rt.save();
        return true;
    };
    if let Some(o) = run.as_object_mut() {
        o.insert("batch_fetching".into(), JsonValue::Bool(false));
    }
    let llm_cfg = run.get("llm_cfg").cloned().unwrap_or(JsonValue::Null);
    let outcome = frame.get("outcome");
    if outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        != Some("completed")
    {
        let err = outcome
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Failed to fetch scan batch from corpus store.");
        cancel_inflight_llm_calls(rt, &run_key, err);
        pump_scan_queue(rt, &run_key);
        rt.save();
        return true;
    }
    let items = outcome
        .and_then(|o| o.get("res"))
        .and_then(|r| r.get("items"))
        .and_then(JsonValue::as_array)
        .cloned()
        .unwrap_or_default();

    if items.is_empty() {
        if let Some(o) = rt.active_scans.get_mut(&run_key).and_then(JsonValue::as_object_mut) {
            o.insert("exhausted".into(), JsonValue::Bool(true));
        }
        pump_scan_queue(rt, &run_key);
    } else {
        for item in items {
            let sid = item.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
            let title = item.get("title").and_then(JsonValue::as_str).unwrap_or("");
            let prompt = item.get("user_prompt").and_then(JsonValue::as_str).unwrap_or("");
            if !sid.is_empty() {
                launch_single_scan_llm(rt, &run_key, sid, title, prompt, &llm_cfg);
            }
        }
    }
    rt.save();
    true
}

/// Handles `l1.llm.finished` broadcast: validates output **synchronously inside WASM** via
/// `science_core::scanner::validate_scan_output`, records usage + DB row, and pumps next batch!
pub fn handle_llm_finished(payload: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    let call_id = payload
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let Some(binding) = rt.llm_call_to_scan.remove(call_id) else {
        return false;
    };
    let run_key = binding
        .as_array()
        .and_then(|a| a.first())
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let source_id = binding
        .as_array()
        .and_then(|a| a.get(1))
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();

    // Roll up LLM usage (requires `target` ReplayIdentity + `usage` + `llm_calls` + `jobs`)
    if let Some(usage) = payload.get("usage")
        && usage.as_object().is_some()
    {
        let target_opt = payload
            .get("target")
            .filter(|t| t.as_object().is_some())
            .or_else(|| {
                rt.active_scans
                    .get(&run_key)
                    .and_then(|r| r.get("llm_cfg"))
                    .and_then(|c| c.get("target"))
                    .filter(|t| t.as_object().is_some())
            });
        if let Some(target) = target_opt {
            let _ = emit_json(
                "l3.usage.record_child",
                &json_obj([
                    ("kind", json_str("science_scanner")),
                    ("target", target.clone()),
                    ("usage", usage.clone()),
                    ("llm_calls", json_u64(1)),
                    ("jobs", json_u64(1)),
                ]),
            );
        }
    }

    let Some(run) = rt.active_scans.get_mut(&run_key) else {
        rt.save();
        return true;
    };
    let item_meta = run
        .get_mut("in_flight")
        .and_then(JsonValue::as_object_mut)
        .and_then(|m| m.remove(call_id))
        .unwrap_or(JsonValue::Null);
    let title = item_meta
        .get("title")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let user_prompt = item_meta
        .get("user_prompt")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let plan_id = run
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let attempt = run
        .get("attempts")
        .and_then(|a| a.get(&source_id))
        .and_then(JsonValue::as_u64)
        .unwrap_or(1);

    let schema_val = run.get("schema").cloned().unwrap_or(JsonValue::Null);
    let norm_schema: Option<NormalizedScanSchema> = serde_json::from_value(to_serde(&schema_val)).ok();

    let raw_text = extract_llm_text(payload);
    let llm_err = payload
        .get("error")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(String::from);

    let validation_res = if let Some(err) = llm_err {
        Err(err)
    } else if let Some(ref ns) = norm_schema {
        validate_scan_output(&raw_text, ns)
    } else {
        Err(String::from("missing normalized scan schema"))
    };

    match validation_res {
        Ok(data) => {
            if let Some(o) = run.as_object_mut() {
                let done = o.get("done").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                let succ = o.get("succeeded").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                o.insert("done".into(), json_u64(done));
                o.insert("succeeded".into(), json_u64(succ));
                o.insert("consecutive_failures".into(), json_u64(0));
            }
            if let Some(att) = run.get_mut("attempts").and_then(JsonValue::as_object_mut) {
                att.remove(&source_id);
            }
            let row = ScanItemResultRow {
                source_id: source_id.clone(),
                title,
                ok: true,
                data,
                error: String::new(),
            };
            if let Ok(op_id) = submit_json(
                EFFECT_SCIENCE_STORE,
                &json_obj([
                    ("action", json_str("record_scan_result")),
                    ("plan_id", json_str(&plan_id)),
                    (
                        "row",
                        from_serde(&serde_json::to_value(&row).unwrap_or(serde_json::Value::Null)),
                    ),
                ]),
            ) {
                if let Some(o) = run.as_object_mut() {
                    let pw = o.get("pending_writes").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                    o.insert("pending_writes".into(), json_u64(pw));
                }
                rt.in_flight_ops.insert(
                    op_id.to_wire(),
                    json_obj([
                        ("kind", json_str("scan_record_result")),
                        ("run_key", json_str(&run_key)),
                    ]),
                );
            }
        }
        Err(err_msg) => {
            if attempt < 2 && !user_prompt.is_empty() {
                if let Some(rq) = run.get_mut("retry_queue").and_then(JsonValue::as_array_mut) {
                    rq.push(json_obj([
                        ("source_id", json_str(&source_id)),
                        ("title", json_str(&title)),
                        ("user_prompt", json_str(&user_prompt)),
                    ]));
                }
            } else {
                let (consec, succ) = if let Some(o) = run.as_object_mut() {
                    let done = o.get("done").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                    let fail = o.get("failed").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                    let cf = o.get("consecutive_failures").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                    let succ = o.get("succeeded").and_then(JsonValue::as_u64).unwrap_or(0);
                    o.insert("done".into(), json_u64(done));
                    o.insert("failed".into(), json_u64(fail));
                    o.insert("consecutive_failures".into(), json_u64(cf));
                    (cf, succ)
                } else {
                    (1, 0)
                };
                if let Some(att) = run.get_mut("attempts").and_then(JsonValue::as_object_mut) {
                    att.remove(&source_id);
                }
                let row = ScanItemResultRow {
                    source_id: source_id.clone(),
                    title,
                    ok: false,
                    data: BTreeMap::new(),
                    error: err_msg.clone(),
                };
                if let Ok(op_id) = submit_json(
                    EFFECT_SCIENCE_STORE,
                    &json_obj([
                        ("action", json_str("record_scan_result")),
                        ("plan_id", json_str(&plan_id)),
                        (
                            "row",
                            from_serde(&serde_json::to_value(&row).unwrap_or(serde_json::Value::Null)),
                        ),
                    ]),
                ) {
                    if let Some(o) = run.as_object_mut() {
                        let pw = o.get("pending_writes").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
                        o.insert("pending_writes".into(), json_u64(pw));
                    }
                    rt.in_flight_ops.insert(
                        op_id.to_wire(),
                        json_obj([
                            ("kind", json_str("scan_record_result")),
                            ("run_key", json_str(&run_key)),
                        ]),
                    );
                }
                if let Some(reason) = check_circuit_breaker(consec, succ, &err_msg) {
                    cancel_inflight_llm_calls(rt, &run_key, &reason);
                }
            }
        }
    }

    pump_scan_queue(rt, &run_key);
    rt.save();
    mark_status_dirty();
    true
}

fn extract_llm_text(payload: &JsonValue) -> String {
    if let Some(t) = payload.get("text").and_then(JsonValue::as_str)
        && !t.trim().is_empty()
    {
        return t.to_string();
    }
    let mut parts_out = Vec::new();
    if let Some(parts) = payload
        .get("message")
        .and_then(|m| m.get("parts"))
        .or_else(|| payload.get("parts"))
        .and_then(JsonValue::as_array)
    {
        for p in parts {
            if p.get("kind").and_then(JsonValue::as_str) == Some("text")
                && let Some(t) = p.get("text").and_then(JsonValue::as_str)
            {
                parts_out.push(t);
            }
        }
    }
    parts_out.join("\n")
}

fn cancel_inflight_llm_calls(rt: &mut WorkbenchRuntime, run_key: &str, reason: &str) {
    let mut call_ids = Vec::new();
    if let Some(run) = rt.active_scans.get_mut(run_key) {
        if let Some(o) = run.as_object_mut() {
            o.insert("exhausted".into(), JsonValue::Bool(true));
            o.insert("abort_reason".into(), json_str(reason));
            o.insert("retry_queue".into(), JsonValue::Array(Vec::new()));
        }
        if let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut) {
            call_ids = inf.keys().cloned().collect();
            inf.clear();
        }
    }
    for cid in call_ids {
        rt.llm_call_to_scan.remove(&cid);
        let _ = emit_json("l1.llm.cancel", &json_obj([("call_id", json_str(&cid))]));
    }
}

fn maybe_finalize_scan(rt: &mut WorkbenchRuntime, run_key: &str) {
    let Some(run) = rt.active_scans.get_mut(run_key) else {
        return;
    };
    if run.get("finalizing").and_then(JsonValue::as_bool).unwrap_or(false) {
        return;
    }
    if let Some(o) = run.as_object_mut() {
        o.insert("finalizing".into(), JsonValue::Bool(true));
    }
    if let Some(tw) = run
        .get("deadline_op")
        .and_then(JsonValue::as_str)
        .map(String::from)
        && let Some(uid) = UniqueId::from_wire(&tw)
    {
        let _ = cancel(uid);
        rt.in_flight_ops.remove(&tw);
    }
    let plan_id = run.get("plan_id").and_then(JsonValue::as_str).unwrap_or("").to_string();
    let corpus_key = run
        .get("corpus_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("default")
        .to_string();

    let req = json_obj([
        ("action", json_str("finalize_scan")),
        ("corpus_key", json_str(&corpus_key)),
        ("plan_id", json_str(&plan_id)),
        ("rlm_readonly", JsonValue::Bool(rt.rlm_readonly)),
    ]);
    if let Ok(op_id) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([
                ("kind", json_str("scan_finalize")),
                ("run_key", json_str(run_key)),
            ]),
        );
    }
}

/// Handles terminal `record_scan_result` I/O completion so `finalize_scan` never races
/// ahead of trailing SQLite writes.
pub fn handle_scan_record_result_io(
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
    if meta.get("kind").and_then(JsonValue::as_str) != Some("scan_record_result") {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    if let Some(o) = rt
        .active_scans
        .get_mut(&run_key)
        .and_then(JsonValue::as_object_mut)
    {
        let pw = o
            .get("pending_writes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            .saturating_sub(1);
        o.insert("pending_writes".into(), json_u64(pw));
    }
    pump_scan_queue(rt, &run_key);
    rt.save();
    true
}

pub fn handle_scan_finalize_io(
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
    if meta.get("kind").and_then(JsonValue::as_str) != Some("scan_finalize") {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let Some(run) = rt.active_scans.remove(&run_key) else {
        rt.save();
        return true;
    };
    rt.active_tool_calls.retain(|c| c.op_id != run_key);

    let outcome = frame.get("outcome");
    let completed = outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        == Some("completed");
    let res = outcome.and_then(|o| o.get("res"));
    let mut is_error = false;
    let mut md = if completed {
        res.and_then(|r| r.get("markdown"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Scan complete.")
            .to_string()
    } else {
        is_error = true;
        let err = outcome
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Failed to finalize abstract scan.");
        format!("ERROR: {err}")
    };
    let abort_reason = run.get("abort_reason").and_then(JsonValue::as_str).unwrap_or("");
    if !abort_reason.is_empty() {
        is_error = true;
        md = format!("**WARNING:** {abort_reason}\n\n{md}");
    }

    let buf_id = run
        .get("results_buf_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("scan_results");
    put_scratch_buffer(buf_id, &md, "science://scan_results");

    let mut st = WorkbenchState::load();
    if let Some(summary) = res.and_then(|r| r.get("summary")) {
        sync_summary_and_reproject(&mut st, summary);
    }
    if res
        .and_then(|r| r.get("mutated"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(false)
    {
        request_panel_refresh(&mut st, rt, false, false, false);
    }

    let detached = run.get("detached").and_then(JsonValue::as_bool).unwrap_or(false);
    let tool_finished = run
        .get("tool_finished")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    rt.save();
    mark_status_dirty();

    if detached || tool_finished {
        let _ = emit_json(
            "l1.interrupts.enqueue",
            &json_obj([
                ("channel", json_str(CHANNEL_SCIENCE)),
                ("source", json_str(&run_key)),
                ("body", json_str(&md)),
                ("metadata", json_obj([])),
            ]),
        );
    } else {
        let batch_id = run.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
        let call_id = run.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
        let call_index = run.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
        emit_tool_output(batch_id, call_id, call_index, &md, is_error);
    }
    true
}

pub fn handle_scan_deadline_timer(op_id_str: &str, rt: &mut WorkbenchRuntime) -> bool {
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    if meta.get("kind").and_then(JsonValue::as_str) != Some("scan_deadline") {
        rt.in_flight_ops.insert(op_id_str.to_string(), meta);
        return false;
    }
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let Some(run) = rt.active_scans.get_mut(&run_key) else {
        rt.save();
        return true;
    };
    if run.get("tool_finished").and_then(JsonValue::as_bool).unwrap_or(false) {
        rt.save();
        return true;
    }
    let done = run.get("done").and_then(JsonValue::as_u64).unwrap_or(0);
    let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
    let batch_id = run.get("batch_id").and_then(JsonValue::as_str).unwrap_or("").to_string();
    let call_id = run.get("call_id").and_then(JsonValue::as_str).unwrap_or("").to_string();
    let call_index = run.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    if let Some(o) = run.as_object_mut() {
        o.insert("detached".into(), JsonValue::Bool(true));
        o.insert("tool_finished".into(), JsonValue::Bool(true));
    }
    rt.active_tool_calls.retain(|c| c.op_id != run_key);
    rt.save();
    emit_tool_output(
        &batch_id,
        &call_id,
        call_index,
        &format!(
            "Scan `{run_key}` is running in the background ({done}/{total} complete). Full results will arrive automatically on completion (cancel with `scan_abstracts(cancel_job=\"{run_key}\")`)."
        ),
        false,
    );
    true
}

pub fn cancel_scan_jobs(rt: &mut WorkbenchRuntime, target: &str) -> String {
    let keys: Vec<String> = if target == "all" || target == "*" {
        rt.active_scans.keys().cloned().collect()
    } else if rt.active_scans.contains_key(target) {
        vec![target.to_string()]
    } else {
        Vec::new()
    };
    if keys.is_empty() {
        return format!("No active scan matching '{target}'.");
    }
    for rk in &keys {
        cancel_inflight_llm_calls(rt, rk, "cancelled");
        if let Some(run) = rt.active_scans.remove(rk) {
            if let Some(tw) = run.get("deadline_op").and_then(JsonValue::as_str)
                && let Some(uid) = UniqueId::from_wire(tw)
            {
                let _ = cancel(uid);
                rt.in_flight_ops.remove(tw);
            }
            if let Some(pid) = run.get("plan_id").and_then(JsonValue::as_str) {
                let _ = submit_json(
                    EFFECT_SCIENCE_STORE,
                    &json_obj([
                        ("action", json_str("cancel_scan_plan")),
                        ("plan_id", json_str(pid)),
                    ]),
                );
            }
            rt.active_tool_calls.retain(|c| c.op_id != *rk);
        }
    }
    mark_status_dirty();
    format!("Cancelled {} active scan(s): {}.", keys.len(), keys.join(", "))
}

pub fn fold_status_extras(fold_env: &JsonValue, rt: &WorkbenchRuntime) -> JsonValue {
    let mut acc = fold_env
        .get("acc")
        .and_then(JsonValue::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some((rk, run)) = rt.active_scans.iter().next() {
        let done = run.get("done").and_then(JsonValue::as_u64).unwrap_or(0);
        let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
        acc.insert(
            String::from("extra_spinner_label"),
            json_str(format!("Scanning abstracts ({rk}: {done}/{total})...")),
        );
        acc.insert(String::from("extra_spinner_style"), json_str("cyan"));
    }
    JsonValue::Object(acc)
}
