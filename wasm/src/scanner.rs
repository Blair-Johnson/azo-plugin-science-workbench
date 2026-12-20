#![forbid(unsafe_code)]

//! Complete `scan_abstracts` two-phase plan -> execute orchestrator.
//!
//! - Phase 1 (Plan — `plan_id` omitted): calls `science.corpus.query` `plan_scan`, stores
//!   frozen plan in `SLICE_JOBS`, creates scratch plan buffer, returns summary + cost brackets.
//! - Phase 2 (Execute — `plan_id` supplied): resolves `profiles.scanner` via `l3.models.list`
//!   (fallback to session `l1.llm.config`), dispatches up to `max_concurrent_scanners` concurrent
//!   `l1.llm.start` calls with provider-native structured JSON-schema `extra_json.params`
//!   (stripping server tools), validates each response via `science.corpus.query`
//!   `validate_scan_output` (1 retry on transient/JSON error), trips circuit breaker at 4
//!   consecutive systemic failures with 0 successes, records usage via `l3.usage.record_child`,
//!   updates live progress scratch buffer, detaches cleanly after foreground deadline via
//!   `l1.timer.sleep`, updates `l3.frontend.status_extras` + `l3.frontend.mark_status_dirty`,
//!   supports `cancel_job`, persists extracted fields/tags via `science.corpus.cas_mutate`
//!   (`save_scan_fields`), and formats final results via `science.corpus.query`
//!   `format_scan_results`.

use std::collections::BTreeMap;

use azo_plugin_sdk::{
    JsonValue, UniqueId, cancel, emit_json, json_i64, json_obj, json_str, json_u64, next_id,
    parse_json_str, query_json, stringify_json, submit_json,
};

use crate::citations::sync_summary_and_reproject;
use crate::panels::request_panel_refresh;
use crate::state::{
    CHANNEL_SCIENCE, EFFECT_CAS_MUTATE, EFFECT_QUERY, WorkbenchJobsState, WorkbenchRuntime,
    WorkbenchState,
};

pub const SYSTEMIC_ERROR_CIRCUIT_BREAKER: u64 = 4;
pub const SCAN_FOREGROUND_DEADLINE_MS: u64 = 20_000;

const SCANNER_SYSTEM_PROMPT: &str = "You are a precise scientific abstract screening and structured extraction assistant. \
Return ONLY a valid JSON object strictly matching the requested schema, with no surrounding prose or markdown fences.";

/// Strip server-side web/search tools and inject provider-native structured JSON-schema params
/// into `LlmConfig.extra_json`.
pub fn build_scanner_llm_config(base_cfg: &JsonValue, json_schema: &JsonValue) -> JsonValue {
    let target = base_cfg.get("target").cloned().unwrap_or_else(|| {
        json_obj([
            ("provider", json_str("")),
            ("api", json_str("")),
            ("endpoint", json_str("")),
            ("model", json_str("")),
        ])
    });
    let api = target
        .get("api")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let provider = target
        .get("provider")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut extra_obj: BTreeMap<String, JsonValue> = base_cfg
        .get("extra_json")
        .and_then(JsonValue::as_str)
        .and_then(|s| parse_json_str(s).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let mut params: BTreeMap<String, JsonValue> = extra_obj
        .remove("params")
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    // Strip any configured server-side tools so single-abstract scanner calls stay pure JSON.
    for key in [
        "tools",
        "tool_choice",
        "toolConfig",
        "tool_config",
        "includeServerSideToolInvocations",
        "include_server_side_tool_invocations",
    ] {
        params.remove(key);
    }

    let strict_schema = make_strict_json_schema(json_schema);

    // Match `azo-driver-llm/src/contracts.rs:55-80` exactly (including provider fallback when `api` is empty).
    let is_anthropic = api == "anthropic"
        || api == "anthropic_messages"
        || (provider == "anthropic" && api.is_empty());
    let is_openai_responses = api == "openai_responses"
        || api == "openai"
        || api == "responses"
        || (provider == "openai" && api.is_empty());
    let is_gemini = api == "gemini"
        || api == "google_genai"
        || api == "google"
        || ((provider == "gemini" || provider == "google") && api.is_empty());

    if is_anthropic {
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
    } else if is_openai_responses {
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
    } else if is_gemini {
        let mut gen_cfg = params
            .remove("generationConfig")
            .or_else(|| params.remove("generation_config"))
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        gen_cfg.insert(
            String::from("responseMimeType"),
            json_str("application/json"),
        );
        gen_cfg.insert(String::from("responseJsonSchema"), json_schema.clone());
        params.insert(String::from("generationConfig"), JsonValue::Object(gen_cfg));
    } else {
        // openai_compat / chat completions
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

    let mut cfg_out = BTreeMap::new();
    cfg_out.insert(String::from("target"), target);
    let max_out = base_cfg
        .get("max_output_tokens")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1024)
        .min(2048);
    cfg_out.insert(String::from("max_output_tokens"), json_u64(max_out));
    cfg_out.insert(
        String::from("extra_json"),
        json_str(stringify_json(&JsonValue::Object(extra_obj))),
    );
    if let Some(auth) = base_cfg.get("auth") {
        cfg_out.insert(String::from("auth"), auth.clone());
    }
    JsonValue::Object(cfg_out)
}

/// Ensure every object schema node has `additionalProperties: false` and `required` listing all properties
/// (required by OpenAI / Anthropic strict structured outputs).
pub fn make_strict_json_schema(schema: &JsonValue) -> JsonValue {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = obj.clone();
    let is_object = out
        .get("type")
        .and_then(JsonValue::as_str)
        .is_some_and(|t| t == "object")
        || out.contains_key("properties");
    if is_object {
        out.insert(String::from("additionalProperties"), JsonValue::Bool(false));
        if let Some(JsonValue::Object(props)) = out.get("properties").cloned() {
            let mut new_props = BTreeMap::new();
            let mut req_keys = Vec::with_capacity(props.len());
            for (k, v) in props {
                req_keys.push(json_str(&k));
                new_props.insert(k, make_strict_json_schema(&v));
            }
            out.insert(String::from("properties"), JsonValue::Object(new_props));
            out.insert(String::from("required"), JsonValue::Array(req_keys));
        }
    }
    if let Some(items) = out.get("items").cloned() {
        out.insert(String::from("items"), make_strict_json_schema(&items));
    }
    JsonValue::Object(out)
}

/// Resolve the scanner `LlmConfig` from `profiles.scanner` via `l3.models.list`, falling back to
/// the active session `l1.llm.config` when `profiles.scanner` is empty.
pub fn resolve_scanner_llm_config(scanner_profile: &str) -> Result<(JsonValue, String), String> {
    let wanted = scanner_profile.trim();
    if !wanted.is_empty() {
        if let Ok(JsonValue::Array(items)) = query_json("l3.models.list", &JsonValue::Null) {
            for item in items {
                let Some(arr) = item.as_array() else { continue };
                if arr.len() < 2 {
                    continue;
                }
                let pid = arr[0].as_str().unwrap_or("");
                if pid == wanted {
                    if let Some(ok_prof) = arr[1].get("ok") {
                        let api = ok_prof
                            .get("api")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        let endpoint = ok_prof
                            .get("endpoint")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        let model = ok_prof
                            .get("model")
                            .and_then(JsonValue::as_str)
                            .unwrap_or("");
                        let mut cfg = BTreeMap::new();
                        cfg.insert(
                            String::from("target"),
                            json_obj([
                                ("provider", json_str(api)),
                                ("api", json_str(api)),
                                ("endpoint", json_str(endpoint)),
                                ("model", json_str(model)),
                            ]),
                        );
                        if let Some(m) = ok_prof.get("max_output_tokens") {
                            cfg.insert(String::from("max_output_tokens"), m.clone());
                        }
                        if let Some(t) = ok_prof.get("temperature") {
                            cfg.insert(String::from("temperature"), t.clone());
                        }
                        if let Some(e) = ok_prof.get("extra_json") {
                            cfg.insert(String::from("extra_json"), e.clone());
                        }
                        if let Some(a) = ok_prof.get("auth") {
                            cfg.insert(String::from("auth"), a.clone());
                        }
                        return Ok((JsonValue::Object(cfg), pid.to_string()));
                    }
                    let err_msg = arr[1]
                        .get("err")
                        .and_then(|e| e.get("message"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("profile resolution error");
                    return Err(format!("Scanner profile '{wanted}' failed: {err_msg}"));
                }
            }
        }
        return Err(format!(
            "Unknown scanner profile '{wanted}'. Check science_workbench.profiles.scanner in /config."
        ));
    }

    match query_json("l1.llm.config", &JsonValue::Null) {
        Ok(cfg) if cfg.as_object().is_some() => {
            let model = cfg
                .get("target")
                .and_then(|t| t.get("model"))
                .and_then(JsonValue::as_str)
                .unwrap_or("session")
                .to_string();
            Ok((cfg, model))
        }
        _ => Err(String::from(
            "Could not resolve active LLM configuration for scan_abstracts.",
        )),
    }
}

pub fn check_circuit_breaker(consecutive_failures: u64, successes: u64, last_error: &str) -> Option<String> {
    if successes == 0 && consecutive_failures >= SYSTEMIC_ERROR_CIRCUIT_BREAKER {
        Some(format!(
            "{consecutive_failures} consecutive failures with 0 successes (last error: {last_error})"
        ))
    } else {
        None
    }
}

fn finish_tool_call(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    text: &str,
    is_error: bool,
) {
    let payload = json_obj([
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
    ]);
    let _ = emit_json("l1.tools.finished", &payload);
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

/// Entry point when `scan_abstracts` tool starts.
pub fn start_scan_abstracts(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();

    // 1. Check cancel_job
    let cancel_target = args
        .get("cancel_job")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if !cancel_target.is_empty() {
        let msg = cancel_scan_jobs(&mut rt, cancel_target);
        finish_tool_call(batch_id, call_id, call_index, &msg, false);
        return;
    }

    // 2. Check plan_id -> Phase 2 (Execute)
    let plan_id = args
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if !plan_id.is_empty() {
        execute_frozen_plan(batch_id, call_id, call_index, plan_id, &st, &mut rt);
        return;
    }

    // 3. Phase 1 (Plan) -> call science.corpus.query plan_scan
    let mut plan_args = args.as_object().cloned().unwrap_or_default();
    plan_args.insert(
        String::from("rlm_readonly"),
        JsonValue::Bool(rt.rlm_readonly),
    );
    plan_args.insert(String::from("include_prompts"), JsonValue::Bool(true));

    let req = json_obj([
        ("action", json_str("plan_scan")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("config", rt.config.to_json()),
        ("args", JsonValue::Object(plan_args)),
    ]);
    match submit_json(EFFECT_QUERY, &req) {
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
            rt.active_tool_calls.push(crate::state::PendingToolCall {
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
            finish_tool_call(
                batch_id,
                call_id,
                call_index,
                "ERROR: Science Workbench corpus driver unavailable.",
                true,
            );
        }
    }
}

pub fn handle_scan_plan_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    rt.active_tool_calls.retain(|c| c.op_id != op_id_str);
    rt.save();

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
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            &format!("ERROR: scan_abstracts planning failed: {err}"),
            true,
        );
        return true;
    }

    let Some(res) = outcome.and_then(|o| o.get("res")) else {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: Empty plan_scan response.",
            true,
        );
        return true;
    };
    let is_err = res
        .get("is_error")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let text = res
        .get("text")
        .and_then(JsonValue::as_str)
        .unwrap_or("Plan generated.");
    if is_err || res.get("empty").and_then(JsonValue::as_bool).unwrap_or(false) {
        finish_tool_call(batch_id, call_id, call_index, text, is_err);
        return true;
    }

    let plan_id = res
        .get("plan_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    if !plan_id.is_empty() {
        let mut jobs = WorkbenchJobsState::load();
        jobs.scan_seq = jobs.scan_seq.saturating_add(1);
        let saved_seq = jobs.scan_seq;
        jobs.scan_plans.insert(
            plan_id.clone(),
            json_obj([
                ("plan_id", json_str(&plan_id)),
                ("saved_seq", json_u64(saved_seq)),
                ("plan", res.get("plan").cloned().unwrap_or(JsonValue::Null)),
                ("items", res.get("items").cloned().unwrap_or(JsonValue::Array(Vec::new()))),
            ]),
        );
        jobs.prune_scan_plans(16);
        jobs.save();
        if let Some(md) = res.get("plan_buffer_markdown").and_then(JsonValue::as_str)
            && !md.is_empty()
        {
            put_scratch_buffer(
                &format!("scan_plan_{plan_id}"),
                md,
                &format!("science://scan_plan/{plan_id}"),
            );
        }
    }

    finish_tool_call(batch_id, call_id, call_index, text, false);
    true
}

fn execute_frozen_plan(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    plan_id: &str,
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
) {
    let mut jobs = WorkbenchJobsState::load();
    let Some(stored) = jobs.scan_plans.remove(plan_id) else {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            &format!(
                "ERROR: Unknown or expired plan_id '{plan_id}'. Run scan_abstracts without plan_id to create a new plan."
            ),
            true,
        );
        return;
    };

    let (base_llm_cfg, scanner_profile_label) =
        match resolve_scanner_llm_config(&rt.config.profile_scanner) {
            Ok(v) => v,
            Err(e) => {
                // Restore plan if profile resolution failed so the user can fix /config and retry.
                jobs.scan_plans.insert(plan_id.to_string(), stored);
                jobs.save();
                finish_tool_call(
                    batch_id,
                    call_id,
                    call_index,
                    &format!("ERROR: {e}"),
                    true,
                );
                return;
            }
        };

    let plan = stored.get("plan").cloned().unwrap_or(JsonValue::Null);
    let items = stored
        .get("items")
        .and_then(JsonValue::as_array)
        .cloned()
        .unwrap_or_default();
    if items.is_empty() {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: Frozen scan plan has 0 items.",
            true,
        );
        return;
    }

    let json_schema = plan
        .get("json_schema")
        .cloned()
        .unwrap_or_else(|| json_obj([("type", json_str("object"))]));
    let llm_cfg = build_scanner_llm_config(&base_llm_cfg, &json_schema);

    jobs.scan_seq = jobs.scan_seq.saturating_add(1);
    let run_key = format!("scan_abstracts_{}", jobs.scan_seq);
    jobs.save();

    let progress_buf_id = format!("scan_progress_{}", jobs.scan_seq);
    let results_buf_id = format!("scan_results_{}", jobs.scan_seq);

    // Arm foreground detach timer
    let timer_op_wire = submit_json("l1.timer.sleep", &json_u64(SCAN_FOREGROUND_DEADLINE_MS))
        .ok()
        .map(|id| id.to_wire());
    if let Some(ref tid) = timer_op_wire {
        rt.in_flight_ops.insert(
            tid.clone(),
            json_obj([
                ("kind", json_str("scan_deadline")),
                ("run_key", json_str(&run_key)),
            ]),
        );
    }

    let total = items.len() as u64;
    let run_obj = json_obj([
        ("run_key", json_str(&run_key)),
        ("plan_id", json_str(plan_id)),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("plan", plan),
        ("json_schema", json_schema),
        ("llm_cfg", llm_cfg),
        ("scanner_profile", json_str(&scanner_profile_label)),
        ("queue", JsonValue::Array(items)),
        ("in_flight", json_obj([])),
        ("attempts", json_obj([])),
        ("results", JsonValue::Array(Vec::new())),
        ("errors", JsonValue::Array(Vec::new())),
        ("total", json_u64(total)),
        ("successes", json_u64(0)),
        ("consecutive_failures", json_u64(0)),
        ("circuit_broken_reason", json_str("")),
        ("cancelled", JsonValue::Bool(false)),
        ("detached", JsonValue::Bool(false)),
        ("progress_buf_id", json_str(&progress_buf_id)),
        ("results_buf_id", json_str(&results_buf_id)),
        ("batch_id", json_str(batch_id)),
        ("call_id", json_str(call_id)),
        ("call_index", json_u64(call_index as u64)),
        (
            "timer_op_id",
            timer_op_wire.clone().map(json_str).unwrap_or(JsonValue::Null),
        ),
    ]);

    rt.active_scans.insert(run_key.clone(), run_obj);
    rt.active_tool_calls.push(crate::state::PendingToolCall {
        batch_id: batch_id.to_string(),
        call_id: call_id.to_string(),
        call_index,
        tool_name: String::from("scan_abstracts"),
        op_id: run_key.clone(),
        extra: JsonValue::Null,
    });
    update_progress_buffer(rt, &run_key, "running");
    pump_scan_queue(rt, &run_key);
    rt.save();
    mark_status_dirty();
}

fn pump_scan_queue(rt: &mut WorkbenchRuntime, run_key: &str) {
    let max_conc = rt.config.max_concurrent_scanners.clamp(1, 64) as usize;
    loop {
        let Some(run) = rt.active_scans.get_mut(run_key) else {
            return;
        };
        if run.get("cancelled").and_then(JsonValue::as_bool).unwrap_or(false) {
            return;
        }
        let in_flight_len = run
            .get("in_flight")
            .and_then(JsonValue::as_object)
            .map(BTreeMap::len)
            .unwrap_or(0);
        if in_flight_len >= max_conc {
            return;
        }
        let next_item = run
            .get_mut("queue")
            .and_then(JsonValue::as_array_mut)
            .and_then(|q| if q.is_empty() { None } else { Some(q.remove(0)) });
        let Some(item) = next_item else {
            return;
        };
        let llm_cfg = run.get("llm_cfg").cloned().unwrap_or(JsonValue::Null);
        let sid = item
            .get("source_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let user_prompt = item
            .get("user_prompt")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let Ok(llm_call_uid) = next_id() else {
            return;
        };
        let llm_call_wire = llm_call_uid.to_wire();

        let attempt = run
            .get("attempts")
            .and_then(|a| a.get(&sid))
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            + 1;
        if let Some(att_map) = run.get_mut("attempts").and_then(JsonValue::as_object_mut) {
            att_map.insert(sid.clone(), json_u64(attempt));
        }
        if let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut) {
            inf.insert(llm_call_wire.clone(), item.clone());
        }
        rt.llm_call_to_scan.insert(
            llm_call_wire.clone(),
            JsonValue::Array(vec![json_str(run_key), json_str(&sid)]),
        );

        let llm_start = json_obj([
            ("call_id", json_str(&llm_call_wire)),
            ("base_head", JsonValue::Null),
            (
                "request",
                json_obj([
                    ("config", llm_cfg),
                    (
                        "prompt",
                        json_obj([
                            (
                                "prefix",
                                JsonValue::Array(vec![json_obj([
                                    ("id", json_str("science.scanner.system")),
                                    ("placement", json_str("prefix")),
                                    ("priority", json_i64(0)),
                                    ("cache_hint", json_str("stable")),
                                    (
                                        "content",
                                        json_obj([
                                            ("kind", json_str("text")),
                                            ("text", json_str(SCANNER_SYSTEM_PROMPT)),
                                        ]),
                                    ),
                                ])]),
                            ),
                            (
                                "messages",
                                JsonValue::Array(vec![json_obj([
                                    ("entry_id", JsonValue::Null),
                                    (
                                        "message",
                                        json_obj([
                                            ("role", json_str("user")),
                                            (
                                                "parts",
                                                JsonValue::Array(vec![json_obj([
                                                    ("kind", json_str("text")),
                                                    ("text", json_str(user_prompt)),
                                                ])]),
                                            ),
                                        ]),
                                    ),
                                ])]),
                            ),
                            ("suffix", JsonValue::Array(Vec::new())),
                        ]),
                    ),
                    ("tools", JsonValue::Array(Vec::new())),
                ]),
            ),
        ]);
        let _ = emit_json("l1.llm.start", &llm_start);
    }
}

/// Handle `l1.llm.finished` for an in-flight scanner call. Returns `true` if owned by scanner.
pub fn handle_llm_finished(payload: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    let call_id = payload
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let Some(mapping) = rt.llm_call_to_scan.remove(call_id) else {
        return false;
    };
    let arr = mapping.as_array().cloned().unwrap_or_default();
    let run_key = arr.first().and_then(JsonValue::as_str).unwrap_or("").to_string();
    let sid = arr.get(1).and_then(JsonValue::as_str).unwrap_or("").to_string();

    let Some(run) = rt.active_scans.get_mut(&run_key) else {
        rt.save();
        return true;
    };
    let item = run
        .get_mut("in_flight")
        .and_then(JsonValue::as_object_mut)
        .and_then(|m| m.remove(call_id))
        .unwrap_or(JsonValue::Null);
    let llm_target = run
        .get("llm_cfg")
        .and_then(|c| c.get("target"))
        .cloned()
        .unwrap_or(JsonValue::Null);
    let json_schema = run.get("json_schema").cloned().unwrap_or(JsonValue::Null);

    let outcome = payload.get("outcome");
    let kind = outcome
        .and_then(|o| o.get("kind"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let mut extracted_text: Option<String> = None;
    let mut err_msg: Option<String> = None;

    if kind == "completed" {
        if let Some(resp_ok) = outcome.and_then(|o| o.get("response")).and_then(|r| r.get("ok")) {
            // Record child usage
            if let Some(usage) = resp_ok
                .get("assistant")
                .and_then(|a| a.get("usage"))
                .cloned()
            {
                let _ = emit_json(
                    "l3.usage.record_child",
                    &json_obj([
                        ("kind", json_str("science_scanner")),
                        ("child_session_id", json_str(&run_key)),
                        ("target", llm_target),
                        ("usage", usage),
                        ("llm_calls", json_u64(1)),
                        ("jobs", json_u64(0)),
                    ]),
                );
            }
            let parts = resp_ok
                .get("parts")
                .and_then(JsonValue::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut text = String::new();
            for p in parts {
                if p.get("kind").and_then(JsonValue::as_str) == Some("text")
                    && let Some(t) = p.get("text").and_then(JsonValue::as_str)
                {
                    text.push_str(t);
                }
            }
            extracted_text = Some(text);
        } else if let Some(resp_err) = outcome
            .and_then(|o| o.get("response"))
            .and_then(|r| r.get("err"))
        {
            err_msg = Some(
                resp_err
                    .get("message")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("LLM request failed")
                    .to_string(),
            );
        }
    } else if kind == "cancelled" {
        maybe_finalize_scan(rt, &run_key);
        rt.save();
        return true;
    } else {
        err_msg = Some(
            outcome
                .and_then(|o| o.get("error"))
                .and_then(JsonValue::as_str)
                .unwrap_or("LLM call failed")
                .to_string(),
        );
    }

    if let Some(raw_text) = extracted_text {
        // Validate structured output via IPC driver `validate_scan_output`
        let req = json_obj([
            ("action", json_str("validate_scan_output")),
            (
                "args",
                json_obj([
                    ("raw_text", json_str(raw_text)),
                    ("json_schema", json_schema),
                ]),
            ),
        ]);
        if let Ok(op_id) = submit_json(EFFECT_QUERY, &req) {
            let op_wire = op_id.to_wire();
            // Track validation as an in-flight item on the run so finalize waits for it
            if let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut) {
                inf.insert(format!("val:{op_wire}"), item.clone());
            }
            rt.in_flight_ops.insert(
                op_wire,
                json_obj([
                    ("kind", json_str("scan_validate")),
                    ("run_key", json_str(&run_key)),
                    ("source_id", json_str(&sid)),
                    ("item", item),
                ]),
            );
            rt.save();
            return true;
        }
    }

    record_scan_item_failure(rt, &run_key, &sid, item, &err_msg.unwrap_or_else(|| String::from("Unknown error")));
    true
}

pub fn handle_scan_validate_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    let run_key = meta.get("run_key").and_then(JsonValue::as_str).unwrap_or("").to_string();
    let sid = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("").to_string();
    let item = meta.get("item").cloned().unwrap_or(JsonValue::Null);

    if let Some(run) = rt.active_scans.get_mut(&run_key)
        && let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut)
    {
        inf.remove(&format!("val:{op_id_str}"));
    }

    let res = frame.get("outcome").and_then(|o| o.get("res"));
    let valid = res
        .and_then(|r| r.get("valid"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    if valid {
        let data = res
            .and_then(|r| r.get("data"))
            .cloned()
            .unwrap_or_else(|| json_obj([]));
        if let Some(run) = rt.active_scans.get_mut(&run_key) {
            if let Some(results) = run.get_mut("results").and_then(JsonValue::as_array_mut) {
                results.push(json_obj([
                    ("source_id", json_str(&sid)),
                    (
                        "title",
                        json_str(item.get("title").and_then(JsonValue::as_str).unwrap_or("")),
                    ),
                    ("year", item.get("year").cloned().unwrap_or(JsonValue::Null)),
                    (
                        "citations",
                        item.get("citations").cloned().unwrap_or(JsonValue::Null),
                    ),
                    ("data", data),
                ]));
            }
            let succ = run.get("successes").and_then(JsonValue::as_u64).unwrap_or(0) + 1;
            if let Some(o) = run.as_object_mut() {
                o.insert("successes".into(), json_u64(succ));
                o.insert("consecutive_failures".into(), json_u64(0));
            }
        }
        update_progress_buffer(rt, &run_key, "running");
        pump_scan_queue(rt, &run_key);
        maybe_finalize_scan(rt, &run_key);
        rt.save();
        mark_status_dirty();
        return true;
    }

    let err = res
        .and_then(|r| r.get("error"))
        .and_then(JsonValue::as_str)
        .unwrap_or("Schema validation failed");
    record_scan_item_failure(rt, &run_key, &sid, item, err);
    true
}

fn record_scan_item_failure(
    rt: &mut WorkbenchRuntime,
    run_key: &str,
    sid: &str,
    item: JsonValue,
    error_msg: &str,
) {
    let mut should_cancel_rest = false;
    if let Some(run) = rt.active_scans.get_mut(run_key) {
        let succ = run.get("successes").and_then(JsonValue::as_u64).unwrap_or(0);
        let cf = run
            .get("consecutive_failures")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            + 1;
        let attempt = run
            .get("attempts")
            .and_then(|a| a.get(sid))
            .and_then(JsonValue::as_u64)
            .unwrap_or(1);

        if let Some(o) = run.as_object_mut() {
            o.insert("consecutive_failures".into(), json_u64(cf));
        }

        if let Some(reason) = check_circuit_breaker(cf, succ, error_msg) {
            if let Some(errs) = run.get_mut("errors").and_then(JsonValue::as_array_mut) {
                errs.push(json_obj([
                    ("source_id", json_str(sid)),
                    ("error", json_str(error_msg)),
                ]));
            }
            if let Some(o) = run.as_object_mut() {
                o.insert("circuit_broken_reason".into(), json_str(&reason));
            }
            if let Some(q) = run.get_mut("queue").and_then(JsonValue::as_array_mut) {
                q.clear();
            }
            should_cancel_rest = true;
        } else if attempt < 2 {
            // Retry once on transient error / malformed JSON
            if let Some(q) = run.get_mut("queue").and_then(JsonValue::as_array_mut) {
                q.push(item);
            }
        } else if let Some(errs) = run.get_mut("errors").and_then(JsonValue::as_array_mut) {
            errs.push(json_obj([
                ("source_id", json_str(sid)),
                ("error", json_str(error_msg)),
            ]));
        }
    }

    if should_cancel_rest {
        cancel_inflight_llm_calls(rt, run_key, "scanner circuit breaker triggered");
    }
    update_progress_buffer(rt, run_key, "running");
    pump_scan_queue(rt, run_key);
    maybe_finalize_scan(rt, run_key);
    rt.save();
    mark_status_dirty();
}

fn cancel_inflight_llm_calls(rt: &mut WorkbenchRuntime, run_key: &str, reason: &str) {
    let call_ids: Vec<String> = rt
        .llm_call_to_scan
        .iter()
        .filter(|(_, v)| {
            v.as_array()
                .and_then(|a| a.first())
                .and_then(JsonValue::as_str)
                == Some(run_key)
        })
        .map(|(k, _)| k.clone())
        .collect();
    for cid in &call_ids {
        rt.llm_call_to_scan.remove(cid);
        let _ = emit_json(
            "l1.llm.cancel",
            &json_obj([("call_id", json_str(cid)), ("reason", json_str(reason))]),
        );
    }

    // `l1.llm.cancel` does not emit `l1.llm.finished`, so remove cancelled calls AND cancel
    // any in-flight `val:<op_wire>` validation queries immediately so `maybe_finalize_scan` unblocks.
    let mut val_ops_to_cancel: Vec<String> = Vec::new();
    if let Some(run) = rt.active_scans.get_mut(run_key)
        && let Some(inf) = run.get_mut("in_flight").and_then(JsonValue::as_object_mut)
    {
        for cid in &call_ids {
            inf.remove(cid);
        }
        let val_keys: Vec<String> = inf
            .keys()
            .filter(|k| k.starts_with("val:"))
            .cloned()
            .collect();
        for vk in val_keys {
            inf.remove(&vk);
            if let Some(op_wire) = vk.strip_prefix("val:") {
                val_ops_to_cancel.push(op_wire.to_string());
            }
        }
    }
    for op_wire in val_ops_to_cancel {
        rt.in_flight_ops.remove(&op_wire);
        if let Some(uid) = UniqueId::from_wire(&op_wire) {
            let _ = cancel(uid);
        }
    }
}

fn deliver_scan_terminal_output(
    run_key: &str,
    run: &JsonValue,
    text: &str,
    is_error: bool,
) {
    let detached = run
        .get("detached")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let tool_finished = run
        .get("tool_finished")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    if detached {
        let _ = emit_json(
            "l1.interrupts.enqueue",
            &json_obj([
                ("channel", json_str(CHANNEL_SCIENCE)),
                ("source", json_str(run_key)),
                (
                    "body",
                    json_str(format!("[scan_abstracts | {run_key}]\n{text}")),
                ),
                ("metadata", json_obj([])),
            ]),
        );
    } else if !tool_finished {
        let batch_id = run.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
        let call_id = run.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
        let call_index = run.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
        finish_tool_call(batch_id, call_id, call_index, text, is_error);
    }
}

fn build_scan_save_payload(run: &JsonValue) -> Option<JsonValue> {
    let plan = run.get("plan").unwrap_or(&JsonValue::Null);
    let save_fields = plan
        .get("save_fields")
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);
    let tag_matches = plan
        .get("tag_matches")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let filter_field = plan
        .get("filter_field")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let field_prefix = plan
        .get("field_prefix")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();

    let results = run
        .get("results")
        .and_then(JsonValue::as_array)
        .cloned()
        .unwrap_or_default();

    let mut fields_by_source = BTreeMap::new();
    let mut matched_ids = Vec::new();
    for entry in &results {
        let sid = entry
            .get("source_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .trim();
        if sid.is_empty() {
            continue;
        }
        if let Some(data) = entry.get("data")
            && data.as_object().is_some_and(|m| !m.is_empty())
        {
            if save_fields {
                fields_by_source.insert(sid.to_string(), data.clone());
            }
            if !filter_field.is_empty()
                && matches!(data.get(filter_field), Some(JsonValue::Bool(true)))
            {
                matched_ids.push(json_str(sid));
            }
        }
    }

    let has_fields = save_fields && !fields_by_source.is_empty();
    let has_tags = !tag_matches.is_empty() && !matched_ids.is_empty();
    if !has_fields && !has_tags {
        return None;
    }

    let mut mut_payload = BTreeMap::new();
    if has_fields {
        mut_payload.insert(
            "fields_by_source".into(),
            JsonValue::Object(fields_by_source),
        );
        if !field_prefix.is_empty() {
            mut_payload.insert("field_prefix".into(), json_str(field_prefix));
        }
    }
    if has_tags {
        mut_payload.insert("source_ids".into(), JsonValue::Array(matched_ids));
        mut_payload.insert(
            "add_tags".into(),
            JsonValue::Array(vec![json_str(tag_matches)]),
        );
    }
    Some(JsonValue::Object(mut_payload))
}

fn submit_format_scan_results(
    rt: &mut WorkbenchRuntime,
    run_key: &str,
    tagged_ids: Vec<JsonValue>,
    fields_saved_ids: Vec<JsonValue>,
    tag_error: &str,
) {
    let Some(run) = rt.active_scans.get(run_key).cloned() else {
        return;
    };
    let plan = run.get("plan").cloned().unwrap_or(JsonValue::Null);
    let results = run
        .get("results")
        .cloned()
        .unwrap_or_else(|| JsonValue::Array(Vec::new()));
    let errors = run
        .get("errors")
        .cloned()
        .unwrap_or_else(|| JsonValue::Array(Vec::new()));
    let results_buf_id = run
        .get("results_buf_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();

    let fmt_args = json_obj([
        (
            "plan_id",
            json_str(run.get("plan_id").and_then(JsonValue::as_str).unwrap_or("")),
        ),
        (
            "prompt",
            json_str(plan.get("prompt").and_then(JsonValue::as_str).unwrap_or("")),
        ),
        (
            "json_schema",
            run.get("json_schema").cloned().unwrap_or(JsonValue::Null),
        ),
        ("results", results),
        ("errors", errors),
        (
            "skipped_no_abstract",
            plan.get("skipped_no_abstract")
                .cloned()
                .unwrap_or_else(|| JsonValue::Array(Vec::new())),
        ),
        (
            "filter_field",
            json_str(
                plan.get("filter_field")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
        ),
        (
            "tag_matches",
            json_str(
                plan.get("tag_matches")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
        ),
        ("tagged_ids", JsonValue::Array(tagged_ids)),
        ("fields_saved_ids", JsonValue::Array(fields_saved_ids)),
        (
            "field_prefix",
            json_str(
                plan.get("field_prefix")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
        ),
        ("tag_error", json_str(tag_error)),
        (
            "sort_by",
            json_str(plan.get("sort_by").and_then(JsonValue::as_str).unwrap_or("")),
        ),
        (
            "group_by",
            json_str(plan.get("group_by").and_then(JsonValue::as_str).unwrap_or("")),
        ),
        (
            "scanner_profile",
            json_str(
                run.get("scanner_profile")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
        ),
        (
            "planned_count",
            json_u64(run.get("total").and_then(JsonValue::as_u64).unwrap_or(0)),
        ),
        ("results_buffer_id", json_str(&results_buf_id)),
        (
            "circuit_broken_reason",
            json_str(
                run.get("circuit_broken_reason")
                    .and_then(JsonValue::as_str)
                    .unwrap_or(""),
            ),
        ),
    ]);

    let req = json_obj([
        ("action", json_str("format_scan_results")),
        (
            "corpus_key",
            json_str(
                run.get("corpus_key")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("default"),
            ),
        ),
        ("args", fmt_args),
    ]);
    match submit_json(EFFECT_QUERY, &req) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([
                    ("kind", json_str("scan_format")),
                    ("run_key", json_str(run_key)),
                ]),
            );
        }
        Err(e) => {
            rt.active_scans.remove(run_key);
            rt.active_tool_calls.retain(|c| c.op_id != run_key);
            mark_status_dirty();
            deliver_scan_terminal_output(
                run_key,
                &run,
                &format!("ERROR: Failed to format scan_abstracts results: {e}"),
                true,
            );
        }
    }
}

fn maybe_finalize_scan(rt: &mut WorkbenchRuntime, run_key: &str) {
    let can_finalize = rt.active_scans.get(run_key).is_some_and(|run| {
        if run
            .get("finalizing")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false)
        {
            return false;
        }
        let q_empty = run
            .get("queue")
            .and_then(JsonValue::as_array)
            .is_none_or(Vec::is_empty);
        let inf_empty = run
            .get("in_flight")
            .and_then(JsonValue::as_object)
            .is_none_or(BTreeMap::is_empty);
        q_empty && inf_empty
    });
    if !can_finalize {
        return;
    }

    if let Some(run_mut) = rt.active_scans.get_mut(run_key)
        && let Some(o) = run_mut.as_object_mut()
    {
        o.insert("finalizing".into(), JsonValue::Bool(true));
    }

    let Some(run) = rt.active_scans.get(run_key).cloned() else {
        return;
    };
    if let Some(tid) = run.get("timer_op_id").and_then(JsonValue::as_str)
        && let Some(uid) = UniqueId::from_wire(tid)
    {
        let _ = cancel(uid);
        rt.in_flight_ops.remove(tid);
    }

    // Persist extracted fields & optional tags onto CAS BEFORE formatting results so
    // `tagged_ids` / `fields_saved_ids` / `tag_error` appear accurately in the summary.
    if !rt.rlm_readonly
        && let Some(mut_payload) = build_scan_save_payload(&run)
    {
        let corpus_key = run
            .get("corpus_key")
            .and_then(JsonValue::as_str)
            .unwrap_or("default");
        match submit_json(
            EFFECT_CAS_MUTATE,
            &json_obj([
                ("corpus_key", json_str(corpus_key)),
                ("op", json_str("save_scan_fields")),
                ("payload", mut_payload),
            ]),
        ) {
            Ok(mut_op) => {
                rt.in_flight_ops.insert(
                    mut_op.to_wire(),
                    json_obj([
                        ("kind", json_str("scan_save_fields")),
                        ("run_key", json_str(run_key)),
                    ]),
                );
                return;
            }
            Err(e) => {
                submit_format_scan_results(
                    rt,
                    run_key,
                    Vec::new(),
                    Vec::new(),
                    &format!("Failed to persist scan fields/tags: {e}"),
                );
                return;
            }
        }
    }

    submit_format_scan_results(rt, run_key, Vec::new(), Vec::new(), "");
}

pub fn handle_scan_save_fields_io(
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
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let op_status = frame
        .get("outcome")
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));

    let mut tagged_ids = Vec::new();
    let mut fields_saved_ids = Vec::new();
    let mut tag_error = String::new();

    if op_status == "completed"
        && let Some(r) = res
    {
        if let Some(summary) = r.get("summary") {
            let mut st = WorkbenchState::load();
            sync_summary_and_reproject(&mut st, summary);
            request_panel_refresh(&mut st, rt, false, false, false);
        }
        if r.get("is_error").and_then(JsonValue::as_bool).unwrap_or(false) {
            tag_error = r
                .get("result_text")
                .and_then(JsonValue::as_str)
                .unwrap_or("Failed to persist scan fields/tags.")
                .to_string();
        }
        if let Some(extra) = r.get("extra") {
            if let Some(arr) = extra.get("tagged_ids").and_then(JsonValue::as_array) {
                tagged_ids = arr.clone();
            }
            if let Some(arr) = extra.get("fields_saved_ids").and_then(JsonValue::as_array) {
                fields_saved_ids = arr.clone();
            }
        }
    } else {
        tag_error = frame
            .get("outcome")
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Failed to persist scan fields/tags.")
            .to_string();
    }

    if !run_key.is_empty() && rt.active_scans.contains_key(&run_key) {
        submit_format_scan_results(rt, &run_key, tagged_ids, fields_saved_ids, &tag_error);
    }
    rt.save();
    true
}

pub fn handle_scan_format_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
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

    let op_status = frame
        .get("outcome")
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));

    let (text, is_error) = if op_status != "completed" {
        let err = frame
            .get("outcome")
            .and_then(|o| o.get("error"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Scan result formatting failed.");
        (format!("ERROR: {err}"), true)
    } else {
        let res_err = res
            .and_then(|r| r.get("is_error"))
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let txt = res
            .and_then(|r| r.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap_or("Scan completed.")
            .to_string();
        (txt, res_err)
    };

    let md = res
        .and_then(|r| r.get("results_buffer_markdown"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let results_buf_id = run
        .get("results_buf_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("scan_results");
    if !md.is_empty() {
        put_scratch_buffer(
            results_buf_id,
            md,
            &format!("science://scan_results/{run_key}"),
        );
    }

    rt.save();
    mark_status_dirty();
    deliver_scan_terminal_output(&run_key, &run, &text, is_error);
    true
}

/// Handle foreground deadline timer -> detach scan cleanly into background.
pub fn handle_scan_deadline_timer(op_id_str: &str, rt: &mut WorkbenchRuntime) -> bool {
    let Some(meta) = rt.in_flight_ops.remove(op_id_str) else {
        return false;
    };
    let run_key = meta
        .get("run_key")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let Some(run) = rt.active_scans.get_mut(&run_key) else {
        rt.save();
        return true;
    };
    if run.get("detached").and_then(JsonValue::as_bool).unwrap_or(false) {
        rt.save();
        return true;
    }
    let batch_id = run
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let call_id = run
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let call_index = run
        .get("call_index")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0) as usize;
    let progress_buf_id = run
        .get("progress_buf_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();
    let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
    let done = run
        .get("results")
        .and_then(JsonValue::as_array)
        .map(Vec::len)
        .unwrap_or(0)
        + run
            .get("errors")
            .and_then(JsonValue::as_array)
            .map(Vec::len)
            .unwrap_or(0);

    if let Some(o) = run.as_object_mut() {
        o.insert("detached".into(), JsonValue::Bool(true));
        o.insert("timer_op_id".into(), JsonValue::Null);
    }
    rt.active_tool_calls.retain(|c| c.op_id != run_key);
    rt.save();
    mark_status_dirty();

    finish_tool_call(
        &batch_id,
        &call_id,
        call_index,
        &format!(
            "scan_abstracts running in background (auto-notifies on completion) | job_id={run_key} | progress={done}/{total} | progress_buffer={progress_buf_id}. Cancel anytime with scan_abstracts(cancel_job=\"{run_key}\")."
        ),
        false,
    );
    true
}

pub fn cancel_scan_jobs(rt: &mut WorkbenchRuntime, target: &str) -> String {
    let keys: Vec<String> = rt
        .active_scans
        .iter()
        .filter(|(k, v)| {
            target == "all"
                || k.as_str() == target
                || v.get("plan_id").and_then(JsonValue::as_str) == Some(target)
        })
        .map(|(k, _)| k.clone())
        .collect();
    if keys.is_empty() {
        return format!("No active scan_abstracts job matching '{target}'.");
    }
    for rk in &keys {
        if let Some(run) = rt.active_scans.get_mut(rk) {
            if let Some(o) = run.as_object_mut() {
                o.insert("cancelled".into(), JsonValue::Bool(true));
            }
            if let Some(q) = run.get_mut("queue").and_then(JsonValue::as_array_mut) {
                q.clear();
            }
        }
        cancel_inflight_llm_calls(rt, rk, "cancelled by user/agent");
        maybe_finalize_scan(rt, rk);
    }
    rt.save();
    mark_status_dirty();
    format!("Cancelled scan job(s): {}. Partial results preserved.", keys.join(", "))
}

fn update_progress_buffer(rt: &WorkbenchRuntime, run_key: &str, status: &str) {
    let Some(run) = rt.active_scans.get(run_key) else {
        return;
    };
    let buf_id = run
        .get("progress_buf_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if buf_id.is_empty() {
        return;
    }
    let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
    let ok_n = run
        .get("results")
        .and_then(JsonValue::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let err_n = run
        .get("errors")
        .and_then(JsonValue::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let inf_n = run
        .get("in_flight")
        .and_then(JsonValue::as_object)
        .map(BTreeMap::len)
        .unwrap_or(0);
    let queued_n = run
        .get("queue")
        .and_then(JsonValue::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let body = format!(
        "# scan_abstracts Progress ({run_key})\n\
         status: {status}\n\
         completed: {ok_n}/{total} (errors: {err_n}, in_flight: {inf_n}, queued: {queued_n})\n"
    );
    put_scratch_buffer(buf_id, &body, &format!("science://scan_progress/{run_key}"));
}

/// Contribute live scan spinner text to `l3.frontend.status_extras`.
pub fn fold_status_extras(fold_env: &JsonValue, rt: &WorkbenchRuntime) -> JsonValue {
    let mut acc = fold_env
        .get("acc")
        .and_then(JsonValue::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some((run_key, run)) = rt.active_scans.iter().next() {
        let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
        let done = run
            .get("results")
            .and_then(JsonValue::as_array)
            .map(Vec::len)
            .unwrap_or(0)
            + run
                .get("errors")
                .and_then(JsonValue::as_array)
                .map(Vec::len)
                .unwrap_or(0);
        acc.insert(
            String::from("extra_spinner_label"),
            json_str(format!("Scanning abstracts ({run_key}: {done}/{total})...")),
        );
        acc.insert(String::from("extra_spinner_style"), json_str("cyan"));
    }
    JsonValue::Object(acc)
}
