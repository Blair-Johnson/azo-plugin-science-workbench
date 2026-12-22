#![forbid(unsafe_code)]

//! Visible worker orchestration for Science Workbench, backed by
//! [`azo_plugin_sdk::sessions::ManagedSessionLedger`]:
//! - `verify_source`: tree-scoped `science.corpus.verifier_pool` FIFO queue (`queued_verifiers`) +
//!   `science-verifier` child via `ManagedSessionLedger<WorkerMeta>` (`ms.session.run`)
//! - `ask_source`: `science-reader` child via `ManagedSessionLedger<WorkerMeta>` (`fresh` or
//!   `restore` when SHA-256/`buffer_kind` unchanged), untruncated report delivery via
//!   `l1.interrupts.format_channel` (`"science_reader_report"`)
//! - Interactive reader (`a` key): stateless `azo_plugin_sdk::sessions::spawn_detached`
//!   (`ms.session.spawn`) + `l3.frontend.set_attach`
//! - `l2.session_control` (`collect_sessions` / `cancel_session`), `l1.interrupts.active_sources`,
//!   `l1.context.working_set`, `l1.session.required_reload_tags` (for non-op `queued_verifiers`),
//!   and lifecycle reconciliation (`SessionStarted`, `PipelineReloaded`, `SessionStopping`,
//!   `OpTerminalFaulted`).

use std::collections::BTreeMap;

use azo_plugin_sdk::{
    CONTROL_STOP, JsonValue, UniqueId, cancel, emit_json, json_i64, json_obj, json_str, json_u64,
    parse_json_str, session_id,
    sessions::{
        ControllableMeta, MSG_ID_CANCEL_SESSION_OUTCOME, ManagedEvent, ManagedRun, Persistence,
        RunStatus, SessionInit, StartRunSpec, TerminalOutcome, WireEnvelope, spawn_detached,
    },
    stringify_json,
    subagent::{
        ChildContract, ChildResult, FinishLifecycle, PARAM_KEY_SUBAGENT_CONTRACT,
        WIRE_KIND_SUBAGENT_START, encode_start_payload, record_child_usage_with_completion,
    },
    submit_json,
};

use crate::citations::sync_summary_and_reproject;
use crate::panels::{emit_panel_notice_with_severity, request_panel_refresh};
use crate::prompts::format_local_tools_guidance;
use crate::state::{
    CHANNEL_READER_REPORT, CHANNEL_SCIENCE, DIRECT_LAUNCH_INLINE_BYTES, EFFECT_SCIENCE_STORE,
    LastReaderRecord, MODE_READER, MODE_VERIFIER, PARAM_READER_SOURCE, PendingToolCall,
    QueuedVerifierJob, WorkbenchJobsState, WorkbenchRuntime, WorkbenchState, WorkerMeta,
    current_session_cwd, sha256_hex,
};

pub const VERIFIER_DRAIN_POLL_MS: u64 = 1_000;

fn effective_root_sid(rt: &WorkbenchRuntime, st: &WorkbenchState) -> String {
    if !rt.root_session_id.trim().is_empty() {
        return rt.root_session_id.trim().to_string();
    }
    let (_parent_sid, resolved_root) = crate::tools::resolve_reader_parent_and_root_sids();
    if !resolved_root.trim().is_empty() {
        return resolved_root.trim().to_string();
    }
    if let Some(sid) = session_id()
        && !sid.trim().is_empty()
    {
        return sid;
    }
    st.effective_corpus_key()
}

fn allocate_job_id(prefix: &str, st: &mut WorkbenchState) -> String {
    st.job_seq = st.job_seq.saturating_add(1);
    let own = session_id().unwrap_or_else(|| String::from("s"));
    let digest = sha256_hex(format!("{own}:{prefix}:{}", st.job_seq).as_bytes());
    format!("{prefix}_{:03}_{}", st.job_seq, &digest[..8])
}

fn worker_session_id(prefix: &str, job_id: &str, source_id: &str) -> String {
    let own = session_id().unwrap_or_else(|| String::from("s"));
    let digest = sha256_hex(format!("{own}:{prefix}:{job_id}:{source_id}").as_bytes());
    format!("{prefix}_{}", &digest[..10])
}

fn finish_tool_call(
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

// --- Prompt Builders ---

pub fn build_verifier_prompt(src: &JsonValue, notes: &str, local_tools_block: &str) -> String {
    let sid = src.get("id").and_then(JsonValue::as_str).unwrap_or("src");
    let title = src
        .get("title")
        .and_then(JsonValue::as_str)
        .unwrap_or("(missing)");
    let authors = src
        .get("authors")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(missing)");
    let year = src
        .get("year")
        .and_then(JsonValue::as_i64)
        .map(|y| y.to_string())
        .unwrap_or_else(|| String::from("(missing)"));
    let venue = src
        .get("venue")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(missing)");
    let doi = src
        .get("doi")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(missing)");
    let url = src
        .get("url")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(missing)");
    let local_path = src
        .get("local_path")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(none)");
    let vstatus = src
        .get("verification_status")
        .and_then(JsonValue::as_str)
        .unwrap_or("unverified");
    let access_tier = src
        .get("access_tier")
        .and_then(JsonValue::as_str)
        .unwrap_or("none");

    let mut meta_lines = vec![
        format!("- **Source ID:** `{sid}`"),
        format!("- **Title:** {title}"),
        format!("- **Authors:** {authors}"),
        format!("- **Year:** {year}"),
        format!("- **Venue:** {venue}"),
        format!("- **DOI:** {doi}"),
        format!("- **URL:** {url}"),
        format!("- **Local path:** {local_path}"),
        format!("- **Current verification_status:** {vstatus}"),
        format!("- **Current access_tier:** {access_tier}"),
    ];
    if let Some(abs) = src.get("abstract").and_then(JsonValue::as_str)
        && !abs.trim().is_empty()
    {
        let preview: String = if abs.chars().count() <= 1000 {
            abs.trim().to_string()
        } else {
            format!("{}…", abs.trim().chars().take(1000).collect::<String>())
        };
        meta_lines.push(format!("- **Current abstract:** {preview}"));
    }

    let notes_section = if notes.trim().is_empty() {
        String::new()
    } else {
        format!("\n### Focus Notes from Main Researcher\n{}\n", notes.trim())
    };

    format!(
        "## Reference Due-Diligence & Full-Text Acquisition Task\n\n\
Verify the bibliographic metadata and acquire the best publicly available abstract and full text for `{sid}`.\n\n\
### Current Record\n\
{}\n\
{notes_section}\n\
{local_tools_block}\n\n\
### Rigor & Honesty Rules\n\
1. **Multi-point independent verification**: Cross-check canonical metadata (exact title, full author list, publication year, venue, DOI, canonical URL) across **at least two independent authoritative sources** (e.g., Crossref, Semantic Scholar, OpenAlex, arXiv, PubMed/PMC, ACL Anthology, IEEE/ACM/publisher landing pages, DBLP).\n\
2. **Acquire best available text**:\n\
   - Prefer official HTML, XML/JATS, or LaTeX source when available.\n\
   - Otherwise download the official PDF (or use `local_path` if provided) and extract clean UTF-8 text/Markdown using the local extraction tools above.\n\
   - Verify that the acquired full text / abstract ACTUALLY belongs to the canonical paper (same title, authors, year — catch wrong PDFs, errata, or title collisions!).\n\
3. **Be strictly honest about gaps or failures**:\n\
   - Set `\"verification_status\"` to `\"verified\"`, `\"partial\"`, `\"unverifiable\"`, or `\"conflict\"`.\n\
   - **Never fabricate DOIs, venues, authors, abstracts, or full text.**\n\n\
### Required Output Contract (`finish`)\n\
Create a local buffer containing ONLY valid JSON for `verification_report`:\n\
```json\n\
{{\n\
  \"verification_status\": \"verified | partial | unverifiable | conflict\",\n\
  \"access_tier\": \"full_text | abstract_only | none\",\n\
  \"source_format\": \"markdown | text | html | latex | pdf_extracted | ocr_markdown\",\n\
  \"canonical_metadata\": {{\n\
    \"title\": \"\",\n\
    \"authors\": \"\",\n\
    \"year\": null,\n\
    \"venue\": \"\",\n\
    \"doi\": \"\",\n\
    \"url\": \"\",\n\
    \"local_path\": \"\",\n\
    \"citations\": null\n\
  }},\n\
  \"sources_consulted\": [\"https://...\"],\n\
  \"content_matches_metadata\": true,\n\
  \"reason\": \"Concise, honest summary of verification evidence, discrepancies, or access limits.\",\n\
  \"fulltext_path\": \"\",\n\
  \"abstract_text\": \"\"\n\
}}\n\
```\n\
- **Delivering full text**: Place the full unabbreviated UTF-8 text/Markdown in a local buffer mapped to `\"acquired_fulltext\"` in `finish(result={{\"outputs\": {{...}}}}, summary=...)`, OR write it to a local UTF-8 text/Markdown file and put its path in `\"fulltext_path\"`. Never put ephemeral `/tmp/...` paths into `canonical_metadata.local_path`.\n\
- **Delivering abstract**: Put the clean verbatim abstract in `\"abstract_text\"` inside `verification_report` (or map a local buffer to `\"acquired_abstract\"`).\n\
- Call `finish(result={{\"outputs\": {{\"<local_buf>\": \"verification_report\"}}}}, summary=\"...\")`.",
        meta_lines.join("\n")
    )
}

pub fn build_reader_header(src: &JsonValue, buffer_kind: &str, chars: usize) -> String {
    let sid = src.get("id").and_then(JsonValue::as_str).unwrap_or("src");
    let title = src
        .get("title")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(untitled)");
    let authors = src
        .get("authors")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(unknown)");
    let year = src
        .get("year")
        .and_then(JsonValue::as_i64)
        .map(|y| y.to_string())
        .unwrap_or_else(|| String::from("n.d."));
    let venue = src
        .get("venue")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("(unspecified)");
    let vstatus = src
        .get("verification_status")
        .and_then(JsonValue::as_str)
        .unwrap_or("unverified");
    let tier_note = if buffer_kind == "fulltext" {
        "FULL UNABBREVIATED TEXT"
    } else {
        "ABSTRACT ONLY (full text not yet acquired — state clearly whenever a question requires full-text details not present in the abstract)"
    };
    let mut parts = vec![
        format!("## Source Context: `{sid}` — {title}"),
        format!("- **Authors:** {authors}"),
        format!("- **Year / Venue:** {year} · {venue}"),
    ];
    if let Some(doi) = src.get("doi").and_then(JsonValue::as_str)
        && !doi.is_empty()
    {
        parts.push(format!("- **DOI:** {doi}"));
    }
    if let Some(url) = src.get("url").and_then(JsonValue::as_str)
        && !url.is_empty()
    {
        parts.push(format!("- **URL:** {url}"));
    }
    parts.push(format!(
        "- **Verification:** {vstatus} | **Material:** {tier_note} ({chars} chars)"
    ));
    parts.join("\n")
}

pub fn build_ask_prompt(
    src: &JsonValue,
    questions: &[String],
    buffer_kind: &str,
    text: &str,
    inline_in_prompt: bool,
    is_resume: bool,
) -> String {
    let sid = src.get("id").and_then(JsonValue::as_str).unwrap_or("src");
    let q_lines: String = questions
        .iter()
        .enumerate()
        .map(|(i, q)| format!("{}. {q}", i + 1))
        .collect::<Vec<_>>()
        .join("\n");

    let instructions = "### Answering Requirements\n\
- The complete unabbreviated source text is provided directly in your prompt context — read all of it carefully.\n\
- Answer EVERY numbered question thoroughly, precisely, and grounded strictly in the provided text.\n\
- Quote exact figures, equations, hyperparameters, sample sizes, tables, limitations, and caveats verbatim where relevant.\n\
- For each key factual point, include exact verbatim quote snippets (10-30 words) and section/table/line cues so the main researcher can anchor verbatim spans via `attribute_span`.\n\
- Organize your report with clear `##` Markdown headings (one per question) and include a dedicated final `## Limitations, Scope Conditions & Counter-Evidence` section summarizing boundary conditions, negative results, and methodological caveats.\n\
- If a question is ambiguous or depends on undefined terminology/scope from the parent research discussion, inspect `view(buffer=\"parent_transcript\", line_ranges=\"-150:\")` to disambiguate intent — never cite `parent_transcript` as paper evidence.\n\
- If the text does NOT state the answer to a question, explicitly say **\"Not stated in the provided text.\"** — never speculate or fill in from outside memory.\n\
- Write your complete structured answers into a local scratch buffer and call `finish(result={\"outputs\": {\"<local_buf>\": \"answers\"}}, summary=\"...\")` with a brief 1-2 sentence summary for the reader log (your full report will be delivered verbatim to the main researcher).";

    if is_resume {
        return format!(
            "## Follow-Up Questions on `{sid}`\n\n\
Using the full text already loaded in this session, answer these follow-up question(s):\n\n\
{q_lines}\n\n\
{instructions}"
        );
    }

    let header = build_reader_header(src, buffer_kind, text.len());
    if inline_in_prompt {
        format!(
            "{header}\n\n\
### Questions to Answer ({})\n\
{q_lines}\n\n\
{instructions}\n\n\
### Full Unabbreviated Source Text (`ref_{sid}_{buffer_kind}`)\n\
<<<BEGIN_SOURCE_TEXT>>>\n\
{text}\n\
<<<END_SOURCE_TEXT>>>",
            questions.len()
        )
    } else {
        format!(
            "{header}\n\n\
### Questions to Answer ({})\n\
{q_lines}\n\n\
{instructions}\n\n\
(The full unabbreviated source text has been hydrated directly into your system prompt context above.)",
            questions.len()
        )
    }
}

// --- Verify Source Flow ---

pub fn start_verify_source_tool(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let source_id = args
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if source_id.is_empty() {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: verify_source requires a non-empty 'source_id'.",
            true,
        );
        return;
    }
    let notes = args
        .get("notes")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let profile = args
        .get("profile")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();

    submit_verify_acquire(
        source_id,
        notes,
        profile,
        Some((batch_id, call_id, call_index)),
        None,
    );
}

pub fn launch_verify_from_panel(source_id: &str, panel_id: &str) {
    submit_verify_acquire(source_id, "", "", None, Some(panel_id));
}

fn submit_verify_acquire(
    source_id: &str,
    notes: &str,
    profile_override: &str,
    tool_ctx: Option<(&str, &str, usize)>,
    panel_id: Option<&str>,
) {
    let mut st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let job_id = allocate_job_id("sciver", &mut st);
    st.save();

    let child_sid = worker_session_id("verif", &job_id, source_id);
    let root_sid = effective_root_sid(&rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    let profile = if !profile_override.is_empty() {
        profile_override.to_string()
    } else {
        rt.config.profile_verifier.clone()
    };

    let req = json_obj([
        ("action", json_str("verifier_pool")),
        ("pool_action", json_str("acquire")),
        ("root_session_id", json_str(&root_sid)),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("job_id", json_str(&job_id)),
        ("source_id", json_str(source_id)),
        ("owner_session_id", json_str(&own_sid)),
        ("child_session_id", json_str(&child_sid)),
        ("notes", json_str(notes)),
        (
            "max_concurrent",
            json_i64(rt.config.max_concurrent_verifiers),
        ),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            let op_wire = op_id.to_wire();
            let mut meta = BTreeMap::new();
            meta.insert("kind".into(), json_str("verify_pool_acquire"));
            meta.insert("job_id".into(), json_str(&job_id));
            meta.insert("source_id".into(), json_str(source_id));
            meta.insert("child_session_id".into(), json_str(&child_sid));
            meta.insert("notes".into(), json_str(notes));
            meta.insert("profile".into(), json_str(&profile));
            if let Some((bid, cid, cidx)) = tool_ctx {
                meta.insert("batch_id".into(), json_str(bid));
                meta.insert("call_id".into(), json_str(cid));
                meta.insert("call_index".into(), json_u64(cidx as u64));
                rt.active_tool_calls.push(PendingToolCall {
                    batch_id: bid.to_string(),
                    call_id: cid.to_string(),
                    call_index: cidx,
                    tool_name: String::from("verify_source"),
                    op_id: op_wire.clone(),
                    extra: JsonValue::Null,
                });
            }
            if let Some(pid) = panel_id {
                meta.insert("panel_id".into(), json_str(pid));
            }
            rt.in_flight_ops.insert(op_wire, JsonValue::Object(meta));
            rt.save();
        }
        Err(_) => {
            let msg = "ERROR: Science Workbench corpus driver unavailable.";
            if let Some((bid, cid, cidx)) = tool_ctx {
                finish_tool_call(bid, cid, cidx, msg, true);
            } else if let Some(pid) = panel_id {
                emit_panel_notice_with_severity(pid, msg, "error");
            }
        }
    }
}

struct ClaimPlan {
    to_launch: Vec<(QueuedVerifierJob, JsonValue)>,
    to_release: Vec<String>,
    jobs_dirty: bool,
}

fn plan_verifier_pool_claims(claimed: &[JsonValue], jobs: &mut WorkbenchJobsState) -> ClaimPlan {
    let mut plan = ClaimPlan {
        to_launch: Vec::new(),
        to_release: Vec::new(),
        jobs_dirty: false,
    };
    for item in claimed {
        let job_id = item
            .get("job_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let source_id = item
            .get("source_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        if job_id.is_empty() {
            continue;
        }
        let missing = item
            .get("missing_source")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let Some(q) = jobs.queued_verifiers.remove(&job_id) else {
            // Local queued entry already cancelled/removed; always release the claimed slot
            // (including when `missing_source` is true) so `verifier_pool_active` never leaks.
            plan.to_release.push(job_id);
            continue;
        };
        plan.jobs_dirty = true;
        if missing {
            plan.to_release.push(job_id);
            continue;
        }
        let src = item
            .get("source")
            .cloned()
            .unwrap_or_else(|| json_obj([("id", json_str(&source_id))]));
        plan.to_launch.push((q, src));
    }
    plan
}

pub fn handle_verifier_pool_io(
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
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));

    match kind {
        "verify_pool_acquire" => {
            handle_verify_acquire_result(&meta, res, rt);
            true
        }
        "verify_pool_claim" => {
            if let Some(r) = res
                && matches!(
                    r.get("status").and_then(JsonValue::as_str),
                    Some("launch" | "complete")
                )
            {
                let mut jobs = WorkbenchJobsState::load();
                let claimed = r
                    .get("claimed")
                    .and_then(JsonValue::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let plan = plan_verifier_pool_claims(claimed, &mut jobs);
                if plan.jobs_dirty {
                    jobs.save();
                }
                for rel_jid in plan.to_release {
                    release_verifier_slot(&rel_jid, rt);
                }
                let launched_any = !plan.to_launch.is_empty();
                for (q, src) in plan.to_launch {
                    let profile = if q.profile.is_empty() {
                        rt.config.profile_verifier.clone()
                    } else {
                        q.profile.clone()
                    };
                    let _ = launch_verifier_with_source(
                        &q.job_id,
                        &q.source_id,
                        &q.child_session_id,
                        &q.notes,
                        &profile,
                        &src,
                        q.created_seq,
                        rt,
                    );
                }
                let queued = r.get("queued_count").and_then(JsonValue::as_u64).unwrap_or(0);
                let owner_queued = r
                    .get("owner_has_queued")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                let active_cnt = r
                    .get("active_count")
                    .and_then(JsonValue::as_u64)
                    .unwrap_or(0) as i64;
                let eff_lim = r
                    .get("effective_limit")
                    .or_else(|| r.get("limit"))
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(rt.config.max_concurrent_verifiers);
                let still_has_slot = eff_lim == 0 || active_cnt < eff_lim;
                if launched_any && owner_queued && still_has_slot {
                    request_verifier_queue_drain(rt);
                }
                arm_verifier_drain_timer(rt, queued > 0 || owner_queued);
                let mut st = WorkbenchState::load();
                request_panel_refresh(&mut st, rt, false, false, false);
            } else if let Some(r) = res {
                let queued = r.get("queued_count").and_then(JsonValue::as_u64).unwrap_or(0);
                let owner_queued = r
                    .get("owner_has_queued")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                arm_verifier_drain_timer(rt, queued > 0 || owner_queued);
            }
            rt.save();
            true
        }
        "verify_pool_release" => {
            let owner_has_queued = res
                .and_then(|r| r.get("owner_has_queued"))
                .and_then(JsonValue::as_bool)
                .unwrap_or(false);
            let queued_count = res
                .and_then(|r| r.get("queued_count"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            if owner_has_queued || queued_count > 0 {
                request_verifier_queue_drain(rt);
            } else {
                arm_verifier_drain_timer(rt, false);
            }
            rt.save();
            true
        }
        "verifier_pool_set_limit" | "verify_pool_reconcile" => {
            let queued = res
                .and_then(|r| r.get("queued_count"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(0);
            if queued > 0 {
                request_verifier_queue_drain(rt);
            }
            rt.save();
            true
        }
        _ => false,
    }
}

fn handle_verify_acquire_result(
    meta: &JsonValue,
    res: Option<&JsonValue>,
    rt: &mut WorkbenchRuntime,
) {
    let job_id = meta.get("job_id").and_then(JsonValue::as_str).unwrap_or("");
    let source_id = meta
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let notes = meta.get("notes").and_then(JsonValue::as_str).unwrap_or("");
    let profile = meta
        .get("profile")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let batch_id = meta.get("batch_id").and_then(JsonValue::as_str);
    let call_id = meta.get("call_id").and_then(JsonValue::as_str);
    let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str);

    let reply = |msg: &str, is_err: bool, sev_override: Option<&str>| {
        if let (Some(bid), Some(cid)) = (batch_id, call_id) {
            finish_tool_call(bid, cid, call_index, msg, is_err);
        } else if let Some(pid) = panel_id {
            let sev = sev_override.unwrap_or(if is_err { "error" } else { "info" });
            emit_panel_notice_with_severity(pid, msg, sev);
        }
    };

    let Some(r) = res else {
        reply("ERROR: Verifier pool acquisition failed.", true, Some("error"));
        return;
    };
    let status = r.get("status").and_then(JsonValue::as_str).unwrap_or("");
    let mut st = WorkbenchState::load();
    let mut jobs = WorkbenchJobsState::load();

    match status {
        "not_found" => {
            reply(
                &format!("ERROR: Unknown source_id '{source_id}'."),
                true,
                Some("error"),
            );
        }
        "duplicate" => {
            let existing = r
                .get("job_id")
                .or_else(|| r.get("existing_job_id"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            reply(
                &format!("Source [{source_id}] is already being verified (job_id={existing})."),
                false,
                Some("warn"),
            );
        }
        "queued" => {
            let pos = r
                .get("position")
                .or_else(|| r.get("queue_position"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(1);
            let limit = r
                .get("effective_limit")
                .or_else(|| r.get("max_concurrent"))
                .or_else(|| r.get("limit"))
                .and_then(JsonValue::as_i64)
                .unwrap_or(4);
            jobs.queued_verifiers.insert(
                job_id.to_string(),
                QueuedVerifierJob {
                    job_id: job_id.to_string(),
                    source_id: source_id.to_string(),
                    source_label: source_id.to_string(),
                    child_session_id: child_sid.to_string(),
                    notes: notes.to_string(),
                    profile: profile.to_string(),
                    summary: format!("Queued for verification (position #{pos}, cap={limit})"),
                    created_seq: st.job_seq,
                },
            );
            jobs.save();
            arm_verifier_drain_timer(rt, true);
            request_panel_refresh(&mut st, rt, false, false, false);
            rt.save();
            reply(
                &format!(
                    "Queued verification for [{source_id}] (job_id={job_id}, position #{pos}, cap={limit}). Will launch automatically as soon as a verifier slot opens."
                ),
                false,
                Some("info"),
            );
        }
        "launch" => {
            let src = r
                .get("source")
                .cloned()
                .unwrap_or_else(|| json_obj([("id", json_str(source_id))]));
            let launched = launch_verifier_with_source(
                job_id,
                source_id,
                child_sid,
                notes,
                profile,
                &src,
                st.job_seq,
                rt,
            );
            request_panel_refresh(&mut st, rt, false, false, false);
            rt.save();
            if launched {
                reply(
                    &format!(
                        "Dispatched visible science-verifier worker for [{source_id}] | job_id={job_id} | session={child_sid} (auto-notifies on completion)."
                    ),
                    false,
                    Some("info"),
                );
            } else {
                reply(
                    &format!("ERROR: Failed to launch science-verifier session for [{source_id}]."),
                    true,
                    Some("error"),
                );
            }
        }
        other => {
            let msg = r
                .get("message")
                .and_then(JsonValue::as_str)
                .unwrap_or(other);
            reply(
                &format!("ERROR: verifier_pool returned '{msg}'."),
                true,
                Some("error"),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_verifier_with_source(
    job_id: &str,
    source_id: &str,
    child_sid: &str,
    notes: &str,
    profile: &str,
    src: &JsonValue,
    created_seq: u64,
    rt: &mut WorkbenchRuntime,
) -> bool {
    let tools_block = if !rt.local_tools_guidance.trim().is_empty() {
        rt.local_tools_guidance.clone()
    } else {
        format_local_tools_guidance(&rt.config, &rt.config_path)
    };
    let prompt = build_verifier_prompt(src, notes, &tools_block);

    let st = WorkbenchState::load();
    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    let cwd = current_session_cwd();
    // Leave `expected_outputs` empty so `azo-subagents` accepts optional `acquired_fulltext`
    // and `acquired_abstract` outputs alongside `verification_report`; we validate
    // `verification_report` strictly in `finalize_verifier_terminal`.
    let contract = ChildContract {
        job_id: job_id.to_string(),
        contract_seq: 1,
        parent_session_id: own_sid,
        root_session_id: root_sid,
        tree_depth: 1,
        task_name: Some(format!("Verify {source_id}")),
        expected_outputs: Vec::new(),
        input_buffers: Vec::new(),
        working_directory: if cwd.is_empty() { None } else { Some(cwd) },
        model_profile_override: if profile.is_empty() {
            None
        } else {
            Some(profile.to_string())
        },
        system_prompt_override: None,
        is_resume: false,
        lifecycle: FinishLifecycle::Terminate,
    };

    let mut params = BTreeMap::new();
    params.insert(
        String::from(PARAM_KEY_SUBAGENT_CONTRACT),
        contract.encode_json_bytes(),
    );
    let mut labels = BTreeMap::new();
    labels.insert(String::from("session_kind"), String::from("subagent"));
    labels.insert(String::from("subagent.job_id"), job_id.to_string());
    labels.insert(String::from("subagent.profile"), String::from(MODE_VERIFIER));
    labels.insert(String::from("science.source_id"), source_id.to_string());

    let spec = StartRunSpec::new(SessionInit::Fresh {
        session_id: Some(child_sid.to_string()),
        pipeline_id: String::from(MODE_VERIFIER),
        params,
        labels,
    })
    .with_handle(job_id)
    .with_bootstrap(vec![WireEnvelope::new(
        WIRE_KIND_SUBAGENT_START,
        encode_start_payload(1, &prompt),
    )]);

    let meta = WorkerMeta {
        job_type: String::from("verify"),
        source_id: source_id.to_string(),
        source_label: source_id.to_string(),
        notes: notes.to_string(),
        profile: profile.to_string(),
        buffer_kind: String::new(),
        text_sha256: String::new(),
        question_count: 0,
        is_resume: false,
        contract_seq: 1,
        summary: format!("Verifying [{source_id}]..."),
        created_seq,
        finished_seq: None,
    };

    let mut jobs = WorkbenchJobsState::load();
    match jobs.ledger.start_run(spec, meta) {
        Ok((_handle, _sid)) => {
            jobs.queued_verifiers.remove(job_id);
            jobs.save();
            true
        }
        Err(err) => {
            jobs.queued_verifiers.remove(job_id);
            jobs.save();
            release_verifier_slot(job_id, rt);
            submit_verifier_reset_ingest(
                job_id,
                source_id,
                &format!("Failed to launch science-verifier session: {err}"),
                &st,
                rt,
            );
            false
        }
    }
}

// --- Ask Source & Interactive Reader Flow ---

pub fn start_ask_source_tool(
    batch_id: &str,
    call_id: &str,
    call_index: usize,
    args: &JsonValue,
) {
    let source_id = args
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    if source_id.is_empty() {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: ask_source requires a non-empty 'source_id'.",
            true,
        );
        return;
    }

    let mut questions: Vec<String> = Vec::new();
    match args.get("questions") {
        Some(JsonValue::String(s)) if !s.trim().is_empty() => {
            questions.push(s.trim().to_string());
        }
        Some(JsonValue::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str()
                    && !s.trim().is_empty()
                {
                    questions.push(s.trim().to_string());
                }
            }
        }
        _ => {}
    }
    if questions.is_empty() {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: ask_source requires at least one non-empty question in 'questions'.",
            true,
        );
        return;
    }

    let mut rt = WorkbenchRuntime::load();
    let max_q = rt.config.max_batch_questions.max(1) as usize;
    if questions.len() > max_q {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            &format!(
                "ERROR: Too many questions ({} > max_batch_questions={max_q}). Split into batches of <= {max_q}.",
                questions.len()
            ),
            true,
        );
        return;
    }

    let allow_abs = args
        .get("allow_abstract_only")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let resume_last = args
        .get("resume_last")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let profile = args
        .get("profile")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let effective_profile = if !profile.is_empty() {
        profile.to_string()
    } else {
        rt.config.profile_reader.clone()
    };

    let st = WorkbenchState::load();
    let req = json_obj([
        ("action", json_str("get_source_for_reader")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("source_id", json_str(source_id)),
        ("allow_abstract_only", JsonValue::Bool(allow_abs)),
        (
            "max_reader_inline_chars",
            json_i64(rt.config.max_reader_inline_chars),
        ),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            let op_wire = op_id.to_wire();
            rt.in_flight_ops.insert(
                op_wire.clone(),
                json_obj([
                    ("kind", json_str("ask_prepare")),
                    ("source_id", json_str(source_id)),
                    (
                        "questions",
                        JsonValue::Array(questions.iter().map(json_str).collect()),
                    ),
                    ("allow_abstract_only", JsonValue::Bool(allow_abs)),
                    ("resume_last", JsonValue::Bool(resume_last)),
                    ("profile", json_str(effective_profile)),
                    ("batch_id", json_str(batch_id)),
                    ("call_id", json_str(call_id)),
                    ("call_index", json_u64(call_index as u64)),
                ]),
            );
            rt.active_tool_calls.push(PendingToolCall {
                batch_id: batch_id.to_string(),
                call_id: call_id.to_string(),
                call_index,
                tool_name: String::from("ask_source"),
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

pub fn launch_interactive_reader(source_id: &str, panel_id: &str) {
    let st = WorkbenchState::load();
    let mut rt = WorkbenchRuntime::load();
    let req = json_obj([
        ("action", json_str("get_source_for_reader")),
        ("corpus_key", json_str(st.effective_corpus_key())),
        ("source_id", json_str(source_id)),
        ("allow_abstract_only", JsonValue::Bool(true)),
        (
            "max_reader_inline_chars",
            json_i64(rt.config.max_reader_inline_chars),
        ),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([
                    ("kind", json_str("interactive_reader_prepare")),
                    ("source_id", json_str(source_id)),
                    ("panel_id", json_str(panel_id)),
                ]),
            );
            rt.save();
        }
        Err(_) => {
            emit_panel_notice_with_severity(
                panel_id,
                "Failed to prepare interactive reader: corpus driver unavailable.",
                "error",
            );
        }
    }
}

/// Builds the raw-bytes `params` map for an `ask_source` `SessionInit` (`Fresh` or `Restore`).
///
/// Always includes `PARAM_READER_SOURCE` whenever `!inline_in_prompt` (i.e. the paper exceeds
/// `DIRECT_LAUNCH_INLINE_BYTES` and is hydrated into the reader's system prompt), regardless of
/// `is_resume`, so follow-up `ask_source(..., resume_last=true)` calls never wipe the hydrated
/// paper param on restore.
pub fn build_ask_session_params(
    contract_bytes: Vec<u8>,
    corpus_key: &str,
    source_id: &str,
    buffer_kind: &str,
    text_len: usize,
    own_sid: &str,
    root_sid: &str,
) -> (bool, BTreeMap<String, Vec<u8>>) {
    let inline_in_prompt = text_len <= DIRECT_LAUNCH_INLINE_BYTES;
    let mut params = BTreeMap::new();
    params.insert(String::from(PARAM_KEY_SUBAGENT_CONTRACT), contract_bytes);
    if !inline_in_prompt {
        let reader_param = stringify_json(&json_obj([
            ("corpus_key", json_str(corpus_key)),
            ("source_id", json_str(source_id)),
            ("buffer_kind", json_str(buffer_kind)),
            (
                "allow_abstract_only",
                JsonValue::Bool(buffer_kind == "abstract"),
            ),
            ("interactive", JsonValue::Bool(false)),
            ("parent_session_id", json_str(own_sid)),
            ("root_session_id", json_str(root_sid)),
        ]));
        params.insert(String::from(PARAM_READER_SOURCE), reader_param.into_bytes());
    }
    (inline_in_prompt, params)
}

pub fn handle_ask_prepare_io(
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
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));

    if kind == "interactive_reader_prepare" {
        let panel_id = meta
            .get("panel_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let raw_source_id = meta
            .get("source_id")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        let Some(r) = res else {
            emit_panel_notice_with_severity(
                panel_id,
                "Failed to prepare interactive reader.",
                "error",
            );
            rt.save();
            return true;
        };
        if r.get("is_error").and_then(JsonValue::as_bool).unwrap_or(false) {
            let err = r
                .get("error")
                .and_then(JsonValue::as_str)
                .unwrap_or("Source has no tracked text.");
            emit_panel_notice_with_severity(panel_id, err, "warn");
            rt.save();
            return true;
        }
        let source_id = r
            .get("source")
            .and_then(|s| s.get("id"))
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(raw_source_id);
        let mut st = WorkbenchState::load();
        let job_id = allocate_job_id("sciint", &mut st);
        st.save();
        let child_sid = worker_session_id("iread", &job_id, source_id);
        let root_sid = effective_root_sid(rt, &st);
        let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
        let buffer_kind = r
            .get("buffer_kind")
            .and_then(JsonValue::as_str)
            .unwrap_or("fulltext");

        let mut reader_param_obj = BTreeMap::new();
        reader_param_obj.insert("corpus_key".into(), json_str(st.effective_corpus_key()));
        reader_param_obj.insert("source_id".into(), json_str(source_id));
        reader_param_obj.insert("buffer_kind".into(), json_str(buffer_kind));
        reader_param_obj.insert("allow_abstract_only".into(), JsonValue::Bool(true));
        reader_param_obj.insert("interactive".into(), JsonValue::Bool(true));
        reader_param_obj.insert("parent_session_id".into(), json_str(&own_sid));
        reader_param_obj.insert("root_session_id".into(), json_str(&root_sid));
        if !rt.config.profile_interactive_reader.trim().is_empty() {
            reader_param_obj.insert(
                "profile".into(),
                json_str(rt.config.profile_interactive_reader.trim()),
            );
        }
        let reader_param = stringify_json(&JsonValue::Object(reader_param_obj));

        let mut params = BTreeMap::new();
        params.insert(String::from(PARAM_READER_SOURCE), reader_param.into_bytes());
        let mut labels = BTreeMap::new();
        labels.insert(
            String::from("session_kind"),
            String::from("science_interactive_reader"),
        );
        labels.insert(String::from("science.source_id"), source_id.to_string());

        let init = SessionInit::Fresh {
            session_id: Some(child_sid.clone()),
            pipeline_id: String::from(MODE_READER),
            params,
            labels,
        };
        match spawn_detached(&init, Persistence::Durable, None, &[]) {
            Ok(spawn_op) => {
                rt.in_flight_ops.insert(
                    spawn_op.to_wire(),
                    json_obj([
                        ("kind", json_str("interactive_reader_spawn")),
                        ("child_session_id", json_str(&child_sid)),
                        ("source_id", json_str(source_id)),
                        ("panel_id", json_str(panel_id)),
                    ]),
                );
            }
            Err(_) => {
                emit_panel_notice_with_severity(
                    panel_id,
                    &format!("Failed to spawn interactive reader for [{source_id}]."),
                    "error",
                );
            }
        }
        rt.save();
        return true;
    }

    // Standard `ask_source`
    let batch_id = meta
        .get("batch_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_id = meta
        .get("call_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    let source_id = meta
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let profile = meta
        .get("profile")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let resume_last = meta
        .get("resume_last")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let questions: Vec<String> = meta
        .get("questions")
        .and_then(JsonValue::as_array)
        .map(|a| {
            a.iter()
                .filter_map(JsonValue::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let Some(r) = res else {
        finish_tool_call(
            batch_id,
            call_id,
            call_index,
            "ERROR: Failed to load source text for reader.",
            true,
        );
        rt.save();
        return true;
    };
    if r.get("is_error").and_then(JsonValue::as_bool).unwrap_or(false) {
        let err = r
            .get("error")
            .and_then(JsonValue::as_str)
            .unwrap_or("Source unavailable for reading.");
        finish_tool_call(batch_id, call_id, call_index, err, true);
        rt.save();
        return true;
    }

    let src = r
        .get("source")
        .cloned()
        .unwrap_or_else(|| json_obj([("id", json_str(source_id))]));
    let buffer_kind = r
        .get("buffer_kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("fulltext");
    let text = r.get("text").and_then(JsonValue::as_str).unwrap_or("");
    let text_sha = r
        .get("text_sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let mut st = WorkbenchState::load();
    let mut jobs = WorkbenchJobsState::load();
    let job_id = allocate_job_id("sciask", &mut st);
    let prev_reader = st.last_reader_by_source.get(source_id).cloned();
    let (child_sid, is_resume, contract_seq) = match select_reader_resume_target(
        resume_last,
        prev_reader.as_ref(),
        text_sha,
        buffer_kind,
        &jobs,
    ) {
        Some((sid, seq)) => (sid, true, seq),
        None => (worker_session_id("read", &job_id, source_id), false, 1),
    };
    st.save();

    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    let cwd = current_session_cwd();
    let contract = ChildContract {
        job_id: job_id.clone(),
        contract_seq,
        parent_session_id: own_sid.clone(),
        root_session_id: root_sid.clone(),
        tree_depth: 1,
        task_name: Some(format!("Read {source_id} ({}q)", questions.len())),
        expected_outputs: vec![String::from("answers")],
        input_buffers: Vec::new(),
        working_directory: if cwd.is_empty() { None } else { Some(cwd) },
        model_profile_override: if profile.is_empty() {
            None
        } else {
            Some(profile.to_string())
        },
        system_prompt_override: None,
        is_resume,
        lifecycle: FinishLifecycle::Terminate,
    };

    let (inline_in_prompt, params) = build_ask_session_params(
        contract.encode_json_bytes(),
        &st.effective_corpus_key(),
        source_id,
        buffer_kind,
        text.len(),
        &own_sid,
        &root_sid,
    );
    let prompt = build_ask_prompt(
        &src,
        &questions,
        buffer_kind,
        text,
        inline_in_prompt,
        is_resume,
    );

    let mut labels = BTreeMap::new();
    labels.insert(String::from("session_kind"), String::from("subagent"));
    labels.insert(String::from("subagent.job_id"), job_id.clone());
    labels.insert(String::from("subagent.profile"), String::from(MODE_READER));
    labels.insert(String::from("science.source_id"), source_id.to_string());

    let init = if is_resume {
        SessionInit::Restore {
            session_id: child_sid.clone(),
            pipeline_id: Some(String::from(MODE_READER)),
            params: Some(params),
            labels: Some(labels),
        }
    } else {
        SessionInit::Fresh {
            session_id: Some(child_sid.clone()),
            pipeline_id: String::from(MODE_READER),
            params,
            labels,
        }
    };

    let spec = StartRunSpec::new(init)
        .with_handle(&job_id)
        .with_bootstrap(vec![WireEnvelope::new(
            WIRE_KIND_SUBAGENT_START,
            encode_start_payload(contract_seq, &prompt),
        )]);

    let worker_meta = WorkerMeta {
        job_type: String::from("ask"),
        source_id: source_id.to_string(),
        source_label: source_id.to_string(),
        notes: String::new(),
        profile: profile.to_string(),
        buffer_kind: buffer_kind.to_string(),
        text_sha256: text_sha.to_string(),
        question_count: questions.len() as u64,
        is_resume,
        contract_seq,
        summary: format!("Reading [{source_id}] ({} question(s))...", questions.len()),
        created_seq: st.job_seq,
        finished_seq: None,
    };

    match jobs.ledger.start_run(spec, worker_meta) {
        Ok((_handle, _sid)) => {
            jobs.save();
            request_panel_refresh(&mut st, rt, false, false, false);
            rt.save();
            finish_tool_call(
                batch_id,
                call_id,
                call_index,
                &format!(
                    "Dispatched visible science-reader for [{source_id}] ({}, {} question(s)) | job_id={job_id} | session={child_sid} (full report will be delivered verbatim on completion).",
                    if is_resume { "resumed" } else { "fresh" },
                    questions.len()
                ),
                false,
            );
        }
        Err(_) => {
            finish_tool_call(
                batch_id,
                call_id,
                call_index,
                "ERROR: Failed to launch science-reader session.",
                true,
            );
            rt.save();
        }
    }
    true
}

fn select_reader_resume_target(
    resume_last: bool,
    prev_reader: Option<&LastReaderRecord>,
    text_sha: &str,
    buffer_kind: &str,
    jobs: &WorkbenchJobsState,
) -> Option<(String, u64)> {
    if !resume_last || text_sha.is_empty() {
        return None;
    }
    let prev = prev_reader?;
    if prev.session_id.is_empty()
        || prev.text_sha256 != text_sha
        || prev.buffer_kind != buffer_kind
        || jobs
            .ledger
            .find_active_by_session_id(&prev.session_id)
            .is_some()
    {
        return None;
    }
    Some((
        prev.session_id.clone(),
        prev.contract_seq.saturating_add(1).max(2),
    ))
}

fn extract_spawn_ok_info(res: Option<&JsonValue>) -> Option<&JsonValue> {
    res.and_then(|r| r.get("ok").or_else(|| r.get("Ok")))
}

// --- Session Spawn & Managed Session Ledger I/O Handlers ---

pub fn handle_session_spawn_io(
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
    rt.save();
    let panel_id = meta
        .get("panel_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let source_id = meta
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));
    if let Some(ok_info) = extract_spawn_ok_info(res) {
        let actual_sid = ok_info
            .get("session_id")
            .and_then(JsonValue::as_str)
            .unwrap_or(child_sid);
        let _ = emit_json(
            "l3.frontend.set_attach",
            &json_obj([
                ("session_id", json_str(actual_sid)),
                ("kind", json_str("default")),
            ]),
        );
        let msg = format!("Opened interactive reader for [{source_id}] (session {actual_sid}).");
        emit_panel_notice_with_severity(panel_id, &msg, "info");
    } else {
        let msg = format!("Failed to spawn interactive reader for [{source_id}].");
        emit_panel_notice_with_severity(panel_id, &msg, "error");
    }
    true
}

/// Unified `on_io` handler for `ms.session.run` and `ms.session.send`, routed through
/// [`WorkbenchJobsState::ledger`].
pub fn handle_managed_session_io(
    effect_id: &str,
    op_id: UniqueId,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    let mut jobs = WorkbenchJobsState::load();
    let Ok(Some(event)) = jobs.ledger.on_io(effect_id, op_id, frame) else {
        return false;
    };
    handle_managed_events(&mut jobs, vec![event], rt);
    true
}

/// Processes lifecycle/I/O events emitted by `ManagedSessionLedger<WorkerMeta>`, persisting
/// updated ledger state and executing domain side effects (CAS ingestion, verifier pool slot
/// release, child usage rollup, and untruncated reader report delivery).
pub fn handle_managed_events(
    jobs: &mut WorkbenchJobsState,
    events: Vec<ManagedEvent<WorkerMeta>>,
    rt: &mut WorkbenchRuntime,
) {
    if events.is_empty() {
        return;
    }
    let mut any_terminal = false;
    for ev in events {
        match ev {
            ManagedEvent::Progress { .. } | ManagedEvent::SendResult { .. } => {}
            ManagedEvent::Terminal {
                handle,
                outcome,
                run,
            } => {
                any_terminal = true;
                handle_terminal_managed_run(jobs, &handle, &outcome, &run, rt);
            }
        }
    }
    if any_terminal {
        jobs.prune_terminal_jobs();
    }
    jobs.save();
    rt.save();
}

fn handle_terminal_managed_run(
    jobs: &mut WorkbenchJobsState,
    handle: &str,
    outcome: &TerminalOutcome,
    run: &ManagedRun<WorkerMeta>,
    rt: &mut WorkbenchRuntime,
) {
    let decoded = match outcome {
        TerminalOutcome::Completed {
            output: Some(bytes),
            ..
        } => ChildResult::from_json_bytes(bytes).ok(),
        _ => None,
    };

    if let Some(ref cr) = decoded {
        let usage_kind = if run.meta.job_type == "verify" {
            "science_verifier"
        } else {
            "science_reader"
        };
        let _ = record_child_usage_with_completion(
            usage_kind,
            Some(&run.session_id),
            &cr.usage_entries,
            true,
        );
    }

    match run.meta.job_type.as_str() {
        "verify" => finalize_verifier_terminal(jobs, handle, outcome, run, decoded.as_ref(), rt),
        "ask" => finalize_reader_terminal(jobs, handle, outcome, run, decoded.as_ref(), rt),
        _ => {
            let st = WorkbenchState::load();
            if let Some(r) = jobs.ledger.get_mut(handle) {
                r.meta.finished_seq = Some(st.job_seq);
            }
        }
    }
}

/// Extract a JSON object from `verification_report`, stripping optional Markdown code fences
/// (```` ```json ... ``` ````) or surrounding prose if present.
pub fn extract_verification_report_json(raw: &str) -> Option<JsonValue> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = parse_json_str(trimmed)
        && v.as_object().is_some()
    {
        return Some(v);
    }
    // Strip ```[lang] ... ``` fences
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = match after_open.find('\n') {
            Some(nl) => &after_open[nl + 1..],
            None => after_open,
        };
        let body = body.trim_end();
        let body = body.strip_suffix("```").unwrap_or(body).trim();
        if let Ok(v) = parse_json_str(body)
            && v.as_object().is_some()
        {
            return Some(v);
        }
    }
    // Fallback: outermost `{ ... }` object slice
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(v) = parse_json_str(&trimmed[start..=end])
        && v.as_object().is_some()
    {
        return Some(v);
    }
    None
}

fn short_source_label(src: &JsonValue, fallback_id: &str) -> String {
    let sid = src
        .get("id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_id);
    let title = src
        .get("title")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let year = src
        .get("year")
        .and_then(|y| {
            y.as_i64()
                .map(|n| n.to_string())
                .or_else(|| y.as_str().map(String::from))
        })
        .unwrap_or_default();
    if title.is_empty() {
        format!("[{sid}]")
    } else if year.is_empty() {
        format!("[{sid}] \"{title}\"")
    } else {
        format!("[{sid}] \"{title}\" ({year})")
    }
}

/// Format a rich verification completion interrupt from `ingest_verification`'s `res["extra"]`.
pub fn format_verification_interrupt(
    extra: Option<&JsonValue>,
    job_id: &str,
    source_id: &str,
    fallback_text: &str,
) -> String {
    let Some(ex) = extra else {
        let body = if fallback_text.trim().is_empty() {
            "Verification completed."
        } else {
            fallback_text.trim()
        };
        return format!("[Science verification finished | {source_id} | {job_id}]\n{body}");
    };
    if ex
        .get("missing_source")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false)
    {
        return format!(
            "[Science verification: [{source_id}] -> skipped (source removed) | job={job_id}]"
        );
    }
    let Some(src) = ex.get("source").filter(|v| v.as_object().is_some()) else {
        let body = if fallback_text.trim().is_empty() {
            "Verification completed."
        } else {
            fallback_text.trim()
        };
        return format!("[Science verification finished | {source_id} | {job_id}]\n{body}");
    };
    let sid = src
        .get("id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(source_id);
    let label = short_source_label(src, sid);
    let vstatus = src
        .get("verification_status")
        .or_else(|| ex.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("unverified");
    let tier = src
        .get("access_tier")
        .and_then(JsonValue::as_str)
        .unwrap_or("none");
    let job_part = if job_id.is_empty() {
        String::new()
    } else {
        format!(" | job={job_id}")
    };
    let mut lines = vec![format!(
        "[Science verification: {label} -> {vstatus} | access={tier}{job_part}]"
    )];
    if tier == "full_text" {
        let chars = src
            .get("fulltext_chars")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let lcount = src
            .get("fulltext_lines")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        lines.push(format!(
            "Full text ready: ref_{sid}_fulltext ({chars} chars, {lcount} lines)"
        ));
    } else if tier == "abstract_only" {
        lines.push(format!(
            "Abstract ready: ref_{sid}_abstract (full text not acquired)"
        ));
    }
    if let Some(arr) = ex.get("updated_meta").and_then(JsonValue::as_array) {
        let names: Vec<&str> = arr.iter().filter_map(JsonValue::as_str).collect();
        if !names.is_empty() {
            lines.push(format!("Metadata updated: {}", names.join(", ")));
        }
    }
    if let Some(arr) = ex.get("stale_spans").and_then(JsonValue::as_array) {
        let names: Vec<&str> = arr.iter().filter_map(JsonValue::as_str).collect();
        if !names.is_empty() {
            lines.push(format!(
                "WARNING: Stale spans invalidated by updated text (re-attribute): {}",
                names.join(", ")
            ));
        }
    }
    if let Some(warn) = ex.get("ingest_warning").and_then(JsonValue::as_str)
        && !warn.trim().is_empty()
    {
        lines.push(format!("Ingestion warning: {}", warn.trim()));
    }
    let reason = ex
        .get("reason")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            src.get("verification_summary")
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or(fallback_text.trim());
    if !reason.is_empty() {
        lines.push(format!("Evidence: {reason}"));
    }
    lines.join("\n")
}

/// Computes a human-readable non-completion reason for a verifier [`TerminalOutcome`].
pub fn verifier_non_complete_reason(
    outcome: &TerminalOutcome,
    decoded: Option<&ChildResult>,
) -> String {
    match outcome {
        TerminalOutcome::Cancelled { .. } => {
            String::from("Verification cancelled before completion.")
        }
        TerminalOutcome::Exited { exit_reason, .. } => exit_reason
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| {
                String::from("Verification worker exited without publishing a report.")
            }),
        TerminalOutcome::Failed { error, .. } => {
            if !error.trim().is_empty() {
                error.trim().to_string()
            } else {
                String::from("Verification worker failed.")
            }
        }
        TerminalOutcome::Orphaned { reason, .. } => {
            if !reason.trim().is_empty() {
                reason.trim().to_string()
            } else {
                String::from("Verification worker was orphaned before completion.")
            }
        }
        TerminalOutcome::Completed { .. } => {
            if decoded.is_some_and(|d| d.ok) {
                String::from("Verification worker exited without a valid JSON verification_report.")
            } else {
                decoded
                    .and_then(|d| d.error.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| String::from("Verification worker exited without a report."))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_verifier_ingest_payload(
    job_id: &str,
    source_id: &str,
    outcome: &TerminalOutcome,
    decoded: Option<&ChildResult>,
    parsed_report: Option<&JsonValue>,
    cwd: &str,
    rt: &WorkbenchRuntime,
) -> BTreeMap<String, JsonValue> {
    let mut payload = BTreeMap::new();
    payload.insert("source_id".into(), json_str(source_id));
    payload.insert("job_id".into(), json_str(job_id));
    if !cwd.is_empty() {
        payload.insert("cwd".into(), json_str(cwd));
    }
    payload.insert("ocr_command".into(), json_str(&rt.config.ocr_command));
    payload.insert(
        "pdf_text_command".into(),
        json_str(&rt.config.pdf_text_command),
    );

    if matches!(outcome, TerminalOutcome::Completed { .. })
        && let (Some(cr), Some(rep)) = (decoded, parsed_report)
        && cr.ok
        && let Some(rep_obj) = rep.as_object()
    {
        payload.insert("outcome".into(), json_str("complete"));
        for k in [
            "verification_status",
            "reason",
            "sources_consulted",
            "source_format",
            "content_matches_metadata",
            "canonical_metadata",
            "fulltext_path",
        ] {
            if let Some(v) = rep_obj.get(k) {
                payload.insert(k.to_string(), v.clone());
            }
        }
        if let Some(abs) = rep_obj.get("abstract_text").and_then(JsonValue::as_str)
            && !abs.trim().is_empty()
        {
            payload.insert("acquired_abstract".into(), json_str(abs));
        }
        if let Some(abs_buf) = cr.outputs.get("acquired_abstract")
            && !abs_buf.trim().is_empty()
        {
            payload.insert("acquired_abstract".into(), json_str(abs_buf));
        }
        if let Some(ft_buf) = cr.outputs.get("acquired_fulltext")
            && !ft_buf.trim().is_empty()
        {
            payload.insert("acquired_fulltext".into(), json_str(ft_buf));
        }
    } else {
        payload.insert("outcome".into(), json_str("failed"));
        let err = verifier_non_complete_reason(outcome, decoded);
        payload.insert("reason".into(), json_str(err));
        let fallback_status = match outcome {
            TerminalOutcome::Cancelled { .. } | TerminalOutcome::Orphaned { .. } => "unverified",
            _ => "failed",
        };
        payload.insert("fallback_status".into(), json_str(fallback_status));
    }
    payload
}

fn finalize_verifier_terminal(
    jobs: &mut WorkbenchJobsState,
    job_id: &str,
    outcome: &TerminalOutcome,
    run: &ManagedRun<WorkerMeta>,
    decoded: Option<&ChildResult>,
    rt: &mut WorkbenchRuntime,
) {
    let st = WorkbenchState::load();
    let source_id = run.meta.source_id.as_str();
    let parsed_report = if matches!(outcome, TerminalOutcome::Completed { .. })
        && let Some(cr) = decoded
        && cr.ok
    {
        cr.outputs
            .get("verification_report")
            .and_then(|raw| extract_verification_report_json(raw))
    } else {
        None
    };

    if let Some(r) = jobs.ledger.get_mut(job_id) {
        r.meta.finished_seq = Some(st.job_seq);
        match outcome {
            TerminalOutcome::Completed { .. } => {
                if parsed_report.is_some() {
                    r.meta.summary = decoded.map(|d| d.summary.clone()).unwrap_or_default();
                } else {
                    let err = verifier_non_complete_reason(outcome, decoded);
                    r.status = RunStatus::Failed;
                    r.error = Some(err);
                }
            }
            TerminalOutcome::Exited { exit_reason, .. } => {
                // Preserve `RunStatus::Exited` (NOT `Completed`) so `/suspend` is accurately surfaced.
                r.meta.summary = exit_reason
                    .clone()
                    .unwrap_or_else(|| String::from("Exited without report"));
            }
            TerminalOutcome::Cancelled { .. } => {
                r.meta.summary = String::from("Verification cancelled");
            }
            TerminalOutcome::Failed { .. } | TerminalOutcome::Orphaned { .. } => {}
        }
    }

    release_verifier_slot(job_id, rt);

    // Build `ingest_verification` CAS mutation payload
    let cwd = current_session_cwd();
    let payload = build_verifier_ingest_payload(
        job_id,
        source_id,
        outcome,
        decoded,
        parsed_report.as_ref(),
        &cwd,
        rt,
    );

    if let Ok(mut_op) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("mutate")),
            ("corpus_key", json_str(st.effective_corpus_key())),
            ("op", json_str("ingest_verification")),
            ("payload", JsonValue::Object(payload)),
            ("max_span_chars", json_i64(rt.config.max_span_chars)),
        ]),
    ) {
        rt.in_flight_ops.insert(
            mut_op.to_wire(),
            json_obj([
                ("kind", json_str("verify_ingest_cas")),
                ("job_id", json_str(job_id)),
                ("source_id", json_str(source_id)),
            ]),
        );
    }
}

pub fn handle_verify_ingest_cas_io(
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
    let job_id = meta.get("job_id").and_then(JsonValue::as_str).unwrap_or("");
    let source_id = meta
        .get("source_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));
    let mut st = WorkbenchState::load();
    if let Some(summary) = res.and_then(|r| r.get("summary")) {
        sync_summary_and_reproject(&mut st, summary);
    }
    let fallback_text = res
        .and_then(|r| r.get("result_text"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let body = format_verification_interrupt(
        res.and_then(|r| r.get("extra")),
        job_id,
        source_id,
        fallback_text,
    );
    request_panel_refresh(&mut st, rt, false, false, false);
    rt.save();

    let _ = emit_json(
        "l1.interrupts.enqueue",
        &json_obj([
            ("channel", json_str(CHANNEL_SCIENCE)),
            ("source", json_str(job_id)),
            ("body", json_str(body)),
            ("metadata", json_obj([])),
        ]),
    );
    true
}

/// Formats a non-ok reader terminal report, distinguishing `Exited` (e.g. human `/suspend`),
/// `Cancelled`, `Orphaned`, and `Failed`.
pub fn format_reader_non_ok_report(
    source_id: &str,
    job_id: &str,
    outcome: &TerminalOutcome,
    decoded: Option<&ChildResult>,
) -> String {
    match outcome {
        TerminalOutcome::Cancelled { .. } => format!(
            "[Science reader cancelled | {source_id} | job_id={job_id}]\nReader worker cancelled before completion."
        ),
        TerminalOutcome::Exited { exit_reason, .. } => {
            let reason = exit_reason
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Reader worker exited without publishing a report.");
            format!("[Science reader exited | {source_id} | job_id={job_id}]\n{reason}")
        }
        TerminalOutcome::Orphaned { reason, .. } => {
            let msg = if reason.trim().is_empty() {
                "Reader worker was orphaned before completion."
            } else {
                reason.trim()
            };
            format!("[Science reader orphaned | {source_id} | job_id={job_id}]\n{msg}")
        }
        TerminalOutcome::Failed { error, .. } => {
            let err = if error.trim().is_empty() {
                "Reader worker failed."
            } else {
                error.trim()
            };
            format!("[Science reader failed | {source_id} | job_id={job_id}]\nERROR: {err}")
        }
        TerminalOutcome::Completed { .. } => {
            let err = decoded
                .and_then(|d| d.error.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Reader worker failed without a valid report.");
            format!("[Science reader failed | {source_id} | job_id={job_id}]\nERROR: {err}")
        }
    }
}

fn finalize_reader_terminal(
    jobs: &mut WorkbenchJobsState,
    job_id: &str,
    outcome: &TerminalOutcome,
    run: &ManagedRun<WorkerMeta>,
    decoded: Option<&ChildResult>,
    rt: &mut WorkbenchRuntime,
) {
    let source_id = run.meta.source_id.as_str();
    let child_sid = run.session_id.as_str();
    let buffer_kind = if run.meta.buffer_kind.is_empty() {
        "fulltext"
    } else {
        run.meta.buffer_kind.as_str()
    };
    let text_sha = run.meta.text_sha256.as_str();
    let q_count = run.meta.question_count.max(1);
    let contract_seq = run.meta.contract_seq.max(1);

    let mut st = WorkbenchState::load();

    let ok = matches!(outcome, TerminalOutcome::Completed { .. }) && decoded.is_some_and(|d| d.ok);
    let report_body = if ok {
        let cr = decoded.unwrap();
        let answers = cr
            .outputs
            .get("answers")
            .cloned()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| cr.summary.clone());
        let buf_id = format!("reader_report_{job_id}");
        let _ = emit_json(
            "l3.buffers.mutate",
            &json_obj([
                ("op", json_str("put_scratch")),
                ("id", json_str(&buf_id)),
                ("text", json_str(&answers)),
                (
                    "source_label",
                    json_str(format!("science://reader_report/{source_id}/{job_id}")),
                ),
                ("editable", JsonValue::Bool(false)),
                ("mirrorable", JsonValue::Bool(true)),
                ("live", JsonValue::Null),
            ]),
        );
        st.last_reader_by_source.insert(
            source_id.to_string(),
            LastReaderRecord {
                session_id: child_sid.to_string(),
                text_sha256: text_sha.to_string(),
                buffer_kind: buffer_kind.to_string(),
                contract_seq,
            },
        );
        st.save();
        format!(
            "[Science reader report | {source_id} | job_id={job_id} | buffer={buf_id}]\n\n{answers}"
        )
    } else {
        format_reader_non_ok_report(source_id, job_id, outcome, decoded)
    };

    let run_status_str = match outcome {
        TerminalOutcome::Completed { .. } if ok => "completed",
        TerminalOutcome::Completed { .. } => "failed",
        TerminalOutcome::Exited { .. } => "exited",
        TerminalOutcome::Cancelled { .. } => "cancelled",
        TerminalOutcome::Failed { .. } => "failed",
        TerminalOutcome::Orphaned { .. } => "orphaned",
    };

    if let Some(r) = jobs.ledger.get_mut(job_id) {
        r.meta.finished_seq = Some(st.job_seq);
        if ok {
            r.meta.summary = decoded.map(|d| d.summary.clone()).unwrap_or_default();
        } else if matches!(outcome, TerminalOutcome::Completed { .. }) {
            r.status = RunStatus::Failed;
            r.error = Some(report_body.clone());
        } else if let TerminalOutcome::Exited { exit_reason, .. } = outcome {
            r.meta.summary = exit_reason
                .clone()
                .unwrap_or_else(|| String::from("Exited without report"));
        }
    }

    // Persist reader run log in CAS; let completion handler call `request_panel_refresh`
    // so active panel filters/sorts/BibTeX tabs are preserved.
    let report_buf_id = if ok {
        format!("reader_report_{job_id}")
    } else {
        String::new()
    };
    let err_for_log = if ok {
        String::new()
    } else {
        report_body.clone()
    };
    let record_sid = if ok { child_sid } else { "" };
    match submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("mutate")),
            ("corpus_key", json_str(st.effective_corpus_key())),
            ("op", json_str("record_reader_run")),
            ("include_panel_snapshot", JsonValue::Bool(false)),
            (
                "payload",
                json_obj([
                    ("source_id", json_str(source_id)),
                    ("job_id", json_str(job_id)),
                    ("status", json_str(run_status_str)),
                    ("buffer_kind", json_str(buffer_kind)),
                    ("question_count", json_u64(q_count)),
                    ("buffer_id", json_str(&report_buf_id)),
                    ("child_session_id", json_str(record_sid)),
                    ("text_sha256", json_str(text_sha)),
                    (
                        "summary",
                        json_str(decoded.map(|d| d.summary.as_str()).unwrap_or("")),
                    ),
                    ("error", json_str(&err_for_log)),
                ]),
            ),
        ]),
    ) {
        Ok(op_id) => {
            rt.in_flight_ops.insert(
                op_id.to_wire(),
                json_obj([("kind", json_str("record_reader_run"))]),
            );
        }
        Err(_) => {
            request_panel_refresh(&mut st, rt, false, false, false);
        }
    }

    // Deliver UNTRUNCATED report on claimed `"science_reader_report"` channel!
    let _ = emit_json(
        "l1.interrupts.enqueue",
        &json_obj([
            ("channel", json_str(CHANNEL_READER_REPORT)),
            ("source", json_str(job_id)),
            ("body", json_str(report_body)),
            ("metadata", json_obj([])),
        ]),
    );
}

fn build_verifier_reset_ingest_request(
    corpus_key: &str,
    job_id: &str,
    source_id: &str,
    reason: &str,
    max_span_chars: i64,
) -> JsonValue {
    json_obj([
        ("action", json_str("mutate")),
        ("corpus_key", json_str(corpus_key)),
        ("op", json_str("ingest_verification")),
        (
            "payload",
            json_obj([
                ("source_id", json_str(source_id)),
                ("job_id", json_str(job_id)),
                ("outcome", json_str("failed")),
                ("fallback_status", json_str("unverified")),
                ("reason", json_str(reason)),
            ]),
        ),
        ("max_span_chars", json_i64(max_span_chars)),
    ])
}

fn submit_verifier_reset_ingest(
    job_id: &str,
    source_id: &str,
    reason: &str,
    st: &WorkbenchState,
    rt: &mut WorkbenchRuntime,
) {
    if source_id.is_empty() {
        return;
    }
    let req = build_verifier_reset_ingest_request(
        &st.effective_corpus_key(),
        job_id,
        source_id,
        reason,
        rt.config.max_span_chars,
    );
    if let Ok(mut_op) = submit_json(EFFECT_SCIENCE_STORE, &req) {
        rt.in_flight_ops.insert(
            mut_op.to_wire(),
            json_obj([
                ("kind", json_str("verify_ingest_cas")),
                ("job_id", json_str(job_id)),
                ("source_id", json_str(source_id)),
            ]),
        );
        rt.save();
    }
}

// --- Verifier Pool Helpers ---

pub fn release_verifier_slot(job_id: &str, rt: &mut WorkbenchRuntime) {
    let st = WorkbenchState::load();
    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    if let Ok(op_id) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("verifier_pool")),
            ("pool_action", json_str("release")),
            ("root_session_id", json_str(&root_sid)),
            ("corpus_key", json_str(st.effective_corpus_key())),
            ("job_id", json_str(job_id)),
            ("owner_session_id", json_str(&own_sid)),
        ]),
    ) {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([("kind", json_str("verify_pool_release"))]),
        );
        rt.save();
    }
}

pub fn request_verifier_queue_drain(rt: &mut WorkbenchRuntime) {
    let st = WorkbenchState::load();
    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    if let Ok(op_id) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("verifier_pool")),
            ("pool_action", json_str("claim_next")),
            ("root_session_id", json_str(&root_sid)),
            ("corpus_key", json_str(st.effective_corpus_key())),
            ("owner_session_id", json_str(&own_sid)),
            (
                "max_concurrent",
                json_i64(rt.config.max_concurrent_verifiers),
            ),
        ]),
    ) {
        rt.in_flight_ops.insert(
            op_id.to_wire(),
            json_obj([("kind", json_str("verify_pool_claim"))]),
        );
        rt.save();
    }
}

pub fn arm_verifier_drain_timer(rt: &mut WorkbenchRuntime, needed: bool) {
    if needed {
        if rt.verifier_drain_timer_op.is_none()
            && let Ok(op_id) = submit_json("l1.timer.sleep", &json_u64(VERIFIER_DRAIN_POLL_MS))
        {
            let wire = op_id.to_wire();
            rt.verifier_drain_timer_op = Some(wire.clone());
            rt.in_flight_ops.insert(
                wire,
                json_obj([("kind", json_str("verifier_drain_timer"))]),
            );
        }
    } else if let Some(tid) = rt.verifier_drain_timer_op.take() {
        rt.in_flight_ops.remove(&tid);
        if let Some(uid) = UniqueId::from_wire(&tid) {
            let _ = cancel(uid);
        }
    }
}

pub fn handle_verifier_drain_timer(op_id_str: &str, rt: &mut WorkbenchRuntime) -> bool {
    if rt.verifier_drain_timer_op.as_deref() != Some(op_id_str) {
        return false;
    }
    rt.verifier_drain_timer_op = None;
    rt.in_flight_ops.remove(op_id_str);
    let jobs = WorkbenchJobsState::load();
    if !jobs.queued_verifiers.is_empty() {
        request_verifier_queue_drain(rt);
        arm_verifier_drain_timer(rt, true);
    }
    rt.save();
    true
}

// --- Managed Session Ledger Lifecycle Hooks ---

/// Routes `kernel.session_started` through `ManagedSessionLedger::on_session_started` (auto-resetting
/// ledger + `queued_verifiers` on `Forked`, clearing `pending_sends` on `Fresh`, and reconciling
/// active runs against live ops on `Restored`).
pub fn handle_session_started_ledger(origin_json: &JsonValue, rt: &mut WorkbenchRuntime) {
    let mut jobs = WorkbenchJobsState::load();
    let is_forked = origin_json.get("kind").and_then(JsonValue::as_str) == Some("forked");
    let events = jobs.ledger.on_session_started(origin_json).unwrap_or_default();
    if is_forked {
        jobs.queued_verifiers.clear();
    }
    if events.is_empty() {
        jobs.save();
    } else {
        handle_managed_events(&mut jobs, events, rt);
    }
}

/// Routes `kernel.pipeline_reloaded` through `ManagedSessionLedger::reconcile`, settling any
/// active runs whose `ms.session.run` ops disappeared across reload and re-arming the drain timer
/// if queued verifiers remain.
pub fn reconcile_workers_on_reload(rt: &mut WorkbenchRuntime) {
    let mut jobs = WorkbenchJobsState::load();
    let events = jobs.ledger.reconcile().unwrap_or_default();
    if events.is_empty() {
        jobs.save();
    } else {
        handle_managed_events(&mut jobs, events, rt);
    }
    if !jobs.queued_verifiers.is_empty() {
        arm_verifier_drain_timer(rt, true);
    }
}

/// Routes `kernel.op_terminal_faulted` through `ManagedSessionLedger::reconcile`.
pub fn handle_op_terminal_faulted(rt: &mut WorkbenchRuntime) {
    let mut jobs = WorkbenchJobsState::load();
    let events = jobs.ledger.reconcile().unwrap_or_default();
    if events.is_empty() {
        jobs.save();
    } else {
        handle_managed_events(&mut jobs, events, rt);
    }
}

/// Synchronizes the SQLite `verifier_pool` table with the live verifier jobs in `jobs.ledger`
/// and `jobs.queued_verifiers` on session restore.
pub fn reconcile_verifier_pool_with_driver(rt: &mut WorkbenchRuntime) {
    let st = WorkbenchState::load();
    let jobs = WorkbenchJobsState::load();

    let mut live_verify_ids: Vec<JsonValue> = jobs
        .ledger
        .active_runs()
        .filter(|run| run.meta.job_type == "verify")
        .map(|run| json_str(&run.handle))
        .collect();
    for qid in jobs.queued_verifiers.keys() {
        live_verify_ids.push(json_str(qid));
    }

    if !jobs.queued_verifiers.is_empty() {
        arm_verifier_drain_timer(rt, true);
    }

    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    if let Ok(rec_op) = submit_json(
        EFFECT_SCIENCE_STORE,
        &json_obj([
            ("action", json_str("verifier_pool")),
            ("pool_action", json_str("reconcile")),
            ("root_session_id", json_str(&root_sid)),
            ("corpus_key", json_str(st.effective_corpus_key())),
            ("owner_session_id", json_str(&own_sid)),
            ("live_job_ids", JsonValue::Array(live_verify_ids)),
        ]),
    ) {
        rt.in_flight_ops.insert(
            rec_op.to_wire(),
            json_obj([("kind", json_str("verify_pool_reconcile"))]),
        );
    }
}

// --- Session Control, Interrupt Channels, Working Set, Required Reload Tags ---

pub fn collect_controllable_sessions(
    jobs: &WorkbenchJobsState,
    rt: &WorkbenchRuntime,
) -> JsonValue {
    let mut items = match jobs.ledger.controllable_entries_json(|run| {
        let owner_kind = match run.meta.job_type.as_str() {
            "verify" => "science_verifier",
            "ask" => "science_reader",
            _ => "science_worker",
        };
        let details = run.error.clone().or_else(|| run.exit_reason.clone());
        Some(ControllableMeta {
            owner_kind: String::from(owner_kind),
            aliases: vec![run.meta.source_id.clone()],
            summary: format!("[{}] {}", run.meta.source_id, run.meta.summary),
            details,
        })
    }) {
        JsonValue::Array(arr) => arr,
        _ => Vec::new(),
    };

    for q in jobs.queued_verifiers.values() {
        let mut entry = BTreeMap::new();
        entry.insert("owner_kind".into(), json_str("science_verifier"));
        entry.insert("handle".into(), json_str(&q.job_id));
        if !q.child_session_id.is_empty() {
            entry.insert("session_id".into(), json_str(&q.child_session_id));
        }
        entry.insert(
            "aliases".into(),
            JsonValue::Array(vec![json_str(&q.source_id)]),
        );
        entry.insert("status".into(), json_str("queued"));
        entry.insert("active".into(), JsonValue::Bool(true));
        entry.insert(
            "summary".into(),
            json_str(format!("[{}] {}", q.source_id, q.summary)),
        );
        items.push(JsonValue::Object(entry));
    }

    for (run_key, run) in &rt.active_scans {
        let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
        let done = run.get("done").and_then(JsonValue::as_u64).unwrap_or(0);
        items.push(json_obj([
            ("owner_kind", json_str("science_scanner")),
            ("handle", json_str(run_key)),
            ("aliases", JsonValue::Array(Vec::new())),
            ("status", json_str("running")),
            ("active", JsonValue::Bool(true)),
            (
                "summary",
                json_str(format!("scan_abstracts {done}/{total}")),
            ),
        ]));
    }
    JsonValue::Array(items)
}

pub fn handle_cancel_controllable_session(payload: &JsonValue) -> bool {
    let owner_kind = payload
        .get("owner_kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !matches!(
        owner_kind,
        "science_verifier" | "science_reader" | "science_worker" | "science_scanner"
    ) {
        return false;
    }
    let request_id = payload
        .get("request_id")
        .and_then(JsonValue::as_u64)
        .unwrap_or(0);
    let handle = payload
        .get("handle")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let mut rt = WorkbenchRuntime::load();
    if owner_kind == "science_scanner" {
        let msg = crate::scanner::cancel_scan_jobs(&mut rt, handle);
        rt.save();
        let _ = emit_json(
            MSG_ID_CANCEL_SESSION_OUTCOME,
            &json_obj([
                ("request_id", json_u64(request_id)),
                ("handle", json_str(handle)),
                ("ok", JsonValue::Bool(true)),
                ("message", json_str(msg)),
            ]),
        );
        return true;
    }

    let mut st = WorkbenchState::load();
    let mut jobs = WorkbenchJobsState::load();

    // 1. Pre-launch queued verifier in SQLite verifier_pool (not yet submitted to `ledger`).
    if owner_kind == "science_verifier"
        && let Some(queued) = jobs.queued_verifiers.remove(handle)
    {
        jobs.save();
        release_verifier_slot(handle, &mut rt);
        submit_verifier_reset_ingest(
            handle,
            &queued.source_id,
            "Verification cancelled while queued.",
            &st,
            &mut rt,
        );
        request_panel_refresh(&mut st, &mut rt, false, false, false);
        rt.save();
        let _ = emit_json(
            MSG_ID_CANCEL_SESSION_OUTCOME,
            &json_obj([
                ("request_id", json_u64(request_id)),
                ("handle", json_str(handle)),
                ("ok", JsonValue::Bool(true)),
                (
                    "message",
                    json_str(format!("Cancelled queued science verifier '{handle}'.")),
                ),
            ]),
        );
        return true;
    }

    // 2. Owned managed session run in `jobs.ledger`.
    match jobs.ledger.handle_cancel_controllable(owner_kind, payload) {
        Ok(handled) => {
            let stop = handled.control_flow() == CONTROL_STOP;
            if let Some(settled_event) = handled.into_settled_event() {
                // Active run's `ms.session.run` op was already absent from live ops and settled
                // immediately to `Cancelled`: run full terminal cleanup (`release_verifier_slot`
                // + `ingest_verification` / reader cleanup, prune, save).
                handle_managed_events(&mut jobs, vec![settled_event], &mut rt);
                let mut refreshed_st = WorkbenchState::load();
                request_panel_refresh(&mut refreshed_st, &mut rt, false, false, false);
                rt.save();
            } else if stop {
                jobs.save();
                request_panel_refresh(&mut st, &mut rt, false, false, false);
                rt.save();
            }
            stop
        }
        Err(err) => {
            let _ = emit_json(
                MSG_ID_CANCEL_SESSION_OUTCOME,
                &json_obj([
                    ("request_id", json_u64(request_id)),
                    ("handle", json_str(handle)),
                    ("ok", JsonValue::Bool(false)),
                    ("message", json_str(err)),
                ]),
            );
            true
        }
    }
}

/// Implements `l1.session.required_reload_tags` (`CollectRequiredReloadTags`) strictly for
/// non-op invariants (`queued_verifiers` not yet launched as `ms.session.run`). Live
/// `ms.session.run` ops are automatically guarded by the host's `ReloadGuard`.
pub fn collect_required_reload_tags(tag: &str, jobs: &WorkbenchJobsState) -> JsonValue {
    let queued_count = jobs.queued_verifiers.len();
    if queued_count > 0 {
        JsonValue::Array(vec![json_obj([
            ("tag", json_str(tag)),
            (
                "reason",
                json_str(format!(
                    "{queued_count} queued science verifier job(s) waiting for a slot"
                )),
            ),
        ])])
    } else {
        JsonValue::Array(Vec::new())
    }
}

pub fn active_interrupt_sources(jobs: &WorkbenchJobsState, rt: &WorkbenchRuntime) -> JsonValue {
    let mut out = match jobs.ledger.active_interrupt_sources_json(
        "science_workbench",
        |run| {
            format!(
                "{} [{}] ({})",
                run.meta.job_type,
                run.meta.source_id,
                run.status.as_str()
            )
        },
    ) {
        JsonValue::Array(arr) => arr,
        _ => Vec::new(),
    };
    for q in jobs.queued_verifiers.values() {
        out.push(json_obj([
            ("kind", json_str("science_workbench")),
            ("id", json_str(&q.job_id)),
            (
                "label",
                json_str(format!("verify [{}] (queued)", q.source_id)),
            ),
        ]));
    }
    for (run_key, run) in &rt.active_scans {
        let total = run.get("total").and_then(JsonValue::as_u64).unwrap_or(0);
        let done = run.get("done").and_then(JsonValue::as_u64).unwrap_or(0);
        out.push(json_obj([
            ("kind", json_str("science_scanner")),
            ("id", json_str(run_key)),
            (
                "label",
                json_str(format!("scan_abstracts ({done}/{total})")),
            ),
        ]));
    }
    JsonValue::Array(out)
}

/// Claim `"science_reader_report"` channel so `interrupt_truncation` NEVER truncates reader reports!
pub fn format_interrupt_channel(req: &JsonValue) -> JsonValue {
    let channel = req.get("channel").and_then(JsonValue::as_str).unwrap_or("");
    if channel != CHANNEL_READER_REPORT {
        return JsonValue::Array(Vec::new());
    }
    let items = req
        .get("items")
        .and_then(JsonValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut parts = Vec::new();
    for item in items {
        let body = item.get("body").and_then(JsonValue::as_str).unwrap_or("");
        if !body.is_empty() {
            parts.push(json_obj([
                ("kind", json_str("text")),
                ("text", json_str(body)),
            ]));
        }
    }
    if parts.is_empty() {
        return JsonValue::Array(Vec::new());
    }
    JsonValue::Array(vec![json_obj([("parts", JsonValue::Array(parts))])])
}

pub fn collect_working_set_sections(
    st: &WorkbenchState,
    jobs: &WorkbenchJobsState,
    rt: &WorkbenchRuntime,
) -> JsonValue {
    if rt.is_rlm_bridge && !rt.rlm_science_bound {
        return JsonValue::Array(Vec::new());
    }
    let mut lines = vec![format!(
        "Corpus '{}': {} sources ({} verified, {} full_text), {} spans, {} notes",
        st.effective_corpus_key(),
        st.stats.sources,
        st.stats.verified_sources,
        st.stats.fulltext_sources,
        st.stats.spans,
        st.stats.notes
    )];
    for run in jobs.ledger.active_runs() {
        lines.push(format!(
            "Worker {} ({} [{}]): {}",
            run.handle,
            run.meta.job_type,
            run.meta.source_id,
            run.status.as_str()
        ));
    }
    for q in jobs.queued_verifiers.values() {
        lines.push(format!("Worker {} (verify [{}]): queued", q.job_id, q.source_id));
    }
    for run_key in rt.active_scans.keys() {
        lines.push(format!("Active abstract scan: {run_key}"));
    }
    JsonValue::Array(vec![json_obj([
        ("kind", json_str("science_workbench")),
        ("heading", json_str("Science Workbench")),
        ("lines", JsonValue::Array(lines.into_iter().map(json_str).collect())),
    ])])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use azo_plugin_sdk::{
        encode_base64,
        sessions::{
            EFFECT_ID_RUN_SESSION, SessionOrigin, ShutdownMode, parse_live_ops_json,
        },
    };

    use super::*;
    use crate::state::TAG_SCIENCE_WORKBENCH_COORDINATOR;

    fn sample_meta(job_type: &str, source_id: &str) -> WorkerMeta {
        WorkerMeta {
            job_type: String::from(job_type),
            source_id: String::from(source_id),
            source_label: String::from(source_id),
            notes: String::new(),
            profile: String::from("fast"),
            buffer_kind: if job_type == "ask" {
                String::from("fulltext")
            } else {
                String::new()
            },
            text_sha256: if job_type == "ask" {
                String::from("deadbeef")
            } else {
                String::new()
            },
            question_count: if job_type == "ask" { 2 } else { 0 },
            is_resume: false,
            contract_seq: 1,
            summary: format!("Working on [{source_id}]"),
            created_seq: 1,
            finished_seq: None,
        }
    }

    fn start_test_run(
        jobs: &mut WorkbenchJobsState,
        handle: &str,
        child_sid: &str,
        op_id: UniqueId,
        job_type: &str,
        source_id: &str,
    ) {
        let pipeline = if job_type == "verify" {
            MODE_VERIFIER
        } else {
            MODE_READER
        };
        let spec = StartRunSpec::new(SessionInit::Fresh {
            session_id: Some(child_sid.to_string()),
            pipeline_id: String::from(pipeline),
            params: BTreeMap::new(),
            labels: BTreeMap::new(),
        })
        .with_handle(handle);
        let (h, sid) = jobs
            .ledger
            .record_started("parent-1", op_id, &spec, sample_meta(job_type, source_id))
            .expect("record started");
        assert_eq!(h, handle);
        assert_eq!(sid, child_sid);
    }

    #[test]
    fn legacy_active_jobs_json_migrates_into_ledger_and_queued_verifiers() {
        // Saved-session JSON matching pre-ManagedSessionLedger sessions (e.g. lit_review_harness_comparison)
        let legacy_json = parse_json_str(
            r#"{
                "active_jobs": {
                    "sciver_001": {
                        "job_id": "sciver_001",
                        "job_type": "verify",
                        "source_id": "src_01",
                        "source_label": "src_01",
                        "child_session_id": "verif_001",
                        "status": "running",
                        "notes": "check doi",
                        "profile": "fast",
                        "active_op_id": "2:10",
                        "summary": "Verifying [src_01]...",
                        "created_seq": 1
                    },
                    "sciver_002": {
                        "job_id": "sciver_002",
                        "job_type": "verify",
                        "source_id": "src_02",
                        "source_label": "src_02",
                        "child_session_id": "verif_002",
                        "status": "queued",
                        "notes": "",
                        "profile": "fast",
                        "summary": "Queued for verification (position #1, cap=4)",
                        "created_seq": 2
                    },
                    "sciver_003": {
                        "job_id": "sciver_003",
                        "job_type": "verify",
                        "source_id": "src_03",
                        "source_label": "src_03",
                        "child_session_id": "verif_003",
                        "status": "cancelling",
                        "active_op_id": "2:11",
                        "created_seq": 3
                    },
                    "sciask_004": {
                        "job_id": "sciask_004",
                        "job_type": "ask",
                        "source_id": "src_04",
                        "source_label": "src_04",
                        "child_session_id": "read_004",
                        "status": "completed",
                        "buffer_kind": "fulltext",
                        "text_sha256": "abc123",
                        "question_count": 3,
                        "is_resume": true,
                        "contract_seq": 2,
                        "summary": "Answered 3 questions",
                        "created_seq": 4,
                        "finished_seq": 5
                    },
                    "sciint_005": {
                        "job_id": "sciint_005",
                        "job_type": "interactive",
                        "source_id": "src_05",
                        "child_session_id": "iread_005",
                        "status": "running",
                        "created_seq": 5
                    }
                },
                "scan_plans": {"plan_1": {"saved_seq": 1}},
                "scan_seq": 7,
                "pending_reader_reports": {"k": "v"}
            }"#,
        )
        .unwrap();

        let jobs = WorkbenchJobsState::from_json(&legacy_json);

        // Queued verifier migrates to `queued_verifiers`, NOT `ledger`
        assert_eq!(jobs.queued_verifiers.len(), 1);
        let q = jobs.queued_verifiers.get("sciver_002").expect("queued verifier");
        assert_eq!(q.source_id, "src_02");
        assert_eq!(q.child_session_id, "verif_002");

        // Running, cancelling, and terminal jobs migrate to `ledger`; detached interactive is skipped
        assert!(!jobs.ledger.runs.contains_key("sciver_002"));
        assert!(!jobs.ledger.runs.contains_key("sciint_005"));
        assert_eq!(jobs.ledger.runs.len(), 3);

        let r1 = jobs.ledger.get("sciver_001").unwrap();
        assert_eq!(r1.status, RunStatus::Running);
        assert_eq!(r1.session_id, "verif_001");
        assert_eq!(r1.op_id, Some(UniqueId { generation: 2, seq: 10 }));
        assert_eq!(r1.meta.notes, "check doi");

        let r3 = jobs.ledger.get("sciver_003").unwrap();
        assert_eq!(r3.status, RunStatus::Cancelling);
        assert_eq!(r3.op_id, Some(UniqueId { generation: 2, seq: 11 }));

        let r4 = jobs.ledger.get("sciask_004").unwrap();
        assert_eq!(r4.status, RunStatus::Completed);
        assert_eq!(r4.meta.job_type, "ask");
        assert_eq!(r4.meta.buffer_kind, "fulltext");
        assert_eq!(r4.meta.text_sha256, "abc123");
        assert_eq!(r4.meta.question_count, 3);
        assert!(r4.meta.is_resume);
        assert_eq!(r4.meta.contract_seq, 2);
        assert_eq!(r4.meta.finished_seq, Some(5));

        assert_eq!(jobs.scan_seq, 7);
        assert_eq!(jobs.scan_plans.len(), 1);
        assert_eq!(jobs.pending_reader_reports.get("k").map(String::as_str), Some("v"));

        // New format roundtrips losslessly
        let roundtripped = WorkbenchJobsState::from_json(&jobs.to_json());
        assert_eq!(roundtripped, jobs);
    }

    #[test]
    fn managed_ledger_launch_completion_cancel_exited_and_reconcile() {
        let mut jobs = WorkbenchJobsState::default();
        let op_ver = UniqueId { generation: 1, seq: 10 };
        let op_ask = UniqueId { generation: 1, seq: 11 };
        let op_sus = UniqueId { generation: 1, seq: 12 };
        let op_can = UniqueId { generation: 1, seq: 13 };
        let op_orp = UniqueId { generation: 1, seq: 14 };

        start_test_run(&mut jobs, "sciver_001", "verif_001", op_ver, "verify", "src_01");
        start_test_run(&mut jobs, "sciask_002", "read_002", op_ask, "ask", "src_02");
        start_test_run(&mut jobs, "sciask_003", "read_003", op_sus, "ask", "src_03");
        start_test_run(&mut jobs, "sciver_004", "verif_004", op_can, "verify", "src_04");
        start_test_run(&mut jobs, "sciver_005", "verif_005", op_orp, "verify", "src_05");

        // 1. Verifier completes with published_result=true and valid verification_report JSON
        let child_res = json_obj([
            ("v", json_u64(1)),
            ("contract_seq", json_u64(1)),
            ("ok", JsonValue::Bool(true)),
            ("summary", json_str("Verified src_01")),
            (
                "outputs",
                json_obj([(
                    "verification_report",
                    json_str(r#"{"verification_status":"verified","reason":"2 sources matched"}"#),
                )]),
            ),
        ]);
        let ver_frame = json_obj([
            ("kind", json_str("terminal")),
            (
                "outcome",
                json_obj([
                    ("status", json_str("completed")),
                    (
                        "res",
                        json_obj([(
                            "ok",
                            json_obj([
                                ("session_id", json_str("verif_001")),
                                (
                                    "output_base64",
                                    json_str(encode_base64(stringify_json(&child_res).as_bytes())),
                                ),
                                ("persisted", JsonValue::Bool(true)),
                                ("published_result", JsonValue::Bool(true)),
                            ]),
                        )]),
                    ),
                ]),
            ),
        ]);
        let ev_ver = jobs
            .ledger
            .on_io_json(EFFECT_ID_RUN_SESSION, op_ver, &ver_frame)
            .unwrap()
            .expect("verifier terminal event");
        let ManagedEvent::Terminal {
            outcome: ver_outcome,
            ..
        } = ev_ver
        else {
            panic!("expected terminal");
        };
        assert!(matches!(ver_outcome, TerminalOutcome::Completed { .. }));
        assert_eq!(jobs.ledger.get("sciver_001").unwrap().status, RunStatus::Completed);

        // 2. Human `/suspend` on attached reader child (`published_result == false`, NOT cancelling)
        //    settles as `TerminalOutcome::Exited`, NOT `Completed`, surfacing `exit_reason`!
        let sus_frame = json_obj([
            ("kind", json_str("terminal")),
            (
                "outcome",
                json_obj([
                    ("status", json_str("completed")),
                    (
                        "res",
                        json_obj([(
                            "ok",
                            json_obj([
                                ("session_id", json_str("read_003")),
                                ("persisted", JsonValue::Bool(true)),
                                ("exit_reason", json_str("suspended by user (/suspend)")),
                                ("published_result", JsonValue::Bool(false)),
                            ]),
                        )]),
                    ),
                ]),
            ),
        ]);
        let ev_sus = jobs
            .ledger
            .on_io_json(EFFECT_ID_RUN_SESSION, op_sus, &sus_frame)
            .unwrap()
            .expect("suspended terminal event");
        let ManagedEvent::Terminal {
            outcome: sus_outcome,
            ..
        } = ev_sus
        else {
            panic!("expected terminal");
        };
        assert_eq!(
            sus_outcome,
            TerminalOutcome::Exited {
                session_id: String::from("read_003"),
                exit_reason: Some(String::from("suspended by user (/suspend)")),
                persisted: true,
            }
        );
        assert_eq!(jobs.ledger.get("sciask_003").unwrap().status, RunStatus::Exited);
        let sus_report = format_reader_non_ok_report("src_03", "sciask_003", &sus_outcome, None);
        assert_eq!(
            sus_report,
            "[Science reader exited | src_03 | job_id=sciask_003]\nsuspended by user (/suspend)"
        );

        // Verifier ingest on Exited also propagates `exit_reason` and is NOT treated as completion
        let rt = WorkbenchRuntime::default();
        let ver_sus_payload = build_verifier_ingest_payload(
            "sciver_sus",
            "src_03",
            &sus_outcome,
            None,
            None,
            "/tmp/work",
            &rt,
        );
        assert_eq!(
            ver_sus_payload.get("outcome").and_then(JsonValue::as_str),
            Some("failed")
        );
        assert_eq!(
            ver_sus_payload.get("reason").and_then(JsonValue::as_str),
            Some("suspended by user (/suspend)")
        );

        // 3. Cancel controllable session marks `Cancelling` and returns op_to_cancel
        let cancel_req = json_obj([
            ("request_id", json_u64(99)),
            ("owner_kind", json_str("science_verifier")),
            ("handle", json_str("sciver_004")),
            ("reason", json_str("cancelled by user")),
        ]);
        let decision = jobs
            .ledger
            .process_cancel_controllable("science_verifier", &cancel_req)
            .unwrap()
            .expect("matched verifier cancel");
        assert_eq!(decision.op_to_cancel, Some(op_can));
        assert_eq!(jobs.ledger.get("sciver_004").unwrap().status, RunStatus::Cancelling);

        // 4. Restore/reload reconciliation against host `ops_json()`:
        //    - `op_ask` is still live -> preserved as `Running`
        //    - `op_can` (`Cancelling`) is gone -> settles to `Cancelled`
        //    - `op_orp` (`Running`) is gone -> settles to `Orphaned`
        let live_ops_json = parse_json_str(
            r#"[{"op_id": "1:11", "owner": "science_workbench.coordinator", "effect_id": "ms.session.run", "cancelling": false}]"#,
        )
        .unwrap();
        let live_ops = parse_live_ops_json(&live_ops_json);
        let rec_evs = jobs
            .ledger
            .on_session_started_with_ops(&SessionOrigin::Restored, &live_ops);
        assert_eq!(rec_evs.len(), 2);
        assert_eq!(jobs.ledger.get("sciask_002").unwrap().status, RunStatus::Running);
        assert_eq!(jobs.ledger.get("sciver_004").unwrap().status, RunStatus::Cancelled);
        assert_eq!(jobs.ledger.get("sciver_005").unwrap().status, RunStatus::Orphaned);

        // Cancelled & Orphaned verifier ingest payloads use `fallback_status = "unverified"`
        let can_outcome = TerminalOutcome::Cancelled {
            session_id: String::from("verif_004"),
            persisted: false,
        };
        let can_payload = build_verifier_ingest_payload(
            "sciver_004",
            "src_04",
            &can_outcome,
            None,
            None,
            "/tmp/work",
            &rt,
        );
        assert_eq!(
            can_payload.get("fallback_status").and_then(JsonValue::as_str),
            Some("unverified")
        );
        assert_eq!(
            can_payload.get("reason").and_then(JsonValue::as_str),
            Some("Verification cancelled before completion.")
        );

        // 5. Stopping `Leave` preserves live `RunSession`, while `Terminate` marks `Cancelling`
        let (leave_cancel, _) = jobs.ledger.on_stopping_pure(ShutdownMode::Leave);
        assert!(leave_cancel.is_empty());
        assert_eq!(jobs.ledger.get("sciask_002").unwrap().status, RunStatus::Running);

        let (term_cancel, _) = jobs.ledger.on_stopping_pure(ShutdownMode::Terminate);
        assert_eq!(term_cancel, vec![op_ask]);
        assert_eq!(jobs.ledger.get("sciask_002").unwrap().status, RunStatus::Cancelling);

        // 6. `SessionStarted(Forked)` auto-clears the entire ledger
        let fork_evs = jobs.ledger.on_session_started_with_ops(
            &SessionOrigin::Forked {
                parent_id: String::from("parent-1"),
            },
            &BTreeSet::new(),
        );
        assert!(fork_evs.is_empty());
        assert!(jobs.ledger.runs.is_empty());
    }

    #[test]
    fn required_reload_tags_strictly_tracks_queued_verifiers_only() {
        let mut jobs = WorkbenchJobsState::default();
        assert!(
            collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &jobs)
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Live `ms.session.run` ops in `ledger` are guarded by Part I's `ReloadGuard`,
        // so `collect_required_reload_tags` stays empty when only ledger runs exist.
        start_test_run(
            &mut jobs,
            "sciver_001",
            "verif_001",
            UniqueId { generation: 1, seq: 1 },
            "verify",
            "src_01",
        );
        assert!(
            collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &jobs)
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Unlaunched `queued_verifiers` DO contribute the coordinator's unique tag.
        jobs.queued_verifiers.insert(
            String::from("sciver_q1"),
            QueuedVerifierJob {
                job_id: String::from("sciver_q1"),
                source_id: String::from("src_02"),
                source_label: String::from("src_02"),
                child_session_id: String::from("verif_q1"),
                notes: String::new(),
                profile: String::new(),
                summary: String::from("Queued"),
                created_seq: 2,
            },
        );
        let out = collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &jobs);
        let arr = out.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(
            arr[0].get("tag").and_then(JsonValue::as_str),
            Some(TAG_SCIENCE_WORKBENCH_COORDINATOR)
        );
        assert_eq!(
            arr[0].get("reason").and_then(JsonValue::as_str),
            Some("1 queued science verifier job(s) waiting for a slot")
        );
    }

    #[test]
    fn controllable_sessions_and_interrupt_sources_merge_ledger_queued_and_scans() {
        let mut jobs = WorkbenchJobsState::default();
        start_test_run(
            &mut jobs,
            "sciver_001",
            "verif_001",
            UniqueId { generation: 1, seq: 10 },
            "verify",
            "src_01",
        );
        jobs.queued_verifiers.insert(
            String::from("sciver_002"),
            QueuedVerifierJob {
                job_id: String::from("sciver_002"),
                source_id: String::from("src_02"),
                source_label: String::from("src_02"),
                child_session_id: String::from("verif_002"),
                notes: String::new(),
                profile: String::new(),
                summary: String::from("Queued #1"),
                created_seq: 2,
            },
        );
        let mut rt = WorkbenchRuntime::default();
        rt.active_scans.insert(
            String::from("scan_abstracts_1"),
            json_obj([("total", json_u64(10)), ("done", json_u64(4))]),
        );

        let ctrl = collect_controllable_sessions(&jobs, &rt);
        let ctrl_arr = ctrl.as_array().unwrap();
        assert_eq!(ctrl_arr.len(), 3);
        let handles: BTreeSet<&str> = ctrl_arr
            .iter()
            .filter_map(|e| e.get("handle").and_then(JsonValue::as_str))
            .collect();
        assert_eq!(
            handles,
            BTreeSet::from(["sciver_001", "sciver_002", "scan_abstracts_1"])
        );

        let srcs = active_interrupt_sources(&jobs, &rt);
        assert_eq!(srcs.as_array().unwrap().len(), 3);
    }

    #[test]
    fn legacy_launching_verifier_orphans_on_restore_and_non_objects_are_ignored() {
        let legacy_json = parse_json_str(
            r#"{
                "active_jobs": {
                    "sciver_launching": {
                        "job_id": "sciver_launching",
                        "job_type": "verify",
                        "source_id": "src_launch",
                        "child_session_id": "verif_launch",
                        "status": "launching",
                        "created_seq": 1
                    },
                    "sciver_queued": {
                        "job_id": "sciver_queued",
                        "job_type": "verify",
                        "source_id": "src_queued",
                        "child_session_id": "verif_queued",
                        "status": "queued",
                        "created_seq": 2
                    },
                    "corrupt_null": null,
                    "corrupt_str": "not-an-object",
                    "corrupt_arr": [1, 2, 3]
                }
            }"#,
        )
        .unwrap();

        let mut jobs = WorkbenchJobsState::from_json(&legacy_json);

        // Only `queued` migrates to `queued_verifiers`; malformed entries are skipped.
        assert_eq!(jobs.queued_verifiers.len(), 1);
        assert!(jobs.queued_verifiers.contains_key("sciver_queued"));
        assert!(!jobs.queued_verifiers.contains_key("sciver_launching"));

        // `launching` with `active_op_id == None` migrates into `ledger` as `Running` (`op_id: None`).
        assert_eq!(jobs.ledger.runs.len(), 1);
        let run = jobs.ledger.get("sciver_launching").expect("launching in ledger");
        assert_eq!(run.status, RunStatus::Running);
        assert_eq!(run.op_id, None);

        // Restore reconciliation immediately settles it to `Orphaned`, resetting source to `unverified`.
        let evs = jobs
            .ledger
            .on_session_started_with_ops(&SessionOrigin::Restored, &BTreeSet::new());
        assert_eq!(evs.len(), 1);
        let ManagedEvent::Terminal { handle, outcome, .. } = &evs[0] else {
            panic!("expected terminal orphaned event");
        };
        assert_eq!(handle, "sciver_launching");
        assert!(matches!(outcome, TerminalOutcome::Orphaned { .. }));
        assert_eq!(
            jobs.ledger.get("sciver_launching").unwrap().status,
            RunStatus::Orphaned
        );

        let rt = WorkbenchRuntime::default();
        let payload = build_verifier_ingest_payload(
            "sciver_launching",
            "src_launch",
            outcome,
            None,
            None,
            "",
            &rt,
        );
        assert_eq!(
            payload.get("outcome").and_then(JsonValue::as_str),
            Some("failed")
        );
        assert_eq!(
            payload.get("fallback_status").and_then(JsonValue::as_str),
            Some("unverified")
        );
    }

    #[test]
    fn verifier_pool_claim_always_releases_missing_or_untracked_slots() {
        let mut jobs = WorkbenchJobsState::default();
        jobs.queued_verifiers.insert(
            String::from("sciver_ok"),
            QueuedVerifierJob {
                job_id: String::from("sciver_ok"),
                source_id: String::from("src_ok"),
                source_label: String::from("src_ok"),
                child_session_id: String::from("verif_ok"),
                notes: String::new(),
                profile: String::new(),
                summary: String::from("Queued"),
                created_seq: 1,
            },
        );
        jobs.queued_verifiers.insert(
            String::from("sciver_local_missing"),
            QueuedVerifierJob {
                job_id: String::from("sciver_local_missing"),
                source_id: String::from("src_gone"),
                source_label: String::from("src_gone"),
                child_session_id: String::from("verif_gone"),
                notes: String::new(),
                profile: String::new(),
                summary: String::from("Queued"),
                created_seq: 2,
            },
        );

        let claimed = vec![
            json_obj([
                ("job_id", json_str("sciver_ok")),
                ("source_id", json_str("src_ok")),
                ("missing_source", JsonValue::Bool(false)),
                ("source", json_obj([("id", json_str("src_ok"))])),
            ]),
            json_obj([
                ("job_id", json_str("sciver_local_missing")),
                ("source_id", json_str("src_gone")),
                ("missing_source", JsonValue::Bool(true)),
            ]),
            json_obj([
                ("job_id", json_str("sciver_untracked_missing")),
                ("source_id", json_str("src_gone_2")),
                ("missing_source", JsonValue::Bool(true)),
            ]),
            json_obj([
                ("job_id", json_str("sciver_untracked_present")),
                ("source_id", json_str("src_other")),
                ("missing_source", JsonValue::Bool(false)),
            ]),
        ];

        let plan = plan_verifier_pool_claims(&claimed, &mut jobs);
        assert!(plan.jobs_dirty);
        assert!(jobs.queued_verifiers.is_empty());
        assert_eq!(plan.to_launch.len(), 1);
        assert_eq!(plan.to_launch[0].0.job_id, "sciver_ok");
        assert_eq!(
            plan.to_release,
            vec![
                String::from("sciver_local_missing"),
                String::from("sciver_untracked_missing"),
                String::from("sciver_untracked_present"),
            ]
        );
    }

    #[test]
    fn verifier_reset_ingest_request_resets_status_to_unverified() {
        let req = build_verifier_reset_ingest_request(
            "corpus_a",
            "sciver_009",
            "src_09",
            "Failed to launch science-verifier session: boom",
            4096,
        );
        assert_eq!(req.get("action").and_then(JsonValue::as_str), Some("mutate"));
        assert_eq!(
            req.get("corpus_key").and_then(JsonValue::as_str),
            Some("corpus_a")
        );
        assert_eq!(
            req.get("op").and_then(JsonValue::as_str),
            Some("ingest_verification")
        );
        let payload = req.get("payload").expect("payload");
        assert_eq!(
            payload.get("source_id").and_then(JsonValue::as_str),
            Some("src_09")
        );
        assert_eq!(
            payload.get("job_id").and_then(JsonValue::as_str),
            Some("sciver_009")
        );
        assert_eq!(
            payload.get("outcome").and_then(JsonValue::as_str),
            Some("failed")
        );
        assert_eq!(
            payload.get("fallback_status").and_then(JsonValue::as_str),
            Some("unverified")
        );
    }

    #[test]
    fn cancel_missing_op_settles_immediately_with_terminal_event() {
        let mut jobs = WorkbenchJobsState::default();
        let op_missing = UniqueId {
            generation: 1,
            seq: 42,
        };
        start_test_run(
            &mut jobs,
            "sciver_missing",
            "verif_missing",
            op_missing,
            "verify",
            "src_42",
        );

        let cancel_req = json_obj([
            ("request_id", json_u64(77)),
            ("owner_kind", json_str("science_verifier")),
            ("handle", json_str("sciver_missing")),
            ("reason", json_str("cancelled by user")),
        ]);
        let decision = jobs
            .ledger
            .process_cancel_controllable_with_ops("science_verifier", &cancel_req, &BTreeSet::new())
            .unwrap()
            .expect("matched verifier cancel");
        assert_eq!(decision.op_to_cancel, None);
        assert_eq!(
            jobs.ledger.get("sciver_missing").unwrap().status,
            RunStatus::Cancelled
        );
        let Some(ManagedEvent::Terminal {
            handle, outcome, ..
        }) = decision.settled
        else {
            panic!("expected immediate settled Terminal event when op is absent");
        };
        assert_eq!(handle, "sciver_missing");
        assert!(matches!(outcome, TerminalOutcome::Cancelled { .. }));
    }

    #[test]
    fn ask_source_resume_requires_non_empty_sha_and_spawn_accepts_ok_casing() {
        let mut jobs = WorkbenchJobsState::default();
        let prev_empty_sha = LastReaderRecord {
            session_id: String::from("read_prev"),
            text_sha256: String::new(),
            buffer_kind: String::from("fulltext"),
            contract_seq: 1,
        };
        assert_eq!(
            select_reader_resume_target(true, Some(&prev_empty_sha), "", "fulltext", &jobs),
            None,
            "empty text_sha must never match previous empty text_sha256"
        );

        let prev_valid = LastReaderRecord {
            session_id: String::from("read_prev"),
            text_sha256: String::from("sha256_abc"),
            buffer_kind: String::from("fulltext"),
            contract_seq: 2,
        };
        assert_eq!(
            select_reader_resume_target(
                true,
                Some(&prev_valid),
                "sha256_abc",
                "fulltext",
                &jobs
            ),
            Some((String::from("read_prev"), 3))
        );

        // If the previous reader session is currently active in the ledger, do not resume it.
        start_test_run(
            &mut jobs,
            "sciask_busy",
            "read_prev",
            UniqueId { generation: 1, seq: 9 },
            "ask",
            "src_01",
        );
        assert_eq!(
            select_reader_resume_target(
                true,
                Some(&prev_valid),
                "sha256_abc",
                "fulltext",
                &jobs
            ),
            None
        );

        // Spawn response parsing accepts both `"ok"` and `"Ok"`.
        let lower = json_obj([("ok", json_obj([("session_id", json_str("iread_1"))]))]);
        let upper = json_obj([("Ok", json_obj([("session_id", json_str("iread_2"))]))]);
        let err = json_obj([("err", json_str("failed"))]);
        assert_eq!(
            extract_spawn_ok_info(Some(&lower))
                .and_then(|v| v.get("session_id"))
                .and_then(JsonValue::as_str),
            Some("iread_1")
        );
        assert_eq!(
            extract_spawn_ok_info(Some(&upper))
                .and_then(|v| v.get("session_id"))
                .and_then(JsonValue::as_str),
            Some("iread_2")
        );
        assert!(extract_spawn_ok_info(Some(&err)).is_none());
        assert!(extract_spawn_ok_info(None).is_none());
    }
}
