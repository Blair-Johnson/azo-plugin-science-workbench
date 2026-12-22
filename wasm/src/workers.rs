#![forbid(unsafe_code)]

//! Visible worker orchestration for Science Workbench:
//! - `verify_source`: tree-scoped `science.corpus.verifier_pool` FIFO queue + `science-verifier` child via `ms.session.run`
//! - `ask_source`: `science-reader` child via `ms.session.run` (`fresh` or `resume_last` when SHA-256 unchanged),
//!   untruncated report delivery via `l1.interrupts.format_channel` (`"science_reader_report"`)
//! - Interactive reader (`a` key): `ms.session.spawn` + `l3.frontend.set_attach`
//! - `l2.session_control` (`collect_sessions` / `cancel_session`), `l1.interrupts.active_sources`,
//!   `l1.context.working_set`, `ms.resolve_owned_child`, and restore reconciliation.

use std::collections::{BTreeMap, BTreeSet};

use azo_plugin_sdk::{
    JsonValue, UniqueId, cancel, decode_base64, emit_json, encode_base64, json_i64, json_obj,
    json_str, json_u64, ops_json, parse_json_str, session_id, stringify_json, submit_json,
};

use crate::citations::sync_summary_and_reproject;
use crate::panels::{emit_panel_notice_with_severity, request_panel_refresh};
use crate::prompts::format_local_tools_guidance;
use crate::state::{
    CHANNEL_READER_REPORT, CHANNEL_SCIENCE, DIRECT_LAUNCH_INLINE_BYTES, EFFECT_SCIENCE_STORE,
    LastReaderRecord, MODE_READER, MODE_VERIFIER, PARAM_READER_SOURCE, PendingToolCall,
    WorkbenchJobsState, WorkbenchRuntime, WorkbenchState, WorkerJobRecord, current_session_cwd,
    sha256_hex,
};
use crate::subagent_wire::{
    ChildContractWire, FinishLifecycleWire, PARAM_KEY_SUBAGENT_CONTRACT, WIRE_KIND_SUBAGENT_START,
    decode_child_result, encode_child_contract, encode_start_payload,
};

pub const VERIFIER_DRAIN_POLL_MS: u64 = 1_000;

fn effective_root_sid(rt: &WorkbenchRuntime, st: &WorkbenchState) -> String {
    if !rt.root_session_id.trim().is_empty() {
        return rt.root_session_id.trim().to_string();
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
    let title = src.get("title").and_then(JsonValue::as_str).unwrap_or("(missing)");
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
                let mut to_launch: Vec<(String, String, String, String, String, JsonValue)> =
                    Vec::new();
                let mut to_release: Vec<String> = Vec::new();
                let mut jobs_dirty = false;

                if let Some(claimed) = r.get("claimed").and_then(JsonValue::as_array) {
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
                        let Some(job_rec) = jobs.active_jobs.get_mut(&job_id) else {
                            // Local job already cancelled/removed; release claimed slot.
                            if !missing {
                                to_release.push(job_id);
                            }
                            continue;
                        };
                        if !job_rec.is_active() || job_rec.status == "cancelling" {
                            if !missing {
                                to_release.push(job_id);
                            }
                            continue;
                        }
                        if missing {
                            job_rec.status = String::from("failed");
                            job_rec.error = format!(
                                "Source [{source_id}] was removed before verification could start."
                            );
                            job_rec.active_op_id = None;
                            jobs_dirty = true;
                            to_release.push(job_id);
                            continue;
                        }
                        job_rec.status = String::from("launching");
                        job_rec.summary = format!("Launching science-verifier worker for [{source_id}]");
                        let child_sid = job_rec.child_session_id.clone();
                        let notes = job_rec.notes.clone();
                        let profile = if job_rec.profile.is_empty() {
                            rt.config.profile_verifier.clone()
                        } else {
                            job_rec.profile.clone()
                        };
                        let src = item
                            .get("source")
                            .cloned()
                            .unwrap_or_else(|| json_obj([("id", json_str(&source_id))]));
                        jobs_dirty = true;
                        to_launch.push((job_id, source_id, child_sid, notes, profile, src));
                    }
                }
                if jobs_dirty {
                    jobs.prune_terminal_jobs();
                    jobs.save();
                }
                for rel_jid in to_release {
                    release_verifier_slot(&rel_jid, rt);
                }
                let launched_any = !to_launch.is_empty();
                for (jid, sid, csid, notes, profile, src) in to_launch {
                    launch_verifier_with_source(&jid, &sid, &csid, &notes, &profile, &src, rt);
                }
                let queued = r.get("queued_count").and_then(JsonValue::as_u64).unwrap_or(0);
                let owner_queued = r
                    .get("owner_has_queued")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                let active_cnt = r.get("active_count").and_then(JsonValue::as_u64).unwrap_or(0) as i64;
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
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let notes = meta.get("notes").and_then(JsonValue::as_str).unwrap_or("");
    let profile = meta.get("profile").and_then(JsonValue::as_str).unwrap_or("");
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
            reply(&format!("ERROR: Unknown source_id '{source_id}'."), true, Some("error"));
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
            jobs.active_jobs.insert(
                job_id.to_string(),
                WorkerJobRecord {
                    job_id: job_id.to_string(),
                    job_type: String::from("verify"),
                    source_id: source_id.to_string(),
                    source_label: source_id.to_string(),
                    child_session_id: child_sid.to_string(),
                    status: String::from("queued"),
                    notes: notes.to_string(),
                    profile: profile.to_string(),
                    buffer_kind: String::new(),
                    text_sha256: String::new(),
                    question_count: 0,
                    is_resume: false,
                    contract_seq: 1,
                    active_op_id: None,
                    summary: format!("Queued for verification (position #{pos}, cap={limit})"),
                    error: String::new(),
                    created_seq: st.job_seq,
                    finished_seq: None,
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
            jobs.active_jobs.insert(
                job_id.to_string(),
                WorkerJobRecord {
                    job_id: job_id.to_string(),
                    job_type: String::from("verify"),
                    source_id: source_id.to_string(),
                    source_label: source_id.to_string(),
                    child_session_id: child_sid.to_string(),
                    status: String::from("launching"),
                    notes: notes.to_string(),
                    profile: profile.to_string(),
                    buffer_kind: String::new(),
                    text_sha256: String::new(),
                    question_count: 0,
                    is_resume: false,
                    contract_seq: 1,
                    active_op_id: None,
                    summary: String::from("Launching science-verifier worker"),
                    error: String::new(),
                    created_seq: st.job_seq,
                    finished_seq: None,
                },
            );
            jobs.save();
            let src = r
                .get("source")
                .cloned()
                .unwrap_or_else(|| json_obj([("id", json_str(source_id))]));
            let launched = launch_verifier_with_source(
                job_id, source_id, child_sid, notes, profile, &src, rt,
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
            reply(&format!("ERROR: verifier_pool returned '{msg}'."), true, Some("error"));
        }
    }
}

fn launch_verifier_with_source(
    job_id: &str,
    source_id: &str,
    child_sid: &str,
    notes: &str,
    profile: &str,
    src: &JsonValue,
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
    // `verification_report` strictly in `finalize_verifier_run`.
    let contract = ChildContractWire {
        job_id: job_id.to_string(),
        contract_seq: 1,
        parent_session_id: own_sid,
        root_session_id: root_sid,
        tree_depth: 1,
        task_name: Some(format!("Verify {source_id}")),
        expected_outputs: Vec::new(),
        working_directory: if cwd.is_empty() { None } else { Some(cwd) },
        model_profile_override: if profile.is_empty() {
            None
        } else {
            Some(profile.to_string())
        },
        system_prompt_override: None,
        is_resume: false,
        lifecycle: FinishLifecycleWire::Terminate,
    };

    let contract_b64 = encode_base64(&encode_child_contract(&contract));
    let start_b64 = encode_base64(&encode_start_payload(1, &prompt));

    let spec = json_obj([
        (
            "init",
            json_obj([
                ("kind", json_str("fresh")),
                ("session_id", json_str(child_sid)),
                ("pipeline_id", json_str(MODE_VERIFIER)),
                (
                    "params",
                    json_obj([(PARAM_KEY_SUBAGENT_CONTRACT, json_str(contract_b64))]),
                ),
                (
                    "labels",
                    json_obj([
                        ("session_kind", json_str("subagent")),
                        ("subagent.job_id", json_str(job_id)),
                        ("subagent.profile", json_str(MODE_VERIFIER)),
                        ("science.source_id", json_str(source_id)),
                    ]),
                ),
            ]),
        ),
        (
            "bootstrap",
            JsonValue::Array(vec![json_obj([
                ("kind", json_str(WIRE_KIND_SUBAGENT_START)),
                ("payload_base64", json_str(start_b64)),
                ("headers", json_obj([])),
                ("blob_refs", JsonValue::Array(Vec::new())),
            ])]),
        ),
    ]);

    match submit_json("ms.session.run", &spec) {
        Ok(run_op) => {
            let run_op_wire = run_op.to_wire();
            let mut jobs = WorkbenchJobsState::load();
            if let Some(j) = jobs.active_jobs.get_mut(job_id) {
                j.status = String::from("running");
                j.active_op_id = Some(run_op_wire.clone());
                j.summary = format!("Verifying [{source_id}]...");
            }
            jobs.save();
            rt.in_flight_ops.insert(
                run_op_wire,
                json_obj([
                    ("kind", json_str("verify_session_run")),
                    ("job_id", json_str(job_id)),
                    ("source_id", json_str(source_id)),
                    ("child_session_id", json_str(child_sid)),
                ]),
            );
            true
        }
        Err(_) => {
            release_verifier_slot(job_id, rt);
            let mut jobs = WorkbenchJobsState::load();
            if let Some(j) = jobs.active_jobs.get_mut(job_id) {
                j.status = String::from("failed");
                j.active_op_id = None;
                j.error = String::from("Failed to launch science-verifier session.");
            }
            jobs.prune_terminal_jobs();
            jobs.save();
            false
        }
    }
}

pub fn handle_verify_fetch_source_io(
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
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let notes = meta.get("notes").and_then(JsonValue::as_str).unwrap_or("");
    let profile = meta.get("profile").and_then(JsonValue::as_str).unwrap_or("");
    let op_status = frame
        .get("outcome")
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let mut jobs = WorkbenchJobsState::load();
    let still_active = jobs
        .active_jobs
        .get(job_id)
        .is_some_and(|j| j.is_active() && j.status != "cancelling");
    if op_status != "completed" || !still_active {
        release_verifier_slot(job_id, rt);
        if let Some(j) = jobs.active_jobs.get_mut(job_id)
            && j.is_active()
        {
            j.status = if op_status == "cancelled" {
                String::from("cancelled")
            } else {
                String::from("failed")
            };
            j.active_op_id = None;
            j.error = format!("Source fetch {op_status} before verifier launch.");
        }
        jobs.prune_terminal_jobs();
        jobs.save();
        let mut st = WorkbenchState::load();
        request_panel_refresh(&mut st, rt, false, false, false);
        rt.save();
        return true;
    }

    let src = frame
        .get("outcome")
        .and_then(|o| o.get("res"))
        .and_then(|r| r.get("source"))
        .cloned()
        .unwrap_or_else(|| json_obj([("id", json_str(source_id))]));
    let _ = launch_verifier_with_source(job_id, source_id, child_sid, notes, profile, &src, rt);
    rt.save();
    true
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

/// Builds the `params` map for an `ask_source` `ms.session.run` init (`fresh` or `restore`).
///
/// Always includes `PARAM_READER_SOURCE` whenever `!inline_in_prompt` (i.e. the paper exceeds
/// `DIRECT_LAUNCH_INLINE_BYTES` and is hydrated into the reader's system prompt), regardless of
/// `is_resume`, so follow-up `ask_source(..., resume_last=true)` calls never wipe the hydrated
/// paper param on restore.
pub fn build_ask_session_params(
    contract_b64: &str,
    corpus_key: &str,
    source_id: &str,
    buffer_kind: &str,
    text_len: usize,
    own_sid: &str,
    root_sid: &str,
) -> (bool, BTreeMap<String, JsonValue>) {
    let inline_in_prompt = text_len <= DIRECT_LAUNCH_INLINE_BYTES;
    let mut params = BTreeMap::new();
    params.insert(
        String::from(PARAM_KEY_SUBAGENT_CONTRACT),
        json_str(contract_b64),
    );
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
        params.insert(
            String::from(PARAM_READER_SOURCE),
            json_str(encode_base64(reader_param.as_bytes())),
        );
    }
    (inline_in_prompt, params)
}

pub fn handle_ask_prepare_io(op_id_str: &str, frame: &JsonValue, rt: &mut WorkbenchRuntime) -> bool {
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
        let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
        let raw_source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
        let Some(r) = res else {
            emit_panel_notice_with_severity(panel_id, "Failed to prepare interactive reader.", "error");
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

        let spawn_spec = json_obj([
            (
                "init",
                json_obj([
                    ("kind", json_str("fresh")),
                    ("session_id", json_str(&child_sid)),
                    ("pipeline_id", json_str(MODE_READER)),
                    ("persistence", json_obj([("kind", json_str("durable"))])),
                    (
                        "params",
                        json_obj([(
                            PARAM_READER_SOURCE,
                            json_str(encode_base64(reader_param.as_bytes())),
                        )]),
                    ),
                    (
                        "labels",
                        json_obj([
                            ("session_kind", json_str("science_interactive_reader")),
                            ("science.source_id", json_str(source_id)),
                        ]),
                    ),
                ]),
            ),
            ("bootstrap", JsonValue::Array(Vec::new())),
        ]);
        match submit_json("ms.session.spawn", &spawn_spec) {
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
    let batch_id = meta.get("batch_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_id = meta.get("call_id").and_then(JsonValue::as_str).unwrap_or("");
    let call_index = meta.get("call_index").and_then(JsonValue::as_u64).unwrap_or(0) as usize;
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let profile = meta.get("profile").and_then(JsonValue::as_str).unwrap_or("");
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
    let existing_jobs = WorkbenchJobsState::load();
    let job_id = allocate_job_id("sciask", &mut st);
    let prev_reader = st.last_reader_by_source.get(source_id).cloned();
    let (child_sid, is_resume, contract_seq) = if resume_last
        && let Some(prev) = prev_reader
        && !prev.session_id.is_empty()
        && prev.text_sha256 == text_sha
        && prev.buffer_kind == buffer_kind
        && !existing_jobs
            .active_jobs
            .values()
            .any(|j| j.is_active() && j.child_session_id == prev.session_id)
    {
        (prev.session_id, true, prev.contract_seq.saturating_add(1).max(2))
    } else {
        (worker_session_id("read", &job_id, source_id), false, 1)
    };
    st.save();

    let root_sid = effective_root_sid(rt, &st);
    let own_sid = session_id().unwrap_or_else(|| root_sid.clone());
    let cwd = current_session_cwd();
    let contract = ChildContractWire {
        job_id: job_id.clone(),
        contract_seq,
        parent_session_id: own_sid.clone(),
        root_session_id: root_sid.clone(),
        tree_depth: 1,
        task_name: Some(format!("Read {source_id} ({}q)", questions.len())),
        expected_outputs: vec![String::from("answers")],
        working_directory: if cwd.is_empty() { None } else { Some(cwd) },
        model_profile_override: if profile.is_empty() {
            None
        } else {
            Some(profile.to_string())
        },
        system_prompt_override: None,
        is_resume,
        lifecycle: FinishLifecycleWire::Terminate,
    };

    let contract_b64 = encode_base64(&encode_child_contract(&contract));
    let (inline_in_prompt, params) = build_ask_session_params(
        &contract_b64,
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
    let start_b64 = encode_base64(&encode_start_payload(contract_seq, &prompt));

    let labels = json_obj([
        ("session_kind", json_str("subagent")),
        ("subagent.job_id", json_str(&job_id)),
        ("subagent.profile", json_str(MODE_READER)),
        ("science.source_id", json_str(source_id)),
    ]);

    let init = if is_resume {
        json_obj([
            ("kind", json_str("restore")),
            ("session_id", json_str(&child_sid)),
            ("pipeline_id", json_str(MODE_READER)),
            ("params", JsonValue::Object(params)),
            ("labels", labels),
        ])
    } else {
        json_obj([
            ("kind", json_str("fresh")),
            ("session_id", json_str(&child_sid)),
            ("pipeline_id", json_str(MODE_READER)),
            ("params", JsonValue::Object(params)),
            ("labels", labels),
        ])
    };

    let spec = json_obj([
        ("init", init),
        (
            "bootstrap",
            JsonValue::Array(vec![json_obj([
                ("kind", json_str(WIRE_KIND_SUBAGENT_START)),
                ("payload_base64", json_str(start_b64)),
                ("headers", json_obj([])),
                ("blob_refs", JsonValue::Array(Vec::new())),
            ])]),
        ),
    ]);

    match submit_json("ms.session.run", &spec) {
        Ok(run_op) => {
            let run_op_wire = run_op.to_wire();
            let mut jobs = WorkbenchJobsState::load();
            jobs.active_jobs.insert(
                job_id.clone(),
                WorkerJobRecord {
                    job_id: job_id.clone(),
                    job_type: String::from("ask"),
                    source_id: source_id.to_string(),
                    source_label: source_id.to_string(),
                    child_session_id: child_sid.clone(),
                    status: String::from("running"),
                    notes: String::new(),
                    profile: profile.to_string(),
                    buffer_kind: buffer_kind.to_string(),
                    text_sha256: text_sha.to_string(),
                    question_count: questions.len() as u64,
                    is_resume,
                    contract_seq,
                    active_op_id: Some(run_op_wire.clone()),
                    summary: format!("Reading [{source_id}] ({} question(s))...", questions.len()),
                    error: String::new(),
                    created_seq: st.job_seq,
                    finished_seq: None,
                },
            );
            jobs.save();
            rt.in_flight_ops.insert(
                run_op_wire,
                json_obj([
                    ("kind", json_str("ask_session_run")),
                    ("job_id", json_str(&job_id)),
                    ("source_id", json_str(source_id)),
                    ("child_session_id", json_str(&child_sid)),
                    ("buffer_kind", json_str(buffer_kind)),
                    ("text_sha256", json_str(text_sha)),
                    ("question_count", json_u64(questions.len() as u64)),
                    ("contract_seq", json_u64(contract_seq)),
                ]),
            );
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

// --- Session Run & Spawn Completion Handlers ---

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
    let panel_id = meta.get("panel_id").and_then(JsonValue::as_str).unwrap_or("");
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let res = frame.get("outcome").and_then(|o| o.get("res"));
    if let Some(ok_info) = res.and_then(|r| r.get("ok")) {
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

/// Reconstructs `ms.session.run` completion metadata from a durable `WorkerJobRecord`.
pub fn session_run_meta_from_job(job: &WorkerJobRecord) -> Option<JsonValue> {
    match job.job_type.as_str() {
        "verify" => Some(json_obj([
            ("kind", json_str("verify_session_run")),
            ("job_id", json_str(&job.job_id)),
            ("source_id", json_str(&job.source_id)),
            ("child_session_id", json_str(&job.child_session_id)),
        ])),
        "ask" => Some(json_obj([
            ("kind", json_str("ask_session_run")),
            ("job_id", json_str(&job.job_id)),
            ("source_id", json_str(&job.source_id)),
            ("child_session_id", json_str(&job.child_session_id)),
            (
                "buffer_kind",
                json_str(if job.buffer_kind.is_empty() {
                    "fulltext"
                } else {
                    &job.buffer_kind
                }),
            ),
            ("text_sha256", json_str(&job.text_sha256)),
            ("question_count", json_u64(job.question_count.max(1))),
            ("contract_seq", json_u64(job.contract_seq.max(1))),
        ])),
        _ => None,
    }
}

/// Resolves `ms.session.run` completion metadata first from ephemeral `rt.in_flight_ops`,
/// falling back to durable `WorkbenchJobsState.active_jobs` by `job.active_op_id` so reconciled
/// terminal frames arriving after parent `/reload` or `/suspend` -> `--resume` are never dropped.
pub fn resolve_session_run_meta(
    op_id_str: &str,
    rt: &mut WorkbenchRuntime,
    jobs: &WorkbenchJobsState,
) -> Option<JsonValue> {
    if let Some(meta) = rt.in_flight_ops.remove(op_id_str) {
        return Some(meta);
    }
    jobs.active_jobs
        .values()
        .find(|job| job.active_op_id.as_deref() == Some(op_id_str))
        .and_then(session_run_meta_from_job)
}

/// Matches `azo-subagents/src/orchestrator.rs`: preserve durable active job state ONLY across
/// graceful `ShutdownMode::Leave` when the `ms.session.run` op terminates as `cancelled` or
/// `interrupted` and the job was NOT explicitly being cancelled (`"cancelling"`).
pub fn should_preserve_session_run_on_leave(
    stopping_mode: Option<&str>,
    op_status: &str,
    job_status: Option<&str>,
) -> bool {
    stopping_mode == Some("leave")
        && matches!(op_status, "cancelled" | "interrupted")
        && job_status != Some("cancelling")
}

/// Computes the effective terminal status for a `ms.session.run` job, ensuring that a
/// `"cancelling"` job whose child stopped without publishing a result settles as `"cancelled"`
/// while still allowing a child that won the result-before-stop race to settle as `"completed"`.
pub fn effective_session_run_status<'a>(
    op_status: &'a str,
    was_cancelling: bool,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
) -> &'a str {
    if op_status == "cancelled"
        || (was_cancelling && (decoded.is_none() || op_status != "completed"))
    {
        "cancelled"
    } else {
        op_status
    }
}

pub fn handle_session_run_io(
    op_id_str: &str,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    let jobs = WorkbenchJobsState::load();
    let Some(meta) = rt.in_flight_ops.get(op_id_str).cloned().or_else(|| {
        jobs.active_jobs
            .values()
            .find(|job| job.active_op_id.as_deref() == Some(op_id_str))
            .and_then(session_run_meta_from_job)
    }) else {
        return false;
    };
    let kind = meta.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let job_id = meta.get("job_id").and_then(JsonValue::as_str).unwrap_or("");
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let outcome = frame.get("outcome");
    let status = outcome
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let job_status = jobs.active_jobs.get(job_id).map(|j| j.status.as_str());

    if should_preserve_session_run_on_leave(rt.stopping_mode.as_deref(), status, job_status) {
        return true;
    }

    rt.in_flight_ops.remove(op_id_str);

    let run_ok = outcome
        .and_then(|o| o.get("res"))
        .and_then(|r| r.get("ok"));

    let decoded = run_ok
        .and_then(|ok| ok.get("output_base64"))
        .and_then(JsonValue::as_str)
        .and_then(|b64| decode_base64(b64).ok())
        .and_then(|bytes| decode_child_result(&bytes).ok());

    // Roll up child usage into `l3.usage.record_child`
    if let Some(ref cr) = decoded {
        for u in &cr.usage_entries {
            let _ = emit_json(
                "l3.usage.record_child",
                &json_obj([
                    ("kind", json_str(if kind == "verify_session_run" { "science_verifier" } else { "science_reader" })),
                    ("child_session_id", json_str(child_sid)),
                    (
                        "target",
                        json_obj([
                            ("provider", json_str(&u.target_provider())),
                            ("api", json_str(&u.api)),
                            ("endpoint", json_str(&u.endpoint)),
                            ("model", json_str(&u.model)),
                        ]),
                    ),
                    (
                        "usage",
                        json_obj([
                            ("fresh_input", json_u64(u.fresh_input)),
                            ("cached_input", json_u64(u.cached_input)),
                            ("cache_creation", json_u64(u.cache_creation)),
                            ("output", json_u64(u.output)),
                            ("reasoning", json_u64(u.reasoning)),
                        ]),
                    ),
                    ("llm_calls", json_u64(u.llm_calls)),
                    ("jobs", json_u64(u.jobs.max(1))),
                ]),
            );
        }
    }

    let was_cancelling = job_status == Some("cancelling");
    let effective_status = effective_session_run_status(status, was_cancelling, decoded.as_ref());

    if kind == "verify_session_run" {
        finalize_verifier_run(
            job_id,
            source_id,
            effective_status,
            run_ok,
            decoded.as_ref(),
            rt,
        );
        return true;
    }
    if kind == "ask_session_run" {
        finalize_reader_run(&meta, effective_status, run_ok, decoded.as_ref(), rt);
        return true;
    }
    false
}

impl crate::subagent_wire::ChildUsageWire {
    fn target_provider(&self) -> String {
        if !self.provider.is_empty() {
            self.provider.clone()
        } else {
            self.api.clone()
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
        .and_then(|y| y.as_i64().map(|n| n.to_string()).or_else(|| y.as_str().map(String::from)))
        .unwrap_or_default();
    if title.is_empty() {
        format!("[{sid}]")
    } else if year.is_empty() {
        format!("[{sid}] \"{title}\"")
    } else {
        format!("[{sid}] \"{title}\" ({year})")
    }
}

/// Format a rich verification completion interrupt from `ingest_verification`'s `res["extra"]`,
/// matching legacy `_format_verification_interrupt` in `workers.py`.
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

pub fn verifier_failure_reason(
    op_status: &str,
    run_ok: Option<&JsonValue>,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
) -> String {
    if op_status == "cancelled" {
        return String::from("Verification cancelled before completion.");
    }
    if decoded.is_some_and(|d| d.ok) {
        return String::from(
            "Verification worker exited without a valid JSON verification_report.",
        );
    }
    decoded
        .and_then(|d| d.error.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            run_ok
                .and_then(|o| o.get("exit_reason"))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .map(String::from)
        .unwrap_or_else(|| String::from("Verification worker exited without a report."))
}

pub fn build_verifier_ingest_payload(
    job_id: &str,
    source_id: &str,
    op_status: &str,
    run_ok: Option<&JsonValue>,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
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

    if let (Some(cr), Some(rep)) = (decoded, parsed_report)
        && cr.ok
        && op_status != "cancelled"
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
        let err = verifier_failure_reason(op_status, run_ok, decoded);
        payload.insert("reason".into(), json_str(err));
        payload.insert(
            "fallback_status".into(),
            json_str(if op_status == "cancelled" {
                "unverified"
            } else {
                "failed"
            }),
        );
    }
    payload
}

fn finalize_verifier_run(
    job_id: &str,
    source_id: &str,
    op_status: &str,
    run_ok: Option<&JsonValue>,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
    rt: &mut WorkbenchRuntime,
) {
    let st = WorkbenchState::load();
    let parsed_report = if op_status != "cancelled"
        && let Some(cr) = decoded
        && cr.ok
    {
        cr.outputs
            .get("verification_report")
            .and_then(|raw| extract_verification_report_json(raw))
    } else {
        None
    };

    let mut jobs = WorkbenchJobsState::load();
    if let Some(j) = jobs.active_jobs.get_mut(job_id) {
        j.active_op_id = None;
        j.finished_seq = Some(st.job_seq);
        if op_status == "cancelled" {
            j.status = String::from("cancelled");
        } else if parsed_report.is_some() {
            j.status = String::from("completed");
            j.summary = decoded.map(|d| d.summary.clone()).unwrap_or_default();
        } else {
            j.status = String::from("failed");
            j.error = verifier_failure_reason(op_status, run_ok, decoded);
        }
    }
    jobs.prune_terminal_jobs();
    jobs.save();

    release_verifier_slot(job_id, rt);

    // Build `ingest_verification` CAS mutation payload
    let cwd = current_session_cwd();
    let payload = build_verifier_ingest_payload(
        job_id,
        source_id,
        op_status,
        run_ok,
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
    rt.save();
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
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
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

pub fn format_reader_non_ok_report(
    source_id: &str,
    job_id: &str,
    op_status: &str,
    run_ok: Option<&JsonValue>,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
) -> String {
    if op_status == "cancelled" {
        let reason = run_ok
            .and_then(|o| o.get("exit_reason"))
            .and_then(JsonValue::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Reader worker cancelled before completion.");
        return format!("[Science reader cancelled | {source_id} | job_id={job_id}]\n{reason}");
    }
    let err = decoded
        .and_then(|d| d.error.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            run_ok
                .and_then(|o| o.get("exit_reason"))
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("Reader worker failed.");
    format!("[Science reader failed | {source_id} | job_id={job_id}]\nERROR: {err}")
}

fn finalize_reader_run(
    meta: &JsonValue,
    op_status: &str,
    run_ok: Option<&JsonValue>,
    decoded: Option<&crate::subagent_wire::ChildResultWire>,
    rt: &mut WorkbenchRuntime,
) {
    let job_id = meta.get("job_id").and_then(JsonValue::as_str).unwrap_or("");
    let source_id = meta.get("source_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let buffer_kind = meta
        .get("buffer_kind")
        .and_then(JsonValue::as_str)
        .unwrap_or("fulltext");
    let text_sha = meta
        .get("text_sha256")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let q_count = meta
        .get("question_count")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1);
    let contract_seq = meta
        .get("contract_seq")
        .and_then(JsonValue::as_u64)
        .unwrap_or(1)
        .max(1);

    let mut st = WorkbenchState::load();
    let mut jobs = WorkbenchJobsState::load();

    let ok = decoded.is_some_and(|d| d.ok) && op_status != "cancelled";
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
        format_reader_non_ok_report(source_id, job_id, op_status, run_ok, decoded)
    };

    let run_status = if op_status == "cancelled" {
        "cancelled"
    } else if ok {
        "completed"
    } else {
        "failed"
    };

    if let Some(j) = jobs.active_jobs.get_mut(job_id) {
        j.active_op_id = None;
        j.finished_seq = Some(st.job_seq);
        j.status = String::from(run_status);
        j.summary = decoded.map(|d| d.summary.clone()).unwrap_or_default();
        if !ok {
            j.error = report_body.clone();
        }
    }
    jobs.prune_terminal_jobs();
    jobs.save();

    // Persist reader run log in CAS; let completion handler call `request_panel_refresh`
    // so active panel filters/sorts/BibTeX tabs are preserved.
    let report_buf_id = if ok {
        format!("reader_report_{job_id}")
    } else {
        String::new()
    };
    let err_for_log = if ok { String::new() } else { report_body.clone() };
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
                    ("status", json_str(run_status)),
                    ("buffer_kind", json_str(buffer_kind)),
                    ("question_count", json_u64(q_count)),
                    ("buffer_id", json_str(&report_buf_id)),
                    ("child_session_id", json_str(child_sid)),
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
    rt.save();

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
    let has_queued = jobs
        .active_jobs
        .values()
        .any(|j| j.job_type == "verify" && j.status == "queued");
    if has_queued {
        request_verifier_queue_drain(rt);
        arm_verifier_drain_timer(rt, true);
    }
    rt.save();
    true
}

// --- Restore Reconciliation ---

/// Extracts currently live `ms.session.run` wire `op_id`s from host `ops_json()` output.
pub fn live_run_op_ids_from_ops_json(ops: &JsonValue) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if let Some(arr) = ops.as_array() {
        for entry in arr {
            if entry.get("effect_id").and_then(JsonValue::as_str) == Some("ms.session.run")
                && let Some(op_id) = entry.get("op_id").and_then(JsonValue::as_str)
                && !op_id.is_empty()
            {
                out.insert(op_id.to_string());
            }
        }
    }
    out
}

fn current_live_run_op_ids() -> Option<BTreeSet<String>> {
    ops_json().ok().map(|v| live_run_op_ids_from_ops_json(&v))
}

/// Mirrors live reconciled `ms.session.run` ops from durable `WorkbenchJobsState.active_jobs`
/// back into ephemeral `rt.in_flight_ops` without modifying `job.active_op_id`.
pub fn rehydrate_live_run_ops_with(
    rt: &mut WorkbenchRuntime,
    jobs: &WorkbenchJobsState,
    live_run_ops: &BTreeSet<String>,
) -> usize {
    let mut count = 0;
    for job in jobs.active_jobs.values() {
        if !job.is_active() {
            continue;
        }
        if let Some(op_wire) = job.active_op_id.as_deref()
            && live_run_ops.contains(op_wire)
            && !rt.in_flight_ops.contains_key(op_wire)
            && let Some(meta) = session_run_meta_from_job(job)
        {
            rt.in_flight_ops.insert(op_wire.to_string(), meta);
            count += 1;
        }
    }
    count
}

pub fn rehydrate_live_run_ops(rt: &mut WorkbenchRuntime) {
    let Some(live_run_ops) = current_live_run_op_ids() else {
        return;
    };
    if live_run_ops.is_empty() {
        return;
    }
    let jobs = WorkbenchJobsState::load();
    let _ = rehydrate_live_run_ops_with(rt, &jobs, &live_run_ops);
}

/// Selects active jobs that need a fallback `ms.session.inspect` probe on restore.
///
/// Jobs whose `active_op_id` is already live in `live_run_ops` are owned by
/// `SessionDriver::reconcile` (`attach_or_resume_run`) and MUST NOT be probed/orphaned
/// or have their `active_op_id` overwritten with a watch op.
pub fn jobs_needing_restore_inspect(
    jobs: &WorkbenchJobsState,
    live_run_ops: &BTreeSet<String>,
) -> Vec<WorkerJobRecord> {
    let mut out = Vec::new();
    for job in jobs.active_jobs.values() {
        if !job.is_active() || job.status == "queued" || job.child_session_id.is_empty() {
            continue;
        }
        if job
            .active_op_id
            .as_deref()
            .is_some_and(|op| live_run_ops.contains(op))
        {
            continue;
        }
        out.push(job.clone());
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReconcileInspectDecision {
    /// Leave the durable job active and preserve `job.active_op_id` untouched.
    Preserve,
    /// Child is running or stopping without a live reconciled `ms.session.run` op; attach a
    /// fallback `ms.session.watch` tracked only in `rt.in_flight_ops` (never overwriting
    /// `job.active_op_id`).
    WatchRunning,
    /// Child is definitively closed with an outcome and no live `ms.session.run` op; finalize now.
    FinalizeClosed,
    /// Child is absent, persisted without a live `ms.session.run` op, or closed without an
    /// outcome; mark `"orphaned"` and release any verifier pool slot.
    MarkOrphaned,
}

pub fn classify_reconcile_inspect_frame(
    frame: &JsonValue,
    job: &WorkerJobRecord,
    live_run_ops: Option<&BTreeSet<String>>,
) -> ReconcileInspectDecision {
    let Some(live_ops) = live_run_ops else {
        // `ops_json()` errored: fail safe to Preserve so we never orphan or double-finalize
        // a job that may still be owned by a live reconciled `ms.session.run` op.
        return ReconcileInspectDecision::Preserve;
    };

    let has_live_run_op = job
        .active_op_id
        .as_deref()
        .is_some_and(|op| live_ops.contains(op));
    if has_live_run_op {
        return ReconcileInspectDecision::Preserve;
    }

    let session = frame
        .get("outcome")
        .and_then(|o| o.get("res"))
        .and_then(|r| r.get("ok"))
        .and_then(|ok| ok.get("session"))
        .filter(|s| !matches!(s, JsonValue::Null));

    let status_obj = session.and_then(|s| s.get("status"));
    let sess_status = status_obj
        .and_then(|st| st.get("kind"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let has_outcome = status_obj
        .and_then(|st| st.get("outcome"))
        .is_some_and(|v| !matches!(v, JsonValue::Null));

    match sess_status {
        "running" | "stopping" => ReconcileInspectDecision::WatchRunning,
        "closed" if has_outcome => ReconcileInspectDecision::FinalizeClosed,
        // Without a live `ms.session.run` op in `State.ops`, `SessionDriver::reconcile` cannot
        // respawn a persisted or outcome-less closed child, so mark it orphaned to release
        // verifier pool slots cleanly instead of stranding the job.
        "persisted" | "closed" => ReconcileInspectDecision::MarkOrphaned,
        _ => ReconcileInspectDecision::MarkOrphaned,
    }
}

pub fn reconcile_workers_on_restore(rt: &mut WorkbenchRuntime) {
    let st = WorkbenchState::load();
    let jobs = WorkbenchJobsState::load();
    let live_run_ops = current_live_run_op_ids();
    if let Some(ref ops) = live_run_ops {
        let _ = rehydrate_live_run_ops_with(rt, &jobs, ops);
    }

    let mut live_verify_ids = Vec::new();
    for job in jobs.active_jobs.values() {
        if !job.is_active() {
            continue;
        }
        if job.job_type == "verify" {
            live_verify_ids.push(json_str(&job.job_id));
        }
    }

    if let Some(ref ops) = live_run_ops {
        for job in jobs_needing_restore_inspect(&jobs, ops) {
            if let Ok(insp_op) = submit_json(
                "ms.session.inspect",
                &json_obj([
                    ("kind", json_str("status")),
                    ("session_id", json_str(&job.child_session_id)),
                ]),
            ) {
                rt.in_flight_ops.insert(
                    insp_op.to_wire(),
                    json_obj([
                        ("kind", json_str("reconcile_inspect")),
                        ("job_id", json_str(&job.job_id)),
                        ("child_session_id", json_str(&job.child_session_id)),
                    ]),
                );
            }
        }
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

pub fn handle_reconcile_inspect_io(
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
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let mut jobs = WorkbenchJobsState::load();
    let Some(job_snapshot) = jobs.active_jobs.get(job_id).cloned() else {
        rt.save();
        return true;
    };
    if !job_snapshot.is_active() {
        rt.save();
        return true;
    }

    let live_run_ops = current_live_run_op_ids();
    match classify_reconcile_inspect_frame(frame, &job_snapshot, live_run_ops.as_ref()) {
        ReconcileInspectDecision::Preserve => {
            // Reconciled `ms.session.run` owns this job (or `ops_json()` errored, failing safe);
            // keep `job.status` and `job.active_op_id` intact.
        }
        ReconcileInspectDecision::WatchRunning => {
            if let Ok(watch_op) = submit_json(
                "ms.session.watch",
                &json_obj([
                    (
                        "scope",
                        json_obj([
                            ("kind", json_str("session")),
                            ("session_id", json_str(child_sid)),
                        ]),
                    ),
                    ("after_seq", json_u64(0)),
                ]),
            ) {
                // Track watch_wire strictly in ephemeral `rt.in_flight_ops`; NEVER overwrite
                // `job.active_op_id` (which must preserve the `ms.session.run` op for
                // `ms.resolve_owned_child`, `handle_session_run_io`, and `cancel_session`).
                rt.in_flight_ops.insert(
                    watch_op.to_wire(),
                    json_obj([
                        ("kind", json_str("reconcile_watch")),
                        ("job_id", json_str(job_id)),
                        ("child_session_id", json_str(child_sid)),
                    ]),
                );
            }
        }
        ReconcileInspectDecision::FinalizeClosed => {
            let outcome = frame
                .get("outcome")
                .and_then(|o| o.get("res"))
                .and_then(|r| r.get("ok"))
                .and_then(|ok| ok.get("session"))
                .and_then(|s| s.get("status"))
                .and_then(|st| st.get("outcome"));
            finalize_reconciled_job(job_id, "completed", outcome, rt);
        }
        ReconcileInspectDecision::MarkOrphaned => {
            if let Some(j) = jobs.active_jobs.get_mut(job_id) {
                j.status = String::from("orphaned");
                j.active_op_id = None;
                if j.job_type == "verify" {
                    release_verifier_slot(job_id, rt);
                }
                jobs.save();
                let mut st = WorkbenchState::load();
                request_panel_refresh(&mut st, rt, false, false, false);
            }
        }
    }
    rt.save();
    true
}

fn finalize_reconciled_job(
    job_id: &str,
    op_status: &str,
    outcome_opt: Option<&JsonValue>,
    rt: &mut WorkbenchRuntime,
) {
    let jobs = WorkbenchJobsState::load();
    let Some(job) = jobs.active_jobs.get(job_id).cloned() else {
        return;
    };
    if !job.is_active() {
        return;
    }
    let decoded = outcome_opt
        .and_then(|oc| oc.get("output_base64"))
        .and_then(JsonValue::as_str)
        .and_then(|b64| decode_base64(b64).ok())
        .and_then(|bytes| decode_child_result(&bytes).ok());

    if let Some(ref cr) = decoded {
        let usage_kind = if job.job_type == "verify" {
            "science_verifier"
        } else {
            "science_reader"
        };
        for u in &cr.usage_entries {
            let _ = emit_json(
                "l3.usage.record_child",
                &json_obj([
                    ("kind", json_str(usage_kind)),
                    ("child_session_id", json_str(&job.child_session_id)),
                    (
                        "target",
                        json_obj([
                            ("provider", json_str(&u.target_provider())),
                            ("api", json_str(&u.api)),
                            ("endpoint", json_str(&u.endpoint)),
                            ("model", json_str(&u.model)),
                        ]),
                    ),
                    (
                        "usage",
                        json_obj([
                            ("fresh_input", json_u64(u.fresh_input)),
                            ("cached_input", json_u64(u.cached_input)),
                            ("cache_creation", json_u64(u.cache_creation)),
                            ("output", json_u64(u.output)),
                            ("reasoning", json_u64(u.reasoning)),
                        ]),
                    ),
                    ("llm_calls", json_u64(u.llm_calls)),
                    ("jobs", json_u64(u.jobs.max(1))),
                ]),
            );
        }
    }

    if job.job_type == "verify" {
        finalize_verifier_run(
            job_id,
            &job.source_id,
            op_status,
            outcome_opt,
            decoded.as_ref(),
            rt,
        );
    } else if job.job_type == "ask" {
        let meta = json_obj([
            ("job_id", json_str(job_id)),
            ("source_id", json_str(&job.source_id)),
            ("child_session_id", json_str(&job.child_session_id)),
            ("buffer_kind", json_str(&job.buffer_kind)),
            ("text_sha256", json_str(&job.text_sha256)),
            ("question_count", json_u64(job.question_count)),
            ("contract_seq", json_u64(job.contract_seq.max(1))),
        ]);
        finalize_reader_run(&meta, op_status, outcome_opt, decoded.as_ref(), rt);
    }
}

/// Handle streaming & terminal frames for `ms.session.watch` (`eff_idx = 14`) during restore reconciliation.
pub fn handle_reconcile_watch_io(
    op_id_str: &str,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    let frame_kind = frame.get("kind").and_then(JsonValue::as_str).unwrap_or("");
    let Some(meta) = rt.in_flight_ops.get(op_id_str).cloned() else {
        return false;
    };
    if meta.get("kind").and_then(JsonValue::as_str) != Some("reconcile_watch") {
        return false;
    }
    let job_id = meta.get("job_id").and_then(JsonValue::as_str).unwrap_or("");
    let child_sid = meta
        .get("child_session_id")
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    if frame_kind == "item" {
        let Some(item) = frame.get("item") else {
            return true;
        };
        let item_kind = item.get("kind").and_then(JsonValue::as_str).unwrap_or("");
        let closed_outcome: Option<Option<&JsonValue>> = match item_kind {
            "lifecycle" => {
                let state = item.get("state");
                if state.and_then(|s| s.get("kind")).and_then(JsonValue::as_str) == Some("closed") {
                    Some(state.and_then(|s| s.get("outcome")))
                } else {
                    None
                }
            }
            "snapshot" => item
                .get("sessions")
                .and_then(JsonValue::as_array)
                .and_then(|arr| {
                    arr.iter().find(|s| {
                        s.get("session_id").and_then(JsonValue::as_str) == Some(child_sid)
                            || arr.len() == 1
                    })
                })
                .and_then(|s| {
                    let st = s.get("status").or_else(|| s.get("lifecycle"));
                    if st.and_then(|v| v.get("kind")).and_then(JsonValue::as_str) == Some("closed") {
                        Some(st.and_then(|v| v.get("outcome")))
                    } else {
                        None
                    }
                }),
            _ => None,
        };
        if let Some(outcome_opt) = closed_outcome {
            rt.in_flight_ops.remove(op_id_str);
            if let Some(uid) = UniqueId::from_wire(op_id_str) {
                let _ = cancel(uid);
            }
            finalize_reconciled_job(job_id, "completed", outcome_opt, rt);
            rt.save();
        }
        return true;
    }

    if frame_kind == "terminal" {
        rt.in_flight_ops.remove(op_id_str);
        let op_status = frame
            .get("outcome")
            .and_then(|o| o.get("status"))
            .and_then(JsonValue::as_str)
            .unwrap_or("failed");
        let outcome = frame.get("outcome").and_then(|o| o.get("res"));
        finalize_reconciled_job(job_id, op_status, outcome, rt);
        rt.save();
        return true;
    }

    true
}

// --- Session Control, Interrupt Channels, Working Set, ResolveOwnedChild ---

pub fn collect_controllable_sessions(
    jobs: &WorkbenchJobsState,
    rt: &WorkbenchRuntime,
) -> JsonValue {
    let mut items = Vec::new();
    for job in jobs.active_jobs.values() {
        let owner_kind = match job.job_type.as_str() {
            "verify" => "science_verifier",
            "ask" => "science_reader",
            _ => "science_worker",
        };
        let mut entry = BTreeMap::new();
        entry.insert("owner_kind".into(), json_str(owner_kind));
        entry.insert("handle".into(), json_str(&job.job_id));
        if !job.child_session_id.is_empty() {
            entry.insert("session_id".into(), json_str(&job.child_session_id));
        }
        entry.insert(
            "aliases".into(),
            JsonValue::Array(vec![json_str(&job.source_id)]),
        );
        entry.insert("status".into(), json_str(&job.status));
        entry.insert("active".into(), JsonValue::Bool(job.is_active()));
        entry.insert(
            "summary".into(),
            json_str(format!("[{}] {}", job.source_id, job.summary)),
        );
        if !job.error.is_empty() {
            entry.insert("details".into(), json_str(&job.error));
        }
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelWorkerPlan {
    AlreadyTerminal {
        message: String,
    },
    AlreadyCancelling {
        message: String,
    },
    /// Active job with a live `ms.session.run` op in `ops_json()`: transition to `"cancelling"`
    /// while preserving `job.active_op_id` until `IoFrame::Terminal` arrives (so
    /// `ms.resolve_owned_child` keeps working across parent reload/restart and pool release +
    /// cancel interrupt happen once on terminal).
    CancelLiveOp {
        op_wire: String,
        message: String,
    },
    /// Queued job or job whose `active_op_id` is absent / not live in `ops_json()`: settle
    /// directly to `"cancelled"`.
    SettleDirect {
        was_queued: bool,
        child_sid: String,
        source_id: String,
        job_type: String,
        message: String,
    },
}

pub fn plan_cancel_worker_job(
    handle: &str,
    jobs: &mut WorkbenchJobsState,
    finished_seq: u64,
    live_run_ops: Option<&BTreeSet<String>>,
) -> Option<CancelWorkerPlan> {
    let job = jobs.active_jobs.get_mut(handle)?;
    if job.is_terminal() {
        return Some(CancelWorkerPlan::AlreadyTerminal {
            message: format!("Science worker '{handle}' is already {}.", job.status),
        });
    }

    let live_op = job
        .active_op_id
        .as_deref()
        .filter(|op| live_run_ops.is_some_and(|ops| ops.contains(*op)))
        .map(String::from);

    if job.status == "cancelling" && live_op.is_some() {
        return Some(CancelWorkerPlan::AlreadyCancelling {
            message: format!("Cancellation already in progress for science worker '{handle}'."),
        });
    }

    if job.status != "queued"
        && let Some(op_wire) = live_op
    {
        job.status = String::from("cancelling");
        return Some(CancelWorkerPlan::CancelLiveOp {
            op_wire,
            message: format!("Cancellation requested for science worker '{handle}'."),
        });
    }

    let was_queued = job.active_op_id.is_none() && job.status == "queued";
    let child_sid = job.child_session_id.clone();
    let source_id = job.source_id.clone();
    let job_type = job.job_type.clone();
    job.status = String::from("cancelled");
    job.active_op_id = None;
    job.finished_seq = Some(finished_seq);
    jobs.prune_terminal_jobs();
    Some(CancelWorkerPlan::SettleDirect {
        was_queued,
        child_sid,
        source_id,
        job_type,
        message: format!("Cancelled science worker '{handle}'."),
    })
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
            "l2.session_control.cancel_outcome",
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
    let live_run_ops = current_live_run_op_ids();
    match plan_cancel_worker_job(handle, &mut jobs, st.job_seq, live_run_ops.as_ref()) {
        Some(CancelWorkerPlan::AlreadyTerminal { message })
        | Some(CancelWorkerPlan::AlreadyCancelling { message }) => {
            let _ = emit_json(
                "l2.session_control.cancel_outcome",
                &json_obj([
                    ("request_id", json_u64(request_id)),
                    ("handle", json_str(handle)),
                    ("ok", JsonValue::Bool(true)),
                    ("message", json_str(message)),
                ]),
            );
            return true;
        }
        Some(CancelWorkerPlan::CancelLiveOp { op_wire, message }) => {
            jobs.save();
            if let Some(uid) = UniqueId::from_wire(&op_wire) {
                let _ = cancel(uid);
            }
            request_panel_refresh(&mut st, &mut rt, false, false, false);
            rt.save();
            let _ = emit_json(
                "l2.session_control.cancel_outcome",
                &json_obj([
                    ("request_id", json_u64(request_id)),
                    ("handle", json_str(handle)),
                    ("ok", JsonValue::Bool(true)),
                    ("message", json_str(message)),
                ]),
            );
            return true;
        }
        Some(CancelWorkerPlan::SettleDirect {
            was_queued,
            child_sid,
            source_id,
            job_type,
            message,
        }) => {
            jobs.save();
            if !child_sid.is_empty() && !was_queued {
                let _ = submit_json(
                    "ms.session.control",
                    &json_obj([
                        (
                            "target",
                            json_obj([
                                ("kind", json_str("session")),
                                ("session_id", json_str(&child_sid)),
                            ]),
                        ),
                        (
                            "command",
                            json_obj([
                                ("kind", json_str("stop")),
                                ("mode", json_str("terminate")),
                            ]),
                        ),
                    ]),
                );
            }
            if job_type == "verify" {
                release_verifier_slot(handle, &mut rt);
                if !source_id.is_empty() {
                    let reason = if was_queued {
                        "Verification cancelled while queued."
                    } else {
                        "Verification cancelled before completion."
                    };
                    if let Ok(mut_op) = submit_json(
                        EFFECT_SCIENCE_STORE,
                        &json_obj([
                            ("action", json_str("mutate")),
                            ("corpus_key", json_str(st.effective_corpus_key())),
                            ("op", json_str("ingest_verification")),
                            (
                                "payload",
                                json_obj([
                                    ("source_id", json_str(&source_id)),
                                    ("job_id", json_str(handle)),
                                    ("outcome", json_str("failed")),
                                    ("fallback_status", json_str("unverified")),
                                    ("reason", json_str(reason)),
                                ]),
                            ),
                        ]),
                    ) && !was_queued
                    {
                        rt.in_flight_ops.insert(
                            mut_op.to_wire(),
                            json_obj([
                                ("kind", json_str("verify_ingest_cas")),
                                ("job_id", json_str(handle)),
                                ("source_id", json_str(&source_id)),
                            ]),
                        );
                    }
                }
            } else if job_type == "ask" && !was_queued {
                let body = format_reader_non_ok_report(&source_id, handle, "cancelled", None, None);
                let _ = emit_json(
                    "l1.interrupts.enqueue",
                    &json_obj([
                        ("channel", json_str(CHANNEL_READER_REPORT)),
                        ("source", json_str(handle)),
                        ("body", json_str(body)),
                        ("metadata", json_obj([])),
                    ]),
                );
            }
            request_panel_refresh(&mut st, &mut rt, false, false, false);
            rt.save();
            let _ = emit_json(
                "l2.session_control.cancel_outcome",
                &json_obj([
                    ("request_id", json_u64(request_id)),
                    ("handle", json_str(handle)),
                    ("ok", JsonValue::Bool(true)),
                    ("message", json_str(message)),
                ]),
            );
            return true;
        }
        None => {}
    }

    let _ = emit_json(
        "l2.session_control.cancel_outcome",
        &json_obj([
            ("request_id", json_u64(request_id)),
            ("handle", json_str(handle)),
            ("ok", JsonValue::Bool(false)),
            (
                "message",
                json_str(format!("Science worker '{handle}' not found.")),
            ),
        ]),
    );
    true
}

/// Implements `l1.session.required_reload_tags` (`CollectRequiredReloadTags`), matching
/// `azo-subagents/src/orchestrator.rs`: while any worker job in `WorkbenchJobsState` is
/// non-terminal (`is_active()`), contribute the coordinator's unique tag so `/mode default`
/// is cleanly refused instead of silently dropping the coordinator and leaking active ops/slots.
pub fn collect_required_reload_tags(tag: &str, jobs: &WorkbenchJobsState) -> JsonValue {
    let active_count = jobs.active_jobs.values().filter(|j| j.is_active()).count();
    if active_count > 0 {
        JsonValue::Array(vec![json_obj([
            ("tag", json_str(tag)),
            (
                "reason",
                json_str(format!(
                    "{active_count} active science worker job(s) in flight"
                )),
            ),
        ])])
    } else {
        JsonValue::Array(Vec::new())
    }
}

pub fn active_interrupt_sources(jobs: &WorkbenchJobsState, rt: &WorkbenchRuntime) -> JsonValue {
    let mut out = Vec::new();
    for job in jobs.active_jobs.values() {
        if job.is_active() {
            out.push(json_obj([
                ("kind", json_str("science_workbench")),
                ("id", json_str(&job.job_id)),
                (
                    "label",
                    json_str(format!("{} [{}] ({})", job.job_type, job.source_id, job.status)),
                ),
            ]));
        }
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
    for job in jobs.active_jobs.values() {
        if job.is_active() {
            lines.push(format!(
                "Worker {} ({} [{}]): {}",
                job.job_id, job.job_type, job.source_id, job.status
            ));
        }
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

pub fn resolve_owned_child(fold_env: &JsonValue, jobs: &WorkbenchJobsState) -> JsonValue {
    if let Some(acc) = fold_env.get("acc")
        && !matches!(acc, JsonValue::Null)
    {
        return acc.clone();
    }
    let op_wire = fold_env
        .get("input")
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if !op_wire.is_empty() {
        for job in jobs.active_jobs.values() {
            if job.active_op_id.as_deref() == Some(op_wire) && !job.child_session_id.is_empty() {
                return json_obj([("session_id", json_str(&job.child_session_id))]);
            }
        }
    }
    JsonValue::Null
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TAG_SCIENCE_WORKBENCH_COORDINATOR;

    fn sample_job(active_op_id: Option<&str>) -> WorkerJobRecord {
        WorkerJobRecord {
            job_id: String::from("sciver_001"),
            job_type: String::from("verify"),
            source_id: String::from("src_01"),
            source_label: String::from("src_01"),
            child_session_id: String::from("verif_01"),
            status: String::from("running"),
            notes: String::new(),
            profile: String::new(),
            buffer_kind: String::new(),
            text_sha256: String::new(),
            question_count: 0,
            is_resume: false,
            contract_seq: 1,
            active_op_id: active_op_id.map(String::from),
            summary: String::new(),
            error: String::new(),
            created_seq: 1,
            finished_seq: None,
        }
    }

    fn status_frame(session_json: &str) -> JsonValue {
        parse_json_str(&format!(
            r#"{{"kind":"terminal","outcome":{{"status":"completed","res":{{"ok":{{"kind":"status","session":{session_json}}}}}}}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn classify_reconcile_inspect_ops_json_error_fails_safe_to_preserve() {
        let job = sample_job(Some("1:50"));
        let frames = [
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"running"}}"#),
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"stopping"}}"#),
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"persisted"}}"#),
            status_frame(
                r#"{"session_id":"verif_01","persisted":true,"status":{"kind":"closed","persisted":true}}"#,
            ),
            status_frame(
                r#"{"session_id":"verif_01","status":{"kind":"closed","outcome":{"output_base64":"AA=="}}}"#,
            ),
            status_frame("null"),
        ];
        for frame in &frames {
            assert_eq!(
                classify_reconcile_inspect_frame(frame, &job, None),
                ReconcileInspectDecision::Preserve
            );
        }
    }

    #[test]
    fn classify_reconcile_inspect_live_run_op_always_preserves() {
        let job = sample_job(Some("1:50"));
        let live_ops = BTreeSet::from([String::from("1:50")]);
        let frames = [
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"running"}}"#),
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"stopping"}}"#),
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"persisted"}}"#),
            status_frame(
                r#"{"session_id":"verif_01","persisted":true,"active_owner":{"parent_id":"p","op_id":"1:50"},"status":{"kind":"closed","persisted":true}}"#,
            ),
            status_frame(
                r#"{"session_id":"verif_01","status":{"kind":"closed","outcome":{"output_base64":"AA=="}}}"#,
            ),
            status_frame("null"),
        ];
        for frame in &frames {
            assert_eq!(
                classify_reconcile_inspect_frame(frame, &job, Some(&live_ops)),
                ReconcileInspectDecision::Preserve
            );
        }
    }

    #[test]
    fn classify_reconcile_inspect_without_live_run_op_handles_all_child_states() {
        let job = sample_job(Some("1:52"));
        let empty_ops = BTreeSet::new();
        let other_live_ops = BTreeSet::from([String::from("1:99")]);

        for live_ops in [&empty_ops, &other_live_ops] {
            // Running or stopping without a live run op -> WatchRunning to observe subsequent Closed
            let f_running =
                status_frame(r#"{"session_id":"verif_01","status":{"kind":"running"}}"#);
            assert_eq!(
                classify_reconcile_inspect_frame(&f_running, &job, Some(live_ops)),
                ReconcileInspectDecision::WatchRunning
            );

            let f_stopping =
                status_frame(r#"{"session_id":"verif_01","status":{"kind":"stopping"}}"#);
            assert_eq!(
                classify_reconcile_inspect_frame(&f_stopping, &job, Some(live_ops)),
                ReconcileInspectDecision::WatchRunning
            );

            // Persisted without a live run op -> MarkOrphaned (reconcile cannot respawn it)
            let f_persisted =
                status_frame(r#"{"session_id":"verif_01","status":{"kind":"persisted"}}"#);
            assert_eq!(
                classify_reconcile_inspect_frame(&f_persisted, &job, Some(live_ops)),
                ReconcileInspectDecision::MarkOrphaned
            );

            // Outcome-less closed (even with persisted:true / active_owner) -> MarkOrphaned
            let f_closed_persisted_no_outcome = status_frame(
                r#"{"session_id":"verif_01","persisted":true,"active_owner":{"parent_id":"p","op_id":"1:52"},"status":{"kind":"closed","persisted":true}}"#,
            );
            assert_eq!(
                classify_reconcile_inspect_frame(
                    &f_closed_persisted_no_outcome,
                    &job,
                    Some(live_ops)
                ),
                ReconcileInspectDecision::MarkOrphaned
            );

            let f_closed_no_outcome =
                status_frame(r#"{"session_id":"verif_01","status":{"kind":"closed"}}"#);
            assert_eq!(
                classify_reconcile_inspect_frame(&f_closed_no_outcome, &job, Some(live_ops)),
                ReconcileInspectDecision::MarkOrphaned
            );

            // Closed with an outcome -> FinalizeClosed
            let f_closed_with_outcome = status_frame(
                r#"{"session_id":"verif_01","status":{"kind":"closed","persisted":true,"outcome":{"output_base64":"AA=="}}}"#,
            );
            assert_eq!(
                classify_reconcile_inspect_frame(&f_closed_with_outcome, &job, Some(live_ops)),
                ReconcileInspectDecision::FinalizeClosed
            );

            // Absent / null session -> MarkOrphaned
            let f_null = status_frame("null");
            assert_eq!(
                classify_reconcile_inspect_frame(&f_null, &job, Some(live_ops)),
                ReconcileInspectDecision::MarkOrphaned
            );
        }

        // Job with no active_op_id also classifies as has_live_run_op == false
        let no_op_job = sample_job(None);
        let f_persisted =
            status_frame(r#"{"session_id":"verif_01","status":{"kind":"persisted"}}"#);
        assert_eq!(
            classify_reconcile_inspect_frame(&f_persisted, &no_op_job, Some(&other_live_ops)),
            ReconcileInspectDecision::MarkOrphaned
        );
    }

    #[test]
    fn collect_required_reload_tags_tracks_non_terminal_jobs() {
        let mut jobs = WorkbenchJobsState::default();
        assert!(
            collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &jobs)
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Terminal jobs do not require reload tags
        for (idx, term_status) in ["completed", "failed", "cancelled", "orphaned"]
            .iter()
            .enumerate()
        {
            let mut j = sample_job(None);
            j.job_id = format!("term_{idx}");
            j.status = String::from(*term_status);
            jobs.active_jobs.insert(j.job_id.clone(), j);
        }
        assert!(
            collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &jobs)
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Any active (non-terminal) job contributes the coordinator's unique tag
        for active_status in ["queued", "launching", "running", "cancelling"] {
            let mut active_jobs = jobs.clone();
            let mut j = sample_job(Some("1:50"));
            j.job_id = format!("act_{active_status}");
            j.status = String::from(active_status);
            active_jobs.active_jobs.insert(j.job_id.clone(), j);

            let out = collect_required_reload_tags(TAG_SCIENCE_WORKBENCH_COORDINATOR, &active_jobs);
            let arr = out.as_array().unwrap();
            assert_eq!(arr.len(), 1, "status={active_status}");
            assert_eq!(
                arr[0].get("tag").and_then(JsonValue::as_str),
                Some(TAG_SCIENCE_WORKBENCH_COORDINATOR)
            );
            assert_eq!(
                arr[0].get("reason").and_then(JsonValue::as_str),
                Some("1 active science worker job(s) in flight")
            );
        }
    }

    #[test]
    fn cancel_worker_preserves_active_op_id_in_cancelling_and_settles_direct_when_op_absent() {
        let mut jobs = WorkbenchJobsState::default();
        jobs.active_jobs
            .insert(String::from("sciver_001"), sample_job(Some("1:50")));
        let live_ops = BTreeSet::from([String::from("1:50")]);

        // 1. Live active_op_id transitions to "cancelling" while keeping active_op_id intact
        let plan = plan_cancel_worker_job("sciver_001", &mut jobs, 7, Some(&live_ops)).unwrap();
        assert_eq!(
            plan,
            CancelWorkerPlan::CancelLiveOp {
                op_wire: String::from("1:50"),
                message: String::from("Cancellation requested for science worker 'sciver_001'."),
            }
        );
        let rec = jobs.active_jobs.get("sciver_001").unwrap();
        assert_eq!(rec.status, "cancelling");
        assert_eq!(rec.active_op_id.as_deref(), Some("1:50"));
        assert!(rec.is_active());

        // ms.resolve_owned_child continues resolving while cancel is in flight
        let owned = resolve_owned_child(
            &json_obj([("input", json_str("1:50")), ("acc", JsonValue::Null)]),
            &jobs,
        );
        assert_eq!(
            owned.get("session_id").and_then(JsonValue::as_str),
            Some("verif_01")
        );

        // Repeat cancel while still live reports AlreadyCancelling without clearing active_op_id
        let repeat = plan_cancel_worker_job("sciver_001", &mut jobs, 8, Some(&live_ops)).unwrap();
        assert!(matches!(repeat, CancelWorkerPlan::AlreadyCancelling { .. }));
        assert_eq!(
            jobs.active_jobs
                .get("sciver_001")
                .unwrap()
                .active_op_id
                .as_deref(),
            Some("1:50")
        );

        // 2. If active_op_id is NOT in ops_json(), settle directly to "cancelled"
        let empty_ops = BTreeSet::new();
        let direct = plan_cancel_worker_job("sciver_001", &mut jobs, 9, Some(&empty_ops)).unwrap();
        assert_eq!(
            direct,
            CancelWorkerPlan::SettleDirect {
                was_queued: false,
                child_sid: String::from("verif_01"),
                source_id: String::from("src_01"),
                job_type: String::from("verify"),
                message: String::from("Cancelled science worker 'sciver_001'."),
            }
        );
        let settled = jobs.active_jobs.get("sciver_001").unwrap();
        assert_eq!(settled.status, "cancelled");
        assert_eq!(settled.active_op_id, None);
        assert_eq!(settled.finished_seq, Some(9));

        // Already terminal reports AlreadyTerminal
        let term = plan_cancel_worker_job("sciver_001", &mut jobs, 10, Some(&empty_ops)).unwrap();
        assert!(matches!(term, CancelWorkerPlan::AlreadyTerminal { .. }));

        // 3. Queued job (no active_op_id) settles directly with was_queued = true
        let mut qjob = sample_job(None);
        qjob.job_id = String::from("sciver_002");
        qjob.status = String::from("queued");
        qjob.child_session_id.clear();
        jobs.active_jobs.insert(qjob.job_id.clone(), qjob);
        let qplan = plan_cancel_worker_job("sciver_002", &mut jobs, 11, Some(&live_ops)).unwrap();
        assert_eq!(
            qplan,
            CancelWorkerPlan::SettleDirect {
                was_queued: true,
                child_sid: String::new(),
                source_id: String::from("src_01"),
                job_type: String::from("verify"),
                message: String::from("Cancelled science worker 'sciver_002'."),
            }
        );
        assert_eq!(jobs.active_jobs.get("sciver_002").unwrap().status, "cancelled");

        // 4. effective_session_run_status settles cancelling without output as "cancelled",
        //    while preserving "completed" when a child won the result-before-stop race.
        assert_eq!(effective_session_run_status("completed", true, None), "cancelled");
        assert_eq!(effective_session_run_status("interrupted", true, None), "cancelled");
        assert_eq!(effective_session_run_status("cancelled", false, None), "cancelled");
        let ok_res = crate::subagent_wire::ChildResultWire {
            contract_seq: 1,
            ok: true,
            is_yield: false,
            summary: String::from("done"),
            outputs: BTreeMap::new(),
            error: None,
            usage_entries: Vec::new(),
        };
        assert_eq!(
            effective_session_run_status("completed", true, Some(&ok_res)),
            "completed"
        );
    }

    #[test]
    fn handle_session_run_io_preserves_state_on_shutdown_leave() {
        // Decision matrix
        assert!(should_preserve_session_run_on_leave(
            Some("leave"),
            "interrupted",
            Some("running")
        ));
        assert!(should_preserve_session_run_on_leave(
            Some("leave"),
            "cancelled",
            Some("launching")
        ));
        assert!(should_preserve_session_run_on_leave(
            Some("leave"),
            "interrupted",
            None
        ));
        assert!(!should_preserve_session_run_on_leave(
            Some("leave"),
            "cancelled",
            Some("cancelling")
        ));
        assert!(!should_preserve_session_run_on_leave(
            Some("leave"),
            "interrupted",
            Some("cancelling")
        ));
        assert!(!should_preserve_session_run_on_leave(
            Some("leave"),
            "completed",
            Some("running")
        ));
        assert!(!should_preserve_session_run_on_leave(
            Some("terminate"),
            "cancelled",
            Some("running")
        ));
        assert!(!should_preserve_session_run_on_leave(
            None,
            "interrupted",
            Some("running")
        ));

        // Direct call to handle_session_run_io under ShutdownMode::Leave returns early
        // without removing the op from rt.in_flight_ops or finalizing the job.
        for outcome_status in ["interrupted", "cancelled"] {
            let mut rt = WorkbenchRuntime::default();
            rt.stopping = true;
            rt.stopping_mode = Some(String::from("leave"));
            rt.in_flight_ops.insert(
                String::from("1:50"),
                json_obj([
                    ("kind", json_str("verify_session_run")),
                    ("job_id", json_str("sciver_001")),
                    ("source_id", json_str("src_01")),
                    ("child_session_id", json_str("verif_01")),
                ]),
            );
            let frame = json_obj([
                ("kind", json_str("terminal")),
                ("outcome", json_obj([("status", json_str(outcome_status))])),
            ]);
            assert!(handle_session_run_io("1:50", &frame, &mut rt));
            assert!(
                rt.in_flight_ops.contains_key("1:50"),
                "op must remain intact on leave ({outcome_status})"
            );
        }
    }

    #[test]
    fn verifier_ingest_propagates_exit_reason_and_reader_formats_cancelled_cleanly() {
        let rt = WorkbenchRuntime::default();
        let run_ok_suspended = json_obj([("exit_reason", json_str("suspended by user (/suspend)"))]);

        // Verifier failure propagates run_ok.exit_reason into CAS ingest_verification `reason`
        assert_eq!(
            verifier_failure_reason("completed", Some(&run_ok_suspended), None),
            "suspended by user (/suspend)"
        );
        let payload = build_verifier_ingest_payload(
            "sciver_001",
            "src_01",
            "completed",
            Some(&run_ok_suspended),
            None,
            None,
            "/tmp/work",
            &rt,
        );
        assert_eq!(payload.get("outcome").and_then(JsonValue::as_str), Some("failed"));
        assert_eq!(
            payload.get("fallback_status").and_then(JsonValue::as_str),
            Some("failed")
        );
        assert_eq!(
            payload.get("reason").and_then(JsonValue::as_str),
            Some("suspended by user (/suspend)")
        );

        // Cancelled verifier uses unverified fallback_status and clean cancellation reason
        let cancelled_payload = build_verifier_ingest_payload(
            "sciver_001",
            "src_01",
            "cancelled",
            Some(&run_ok_suspended),
            None,
            None,
            "/tmp/work",
            &rt,
        );
        assert_eq!(
            cancelled_payload.get("fallback_status").and_then(JsonValue::as_str),
            Some("unverified")
        );
        assert_eq!(
            cancelled_payload.get("reason").and_then(JsonValue::as_str),
            Some("Verification cancelled before completion.")
        );

        // Reader worker formats `op_status == "cancelled"` cleanly as cancelled (NOT "failed")
        let reader_cancelled =
            format_reader_non_ok_report("src_01", "sciask_001", "cancelled", None, None);
        assert!(reader_cancelled.starts_with("[Science reader cancelled | src_01 | job_id=sciask_001]"));
        assert!(!reader_cancelled.contains("failed"));
        assert!(!reader_cancelled.contains("ERROR:"));
        assert!(reader_cancelled.contains("Reader worker cancelled before completion."));

        let reader_cancelled_reason = format_reader_non_ok_report(
            "src_01",
            "sciask_001",
            "cancelled",
            Some(&json_obj([("exit_reason", json_str("cancelled by user"))])),
            None,
        );
        assert!(
            reader_cancelled_reason
                .starts_with("[Science reader cancelled | src_01 | job_id=sciask_001]")
        );
        assert!(reader_cancelled_reason.contains("cancelled by user"));

        // Non-cancelled reader failure still formats as failed and propagates exit_reason
        let reader_suspended = format_reader_non_ok_report(
            "src_01",
            "sciask_001",
            "completed",
            Some(&run_ok_suspended),
            None,
        );
        assert_eq!(
            reader_suspended,
            "[Science reader failed | src_01 | job_id=sciask_001]\nERROR: suspended by user (/suspend)"
        );
    }
}
