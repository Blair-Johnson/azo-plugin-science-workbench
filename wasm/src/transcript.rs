#![forbid(unsafe_code)]

//! Chronological prose-only parent transcript mirroring for `science-reader`.
//!
//! Walks `l1.transcript.active_head` -> `l1.transcript.get_entry`, keeps ONLY human user
//! messages and final assistant responses (omitting intermediate tool-calling preambles,
//! tool results, reasoning blocks, and system notices), and persists atomically via
//! coalesced single-in-flight `science.corpus.transcript` (`action: "write"`).

use azo_plugin_sdk::{
    JsonValue, json_obj, json_str, json_u64, query_json, session_id, submit_json,
};

use crate::state::{
    EFFECT_SCIENCE_STORE, MODE_READER, MODE_VERIFIER, WorkbenchRuntime, sha256_hex,
};

pub const MAX_PARENT_TRANSCRIPT_CHARS: usize = 500_000;
const MAX_WALK_NODES: usize = 2000;

const SYSTEM_NOTICE_PREFIXES: &[&str] = &[
    "[System",
    "[RLM job",
    "[Subagent",
    "[Science ",
    "[Terminal command",
    "[web_fetch_local",
    "[web_search_local",
    "[Interrupt ",
    "[Agent messages",
    "[From ",
];

pub fn clean_user_prose(raw: &str) -> String {
    let mut text = raw.trim().to_string();
    if text.is_empty() {
        return String::new();
    }
    // Strip --- AGENT MESSAGES --- ... --- END AGENT MESSAGES --- blocks
    loop {
        let Some(start) = find_marker(&text, "AGENT MESSAGES") else {
            break;
        };
        if let Some(end_rel) = find_marker(&text[start..], "END AGENT MESSAGES") {
            let end_line = text[start + end_rel..]
                .find('\n')
                .map(|o| start + end_rel + o + 1)
                .unwrap_or(text.len());
            text = format!("{}{}", &text[..start], &text[end_line..])
                .trim()
                .to_string();
        } else {
            break;
        }
    }
    if text.is_empty() {
        return String::new();
    }
    // Strip outer --- USER --- ... --- END USER --- framing
    if let Some(inner) = strip_user_framing(&text) {
        return inner;
    }
    let first_line = text.lines().next().unwrap_or("").trim();
    if SYSTEM_NOTICE_PREFIXES
        .iter()
        .any(|p| first_line.starts_with(p))
    {
        return String::new();
    }
    text
}

fn find_marker(s: &str, keyword: &str) -> Option<usize> {
    let mut search_from = 0;
    while let Some(idx) = s[search_from..].find("---") {
        let abs = search_from + idx;
        let line_end = s[abs..].find('\n').map(|o| abs + o).unwrap_or(s.len());
        let line = s[abs..line_end].trim();
        if line.starts_with("---") && line.ends_with("---") && line.contains(keyword) {
            return Some(abs);
        }
        search_from = abs + 3;
    }
    None
}

fn strip_user_framing(text: &str) -> Option<String> {
    let first_line = text.lines().next()?.trim();
    let last_line = text.lines().last()?.trim();
    if first_line.starts_with("---")
        && first_line.ends_with("---")
        && first_line.contains("USER")
        && !first_line.contains("END USER")
        && last_line.starts_with("---")
        && last_line.ends_with("---")
        && last_line.contains("END USER")
    {
        let start = text.find('\n').map(|i| i + 1).unwrap_or(text.len());
        let end = text.rfind('\n').unwrap_or(start);
        if end >= start {
            return Some(text[start..end].trim().to_string());
        }
        return Some(String::new());
    }
    None
}

pub fn render_prose_markdown(blocks: &[(String, String)]) -> String {
    let mut lines = vec![
        String::from("# Parent Session Transcript (Prose Only — Chronological)"),
        String::new(),
    ];
    if blocks.is_empty() {
        lines.push(String::from("(No parent conversation prose recorded yet.)"));
        return lines.join("\n") + "\n";
    }
    for (idx, (speaker, text)) in blocks.iter().enumerate() {
        lines.push(format!("## [{}] {speaker}", idx + 1));
        lines.push(String::new());
        lines.push(text.clone());
        lines.push(String::new());
    }
    let mut full = lines.join("\n").trim_end().to_string();
    full.push('\n');
    if full.len() > MAX_PARENT_TRANSCRIPT_CHARS {
        let keep = MAX_PARENT_TRANSCRIPT_CHARS - 140;
        let mut cut = full.len().saturating_sub(keep);
        while cut < full.len() && !full.is_char_boundary(cut) {
            cut += 1;
        }
        full = format!(
            "# Parent Session Transcript (Prose Only — Chronological)\n\n\
             [Earlier turns omitted to stay within 500,000-char cap]\n\n{}",
            &full[cut..]
        );
    }
    full
}

/// Walk `l1.transcript.active_head` -> `l1.transcript.get_entry` and extract prose-only turns.
pub fn collect_current_prose_transcript() -> String {
    let Ok(head_val) = query_json("l1.transcript.active_head", &JsonValue::Null) else {
        return render_prose_markdown(&[]);
    };
    let mut cur = head_val.as_str().map(String::from);
    let mut entries: Vec<JsonValue> = Vec::new();
    let mut steps = 0usize;
    while let Some(node_id) = cur {
        if steps >= MAX_WALK_NODES {
            break;
        }
        steps += 1;
        let Ok(entry) = query_json("l1.transcript.get_entry", &json_str(&node_id)) else {
            break;
        };
        if entry == JsonValue::Null {
            break;
        }
        cur = entry
            .get("parent_id")
            .and_then(JsonValue::as_str)
            .map(String::from);
        entries.push(entry);
    }
    entries.reverse();

    let mut blocks: Vec<(String, String)> = Vec::new();
    for entry in &entries {
        let Some(payload) = entry.get("payload") else {
            continue;
        };
        if payload.get("kind").and_then(JsonValue::as_str) != Some("message") {
            continue;
        }
        let Some(msg) = payload.get("message") else {
            continue;
        };
        let role = msg.get("role").and_then(JsonValue::as_str).unwrap_or("");
        if !matches!(role, "user" | "assistant") {
            continue;
        }
        let parts = msg
            .get("parts")
            .and_then(JsonValue::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if role == "assistant" {
            let has_tool_call = parts.iter().any(|p| {
                matches!(
                    p.get("kind").and_then(JsonValue::as_str),
                    Some("tool_call") | Some("server_tool_call")
                )
            });
            if has_tool_call {
                continue;
            }
        }
        let mut text_parts = Vec::new();
        for p in parts {
            if p.get("kind").and_then(JsonValue::as_str) == Some("text")
                && let Some(t) = p.get("text").and_then(JsonValue::as_str)
                && !t.trim().is_empty()
            {
                text_parts.push(t.to_string());
            }
        }
        let prose = text_parts.join("\n").trim().to_string();
        if prose.is_empty() {
            continue;
        }
        if role == "user" {
            let cleaned = clean_user_prose(&prose);
            if !cleaned.is_empty() {
                blocks.push((String::from("User"), cleaned));
            }
        } else {
            blocks.push((String::from("Assistant"), prose));
        }
    }
    render_prose_markdown(&blocks)
}

/// Submit coalesced single-in-flight `science.corpus.transcript` (`write`) if prose changed.
pub fn submit_parent_transcript_mirror(rt: &mut WorkbenchRuntime) -> bool {
    if rt.stopping || matches!(rt.mode.as_str(), MODE_READER | MODE_VERIFIER) {
        return false;
    }
    if rt.is_rlm_bridge && (!rt.rlm_science_bound || rt.rlm_readonly) {
        return false;
    }
    let Some(sid) = session_id() else {
        return false;
    };
    if sid.trim().is_empty() {
        return false;
    }
    let text = collect_current_prose_transcript();
    let digest = sha256_hex(text.as_bytes());
    if rt.parent_transcript_inflight_op.is_some() {
        if digest != rt.parent_transcript_inflight_sha {
            rt.parent_transcript_dirty = true;
            rt.save();
        }
        return false;
    }
    if digest == rt.parent_transcript_sha {
        return false;
    }
    rt.parent_transcript_seq = rt.parent_transcript_seq.saturating_add(1);
    let seq = rt.parent_transcript_seq;
    let req = json_obj([
        ("action", json_str("transcript_write")),
        ("session_id", json_str(&sid)),
        ("text", json_str(&text)),
        ("sha256", json_str(&digest)),
        ("seq", json_u64(seq)),
    ]);
    match submit_json(EFFECT_SCIENCE_STORE, &req) {
        Ok(op_id) => {
            let op_wire = op_id.to_wire();
            rt.parent_transcript_inflight_op = Some(op_wire.clone());
            rt.parent_transcript_inflight_sha = digest;
            rt.parent_transcript_dirty = false;
            rt.in_flight_ops.insert(
                op_wire,
                json_obj([("kind", json_str("parent_transcript_write"))]),
            );
            rt.save();
            true
        }
        Err(_) => false,
    }
}

pub fn handle_transcript_write_io(
    op_id_str: &str,
    frame: &JsonValue,
    rt: &mut WorkbenchRuntime,
) -> bool {
    if rt.parent_transcript_inflight_op.as_deref() != Some(op_id_str) {
        return false;
    }
    if frame.get("kind").and_then(JsonValue::as_str) != Some("terminal") {
        return true;
    }
    rt.in_flight_ops.remove(op_id_str);
    let written_sha = std::mem::take(&mut rt.parent_transcript_inflight_sha);
    rt.parent_transcript_inflight_op = None;
    let status = frame
        .get("outcome")
        .and_then(|o| o.get("status"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    if status == "completed" {
        rt.parent_transcript_sha = written_sha;
        if rt.parent_transcript_dirty {
            rt.parent_transcript_dirty = false;
            rt.save();
            submit_parent_transcript_mirror(rt);
            return true;
        }
    }
    rt.parent_transcript_dirty = false;
    rt.save();
    true
}
