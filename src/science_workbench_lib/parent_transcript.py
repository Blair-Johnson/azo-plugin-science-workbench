"""Pure Sans-I/O chronological prose-only parent transcript helpers for ``science-reader``.

Renders a parent session's conversation into clean top-down Markdown containing ONLY
human user messages and substantive final assistant responses — omitting intermediate
tool-calling preambles, system prompts, tool calls, tool results, reasoning/thinking
blocks, and system-generated interrupt notices.

Parents mirror the trimmed prose atomically to:
``<state_root>/projects/<project>/plugins/science-workbench/transcripts/<session_id>.md``
so running ``science-reader`` workers always see live up-to-date parent prose on demand
whenever they call ``view(buffer="parent_transcript")``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from agent_utils.core.events import IoCompleted, IoFailed, IoInterrupted
from agent_utils.core.state import State
from agent_zoo.core.feature_state import session_state

from science_workbench_lib.corpus_driver import WriteParentTranscriptRequest
from science_workbench_lib.state import sha256_text, workbench_runtime

PARENT_TRANSCRIPT_BUFFER_ID = "parent_transcript"
TAG_PARENT_TRANSCRIPT_WRITE = "science_parent_transcript_write"
TAG_PARENT_TRANSCRIPT_READ = "science_parent_transcript_read"
MAX_PARENT_TRANSCRIPT_CHARS = 500_000

_OUTER_USER_PREFIX_RE = re.compile(r"^\s*---\s*USER\s*---\s*\n?", re.DOTALL)
_OUTER_USER_SUFFIX_RE = re.compile(r"\n?\s*---\s*END USER\s*---\s*$", re.DOTALL)
_AGENT_MESSAGES_BLOCK_RE = re.compile(
    r"---\s*AGENT MESSAGES\s*---.*?---\s*END AGENT MESSAGES\s*---",
    re.DOTALL,
)
_SYSTEM_NOTICE_LINE_RE = re.compile(
    r"^\[(?:System|RLM job|Science |Terminal command|web_fetch_local|web_search_local|Interrupt |Agent messages|From )[^\]]*\]",
)
_OMITTED_BLOCK_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking", "tool_use", "tool_result"})
_TOOL_CALL_BLOCK_TYPES = frozenset({"tool_use", "function_call"})


def _assistant_msg_has_tool_calls(msg: Mapping[str, Any]) -> bool:
    """Return True if an assistant message dispatches tool calls (intermediate preamble turn)."""
    if msg.get("tool_calls") or msg.get("function_call"):
        return True
    content = msg.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        for block in content:
            if isinstance(block, Mapping):
                btype = str(block.get("type") or "").strip().lower()
                if btype in _TOOL_CALL_BLOCK_TYPES or bool(block.get("function_call")):
                    return True
    return False


def _extract_prose_content(content: Any) -> str:
    """Extract only visible prose text from a message's content, excluding thinking/tool blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
                continue
            if not isinstance(block, Mapping):
                continue
            if block.get("thought") is True:
                continue
            btype = str(block.get("type") or "").strip().lower()
            if btype in _OMITTED_BLOCK_TYPES:
                continue
            if btype in {"text", "input_text", "output_text", ""}:
                txt = str(block.get("text") or block.get("content") or "")
                if txt:
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, Mapping):
        if content.get("thought") is True:
            return ""
        btype = str(content.get("type") or "").strip().lower()
        if btype in _OMITTED_BLOCK_TYPES:
            return ""
        return _extract_prose_content(content.get("content") or content.get("text") or "")
    return ""


def _clean_user_prose(raw: str) -> str:
    """Extract genuine human user prose, stripping outer framing and system/agent notices."""
    text = str(raw or "").strip()
    if not text:
        return ""
    stripped = _AGENT_MESSAGES_BLOCK_RE.sub("", text).strip()
    if not stripped:
        return ""
    # Strip outer --- USER --- ... --- END USER --- without truncating literal quoted markers inside.
    if _OUTER_USER_PREFIX_RE.match(stripped) and _OUTER_USER_SUFFIX_RE.search(stripped):
        inner = _OUTER_USER_PREFIX_RE.sub("", stripped, count=1)
        inner = _OUTER_USER_SUFFIX_RE.sub("", inner, count=1).strip()
        if inner:
            return inner
        return ""
    # Handle multiple adjacent --- USER --- blocks (e.g. batched consecutive user messages)
    # when the text contains a leading notice plus a trailing --- USER --- ... --- END USER --- block.
    u_start = re.search(r"---\s*USER\s*---", stripped)
    if u_start is not None:
        u_end_matches = list(re.finditer(r"---\s*END USER\s*---", stripped))
        if u_end_matches and u_end_matches[-1].start() > u_start.end():
            body = stripped[u_start.end() : u_end_matches[-1].start()].strip()
            # Clean any inner adjacent batch boundary ("--- END USER ---\n--- USER ---").
            body = re.sub(r"\s*---\s*END USER\s*---\s*---\s*USER\s*---\s*", "\n\n", body)
            return body.strip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    if _SYSTEM_NOTICE_LINE_RE.match(first_line):
        return ""
    return stripped


def _entry_is_system_interrupt(entry: Any) -> bool:
    if bool(getattr(entry, "forgotten", False)):
        return True
    if bool(getattr(entry, "system_generated", False)):
        return True
    kind = str(getattr(entry, "kind", "") or "").strip().lower()
    if kind in {"system", "interrupt", "notice", "tool", "tool_result"}:
        return True
    return False


def render_prose_transcript(state: State) -> str:
    """Render ``state.entries`` in top-down chronological order as compressed prose-only Markdown.

    Includes ONLY human user messages and substantive final assistant responses (no tool calls);
    omits intermediate tool-calling preambles, system prompts, forgotten entries, tool calls,
    tool results, reasoning/thought blocks, and system-generated interrupt messages.
    """
    entries = getattr(state, "entries", ()) or ()
    blocks: list[tuple[str, str]] = []

    for entry in entries:
        if _entry_is_system_interrupt(entry):
            continue
        messages = getattr(entry, "messages", None)
        if not messages:
            continue
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in {"system", "developer", "tool"}:
                continue
            if role == "assistant" and _assistant_msg_has_tool_calls(msg):
                continue
            prose = _extract_prose_content(msg.get("content")).strip()
            if not prose:
                continue
            if role == "user":
                cleaned = _clean_user_prose(prose)
                if cleaned:
                    blocks.append(("User", cleaned))
            elif role == "assistant":
                blocks.append(("Assistant", prose))

    lines = [
        "# Parent Session Transcript (Prose Only — Chronological)",
        "",
    ]
    if not blocks:
        lines.append("(No parent conversation prose recorded yet.)")
        return "\n".join(lines) + "\n"

    for turn_idx, (speaker, text) in enumerate(blocks, start=1):
        lines.append(f"## [{turn_idx}] {speaker}")
        lines.append("")
        lines.append(text)
        lines.append("")

    full = "\n".join(lines).rstrip() + "\n"
    if len(full) > MAX_PARENT_TRANSCRIPT_CHARS:
        # Keep opening header + most recent tail within cap.
        keep = MAX_PARENT_TRANSCRIPT_CHARS - 120
        full = (
            "# Parent Session Transcript (Prose Only — Chronological)\n\n"
            f"[Earlier turns omitted to stay within {MAX_PARENT_TRANSCRIPT_CHARS:,}-char cap]\n\n"
            + full[-keep:]
        )
    return full


def _state_root_for(state: State) -> str:
    cfg = getattr(state, "config", None)
    if isinstance(cfg, Mapping):
        for key in ("state_root", "store_root"):
            val = str(cfg.get(key) or "").strip()
            if val:
                return val
    return ""


def _project_name_for(state: State) -> str:
    try:
        proj = str(session_state(state).project_name or "").strip()
        if proj:
            return proj
    except Exception:
        pass
    return "default"


def _own_session_id_for(state: State) -> str:
    try:
        sid = str(session_state(state).session_id or "").strip()
        if sid:
            return sid
    except Exception:
        pass
    return ""


def can_mirror_parent_transcript(state: State) -> bool:
    """Return True if this session is eligible to mirror its prose transcript for readers."""
    if not _own_session_id_for(state):
        return False
    try:
        mode = str(session_state(state).mode_name or "").strip().lower()
    except Exception:
        mode = ""
    return mode not in {"science-reader", "science-verifier"}


def submit_parent_transcript_mirror(state: State) -> bool:
    """Coalesced single-in-flight atomic mirror of the parent's prose-only transcript.

    - Guarantees at most one in-flight ``WriteParentTranscriptRequest`` per session so
      older writes can never overwrite newer prose.
    - Commits ``rt.parent_transcript_sha`` ONLY upon ``IoCompleted`` (via
      ``handle_parent_transcript_write_event``) so transient ``IoFailed`` errors never
      permanently lock out future retries.
    """
    if not can_mirror_parent_transcript(state):
        return False
    sid = _own_session_id_for(state)
    text = render_prose_transcript(state)
    digest = sha256_text(text)
    rt = workbench_runtime(state)

    if rt.parent_transcript_inflight_op is not None:
        if digest != rt.parent_transcript_inflight_sha:
            rt.parent_transcript_dirty = True
        return False
    if digest == rt.parent_transcript_sha:
        return False

    rt.parent_transcript_seq += 1
    seq = rt.parent_transcript_seq
    op_id = state.io.submit(
        WriteParentTranscriptRequest(
            state_root=_state_root_for(state),
            project_name=_project_name_for(state),
            session_id=sid,
            text=text,
            seq=seq,
        ),
        tag=TAG_PARENT_TRANSCRIPT_WRITE,
        meta={"session_id": sid, "seq": seq},
    )
    rt.parent_transcript_inflight_op = op_id
    rt.parent_transcript_inflight_sha = digest
    rt.parent_transcript_dirty = False
    return True


def handle_parent_transcript_write_event(event: Any, state: State) -> bool:
    """Consume ``IoCompleted``/``IoFailed``/``IoInterrupted`` for parent transcript writes.

    Returns True (and calls ``event.stop()``) if ``event`` belonged to this session's
    in-flight transcript mirror op.
    """
    if not isinstance(event, (IoCompleted, IoFailed, IoInterrupted)):
        return False
    rt = workbench_runtime(state)
    if rt.parent_transcript_inflight_op is None or event.op_id != rt.parent_transcript_inflight_op:
        return False
    if hasattr(event, "stop"):
        event.stop()
    written_sha = rt.parent_transcript_inflight_sha
    rt.parent_transcript_inflight_op = None
    rt.parent_transcript_inflight_sha = ""
    if isinstance(event, IoCompleted):
        rt.parent_transcript_sha = written_sha
    # On IoFailed or IoInterrupted, intentionally do NOT advance rt.parent_transcript_sha
    # so subsequent turns can retry cleanly.
    if rt.parent_transcript_dirty and isinstance(event, IoCompleted):
        rt.parent_transcript_dirty = False
        submit_parent_transcript_mirror(state)
    else:
        rt.parent_transcript_dirty = False
    return True


__all__ = [
    "MAX_PARENT_TRANSCRIPT_CHARS",
    "PARENT_TRANSCRIPT_BUFFER_ID",
    "TAG_PARENT_TRANSCRIPT_READ",
    "TAG_PARENT_TRANSCRIPT_WRITE",
    "can_mirror_parent_transcript",
    "handle_parent_transcript_write_event",
    "render_prose_transcript",
    "submit_parent_transcript_mirror",
]
