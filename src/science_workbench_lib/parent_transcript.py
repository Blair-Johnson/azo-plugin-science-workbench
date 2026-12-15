"""Pure Sans-I/O chronological prose-only parent transcript helpers for ``science-reader``.

Renders a parent session's conversation into clean top-down Markdown containing ONLY
user prose and assistant prose — omitting system prompts, tool calls, tool results,
reasoning/thinking blocks, and system-generated interrupt notices.

Parents mirror the trimmed prose atomically to:
``<state_root>/projects/<project>/plugins/science-workbench/transcripts/<session_id>.md``
so running ``science-reader`` workers always see live up-to-date parent prose on demand
whenever they call ``view(buffer="parent_transcript")``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

from agent_utils.core.state import State
from agent_zoo.core.feature_state import session_state

from science_workbench_lib.corpus_driver import WriteParentTranscriptRequest
from science_workbench_lib.state import sha256_text, workbench_runtime

PARENT_TRANSCRIPT_BUFFER_ID = "parent_transcript"
TAG_PARENT_TRANSCRIPT_WRITE = "science_parent_transcript_write"
TAG_PARENT_TRANSCRIPT_READ = "science_parent_transcript_read"

_USER_BLOCK_RE = re.compile(
    r"---\s*USER\s*---\s*(.*?)\s*---\s*END USER\s---",
    re.DOTALL,
)
_AGENT_MESSAGES_BLOCK_RE = re.compile(
    r"---\s*AGENT MESSAGES\s*---.*?---\s*END AGENT MESSAGES\s---",
    re.DOTALL,
)
_SYSTEM_NOTICE_LINE_RE = re.compile(
    r"^\[(?:System|RLM job|Science |Terminal command|web_fetch_local|web_search_local|Interrupt )[^\]]*\]",
)
_OMITTED_BLOCK_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking", "tool_use", "tool_result"})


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
            btype = str(block.get("type") or "").strip().lower()
            if btype in _OMITTED_BLOCK_TYPES:
                continue
            if btype in {"text", "input_text", "output_text", ""}:
                txt = str(block.get("text") or block.get("content") or "")
                if txt:
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, Mapping):
        btype = str(content.get("type") or "").strip().lower()
        if btype in _OMITTED_BLOCK_TYPES:
            return ""
        return _extract_prose_content(content.get("content") or content.get("text") or "")
    return ""


def _clean_user_prose(raw: str) -> str:
    """Extract genuine human user prose, stripping system/agent-interrupt framing."""
    text = str(raw or "").strip()
    if not text:
        return ""
    user_matches = [m.group(1).strip() for m in _USER_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if user_matches:
        return "\n\n".join(user_matches)
    # Strip agent message batches if present alongside non-wrapped text.
    stripped = _AGENT_MESSAGES_BLOCK_RE.sub("", text).strip()
    if not stripped:
        return ""
    # Skip pure system/background interrupt notifications when not wrapped in --- USER ---.
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    if _SYSTEM_NOTICE_LINE_RE.match(first_line):
        return ""
    return stripped


def _entry_is_system_interrupt(entry: Any) -> bool:
    if bool(getattr(entry, "system_generated", False)):
        return True
    kind = str(getattr(entry, "kind", "") or "").strip().lower()
    if kind in {"system", "interrupt", "notice", "tool", "tool_result"}:
        return True
    return False


def render_prose_transcript(state: State) -> str:
    """Render ``state.entries`` in top-down chronological order as prose-only Markdown.

    Includes ONLY user messages and assistant prose; omits system prompts, tool calls,
    tool results, reasoning blocks, and system-generated interrupt messages.
    """
    entries = getattr(state, "entries", ()) or ()
    blocks: list[tuple[str, str]] = []

    for idx, entry in enumerate(entries):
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
            if idx == 0 and role == "system":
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

    return "\n".join(lines).rstrip() + "\n"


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


def submit_parent_transcript_mirror(state: State) -> bool:
    """Atomically mirror the parent session's prose-only transcript if changed since last write."""
    sid = _own_session_id_for(state)
    if not sid:
        return False
    # Never mirror from inside a science-reader or science-verifier worker.
    try:
        mode = str(session_state(state).mode_name or "").strip().lower()
    except Exception:
        mode = ""
    if mode in {"science-reader", "science-verifier"}:
        return False

    text = render_prose_transcript(state)
    digest = sha256_text(text)
    rt = workbench_runtime(state)
    if digest == rt.parent_transcript_sha:
        return False
    rt.parent_transcript_sha = digest
    state.io.submit(
        WriteParentTranscriptRequest(
            state_root=_state_root_for(state),
            project_name=_project_name_for(state),
            session_id=sid,
            text=text,
        ),
        tag=TAG_PARENT_TRANSCRIPT_WRITE,
        meta={"session_id": sid},
    )
    return True


__all__ = [
    "PARENT_TRANSCRIPT_BUFFER_ID",
    "TAG_PARENT_TRANSCRIPT_READ",
    "TAG_PARENT_TRANSCRIPT_WRITE",
    "render_prose_transcript",
    "submit_parent_transcript_mirror",
]
