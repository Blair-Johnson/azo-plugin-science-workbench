"""Mode hook for the visible ``science-reader`` full-text Q&A worker.

Derived from ``rlm-readonly`` with ``remove-features = ["search"]`` in ``pixi.toml``
so grep, glob, tree, terminal, and file writes are structurally absent.

Provides two Sans-I/O components strictly for ``science-reader`` sessions:
1. ``ScienceReaderSourceInjector``: expands oversized full texts delivered via
   ``SessionArtifact(name="source_text", kind="text")`` in-place before turn 1 so 100%
   of every paper is always in context from turn 1.
2. ``ScienceReaderParentTranscriptSync``: registers the live, read-only, prose-only
   ``parent_transcript`` special buffer (normal chronological order, no tool calls) and
   refreshes it from disk on every ``view(buffer="parent_transcript")`` call so readers
   can resolve question ambiguities against the parent's latest conversation context.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
import sys
from typing import Any

_SRC_DIR = os.path.dirname(os.path.realpath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from agent_utils.core.events import (
    Event,
    InterruptRequested,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    RunToolCall,
    SessionRestored,
    ToolCallFinished,
)
from agent_utils.core.pipeline import EmitFn, Feature
from agent_utils.core.state import State
from agent_utils.core.tool import Tool
from agent_utils.features.buffers import BufferManagerProvider
from agent_utils.features.core import IoFence, ToolRunner
from agent_zoo.core.feature_state import rlm_state, session_contract, session_state
from agent_zoo.events import SessionDataReceived, SessionReady, ShutdownRequested, UserEntriesAppended

from science_workbench_lib.corpus_driver import (
    ReadParentTranscriptRequest,
    ScienceCorpusDriver,
)
from science_workbench_lib.parent_transcript import (
    PARENT_TRANSCRIPT_BUFFER_ID,
    TAG_PARENT_TRANSCRIPT_READ,
)

READER_SOURCE_ARTIFACT_NAME = "source_text"
READER_SOURCE_ARTIFACT_PLACEHOLDER = "<<<SCIENCE_READER_SOURCE_ARTIFACT:source_text>>>"
_RUNTIME_KEY = "science_reader_source_injector"
_PARENT_TRANSCRIPT_RUNTIME_KEY = "science_reader_parent_transcript"
_DEFAULT_EMPTY_TRANSCRIPT = (
    "# Parent Session Transcript (Prose Only — Chronological)\n\n"
    "(No parent transcript is currently available.)\n"
)


def _parent_transcript_box(state: State) -> dict[str, Any]:
    return state.runtime(_PARENT_TRANSCRIPT_RUNTIME_KEY, dict)


def _parent_transcript_provider(state: State) -> str:
    box = _parent_transcript_box(state)
    text = box.get("text")
    return str(text) if isinstance(text, str) and text else _DEFAULT_EMPTY_TRANSCRIPT


def _bind_parent_transcript_buffer(state: State) -> None:
    bm = getattr(state, "buffer_manager", None)
    if bm is not None:
        bm.register_special_buffer(
            PARENT_TRANSCRIPT_BUFFER_ID,
            _parent_transcript_provider,
            replace=True,
        )


def _resolve_parent_and_root_sids(state: State) -> tuple[str, str]:
    parent_sid = ""
    root_sid = ""
    try:
        smeta = session_state(state)
        own = str(smeta.session_id or "").strip()
        p = str(smeta.parent_session_id or "").strip()
        if p and p != own:
            parent_sid = p
    except Exception:
        pass
    try:
        if "core.session_contract" in state.features:
            contract = session_contract(state)
            if contract is not None and contract.root_session_id:
                root_sid = str(contract.root_session_id).strip()
    except Exception:
        pass
    if not root_sid:
        try:
            r_root = str(rlm_state(state).root_session_id or "").strip()
            if r_root:
                root_sid = r_root
        except Exception:
            pass
    return parent_sid or root_sid, root_sid or parent_sid


def _reader_state_root(state: State) -> str:
    cfg = getattr(state, "config", None)
    if isinstance(cfg, Mapping):
        for key in ("state_root", "store_root"):
            val = str(cfg.get(key) or "").strip()
            if val:
                return val
    return ""


def _reader_project_name(state: State) -> str:
    try:
        proj = str(session_state(state).project_name or "").strip()
        if proj:
            return proj
    except Exception:
        pass
    return "default"


class ScienceReaderSourceInjector:
    """Expand ``<<<SCIENCE_READER_SOURCE_ARTIFACT:source_text>>>`` directly into entries."""

    _singleton = True
    handles = (SessionDataReceived, UserEntriesAppended, SessionReady)
    reads = {"entries"}
    writes = {"entries", "dirty"}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        box = state.runtime(_RUNTIME_KEY, dict)
        if isinstance(event, SessionDataReceived):
            for art in event.artifacts or ():
                if str(getattr(art, "name", "") or "") == READER_SOURCE_ARTIFACT_NAME:
                    data = getattr(art, "data", None)
                    if isinstance(data, str) and data:
                        box[READER_SOURCE_ARTIFACT_NAME] = data

        source_text = box.get(READER_SOURCE_ARTIFACT_NAME)
        if not isinstance(source_text, str) or not source_text:
            return

        replaced = False
        for entry in getattr(state, "entries", ()) or ():
            for msg in getattr(entry, "messages", ()) or ():
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str) and READER_SOURCE_ARTIFACT_PLACEHOLDER in content:
                    msg["content"] = content.replace(READER_SOURCE_ARTIFACT_PLACEHOLDER, source_text)
                    replaced = True
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            if READER_SOURCE_ARTIFACT_PLACEHOLDER in part["text"]:
                                part["text"] = part["text"].replace(
                                    READER_SOURCE_ARTIFACT_PLACEHOLDER, source_text
                                )
                                replaced = True
        if replaced:
            box.pop(READER_SOURCE_ARTIFACT_NAME, None)
            state.dirty = True


class ScienceReaderParentTranscriptSync:
    """Expose and live-refresh the readonly ``parent_transcript`` prose buffer on ``science-reader``."""

    _singleton = True
    handles = (
        SessionReady,
        SessionRestored,
        UserEntriesAppended,
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        InterruptRequested,
        ShutdownRequested,
    )
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    def on_deadline(self, tc: Any, state: State, emit: EmitFn) -> bool:
        box = _parent_transcript_box(state)
        pending: dict[Any, Any] = box.get("pending") or {}
        op = getattr(tc, "waiting_op", None)
        if op is not None and op in pending:
            pending.pop(op, None)
            state.io.cancel(op)
            tc.waiting_op = None
            tc._owner = None
            tc.result = "ERROR: Timed out refreshing parent_transcript."
            tc.error = True
            emit(ToolCallFinished(tc))
            return True
        return False

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, (SessionReady, SessionRestored, UserEntriesAppended)):
            _bind_parent_transcript_buffer(state)
            return

        box = _parent_transcript_box(state)
        pending: dict[Any, Any] = box.setdefault("pending", {})
        synced: set[str] = box.setdefault("synced", set())

        if isinstance(event, RunToolCall):
            _bind_parent_transcript_buffer(state)
            tc = event.tool_call
            if tc.result is not None:
                return
            args = tc.parsed_args or {}
            target = str(args.get("buffer") or args.get("buffer_id") or "").strip()
            if target != PARENT_TRANSCRIPT_BUFFER_ID:
                return
            if tc.name == "close_buffer":
                event.stop()
                if tc.started_at is None:
                    tc.started_at = event.ts
                tc.result = (
                    f"ERROR: {PARENT_TRANSCRIPT_BUFFER_ID} is a live read-only buffer and cannot be closed."
                )
                tc.error = True
                tc.finished_at = event.ts
                tc._owner = None
                emit(ToolCallFinished(tc))
                return
            if tc.name not in {"view", "grep"}:
                return
            if tc.id in synced:
                return
            parent_sid, root_sid = _resolve_parent_and_root_sids(state)
            if not parent_sid:
                box["text"] = _DEFAULT_EMPTY_TRANSCRIPT
                return
            event.stop()
            op = state.io.submit(
                ReadParentTranscriptRequest(
                    state_root=_reader_state_root(state),
                    project_name=_reader_project_name(state),
                    parent_session_id=parent_sid,
                    root_session_id=root_sid,
                ),
                tag=TAG_PARENT_TRANSCRIPT_READ,
                meta={"parent_session_id": parent_sid},
            )
            pending[op] = tc
            tc.waiting_op = op
            tc._owner = self
            return

        if isinstance(event, (IoCompleted, IoFailed)):
            tc = pending.pop(event.op_id, None)
            if tc is None:
                return
            event.stop()
            if isinstance(event, IoCompleted) and isinstance(event.value, Mapping):
                box["text"] = str(event.value.get("text") or _DEFAULT_EMPTY_TRANSCRIPT)
            if len(synced) > 256:
                synced.clear()
            synced.add(tc.id)
            tc.waiting_op = None
            tc._owner = None
            emit(RunToolCall(tc))
            return

        if isinstance(event, IoInterrupted):
            tc = pending.pop(event.op_id, None)
            if tc is not None:
                tc.waiting_op = None
                tc._owner = None
            return

        if isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            for op in list(pending):
                pending.pop(op, None)
                state.io.cancel(op)
            return

        if isinstance(event, ShutdownRequested):
            for op in list(pending):
                pending.pop(op, None)
                state.io.cancel(op)


def science_reader_feature() -> Feature:
    """Build the pure Sans-I/O ``science_reader`` feature."""
    return Feature(
        name="science_reader",
        depends_on={"core"},
        components=[
            ScienceReaderSourceInjector(),
            ScienceReaderParentTranscriptSync(),
        ],
        order=[
            IoFence,
            BufferManagerProvider,
            ScienceReaderSourceInjector,
            ToolRunner,
            ScienceReaderParentTranscriptSync,
            Tool,
        ],
        drivers=[ScienceCorpusDriver],
    )


def register_features(builder: Any, *, config: Any) -> None:
    """Register inline source-text injection and live ``parent_transcript`` for ``science-reader``."""
    del config
    if hasattr(builder, "has") and builder.has("science_rlm_bridge"):
        builder.remove("science_rlm_bridge")
    builder.add(science_reader_feature())

