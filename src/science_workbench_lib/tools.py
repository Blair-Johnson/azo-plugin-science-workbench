"""Pure Sans-I/O agent tools for Science Workbench.

Design principles:
- Curated, low-token plain text returns tailored for research workflows.
- Bare citation IDs (``[src_01]``, ``[span_01]``, ``[note_01]``) everywhere — never ask
  the agent to construct ``azo://`` links manually (handled automatically by
  ``ScienceCitationRenderer`` on ``USER_RENDER_CHANNEL``).
- Automatic verification downgrade whenever substantive metadata or tracked text changes.
- All paper span citations are regex-anchored (``start_regex``..``end_regex``) on tracked
  ``fulltext`` or ``abstract`` buffers so stale quotes are never retained after text updates.
- Project-scoped corpus persistence keyed by ``project + corpus_key`` (``save_corpus``,
  ``list_corpora``, ``import_corpus``).
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import PurePath
import re
from typing import Any

from agent_utils.core.events import (
    Event,
    InterruptRequested,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    IoLost,
    RenderRequested,
    RunToolCall,
    SessionRestored,
    ToolCallFinished,
)
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import State, ToolCall
from agent_utils.features.interrupts import InterruptQueued
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_zoo.events import ShutdownRequested
from agent_utils.core.tool import Tool
from agent_zoo.core.feature_state import session_state
from agent_zoo.durability import session_cwd

from science_workbench_lib.corpus_driver import (
    CorpusCasMutateRequest,
    CorpusCasSyncRequest,
    ImportCorpusRequest,
    IngestFileToCorpusRequest,
    ListCorporaRequest,
    SaveCorpusBlobRequest,
    SaveCorpusManifestRequest,
    WriteScienceBindingRequest,
    validate_corpus_segment,
)
from science_workbench_lib.databases import classify_corpus_polarity
from science_workbench_lib.panels import publish_active_panels
from science_workbench_lib.query_expr import (
    compile_where_expr,
    compute_sources_breakdown,
    group_source_records,
    resolve_source_field,
    sort_source_records,
)
from science_workbench_lib.span_driver import (
    MAX_ANCHOR_BYTES,
    ClipScienceSpanRequest,
    ScienceClipError,
)
from science_workbench_lib.state import (
    MAX_REGEX_PATTERN_LEN,
    NOTE_BUFFER_PREFIX,
    REF_BUFFER_PREFIX,
    SCIENCE_INDEX_BUFFER_IDS,
    SPAN_BUFFER_PREFIX,
    SUBSTANTIVE_METADATA_FIELDS,
    ScienceWorkbenchState,
    SpanMatchError,
    allocate_note_id,
    allocate_source_id,
    allocate_span_id,
    append_verification_log,
    apply_cas_snapshot,
    bind_science_namespaces,
    build_corpus_seed,
    create_note_record,
    create_source_record,
    create_span_record,
    downgrade_source_if_needed,
    effective_corpus_key,
    effective_root_session_id,
    encode_json,
    get_source_tracked_text,
    is_ephemeral_temp_path,
    is_science_buffer_id,
    known_blob_shas,
    match_regex_span,
    normalize_source_record_inplace,
    normalize_tags,
    note_buffer_id,
    notes_for_source,
    ref_abstract_buffer_id,
    ref_buffer_id,
    ref_fulltext_buffer_id,
    revalidate_source_spans,
    science_tools_available,
    set_source_buffer_metadata,
    span_buffer_id,
    spans_for_source,
    validate_access_tier,
    validate_claim_status,
    validate_target_buffer,
    validate_verification_status,
    workbench_config,
    workbench_runtime,
    workbench_state,
)

CORE_METADATA_FIELDS: tuple[str, ...] = ("authors", "year", "venue", "doi", "abstract")

TAG_SET_SOURCE_TEXT = "science_set_source_text"
TAG_CORPUS_SAVE = "science_corpus_save"
TAG_CORPUS_LIST = "science_corpus_list"
TAG_CORPUS_IMPORT = "science_corpus_import"
TAG_BG_BLOB_SAVE = "science_bg_blob_save"
TAG_CAS_MUTATE = "science_cas_mutate"
TAG_CAS_SYNC = "science_cas_sync"
TAG_BINDING_WRITE = "science_binding_write"


def _norm_title(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _norm_doi(text: str) -> str:
    raw = str(text or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw


def _short_author(authors: str) -> str:
    raw = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(authors or "")).strip()
    if not raw:
        return "Unknown"
    has_et_al = bool(re.search(r"\bet\s+al\.?\b", raw, re.IGNORECASE))
    cleaned = re.sub(r"\bet\s+al\.?", "", raw, flags=re.IGNORECASE).strip(" ,;.")
    parts = [p.strip() for p in re.split(r"[,;&]|\band\b", cleaned) if p.strip()]
    if not parts:
        return "Unknown"
    tokens = [re.sub(r"^[^A-Za-z]+|[^A-Za-z'\-]+$", "", t) for t in parts[0].split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return "Unknown"
    surname = tokens[-1]
    return f"{surname} et al." if (has_et_al or len(parts) > 1) else surname


def _preview_text(text: str, limit: int) -> tuple[str, bool]:
    clean = str(text or "").strip()
    if len(clean) <= limit:
        return clean, False
    return clean[: max(1, limit - 1)].rstrip() + "…", True


def _missing_core_fields(src: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in CORE_METADATA_FIELDS:
        val = src.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(key)
    return missing


def _find_duplicate_source(
    durable: ScienceWorkbenchState, *, title: str, doi: str
) -> dict[str, Any] | None:
    ndoi = _norm_doi(doi)
    ntitle = _norm_title(title)
    for src in durable.sources.values():
        if ndoi and _norm_doi(str(src.get("doi") or "")) == ndoi:
            return src
        if ntitle and _norm_title(str(src.get("title") or "")) == ntitle:
            return src
    return None


def _state_root_str(state: State) -> str:
    cfg = getattr(state, "config", None)
    if isinstance(cfg, Mapping):
        for key in ("state_root", "store_root"):
            val = str(cfg.get(key) or "").strip()
            if val:
                return val
    return ""


def _project_name(state: State) -> str:
    try:
        return str(session_state(state).project_name or "default").strip() or "default"
    except Exception:
        return "default"


def _build_corpus_manifest(durable: ScienceWorkbenchState, corpus_key: str) -> dict[str, Any]:
    return {
        "corpus_key": corpus_key,
        "sources": {k: dict(v) for k, v in durable.sources.items()},
        "spans": {k: dict(v) for k, v in durable.spans.items()},
        "notes": {k: dict(v) for k, v in durable.notes.items()},
        "span_buffers": dict(durable.span_buffers),
        "next_source_num": durable.next_source_num,
        "next_span_num": durable.next_span_num,
        "next_note_num": durable.next_note_num,
    }


def _collect_corpus_blobs(
    durable: ScienceWorkbenchState,
    rt: Any,
) -> dict[str, str]:
    blobs: dict[str, str] = {}
    for sid, src in durable.sources.items():
        for kind in ("fulltext", "abstract"):
            text = get_source_tracked_text(durable, rt, sid, kind)
            if text and text.strip():
                blobs[ref_buffer_id(sid, kind)] = text
    return blobs


def _submit_bg_blob_save(
    state: State,
    *,
    source_id: str,
    kind: str,
    text: str,
) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    ckey = effective_corpus_key(state, durable)
    op = state.io.submit(
        SaveCorpusBlobRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            source_id=source_id,
            kind=kind,
            text=text,
            manifest=_build_corpus_manifest(durable, ckey),
        ),
        tag=TAG_BG_BLOB_SAVE,
        meta={"source_id": source_id, "kind": kind},
    )
    rt.corpus_ops[op] = {"op_type": "bg_blob_save", "source_id": source_id, "kind": kind}


def _complete_tc_text(
    tc: ToolCall,
    text: str,
    ts: float | None,
    emit: EmitFn,
    *,
    error: bool = False,
) -> None:
    tc.waiting_op = None
    tc._owner = None
    tc.result = text
    tc.error = error
    if ts is not None:
        tc.finished_at = ts
    emit(ToolCallFinished(tc))


def _cas_seed_if_uninitialized(state: State) -> tuple[dict[str, Any] | None, dict[str, str]]:
    rt = workbench_runtime(state)
    if rt.corpus_cas_version > 0:
        return None, {}
    return build_corpus_seed(state)


def _submit_cas_mutate_tool(
    tool: Tool,
    state: State,
    tc: ToolCall,
    *,
    cas_op: str,
    payload: dict[str, Any],
    op_type: str,
    tag: str = TAG_CAS_MUTATE,
) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    bind_science_namespaces(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_uninitialized(state)
    op = state.io.submit(
        CorpusCasMutateRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            op=cas_op,
            payload=payload,
            max_span_chars=cfg.limits.max_span_chars,
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=tag,
        meta={"cas_op": cas_op, "corpus_key": ckey},
    )
    rt.corpus_ops[op] = {"op_type": op_type, "tc": tc, "cas_op": cas_op}
    tc._owner = tool
    tc.waiting_op = op


def _submit_cas_sync_tool(
    tool: Tool,
    state: State,
    tc: ToolCall,
    *,
    op_type: str,
    extra: dict[str, Any] | None = None,
) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    bind_science_namespaces(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_uninitialized(state)
    op = state.io.submit(
        CorpusCasSyncRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            known_version=int(rt.corpus_cas_version or 0),
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_CAS_SYNC,
        meta={"corpus_key": ckey},
    )
    info = {"op_type": op_type, "tc": tc}
    if extra:
        info.update(extra)
    rt.corpus_ops[op] = info
    tc._owner = tool
    tc.waiting_op = op


def _has_more_batch_tools(state: State) -> bool:
    pending = getattr(state, "pending_tool_calls", None) or ()
    cursor = int(getattr(state, "tool_cursor", 0) or 0)
    return cursor + 1 < len(pending)


def _has_pending_cas_mutate(rt: Any) -> bool:
    return any(
        str(info.get("op_type") or "").startswith("cas_mutate:") and not info.get("detached")
        for info in rt.corpus_ops.values()
    )


def _flush_cas_render_if_idle(state: State, emit: EmitFn, *, force: bool = False) -> None:
    rt = workbench_runtime(state)
    if _has_more_batch_tools(state) or _has_pending_cas_mutate(rt):
        if force:
            rt.cas_render_deferred = True
        return
    if force or rt.cas_render_deferred:
        rt.cas_render_deferred = False
        if not rt.is_rlm_bridge:
            publish_active_panels(state)
        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))


def _deliver_detached_tool_interrupt(
    state: State,
    emit: EmitFn,
    *,
    tool_name: str,
    text: str,
    error: bool = False,
) -> None:
    if getattr(state, "shutdown", False):
        return
    tag = "failed" if error else "completed"
    body = str(text or "").strip()
    msg = f"[{tool_name} {tag}]\n{body}" if body else f"[{tool_name} {tag}]"
    emit(InterruptQueued(message=msg, source="science-workbench"))


class _CasMutateTool(Tool):
    """Base class for Science Workbench tools executing atomic CAS corpus mutations."""

    group = "Science Workbench"
    cas_op: str = ""
    io_tag = TAG_CAS_MUTATE
    handles = (
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        IoLost,
        InterruptRequested,
        ShutdownRequested,
        SessionRestored,
    )
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=True, bridge_only=self._bridge_only)

    @property
    def _op_type(self) -> str:
        return f"cas_mutate:{self.cas_op or self.name}"

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops and rt.corpus_ops[op].get("op_type") == self._op_type:
            # Keep the in-flight CAS mutation alive so disk commits never orphan; notify asynchronously on completion.
            rt.corpus_ops[op]["detached"] = True
            _complete_tc_text(
                tc,
                (
                    f"Running in background (auto-notifies on completion) | op={self.name} ({op})\n"
                    f"{self.name} is still completing its corpus update on disk. "
                    "Do not re-run it; you will be notified automatically when it finishes."
                ),
                None,
                emit,
                error=False,
            )
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            args = dict(tc.parsed_args or {})
            _submit_cas_mutate_tool(
                self,
                state,
                tc,
                cas_op=self.cas_op or self.name,
                payload=args,
                op_type=self._op_type,
                tag=self.io_tag,
            )
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != self._op_type:
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc = pending["tc"]
            detached = bool(pending.get("detached", False))
            if isinstance(event, IoFailed):
                err_txt = f"ERROR: {event.error}"
                _flush_cas_render_if_idle(state, emit, force=False)
                if detached:
                    _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=err_txt, error=True)
                else:
                    _complete_tc_text(tc, err_txt, event.ts, emit, error=True)
                return
            val = event.value if isinstance(event.value, Mapping) else {}
            if val.get("status") != "complete":
                err_txt = f"ERROR: {val.get('message') or val.get('result_text') or 'Corpus CAS operation failed.'}"
                _flush_cas_render_if_idle(state, emit, force=False)
                if detached:
                    _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=err_txt, error=True)
                else:
                    _complete_tc_text(tc, err_txt, event.ts, emit, error=True)
                return
            if val.get("manifest") is not None:
                apply_cas_snapshot(
                    state,
                    cas_version=int(val.get("cas_version") or 0),
                    manifest=val.get("manifest"),
                    blobs=val.get("blobs") or {},
                    removed_buffers=val.get("removed_buffers") or (),
                )
                if detached:
                    if not getattr(state, "shutdown", False):
                        rt.cas_render_deferred = False
                        if not rt.is_rlm_bridge:
                            publish_active_panels(state)
                        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
                else:
                    _flush_cas_render_if_idle(state, emit, force=True)
            elif not detached:
                _flush_cas_render_if_idle(state, emit, force=False)
            res_text = str(val.get("result_text") or "")
            is_err = bool(val.get("is_error", False))
            if detached:
                _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=res_text, error=is_err)
            else:
                _complete_tc_text(tc, res_text, event.ts, emit, error=is_err)
        elif isinstance(event, (IoInterrupted, IoLost)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == self._op_type:
                rt.corpus_ops.pop(event.op_id, None)
                detached = bool(pending.get("detached", False))
                if isinstance(event, IoLost):
                    event.stop()
                    _flush_cas_render_if_idle(state, emit, force=False)
                    msg = f"ERROR: {self.name} operation was lost before completing."
                    if detached:
                        _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=True)
                    else:
                        _complete_tc_text(pending["tc"], msg, event.ts, emit, error=True)
                else:
                    if detached:
                        _flush_cas_render_if_idle(state, emit, force=False)
                        _deliver_detached_tool_interrupt(
                            state,
                            emit,
                            tool_name=self.name,
                            text=f"ERROR: {self.name} operation was interrupted before completing.",
                            error=True,
                        )
                    else:
                        pending["tc"].waiting_op = None
                        pending["tc"]._owner = None
                        _flush_cas_render_if_idle(state, emit, force=False)
        elif isinstance(event, (ShutdownRequested, SessionRestored)):
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == self._op_type:
                    rt.corpus_ops.pop(op, None)
                    if isinstance(event, ShutdownRequested):
                        state.io.cancel(op)
            rt.cas_render_deferred = False
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            cancelled_any = False
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == self._op_type and not info.get("detached"):
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)
                    cancelled_any = True
            if cancelled_any:
                _flush_cas_render_if_idle(state, emit, force=False)


class _CasReadTool(Tool):
    """Base class for read-only Science Workbench tools that CAS-sync before reading."""

    group = "Science Workbench"
    io_tag = TAG_CAS_SYNC
    handles = (
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        IoLost,
        InterruptRequested,
        ShutdownRequested,
        SessionRestored,
    )
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=False, bridge_only=self._bridge_only)

    @property
    def _op_type(self) -> str:
        return f"cas_read:{self.name}"

    def _run_synced(self, state: State, args: dict[str, Any]) -> str:
        return str(self.call(state, **args))

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops and rt.corpus_ops[op].get("op_type") == self._op_type:
            rt.corpus_ops[op]["detached"] = True
            _complete_tc_text(
                tc,
                (
                    f"Running in background (auto-notifies on completion) | op={self.name} ({op})\n"
                    f"{self.name} is still syncing the corpus from disk. "
                    "Do not re-run it; you will be notified automatically when it finishes."
                ),
                None,
                emit,
                error=False,
            )
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            _submit_cas_sync_tool(self, state, tc, op_type=self._op_type)
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != self._op_type:
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
            detached = bool(pending.get("detached", False))
            if isinstance(event, IoCompleted) and isinstance(event.value, Mapping):
                val = event.value
                if val.get("status") == "complete" and not val.get("unchanged") and val.get("manifest") is not None:
                    changed = apply_cas_snapshot(
                        state,
                        cas_version=int(val.get("cas_version") or 0),
                        manifest=val.get("manifest"),
                        blobs=val.get("blobs") or {},
                        removed_buffers=val.get("removed_buffers") or (),
                    )
                    if changed:
                        if detached:
                            if not getattr(state, "shutdown", False):
                                rt.cas_render_deferred = False
                                if not rt.is_rlm_bridge:
                                    publish_active_panels(state)
                                emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
                        else:
                            _flush_cas_render_if_idle(state, emit, force=True)
            args = dict(tc.parsed_args or {})
            try:
                out = self._run_synced(state, args)
                is_err = out.startswith("ERROR:")
            except TypeError as exc:
                out = f"ERROR: Invalid arguments for {self.name}: {exc}"
                is_err = True
            except Exception as exc:
                out = f"ERROR: {exc}"
                is_err = True
            if detached:
                _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=out, error=is_err)
            else:
                _complete_tc_text(tc, out, event.ts, emit, error=is_err)
        elif isinstance(event, (IoInterrupted, IoLost)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == self._op_type:
                rt.corpus_ops.pop(event.op_id, None)
                detached = bool(pending.get("detached", False))
                if isinstance(event, IoLost):
                    event.stop()
                    msg = f"ERROR: {self.name} corpus sync was lost before completing."
                    if detached:
                        _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=True)
                    else:
                        _complete_tc_text(pending["tc"], msg, event.ts, emit, error=True)
                else:
                    if detached:
                        _deliver_detached_tool_interrupt(
                            state,
                            emit,
                            tool_name=self.name,
                            text=f"ERROR: {self.name} corpus sync was interrupted before completing.",
                            error=True,
                        )
                    else:
                        pending["tc"].waiting_op = None
                        pending["tc"]._owner = None
        elif isinstance(event, (ShutdownRequested, SessionRestored)):
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == self._op_type:
                    rt.corpus_ops.pop(op, None)
                    if isinstance(event, ShutdownRequested):
                        state.io.cancel(op)
            rt.cas_render_deferred = False
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == self._op_type and not info.get("detached"):
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


# ---------------------------------------------------------------------------
# Source Registry Tools
# ---------------------------------------------------------------------------


class RegisterSource(_CasMutateTool):
    """Register a paper, URL, dataset, or local document and receive a stable source ID."""

    name = "register_source"
    cas_op = "register_source"

    def call(
        self,
        state: State,
        title: str,
        authors: str = "",
        year: int | None = None,
        venue: str = "",
        url: str = "",
        doi: str = "",
        local_path: str = "",
        abstract: str = "",
        findings: str = "",
        tags: list[str] | None = None,
        pinned: bool = False,
        citations: int | None = None,
        notes: str = "",
    ) -> str:
        """Register a research source to obtain a stable ID (e.g. ``src_01``).

        New sources always start as ``unverified``; run ``verify_source(source_id)`` to
        independently cross-check metadata and acquire full text. Cite registered sources
        in prose simply as ``[src_01]`` (links are rendered automatically).

        Args:
            title: Title of the paper, document, dataset, or web resource.
            authors: Comma-separated author list.
            year: Publication year, if known.
            venue: Journal, conference, preprint server, or publisher.
            url: Canonical URL for the source.
            doi: Digital Object Identifier (DOI), if available.
            local_path: Local file path corresponding to this source, if any.
            abstract: Verbatim abstract (if already obtained; also exposed as ``ref_src_XX_abstract``).
            findings: Key empirical or theoretical findings.
            tags: Optional topic tags for filtering.
            pinned: Whether to pin this source for quick access.
            citations: Optional citation count.
            notes: Additional researcher notes on this source.
        """
        raise NotImplementedError("RegisterSource executes via _CasMutateTool.handle()")


class UpdateSource(_CasMutateTool):
    """Correct or enrich metadata, findings, tags, scan fields, or notes on one or many registered sources."""

    name = "update_source"
    cas_op = "update_source"

    def call(
        self,
        state: State,
        source_id: str = "",
        source_ids: list[str] | None = None,
        where: str = "",
        verification_status: str | None = None,
        status_reason: str = "",
        pinned: bool | None = None,
        notes: str | None = None,
        append_notes: str | None = None,
        findings: str | None = None,
        append_findings: str | None = None,
        tags: list[str] | None = None,
        add_tags: list[str] | None = None,
        remove_tags: list[str] | None = None,
        fields: str | None = None,
        clear_fields: list[str] | None = None,
        dry_run: bool = False,
        citations: int | None = None,
        venue: str | None = None,
        doi: str | None = None,
        url: str | None = None,
        abstract: str | None = None,
        local_path: str | None = None,
        title: str | None = None,
        authors: str | None = None,
        year: int | None = None,
    ) -> str:
        """Correct or incrementally enrich fields on one source (``source_id``) or batch-annotate many sources (``source_ids`` or ``where``).

        Modifying any substantive field (``title``, ``authors``, ``year``, ``venue``, ``doi``,
        ``url``, ``local_path``, ``abstract``) is single-source only and automatically downgrades
        ``verification_status`` to ``unverified``. Non-substantive annotations (``tags``, ``add_tags``,
        ``remove_tags``, ``fields``, ``clear_fields``, ``append_findings``, ``append_notes``, ``pinned``)
        preserve verification status and support atomic batch updates via ``source_ids`` or ``where``
        (``findings``, ``notes``, and ``citations`` are single-source only).

        Cannot set ``verification_status="verified"`` directly — use ``verify_source(source_id)``.

        Args:
            source_id: Single stable source ID (e.g. ``src_01``). Mutually exclusive with ``source_ids`` and ``where``.
            source_ids: Optional list of source IDs for atomic batch non-substantive annotation.
            where: Optional filter expression over metadata and persisted scan ``fields`` for atomic batch annotation (e.g. ``"relevance_score >= 4 and verification_status == 'unverified'"``).
            verification_status: Optional honest non-verified status (``unverified``, ``partial``, ``unverifiable``, ``conflict``; single-source only).
            status_reason: Optional explanation recorded in the verification audit log.
            pinned: Pin or unpin the selected source(s).
            notes: Replace notes text (single-source only).
            append_notes: Append a line/paragraph to existing notes without overwriting.
            findings: Replace findings summary (single-source only).
            append_findings: Append a finding to existing findings without overwriting.
            tags: Replace full list of tags.
            add_tags: Add one or more tags while preserving existing tags.
            remove_tags: Remove one or more tags (case-insensitive) while preserving other tags.
            fields: Optional JSON-encoded object string (e.g. ``'{"reviewed_by": "agent"}'``) of non-substantive structured key/value annotations to merge into ``src["fields"]``.
            clear_fields: Optional list of keys to delete from ``src["fields"]``.
            dry_run: If True, preview the matched sources without applying any mutation.
            citations: Updated citation count (single-source only).
            venue: Corrected publication venue (single-source; downgrades verification).
            doi: Corrected DOI (single-source; downgrades verification).
            url: Corrected canonical URL (single-source; downgrades verification).
            abstract: Corrected verbatim abstract (single-source; downgrades verification & re-validates abstract spans).
            local_path: Updated local file path (single-source; downgrades verification).
            title: Corrected title (single-source; downgrades verification).
            authors: Corrected author list (single-source; downgrades verification).
            year: Corrected publication year (single-source; downgrades verification).
        """
        raise NotImplementedError("UpdateSource executes via _CasMutateTool.handle()")


class SetSourceText(_CasMutateTool):
    """Attach or replace a source's tracked full-text or abstract buffer (with downgrade & span re-validation)."""

    name = "set_source_text"
    cas_op = "set_source_text"
    io_tag = TAG_SET_SOURCE_TEXT
    optional_reads = {"buffer_manager", "cwd", "session_cwd", "terminal_cwd", "config"}

    def call(
        self,
        state: State,
        source_id: str,
        kind: str = "fulltext",
        text: str = "",
        path: str = "",
        buffer_id: str = "",
        source_format: str = "",
        reason: str = "",
    ) -> str:
        """Store or replace tracked ``fulltext`` or ``abstract`` text for a registered source.

        Provide exactly ONE content input:
        - ``path``: local UTF-8 text or Markdown file (e.g. output from ``pdftotext`` or ``marker_single``).
        - ``buffer_id``: an existing local buffer ID (avoids copying huge text through tool args).
        - ``text``: direct UTF-8 text string.

        Persists the text to the active corpus, exposes readonly buffer ``ref_<source_id>_<kind>``,
        downgrades ``verification_status`` to ``unverified`` if content changed, and automatically
        re-evaluates all regex spans targeting that buffer (marking broken spans ``stale`` and clearing
        out-of-date quotes).

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            kind: ``fulltext`` (default) or ``abstract``.
            text: Direct UTF-8 text content.
            path: Path to a local UTF-8 text/Markdown file (binary PDFs are rejected with conversion guidance).
            buffer_id: Existing buffer ID whose content should be attached.
            source_format: Optional format tag (``text``, ``markdown``, ``html``, ``latex``, ``pdf_extracted``, ``ocr_markdown``).
            reason: Optional note explaining why the text was added or replaced.
        """
        raise NotImplementedError("SetSourceText executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if not isinstance(event, RunToolCall):
            super().handle(event, state, emit)
            return
        tc = event.tool_call
        if tc.name != self.name or tc.result is not None:
            return
        event.stop()
        if tc.started_at is None:
            tc.started_at = event.ts
        if not self.available(state):
            _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
            return

        args = dict(tc.parsed_args or {})
        sid = str(args.get("source_id") or "").strip()
        raw_kind = str(args.get("kind") or "fulltext").strip()
        text = args.get("text") if args.get("text") is not None else ""
        path = str(args.get("path") or "").strip()
        buffer_id = str(args.get("buffer_id") or "").strip()
        source_format = str(args.get("source_format") or "").strip()
        reason = str(args.get("reason") or "").strip()
        cfg = workbench_config(state)

        try:
            kind = validate_target_buffer(raw_kind)
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        provided = sum(bool(x) for x in (bool(str(text).strip()), bool(path), bool(buffer_id)))
        if provided != 1:
            _complete_tc_text(
                tc,
                "ERROR: Provide exactly one of 'text', 'path', or 'buffer_id'.",
                event.ts,
                emit,
                error=True,
            )
            return

        payload: dict[str, Any] = {
            "source_id": sid,
            "kind": kind,
            "source_format": source_format,
            "reason": reason,
        }
        if path:
            if "\x00" in path:
                _complete_tc_text(tc, "ERROR: path contains NUL byte.", event.ts, emit, error=True)
                return
            payload["path"] = path
            payload["cwd"] = session_cwd(state)
            payload["ocr_command"] = cfg.local_tools.ocr_command
            payload["pdf_text_command"] = cfg.local_tools.pdf_text_command
        elif buffer_id:
            bm = getattr(state, "buffer_manager", None)
            if bm is None:
                _complete_tc_text(tc, "ERROR: buffer_manager is not available.", event.ts, emit, error=True)
                return
            try:
                resolved_buf = bm.resolve_for_read(state, buffer_id)
                content = resolved_buf.text
            except Exception:
                content = None
            if not content or not str(content).strip():
                _complete_tc_text(tc, f"ERROR: Buffer {buffer_id!r} not found or empty.", event.ts, emit, error=True)
                return
            payload["text"] = str(content)
        else:
            payload["text"] = str(text)

        _submit_cas_mutate_tool(
            self,
            state,
            tc,
            cas_op="set_source_text",
            payload=payload,
            op_type=self._op_type,
            tag=self.io_tag,
        )


def _format_corpus_coverage_line(durable: ScienceWorkbenchState, rt: Any) -> str:
    """Build a compact 1-line coverage digest separating verified, unverified, and other statuses."""
    if not durable.sources:
        return ""
    spanned_sids = {
        str(sp.get("source_id") or "")
        for sp in (durable.spans or {}).values()
        if isinstance(sp, Mapping) and sp.get("source_id")
    }
    verified_n = 0
    v_read = 0
    v_spanned = 0
    v_no_abs = 0
    u_total = 0
    u_scanned = 0
    u_unscanned = 0
    u_excluded = 0
    u_no_abs = 0
    other_counts: dict[str, int] = {}

    for sid, s in durable.sources.items():
        vstat = str(s.get("verification_status") or "unverified")
        has_abs = bool(resolve_source_field(s, "has_abstract", durable=durable, rt=rt))
        if vstat == "verified":
            verified_n += 1
            if int(resolve_source_field(s, "reader_count", durable=durable, rt=rt) or 0) > 0:
                v_read += 1
            if sid in spanned_sids:
                v_spanned += 1
            if not has_abs:
                v_no_abs += 1
        elif vstat == "unverified":
            u_total += 1
            if not has_abs:
                u_no_abs += 1
            if classify_corpus_polarity(s) == "negative":
                u_excluded += 1
            elif bool(resolve_source_field(s, "scanned", durable=durable, rt=rt)):
                u_scanned += 1
            else:
                u_unscanned += 1
        else:
            other_counts[vstat] = other_counts.get(vstat, 0) + 1

    v_bits = [f"{v_read} read", f"{v_spanned} w/ spans"]
    if v_no_abs:
        v_bits.append(f"{v_no_abs} no-abstract")
    cov_parts = [f"{verified_n} verified ({', '.join(v_bits)})"]
    if other_counts:
        other_order = ("partial", "verifying", "unverifiable", "conflict", "failed")
        ordered = [f"{other_counts[k]} {k}" for k in other_order if other_counts.get(k)]
        for k, cnt in sorted(other_counts.items()):
            if k not in other_order and cnt:
                ordered.append(f"{cnt} {k}")
        if ordered:
            cov_parts.append(", ".join(ordered))
    if u_total > 0:
        u_bits = [f"{u_scanned} scanned", f"{u_unscanned} unscanned"]
        if u_excluded:
            u_bits.append(f"{u_excluded} excluded")
        if u_no_abs:
            u_bits.append(f"{u_no_abs} no-abstract")
        cov_parts.append(f"{u_total} unverified ({', '.join(u_bits)})")
    return "Coverage: " + " | ".join(cov_parts)


class ListSources(_CasReadTool):
    """List, filter, rank, and group registered sources over metadata and persisted scan fields."""

    name = "list_sources"

    def call(
        self,
        state: State,
        verification_status: str | None = None,
        access_tier: str | None = None,
        pinned_only: bool = False,
        incomplete_only: bool = False,
        tag: str | None = None,
        exclude_tags: list[str] | None = None,
        query: str | None = None,
        where: str = "",
        sort_by: str = "",
        group_by: str = "",
        limit: int = 100,
    ) -> str:
        """List registered sources in a compact index (use ``get_source`` for full details).

        Supports zero-cost querying, sorting, grouping, and value breakdowns over both canonical
        metadata (``year``, ``citations``, ``verification_status``, ``access_tier``, ``pinned``,
        ``tags``, ``has_abstract``, ``has_fulltext``, ``span_count``, ``reader_count``,
        ``note_count``, ``scanned``) and persisted structured
        ``fields`` written by ``scan_abstracts`` or ``update_source``.

        Args:
            verification_status: Optional filter (``unverified``, ``verifying``, ``verified``, ``partial``, ``unverifiable``, ``conflict``, ``failed``).
            access_tier: Optional filter (``full_text``, ``abstract_only``, ``none``).
            pinned_only: If true, only return pinned sources.
            incomplete_only: If true, only return sources missing core metadata (authors, year, venue, doi, or abstract).
            tag: Optional exact tag filter (case-insensitive).
            exclude_tags: Optional tag(s) to exclude (case-insensitive).
            query: Optional case-insensitive substring matched against title, authors, venue, findings, and notes.
            where: Optional filter expression over metadata and persisted scan ``fields`` (e.g. ``"relevance_score >= 4 and focus_area == 'lit_search_and_retrieval'"``).
            sort_by: Optional ranking field (e.g. ``"-relevance_score"``, ``"-citations"``, ``"-year"``, ``"title"``).
            group_by: Optional scalar metadata or scan field (e.g. ``"focus_area"``, ``"year"``) to split output into subsections.
            limit: Maximum rows to return (default 100; pass 0 for all).
        """
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        v_filter = None
        if verification_status is not None and str(verification_status).strip():
            try:
                v_filter = validate_verification_status(verification_status)
            except ValueError as exc:
                return f"ERROR: {exc}"
        a_filter = None
        if access_tier is not None and str(access_tier).strip():
            try:
                a_filter = validate_access_tier(access_tier)
            except ValueError as exc:
                return f"ERROR: {exc}"

        where_pred = None
        where_raw = str(where or "").strip()
        if where_raw:
            try:
                where_pred = compile_where_expr(where_raw)
            except ValueError as exc:
                return f"ERROR: {exc}"

        tag_norm = str(tag or "").strip().lower()
        exc_tags_set: set[str] = set()
        if exclude_tags is not None:
            if isinstance(exclude_tags, str):
                raw_exc = [s.strip() for s in exclude_tags.split(",")]
            elif isinstance(exclude_tags, (list, tuple, set)):
                raw_exc = list(exclude_tags)
            else:
                return f"ERROR: exclude_tags must be a list of tag strings (got {type(exclude_tags).__name__})."
            exc_tags_set = {str(t).strip().lower() for t in raw_exc if str(t or "").strip()}
        q_norm = str(query or "").strip().lower()

        # Validate sort_by / group_by up front even when 0 sources match.
        if str(sort_by or "").strip():
            try:
                sort_source_records([], sort_by=sort_by, durable=durable, rt=rt)
            except ValueError as exc:
                return f"ERROR: {exc}"
        group_field = str(group_by or "").strip()
        if group_field:
            try:
                group_source_records([], group_by=group_field, durable=durable, rt=rt)
            except ValueError as exc:
                return f"ERROR: {exc}"

        matched_records: list[dict[str, Any]] = []
        missing_by_sid: dict[str, list[str]] = {}
        for src in durable.sources.values():
            if v_filter and src.get("verification_status") != v_filter:
                continue
            if a_filter and src.get("access_tier") != a_filter:
                continue
            if pinned_only and not src.get("pinned"):
                continue
            missing = _missing_core_fields(src)
            if incomplete_only and not missing:
                continue
            src_tags = {str(t).lower() for t in (src.get("tags") or ())}
            if tag_norm and tag_norm not in src_tags:
                continue
            if exc_tags_set and (src_tags & exc_tags_set):
                continue
            if q_norm:
                haystack = " ".join(
                    str(src.get(k) or "") for k in ("id", "title", "authors", "venue", "abstract", "findings", "notes")
                ).lower()
                if q_norm not in haystack:
                    continue
            if where_pred is not None and not where_pred(src, durable, rt):
                continue
            matched_records.append(src)
            if incomplete_only and missing:
                missing_by_sid[str(src["id"])] = missing

        total = len(durable.sources)
        if not matched_records:
            if total == 0:
                return "No sources registered yet. Call register_source(...) or import_corpus(...) to populate."
            cov = _format_corpus_coverage_line(durable, rt)
            return f"No sources matched filter ({total} total registered).\n{cov}" if cov else f"No sources matched filter ({total} total registered)."

        sort_spec = ""
        if str(sort_by or "").strip():
            try:
                matched_records, sort_spec = sort_source_records(
                    matched_records, sort_by=sort_by, durable=durable, rt=rt
                )
            except ValueError as exc:
                return f"ERROR: {exc}"

        group_field = str(group_by or "").strip()
        grouped: list[tuple[str, list[Mapping[str, Any]]]] = []
        if group_field:
            try:
                grouped = group_source_records(matched_records, group_by=group_field, durable=durable, rt=rt)
            except ValueError as exc:
                return f"ERROR: {exc}"

        show_fields = bool(where_raw or sort_spec or group_field)

        def _fmt_row(src: Mapping[str, Any]) -> str:
            sid = str(src["id"])
            pin_glyph = "★" if src.get("pinned") else " "
            yr = str(src["year"]) if src.get("year") is not None else "n.d."
            auth = _short_author(str(src.get("authors") or ""))
            venue = str(src.get("venue") or "").strip()
            spans = spans_for_source(durable, sid)
            stale_n = sum(1 for sp in spans if sp.get("verification_status") == "stale")
            span_str = f"{len(spans)} span" if len(spans) == 1 else f"{len(spans)} spans"
            if stale_n:
                span_str += f" ({stale_n} stale)"
            vstat = str(src.get("verification_status") or "unverified")
            tier = str(src.get("access_tier") or "none")
            cites = src.get("citations")
            cites_bit = f" ({cites} cites)" if cites is not None else ""
            parts = [f"- [{sid}] {pin_glyph} [{vstat} | {tier}] {yr}{cites_bit} | {auth} | {src.get('title', '')}"]
            if venue:
                parts.append(venue)
            parts.append(span_str)
            if show_fields and isinstance(src.get("fields"), Mapping) and src["fields"]:
                compact = json.dumps(src["fields"], ensure_ascii=False)
                if len(compact) > 140:
                    compact = compact[:137] + "..."
                parts.append(f"fields={compact}")
            if incomplete_only and sid in missing_by_sid:
                parts.append(f"missing: {', '.join(missing_by_sid[sid])}")
            return " | ".join(parts)

        matched_total = len(matched_records)
        capped = False
        shown_count = 0
        body_lines: list[str] = []
        if grouped:
            remaining = limit if (limit and limit > 0) else matched_total
            for gname, gitems in grouped:
                if remaining <= 0:
                    capped = True
                    break
                body_lines.append(f"### {gname} ({len(gitems)})")
                take = gitems[:remaining]
                if len(take) < len(gitems):
                    capped = True
                for item in take:
                    body_lines.append(_fmt_row(item))
                shown_count += len(take)
                remaining -= len(take)
        else:
            shown = matched_records
            if limit and limit > 0 and len(shown) > limit:
                shown = shown[:limit]
                capped = True
            shown_count = len(shown)
            body_lines = [_fmt_row(item) for item in shown]

        ckey = effective_corpus_key(state, durable)
        verified_n = sum(1 for s in durable.sources.values() if s.get("verification_status") == "verified")
        ft_n = sum(1 for s in durable.sources.values() if s.get("access_tier") == "full_text")
        stale_total = sum(1 for sp in durable.spans.values() if sp.get("verification_status") == "stale")
        stale_bit = f", {stale_total} stale spans" if stale_total else ""
        org_bits: list[str] = []
        if sort_spec:
            org_bits.append(f"sort_by={sort_spec}")
        if group_field:
            org_bits.append(f"group_by={group_field}")
        org_str = f" | {', '.join(org_bits)}" if org_bits else ""
        header = (
            f"Sources ({shown_count} shown / {matched_total} matched / {total} total | "
            f"{verified_n} verified, {ft_n} full_text{stale_bit}{org_str} | corpus={ckey}):"
        )
        coverage_line = _format_corpus_coverage_line(durable, rt)

        breakdown_lines: list[str] = []
        if show_fields:
            breakdowns = compute_sources_breakdown(
                matched_records, group_by=group_field, durable=durable, rt=rt
            )
            if breakdowns:
                breakdown_lines.append("Breakdown:")
                for field, pairs in breakdowns:
                    shown_pairs = pairs[:10]
                    body = ", ".join(f"{lbl} ({cnt})" for lbl, cnt in shown_pairs)
                    if len(pairs) > len(shown_pairs):
                        body += f", +{len(pairs) - len(shown_pairs)} more"
                    breakdown_lines.append(f"  * {field}: {body}")

        footer = (
            f"Truncated to {limit} rows (pass limit=0 or add filters to see all {matched_total})."
            if capped
            else "Use get_source(source_id) for tracked buffer IDs, provenance log, spans, fields, and notes."
        )
        out_lines = [header]
        if coverage_line:
            out_lines.append(coverage_line)
        out_lines.extend(breakdown_lines)
        out_lines.extend(body_lines)
        out_lines.append(footer)
        return "\n".join(out_lines)


class GetSource(_CasReadTool):
    """Inspect metadata, verification provenance, tracked buffer IDs, spans, and notes for one source."""

    name = "get_source"

    def call(self, state: State, source_id: str) -> str:
        """Inspect complete metadata, verification status, readonly buffer IDs, spans, and notes for one source.

        Args:
            source_id: Stable source ID (e.g. ``src_01``).
        """
        durable = workbench_state(state)
        cfg = workbench_config(state)
        sid = str(source_id or "").strip()
        src = durable.sources.get(sid)
        if src is None:
            return f"ERROR: Unknown source_id {sid!r}."

        preview_lim = cfg.limits.tool_preview_chars
        pin_tag = " [pinned]" if src.get("pinned") else ""
        vstatus = str(src.get("verification_status") or "unverified")
        tier = str(src.get("access_tier") or "none")
        lines = [
            f"[{sid}]{pin_tag} [{vstatus} | access={tier}] — {src.get('title', '')}",
        ]
        for label, key in (
            ("authors", "authors"),
            ("year", "year"),
            ("venue", "venue"),
            ("doi", "doi"),
            ("url", "url"),
            ("local_path", "local_path"),
            ("citations", "citations"),
        ):
            val = src.get(key)
            if val is not None and str(val).strip():
                if key == "local_path" and is_ephemeral_temp_path(str(val)):
                    continue
                lines.append(f"{label}: {val}")
        tags = src.get("tags") or []
        if tags:
            lines.append(f"tags: {', '.join(str(t) for t in tags)}")
        fields_map = src.get("fields")
        if isinstance(fields_map, Mapping) and fields_map:
            rendered_fields = json.dumps(fields_map, ensure_ascii=False)
            if len(rendered_fields) > preview_lim:
                rendered_fields = rendered_fields[: preview_lim - 3] + "..."
            lines.append(f"fields: {rendered_fields}")

        # Tracked readonly buffers
        bufs: list[str] = []
        if src.get("fulltext_sha256"):
            fmt = f", {src['source_format']}" if src.get("source_format") else ""
            bufs.append(
                f"{ref_fulltext_buffer_id(sid)} ({int(src.get('fulltext_chars') or 0):,} chars, "
                f"{int(src.get('fulltext_lines') or 0):,} lines{fmt})"
            )
        if src.get("abstract_sha256") or src.get("abstract"):
            bufs.append(
                f"{ref_abstract_buffer_id(sid)} ({int(src.get('abstract_chars') or len(str(src.get('abstract') or ''))):,} chars)"
            )
        if bufs:
            lines.append("buffers (readonly): " + "; ".join(bufs))

        if src.get("verification_summary"):
            lines.append(f"verification_summary: {src['verification_summary']}")
        vsources = src.get("verification_sources") or []
        if vsources:
            lines.append("verification_sources: " + ", ".join(str(u) for u in vsources[:6]))
        vlog = src.get("verification_log") or []
        if vlog:
            lines.append("recent_verification_log:")
            for entry in vlog[-4:]:
                lines.append(
                    f"  - {entry.get('timestamp', '')} [{entry.get('status', '')}] ({entry.get('actor', '')})"
                    + (f": {entry['reason']}" if entry.get("reason") else "")
                )

        rlog = src.get("reader_log") or []
        if rlog:
            lines.append("recent_reader_log:")
            for entry in rlog[-5:]:
                jid = str(entry.get("job_id") or "")
                qcnt = int(entry.get("question_count") or 0)
                bkind = str(entry.get("buffer_kind") or "fulltext")
                bid = str(entry.get("buffer_id") or "")
                buf_part = f" buffer={bid}" if bid else ""
                detail = str(entry.get("summary") or entry.get("error") or "").strip()
                lines.append(
                    f"  - {entry.get('timestamp', '')} [{entry.get('status', '')}] {jid} "
                    f"({qcnt}q, {bkind}{buf_part})"
                    + (f": {detail}" if detail else "")
                )

        missing = _missing_core_fields(src)
        if missing:
            lines.append(f"missing: {', '.join(missing)}")

        if src.get("abstract"):
            abs_prev, truncated = _preview_text(str(src["abstract"]), preview_lim)
            suffix = f"\n  [truncated; full abstract in buffer {ref_abstract_buffer_id(sid)}]" if truncated else ""
            lines.append(f"\nabstract:\n{abs_prev}{suffix}")
        if src.get("findings"):
            f_prev, f_trunc = _preview_text(str(src["findings"]), 4000)
            f_suffix = "\n  [truncated at 4000 chars]" if f_trunc else ""
            lines.append(f"\nfindings:\n{f_prev}{f_suffix}")
        if src.get("notes"):
            n_prev, n_trunc = _preview_text(str(src["notes"]), 4000)
            n_suffix = "\n  [truncated at 4000 chars]" if n_trunc else ""
            lines.append(f"\nnotes:\n{n_prev}{n_suffix}")

        spans = spans_for_source(durable, sid)
        if spans:
            lines.append(f"\nspans ({len(spans)}):")
            for sp in spans:
                sp_status = str(sp.get("verification_status") or "unverified")
                loc = f" ({sp['location']})" if sp.get("location") else ""
                if sp_status == "stale":
                    extra = f" — STALE: {sp.get('stale_reason', '')}"
                else:
                    qprev, _ = _preview_text(str(sp.get("quote") or ""), 140)
                    extra = f' — "{qprev}"' if qprev else ""
                lines.append(f"- [{sp['id']}] [{sp_status}]{loc}: {sp['claim']}{extra}")

        notes = notes_for_source(durable, sid)
        if notes:
            lines.append(f"\nlinked notes ({len(notes)}):")
            for note in notes:
                lines.append(f"- [{note['id']}] ({note_buffer_id(note['id'])}): {note['title']}")

        return "\n".join(lines)


_VALID_SEARCH_SCOPES: frozenset[str] = frozenset(
    {"all", "fulltext", "abstract", "metadata", "spans", "notes"}
)
_MAX_MATCH_LINE_DISPLAY = 600


def _clip_very_long_match_line(line: str, regex: re.Pattern[str]) -> str:
    """Keep single giant minified lines readable while preserving full normal lines."""
    if len(line) <= _MAX_MATCH_LINE_DISPLAY:
        return line
    m = regex.search(line)
    if m is None:
        return line[:_MAX_MATCH_LINE_DISPLAY] + "…"
    half = _MAX_MATCH_LINE_DISPLAY // 2
    start = max(0, m.start() - half)
    end = min(len(line), m.end() + half)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(line) else ""
    return f"{prefix}{line[start:end]}{suffix}"


def _search_lines_with_context(
    text: str,
    regex: re.Pattern[str],
    *,
    context_lines: int,
    max_matches: int,
) -> tuple[list[str], int]:
    """Return ``(formatted_hunks, total_matching_lines)`` for *text*."""
    raw_lines = text.splitlines()
    match_indices: list[int] = [i for i, ln in enumerate(raw_lines) if regex.search(ln)]
    total_hits = len(match_indices)
    if not match_indices:
        return [], 0

    selected = match_indices[:max_matches]
    selected_set = set(selected)
    # Build merged inclusive [lo, hi] context ranges.
    ranges: list[tuple[int, int]] = []
    n = len(raw_lines)
    for idx in selected:
        lo = max(0, idx - context_lines)
        hi = min(n - 1, idx + context_lines)
        if ranges and lo <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
        else:
            ranges.append((lo, hi))

    out: list[str] = []
    for r_i, (lo, hi) in enumerate(ranges):
        if r_i > 0:
            out.append("  --")
        for line_idx in range(lo, hi + 1):
            marker = ">" if line_idx in selected_set else " "
            rendered = _clip_very_long_match_line(raw_lines[line_idx], regex)
            out.append(f"  L{line_idx + 1}{marker} {rendered}")
    if total_hits > len(selected):
        out.append(f"  ... (+{total_hits - len(selected)} more matching line(s))")
    return out, total_hits


class SearchCorpus(_CasReadTool):
    """Regex or literal search across all in-harness tracked full texts, abstracts, metadata, spans, and notes."""

    name = "search_corpus"

    def call(
        self,
        state: State,
        pattern: str,
        scope: str = "all",
        source_ids: list[str] | None = None,
        verification_status: str = "",
        access_tier: str = "",
        where: str = "",
        case_sensitive: bool = False,
        literal: bool = False,
        context_lines: int = 1,
        max_matches_per_item: int = 5,
        max_items: int = 40,
    ) -> str:
        """Search across the durable in-harness Science Workbench corpus (no disk/tempdir grep needed).

        Searches tracked ``ref_*_fulltext`` and ``ref_*_abstract`` buffers, source metadata/findings,
        attributed spans/quotes, and research notes. Returns exact buffer IDs and 1-based line numbers
        so you can discover relevant papers or locate exact regex anchors for ``attribute_span``.

        Args:
            pattern: Regex pattern (or literal text if ``literal=True``).
            scope: Comma-separated scopes from ``all``, ``fulltext``, ``abstract``, ``metadata``,
                ``spans``, ``notes`` (default ``"all"``).
            source_ids: Optional list of source IDs (e.g. ``["src_01", "src_04"]``) to restrict search.
            verification_status: Optional source verification status filter (e.g. ``verified``).
            access_tier: Optional source access tier filter (``full_text``, ``abstract_only``, ``none``).
            where: Optional filter expression over source metadata and persisted scan ``fields`` (e.g. ``"focus_area == 'lit_search_and_retrieval'"``).
            case_sensitive: Match case-sensitively (default False).
            literal: Treat ``pattern`` as literal substring instead of regex (default False).
            context_lines: Surrounding context lines for text matches (0-5, default 1).
            max_matches_per_item: Maximum matching lines shown per item (1-25, default 5).
            max_items: Maximum matching items returned across scopes (1-200, default 40).
        """
        raw_pattern = str(pattern or "")
        if not raw_pattern.strip():
            return "ERROR: pattern must be a non-empty string."
        if len(raw_pattern) > MAX_REGEX_PATTERN_LEN:
            return f"ERROR: pattern exceeds maximum length ({MAX_REGEX_PATTERN_LEN} chars)."

        raw_scopes = [tok.strip().lower() for tok in str(scope or "all").split(",") if tok.strip()]
        if not raw_scopes:
            raw_scopes = ["all"]
        unknown_scopes = [s for s in raw_scopes if s not in _VALID_SEARCH_SCOPES]
        if unknown_scopes:
            return (
                f"ERROR: Invalid scope(s) {', '.join(unknown_scopes)}; "
                "expected any of all, fulltext, abstract, metadata, spans, notes."
            )
        active_scopes = (
            {"fulltext", "abstract", "metadata", "spans", "notes"}
            if "all" in raw_scopes
            else set(raw_scopes)
        )

        vfilter = ""
        if verification_status and str(verification_status).strip():
            try:
                vfilter = validate_verification_status(verification_status)
            except ValueError as exc:
                return f"ERROR: {exc}"
        afilter = ""
        if access_tier and str(access_tier).strip():
            try:
                afilter = validate_access_tier(access_tier)
            except ValueError as exc:
                return f"ERROR: {exc}"

        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            compiled = re.compile(re.escape(raw_pattern) if literal else raw_pattern, flags)
        except re.error as exc:
            return f"ERROR: Invalid regex pattern: {exc}"

        ctx = max(0, min(5, int(context_lines)))
        per_item = max(1, min(25, int(max_matches_per_item)))
        item_cap = max(1, min(200, int(max_items)))

        durable = workbench_state(state)
        rt = workbench_runtime(state)

        where_pred = None
        where_raw = str(where or "").strip()
        if where_raw:
            try:
                where_pred = compile_where_expr(where_raw)
            except ValueError as exc:
                return f"ERROR: {exc}"

        explicit_sids: set[str] | None = None
        if source_ids is not None:
            explicit_sids = {str(s).strip() for s in source_ids if str(s).strip()}

        filtered_sources: list[dict[str, Any]] = []
        for sid, src in durable.sources.items():
            if explicit_sids is not None and sid not in explicit_sids:
                continue
            if vfilter and str(src.get("verification_status") or "unverified") != vfilter:
                continue
            if afilter and str(src.get("access_tier") or "none") != afilter:
                continue
            if where_pred is not None and not where_pred(src, durable, rt):
                continue
            filtered_sources.append(src)
        allowed_sids = {str(s["id"]) for s in filtered_sources}
        has_source_filter = bool(explicit_sids is not None or vfilter or afilter or where_raw)

        sections: list[str] = []
        total_matching_items = 0
        total_hits = 0
        shown_items = 0
        unhydrated_fulltext: list[str] = []

        def _append_item(header: str, body_lines: list[str], hits: int) -> None:
            nonlocal total_matching_items, total_hits, shown_items
            total_matching_items += 1
            total_hits += hits
            if shown_items < item_cap:
                shown_items += 1
                sections.append(header)
                sections.extend(body_lines)

        # 1. Full texts
        if "fulltext" in active_scopes:
            for src in filtered_sources:
                sid = str(src["id"])
                text = get_source_tracked_text(durable, rt, sid, "fulltext")
                if not text:
                    if src.get("fulltext_sha256"):
                        unhydrated_fulltext.append(sid)
                    continue
                hunks, hits = _search_lines_with_context(
                    text, compiled, context_lines=ctx, max_matches=per_item
                )
                if hits:
                    vstatus = str(src.get("verification_status") or "unverified")
                    buf_id = ref_fulltext_buffer_id(sid)
                    _append_item(
                        f"\n[{sid}] [{vstatus}] {src.get('title', '')} — fulltext ({buf_id}, {hits} hit(s)):",
                        hunks,
                        hits,
                    )

        # 2. Abstracts
        if "abstract" in active_scopes:
            for src in filtered_sources:
                sid = str(src["id"])
                text = get_source_tracked_text(durable, rt, sid, "abstract")
                if not text:
                    continue
                hunks, hits = _search_lines_with_context(
                    text, compiled, context_lines=ctx, max_matches=per_item
                )
                if hits:
                    vstatus = str(src.get("verification_status") or "unverified")
                    buf_id = ref_abstract_buffer_id(sid)
                    _append_item(
                        f"\n[{sid}] [{vstatus}] {src.get('title', '')} — abstract ({buf_id}, {hits} hit(s)):",
                        hunks,
                        hits,
                    )

        # 3. Source metadata / findings / notes / persisted scan fields
        if "metadata" in active_scopes:
            meta_fields = (
                "title",
                "authors",
                "venue",
                "doi",
                "tags",
                "fields",
                "findings",
                "notes",
                "verification_summary",
            )
            for src in filtered_sources:
                sid = str(src["id"])
                matched_lines: list[str] = []
                hits = 0
                for fname in meta_fields:
                    val = src.get(fname)
                    text_val = ", ".join(str(t) for t in val) if isinstance(val, list) else str(val or "")
                    if not text_val.strip():
                        continue
                    for ln in text_val.splitlines():
                        if compiled.search(ln):
                            hits += 1
                            if len(matched_lines) < per_item:
                                matched_lines.append(
                                    f"  {fname}: {_clip_very_long_match_line(ln, compiled)}"
                                )
                if hits:
                    if hits > len(matched_lines):
                        matched_lines.append(f"  ... (+{hits - len(matched_lines)} more metadata hit(s))")
                    vstatus = str(src.get("verification_status") or "unverified")
                    _append_item(
                        f"\n[{sid}] [{vstatus}] {src.get('title', '')} — metadata ({hits} hit(s)):",
                        matched_lines,
                        hits,
                    )

        # 4. Attributed spans / claims
        if "spans" in active_scopes:
            for sp_id, sp in durable.spans.items():
                sid = str(sp.get("source_id") or "")
                if has_source_filter and sid not in allowed_sids:
                    continue
                matched_lines = []
                hits = 0
                for fname in ("claim", "quote", "location", "verification_rationale"):
                    text_val = str(sp.get(fname) or "")
                    if not text_val.strip():
                        continue
                    for ln in text_val.splitlines():
                        if compiled.search(ln):
                            hits += 1
                            if len(matched_lines) < per_item:
                                matched_lines.append(
                                    f"  {fname}: {_clip_very_long_match_line(ln, compiled)}"
                                )
                if hits:
                    if hits > len(matched_lines):
                        matched_lines.append(f"  ... (+{hits - len(matched_lines)} more span hit(s))")
                    sp_status = str(sp.get("verification_status") or "unverified")
                    loc = f" ({sp['location']})" if sp.get("location") else ""
                    _append_item(
                        f"\n[{sp_id}] [{sp_status}] source=[{sid}]{loc} ({span_buffer_id(sp_id)}, {hits} hit(s)):",
                        matched_lines,
                        hits,
                    )

        # 5. Research notes
        if "notes" in active_scopes:
            for nid, note in durable.notes.items():
                linked = [str(s) for s in (note.get("source_ids") or ()) if str(s).strip()]
                if has_source_filter and not (set(linked) & allowed_sids):
                    continue
                note_text = f"{note.get('title', '')}\n{note.get('body', '')}"
                hunks, hits = _search_lines_with_context(
                    note_text, compiled, context_lines=ctx, max_matches=per_item
                )
                if hits:
                    linked_str = f" linked=[{', '.join(linked)}]" if linked else ""
                    _append_item(
                        f"\n[{nid}] {note.get('title', '')}{linked_str} ({note_buffer_id(nid)}, {hits} hit(s)):",
                        hunks,
                        hits,
                    )

        scope_label = ",".join(sorted(active_scopes))
        if total_matching_items == 0:
            msg = f"No corpus matches for {raw_pattern!r} (scope={scope_label})."
            if unhydrated_fulltext:
                msg += (
                    f" Note: {len(unhydrated_fulltext)} full-text source(s) are not yet hydrated in memory "
                    f"({', '.join(unhydrated_fulltext[:10])})."
                )
            return msg

        header = (
            f"Corpus search for {raw_pattern!r} (scope={scope_label}): "
            f"{total_hits} hit(s) across {total_matching_items} item(s)"
        )
        if total_matching_items > shown_items:
            header += f" (showing first {shown_items}; increase max_items or narrow scope/source_ids)"
        lines = [header, *sections]
        if unhydrated_fulltext:
            lines.append(
                f"\nNote: {len(unhydrated_fulltext)} full-text source(s) not yet hydrated: "
                f"{', '.join(unhydrated_fulltext[:10])}"
            )
        lines.append(
            "\nTip: Use ask_source(source_id, questions=[...]) for deep full-text reading, "
            "view(buffer='ref_src_XX_fulltext', ...) to inspect lines, or view(buffer='science_sources'/'science_spans'/'science_notes')."
        )
        return "\n".join(lines)


class RemoveSource(_CasMutateTool):
    """Remove one source (``source_id``) or batch-remove sources (``source_ids`` or ``where``) from the workbench."""

    name = "remove_source"
    cas_op = "remove_source"

    def call(
        self,
        state: State,
        source_id: str = "",
        source_ids: list[str] | None = None,
        where: str = "",
        dry_run: bool = False,
        force: bool = False,
    ) -> str:
        """Delete one or many registered sources and their attached spans atomically.

        Batch removal (via ``source_ids`` or ``where``) protects ``verified``/``partial``/``verifying``
        sources and sources with attached spans or linked notes unless ``force=True`` is explicitly passed.

        Args:
            source_id: Single stable source ID (e.g. ``src_06``). Mutually exclusive with ``source_ids`` and ``where``.
            source_ids: Optional list of source IDs for atomic batch removal.
            where: Optional filter expression over metadata and persisted scan ``fields`` (e.g. ``"focus_area == 'exclude' and verification_status == 'unverified'"``).
            dry_run: If True, preview matched sources and any protected sources without deleting anything.
            force: Required in batch mode to remove ``verified``/``partial``/``verifying`` sources or sources with attached spans/notes.
        """
        raise NotImplementedError("RemoveSource executes via _CasMutateTool.handle()")


# ---------------------------------------------------------------------------
# Regex-Anchored Span Attribution
# ---------------------------------------------------------------------------


class AttributeSpan(_CasMutateTool):
    """Ground a factual claim with a regex-anchored span on a source's tracked full-text or abstract buffer."""

    name = "attribute_span"
    cas_op = "attribute_span"
    io_tag = "science_span"
    optional_reads = {"buffer_manager", "cwd", "session_cwd", "terminal_cwd", "config"}

    def call(
        self,
        state: State,
        source_id: str,
        claim: str,
        quote: str = "",
        start_text: str = "",
        end_text: str = "",
        start_regex: str = "",
        end_regex: str = "",
        expand_paragraphs: bool = False,
        target_buffer: str = "fulltext",
        occurrence: int | None = None,
        location: str = "",
        path: str = "",
        prefix: str = "",
        suffix: str = "",
    ) -> str:
        """Attribute a factual claim to an exact verbatim, self-healing span on a source's tracked buffer.

        Capture a **complete, self-contained evidence block** (at least a full paragraph, finding
        subsection, or complete table + caption — typically 300-3,000 chars) rather than a tiny
        sentence fragment, so a human browsing the Spans panel can verify the full claim, baseline,
        and caveats standalone without opening the full paper.

        Tracked-buffer modes (all auto-compile to exact canonical ``start_regex``..``end_regex``
        with 100% verbatim provenance and automatic ``stale`` invalidation if the text is replaced):
        - **Long spans (multi-paragraph / full table):** pass literal ``start_text`` + ``end_text``
          (5-15 words each; whitespace/line-wrap tolerant, no regex escaping required).
        - **Complete paragraph or short passage:** pass literal ``quote`` (and optionally
          ``expand_paragraphs=True`` to cleanly capture the full enclosing paragraph(s)).
        - **Advanced regex mode:** pass ``start_regex`` + ``end_regex`` directly.

        Auxiliary local file mode: omit the tracked-buffer anchors and provide ``path``, ``prefix``,
        ``suffix`` to clip a SHA-256 verified span from an auxiliary local UTF-8 file.

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            claim: Concise factual claim supported or examined by this span.
            quote: Literal verbatim passage to anchor (auto-compiled to self-healing regex; whitespace-tolerant).
            start_text: Literal opening phrase (5-15 words) for anchoring long multi-paragraph or table spans without regex escaping.
            end_text: Literal closing phrase (5-15 words) paired with ``start_text``.
            start_regex: Advanced regular expression matching the start of the verbatim passage.
            end_regex: Advanced regular expression matching the end of the verbatim passage.
            expand_paragraphs: If True, expand the matched anchor outward to the full enclosing blank-line paragraph boundaries so the recorded span is self-contained.
            target_buffer: Tracked buffer to anchor against: ``fulltext`` (default) or ``abstract``.
            occurrence: Optional 1-indexed occurrence if the anchor matches more than once.
            location: Human-readable location cue (e.g. ``"Section 3.2, Table 1"``).
            path: Optional local UTF-8 file path for auxiliary file clipping (with ``prefix`` and ``suffix``).
            prefix: Exact start anchor when using auxiliary ``path`` mode.
            suffix: Exact end anchor when using auxiliary ``path`` mode.
        """
        raise NotImplementedError("AttributeSpan executes via handle()")

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        clip_op = tc.waiting_op
        if clip_op is not None and clip_op in rt.clip_ops:
            rt.clip_ops.pop(clip_op, None)
            state.io.cancel(clip_op)
            _complete_tc_text(tc, "ERROR: Timed out while clipping local file span.", None, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            self._handle_run_tool_call(event, state, emit)
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            if event.op_id in rt.clip_ops:
                self._handle_clip_done(event, state, emit)
            else:
                super().handle(event, state, emit)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.clip_ops.pop(event.op_id, None)
            if pending is not None:
                tc: ToolCall = pending["tc"]
                tc.waiting_op = None
                tc._owner = None
                return
            super().handle(event, state, emit)
        elif isinstance(event, InterruptRequested):
            if getattr(event, "cancel_tools", True):
                rt = workbench_runtime(state)
                for clip_op in list(rt.clip_ops):
                    rt.clip_ops.pop(clip_op, None)
                    state.io.cancel(clip_op)
            super().handle(event, state, emit)

    def _handle_run_tool_call(self, event: RunToolCall, state: State, emit: EmitFn) -> None:
        tc = event.tool_call
        if tc.name != self.name or tc.result is not None:
            return
        event.stop()
        if tc.started_at is None:
            tc.started_at = event.ts
        if not self.available(state):
            _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
            return

        args = dict(tc.parsed_args or {})
        source_id = str(args.get("source_id") or "").strip()
        claim = str(args.get("claim") or "").strip()
        quote_arg = str(args.get("quote") or "").strip()
        start_text = str(args.get("start_text") or "").strip()
        end_text = str(args.get("end_text") or "").strip()
        start_regex = str(args.get("start_regex") or "")
        end_regex = str(args.get("end_regex") or "")
        location = str(args.get("location") or "").strip()
        path = str(args.get("path") or "").strip()
        prefix = args.get("prefix") if args.get("prefix") is not None else ""
        suffix = args.get("suffix") if args.get("suffix") is not None else ""

        if not claim:
            _complete_tc_text(tc, "ERROR: claim must be a non-empty string.", event.ts, emit, error=True)
            return

        has_tracked_anchors = bool(quote_arg or start_text or end_text or start_regex or end_regex)
        has_file_anchors = bool(path or prefix or suffix)
        if has_file_anchors and has_tracked_anchors:
            _complete_tc_text(
                tc,
                "ERROR: Cannot combine auxiliary file mode (path/prefix/suffix) with tracked-buffer anchors (quote/start_text/end_text/start_regex/end_regex).",
                event.ts,
                emit,
                error=True,
            )
            return

        raw_expand = args.get("expand_paragraphs")
        if raw_expand is not None and not isinstance(raw_expand, bool):
            _complete_tc_text(
                tc,
                "ERROR: expand_paragraphs must be a boolean (true or false).",
                event.ts,
                emit,
                error=True,
            )
            return

        if path:
            if "\x00" in path:
                _complete_tc_text(tc, "ERROR: path contains NUL byte.", event.ts, emit, error=True)
                return
            for anchor_name, anchor_val in (("prefix", prefix), ("suffix", suffix)):
                if not isinstance(anchor_val, str) or not anchor_val:
                    _complete_tc_text(
                        tc,
                        f"ERROR: {anchor_name} must be a non-empty string when path is provided.",
                        event.ts,
                        emit,
                        error=True,
                    )
                    return
                if len(anchor_val.encode("utf-8")) > MAX_ANCHOR_BYTES:
                    _complete_tc_text(
                        tc,
                        f"ERROR: {anchor_name} exceeds {MAX_ANCHOR_BYTES} UTF-8 bytes.",
                        event.ts,
                        emit,
                        error=True,
                    )
                    return
            rt = workbench_runtime(state)
            clip_op = state.io.submit(
                ClipScienceSpanRequest(
                    path=path,
                    prefix=prefix,
                    suffix=suffix,
                    cwd=session_cwd(state),
                ),
                tag=self.io_tag,
                meta={"source_id": source_id},
            )
            rt.clip_ops[clip_op] = {
                "tc": tc,
                "source_id": source_id,
                "claim": claim,
                "location": location,
            }
            tc._owner = self
            tc.waiting_op = clip_op
            return

        payload = {
            "mode": "regex_buffer",
            "source_id": source_id,
            "claim": claim,
            "quote": quote_arg,
            "start_text": start_text,
            "end_text": end_text,
            "start_regex": start_regex,
            "end_regex": end_regex,
            "expand_paragraphs": bool(raw_expand) if raw_expand is not None else False,
            "target_buffer": str(args.get("target_buffer") or "fulltext").strip(),
            "occurrence": args.get("occurrence"),
            "location": location,
        }
        _submit_cas_mutate_tool(
            self,
            state,
            tc,
            cas_op="attribute_span",
            payload=payload,
            op_type=self._op_type,
            tag=self.io_tag,
        )

    def _handle_clip_done(self, event: IoCompleted | IoFailed, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        pending = rt.clip_ops.pop(event.op_id, None)
        if pending is None:
            return
        event.stop()
        tc: ToolCall = pending["tc"]
        if isinstance(event, IoFailed):
            err = event.error
            msg = f"ERROR ({err.code}): {err}" if isinstance(err, ScienceClipError) else f"ERROR: {err}"
            _complete_tc_text(tc, msg, event.ts, emit, error=True)
            return
        payload = event.value
        if not isinstance(payload, dict) or payload.get("status") != "complete":
            code = payload.get("code", "clip_error") if isinstance(payload, dict) else "internal_error"
            detail = payload.get("message", "Invalid clip driver result.") if isinstance(payload, dict) else "Invalid clip driver result."
            _complete_tc_text(tc, f"ERROR ({code}): {detail}", event.ts, emit, error=True)
            return

        _submit_cas_mutate_tool(
            self,
            state,
            tc,
            cas_op="attribute_span",
            payload={
                "mode": "exact_file",
                "source_id": pending["source_id"],
                "claim": pending["claim"],
                "location": pending["location"],
                "citation": payload.get("citation") or {},
                "citation_json": payload.get("citation_json"),
            },
            op_type=self._op_type,
            tag=self.io_tag,
        )


class UpdateClaimStatus(_CasMutateTool):
    """Update verification provenance status and verifier rationale on an attributed span/claim."""

    name = "update_claim_status"
    cas_op = "update_claim_status"

    def call(
        self,
        state: State,
        span_id: str,
        verification_status: str,
        verifier_notes: str = "",
    ) -> str:
        """Update the provenance verification status and notes for an attributed span/claim.

        Args:
            span_id: Span ID returned by ``attribute_span`` (e.g. ``span_01``).
            verification_status: One of ``unverified``, ``supported``, ``disputed``, or ``stale``.
            verifier_notes: Rationale, cross-checks, or counter-evidence for this verdict.
        """
        raise NotImplementedError("UpdateClaimStatus executes via _CasMutateTool.handle()")


class AddResearchNote(_CasMutateTool):
    """Record a synthesis observation, comparison, or hypothesis linked to registered sources."""

    name = "add_research_note"
    cas_op = "add_research_note"

    def call(
        self,
        state: State,
        title: str,
        body: str,
        source_ids: list[str] | None = None,
    ) -> str:
        """Add a linked synthesis note or hypothesis to the Science Workbench.

        Cite sources inside ``body`` using bare tokens like ``[src_01]`` (rendered automatically).

        Args:
            title: Short descriptive title for the note or hypothesis.
            body: Markdown body of the synthesis note.
            source_ids: Optional list of registered source IDs (e.g. ``["src_01", "src_02"]``).
        """
        raise NotImplementedError("AddResearchNote executes via _CasMutateTool.handle()")


# ---------------------------------------------------------------------------
# Project-Scoped Corpus Persistence Tools
# ---------------------------------------------------------------------------


class SaveCorpus(Tool):
    """Persist the current corpus (sources, full-text/abstract blobs, spans, notes) under project + corpus_key."""

    name = "save_corpus"
    group = "Science Workbench"
    io_tag = TAG_CORPUS_SAVE
    handles = (
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        IoLost,
        InterruptRequested,
        ShutdownRequested,
        SessionRestored,
    )
    reads: set[str] = set()
    optional_reads = {"config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=True, bridge_only=self._bridge_only)

    def call(self, state: State, corpus_key: str = "") -> str:
        """Save the current workbench corpus under ``project + corpus_key`` for later import into fresh sessions.

        Args:
            corpus_key: Optional name for the corpus (e.g. ``"scaling-laws-2026"``).
                Defaults to the current active corpus key (which defaults to the session ID).
        """
        raise NotImplementedError("SaveCorpus executes via handle()")

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops and rt.corpus_ops[op].get("op_type") in {"save_corpus_sync", "save_corpus"}:
            rt.corpus_ops[op]["detached"] = True
            _complete_tc_text(
                tc,
                (
                    f"Running in background (auto-notifies on completion) | op={self.name} ({op})\n"
                    "save_corpus is still writing the corpus snapshot to disk. "
                    "Do not re-run it; you will be notified automatically when it finishes."
                ),
                None,
                emit,
                error=False,
            )
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            durable = workbench_state(state)
            rt = workbench_runtime(state)
            raw_key = str((tc.parsed_args or {}).get("corpus_key") or "").strip()
            target_key = raw_key or effective_corpus_key(state, durable)
            try:
                clean_key = validate_corpus_segment(target_key, kind="corpus_key")
            except ValueError as exc:
                _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
                return

            # Sync latest CAS state before snapshotting under clean_key.
            _submit_cas_sync_tool(self, state, tc, op_type="save_corpus_sync", extra={"corpus_key": clean_key})
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") not in {"save_corpus_sync", "save_corpus"}:
                return
            op_type = pending["op_type"]
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
            clean_key = str(pending["corpus_key"])
            detached = bool(pending.get("detached", False))

            if op_type == "save_corpus_sync":
                if isinstance(event, IoCompleted) and isinstance(event.value, Mapping):
                    val = event.value
                    if val.get("status") == "complete" and not val.get("unchanged") and val.get("manifest") is not None:
                        apply_cas_snapshot(
                            state,
                            cas_version=int(val.get("cas_version") or 0),
                            manifest=val.get("manifest"),
                            blobs=val.get("blobs") or {},
                            removed_buffers=val.get("removed_buffers") or (),
                        )
                durable = workbench_state(state)
                if not rt.is_rlm_bridge:
                    durable.corpus_key = clean_key
                blobs = _collect_corpus_blobs(durable, rt)
                manifest = _build_corpus_manifest(durable, clean_key)
                manifest["cas_version"] = max(1, int(rt.corpus_cas_version or 1))
                op = state.io.submit(
                    SaveCorpusManifestRequest(
                        state_root=_state_root_str(state),
                        project_name=_project_name(state),
                        corpus_key=clean_key,
                        manifest=manifest,
                        blobs=blobs,
                    ),
                    tag=self.io_tag,
                    meta={"corpus_key": clean_key},
                )
                rt.corpus_ops[op] = {"op_type": "save_corpus", "tc": tc, "corpus_key": clean_key, "detached": detached}
                if not detached:
                    tc._owner = self
                    tc.waiting_op = op
                return

            if isinstance(event, IoFailed):
                err_txt = f"ERROR: Failed to save corpus: {event.error}"
                if detached:
                    _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=err_txt, error=True)
                else:
                    _complete_tc_text(tc, err_txt, event.ts, emit, error=True)
                return
            val = event.value if isinstance(event.value, Mapping) else {}
            ckey = str(val.get("corpus_key") or clean_key)
            if not rt.is_rlm_bridge:
                root_sid = effective_root_session_id(state)
                if root_sid:
                    b_op = state.io.submit(
                        WriteScienceBindingRequest(
                            state_root=_state_root_str(state),
                            project_name=_project_name(state),
                            root_session_id=root_sid,
                            corpus_key=ckey,
                            mode="science",
                        ),
                        tag=TAG_BINDING_WRITE,
                    )
                    rt.binding_ops[b_op] = "write_binding"
                if detached:
                    if not getattr(state, "shutdown", False):
                        publish_active_panels(state)
                else:
                    _flush_cas_render_if_idle(state, emit, force=True)
            msg = (
                f"Saved corpus '{ckey}' ({val.get('source_count', 0)} sources, "
                f"{val.get('span_count', 0)} spans, {val.get('note_count', 0)} notes, "
                f"{val.get('blob_count', 0)} text blobs). Import in any fresh session with import_corpus({ckey!r})."
            )
            if detached:
                _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=False)
            else:
                _complete_tc_text(tc, msg, event.ts, emit)
        elif isinstance(event, (IoInterrupted, IoLost)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") in {"save_corpus_sync", "save_corpus"}:
                rt.corpus_ops.pop(event.op_id, None)
                detached = bool(pending.get("detached", False))
                if isinstance(event, IoLost):
                    event.stop()
                    msg = "ERROR: save_corpus operation was lost before completing."
                    if detached:
                        _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=True)
                    else:
                        _complete_tc_text(pending["tc"], msg, event.ts, emit, error=True)
                elif detached:
                    _deliver_detached_tool_interrupt(
                        state,
                        emit,
                        tool_name=self.name,
                        text="ERROR: save_corpus operation was interrupted before completing.",
                        error=True,
                    )
                else:
                    pending["tc"].waiting_op = None
                    pending["tc"]._owner = None
        elif isinstance(event, (ShutdownRequested, SessionRestored)):
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") in {"save_corpus_sync", "save_corpus"}:
                    rt.corpus_ops.pop(op, None)
                    if isinstance(event, ShutdownRequested):
                        state.io.cancel(op)
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") in {"save_corpus_sync", "save_corpus"} and not info.get("detached"):
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


class ListCorpora(Tool):
    """List saved research corpora available for import in the current project."""

    name = "list_corpora"
    group = "Science Workbench"
    io_tag = TAG_CORPUS_LIST
    handles = (
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        IoLost,
        InterruptRequested,
        ShutdownRequested,
        SessionRestored,
    )
    reads: set[str] = set()
    optional_reads = {"config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=False, bridge_only=self._bridge_only)

    def call(self, state: State) -> str:
        """List all saved corpora in the active project (keyed by ``project + corpus_key``)."""
        raise NotImplementedError("ListCorpora executes via handle()")

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops and rt.corpus_ops[op].get("op_type") == "list_corpora":
            rt.corpus_ops[op]["detached"] = True
            _complete_tc_text(
                tc,
                (
                    f"Running in background (auto-notifies on completion) | op={self.name} ({op})\n"
                    "list_corpora is still scanning saved project corpora on disk. "
                    "Do not re-run it; you will be notified automatically when it finishes."
                ),
                None,
                emit,
                error=False,
            )
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            rt = workbench_runtime(state)
            op = state.io.submit(
                ListCorporaRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                ),
                tag=self.io_tag,
            )
            rt.corpus_ops[op] = {"op_type": "list_corpora", "tc": tc}
            tc._owner = self
            tc.waiting_op = op
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != "list_corpora":
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
            detached = bool(pending.get("detached", False))
            if isinstance(event, IoFailed):
                err_txt = f"ERROR: {event.error}"
                if detached:
                    _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=err_txt, error=True)
                else:
                    _complete_tc_text(tc, err_txt, event.ts, emit, error=True)
                return
            val = event.value if isinstance(event.value, Mapping) else {}
            corpora = val.get("corpora") or []
            proj = str(val.get("project_name") or _project_name(state))
            if not corpora:
                msg = f"No saved corpora found in project '{proj}'. Use save_corpus(corpus_key=...) to save one."
            else:
                lines = [f"Saved corpora in project '{proj}' ({len(corpora)}):"]
                for item in corpora:
                    lines.append(
                        f"- {item['corpus_key']} | {item['sources']} sources "
                        f"({item['verified_sources']} verified, {item['fulltext_sources']} full-text) | "
                        f"{item['spans']} spans | {item['notes']} notes | updated {item.get('updated_at', '')}"
                    )
                lines.append("Use import_corpus(corpus_key) to load a corpus into this session.")
                msg = "\n".join(lines)
            if detached:
                _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=False)
            else:
                _complete_tc_text(tc, msg, event.ts, emit)
        elif isinstance(event, (IoInterrupted, IoLost)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == "list_corpora":
                rt.corpus_ops.pop(event.op_id, None)
                detached = bool(pending.get("detached", False))
                if isinstance(event, IoLost):
                    event.stop()
                    msg = "ERROR: list_corpora operation was lost before completing."
                    if detached:
                        _deliver_detached_tool_interrupt(state, emit, tool_name=self.name, text=msg, error=True)
                    else:
                        _complete_tc_text(pending["tc"], msg, event.ts, emit, error=True)
                elif detached:
                    _deliver_detached_tool_interrupt(
                        state,
                        emit,
                        tool_name=self.name,
                        text="ERROR: list_corpora operation was interrupted before completing.",
                        error=True,
                    )
                else:
                    pending["tc"].waiting_op = None
                    pending["tc"]._owner = None
        elif isinstance(event, (ShutdownRequested, SessionRestored)):
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "list_corpora":
                    rt.corpus_ops.pop(op, None)
                    if isinstance(event, ShutdownRequested):
                        state.io.cancel(op)
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "list_corpora" and not info.get("detached"):
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


class ImportCorpus(_CasMutateTool):
    """Import a saved project corpus (sources, full-text/abstract buffers, spans, notes) into the current session."""

    name = "import_corpus"
    cas_op = "apply_import"
    io_tag = TAG_CORPUS_IMPORT

    def call(
        self,
        state: State,
        corpus_key: str,
        mode: str = "merge",
    ) -> str:
        """Import a saved corpus from this project into the current session.

        Hydrates all tracked full-text and abstract blobs into readonly ``ref_src_XX_*`` buffers
        and re-validates all regex-anchored spans.

        Args:
            corpus_key: Name (or prior session ID) of the saved corpus to import.
            mode: ``merge`` (default — merges non-duplicate sources into the current session)
                or ``replace`` (replaces the current session's workbench state with the imported corpus).
        """
        raise NotImplementedError("ImportCorpus executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if not isinstance(event, RunToolCall):
            super().handle(event, state, emit)
            return
        tc = event.tool_call
        if tc.name != self.name or tc.result is not None:
            return
        event.stop()
        if tc.started_at is None:
            tc.started_at = event.ts
        if not self.available(state):
            _complete_tc_text(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
            return
        args = dict(tc.parsed_args or {})
        raw_key = str(args.get("corpus_key") or "").strip()
        mode = str(args.get("mode") or "merge").strip().lower()
        if mode not in {"merge", "replace"}:
            _complete_tc_text(tc, "ERROR: mode must be 'merge' or 'replace'.", event.ts, emit, error=True)
            return
        try:
            src_key = validate_corpus_segment(raw_key, kind="corpus_key")
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return
        _submit_cas_mutate_tool(
            self,
            state,
            tc,
            cas_op="apply_import",
            payload={"source_corpus_key": src_key, "mode": mode},
            op_type=self._op_type,
            tag=self.io_tag,
        )


def apply_imported_corpus(
    state: State,
    *,
    manifest: Mapping[str, Any],
    blobs_by_rel: Mapping[str, str],
    source_corpus_key: str,
    mode: str = "merge",
) -> str:
    """Apply an imported corpus manifest and blobs into durable & runtime state."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    bind_science_namespaces(state)

    in_sources = manifest.get("sources") if isinstance(manifest.get("sources"), Mapping) else {}
    in_spans = manifest.get("spans") if isinstance(manifest.get("spans"), Mapping) else {}
    in_notes = manifest.get("notes") if isinstance(manifest.get("notes"), Mapping) else {}

    if mode == "replace":
        durable.sources.clear()
        durable.spans.clear()
        durable.notes.clear()
        durable.span_buffers.clear()
        rt.ref_texts.clear()
        durable.next_source_num = 1
        durable.next_span_num = 1
        durable.next_note_num = 1

    sid_map: dict[str, str] = {}
    added_sources = 0
    skipped_sources = 0
    hydrated_full = 0

    for old_sid, raw_src in in_sources.items():
        if not isinstance(raw_src, Mapping):
            continue
        src_copy = dict(raw_src)
        normalize_source_record_inplace(src_copy)
        existing = _find_duplicate_source(
            durable,
            title=str(src_copy.get("title") or ""),
            doi=str(src_copy.get("doi") or ""),
        )
        if existing is not None and mode == "merge":
            sid_map[str(old_sid)] = str(existing["id"])
            skipped_sources += 1
            continue

        if mode == "replace" and str(old_sid) not in durable.sources:
            new_sid = str(old_sid)
            m = re.match(r"^src_(\d+)$", new_sid)
            if m:
                durable.next_source_num = max(durable.next_source_num, int(m.group(1)) + 1)
        elif str(old_sid) not in durable.sources:
            new_sid = str(old_sid)
            m = re.match(r"^src_(\d+)$", new_sid)
            if m:
                durable.next_source_num = max(durable.next_source_num, int(m.group(1)) + 1)
        else:
            new_sid = allocate_source_id(durable)

        src_copy["id"] = new_sid
        # Reset ephemeral reader session linkage and session-scoped scratch buffer refs across corpus import.
        src_copy["last_reader_session_id"] = ""
        src_copy["last_reader_text_sha256"] = ""
        src_copy["reader_log"] = []
        durable.sources[new_sid] = src_copy
        sid_map[str(old_sid)] = new_sid
        added_sources += 1

        # Hydrate blobs into ref_* runtime cache.
        ft_rel = str(src_copy.get("fulltext_blob_rel") or "")
        if ft_rel and ft_rel in blobs_by_rel:
            rt.ref_texts[ref_fulltext_buffer_id(new_sid)] = blobs_by_rel[ft_rel]
            hydrated_full += 1
        abs_rel = str(src_copy.get("abstract_blob_rel") or "")
        if abs_rel and abs_rel in blobs_by_rel:
            rt.ref_texts[ref_abstract_buffer_id(new_sid)] = blobs_by_rel[abs_rel]
        elif str(src_copy.get("abstract") or "").strip():
            rt.ref_texts[ref_abstract_buffer_id(new_sid)] = str(src_copy["abstract"])

    remapped_sids = {old: new for old, new in sid_map.items() if old != new}
    remap_re = (
        re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(remapped_sids, key=len, reverse=True)) + r")\b")
        if remapped_sids
        else None
    )

    def _rewrite_remapped(text: str) -> str:
        if remap_re is None or not text:
            return text
        return remap_re.sub(lambda m: remapped_sids[m.group(1)], text)

    added_spans = 0
    existing_span_sigs = {
        (sp.get("source_id"), sp.get("claim"), sp.get("start_regex"), sp.get("end_regex"))
        for sp in durable.spans.values()
    }
    for old_sp_id, raw_sp in in_spans.items():
        if not isinstance(raw_sp, Mapping):
            continue
        mapped_sid = sid_map.get(str(raw_sp.get("source_id") or ""))
        if not mapped_sid or mapped_sid not in durable.sources:
            continue
        sp_copy = dict(raw_sp)
        sig = (mapped_sid, sp_copy.get("claim"), sp_copy.get("start_regex"), sp_copy.get("end_regex"))
        if mode == "merge" and sig in existing_span_sigs:
            continue
        if str(old_sp_id) not in durable.spans:
            new_sp_id = str(old_sp_id)
            m = re.match(r"^span_(\d+)$", new_sp_id)
            if m:
                durable.next_span_num = max(durable.next_span_num, int(m.group(1)) + 1)
        else:
            new_sp_id = allocate_span_id(durable)
        sp_copy["id"] = new_sp_id
        sp_copy["source_id"] = mapped_sid
        if sp_copy.get("verifier_notes"):
            sp_copy["verifier_notes"] = _rewrite_remapped(str(sp_copy["verifier_notes"]))
        durable.spans[new_sp_id] = sp_copy
        existing_span_sigs.add(sig)
        added_spans += 1

    # Re-validate all regex spans on imported sources so scispan_* buffers are fresh.
    stale_imported: list[str] = []
    for mapped_sid in set(sid_map.values()):
        for buf_kind in ("fulltext", "abstract"):
            reval = revalidate_source_spans(
                durable,
                rt,
                mapped_sid,
                buf_kind,
                max_span_chars=cfg.limits.max_span_chars,
            )
            stale_imported.extend(reval["stale"])

    added_notes = 0
    existing_note_titles = {nt.get("title") for nt in durable.notes.values()}
    for old_nid, raw_nt in in_notes.items():
        if not isinstance(raw_nt, Mapping):
            continue
        nt_copy = dict(raw_nt)
        if mode == "merge" and nt_copy.get("title") in existing_note_titles:
            continue
        if str(old_nid) not in durable.notes:
            new_nid = str(old_nid)
            m = re.match(r"^note_(\d+)$", new_nid)
            if m:
                durable.next_note_num = max(durable.next_note_num, int(m.group(1)) + 1)
        else:
            new_nid = allocate_note_id(durable)
        nt_copy["id"] = new_nid
        nt_copy["source_ids"] = [
            sid_map[s] for s in (nt_copy.get("source_ids") or ()) if s in sid_map
        ]
        if nt_copy.get("body"):
            nt_copy["body"] = _rewrite_remapped(str(nt_copy["body"]))
        durable.notes[new_nid] = nt_copy
        existing_note_titles.add(nt_copy.get("title"))
        added_notes += 1

    publish_active_panels(state)
    active_key = effective_corpus_key(state, durable)
    parts = [
        f"Imported corpus '{source_corpus_key}' ({mode}): "
        f"+{added_sources} sources ({hydrated_full} full-text buffers ready), "
        f"+{added_spans} spans, +{added_notes} notes"
    ]
    if skipped_sources:
        parts.append(f"skipped {skipped_sources} duplicate source(s)")
    if stale_imported:
        parts.append(f"stale spans needing re-attribution: {', '.join(stale_imported)}")
    parts.append(f"active corpus key remains '{active_key}'")
    return " | ".join(parts)


class CloseScienceSpan:
    """Intercept ``close_buffer`` for ``scispan_*`` and protect managed ``ref_*`` readonly buffers."""

    handles = (RunToolCall,)
    name = "close_buffer"
    reads: set[str] = set()
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if not isinstance(event, RunToolCall):
            return
        tc = event.tool_call
        if tc.name != self.name:
            return
        buffer_id = (tc.parsed_args or {}).get("buffer", "")
        if not isinstance(buffer_id, str):
            return
        clean_id = buffer_id.strip()
        if clean_id in SCIENCE_INDEX_BUFFER_IDS or clean_id.startswith(NOTE_BUFFER_PREFIX):
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            tc.result = (
                f"ERROR: {clean_id} is a live read-only Science Workbench index/note buffer and cannot be closed."
            )
            tc.error = True
            tc.finished_at = event.ts
            tc._owner = None
            emit(ToolCallFinished(tc))
            return
        if clean_id.startswith(REF_BUFFER_PREFIX):
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            tc.result = (
                f"ERROR: {clean_id} is a managed read-only reference buffer. "
                "Use remove_source(source_id) to delete a source or set_source_text(...) to replace its text."
            )
            tc.error = True
            tc.finished_at = event.ts
            tc._owner = None
            emit(ToolCallFinished(tc))
            return
        if not clean_id.startswith(SPAN_BUFFER_PREFIX):
            return
        event.stop()
        if tc.started_at is None:
            tc.started_at = event.ts
        buffers = workbench_state(state).span_buffers
        if clean_id not in buffers:
            tc.result = f"ERROR: No science span buffer '{clean_id}'."
            tc.error = True
        else:
            del buffers[clean_id]
            tc.result = f"Closed science span buffer {clean_id}."
            tc.error = False
        tc.finished_at = event.ts
        tc._owner = None
        emit(ToolCallFinished(tc))


class ScienceBufferSync:
    """Sync live CAS corpus before ``view``/``grep`` reads any Science Workbench readonly buffer."""

    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name not in {"view", "grep"} or tc.result is not None:
                return
            if not science_tools_available(state, write=False):
                return
            rt = workbench_runtime(state)
            if tc.id in rt.synced_tool_calls:
                return
            args = tc.parsed_args or {}
            target = str(args.get("buffer") or args.get("buffer_id") or args.get("path") or "").strip()
            if not is_science_buffer_id(target):
                return
            event.stop()
            bind_science_namespaces(state)
            durable = workbench_state(state)
            ckey = effective_corpus_key(state, durable)
            seed_manifest, seed_blobs = _cas_seed_if_uninitialized(state)
            op = state.io.submit(
                CorpusCasSyncRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    corpus_key=ckey,
                    known_version=int(rt.corpus_cas_version or 0),
                    known_blob_shas=known_blob_shas(state),
                    seed_manifest=seed_manifest,
                    seed_blobs=seed_blobs,
                ),
                tag=TAG_CAS_SYNC,
                meta={"buffer": target},
            )
            rt.pending_buffer_reads[op] = tc
            tc.waiting_op = op
            tc._owner = self
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            tc = rt.pending_buffer_reads.pop(event.op_id, None)
            if tc is None:
                return
            event.stop()
            if isinstance(event, IoCompleted) and isinstance(event.value, Mapping):
                val = event.value
                if val.get("status") == "complete" and not val.get("unchanged") and val.get("manifest") is not None:
                    changed = apply_cas_snapshot(
                        state,
                        cas_version=int(val.get("cas_version") or 0),
                        manifest=val.get("manifest"),
                        blobs=val.get("blobs") or {},
                        removed_buffers=val.get("removed_buffers") or (),
                    )
                    if changed and not rt.is_rlm_bridge:
                        publish_active_panels(state)
            if len(rt.synced_tool_calls) > 256:
                rt.synced_tool_calls.clear()
            rt.synced_tool_calls.add(tc.id)
            tc.waiting_op = None
            tc._owner = None
            emit(RunToolCall(tc))
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            tc = rt.pending_buffer_reads.pop(event.op_id, None)
            if tc is not None:
                tc.waiting_op = None
                tc._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op in list(rt.pending_buffer_reads):
                rt.pending_buffer_reads.pop(op, None)
                state.io.cancel(op)
