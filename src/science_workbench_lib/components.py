"""Pure Sans-I/O lifecycle components, ``UiPanelHandler``, and ``/sources`` slash commands."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePath
from typing import Any

from agent_utils.core.events import (
    Event,
    InputReceived,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    RenderRequested,
    RunToolCall,
    SessionRestored,
    ToolBatchCompleted,
    TurnSettled,
)
from agent_utils.core.io import FsWriteAtomic
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import State
from agent_zoo.core.feature_state import session_state
from agent_zoo.core.models import InspectorDocument
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_zoo.durability import session_cwd
from agent_zoo.events import (
    EmitNotice,
    HistoryEdited,
    PublishInspector,
    SessionReady,
    UserEntriesAppended,
)
from agent_zoo.features.commands import Arg, Command, CommandContext, CommandResult
from agent_zoo.features.ui_panels import (
    UiActionEvent,
    UiPanelHandler,
    close_panel,
    copy_to_clipboard,
    navigate_panel,
    notify_panel,
)

from science_workbench_lib.config import ScienceWorkbenchConfig
from science_workbench_lib.corpus_driver import (
    CorpusCasMutateRequest,
    CorpusCasSyncRequest,
    HydrateCorpusBuffersRequest,
    ImportCorpusRequest,
    ListCorporaRequest,
    LoadScienceConfigRequest,
    SaveCorpusManifestRequest,
    WriteScienceBindingRequest,
    validate_corpus_segment,
)
from science_workbench_lib.panels import (
    hide_all_panels,
    publish_active_panels,
)
from science_workbench_lib.parent_transcript import (
    handle_parent_transcript_write_event,
    submit_parent_transcript_mirror,
)
from science_workbench_lib.state import (
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    VALID_CATALOG_TABS,
    VALID_SOURCES_TABS,
    append_verification_log,
    apply_cas_snapshot,
    bind_science_namespaces,
    build_corpus_seed,
    compute_access_tier,
    effective_corpus_key,
    effective_root_session_id,
    format_bibtex_document,
    is_ephemeral_temp_path,
    known_blob_shas,
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
    revalidate_source_spans,
    set_source_buffer_metadata,
    workbench_config,
    workbench_runtime,
    workbench_state,
    workbench_stats,
)
from science_workbench_lib.tools import (
    _build_corpus_manifest,
    _collect_corpus_blobs,
    _project_name,
    _state_root_str,
    apply_imported_corpus,
)
from science_workbench_lib.workers import (
    _format_verification_interrupt,
    _queue_interrupt,
    ensure_science_job_provider,
    launch_interactive_source_reader,
    launch_verify_source,
)

TAG_LOAD_CONFIG = "science_load_config"
TAG_HYDRATE_BUFFERS = "science_hydrate_buffers"
TAG_CMD_CORPUS = "science_cmd_corpus"
TAG_BG_CAS_SYNC = "science_bg_cas_sync"
TAG_BINDING_WRITE = "science_binding_write"

_OBSERVER_CORPUS_OP_TYPES = frozenset(
    {
        "load_config",
        "hydrate_buffers",
        "bg_blob_save",
        "verifier_blob",
        "bg_manifest_save",
        "verifier_file_ingest",
        "cmd_corpus_save",
        "cmd_corpus_list",
        "cmd_corpus_inspector",
        "cmd_corpus_import",
        "bg_cas_sync",
        "panel_cas_mutate",
    }
)

_MANUAL_OVERRIDE_CYCLE: tuple[str, ...] = ("unverified", "verified", "partial", "unverifiable", "conflict")


def _resolve_export_path(state: State, raw_path: str) -> str:
    clean = str(raw_path or "").strip() or "sources.bib"
    pure = PurePath(clean)
    if pure.is_absolute():
        return str(pure)
    cwd = session_cwd(state)
    return str(PurePath(cwd) / pure) if cwd else str(pure)


def _submit_bibtex_export(
    state: State,
    *,
    path: str = "sources.bib",
    source_ids: list[str] | None = None,
) -> tuple[str, int]:
    durable = workbench_state(state)
    if source_ids:
        selected = [durable.sources[sid] for sid in source_ids if sid in durable.sources]
    else:
        selected = list(durable.sources.values())
    content = format_bibtex_document(selected)
    target_path = _resolve_export_path(state, path)
    op_id = state.io.submit(FsWriteAtomic(path=target_path, content=content), tag="science_export")
    workbench_runtime(state).export_ops[op_id] = target_path
    return target_path, len(selected)


def _cycle_next(current: str, choices: tuple[str, ...]) -> str:
    try:
        idx = choices.index(current)
    except ValueError:
        return choices[0]
    return choices[(idx + 1) % len(choices)]


def _target_ids_from_event(event: UiActionEvent) -> list[str]:
    payload_item = event.payload.get("span_id") or event.payload.get("source_id") or event.payload.get("item_id")
    if isinstance(payload_item, str) and payload_item.strip():
        return [payload_item.strip()]
    if event.selected_ids:
        return [str(i).strip() for i in event.selected_ids if str(i).strip()]
    if event.item_id and event.item_id.strip():
        return [event.item_id.strip()]
    return []


def _submit_config_load(state: State, *, notify_user: bool = False) -> None:
    rt = workbench_runtime(state)
    op_id = state.io.submit(
        LoadScienceConfigRequest(state_root=_state_root_str(state)),
        tag=TAG_LOAD_CONFIG,
    )
    rt.corpus_ops[op_id] = {"op_type": "load_config", "notify_user": notify_user}


def _submit_buffer_hydration(state: State) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    key = (
        str(session_state(state).session_id or ""),
        int(getattr(state.io, "generation", 1) or 1),
    )
    if rt.hydrated_key == key:
        return
    rt.hydrated_key = key

    blob_map: dict[str, str] = {}
    for sid, src in durable.sources.items():
        ft_rel = str(src.get("fulltext_blob_rel") or "").strip()
        if ft_rel and ref_fulltext_buffer_id(sid) not in rt.ref_texts:
            blob_map[ref_fulltext_buffer_id(sid)] = ft_rel
        abs_rel = str(src.get("abstract_blob_rel") or "").strip()
        if abs_rel and ref_abstract_buffer_id(sid) not in rt.ref_texts:
            blob_map[ref_abstract_buffer_id(sid)] = abs_rel
        elif str(src.get("abstract") or "").strip() and ref_abstract_buffer_id(sid) not in rt.ref_texts:
            rt.ref_texts[ref_abstract_buffer_id(sid)] = str(src["abstract"])

    if not blob_map:
        return
    ckey = effective_corpus_key(state, durable)
    op_id = state.io.submit(
        HydrateCorpusBuffersRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            blob_map=blob_map,
        ),
        tag=TAG_HYDRATE_BUFFERS,
    )
    rt.corpus_ops[op_id] = {"op_type": "hydrate_buffers"}


# ---------------------------------------------------------------------------
# Lifecycle & IO Observer Components
# ---------------------------------------------------------------------------


def _submit_panel_cas_mutation(state: State, payload: dict[str, Any]) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = (None, {}) if rt.corpus_cas_version > 0 else build_corpus_seed(state)
    op = state.io.submit(
        CorpusCasMutateRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            op="panel_mutation",
            payload=payload,
            max_span_chars=workbench_config(state).limits.max_span_chars,
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_BG_CAS_SYNC,
        meta={"panel_action": str(payload.get("action") or "")},
    )
    rt.corpus_ops[op] = {"op_type": "panel_cas_mutate"}


def _submit_bg_cas_sync(state: State) -> None:
    rt = workbench_runtime(state)
    if any(info.get("op_type") == "bg_cas_sync" for info in rt.corpus_ops.values()):
        return
    durable = workbench_state(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = (None, {}) if rt.corpus_cas_version > 0 else build_corpus_seed(state)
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
        tag=TAG_BG_CAS_SYNC,
        meta={"corpus_key": ckey},
    )
    rt.corpus_ops[op] = {"op_type": "bg_cas_sync", "corpus_key": ckey}


def _submit_root_binding_write(state: State, corpus_key: str, *, root_session_id: str = "") -> None:
    rt = workbench_runtime(state)
    if rt.is_rlm_bridge:
        return
    root_sid = str(root_session_id or "").strip() or effective_root_session_id(state)
    if not root_sid:
        return
    op = state.io.submit(
        WriteScienceBindingRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            root_session_id=root_sid,
            corpus_key=corpus_key,
            mode="science",
        ),
        tag=TAG_BINDING_WRITE,
        meta={"root_session_id": root_sid, "corpus_key": corpus_key},
    )
    rt.binding_ops[op] = "write_binding"


class ScienceSetup:
    """Keep durable state registered, namespaces bound, and TUI synced with CAS corpus updates."""

    handles = (InputReceived, UserEntriesAppended, HistoryEdited, RunToolCall, ToolBatchCompleted, TurnSettled)
    optional_reads = {"buffer_manager"}
    writes: set[str] = set()
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        workbench_state(state)
        bind_science_namespaces(state)
        ensure_science_job_provider(state)
        rt = workbench_runtime(state)
        if isinstance(event, (ToolBatchCompleted, TurnSettled)) and rt.cas_render_deferred:
            rt.cas_render_deferred = False
            if not rt.is_rlm_bridge:
                publish_active_panels(state)
            emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
        if not isinstance(event, (RunToolCall, ToolBatchCompleted)) and not rt.is_rlm_bridge:
            submit_parent_transcript_mirror(state)
        if isinstance(event, TurnSettled) and not rt.is_rlm_bridge:
            _submit_bg_cas_sync(state)


class ScienceStartup:
    """Bind namespaces, write root binding, load config.yaml, sync CAS corpus, and publish panel."""

    handles = (SessionReady, SessionRestored)
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        # Scrub any legacy serialized bridge marker from older checkpoints.
        if hasattr(state, "_science_rlm_bridge_mode"):
            try:
                delattr(state, "_science_rlm_bridge_mode")
            except Exception:
                pass
        bind_science_namespaces(state)
        ensure_science_job_provider(state)
        ev_sid = str(getattr(event, "session_id", "") or "").strip()
        if ev_sid and not rt.is_rlm_bridge:
            rt.root_session_id = ev_sid
            if not durable.corpus_key or durable.corpus_key == "default":
                durable.corpus_key = ev_sid
        ckey = effective_corpus_key(state, durable)
        if not rt.is_rlm_bridge:
            _submit_root_binding_write(state, ckey, root_session_id=ev_sid or rt.root_session_id)
            submit_parent_transcript_mirror(state)
        if not rt.config_loaded:
            _submit_config_load(state, notify_user=False)
        if isinstance(event, SessionRestored) or (isinstance(event, SessionReady) and event.restored):
            _submit_buffer_hydration(state)
            _submit_bg_cas_sync(state)
        if durable.active_view != "none":
            publish_active_panels(state, bump_seq=True, focus_sources=False, focus_catalog=False)


class ScienceIoObserver:
    """Observe async BibTeX export, config load, buffer hydration, CAS sync, and corpus command IO."""

    handles = (IoCompleted, IoFailed, IoInterrupted)
    reads: set[str] = set()
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if handle_parent_transcript_write_event(event, state):
            return
        if not isinstance(event, (IoCompleted, IoFailed)):
            return
        rt = workbench_runtime(state)

        if event.op_id in rt.binding_ops:
            rt.binding_ops.pop(event.op_id, None)
            event.stop()
            return

        export_path = rt.export_ops.pop(event.op_id, None)
        if export_path is not None:
            event.stop()
            if isinstance(event, IoFailed):
                emit(EmitNotice(text=f"Failed to export BibTeX to {export_path}: {event.error}", level="error"))
            else:
                emit(EmitNotice(text=f"Exported BibTeX to {export_path}", level="info"))
            return

        pending = rt.corpus_ops.get(event.op_id)
        if pending is None:
            return
        op_type = str(pending.get("op_type") or "")
        if op_type not in _OBSERVER_CORPUS_OP_TYPES:
            return

        rt.corpus_ops.pop(event.op_id, None)
        event.stop()

        if op_type == "load_config":
            self._handle_load_config(event, pending, state, emit)
        elif op_type == "hydrate_buffers":
            self._handle_hydrate(event, state)
        elif op_type in {"bg_cas_sync", "panel_cas_mutate"}:
            self._handle_bg_cas_sync(event, state, emit)
        elif op_type in {"bg_blob_save", "verifier_blob"}:
            self._handle_blob_save(event, pending, state)
        elif op_type == "bg_manifest_save":
            return
        elif op_type == "verifier_file_ingest":
            self._handle_verifier_file_ingest(event, pending, state, emit)
        elif op_type == "cmd_corpus_save":
            self._handle_cmd_corpus_save(event, pending, state, emit)
        elif op_type in {"cmd_corpus_list", "cmd_corpus_inspector"}:
            self._handle_cmd_corpus_inspector(event, state, emit)
        elif op_type == "cmd_corpus_import":
            self._handle_cmd_corpus_import(event, pending, state, emit)

    @staticmethod
    def _handle_bg_cas_sync(
        event: IoCompleted | IoFailed,
        state: State,
        emit: EmitFn,
    ) -> None:
        if isinstance(event, IoFailed) or not isinstance(event.value, Mapping):
            return
        val = event.value
        if val.get("status") != "complete" or val.get("unchanged") or val.get("manifest") is None:
            return
        changed = apply_cas_snapshot(
            state,
            cas_version=int(val.get("cas_version") or 0),
            manifest=val.get("manifest"),
            blobs=val.get("blobs") or {},
            removed_buffers=val.get("removed_buffers") or (),
        )
        if changed and not workbench_runtime(state).is_rlm_bridge:
            publish_active_panels(state)
            emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))

    @staticmethod
    def _handle_load_config(
        event: IoCompleted | IoFailed,
        pending: Mapping[str, Any],
        state: State,
        emit: EmitFn,
    ) -> None:
        rt = workbench_runtime(state)
        if isinstance(event, IoFailed):
            rt.config_warning = f"Failed to load Science Workbench config: {event.error}"
            if pending.get("notify_user"):
                emit(EmitNotice(text=rt.config_warning, level="error"))
            return
        val = event.value if isinstance(event.value, Mapping) else {}
        rt.config = ScienceWorkbenchConfig.from_dict(val.get("config"))
        rt.config_path = str(val.get("path") or "")
        rt.config_warning = str(val.get("warning") or "")
        rt.config_loaded = True
        if rt.config_warning:
            emit(EmitNotice(text=rt.config_warning, level="warn"))
        elif pending.get("notify_user"):
            emit(EmitNotice(text=f"Reloaded Science Workbench config from {rt.config_path}", level="info"))

    @staticmethod
    def _handle_hydrate(event: IoCompleted | IoFailed, state: State) -> None:
        if isinstance(event, IoFailed):
            return
        val = event.value if isinstance(event.value, Mapping) else {}
        buffers = val.get("buffers")
        if isinstance(buffers, Mapping):
            rt = workbench_runtime(state)
            for buf_id, text in buffers.items():
                if isinstance(text, str) and text:
                    rt.ref_texts[str(buf_id)] = text

    @staticmethod
    def _handle_blob_save(
        event: IoCompleted | IoFailed,
        pending: Mapping[str, Any],
        state: State,
    ) -> None:
        if isinstance(event, IoFailed):
            return
        val = event.value if isinstance(event.value, Mapping) else {}
        blob_rel = str(val.get("blob_rel") or "")
        sid = str(pending.get("source_id") or "")
        kind = str(pending.get("kind") or "")
        if not blob_rel or not sid:
            return
        src = workbench_state(state).sources.get(sid)
        if src is None:
            return
        if kind == "fulltext":
            src["fulltext_blob_rel"] = blob_rel
        elif kind == "abstract":
            src["abstract_blob_rel"] = blob_rel

    @staticmethod
    def _handle_verifier_file_ingest(
        event: IoCompleted | IoFailed,
        pending: Mapping[str, Any],
        state: State,
        emit: EmitFn,
    ) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        sid = str(pending.get("source_id") or "")
        src = durable.sources.get(sid)
        if src is None:
            return

        stale_spans = list(pending.get("stale_spans") or [])
        updated_meta = list(pending.get("updated_meta") or [])
        reason = str(pending.get("reason") or "")
        ingest_warning = ""

        if isinstance(event, IoFailed):
            ingest_warning = f"Could not ingest fulltext_path: {event.error}"
        else:
            val = event.value if isinstance(event.value, Mapping) else {}
            if val.get("status") != "complete":
                ingest_warning = str(val.get("message") or "Could not ingest fulltext_path.")
            else:
                text = str(val.get("text") or "")
                _, changed = set_source_buffer_metadata(
                    src,
                    rt,
                    kind="fulltext",
                    text=text,
                    sha256_hex=str(val.get("sha256") or ""),
                    blob_rel=str(val.get("blob_rel") or ""),
                    source_format=str(pending.get("source_format") or "text"),
                )
                if changed:
                    reval = revalidate_source_spans(
                        durable, rt, sid, "fulltext", max_span_chars=cfg.limits.max_span_chars
                    )
                    stale_spans.extend(reval["stale"])
                resolved = str(val.get("resolved_path") or "")
                if resolved and not src.get("local_path") and not is_ephemeral_temp_path(resolved):
                    src["local_path"] = resolved

        if ingest_warning:
            append_verification_log(
                src,
                status=str(src.get("verification_status") or "partial"),
                actor="science-verifier",
                reason=ingest_warning,
            )
        else:
            ckey = effective_corpus_key(state, durable)
            op = state.io.submit(
                SaveCorpusManifestRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    corpus_key=ckey,
                    manifest=_build_corpus_manifest(durable, ckey),
                ),
                tag=TAG_CMD_CORPUS,
            )
            rt.corpus_ops[op] = {"op_type": "bg_manifest_save"}

        src["access_tier"] = compute_access_tier(src)
        publish_active_panels(state)
        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
        _queue_interrupt(
            state,
            emit,
            _format_verification_interrupt(
                src,
                updated_meta=updated_meta,
                stale_spans=stale_spans,
                reason=reason,
                ingest_warning=ingest_warning,
                job_id=str(pending.get("job_id") or ""),
            ),
        )

    @staticmethod
    def _handle_cmd_corpus_save(
        event: IoCompleted | IoFailed,
        pending: Mapping[str, Any],
        state: State,
        emit: EmitFn,
    ) -> None:
        if isinstance(event, IoFailed):
            emit(EmitNotice(text=f"Failed to save corpus: {event.error}", level="error"))
            return
        val = event.value if isinstance(event.value, Mapping) else {}
        ckey = str(val.get("corpus_key") or pending.get("corpus_key") or "")
        publish_active_panels(state)
        emit(
            EmitNotice(
                text=(
                    f"Saved corpus '{ckey}' ({val.get('source_count', 0)} sources, "
                    f"{val.get('span_count', 0)} spans, {val.get('note_count', 0)} notes)."
                ),
                level="info",
            )
        )

    @staticmethod
    def _handle_cmd_corpus_inspector(event: IoCompleted | IoFailed, state: State, emit: EmitFn) -> None:
        if isinstance(event, IoFailed):
            emit(EmitNotice(text=f"Failed to list corpora: {event.error}", level="error"))
            return
        durable = workbench_state(state)
        ckey = effective_corpus_key(state, durable)
        st = workbench_stats(durable)
        val = event.value if isinstance(event.value, Mapping) else {}
        corpora = val.get("corpora") or []
        proj = str(val.get("project_name") or _project_name(state) or "default")

        lines = [
            "### Active Session Corpus",
            f"- **Corpus key:** `{ckey}`",
            f"- **Project:** `{proj}`",
            (
                f"- **Contents:** {st['sources']} sources "
                f"({st['verified_sources']} verified, {st['fulltext_sources']} full-text), "
                f"{st['spans']} spans, {st['notes']} notes"
            ),
            "",
            f"### Saved Corpora in `{proj}` ({len(corpora)})",
        ]
        if not corpora:
            lines.append("_No saved corpora yet. Run `/sources corpus save [key]` to snapshot the active corpus._")
        else:
            for item in corpora:
                key = str(item.get("corpus_key") or "")
                active_tag = " *(active)*" if key == ckey else ""
                lines.append(
                    f"- **`{key}`**{active_tag} — {item.get('sources', 0)} sources "
                    f"({item.get('verified_sources', 0)} verified, {item.get('fulltext_sources', 0)} full-text)"
                )
        lines.extend(
            [
                "",
                "### Commands",
                "- `/sources corpus save [key]` — Snapshot current sources, spans, notes, and full texts",
                "- `/sources corpus import <key>` — Merge a saved project corpus into this session",
            ]
        )
        doc = InspectorDocument(
            title="Science Workbench · Corpora",
            subtitle=f"project={proj} · active={ckey}",
            body="\n".join(lines),
            format="markdown",
        )
        state.io.submit(PublishInspector(document=doc), tag="frontend")

    @staticmethod
    def _handle_cmd_corpus_import(
        event: IoCompleted | IoFailed,
        pending: Mapping[str, Any],
        state: State,
        emit: EmitFn,
    ) -> None:
        if isinstance(event, IoFailed):
            emit(EmitNotice(text=f"Failed to import corpus: {event.error}", level="error"))
            return
        val = event.value if isinstance(event.value, Mapping) else {}
        if val.get("status") != "complete":
            emit(EmitNotice(text=str(val.get("message") or "Import failed."), level="error"))
            return
        if val.get("manifest") is not None:
            apply_cas_snapshot(
                state,
                cas_version=int(val.get("cas_version") or 0),
                manifest=val.get("manifest"),
                blobs=val.get("blobs") or {},
                removed_buffers=val.get("removed_buffers") or (),
            )
            publish_active_panels(state)
            msg = str(val.get("message") or f"Imported corpus '{pending.get('source_corpus_key') or ''}'.")
        else:
            msg = apply_imported_corpus(
                state,
                manifest=val.get("manifest") or {},
                blobs_by_rel=val.get("blobs_by_rel") or {},
                source_corpus_key=str(pending.get("source_corpus_key") or ""),
                mode="merge",
            )
        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
        emit(EmitNotice(text=msg, level="info"))


# ---------------------------------------------------------------------------
# ui-v1 Panel Handler (panel_prefix = "science.")
# ---------------------------------------------------------------------------


class SciencePanelHandler(UiPanelHandler):
    """Handle all ``UiActionEvent`` interactions targeting ``science.*`` panels."""

    panel_prefix = "science."

    def handle_ui_action(self, event: UiActionEvent, state: State, emit: EmitFn) -> None:
        durable = workbench_state(state)

        if event.kind == "tab_changed":
            if event.panel_id == PANEL_SOURCES_ID and event.tab_id in VALID_SOURCES_TABS:
                durable.active_sources_tab = event.tab_id
            elif event.panel_id == PANEL_CATALOG_ID and event.tab_id in VALID_CATALOG_TABS:
                durable.active_catalog_tab = event.tab_id
            return

        if event.kind == "closed":
            if event.panel_id == PANEL_CATALOG_ID:
                close_panel(state, PANEL_CATALOG_ID)
                if durable.last_docked_view == "split":
                    durable.active_view = "split"
                    publish_active_panels(state, bump_seq=True, focus_sources=False)
                else:
                    durable.active_view = "none"
            elif event.panel_id == PANEL_SOURCES_ID:
                close_panel(state, PANEL_SOURCES_ID)
                durable.last_docked_view = "none"
                if durable.active_view == "split":
                    durable.active_view = "none"
            return

        if event.kind == "navigate":
            if event.panel_id == PANEL_CATALOG_ID:
                if event.tab_id in VALID_CATALOG_TABS:
                    durable.active_catalog_tab = event.tab_id
                elif event.item_id.startswith("span_"):
                    durable.active_catalog_tab = "claims"
                elif event.item_id.startswith("src_"):
                    durable.active_catalog_tab = "all"
                durable.active_view = "full"
                publish_active_panels(state, bump_seq=True, focus_catalog=True)
            else:
                if event.tab_id in VALID_SOURCES_TABS:
                    durable.active_sources_tab = event.tab_id
                elif event.item_id.startswith("span_"):
                    durable.active_sources_tab = "claims"
                elif event.item_id.startswith("note_"):
                    durable.active_sources_tab = "notes"
                elif event.item_id.startswith("src_"):
                    durable.active_sources_tab = "sources"
                durable.active_view = "split"
                durable.last_docked_view = "split"
                publish_active_panels(state, bump_seq=True, focus_sources=True)
            return

        if event.kind != "action":
            return

        action_id = str(event.action_id or "").strip()
        targets = _target_ids_from_event(event)
        panel_id = event.panel_id or PANEL_SOURCES_ID

        if action_id == "open_full":
            target_tab = "claims" if event.tab_id == "claims" else "all"
            durable.active_catalog_tab = target_tab
            durable.active_view = "full"
            publish_active_panels(state, bump_seq=True, focus_catalog=True)
            target_item = (event.item_id or "").strip() or None
            if target_item and (target_item in durable.sources or target_item in durable.spans):
                navigate_panel(state, PANEL_CATALOG_ID, tab_id=target_tab, item_id=target_item)
            return

        if action_id in ("open_split", "show_sources"):
            close_panel(state, PANEL_CATALOG_ID)
            durable.active_view = "split"
            durable.last_docked_view = "split"
            publish_active_panels(state, bump_seq=True, focus_sources=True)
            return

        if action_id == "toggle_pin":
            source_targets = [tid for tid in targets if tid in durable.sources]
            if not source_targets:
                msg = "Select a source to pin or unpin."
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return
            for sid in source_targets:
                durable.sources[sid]["pinned"] = not bool(durable.sources[sid].get("pinned"))
            _submit_panel_cas_mutation(state, {"action": "toggle_pin", "target_ids": source_targets})
            publish_active_panels(state)
            msg = (
                f"{'Pinned' if durable.sources[source_targets[0]]['pinned'] else 'Unpinned'} {source_targets[0]}"
                if len(source_targets) == 1
                else f"Toggled pin on {len(source_targets)} sources"
            )
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=f"{msg}.", level="info"))
            return

        # `v` key: dispatch real evidence-backed verification worker RLM (or cycle claim status on Claims tab)
        if action_id == "verify_source":
            source_targets = [tid for tid in targets if tid in durable.sources]
            span_targets = [tid for tid in targets if tid in durable.spans]
            if source_targets:
                dispatched: list[str] = []
                errors: list[str] = []
                for sid in source_targets:
                    ok, msg = launch_verify_source(state, sid)
                    if ok:
                        dispatched.append(sid)
                    else:
                        errors.append(msg)
                summary_msg = (
                    f"Dispatched verification for {', '.join(dispatched)}"
                    if dispatched
                    else "; ".join(errors)
                )
                level = "info" if dispatched else "warn"
                notify_panel(state, panel_id, summary_msg)
                emit(EmitNotice(text=summary_msg, level=level))
                return
            if span_targets:
                updated_statuses: dict[str, str] = {}
                for tid in span_targets:
                    sp = durable.spans[tid]
                    if sp.get("match_status") == "stale":
                        continue
                    nxt = _cycle_next(
                        str(sp.get("verification_status") or "unverified"),
                        ("unverified", "supported", "disputed"),
                    )
                    sp["verification_status"] = nxt
                    updated_statuses[tid] = nxt
                if updated_statuses:
                    _submit_panel_cas_mutation(state, {"action": "set_span_status", "statuses": updated_statuses})
                publish_active_panels(state)
                msg = f"Updated verification status on {', '.join(span_targets)}"
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            msg = "Select a source to dispatch verification."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        # `V` key: manual human status override (recorded with actor="human" in audit log)
        if action_id in ("manual_verify", "cycle_verify"):
            span_targets = [tid for tid in targets if tid in durable.spans]
            source_targets = [tid for tid in targets if tid in durable.sources]
            if source_targets:
                if len(source_targets) == 1:
                    tid = source_targets[0]
                    src = durable.sources[tid]
                    new_status = _cycle_next(
                        str(src.get("verification_status") or "unverified"),
                        _MANUAL_OVERRIDE_CYCLE,
                    )
                    src["verification_status"] = new_status
                    src["status"] = new_status
                    append_verification_log(
                        src,
                        status=new_status,
                        actor="human",
                        reason="Manual status override from workbench panel.",
                    )
                    msg = f"{tid} -> {new_status} (manual override)"
                else:
                    all_verified = all(
                        durable.sources[tid].get("verification_status") == "verified" for tid in source_targets
                    )
                    new_status = "unverified" if all_verified else "verified"
                    for tid in source_targets:
                        src = durable.sources[tid]
                        src["verification_status"] = new_status
                        src["status"] = new_status
                        append_verification_log(
                            src,
                            status=new_status,
                            actor="human",
                            reason="Manual batch status override from workbench panel.",
                        )
                    msg = f"Set {len(source_targets)} sources -> {new_status} (manual)"
                _submit_panel_cas_mutation(
                    state,
                    {
                        "action": "set_source_status",
                        "target_ids": source_targets,
                        "status": new_status,
                        "actor": "human",
                        "reason": (
                            "Manual status override from workbench panel."
                            if len(source_targets) == 1
                            else "Manual batch status override from workbench panel."
                        ),
                    },
                )
                publish_active_panels(state)
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            if span_targets:
                updated_statuses: dict[str, str] = {}
                for tid in span_targets:
                    sp = durable.spans[tid]
                    if sp.get("match_status") == "stale":
                        continue
                    nxt = _cycle_next(
                        str(sp.get("verification_status") or "unverified"),
                        ("unverified", "supported", "disputed"),
                    )
                    sp["verification_status"] = nxt
                    updated_statuses[tid] = nxt
                if updated_statuses:
                    _submit_panel_cas_mutation(state, {"action": "set_span_status", "statuses": updated_statuses})
                publish_active_panels(state)
                msg = f"Updated claim status on {', '.join(span_targets)}"
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            msg = "Select a source or claim to manually override status."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        # `a` key: jump into an interactive science-reader session for the selected paper!
        if action_id == "ask_interactive":
            source_targets = [tid for tid in targets if tid in durable.sources]
            if not source_targets:
                # If user pressed `a` on a claim, resolve its linked source.
                for tid in targets:
                    if tid in durable.spans:
                        linked_sid = str(durable.spans[tid].get("source_id") or "")
                        if linked_sid in durable.sources:
                            source_targets.append(linked_sid)
                            break
            if not source_targets:
                msg = "Select a source with tracked full text or abstract to open an interactive reader."
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return
            ok, msg = launch_interactive_source_reader(state, source_targets[0])
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="info" if ok else "warn"))
            return

        if action_id == "mark_supported":
            span_targets = [tid for tid in targets if tid in durable.spans]
            if span_targets:
                updated = 0
                supported_map: dict[str, str] = {}
                for tid in span_targets:
                    if durable.spans[tid].get("match_status") == "stale":
                        continue
                    durable.spans[tid]["verification_status"] = "supported"
                    supported_map[tid] = "supported"
                    updated += 1
                if supported_map:
                    _submit_panel_cas_mutation(state, {"action": "set_span_status", "statuses": supported_map})
                publish_active_panels(state)
                msg = (
                    f"{span_targets[0]} -> supported"
                    if len(span_targets) == 1 and updated
                    else f"Marked {updated} claim(s) -> supported"
                )
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            msg = "Select a claim to mark supported."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        if action_id == "mark_disputed":
            span_targets = [tid for tid in targets if tid in durable.spans]
            source_targets = [tid for tid in targets if tid in durable.sources]
            if span_targets:
                disputed_map: dict[str, str] = {}
                for tid in span_targets:
                    durable.spans[tid]["verification_status"] = "disputed"
                    disputed_map[tid] = "disputed"
                if disputed_map:
                    _submit_panel_cas_mutation(state, {"action": "set_span_status", "statuses": disputed_map})
                publish_active_panels(state)
                msg = (
                    f"{span_targets[0]} -> disputed"
                    if len(span_targets) == 1
                    else f"Marked {len(span_targets)} claims -> disputed"
                )
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return
            if source_targets:
                for tid in source_targets:
                    src = durable.sources[tid]
                    src["verification_status"] = "conflict"
                    src["status"] = "conflict"
                    append_verification_log(src, status="conflict", actor="human", reason="Marked conflict from panel.")
                _submit_panel_cas_mutation(
                    state,
                    {
                        "action": "set_source_status",
                        "target_ids": source_targets,
                        "status": "conflict",
                        "actor": "human",
                        "reason": "Marked conflict from panel.",
                    },
                )
                publish_active_panels(state)
                msg = (
                    f"{source_targets[0]} -> conflict"
                    if len(source_targets) == 1
                    else f"Marked {len(source_targets)} sources -> conflict"
                )
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return
            msg = "Select a claim or source to mark disputed/conflict."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        if action_id == "copy_bib":
            target_panel = PANEL_CATALOG_ID if panel_id == PANEL_CATALOG_ID else panel_id
            on_bibtex_tab = (
                event.tab_id == "bibtex"
                or (not event.tab_id and panel_id == PANEL_CATALOG_ID and durable.active_catalog_tab == "bibtex")
            )
            selected_sources: list[dict[str, Any]] = []
            if on_bibtex_tab:
                selected_sources = list(durable.sources.values())
            elif targets:
                seen_sids: set[str] = set()
                for tid in targets:
                    if tid in durable.sources and tid not in seen_sids:
                        seen_sids.add(tid)
                        selected_sources.append(durable.sources[tid])
                    elif tid in durable.spans:
                        sid = str(durable.spans[tid].get("source_id") or "")
                        if sid in durable.sources and sid not in seen_sids:
                            seen_sids.add(sid)
                            selected_sources.append(durable.sources[sid])
                if not selected_sources:
                    selected_sources = list(durable.sources.values())
            else:
                selected_sources = list(durable.sources.values())

            if not selected_sources:
                msg = "No sources available to copy as BibTeX."
                notify_panel(state, target_panel, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return

            bib_text = format_bibtex_document(selected_sources)
            copy_to_clipboard(state, target_panel, bib_text, label=f"BibTeX ({len(selected_sources)})")
            return

        if action_id == "export_bib":
            source_targets = [tid for tid in targets if tid in durable.sources]
            target_path, count = _submit_bibtex_export(
                state,
                path=str(event.payload.get("path") or "sources.bib"),
                source_ids=source_targets or None,
            )
            msg = f"Exporting {count} source(s) to {target_path}..."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="info"))
            return


# ---------------------------------------------------------------------------
# Slash Commands (/sources ...)
# ---------------------------------------------------------------------------


def _cmd_sources_open(ctx: CommandContext) -> CommandResult:
    durable = workbench_state(ctx.state)
    close_panel(ctx.state, PANEL_CATALOG_ID)
    durable.active_view = "split"
    durable.last_docked_view = "split"
    publish_active_panels(ctx.state, bump_seq=True, focus_sources=True)
    return CommandResult.notice(
        f"Science Workbench opened ({len(durable.sources)} sources, {len(durable.spans)} spans).",
        refresh=False,
    )


def _cmd_sources_full(ctx: CommandContext) -> CommandResult:
    durable = workbench_state(ctx.state)
    durable.active_view = "full"
    publish_active_panels(ctx.state, bump_seq=True, focus_catalog=True)
    return CommandResult.notice(
        f"Opened full Science Workbench catalog ({len(durable.sources)} sources).",
        refresh=False,
    )


def _cmd_sources_hide(ctx: CommandContext) -> CommandResult:
    hide_all_panels(ctx.state)
    return CommandResult.notice("Science Workbench panels hidden.", refresh=False)


def _cmd_sources_export(ctx: CommandContext, path: str = "sources.bib") -> CommandResult:
    target_path, count = _submit_bibtex_export(ctx.state, path=path)
    return CommandResult.notice(
        f"Exporting BibTeX ({count} source{'s' if count != 1 else ''}) to {target_path}...",
        refresh=False,
    )


def _cmd_sources_corpus(ctx: CommandContext) -> CommandResult:
    rt = workbench_runtime(ctx.state)
    op = ctx.state.io.submit(
        ListCorporaRequest(
            state_root=_state_root_str(ctx.state),
            project_name=_project_name(ctx.state),
        ),
        tag=TAG_CMD_CORPUS,
    )
    rt.corpus_ops[op] = {"op_type": "cmd_corpus_inspector"}
    return CommandResult(refresh=False)


def _cmd_sources_corpus_save(ctx: CommandContext, key: str = "") -> CommandResult:
    durable = workbench_state(ctx.state)
    rt = workbench_runtime(ctx.state)
    target_key = str(key or "").strip() or effective_corpus_key(ctx.state, durable)
    try:
        clean_key = validate_corpus_segment(target_key, kind="corpus_key")
    except ValueError as exc:
        return CommandResult.notice(str(exc), level="warn", refresh=False)
    durable.corpus_key = clean_key
    _submit_root_binding_write(ctx.state, clean_key)
    op = ctx.state.io.submit(
        SaveCorpusManifestRequest(
            state_root=_state_root_str(ctx.state),
            project_name=_project_name(ctx.state),
            corpus_key=clean_key,
            manifest=_build_corpus_manifest(durable, clean_key),
            blobs=_collect_corpus_blobs(durable, rt),
        ),
        tag=TAG_CMD_CORPUS,
    )
    rt.corpus_ops[op] = {"op_type": "cmd_corpus_save", "corpus_key": clean_key}
    return CommandResult.notice(f"Saving corpus '{clean_key}'...", refresh=False)


def _cmd_sources_corpus_import(ctx: CommandContext, key: str) -> CommandResult:
    durable = workbench_state(ctx.state)
    rt = workbench_runtime(ctx.state)
    cfg = workbench_config(ctx.state)
    try:
        src_key = validate_corpus_segment(key, kind="corpus_key")
    except ValueError as exc:
        return CommandResult.notice(str(exc), level="warn", refresh=False)
    seed_manifest, seed_blobs = (None, {}) if rt.corpus_cas_version > 0 else build_corpus_seed(ctx.state)
    op = ctx.state.io.submit(
        CorpusCasMutateRequest(
            state_root=_state_root_str(ctx.state),
            project_name=_project_name(ctx.state),
            corpus_key=effective_corpus_key(ctx.state, durable),
            op="apply_import",
            payload={"source_corpus_key": src_key, "mode": "merge"},
            max_span_chars=cfg.limits.max_span_chars,
            known_blob_shas=known_blob_shas(ctx.state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_CMD_CORPUS,
    )
    rt.corpus_ops[op] = {"op_type": "cmd_corpus_import", "source_corpus_key": src_key}
    return CommandResult.notice(f"Importing corpus '{src_key}'...", refresh=False)


def science_commands() -> tuple[Command, ...]:
    """Return the ``/sources`` slash command family."""
    return (
        Command(
            path="/sources",
            summary="Open and focus the docked Science Workbench panel (bottom split)",
            handler=_cmd_sources_open,
            section="Science Workbench",
        ),
        Command(
            path="/sources full",
            summary="Open the maximized fullscreen Science Workbench catalog",
            handler=_cmd_sources_full,
            section="Science Workbench",
        ),
        Command(
            path="/sources hide",
            summary="Close Science Workbench panels",
            handler=_cmd_sources_hide,
            section="Science Workbench",
        ),
        Command(
            path="/sources export",
            summary="Export registered sources to a BibTeX file (default: sources.bib)",
            handler=_cmd_sources_export,
            args=(Arg("path", kind="text", default="sources.bib"),),
            section="Science Workbench",
        ),
        Command(
            path="/sources corpus",
            summary="Inspect active corpus stats and saved corpora in this project",
            handler=_cmd_sources_corpus,
            section="Science Workbench",
        ),
        Command(
            path="/sources corpus save",
            summary="Save current workbench corpus under project + key",
            handler=_cmd_sources_corpus_save,
            args=(Arg("key", kind="word", default=""),),
            section="Science Workbench",
        ),
        Command(
            path="/sources corpus import",
            summary="Import a saved project corpus into this session",
            handler=_cmd_sources_corpus_import,
            args=(Arg("key", kind="word"),),
            section="Science Workbench",
        ),
    )
