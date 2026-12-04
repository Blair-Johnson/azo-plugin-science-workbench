"""Pure Sans-I/O lifecycle components, ``UiPanelHandler``, and ``/sources`` slash commands."""

from __future__ import annotations

from pathlib import PurePath
from typing import Any

from agent_utils.core.events import (
    Event,
    InputReceived,
    IoCompleted,
    IoFailed,
    RunToolCall,
    SessionRestored,
    TurnSettled,
)
from agent_utils.core.io import FsWriteAtomic
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import State
from agent_zoo.durability import session_cwd
from agent_zoo.events import EmitNotice, SessionReady
from agent_zoo.features.commands import Arg, Command, CommandContext, CommandResult
from agent_zoo.features.ui_panels import (
    UiActionEvent,
    UiPanelHandler,
    close_panel,
    copy_to_clipboard,
    navigate_panel,
    notify_panel,
)

from science_workbench_lib.panels import (
    hide_all_panels,
    publish_active_panels,
)
from science_workbench_lib.state import (
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    VALID_CATALOG_TABS,
    VALID_CLAIM_STATUSES,
    VALID_SOURCE_STATUSES,
    VALID_SOURCES_TABS,
    bind_span_namespace,
    format_bibtex_document,
    populate_demo_dataset,
    source_link,
    span_link,
    workbench_runtime,
    workbench_state,
)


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


# ---------------------------------------------------------------------------
# Lifecycle & IO Observer Components
# ---------------------------------------------------------------------------


class ScienceSetup:
    """Keep durable state registered and ``scispan_`` buffer namespace bound."""

    handles = (InputReceived, RunToolCall, TurnSettled)
    optional_reads = {"buffer_manager"}
    writes: set[str] = set()
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del event, emit
        workbench_state(state)
        bind_span_namespace(state)


class ScienceStartup:
    """Bind ``scispan_`` namespace and auto-publish the active science panel on session startup/restore."""

    handles = (SessionReady, SessionRestored)
    optional_reads = {"buffer_manager"}
    writes: set[str] = set()
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del event, emit
        durable = workbench_state(state)
        bind_span_namespace(state)
        if durable.active_view != "none":
            publish_active_panels(state, bump_seq=True, focus_sources=False, focus_catalog=False)


class ScienceIoObserver:
    """Observe async ``FsDriver`` BibTeX export completions."""

    handles = (IoCompleted, IoFailed)
    reads: set[str] = set()
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if not isinstance(event, (IoCompleted, IoFailed)):
            return
        rt = workbench_runtime(state)

        export_path = rt.export_ops.pop(event.op_id, None)
        if export_path is not None:
            event.stop()
            if isinstance(event, IoFailed):
                emit(EmitNotice(text=f"Failed to export BibTeX to {export_path}: {event.error}", level="error"))
            else:
                emit(EmitNotice(text=f"Exported BibTeX to {export_path}", level="info"))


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
                navigate_panel(
                    state,
                    PANEL_CATALOG_ID,
                    tab_id=target_tab,
                    item_id=target_item,
                )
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
            publish_active_panels(state)
            if len(source_targets) == 1:
                sid = source_targets[0]
                verb = "Pinned" if durable.sources[sid]["pinned"] else "Unpinned"
                msg = f"{verb} {sid}"
            else:
                msg = f"Toggled pin on {len(source_targets)} sources"
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=f"{msg}.", level="info"))
            return

        if action_id == "cycle_verify":
            span_targets = [tid for tid in targets if tid in durable.spans]
            source_targets = [tid for tid in targets if tid in durable.sources]
            if span_targets:
                if len(span_targets) == 1:
                    tid = span_targets[0]
                    sp = durable.spans[tid]
                    new_status = _cycle_next(
                        str(sp.get("verification_status") or "unverified"),
                        VALID_CLAIM_STATUSES,
                    )
                    sp["verification_status"] = new_status
                    msg = f"{tid} -> {new_status}"
                else:
                    all_supported = all(
                        durable.spans[tid].get("verification_status") == "supported" for tid in span_targets
                    )
                    new_status = "unverified" if all_supported else "supported"
                    for tid in span_targets:
                        durable.spans[tid]["verification_status"] = new_status
                    msg = f"Set {len(span_targets)} claims -> {new_status}"
                publish_active_panels(state)
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return

            if source_targets:
                if len(source_targets) == 1:
                    tid = source_targets[0]
                    src = durable.sources[tid]
                    new_status = _cycle_next(
                        str(src.get("status") or "unverified"),
                        VALID_SOURCE_STATUSES,
                    )
                    src["status"] = new_status
                    msg = f"{tid} -> {new_status}"
                else:
                    all_verified = all(
                        durable.sources[tid].get("status") == "verified" for tid in source_targets
                    )
                    new_status = "unverified" if all_verified else "verified"
                    for tid in source_targets:
                        durable.sources[tid]["status"] = new_status
                    msg = f"Set {len(source_targets)} sources -> {new_status}"
                publish_active_panels(state)
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return

            msg = "Select a source or claim to update verification status."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        if action_id == "mark_supported":
            span_targets = [tid for tid in targets if tid in durable.spans]
            source_targets = [tid for tid in targets if tid in durable.sources]
            if span_targets:
                for tid in span_targets:
                    durable.spans[tid]["verification_status"] = "supported"
                publish_active_panels(state)
                msg = (
                    f"{span_targets[0]} -> supported"
                    if len(span_targets) == 1
                    else f"Marked {len(span_targets)} claims -> supported"
                )
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            if source_targets:
                for tid in source_targets:
                    durable.sources[tid]["status"] = "verified"
                publish_active_panels(state)
                msg = (
                    f"{source_targets[0]} -> verified"
                    if len(source_targets) == 1
                    else f"Marked {len(source_targets)} sources -> verified"
                )
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="info"))
                return
            msg = "Select a claim or source to mark supported/verified."
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="warn"))
            return

        if action_id == "mark_disputed":
            span_targets = [tid for tid in targets if tid in durable.spans]
            source_targets = [tid for tid in targets if tid in durable.sources]
            if span_targets:
                for tid in span_targets:
                    durable.spans[tid]["verification_status"] = "disputed"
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
                    durable.sources[tid]["status"] = "conflict"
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

        if action_id == "queue_verify":
            span_targets = [tid for tid in targets if tid in durable.spans]
            if not span_targets:
                msg = "Select one or more claims to queue for verification."
                notify_panel(state, panel_id, msg)
                emit(EmitNotice(text=msg, level="warn"))
                return
            for tid in span_targets:
                sp = durable.spans[tid]
                existing_note = str(sp.get("verifier_notes") or "").strip()
                marker = "Queued for provenance verification."
                if marker not in existing_note:
                    sp["verifier_notes"] = f"{existing_note}\n{marker}".strip() if existing_note else marker
            publish_active_panels(state)
            msg = f"Queued verification: {', '.join(span_targets)}"
            notify_panel(state, panel_id, msg)
            emit(EmitNotice(text=msg, level="info"))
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
            count = len(selected_sources)
            copy_to_clipboard(state, target_panel, bib_text, label=f"BibTeX ({count})")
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

        if action_id == "insert_citation":
            links = [
                source_link(tid) if tid in durable.sources else span_link(tid)
                for tid in targets
                if tid in durable.sources or tid in durable.spans
            ]
            if links:
                emit(EmitNotice(text="Citation: " + " ".join(links), level="info"))
            return


# ---------------------------------------------------------------------------
# Slash Commands (/sources, /sources full, /sources hide, /sources demo, /sources export)
# ---------------------------------------------------------------------------


def _cmd_sources_open(ctx: CommandContext) -> CommandResult:
    durable = workbench_state(ctx.state)
    close_panel(ctx.state, PANEL_CATALOG_ID)
    durable.active_view = "split"
    durable.last_docked_view = "split"
    publish_active_panels(ctx.state, bump_seq=True, focus_sources=True)
    return CommandResult.notice(
        f"Science Workbench opened ({len(durable.sources)} sources, {len(durable.spans)} claims).",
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


def _cmd_sources_demo(ctx: CommandContext) -> CommandResult:
    durable = workbench_state(ctx.state)
    summary = populate_demo_dataset(durable)
    close_panel(ctx.state, PANEL_CATALOG_ID)
    durable.active_view = "split"
    durable.last_docked_view = "split"
    durable.active_sources_tab = "sources"
    publish_active_panels(ctx.state, bump_seq=True, focus_sources=True)
    if summary["added_sources"] or summary["added_spans"] or summary["added_notes"]:
        msg = (
            f"Loaded demo dataset: +{summary['added_sources']} sources, "
            f"+{summary['added_spans']} claims, +{summary['added_notes']} notes "
            f"(total: {summary['total_sources']} sources, {summary['total_spans']} claims, {summary['total_notes']} notes)."
        )
    else:
        msg = (
            f"Demo dataset already loaded ({summary['total_sources']} sources, "
            f"{summary['total_spans']} claims, {summary['total_notes']} notes)."
        )
    return CommandResult.notice(msg, refresh=False)


def _cmd_sources_export(ctx: CommandContext, path: str = "sources.bib") -> CommandResult:
    target_path, count = _submit_bibtex_export(ctx.state, path=path)
    return CommandResult.notice(
        f"Exporting BibTeX ({count} source{'s' if count != 1 else ''}) to {target_path}...",
        refresh=False,
    )


def science_commands() -> tuple[Command, ...]:
    """Return the ``/sources`` slash command family."""
    return (
        Command(
            path="/sources",
            summary="Open the docked Science Workbench panel (bottom split)",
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
            path="/sources demo",
            summary="Populate realistic scaling-law demo sources, claims, and notes and open the panel",
            handler=_cmd_sources_demo,
            section="Science Workbench",
        ),
        Command(
            path="/sources export",
            summary="Export registered sources to a BibTeX file (default: sources.bib)",
            handler=_cmd_sources_export,
            args=(Arg("path", kind="text", default="sources.bib"),),
            section="Science Workbench",
        ),
    )
