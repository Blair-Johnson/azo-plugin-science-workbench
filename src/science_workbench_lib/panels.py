"""Pure Sans-I/O ``ui:panels-v1`` panel builders for Science Workbench."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent_utils.core.state import State
from agent_zoo.features.ui_panels import (
    Action,
    ActionBarItem,
    ActionBarNode,
    HeaderNode,
    MarkdownNode,
    PanelSize,
    PanelSpec,
    SelectedDetailNode,
    SplitNode,
    TableColumn,
    TableNode,
    TableRow,
    TableSort,
    TabSpec,
    TabsNode,
    VStackNode,
    close_panel,
    internal_panel_uri,
    publish_panel,
)

from science_workbench_lib.state import (
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    PLUGIN_ID,
    ScienceWorkbenchState,
    format_bibtex_document,
    format_bibtex_entry,
    next_opened_seq,
    note_link,
    notes_for_source,
    source_link,
    span_buffer_id,
    span_link,
    spans_for_source,
    workbench_state,
    workbench_stats,
)


def _source_status_tone(status: str) -> str:
    norm = str(status or "unverified").lower()
    if norm == "verified":
        return "ok"
    if norm == "reading":
        return "warn"
    if norm == "conflict":
        return "error"
    return "muted"


def _claim_status_tone(status: str) -> str:
    norm = str(status or "unverified").lower()
    if norm == "supported":
        return "ok"
    if norm == "disputed":
        return "error"
    return "warn"


def _claim_marker(status: str) -> tuple[str, str]:
    norm = str(status or "unverified").lower()
    if norm == "supported":
        return ("✓", "ok")
    if norm == "disputed":
        return ("✗", "error")
    return ("○", "muted")


def _short_author(authors: str) -> str:
    raw = str(authors or "").strip()
    if not raw:
        return "—"
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) <= 1:
        return raw[:18]
    return f"{parts[0]} et al."


def _truncate(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def _collapsed_summary(durable: ScienceWorkbenchState) -> str:
    st = workbench_stats(durable)
    bits = [
        f"{st['sources']} source{'s' if st['sources'] != 1 else ''}",
        f"{st['spans']} claim{'s' if st['spans'] != 1 else ''}",
        f"{st['supported_spans']} supported",
    ]
    if st["notes"]:
        bits.append(f"{st['notes']} note{'s' if st['notes'] != 1 else ''}")
    return " · ".join(bits)


def _source_detail_node(
    durable: ScienceWorkbenchState,
    src: dict[str, Any],
    *,
    detailed: bool = False,
) -> VStackNode:
    sid = str(src["id"])
    spans = spans_for_source(durable, sid)
    notes = notes_for_source(durable, sid)
    venue = str(src.get("venue") or "").strip() or "—"
    cites = "—" if src.get("citations") is None else str(src["citations"])
    status = str(src.get("status") or "unverified")
    doi = str(src.get("doi") or "").strip()
    tags = ", ".join(src.get("tags") or ())

    meta_parts: list[str] = [venue]
    if src.get("year") and str(src["year"]) not in venue:
        meta_parts.append(str(src["year"]))
    if src.get("citations") is not None:
        meta_parts.append(f"{cites} cites")
    meta_parts.append(status)
    if src.get("pinned"):
        meta_parts.append("★")

    caption_parts: list[str] = []
    if doi:
        caption_parts.append(f"DOI: {doi}")
    if tags:
        caption_parts.append(f"Tags: {tags}")

    header = HeaderNode(
        badge=f"@{sid}",
        badge_tone="tool",
        meta=" · ".join(meta_parts),
        title=str(src.get("title") or ""),
        subtitle=str(src.get("authors") or "").strip() or None,
        subtitle_tone="title",
        caption="  ·  ".join(caption_parts) if caption_parts else None,
        divider=True,
    )

    lines: list[str] = []
    if src.get("url"):
        lines.append(f"**URL:** [{src['url']}]({src['url']})")
    if src.get("local_path"):
        lines.append(f"**Local file:** `{src['local_path']}`")

    if src.get("abstract"):
        if lines:
            lines.append("")
        lines.extend(["### Abstract", src["abstract"]])
    if src.get("findings"):
        if lines:
            lines.append("")
        lines.extend(["### Key Findings", src["findings"]])
    if src.get("notes"):
        if lines:
            lines.append("")
        lines.extend(["### Notes", src["notes"]])

    if lines:
        lines.append("")
    lines.append(f"### Attributed Claims & Spans ({len(spans)})")
    if not spans:
        lines.append("*No spans attributed to this source yet.*")
    else:
        for sp in spans:
            sp_id = str(sp["id"])
            sp_status = str(sp.get("verification_status") or "unverified")
            loc = f" · _{sp['location']}_" if sp.get("location") else ""
            lines.append(f"- {span_link(sp_id)} (`{sp_status}`){loc}: {sp.get('claim', '')}")
            if detailed:
                quote_lines = "\n".join(f"  > {ln}" for ln in str(sp.get("quote") or "").splitlines())
                if quote_lines:
                    lines.append(quote_lines)
                if sp.get("mode") == "exact_file":
                    sha = str(sp.get("file_sha256") or "")[:16]
                    lines.append(
                        f"  - Exact file: `{sp.get('file_path')}` "
                        f"L{sp.get('line_start')}-L{sp.get('line_end')} "
                        f"(bytes `{sp.get('byte_start')}..{sp.get('byte_end')}`, sha256 `{sha}…`, "
                        f"buffer `{span_buffer_id(sp_id)}`)"
                    )

    if notes:
        lines.extend(["", f"### Linked Notes ({len(notes)})"])
        for nt in notes:
            lines.append(f"- {note_link(str(nt['id']))} — {nt.get('title', '')}")

    bib_entry = format_bibtex_entry(src)
    if detailed:
        lines.extend(["", "### BibTeX", "```bibtex", bib_entry, "```"])

    row_actions: tuple[ActionBarItem, ...] = (
        ActionBarItem(
            id=f"insert_{sid}",
            label="insert link",
            action=Action.insert_text(source_link(sid)),
        ),
        ActionBarItem(
            id=f"copy_bib_{sid}",
            label="copy BibTeX",
            action=Action.copy_text(bib_entry, label=f"BibTeX ({sid})"),
        ),
        ActionBarItem(
            id=f"pin_{sid}",
            label="unpin" if src.get("pinned") else "pin",
            action=Action.emit_event("toggle_pin", payload={"item_id": sid}),
        ),
        ActionBarItem(
            id=f"verify_{sid}",
            label="verify",
            action=Action.emit_event("cycle_verify", payload={"item_id": sid}),
        ),
    )

    return VStackNode(
        scroll=True,
        children=(
            header,
            MarkdownNode(content="\n".join(lines), scroll=True),
            ActionBarNode(items=row_actions),
        ),
    )


def _claim_detail_node(
    durable: ScienceWorkbenchState,
    sp: dict[str, Any],
    *,
    detailed: bool = False,
) -> VStackNode:
    sp_id = str(sp["id"])
    sid = str(sp.get("source_id") or "")
    src = durable.sources.get(sid)
    src_title = str(src.get("title") or "") if src else ""
    status = str(sp.get("verification_status") or "unverified")
    status_tone = _claim_status_tone(status)
    mode = str(sp.get("mode") or "passage")
    loc = str(sp.get("location") or "").strip()

    meta = f"{status.upper()} · {loc}" if loc else status.upper()
    subtitle = f"Source: @{sid} — {src_title}" if src_title else (f"Source: @{sid}" if sid else None)

    header = HeaderNode(
        badge=f"@{sp_id}",
        badge_tone=status_tone,
        meta=meta,
        title=str(sp.get("claim") or ""),
        subtitle=subtitle,
        subtitle_tone="title",
        divider=True,
    )

    lines: list[str] = [
        f"**Source:** {source_link(sid)}" + (f" — {src_title}" if src_title else ""),
        f"**Mode:** `{mode}`" + (f" · **Location:** {loc}" if loc else ""),
        "",
        "### Verbatim Span",
    ]
    quote_block = "\n".join(f"> {ln}" for ln in str(sp.get("quote") or "").splitlines())
    lines.append(quote_block or "> *(empty)*")

    if mode == "exact_file":
        lines.extend(
            [
                "",
                "### File Provenance",
                f"- **Path:** `{sp.get('file_path')}`",
                f"- **Lines:** `L{sp.get('line_start')}-L{sp.get('line_end')}`",
                f"- **Bytes:** `{sp.get('byte_start')}..{sp.get('byte_end')}`",
                f"- **SHA-256:** `{sp.get('file_sha256')}`",
                f"- **Readonly Buffer:** `{span_buffer_id(sp_id)}`",
            ]
        )

    if sp.get("verifier_notes"):
        lines.extend(["", "### Verifier Notes", str(sp["verifier_notes"])])

    action_items: list[ActionBarItem] = [
        ActionBarItem(
            id=f"insert_{sp_id}",
            label="insert link",
            action=Action.insert_text(span_link(sp_id)),
        ),
    ]
    if src is not None:
        action_items.append(
            ActionBarItem(
                id=f"copy_bib_{sp_id}",
                label="copy BibTeX",
                action=Action.copy_text(format_bibtex_entry(src), label=f"BibTeX ({sid})"),
            )
        )
    action_items.extend(
        [
            ActionBarItem(
                id=f"support_{sp_id}",
                label="mark supported",
                action=Action.emit_event("mark_supported", payload={"item_id": sp_id, "span_id": sp_id}),
            ),
            ActionBarItem(
                id=f"dispute_{sp_id}",
                label="mark disputed",
                action=Action.emit_event("mark_disputed", payload={"item_id": sp_id, "span_id": sp_id}),
            ),
        ]
    )
    if detailed:
        action_items.append(
            ActionBarItem(
                id=f"queue_verify_{sp_id}",
                label="queue verification",
                action=Action.emit_event("queue_verify", payload={"item_id": sp_id, "span_id": sp_id}),
            )
        )

    return VStackNode(
        scroll=True,
        children=(
            header,
            MarkdownNode(content="\n".join(lines), scroll=True),
            ActionBarNode(items=tuple(action_items)),
        ),
    )


def _note_detail_node(durable: ScienceWorkbenchState, nt: dict[str, Any]) -> VStackNode:
    nid = str(nt["id"])
    source_ids = list(nt.get("source_ids") or ())
    srcs = ", ".join(source_ids) if source_ids else "none"
    links = ", ".join(source_link(sid) for sid in source_ids if sid in durable.sources) or "*None*"

    header = HeaderNode(
        badge=f"@{nid}",
        badge_tone="accent",
        meta=f"Linked: {srcs}",
        title=str(nt.get("title") or ""),
        divider=True,
    )

    lines = [
        f"**Linked Sources:** {links}",
        f"**Created:** `{nt.get('created_at', '')}`",
        "",
        str(nt.get("body") or ""),
    ]
    return VStackNode(
        scroll=True,
        children=(
            header,
            MarkdownNode(content="\n".join(lines), scroll=True),
            ActionBarNode(
                items=(
                    ActionBarItem(
                        id=f"insert_{nid}",
                        label="insert link",
                        action=Action.insert_text(note_link(nid)),
                    ),
                )
            ),
        ),
    )


def _build_sources_rows(
    durable: ScienceWorkbenchState,
    sources: Sequence[dict[str, Any]],
    *,
    detailed: bool,
) -> tuple[TableRow, ...]:
    rows: list[TableRow] = []
    for src in sources:
        sid = str(src["id"])
        status = str(src.get("status") or "unverified")
        span_count = len(spans_for_source(durable, sid))
        cells: dict[str, Any] = {
            "id": sid,
            "year": "" if src.get("year") is None else str(src["year"]),
            "author": _short_author(str(src.get("authors") or "")),
            "title": str(src.get("title") or ""),
            "venue": str(src.get("venue") or "—"),
            "spans": str(span_count),
            "status": status,
        }
        if detailed:
            cells["cites"] = "—" if src.get("citations") is None else str(src["citations"])
            cells["tags"] = ", ".join(src.get("tags") or ())
        rows.append(
            TableRow(
                id=sid,
                cells=cells,
                marker="★" if src.get("pinned") else None,
                marker_tone="warn" if src.get("pinned") else None,
                cell_tones={"status": _source_status_tone(status)},
                meta={
                    "bibtex": format_bibtex_entry(src),
                    "link": source_link(sid),
                    "full_uri": internal_panel_uri(PANEL_CATALOG_ID, tab_id="all", item_id=sid),
                },
                detail=_source_detail_node(durable, src, detailed=detailed),
                on_activate=Action.insert_text(source_link(sid)),
            )
        )
    return tuple(rows)


def _build_claims_rows(
    durable: ScienceWorkbenchState,
    *,
    detailed: bool,
) -> tuple[TableRow, ...]:
    rows: list[TableRow] = []
    for sp in durable.spans.values():
        sp_id = str(sp["id"])
        sid = str(sp.get("source_id") or "")
        linked_src = durable.sources.get(sid)
        status = str(sp.get("verification_status") or "unverified")
        marker, marker_tone = _claim_marker(status)
        loc = str(sp.get("location") or "")
        if not loc and sp.get("line_start") is not None:
            loc = f"L{sp['line_start']}-L{sp.get('line_end')}"
        cells = {
            "id": sp_id,
            "source": sid,
            "status": status,
            "claim": _truncate(str(sp.get("claim") or ""), 96),
            "location": loc or "—",
        }
        if detailed:
            cells["mode"] = str(sp.get("mode") or "passage")
        rows.append(
            TableRow(
                id=sp_id,
                cells=cells,
                marker=marker,
                marker_tone=marker_tone,
                cell_tones={"status": _claim_status_tone(status)},
                meta={
                    "link": span_link(sp_id),
                    "bibtex": format_bibtex_entry(linked_src) if linked_src is not None else "",
                    "full_uri": internal_panel_uri(PANEL_CATALOG_ID, tab_id="claims", item_id=sp_id),
                },
                detail=_claim_detail_node(durable, sp, detailed=detailed),
                on_activate=Action.insert_text(span_link(sp_id)),
            )
        )
    return tuple(rows)


def _build_notes_rows(durable: ScienceWorkbenchState) -> tuple[TableRow, ...]:
    rows: list[TableRow] = []
    for nt in durable.notes.values():
        nid = str(nt["id"])
        linked_ids = [sid for sid in (nt.get("source_ids") or ()) if sid in durable.sources]
        sids = ", ".join(nt.get("source_ids") or ()) or "—"
        full_uri = (
            internal_panel_uri(PANEL_CATALOG_ID, tab_id="all", item_id=linked_ids[0])
            if linked_ids
            else internal_panel_uri(PANEL_CATALOG_ID, tab_id="all")
        )
        rows.append(
            TableRow(
                id=nid,
                cells={
                    "id": nid,
                    "title": str(nt.get("title") or ""),
                    "sources": sids,
                },
                meta={"link": note_link(nid), "full_uri": full_uri},
                detail=_note_detail_node(durable, nt),
                on_activate=Action.insert_text(note_link(nid)),
            )
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Panel 1: science.sources (Docked Bottom Split)
# ---------------------------------------------------------------------------


def build_sources_panel(
    durable: ScienceWorkbenchState,
    *,
    focus_on_open: bool = False,
) -> PanelSpec:
    """Build the docked ``bottom_split`` Science Workbench panel (``science.sources``)."""
    all_sources = list(durable.sources.values())
    sources_table = TableNode(
        id="sources_table",
        columns=(
            TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
            TableColumn(id="year", label="Year", width=6, align="right", sortable=True, sort_type="number", tone="muted"),
            TableColumn(id="author", label="Author", width=16, sortable=True, sort_type="text", tone="title"),
            TableColumn(id="title", label="Title", flex=1, sortable=True, sort_type="text", tone="text"),
            TableColumn(id="venue", label="Venue", width=14, sortable=True, sort_type="text", tone="muted"),
            TableColumn(id="spans", label="Spans", width=6, align="right", sortable=True, sort_type="number", tone="info"),
            TableColumn(id="status", label="Status", width=10, sortable=True, sort_type="text"),
        ),
        rows=_build_sources_rows(durable, all_sources, detailed=False),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter sources...",
        sort_mode="local",
        default_sort=TableSort(column="year", direction="desc"),
        selectable="single",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    claims_table = TableNode(
        id="claims_table",
        columns=(
            TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
            TableColumn(id="source", label="Source", width=8, sortable=True, sort_type="text", tone="title"),
            TableColumn(id="status", label="Status", width=10, sortable=True, sort_type="text"),
            TableColumn(id="claim", label="Claim", flex=1, sortable=True, sort_type="text", tone="text"),
            TableColumn(id="location", label="Location", width=18, sortable=True, sort_type="text", tone="muted"),
        ),
        rows=_build_claims_rows(durable, detailed=False),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter claims & spans...",
        sort_mode="local",
        selectable="single",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    notes_table = TableNode(
        id="notes_table",
        columns=(
            TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
            TableColumn(id="title", label="Title", flex=1, sortable=True, sort_type="text", tone="text"),
            TableColumn(id="sources", label="Sources", width=18, sortable=True, sort_type="text", tone="title"),
        ),
        rows=_build_notes_rows(durable),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter notes...",
        sort_mode="local",
        selectable="single",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    root = TabsNode(
        id="workbench_tabs",
        active_tab=durable.active_sources_tab or "sources",
        tabs=(
            TabSpec(
                id="sources",
                label=f"Sources ({len(all_sources)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=62,
                    first=sources_table,
                    second=SelectedDetailNode(
                        source_id="sources_table",
                        empty_markdown="*No sources yet. Register papers with `register_source` or run `/sources demo`.*",
                    ),
                ),
            ),
            TabSpec(
                id="claims",
                label=f"Claims & Spans ({len(durable.spans)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=58,
                    first=claims_table,
                    second=SelectedDetailNode(
                        source_id="claims_table",
                        empty_markdown="*No attributed spans yet. Ground claims with `attribute_span`.*",
                    ),
                ),
            ),
            TabSpec(
                id="notes",
                label=f"Notes ({len(durable.notes)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=50,
                    first=notes_table,
                    second=SelectedDetailNode(
                        source_id="notes_table",
                        empty_markdown="*No research notes yet. Synthesize findings with `add_research_note`.*",
                    ),
                ),
            ),
        ),
    )

    return PanelSpec(
        panel_id=PANEL_SOURCES_ID,
        plugin_id=PLUGIN_ID,
        surface="bottom_split",
        title="Science Workbench",
        root=root,
        size=PanelSize(unit="percent", value=34),
        badge=str(len(all_sources)),
        collapsed_summary=_collapsed_summary(durable),
        focus_on_open=focus_on_open,
        accent_tone="accent",
        actions=(
            ActionBarItem(
                id="insert_link",
                label="insert link",
                key="a",
                action=Action.insert_text("{{meta.link}}"),
            ),
            ActionBarItem(
                id="copy_bibtex",
                label="copy bibtex",
                key="y",
                action=Action.copy_text("{{meta.bibtex}}", label="BibTeX"),
            ),
            ActionBarItem(
                id="full_view",
                label="full view",
                key="f",
                action=Action.open_url("{{meta.full_uri|azo://panel/science.catalog}}"),
            ),
            ActionBarItem(
                id="verify",
                label="verify",
                key="v",
                action=Action.emit_event("cycle_verify"),
            ),
            ActionBarItem(
                id="pin",
                label="pin",
                key="p",
                action=Action.emit_event("toggle_pin"),
            ),
        ),
        opened_seq=durable.opened_seq,
    )


# ---------------------------------------------------------------------------
# Panel 2: science.catalog (Maximized Fullscreen View)
# ---------------------------------------------------------------------------


def _catalog_columns() -> tuple[TableColumn, ...]:
    return (
        TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
        TableColumn(id="year", label="Year", width=6, align="right", sortable=True, sort_type="number", tone="muted"),
        TableColumn(id="author", label="Author", width=16, sortable=True, sort_type="text", tone="title"),
        TableColumn(id="title", label="Title", flex=1, sortable=True, sort_type="text", tone="text"),
        TableColumn(id="venue", label="Venue", width=14, sortable=True, sort_type="text", tone="muted"),
        TableColumn(id="cites", label="Cites", width=6, align="right", sortable=True, sort_type="number", tone="info"),
        TableColumn(id="spans", label="Spans", width=6, align="right", sortable=True, sort_type="number", tone="info"),
        TableColumn(id="status", label="Status", width=10, sortable=True, sort_type="text"),
        TableColumn(id="tags", label="Tags", width=20, sortable=True, sort_type="text", tone="muted"),
    )


def build_catalog_panel(
    durable: ScienceWorkbenchState,
    *,
    focus_on_open: bool = True,
) -> PanelSpec:
    """Build the maximized ``fullscreen`` catalog panel (``science.catalog``)."""
    all_sources = list(durable.sources.values())
    pinned_sources = [s for s in all_sources if s.get("pinned")]

    catalog_table = TableNode(
        id="catalog_table",
        columns=_catalog_columns(),
        rows=_build_sources_rows(durable, all_sources, detailed=True),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter all sources...",
        sort_mode="local",
        default_sort=TableSort(column="year", direction="desc"),
        selectable="multi",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    pinned_table = TableNode(
        id="pinned_table",
        columns=_catalog_columns(),
        rows=_build_sources_rows(durable, pinned_sources, detailed=True),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter pinned sources...",
        sort_mode="local",
        default_sort=TableSort(column="year", direction="desc"),
        selectable="multi",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    catalog_claims_table = TableNode(
        id="catalog_claims_table",
        columns=(
            TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
            TableColumn(id="source", label="Source", width=8, sortable=True, sort_type="text", tone="title"),
            TableColumn(id="mode", label="Mode", width=10, sortable=True, sort_type="text", tone="muted"),
            TableColumn(id="status", label="Status", width=10, sortable=True, sort_type="text"),
            TableColumn(id="claim", label="Claim", flex=1, sortable=True, sort_type="text", tone="text"),
            TableColumn(id="location", label="Location", width=18, sortable=True, sort_type="text", tone="muted"),
        ),
        rows=_build_claims_rows(durable, detailed=True),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter claims & provenance...",
        sort_mode="local",
        selectable="multi",
        on_activate=Action.insert_text("{{meta.link}}"),
    )

    bib_doc = format_bibtex_document(all_sources)
    bib_md = (
        "### Generated BibTeX Catalog\n\n"
        "Press `[y]` to copy all BibTeX entries to clipboard, or run `/sources export [path]` to save to disk.\n\n"
        "```bibtex\n"
        + bib_doc.rstrip("\n")
        + "\n```"
    )

    root = TabsNode(
        id="catalog_tabs",
        active_tab=durable.active_catalog_tab or "all",
        tabs=(
            TabSpec(
                id="all",
                label=f"All Sources ({len(all_sources)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=56,
                    first=catalog_table,
                    second=SelectedDetailNode(
                        source_id="catalog_table",
                        empty_markdown="*Select one or more sources (Space to multi-select) to inspect details & BibTeX.*",
                    ),
                ),
            ),
            TabSpec(
                id="pinned",
                label=f"Pinned ({len(pinned_sources)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=56,
                    first=pinned_table,
                    second=SelectedDetailNode(
                        source_id="pinned_table",
                        empty_markdown="*No pinned sources yet. Press `[p]` on any source to pin it.*",
                    ),
                ),
            ),
            TabSpec(
                id="claims",
                label=f"Claims & Provenance ({len(durable.spans)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=54,
                    first=catalog_claims_table,
                    second=SelectedDetailNode(
                        source_id="catalog_claims_table",
                        empty_markdown="*No attributed claims yet. Use `attribute_span` to link verbatim spans.*",
                    ),
                ),
            ),
            TabSpec(
                id="bibtex",
                label="BibTeX",
                body=MarkdownNode(content=bib_md, scroll=True),
            ),
        ),
    )

    return PanelSpec(
        panel_id=PANEL_CATALOG_ID,
        plugin_id=PLUGIN_ID,
        surface="fullscreen",
        title="Science Catalog",
        root=root,
        badge=str(len(all_sources)),
        collapsed_summary=_collapsed_summary(durable),
        focus_on_open=focus_on_open,
        accent_tone="accent",
        actions=(
            ActionBarItem(
                id="insert_link",
                label="insert link",
                key="a",
                action=Action.insert_text("{{meta.link}}"),
            ),
            ActionBarItem(
                id="copy_bib",
                label="copy bibtex",
                key="y",
                action=Action.emit_event("copy_bib"),
            ),
            ActionBarItem(
                id="verify",
                label="verify",
                key="v",
                action=Action.emit_event("mark_supported"),
            ),
            ActionBarItem(
                id="dispute",
                label="dispute",
                key="d",
                action=Action.emit_event("mark_disputed"),
            ),
            ActionBarItem(
                id="pin",
                label="pin",
                key="p",
                action=Action.emit_event("toggle_pin"),
            ),
        ),
        opened_seq=durable.opened_seq,
    )


# ---------------------------------------------------------------------------
# View Publication Helpers
# ---------------------------------------------------------------------------


def publish_active_panels(
    state: State,
    *,
    bump_seq: bool = False,
    focus_sources: bool = False,
    focus_catalog: bool = True,
) -> None:
    """Publish whichever science panel(s) match ``durable.active_view``."""
    durable = workbench_state(state)
    if bump_seq:
        next_opened_seq(durable)

    if durable.active_view == "split":
        publish_panel(
            state,
            build_sources_panel(
                durable,
                focus_on_open=focus_sources,
            ),
        )
    elif durable.active_view == "full":
        if durable.last_docked_view == "split":
            publish_panel(
                state,
                build_sources_panel(
                    durable,
                    focus_on_open=False,
                ),
            )
        publish_panel(
            state,
            build_catalog_panel(
                durable,
                focus_on_open=focus_catalog,
            ),
        )


def hide_all_panels(state: State) -> None:
    """Close both ``science.sources`` and ``science.catalog`` panels."""
    durable = workbench_state(state)
    durable.active_view = "none"
    durable.last_docked_view = "none"
    close_panel(state, PANEL_CATALOG_ID)
    close_panel(state, PANEL_SOURCES_ID)
