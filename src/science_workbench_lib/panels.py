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

from science_workbench_lib.citation_renderer import expand_science_citations
from science_workbench_lib.state import (
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    PLUGIN_ID,
    ScienceWorkbenchState,
    effective_corpus_key,
    format_bibtex_document,
    format_bibtex_entry,
    is_ephemeral_temp_path,
    next_opened_seq,
    note_link,
    notes_for_source,
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
    source_link,
    span_buffer_id,
    span_link,
    spans_for_source,
    workbench_state,
    workbench_stats,
)


def _verify_status_tone(status: str) -> str:
    norm = str(status or "unverified").lower()
    if norm == "verified":
        return "ok"
    if norm in ("verifying", "partial"):
        return "warn"
    if norm in ("conflict", "failed", "unverifiable"):
        return "error"
    return "muted"


def _access_tier_label(tier: str) -> tuple[str, str]:
    norm = str(tier or "none").lower()
    if norm == "full_text":
        return ("full", "ok")
    if norm == "abstract_only":
        return ("abs", "warn")
    return ("—", "muted")


def _claim_status_tone(status: str) -> str:
    norm = str(status or "unverified").lower()
    if norm == "supported":
        return "ok"
    if norm in ("disputed", "stale"):
        return "error"
    return "warn"


def _claim_marker(status: str) -> tuple[str, str]:
    norm = str(status or "unverified").lower()
    if norm == "supported":
        return ("✓", "ok")
    if norm == "disputed":
        return ("✗", "error")
    if norm == "stale":
        return ("!", "error")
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


def _header_badge_summary(durable: ScienceWorkbenchState) -> str:
    """Compact live progress stats shown in the panel top bar both when open and minimized."""
    st = workbench_stats(durable)
    total = int(st["sources"])
    if total == 0:
        return "0 sources"
    bits = [
        f"{st['verified_sources']}/{total} verified",
        f"{st['fulltext_sources']} full text",
    ]
    if st["stale_spans"]:
        bits.append(f"{st['stale_spans']} stale")
    active_workers = sum(
        1
        for j in durable.active_jobs.values()
        if j.get("job_type") != "interactive_reader"
        and j.get("status") in {"spawning", "running", "cancelling"}
    )
    if active_workers:
        bits.append(f"{active_workers} active")
    return " · ".join(bits)


def _collapsed_summary(durable: ScienceWorkbenchState) -> str:
    """Secondary counts shown next to the header badge when the bottom drawer is minimized."""
    st = workbench_stats(durable)
    bits = [
        f"{st['spans']} span{'s' if st['spans'] != 1 else ''}",
        f"{st['notes']} note{'s' if st['notes'] != 1 else ''}",
    ]
    return " · ".join(bits)


def _link_citations(durable: ScienceWorkbenchState, text: str) -> str:
    return expand_science_citations(
        str(text or ""),
        source_ids=durable.sources.keys(),
        span_ids=durable.spans.keys(),
        note_ids=durable.notes.keys(),
    )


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
    vstatus = str(src.get("verification_status") or "unverified")
    access = str(src.get("access_tier") or "none")
    doi = str(src.get("doi") or "").strip()
    tags = ", ".join(src.get("tags") or ())

    meta_parts: list[str] = [venue]
    if src.get("year") and str(src["year"]) not in venue:
        meta_parts.append(str(src["year"]))
    if src.get("citations") is not None:
        meta_parts.append(f"{cites} cites")
    meta_parts.append(vstatus)
    access_display = {
        "full_text": "full text",
        "abstract_only": "abstract only",
    }.get(access, access)
    meta_parts.append(access_display)
    if src.get("pinned"):
        meta_parts.append("★")

    caption_parts: list[str] = []
    if doi:
        caption_parts.append(f"DOI: {doi}")
    if tags:
        caption_parts.append(f"Tags: {tags}")

    raw_authors = src.get("authors")
    if isinstance(raw_authors, (list, tuple)):
        authors_text = ", ".join(str(a).strip() for a in raw_authors if str(a).strip())
    else:
        authors_text = str(raw_authors or "").strip()

    header = HeaderNode(
        badge=f"@{sid}",
        badge_tone=_verify_status_tone(vstatus),
        meta=" · ".join(meta_parts),
        title=str(src.get("title") or ""),
        subtitle=authors_text or None,
        subtitle_tone="title",
        caption="  ·  ".join(caption_parts) if caption_parts else None,
        divider=True,
    )

    # Human-first section order:
    # 1. Reading & synthesis content (URL, Abstract, Key Findings, Spans, Linked Notes, Notes)
    # 2. Audit & internal plumbing below a divider (Verification Provenance, Reader Runs, Tracked Buffers, BibTeX)
    lines: list[str] = []
    if src.get("url"):
        lines.append(f"**URL:** [{src['url']}]({src['url']})")

    if src.get("abstract"):
        if lines:
            lines.append("")
        lines.extend(["### Abstract", str(src["abstract"])])
    if src.get("findings"):
        if lines:
            lines.append("")
        lines.extend(["### Key Findings", _link_citations(durable, str(src["findings"]))])

    if spans:
        if lines:
            lines.append("")
        lines.append(f"### Attributed Claims & Spans ({len(spans)})")
        for sp in spans:
            sp_id = str(sp["id"])
            sp_status = str(sp.get("verification_status") or "unverified")
            loc = f" · _{sp['location']}_" if sp.get("location") else ""
            lines.append(f"- {span_link(sp_id)} (`{sp_status}`){loc}: {sp.get('claim', '')}")
            if sp_status == "stale" and sp.get("stale_reason"):
                lines.append(f"  - *Stale:* {sp['stale_reason']}")
            elif detailed and sp.get("quote"):
                quote_lines = "\n".join(f"  > {ln}" for ln in str(sp.get("quote") or "").splitlines())
                if quote_lines:
                    lines.append(quote_lines)

    if notes:
        if lines:
            lines.append("")
        lines.append(f"### Linked Notes ({len(notes)})")
        for nt in notes:
            lines.append(f"- {note_link(str(nt['id']))} — {nt.get('title', '')}")

    if src.get("notes"):
        if lines:
            lines.append("")
        lines.extend(["### Notes", _link_citations(durable, str(src["notes"]))])

    # Audit, verification provenance, reader history, and tracked buffers at the bottom
    audit_lines: list[str] = []
    if src.get("verification_summary") or src.get("verification_sources") or src.get("verification_log"):
        audit_lines.append("### Verification Provenance")
        if src.get("verification_summary"):
            audit_lines.append(str(src["verification_summary"]))
        vsources = src.get("verification_sources") or []
        if vsources:
            audit_lines.append(
                "**Independent sources checked:** "
                + ", ".join(f"[{u}]({u})" if str(u).startswith("http") else f"`{u}`" for u in vsources)
            )
        vlog = src.get("verification_log") or []
        if vlog:
            for entry in reversed(vlog):
                ts = str(entry.get("timestamp") or "")
                actor = str(entry.get("actor") or "")
                st = str(entry.get("status") or "")
                reason = str(entry.get("reason") or "")
                audit_lines.append(f"- `{ts}` · `{st}` ({actor})" + (f": {reason}" if reason else ""))

    rlog = src.get("reader_log") or []
    if rlog:
        if audit_lines:
            audit_lines.append("")
        audit_lines.append(f"### Reader Runs ({len(rlog)})")
        for entry in reversed(rlog):
            ts = str(entry.get("timestamp") or "")
            st = str(entry.get("status") or "")
            jid = str(entry.get("job_id") or "")
            buf_id = str(entry.get("buffer_id") or "")
            summary = str(entry.get("summary") or entry.get("error") or "")
            parts = [f"`{ts}`" if ts else "", f"`{st}`" if st else "", f"`{jid}`" if jid else ""]
            head = " · ".join(p for p in parts if p)
            if buf_id:
                head += f" · buffer `{buf_id}`"
            audit_lines.append(f"- {head}" + (f": {summary}" if summary else ""))

    buf_lines: list[str] = []
    if src.get("fulltext_sha256"):
        fmt = f" ({src['source_format']})" if src.get("source_format") else ""
        buf_lines.append(
            f"- **Full text:** `{ref_fulltext_buffer_id(sid)}`{fmt} — "
            f"{int(src.get('fulltext_chars') or 0):,} chars, {int(src.get('fulltext_lines') or 0):,} lines"
        )
    if src.get("abstract_sha256") or src.get("abstract"):
        buf_lines.append(
            f"- **Abstract:** `{ref_abstract_buffer_id(sid)}` — "
            f"{int(src.get('abstract_chars') or len(str(src.get('abstract') or ''))):,} chars"
        )
    if src.get("local_path") and not is_ephemeral_temp_path(str(src["local_path"])):
        buf_lines.append(f"- **Local file:** `{src['local_path']}`")
    if buf_lines:
        if audit_lines:
            audit_lines.append("")
        audit_lines.append("### Tracked Text Buffers")
        audit_lines.extend(buf_lines)

    if detailed:
        if audit_lines:
            audit_lines.append("")
        audit_lines.extend(["### BibTeX", "```bibtex", format_bibtex_entry(src), "```"])

    if audit_lines:
        if lines:
            lines.extend(["", "---", ""])
        lines.extend(audit_lines)

    row_actions: tuple[ActionBarItem, ...] = (
        ActionBarItem(
            id=f"ask_{sid}",
            label="ask paper",
            action=Action.emit_event("ask_interactive", payload={"item_id": sid}),
        ),
        ActionBarItem(
            id=f"verify_{sid}",
            label="verify",
            action=Action.emit_event("verify_source", payload={"item_id": sid}),
        ),
        ActionBarItem(
            id=f"insert_{sid}",
            label="insert cite",
            action=Action.insert_text(f"[{sid}]"),
        ),
        ActionBarItem(
            id=f"copy_bib_{sid}",
            label="copy BibTeX",
            action=Action.emit_event("copy_bib", payload={"item_id": sid}),
        ),
        ActionBarItem(
            id=f"pin_{sid}",
            label="unpin" if src.get("pinned") else "pin",
            action=Action.emit_event("toggle_pin", payload={"item_id": sid}),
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
    mode = str(sp.get("mode") or "regex_buffer")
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
    ]

    if status == "stale":
        lines.extend(
            [
                "",
                "### Stale Span (Out-of-Date Quote Cleared)",
                str(sp.get("stale_reason") or "Regex anchor no longer matches updated tracked buffer."),
            ]
        )
    else:
        lines.extend(["", "### Verbatim Span"])
        quote_block = "\n".join(f"> {ln}" for ln in str(sp.get("quote") or "").splitlines())
        lines.append(quote_block or "> *(empty)*")

    if sp.get("verifier_notes"):
        lines.extend(["", "### Verifier Notes", _link_citations(durable, str(sp["verifier_notes"]))])

    if mode == "regex_buffer":
        tbuf = str(sp.get("target_buffer") or "fulltext")
        lines.extend(
            [
                "",
                "---",
                "",
                "### Regex Anchor Provenance",
                f"- **Buffer:** `{ref_fulltext_buffer_id(sid) if tbuf == 'fulltext' else ref_abstract_buffer_id(sid)}`",
                f"- **Start regex:** `{sp.get('start_regex', '')}`",
                f"- **End regex:** `{sp.get('end_regex', '')}`",
            ]
        )
        if sp.get("line_start") is not None:
            lines.append(f"- **Lines:** `L{sp.get('line_start')}-L{sp.get('line_end')}`")
        if status != "stale":
            lines.append(f"- **Span buffer:** `{span_buffer_id(sp_id)}`")
    elif mode == "exact_file":
        lines.extend(
            [
                "",
                "---",
                "",
                "### File Provenance",
                f"- **Path:** `{sp.get('file_path')}`",
                f"- **Lines:** `L{sp.get('line_start')}-L{sp.get('line_end')}`",
                f"- **Readonly Buffer:** `{span_buffer_id(sp_id)}`",
            ]
        )

    action_items: list[ActionBarItem] = [
        ActionBarItem(
            id=f"insert_{sp_id}",
            label="insert cite",
            action=Action.insert_text(f"[{sp_id}]"),
        ),
    ]
    if src is not None:
        action_items.append(
            ActionBarItem(
                id=f"copy_bib_{sp_id}",
                label="copy BibTeX",
                action=Action.emit_event("copy_bib", payload={"item_id": sp_id}),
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
    links = ", ".join(source_link(sid) for sid in source_ids if sid in durable.sources) or "*None*"
    created = str(nt.get("created_at") or "").strip()
    meta_parts = [f"{len(source_ids)} linked source{'s' if len(source_ids) != 1 else ''}"]
    if created:
        meta_parts.append(created)

    header = HeaderNode(
        badge=f"@{nid}",
        badge_tone="accent",
        meta=" · ".join(meta_parts),
        title=str(nt.get("title") or ""),
        divider=True,
    )

    lines = [
        f"**Linked Sources:** {links}",
        f"**Created:** `{nt.get('created_at', '')}`",
        "",
        _link_citations(durable, str(nt.get("body") or "")),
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
                        label="insert cite",
                        action=Action.insert_text(f"[{nid}]"),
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
        vstatus = str(src.get("verification_status") or "unverified")
        access = str(src.get("access_tier") or "none")
        access_label, access_tone = _access_tier_label(access)
        span_count = len(spans_for_source(durable, sid))
        cells: dict[str, Any] = {
            "id": sid,
            "year": "" if src.get("year") is None else str(src["year"]),
            "author": _short_author(str(src.get("authors") or "")),
            "title": str(src.get("title") or ""),
            "venue": str(src.get("venue") or "—"),
            "spans": str(span_count),
            "access": access_label,
            "verify": vstatus,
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
                cell_tones={
                    "verify": _verify_status_tone(vstatus),
                    "access": access_tone,
                },
                meta={
                    "cite": f"[{sid}]",
                    "link": source_link(sid),
                    "full_uri": internal_panel_uri(PANEL_CATALOG_ID, tab_id="all", item_id=sid),
                },
                detail=_source_detail_node(durable, src, detailed=detailed),
                on_activate=Action.insert_text(f"[{sid}]"),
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
            cells["mode"] = str(sp.get("target_buffer") or sp.get("mode") or "regex")
        rows.append(
            TableRow(
                id=sp_id,
                cells=cells,
                marker=marker,
                marker_tone=marker_tone,
                cell_tones={"status": _claim_status_tone(status)},
                meta={
                    "cite": f"[{sp_id}]",
                    "link": span_link(sp_id),
                    "full_uri": internal_panel_uri(PANEL_CATALOG_ID, tab_id="claims", item_id=sp_id),
                },
                detail=_claim_detail_node(durable, sp, detailed=detailed),
                on_activate=Action.insert_text(f"[{sp_id}]"),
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
                meta={"cite": f"[{nid}]", "link": note_link(nid), "full_uri": full_uri},
                detail=_note_detail_node(durable, nt),
                on_activate=Action.insert_text(f"[{nid}]"),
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
            TableColumn(id="author", label="Author", width=15, sortable=True, sort_type="text", tone="title"),
            TableColumn(id="title", label="Title", flex=1, sortable=True, sort_type="text", tone="text"),
            TableColumn(id="venue", label="Venue", width=13, sortable=True, sort_type="text", tone="muted"),
            TableColumn(id="spans", label="Spans", width=5, align="right", sortable=True, sort_type="number", tone="info"),
            TableColumn(id="access", label="Text", width=6, sortable=True, sort_type="text"),
            TableColumn(id="verify", label="Verify", width=12, sortable=True, sort_type="text"),
        ),
        rows=_build_sources_rows(durable, all_sources, detailed=False),
        searchable=True,
        filter_mode="local",
        filter_placeholder="filter sources...",
        sort_mode="local",
        default_sort=TableSort(column="year", direction="desc"),
        selectable="single",
        on_activate=Action.insert_text("{{meta.cite}}"),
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
        on_activate=Action.insert_text("{{meta.cite}}"),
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
        on_activate=Action.insert_text("{{meta.cite}}"),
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
                        empty_markdown="*No sources yet. Register papers with `register_source` or import a saved corpus via `/sources corpus import <key>`.*",
                    ),
                ),
            ),
            TabSpec(
                id="claims",
                label=f"Spans ({len(durable.spans)})",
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
        badge=_header_badge_summary(durable),
        collapsed_summary=_collapsed_summary(durable),
        focus_on_open=focus_on_open,
        accent_tone="accent",
        actions=(
            ActionBarItem(
                id="ask",
                label="ask paper",
                key="a",
                action=Action.emit_event("ask_interactive"),
            ),
            ActionBarItem(
                id="verify",
                label="verify",
                key="v",
                action=Action.emit_event("verify_source"),
            ),
            ActionBarItem(
                id="mark_status",
                label="mark",
                key="V",
                action=Action.emit_event("manual_verify"),
            ),
            ActionBarItem(
                id="insert_cite",
                label="insert cite",
                key="i",
                action=Action.insert_text("{{meta.cite}}"),
            ),
            ActionBarItem(
                id="copy_bibtex",
                label="copy bibtex",
                key="y",
                action=Action.emit_event("copy_bib"),
            ),
            ActionBarItem(
                id="full_view",
                label="full view",
                key="f",
                action=Action.open_url("{{meta.full_uri|azo://panel/science.catalog}}"),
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
        TableColumn(id="author", label="Author", width=15, sortable=True, sort_type="text", tone="title"),
        TableColumn(id="title", label="Title", flex=1, sortable=True, sort_type="text", tone="text"),
        TableColumn(id="venue", label="Venue", width=13, sortable=True, sort_type="text", tone="muted"),
        TableColumn(id="cites", label="Cites", width=6, align="right", sortable=True, sort_type="number", tone="info"),
        TableColumn(id="spans", label="Spans", width=5, align="right", sortable=True, sort_type="number", tone="info"),
        TableColumn(id="access", label="Text", width=6, sortable=True, sort_type="text"),
        TableColumn(id="verify", label="Verify", width=12, sortable=True, sort_type="text"),
        TableColumn(id="tags", label="Tags", width=18, sortable=True, sort_type="text", tone="muted"),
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
        on_activate=Action.insert_text("{{meta.cite}}"),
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
        on_activate=Action.insert_text("{{meta.cite}}"),
    )

    catalog_claims_table = TableNode(
        id="catalog_claims_table",
        columns=(
            TableColumn(id="id", label="ID", width=8, sortable=True, sort_type="text", tone="tool", bold=True),
            TableColumn(id="source", label="Source", width=8, sortable=True, sort_type="text", tone="title"),
            TableColumn(id="mode", label="Buffer", width=10, sortable=True, sort_type="text", tone="muted"),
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
        on_activate=Action.insert_text("{{meta.cite}}"),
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
                label=f"All ({len(all_sources)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=56,
                    first=catalog_table,
                    second=SelectedDetailNode(
                        source_id="catalog_table",
                        empty_markdown="*Select a source to inspect provenance, buffers, and BibTeX.*",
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
                label=f"Spans ({len(durable.spans)})",
                body=SplitNode(
                    direction="horizontal",
                    ratio=54,
                    first=catalog_claims_table,
                    second=SelectedDetailNode(
                        source_id="catalog_claims_table",
                        empty_markdown="*No attributed claims yet. Use `attribute_span` to anchor verbatim spans.*",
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

    ckey_suffix = f" ({durable.corpus_key})" if durable.corpus_key else ""
    return PanelSpec(
        panel_id=PANEL_CATALOG_ID,
        plugin_id=PLUGIN_ID,
        surface="fullscreen",
        title=f"Science Catalog{ckey_suffix}",
        root=root,
        badge=_header_badge_summary(durable),
        collapsed_summary=_collapsed_summary(durable),
        focus_on_open=focus_on_open,
        accent_tone="accent",
        actions=(
            ActionBarItem(
                id="ask",
                label="ask paper",
                key="a",
                action=Action.emit_event("ask_interactive"),
            ),
            ActionBarItem(
                id="verify",
                label="verify",
                key="v",
                action=Action.emit_event("verify_source"),
            ),
            ActionBarItem(
                id="mark_status",
                label="mark",
                key="V",
                action=Action.emit_event("manual_verify"),
            ),
            ActionBarItem(
                id="insert_cite",
                label="insert cite",
                key="i",
                action=Action.insert_text("{{meta.cite}}"),
            ),
            ActionBarItem(
                id="copy_bib",
                label="copy bibtex",
                key="y",
                action=Action.emit_event("copy_bib"),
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
    effective_corpus_key(state, durable)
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
