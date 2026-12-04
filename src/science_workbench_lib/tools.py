"""Pure Sans-I/O agent tools for the Science Workbench plugin.

Tool returns are intentionally curated, low-token plain text designed for LLM
context hygiene: mutations confirm only newly allocated IDs, changed fields,
coordinates, and clickable ``azo://`` citation handles—never echoing back full
JSON records the model already passed in its arguments.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Any

from agent_utils.core.events import (
    Event,
    InterruptRequested,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    RunToolCall,
    ToolCallFinished,
)
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import State, ToolCall
from agent_utils.core.tool import Tool
from agent_zoo.durability import session_cwd

from science_workbench_lib.panels import publish_active_panels
from science_workbench_lib.span_driver import (
    MAX_ANCHOR_BYTES,
    ClipScienceSpanRequest,
    ScienceClipError,
)
from science_workbench_lib.state import (
    SPAN_BUFFER_PREFIX,
    ScienceWorkbenchState,
    bind_span_namespace,
    create_note_record,
    create_source_record,
    create_span_record,
    encode_json,
    normalize_tags,
    note_link,
    notes_for_source,
    source_link,
    span_buffer_id,
    span_link,
    spans_for_source,
    validate_claim_status,
    validate_source_status,
    workbench_runtime,
    workbench_state,
)

CORE_METADATA_FIELDS: tuple[str, ...] = ("authors", "year", "venue", "doi", "abstract")


def _norm_title(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _norm_doi(text: str) -> str:
    raw = str(text or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw


def _short_author(authors: str) -> str:
    parts = [p.strip() for p in str(authors or "").split(",") if p.strip()]
    if not parts:
        return "Unknown"
    first = parts[0].split()[-1] if parts[0].split() else parts[0]
    return f"{first} et al." if len(parts) > 1 else first


def _missing_core_fields(src: dict[str, Any]) -> list[str]:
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


def _complete_tc_text(
    tc: ToolCall,
    text: str,
    ts: float,
    emit: EmitFn,
    *,
    error: bool = False,
) -> None:
    tc.waiting_op = None
    tc._owner = None
    tc.result = text
    tc.error = error
    tc.finished_at = ts
    emit(ToolCallFinished(tc))


class RegisterSource(Tool):
    """Register a paper, URL, dataset, or local document and receive a stable source ID."""

    name = "register_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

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
        status: str = "unverified",
        pinned: bool = False,
        citations: int | None = None,
        notes: str = "",
    ) -> str:
        """Register a research source in the Science Workbench to obtain a stable ID (e.g. ``src_01``).

        Partial metadata is fine during initial search; enrich later with ``update_source``.
        If a source with the same DOI or title is already registered, returns the existing ID.

        Args:
            title: Title of the paper, document, dataset, or web resource.
            authors: Comma-separated author list.
            year: Publication year, if known.
            venue: Journal, conference, preprint server, or publisher.
            url: Canonical URL for the source.
            doi: Digital Object Identifier (DOI), if available.
            local_path: Local workspace file path corresponding to this source, if any.
            abstract: Short abstract or overview of the source.
            findings: Key empirical or theoretical findings.
            tags: Optional topic tags for filtering.
            status: Review status: ``unverified``, ``reading``, ``verified``, or ``conflict``.
            pinned: Whether to pin this source for quick access.
            citations: Optional citation count.
            notes: Additional researcher notes on this source.
        """
        durable = workbench_state(state)
        existing = _find_duplicate_source(durable, title=title, doi=doi)
        if existing is not None:
            eid = str(existing["id"])
            return (
                f"Already registered as {eid} ({existing.get('status', 'unverified')}) — "
                f"cite as {source_link(eid)}. Use update_source({eid!r}, ...) to enrich metadata."
            )

        try:
            record = create_source_record(
                durable,
                title=title,
                authors=authors,
                year=year,
                venue=venue,
                url=url,
                doi=doi,
                local_path=local_path,
                abstract=abstract,
                findings=findings,
                tags=tags,
                status=status,
                pinned=pinned,
                citations=citations,
                notes=notes,
            )
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"

        publish_active_panels(state)
        sid = record["id"]
        missing = _missing_core_fields(record)
        missing_suffix = f" (missing: {', '.join(missing)})" if missing else ""
        return f"Registered {sid} ({record['status']}) — cite as {source_link(sid)}{missing_suffix}"


class UpdateSource(Tool):
    """Enrich or update metadata, status, tags, findings, or notes on a registered source."""

    name = "update_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        source_id: str,
        status: str | None = None,
        pinned: bool | None = None,
        notes: str | None = None,
        append_notes: str | None = None,
        findings: str | None = None,
        append_findings: str | None = None,
        tags: list[str] | None = None,
        add_tags: list[str] | None = None,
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
        """Update or incrementally enrich fields on an existing registered source.

        Use ``add_tags``, ``append_findings``, and ``append_notes`` to enrich a record without
        reading or replacing existing values.

        Args:
            source_id: Stable source ID (e.g. ``src_01``).
            status: Updated status (``unverified``, ``reading``, ``verified``, ``conflict``).
            pinned: Pin or unpin the source.
            notes: Replace notes text.
            append_notes: Append a line/paragraph to existing notes without overwriting.
            findings: Replace findings summary.
            append_findings: Append a finding to existing findings without overwriting.
            tags: Replace full list of tags.
            add_tags: Add one or more tags while preserving existing tags.
            citations: Updated citation count.
            venue: Updated publication venue.
            doi: Updated DOI.
            url: Updated canonical URL.
            abstract: Updated abstract.
            local_path: Updated local file path.
            title: Updated title.
            authors: Updated author string.
            year: Updated publication year.
        """
        durable = workbench_state(state)
        sid = str(source_id or "").strip()
        record = durable.sources.get(sid)
        if record is None:
            return f"ERROR: Unknown source_id {sid!r}."

        changed: list[str] = []
        try:
            if status is not None:
                record["status"] = validate_source_status(status)
                changed.append(f"status={record['status']}")
            if pinned is not None:
                record["pinned"] = bool(pinned)
                changed.append(f"pinned={'true' if record['pinned'] else 'false'}")
            if notes is not None:
                record["notes"] = str(notes).strip()
                changed.append("notes")
            if append_notes is not None and str(append_notes).strip():
                extra = str(append_notes).strip()
                existing_notes = str(record.get("notes") or "").strip()
                record["notes"] = f"{existing_notes}\n{extra}" if existing_notes else extra
                changed.append("+notes")
            if findings is not None:
                record["findings"] = str(findings).strip()
                changed.append("findings")
            if append_findings is not None and str(append_findings).strip():
                extra = str(append_findings).strip()
                existing_findings = str(record.get("findings") or "").strip()
                record["findings"] = f"{existing_findings}\n{extra}" if existing_findings else extra
                changed.append("+findings")
            if tags is not None:
                record["tags"] = normalize_tags(tags)
                changed.append("tags")
            if add_tags is not None:
                merged = normalize_tags([*(record.get("tags") or ()), *add_tags])
                record["tags"] = merged
                changed.append("+tags")
            if citations is not None:
                record["citations"] = int(citations)
                changed.append("citations")
            if venue is not None:
                record["venue"] = str(venue).strip()
                changed.append("venue")
            if doi is not None:
                record["doi"] = str(doi).strip()
                changed.append("doi")
            if url is not None:
                record["url"] = str(url).strip()
                changed.append("url")
            if abstract is not None:
                record["abstract"] = str(abstract).strip()
                changed.append("abstract")
            if local_path is not None:
                record["local_path"] = str(local_path).strip()
                changed.append("local_path")
            if title is not None:
                clean_title = str(title).strip()
                if not clean_title:
                    raise ValueError("title cannot be empty.")
                record["title"] = clean_title
                changed.append("title")
            if authors is not None:
                record["authors"] = str(authors).strip()
                changed.append("authors")
            if year is not None:
                record["year"] = int(year)
                changed.append("year")
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"

        if not changed:
            return f"No fields changed on {sid}."

        publish_active_panels(state)
        missing = _missing_core_fields(record)
        missing_suffix = f" (still missing: {', '.join(missing)})" if missing else ""
        return f"Updated {sid}: {', '.join(changed)}{missing_suffix}"


class ListSources(Tool):
    """List registered sources in a compact 1-line-per-source index."""

    name = "list_sources"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        status: str | None = None,
        pinned_only: bool = False,
        incomplete_only: bool = False,
        tag: str | None = None,
        query: str | None = None,
    ) -> str:
        """List registered sources in a compact index (use ``get_source`` for full details).

        Args:
            status: Optional status filter (``unverified``, ``reading``, ``verified``, ``conflict``).
            pinned_only: If true, only return pinned sources.
            incomplete_only: If true, only return sources missing core metadata (authors, year, venue, doi, or abstract).
            tag: Optional exact tag filter (case-insensitive).
            query: Optional case-insensitive substring matched against title, authors, venue, findings, and notes.
        """
        durable = workbench_state(state)
        status_filter = None
        if status is not None and str(status).strip():
            try:
                status_filter = validate_source_status(status)
            except ValueError as exc:
                return f"ERROR: {exc}"

        tag_norm = str(tag or "").strip().lower()
        q_norm = str(query or "").strip().lower()

        lines: list[str] = []
        for src in durable.sources.values():
            if status_filter and src.get("status") != status_filter:
                continue
            if pinned_only and not src.get("pinned"):
                continue
            missing = _missing_core_fields(src)
            if incomplete_only and not missing:
                continue
            if tag_norm and tag_norm not in {str(t).lower() for t in (src.get("tags") or ())}:
                continue
            if q_norm:
                haystack = " ".join(
                    str(src.get(k) or "") for k in ("id", "title", "authors", "venue", "abstract", "findings", "notes")
                ).lower()
                if q_norm not in haystack:
                    continue

            sid = str(src["id"])
            pin_glyph = "★" if src.get("pinned") else " "
            yr = str(src["year"]) if src.get("year") is not None else "n.d."
            auth = _short_author(str(src.get("authors") or ""))
            venue = str(src.get("venue") or "").strip()
            n_spans = len(spans_for_source(durable, sid))
            span_str = f"{n_spans} span" if n_spans == 1 else f"{n_spans} spans"
            parts = [f"- {sid} {pin_glyph} [{src.get('status', 'unverified')}] {yr} | {auth} | {src.get('title', '')}"]
            if venue:
                parts.append(venue)
            parts.append(span_str)
            if incomplete_only and missing:
                parts.append(f"missing: {', '.join(missing)}")
            lines.append(" | ".join(parts))

        total = len(durable.sources)
        if not lines:
            if total == 0:
                return "No sources registered yet. Call register_source(...) to add one."
            return f"No sources matched filter ({total} total registered)."

        header = f"Sources ({len(lines)} shown / {total} total):"
        footer = "Use get_source(source_id) for full abstract, spans, and notes."
        return "\n".join([header, *lines, footer])


class GetSource(Tool):
    """Fetch full details, missing metadata, attributed spans, and notes for one source."""

    name = "get_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(self, state: State, source_id: str) -> str:
        """Inspect complete metadata, abstract, findings, attributed spans, and notes for one source.

        Args:
            source_id: Stable source ID (e.g. ``src_01``).
        """
        durable = workbench_state(state)
        sid = str(source_id or "").strip()
        src = durable.sources.get(sid)
        if src is None:
            return f"ERROR: Unknown source_id {sid!r}."

        pin_tag = " [pinned]" if src.get("pinned") else ""
        lines = [
            f"{sid}{pin_tag} [{src.get('status', 'unverified')}] — {src.get('title', '')}",
            f"cite: {source_link(sid)}",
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
                lines.append(f"{label}: {val}")
        tags = src.get("tags") or []
        if tags:
            lines.append(f"tags: {', '.join(str(t) for t in tags)}")
        missing = _missing_core_fields(src)
        if missing:
            lines.append(f"missing: {', '.join(missing)}")
        if src.get("abstract"):
            lines.append(f"\nabstract:\n{src['abstract']}")
        if src.get("findings"):
            lines.append(f"\nfindings:\n{src['findings']}")
        if src.get("notes"):
            lines.append(f"\nnotes:\n{src['notes']}")

        spans = spans_for_source(durable, sid)
        if spans:
            lines.append(f"\nspans ({len(spans)}):")
            for sp in spans:
                loc = f" ({sp['location']})" if sp.get("location") else ""
                buf = f" [buffer={span_buffer_id(sp['id'])}]" if sp.get("mode") == "exact_file" else ""
                lines.append(f"- {sp['id']} [{sp.get('verification_status', 'unverified')}]{loc}{buf}: {sp['claim']}")

        notes = notes_for_source(durable, sid)
        if notes:
            lines.append(f"\nlinked notes ({len(notes)}):")
            for note in notes:
                lines.append(f"- {note['id']}: {note['title']}")

        return "\n".join(lines)


class RemoveSource(Tool):
    """Remove a registered source (and any spans attached solely to it) from the workbench."""

    name = "remove_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(self, state: State, source_id: str) -> str:
        """Delete a registered source (e.g. a duplicate or irrelevant paper) and its attached spans.

        Args:
            source_id: Stable source ID (e.g. ``src_06``).
        """
        durable = workbench_state(state)
        sid = str(source_id or "").strip()
        if sid not in durable.sources:
            return f"ERROR: Unknown source_id {sid!r}."

        del durable.sources[sid]
        removed_spans = [sp_id for sp_id, sp in list(durable.spans.items()) if sp.get("source_id") == sid]
        for sp_id in removed_spans:
            del durable.spans[sp_id]
            durable.span_buffers.pop(span_buffer_id(sp_id), None)
        for note in durable.notes.values():
            if sid in (note.get("source_ids") or ()):
                note["source_ids"] = [s for s in note["source_ids"] if s != sid]

        publish_active_panels(state)
        if removed_spans:
            noun = "span" if len(removed_spans) == 1 else "spans"
            return f"Removed {sid} and {len(removed_spans)} attached {noun}."
        return f"Removed {sid}."


class AttributeSpan(Tool):
    """Ground a factual claim with an exact SHA-256 local file span or verbatim external passage."""

    name = "attribute_span"
    group = "Science Workbench"
    io_tag = "science_span"
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "cwd", "session_cwd", "terminal_cwd"}
    writes: set[str] = set()

    def call(
        self,
        state: State,
        source_id: str,
        claim: str,
        path: str = "",
        prefix: str = "",
        suffix: str = "",
        quote: str = "",
        location: str = "",
    ) -> str:
        """Attribute a factual claim to an exact local file span or verbatim passage quote.

        Two grounding modes are supported:
        - **Exact local file mode** (provide ``path``, ``prefix``, ``suffix``): reads the UTF-8 file
          in a single pass, hashes the whole file (SHA-256), verifies file stability and unique
          anchor match, stores the immutable JSON record under readonly buffer ``scispan_<span_id>``,
          and links it to ``source_id``.
        - **External passage mode** (omit ``path``; provide verbatim ``quote`` and ``location``):
          records a verbatim quote and section/page location linked to ``source_id``.

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            claim: Concise factual claim supported or examined by this span.
            path: Local UTF-8 file path (relative to session cwd or absolute) for exact file clipping.
            prefix: Non-empty exact start anchor inside ``path`` (required with ``path``).
            suffix: Non-empty exact end anchor inside ``path`` (required with ``path``).
            quote: Verbatim quoted text for external/non-file sources (used when ``path`` is empty).
            location: Human-readable location (e.g. ``"Section 3.2, Table 1"``).
        """
        raise NotImplementedError("AttributeSpan executes via handle()")

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        clip_op = tc.waiting_op
        if clip_op is not None and clip_op in rt.clip_ops:
            rt.clip_ops.pop(clip_op, None)
            state.io.cancel(clip_op)
            _complete_tc_text(tc, "ERROR: Timed out while clipping local file span.", 0.0, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            self._handle_run_tool_call(event, state, emit)
        elif isinstance(event, (IoCompleted, IoFailed)):
            self._handle_io_done(event, state, emit)
        elif isinstance(event, IoInterrupted):
            self._handle_io_interrupted(event, state)
        elif isinstance(event, InterruptRequested):
            self._handle_interrupt_requested(state)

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
        path = str(args.get("path") or "").strip()
        prefix = args.get("prefix") if args.get("prefix") is not None else ""
        suffix = args.get("suffix") if args.get("suffix") is not None else ""
        quote = args.get("quote") if args.get("quote") is not None else ""
        location = str(args.get("location") or "").strip()

        durable = workbench_state(state)
        if source_id not in durable.sources:
            _complete_tc_text(
                tc,
                f"ERROR: Unknown source_id {source_id!r}. Call register_source first.",
                event.ts,
                emit,
                error=True,
            )
            return
        if not claim:
            _complete_tc_text(tc, "ERROR: claim must be a non-empty string.", event.ts, emit, error=True)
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

            bind_span_namespace(state)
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
            rt = workbench_runtime(state)
            rt.clip_ops[clip_op] = {
                "tc": tc,
                "source_id": source_id,
                "claim": claim,
                "location": location,
            }
            tc._owner = self
            tc.waiting_op = clip_op
            return

        # External passage mode (synchronous, pure Sans-I/O)
        if not isinstance(quote, str) or not quote.strip():
            _complete_tc_text(
                tc,
                "ERROR: Provide either (path, prefix, suffix) for exact file clipping or a non-empty verbatim quote.",
                event.ts,
                emit,
                error=True,
            )
            return

        try:
            record = create_span_record(
                durable,
                source_id=source_id,
                claim=claim,
                quote=quote,
                location=location,
                mode="passage",
            )
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        publish_active_panels(state)
        sp_id = record["id"]
        loc_part = f", {record['location']}" if record.get("location") else ""
        n_chars = len(record["quote"])
        _complete_tc_text(
            tc,
            f"Attributed {sp_id} -> {source_id} (passage{loc_part}, {n_chars} chars) — cite as {span_link(sp_id)}",
            event.ts,
            emit,
        )

    def _handle_io_done(self, event: IoCompleted | IoFailed, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        pending = rt.clip_ops.pop(event.op_id, None)
        if pending is None:
            return
        event.stop()
        tc: ToolCall = pending["tc"]
        source_id: str = pending["source_id"]
        claim: str = pending["claim"]
        location: str = pending["location"]

        if isinstance(event, IoFailed):
            err = event.error
            if isinstance(err, ScienceClipError):
                msg = f"ERROR ({err.code}): {err}"
            else:
                msg = f"ERROR: {err}"
            _complete_tc_text(tc, msg, event.ts, emit, error=True)
            return

        payload = event.value
        if not isinstance(payload, dict) or payload.get("status") != "complete":
            code = payload.get("code", "clip_error") if isinstance(payload, dict) else "internal_error"
            detail = payload.get("message", "Invalid clip driver result.") if isinstance(payload, dict) else "Invalid clip driver result."
            _complete_tc_text(tc, f"ERROR ({code}): {detail}", event.ts, emit, error=True)
            return

        citation = payload.get("citation") or {}
        citation_json = payload.get("citation_json")
        file_meta = citation.get("file") or {}
        span_meta = citation.get("span") or {}
        file_path = str(file_meta.get("path") or "")
        file_sha256 = str((file_meta.get("hash") or {}).get("hex") or "")
        line_start = span_meta.get("line_start")
        line_end = span_meta.get("line_end")
        byte_start = span_meta.get("byte_start")
        byte_end = span_meta.get("byte_end")
        quote_text = str(span_meta.get("text") or "")
        effective_loc = location or (
            f"{PurePath(file_path).name}:L{line_start}-L{line_end}" if file_path and line_start is not None else ""
        )

        durable = workbench_state(state)
        bind_span_namespace(state)
        try:
            record = create_span_record(
                durable,
                source_id=source_id,
                claim=claim,
                quote=quote_text,
                location=effective_loc,
                mode="exact_file",
                file_path=file_path,
                file_sha256=file_sha256,
                byte_start=byte_start,
                byte_end=byte_end,
                line_start=line_start,
                line_end=line_end,
                citation_json=citation_json if isinstance(citation_json, str) else encode_json(citation),
            )
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        publish_active_panels(state)
        sp_id = record["id"]
        buf_id = span_buffer_id(sp_id)
        sha_short = file_sha256[:12] if file_sha256 else "none"
        _complete_tc_text(
            tc,
            f"Attributed {sp_id} -> {source_id} (exact file, {effective_loc}, {len(quote_text)} chars, sha256:{sha_short}, buffer={buf_id}) — cite as {span_link(sp_id)}",
            event.ts,
            emit,
        )

    def _handle_io_interrupted(self, event: IoInterrupted, state: State) -> None:
        rt = workbench_runtime(state)
        pending = rt.clip_ops.pop(event.op_id, None)
        if pending is None:
            return
        tc: ToolCall = pending["tc"]
        tc.waiting_op = None
        tc._owner = None

    def _handle_interrupt_requested(self, state: State) -> None:
        rt = workbench_runtime(state)
        for clip_op in list(rt.clip_ops):
            rt.clip_ops.pop(clip_op, None)
            state.io.cancel(clip_op)


class UpdateClaimStatus(Tool):
    """Update verification provenance status and verifier rationale on an attributed span/claim."""

    name = "update_claim_status"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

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
            verification_status: One of ``unverified``, ``supported``, or ``disputed``.
            verifier_notes: Rationale, cross-checks, or counter-evidence for this verdict.
        """
        durable = workbench_state(state)
        sp_id = str(span_id or "").strip()
        record = durable.spans.get(sp_id)
        if record is None:
            return f"ERROR: Unknown span_id {sp_id!r}."
        try:
            clean_status = validate_claim_status(verification_status)
        except ValueError as exc:
            return f"ERROR: {exc}"

        record["verification_status"] = clean_status
        if verifier_notes is not None and str(verifier_notes).strip():
            record["verifier_notes"] = str(verifier_notes).strip()

        publish_active_panels(state)
        return f"Updated {sp_id} -> {record['verification_status']} ({record['source_id']})"


class AddResearchNote(Tool):
    """Record a synthesis observation, comparison, or hypothesis linked to registered sources."""

    name = "add_research_note"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        title: str,
        body: str,
        source_ids: list[str] | None = None,
    ) -> str:
        """Add a linked synthesis note or hypothesis to the Science Workbench.

        Args:
            title: Short descriptive title for the note or hypothesis.
            body: Markdown body of the synthesis note.
            source_ids: Optional list of registered source IDs (e.g. ``["src_01", "src_02"]``).
        """
        durable = workbench_state(state)
        try:
            record = create_note_record(
                durable,
                title=title,
                body=body,
                source_ids=source_ids,
            )
        except ValueError as exc:
            return f"ERROR: {exc}"

        publish_active_panels(state)
        nid = record["id"]
        linked = f" (linked: {', '.join(record['source_ids'])})" if record["source_ids"] else ""
        return f"Added {nid}{linked} — cite as {note_link(nid)}"


class CloseScienceSpan:
    """Intercept ``close_buffer`` calls targeting ``scispan_*`` readonly buffers ahead of ``CloseBuffer``."""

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
        if not isinstance(buffer_id, str) or not buffer_id.strip().startswith(SPAN_BUFFER_PREFIX):
            return
        event.stop()
        if tc.started_at is None:
            tc.started_at = event.ts
        clean_id = buffer_id.strip()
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
