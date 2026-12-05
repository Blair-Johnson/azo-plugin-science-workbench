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
from pathlib import PurePath
import re
from typing import Any

from agent_utils.core.events import (
    Event,
    InterruptRequested,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    RenderRequested,
    RunToolCall,
    ToolCallFinished,
)
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import State, ToolCall
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_utils.core.tool import Tool
from agent_zoo.core.feature_state import session_state
from agent_zoo.durability import session_cwd

from science_workbench_lib.corpus_driver import (
    ImportCorpusRequest,
    IngestFileToCorpusRequest,
    ListCorporaRequest,
    SaveCorpusBlobRequest,
    SaveCorpusManifestRequest,
    validate_corpus_segment,
)
from science_workbench_lib.panels import publish_active_panels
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
    bind_science_namespaces,
    create_note_record,
    create_source_record,
    create_span_record,
    downgrade_source_if_needed,
    effective_corpus_key,
    encode_json,
    get_source_tracked_text,
    is_ephemeral_temp_path,
    match_regex_span,
    normalize_source_record_inplace,
    normalize_tags,
    note_buffer_id,
    notes_for_source,
    ref_abstract_buffer_id,
    ref_buffer_id,
    ref_fulltext_buffer_id,
    revalidate_source_spans,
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


# ---------------------------------------------------------------------------
# Source Registry Tools
# ---------------------------------------------------------------------------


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
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        bind_science_namespaces(state)
        existing = _find_duplicate_source(durable, title=title, doi=doi)
        if existing is not None:
            eid = str(existing["id"])
            vstatus = existing.get("verification_status", "unverified")
            tier = existing.get("access_tier", "none")
            return (
                f"Already registered as [{eid}] ({vstatus}, access={tier}). "
                f"Use update_source({eid!r}, ...) to enrich or set_source_text({eid!r}, ...) to attach text."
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
                verification_status="unverified",
                pinned=pinned,
                citations=citations,
                notes=notes,
            )
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"

        sid = record["id"]
        if record.get("abstract"):
            abs_buf, _ = set_source_buffer_metadata(record, rt, kind="abstract", text=record["abstract"])
            _submit_bg_blob_save(state, source_id=sid, kind="abstract", text=record["abstract"])
            buf_hint = f" | buffer={abs_buf}"
        else:
            buf_hint = ""

        publish_active_panels(state)
        missing = _missing_core_fields(record)
        missing_suffix = f" — missing: {', '.join(missing)}" if missing else ""
        return f"Registered [{sid}] (unverified, access={record['access_tier']}{buf_hint}){missing_suffix}"


class UpdateSource(Tool):
    """Correct or enrich metadata, findings, tags, or notes on a registered source."""

    name = "update_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        source_id: str,
        verification_status: str | None = None,
        status_reason: str = "",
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
        """Correct or incrementally enrich fields on an existing registered source.

        Modifying any substantive field (``title``, ``authors``, ``year``, ``venue``, ``doi``,
        ``url``, ``local_path``, ``abstract``) on a verified/partial source automatically
        downgrades its ``verification_status`` to ``unverified``. Non-substantive annotations
        (``tags``, ``findings``, ``notes``, ``pinned``, ``citations``) preserve verification status.

        Cannot set ``verification_status="verified"`` directly — use ``verify_source(source_id)``.

        Args:
            source_id: Stable source ID (e.g. ``src_01``).
            verification_status: Optional honest non-verified status (``unverified``, ``partial``, ``unverifiable``, ``conflict``).
            status_reason: Optional explanation recorded in the verification audit log.
            pinned: Pin or unpin the source.
            notes: Replace notes text.
            append_notes: Append a line/paragraph to existing notes without overwriting.
            findings: Replace findings summary.
            append_findings: Append a finding to existing findings without overwriting.
            tags: Replace full list of tags.
            add_tags: Add one or more tags while preserving existing tags.
            citations: Updated citation count.
            venue: Corrected publication venue (downgrades verification).
            doi: Corrected DOI (downgrades verification).
            url: Corrected canonical URL (downgrades verification).
            abstract: Corrected verbatim abstract (downgrades verification & re-validates abstract spans).
            local_path: Updated local file path (downgrades verification).
            title: Corrected title (downgrades verification).
            authors: Corrected author list (downgrades verification).
            year: Corrected publication year (downgrades verification).
        """
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        bind_science_namespaces(state)
        sid = str(source_id or "").strip()
        record = durable.sources.get(sid)
        if record is None:
            return f"ERROR: Unknown source_id {sid!r}."

        if verification_status is not None:
            try:
                norm_vs = validate_verification_status(verification_status)
            except ValueError as exc:
                return f"ERROR: {exc}"
            if norm_vs == "verified":
                return (
                    f"ERROR: Cannot set verification_status='verified' via update_source. "
                    f"Run verify_source({sid!r}) for independent verification."
                )
            if norm_vs == "verifying":
                return f"ERROR: verification_status='verifying' is managed automatically by verify_source({sid!r})."
        else:
            norm_vs = None

        changed: list[str] = []
        substantive_changed: list[str] = []
        stale_spans: list[str] = []

        try:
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
                record["tags"] = normalize_tags([*(record.get("tags") or ()), *add_tags])
                changed.append("+tags")
            if citations is not None:
                record["citations"] = int(citations)
                changed.append("citations")

            # Substantive metadata fields
            for field_name, new_val in (
                ("venue", venue),
                ("doi", doi),
                ("url", url),
                ("local_path", local_path),
                ("authors", authors),
            ):
                if new_val is not None:
                    clean_val = str(new_val).strip()
                    if str(record.get(field_name) or "").strip() != clean_val:
                        record[field_name] = clean_val
                        changed.append(field_name)
                        substantive_changed.append(field_name)

            if title is not None:
                clean_title = str(title).strip()
                if not clean_title:
                    raise ValueError("title cannot be empty.")
                if str(record.get("title") or "").strip() != clean_title:
                    record["title"] = clean_title
                    changed.append("title")
                    substantive_changed.append("title")

            if year is not None:
                clean_year = int(year)
                if record.get("year") != clean_year:
                    record["year"] = clean_year
                    changed.append("year")
                    substantive_changed.append("year")

            if abstract is not None:
                clean_abs = str(abstract).strip()
                _, abs_changed = set_source_buffer_metadata(record, rt, kind="abstract", text=clean_abs)
                if abs_changed:
                    changed.append("abstract")
                    substantive_changed.append("abstract")
                    if clean_abs:
                        _submit_bg_blob_save(state, source_id=sid, kind="abstract", text=clean_abs)
                    reval = revalidate_source_spans(
                        durable, rt, sid, "abstract", max_span_chars=cfg.limits.max_span_chars
                    )
                    stale_spans.extend(reval["stale"])
        except (ValueError, TypeError) as exc:
            return f"ERROR: {exc}"

        downgraded, prior_status = downgrade_source_if_needed(
            record,
            substantive_changed,
            reason=status_reason,
            actor="agent",
        )

        # Apply explicit non-verified status change if requested (after downgrade check)
        if norm_vs is not None and record.get("verification_status") != norm_vs:
            record["verification_status"] = norm_vs
            record["status"] = norm_vs
            append_verification_log(
                record,
                status=norm_vs,
                actor="agent",
                reason=status_reason or f"Status set to {norm_vs}",
            )
            changed.append(f"verification_status={norm_vs}")

        if not changed:
            return f"No fields changed on [{sid}]."

        publish_active_panels(state)
        parts = [f"Updated [{sid}]: {', '.join(changed)}"]
        if downgraded:
            parts.append(f"verification downgraded {prior_status} -> unverified")
        if stale_spans:
            parts.append(f"STALE spans invalidated: {', '.join(stale_spans)}")
        missing = _missing_core_fields(record)
        if missing:
            parts.append(f"missing: {', '.join(missing)}")
        return " | ".join(parts)


class SetSourceText(Tool):
    """Attach or replace a source's tracked full-text or abstract buffer (with downgrade & span re-validation)."""

    name = "set_source_text"
    group = "Science Workbench"
    io_tag = TAG_SET_SOURCE_TEXT
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "cwd", "session_cwd", "terminal_cwd", "config"}
    writes: set[str] = set()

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

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops:
            rt.corpus_ops.pop(op, None)
            state.io.cancel(op)
            _complete_tc_text(tc, "ERROR: Timed out while ingesting source text.", 0.0, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            self._handle_run(event, state, emit)
        elif isinstance(event, (IoCompleted, IoFailed)):
            self._handle_io_done(event, state, emit)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.pop(event.op_id, None)
            if pending is not None and pending.get("op_type") == "set_source_text_file":
                tc: ToolCall = pending["tc"]
                tc.waiting_op = None
                tc._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "set_source_text_file":
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)

    def _handle_run(self, event: RunToolCall, state: State, emit: EmitFn) -> None:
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

        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        bind_science_namespaces(state)

        src = durable.sources.get(sid)
        if src is None:
            _complete_tc_text(tc, f"ERROR: Unknown source_id {sid!r}.", event.ts, emit, error=True)
            return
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

        if path:
            if "\x00" in path:
                _complete_tc_text(tc, "ERROR: path contains NUL byte.", event.ts, emit, error=True)
                return
            ckey = effective_corpus_key(state, durable)
            op = state.io.submit(
                IngestFileToCorpusRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    corpus_key=ckey,
                    source_id=sid,
                    kind=kind,
                    path=path,
                    cwd=session_cwd(state),
                    ocr_command=cfg.local_tools.ocr_command,
                    pdf_text_command=cfg.local_tools.pdf_text_command,
                ),
                tag=self.io_tag,
                meta={"source_id": sid, "kind": kind},
            )
            rt.corpus_ops[op] = {
                "op_type": "set_source_text_file",
                "tc": tc,
                "source_id": sid,
                "kind": kind,
                "source_format": source_format,
                "reason": reason,
            }
            tc._owner = self
            tc.waiting_op = op
            return

        if buffer_id:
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
            content_str = str(content)
        else:
            content_str = str(text)

        msg = self._apply_text(
            state,
            src=src,
            kind=kind,
            text=content_str,
            source_format=source_format,
            reason=reason,
            persist_bg=True,
        )
        _complete_tc_text(tc, msg, event.ts, emit, error=False)

    def _handle_io_done(self, event: IoCompleted | IoFailed, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        pending = rt.corpus_ops.get(event.op_id)
        if pending is None or pending.get("op_type") != "set_source_text_file":
            return
        rt.corpus_ops.pop(event.op_id, None)
        event.stop()
        tc: ToolCall = pending["tc"]
        sid: str = pending["source_id"]
        kind: str = pending["kind"]
        source_format: str = pending["source_format"]
        reason: str = pending["reason"]

        if isinstance(event, IoFailed):
            _complete_tc_text(tc, f"ERROR: {event.error}", event.ts, emit, error=True)
            return

        payload = event.value
        if not isinstance(payload, Mapping) or payload.get("status") != "complete":
            detail = payload.get("message", "Failed to ingest file.") if isinstance(payload, Mapping) else "Invalid driver response."
            _complete_tc_text(tc, f"ERROR: {detail}", event.ts, emit, error=True)
            return

        durable = workbench_state(state)
        src = durable.sources.get(sid)
        if src is None:
            _complete_tc_text(tc, f"ERROR: Source {sid!r} was removed during ingestion.", event.ts, emit, error=True)
            return

        resolved_path = str(payload.get("resolved_path") or "")
        if resolved_path and not src.get("local_path") and not is_ephemeral_temp_path(resolved_path):
            src["local_path"] = resolved_path

        msg = self._apply_text(
            state,
            src=src,
            kind=kind,
            text=str(payload.get("text") or ""),
            sha256_hex=str(payload.get("sha256") or ""),
            blob_rel=str(payload.get("blob_rel") or ""),
            source_format=source_format or ("markdown" if resolved_path.lower().endswith(".md") else "text"),
            reason=reason or f"Ingested from {PurePath(resolved_path).name}" if resolved_path else reason,
            persist_bg=False,
        )
        # Update manifest asynchronously so imported/reopened sessions see the new blob_rel.
        ckey = effective_corpus_key(state, durable)
        op = state.io.submit(
            SaveCorpusManifestRequest(
                state_root=_state_root_str(state),
                project_name=_project_name(state),
                corpus_key=ckey,
                manifest=_build_corpus_manifest(durable, ckey),
            ),
            tag=TAG_BG_BLOB_SAVE,
        )
        rt.corpus_ops[op] = {"op_type": "bg_manifest_save"}
        _complete_tc_text(tc, msg, event.ts, emit, error=False)

    @staticmethod
    def _apply_text(
        state: State,
        *,
        src: dict[str, Any],
        kind: str,
        text: str,
        sha256_hex: str | None = None,
        blob_rel: str = "",
        source_format: str = "",
        reason: str = "",
        persist_bg: bool = True,
    ) -> str:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        sid = str(src["id"])
        buf_id, changed = set_source_buffer_metadata(
            src,
            rt,
            kind=kind,
            text=text,
            sha256_hex=sha256_hex,
            blob_rel=blob_rel,
            source_format=source_format,
        )
        if persist_bg:
            _submit_bg_blob_save(state, source_id=sid, kind=kind, text=text)

        downgraded, prior_status = (False, str(src.get("verification_status") or "unverified"))
        reval: dict[str, list[str]] = {"refreshed": [], "stale": []}
        if changed:
            downgraded, prior_status = downgrade_source_if_needed(
                src,
                [kind],
                reason=reason or f"Updated tracked {kind}",
                actor="agent",
            )
            reval = revalidate_source_spans(
                durable,
                rt,
                sid,
                kind,
                max_span_chars=cfg.limits.max_span_chars,
            )

        publish_active_panels(state)
        chars = int(src.get("fulltext_chars" if kind == "fulltext" else "abstract_chars") or len(text))
        lines = int(src.get("fulltext_lines" if kind == "fulltext" else "abstract_lines") or 0)
        parts = [
            f"Stored {kind} for [{sid}] -> buffer {buf_id} ({chars:,} chars, {lines:,} lines, access={src['access_tier']})"
        ]
        if downgraded:
            parts.append(f"verification downgraded {prior_status} -> unverified")
        if reval["refreshed"]:
            parts.append(f"re-validated spans: {', '.join(reval['refreshed'])}")
        if reval["stale"]:
            parts.append(f"STALE spans (quotes cleared, re-attribute): {', '.join(reval['stale'])}")
        return " | ".join(parts)


class ListSources(Tool):
    """List registered sources in a compact 1-line-per-source index."""

    name = "list_sources"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        verification_status: str | None = None,
        access_tier: str | None = None,
        pinned_only: bool = False,
        incomplete_only: bool = False,
        tag: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> str:
        """List registered sources in a compact index (use ``get_source`` for full details).

        Args:
            verification_status: Optional filter (``unverified``, ``verifying``, ``verified``, ``partial``, ``unverifiable``, ``conflict``, ``failed``).
            access_tier: Optional filter (``full_text``, ``abstract_only``, ``none``).
            pinned_only: If true, only return pinned sources.
            incomplete_only: If true, only return sources missing core metadata (authors, year, venue, doi, or abstract).
            tag: Optional exact tag filter (case-insensitive).
            query: Optional case-insensitive substring matched against title, authors, venue, findings, and notes.
            limit: Maximum rows to return (default 100; pass 0 for all).
        """
        durable = workbench_state(state)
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

        tag_norm = str(tag or "").strip().lower()
        q_norm = str(query or "").strip().lower()

        lines: list[str] = []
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
            spans = spans_for_source(durable, sid)
            stale_n = sum(1 for sp in spans if sp.get("verification_status") == "stale")
            span_str = f"{len(spans)} span" if len(spans) == 1 else f"{len(spans)} spans"
            if stale_n:
                span_str += f" ({stale_n} stale)"
            vstat = str(src.get("verification_status") or "unverified")
            tier = str(src.get("access_tier") or "none")
            parts = [f"- [{sid}] {pin_glyph} [{vstat} | {tier}] {yr} | {auth} | {src.get('title', '')}"]
            if venue:
                parts.append(venue)
            parts.append(span_str)
            if incomplete_only and missing:
                parts.append(f"missing: {', '.join(missing)}")
            lines.append(" | ".join(parts))

        total = len(durable.sources)
        if not lines:
            if total == 0:
                return "No sources registered yet. Call register_source(...) or import_corpus(...) to populate."
            return f"No sources matched filter ({total} total registered)."

        matched_total = len(lines)
        capped = False
        if limit and limit > 0 and len(lines) > limit:
            lines = lines[:limit]
            capped = True

        ckey = effective_corpus_key(state, durable)
        verified_n = sum(1 for s in durable.sources.values() if s.get("verification_status") == "verified")
        ft_n = sum(1 for s in durable.sources.values() if s.get("access_tier") == "full_text")
        stale_total = sum(1 for sp in durable.spans.values() if sp.get("verification_status") == "stale")
        stale_bit = f", {stale_total} stale spans" if stale_total else ""
        header = (
            f"Sources ({len(lines)} shown / {matched_total} matched / {total} total | "
            f"{verified_n} verified, {ft_n} full_text{stale_bit} | corpus={ckey}):"
        )
        footer = (
            f"Truncated to {limit} rows (pass limit=0 or add filters to see all {matched_total})."
            if capped
            else "Use get_source(source_id) for tracked buffer IDs, provenance log, spans, and notes."
        )
        return "\n".join([header, *lines, footer])


class GetSource(Tool):
    """Inspect metadata, verification provenance, tracked buffer IDs, spans, and notes for one source."""

    name = "get_source"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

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


class SearchCorpus(Tool):
    """Regex or literal search across all in-harness tracked full texts, abstracts, metadata, spans, and notes."""

    name = "search_corpus"
    group = "Science Workbench"
    reads: set[str] = set()
    writes: set[str] = set()

    def call(
        self,
        state: State,
        pattern: str,
        scope: str = "all",
        source_ids: list[str] | None = None,
        verification_status: str = "",
        access_tier: str = "",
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
            filtered_sources.append(src)
        allowed_sids = {str(s["id"]) for s in filtered_sources}
        has_source_filter = bool(explicit_sids is not None or vfilter or afilter)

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

        # 3. Source metadata / findings / notes
        if "metadata" in active_scopes:
            meta_fields = (
                "title",
                "authors",
                "venue",
                "doi",
                "tags",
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
        rt = workbench_runtime(state)
        sid = str(source_id or "").strip()
        if sid not in durable.sources:
            return f"ERROR: Unknown source_id {sid!r}."

        del durable.sources[sid]
        rt.ref_texts.pop(ref_fulltext_buffer_id(sid), None)
        rt.ref_texts.pop(ref_abstract_buffer_id(sid), None)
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


# ---------------------------------------------------------------------------
# Regex-Anchored Span Attribution
# ---------------------------------------------------------------------------


class AttributeSpan(Tool):
    """Ground a factual claim with a regex-anchored span on a source's tracked full-text or abstract buffer."""

    name = "attribute_span"
    group = "Science Workbench"
    io_tag = "science_span"
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "cwd", "session_cwd", "terminal_cwd", "config"}
    writes: set[str] = set()

    def call(
        self,
        state: State,
        source_id: str,
        claim: str,
        start_regex: str = "",
        end_regex: str = "",
        target_buffer: str = "fulltext",
        occurrence: int | None = None,
        location: str = "",
        path: str = "",
        prefix: str = "",
        suffix: str = "",
    ) -> str:
        """Attribute a factual claim to a regex-anchored span on a source's tracked buffer.

        Canonical mode (preferred): provide ``source_id``, ``claim``, ``start_regex``, ``end_regex``
        targeting the source's tracked ``fulltext`` (default) or ``abstract`` buffer. Internally
        recorded as ``start_regex``..``end_regex`` so if the source's text is later corrected or
        replaced, the span is automatically re-validated and any broken span is marked ``stale``
        with its out-of-date quote cleared.

        Auxiliary local file mode: omit ``start_regex``/``end_regex`` and provide ``path``, ``prefix``,
        ``suffix`` to clip a SHA-256 verified span from an auxiliary local UTF-8 file.

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            claim: Concise factual claim supported or examined by this span.
            start_regex: Regular expression matching the start of the verbatim passage.
            end_regex: Regular expression matching the end of the verbatim passage.
            target_buffer: Tracked buffer to anchor against: ``fulltext`` (default) or ``abstract``.
            occurrence: Optional 1-indexed occurrence of ``start_regex`` if it matches more than once.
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
            _complete_tc_text(tc, "ERROR: Timed out while clipping local file span.", 0.0, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            self._handle_run_tool_call(event, state, emit)
        elif isinstance(event, (IoCompleted, IoFailed)):
            self._handle_io_done(event, state, emit)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.clip_ops.pop(event.op_id, None)
            if pending is not None:
                tc: ToolCall = pending["tc"]
                tc.waiting_op = None
                tc._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for clip_op in list(rt.clip_ops):
                rt.clip_ops.pop(clip_op, None)
                state.io.cancel(clip_op)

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
        start_regex = str(args.get("start_regex") or "")
        end_regex = str(args.get("end_regex") or "")
        raw_target = str(args.get("target_buffer") or "fulltext").strip()
        occurrence = args.get("occurrence")
        location = str(args.get("location") or "").strip()
        path = str(args.get("path") or "").strip()
        prefix = args.get("prefix") if args.get("prefix") is not None else ""
        suffix = args.get("suffix") if args.get("suffix") is not None else ""

        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        bind_science_namespaces(state)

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

        # Auxiliary local file mode
        if path and not (start_regex or end_regex):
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

        # Canonical regex-anchored tracked-buffer mode
        if not start_regex or not end_regex:
            _complete_tc_text(
                tc,
                "ERROR: Provide start_regex and end_regex targeting the source's tracked fulltext or abstract buffer "
                "(or path + prefix + suffix for an auxiliary local file).",
                event.ts,
                emit,
                error=True,
            )
            return

        try:
            target = validate_target_buffer(raw_target)
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        tracked_text = get_source_tracked_text(durable, rt, source_id, target)
        if not tracked_text or not tracked_text.strip():
            hint = (
                f"Run verify_source({source_id!r}) or set_source_text({source_id!r}, kind={target!r}, ...) first."
            )
            if target == "fulltext" and get_source_tracked_text(durable, rt, source_id, "abstract"):
                hint += " (Or pass target_buffer='abstract' if anchoring to the abstract.)"
            _complete_tc_text(
                tc,
                f"ERROR: [{source_id}] has no tracked {target} buffer yet. {hint}",
                event.ts,
                emit,
                error=True,
            )
            return

        try:
            occ_int = int(occurrence) if occurrence is not None and not isinstance(occurrence, bool) else None
            if isinstance(occurrence, bool):
                raise SpanMatchError("invalid_occurrence", "occurrence must be a positive 1-indexed integer.")
            matched = match_regex_span(
                tracked_text,
                start_regex,
                end_regex,
                occurrence=occ_int,
                max_span_chars=cfg.limits.max_span_chars,
            )
        except (SpanMatchError, ValueError) as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        eff_loc = location or f"{target}:L{matched['line_start']}-L{matched['line_end']}"
        try:
            record = create_span_record(
                durable,
                source_id=source_id,
                claim=claim,
                quote=matched["quote"],
                location=eff_loc,
                mode="regex_buffer",
                target_buffer=target,
                start_regex=start_regex,
                end_regex=end_regex,
                occurrence=occ_int,
                buffer_sha256=matched["buffer_sha256"],
                char_start=matched["char_start"],
                char_end=matched["char_end"],
                line_start=matched["line_start"],
                line_end=matched["line_end"],
            )
        except ValueError as exc:
            _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
            return

        publish_active_panels(state)
        sp_id = record["id"]
        buf_id = span_buffer_id(sp_id)
        ls, le = matched["line_start"], matched["line_end"]
        line_str = f"L{ls}" if ls == le else f"L{ls}-L{le}"
        quote_prev, _ = _preview_text(matched["quote"], 180)
        _complete_tc_text(
            tc,
            f"Attributed [{sp_id}] -> [{source_id}] ({target} {line_str}, "
            f"{len(matched['quote'])} chars, buffer={buf_id})\n  \"{quote_prev}\"",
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
            msg = f"ERROR ({err.code}): {err}" if isinstance(err, ScienceClipError) else f"ERROR: {err}"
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
        bind_science_namespaces(state)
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
        _complete_tc_text(
            tc,
            f"Attributed [{sp_id}] -> [{source_id}] (exact file, {effective_loc}, {len(quote_text)} chars, buffer={buf_id})",
            event.ts,
            emit,
        )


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
            verification_status: One of ``unverified``, ``supported``, ``disputed``, or ``stale``.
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
        if record.get("match_status") == "stale" and clean_status == "supported":
            return (
                f"ERROR: [{sp_id}] is stale because its regex no longer matches the updated buffer. "
                "Re-attribute the claim with attribute_span against the updated buffer instead."
            )

        record["verification_status"] = clean_status
        if verifier_notes is not None and str(verifier_notes).strip():
            record["verifier_notes"] = str(verifier_notes).strip()

        publish_active_panels(state)
        return f"Updated [{sp_id}] -> {record['verification_status']} ([{record['source_id']}])"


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

        Cite sources inside ``body`` using bare tokens like ``[src_01]`` (rendered automatically).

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
        return f"Added [{nid}]{linked} (buffer: {note_buffer_id(nid)})."


# ---------------------------------------------------------------------------
# Project-Scoped Corpus Persistence Tools
# ---------------------------------------------------------------------------


class SaveCorpus(Tool):
    """Persist the current corpus (sources, full-text/abstract blobs, spans, notes) under project + corpus_key."""

    name = "save_corpus"
    group = "Science Workbench"
    io_tag = TAG_CORPUS_SAVE
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"config"}
    writes: set[str] = set()

    def call(self, state: State, corpus_key: str = "") -> str:
        """Save the current workbench corpus under ``project + corpus_key`` for later import into fresh sessions.

        Args:
            corpus_key: Optional name for the corpus (e.g. ``"scaling-laws-2026"``).
                Defaults to the current active corpus key (which defaults to the session ID).
        """
        raise NotImplementedError("SaveCorpus executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            durable = workbench_state(state)
            rt = workbench_runtime(state)
            raw_key = str((tc.parsed_args or {}).get("corpus_key") or "").strip()
            target_key = raw_key or effective_corpus_key(state, durable)
            try:
                clean_key = validate_corpus_segment(target_key, kind="corpus_key")
            except ValueError as exc:
                _complete_tc_text(tc, f"ERROR: {exc}", event.ts, emit, error=True)
                return

            durable.corpus_key = clean_key
            blobs = _collect_corpus_blobs(durable, rt)
            manifest = _build_corpus_manifest(durable, clean_key)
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
            rt.corpus_ops[op] = {"op_type": "save_corpus", "tc": tc, "corpus_key": clean_key}
            tc._owner = self
            tc.waiting_op = op
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != "save_corpus":
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
            if isinstance(event, IoFailed):
                _complete_tc_text(tc, f"ERROR: Failed to save corpus: {event.error}", event.ts, emit, error=True)
                return
            val = event.value if isinstance(event.value, Mapping) else {}
            ckey = str(val.get("corpus_key") or pending["corpus_key"])
            publish_active_panels(state)
            _complete_tc_text(
                tc,
                f"Saved corpus '{ckey}' ({val.get('source_count', 0)} sources, "
                f"{val.get('span_count', 0)} spans, {val.get('note_count', 0)} notes, "
                f"{val.get('blob_count', 0)} text blobs). Import in any fresh session with import_corpus({ckey!r}).",
                event.ts,
                emit,
            )
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == "save_corpus":
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "save_corpus":
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


class ListCorpora(Tool):
    """List saved research corpora available for import in the current project."""

    name = "list_corpora"
    group = "Science Workbench"
    io_tag = TAG_CORPUS_LIST
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"config"}
    writes: set[str] = set()

    def call(self, state: State) -> str:
        """List all saved corpora in the active project (keyed by ``project + corpus_key``)."""
        raise NotImplementedError("ListCorpora executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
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
            if isinstance(event, IoFailed):
                _complete_tc_text(tc, f"ERROR: {event.error}", event.ts, emit, error=True)
                return
            val = event.value if isinstance(event.value, Mapping) else {}
            corpora = val.get("corpora") or []
            proj = str(val.get("project_name") or _project_name(state))
            if not corpora:
                _complete_tc_text(
                    tc,
                    f"No saved corpora found in project '{proj}'. Use save_corpus(corpus_key=...) to save one.",
                    event.ts,
                    emit,
                )
                return
            lines = [f"Saved corpora in project '{proj}' ({len(corpora)}):"]
            for item in corpora:
                lines.append(
                    f"- {item['corpus_key']} | {item['sources']} sources "
                    f"({item['verified_sources']} verified, {item['fulltext_sources']} full-text) | "
                    f"{item['spans']} spans | {item['notes']} notes | updated {item.get('updated_at', '')}"
                )
            lines.append("Use import_corpus(corpus_key) to load a corpus into this session.")
            _complete_tc_text(tc, "\n".join(lines), event.ts, emit)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == "list_corpora":
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "list_corpora":
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


class ImportCorpus(Tool):
    """Import a saved project corpus (sources, full-text/abstract buffers, spans, notes) into the current session."""

    name = "import_corpus"
    group = "Science Workbench"
    io_tag = TAG_CORPUS_IMPORT
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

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
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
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

            durable = workbench_state(state)
            rt = workbench_runtime(state)
            target_key = effective_corpus_key(state, durable)
            op = state.io.submit(
                ImportCorpusRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    source_corpus_key=src_key,
                    target_corpus_key=target_key,
                ),
                tag=self.io_tag,
                meta={"source_corpus_key": src_key},
            )
            rt.corpus_ops[op] = {
                "op_type": "import_corpus",
                "tc": tc,
                "source_corpus_key": src_key,
                "mode": mode,
            }
            tc._owner = self
            tc.waiting_op = op
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != "import_corpus":
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
            if isinstance(event, IoFailed):
                _complete_tc_text(tc, f"ERROR: {event.error}", event.ts, emit, error=True)
                return
            payload = event.value
            if not isinstance(payload, Mapping) or payload.get("status") != "complete":
                detail = payload.get("message", "Failed to import corpus.") if isinstance(payload, Mapping) else "Invalid driver response."
                _complete_tc_text(tc, f"ERROR: {detail}", event.ts, emit, error=True)
                return

            msg = apply_imported_corpus(
                state,
                manifest=payload.get("manifest") or {},
                blobs_by_rel=payload.get("blobs_by_rel") or {},
                source_corpus_key=str(pending["source_corpus_key"]),
                mode=str(pending["mode"]),
            )
            emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
            _complete_tc_text(tc, msg, event.ts, emit)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == "import_corpus":
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "import_corpus":
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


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
