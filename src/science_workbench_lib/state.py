"""Durable & ephemeral state models, downgrade policy, regex spans, and BibTeX export."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any

from science_workbench_lib._compat import DurableSpec, OpId, State, internal_panel_uri

from science_workbench_lib.config import (
    DEFAULT_MAX_SPAN_CHARS,
    ScienceWorkbenchConfig,
)

PLUGIN_ID = "science_workbench"
DURABLE_KEY = "science_workbench"
RUNTIME_KEY = "science_workbench"
SPAN_BUFFER_PREFIX = "scispan_"
REF_BUFFER_PREFIX = "ref_"
NOTE_BUFFER_PREFIX = "scinote_"
SCIENCE_SOURCES_BUFFER_ID = "science_sources"
SCIENCE_SPANS_BUFFER_ID = "science_spans"
SCIENCE_NOTES_BUFFER_ID = "science_notes"
SCIENCE_INDEX_BUFFER_IDS: frozenset[str] = frozenset(
    {
        SCIENCE_SOURCES_BUFFER_ID,
        SCIENCE_SPANS_BUFFER_ID,
        SCIENCE_NOTES_BUFFER_ID,
    }
)
PANEL_SOURCES_ID = "science.sources"
PANEL_CATALOG_ID = "science.catalog"

VALID_VERIFICATION_STATUSES: tuple[str, ...] = (
    "unverified",
    "verifying",
    "verified",
    "partial",
    "unverifiable",
    "conflict",
    "failed",
)
# Backward-compatible alias for manual/UI lookups.
VALID_SOURCE_STATUSES: tuple[str, ...] = VALID_VERIFICATION_STATUSES

VALID_ACCESS_TIERS: tuple[str, ...] = ("none", "abstract_only", "full_text")
VALID_CLAIM_STATUSES: tuple[str, ...] = ("unverified", "supported", "disputed", "stale")
VALID_TARGET_BUFFERS: tuple[str, ...] = ("fulltext", "abstract")
VALID_ACTIVE_VIEWS: tuple[str, ...] = ("split", "full", "none")
VALID_SOURCES_TABS: tuple[str, ...] = ("sources", "claims", "notes")
VALID_CATALOG_TABS: tuple[str, ...] = ("all", "pinned", "claims", "bibtex")

SUBSTANTIVE_METADATA_FIELDS: frozenset[str] = frozenset(
    {"title", "authors", "year", "venue", "doi", "url", "local_path"}
)
SUBSTANTIVE_TEXT_FIELDS: frozenset[str] = frozenset({"abstract", "fulltext"})
DOWNGRADE_ELIGIBLE_STATUSES: frozenset[str] = frozenset(
    {"verified", "partial", "conflict", "unverifiable", "failed"}
)

MAX_REGEX_PATTERN_LEN = 2000
MAX_VERIFICATION_LOG_ENTRIES = 20

_REF_BUFFER_RE = re.compile(r"^ref_(src_\d+)_(abstract|fulltext)$")
_NOTE_BUFFER_RE = re.compile(r"^scinote_(note_\d+)$")
_EPHEMERAL_TEMP_PREFIXES: tuple[str, ...] = (
    "/tmp/",
    "/private/tmp/",
    "/var/tmp/",
    "/private/var/tmp/",
    "/var/folders/",
    "/private/var/folders/",
    "/dev/shm/",
)


def is_ephemeral_temp_path(path: str) -> bool:
    """Return True if *path* points inside a standard OS scratch/temp directory (pure Sans-I/O)."""
    raw = str(path or "").strip()
    if not raw:
        return False
    norm = raw.replace("\\", "/")
    lower = norm.lower()
    for prefix in _EPHEMERAL_TEMP_PREFIXES:
        if lower.startswith(prefix) or lower == prefix.rstrip("/"):
            return True
    if "/appdata/local/temp/" in lower or lower.endswith("/appdata/local/temp"):
        return True
    return False


def encode_json(value: Any) -> str:
    """Serialize *value* as deterministic UTF-8 JSON without NaN."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def count_lines(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def source_uri(source_id: str) -> str:
    """Return internal ``azo://`` URI targeting a source item in ``science.sources``."""
    return internal_panel_uri(PANEL_SOURCES_ID, item_id=source_id)


def span_uri(span_id: str) -> str:
    """Return internal ``azo://`` URI targeting a span/claim item in ``science.sources``."""
    return internal_panel_uri(PANEL_SOURCES_ID, tab_id="claims", item_id=span_id)


def note_uri(note_id: str) -> str:
    """Return internal ``azo://`` URI targeting a note item in ``science.sources``."""
    return internal_panel_uri(PANEL_SOURCES_ID, tab_id="notes", item_id=note_id)


def source_link(source_id: str) -> str:
    """Return clickable Markdown link for a registered source (for UI rendering)."""
    return f"[{source_id}]({source_uri(source_id)})"


def span_link(span_id: str) -> str:
    """Return clickable Markdown link for an attributed claim/span (for UI rendering)."""
    return f"[{span_id}]({span_uri(span_id)})"


def note_link(note_id: str) -> str:
    """Return clickable Markdown link for a synthesis note (for UI rendering)."""
    return f"[{note_id}]({note_uri(note_id)})"


def span_buffer_id(span_id: str) -> str:
    """Return the readonly special buffer ID for an attributed span."""
    return f"{SPAN_BUFFER_PREFIX}{span_id}"


def note_buffer_id(note_id: str) -> str:
    """Return the readonly special buffer ID for a research note."""
    return f"{NOTE_BUFFER_PREFIX}{note_id}"


def ref_abstract_buffer_id(source_id: str) -> str:
    """Return the readonly special buffer ID for a source's tracked abstract."""
    return f"{REF_BUFFER_PREFIX}{source_id}_abstract"


def ref_fulltext_buffer_id(source_id: str) -> str:
    """Return the readonly special buffer ID for a source's tracked full text."""
    return f"{REF_BUFFER_PREFIX}{source_id}_fulltext"


def ref_buffer_id(source_id: str, kind: str) -> str:
    """Return the readonly special buffer ID for ``kind`` (``'fulltext'`` or ``'abstract'``)."""
    clean = validate_target_buffer(kind)
    return ref_fulltext_buffer_id(source_id) if clean == "fulltext" else ref_abstract_buffer_id(source_id)


# ---------------------------------------------------------------------------
# Durable & Ephemeral State
# ---------------------------------------------------------------------------


@dataclass
class ScienceWorkbenchState:
    """Durable per-session state for Science Workbench."""

    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    spans: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: dict[str, dict[str, Any]] = field(default_factory=dict)
    span_buffers: dict[str, str] = field(default_factory=dict)
    corpus_key: str = ""
    active_jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    scan_plans: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_reader_reports: list[dict[str, Any]] = field(default_factory=list)
    active_view: str = "split"
    last_docked_view: str = "split"
    active_sources_tab: str = "sources"
    active_catalog_tab: str = "all"
    next_source_num: int = 1
    next_span_num: int = 1
    next_note_num: int = 1
    next_job_num: int = 1
    opened_seq: int = 0


def _fork_science_workbench_state(durable: ScienceWorkbenchState) -> ScienceWorkbenchState:
    """Copy durable corpus state on fork while clearing parent-owned live/queued worker jobs."""
    copied = copy.deepcopy(durable)
    copied.active_jobs = {}
    copied.scan_plans = {}
    copied.pending_reader_reports = []
    return copied


SCIENCE_WORKBENCH_DURABLE_SPEC = DurableSpec(
    name=DURABLE_KEY,
    cls=ScienceWorkbenchState,
    version=1,
    on_fork=_fork_science_workbench_state,
)


@dataclass
class ScienceWorkbenchRuntime:
    """Strictly ephemeral per-session runtime tracking for Science Workbench."""

    clip_ops: dict[OpId, dict[str, Any]] = field(default_factory=dict)
    export_ops: dict[OpId, str] = field(default_factory=dict)
    corpus_ops: dict[OpId, dict[str, Any]] = field(default_factory=dict)
    job_ops: dict[OpId, str] = field(default_factory=dict)
    cancel_ops: dict[OpId, str] = field(default_factory=dict)
    observe_ops: dict[OpId, str] = field(default_factory=dict)
    reobserve_timers: dict[OpId, tuple[str, int]] = field(default_factory=dict)
    reobserve_attempts: dict[str, int] = field(default_factory=dict)
    # Ephemeral citation-rendering cache (keyed by exact registered ID frozensets; never serialized).
    citation_cache_sets: tuple[frozenset[str], frozenset[str], frozenset[str]] | None = None
    citation_cache: dict[str, tuple[str, frozenset[str]]] = field(default_factory=dict)
    citation_cache_chars: int = 0
    # Set when mid-batch CAS mutations defer panel publish / RenderRequested until the last op settles.
    cas_render_deferred: bool = False
    reconciled_key: tuple[str, int] | None = None
    ref_texts: dict[str, str] = field(default_factory=dict)
    ref_blob_shas: dict[str, str] = field(default_factory=dict)
    config: ScienceWorkbenchConfig = field(default_factory=ScienceWorkbenchConfig)
    config_path: str = ""
    config_warning: str = ""
    config_loaded: bool = False
    hydrated_key: tuple[str, int] | None = None
    # CAS-backed shared corpus & conditional RLM bridge runtime fields
    corpus_cas_version: int = 0
    root_session_id: str = ""
    is_rlm_bridge: bool = False
    rlm_binding_checked: bool = False
    rlm_science_bound: bool = False
    rlm_readonly: bool = False
    binding_ops: dict[OpId, str] = field(default_factory=dict)
    synced_tool_calls: set[str] = field(default_factory=set)
    pending_buffer_reads: dict[OpId, Any] = field(default_factory=dict)
    verifier_pool_ops: dict[OpId, dict[str, Any]] = field(default_factory=dict)
    verifier_drain_timer: OpId | None = None
    scan_runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    scan_llm_ops: dict[OpId, tuple[str, str]] = field(default_factory=dict)
    async_job_seq: int = 0
    background_status_active: bool = False
    pending_dev_reload: bool = False
    pending_dev_reload_note: str = ""
    parent_transcript_sha: str = ""
    parent_transcript_inflight_op: OpId | None = None
    parent_transcript_inflight_sha: str = ""
    parent_transcript_dirty: bool = False
    parent_transcript_seq: int = 0


def workbench_state(state: State) -> ScienceWorkbenchState:
    """Return the durable ``ScienceWorkbenchState`` registered under ``science_workbench``."""
    if hasattr(state, "register_durable_spec") and DURABLE_KEY not in getattr(state, "_durable_specs", {}):
        state.register_durable_spec(SCIENCE_WORKBENCH_DURABLE_SPEC)
    durable = state.durable(DURABLE_KEY, ScienceWorkbenchState)
    # Normalize any legacy records loaded from older checkpoints.
    for src in durable.sources.values():
        normalize_source_record_inplace(src)
    return durable


def workbench_runtime(state: State) -> ScienceWorkbenchRuntime:
    """Return the ephemeral per-session ``ScienceWorkbenchRuntime``."""
    return state.runtime(RUNTIME_KEY, ScienceWorkbenchRuntime)


def workbench_config(state: State) -> ScienceWorkbenchConfig:
    """Return the currently loaded ``ScienceWorkbenchConfig`` (or defaults before IO finishes)."""
    return workbench_runtime(state).config


def span_buffer_provider(state: State, buffer_id: str) -> str | None:
    """Readonly special-buffer provider for ``scispan_*`` attributed spans."""
    return workbench_state(state).span_buffers.get(buffer_id)


def ref_buffer_provider(state: State, buffer_id: str) -> str | None:
    """Readonly special-buffer provider for ``ref_src_XX_{abstract,fulltext}``."""
    rt = workbench_runtime(state)
    text = rt.ref_texts.get(buffer_id)
    if text is not None:
        return text
    match = _REF_BUFFER_RE.match(str(buffer_id or "").strip())
    if not match:
        return None
    source_id, kind = match.group(1), match.group(2)
    src = workbench_state(state).sources.get(source_id)
    if src is None:
        return None
    if kind == "abstract":
        abstract = str(src.get("abstract") or "")
        return abstract if abstract.strip() else None
    return None


def _format_note_buffer(note: Mapping[str, Any]) -> str:
    nid = str(note.get("id") or "")
    title = str(note.get("title") or "")
    created = str(note.get("created_at") or "")
    linked = [str(s) for s in (note.get("source_ids") or ()) if str(s).strip()]
    lines = [f"# [{nid}] {title}"]
    if created:
        lines.append(f"created_at: {created}")
    lines.append(f"linked_sources: {', '.join(linked) if linked else '(none)'}")
    lines.append(f"buffer: {note_buffer_id(nid)}")
    lines.append("")
    lines.append(str(note.get("body") or ""))
    return "\n".join(lines).rstrip() + "\n"


def note_buffer_provider(state: State, buffer_id: str) -> str | None:
    """Readonly special-buffer provider for ``scinote_note_XX`` research notes."""
    match = _NOTE_BUFFER_RE.match(str(buffer_id or "").strip())
    if not match:
        return None
    note_id = match.group(1)
    note = workbench_state(state).notes.get(note_id)
    if note is None:
        return None
    return _format_note_buffer(note)


def render_sources_index_buffer(durable: ScienceWorkbenchState, corpus_key: str) -> str:
    """Render ``science_sources`` corpus catalog from pure ``ScienceWorkbenchState``."""
    ckey = str(corpus_key or durable.corpus_key or "default")
    st = workbench_stats(durable)
    lines = [
        f"# Science Workbench Sources Index (corpus={ckey})",
        (
            f"Summary: {st['sources']} sources "
            f"({st['verified_sources']} verified, {st['fulltext_sources']} full-text, "
            f"{st['spans']} spans, {st['notes']} notes)"
        ),
        "",
    ]
    if not durable.sources:
        lines.append("(No sources registered yet.)")
        return "\n".join(lines) + "\n"

    for sid, src in durable.sources.items():
        vstatus = str(src.get("verification_status") or "unverified")
        tier = str(src.get("access_tier") or "none")
        pin = " [pinned]" if src.get("pinned") else ""
        title = str(src.get("title") or "")
        authors = str(src.get("authors") or "")
        year = src.get("year")
        venue = str(src.get("venue") or "")
        doi = str(src.get("doi") or "")
        url = str(src.get("url") or "")
        local_path = str(src.get("local_path") or "")
        tags = [str(t) for t in (src.get("tags") or ()) if str(t).strip()]
        bufs: list[str] = []
        if src.get("fulltext_sha256"):
            bufs.append(
                f"{ref_fulltext_buffer_id(sid)} ({int(src.get('fulltext_chars') or 0):,} chars, "
                f"{int(src.get('fulltext_lines') or 0):,} lines)"
            )
        if src.get("abstract_sha256") or src.get("abstract"):
            abs_chars = int(src.get("abstract_chars") or len(str(src.get("abstract") or "")))
            bufs.append(f"{ref_abstract_buffer_id(sid)} ({abs_chars:,} chars)")
        sp_count = len(spans_for_source(durable, sid))
        nt_count = len(notes_for_source(durable, sid))

        lines.append(f"## [{sid}]{pin} [{vstatus} | {tier}] {title}")
        meta_parts: list[str] = []
        if authors:
            meta_parts.append(f"authors: {authors}")
        if year is not None and str(year).strip():
            meta_parts.append(f"year: {year}")
        if venue:
            meta_parts.append(f"venue: {venue}")
        if meta_parts:
            lines.append("  " + " | ".join(meta_parts))
        id_parts: list[str] = []
        if doi:
            id_parts.append(f"doi: {doi}")
        if url:
            id_parts.append(f"url: {url}")
        if local_path and not is_ephemeral_temp_path(local_path):
            id_parts.append(f"local_path: {local_path}")
        if id_parts:
            lines.append("  " + " | ".join(id_parts))
        if tags:
            lines.append(f"  tags: {', '.join(tags)}")
        lines.append(
            f"  buffers: {'; '.join(bufs) if bufs else '(none)'} | spans: {sp_count} | notes: {nt_count}"
        )
        findings = str(src.get("findings") or "").strip()
        if findings:
            lines.append(f"  findings: {findings}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_spans_index_buffer(durable: ScienceWorkbenchState, corpus_key: str) -> str:
    """Render ``science_spans`` claims & spans index from pure ``ScienceWorkbenchState``."""
    ckey = str(corpus_key or durable.corpus_key or "default")
    st = workbench_stats(durable)
    lines = [
        f"# Science Workbench Claims & Spans Index (corpus={ckey})",
        (
            f"Summary: {st['spans']} spans "
            f"({st['supported_spans']} supported, {st['disputed_spans']} disputed, "
            f"{st['stale_spans']} stale)"
        ),
        "",
    ]
    if not durable.spans:
        lines.append("(No spans attributed yet.)")
        return "\n".join(lines) + "\n"

    for sp_id, sp in durable.spans.items():
        sid = str(sp.get("source_id") or "")
        vstatus = str(sp.get("verification_status") or "unverified")
        loc = str(sp.get("location") or "").strip()
        target_buf = str(sp.get("target_buffer") or "fulltext")
        buf_id = span_buffer_id(sp_id)
        claim = str(sp.get("claim") or "").strip()
        quote = str(sp.get("quote") or "").strip()
        rationale = str(sp.get("verification_rationale") or "").strip()
        stale_reason = str(sp.get("stale_reason") or "").strip()
        loc_part = f" | location: {loc}" if loc else ""
        lines.append(f"## [{sp_id}] [{vstatus}] source={sid} ({target_buf}) buffer={buf_id}{loc_part}")
        lines.append(f"claim: {claim}")
        if stale_reason:
            lines.append(f"stale_reason: {stale_reason}")
        if rationale:
            lines.append(f"rationale: {rationale}")
        if quote:
            lines.append(f"quote:\n{quote}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_notes_index_buffer(durable: ScienceWorkbenchState, corpus_key: str) -> str:
    """Render ``science_notes`` research notes index from pure ``ScienceWorkbenchState``."""
    ckey = str(corpus_key or durable.corpus_key or "default")
    lines = [
        f"# Science Workbench Research Notes Index (corpus={ckey})",
        f"Summary: {len(durable.notes)} research note(s)",
        "",
    ]
    if not durable.notes:
        lines.append("(No research notes recorded yet.)")
        return "\n".join(lines) + "\n"

    for nid, note in durable.notes.items():
        linked = [str(s) for s in (note.get("source_ids") or ()) if str(s).strip()]
        created = str(note.get("created_at") or "")
        lines.append(f"## [{nid}] {note.get('title', '')}")
        lines.append(
            f"buffer: {note_buffer_id(nid)} | linked_sources: {', '.join(linked) if linked else '(none)'}"
            + (f" | created_at: {created}" if created else "")
        )
        lines.append("")
        lines.append(str(note.get("body") or ""))
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_virtual_buffer(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    buffer_id: str,
    *,
    corpus_key: str = "",
) -> str | None:
    """Render any Science Workbench readonly virtual buffer from pure state + runtime."""
    bid = str(buffer_id or "").strip()
    if not bid:
        return None
    ckey = str(corpus_key or durable.corpus_key or "default")
    if bid == SCIENCE_SOURCES_BUFFER_ID:
        return render_sources_index_buffer(durable, ckey)
    if bid == SCIENCE_SPANS_BUFFER_ID:
        return render_spans_index_buffer(durable, ckey)
    if bid == SCIENCE_NOTES_BUFFER_ID:
        return render_notes_index_buffer(durable, ckey)
    if bid.startswith(SPAN_BUFFER_PREFIX):
        return durable.span_buffers.get(bid)
    if bid.startswith(REF_BUFFER_PREFIX):
        text = rt.ref_texts.get(bid)
        if text is not None:
            return text
        match = _REF_BUFFER_RE.match(bid)
        if not match:
            return None
        source_id, kind = match.group(1), match.group(2)
        src = durable.sources.get(source_id)
        if src is None:
            return None
        if kind == "abstract":
            abstract = str(src.get("abstract") or "")
            return abstract if abstract.strip() else None
        return None
    if bid.startswith(NOTE_BUFFER_PREFIX):
        match = _NOTE_BUFFER_RE.match(bid)
        if not match:
            return None
        note = durable.notes.get(match.group(1))
        if note is None:
            return None
        return _format_note_buffer(note)
    return None


def sources_index_buffer_provider(state: State) -> str:
    """Readonly special-buffer provider for ``science_sources`` corpus catalog."""
    durable = workbench_state(state)
    ckey = effective_corpus_key(state, durable)
    return render_sources_index_buffer(durable, ckey)


def spans_index_buffer_provider(state: State) -> str:
    """Readonly special-buffer provider for ``science_spans`` claims & spans index."""
    durable = workbench_state(state)
    ckey = effective_corpus_key(state, durable)
    return render_spans_index_buffer(durable, ckey)


def notes_index_buffer_provider(state: State) -> str:
    """Readonly special-buffer provider for ``science_notes`` research notes index."""
    durable = workbench_state(state)
    ckey = effective_corpus_key(state, durable)
    return render_notes_index_buffer(durable, ckey)


def bind_span_namespace(state: State) -> None:
    """Register readonly science index buffers and ``scispan_``/``ref_``/``scinote_`` namespaces."""
    bm = getattr(state, "buffer_manager", None)
    if bm is not None:
        bm.register_special_buffer(SCIENCE_SOURCES_BUFFER_ID, sources_index_buffer_provider, replace=True)
        bm.register_special_buffer(SCIENCE_SPANS_BUFFER_ID, spans_index_buffer_provider, replace=True)
        bm.register_special_buffer(SCIENCE_NOTES_BUFFER_ID, notes_index_buffer_provider, replace=True)
        bm.register_special_buffer_namespace(SPAN_BUFFER_PREFIX, span_buffer_provider, replace=True)
        bm.register_special_buffer_namespace(REF_BUFFER_PREFIX, ref_buffer_provider, replace=True)
        bm.register_special_buffer_namespace(NOTE_BUFFER_PREFIX, note_buffer_provider, replace=True)


bind_science_namespaces = bind_span_namespace


def next_opened_seq(durable: ScienceWorkbenchState) -> int:
    """Monotonically increment and return ``opened_seq``."""
    durable.opened_seq += 1
    return durable.opened_seq


def effective_corpus_key(state: State, durable: ScienceWorkbenchState | None = None) -> str:
    """Return the active corpus key, defaulting lazily to the root/current session ID."""
    dur = durable if durable is not None else workbench_state(state)
    if dur.corpus_key and str(dur.corpus_key).strip():
        return str(dur.corpus_key).strip()
    root_sid = effective_root_session_id(state)
    if root_sid:
        dur.corpus_key = root_sid
        return root_sid
    dur.corpus_key = "default"
    return "default"


def effective_root_session_id(state: State) -> str:
    """Return the primary (root) session ID for this session tree.

    On a root ``science`` session this is its own ``session_id``; on any descendant RLM
    (at arbitrary nesting depth) this is ``rlm_state(state).root_session_id``.
    """
    rt = workbench_runtime(state)
    if rt.root_session_id:
        return rt.root_session_id
    try:
        from agent_zoo.core.feature_state import rlm_state, session_state

        r_root = str(rlm_state(state).root_session_id or "").strip()
        if r_root:
            return r_root
        sid = str(session_state(state).session_id or "").strip()
        if sid:
            return sid
    except Exception:
        pass
    return ""


def science_tools_available(
    state: State,
    *,
    write: bool = True,
    bridge_only: bool = False,
) -> bool:
    """Return True when Science Workbench tools should be exposed on ``state``."""
    rt = workbench_runtime(state)
    is_bridge = bool(bridge_only or rt.is_rlm_bridge)
    if not is_bridge:
        return True
    if not rt.rlm_science_bound:
        return False
    if write and rt.rlm_readonly:
        return False
    return True


def is_science_buffer_id(buffer_id: str) -> bool:
    """Return True if ``buffer_id`` targets a live Science Workbench readonly buffer."""
    clean = str(buffer_id or "").strip()
    if not clean:
        return False
    return (
        clean in SCIENCE_INDEX_BUFFER_IDS
        or clean.startswith(REF_BUFFER_PREFIX)
        or clean.startswith(SPAN_BUFFER_PREFIX)
        or clean.startswith(NOTE_BUFFER_PREFIX)
    )


def known_blob_shas(state: State) -> dict[str, str]:
    """Return cached ``buffer_id -> sha256`` map for currently hydrated ``ref_*`` texts."""
    rt = workbench_runtime(state)
    out: dict[str, str] = {}
    for buf_id, text in rt.ref_texts.items():
        sha = rt.ref_blob_shas.get(buf_id)
        if not sha:
            sha = sha256_text(text)
            rt.ref_blob_shas[buf_id] = sha
        out[buf_id] = sha
    return out


def build_corpus_seed(state: State) -> tuple[dict[str, Any] | None, dict[str, str]]:
    """Build an optional initial CAS seed from legacy in-memory ``ScienceWorkbenchState``."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    if not (durable.sources or durable.spans or durable.notes):
        return None, {}
    seed_manifest = {
        "schema": "azo.science-corpus",
        "version": 2,
        "cas_version": max(1, int(rt.corpus_cas_version or 1)),
        "corpus_key": effective_corpus_key(state, durable),
        "sources": {k: dict(v) for k, v in durable.sources.items()},
        "spans": {k: dict(v) for k, v in durable.spans.items()},
        "notes": {k: dict(v) for k, v in durable.notes.items()},
        "span_buffers": dict(durable.span_buffers),
        "next_source_num": durable.next_source_num,
        "next_span_num": durable.next_span_num,
        "next_note_num": durable.next_note_num,
    }
    seed_blobs = {k: v for k, v in rt.ref_texts.items() if isinstance(v, str) and v}
    return seed_manifest, seed_blobs


def apply_cas_snapshot(
    state: State,
    *,
    cas_version: int,
    manifest: Mapping[str, Any] | None,
    blobs: Mapping[str, str] | None = None,
    removed_buffers: Iterable[str] = (),
) -> bool:
    """Apply a CAS-committed corpus manifest and delta blobs to local cached state.

    Returns True if the local cached mirror changed.
    """
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    changed = False

    if manifest is not None:
        in_sources = manifest.get("sources") if isinstance(manifest.get("sources"), Mapping) else {}
        in_spans = manifest.get("spans") if isinstance(manifest.get("spans"), Mapping) else {}
        in_notes = manifest.get("notes") if isinstance(manifest.get("notes"), Mapping) else {}
        in_span_bufs = manifest.get("span_buffers") if isinstance(manifest.get("span_buffers"), Mapping) else None

        new_sources: dict[str, dict[str, Any]] = {}
        for k, raw in in_sources.items():
            if isinstance(raw, Mapping):
                rec = dict(raw)
                normalize_source_record_inplace(rec)
                new_sources[str(k)] = rec

        new_spans = {str(k): dict(v) for k, v in in_spans.items() if isinstance(v, Mapping)}
        new_notes = {str(k): dict(v) for k, v in in_notes.items() if isinstance(v, Mapping)}

        if (
            int(cas_version or 0) != int(rt.corpus_cas_version or 0)
            or new_sources != durable.sources
            or new_spans != durable.spans
            or new_notes != durable.notes
        ):
            changed = True

        # Update dicts in-place so existing references to durable.sources[sid] stay fresh.
        for dead_k in list(durable.sources):
            if dead_k not in new_sources:
                durable.sources.pop(dead_k, None)
        for k, rec in new_sources.items():
            if k in durable.sources:
                durable.sources[k].clear()
                durable.sources[k].update(rec)
            else:
                durable.sources[k] = rec

        for dead_k in list(durable.spans):
            if dead_k not in new_spans:
                durable.spans.pop(dead_k, None)
        for k, rec in new_spans.items():
            if k in durable.spans:
                durable.spans[k].clear()
                durable.spans[k].update(rec)
            else:
                durable.spans[k] = rec

        for dead_k in list(durable.notes):
            if dead_k not in new_notes:
                durable.notes.pop(dead_k, None)
        for k, rec in new_notes.items():
            if k in durable.notes:
                durable.notes[k].clear()
                durable.notes[k].update(rec)
            else:
                durable.notes[k] = rec

        if in_span_bufs is not None:
            durable.span_buffers = {str(k): str(v) for k, v in in_span_bufs.items()}
        else:
            # Rebuild span buffers for spans that have materialized text.
            rebuilt: dict[str, str] = {}
            for sp_id, sp in durable.spans.items():
                buf_id = str(sp.get("buffer_id") or "")
                if buf_id and sp.get("quoted_text"):
                    rebuilt[buf_id] = _build_regex_span_buffer_json(sp)
            durable.span_buffers = rebuilt

        if manifest.get("next_source_num") is not None:
            durable.next_source_num = max(1, int(manifest["next_source_num"]))
        if manifest.get("next_span_num") is not None:
            durable.next_span_num = max(1, int(manifest["next_span_num"]))
        if manifest.get("next_note_num") is not None:
            durable.next_note_num = max(1, int(manifest["next_note_num"]))
        ckey = str(manifest.get("corpus_key") or "").strip()
        if ckey and not durable.corpus_key:
            durable.corpus_key = ckey

    for buf_id in removed_buffers:
        if buf_id in rt.ref_texts:
            rt.ref_texts.pop(buf_id, None)
            rt.ref_blob_shas.pop(buf_id, None)
            changed = True

    if blobs:
        for buf_id, text in blobs.items():
            if not isinstance(text, str):
                continue
            sha = sha256_text(text)
            if rt.ref_blob_shas.get(buf_id) != sha or rt.ref_texts.get(buf_id) != text:
                rt.ref_texts[buf_id] = text
                rt.ref_blob_shas[buf_id] = sha
                changed = True

    # Ensure inline abstracts are mirrored into ref_texts if no blob text is cached yet.
    for sid, src in durable.sources.items():
        abs_buf = ref_abstract_buffer_id(sid)
        abs_txt = str(src.get("abstract") or "").strip()
        if abs_txt and abs_buf not in rt.ref_texts:
            rt.ref_texts[abs_buf] = abs_txt
            rt.ref_blob_shas[abs_buf] = sha256_text(abs_txt)

    if int(cas_version or 0) > int(rt.corpus_cas_version or 0):
        rt.corpus_cas_version = int(cas_version)
        changed = True
    elif cas_version and rt.corpus_cas_version != int(cas_version):
        rt.corpus_cas_version = int(cas_version)

    if changed:
        state.dirty = True
    return changed


# ---------------------------------------------------------------------------
# Normalization, Validation & Downgrade Policy (Pure Sans-I/O)
# ---------------------------------------------------------------------------


def normalize_tags(tags: Any) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw_items = [part.strip() for part in tags.split(",")]
    elif isinstance(tags, Iterable):
        raw_items = [str(item).strip() for item in tags]
    else:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_items:
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def validate_verification_status(status: str) -> str:
    norm = str(status or "unverified").strip().lower()
    # Map legacy "reading" status cleanly to "unverified" when migrating old checkpoints.
    if norm == "reading":
        return "unverified"
    if norm not in VALID_VERIFICATION_STATUSES:
        raise ValueError(
            f"Invalid verification_status {status!r}; expected one of {', '.join(VALID_VERIFICATION_STATUSES)}."
        )
    return norm


validate_source_status = validate_verification_status


def validate_access_tier(tier: str) -> str:
    norm = str(tier or "none").strip().lower()
    if norm not in VALID_ACCESS_TIERS:
        raise ValueError(
            f"Invalid access_tier {tier!r}; expected one of {', '.join(VALID_ACCESS_TIERS)}."
        )
    return norm


def validate_claim_status(status: str) -> str:
    norm = str(status or "unverified").strip().lower()
    if norm not in VALID_CLAIM_STATUSES:
        raise ValueError(
            f"Invalid verification_status {status!r}; expected one of {', '.join(VALID_CLAIM_STATUSES)}."
        )
    return norm


def validate_target_buffer(target_buffer: str) -> str:
    norm = str(target_buffer or "fulltext").strip().lower()
    if norm in ("full_text", "fulltext", "full"):
        return "fulltext"
    if norm in ("abstract", "abs"):
        return "abstract"
    raise ValueError(
        f"Invalid target_buffer {target_buffer!r}; expected 'fulltext' or 'abstract'."
    )


def compute_access_tier(src: Mapping[str, Any]) -> str:
    """Compute orthogonal ``access_tier`` from tracked full-text and abstract buffers."""
    if str(src.get("fulltext_sha256") or "").strip():
        return "full_text"
    if str(src.get("abstract_sha256") or "").strip() or str(src.get("abstract") or "").strip():
        return "abstract_only"
    return "none"


def append_verification_log(
    src: dict[str, Any],
    *,
    status: str,
    actor: str,
    reason: str = "",
    access_tier: str | None = None,
    changed_fields: Iterable[str] | None = None,
    sources_consulted: Iterable[str] | None = None,
) -> None:
    """Append a bounded provenance audit entry to ``src['verification_log']``."""
    log = src.get("verification_log")
    if not isinstance(log, list):
        log = []
        src["verification_log"] = log
    entry: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "status": status,
        "access_tier": access_tier or compute_access_tier(src),
        "actor": str(actor or "system").strip(),
    }
    if reason:
        entry["reason"] = str(reason).strip()
    if changed_fields:
        entry["changed_fields"] = [str(f) for f in changed_fields]
    if sources_consulted:
        entry["sources_consulted"] = [str(u) for u in sources_consulted if str(u).strip()]
    log.append(entry)
    if len(log) > MAX_VERIFICATION_LOG_ENTRIES:
        del log[:-MAX_VERIFICATION_LOG_ENTRIES]


MAX_READER_LOG_ENTRIES = 20


def append_reader_log(
    src: dict[str, Any],
    *,
    job_id: str,
    status: str,
    buffer_kind: str = "fulltext",
    question_count: int = 0,
    buffer_id: str = "",
    summary: str = "",
    error: str = "",
) -> None:
    """Append a bounded reader-run record to ``src['reader_log']``."""
    log = src.get("reader_log")
    if not isinstance(log, list):
        log = []
        src["reader_log"] = log
    entry: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "job_id": str(job_id or "").strip(),
        "status": str(status or "completed").strip(),
        "buffer_kind": str(buffer_kind or "fulltext").strip(),
        "question_count": int(question_count or 0),
    }
    if buffer_id:
        entry["buffer_id"] = str(buffer_id).strip()
    if summary:
        entry["summary"] = str(summary).strip()[:240]
    if error:
        entry["error"] = str(error).strip()[:240]
    log.append(entry)
    if len(log) > MAX_READER_LOG_ENTRIES:
        del log[:-MAX_READER_LOG_ENTRIES]


def normalize_source_record_inplace(src: dict[str, Any]) -> dict[str, Any]:
    """Ensure a source record (including legacy checkpoints) has all v2 orthogonal fields."""
    raw_vstatus = src.get("verification_status") or src.get("status") or "unverified"
    try:
        vstatus = validate_verification_status(str(raw_vstatus))
    except ValueError:
        vstatus = "unverified"
    src["verification_status"] = vstatus
    src["status"] = vstatus

    src.setdefault("source_format", "")
    src.setdefault("abstract_sha256", "")
    src.setdefault("abstract_chars", len(str(src.get("abstract") or "")))
    src.setdefault("abstract_lines", count_lines(str(src.get("abstract") or "")))
    src.setdefault("abstract_blob_rel", "")
    src.setdefault("fulltext_sha256", "")
    src.setdefault("fulltext_chars", 0)
    src.setdefault("fulltext_lines", 0)
    src.setdefault("fulltext_blob_rel", "")
    src.setdefault("verification_sources", [])
    src.setdefault("verification_summary", "")
    src.setdefault("verification_log", [])
    src.setdefault("reader_log", [])
    src.setdefault("last_reader_session_id", "")
    src.setdefault("last_reader_text_sha256", "")
    src.setdefault("last_reader_buffer", "")
    raw_fields = src.get("fields")
    if not isinstance(raw_fields, dict):
        src["fields"] = dict(raw_fields) if isinstance(raw_fields, Mapping) else {}

    if str(src.get("abstract") or "").strip() and not src.get("abstract_sha256"):
        abs_text = str(src["abstract"])
        src["abstract_sha256"] = sha256_text(abs_text)
        src["abstract_chars"] = len(abs_text)
        src["abstract_lines"] = count_lines(abs_text)

    src["access_tier"] = compute_access_tier(src)
    return src


def downgrade_source_if_needed(
    src: dict[str, Any],
    changed_fields: Iterable[str],
    *,
    reason: str = "",
    actor: str = "agent",
) -> tuple[bool, str]:
    """Downgrade ``verification_status`` to ``unverified`` if substantive metadata/text changed.

    Non-substantive annotations (``tags``, ``findings``, ``notes``, ``pinned``, ``citations``)
    never trigger a downgrade.

    Returns ``(downgraded, previous_status)``.
    """
    normalize_source_record_inplace(src)
    substantive = sorted(
        f for f in {str(k).strip() for k in changed_fields}
        if f in SUBSTANTIVE_METADATA_FIELDS or f in SUBSTANTIVE_TEXT_FIELDS
    )
    prior = str(src.get("verification_status") or "unverified")
    if not substantive or prior not in DOWNGRADE_ELIGIBLE_STATUSES:
        return False, prior

    src["verification_status"] = "unverified"
    src["status"] = "unverified"
    detail = reason or f"Substantive field(s) modified: {', '.join(substantive)}"
    src["verification_summary"] = f"Downgraded from {prior} to unverified ({detail})."
    append_verification_log(
        src,
        status="unverified",
        actor=actor,
        reason=f"Downgraded from {prior}: {detail}",
        changed_fields=substantive,
    )
    return True, prior


def allocate_source_id(durable: ScienceWorkbenchState) -> str:
    while True:
        candidate = f"src_{durable.next_source_num:02d}"
        durable.next_source_num += 1
        if candidate not in durable.sources:
            return candidate


def allocate_span_id(durable: ScienceWorkbenchState) -> str:
    while True:
        candidate = f"span_{durable.next_span_num:02d}"
        durable.next_span_num += 1
        if candidate not in durable.spans:
            return candidate


def allocate_note_id(durable: ScienceWorkbenchState) -> str:
    while True:
        candidate = f"note_{durable.next_note_num:02d}"
        durable.next_note_num += 1
        if candidate not in durable.notes:
            return candidate


def allocate_job_id(durable: ScienceWorkbenchState, prefix: str = "scijob") -> str:
    while True:
        candidate = f"{prefix}_{durable.next_job_num:03d}"
        durable.next_job_num += 1
        if candidate not in durable.active_jobs:
            return candidate


def create_source_record(
    durable: ScienceWorkbenchState,
    *,
    title: str,
    authors: str = "",
    year: int | None = None,
    venue: str = "",
    url: str = "",
    doi: str = "",
    local_path: str = "",
    abstract: str = "",
    findings: str = "",
    tags: Iterable[str] | str | None = None,
    verification_status: str = "unverified",
    status: str | None = None,
    pinned: bool = False,
    citations: int | None = None,
    notes: str = "",
    source_format: str = "",
    created_at: str | None = None,
) -> dict[str, Any]:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("title must be a non-empty string.")
    raw_status = status if status is not None else verification_status
    clean_status = validate_verification_status(raw_status)
    clean_year = int(year) if year is not None and str(year).strip() != "" else None
    clean_citations = int(citations) if citations is not None and str(citations).strip() != "" else None
    clean_abstract = str(abstract or "").strip()
    source_id = allocate_source_id(durable)
    record: dict[str, Any] = {
        "id": source_id,
        "title": clean_title,
        "authors": str(authors or "").strip(),
        "year": clean_year,
        "venue": str(venue or "").strip(),
        "url": str(url or "").strip(),
        "doi": str(doi or "").strip(),
        "local_path": str(local_path or "").strip(),
        "abstract": clean_abstract,
        "findings": str(findings or "").strip(),
        "tags": normalize_tags(tags),
        "verification_status": clean_status,
        "status": clean_status,
        "access_tier": "abstract_only" if clean_abstract else "none",
        "source_format": str(source_format or "").strip(),
        "abstract_sha256": sha256_text(clean_abstract) if clean_abstract else "",
        "abstract_chars": len(clean_abstract),
        "abstract_lines": count_lines(clean_abstract),
        "abstract_blob_rel": "",
        "fulltext_sha256": "",
        "fulltext_chars": 0,
        "fulltext_lines": 0,
        "fulltext_blob_rel": "",
        "verification_sources": [],
        "verification_summary": "",
        "verification_log": [],
        "reader_log": [],
        "last_reader_session_id": "",
        "last_reader_text_sha256": "",
        "last_reader_buffer": "",
        "pinned": bool(pinned),
        "citations": clean_citations,
        "notes": str(notes or "").strip(),
        "created_at": created_at or utc_now_iso(),
    }
    durable.sources[source_id] = record
    return record


def set_source_buffer_metadata(
    src: dict[str, Any],
    rt: ScienceWorkbenchRuntime,
    *,
    kind: str,
    text: str,
    sha256_hex: str | None = None,
    blob_rel: str = "",
    source_format: str = "",
) -> tuple[str, bool]:
    """Attach tracked ``abstract`` or ``fulltext`` content to ``src`` and runtime cache.

    Returns ``(buffer_id, content_changed)``.
    """
    normalize_source_record_inplace(src)
    clean_kind = validate_target_buffer(kind)
    sid = str(src["id"])
    digest = sha256_hex or (sha256_text(text) if text else "")
    buf_id = ref_buffer_id(sid, clean_kind)

    if clean_kind == "fulltext":
        prior_sha = str(src.get("fulltext_sha256") or "")
        changed = digest != prior_sha
        src["fulltext_sha256"] = digest
        src["fulltext_chars"] = len(text)
        src["fulltext_lines"] = count_lines(text)
        if blob_rel:
            src["fulltext_blob_rel"] = blob_rel
        elif text and digest:
            src["fulltext_blob_rel"] = f"blobs/{digest}.txt"
        elif not text:
            src["fulltext_blob_rel"] = ""
        if source_format:
            src["source_format"] = str(source_format).strip()
        if text:
            rt.ref_texts[buf_id] = text
        else:
            rt.ref_texts.pop(buf_id, None)
        if changed and src.get("last_reader_buffer") == "fulltext":
            src["last_reader_session_id"] = ""
            src["last_reader_text_sha256"] = ""
    else:
        prior_sha = str(src.get("abstract_sha256") or "")
        changed = digest != prior_sha
        src["abstract"] = text.strip()
        src["abstract_sha256"] = digest
        src["abstract_chars"] = len(text)
        src["abstract_lines"] = count_lines(text)
        if blob_rel:
            src["abstract_blob_rel"] = blob_rel
        elif text and digest:
            src["abstract_blob_rel"] = f"blobs/{digest}.txt"
        elif not text:
            src["abstract_blob_rel"] = ""
        if text:
            rt.ref_texts[buf_id] = text
        else:
            rt.ref_texts.pop(buf_id, None)
        if changed and src.get("last_reader_buffer") == "abstract":
            src["last_reader_session_id"] = ""
            src["last_reader_text_sha256"] = ""

    src["access_tier"] = compute_access_tier(src)
    return buf_id, changed


def get_source_tracked_text(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    source_id: str,
    kind: str,
) -> str | None:
    """Return tracked text for ``(source_id, kind)`` from runtime cache or durable abstract."""
    clean_kind = validate_target_buffer(kind)
    buf_id = ref_buffer_id(source_id, clean_kind)
    cached = rt.ref_texts.get(buf_id)
    if cached is not None:
        return cached
    if clean_kind == "abstract":
        src = durable.sources.get(source_id)
        if src is not None:
            abstract = str(src.get("abstract") or "")
            if abstract.strip():
                return abstract
    return None


# ---------------------------------------------------------------------------
# Regex-Anchored Span Engine (Pure Sans-I/O)
# ---------------------------------------------------------------------------


class SpanMatchError(ValueError):
    """Structured error raised when a regex span cannot be resolved on a tracked buffer."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _parse_positive_occurrence(occurrence: Any) -> int | None:
    if occurrence is None:
        return None
    if isinstance(occurrence, bool):
        raise SpanMatchError("invalid_occurrence", "occurrence must be a positive 1-indexed integer.")
    if isinstance(occurrence, int):
        if occurrence < 1:
            raise SpanMatchError("invalid_occurrence", "occurrence must be a positive 1-indexed integer.")
        return occurrence
    if isinstance(occurrence, str) and occurrence.strip().isdigit():
        val = int(occurrence.strip())
        if val >= 1:
            return val
    raise SpanMatchError("invalid_occurrence", "occurrence must be a positive 1-indexed integer.")


def match_regex_span(
    text: str,
    start_regex: str,
    end_regex: str,
    *,
    occurrence: int | None = None,
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS,
) -> dict[str, Any]:
    """Match a ``start_regex`` .. ``end_regex`` span on ``text``.

    - If ``occurrence`` is ``None`` (default), the match must be unique; ambiguity
      returns a clear error with the count of start matches.
    - If ``occurrence`` is a positive 1-indexed integer, selects that match of ``start_regex``
      and pairs it with the earliest ``end_regex`` match ending at or after ``start_match.end()``.
    """
    if not isinstance(text, str) or not text:
        raise SpanMatchError("empty_buffer", "Tracked buffer is empty.")
    if not isinstance(start_regex, str) or not start_regex:
        raise SpanMatchError("invalid_regex", "start_regex must be a non-empty regular expression.")
    if not isinstance(end_regex, str) or not end_regex:
        raise SpanMatchError("invalid_regex", "end_regex must be a non-empty regular expression.")
    if len(start_regex) > MAX_REGEX_PATTERN_LEN or len(end_regex) > MAX_REGEX_PATTERN_LEN:
        raise SpanMatchError(
            "regex_too_long",
            f"Regex anchor exceeds {MAX_REGEX_PATTERN_LEN} characters.",
        )
    occ_val = _parse_positive_occurrence(occurrence)

    try:
        start_pat = re.compile(start_regex, re.MULTILINE)
    except re.error as exc:
        raise SpanMatchError("invalid_regex", f"Invalid start_regex: {exc}") from exc
    try:
        end_pat = re.compile(end_regex, re.MULTILINE)
    except re.error as exc:
        raise SpanMatchError("invalid_regex", f"Invalid end_regex: {exc}") from exc

    start_matches = list(start_pat.finditer(text))
    if not start_matches:
        raise SpanMatchError("start_no_match", "start_regex did not match anywhere in the tracked buffer.")

    def _pair_for_start(sm: re.Match[str]) -> tuple[int, int] | None:
        for em in end_pat.finditer(text, sm.start()):
            if em.end() >= sm.end():
                return sm.start(), em.end()
        return None

    if occ_val is not None:
        idx = occ_val - 1
        if idx >= len(start_matches):
            raise SpanMatchError(
                "occurrence_out_of_range",
                f"start_regex matched {len(start_matches)} time(s), but occurrence={occ_val} was requested.",
            )
        chosen = _pair_for_start(start_matches[idx])
        if chosen is None:
            raise SpanMatchError(
                "end_no_match",
                f"end_regex did not match at or after occurrence {occ_val} of start_regex.",
            )
    else:
        candidates: list[tuple[int, int]] = []
        for sm in start_matches:
            pair = _pair_for_start(sm)
            if pair is not None:
                candidates.append(pair)
        if not candidates:
            raise SpanMatchError(
                "end_no_match",
                "end_regex did not match at or after any start_regex match.",
            )
        if len(candidates) > 1:
            line_cues = ", ".join(
                f"L{text.count(chr(10), 0, s) + 1}" for s, _ in candidates[:6]
            )
            more = f", +{len(candidates) - 6} more" if len(candidates) > 6 else ""
            raise SpanMatchError(
                "ambiguous",
                f"start_regex..end_regex matched {len(candidates)} spans in the buffer ({line_cues}{more}); "
                "use a more specific anchor or pass occurrence=1..N.",
            )
        chosen = candidates[0]

    char_start, char_end = chosen
    quote = text[char_start:char_end]
    if not quote.strip():
        raise SpanMatchError("empty_match", "Matched span contains only whitespace.")
    if len(quote) > max_span_chars:
        raise SpanMatchError(
            "span_too_large",
            f"Matched span is {len(quote):,} chars (limit: {max_span_chars:,}); narrow start_regex/end_regex.",
        )

    line_start = text.count("\n", 0, char_start) + 1
    line_end = line_start + quote[:-1].count("\n")
    return {
        "quote": quote,
        "char_start": char_start,
        "char_end": char_end,
        "line_start": line_start,
        "line_end": line_end,
        "buffer_sha256": sha256_text(text),
    }


def _escape_literal_token(token: str, *, typographic_flex: bool = False) -> str:
    if not typographic_flex:
        return re.escape(token)
    out: list[str] = []
    for ch in token:
        if ch in {"'", "’", "‘"}:
            out.append("['’‘]")
        elif ch in {'"', "“", "”"}:
            out.append('["“”]')
        elif ch in {"-", "–", "—"}:
            out.append("[-–—]")
        elif ch == "%":
            out.append(r"\\?%")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def compile_literal_anchor_regex(text: str, *, typographic_flex: bool = False) -> str:
    """Compile literal passage text into a whitespace-tolerant exact regex."""
    tokens = str(text or "").split()
    if not tokens:
        return ""
    return r"\s+".join(_escape_literal_token(tok, typographic_flex=typographic_flex) for tok in tokens)


def _expand_to_paragraph_boundaries(
    text: str,
    char_start: int,
    char_end: int,
    *,
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS,
) -> tuple[int, int, bool]:
    """Expand ``(char_start, char_end)`` outward to enclosing blank-line paragraph boundaries."""
    n = len(text)
    para_start = 0
    for m in re.finditer(r"\r?\n[ \t\f]*\r?\n", text[:char_start]):
        para_start = m.end()
    while para_start < char_start and text[para_start].isspace():
        para_start += 1

    m_after = re.search(r"\r?\n[ \t\f]*\r?\n", text[char_end:])
    para_end = (char_end + m_after.start()) if m_after is not None else n
    while para_end > char_end and text[para_end - 1].isspace():
        para_end -= 1

    if para_start == char_start and para_end == char_end:
        return char_start, char_end, False
    if para_end - para_start > max_span_chars:
        return char_start, char_end, False
    return para_start, para_end, True


def _escape_slice_within_limit(raw_slice: str, *, from_end: bool = False, max_len: int = MAX_REGEX_PATTERN_LEN) -> str:
    """Safely escape a prefix or suffix of ``raw_slice`` without ever slicing mid-escape sequence."""
    limit = min(len(raw_slice), 180)
    while limit > 0:
        sub = raw_slice[-limit:] if from_end else raw_slice[:limit]
        esc = re.escape(sub)
        if len(esc) <= max_len:
            return esc
        limit = max(0, limit - max(1, (len(esc) - max_len + 1) // 2))
    return ""


def _compile_self_healing_pair(
    tracked_text: str,
    char_start: int,
    char_end: int,
    *,
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS,
) -> tuple[str, str, int | None, dict[str, Any]]:
    """Compile compact canonical ``(start_regex, end_regex, occurrence)`` guaranteed to match ``[char_start:char_end]``."""
    slice_text = tracked_text[char_start:char_end]
    tokens = slice_text.split()
    if not tokens:
        raise SpanMatchError("empty_match", "Matched span contains only whitespace.")

    # Try progressively wider opening/closing literal token windows for self-healing uniqueness.
    window_sizes = list(dict.fromkeys(min(w, len(tokens)) for w in (6, 10, 16, 24, 36, len(tokens))))

    fallback: tuple[str, str, int | None, dict[str, Any]] | None = None
    for w in window_sizes:
        s_toks = tokens[:w]
        e_toks = tokens[len(tokens) - w :]
        s_re = r"\s+".join(re.escape(t) for t in s_toks)
        e_re = r"\s+".join(re.escape(t) for t in e_toks)
        if len(s_re) > MAX_REGEX_PATTERN_LEN or len(e_re) > MAX_REGEX_PATTERN_LEN:
            continue
        try:
            s_pat = re.compile(s_re, re.MULTILINE)
            e_pat = re.compile(e_re, re.MULTILINE)
        except re.error:
            continue
        start_matches = list(s_pat.finditer(tracked_text))
        matching_occ: int | None = None
        for idx, sm in enumerate(start_matches, start=1):
            if sm.start() != char_start:
                continue
            for em in e_pat.finditer(tracked_text, sm.start()):
                if em.end() >= sm.end():
                    if em.end() == char_end:
                        matching_occ = idx
                    break
            if matching_occ is not None:
                break
        if matching_occ is None:
            continue
        # Prefer a globally unique anchor (occurrence=None) when possible!
        try:
            res_unique = match_regex_span(
                tracked_text, s_re, e_re, occurrence=None, max_span_chars=max_span_chars
            )
            if res_unique["char_start"] == char_start and res_unique["char_end"] == char_end:
                return s_re, e_re, None, res_unique
        except SpanMatchError:
            pass
        if fallback is None:
            res_occ = match_regex_span(
                tracked_text, s_re, e_re, occurrence=matching_occ, max_span_chars=max_span_chars
            )
            if res_occ["char_start"] == char_start and res_occ["char_end"] == char_end:
                fallback = (s_re, e_re, matching_occ, res_occ)

    if fallback is not None:
        return fallback

    # Final exact character-slice boundary fallback (never slices mid-escape, prefers occurrence=None).
    s_re = _escape_slice_within_limit(slice_text, from_end=False)
    e_re = _escape_slice_within_limit(slice_text, from_end=True)
    if not s_re or not e_re:
        raise SpanMatchError("compile_failed", "Could not compile unique self-healing anchors for the matched passage.")
    try:
        res_u = match_regex_span(tracked_text, s_re, e_re, occurrence=None, max_span_chars=max_span_chars)
        if res_u["char_start"] == char_start and res_u["char_end"] == char_end:
            return s_re, e_re, None, res_u
    except SpanMatchError:
        pass
    try:
        s_pat = re.compile(s_re, re.MULTILINE)
    except re.error as exc:
        raise SpanMatchError("compile_failed", f"Could not compile fallback start anchor: {exc}") from exc
    occ = 1
    for idx, sm in enumerate(s_pat.finditer(tracked_text), start=1):
        if sm.start() == char_start:
            occ = idx
            break
    res = match_regex_span(tracked_text, s_re, e_re, occurrence=occ, max_span_chars=max_span_chars)
    if res["char_start"] != char_start or res["char_end"] != char_end:
        raise SpanMatchError("compile_failed", "Could not compile unique self-healing anchors for the matched passage.")
    return s_re, e_re, occ, res


def resolve_attribute_span_anchors(
    tracked_text: str,
    *,
    quote: str = "",
    start_text: str = "",
    end_text: str = "",
    start_regex: str = "",
    end_regex: str = "",
    occurrence: int | None = None,
    expand_paragraphs: bool = False,
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS,
) -> tuple[str, str, int | None, dict[str, Any], bool]:
    """Resolve literal ``quote``, literal ``start_text``/``end_text``, or regex anchors into canonical self-healing spans.

    Returns ``(canonical_start_regex, canonical_end_regex, eff_occurrence, matched_dict, expanded)``.
    Guarantees the returned quote is an exact verbatim substring of ``tracked_text`` and that the
    stored canonical regex pair round-trips identically on re-validation.
    """
    if not isinstance(tracked_text, str) or not tracked_text:
        raise SpanMatchError("empty_buffer", "Tracked buffer is empty.")
    occ_int = _parse_positive_occurrence(occurrence)

    has_quote = bool(str(quote or "").strip())
    has_lit_pair = bool(str(start_text or "").strip() or str(end_text or "").strip())
    has_regex_pair = bool(str(start_regex or "") or str(end_regex or ""))
    modes_provided = int(has_quote) + int(has_lit_pair) + int(has_regex_pair)
    if modes_provided == 0:
        raise SpanMatchError(
            "missing_anchor",
            "Provide quote (exact passage), start_text + end_text (literal start/end phrases for long spans), "
            "or start_regex + end_regex targeting the tracked buffer.",
        )
    if modes_provided > 1:
        raise SpanMatchError(
            "conflicting_anchors",
            "Provide exactly ONE anchor mode: quote, start_text + end_text, OR start_regex + end_regex.",
        )

    if has_quote:
        clean_q = str(quote).strip()
        q_tokens = clean_q.split()
        if sum(len(t) for t in q_tokens) + max(0, len(q_tokens) - 1) > max_span_chars:
            raise SpanMatchError(
                "span_too_large",
                f"quote exceeds max span length ({max_span_chars:,} chars); use start_text + end_text for long passages.",
            )
        matches: list[re.Match[str]] = []
        for flex in (False, True):
            pat_str = compile_literal_anchor_regex(clean_q, typographic_flex=flex)
            if not pat_str:
                continue
            cand_matches = list(re.finditer(pat_str, tracked_text, re.MULTILINE))
            if cand_matches:
                matches = cand_matches
                if occ_int is None or occ_int <= len(matches):
                    break
        if not matches:
            raise SpanMatchError(
                "quote_no_match",
                "quote did not match verbatim anywhere in the tracked buffer (checked whitespace-normalized exact and typographic variants).",
            )
        if occ_int is not None:
            if occ_int > len(matches):
                raise SpanMatchError(
                    "occurrence_out_of_range",
                    f"quote matched {len(matches)} time(s), but occurrence={occ_int} was requested.",
                )
            chosen_m = matches[occ_int - 1]
        elif len(matches) > 1:
            line_cues = ", ".join(
                f"L{tracked_text.count(chr(10), 0, m.start()) + 1}" for m in matches[:6]
            )
            more = f", +{len(matches) - 6} more" if len(matches) > 6 else ""
            raise SpanMatchError(
                "ambiguous",
                f"quote matched {len(matches)} times in the buffer ({line_cues}{more}); "
                "include more surrounding context or pass occurrence=1..N.",
            )
        else:
            chosen_m = matches[0]
        c_start, c_end = chosen_m.start(), chosen_m.end()
        if c_end - c_start > max_span_chars:
            raise SpanMatchError(
                "span_too_large",
                f"Matched span is {c_end - c_start:,} chars (limit: {max_span_chars:,}); narrow quote.",
            )
        expanded = False
        if expand_paragraphs:
            c_start, c_end, expanded = _expand_to_paragraph_boundaries(
                tracked_text, c_start, c_end, max_span_chars=max_span_chars
            )
        s_re, e_re, eff_occ, matched = _compile_self_healing_pair(
            tracked_text, c_start, c_end, max_span_chars=max_span_chars
        )
        return s_re, e_re, eff_occ, matched, expanded

    if has_lit_pair:
        st_clean = str(start_text or "").strip()
        et_clean = str(end_text or "").strip()
        if not st_clean or not et_clean:
            raise SpanMatchError("missing_anchor", "Both start_text and end_text must be non-empty strings.")
        matched_raw: dict[str, Any] | None = None
        last_err: SpanMatchError | None = None
        for flex in (False, True):
            s_pat = compile_literal_anchor_regex(st_clean, typographic_flex=flex)
            e_pat = compile_literal_anchor_regex(et_clean, typographic_flex=flex)
            if len(s_pat) > MAX_REGEX_PATTERN_LEN or len(e_pat) > MAX_REGEX_PATTERN_LEN:
                raise SpanMatchError(
                    "regex_too_long",
                    f"Literal start_text/end_text compiled beyond {MAX_REGEX_PATTERN_LEN} chars; use shorter boundary phrases (5-15 words).",
                )
            try:
                matched_raw = match_regex_span(
                    tracked_text, s_pat, e_pat, occurrence=occ_int, max_span_chars=max_span_chars
                )
                chosen_s_re, chosen_e_re = s_pat, e_pat
                break
            except SpanMatchError as exc:
                last_err = exc
                if exc.code not in {"start_no_match", "end_no_match", "occurrence_out_of_range"}:
                    raise
        if matched_raw is None:
            assert last_err is not None
            raise SpanMatchError(
                last_err.code,
                last_err.args[0].replace("start_regex", "start_text").replace("end_regex", "end_text"),
            ) from last_err
        c_start, c_end = matched_raw["char_start"], matched_raw["char_end"]
        expanded = False
        if expand_paragraphs:
            c_start, c_end, expanded = _expand_to_paragraph_boundaries(
                tracked_text, c_start, c_end, max_span_chars=max_span_chars
            )
            if expanded:
                s_re, e_re, eff_occ, matched = _compile_self_healing_pair(
                    tracked_text, c_start, c_end, max_span_chars=max_span_chars
                )
                return s_re, e_re, eff_occ, matched, True
        return chosen_s_re, chosen_e_re, occ_int, matched_raw, False

    # Canonical regex pair mode.
    matched_re = match_regex_span(
        tracked_text, start_regex, end_regex, occurrence=occ_int, max_span_chars=max_span_chars
    )
    if expand_paragraphs:
        c_start, c_end, expanded = _expand_to_paragraph_boundaries(
            tracked_text,
            matched_re["char_start"],
            matched_re["char_end"],
            max_span_chars=max_span_chars,
        )
        if expanded:
            s_re, e_re, eff_occ, matched_exp = _compile_self_healing_pair(
                tracked_text, c_start, c_end, max_span_chars=max_span_chars
            )
            return s_re, e_re, eff_occ, matched_exp, True
    return start_regex, end_regex, occ_int, matched_re, False


def _build_regex_span_buffer_json(record: Mapping[str, Any]) -> str:
    payload = {
        "schema": "azo.science-span",
        "version": 2,
        "span_id": record.get("id"),
        "source_id": record.get("source_id"),
        "target_buffer": record.get("target_buffer"),
        "buffer_id": ref_buffer_id(str(record["source_id"]), str(record.get("target_buffer") or "fulltext")),
        "buffer_sha256": record.get("buffer_sha256"),
        "match": {
            "mode": "regex_buffer",
            "start_regex": record.get("start_regex"),
            "end_regex": record.get("end_regex"),
            "occurrence": record.get("occurrence"),
            "status": record.get("match_status", "matched"),
        },
        "span": {
            "text": record.get("quote", ""),
            "char_start": record.get("char_start"),
            "char_end": record.get("char_end"),
            "line_start": record.get("line_start"),
            "line_end": record.get("line_end"),
        },
    }
    return encode_json(payload)


def revalidate_source_spans(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    source_id: str,
    target_buffer: str,
    *,
    max_span_chars: int = DEFAULT_MAX_SPAN_CHARS,
) -> dict[str, list[str]]:
    """Re-evaluate all regex-anchored spans targeting ``(source_id, target_buffer)``.

    - Spans that still match refresh their ``quote``, coordinates, SHA-256, and ``scispan_*`` buffer.
    - Spans that no longer match are marked ``stale``, their stale quote is cleared (never retained!),
      and their ``scispan_*`` buffer is removed.
    """
    clean_target = validate_target_buffer(target_buffer)
    text = get_source_tracked_text(durable, rt, source_id, clean_target)
    refreshed: list[str] = []
    stale: list[str] = []

    for sp_id, sp in durable.spans.items():
        if sp.get("source_id") != source_id:
            continue
        if sp.get("mode") != "regex_buffer":
            continue
        if sp.get("target_buffer") != clean_target:
            continue

        start_rx = str(sp.get("start_regex") or "")
        end_rx = str(sp.get("end_regex") or "")
        occ = sp.get("occurrence")

        if not text:
            _mark_span_stale(durable, sp, f"Tracked {clean_target} buffer is empty or unavailable.")
            stale.append(sp_id)
            continue

        try:
            matched = match_regex_span(
                text,
                start_rx,
                end_rx,
                occurrence=int(occ) if occ is not None else None,
                max_span_chars=max_span_chars,
            )
        except SpanMatchError as exc:
            _mark_span_stale(durable, sp, f"Regex no longer matches updated {clean_target} buffer: {exc}")
            stale.append(sp_id)
            continue

        sp["quote"] = matched["quote"]
        sp["char_start"] = matched["char_start"]
        sp["char_end"] = matched["char_end"]
        sp["line_start"] = matched["line_start"]
        sp["line_end"] = matched["line_end"]
        sp["buffer_sha256"] = matched["buffer_sha256"]
        sp["match_status"] = "matched"
        sp["stale_reason"] = ""
        if sp.get("verification_status") == "stale":
            sp["verification_status"] = "unverified"
        if not sp.get("location") or str(sp.get("location", "")).startswith(("fulltext:L", "abstract:L")):
            sp["location"] = f"{clean_target}:L{matched['line_start']}-L{matched['line_end']}"
        durable.span_buffers[span_buffer_id(sp_id)] = _build_regex_span_buffer_json(sp)
        refreshed.append(sp_id)

    return {"refreshed": refreshed, "stale": stale}


def _mark_span_stale(durable: ScienceWorkbenchState, sp: dict[str, Any], reason: str) -> None:
    sp_id = str(sp["id"])
    sp["quote"] = ""
    sp["char_start"] = None
    sp["char_end"] = None
    sp["line_start"] = None
    sp["line_end"] = None
    sp["match_status"] = "stale"
    sp["verification_status"] = "stale"
    sp["stale_reason"] = reason
    durable.span_buffers.pop(span_buffer_id(sp_id), None)


def create_span_record(
    durable: ScienceWorkbenchState,
    *,
    source_id: str,
    claim: str,
    quote: str,
    location: str = "",
    mode: str = "regex_buffer",
    target_buffer: str = "",
    start_regex: str = "",
    end_regex: str = "",
    occurrence: int | None = None,
    buffer_sha256: str = "",
    char_start: int | None = None,
    char_end: int | None = None,
    file_path: str | None = None,
    file_sha256: str | None = None,
    byte_start: int | None = None,
    byte_end: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
    verification_status: str = "unverified",
    verifier_notes: str = "",
    citation_json: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    if source_id not in durable.sources:
        raise ValueError(f"Unknown source_id {source_id!r}. Register the source first with register_source.")
    clean_claim = str(claim or "").strip()
    if not clean_claim:
        raise ValueError("claim must be a non-empty string.")
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("quote must be a non-empty string.")
    clean_status = validate_claim_status(verification_status)
    span_id = allocate_span_id(durable)
    record: dict[str, Any] = {
        "id": span_id,
        "source_id": source_id,
        "claim": clean_claim,
        "quote": quote,
        "location": str(location or "").strip(),
        "mode": mode,
        "target_buffer": str(target_buffer or "").strip(),
        "start_regex": str(start_regex or ""),
        "end_regex": str(end_regex or ""),
        "occurrence": int(occurrence) if occurrence is not None else None,
        "buffer_sha256": str(buffer_sha256 or ""),
        "match_status": "matched",
        "stale_reason": "",
        "char_start": char_start,
        "char_end": char_end,
        "file_path": file_path,
        "file_sha256": file_sha256,
        "byte_start": byte_start,
        "byte_end": byte_end,
        "line_start": line_start,
        "line_end": line_end,
        "verification_status": clean_status,
        "verifier_notes": str(verifier_notes or "").strip(),
        "created_at": created_at or utc_now_iso(),
    }
    durable.spans[span_id] = record
    if citation_json is not None:
        durable.span_buffers[span_buffer_id(span_id)] = citation_json
    elif mode == "regex_buffer":
        durable.span_buffers[span_buffer_id(span_id)] = _build_regex_span_buffer_json(record)
    return record


def create_note_record(
    durable: ScienceWorkbenchState,
    *,
    title: str,
    body: str,
    source_ids: Iterable[str] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    clean_title = str(title or "").strip()
    clean_body = str(body or "").strip()
    if not clean_title:
        raise ValueError("title must be a non-empty string.")
    if not clean_body:
        raise ValueError("body must be a non-empty string.")
    linked: list[str] = []
    if source_ids is not None:
        for raw_sid in source_ids:
            sid = str(raw_sid).strip()
            if not sid:
                continue
            if sid not in durable.sources:
                raise ValueError(f"Unknown source_id {sid!r} in source_ids.")
            if sid not in linked:
                linked.append(sid)
    note_id = allocate_note_id(durable)
    record: dict[str, Any] = {
        "id": note_id,
        "title": clean_title,
        "body": clean_body,
        "source_ids": linked,
        "created_at": created_at or utc_now_iso(),
    }
    durable.notes[note_id] = record
    return record


def spans_for_source(durable: ScienceWorkbenchState, source_id: str) -> list[dict[str, Any]]:
    return [sp for sp in durable.spans.values() if sp.get("source_id") == source_id]


def notes_for_source(durable: ScienceWorkbenchState, source_id: str) -> list[dict[str, Any]]:
    return [nt for nt in durable.notes.values() if source_id in (nt.get("source_ids") or ())]


def workbench_stats(durable: ScienceWorkbenchState) -> dict[str, int]:
    sources = list(durable.sources.values())
    spans = list(durable.spans.values())
    return {
        "sources": len(sources),
        "verified_sources": sum(1 for s in sources if s.get("verification_status") == "verified"),
        "verifying_sources": sum(1 for s in sources if s.get("verification_status") == "verifying"),
        "fulltext_sources": sum(1 for s in sources if s.get("access_tier") == "full_text"),
        "pinned_sources": sum(1 for s in sources if s.get("pinned")),
        "spans": len(spans),
        "supported_spans": sum(1 for sp in spans if sp.get("verification_status") == "supported"),
        "disputed_spans": sum(1 for sp in spans if sp.get("verification_status") == "disputed"),
        "stale_spans": sum(1 for sp in spans if sp.get("verification_status") == "stale"),
        "notes": len(durable.notes),
    }


# ---------------------------------------------------------------------------
# BibTeX Formatting
# ---------------------------------------------------------------------------


def _bibtex_escape(text: str) -> str:
    return str(text or "").replace("{", "\\{").replace("}", "\\}").replace("\n", " ").strip()


def _bibtex_cite_key(source: dict[str, Any]) -> str:
    authors = str(source.get("authors") or "").strip()
    first_author = re.split(r"[,;&]|\band\b", authors, maxsplit=1)[0].strip()
    surname = re.sub(r"[^A-Za-z0-9]", "", first_author.split()[-1] if first_author else "source").lower()
    if not surname:
        surname = "source"
    year = source.get("year") or "nd"
    sid = re.sub(r"[^A-Za-z0-9_]", "", str(source.get("id") or "src"))
    return f"{surname}{year}_{sid}"


def format_bibtex_entry(source: dict[str, Any]) -> str:
    """Format a single registered source as a clean BibTeX entry."""
    venue = str(source.get("venue") or "").strip()
    entry_type = "inproceedings" if any(
        tok in venue.lower() for tok in ("neurips", "icml", "iclr", "acl", "cvpr", "emnlp", "aaai", "workshop")
    ) else "article"
    if not venue or "arxiv" in venue.lower():
        entry_type = "misc" if not venue else "article"

    cite_key = _bibtex_cite_key(source)
    fields: list[tuple[str, str]] = [
        ("title", "{" + _bibtex_escape(source.get("title", "")) + "}"),
    ]
    if source.get("authors"):
        fields.append(("author", _bibtex_escape(source["authors"])))
    if source.get("year"):
        fields.append(("year", str(source["year"])))
    if venue:
        venue_field = "booktitle" if entry_type == "inproceedings" else "journal"
        fields.append((venue_field, _bibtex_escape(venue)))
    if source.get("doi"):
        fields.append(("doi", _bibtex_escape(source["doi"])))
    if source.get("url"):
        fields.append(("url", _bibtex_escape(source["url"])))
    if source.get("id"):
        fields.append(("note", f"Agent Zoo ID: {source['id']}"))

    lines = [f"@{entry_type}{{{cite_key},"]
    for idx, (k, v) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {k} = {{{v}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def format_bibtex_document(sources: Iterable[dict[str, Any]]) -> str:
    """Format an iterable of source records into a complete ``.bib`` document."""
    entries = [format_bibtex_entry(src) for src in sources]
    if not entries:
        return "% No sources registered in Science Workbench yet.\n"
    return "\n\n".join(entries) + "\n"


# ---------------------------------------------------------------------------
# Realistic Demo Dataset (/sources demo)
# ---------------------------------------------------------------------------

_DEMO_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "title": "Scaling Laws for Neural Language Models",
        "authors": "Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu, Amodei",
        "year": 2020,
        "venue": "arXiv",
        "url": "https://arxiv.org/abs/2001.08361",
        "doi": "10.48550/arXiv.2001.08361",
        "abstract": "Empirical study demonstrating smooth power-law scaling of cross-entropy loss with model size N, dataset size D, and compute C across more than seven orders of magnitude. Optimal performance depends most strongly on scale, weakly on model shape; as compute increases, model size should increase much faster than dataset size (N ~ C^0.73, D ~ C^0.27).",
        "findings": "Proposed allocating ~73% of compute growth to parameter count (N ~ C^0.73, D ~ C^0.27) when fixing learning-rate schedules.",
        "tags": ["scaling-laws", "pretraining", "compute-allocation"],
        "verification_status": "verified",
        "pinned": True,
        "citations": 6420,
        "notes": "Foundational baseline; superseded on token-to-parameter ratio by Hoffmann et al. (2022) due to learning-rate schedule horizon.",
    },
    {
        "title": "Training Compute-Optimal Large Language Models (Chinchilla)",
        "authors": "Hoffmann, Borgeaud, Mensch, Buchatskaya, Cai, Rutherford, de Las Casas, Hendricks, Welbl, Clark, Hennigan, Noland, Millican, van den Driessche, Damoc, Guy, Osindero, Simonyan, Elsen, Rae, Vinyals, Sifre",
        "year": 2022,
        "venue": "NeurIPS 2022",
        "url": "https://arxiv.org/abs/2203.15556",
        "doi": "10.48550/arXiv.2203.15556",
        "abstract": "Re-evaluates compute-optimal frontier across >400 language models (70M to 16B parameters) with matched cosine learning-rate schedules. For every doubling of model size the number of training tokens should also be doubled; Chinchilla uses the same compute budget as Gopher but with 70B parameters and 4x more data (1.4T tokens).",
        "findings": "Parameters and training tokens should scale roughly equally with compute (N ~ C^0.5, D ~ C^0.5, ~20 tokens/parameter).",
        "tags": ["scaling-laws", "chinchilla", "compute-optimal"],
        "verification_status": "verified",
        "pinned": True,
        "citations": 5180,
        "notes": "Directly challenges Kaplan's 0.73/0.27 split by matching cosine decay length to training horizon.",
    },
    {
        "title": "Scaling Data-Constrained Language Models",
        "authors": "Muennighoff, Rush, Barak, Scao, Tazi, Piktus, Pyysalo, Pyatkin, Raffel",
        "year": 2023,
        "venue": "NeurIPS 2023",
        "url": "https://arxiv.org/abs/2305.16264",
        "doi": "10.48550/arXiv.2305.16264",
        "abstract": "Investigates scaling behavior when unique high-quality text tokens are exhausted and epochs must be repeated under fixed compute budgets. Training for up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data; however, with further repetition, the value of additional epochs decays.",
        "findings": "Up to ~4 epochs of repeated data yield nearly identical loss gains to fresh tokens; beyond 4 epochs diminishing returns follow an exponential decay in effective data.",
        "tags": ["scaling-laws", "data-constrained", "epochs"],
        "verification_status": "verified",
        "pinned": False,
        "citations": 690,
        "notes": "Critical extension of Chinchilla when unique token supply is bounded.",
    },
    {
        "title": "Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws",
        "authors": "Sardana, Portes, Doubov, Frankle",
        "year": 2024,
        "venue": "ICML 2024",
        "url": "https://arxiv.org/abs/2401.00448",
        "doi": "10.48550/arXiv.2401.00448",
        "abstract": "Modifies compute-optimal scaling formulations to include expected lifetime inference FLOPs alongside training FLOPs. When inference demand is substantial, it is compute-optimal to train smaller models on significantly more tokens than the Chinchilla ratio prescribes.",
        "findings": "When inference demand exceeds training cost, overtraining smaller models far past 20 tokens/parameter minimizes total lifecycle compute.",
        "tags": ["scaling-laws", "inference-optimal", "overtraining"],
        "verification_status": "partial",
        "pinned": True,
        "citations": 310,
        "notes": "Explains industry shift toward heavily overtrained 7B-8B models (e.g., Llama 3 8B on 15T tokens).",
    },
    {
        "title": "Broken Neural Scaling Laws",
        "authors": "Caballero, Gupta, Rish, Krueger",
        "year": 2023,
        "venue": "ICLR 2023",
        "url": "https://arxiv.org/abs/2210.14891",
        "doi": "10.48550/arXiv.2210.14891",
        "abstract": "Proposes smoothly broken power-law functional forms to model inflection points, double descent, and phase transitions in downstream task scaling.",
        "findings": "Single power-law extrapolations fail across capability inflection boundaries; broken power laws capture multi-regime slopes accurately.",
        "tags": ["scaling-laws", "extrapolation", "phase-transitions"],
        "verification_status": "conflict",
        "pinned": False,
        "citations": 245,
        "notes": "Downstream metric discontinuity claims remain actively debated relative to metric smoothness artifacts.",
    },
    {
        "title": "Scaling Laws for Autoregressive Generative Modeling",
        "authors": "Henighan, Kaplan, Katz, Chen, Hesse, Jackson, Jun, Brown, Dhariwal, Gray, Hallacy, Mann, Radford, Ramesh, Ryder, Ziegler, Schulman, Amodei, McCandlish",
        "year": 2020,
        "venue": "arXiv",
        "url": "https://arxiv.org/abs/2010.14701",
        "doi": "10.48550/arXiv.2010.14701",
        "abstract": "Extends empirical scaling law analysis beyond text to images, video, multimodal image-text, and mathematical problem solving.",
        "findings": "Irreducible entropy plus power-law reducible loss holds across modalities, with optimal model size scaling smoothly across domains.",
        "tags": ["scaling-laws", "multimodal", "cross-domain"],
        "verification_status": "unverified",
        "pinned": False,
        "citations": 1290,
        "notes": "Check whether cosine-schedule revision alters cross-modal compute exponents.",
    },
)


def populate_demo_dataset(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime | None = None,
) -> dict[str, int]:
    """Populate realistic scaling-law sources, regex-anchored spans, and synthesis notes.

    Idempotent on titles: if the demo records are already present, avoids duplicating them.
    """
    existing_by_title = {src.get("title"): src["id"] for src in durable.sources.values()}
    added_sources = 0
    demo_ids: list[str] = []

    for spec in _DEMO_SOURCES:
        title = spec["title"]
        if title in existing_by_title:
            demo_ids.append(existing_by_title[title])
            continue
        rec = create_source_record(durable, **spec)
        if rt is not None and rec.get("abstract"):
            rt.ref_texts[ref_abstract_buffer_id(rec["id"])] = rec["abstract"]
        demo_ids.append(rec["id"])
        added_sources += 1

    existing_claims = {sp.get("claim") for sp in durable.spans.values()}
    demo_spans = (
        {
            "source_id": demo_ids[1],
            "claim": "Compute-optimal training scales model parameters and training tokens equally (~20 tokens per parameter).",
            "target_buffer": "abstract",
            "start_regex": r"For every doubling of model size",
            "end_regex": r"\(1\.4T tokens\)\.",
            "location": "Abstract",
            "verification_status": "supported",
            "verifier_notes": "Confirmed across all three estimation approaches in Hoffmann et al. (2022).",
        },
        {
            "source_id": demo_ids[0],
            "claim": "Compute-optimal scaling allocates parameters as N ~ C^0.73 and tokens as D ~ C^0.27.",
            "target_buffer": "abstract",
            "start_regex": r"Optimal performance depends most strongly",
            "end_regex": r"D ~ C\^0\.27\)\.",
            "location": "Abstract",
            "verification_status": "disputed",
            "verifier_notes": f"Disputed by Hoffmann et al. (2022) [{demo_ids[1]}]: fixed learning-rate decay schedule biased Kaplan's exponent.",
        },
        {
            "source_id": demo_ids[2],
            "claim": "Repeating unique pretraining tokens up to 4 epochs causes negligible loss degradation compared to fresh tokens.",
            "target_buffer": "abstract",
            "start_regex": r"Training for up to 4 epochs",
            "end_regex": r"additional epochs decays\.",
            "location": "Abstract",
            "verification_status": "supported",
            "verifier_notes": "Empirically validated across 400M to 9B parameter runs in Muennighoff et al. (2023).",
        },
        {
            "source_id": demo_ids[3],
            "claim": "Lifetime inference compute shifts optimal training away from Chinchilla toward heavily overtrained smaller models.",
            "target_buffer": "abstract",
            "start_regex": r"When inference demand is substantial",
            "end_regex": r"Chinchilla ratio prescribes\.",
            "location": "Abstract",
            "verification_status": "unverified",
            "verifier_notes": "Pending full-text verification and parameter-sensitivity check.",
        },
    )
    added_spans = 0
    for sp in demo_spans:
        if sp["claim"] in existing_claims:
            continue
        src_text = str(durable.sources[sp["source_id"]].get("abstract") or "")
        matched = match_regex_span(src_text, sp["start_regex"], sp["end_regex"])
        create_span_record(
            durable,
            source_id=sp["source_id"],
            claim=sp["claim"],
            quote=matched["quote"],
            location=sp["location"],
            mode="regex_buffer",
            target_buffer=sp["target_buffer"],
            start_regex=sp["start_regex"],
            end_regex=sp["end_regex"],
            buffer_sha256=matched["buffer_sha256"],
            char_start=matched["char_start"],
            char_end=matched["char_end"],
            line_start=matched["line_start"],
            line_end=matched["line_end"],
            verification_status=sp["verification_status"],
            verifier_notes=sp["verifier_notes"],
        )
        added_spans += 1

    existing_note_titles = {nt.get("title") for nt in durable.notes.values()}
    demo_notes = (
        {
            "title": "Kaplan vs. Chinchilla Exponent Reconciliation",
            "body": (
                f"The primary divergence between [{demo_ids[0]}] (N ~ C^0.73) and [{demo_ids[1]}] (N ~ C^0.50) "
                "stems from two experimental choices:\n\n"
                "1. **Cosine learning-rate schedule horizon**: Hoffmann et al. tuned the cosine cycle length to each run's exact token budget.\n"
                "2. **Non-embedding vs. total parameter accounting**: Including embedding parameters shifts small-model slopes."
            ),
            "source_ids": [demo_ids[0], demo_ids[1]],
        },
        {
            "title": "Practical Pretraining Frontier (Data + Inference Constraints)",
            "body": (
                f"Combining [{demo_ids[1]}], [{demo_ids[2]}], and [{demo_ids[3]}] "
                "suggests a two-axis operating regime:\n\n"
                "- **Training-FLOP-limited**: Target ~20 tokens/param.\n"
                "- **Inference-heavy deployment**: Overtrain 5x-100x past Chinchilla using up to 4 epochs of high-quality unique data."
            ),
            "source_ids": [demo_ids[1], demo_ids[2], demo_ids[3]],
        },
        {
            "title": "Open Question: Extrapolating Downstream Capability Inflections",
            "body": (
                f"[{demo_ids[4]}] models multi-regime slopes via broken power laws, whereas "
                f"[{demo_ids[5]}] emphasizes smooth cross-entropy power laws across modalities. "
                "Acquire full texts via `verify_source` and anchor exact passages with `attribute_span`."
            ),
            "source_ids": [demo_ids[4], demo_ids[5]],
        },
    )
    added_notes = 0
    for nt in demo_notes:
        if nt["title"] in existing_note_titles:
            continue
        create_note_record(durable, **nt)
        added_notes += 1

    return {
        "added_sources": added_sources,
        "added_spans": added_spans,
        "added_notes": added_notes,
        "total_sources": len(durable.sources),
        "total_spans": len(durable.spans),
        "total_notes": len(durable.notes),
    }
