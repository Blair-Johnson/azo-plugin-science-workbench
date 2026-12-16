"""Visible worker RLM orchestration for Science Workbench.

Covers three workflows:
1. ``verify_source`` -> spawns a visible ``science-verifier`` RLM session to perform
   multi-source independent metadata verification + abstract/full-text acquisition,
   supporting honest incomplete/failure outcomes (``partial``, ``unverifiable``, ``conflict``, ``failed``).
2. ``ask_source`` -> spawns a visible ``science-reader`` RLM session (NO grep/glob/tree/terminal)
   with the paper's ENTIRE unabbreviated full text in context, supporting batched questions,
   fresh-by-default sessions, and optional ``resume_last=True`` when text SHA-256 is unchanged.
3. Interactive ``ask`` jump-in (panel ``a`` key / ``/sources ask``) -> spawns a live interactive
   ``science-reader`` session loaded with the paper's full text and emits ``attach_session``
   so the user jumps straight into chatting with the paper.

Also implements ``ScienceJobHandler`` with full restart/reload durability
(``SessionReady(restored=True)`` / ``SessionRestored`` -> ``ObserveSession`` -> ``AdoptSession``
and ``persistence_fingerprint(state)``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import re
from typing import Any
import uuid

from agent_utils.core.events import (
    Event,
    InterruptRequested,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    IoProgress,
    ReadinessReady,
    RenderRequested,
    RunToolCall,
    SessionRestored,
    TimerFired,
    ToolCallFinished,
    TurnSettled,
)
from agent_utils.core.io import StartTimer
from agent_utils.core.pipeline import EmitFn
from agent_utils.core.state import Entry, State, ToolCall
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_utils.core.tool import Tool
from agent_utils.features.interrupts import InterruptQueued, format_interrupt_batch
from agent_zoo.core.config_helpers import llm_models_mapping, merged_named_profiles
from agent_zoo.core.feature_state import inherited_session_spec_kwargs, session_state, turn_state
from agent_zoo.core.profiles import enabled_profile_keys, resolve_agent_profile
from agent_zoo.durability import session_cwd
from agent_zoo.events import (
    AdoptSession,
    CheckpointRequested,
    ConfigureSessionLifecycle,
    EmitNotice,
    ExternalSessionExited,
    LLMFailed,
    ObserveSession,
    PublishView,
    SessionArtifact,
    SessionObservation,
    SessionProgress,
    SessionReady,
    SessionSource,
    SessionSpawnResult,
    SessionSpec,
    SessionStopResult,
    ShutdownRequested,
    SpawnSession,
    StopSession,
)
from agent_zoo.features.rlm.models import (
    RLM_TERMINAL_STATUSES,
    ExternalRLMJobProvider,
    ExternalRLMJobView,
    extract_result_doc,
    extract_result_failure,
    register_external_rlm_job_provider,
)
from agent_zoo.features.ui_panels import notify_panel

from science_workbench_lib.config import format_local_tools_guidance
from science_workbench_lib.corpus_driver import (
    CorpusCasMutateRequest,
    CorpusCasSyncRequest,
    IngestFileToCorpusRequest,
    SaveCorpusBlobRequest,
    VerifierPoolRequest,
)
from science_workbench_lib.panels import publish_active_panels
from science_workbench_lib.parent_transcript import (
    can_mirror_parent_transcript,
    render_prose_transcript,
    submit_parent_transcript_mirror,
)
from science_workbench_lib.state import (
    PANEL_SOURCES_ID,
    allocate_job_id,
    append_reader_log,
    append_verification_log,
    apply_cas_snapshot,
    build_corpus_seed,
    compute_access_tier,
    count_lines,
    effective_corpus_key,
    effective_root_session_id,
    get_source_tracked_text,
    is_ephemeral_temp_path,
    known_blob_shas,
    normalize_source_record_inplace,
    ref_abstract_buffer_id,
    ref_buffer_id,
    ref_fulltext_buffer_id,
    revalidate_source_spans,
    science_tools_available,
    set_source_buffer_metadata,
    sha256_text,
    utc_now_iso,
    validate_verification_status,
    workbench_config,
    workbench_runtime,
    workbench_state,
)

MODE_VERIFIER = "science-verifier"
MODE_READER = "science-reader"

READER_SOURCE_ARTIFACT_NAME = "source_text"
READER_SOURCE_ARTIFACT_PLACEHOLDER = "<<<SCIENCE_READER_SOURCE_ARTIFACT:source_text>>>"
# Launch JSON envelopes in Agent Zoo are capped at 1 MiB (ensure_ascii=True).
# Texts whose JSON-encoded prompt fits comfortably within this budget are embedded
# directly in the launch message; even larger texts are carried via an externalized
# SessionArtifact(kind="text") and expanded in-place into the first prompt on startup
# by ScienceReaderSourceInjector — so 100% of the source is ALWAYS in context on turn 1.
DIRECT_LAUNCH_INLINE_JSON_BYTES = 650_000

TAG_VERIFY_SPAWN = "science_verify_spawn"
TAG_ASK_SPAWN = "science_ask_spawn"
TAG_INTERACTIVE_SPAWN = "science_interactive_spawn"
TAG_JOB_ADOPT = "science_job_adopt"
TAG_JOB_CANCEL = "science_job_cancel"
TAG_JOB_OBSERVE = "science_job_observe"
TAG_JOB_REOBSERVE_TIMER = "science_job_reobserve_timer"
TAG_JOB_LIFECYCLE = "science_job_lifecycle"
TAG_VERIFY_FILE_INGEST = "science_verify_file_ingest"
TAG_VERIFY_BLOB_SAVE = "science_verify_blob_save"
TAG_VERIFIER_POOL = "science_verifier_pool"
TAG_VERIFIER_DRAIN_TIMER = "science_verifier_drain_timer"
TAG_VERIFY_CAS_INGEST = "science_verify_cas_ingest"
TAG_ASK_CAS_SYNC = "science_ask_cas_sync"
TAG_ASK_CAS_LOG = "science_ask_cas_log"
VERIFIER_DRAIN_POLL_S = 1.0

_SCIENCE_JOB_TAGS = frozenset(
    {
        TAG_VERIFY_SPAWN,
        TAG_ASK_SPAWN,
        TAG_INTERACTIVE_SPAWN,
        TAG_JOB_ADOPT,
        TAG_JOB_CANCEL,
        TAG_JOB_OBSERVE,
        TAG_JOB_REOBSERVE_TIMER,
        TAG_JOB_LIFECYCLE,
        TAG_VERIFIER_POOL,
        TAG_VERIFIER_DRAIN_TIMER,
        TAG_VERIFY_CAS_INGEST,
        TAG_ASK_CAS_LOG,
    }
)
_RECONCILE_HOLD = "science_worker_reconcile"
MAX_REOBSERVE_RETRIES = 6
REOBSERVE_DELAY_S = 0.5
MAX_TERMINAL_JOBS = 25


def _clean_inline(text: str) -> str:
    return " ".join(str(text or "").strip().split())


_NON_AUTHOR_WORDS = frozenset(
    {
        "anonymous",
        "anon",
        "unknown",
        "authors",
        "author",
        "various",
        "submitted",
        "submission",
        "double-blind",
        "blind",
        "tbd",
        "n/a",
        "none",
        "et",
        "al",
    }
)


def _extract_first_surname(authors: str) -> tuple[str, bool]:
    """Extract a clean surname from ``authors``; returns ``(surname, has_multiple)`` or ``("", False)``."""
    raw = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(authors or "")).strip()
    if not raw:
        return "", False
    has_et_al = bool(re.search(r"\bet\s+al\.?\b", raw, re.IGNORECASE))
    cleaned = re.sub(r"\bet\s+al\.?", "", raw, flags=re.IGNORECASE).strip(" ,;.")
    parts = [p.strip() for p in re.split(r"[,;&]|\band\b", cleaned) if p.strip()]
    if not parts:
        return "", False
    first = parts[0]
    tokens = [re.sub(r"^[^A-Za-z]+|[^A-Za-z'\-]+$", "", tok) for tok in first.split()]
    tokens = [tok for tok in tokens if tok]
    if not tokens:
        return "", False
    surname = tokens[-1]
    if surname.lower() in _NON_AUTHOR_WORDS or len(surname) < 2:
        return "", False
    has_multi = has_et_al or len(parts) > 1
    return surname, has_multi


def _short_source_label(src: Mapping[str, Any]) -> str:
    sid = str(src.get("id") or "src")
    year = src.get("year")
    title = _clean_inline(str(src.get("title") or ""))
    surname, has_multi = _extract_first_surname(str(src.get("authors") or ""))
    if surname:
        author_bit = f"{surname} et al." if has_multi else surname
        return f"{sid} {author_bit} ({year})" if year else f"{sid} {author_bit}"
    if title:
        short = title[:32].rstrip() + ("…" if len(title) > 32 else "")
        return f"{sid} {short} ({year})" if year else f"{sid} {short}"
    return sid


def _worker_session_id(prefix: str, *, parent_sid: str, job_id: str, source_id: str) -> str:
    """Build a compact, globally distinct session ID (avoids truncated-prefix collisions in /attach)."""
    digest = sha256_text(f"{parent_sid}:{job_id}:{source_id}:{utc_now_iso()}:{uuid.uuid4().hex}")[:8]
    return f"{prefix}_{digest}"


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


def _queue_interrupt(state: State, emit: EmitFn, text: str) -> None:
    pending = getattr(state, "pending_interrupts", None)
    if not isinstance(pending, list):
        pending = []
        setattr(state, "pending_interrupts", pending)
    pending.append(text)
    emit(InterruptQueued(source="science_workbench"))


def _prune_terminal_jobs(jobs: dict[str, dict[str, Any]]) -> None:
    terminal = [
        (jid, rec)
        for jid, rec in jobs.items()
        if str(rec.get("status") or "") in {"completed", "failed", "orphaned", "cancelled"}
    ]
    if len(terminal) <= MAX_TERMINAL_JOBS:
        return
    terminal.sort(key=lambda pair: str(pair[1].get("finished_at") or pair[1].get("created_at") or ""))
    for jid, _ in terminal[: len(terminal) - MAX_TERMINAL_JOBS]:
        jobs.pop(jid, None)


def resolve_science_role_profile(
    state: State,
    role: str,
    *,
    override_profile: str = "",
) -> tuple[str, str, str]:
    """Resolve ``(model_name, extra_system_prompt, profile_label)`` for a worker role.

    Accepts either a named Agent Zoo profile OR a direct LLM model key configured in
    ``science-workbench/config.yaml`` (or passed explicitly via tool ``profile`` argument).
    Empty string inherits the active session model.
    """
    cfg = workbench_config(state)
    state_cfg = getattr(state, "config", None)
    zoo_cfg: Mapping[str, Any] = state_cfg if isinstance(state_cfg, Mapping) else {}
    llm_cfg = zoo_cfg.get("llm") if isinstance(zoo_cfg.get("llm"), Mapping) else {}
    active_model = str(
        getattr(state, "active_model", "") or llm_cfg.get("default") or ""
    ).strip()

    configured = str(getattr(cfg.profiles, role, "") or "").strip()
    requested = str(override_profile or "").strip() or configured
    if not requested:
        return active_model, "", "inherit"

    raw_profiles, _ = merged_named_profiles(zoo_cfg)
    llm_registry = llm_models_mapping(zoo_cfg)

    if requested in raw_profiles:
        resolved = resolve_agent_profile(
            zoo_cfg,
            requested,
            fallback_model=active_model,
            strict=False,
        )
        return resolved.llm or active_model, resolved.system_prompt, resolved.key

    if requested in llm_registry:
        return requested, "", requested

    if raw_profiles or llm_registry:
        enabled = enabled_profile_keys(zoo_cfg, require_llm_registry=False)
        models = sorted(llm_registry.keys())[:10]
        hints: list[str] = []
        if enabled:
            hints.append(f"profiles: {', '.join(enabled)}")
        if models:
            hints.append(f"models: {', '.join(models)}")
        hint_str = f" Available {', '.join(hints)}." if hints else ""
        raise ValueError(f"Unknown profile or model {requested!r} for role {role!r}.{hint_str}")

    return requested, "", requested


# ---------------------------------------------------------------------------
# Prompt Builders
# ---------------------------------------------------------------------------


def _build_verifier_prompt(
    src: Mapping[str, Any],
    *,
    notes: str,
    local_tools_block: str,
) -> str:
    sid = str(src["id"])
    meta_lines = [
        f"- **Source ID:** `{sid}`",
        f"- **Title:** {src.get('title') or '(missing)'}",
        f"- **Authors:** {src.get('authors') or '(missing)'}",
        f"- **Year:** {src.get('year') if src.get('year') is not None else '(missing)'}",
        f"- **Venue:** {src.get('venue') or '(missing)'}",
        f"- **DOI:** {src.get('doi') or '(missing)'}",
        f"- **URL:** {src.get('url') or '(missing)'}",
        f"- **Local path:** {src.get('local_path') or '(none)'}",
        f"- **Current verification_status:** {src.get('verification_status', 'unverified')}",
        f"- **Current access_tier:** {src.get('access_tier', 'none')}",
    ]
    abstract = str(src.get("abstract") or "").strip()
    if abstract:
        preview = abstract if len(abstract) <= 1000 else abstract[:1000].rstrip() + "…"
        meta_lines.append(f"- **Current abstract:** {preview}")

    notes_section = f"\n### Focus Notes from Main Researcher\n{notes.strip()}\n" if notes.strip() else ""

    return f"""\
## Reference Due-Diligence & Full-Text Acquisition Task

Verify the bibliographic metadata and acquire the best publicly available abstract and full text for `{sid}`.

### Current Record
{chr(10).join(meta_lines)}
{notes_section}
{local_tools_block}

### Rigor & Honesty Rules
1. **Multi-point independent verification**: Cross-check canonical metadata (exact title, full author list, publication year, venue, DOI, canonical URL) across **at least two independent authoritative sources** (e.g., Crossref, Semantic Scholar, OpenAlex, arXiv, PubMed/PMC, ACL Anthology, IEEE/ACM/publisher landing pages, DBLP).
2. **Acquire best available text**:
   - Prefer official HTML, XML/JATS, or LaTeX source when available.
   - Otherwise download the official PDF (or use `local_path` if provided) and extract clean UTF-8 text/Markdown using the local extraction tools above.
   - Verify that the acquired full text / abstract ACTUALLY belongs to the canonical paper (same title, authors, year — catch wrong PDFs, errata, or title collisions!).
3. **Be strictly honest about gaps or failures**:
   - Set `"verification_status"` to:
     - `"verified"`: canonical metadata confirmed across >=2 independent sources AND any acquired text matches the paper. (If the paper is paywalled so only the abstract could be obtained, you may still mark `"verified"` with `"access_tier": "abstract_only"` ONLY if metadata + abstract are solidly confirmed, and explain why full text was unavailable in `"reason"`.)
     - `"partial"`: only 1 source found, or minor metadata fields remain uncertain, or text extraction was incomplete.
     - `"unverifiable"`: paper could not be reliably located/confirmed in public sources.
     - `"conflict"`: independent sources disagree materially, OR the provided `local_path`/URL does not match the claimed citation.
   - **Never fabricate DOIs, venues, authors, abstracts, or full text.**

### Required Output Contract (`finish_rlm`)
Create a local buffer containing ONLY valid JSON for `verification_report`:
```json
{{
  "verification_status": "verified | partial | unverifiable | conflict",
  "access_tier": "full_text | abstract_only | none",
  "source_format": "markdown | text | html | latex | pdf_extracted | ocr_markdown",
  "canonical_metadata": {{
    "title": "",
    "authors": "",
    "year": null,
    "venue": "",
    "doi": "",
    "url": "",
    "local_path": "",
    "citations": null
  }},
  "sources_consulted": ["https://..."],
  "content_matches_metadata": true,
  "reason": "Concise, honest summary of verification evidence, discrepancies, or access limits.",
  "fulltext_path": "",
  "abstract_text": ""
}}
```
- **Delivering full text**: Either place the full unabbreviated UTF-8 text/Markdown in a local buffer mapped to `"acquired_fulltext"` in `finish_rlm(outputs=...)`, OR write it to a local UTF-8 text/Markdown file and put its path in `"fulltext_path"` (prefer `"fulltext_path"` for very large papers, or `"acquired_fulltext"` buffer for moderate papers). Never put ephemeral scratch/temp directory paths (e.g. `/tmp/...`) into `"canonical_metadata.local_path"` — the harness ingests `"fulltext_path"` into its durable corpus store automatically.
- **Delivering abstract**: Put the clean verbatim abstract in `"abstract_text"` inside `verification_report` (or map a local buffer to `"acquired_abstract"`).
- Call `finish_rlm(outputs={{...}}, summary=...)` mapping your JSON report buffer to `"verification_report"` (plus optional `"acquired_abstract"` / `"acquired_fulltext"` buffers).
"""


def _build_reader_header(
    src: Mapping[str, Any],
    *,
    buffer_kind: str,
    text_chars: int,
    text_lines: int,
) -> str:
    sid = str(src["id"])
    tier_note = (
        "FULL UNABBREVIATED TEXT"
        if buffer_kind == "fulltext"
        else "ABSTRACT ONLY (full text not yet acquired — state clearly whenever a question requires full-text details not present in the abstract)"
    )
    parts = [
        f"## Source Context: `{sid}` — {src.get('title') or '(untitled)'}",
        f"- **Authors:** {src.get('authors') or '(unknown)'}",
        f"- **Year / Venue:** {src.get('year') or 'n.d.'} · {src.get('venue') or '(unspecified)'}",
    ]
    if src.get("doi"):
        parts.append(f"- **DOI:** {src['doi']}")
    if src.get("url"):
        parts.append(f"- **URL:** {src['url']}")
    parts.append(f"- **Verification:** {src.get('verification_status', 'unverified')} | **Material:** {tier_note} ({text_chars:,} chars, {text_lines:,} lines)")
    return "\n".join(parts)


def _prepare_reader_source_payload(
    prompt_with_placeholder: str,
    text: str,
    *,
    source_id: str,
    buffer_kind: str,
    text_sha: str,
) -> tuple[str, tuple[SessionArtifact, ...]]:
    """Return ``(final_prompt, startup_artifacts)`` guaranteeing 100% inline full text in context."""
    direct_prompt = prompt_with_placeholder.replace(READER_SOURCE_ARTIFACT_PLACEHOLDER, text)
    if len(json.dumps(direct_prompt, ensure_ascii=True)) <= DIRECT_LAUNCH_INLINE_JSON_BYTES:
        return direct_prompt, ()
    artifact = SessionArtifact(
        name=READER_SOURCE_ARTIFACT_NAME,
        data=text,
        kind="text",
        metadata={
            "source_id": source_id,
            "buffer_kind": buffer_kind,
            "sha256": text_sha,
            "inline_placeholder": READER_SOURCE_ARTIFACT_PLACEHOLDER,
        },
    )
    return prompt_with_placeholder, (artifact,)


def _build_ask_prompt(
    src: Mapping[str, Any],
    questions: Sequence[str],
    *,
    buffer_kind: str,
    text: str,
    is_resume: bool,
) -> str:
    q_lines = "\n".join(f"{idx}. {q}" for idx, q in enumerate(questions, start=1))
    sid = str(src["id"])
    instructions = (
        "### Answering Requirements\n"
        "- The complete unabbreviated source text is provided directly below in your prompt context — read all of it carefully.\n"
        "- Answer EVERY numbered question thoroughly, precisely, and grounded strictly in the provided text.\n"
        "- Quote exact figures, equations, hyperparameters, sample sizes, tables, limitations, and caveats verbatim where relevant.\n"
        "- For each key factual point, include exact verbatim quote snippets (10-30 words) and section/table/line cues so the main researcher can anchor verbatim spans via `attribute_span`.\n"
        "- Organize your report with clear `##` Markdown headings (one per question) and include a dedicated final `## Limitations, Scope Conditions & Counter-Evidence` section summarizing boundary conditions, negative results, and methodological caveats.\n"
        "- If a question is ambiguous or depends on undefined terminology/scope from the parent research discussion, inspect `view(buffer=\"parent_transcript\", line_ranges=\"-150:\")` (user messages and final assistant replies from the parent session) to disambiguate intent — never cite `parent_transcript` as paper evidence.\n"
        "- If the text does NOT state the answer to a question, explicitly say **\"Not stated in the provided text.\"** — never speculate or fill in from outside memory.\n"
        "- Write your complete structured answers into a local scratch buffer and call `finish_rlm(outputs={local_buf: \"answers\"}, summary=...)` with a brief 1-2 sentence summary for the reader log (your full report will be delivered verbatim to the main researcher)."
    )

    if is_resume:
        return (
            f"## Follow-Up Questions on `{sid}`\n\n"
            f"Using the full text already loaded in this session, answer these follow-up question(s):\n\n"
            f"{q_lines}\n\n"
            f"{instructions}"
        )

    header = _build_reader_header(
        src,
        buffer_kind=buffer_kind,
        text_chars=len(text),
        text_lines=count_lines(text),
    )

    return (
        f"{header}\n\n"
        f"### Questions to Answer ({len(questions)})\n{q_lines}\n\n"
        f"{instructions}\n\n"
        f"### Full Unabbreviated Source Text (`{ref_buffer_id(sid, buffer_kind)}`)\n"
        f"<<<BEGIN_SOURCE_TEXT>>>\n"
        f"{READER_SOURCE_ARTIFACT_PLACEHOLDER}\n"
        f"<<<END_SOURCE_TEXT>>>"
    )


def _build_interactive_reader_system_message(
    src: Mapping[str, Any],
    *,
    buffer_kind: str,
    text: str,
    extra_prompt: str = "",
) -> str:
    sid = str(src["id"])
    header = _build_reader_header(
        src,
        buffer_kind=buffer_kind,
        text_chars=len(text),
        text_lines=count_lines(text),
    )
    parts = [
        "## Interactive Paper Interrogation Session",
        "You are in a live **interactive** `science-reader` session with a human researcher.",
        "- Answer the user's questions directly in normal conversation grounded strictly in the paper text below.",
        "- Cite exact numbers, equations, tables, section headers, and short verbatim quotes; clearly state when something is not reported in the paper.",
        "- If the user refers to prior context or terminology from the main research session, inspect `view(buffer=\"parent_transcript\", line_ranges=\"-150:\")` to disambiguate scope — never cite `parent_transcript` as paper evidence.",
    ]
    if extra_prompt.strip():
        parts.append(extra_prompt.strip())
    parts.append(header)
    parts.append(
        f"### Full Unabbreviated Source Text (`{ref_buffer_id(sid, buffer_kind)}`)\n"
        f"<<<BEGIN_SOURCE_TEXT>>>\n{READER_SOURCE_ARTIFACT_PLACEHOLDER}\n<<<END_SOURCE_TEXT>>>"
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Launch Helpers (used by Tools, Panel Actions, and Slash Commands)
# ---------------------------------------------------------------------------


def _complete_worker_tc(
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


def _allocate_tree_job_id(state: State, prefix: str) -> str:
    """Allocate a project-unique worker ``job_id`` (also used as ``SpawnSession.result_key``).

    ``agent-zoo``'s ``RecordStoreSessionResultStore`` persists results per project
    across all sessions, so bare sequential IDs (``sciver_001``, ``sciask_001``)
    collide across sessions, forks, rewinds, and resumed readers in the same project.
    """
    durable = workbench_state(state)
    base = allocate_job_id(durable, prefix)
    smeta = session_state(state)
    parent_sid = str(smeta.session_id or "").strip()
    parent_inst = str(smeta.instance_id or "").strip()
    while True:
        nonce = uuid.uuid4().hex
        suffix = sha256_text(f"{parent_sid}:{parent_inst}:{base}:{nonce}")[:12]
        candidate = f"{base}_{suffix}"
        if candidate not in durable.active_jobs:
            return candidate


def _arm_verifier_drain_timer(state: State, *, needed: bool) -> None:
    rt = workbench_runtime(state)
    if needed:
        if rt.verifier_drain_timer is None:
            rt.verifier_drain_timer = state.io.submit(
                StartTimer(delay_s=VERIFIER_DRAIN_POLL_S),
                tag=TAG_VERIFIER_DRAIN_TIMER,
            )
    elif rt.verifier_drain_timer is not None:
        op = rt.verifier_drain_timer
        rt.verifier_drain_timer = None
        state.io.cancel(op)


def _has_local_queued_verifiers(state: State) -> bool:
    durable = workbench_state(state)
    return any(
        j.get("job_type") == "verify" and j.get("status") == "queued"
        for j in durable.active_jobs.values()
    )


def _cas_seed_if_needed(state: State) -> tuple[dict[str, Any] | None, dict[str, str]]:
    rt = workbench_runtime(state)
    if rt.corpus_cas_version > 0:
        return None, {}
    return build_corpus_seed(state)


def _spawn_verifier_session(
    state: State,
    *,
    job_id: str,
    source_id: str,
    src: Mapping[str, Any],
    prior_status: str,
    notes: str,
    profile_label: str,
    model_name: str,
    extra_prompt: str,
    child_session_id: str,
) -> str:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    parent_sid = str(session_state(state).session_id or "")
    root_sid = effective_root_session_id(state) or parent_sid
    short_label = _short_source_label(src)
    title = f"verify: {short_label}"
    inherited = inherited_session_spec_kwargs(state)

    local_tools_block = format_local_tools_guidance(cfg, config_path=rt.config_path)
    prompt = _build_verifier_prompt(src, notes=notes, local_tools_block=local_tools_block)

    spawn_req = SpawnSession(
        session_id=child_session_id,
        source=SessionSource(kind="fresh"),
        spec=SessionSpec(
            **inherited,
            kind="rlm",
            pipeline_key=MODE_VERIFIER,
            model=model_name,
            parent_session_id=parent_sid,
            root_session_id=root_sid,
            title=title,
            startup_system_message=extra_prompt,
            first_user_message=prompt,
        ),
        watch=True,
        result_key=job_id,
        expected_outputs=(),
        launch_metadata={
            "science_job_id": job_id,
            "science_job_type": "verify",
            "source_id": source_id,
            "profile": profile_label,
        },
    )
    op_id = state.io.submit(spawn_req, tag=TAG_VERIFY_SPAWN, meta={"job_id": job_id, "source_id": source_id})
    existing = durable.active_jobs.get(job_id) or {}
    durable.active_jobs[job_id] = {
        **existing,
        "job_id": job_id,
        "job_type": "verify",
        "source_id": source_id,
        "prior_status": prior_status,
        "child_session_id": child_session_id,
        "instance_id": "",
        "title": title,
        "profile": profile_label,
        "model_name": model_name,
        "extra_prompt": extra_prompt,
        "notes": notes,
        "status": "spawning",
        "created_at": existing.get("created_at") or utc_now_iso(),
        "finished_at": "",
        "summary": "",
        "error": "",
    }
    rt.job_ops[op_id] = job_id
    state.dirty = True
    ensure_science_job_provider(state)
    if not rt.is_rlm_bridge:
        publish_active_panels(state)
    return (
        f"Dispatched verifier for [{source_id}] ({short_label}, job_id={job_id}) — "
        "verification results will arrive on completion."
    )


def submit_verify_source_request(
    state: State,
    source_id: str,
    *,
    notes: str = "",
    profile: str = "",
    tc: ToolCall | None = None,
    owner_tool: Any = None,
) -> tuple[bool, str]:
    """Submit a tree-scoped CAS verifier slot/queue request for ``source_id``."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    sid = str(source_id or "").strip()
    if not sid:
        return False, "source_id must be a non-empty string."

    # Fast local duplicate check before allocating a new job_id (CAS pool still checks across sibling RLMs).
    for existing in durable.active_jobs.values():
        if (
            existing.get("job_type") == "verify"
            and existing.get("source_id") == sid
            and existing.get("status") in {"queued", "spawning", "running", "cancelling"}
        ):
            st = str(existing.get("status") or "running")
            ref = str(existing.get("child_session_id") or existing.get("job_id") or "")
            if st == "queued":
                return False, f"Verification is already queued for {sid} (job {existing.get('job_id')})."
            return False, f"Verification is already running for {sid} (session {ref})."

    try:
        model_name, extra_prompt, profile_label = resolve_science_role_profile(
            state,
            "verifier",
            override_profile=profile,
        )
    except ValueError as exc:
        return False, str(exc)

    job_id = _allocate_tree_job_id(state, "sciver")
    parent_sid = str(session_state(state).session_id or "") or "default"
    root_sid = effective_root_session_id(state) or parent_sid
    child_sid = _worker_session_id("rlm", parent_sid=parent_sid, job_id=job_id, source_id=sid)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_needed(state)

    op_id = state.io.submit(
        VerifierPoolRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            root_session_id=root_sid,
            corpus_key=ckey,
            action="submit",
            job_id=job_id,
            source_id=sid,
            owner_session_id=parent_sid,
            child_session_id=child_sid,
            notes=notes,
            max_concurrent=int(cfg.limits.max_concurrent_verifiers),
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_VERIFIER_POOL,
        meta={"action": "submit", "job_id": job_id, "source_id": sid},
    )
    rt.verifier_pool_ops[op_id] = {
        "action": "submit",
        "tc": tc,
        "job_id": job_id,
        "source_id": sid,
        "notes": notes,
        "profile": profile,
        "model_name": model_name,
        "extra_prompt": extra_prompt,
        "profile_label": profile_label,
        "child_session_id": child_sid,
    }
    if tc is not None:
        tc.waiting_op = op_id
        tc._owner = owner_tool
    return True, f"Submitted verification request for [{sid}] (job_id={job_id})."


def _release_verifier_slot(state: State, job_id: str) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    parent_sid = str(session_state(state).session_id or "") or "default"
    root_sid = effective_root_session_id(state) or parent_sid
    ckey = effective_corpus_key(state, durable)
    op_id = state.io.submit(
        VerifierPoolRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            root_session_id=root_sid,
            corpus_key=ckey,
            action="release",
            job_id=job_id,
            owner_session_id=parent_sid,
            max_concurrent=int(cfg.limits.max_concurrent_verifiers),
        ),
        tag=TAG_VERIFIER_POOL,
        meta={"action": "release", "job_id": job_id},
    )
    rt.verifier_pool_ops[op_id] = {"action": "release", "job_id": job_id}


def request_verifier_queue_drain(state: State) -> None:
    """Attempt to promote locally queued verifier jobs in this root session tree."""
    if not _has_local_queued_verifiers(state):
        _arm_verifier_drain_timer(state, needed=False)
        return
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    # Coalesce duplicate in-flight claim_next requests.
    if any(info.get("action") == "claim_next" for info in rt.verifier_pool_ops.values()):
        return
    cfg = workbench_config(state)
    parent_sid = str(session_state(state).session_id or "") or "default"
    root_sid = effective_root_session_id(state) or parent_sid
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_needed(state)
    op_id = state.io.submit(
        VerifierPoolRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            root_session_id=root_sid,
            corpus_key=ckey,
            action="claim_next",
            owner_session_id=parent_sid,
            max_concurrent=int(cfg.limits.max_concurrent_verifiers),
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_VERIFIER_POOL,
        meta={"action": "claim_next"},
    )
    rt.verifier_pool_ops[op_id] = {"action": "claim_next"}


def launch_verify_source(
    state: State,
    source_id: str,
    *,
    notes: str = "",
    profile: str = "",
) -> tuple[bool, str]:
    """Dispatch (or queue under the tree concurrency cap) a ``science-verifier`` worker."""
    return submit_verify_source_request(state, source_id, notes=notes, profile=profile)


def launch_ask_source(
    state: State,
    source_id: str,
    questions: str | Sequence[str],
    *,
    allow_abstract_only: bool = False,
    resume_last: bool = False,
    profile: str = "",
) -> tuple[bool, str]:
    """Dispatch a visible ``science-reader`` RLM session to answer 1..N questions on full text."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    sid = str(source_id or "").strip()
    src = durable.sources.get(sid)
    if src is None:
        return False, f"Unknown source_id {sid!r}."

    if isinstance(questions, str):
        q_list = [questions.strip()] if questions.strip() else []
    elif isinstance(questions, Sequence):
        q_list = [str(q).strip() for q in questions if str(q).strip()]
    else:
        q_list = []

    if not q_list:
        return False, "questions must include at least one non-empty question."
    max_q = cfg.limits.max_batch_questions
    if len(q_list) > max_q:
        return False, f"Too many questions ({len(q_list)}); maximum per ask_source batch is {max_q}."

    fulltext = get_source_tracked_text(durable, rt, sid, "fulltext")
    abstract = get_source_tracked_text(durable, rt, sid, "abstract")
    if fulltext and fulltext.strip():
        buffer_kind = "fulltext"
        text = fulltext
    elif allow_abstract_only and abstract and abstract.strip():
        buffer_kind = "abstract"
        text = abstract
    else:
        has_abs = bool(abstract and abstract.strip())
        if has_abs:
            return (
                False,
                f"{sid} only has an abstract tracked (access_tier=abstract_only); full text is required by default. "
                f"Run verify_source({sid!r}) or set_source_text({sid!r}, kind='fulltext', ...) first, "
                "or pass allow_abstract_only=True only for abstract-level screening.",
            )
        return (
            False,
            f"{sid} has no tracked full text or abstract (access_tier=none). "
            f"Acquire text via verify_source({sid!r}) or set_source_text({sid!r}, ...) first.",
        )

    try:
        model_name, extra_prompt, profile_label = resolve_science_role_profile(
            state,
            "reader",
            override_profile=profile,
        )
    except ValueError as exc:
        return False, str(exc)

    text_sha = sha256_text(text)
    resumed_note = ""
    resume_sid = ""
    if resume_last:
        last_sid = str(src.get("last_reader_session_id") or "").strip()
        last_sha = str(src.get("last_reader_text_sha256") or "").strip()
        last_buf = str(src.get("last_reader_buffer") or "").strip()
        if last_sid and last_sha == text_sha and last_buf == buffer_kind:
            busy_resume = any(
                j.get("child_session_id") == last_sid
                and j.get("status") in {"queued", "spawning", "running", "cancelling"}
                for j in durable.active_jobs.values()
            )
            if busy_resume:
                resumed_note = " (prior reader session is currently busy; started fresh session)"
            else:
                resume_sid = last_sid
        elif last_sid and last_sha != text_sha:
            resumed_note = " (source text changed since last reader session; started fresh session)"
        else:
            resumed_note = " (no prior reader session for this source; started fresh session)"

    submit_parent_transcript_mirror(state)
    job_id = _allocate_tree_job_id(state, "sciask")
    parent_sid = str(session_state(state).session_id or "")
    root_sid = effective_root_session_id(state) or parent_sid
    child_sid = resume_sid or _worker_session_id("rlm", parent_sid=parent_sid, job_id=job_id, source_id=sid)
    is_resume = bool(resume_sid)
    short_label = _short_source_label(src)
    title = f"ask: {short_label}"
    inherited = inherited_session_spec_kwargs(state)

    prompt_template = _build_ask_prompt(
        src,
        q_list,
        buffer_kind=buffer_kind,
        text=text,
        is_resume=is_resume,
    )
    if is_resume:
        prompt = prompt_template
        inputs: tuple[SessionArtifact, ...] = ()
    else:
        prompt, inputs = _prepare_reader_source_payload(
            prompt_template,
            text,
            source_id=sid,
            buffer_kind=buffer_kind,
            text_sha=text_sha,
        )

    spawn_req = SpawnSession(
        session_id=child_sid,
        source=(
            SessionSource(kind="resume", session_id=resume_sid)
            if is_resume
            else SessionSource(kind="fresh")
        ),
        spec=SessionSpec(
            **inherited,
            kind="rlm",
            pipeline_key=MODE_READER,
            model=model_name,
            parent_session_id=parent_sid,
            root_session_id=root_sid,
            title=title,
            startup_system_message="" if is_resume else extra_prompt,
            first_user_message=prompt,
        ),
        watch=True,
        result_key=job_id,
        inputs=inputs,
        expected_outputs=("answers",),
        launch_metadata={
            "science_job_id": job_id,
            "science_job_type": "ask",
            "source_id": sid,
            "buffer_kind": buffer_kind,
            "question_count": len(q_list),
            "resumed": is_resume,
            "profile": profile_label,
        },
    )
    op_id = state.io.submit(spawn_req, tag=TAG_ASK_SPAWN, meta={"job_id": job_id, "source_id": sid})
    durable.active_jobs[job_id] = {
        "job_id": job_id,
        "job_type": "ask",
        "source_id": sid,
        "child_session_id": child_sid,
        "instance_id": "",
        "title": title,
        "profile": profile_label,
        "model_name": model_name,
        "buffer_kind": buffer_kind,
        "text_sha256": text_sha,
        "questions": list(q_list),
        "resumed": is_resume,
        "status": "spawning",
        "created_at": utc_now_iso(),
        "finished_at": "",
        "summary": "",
        "error": "",
    }
    rt.job_ops[op_id] = job_id
    state.dirty = True
    ensure_science_job_provider(state)
    publish_active_panels(state)
    q_noun = "question" if len(q_list) == 1 else "questions"
    mode_tag = "resumed" if is_resume else "fresh"
    return (
        True,
        f"Dispatched reader for [{sid}] ({len(q_list)} {q_noun}, {buffer_kind}, {mode_tag}, job_id={job_id})"
        f"{resumed_note} — answers will arrive on completion.",
    )


def launch_interactive_source_reader(
    state: State,
    source_id: str,
    *,
    profile: str = "",
) -> tuple[bool, str]:
    """Spawn a live interactive ``science-reader`` session for the user and attach once ready."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    sid = str(source_id or "").strip()
    src = durable.sources.get(sid)
    if src is None:
        return False, f"Unknown source_id {sid!r}."

    fulltext = get_source_tracked_text(durable, rt, sid, "fulltext")
    abstract = get_source_tracked_text(durable, rt, sid, "abstract")
    if fulltext and fulltext.strip():
        buffer_kind = "fulltext"
        text = fulltext
    elif abstract and abstract.strip():
        buffer_kind = "abstract"
        text = abstract
    else:
        return (
            False,
            f"{sid} has no tracked full text or abstract yet. Press [v] to verify & acquire text first.",
        )

    try:
        model_name, extra_prompt, profile_label = resolve_science_role_profile(
            state,
            "interactive_reader",
            override_profile=profile,
        )
    except ValueError as exc:
        return False, str(exc)

    submit_parent_transcript_mirror(state)
    job_id = allocate_job_id(durable, "sciint")
    parent_sid = str(session_state(state).session_id or "")
    child_sid = _worker_session_id("ask", parent_sid=parent_sid, job_id=job_id, source_id=sid)
    short_label = _short_source_label(src)
    title = f"ask: {short_label}"
    inherited = inherited_session_spec_kwargs(state)

    sys_template = _build_interactive_reader_system_message(
        src,
        buffer_kind=buffer_kind,
        text=text,
        extra_prompt=extra_prompt,
    )
    sys_msg, inputs = _prepare_reader_source_payload(
        sys_template,
        text,
        source_id=sid,
        buffer_kind=buffer_kind,
        text_sha=sha256_text(text),
    )

    spawn_req = SpawnSession(
        session_id=child_sid,
        source=SessionSource(kind="fresh"),
        spec=SessionSpec(
            **inherited,
            kind="default",
            pipeline_key=MODE_READER,
            model=model_name,
            parent_session_id=parent_sid,
            title=title,
            startup_system_message=sys_msg,
            first_user_message="",
        ),
        wait_ready=True,
        ready_timeout_s=30.0,
        watch=False,
        result_key="",
        inputs=inputs,
        launch_metadata={
            "science_job_id": job_id,
            "science_job_type": "interactive_reader",
            "source_id": sid,
            "buffer_kind": buffer_kind,
            "profile": profile_label,
        },
    )
    op_id = state.io.submit(spawn_req, tag=TAG_INTERACTIVE_SPAWN, meta={"job_id": job_id, "source_id": sid})
    durable.active_jobs[job_id] = {
        "job_id": job_id,
        "job_type": "interactive_reader",
        "source_id": sid,
        "child_session_id": child_sid,
        "instance_id": "",
        "title": title,
        "profile": profile_label,
        "model_name": model_name,
        "buffer_kind": buffer_kind,
        "status": "spawning",
        "created_at": utc_now_iso(),
        "finished_at": "",
        "summary": "",
        "error": "",
    }
    rt.job_ops[op_id] = job_id
    tier_note = "full text" if buffer_kind == "fulltext" else "abstract only"
    return True, f"Launching interactive reader for {sid} ({tier_note})..."


# ---------------------------------------------------------------------------
# Verifier JSON Parsing & Ingestion Helpers
# ---------------------------------------------------------------------------


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty verification_report output.")
    # Strip optional markdown code fences around JSON.
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("verification_report must be a JSON object.")
    return parsed


def _submit_cas_verification_ingest(
    state: State,
    *,
    job_id: str,
    source_id: str,
    payload: dict[str, Any],
    interrupt_prefix_failed: str = "",
) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    cfg = workbench_config(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_needed(state)
    op = state.io.submit(
        CorpusCasMutateRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            op="ingest_verification",
            payload=payload,
            max_span_chars=cfg.limits.max_span_chars,
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_VERIFY_CAS_INGEST,
        meta={"source_id": source_id, "job_id": job_id},
    )
    rt.corpus_ops[op] = {
        "op_type": "verifier_cas_ingest",
        "job_id": job_id,
        "source_id": source_id,
        "outcome": str(payload.get("outcome") or "complete"),
        "interrupt_prefix_failed": interrupt_prefix_failed,
    }


def _submit_cas_reader_log(
    state: State,
    *,
    source_id: str,
    job_id: str,
    status: str,
    buffer_kind: str,
    question_count: int,
    child_session_id: str = "",
    text_sha256: str = "",
    buffer_id: str = "",
    summary: str = "",
    error: str = "",
) -> None:
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    ckey = effective_corpus_key(state, durable)
    seed_manifest, seed_blobs = _cas_seed_if_needed(state)
    op = state.io.submit(
        CorpusCasMutateRequest(
            state_root=_state_root_str(state),
            project_name=_project_name(state),
            corpus_key=ckey,
            op="append_reader_log",
            payload={
                "source_id": source_id,
                "job_id": job_id,
                "status": status,
                "buffer_kind": buffer_kind,
                "question_count": question_count,
                "child_session_id": child_session_id,
                "text_sha256": text_sha256,
                "buffer_id": buffer_id,
                "summary": summary,
                "error": error,
            },
            known_blob_shas=known_blob_shas(state),
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        ),
        tag=TAG_ASK_CAS_LOG,
        meta={"source_id": source_id, "job_id": job_id},
    )
    rt.corpus_ops[op] = {"op_type": "reader_cas_log", "source_id": source_id, "job_id": job_id}


def _apply_verifier_report(
    state: State,
    job: dict[str, Any],
    outputs: Mapping[str, str],
    summary: str,
    emit: EmitFn,
) -> None:
    del emit
    cfg = workbench_config(state)
    sid = str(job.get("source_id") or "")
    job_id = str(job.get("job_id") or "")
    job_part = f" | job={job_id}" if job_id else ""

    raw_report = str(outputs.get("verification_report") or "").strip()
    if not raw_report:
        for key, val in outputs.items():
            if "report" in key.lower() or "verif" in key.lower():
                raw_report = str(val).strip()
                break

    if not raw_report:
        _submit_cas_verification_ingest(
            state,
            job_id=job_id,
            source_id=sid,
            payload={
                "source_id": sid,
                "job_id": job_id,
                "outcome": "failed",
                "fallback_status": "failed",
                "reason": "Worker exited without required verification_report JSON buffer.",
            },
            interrupt_prefix_failed=(
                f"[Science verification failed: {sid}{job_part}] Worker did not return verification_report JSON. "
                f"Summary: {_clean_inline(summary) or '(none)'}"
            ),
        )
        return

    try:
        report = _extract_json_object(raw_report)
    except Exception as exc:
        _submit_cas_verification_ingest(
            state,
            job_id=job_id,
            source_id=sid,
            payload={
                "source_id": sid,
                "job_id": job_id,
                "outcome": "failed",
                "fallback_status": "failed",
                "reason": f"Malformed verification_report JSON: {exc}",
            },
            interrupt_prefix_failed=(
                f"[Science verification failed: {sid}{job_part}] Malformed verification_report JSON ({exc})."
            ),
        )
        return

    seen_vs: set[str] = set()
    sources_consulted: list[str] = []
    for raw_u in report.get("sources_consulted") or []:
        u = str(raw_u).strip()
        if u and u not in seen_vs:
            seen_vs.add(u)
            sources_consulted.append(u)

    _submit_cas_verification_ingest(
        state,
        job_id=job_id,
        source_id=sid,
        payload={
            "source_id": sid,
            "job_id": job_id,
            "outcome": "complete",
            "verification_status": str(report.get("verification_status") or "partial").strip().lower(),
            "reason": str(report.get("reason") or summary or "").strip(),
            "sources_consulted": sources_consulted,
            "source_format": str(report.get("source_format") or "").strip(),
            "content_matches_metadata": report.get("content_matches_metadata"),
            "canonical_metadata": report.get("canonical_metadata"),
            "acquired_abstract": str(outputs.get("acquired_abstract") or report.get("abstract_text") or "").strip(),
            "acquired_fulltext": str(outputs.get("acquired_fulltext") or ""),
            "fulltext_path": str(report.get("fulltext_path") or "").strip(),
            "cwd": session_cwd(state),
            "ocr_command": cfg.local_tools.ocr_command,
            "pdf_text_command": cfg.local_tools.pdf_text_command,
        },
    )


def _format_verification_interrupt(
    src: Mapping[str, Any],
    *,
    updated_meta: Sequence[str],
    stale_spans: Sequence[str],
    reason: str,
    ingest_warning: str = "",
    job_id: str = "",
) -> str:
    sid = str(src["id"])
    label = _short_source_label(src)
    vstatus = str(src.get("verification_status") or "unverified")
    tier = str(src.get("access_tier") or "none")
    job_part = f" | job={job_id}" if job_id else ""
    lines = [f"[Science verification: {label} -> {vstatus} | access={tier}{job_part}]"]
    if tier == "full_text":
        lines.append(
            f"Full text ready: {ref_fulltext_buffer_id(sid)} "
            f"({int(src.get('fulltext_chars') or 0):,} chars, {int(src.get('fulltext_lines') or 0):,} lines)"
        )
    elif tier == "abstract_only":
        lines.append(f"Abstract ready: {ref_abstract_buffer_id(sid)} (full text not acquired)")
    if updated_meta:
        lines.append(f"Metadata updated: {', '.join(updated_meta)}")
    if stale_spans:
        lines.append(f"WARNING: Stale spans invalidated by updated text (re-attribute): {', '.join(stale_spans)}")
    if ingest_warning:
        lines.append(f"Ingestion warning: {ingest_warning}")
    if reason:
        lines.append(f"Evidence: {reason}")
    return "\n".join(lines)


@dataclass
class ScienceReportQueued(Event):
    """Internal event signaling that one or more full science-reader reports are ready for delivery."""

    source_id: str = ""
    job_id: str = ""


class ScienceReportDelivery:
    """Deliver queued ``science-reader`` reports in full as untruncated system-generated user entries.

    Enforces the exact same role-adjacency, tool-batch, and in-flight-LLM invariants as
    ``InterruptDelivery`` while bypassing ``MAX_INTERRUPT_CHARS`` / ``MAX_INTERRUPT_LINES``
    so the main agent always receives the complete reader report directly in context.
    Any co-pending standard ``state.pending_interrupts`` are drained through
    ``format_interrupt_batch`` and merged into the same user entry so consecutive
    ``user`` entries never occur and standard interrupts retain default truncation safety.
    """

    handles = (SessionRestored, TurnSettled, ReadinessReady, ScienceReportQueued, LLMFailed)
    reads = {"entries", "step"}
    optional_reads = {"pending_interrupts"}
    writes = {"entries", "pending_interrupts"}
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if getattr(state, "shutdown", False):
            return
        if isinstance(event, LLMFailed) and bool(getattr(event, "context_limit", False)):
            return
        if not state.readiness.is_ready:
            return
        durable = workbench_state(state)
        queue = durable.pending_reader_reports
        if not queue:
            return
        if state.pending_tool_calls:
            return
        if getattr(state, "active_llm", None) is not None:
            return
        last_entry = next(
            (e for e in reversed(state.entries) if not getattr(e, "forgotten", False)),
            None,
        )
        last_role = last_entry.role if last_entry is not None else ""
        if last_role == "user":
            return

        batch_items = list(queue)
        queue.clear()
        parts = [str(it.get("text") or "") for it in batch_items if str(it.get("text") or "").strip()]
        if not parts:
            return

        std_copy: list[str] = []
        if isinstance(event, SessionRestored):
            saved_startup = state.features.pop("core.startup_interrupts", None)
            if isinstance(saved_startup, list):
                std_copy.extend(item for item in saved_startup if isinstance(item, str) and item)
        pending_std = getattr(state, "pending_interrupts", None)
        if isinstance(pending_std, list) and pending_std:
            std_copy.extend(item for item in pending_std if isinstance(item, str) and item)
            pending_std.clear()
        if std_copy:
            _, std_merged = format_interrupt_batch(std_copy)
            if std_merged.strip():
                # Avoid carrying InterruptDelivery's exact truncation trailer into an intentionally
                # untruncated ScienceReportDelivery entry (which would trip Global Invariant 17).
                std_merged = std_merged.replace(
                    "[Interrupt truncated by safety cap before delivery.]",
                    "[Standard interrupt notice truncated before merging with science reader report.]",
                )
                parts.insert(0, std_merged)

        merged_text = "\n\n".join(parts)
        entry_meta: dict[str, Any] = {
            "science_delivery_source": "science_reader_report",
            "science_reader_reports": [
                {
                    "source_id": str(it.get("source_id") or ""),
                    "job_id": str(it.get("job_id") or ""),
                    "buffer_id": str(it.get("buffer_id") or ""),
                }
                for it in batch_items
            ],
        }
        entry = Entry(
            messages=[{"role": "user", "content": merged_text}],
            index=len(state.entries),
            step=state.step,
            system_generated=True,
            metadata=entry_meta,
        )
        state.entries.append(entry)
        state.dirty = True
        state.done = False
        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
        # Only wake PacingScheduler via empty-message InterruptQueued when PacingScheduler will not
        # already reconcile on this event (or needs an active await timer cancelled).
        is_awaiting = (
            getattr(state, "activity", "active") == "awaiting"
            or getattr(state, "await_timer_op", None) is not None
        )
        if isinstance(event, (SessionRestored, ScienceReportQueued, LLMFailed)) or (
            isinstance(event, ReadinessReady) and is_awaiting
        ):
            emit(InterruptQueued(message="", source="science_reader_report"))


def _apply_ask_result(
    state: State,
    job: dict[str, Any],
    outputs: Mapping[str, str],
    summary: str,
    emit: EmitFn,
) -> None:
    durable = workbench_state(state)
    sid = str(job.get("source_id") or "")
    job_id = str(job.get("job_id") or "")
    src = durable.sources.get(sid)

    answers = str(outputs.get("answers") or "").strip()
    if not answers and outputs:
        answers = next((str(v).strip() for v in outputs.values() if str(v or "").strip()), "")

    questions = job.get("questions") or []
    q_count = len(questions)
    q_noun = "question" if q_count == 1 else "questions"
    buf_kind = str(job.get("buffer_kind") or "fulltext")
    label = _short_source_label(src) if src is not None else sid
    job_part = f", job={job_id}" if job_id else ""
    clean_summary = _clean_inline(summary)
    rt = workbench_runtime(state)

    if not answers:
        err_msg = clean_summary or "Reader exited without returning answers."
        job["status"] = "failed"
        job["summary"] = ""
        job["error"] = err_msg
        if src is not None:
            append_reader_log(
                src,
                job_id=job_id,
                status="failed",
                buffer_kind=buf_kind,
                question_count=q_count,
                error=err_msg,
            )
        _submit_cas_reader_log(
            state,
            source_id=sid,
            job_id=job_id,
            status="failed",
            buffer_kind=buf_kind,
            question_count=q_count,
            child_session_id=str(job.get("child_session_id") or ""),
            text_sha256=str(job.get("text_sha256") or ""),
            error=err_msg,
        )
        if not rt.is_rlm_bridge:
            publish_active_panels(state)
        body = f"[Science reader failed: {label} ({q_count} {q_noun}, {buf_kind}{job_part})]\nError: {err_msg}"
        _queue_interrupt(state, emit, body)
        return

    if src is not None:
        src["last_reader_session_id"] = str(job.get("child_session_id") or "")
        src["last_reader_text_sha256"] = str(job.get("text_sha256") or "")
        src["last_reader_buffer"] = str(job.get("buffer_kind") or "fulltext")

    header = f"[Science reader complete: {label} ({q_count} {q_noun}, {buf_kind}{job_part})]"
    caution = (
        "\nNote: Answered from ABSTRACT ONLY (full text not yet acquired)."
        if buf_kind == "abstract"
        else ""
    )

    buf_id = ""
    buf_note = ""
    total_lines = len(answers.splitlines())
    bm = getattr(state, "buffer_manager", None)
    if bm is not None:
        buf_id, _ = bm.create_scratch_buffer(
            answers,
            path=f"<ask_source:{sid}:{job_id or 'reader'}>",
            turn=int(getattr(state, "step", 0) or 0),
        )
        job["answer_buffer_id"] = buf_id
        buf_note = f"\nFull report ({len(answers):,} chars, {total_lines} lines) also stored in buffer `{buf_id}`."

    if src is not None:
        append_reader_log(
            src,
            job_id=job_id,
            status="completed",
            buffer_kind=buf_kind,
            question_count=q_count,
            buffer_id=buf_id,
            summary=clean_summary,
        )
    _submit_cas_reader_log(
        state,
        source_id=sid,
        job_id=job_id,
        status="completed",
        buffer_kind=buf_kind,
        question_count=q_count,
        child_session_id=str(job.get("child_session_id") or ""),
        text_sha256=str(job.get("text_sha256") or ""),
        buffer_id=buf_id,
        summary=clean_summary,
    )

    if not rt.is_rlm_bridge:
        publish_active_panels(state)
    summary_line = f"\nSummary: {clean_summary}" if clean_summary else ""
    body = f"{header}{caution}{summary_line}{buf_note}\n\n{answers}"
    durable.pending_reader_reports.append(
        {
            "text": body,
            "source_id": sid,
            "job_id": job_id,
            "buffer_id": buf_id,
        }
    )
    state.dirty = True
    emit(ScienceReportQueued(source_id=sid, job_id=job_id))


# ---------------------------------------------------------------------------
# Tools: VerifySource & AskSource
# ---------------------------------------------------------------------------


class VerifySource(Tool):
    """Dispatch a visible verification RLM worker to cross-check metadata and acquire full text."""

    name = "verify_source"
    group = "Science Workbench"
    io_tag = TAG_VERIFIER_POOL
    handles = (RunToolCall, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=True, bridge_only=self._bridge_only)

    def call(
        self,
        state: State,
        source_id: str,
        notes: str = "",
        profile: str = "",
    ) -> str:
        """Dispatch a visible ``science-verifier`` sub-agent to verify a registered source.

        The verifier independently cross-checks bibliographic metadata across >=2 authoritative
        sources, acquires the best available abstract and full text (using configured local
        PDF/OCR tools when needed), confirms the acquired text matches the canonical paper,
        and reports an honest status (``verified``, ``partial``, ``unverifiable``, or ``conflict``).
        Respects ``limits.max_concurrent_verifiers`` within the primary science session tree,
        automatically queuing additional submissions until a slot opens.

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            notes: Optional verification hints (e.g. suspect DOI, local PDF path, specific arXiv version).
            profile: Optional profile or model override (defaults to ``profiles.verifier`` in config.yaml).
        """
        raise NotImplementedError("VerifySource executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_worker_tc(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            args = dict(tc.parsed_args or {})
            ok, msg = submit_verify_source_request(
                state,
                str(args.get("source_id") or ""),
                notes=str(args.get("notes") or ""),
                profile=str(args.get("profile") or ""),
                tc=tc,
                owner_tool=self,
            )
            if not ok:
                _complete_worker_tc(tc, f"ERROR: {msg}", event.ts, emit, error=True)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.verifier_pool_ops.get(event.op_id)
            if pending is not None and pending.get("action") == "submit" and pending.get("tc") is not None:
                rt.verifier_pool_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.verifier_pool_ops.items()):
                if info.get("action") == "submit" and info.get("tc") is not None:
                    rt.verifier_pool_ops.pop(op, None)
                    state.io.cancel(op)


class AskSource(Tool):
    """Ask one or a batch of questions about a source via a full-text ``science-reader`` RLM."""

    name = "ask_source"
    group = "Science Workbench"
    io_tag = TAG_ASK_CAS_SYNC
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()

    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=True, bridge_only=self._bridge_only)

    def call(
        self,
        state: State,
        source_id: str,
        questions: list[str] | str,
        allow_abstract_only: bool = False,
        resume_last: bool = False,
        profile: str = "",
    ) -> str:
        """Dispatch a visible ``science-reader`` RLM with the paper's full unabbreviated text in context.

        The reader has NO grep, glob, tree, or terminal tools — preventing snippet-peeking and
        forcing thorough full-text reading. Send all related questions in a single batch!

        Args:
            source_id: Registered source ID (e.g. ``src_01``).
            questions: A single question string or a list of questions (up to 12) to answer in one pass.
            allow_abstract_only: Set True ONLY to ask screening questions on an ``abstract_only`` source.
                Defaults to False (requires tracked full text).
            resume_last: Set True to resume the last reader session for this source (only if the tracked
                text SHA-256 is unchanged). Defaults to False (fresh session to avoid compaction).
            profile: Optional profile or model override (defaults to ``profiles.reader`` in config.yaml).
        """
        raise NotImplementedError("AskSource executes via handle()")

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, RunToolCall):
            tc = event.tool_call
            if tc.name != self.name or tc.result is not None:
                return
            event.stop()
            if tc.started_at is None:
                tc.started_at = event.ts
            if not self.available(state):
                _complete_worker_tc(tc, f"ERROR: {self.name} is not currently available.", event.ts, emit, error=True)
                return
            durable = workbench_state(state)
            rt = workbench_runtime(state)
            ckey = effective_corpus_key(state, durable)
            seed_manifest, seed_blobs = _cas_seed_if_needed(state)
            mirror_sid = ""
            mirror_text = ""
            if can_mirror_parent_transcript(state):
                mirror_sid = str(session_state(state).session_id or "").strip()
                mirror_text = render_prose_transcript(state)
            op = state.io.submit(
                CorpusCasSyncRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    corpus_key=ckey,
                    known_version=int(rt.corpus_cas_version or 0),
                    known_blob_shas=known_blob_shas(state),
                    seed_manifest=seed_manifest,
                    seed_blobs=seed_blobs,
                    mirror_transcript_session_id=mirror_sid,
                    mirror_transcript_text=mirror_text,
                ),
                tag=TAG_ASK_CAS_SYNC,
                meta={"corpus_key": ckey, "mirror_transcript_sha": sha256_text(mirror_text) if mirror_text else ""},
            )
            rt.corpus_ops[op] = {
                "op_type": "ask_cas_sync",
                "tc": tc,
                "mirror_transcript_sha": sha256_text(mirror_text) if mirror_text else "",
            }
            tc._owner = self
            tc.waiting_op = op
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != "ask_cas_sync":
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc: ToolCall = pending["tc"]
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
            args = dict(tc.parsed_args or {})
            ok, msg = launch_ask_source(
                state,
                str(args.get("source_id") or ""),
                args.get("questions") or [],
                allow_abstract_only=bool(args.get("allow_abstract_only", False)),
                resume_last=bool(args.get("resume_last", False)),
                profile=str(args.get("profile") or ""),
            )
            _complete_worker_tc(tc, msg if ok else f"ERROR: {msg}", event.ts, emit, error=not ok)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == "ask_cas_sync":
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == "ask_cas_sync":
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


# ---------------------------------------------------------------------------
# External RLM Job Provider Registration (for rlm_status / cancel_rlm / idle)
# ---------------------------------------------------------------------------


def list_science_external_jobs(state: State) -> list[ExternalRLMJobView]:
    """Expose Science Workbench verifier & reader workers to core ``rlm_status``."""
    durable = workbench_state(state)
    views: list[ExternalRLMJobView] = []
    for jid, job in sorted(durable.active_jobs.items()):
        jtype = str(job.get("job_type") or "")
        if jtype == "interactive_reader":
            continue
        raw_status = str(job.get("status") or "spawning")
        if raw_status == "spawning":
            norm_status = "launching"
        elif raw_status == "queued":
            norm_status = "waiting"
        else:
            norm_status = raw_status
        sid = str(job.get("source_id") or "")
        task_name = f"{jtype}:{sid}" if jtype and sid else str(job.get("title") or jid)
        summary = str(job.get("summary") or "")
        buf_id = str(job.get("answer_buffer_id") or "")
        if buf_id and buf_id not in summary:
            summary = f"{summary} (buffer={buf_id})" if summary else f"buffer={buf_id}"
        views.append(
            ExternalRLMJobView(
                job_id=jid,
                status=norm_status,
                task_name=task_name,
                profile=str(job.get("profile") or job.get("model_name") or ""),
                child_session_id=str(job.get("child_session_id") or ""),
                instance_id=str(job.get("instance_id") or ""),
                summary=summary,
                error=str(job.get("error") or ""),
                source="science-workbench",
                is_terminal=norm_status in RLM_TERMINAL_STATUSES,
                can_cancel=True,
            )
        )
    return views


def cancel_science_job(state: State, job_id: str, reason: str = "") -> str:
    """Cancel an active Science Workbench verifier or reader worker via ``StopSession``."""
    durable = workbench_state(state)
    rt = workbench_runtime(state)
    job = durable.active_jobs.get(job_id)
    if job is None:
        raise ValueError(f"Unknown science worker job_id {job_id!r}")
    status = str(job.get("status") or "")
    if status in RLM_TERMINAL_STATUSES:
        return f"Science worker job {job_id} is already {status}."
    if status == "cancelling":
        return f"Cancellation already in progress for science worker job {job_id}."
    if status == "queued":
        job["status"] = "cancelled"
        job["error"] = _clean_inline(reason or "cancel_rlm")
        job["finished_at"] = utc_now_iso()
        state.dirty = True
        _release_verifier_slot(state, job_id)
        if not rt.is_rlm_bridge:
            publish_active_panels(state)
        return f"Cancelled queued science worker job {job_id}."

    job["status"] = "cancelling"
    job["error"] = _clean_inline(reason or "cancel_rlm")
    op_id = state.io.submit(
        StopSession(
            session_id=str(job.get("child_session_id") or ""),
            instance_id=str(job.get("instance_id") or ""),
            result_key=job_id,
            mode="terminate",
            spawned_policy="terminate",
            reason=str(reason or "cancel_rlm"),
            save=True,
            check_result_before_stop=True,
        ),
        tag=TAG_JOB_CANCEL,
        meta={"job_id": job_id, "source_id": str(job.get("source_id") or "")},
    )
    rt.cancel_ops[op_id] = job_id
    state.dirty = True
    publish_active_panels(state)
    return f"Cancellation requested for science worker job {job_id}."


def _has_pending_reader_reports(state: State) -> bool:
    return bool(workbench_state(state).pending_reader_reports)


def ensure_science_job_provider(state: State) -> None:
    """Register the Science Workbench job provider and pending-report busy predicate on ``state`` (idempotent)."""
    register_external_rlm_job_provider(
        state,
        ExternalRLMJobProvider(
            name="science-workbench",
            list_jobs=list_science_external_jobs,
            cancel_job=cancel_science_job,
        ),
    )
    turn_state(state).busy_predicates["science_pending_reader_reports"] = _has_pending_reader_reports


# ---------------------------------------------------------------------------
# Lifecycle & Restart-Recovery Handler for Science Worker Sessions
# ---------------------------------------------------------------------------


class ScienceJobHandler:
    """Handle progress, completion, failure, interactive attach, and restart recovery for worker RLMs."""

    handles = (
        IoProgress,
        IoCompleted,
        IoFailed,
        TimerFired,
        ExternalSessionExited,
        SessionReady,
        SessionRestored,
        ShutdownRequested,
    )
    optional_reads = {"buffer_manager", "config"}
    writes = {"pending_interrupts", "dirty"}

    @staticmethod
    def persistence_fingerprint(state: State) -> tuple[Any, ...]:
        """Contribute active science worker states and queued reader reports to ``SessionPersistenceController``."""
        durable = workbench_state(state)
        jobs_fp = tuple(
            sorted(
                (
                    str(jid),
                    str(rec.get("status") or ""),
                    str(rec.get("instance_id") or ""),
                )
                for jid, rec in durable.active_jobs.items()
            )
        )
        reports_fp = tuple(
            (str(r.get("job_id") or ""), str(r.get("source_id") or ""), str(r.get("buffer_id") or ""))
            for r in durable.pending_reader_reports
        )
        if not jobs_fp and not reports_fp:
            return ()
        return (jobs_fp, reports_fp)

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if isinstance(event, SessionReady):
            ensure_science_job_provider(state)
            if event.restored:
                self._reconcile_on_restore(state)
            return

        if isinstance(event, SessionRestored):
            ensure_science_job_provider(state)
            self._reconcile_on_restore(state)
            return

        if isinstance(event, ShutdownRequested):
            if str(getattr(event, "spawned_policy", "") or "").strip().lower() == "leave":
                state.io.submit(
                    ConfigureSessionLifecycle(spawned_policy="leave"),
                    tag=TAG_JOB_LIFECYCLE,
                )
            return

        if isinstance(event, TimerFired):
            rt = workbench_runtime(state)
            if rt.verifier_drain_timer is not None and event.op_id == rt.verifier_drain_timer:
                rt.verifier_drain_timer = None
                event.stop()
                request_verifier_queue_drain(state)
                return
            if event.op_id in rt.reobserve_timers:
                job_id, attempt = rt.reobserve_timers.pop(event.op_id)
                durable = workbench_state(state)
                job = durable.active_jobs.get(job_id)
                if job is not None and job.get("status") in {"spawning", "running", "cancelling"}:
                    op_id = state.io.submit(
                        ObserveSession(
                            session_id=str(job.get("child_session_id") or ""),
                            instance_id=str(job.get("instance_id") or ""),
                            result_key=job_id,
                            include_result=True,
                        ),
                        tag=TAG_JOB_OBSERVE,
                    )
                    rt.observe_ops[op_id] = job_id
                    rt.reobserve_attempts[job_id] = attempt
                else:
                    self._finish_reconcile_if_idle(state)
                event.stop()
            return

        if isinstance(event, ExternalSessionExited):
            self._handle_external_exited(event, state, emit)
            return

        if isinstance(event, IoProgress):
            self._handle_progress(event, state)
            return

        if isinstance(event, IoCompleted):
            self._handle_completed(event, state, emit)
            return

        if isinstance(event, IoFailed):
            self._handle_failed(event, state, emit)
            return

    def _reconcile_on_restore(self, state: State) -> None:
        rt = workbench_runtime(state)
        durable = workbench_state(state)
        key = (
            str(session_state(state).session_id or ""),
            int(getattr(state.io, "generation", 1) or 1),
        )
        if rt.reconciled_key == key:
            return
        rt.reconciled_key = key
        rt.observe_ops.clear()
        rt.cancel_ops.clear()
        rt.reobserve_timers.clear()
        rt.reobserve_attempts.clear()

        submitted = 0
        for job_id, job in list(durable.active_jobs.items()):
            if job.get("job_type") == "interactive_reader":
                continue
            if job.get("status") not in {"spawning", "running", "cancelling"}:
                continue
            op_id = state.io.submit(
                ObserveSession(
                    session_id=str(job.get("child_session_id") or ""),
                    instance_id=str(job.get("instance_id") or ""),
                    result_key=job_id,
                    include_result=True,
                ),
                tag=TAG_JOB_OBSERVE,
            )
            rt.observe_ops[op_id] = job_id
            submitted += 1
        if submitted > 0:
            state.readiness.hold(_RECONCILE_HOLD, reason="reconciling Science Workbench worker jobs")
        else:
            state.readiness.release(_RECONCILE_HOLD)

        # Reconcile any stale verifier pool slots owned by this session and drain surviving queued jobs.
        live_verify_ids = tuple(
            str(jid)
            for jid, j in durable.active_jobs.items()
            if j.get("job_type") == "verify" and j.get("status") in {"spawning", "running", "cancelling", "queued"}
        )
        parent_sid = str(session_state(state).session_id or "") or "default"
        root_sid = effective_root_session_id(state) or parent_sid
        if root_sid and (live_verify_ids or not rt.is_rlm_bridge):
            op_id = state.io.submit(
                VerifierPoolRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    root_session_id=root_sid,
                    corpus_key=effective_corpus_key(state, durable),
                    action="reconcile",
                    owner_session_id=parent_sid,
                    live_job_ids=live_verify_ids,
                    max_concurrent=int(workbench_config(state).limits.max_concurrent_verifiers),
                ),
                tag=TAG_VERIFIER_POOL,
                meta={"action": "reconcile"},
            )
            rt.verifier_pool_ops[op_id] = {"action": "reconcile"}
        if _has_local_queued_verifiers(state):
            request_verifier_queue_drain(state)

    @staticmethod
    def _finish_reconcile_if_idle(state: State) -> None:
        rt = workbench_runtime(state)
        if not rt.observe_ops and not rt.reobserve_timers:
            state.readiness.release(_RECONCILE_HOLD)

    def _handle_progress(self, event: IoProgress, state: State) -> None:
        rt = workbench_runtime(state)
        job_id = rt.job_ops.get(event.op_id)
        if not job_id:
            return
        durable = workbench_state(state)
        job = durable.active_jobs.get(job_id)
        if job is None or job.get("status") in RLM_TERMINAL_STATUSES:
            return
        payload = event.payload
        if isinstance(payload, SessionProgress):
            if payload.instance_id:
                job["instance_id"] = payload.instance_id
            if payload.session_id:
                job["child_session_id"] = payload.session_id
            if payload.status and job.get("status") != "cancelling":
                job["status"] = payload.status
            state.dirty = True

    def _handle_external_exited(
        self,
        event: ExternalSessionExited,
        state: State,
        emit: EmitFn,
    ) -> None:
        if event.result is None and not event.artifacts:
            return
        durable = workbench_state(state)
        job = durable.active_jobs.get(str(event.result_key or ""))
        if job is None and event.session_id:
            for cand in durable.active_jobs.values():
                if (
                    cand.get("status") in {"spawning", "running", "cancelling"}
                    and cand.get("child_session_id") == event.session_id
                ):
                    job = cand
                    break
        if job is not None and job.get("status") in {"spawning", "running", "cancelling"}:
            raw = dict(event.result) if isinstance(event.result, Mapping) else {}
            if event.artifacts:
                outputs = dict(raw.get("outputs") or {}) if isinstance(raw.get("outputs"), Mapping) else {}
                for art in event.artifacts:
                    if art.name and art.data is not None:
                        outputs[art.name] = str(art.data)
                raw["outputs"] = outputs
            self._complete_worker_job(job, raw, state, emit)

    def _handle_completed(self, event: IoCompleted, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        durable = workbench_state(state)

        # 0. Tree-scoped verifier pool operations (submit / claim_next / release / reconcile)
        if event.op_id in rt.verifier_pool_ops:
            info = rt.verifier_pool_ops.pop(event.op_id)
            event.stop()
            self._handle_verifier_pool_completed(info, event.value, event.ts, state, emit)
            return

        # 0b. CAS verification ingestion & reader log commits
        pending_corpus = rt.corpus_ops.get(event.op_id)
        if pending_corpus is not None and pending_corpus.get("op_type") in {"verifier_cas_ingest", "reader_cas_log"}:
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            self._handle_worker_cas_completed(pending_corpus, event.value, state, emit)
            return

        # 1. Restore observation completion
        if event.op_id in rt.observe_ops:
            job_id = rt.observe_ops.pop(event.op_id)
            job = durable.active_jobs.get(job_id)
            if job is not None and job.get("status") in {"spawning", "running", "cancelling"}:
                self._handle_restore_observation(job, event.value, state, emit)
            self._finish_reconcile_if_idle(state)
            event.stop()
            return

        # 1b. Cancellation completion
        if event.op_id in rt.cancel_ops:
            job_id = rt.cancel_ops.pop(event.op_id)
            job = durable.active_jobs.get(job_id)
            event.stop()
            if job is not None and job.get("status") not in RLM_TERMINAL_STATUSES:
                self._handle_cancel_result(job, event.value, state, emit)
            return

        # 2. Spawn / adopt completion
        job_id = rt.job_ops.pop(event.op_id, None)
        if job_id is None:
            if event.tag in _SCIENCE_JOB_TAGS:
                event.stop()
            return
        event.stop()
        job = durable.active_jobs.get(job_id)
        if job is None:
            return

        if job.get("job_type") == "interactive_reader":
            self._handle_interactive_ready(job, event.value, state, emit)
            return

        doc = extract_result_doc(event.value)
        if not doc:
            if job.get("status") == "cancelling":
                self._cancel_worker_job(
                    job,
                    str(job.get("error") or "cancelled"),
                    state,
                    emit,
                )
                return
            self._fail_worker_job(job, "worker exited before calling finish_rlm", state, emit, orphaned=True)
            return
        self._complete_worker_job(job, doc, state, emit)

    def _handle_failed(self, event: IoFailed, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        durable = workbench_state(state)

        if event.op_id in rt.verifier_pool_ops:
            info = rt.verifier_pool_ops.pop(event.op_id)
            event.stop()
            tc = info.get("tc")
            if tc is not None:
                _complete_worker_tc(tc, f"ERROR: {event.error}", event.ts, emit, error=True)
            return

        pending_corpus = rt.corpus_ops.get(event.op_id)
        if pending_corpus is not None and pending_corpus.get("op_type") in {"verifier_cas_ingest", "reader_cas_log"}:
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            if pending_corpus.get("op_type") == "verifier_cas_ingest":
                sid = str(pending_corpus.get("source_id") or "")
                jid = str(pending_corpus.get("job_id") or "")
                _queue_interrupt(
                    state,
                    emit,
                    f"[Science verification failed: {sid} | job={jid}] Failed to persist verification result: {event.error}",
                )
            return

        if event.op_id in rt.observe_ops:
            job_id = rt.observe_ops.pop(event.op_id)
            job = durable.active_jobs.get(job_id)
            if job is not None and job.get("status") == "cancelling":
                self._cancel_worker_job(
                    job,
                    str(job.get("error") or f"cancelled ({event.error})"),
                    state,
                    emit,
                )
            elif job is not None and job.get("status") in {"spawning", "running"}:
                self._fail_worker_job(job, f"restore observation failed: {event.error}", state, emit, orphaned=True)
            self._finish_reconcile_if_idle(state)
            event.stop()
            return

        if event.op_id in rt.cancel_ops:
            job_id = rt.cancel_ops.pop(event.op_id)
            job = durable.active_jobs.get(job_id)
            event.stop()
            if job is not None and job.get("status") not in RLM_TERMINAL_STATUSES:
                self._handle_cancel_not_confirmed(
                    job,
                    str(event.error or "cancel request failed"),
                    state,
                    emit,
                )
            return

        job_id = rt.job_ops.pop(event.op_id, None)
        if job_id is None:
            if event.tag in _SCIENCE_JOB_TAGS:
                event.stop()
            return
        event.stop()
        job = durable.active_jobs.get(job_id)
        if job is None:
            return

        if job.get("job_type") == "interactive_reader":
            job["status"] = "failed"
            job["error"] = _clean_inline(str(event.error or "failed to launch interactive reader"))
            job["finished_at"] = utc_now_iso()
            msg = f"Failed to launch interactive reader for {job.get('source_id')}: {job['error']}"
            notify_panel(state, PANEL_SOURCES_ID, msg)
            emit(EmitNotice(text=msg, level="error"))
            return

        if job.get("status") == "cancelling":
            self._cancel_worker_job(
                job,
                str(job.get("error") or event.error or "cancelled"),
                state,
                emit,
            )
            return

        self._fail_worker_job(job, str(event.error or "worker failed"), state, emit)

    def _handle_restore_observation(
        self,
        job: dict[str, Any],
        value: Any,
        state: State,
        emit: EmitFn,
    ) -> None:
        rt = workbench_runtime(state)
        job_id = str(job["job_id"])
        if isinstance(value, SessionObservation):
            if value.result is not None:
                self._complete_worker_job(job, value.result, state, emit)
                return
            live = value.live_info
            is_live_running = bool(value.alive is True and not (live is not None and live.is_terminal))
            if value.alive is None and not is_live_running:
                attempt = int(rt.reobserve_attempts.get(job_id, 0) or 0)
                if attempt < MAX_REOBSERVE_RETRIES:
                    timer_op = state.io.submit(
                        StartTimer(delay_s=REOBSERVE_DELAY_S),
                        tag=TAG_JOB_REOBSERVE_TIMER,
                    )
                    rt.reobserve_timers[timer_op] = (job_id, attempt + 1)
                    return
            if job.get("status") == "cancelling":
                if is_live_running:
                    job["instance_id"] = value.instance_id or (
                        live.instance_id if live else job.get("instance_id", "")
                    )
                    op_id = state.io.submit(
                        StopSession(
                            session_id=str(job.get("child_session_id") or ""),
                            instance_id=str(job.get("instance_id") or ""),
                            result_key=job_id,
                            mode="terminate",
                            spawned_policy="terminate",
                            reason=str(job.get("error") or "science_cancel_restore"),
                            save=True,
                            check_result_before_stop=True,
                        ),
                        tag=TAG_JOB_CANCEL,
                    )
                    rt.cancel_ops[op_id] = job_id
                    state.dirty = True
                    return
                self._cancel_worker_job(
                    job,
                    str(job.get("error") or "cancelled before reload/restart"),
                    state,
                    emit,
                )
                return
            if is_live_running:
                job["instance_id"] = value.instance_id or (live.instance_id if live else job.get("instance_id", ""))
                job["status"] = "running"
                op_id = state.io.submit(
                    AdoptSession(
                        session_id=str(job.get("child_session_id") or ""),
                        instance_id=str(job.get("instance_id") or ""),
                        process_identity=live.process_identity if live else None,
                        websocket_url=live.websocket_url if live else "",
                        result_key=job_id,
                        watch=True,
                    ),
                    tag=TAG_JOB_ADOPT,
                )
                rt.job_ops[op_id] = job_id
                state.dirty = True
                return
            self._fail_worker_job(
                job,
                "worker session was no longer alive after reload/restart",
                state,
                emit,
                orphaned=True,
            )

    def _handle_interactive_ready(
        self,
        job: dict[str, Any],
        value: Any,
        state: State,
        emit: EmitFn,
    ) -> None:
        sid = str(job.get("source_id") or "")
        session_id = str(job.get("child_session_id") or "")
        instance_id = str(job.get("instance_id") or "")
        if isinstance(value, SessionSpawnResult):
            if value.session_id:
                session_id = value.session_id
            if value.instance_id:
                instance_id = value.instance_id
        elif isinstance(value, Mapping):
            session_id = str(value.get("session_id") or session_id)
            instance_id = str(value.get("instance_id") or instance_id)

        job["child_session_id"] = session_id
        job["instance_id"] = instance_id
        job["status"] = "completed"
        job["finished_at"] = utc_now_iso()
        notice = f"Attaching to interactive reader for {sid} ({job.get('title', session_id)})"
        state.io.submit(
            PublishView(attach={"session_id": session_id, "kind": "default"}),
            tag="frontend",
        )
        emit(EmitNotice(text=notice, level="info"))

    def _complete_worker_job(
        self,
        job: dict[str, Any],
        raw_doc: Any,
        state: State,
        emit: EmitFn,
    ) -> None:
        if job.get("status") in RLM_TERMINAL_STATUSES:
            return
        rt = workbench_runtime(state)
        job_id = str(job.get("job_id") or "")
        for op_id, jid in list(rt.job_ops.items()):
            if jid == job_id:
                rt.job_ops.pop(op_id, None)
                state.io.cancel(op_id)
        for op_id, jid in list(rt.cancel_ops.items()):
            if jid == job_id:
                rt.cancel_ops.pop(op_id, None)
                state.io.cancel(op_id)
        doc = extract_result_doc(raw_doc)
        failure_err = extract_result_failure(doc)
        if failure_err is not None:
            self._fail_worker_job(job, failure_err, state, emit)
            return
        outputs: dict[str, str] = {}
        raw_outputs = doc.get("outputs")
        if isinstance(raw_outputs, Mapping):
            for k, v in raw_outputs.items():
                outputs[str(k)] = str(v)
        raw_artifacts = doc.get("artifacts")
        if isinstance(raw_artifacts, Sequence):
            for art in raw_artifacts:
                name = getattr(art, "name", None) or (art.get("name") if isinstance(art, Mapping) else None)
                data = getattr(art, "data", None) if hasattr(art, "data") else (art.get("data") if isinstance(art, Mapping) else None)
                if name and data is not None and str(name) not in outputs:
                    outputs[str(name)] = str(data)

        summary = _clean_inline(str(doc.get("summary") or ""))
        job["status"] = "completed"
        job["summary"] = summary
        job["error"] = ""
        job["finished_at"] = utc_now_iso()
        state.dirty = True

        if job.get("job_type") == "verify":
            _apply_verifier_report(state, job, outputs, summary, emit)
            _release_verifier_slot(state, job_id)
        elif job.get("job_type") == "ask":
            _apply_ask_result(state, job, outputs, summary, emit)

        _prune_terminal_jobs(workbench_state(state).active_jobs)
        emit(CheckpointRequested(reason=f"science_job_completed:{job['job_id']}"))

    def _handle_verifier_pool_completed(
        self,
        info: dict[str, Any],
        value: Any,
        ts: float,
        state: State,
        emit: EmitFn,
    ) -> None:
        action = str(info.get("action") or "")
        val = value if isinstance(value, Mapping) else {}
        durable = workbench_state(state)
        rt = workbench_runtime(state)

        if val.get("manifest") is not None:
            apply_cas_snapshot(
                state,
                cas_version=int(val.get("cas_version") or 0),
                manifest=val.get("manifest"),
                blobs=val.get("blobs") or {},
                removed_buffers=val.get("removed_buffers") or (),
            )

        if action == "submit":
            tc: ToolCall | None = info.get("tc")
            status = str(val.get("status") or "")
            sid = str(info.get("source_id") or "")
            job_id = str(info.get("job_id") or "")
            if status == "not_found":
                msg = str(val.get("message") or f"Unknown source_id {sid!r}.")
                if tc is not None:
                    _complete_worker_tc(tc, f"ERROR: {msg}", ts, emit, error=True)
                return
            if status == "duplicate":
                dup_state = str(val.get("state") or "running")
                dup_ref = str(val.get("child_session_id") or val.get("job_id") or "")
                if dup_state == "queued":
                    msg = f"Verification is already queued for {sid} (position {val.get('position', '?')}, job {dup_ref})."
                else:
                    msg = f"Verification is already running for {sid} (session {dup_ref})."
                if tc is not None:
                    _complete_worker_tc(tc, f"ERROR: {msg}", ts, emit, error=True)
                return
            if status == "launch":
                src = val.get("source") if isinstance(val.get("source"), Mapping) else (durable.sources.get(sid) or {"id": sid})
                msg = _spawn_verifier_session(
                    state,
                    job_id=job_id,
                    source_id=sid,
                    src=src,
                    prior_status=str(val.get("prior_status") or "unverified"),
                    notes=str(info.get("notes") or ""),
                    profile_label=str(info.get("profile_label") or ""),
                    model_name=str(info.get("model_name") or ""),
                    extra_prompt=str(info.get("extra_prompt") or ""),
                    child_session_id=str(info.get("child_session_id") or ""),
                )
                if tc is not None:
                    _complete_worker_tc(tc, msg, ts, emit, error=False)
                return
            if status == "queued":
                src = val.get("source") if isinstance(val.get("source"), Mapping) else (durable.sources.get(sid) or {"id": sid})
                short_label = _short_source_label(src)
                pos = int(val.get("position") or 1)
                active_n = int(val.get("active_count") or 0)
                limit = int(val.get("limit") or 0)
                durable.active_jobs[job_id] = {
                    "job_id": job_id,
                    "job_type": "verify",
                    "source_id": sid,
                    "prior_status": str(val.get("prior_status") or "unverified"),
                    "child_session_id": str(info.get("child_session_id") or ""),
                    "instance_id": "",
                    "title": f"verify: {short_label}",
                    "profile": str(info.get("profile_label") or ""),
                    "model_name": str(info.get("model_name") or ""),
                    "extra_prompt": str(info.get("extra_prompt") or ""),
                    "notes": str(info.get("notes") or ""),
                    "status": "queued",
                    "created_at": utc_now_iso(),
                    "finished_at": "",
                    "summary": f"queued #{pos} ({active_n}/{limit} active)",
                    "error": "",
                }
                state.dirty = True
                ensure_science_job_provider(state)
                if not rt.is_rlm_bridge:
                    publish_active_panels(state)
                if val.get("other_owners_active"):
                    _arm_verifier_drain_timer(state, needed=True)
                msg = (
                    f"Queued verifier for [{sid}] ({short_label}, job_id={job_id}; "
                    f"position #{pos} in tree queue, {active_n}/{limit} active) — "
                    "will launch automatically when a slot opens."
                )
                if tc is not None:
                    _complete_worker_tc(tc, msg, ts, emit, error=False)
                return
            if tc is not None:
                _complete_worker_tc(tc, f"ERROR: Unexpected verifier pool response ({status!r}).", ts, emit, error=True)
            return

        if action == "release":
            if val.get("owner_has_queued") or _has_local_queued_verifiers(state):
                request_verifier_queue_drain(state)
            else:
                _arm_verifier_drain_timer(state, needed=False)
            return

        if action == "claim_next":
            for item in val.get("claimed") or ():
                if not isinstance(item, Mapping):
                    continue
                jid = str(item.get("job_id") or "")
                sid = str(item.get("source_id") or "")
                job = durable.active_jobs.get(jid)
                if job is None or job.get("status") != "queued":
                    # Job was already cancelled or no longer queued locally; release slot immediately.
                    _release_verifier_slot(state, jid)
                    continue
                if item.get("missing_source"):
                    job["status"] = "failed"
                    job["error"] = f"Source {sid} removed while queued"
                    job["finished_at"] = utc_now_iso()
                    continue
                src = item.get("source") if isinstance(item.get("source"), Mapping) else (durable.sources.get(sid) or {"id": sid})
                _spawn_verifier_session(
                    state,
                    job_id=jid,
                    source_id=sid,
                    src=src,
                    prior_status=str(item.get("prior_status") or job.get("prior_status") or "unverified"),
                    notes=str(job.get("notes") or ""),
                    profile_label=str(job.get("profile") or ""),
                    model_name=str(job.get("model_name") or ""),
                    extra_prompt=str(job.get("extra_prompt") or ""),
                    child_session_id=str(job.get("child_session_id") or ""),
                )
            still_queued = _has_local_queued_verifiers(state) and bool(val.get("owner_has_queued", True))
            need_timer = still_queued and bool(val.get("other_owners_active") or val.get("other_owner_at_head"))
            _arm_verifier_drain_timer(state, needed=need_timer)
            return

        if action == "reconcile":
            if _has_local_queued_verifiers(state):
                request_verifier_queue_drain(state)

    def _handle_worker_cas_completed(
        self,
        pending: dict[str, Any],
        value: Any,
        state: State,
        emit: EmitFn,
    ) -> None:
        val = value if isinstance(value, Mapping) else {}
        rt = workbench_runtime(state)
        if val.get("manifest") is not None:
            apply_cas_snapshot(
                state,
                cas_version=int(val.get("cas_version") or 0),
                manifest=val.get("manifest"),
                blobs=val.get("blobs") or {},
                removed_buffers=val.get("removed_buffers") or (),
            )
        if not rt.is_rlm_bridge:
            publish_active_panels(state)

        if pending.get("op_type") != "verifier_cas_ingest":
            return

        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
        outcome = str(pending.get("outcome") or "complete")
        sid = str(pending.get("source_id") or "")
        job_id = str(pending.get("job_id") or "")
        job_part = f" | job={job_id}" if job_id else ""
        extra = val.get("extra") if isinstance(val.get("extra"), Mapping) else {}

        if outcome == "failed":
            custom_msg = str(pending.get("interrupt_prefix_failed") or "").strip()
            if custom_msg:
                _queue_interrupt(state, emit, custom_msg)
            return

        if extra.get("missing_source"):
            _queue_interrupt(
                state,
                emit,
                f"[Science verification complete: {sid}{job_part}] Source was removed before completion.",
            )
            return

        durable = workbench_state(state)
        src = durable.sources.get(sid) or (extra.get("source") if isinstance(extra.get("source"), Mapping) else {"id": sid})
        _queue_interrupt(
            state,
            emit,
            _format_verification_interrupt(
                src,
                updated_meta=list(extra.get("updated_meta") or ()),
                stale_spans=list(extra.get("stale_spans") or ()),
                reason=str(extra.get("reason") or ""),
                job_id=job_id,
            ),
        )

    def _handle_cancel_result(
        self,
        job: dict[str, Any],
        value: Any,
        state: State,
        emit: EmitFn,
    ) -> None:
        if isinstance(value, SessionStopResult):
            status = str(value.status or "").strip().lower()
            if status == "result_ready" and value.result is not None:
                self._complete_worker_job(job, value.result, state, emit)
                return
            if status == "stopped":
                self._cancel_worker_job(
                    job,
                    str(value.note or job.get("error") or "cancelled"),
                    state,
                    emit,
                )
                return
            if status == "stopping":
                # Keep status="cancelling" until watched session exits or completes.
                state.dirty = True
                return
            self._handle_cancel_not_confirmed(
                job,
                str(value.note or f"cancellation not confirmed ({status or 'unknown'})"),
                state,
                emit,
            )
            return
        # Non-SessionStopResult fallback (e.g. legacy mock returning dict/None)
        if isinstance(value, Mapping) and value.get("result") is not None:
            self._complete_worker_job(job, value["result"], state, emit)
            return
        self._cancel_worker_job(job, str(job.get("error") or "cancelled"), state, emit)

    def _handle_cancel_not_confirmed(
        self,
        job: dict[str, Any],
        reason: str,
        state: State,
        emit: EmitFn,
    ) -> None:
        if job.get("status") in RLM_TERMINAL_STATUSES:
            return
        clean_reason = _clean_inline(reason) or "cancellation not confirmed"
        job["status"] = "running"
        job["error"] = ""
        state.dirty = True
        publish_active_panels(state)
        sid = str(job.get("source_id") or "")
        job_id = str(job.get("job_id") or "")
        kind = "verification" if job.get("job_type") == "verify" else "reader"
        _queue_interrupt(
            state,
            emit,
            f"[Science {kind} not cancelled: {sid} | job={job_id}] {clean_reason}.",
        )

    def _cancel_worker_job(
        self,
        job: dict[str, Any],
        reason: str,
        state: State,
        emit: EmitFn,
    ) -> None:
        if job.get("status") in RLM_TERMINAL_STATUSES:
            return
        rt = workbench_runtime(state)
        job_id = str(job.get("job_id") or "")
        for op_id, jid in list(rt.job_ops.items()):
            if jid == job_id:
                rt.job_ops.pop(op_id, None)
                state.io.cancel(op_id)
        for op_id, jid in list(rt.cancel_ops.items()):
            if jid == job_id:
                rt.cancel_ops.pop(op_id, None)
                state.io.cancel(op_id)
        clean_reason = _clean_inline(reason) or "cancelled"
        job["status"] = "cancelled"
        job["error"] = clean_reason
        job["finished_at"] = utc_now_iso()
        state.dirty = True

        sid = str(job.get("source_id") or "")
        durable = workbench_state(state)
        src = durable.sources.get(sid)
        if job.get("job_type") == "verify":
            prior = str(job.get("prior_status") or "unverified")
            if src is not None:
                if src.get("verification_status") == "verifying":
                    src["verification_status"] = prior
                    src["status"] = prior
                append_verification_log(
                    src,
                    status=str(src.get("verification_status") or prior),
                    actor="science-verifier",
                    reason=f"Verification worker {job_id} cancelled: {clean_reason}",
                )
            _submit_cas_verification_ingest(
                state,
                job_id=job_id,
                source_id=sid,
                payload={
                    "source_id": sid,
                    "job_id": job_id,
                    "outcome": "failed",
                    "fallback_status": prior,
                    "reason": f"Verification worker {job_id} cancelled: {clean_reason}",
                },
            )
            _release_verifier_slot(state, job_id)
            _queue_interrupt(
                state,
                emit,
                f"[Science verification cancelled: {sid} | job={job_id}] {clean_reason}.",
            )
        elif job.get("job_type") == "ask":
            if src is not None:
                append_reader_log(
                    src,
                    job_id=job_id,
                    status="cancelled",
                    buffer_kind=str(job.get("buffer_kind") or "fulltext"),
                    question_count=len(job.get("questions") or []),
                    error=clean_reason,
                )
            _submit_cas_reader_log(
                state,
                source_id=sid,
                job_id=job_id,
                status="cancelled",
                buffer_kind=str(job.get("buffer_kind") or "fulltext"),
                question_count=len(job.get("questions") or []),
                error=clean_reason,
            )
            _queue_interrupt(
                state,
                emit,
                f"[Science reader cancelled: {sid} | job={job_id}] {clean_reason}.",
            )

        if not rt.is_rlm_bridge:
            publish_active_panels(state)
        _prune_terminal_jobs(durable.active_jobs)
        emit(CheckpointRequested(reason=f"science_job_cancelled:{job_id}"))

    def _fail_worker_job(
        self,
        job: dict[str, Any],
        reason: str,
        state: State,
        emit: EmitFn,
        *,
        orphaned: bool = False,
    ) -> None:
        if job.get("status") in RLM_TERMINAL_STATUSES:
            return
        rt = workbench_runtime(state)
        clean_reason = _clean_inline(reason)
        job_id = str(job.get("job_id") or "")
        for op_id, jid in list(rt.job_ops.items()):
            if jid == job_id:
                rt.job_ops.pop(op_id, None)
                state.io.cancel(op_id)
        for op_id, jid in list(rt.cancel_ops.items()):
            if jid == job_id:
                rt.cancel_ops.pop(op_id, None)
                state.io.cancel(op_id)
        job["status"] = "orphaned" if orphaned else "failed"
        job["error"] = clean_reason
        job["finished_at"] = utc_now_iso()
        state.dirty = True

        sid = str(job.get("source_id") or "")
        durable = workbench_state(state)
        if job.get("job_type") == "verify":
            src = durable.sources.get(sid)
            if src is not None:
                src["verification_status"] = "failed"
                src["status"] = "failed"
                src["verification_summary"] = f"Verification worker failed: {clean_reason}"
                append_verification_log(
                    src,
                    status="failed",
                    actor="science-verifier",
                    reason=clean_reason,
                )
            _submit_cas_verification_ingest(
                state,
                job_id=job_id,
                source_id=sid,
                payload={
                    "source_id": sid,
                    "job_id": job_id,
                    "outcome": "failed",
                    "fallback_status": "failed",
                    "reason": f"Verification worker failed: {clean_reason}",
                },
            )
            _release_verifier_slot(state, job_id)
            if not rt.is_rlm_bridge:
                publish_active_panels(state)
            _queue_interrupt(
                state,
                emit,
                f"[Science verification failed: {sid} | job={job_id}] {clean_reason}. "
                f"Re-run verify_source({sid!r}) or update metadata manually.",
            )
        elif job.get("job_type") == "ask":
            src = durable.sources.get(sid)
            if src is not None:
                append_reader_log(
                    src,
                    job_id=job_id,
                    status=job["status"],
                    buffer_kind=str(job.get("buffer_kind") or "fulltext"),
                    question_count=len(job.get("questions") or []),
                    error=clean_reason,
                )
            _submit_cas_reader_log(
                state,
                source_id=sid,
                job_id=job_id,
                status=job["status"],
                buffer_kind=str(job.get("buffer_kind") or "fulltext"),
                question_count=len(job.get("questions") or []),
                error=clean_reason,
            )
            if not rt.is_rlm_bridge:
                publish_active_panels(state)
            _queue_interrupt(
                state,
                emit,
                f"[Science reader failed: {sid} | job={job_id}] {clean_reason}. Re-run ask_source({sid!r}, ...) to retry.",
            )

        _prune_terminal_jobs(durable.active_jobs)
        emit(CheckpointRequested(reason=f"science_job_failed:{job['job_id']}"))
