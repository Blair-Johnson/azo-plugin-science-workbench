"""Durable and ephemeral state models, BibTeX export, and demo fixtures for Science Workbench."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any

from agent_utils.core.io import OpId
from agent_utils.core.state import DurableSpec, State
from agent_zoo.features.ui_panels import internal_panel_uri

PLUGIN_ID = "science_workbench"
DURABLE_KEY = "science_workbench"
RUNTIME_KEY = "science_workbench"
SPAN_BUFFER_PREFIX = "scispan_"
PANEL_SOURCES_ID = "science.sources"
PANEL_CATALOG_ID = "science.catalog"

VALID_SOURCE_STATUSES: tuple[str, ...] = ("unverified", "reading", "verified", "conflict")
VALID_CLAIM_STATUSES: tuple[str, ...] = ("unverified", "supported", "disputed")
VALID_ACTIVE_VIEWS: tuple[str, ...] = ("split", "full", "none")
VALID_SOURCES_TABS: tuple[str, ...] = ("sources", "claims", "notes")
VALID_CATALOG_TABS: tuple[str, ...] = ("all", "pinned", "claims", "bibtex")


def encode_json(value: Any) -> str:
    """Serialize *value* as deterministic UTF-8 JSON without NaN."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    """Return clickable Markdown link for a registered source."""
    return f"[{source_id}]({source_uri(source_id)})"


def span_link(span_id: str) -> str:
    """Return clickable Markdown link for an attributed claim/span."""
    return f"[{span_id}]({span_uri(span_id)})"


def note_link(note_id: str) -> str:
    """Return clickable Markdown link for a synthesis note."""
    return f"[{note_id}]({note_uri(note_id)})"


def span_buffer_id(span_id: str) -> str:
    """Return the readonly special buffer ID for an exact file-clipped span."""
    return f"{SPAN_BUFFER_PREFIX}{span_id}"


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
    active_view: str = "split"
    last_docked_view: str = "split"
    active_sources_tab: str = "sources"
    active_catalog_tab: str = "all"
    next_source_num: int = 1
    next_span_num: int = 1
    next_note_num: int = 1
    opened_seq: int = 0


SCIENCE_WORKBENCH_DURABLE_SPEC = DurableSpec(
    name=DURABLE_KEY,
    cls=ScienceWorkbenchState,
    version=1,
    on_fork="copy",
)


@dataclass
class ScienceWorkbenchRuntime:
    """Strictly ephemeral per-session runtime tracking for Science Workbench."""

    clip_ops: dict[OpId, dict[str, Any]] = field(default_factory=dict)
    export_ops: dict[OpId, str] = field(default_factory=dict)


def workbench_state(state: State) -> ScienceWorkbenchState:
    """Return the durable ``ScienceWorkbenchState`` registered under ``science_workbench``."""
    if hasattr(state, "register_durable_spec") and DURABLE_KEY not in getattr(state, "_durable_specs", {}):
        state.register_durable_spec(SCIENCE_WORKBENCH_DURABLE_SPEC)
    return state.durable(DURABLE_KEY, ScienceWorkbenchState)


def workbench_runtime(state: State) -> ScienceWorkbenchRuntime:
    """Return the ephemeral per-session ``ScienceWorkbenchRuntime``."""
    return state.runtime(RUNTIME_KEY, ScienceWorkbenchRuntime)


def span_buffer_provider(state: State, buffer_id: str) -> str | None:
    """Readonly special-buffer provider for ``scispan_*`` file-clipped spans."""
    return workbench_state(state).span_buffers.get(buffer_id)


def bind_span_namespace(state: State) -> None:
    """Register the readonly ``scispan_`` namespace on ``state.buffer_manager`` if present."""
    bm = getattr(state, "buffer_manager", None)
    if bm is not None:
        bm.register_special_buffer_namespace(SPAN_BUFFER_PREFIX, span_buffer_provider, replace=True)


def next_opened_seq(durable: ScienceWorkbenchState) -> int:
    """Monotonically increment and return ``opened_seq``."""
    durable.opened_seq += 1
    return durable.opened_seq


# ---------------------------------------------------------------------------
# Normalization & CRUD Helpers (Pure Sans-I/O)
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


def validate_source_status(status: str) -> str:
    norm = str(status or "unverified").strip().lower()
    if norm not in VALID_SOURCE_STATUSES:
        raise ValueError(
            f"Invalid source status {status!r}; expected one of {', '.join(VALID_SOURCE_STATUSES)}."
        )
    return norm


def validate_claim_status(status: str) -> str:
    norm = str(status or "unverified").strip().lower()
    if norm not in VALID_CLAIM_STATUSES:
        raise ValueError(
            f"Invalid verification_status {status!r}; expected one of {', '.join(VALID_CLAIM_STATUSES)}."
        )
    return norm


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
    status: str = "unverified",
    pinned: bool = False,
    citations: int | None = None,
    notes: str = "",
    created_at: str | None = None,
) -> dict[str, Any]:
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("title must be a non-empty string.")
    clean_status = validate_source_status(status)
    clean_year = int(year) if year is not None and str(year).strip() != "" else None
    clean_citations = int(citations) if citations is not None and str(citations).strip() != "" else None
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
        "abstract": str(abstract or "").strip(),
        "findings": str(findings or "").strip(),
        "tags": normalize_tags(tags),
        "status": clean_status,
        "pinned": bool(pinned),
        "citations": clean_citations,
        "notes": str(notes or "").strip(),
        "created_at": created_at or utc_now_iso(),
    }
    durable.sources[source_id] = record
    return record


def create_span_record(
    durable: ScienceWorkbenchState,
    *,
    source_id: str,
    claim: str,
    quote: str,
    location: str = "",
    mode: str = "passage",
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
        "verified_sources": sum(1 for s in sources if s.get("status") == "verified"),
        "pinned_sources": sum(1 for s in sources if s.get("pinned")),
        "spans": len(spans),
        "supported_spans": sum(1 for sp in spans if sp.get("verification_status") == "supported"),
        "disputed_spans": sum(1 for sp in spans if sp.get("verification_status") == "disputed"),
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
        "abstract": "Empirical study demonstrating smooth power-law scaling of cross-entropy loss with model size N, dataset size D, and compute C across more than seven orders of magnitude.",
        "findings": "Proposed allocating ~73% of compute growth to parameter count (N ~ C^0.73, D ~ C^0.27) when fixing learning-rate schedules.",
        "tags": ["scaling-laws", "pretraining", "compute-allocation"],
        "status": "verified",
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
        "abstract": "Re-evaluates compute-optimal frontier across >400 language models (70M to 16B parameters) with matched cosine learning-rate schedules, introducing the 70B Chinchilla model trained on 1.4T tokens.",
        "findings": "Parameters and training tokens should scale roughly equally with compute (N ~ C^0.5, D ~ C^0.5, ~20 tokens/parameter).",
        "tags": ["scaling-laws", "chinchilla", "compute-optimal"],
        "status": "verified",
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
        "abstract": "Investigates scaling behavior when unique high-quality text tokens are exhausted and epochs must be repeated under fixed compute budgets.",
        "findings": "Up to ~4 epochs of repeated data yield nearly identical loss gains to fresh tokens; beyond 4 epochs diminishing returns follow an exponential decay in effective data.",
        "tags": ["scaling-laws", "data-constrained", "epochs"],
        "status": "verified",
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
        "abstract": "Modifies compute-optimal scaling formulations to include expected lifetime inference FLOPs alongside training FLOPs.",
        "findings": "When inference demand exceeds training cost, overtraining smaller models far past 20 tokens/parameter minimizes total lifecycle compute.",
        "tags": ["scaling-laws", "inference-optimal", "overtraining"],
        "status": "reading",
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
        "status": "conflict",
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
        "status": "unverified",
        "pinned": False,
        "citations": 1290,
        "notes": "Check whether cosine-schedule revision alters cross-modal compute exponents.",
    },
)


def populate_demo_dataset(durable: ScienceWorkbenchState) -> dict[str, int]:
    """Populate realistic scaling-law sources, claims/spans, and synthesis notes.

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
        demo_ids.append(rec["id"])
        added_sources += 1

    existing_claims = {sp.get("claim") for sp in durable.spans.values()}
    demo_spans = (
        {
            "source_id": demo_ids[1],
            "claim": "Compute-optimal training scales model parameters and training tokens equally (~20 tokens per parameter).",
            "quote": "For every doubling of model size the number of training tokens should also be doubled... Chinchilla uses the same compute budget as Gopher but with 70B parameters and 4x more data.",
            "location": "Abstract & Section 3.3, Table 3",
            "mode": "passage",
            "verification_status": "supported",
            "verifier_notes": "Confirmed across all three estimation approaches in Hoffmann et al. (2022); Chinchilla 70B @ 1.4T tokens outperforms Gopher 280B @ 300B tokens.",
        },
        {
            "source_id": demo_ids[0],
            "claim": "Compute-optimal scaling allocates parameters as N ~ C^0.73 and tokens as D ~ C^0.27.",
            "quote": "Optimal performance depends most strongly on scale, weakly on model shape... As compute increases, model size should increase much faster than dataset size (N ~ C^0.73, D ~ C^0.27).",
            "location": "Section 1 & Section 5, Figure 1",
            "mode": "passage",
            "verification_status": "disputed",
            "verifier_notes": "Disputed by Hoffmann et al. (2022) [src_02]: fixed learning-rate decay schedule and embedding parameter counting biased Kaplan's exponent toward larger models.",
        },
        {
            "source_id": demo_ids[2],
            "claim": "Repeating unique pretraining tokens up to 4 epochs causes negligible loss degradation compared to fresh tokens.",
            "quote": "Training for up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data; however, with further repetition, the value of additional epochs decays.",
            "location": "Section 1 & Section 4.1",
            "mode": "passage",
            "verification_status": "supported",
            "verifier_notes": "Empirically validated across 400M to 9B parameter runs in Muennighoff et al. (2023).",
        },
        {
            "source_id": demo_ids[3],
            "claim": "Lifetime inference compute shifts optimal training away from Chinchilla toward heavily overtrained smaller models.",
            "quote": "When inference demand is substantial, it is compute-optimal to train smaller models on significantly more tokens than the Chinchilla ratio prescribes.",
            "location": "Section 2 & Section 4, Figure 2",
            "mode": "passage",
            "verification_status": "unverified",
            "verifier_notes": "Pending full parameter-sensitivity check on serving batch sizes and KV-cache memory bounds.",
        },
    )
    added_spans = 0
    for sp in demo_spans:
        if sp["claim"] in existing_claims:
            continue
        create_span_record(durable, **sp)
        added_spans += 1

    existing_note_titles = {nt.get("title") for nt in durable.notes.values()}
    demo_notes = (
        {
            "title": "Kaplan vs. Chinchilla Exponent Reconciliation",
            "body": (
                "The primary divergence between "
                f"{source_link(demo_ids[0])} (N ~ C^0.73) and {source_link(demo_ids[1])} (N ~ C^0.50) "
                "stems from two experimental choices:\n\n"
                "1. **Cosine learning-rate schedule horizon**: Hoffmann et al. tuned the cosine cycle length to each run's exact token budget.\n"
                "2. **Non-embedding vs. total parameter accounting**: Including embedding parameters shifts small-model slopes."
            ),
            "source_ids": [demo_ids[0], demo_ids[1]],
        },
        {
            "title": "Practical Pretraining Frontier (Data + Inference Constraints)",
            "body": (
                f"Combining {source_link(demo_ids[1])}, {source_link(demo_ids[2])}, and {source_link(demo_ids[3])} "
                "suggests a two-axis operating regime:\n\n"
                "- **Training-FLOP-limited**: Target ~20 tokens/param.\n"
                "- **Inference-heavy deployment**: Overtrain 5x-100x past Chinchilla using up to 4 epochs of high-quality unique data."
            ),
            "source_ids": [demo_ids[1], demo_ids[2], demo_ids[3]],
        },
        {
            "title": "Open Question: Extrapolating Downstream Capability Inflections",
            "body": (
                f"{source_link(demo_ids[4])} models multi-regime slopes via broken power laws, whereas "
                f"{source_link(demo_ids[5])} emphasizes smooth cross-entropy power laws across modalities. "
                "Need exact local benchmark evaluations clipped via `attribute_span` to test sharp vs. smooth transitions."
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
