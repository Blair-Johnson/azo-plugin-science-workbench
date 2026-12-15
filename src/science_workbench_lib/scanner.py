"""Database search tools (``search_databases``, ``search_doi``) and single-abstract scanner (``scan_abstracts``).

Design principles:
- Strictly Sans-I/O: database HTTP calls execute off-loop in ``ScienceCorpusDriver`` without holding
  ``.corpus.lock``; ``scan_abstracts`` dispatches isolated single-abstract ``build_llm_chat`` requests
  (``call_kind="aux"``, ``tools=()``, ``allow_server_side_tools=False``, strict ``json_schema`` output).
- **1 abstract per LLM call (no batching):** eliminates position/primacy bias, cross-abstract
  threshold drift, and dropped/malformed ID errors.
- **Stateless two-phase ``plan_id`` confirmation:** calling ``scan_abstracts`` without ``plan_id``
  evaluates scope filters deterministically, writes the target paper list to a scratch buffer,
  reports zero-cache token estimates and bracketed USD cost ranges, and returns a ``plan_id``.
  Passing ``plan_id`` executes that exact frozen plan.
- **User-managed scanner profile:** ``scan_abstracts`` exposes no ``profile`` argument; the model is
  configured exclusively by the user via ``profiles.scanner`` in ``config.yaml`` / ``/config``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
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
from agent_utils.core.tool import Tool
from agent_zoo.core.config_helpers import llm_models_mapping
from agent_zoo.core.profiles import resolve_agent_profile
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_zoo.events import ShutdownRequested
from agent_zoo.llm.inference import build_llm_chat

try:
    from agent_zoo.features.usage import UsageStats, record_child_usage
except Exception:  # pragma: no cover - optional fallback in isolated test harnesses
    UsageStats = None  # type: ignore[assignment]
    record_child_usage = None  # type: ignore[assignment]

from science_workbench_lib.cas_ops import extract_json_object
from science_workbench_lib.corpus_driver import (
    CorpusCasMutateRequest,
    CorpusCasSyncRequest,
)
from science_workbench_lib.panels import publish_active_panels
from science_workbench_lib.state import (
    ScienceWorkbenchRuntime,
    ScienceWorkbenchState,
    apply_cas_snapshot,
    bind_science_namespaces,
    build_corpus_seed,
    effective_corpus_key,
    get_source_tracked_text,
    known_blob_shas,
    normalize_tags,
    science_tools_available,
    utc_now_iso,
    validate_access_tier,
    validate_verification_status,
    workbench_config,
    workbench_runtime,
    workbench_state,
)
from science_workbench_lib.tools import (
    TAG_CAS_MUTATE,
    TAG_CAS_SYNC,
    _complete_tc_text,
    _project_name,
    _state_root_str,
)

TAG_SCAN_LLM = "science_scan_abstract"
TAG_SCAN_TAG_MUTATE = "science_scan_tag_matches"
MAX_STORED_SCAN_PLANS = 12

DEFAULT_SCAN_SCHEMA_SHORTHAND: dict[str, Any] = {
    "relevant": "bool",
    "relevance_score": "number",
    "reason": "str",
}

SCANNER_SYSTEM_PROMPT = (
    "You are a precise scientific literature screening assistant. "
    "Evaluate ONLY the single paper metadata and abstract provided below against the criteria. "
    "Judge substance rather than superficial keyword overlap. "
    "If the abstract does not state a requested detail, say so explicitly (null, false, empty list, or 'not stated') "
    "rather than guessing from external knowledge. "
    "Return ONLY valid JSON conforming strictly to the requested schema."
)

# Hard-coded illustrative cost brackets (USD per 1M input / output tokens) assuming 0% cache hits.
COST_BRACKETS: tuple[tuple[str, float, float], ...] = (
    ("budget / fast tier (~$0.10/$0.50 per 1M in/out)", 0.10, 0.50),
    ("mid tier (~$1.00/$5.00 per 1M in/out)", 1.00, 5.00),
    ("frontier tier (~$5.00/$25.00 per 1M in/out)", 5.00, 25.00),
)

_SHORTHAND_SCALAR_MAP: dict[str, dict[str, Any]] = {
    "bool": {"type": "boolean"},
    "boolean": {"type": "boolean"},
    "str": {"type": "string"},
    "string": {"type": "string"},
    "text": {"type": "string"},
    "int": {"type": "integer"},
    "integer": {"type": "integer"},
    "float": {"type": "number"},
    "number": {"type": "number"},
    "num": {"type": "number"},
    "list[str]": {"type": "array", "items": {"type": "string"}},
    "list[string]": {"type": "array", "items": {"type": "string"}},
    "list[int]": {"type": "array", "items": {"type": "integer"}},
    "list[integer]": {"type": "array", "items": {"type": "integer"}},
    "list[float]": {"type": "array", "items": {"type": "number"}},
    "list[number]": {"type": "array", "items": {"type": "number"}},
    "list[bool]": {"type": "array", "items": {"type": "boolean"}},
    "array[str]": {"type": "array", "items": {"type": "string"}},
    "array[string]": {"type": "array", "items": {"type": "string"}},
}


def _source_sort_key(source_id: str) -> tuple[int, str]:
    m = re.match(r"^src_(\d+)$", str(source_id or ""))
    if m:
        return (int(m.group(1)), source_id)
    return (10**9, str(source_id or ""))


def _ensure_strict_object_schema(node: Any) -> dict[str, Any]:
    """Recursively enforce ``additionalProperties: False`` and complete ``required`` for strict JSON Schema."""
    if not isinstance(node, Mapping):
        raise ValueError("JSON Schema object must be a mapping.")
    out = copy.deepcopy(dict(node))
    if out.get("type") == "object" or "properties" in out:
        out["type"] = "object"
        props = out.get("properties")
        if not isinstance(props, Mapping) or not props:
            raise ValueError("Scan schema must define at least one property.")
        norm_props: dict[str, Any] = {}
        for k, v in props.items():
            key = str(k).strip()
            if not key:
                continue
            if isinstance(v, Mapping) and (v.get("type") == "object" or "properties" in v):
                norm_props[key] = _ensure_strict_object_schema(v)
            elif isinstance(v, Mapping) and v.get("type") == "array" and isinstance(v.get("items"), Mapping):
                item_schema = copy.deepcopy(dict(v))
                if item_schema["items"].get("type") == "object" or "properties" in item_schema["items"]:
                    item_schema["items"] = _ensure_strict_object_schema(item_schema["items"])
                norm_props[key] = item_schema
            elif isinstance(v, Mapping):
                norm_props[key] = copy.deepcopy(dict(v))
            else:
                norm_props[key] = _convert_shorthand_field(key, v)
        if not norm_props:
            raise ValueError("Scan schema must define at least one non-empty property.")
        out["properties"] = norm_props
        out["required"] = list(norm_props.keys())
        out["additionalProperties"] = False
    return out


def _convert_shorthand_field(field_name: str, spec: Any) -> dict[str, Any]:
    if isinstance(spec, str):
        clean = re.sub(r"\s+", "", spec.strip().lower())
        if clean in _SHORTHAND_SCALAR_MAP:
            return copy.deepcopy(_SHORTHAND_SCALAR_MAP[clean])
        # Support "bool: explanation text" or "str: short summary"
        if ":" in spec:
            type_part, desc_part = spec.split(":", 1)
            tclean = re.sub(r"\s+", "", type_part.strip().lower())
            if tclean in _SHORTHAND_SCALAR_MAP:
                res = copy.deepcopy(_SHORTHAND_SCALAR_MAP[tclean])
                if desc_part.strip():
                    res["description"] = desc_part.strip()
                return res
        raise ValueError(
            f"Unsupported shorthand type {spec!r} for field {field_name!r}. "
            "Use bool, str, int, number, list[str], list[int], list[number], an enum list, or JSON Schema."
        )
    if isinstance(spec, list) and spec:
        # Enum shorthand: ["empirical", "survey", "position"]
        if all(isinstance(v, (str, int, float, bool)) for v in spec):
            if all(isinstance(v, str) for v in spec):
                return {"type": "string", "enum": list(spec)}
            return {"enum": list(spec)}
        raise ValueError(f"Invalid enum list for field {field_name!r}.")
    if isinstance(spec, Mapping):
        if "type" in spec or "properties" in spec or "enum" in spec or "anyOf" in spec:
            if spec.get("type") == "object" or "properties" in spec:
                return _ensure_strict_object_schema(spec)
            return copy.deepcopy(dict(spec))
        raise ValueError(f"Invalid JSON Schema descriptor for field {field_name!r}.")
    raise ValueError(f"Unsupported schema descriptor for field {field_name!r}: {spec!r}")


def normalize_scan_schema(raw_schema: Any) -> dict[str, Any]:
    """Normalize a caller-supplied shorthand dict or JSON Schema into strict JSON Schema."""
    if raw_schema is None or raw_schema == {}:
        raw_schema = DEFAULT_SCAN_SCHEMA_SHORTHAND
    if not isinstance(raw_schema, Mapping):
        raise ValueError("schema must be a JSON object (either a shorthand field map or JSON Schema).")
    if raw_schema.get("type") == "object" and isinstance(raw_schema.get("properties"), Mapping):
        return _ensure_strict_object_schema(raw_schema)
    props: dict[str, Any] = {}
    for k, v in raw_schema.items():
        key = str(k).strip()
        if not key:
            continue
        props[key] = _convert_shorthand_field(key, v)
    if not props:
        raise ValueError("schema must specify at least one output field.")
    return {
        "type": "object",
        "properties": props,
        "required": list(props.keys()),
        "additionalProperties": False,
    }


def _abstract_text_for_source(durable: ScienceWorkbenchState, rt: ScienceWorkbenchRuntime, sid: str) -> str:
    txt = get_source_tracked_text(durable, rt, sid, "abstract")
    if txt and txt.strip():
        return txt.strip()
    src = durable.sources.get(sid) or {}
    return str(src.get("abstract") or "").strip()


def filter_sources_for_scan(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    *,
    source_ids: Sequence[str] | None = None,
    tags: Sequence[str] | str | None = None,
    exclude_tags: Sequence[str] | str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_citations: int | None = None,
    verification_status: str | None = None,
    access_tier: str | None = None,
    pinned_only: bool = False,
    query: str = "",
    limit: int | None = None,
    max_scan_sources: int = 200,
) -> dict[str, Any]:
    """Deterministically select corpus sources for ``scan_abstracts``."""
    vstatus_filter = validate_verification_status(verification_status) if verification_status else None
    tier_filter = validate_access_tier(access_tier) if access_tier else None

    inc_tags = {t.lower() for t in normalize_tags(tags)} if tags else set()
    exc_tags = {t.lower() for t in normalize_tags(exclude_tags)} if exclude_tags else set()

    query_re: re.Pattern[str] | None = None
    clean_q = str(query or "").strip()
    if clean_q:
        try:
            query_re = re.compile(clean_q, re.IGNORECASE)
        except re.error:
            query_re = re.compile(re.escape(clean_q), re.IGNORECASE)

    unknown_ids: list[str] = []
    if source_ids:
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in source_ids:
            sid = str(raw_id or "").strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            if sid not in durable.sources:
                unknown_ids.append(sid)
            else:
                ordered_ids.append(sid)
    else:
        ordered_ids = sorted(durable.sources.keys(), key=_source_sort_key)

    scannable: list[str] = []
    skipped_no_abstract: list[str] = []

    for sid in ordered_ids:
        src = durable.sources.get(sid)
        if not isinstance(src, dict):
            continue
        if pinned_only and not src.get("pinned"):
            continue
        if vstatus_filter and str(src.get("verification_status") or "unverified") != vstatus_filter:
            continue
        if tier_filter and str(src.get("access_tier") or "none") != tier_filter:
            continue
        src_tags = {str(t).lower() for t in (src.get("tags") or ())}
        if inc_tags and not (src_tags & inc_tags):
            continue
        if exc_tags and (src_tags & exc_tags):
            continue

        year_val = src.get("year")
        if year_from is not None and (year_val is None or int(year_val) < int(year_from)):
            continue
        if year_to is not None and (year_val is None or int(year_val) > int(year_to)):
            continue

        cite_val = src.get("citations")
        if min_citations is not None and (cite_val is None or int(cite_val) < int(min_citations)):
            continue

        abs_text = _abstract_text_for_source(durable, rt, sid)
        if query_re is not None:
            haystack = "\n".join(
                [
                    str(src.get("title") or ""),
                    str(src.get("authors") or ""),
                    str(src.get("venue") or ""),
                    abs_text,
                ]
            )
            if not query_re.search(haystack):
                continue

        if not abs_text:
            skipped_no_abstract.append(sid)
            continue
        scannable.append(sid)

    hard_cap = max(1, int(max_scan_sources))
    effective_cap = hard_cap
    if limit is not None and not isinstance(limit, bool):
        effective_cap = max(1, min(hard_cap, int(limit)))

    truncated_ids: list[str] = []
    if len(scannable) > effective_cap:
        truncated_ids = scannable[effective_cap:]
        scannable = scannable[:effective_cap]

    return {
        "scannable_ids": scannable,
        "skipped_no_abstract": skipped_no_abstract,
        "truncated_ids": truncated_ids,
        "unknown_ids": unknown_ids,
        "effective_cap": effective_cap,
        "total_corpus": len(durable.sources),
    }


def _build_single_abstract_user_prompt(
    *,
    prompt: str,
    json_schema: Mapping[str, Any],
    src: Mapping[str, Any],
    abstract_text: str,
) -> str:
    sid = str(src.get("id") or "")
    title = str(src.get("title") or "").strip()
    authors = str(src.get("authors") or "").strip()
    year = src.get("year")
    venue = str(src.get("venue") or "").strip()
    citations = src.get("citations")
    schema_str = json.dumps(json_schema, ensure_ascii=False, sort_keys=True)

    meta_lines = [f"Source ID: {sid}", f"Title: {title}"]
    if authors:
        meta_lines.append(f"Authors: {authors}")
    if year is not None:
        meta_lines.append(f"Year: {year}")
    if venue:
        meta_lines.append(f"Venue: {venue}")
    if citations is not None:
        meta_lines.append(f"Citations: {citations}")

    return (
        f"## Screening / Extraction Instructions\n{prompt.strip()}\n\n"
        f"## Required JSON Output Schema\n```json\n{schema_str}\n```\n\n"
        f"## Paper to Evaluate\n" + "\n".join(meta_lines) + f"\n\nAbstract:\n{abstract_text}\n"
    )


def _estimate_output_tokens_per_call(json_schema: Mapping[str, Any]) -> int:
    props = json_schema.get("properties") if isinstance(json_schema.get("properties"), Mapping) else {}
    est = 40
    for desc in props.values():
        if not isinstance(desc, Mapping):
            est += 20
            continue
        t = str(desc.get("type") or "").lower()
        if t in {"boolean", "integer", "number"}:
            est += 15
        elif t == "array":
            est += 40
        else:
            est += 35
    return est


def estimate_scan_cost(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    *,
    scannable_ids: Sequence[str],
    prompt: str,
    json_schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Estimate total input/output tokens (assuming 0% cache hits) and bracketed USD cost."""
    total_input_chars = 0
    sys_chars = len(SCANNER_SYSTEM_PROMPT)
    for sid in scannable_ids:
        src = durable.sources.get(sid) or {"id": sid}
        abs_text = _abstract_text_for_source(durable, rt, sid)
        user_msg = _build_single_abstract_user_prompt(
            prompt=prompt,
            json_schema=json_schema,
            src=src,
            abstract_text=abs_text,
        )
        total_input_chars += sys_chars + len(user_msg)

    est_input_tokens = max(0, int(round(total_input_chars / 4.0)))
    out_per_call = _estimate_output_tokens_per_call(json_schema)
    est_output_tokens = len(scannable_ids) * out_per_call

    brackets: list[dict[str, Any]] = []
    for label, in_rate, out_rate in COST_BRACKETS:
        usd = (est_input_tokens / 1_000_000.0) * in_rate + (est_output_tokens / 1_000_000.0) * out_rate
        brackets.append(
            {
                "label": label,
                "input_rate_per_1m": in_rate,
                "output_rate_per_1m": out_rate,
                "estimated_usd": usd,
            }
        )

    return {
        "call_count": len(scannable_ids),
        "est_input_tokens": est_input_tokens,
        "est_output_tokens": est_output_tokens,
        "brackets": brackets,
    }


def _make_plan_id(
    *,
    scannable_ids: Sequence[str],
    prompt: str,
    json_schema: Mapping[str, Any],
    filter_field: str,
    tag_matches: str,
) -> str:
    blob = json.dumps(
        {
            "source_ids": list(scannable_ids),
            "prompt": prompt.strip(),
            "schema": json_schema,
            "filter_field": filter_field,
            "tag_matches": tag_matches,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]
    return f"scanplan_{digest}"


def _format_plan_target_buffer(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    *,
    plan_id: str,
    prompt: str,
    json_schema: Mapping[str, Any],
    selection: Mapping[str, Any],
    cost: Mapping[str, Any],
    scanner_profile: str,
) -> str:
    lines = [
        f"# Scan Plan: {plan_id}",
        f"- Scanner profile (/config): `{scanner_profile or '(session default model)'}`",
        f"- Scannable sources: {len(selection['scannable_ids'])} (1 LLM call per abstract; no batching)",
        f"- Skipped (no abstract): {len(selection['skipped_no_abstract'])}",
        f"- Truncated by limit/cap: {len(selection['truncated_ids'])}",
        f"- Est. tokens (0% cache): ~{cost['est_input_tokens']:,} input + ~{cost['est_output_tokens']:,} output",
        "",
        "## Prompt",
        prompt.strip(),
        "",
        "## Output Schema",
        "```json",
        json.dumps(json_schema, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Target Papers",
        "| Source | Year | Cites | Abs Chars | Status | Tags | Title |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for sid in selection["scannable_ids"]:
        src = durable.sources.get(sid) or {}
        abs_len = len(_abstract_text_for_source(durable, rt, sid))
        year = str(src.get("year") if src.get("year") is not None else "—")
        cites = str(src.get("citations") if src.get("citations") is not None else "—")
        vstatus = str(src.get("verification_status") or "unverified")
        tags_str = ", ".join(str(t) for t in (src.get("tags") or ())) or "—"
        title = str(src.get("title") or "").replace("|", "\\|")
        lines.append(f"| [{sid}] | {year} | {cites} | {abs_len} | {vstatus} | {tags_str} | {title} |")

    if selection["skipped_no_abstract"]:
        lines.append("")
        lines.append("## Skipped (No Abstract)")
        lines.append(", ".join(f"[{sid}]" for sid in selection["skipped_no_abstract"]))
    if selection["truncated_ids"]:
        lines.append("")
        lines.append("## Truncated by Limit / Hard Cap")
        lines.append(", ".join(f"[{sid}]" for sid in selection["truncated_ids"]))
    return "\n".join(lines) + "\n"


def _format_database_results_buffer(
    *,
    header: str,
    rows: Sequence[Mapping[str, Any]],
    warnings: Sequence[str],
) -> str:
    lines = [
        f"# {header}",
        f"- Total returned: {len(rows)}",
    ]
    if warnings:
        lines.append("- Warnings:")
        for w in warnings:
            lines.append(f"  - {w}")
    lines.extend(
        [
            "",
            "| Source | State | Year | Cites | Abstract | Providers | Venue | Title |",
            "| --- | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        sid = str(row.get("source_id") or "")
        sid_disp = f"[{sid}]" if sid else "—"
        st = str(row.get("status") or "")
        yr = str(row.get("year") if row.get("year") is not None else "—")
        ct = str(row.get("citations") if row.get("citations") is not None else "—")
        has_abs = "yes" if row.get("has_abstract") else "no"
        provs = ",".join(str(p) for p in (row.get("providers") or ())) or "—"
        venue = str(row.get("venue") or "—").replace("|", "\\|")[:45]
        title = str(row.get("title") or "").replace("|", "\\|")
        lines.append(f"| {sid_disp} | {st} | {yr} | {ct} | {has_abs} | {provs} | {venue} | {title} |")
    return "\n".join(lines) + "\n"


def _format_scan_results_buffer(
    *,
    plan_id: str,
    prompt: str,
    scanner_profile: str,
    json_schema: Mapping[str, Any],
    results: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
    skipped_no_abstract: Sequence[str],
    filter_field: str,
    tagged_ids: Sequence[str],
    tag_matches: str,
) -> str:
    props = list((json_schema.get("properties") or {}).keys())
    lines = [
        f"# Abstract Scan Results ({plan_id})",
        f"- Scanner profile: `{scanner_profile or '(session default model)'}`",
        f"- Scanned: {len(results)} succeeded, {len(errors)} failed, {len(skipped_no_abstract)} skipped (no abstract)",
    ]
    if filter_field:
        matched_cnt = sum(1 for r in results if bool((r.get("data") or {}).get(filter_field)))
        lines.append(f"- Matches (`{filter_field}` truthy): {matched_cnt} / {len(results)}")
    if tag_matches and tagged_ids:
        lines.append(f"- Tagged `{tag_matches}`: {', '.join(f'[{sid}]' for sid in tagged_ids)}")
    lines.extend(["", "## Prompt", prompt.strip(), "", "## Results Table"])

    cols = ["Source", "Year", "Title", *props]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for item in results:
        sid = str(item.get("source_id") or "")
        yr = str(item.get("year") if item.get("year") is not None else "—")
        title = str(item.get("title") or "").replace("|", "\\|")[:70]
        data = item.get("data") if isinstance(item.get("data"), Mapping) else {}
        vals = [f"[{sid}]", yr, title]
        for p in props:
            v = data.get(p)
            if isinstance(v, list):
                s = ", ".join(str(x) for x in v)
            elif v is None:
                s = "—"
            else:
                s = str(v)
            vals.append(s.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(vals) + " |")

    if errors:
        lines.extend(["", "## Failed Sources"])
        for err in errors:
            lines.append(f"- [{err.get('source_id', '')}]: {err.get('error', '')}")

    lines.extend(
        [
            "",
            "## Full Structured JSON",
            "```json",
            json.dumps(
                {
                    "plan_id": plan_id,
                    "scanner_profile": scanner_profile or "(session default)",
                    "results": list(results),
                    "errors": list(errors),
                    "skipped_no_abstract": list(skipped_no_abstract),
                },
                indent=2,
                ensure_ascii=False,
            ),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def _create_scratch(state: State, *, name: str, content: str) -> str:
    bm = getattr(state, "buffer_manager", None)
    if bm is None or not hasattr(bm, "create_scratch_buffer"):
        return ""
    try:
        buf_id, _ = bm.create_scratch_buffer(
            content,
            path=name,
            turn=int(getattr(state, "step", 0) or 0),
        )
        return str(buf_id)
    except Exception:
        return ""


def _resolve_scanner_model_key(state: State, configured_profile: str) -> str | None:
    """Resolve a ``profiles.scanner`` setting (named agent profile OR llm.models key) to an LLM profile key."""
    requested = str(configured_profile or "").strip()
    if not requested:
        return None
    zoo_cfg = getattr(state, "config", None)
    if not isinstance(zoo_cfg, Mapping):
        return requested
    llm_registry = llm_models_mapping(zoo_cfg)
    if requested in llm_registry:
        return requested
    try:
        resolved = resolve_agent_profile(zoo_cfg, requested, llm_registry=llm_registry)
        model_key = str(getattr(resolved, "model", "") or "").strip()
        if model_key:
            return model_key
    except Exception:
        pass
    return requested


def _validate_parsed_scan_output(parsed: Mapping[str, Any], json_schema: Mapping[str, Any]) -> tuple[bool, str]:
    props = json_schema.get("properties") if isinstance(json_schema.get("properties"), Mapping) else {}
    missing = [k for k in props if k not in parsed]
    if missing:
        return False, f"Missing required schema field(s): {', '.join(missing)}"
    return True, ""


# ---------------------------------------------------------------------------
# Database Search Tools: search_databases & search_doi
# ---------------------------------------------------------------------------


class _DatabaseSearchBaseTool(Tool):
    """Shared Sans-I/O CAS-backed base for deterministic database search tools."""

    group = "Science Workbench"
    cas_op: str = ""
    handles = (RunToolCall, IoCompleted, IoFailed, IoInterrupted, InterruptRequested)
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
            rt.corpus_ops.pop(op, None)
            state.io.cancel(op)
            _complete_tc_text(tc, f"ERROR: Timed out executing {self.name}.", 0.0, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def _submit(self, state: State, tc: ToolCall, payload: dict[str, Any]) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        bind_science_namespaces(state)
        ckey = effective_corpus_key(state, durable)
        seed_manifest, seed_blobs = (None, {}) if rt.corpus_cas_version > 0 else build_corpus_seed(state)
        payload["contact_email"] = cfg.databases.contact_email
        op = state.io.submit(
            CorpusCasMutateRequest(
                state_root=_state_root_str(state),
                project_name=_project_name(state),
                corpus_key=ckey,
                op=self.cas_op,
                payload=payload,
                max_span_chars=cfg.limits.max_span_chars,
                known_blob_shas=known_blob_shas(state),
                seed_manifest=seed_manifest,
                seed_blobs=seed_blobs,
            ),
            tag=TAG_CAS_MUTATE,
            meta={"cas_op": self.cas_op, "corpus_key": ckey},
        )
        rt.corpus_ops[op] = {"op_type": self._op_type, "tc": tc, "cas_op": self.cas_op}
        tc._owner = self
        tc.waiting_op = op

    def _format_completion(self, state: State, val: Mapping[str, Any]) -> str:
        extra = val.get("extra") if isinstance(val.get("extra"), Mapping) else {}
        rows = list(extra.get("rows") or ())
        ingested_ids = list(extra.get("ingested_ids") or ())
        existing_ids = list(extra.get("existing_ids") or ())
        abstracts_added = int(extra.get("abstracts_added") or 0)
        warnings = list(extra.get("warnings") or ())
        smeta = extra.get("search_meta") if isinstance(extra.get("search_meta"), Mapping) else {}

        buf_id = ""
        if rows:
            buf_text = _format_database_results_buffer(
                header=f"{self.name} results",
                rows=rows,
                warnings=warnings,
            )
            buf_id = _create_scratch(state, name=f"<{self.name}:{len(rows)}_results>", content=buf_text)

        lines = [
            f"{self.name}: +{len(ingested_ids)} new unverified source(s) "
            f"({abstracts_added} with abstracts), {len(existing_ids)} already in corpus "
            f"({len(rows)} total unique hit(s))."
        ]
        if isinstance(smeta.get("provider_stats"), list):
            parts: list[str] = []
            for ps in smeta["provider_stats"]:
                if not isinstance(ps, Mapping):
                    continue
                prov = str(ps.get("provider") or "")
                ret = int(ps.get("returned") or 0)
                tot = ps.get("total_hits")
                if tot is not None:
                    parts.append(f"{prov}={ret}/{tot}")
                else:
                    parts.append(f"{prov}={ret}")
            if parts:
                lines.append("Providers: " + ", ".join(parts))
            if smeta.get("openalex_api_key_used") is False and any(
                isinstance(ps, Mapping) and ps.get("provider") in {"openalex", "openalex_snowball"}
                for ps in smeta["provider_stats"]
            ):
                lines.append(
                    "Note: OpenAlex ran keyless (shared IP $0.10/day budget, page 1 only). "
                    "Set OPENALEX_API_KEY in your environment for a free $1/day personal budget and cursor paging."
                )
        elif smeta.get("provider"):
            lines.append(f"Provider: {smeta['provider']}")

        if buf_id:
            lines.append(f"Full results table saved in scratch buffer {buf_id}.")

        for w in warnings[:4]:
            lines.append(f"Warning: {w}")

        preview_rows = rows[:12]
        if preview_rows:
            lines.append("Preview:")
            for r in preview_rows:
                sid = str(r.get("source_id") or "")
                prefix = f"[{sid}] ({r.get('status', '')})" if sid else f"({r.get('status', '')})"
                yr = r.get("year") if r.get("year") is not None else "n.d."
                cites = f", {r['citations']} cites" if r.get("citations") is not None else ""
                abs_flag = "abs" if r.get("has_abstract") else "no-abs"
                lines.append(f"  - {prefix} {yr}{cites} [{abs_flag}] — {str(r.get('title') or '')[:110]}")
            if len(rows) > len(preview_rows):
                lines.append(f"  ... (+{len(rows) - len(preview_rows)} more in {buf_id or 'corpus'})")

        if ingested_ids:
            lines.append(
                "Next step: use scan_abstracts(...) to plan a cheap single-abstract triage scan, "
                "search_corpus(...) to filter locally, or verify_source(source_id) on your shortlist."
            )
        return "\n".join(lines)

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
            self._submit(state, tc, args)
        elif isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is None or pending.get("op_type") != self._op_type:
                return
            rt.corpus_ops.pop(event.op_id, None)
            event.stop()
            tc = pending["tc"]
            if isinstance(event, IoFailed):
                _complete_tc_text(tc, f"ERROR: {self.name} failed: {event.error}", event.ts, emit, error=True)
                return
            val = event.value
            if not isinstance(val, Mapping):
                _complete_tc_text(tc, f"ERROR: Unexpected {self.name} response.", event.ts, emit, error=True)
                return
            if val.get("is_error"):
                _complete_tc_text(
                    tc,
                    str(val.get("result_text") or f"ERROR: {self.name} failed."),
                    event.ts,
                    emit,
                    error=True,
                )
                return
            if val.get("manifest") is not None:
                apply_cas_snapshot(
                    state,
                    cas_version=int(val.get("cas_version") or 0),
                    manifest=val.get("manifest"),
                    blobs=val.get("blobs") or {},
                    removed_buffers=val.get("removed_buffers") or (),
                )
            if val.get("mutated") and not rt.is_rlm_bridge:
                publish_active_panels(state)
                emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
            out_text = self._format_completion(state, val)
            _complete_tc_text(tc, out_text, event.ts, emit, error=False)
        elif isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == self._op_type:
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
        elif isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") == self._op_type:
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)


class SearchDatabases(_DatabaseSearchBaseTool):
    """Search keyless scholarly databases (OpenAlex, arXiv, Crossref) and auto-ingest results.

    Pulls canonical metadata and full abstracts deterministically, deduplicates conservatively
    (DOI -> arXiv ID -> title with numeral veto), and ingests new works as ``unverified``
    sources (``access_tier="abstract_only"`` when an abstract is present) ready for
    ``scan_abstracts`` triage or ``verify_source``. Supports 1-hop OpenAlex backward/forward
    citation snowballing via ``snowball_from``.
    """

    name = "search_databases"
    cas_op = "search_databases"

    def call(
        self,
        state: State,
        query: str = "",
        queries: list[str] | None = None,
        sources: list[str] | None = None,
        max_results_per_source: int = 50,
        year_from: int | None = None,
        year_to: int | None = None,
        sort: str = "relevance",
        snowball_from: list[str] | None = None,
        snowball_direction: str = "both",
        snowball_max_per_seed: int = 25,
        tags: list[str] | None = None,
        ingest: bool = True,
    ) -> str:
        """Search keyless scholarly databases (OpenAlex, arXiv, Crossref) and auto-ingest into the corpus.

        Args:
            query: Single bibliographic search query string.
            queries: Optional list of search query strings to fan out in one call.
            sources: Database backends to query (default ``["openalex", "arxiv"]``; also supports ``"crossref"``).
            max_results_per_source: Max results fetched per query per source (1-200, default 50).
            year_from: Optional earliest publication year filter (inclusive).
            year_to: Optional latest publication year filter (inclusive).
            sort: Ranking order: ``"relevance"`` (default), ``"date"``, or ``"citations"``.
            snowball_from: Optional list of existing ``src_XX`` IDs to expand via OpenAlex citation graph.
            snowball_direction: ``"both"`` (default), ``"backward"`` (references), or ``"forward"`` (citing works).
            snowball_max_per_seed: Max papers per direction per seed during snowballing (1-100, default 25).
            tags: Optional tags applied to all ingested/matched sources (e.g. ``["harvest_round1"]``).
            ingest: Auto-ingest new papers into the corpus as ``unverified`` (default True).
        """
        raise NotImplementedError("SearchDatabases runs via handle()")


class SearchDoi(_DatabaseSearchBaseTool):
    """Look up an exact DOI (Crossref + DataCite fallback) or search Crossref works."""

    name = "search_doi"
    cas_op = "search_doi"

    def call(
        self,
        state: State,
        doi: str = "",
        query: str = "",
        max_results: int = 10,
        year_from: int | None = None,
        year_to: int | None = None,
        tags: list[str] | None = None,
        ingest: bool = True,
    ) -> str:
        """Look up a DOI via Crossref (with automatic DataCite fallback for arXiv/Zenodo DOIs) or search Crossref.

        Args:
            doi: Exact DOI (bare or ``https://doi.org/...``) to resolve.
            query: Optional bibliographic search query against Crossref (used when ``doi`` is omitted).
            max_results: Maximum Crossref query hits (1-100, default 10).
            year_from: Optional earliest publication year filter for Crossref queries.
            year_to: Optional latest publication year filter for Crossref queries.
            tags: Optional tags applied to ingested/matched sources.
            ingest: Auto-ingest new papers into the corpus as ``unverified`` (default True).
        """
        raise NotImplementedError("SearchDoi runs via handle()")


# ---------------------------------------------------------------------------
# Stateless Two-Phase Single-Abstract Scanner: scan_abstracts
# ---------------------------------------------------------------------------


class ScanAbstracts(Tool):
    """Triage or extract structured fields across abstracts (1 abstract per isolated LLM call).

    Stateless two-phase workflow:
    1. **Plan phase** (omit ``plan_id``): evaluates scope filters deterministically, writes the
       target paper list to a scratch buffer, reports zero-cache token estimates and bracketed
       USD cost ranges, and returns a ``plan_id`` without making any LLM calls.
    2. **Execute phase** (pass ``plan_id``): runs strictly 1 abstract per isolated structured
       LLM call using the user-configured ``profiles.scanner`` model (managed in ``/config``),
       writes full structured JSON + Markdown results to a scratch buffer, optionally tags
       matching sources, and returns an exact coverage ledger.
    """

    name = "scan_abstracts"
    group = "Science Workbench"
    handles = (
        RunToolCall,
        IoCompleted,
        IoFailed,
        IoInterrupted,
        InterruptRequested,
        ShutdownRequested,
    )
    reads: set[str] = set()
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()
    _bridge_only: bool = False

    def available(self, state: State) -> bool:
        return science_tools_available(state, write=False, bridge_only=self._bridge_only)

    @property
    def _sync_op_type(self) -> str:
        return f"scan_sync:{self.name}"

    @property
    def _tag_op_type(self) -> str:
        return f"scan_tag:{self.name}"

    def call(
        self,
        state: State,
        prompt: str = "",
        schema: dict[str, Any] | None = None,
        plan_id: str = "",
        source_ids: list[str] | None = None,
        tags: list[str] | None = None,
        exclude_tags: list[str] | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        min_citations: int | None = None,
        verification_status: str | None = None,
        access_tier: str | None = None,
        pinned_only: bool = False,
        query: str = "",
        limit: int | None = None,
        filter_field: str = "",
        tag_matches: str = "",
    ) -> str:
        """Plan or execute a single-abstract-per-call structured scan over corpus abstracts.

        Args:
            prompt: Screening criteria or extraction instructions applied independently to each abstract.
            schema: Per-paper output schema (either shorthand like ``{"relevant": "bool", "models": "list[str]", "reason": "str"}`` or JSON Schema). Defaults to ``{"relevant": "bool", "relevance_score": "number", "reason": "str"}``.
            plan_id: Pass the ``plan_id`` returned by an earlier dry-run call to execute that frozen plan. Omit to generate a dry-run plan and cost estimate first.
            source_ids: Optional explicit list of ``src_XX`` IDs to consider.
            tags: Optional tag filter (include sources carrying any of these tags).
            exclude_tags: Optional tags to exclude (e.g. skip already-scanned or rejected sources).
            year_from: Optional earliest publication year (inclusive).
            year_to: Optional latest publication year (inclusive).
            min_citations: Optional minimum citation count filter.
            verification_status: Optional status filter (e.g. ``"unverified"``).
            access_tier: Optional access tier filter (e.g. ``"abstract_only"``).
            pinned_only: If True, only consider pinned sources.
            query: Optional case-insensitive regex/substring pre-filter over title, authors, venue, and abstract.
            limit: Optional cap on number of abstracts to include (also bounded by ``limits.max_scan_sources``).
            filter_field: Optional boolean field name in ``schema`` (e.g. ``"relevant"``) used to count matches, rank matches first, and select items for ``tag_matches``.
            tag_matches: Optional tag applied automatically to sources where ``filter_field`` is truthy.
        """
        raise NotImplementedError("ScanAbstracts runs via handle()")

    def _cancel_run(self, state: State, run_key: str) -> dict[str, Any] | None:
        rt = workbench_runtime(state)
        run = rt.scan_runs.pop(run_key, None)
        if run is None:
            return None
        for op in list(run.get("in_flight") or ()):
            rt.scan_llm_ops.pop(op, None)
            state.io.cancel(op)
        return run

    def on_deadline(self, tc: ToolCall, state: State, emit: EmitFn) -> bool:
        rt = workbench_runtime(state)
        op = tc.waiting_op
        if op is not None and op in rt.corpus_ops and rt.corpus_ops[op].get("op_type") in {
            self._sync_op_type,
            self._tag_op_type,
        }:
            rt.corpus_ops.pop(op, None)
            state.io.cancel(op)
            _complete_tc_text(tc, "ERROR: Timed out executing scan_abstracts.", 0.0, emit, error=True)
            return True
        run_key = tc.id
        if run_key in rt.scan_runs:
            self._cancel_run(state, run_key)
            _complete_tc_text(tc, "ERROR: Timed out executing scan_abstracts.", 0.0, emit, error=True)
            return True
        return super().on_deadline(tc, state, emit)

    def _submit_cas_sync(self, state: State, tc: ToolCall, args: dict[str, Any]) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        bind_science_namespaces(state)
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
            tag=TAG_CAS_SYNC,
            meta={"corpus_key": ckey},
        )
        rt.corpus_ops[op] = {"op_type": self._sync_op_type, "tc": tc, "args": args}
        tc._owner = self
        tc.waiting_op = op

    def _handle_plan_phase(self, state: State, tc: ToolCall, args: dict[str, Any], ts: float, emit: EmitFn) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)

        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            _complete_tc_text(
                tc,
                "ERROR: scan_abstracts requires 'prompt' to create a scan plan (or 'plan_id' to execute an existing plan).",
                ts,
                emit,
                error=True,
            )
            return

        try:
            json_schema = normalize_scan_schema(args.get("schema"))
        except Exception as exc:
            _complete_tc_text(tc, f"ERROR: Invalid schema: {exc}", ts, emit, error=True)
            return

        filter_field = str(args.get("filter_field") or "").strip()
        props = json_schema.get("properties") or {}
        if not filter_field and "relevant" in props:
            filter_field = "relevant"
        elif filter_field and filter_field not in props:
            _complete_tc_text(
                tc,
                f"ERROR: filter_field {filter_field!r} is not present in schema fields ({', '.join(props.keys())}).",
                ts,
                emit,
                error=True,
            )
            return

        tag_matches = str(args.get("tag_matches") or "").strip()
        if tag_matches and rt.rlm_readonly:
            _complete_tc_text(
                tc,
                "ERROR: tag_matches is not allowed in read-only RLM sessions.",
                ts,
                emit,
                error=True,
            )
            return
        if tag_matches and not filter_field:
            _complete_tc_text(
                tc,
                "ERROR: tag_matches requires filter_field (a boolean field in schema identifying matches).",
                ts,
                emit,
                error=True,
            )
            return

        try:
            selection = filter_sources_for_scan(
                durable,
                rt,
                source_ids=args.get("source_ids"),
                tags=args.get("tags"),
                exclude_tags=args.get("exclude_tags"),
                year_from=args.get("year_from"),
                year_to=args.get("year_to"),
                min_citations=args.get("min_citations"),
                verification_status=args.get("verification_status"),
                access_tier=args.get("access_tier"),
                pinned_only=bool(args.get("pinned_only", False)),
                query=str(args.get("query") or ""),
                limit=args.get("limit"),
                max_scan_sources=cfg.limits.max_scan_sources,
            )
        except Exception as exc:
            _complete_tc_text(tc, f"ERROR: Invalid filter parameters: {exc}", ts, emit, error=True)
            return

        scannable_ids: list[str] = selection["scannable_ids"]
        if not scannable_ids:
            msg_parts = [f"No scannable abstracts matched your filters (corpus has {selection['total_corpus']} source(s))."]
            if selection["skipped_no_abstract"]:
                msg_parts.append(f"Matched {len(selection['skipped_no_abstract'])} source(s) without abstracts.")
            if selection["unknown_ids"]:
                msg_parts.append(f"Unknown source_id(s): {', '.join(selection['unknown_ids'])}.")
            _complete_tc_text(tc, " ".join(msg_parts), ts, emit, error=False)
            return

        cost = estimate_scan_cost(
            durable,
            rt,
            scannable_ids=scannable_ids,
            prompt=prompt,
            json_schema=json_schema,
        )
        plan_id = _make_plan_id(
            scannable_ids=scannable_ids,
            prompt=prompt,
            json_schema=json_schema,
            filter_field=filter_field,
            tag_matches=tag_matches,
        )
        scanner_profile = str(cfg.profiles.scanner or "").strip()

        buf_text = _format_plan_target_buffer(
            durable,
            rt,
            plan_id=plan_id,
            prompt=prompt,
            json_schema=json_schema,
            selection=selection,
            cost=cost,
            scanner_profile=scanner_profile,
        )
        buf_id = _create_scratch(state, name=f"<scan_plan:{plan_id}>", content=buf_text)

        # Persist frozen plan in durable state (capped at MAX_STORED_SCAN_PLANS).
        durable.scan_plans[plan_id] = {
            "plan_id": plan_id,
            "created_at": utc_now_iso(),
            "prompt": prompt,
            "json_schema": json_schema,
            "source_ids": list(scannable_ids),
            "skipped_no_abstract": list(selection["skipped_no_abstract"]),
            "truncated_ids": list(selection["truncated_ids"]),
            "filter_field": filter_field,
            "tag_matches": tag_matches,
            "plan_buffer_id": buf_id,
            "est_input_tokens": cost["est_input_tokens"],
            "est_output_tokens": cost["est_output_tokens"],
        }
        if len(durable.scan_plans) > MAX_STORED_SCAN_PLANS:
            ordered_plans = sorted(
                durable.scan_plans.items(),
                key=lambda kv: str((kv[1] or {}).get("created_at") or ""),
            )
            for old_pid, _ in ordered_plans[: len(durable.scan_plans) - MAX_STORED_SCAN_PLANS]:
                durable.scan_plans.pop(old_pid, None)

        bracket_parts = [f"{b['label']}: ${b['estimated_usd']:.3f}" for b in cost["brackets"]]
        lines = [
            f"Scan plan ready (DRY RUN — 0 LLM calls executed): plan_id={plan_id}",
            f"- Scope: {len(scannable_ids)} scannable abstract(s) (1 isolated LLM call per abstract; no batching; "
            f"concurrency cap={cfg.limits.max_concurrent_scanners})",
            f"- Skipped (no abstract): {len(selection['skipped_no_abstract'])} | "
            f"Truncated by limit/cap ({selection['effective_cap']}): {len(selection['truncated_ids'])}",
            f"- Estimated tokens (assuming 0% cache hits): ~{cost['est_input_tokens']:,} input + ~{cost['est_output_tokens']:,} output",
            "- Estimated cost brackets: " + " | ".join(bracket_parts),
            f"- Scanner profile (/config): {scanner_profile or '(not set — will inherit active session model)'}",
        ]
        if not scanner_profile:
            lines.append(
                "WARNING: science_workbench.profiles.scanner is unset in /config, so this scan will use the active "
                "session model. Ask the user to configure a cheap/fast scanner model in /config if scanning many papers."
            )
        if selection["unknown_ids"]:
            lines.append(f"- Ignored unknown source_id(s): {', '.join(selection['unknown_ids'])}")
        if buf_id:
            lines.append(f"- Full target paper list written to scratch buffer {buf_id} (inspect with view/grep to review or narrow scope).")
        lines.append(
            f"To execute this exact plan, call scan_abstracts(plan_id={plan_id!r}). "
            "Or adjust your filters (tags, exclude_tags, year_from, year_to, min_citations, query, limit, source_ids) to create a tighter plan."
        )
        _complete_tc_text(tc, "\n".join(lines), ts, emit, error=False)

    def _start_execute_phase(self, state: State, tc: ToolCall, plan_id: str, ts: float, emit: EmitFn) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)

        plan = durable.scan_plans.get(plan_id)
        if not isinstance(plan, Mapping):
            available_plans = ", ".join(sorted(durable.scan_plans.keys())) or "none"
            _complete_tc_text(
                tc,
                f"ERROR: Unknown scan plan_id {plan_id!r} (available: {available_plans}). "
                "Call scan_abstracts(prompt=..., ...) without plan_id first to generate a dry-run plan.",
                ts,
                emit,
                error=True,
            )
            return

        queue: list[str] = []
        skipped_no_abstract = list(plan.get("skipped_no_abstract") or ())
        for raw_sid in plan.get("source_ids") or ():
            sid = str(raw_sid)
            if sid not in durable.sources:
                continue
            if not _abstract_text_for_source(durable, rt, sid):
                if sid not in skipped_no_abstract:
                    skipped_no_abstract.append(sid)
                continue
            queue.append(sid)

        if not queue:
            _complete_tc_text(
                tc,
                f"Plan {plan_id} has 0 remaining scannable abstracts in the corpus.",
                ts,
                emit,
                error=False,
            )
            return

        run_key = tc.id
        run: dict[str, Any] = {
            "run_key": run_key,
            "plan_id": plan_id,
            "tc": tc,
            "prompt": str(plan["prompt"]),
            "json_schema": copy.deepcopy(dict(plan["json_schema"])),
            "filter_field": str(plan.get("filter_field") or ""),
            "tag_matches": str(plan.get("tag_matches") or ""),
            "scanner_profile": str(cfg.profiles.scanner or "").strip(),
            "max_concurrency": max(1, int(cfg.limits.max_concurrent_scanners)),
            "queue": queue,
            "in_flight": {},
            "attempts": {},
            "results": {},
            "errors": {},
            "skipped_no_abstract": skipped_no_abstract,
            "ordered_ids": list(queue),
        }
        rt.scan_runs[run_key] = run
        tc._owner = self
        self._pump_scan_queue(state, run, ts, emit)

    def _pump_scan_queue(self, state: State, run: dict[str, Any], ts: float, emit: EmitFn) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cap = int(run["max_concurrency"])
        scanner_profile = _resolve_scanner_model_key(state, str(run["scanner_profile"] or ""))
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "abstract_scan",
                "strict": True,
                "schema": run["json_schema"],
            },
        }

        while run["queue"] and len(run["in_flight"]) < cap:
            sid = run["queue"].pop(0)
            src = durable.sources.get(sid) or {"id": sid}
            abs_text = _abstract_text_for_source(durable, rt, sid)
            user_msg = _build_single_abstract_user_prompt(
                prompt=run["prompt"],
                json_schema=run["json_schema"],
                src=src,
                abstract_text=abs_text,
            )
            try:
                req = build_llm_chat(
                    state,
                    messages=[
                        {"role": "system", "content": SCANNER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    tools=(),
                    profile=scanner_profile,
                    allow_server_side_tools=False,
                    call_kind="aux",
                    caller="science_workbench.scan_abstracts",
                    response_format=rf,
                )
            except Exception as exc:
                # Profile/config error is systemic: cancel remaining calls and fail cleanly.
                self._cancel_run(state, run["run_key"])
                _complete_tc_text(
                    run["tc"],
                    f"ERROR: Could not build scanner LLM request for profile {scanner_profile!r}: {exc}. "
                    "Check science_workbench.profiles.scanner in /config.",
                    ts,
                    emit,
                    error=True,
                )
                return

            attempt = int(run["attempts"].get(sid, 0)) + 1
            run["attempts"][sid] = attempt
            op_id = state.io.submit(
                req,
                tag=TAG_SCAN_LLM,
                meta={"plan_id": run["plan_id"], "source_id": sid, "attempt": attempt},
            )
            run["in_flight"][op_id] = sid
            rt.scan_llm_ops[op_id] = (run["run_key"], sid)
            run["tc"].waiting_op = op_id

        if not run["queue"] and not run["in_flight"]:
            self._finalize_scan_run(state, run, ts, emit)

    def _finalize_scan_run(self, state: State, run: dict[str, Any], ts: float, emit: EmitFn) -> None:
        durable = workbench_state(state)
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        run_key = run["run_key"]
        rt.scan_runs.pop(run_key, None)

        filter_field = str(run.get("filter_field") or "")
        ordered_results: list[dict[str, Any]] = []
        ordered_errors: list[dict[str, Any]] = []
        matched_ids: list[str] = []

        for sid in run["ordered_ids"]:
            if sid in run["results"]:
                item = run["results"][sid]
                ordered_results.append(item)
                if filter_field and bool((item.get("data") or {}).get(filter_field)):
                    matched_ids.append(sid)
            elif sid in run["errors"]:
                ordered_errors.append({"source_id": sid, "error": run["errors"][sid]})

        # Sort matches first (preserving numeric source_id order within each group).
        if filter_field:
            ordered_results.sort(
                key=lambda it: (
                    0 if bool((it.get("data") or {}).get(filter_field)) else 1,
                    _source_sort_key(str(it.get("source_id") or "")),
                )
            )

        tag_matches = str(run.get("tag_matches") or "").strip()
        if tag_matches and matched_ids and not rt.rlm_readonly:
            ckey = effective_corpus_key(state, durable)
            seed_manifest, seed_blobs = (None, {}) if rt.corpus_cas_version > 0 else build_corpus_seed(state)
            op = state.io.submit(
                CorpusCasMutateRequest(
                    state_root=_state_root_str(state),
                    project_name=_project_name(state),
                    corpus_key=ckey,
                    op="batch_tag_sources",
                    payload={"source_ids": matched_ids, "add_tags": [tag_matches]},
                    max_span_chars=cfg.limits.max_span_chars,
                    known_blob_shas=known_blob_shas(state),
                    seed_manifest=seed_manifest,
                    seed_blobs=seed_blobs,
                ),
                tag=TAG_SCAN_TAG_MUTATE,
                meta={"plan_id": run["plan_id"], "tag": tag_matches},
            )
            rt.corpus_ops[op] = {
                "op_type": self._tag_op_type,
                "tc": run["tc"],
                "run": run,
                "ordered_results": ordered_results,
                "ordered_errors": ordered_errors,
                "matched_ids": matched_ids,
            }
            run["tc"].waiting_op = op
            return

        self._complete_scan_output(
            state,
            run=run,
            ordered_results=ordered_results,
            ordered_errors=ordered_errors,
            matched_ids=matched_ids,
            tagged_ids=[],
            ts=ts,
            emit=emit,
        )

    def _complete_scan_output(
        self,
        state: State,
        *,
        run: dict[str, Any],
        ordered_results: list[dict[str, Any]],
        ordered_errors: list[dict[str, Any]],
        matched_ids: list[str],
        tagged_ids: list[str],
        ts: float,
        emit: EmitFn,
    ) -> None:
        plan_id = str(run["plan_id"])
        filter_field = str(run.get("filter_field") or "")
        tag_matches = str(run.get("tag_matches") or "")
        scanner_profile = str(run.get("scanner_profile") or "")

        buf_text = _format_scan_results_buffer(
            plan_id=plan_id,
            prompt=run["prompt"],
            scanner_profile=scanner_profile,
            json_schema=run["json_schema"],
            results=ordered_results,
            errors=ordered_errors,
            skipped_no_abstract=run["skipped_no_abstract"],
            filter_field=filter_field,
            tagged_ids=tagged_ids,
            tag_matches=tag_matches,
        )
        buf_id = _create_scratch(state, name=f"<scan_abstracts:{plan_id}>", content=buf_text)

        total_attempted = len(run["ordered_ids"])
        lines = [
            f"Completed scan_abstracts ({plan_id}): "
            f"{len(ordered_results)}/{total_attempted} succeeded, {len(ordered_errors)} failed, "
            f"{len(run['skipped_no_abstract'])} skipped (no abstract).",
            f"- Scanner profile: {scanner_profile or '(session default model)'} (1 isolated call per abstract)",
        ]
        if filter_field:
            lines.append(f"- Matches ({filter_field}=true): {len(matched_ids)}/{len(ordered_results)}")
        if tag_matches and tagged_ids:
            lines.append(f"- Auto-tagged {len(tagged_ids)} matched source(s) with '{tag_matches}'.")
        if buf_id:
            lines.append(f"- Complete structured JSON + Markdown table saved in scratch buffer {buf_id}.")

        preview_items = ordered_results[:12]
        if preview_items:
            lines.append("Preview:")
            for item in preview_items:
                sid = item["source_id"]
                yr = item.get("year") if item.get("year") is not None else "n.d."
                compact_data = json.dumps(item.get("data") or {}, ensure_ascii=False)
                if len(compact_data) > 180:
                    compact_data = compact_data[:177] + "..."
                lines.append(f"  - [{sid}] ({yr}) {str(item.get('title') or '')[:65]} -> {compact_data}")
            if len(ordered_results) > len(preview_items):
                lines.append(f"  ... (+{len(ordered_results) - len(preview_items)} more in {buf_id or 'results'})")

        if ordered_errors:
            lines.append("Failed sources: " + ", ".join(f"[{e['source_id']}]" for e in ordered_errors[:10]))

        _complete_tc_text(run["tc"], "\n".join(lines), ts, emit, error=False)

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
            self._submit_cas_sync(state, tc, args)
            return

        if isinstance(event, (IoCompleted, IoFailed)):
            rt = workbench_runtime(state)

            # 1. CAS sync completion (phase 1 plan or phase 2 execute)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") == self._sync_op_type:
                rt.corpus_ops.pop(event.op_id, None)
                event.stop()
                tc = pending["tc"]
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
                args = pending["args"]
                plan_id = str(args.get("plan_id") or "").strip()
                if plan_id:
                    self._start_execute_phase(state, tc, plan_id, event.ts, emit)
                else:
                    self._handle_plan_phase(state, tc, args, event.ts, emit)
                return

            # 2. Optional post-scan batch tag CAS completion
            if pending is not None and pending.get("op_type") == self._tag_op_type:
                rt.corpus_ops.pop(event.op_id, None)
                event.stop()
                tagged_ids: list[str] = []
                if isinstance(event, IoCompleted) and isinstance(event.value, Mapping):
                    val = event.value
                    if val.get("manifest") is not None:
                        apply_cas_snapshot(
                            state,
                            cas_version=int(val.get("cas_version") or 0),
                            manifest=val.get("manifest"),
                            blobs=val.get("blobs") or {},
                            removed_buffers=val.get("removed_buffers") or (),
                        )
                    if val.get("mutated") and not rt.is_rlm_bridge:
                        publish_active_panels(state)
                        emit(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
                    extra = val.get("extra") if isinstance(val.get("extra"), Mapping) else {}
                    tagged_ids = list(extra.get("tagged_ids") or ())
                self._complete_scan_output(
                    state,
                    run=pending["run"],
                    ordered_results=pending["ordered_results"],
                    ordered_errors=pending["ordered_errors"],
                    matched_ids=pending["matched_ids"],
                    tagged_ids=tagged_ids,
                    ts=event.ts,
                    emit=emit,
                )
                return

            # 3. Individual single-abstract LLMChat completion/failure
            llm_ref = rt.scan_llm_ops.pop(event.op_id, None)
            if llm_ref is None:
                return
            event.stop()
            run_key, sid = llm_ref
            run = rt.scan_runs.get(run_key)
            if run is None:
                return
            run["in_flight"].pop(event.op_id, None)

            durable = workbench_state(state)
            attempt = int(run["attempts"].get(sid, 1))
            error_msg = ""
            parsed_obj: dict[str, Any] | None = None

            if isinstance(event, IoFailed):
                error_msg = str(event.error)
            else:
                resp = event.value
                stats = getattr(state, "usage_stats", None)
                if UsageStats is not None and record_child_usage is not None and isinstance(stats, UsageStats) and isinstance(resp, Mapping):
                    record_child_usage(stats, "science_scanner", resp, calls=1, jobs=0)
                raw_content = resp.get("content", "") if isinstance(resp, Mapping) else str(resp or "")
                try:
                    candidate = extract_json_object(str(raw_content))
                    ok, val_err = _validate_parsed_scan_output(candidate, run["json_schema"])
                    if ok:
                        parsed_obj = candidate
                    else:
                        error_msg = val_err
                except Exception as exc:
                    error_msg = f"Invalid JSON output: {exc}"

            if parsed_obj is not None:
                src = durable.sources.get(sid) or {}
                run["results"][sid] = {
                    "source_id": sid,
                    "title": str(src.get("title") or ""),
                    "year": src.get("year"),
                    "data": parsed_obj,
                }
            elif attempt < 2:
                # Retry once on transient API error or malformed JSON.
                run["queue"].insert(0, sid)
            else:
                run["errors"][sid] = error_msg or "Unknown scanner error."

            self._pump_scan_queue(state, run, event.ts, emit)
            return

        if isinstance(event, IoInterrupted):
            rt = workbench_runtime(state)
            pending = rt.corpus_ops.get(event.op_id)
            if pending is not None and pending.get("op_type") in {self._sync_op_type, self._tag_op_type}:
                rt.corpus_ops.pop(event.op_id, None)
                pending["tc"].waiting_op = None
                pending["tc"]._owner = None
                return
            llm_ref = rt.scan_llm_ops.pop(event.op_id, None)
            if llm_ref is not None:
                run_key, _sid = llm_ref
                run = self._cancel_run(state, run_key)
                if run is not None:
                    run["tc"].waiting_op = None
                    run["tc"]._owner = None
            return

        if isinstance(event, InterruptRequested):
            if not getattr(event, "cancel_tools", True):
                return
            rt = workbench_runtime(state)
            for op, info in list(rt.corpus_ops.items()):
                if info.get("op_type") in {self._sync_op_type, self._tag_op_type}:
                    rt.corpus_ops.pop(op, None)
                    state.io.cancel(op)
            for rk in list(rt.scan_runs.keys()):
                self._cancel_run(state, rk)
            return

        if isinstance(event, ShutdownRequested):
            rt = workbench_runtime(state)
            for rk in list(rt.scan_runs.keys()):
                self._cancel_run(state, rk)


__all__ = [
    "COST_BRACKETS",
    "DEFAULT_SCAN_SCHEMA_SHORTHAND",
    "SCANNER_SYSTEM_PROMPT",
    "ScanAbstracts",
    "SearchDatabases",
    "SearchDoi",
    "estimate_scan_cost",
    "filter_sources_for_scan",
    "normalize_scan_schema",
]
