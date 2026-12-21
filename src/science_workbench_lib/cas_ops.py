"""Pure corpus mutation operations executed inside CAS-locked corpus transactions.

All functions in this module are strictly Sans-I/O: they take an ephemeral
``(ScienceWorkbenchState, ScienceWorkbenchRuntime)`` pair hydrated by
``ScienceCorpusDriver`` under the corpus lock, validate and mutate it, and
return structured results plus any newly modified text blobs to persist.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import PurePath
import re
from typing import Any

from science_workbench_lib.databases import (
    classify_corpus_polarity,
    extract_arxiv_id,
    normalize_doi,
    titles_match_conservatively,
)
from science_workbench_lib.query_expr import (
    compile_where_expr,
    merge_source_fields,
    parse_fields_arg,
    validate_field_prefix,
)
from science_workbench_lib.span_driver import encode_json
from science_workbench_lib.state import (
    ScienceWorkbenchRuntime,
    ScienceWorkbenchState,
    SpanMatchError,
    allocate_note_id,
    allocate_source_id,
    allocate_span_id,
    append_reader_log,
    append_verification_log,
    compute_access_tier,
    create_note_record,
    create_source_record,
    create_span_record,
    downgrade_source_if_needed,
    get_source_tracked_text,
    is_ephemeral_temp_path,
    match_regex_span,
    normalize_source_record_inplace,
    normalize_tags,
    note_buffer_id,
    ref_abstract_buffer_id,
    ref_buffer_id,
    ref_fulltext_buffer_id,
    resolve_attribute_span_anchors,
    revalidate_source_spans,
    set_source_buffer_metadata,
    sha256_text,
    span_buffer_id,
    validate_claim_status,
    validate_target_buffer,
    validate_verification_status,
)


CORE_METADATA_FIELDS: tuple[str, ...] = ("authors", "year", "venue", "doi", "abstract")


def norm_title(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def norm_doi(text: str) -> str:
    raw = str(text or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
    return raw


def preview_text(text: str, limit: int) -> tuple[str, bool]:
    clean = str(text or "").strip()
    if len(clean) <= limit:
        return clean, False
    return clean[: max(1, limit - 1)].rstrip() + "…", True


def missing_core_fields(src: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for key in CORE_METADATA_FIELDS:
        val = src.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(key)
    return missing


def find_duplicate_source(
    durable: ScienceWorkbenchState, *, title: str, doi: str
) -> dict[str, Any] | None:
    ndoi = norm_doi(doi)
    ntitle = norm_title(title)
    for src in durable.sources.values():
        if ndoi and norm_doi(str(src.get("doi") or "")) == ndoi:
            return src
        if ntitle and norm_title(str(src.get("title") or "")) == ntitle:
            return src
    return None


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from a raw or fenced-code verifier report."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty JSON report.")
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Verification report must be a JSON object.")
    return parsed


def manifest_from_durable(
    durable: ScienceWorkbenchState,
    *,
    corpus_key: str,
    project_name: str,
    cas_version: int,
) -> dict[str, Any]:
    return {
        "schema": "azo.science-corpus",
        "version": 2,
        "cas_version": int(cas_version),
        "corpus_key": corpus_key,
        "project_name": project_name,
        "sources": {k: dict(v) for k, v in durable.sources.items()},
        "spans": {k: dict(v) for k, v in durable.spans.items()},
        "notes": {k: dict(v) for k, v in durable.notes.items()},
        "span_buffers": dict(durable.span_buffers),
        "next_source_num": durable.next_source_num,
        "next_span_num": durable.next_span_num,
        "next_note_num": durable.next_note_num,
    }


def durable_from_manifest(
    manifest: Mapping[str, Any] | None,
    *,
    corpus_key: str,
    blobs_by_buf: Mapping[str, str] | None = None,
    populate_inline_abstracts: bool = True,
) -> tuple[ScienceWorkbenchState, ScienceWorkbenchRuntime, int]:
    """Construct an ephemeral ``(durable, rt, cas_version)`` from a disk manifest."""
    durable = ScienceWorkbenchState(corpus_key=corpus_key)
    rt = ScienceWorkbenchRuntime()
    cas_version = 0
    if isinstance(manifest, Mapping):
        cas_version = max(1, int(manifest.get("cas_version") or 1))
        for k, raw in (manifest.get("sources") or {}).items():
            if isinstance(raw, Mapping):
                rec = dict(raw)
                normalize_source_record_inplace(rec)
                durable.sources[str(k)] = rec
        for k, raw in (manifest.get("spans") or {}).items():
            if isinstance(raw, Mapping):
                durable.spans[str(k)] = dict(raw)
        for k, raw in (manifest.get("notes") or {}).items():
            if isinstance(raw, Mapping):
                durable.notes[str(k)] = dict(raw)
        for k, raw in (manifest.get("span_buffers") or {}).items():
            durable.span_buffers[str(k)] = str(raw)
        if manifest.get("next_source_num") is not None:
            durable.next_source_num = max(1, int(manifest["next_source_num"]))
        if manifest.get("next_span_num") is not None:
            durable.next_span_num = max(1, int(manifest["next_span_num"]))
        if manifest.get("next_note_num") is not None:
            durable.next_note_num = max(1, int(manifest["next_note_num"]))
        if manifest.get("corpus_key"):
            durable.corpus_key = str(manifest["corpus_key"])

    if blobs_by_buf:
        for buf_id, text in blobs_by_buf.items():
            if isinstance(text, str):
                rt.ref_texts[buf_id] = text
                rt.ref_blob_shas[buf_id] = sha256_text(text)

    if populate_inline_abstracts:
        for sid, src in durable.sources.items():
            abs_buf = ref_abstract_buffer_id(sid)
            abs_txt = str(src.get("abstract") or "").strip()
            if abs_txt and abs_buf not in rt.ref_texts:
                rt.ref_texts[abs_buf] = abs_txt
                rt.ref_blob_shas[abs_buf] = sha256_text(abs_txt)

    return durable, rt, cas_version


# ---------------------------------------------------------------------------
# Pure Mutation Operations
# ---------------------------------------------------------------------------


def apply_register_source(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
) -> dict[str, Any]:
    title = str(args.get("title") or "")
    doi = str(args.get("doi") or "")
    existing = find_duplicate_source(durable, title=title, doi=doi)
    if existing is not None:
        eid = str(existing["id"])
        vstatus = existing.get("verification_status", "unverified")
        tier = existing.get("access_tier", "none")
        return {
            "mutated": False,
            "is_error": False,
            "result_text": (
                f"Already registered as [{eid}] ({vstatus}, access={tier}). "
                f"Use update_source({eid!r}, ...) to enrich or set_source_text({eid!r}, ...) to attach text."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"source_id": eid, "duplicate": True},
        }

    try:
        record = create_source_record(
            durable,
            title=title,
            authors=str(args.get("authors") or ""),
            year=args.get("year"),
            venue=str(args.get("venue") or ""),
            url=str(args.get("url") or ""),
            doi=doi,
            local_path=str(args.get("local_path") or ""),
            abstract=str(args.get("abstract") or ""),
            findings=str(args.get("findings") or ""),
            tags=args.get("tags"),
            verification_status="unverified",
            pinned=bool(args.get("pinned", False)),
            citations=args.get("citations"),
            notes=str(args.get("notes") or ""),
        )
    except (ValueError, TypeError) as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    sid = record["id"]
    written_blobs: dict[str, str] = {}
    if record.get("abstract"):
        abs_buf, _ = set_source_buffer_metadata(record, rt, kind="abstract", text=record["abstract"])
        written_blobs[abs_buf] = record["abstract"]
        buf_hint = f" | buffer={abs_buf}"
    else:
        buf_hint = ""

    missing = missing_core_fields(record)
    missing_suffix = f" — missing: {', '.join(missing)}" if missing else ""
    return {
        "mutated": True,
        "is_error": False,
        "result_text": f"Registered [{sid}] (unverified, access={record['access_tier']}{buf_hint}){missing_suffix}",
        "written_blobs": written_blobs,
        "removed_buffers": [],
        "extra": {"source_id": sid, "duplicate": False},
    }


_BATCH_FORBIDDEN_UPDATE_KEYS: tuple[str, ...] = (
    "title",
    "authors",
    "year",
    "venue",
    "doi",
    "url",
    "local_path",
    "abstract",
    "verification_status",
    "citations",
    "notes",
    "findings",
)


def _select_sources_for_op(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
) -> tuple[list[str], bool, list[str], str]:
    """Resolve exactly one selector (source_id | source_ids | where) for update/remove ops.

    Returns ``(selected_ids, is_batch, unknown_ids, error_text)``.
    """
    raw_sid = str(args.get("source_id") or "").strip()
    raw_sids = args.get("source_ids")
    raw_where = str(args.get("where") or "").strip()

    sids_list: list[str] = []
    if raw_sids is not None:
        if isinstance(raw_sids, str):
            sids_list = [s.strip() for s in raw_sids.split(",") if s.strip()]
        elif isinstance(raw_sids, (list, tuple, set)):
            sids_list = [str(s).strip() for s in raw_sids if str(s or "").strip()]
        else:
            return [], True, [], f"ERROR: source_ids must be a list of source IDs (got {type(raw_sids).__name__})."

    selectors_provided = int(bool(raw_sid)) + int(raw_sids is not None and len(sids_list) > 0) + int(bool(raw_where))
    if selectors_provided == 0:
        if raw_sids is not None:
            return [], True, [], "ERROR: source_ids must not be empty."
        return [], False, [], "ERROR: Specify exactly one selector: source_id, source_ids, or where."
    if selectors_provided > 1:
        return [], True, [], "ERROR: Specify only one of source_id, source_ids, or where (not multiple)."

    if raw_sid:
        if raw_sid not in durable.sources:
            return [], False, [raw_sid], f"ERROR: Unknown source_id {raw_sid!r}."
        return [raw_sid], False, [], ""

    if sids_list:
        selected: list[str] = []
        seen: set[str] = set()
        unknown: list[str] = []
        for sid in sids_list:
            if sid in seen:
                continue
            seen.add(sid)
            if sid in durable.sources:
                selected.append(sid)
            else:
                unknown.append(sid)
        return selected, True, unknown, ""

    try:
        pred = compile_where_expr(raw_where)
    except ValueError as exc:
        return [], True, [], f"ERROR: {exc}"
    matched = [
        sid
        for sid, src in durable.sources.items()
        if isinstance(src, Mapping) and pred(src, durable, rt)
    ]
    return matched, True, [], ""


def _apply_batch_update_sources(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
    *,
    selected_ids: list[str],
    unknown_ids: list[str],
) -> dict[str, Any]:
    forbidden = [k for k in _BATCH_FORBIDDEN_UPDATE_KEYS if args.get(k) is not None]
    if forbidden:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": (
                f"ERROR: Batch update_source only supports non-substantive annotations "
                f"(add_tags, remove_tags, tags, pinned, append_notes, append_findings, fields, clear_fields); "
                f"cannot batch-modify {', '.join(forbidden)}."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    dry_run = bool(args.get("dry_run", False))
    try:
        fields_updates = parse_fields_arg(args.get("fields")) if args.get("fields") is not None else None
        raw_clear = args.get("clear_fields")
        clear_fields: list[str] = []
        if raw_clear is not None:
            if isinstance(raw_clear, str):
                clear_fields = [s.strip() for s in raw_clear.split(",") if s.strip()]
            else:
                clear_fields = [str(s).strip() for s in raw_clear if str(s or "").strip()]
        add_tags = normalize_tags(args.get("add_tags")) if args.get("add_tags") is not None else None
        remove_tags = (
            {t.lower() for t in normalize_tags(args.get("remove_tags"))}
            if args.get("remove_tags") is not None
            else None
        )
        replace_tags = normalize_tags(args.get("tags")) if args.get("tags") is not None else None
        pinned = args.get("pinned")
        append_notes = str(args.get("append_notes") or "").strip() if args.get("append_notes") is not None else ""
        append_findings = str(args.get("append_findings") or "").strip() if args.get("append_findings") is not None else ""
    except (ValueError, TypeError) as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: Invalid batch update_source value: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    has_mutation = any(
        x is not None and x != "" and x != [] and x != {} and x != set()
        for x in (fields_updates, clear_fields, add_tags, remove_tags, replace_tags, pinned, append_notes, append_findings)
    ) or replace_tags == []
    if not has_mutation:
        return {
            "mutated": False,
            "is_error": False,
            "result_text": "No annotation changes specified for batch update_source.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"matched_ids": selected_ids, "updated_ids": []},
        }

    if not selected_ids:
        unk_note = f" (unknown: {', '.join(unknown_ids[:10])})" if unknown_ids else ""
        return {
            "mutated": False,
            "is_error": bool(unknown_ids),
            "result_text": (
                f"ERROR: Unknown source_id(s): {', '.join(unknown_ids[:10])}."
                if unknown_ids
                else f"Matched 0 source(s){unk_note}; no changes applied."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"matched_ids": [], "updated_ids": [], "unknown_ids": unknown_ids},
        }

    if dry_run:
        preview = ", ".join(f"[{sid}]" for sid in selected_ids[:20])
        more = f" (+{len(selected_ids) - 20} more)" if len(selected_ids) > 20 else ""
        unk_note = f" Ignored unknown: {', '.join(unknown_ids[:10])}." if unknown_ids else ""
        return {
            "mutated": False,
            "is_error": False,
            "result_text": f"DRY RUN: Would update {len(selected_ids)} source(s): {preview}{more}.{unk_note}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"matched_ids": selected_ids, "updated_ids": [], "dry_run": True, "unknown_ids": unknown_ids},
        }

    updated_ids: list[str] = []
    for sid in selected_ids:
        record = durable.sources.get(sid)
        if not isinstance(record, dict):
            continue
        changed_any = False
        if pinned is not None:
            new_pin = bool(pinned)
            if bool(record.get("pinned")) != new_pin:
                record["pinned"] = new_pin
                changed_any = True
        if append_notes:
            existing_notes = str(record.get("notes") or "").strip()
            record["notes"] = f"{existing_notes}\n{append_notes}" if existing_notes else append_notes
            changed_any = True
        if append_findings:
            existing_findings = str(record.get("findings") or "").strip()
            record["findings"] = f"{existing_findings}\n{append_findings}" if existing_findings else append_findings
            changed_any = True
        if replace_tags is not None:
            if list(record.get("tags") or ()) != replace_tags:
                record["tags"] = list(replace_tags)
                changed_any = True
        if add_tags:
            merged = normalize_tags([*(record.get("tags") or ()), *add_tags])
            if merged != list(record.get("tags") or ()):
                record["tags"] = merged
                changed_any = True
        if remove_tags:
            kept = [t for t in (record.get("tags") or ()) if str(t).lower() not in remove_tags]
            if kept != list(record.get("tags") or ()):
                record["tags"] = kept
                changed_any = True
        if fields_updates:
            if merge_source_fields(record, fields_updates):
                changed_any = True
        if clear_fields:
            fmap = record.get("fields")
            if isinstance(fmap, dict):
                for key in clear_fields:
                    if key in fmap:
                        del fmap[key]
                        changed_any = True
        if changed_any:
            updated_ids.append(sid)

    preview = ", ".join(f"[{sid}]" for sid in updated_ids[:15])
    more = f" (+{len(updated_ids) - 15} more)" if len(updated_ids) > 15 else ""
    unk_note = f" Ignored unknown: {', '.join(unknown_ids[:10])}." if unknown_ids else ""
    msg = (
        f"Updated {len(updated_ids)}/{len(selected_ids)} matched source(s) (verification statuses preserved)"
        + (f": {preview}{more}." if preview else ".")
        + unk_note
    )
    return {
        "mutated": bool(updated_ids),
        "is_error": False,
        "result_text": msg,
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {"matched_ids": selected_ids, "updated_ids": updated_ids, "unknown_ids": unknown_ids},
    }


def apply_update_source(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
    *,
    max_span_chars: int = 16_000,
) -> dict[str, Any]:
    selected_ids, is_batch, unknown_ids, sel_err = _select_sources_for_op(durable, rt, args)
    if sel_err:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": sel_err,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    if is_batch:
        return _apply_batch_update_sources(
            durable,
            rt,
            args,
            selected_ids=selected_ids,
            unknown_ids=unknown_ids,
        )

    sid = selected_ids[0]
    dry_run = bool(args.get("dry_run", False))
    record = dict(durable.sources[sid]) if dry_run else durable.sources[sid]
    if dry_run:
        record["tags"] = list(record.get("tags") or ())
        if isinstance(record.get("fields"), Mapping):
            record["fields"] = dict(record["fields"])

    verification_status = args.get("verification_status")
    status_reason = str(args.get("status_reason") or "")
    if verification_status is not None:
        try:
            norm_vs = validate_verification_status(str(verification_status))
        except ValueError as exc:
            return {
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: {exc}",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        if norm_vs == "verified":
            return {
                "mutated": False,
                "is_error": True,
                "result_text": (
                    f"ERROR: Cannot set verification_status='verified' via update_source. "
                    f"Run verify_source({sid!r}) for independent verification."
                ),
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        if norm_vs == "verifying":
            return {
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: verification_status='verifying' is managed automatically by verify_source({sid!r}).",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
    else:
        norm_vs = None

    changed: list[str] = []
    substantive_changed: list[str] = []
    stale_spans: list[str] = []
    written_blobs: dict[str, str] = {}
    removed_buffers: list[str] = []

    try:
        pinned = args.get("pinned")
        if pinned is not None:
            record["pinned"] = bool(pinned)
            changed.append(f"pinned={'true' if record['pinned'] else 'false'}")
        notes = args.get("notes")
        if notes is not None:
            record["notes"] = str(notes).strip()
            changed.append("notes")
        append_notes = args.get("append_notes")
        if append_notes is not None and str(append_notes).strip():
            extra = str(append_notes).strip()
            existing_notes = str(record.get("notes") or "").strip()
            record["notes"] = f"{existing_notes}\n{extra}" if existing_notes else extra
            changed.append("+notes")
        findings = args.get("findings")
        if findings is not None:
            record["findings"] = str(findings).strip()
            changed.append("findings")
        append_findings = args.get("append_findings")
        if append_findings is not None and str(append_findings).strip():
            extra = str(append_findings).strip()
            existing_findings = str(record.get("findings") or "").strip()
            record["findings"] = f"{existing_findings}\n{extra}" if existing_findings else extra
            changed.append("+findings")
        tags = args.get("tags")
        if tags is not None:
            record["tags"] = normalize_tags(tags)
            changed.append("tags")
        add_tags = args.get("add_tags")
        if add_tags is not None:
            record["tags"] = normalize_tags([*(record.get("tags") or ()), *add_tags])
            changed.append("+tags")
        remove_tags = args.get("remove_tags")
        if remove_tags is not None:
            rem_set = {t.lower() for t in normalize_tags(remove_tags)}
            kept = [t for t in (record.get("tags") or ()) if str(t).lower() not in rem_set]
            if kept != list(record.get("tags") or ()):
                record["tags"] = kept
                changed.append("-tags")
        raw_fields = args.get("fields")
        if raw_fields is not None:
            parsed_fields = parse_fields_arg(raw_fields)
            if parsed_fields and merge_source_fields(record, parsed_fields):
                changed.append("fields")
        raw_clear_fields = args.get("clear_fields")
        if raw_clear_fields is not None:
            clear_list = (
                [s.strip() for s in raw_clear_fields.split(",") if s.strip()]
                if isinstance(raw_clear_fields, str)
                else [str(s).strip() for s in raw_clear_fields if str(s or "").strip()]
            )
            fmap = record.get("fields")
            if isinstance(fmap, dict) and clear_list:
                removed_any = False
                for key in clear_list:
                    if key in fmap:
                        del fmap[key]
                        removed_any = True
                if removed_any:
                    changed.append("-fields")
        citations = args.get("citations")
        if citations is not None:
            record["citations"] = int(citations)
            changed.append("citations")

        for field_name in ("venue", "doi", "url", "local_path", "authors"):
            new_val = args.get(field_name)
            if new_val is not None:
                clean_val = str(new_val).strip()
                if str(record.get(field_name) or "").strip() != clean_val:
                    record[field_name] = clean_val
                    changed.append(field_name)
                    substantive_changed.append(field_name)

        title = args.get("title")
        if title is not None:
            clean_title = str(title).strip()
            if not clean_title:
                raise ValueError("title cannot be empty.")
            if str(record.get("title") or "").strip() != clean_title:
                record["title"] = clean_title
                changed.append("title")
                substantive_changed.append("title")

        year = args.get("year")
        if year is not None:
            clean_year = int(year)
            if record.get("year") != clean_year:
                record["year"] = clean_year
                changed.append("year")
                substantive_changed.append("year")

        abstract = args.get("abstract")
        if abstract is not None:
            clean_abs = str(abstract).strip()
            if dry_run:
                if str(record.get("abstract") or "").strip() != clean_abs:
                    changed.append("abstract")
                    substantive_changed.append("abstract")
            else:
                abs_buf, abs_changed = set_source_buffer_metadata(record, rt, kind="abstract", text=clean_abs)
                if abs_changed:
                    changed.append("abstract")
                    substantive_changed.append("abstract")
                    if clean_abs:
                        written_blobs[abs_buf] = clean_abs
                    else:
                        removed_buffers.append(abs_buf)
                    reval = revalidate_source_spans(
                        durable, rt, sid, "abstract", max_span_chars=max_span_chars
                    )
                    stale_spans.extend(reval["stale"])
    except (ValueError, TypeError) as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    if dry_run:
        if norm_vs is not None and record.get("verification_status") != norm_vs:
            changed.append(f"verification_status={norm_vs}")
        if not changed:
            return {
                "mutated": False,
                "is_error": False,
                "result_text": f"DRY RUN: No fields would change on [{sid}].",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {"source_id": sid, "dry_run": True},
            }
        dg_note = (
            f" (would downgrade verification {record.get('verification_status')} -> unverified)"
            if substantive_changed and record.get("verification_status") in {"verified", "partial"}
            else ""
        )
        return {
            "mutated": False,
            "is_error": False,
            "result_text": f"DRY RUN: Would update [{sid}]: {', '.join(changed)}{dg_note}.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"source_id": sid, "dry_run": True},
        }

    downgraded, prior_status = downgrade_source_if_needed(
        record,
        substantive_changed,
        reason=status_reason,
        actor="agent",
    )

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
        return {
            "mutated": False,
            "is_error": False,
            "result_text": f"No fields changed on [{sid}].",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"source_id": sid},
        }

    parts = [f"Updated [{sid}]: {', '.join(changed)}"]
    if downgraded:
        parts.append(f"verification downgraded {prior_status} -> unverified")
    if stale_spans:
        parts.append(f"STALE spans invalidated: {', '.join(stale_spans)}")
    missing = missing_core_fields(record)
    if missing:
        parts.append(f"missing: {', '.join(missing)}")
    return {
        "mutated": True,
        "is_error": False,
        "result_text": " | ".join(parts),
        "written_blobs": written_blobs,
        "removed_buffers": removed_buffers,
        "extra": {"source_id": sid, "downgraded": downgraded, "stale_spans": stale_spans},
    }


def apply_set_source_text(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
    *,
    max_span_chars: int = 16_000,
) -> dict[str, Any]:
    sid = str(args.get("source_id") or "").strip()
    src = durable.sources.get(sid)
    if src is None:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: Unknown source_id {sid!r}.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    try:
        kind = validate_target_buffer(str(args.get("kind") or "fulltext").strip())
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    text = str(args.get("text") or "")
    if not text.strip():
        return {
            "mutated": False,
            "is_error": True,
            "result_text": "ERROR: Source text cannot be empty.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    source_format = str(args.get("source_format") or "").strip()
    reason = str(args.get("reason") or "").strip()
    resolved_path = str(args.get("resolved_path") or "").strip()
    blob_rel = str(args.get("blob_rel") or "").strip()
    if resolved_path and not source_format:
        source_format = "markdown" if resolved_path.lower().endswith(".md") else "text"
    if resolved_path and not reason:
        reason = f"Ingested from {PurePath(resolved_path).name}"

    buf_id, changed = set_source_buffer_metadata(
        src,
        rt,
        kind=kind,
        text=text,
        source_format=source_format,
        blob_rel=blob_rel,
    )
    if resolved_path and not src.get("local_path") and not is_ephemeral_temp_path(resolved_path):
        src["local_path"] = resolved_path

    downgraded = False
    prior_status = str(src.get("verification_status") or "unverified")
    reval: dict[str, list[str]] = {"refreshed": [], "stale": []}
    if changed:
        downgraded, prior_status = downgrade_source_if_needed(
            src,
            [kind],
            reason=reason or f"Updated tracked {kind}",
            actor="agent",
        )
        reval = revalidate_source_spans(durable, rt, sid, kind, max_span_chars=max_span_chars)

    chars = int(src.get("fulltext_chars" if kind == "fulltext" else "abstract_chars") or len(text))
    lines = int(src.get("fulltext_lines" if kind == "fulltext" else "abstract_lines") or 0)
    parts = [
        f"Stored {kind} for [{sid}] -> buffer {buf_id} ({chars:,} chars, {lines:,} lines, access={src['access_tier']})"
    ]
    if not changed:
        parts.append("unchanged content (SHA-256 matched)")
    if downgraded:
        parts.append(f"verification downgraded {prior_status} -> unverified")
    if reval.get("refreshed"):
        parts.append(f"re-validated spans: {', '.join(reval['refreshed'])}")
    if reval.get("stale"):
        parts.append(f"STALE spans (quotes cleared, re-attribute): {', '.join(reval['stale'])}")
    return {
        "mutated": True,
        "is_error": False,
        "result_text": " | ".join(parts),
        "written_blobs": {buf_id: text},
        "removed_buffers": [],
        "extra": {"source_id": sid, "kind": kind, "buffer_id": buf_id, "stale_spans": reval.get("stale") or []},
    }


def _protected_reason_for_source(durable: ScienceWorkbenchState, sid: str) -> str:
    src = durable.sources.get(sid) or {}
    reasons: list[str] = []
    vstat = str(src.get("verification_status") or "unverified")
    if vstat in {"verified", "partial", "verifying"}:
        reasons.append(vstat)
    span_cnt = sum(1 for sp in durable.spans.values() if sp.get("source_id") == sid)
    if span_cnt:
        reasons.append(f"{span_cnt} span(s)")
    note_cnt = sum(1 for n in durable.notes.values() if sid in (n.get("source_ids") or ()))
    if note_cnt:
        reasons.append(f"{note_cnt} note(s)")
    return ", ".join(reasons)


def _delete_single_source_inplace(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    sid: str,
) -> tuple[list[str], list[str]]:
    del durable.sources[sid]
    ft_buf = ref_fulltext_buffer_id(sid)
    abs_buf = ref_abstract_buffer_id(sid)
    rt.ref_texts.pop(ft_buf, None)
    rt.ref_texts.pop(abs_buf, None)
    removed_spans = [sp_id for sp_id, sp in list(durable.spans.items()) if sp.get("source_id") == sid]
    for sp_id in removed_spans:
        del durable.spans[sp_id]
        durable.span_buffers.pop(span_buffer_id(sp_id), None)
    for note in durable.notes.values():
        if sid in (note.get("source_ids") or ()):
            note["source_ids"] = [s for s in note["source_ids"] if s != sid]
    return removed_spans, [ft_buf, abs_buf]


def apply_remove_source(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
) -> dict[str, Any]:
    selected_ids, is_batch, unknown_ids, sel_err = _select_sources_for_op(durable, rt, args)
    if sel_err:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": sel_err,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    dry_run = bool(args.get("dry_run", False))
    force = bool(args.get("force", False))

    if not is_batch:
        sid = selected_ids[0]
        if dry_run:
            prot = _protected_reason_for_source(durable, sid)
            prot_note = f" [note: {prot}]" if prot else ""
            return {
                "mutated": False,
                "is_error": False,
                "result_text": f"DRY RUN: Would remove [{sid}] ({durable.sources[sid].get('title', '')}){prot_note}.",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {"source_id": sid, "dry_run": True},
            }
        removed_spans, removed_bufs = _delete_single_source_inplace(durable, rt, sid)
        if removed_spans:
            noun = "span" if len(removed_spans) == 1 else "spans"
            msg = f"Removed {sid} and {len(removed_spans)} attached {noun}."
        else:
            msg = f"Removed {sid}."
        return {
            "mutated": True,
            "is_error": False,
            "result_text": msg,
            "written_blobs": {},
            "removed_buffers": removed_bufs,
            "extra": {"source_id": sid, "removed_spans": removed_spans},
        }

    # Batch removal (source_ids or where)
    if not selected_ids:
        return {
            "mutated": False,
            "is_error": bool(unknown_ids),
            "result_text": (
                f"ERROR: Unknown source_id(s): {', '.join(unknown_ids[:10])}."
                if unknown_ids
                else "Matched 0 source(s); nothing removed."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"removed_ids": [], "unknown_ids": unknown_ids},
        }

    protected: list[tuple[str, str]] = []
    for sid in selected_ids:
        reason = _protected_reason_for_source(durable, sid)
        if reason:
            protected.append((sid, reason))

    if dry_run:
        preview = ", ".join(f"[{sid}]" for sid in selected_ids[:20])
        more = f" (+{len(selected_ids) - 20} more)" if len(selected_ids) > 20 else ""
        lines = [f"DRY RUN: Would remove {len(selected_ids)} source(s): {preview}{more}."]
        if protected:
            prot_preview = ", ".join(f"[{sid}] ({why})" for sid, why in protected[:10])
            prot_more = f" (+{len(protected) - 10} more)" if len(protected) > 10 else ""
            lines.append(
                f"Protected ({len(protected)} — requires force=True or narrower where): {prot_preview}{prot_more}."
            )
        if unknown_ids:
            lines.append(f"Ignored unknown source_id(s): {', '.join(unknown_ids[:10])}.")
        return {
            "mutated": False,
            "is_error": False,
            "result_text": "\n".join(lines),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {
                "matched_ids": selected_ids,
                "protected_ids": [sid for sid, _ in protected],
                "unknown_ids": unknown_ids,
                "dry_run": True,
            },
        }

    if protected and not force:
        prot_preview = ", ".join(f"[{sid}] ({why})" for sid, why in protected[:10])
        prot_more = f" (+{len(protected) - 10} more)" if len(protected) > 10 else ""
        return {
            "mutated": False,
            "is_error": True,
            "result_text": (
                f"ERROR: Refused batch removal because {len(protected)} of {len(selected_ids)} matched source(s) are "
                f"verified/partial/verifying or linked to spans/notes: {prot_preview}{prot_more}. "
                "Narrow your selector (e.g. add \"and verification_status == 'unverified'\") or pass force=True."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"matched_ids": selected_ids, "protected_ids": [sid for sid, _ in protected]},
        }

    all_removed_spans: list[str] = []
    all_removed_bufs: list[str] = []
    for sid in selected_ids:
        rem_spans, rem_bufs = _delete_single_source_inplace(durable, rt, sid)
        all_removed_spans.extend(rem_spans)
        all_removed_bufs.extend(rem_bufs)

    preview = ", ".join(f"[{sid}]" for sid in selected_ids[:15])
    more = f" (+{len(selected_ids) - 15} more)" if len(selected_ids) > 15 else ""
    span_note = f" and {len(all_removed_spans)} attached span(s)" if all_removed_spans else ""
    unk_note = f" Ignored unknown: {', '.join(unknown_ids[:10])}." if unknown_ids else ""
    return {
        "mutated": True,
        "is_error": False,
        "result_text": f"Removed {len(selected_ids)} source(s){span_note}: {preview}{more}.{unk_note}",
        "written_blobs": {},
        "removed_buffers": all_removed_bufs,
        "extra": {
            "removed_ids": selected_ids,
            "removed_spans": all_removed_spans,
            "unknown_ids": unknown_ids,
        },
    }


def _parse_strict_bool(value: Any, name: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a boolean (true or false).")


def _span_standalone_nudge(
    quote: str,
    line_start: int,
    line_end: int,
    *,
    expanded: bool = False,
    expand_requested: bool = False,
) -> str:
    """Nudge callers toward meaningful, standalone evidence passages rather than tiny sentence fragments."""
    trimmed = str(quote or "").strip()
    if not trimmed:
        return ""
    is_table_or_list = (
        trimmed.startswith(("|", "- ", "* "))
        or bool(re.match(r"^\d+\.\s", trimmed))
        or "\n|" in trimmed
        or trimmed.endswith("|")
    )
    starts_mid_sentence = bool(trimmed) and trimmed[0].islower() and not is_table_or_list
    ends_mid_sentence = (
        bool(trimmed)
        and not is_table_or_list
        and trimmed[-1] not in ".!?:;)]}\"'”’$*_|"
    )
    is_short = len(trimmed) < 240
    is_mid = len(trimmed) < 420 and (starts_mid_sentence or ends_mid_sentence)
    if (expanded or expand_requested) and not is_mid:
        return ""
    if is_short or is_mid:
        reason = "short" if is_short else "mid-sentence fragment"
        loc = f"L{line_start}" if line_start == line_end else f"L{line_start}-L{line_end}"
        tip = (
            "tip: use start_text/end_text to span surrounding paragraphs"
            if (expanded or expand_requested)
            else "tip: use start_text/end_text for multi-paragraph spans or pass expand_paragraphs=True"
        )
        return (
            f"\nNote: Captured span is {reason} ({len(trimmed)} chars, {loc}) and may lack standalone context "
            f"when a human browses the Spans panel — prefer capturing a complete paragraph, subsection, or "
            f"full table ({tip})."
        )
    return ""


def apply_attribute_span(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
    *,
    max_span_chars: int = 16_000,
) -> dict[str, Any]:
    source_id = str(args.get("source_id") or "").strip()
    claim = str(args.get("claim") or "").strip()
    location = str(args.get("location") or "").strip()

    if source_id not in durable.sources:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: Unknown source_id {source_id!r}. Call register_source first.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    if not claim:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": "ERROR: claim must be a non-empty string.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    mode = str(args.get("mode") or "regex_buffer")
    if mode == "exact_file":
        citation = args.get("citation") or {}
        citation_json = args.get("citation_json")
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
            f"{PurePath(file_path).name}:L{line_start}-L{line_end}"
            if file_path and line_start is not None
            else ""
        )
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
            return {
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: {exc}",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        sp_id = record["id"]
        buf_id = span_buffer_id(sp_id)
        return {
            "mutated": True,
            "is_error": False,
            "result_text": (
                f"Attributed [{sp_id}] -> [{source_id}] (exact file, {effective_loc}, "
                f"{len(quote_text)} chars, buffer={buf_id})"
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"span_id": sp_id, "source_id": source_id},
        }

    # Canonical tracked-buffer mode (literal quote, start_text/end_text, or start_regex/end_regex)
    quote_arg = str(args.get("quote") or "")
    start_text = str(args.get("start_text") or "")
    end_text = str(args.get("end_text") or "")
    start_regex = str(args.get("start_regex") or "")
    end_regex = str(args.get("end_regex") or "")
    try:
        expand_paragraphs = _parse_strict_bool(args.get("expand_paragraphs"), "expand_paragraphs")
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    raw_target = str(args.get("target_buffer") or "fulltext").strip()
    occurrence = args.get("occurrence")

    if not (quote_arg.strip() or start_text.strip() or end_text.strip() or start_regex or end_regex):
        return {
            "mutated": False,
            "is_error": True,
            "result_text": (
                "ERROR: Provide quote (exact passage), start_text + end_text (literal start/end phrases for long spans), "
                "or start_regex + end_regex targeting the source's tracked fulltext or abstract buffer "
                "(or path + prefix + suffix for an auxiliary local file)."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    try:
        target = validate_target_buffer(raw_target)
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    tracked_text = get_source_tracked_text(durable, rt, source_id, target)
    if not tracked_text or not tracked_text.strip():
        hint = f"Run verify_source({source_id!r}) or set_source_text({source_id!r}, kind={target!r}, ...) first."
        if target == "fulltext" and get_source_tracked_text(durable, rt, source_id, "abstract"):
            hint += " (Or pass target_buffer='abstract' if anchoring to the abstract.)"
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: [{source_id}] has no tracked {target} buffer yet. {hint}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    try:
        canon_start_re, canon_end_re, eff_occ, matched, expanded = resolve_attribute_span_anchors(
            tracked_text,
            quote=quote_arg,
            start_text=start_text,
            end_text=end_text,
            start_regex=start_regex,
            end_regex=end_regex,
            occurrence=occurrence,
            expand_paragraphs=expand_paragraphs,
            max_span_chars=max_span_chars,
        )
    except (SpanMatchError, ValueError) as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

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
            start_regex=canon_start_re,
            end_regex=canon_end_re,
            occurrence=eff_occ,
            buffer_sha256=matched["buffer_sha256"],
            char_start=matched["char_start"],
            char_end=matched["char_end"],
            line_start=matched["line_start"],
            line_end=matched["line_end"],
        )
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    sp_id = record["id"]
    buf_id = span_buffer_id(sp_id)
    ls, le = matched["line_start"], matched["line_end"]
    line_str = f"L{ls}" if ls == le else f"L{ls}-L{le}"
    quote_prev, _ = preview_text(matched["quote"], 180)
    exp_tag = ", paragraph-expanded" if expanded else ""
    nudge = _span_standalone_nudge(
        matched["quote"],
        ls,
        le,
        expanded=expanded,
        expand_requested=expand_paragraphs,
    )
    return {
        "mutated": True,
        "is_error": False,
        "result_text": (
            f"Attributed [{sp_id}] -> [{source_id}] ({target} {line_str}, "
            f"{len(matched['quote'])} chars{exp_tag}, buffer={buf_id})\n  \"{quote_prev}\"{nudge}"
        ),
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {"span_id": sp_id, "source_id": source_id},
    }


def apply_update_claim_status(
    durable: ScienceWorkbenchState,
    _rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
) -> dict[str, Any]:
    sp_id = str(args.get("span_id") or "").strip()
    record = durable.spans.get(sp_id)
    if record is None:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: Unknown span_id {sp_id!r}.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    try:
        clean_status = validate_claim_status(str(args.get("verification_status") or ""))
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }
    if record.get("match_status") == "stale" and clean_status == "supported":
        return {
            "mutated": False,
            "is_error": True,
            "result_text": (
                f"ERROR: [{sp_id}] is stale because its regex no longer matches the updated buffer. "
                "Re-attribute the claim with attribute_span against the updated buffer instead."
            ),
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    record["verification_status"] = clean_status
    verifier_notes = args.get("verifier_notes")
    if verifier_notes is not None and str(verifier_notes).strip():
        record["verifier_notes"] = str(verifier_notes).strip()

    return {
        "mutated": True,
        "is_error": False,
        "result_text": f"Updated [{sp_id}] -> {record['verification_status']} ([{record['source_id']}])",
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {"span_id": sp_id},
    }


def apply_add_research_note(
    durable: ScienceWorkbenchState,
    _rt: ScienceWorkbenchRuntime,
    args: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        record = create_note_record(
            durable,
            title=str(args.get("title") or ""),
            body=str(args.get("body") or ""),
            source_ids=args.get("source_ids"),
        )
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {},
        }

    nid = record["id"]
    linked = f" (linked: {', '.join(record['source_ids'])})" if record["source_ids"] else ""
    return {
        "mutated": True,
        "is_error": False,
        "result_text": f"Added [{nid}]{linked} (buffer: {note_buffer_id(nid)}).",
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {"note_id": nid},
    }


def apply_ingest_verification(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    payload: Mapping[str, Any],
    *,
    max_span_chars: int = 16_000,
) -> dict[str, Any]:
    """Commit verification worker results (or failures) into the CAS corpus."""
    sid = str(payload.get("source_id") or "").strip()
    job_id = str(payload.get("job_id") or "").strip()
    outcome = str(payload.get("outcome") or "complete").strip()
    src = durable.sources.get(sid)
    if src is None:
        return {
            "mutated": False,
            "is_error": False,
            "result_text": "",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"missing_source": True, "source_id": sid, "job_id": job_id},
        }

    if outcome == "failed":
        reason = str(payload.get("reason") or "Verification worker failed.").strip()
        new_status = str(payload.get("fallback_status") or "failed").strip()
        if new_status not in {"unverified", "partial", "unverifiable", "conflict", "failed"}:
            new_status = "failed"
        src["verification_status"] = new_status
        src["status"] = new_status
        src["verification_summary"] = reason
        append_verification_log(src, status=new_status, actor="science-verifier", reason=reason)
        return {
            "mutated": True,
            "is_error": False,
            "result_text": reason,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"source_id": sid, "job_id": job_id, "source": dict(src), "status": new_status},
        }

    raw_status = str(payload.get("verification_status") or "partial").strip().lower()
    if raw_status not in {"verified", "partial", "unverifiable", "conflict", "failed"}:
        raw_status = "partial"
    reason = str(payload.get("reason") or "").strip()
    sources_consulted = [str(u).strip() for u in (payload.get("sources_consulted") or []) if str(u).strip()]
    source_format = str(payload.get("source_format") or "").strip()
    content_matches = payload.get("content_matches_metadata")
    if content_matches is False and raw_status == "verified":
        raw_status = "conflict"
        reason = f"Content/metadata mismatch reported by verifier. {reason}".strip()
    if raw_status == "verified" and len(sources_consulted) < 2:
        raw_status = "partial"
        note = "Auto-downgraded from verified to partial: fewer than 2 independent sources reported."
        reason = f"{reason} ({note})" if reason else note

    allow_ingestion = raw_status in {"verified", "partial"} and content_matches is not False

    meta = payload.get("canonical_metadata")
    updated_meta: list[str] = []
    if isinstance(meta, Mapping) and allow_ingestion:
        for field_name in ("title", "authors", "venue", "doi", "url", "local_path"):
            val = meta.get(field_name)
            if isinstance(val, str) and val.strip():
                if field_name == "local_path" and is_ephemeral_temp_path(val):
                    continue
                if str(src.get(field_name) or "").strip() != val.strip():
                    src[field_name] = val.strip()
                    updated_meta.append(field_name)
        if meta.get("year") is not None and str(meta.get("year")).strip():
            try:
                yr = int(meta["year"])
                if src.get("year") != yr:
                    src["year"] = yr
                    updated_meta.append("year")
            except (TypeError, ValueError):
                pass
        if meta.get("citations") is not None and str(meta.get("citations")).strip():
            try:
                cites = int(meta["citations"])
                if src.get("citations") != cites:
                    src["citations"] = cites
                    updated_meta.append("citations")
            except (TypeError, ValueError):
                pass

    acquired_abs = str(payload.get("acquired_abstract") or "").strip() if allow_ingestion else ""
    acquired_full = str(payload.get("acquired_fulltext") or "") if allow_ingestion else ""
    fulltext_resolved_path = str(payload.get("fulltext_resolved_path") or "").strip() if allow_ingestion else ""
    fulltext_ingest_error = str(payload.get("fulltext_ingest_error") or "").strip()
    if fulltext_ingest_error:
        reason = f"{reason} (fulltext_path ingestion failed: {fulltext_ingest_error})".strip()

    written_blobs: dict[str, str] = {}
    stale_all: list[str] = []

    if acquired_abs:
        abs_buf, abs_changed = set_source_buffer_metadata(
            src, rt, kind="abstract", text=acquired_abs, source_format=source_format
        )
        written_blobs[abs_buf] = acquired_abs
        if abs_changed:
            reval = revalidate_source_spans(durable, rt, sid, "abstract", max_span_chars=max_span_chars)
            stale_all.extend(reval["stale"])

    if acquired_full and acquired_full.strip():
        ft_buf, ft_changed = set_source_buffer_metadata(
            src, rt, kind="fulltext", text=acquired_full, source_format=source_format or "text"
        )
        written_blobs[ft_buf] = acquired_full
        if fulltext_resolved_path and not is_ephemeral_temp_path(fulltext_resolved_path):
            src["local_path"] = fulltext_resolved_path
        if ft_changed:
            reval = revalidate_source_spans(durable, rt, sid, "fulltext", max_span_chars=max_span_chars)
            stale_all.extend(reval["stale"])

    src["verification_status"] = raw_status
    src["status"] = raw_status
    src["access_tier"] = compute_access_tier(src)
    src["verification_sources"] = sources_consulted
    src["verification_summary"] = reason
    append_verification_log(
        src,
        status=raw_status,
        actor="science-verifier",
        reason=reason or f"Verification finished ({raw_status})",
        changed_fields=updated_meta or None,
        sources_consulted=sources_consulted or None,
    )
    return {
        "mutated": True,
        "is_error": False,
        "result_text": "",
        "written_blobs": written_blobs,
        "removed_buffers": [],
        "extra": {
            "source_id": sid,
            "job_id": job_id,
            "source": dict(src),
            "updated_meta": updated_meta,
            "stale_spans": stale_all,
            "reason": reason,
            "status": raw_status,
        },
    }


def apply_append_reader_log(
    durable: ScienceWorkbenchState,
    _rt: ScienceWorkbenchRuntime,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    sid = str(payload.get("source_id") or "").strip()
    src = durable.sources.get(sid)
    if src is None:
        return {
            "mutated": False,
            "is_error": False,
            "result_text": "",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"missing_source": True},
        }
    status = str(payload.get("status") or "completed").strip() or "completed"
    child_sid = str(payload.get("child_session_id") or "")
    text_sha = str(payload.get("text_sha256") or "")
    if status == "completed":
        if child_sid:
            src["last_reader_session_id"] = child_sid
        if text_sha:
            src["last_reader_text_sha256"] = text_sha
        if payload.get("buffer_kind"):
            src["last_reader_buffer"] = str(payload.get("buffer_kind") or "fulltext")
    append_reader_log(
        src,
        job_id=str(payload.get("job_id") or ""),
        status=status,
        buffer_kind=str(payload.get("buffer_kind") or "fulltext"),
        question_count=int(payload.get("question_count") or 0),
        buffer_id=str(payload.get("buffer_id") or ""),
        summary=str(payload.get("summary") or ""),
        error=str(payload.get("error") or ""),
    )
    return {
        "mutated": True,
        "is_error": False,
        "result_text": "",
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {"source_id": sid},
    }


def apply_panel_mutation(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply a UI panel mutation (pin toggle, status cycle, delete source/span) via CAS."""
    action = str(payload.get("action") or "")
    target_ids = [str(x) for x in (payload.get("target_ids") or ()) if str(x)]
    removed_buffers: list[str] = []
    if action == "toggle_pin":
        toggled = 0
        last_sid = ""
        last_pinned = False
        for sid in target_ids:
            src = durable.sources.get(sid)
            if src is not None:
                src["pinned"] = not bool(src.get("pinned", False))
                last_sid = sid
                last_pinned = bool(src["pinned"])
                toggled += 1
        if toggled == 1:
            msg = f"{'Pinned' if last_pinned else 'Unpinned'} {last_sid}."
        elif toggled > 1:
            msg = f"Toggled pin on {toggled} sources."
        else:
            msg = "No sources selected."
        return {
            "mutated": toggled > 0,
            "is_error": False,
            "result_text": msg,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"toggled": toggled},
        }
    if action == "set_source_status":
        new_status = str(payload.get("status") or "unverified")
        actor = str(payload.get("actor") or "human")
        reason = str(payload.get("reason") or "Manual status override from workbench panel.")
        updated = 0
        for sid in target_ids:
            src = durable.sources.get(sid)
            if src is None:
                continue
            src["verification_status"] = new_status
            src["status"] = new_status
            append_verification_log(src, status=new_status, actor=actor, reason=reason)
            updated += 1
        return {
            "mutated": updated > 0,
            "is_error": False,
            "result_text": f"Set status -> {new_status} on {updated} source(s).",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"updated": updated, "status": new_status},
        }
    if action == "set_span_status":
        statuses = payload.get("statuses") if isinstance(payload.get("statuses"), Mapping) else {}
        updated = 0
        first_sp_id = ""
        first_status = ""
        for sp_id, new_status in statuses.items():
            sp = durable.spans.get(str(sp_id))
            st_str = str(new_status)
            if sp is not None and (st_str == "disputed" or sp.get("match_status") != "stale"):
                sp["verification_status"] = st_str
                if not first_sp_id:
                    first_sp_id = str(sp_id)
                    first_status = st_str
                updated += 1
        if updated == 1:
            res_text = f"{first_sp_id} -> {first_status}"
        elif updated > 1:
            res_text = f"Marked {updated} claim(s) -> {first_status}"
        else:
            res_text = "Updated 0 span(s)."
        return {
            "mutated": updated > 0,
            "is_error": False,
            "result_text": res_text,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"updated": updated},
        }
    if action == "batch_toggle_verified":
        actor = str(payload.get("actor") or "human").strip() or "human"
        reason = str(payload.get("reason") or "Manual batch status override from workbench panel.").strip()
        existing = [durable.sources[tid] for tid in target_ids if tid in durable.sources]
        if not existing:
            return {
                "mutated": False,
                "is_error": False,
                "result_text": "No sources selected.",
                "written_blobs": {},
                "removed_buffers": [],
                "extra": {"updated": 0},
            }
        all_verified = all(str(src.get("verification_status") or "") == "verified" for src in existing)
        new_status = "unverified" if all_verified else "verified"
        for src in existing:
            src["verification_status"] = new_status
            src["status"] = new_status
            append_verification_log(src, status=new_status, actor=actor, reason=reason)
        return {
            "mutated": True,
            "is_error": False,
            "result_text": f"Set {len(existing)} sources -> {new_status} (manual)",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"updated": len(existing), "status": new_status},
        }
    if action == "cycle_status":
        source_cycle = ("unverified", "verified", "partial", "unverifiable", "conflict")
        span_cycle = ("unverified", "supported", "disputed")
        actor = str(payload.get("actor") or "user").strip() or "user"
        custom_reason = str(payload.get("reason") or "").strip()
        updated_sources = 0
        updated_spans = 0
        skipped_stale = 0
        last_status = ""
        for tid in target_ids:
            src = durable.sources.get(tid)
            if src is not None:
                cur = str(src.get("verification_status") or "unverified")
                try:
                    nxt = source_cycle[(source_cycle.index(cur) + 1) % len(source_cycle)]
                except ValueError:
                    nxt = source_cycle[0]
                src["verification_status"] = nxt
                src["status"] = nxt
                reason_msg = custom_reason or f"Manual status override to {nxt}"
                append_verification_log(src, status=nxt, actor=actor, reason=reason_msg)
                updated_sources += 1
                last_status = nxt
                continue
            sp = durable.spans.get(tid)
            if sp is not None:
                if sp.get("match_status") == "stale":
                    skipped_stale += 1
                    continue
                cur = str(sp.get("verification_status") or "unverified")
                try:
                    nxt = span_cycle[(span_cycle.index(cur) + 1) % len(span_cycle)]
                except ValueError:
                    nxt = span_cycle[0]
                sp["verification_status"] = nxt
                if custom_reason:
                    sp["verifier_notes"] = custom_reason
                updated_spans += 1
                last_status = nxt
        total_updated = updated_sources + updated_spans
        if updated_sources and updated_spans:
            res_text = f"Set status -> {last_status} on {updated_sources} source(s) and {updated_spans} claim(s)."
        elif updated_sources:
            res_text = f"Set status -> {last_status} on {updated_sources} source(s)."
        elif updated_spans:
            res_text = f"Set claim status -> {last_status} on {updated_spans} claim(s)."
        elif skipped_stale:
            res_text = "Stale claim(s) cannot be cycled; re-attribute against updated source text first."
        else:
            res_text = "No sources or claims selected."
        return {
            "mutated": total_updated > 0,
            "is_error": False,
            "result_text": res_text,
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {
                "updated": total_updated,
                "updated_sources": updated_sources,
                "updated_spans": updated_spans,
                "skipped_stale": skipped_stale,
                "status": last_status,
            },
        }
    if action == "delete_sources":
        removed = 0
        for sid in target_ids:
            if sid in durable.sources:
                res = apply_remove_source(durable, rt, {"source_id": sid})
                if res["mutated"]:
                    removed += 1
                    removed_buffers.extend(res["removed_buffers"])
        return {
            "mutated": removed > 0,
            "is_error": False,
            "result_text": f"Removed {removed} source(s)." if removed else "No matching sources.",
            "written_blobs": {},
            "removed_buffers": removed_buffers,
            "extra": {"removed": removed},
        }
    if action == "delete_spans":
        removed = 0
        for sp_id in target_ids:
            if sp_id in durable.spans:
                del durable.spans[sp_id]
                durable.span_buffers.pop(span_buffer_id(sp_id), None)
                removed += 1
        return {
            "mutated": removed > 0,
            "is_error": False,
            "result_text": f"Removed {removed} span(s)." if removed else "No matching spans.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"removed": removed},
        }
    return {
        "mutated": False,
        "is_error": True,
        "result_text": f"ERROR: Unknown panel mutation {action!r}.",
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {},
    }


def apply_import_manifest_cas(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    *,
    manifest: Mapping[str, Any],
    blobs_by_rel: Mapping[str, str],
    source_corpus_key: str,
    mode: str = "merge",
    max_span_chars: int = 16_000,
) -> dict[str, Any]:
    """Merge or replace ``durable`` from an imported manifest and blobs inside CAS."""
    in_sources = manifest.get("sources") if isinstance(manifest.get("sources"), Mapping) else {}
    in_spans = manifest.get("spans") if isinstance(manifest.get("spans"), Mapping) else {}
    in_notes = manifest.get("notes") if isinstance(manifest.get("notes"), Mapping) else {}

    removed_buffers: list[str] = []
    if mode == "replace":
        removed_buffers = list(rt.ref_texts.keys())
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
    written_blobs: dict[str, str] = {}

    for old_sid, raw_src in in_sources.items():
        if not isinstance(raw_src, Mapping):
            continue
        src_copy = dict(raw_src)
        normalize_source_record_inplace(src_copy)
        existing = find_duplicate_source(
            durable,
            title=str(src_copy.get("title") or ""),
            doi=str(src_copy.get("doi") or ""),
        )
        if existing is not None and mode == "merge":
            sid_map[str(old_sid)] = str(existing["id"])
            skipped_sources += 1
            continue

        if str(old_sid) not in durable.sources:
            new_sid = str(old_sid)
            m = re.match(r"^src_(\d+)$", new_sid)
            if m:
                durable.next_source_num = max(durable.next_source_num, int(m.group(1)) + 1)
        else:
            new_sid = allocate_source_id(durable)

        src_copy["id"] = new_sid
        src_copy["last_reader_session_id"] = ""
        src_copy["last_reader_text_sha256"] = ""
        src_copy["reader_log"] = []
        durable.sources[new_sid] = src_copy
        sid_map[str(old_sid)] = new_sid
        added_sources += 1

        ft_rel = str(src_copy.get("fulltext_blob_rel") or "")
        if ft_rel and ft_rel in blobs_by_rel:
            ft_buf = ref_fulltext_buffer_id(new_sid)
            rt.ref_texts[ft_buf] = blobs_by_rel[ft_rel]
            written_blobs[ft_buf] = blobs_by_rel[ft_rel]
            hydrated_full += 1
        abs_rel = str(src_copy.get("abstract_blob_rel") or "")
        if abs_rel and abs_rel in blobs_by_rel:
            abs_buf = ref_abstract_buffer_id(new_sid)
            rt.ref_texts[abs_buf] = blobs_by_rel[abs_rel]
            written_blobs[abs_buf] = blobs_by_rel[abs_rel]
        elif str(src_copy.get("abstract") or "").strip():
            abs_buf = ref_abstract_buffer_id(new_sid)
            rt.ref_texts[abs_buf] = str(src_copy["abstract"])
            written_blobs[abs_buf] = str(src_copy["abstract"])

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

    stale_imported: list[str] = []
    for mapped_sid in set(sid_map.values()):
        for buf_kind in ("fulltext", "abstract"):
            reval = revalidate_source_spans(durable, rt, mapped_sid, buf_kind, max_span_chars=max_span_chars)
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
        nt_copy["source_ids"] = [sid_map[s] for s in (nt_copy.get("source_ids") or ()) if s in sid_map]
        if nt_copy.get("body"):
            nt_copy["body"] = _rewrite_remapped(str(nt_copy["body"]))
        durable.notes[new_nid] = nt_copy
        existing_note_titles.add(nt_copy.get("title"))
        added_notes += 1

    active_key = durable.corpus_key or source_corpus_key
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
    return {
        "mutated": True,
        "is_error": False,
        "result_text": " | ".join(parts),
        "written_blobs": written_blobs,
        "removed_buffers": removed_buffers,
        "extra": {"added_sources": added_sources, "added_spans": added_spans, "added_notes": added_notes},
    }


_STRUCTURED_NOTES_ARXIV_RE = re.compile(
    r"(?:^|\|\s*)arXiv:\s*([a-z\-]+(?:\.[a-z\-]+)?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?(?:\s*\||$)",
    re.IGNORECASE,
)


def _extract_structured_notes_arxiv(notes: str) -> str:
    m = _STRUCTURED_NOTES_ARXIV_RE.search(str(notes or "").strip())
    return m.group(1).lower() if m else ""


def _find_duplicate_source_conservative(
    durable: ScienceWorkbenchState,
    *,
    title: str,
    doi: str,
    arxiv_id: str = "",
) -> dict[str, Any] | None:
    """Conservative duplicate match: normalized DOI -> base arXiv ID -> title with numeral veto."""
    ndoi = normalize_doi(doi)
    narxiv = extract_arxiv_id(arxiv_id) or extract_arxiv_id(ndoi)
    for src in durable.sources.values():
        existing_doi = normalize_doi(str(src.get("doi") or ""))
        if ndoi and existing_doi and ndoi == existing_doi:
            return src
        existing_arxiv = (
            extract_arxiv_id(existing_doi)
            or extract_arxiv_id(str(src.get("url") or ""))
            or extract_arxiv_id(str(src.get("venue") or ""))
            or _extract_structured_notes_arxiv(str(src.get("notes") or ""))
        )
        if narxiv and existing_arxiv and narxiv == existing_arxiv:
            return src
        existing_title = str(src.get("title") or "")
        if title and existing_title and titles_match_conservatively(title, existing_title):
            return src
    return None


def apply_batch_ingest_sources(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically ingest normalized database records as ``unverified`` sources.

    Existing duplicates are never overwritten or downgraded; non-substantive tags
    and missing citation counts are merged cleanly.
    """
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    extra_tags = normalize_tags(payload.get("tags"))
    ingest_enabled = bool(payload.get("ingest", True))

    ingested_ids: list[str] = []
    existing_ids: list[str] = []
    abstracts_added = 0
    written_blobs: dict[str, str] = {}
    mutated = False
    summary_rows: list[dict[str, Any]] = []

    for raw in candidates:
        if not isinstance(raw, Mapping):
            continue
        title = str(raw.get("title") or "").strip()
        if not title:
            continue
        doi = normalize_doi(str(raw.get("doi") or ""))
        arxiv_id = extract_arxiv_id(str(raw.get("arxiv_id") or "")) or extract_arxiv_id(doi) or extract_arxiv_id(str(raw.get("url") or ""))
        rec_tags = normalize_tags([*(raw.get("tags") or ()), *extra_tags])
        abstract_text = str(raw.get("abstract") or "").strip()
        citations_val = raw.get("citations")
        if isinstance(citations_val, bool):
            citations_val = None
        elif citations_val is not None:
            try:
                citations_val = int(citations_val)
            except (TypeError, ValueError):
                citations_val = None

        year_val = raw.get("year")
        if isinstance(year_val, bool):
            year_val = None
        elif year_val is not None:
            try:
                year_val = int(year_val)
            except (TypeError, ValueError):
                year_val = None

        retrieval_fields: dict[str, Any] = {}
        for rk in ("seed_overlap", "corpus_links", "shared_refs", "corpus_affinity"):
            rv = raw.get(rk)
            if rv is None or isinstance(rv, bool):
                continue
            if rk == "corpus_affinity":
                if isinstance(rv, (int, float)) and rv == rv and abs(float(rv)) != float("inf"):
                    retrieval_fields[rk] = round(float(rv), 3)
            elif isinstance(rv, int) and rv > 0:
                retrieval_fields[rk] = rv

        display_rank_fields: dict[str, Any] = {}
        if raw.get("rrf_score") is not None:
            display_rank_fields["rrf_score"] = raw["rrf_score"]
        if isinstance(raw.get("rrf_parts"), Mapping) and raw["rrf_parts"]:
            display_rank_fields["rrf_parts"] = dict(raw["rrf_parts"])

        dup = _find_duplicate_source_conservative(
            durable, title=title, doi=doi, arxiv_id=arxiv_id
        )
        if dup is not None:
            sid = str(dup["id"])
            if sid not in existing_ids:
                existing_ids.append(sid)
            if ingest_enabled:
                # Non-substantive enrichment only (never downgrades verification_status).
                merged_tags = normalize_tags([*(dup.get("tags") or ()), *rec_tags])
                if merged_tags != list(dup.get("tags") or ()):
                    dup["tags"] = merged_tags
                    mutated = True
                if dup.get("citations") is None and citations_val is not None:
                    dup["citations"] = citations_val
                    mutated = True
                # Avoid polluting positive-pool verified/pinned sources with self-retrieval noise,
                # and merge counts monotonically (max) without letting no-abstract hits overwrite affinity.
                if retrieval_fields and classify_corpus_polarity(dup) != "positive":
                    existing_f = dup.get("fields") if isinstance(dup.get("fields"), Mapping) else {}
                    safe_updates: dict[str, Any] = {}
                    for rk in ("seed_overlap", "corpus_links", "shared_refs"):
                        if rk in retrieval_fields:
                            prev = existing_f.get(rk)
                            prev_int = prev if isinstance(prev, int) and not isinstance(prev, bool) else 0
                            if retrieval_fields[rk] > prev_int:
                                safe_updates[rk] = retrieval_fields[rk]
                    if "corpus_affinity" in retrieval_fields:
                        if abstract_text or "corpus_affinity" not in existing_f:
                            safe_updates["corpus_affinity"] = retrieval_fields["corpus_affinity"]
                    if safe_updates and merge_source_fields(dup, safe_updates):
                        mutated = True
            vstat = str(dup.get("verification_status") or "unverified")
            polarity = classify_corpus_polarity(dup)
            if polarity == "negative":
                corpus_label = "excluded"
            elif vstat == "verified":
                corpus_label = "verified"
            else:
                corpus_label = "existing"
            summary_rows.append(
                {
                    "source_id": sid,
                    "status": "existing",
                    "corpus_label": corpus_label,
                    "verification_status": vstat,
                    "access_tier": str(dup.get("access_tier") or "none"),
                    "year": dup.get("year"),
                    "citations": dup.get("citations"),
                    "has_abstract": bool(dup.get("abstract_sha256") or str(dup.get("abstract") or "").strip()),
                    "title": str(dup.get("title") or title),
                    "doi": str(dup.get("doi") or doi),
                    "venue": str(dup.get("venue") or ""),
                    "url": str(dup.get("url") or ""),
                    "providers": list(raw.get("providers") or ()),
                    **retrieval_fields,
                    **display_rank_fields,
                }
            )
            continue

        if not ingest_enabled:
            summary_rows.append(
                {
                    "source_id": "",
                    "status": "not_ingested",
                    "verification_status": "unverified",
                    "access_tier": "abstract_only" if abstract_text else "none",
                    "year": year_val,
                    "citations": citations_val,
                    "has_abstract": bool(abstract_text),
                    "title": title,
                    "doi": doi,
                    "venue": str(raw.get("venue") or ""),
                    "url": str(raw.get("url") or ""),
                    "providers": list(raw.get("providers") or ()),
                    **retrieval_fields,
                    **display_rank_fields,
                }
            )
            continue

        src = create_source_record(
            durable,
            title=title,
            authors=str(raw.get("authors") or ""),
            year=year_val,
            venue=str(raw.get("venue") or ""),
            doi=doi,
            url=str(raw.get("url") or ""),
            abstract=abstract_text,
            citations=citations_val,
            tags=rec_tags,
            notes=str(raw.get("notes") or ""),
        )
        sid = str(src["id"])
        if retrieval_fields:
            merge_source_fields(src, retrieval_fields)
        durable.sources[sid] = src
        if abstract_text:
            abs_buf, _ = set_source_buffer_metadata(src, rt, kind="abstract", text=abstract_text)
            written_blobs[abs_buf] = abstract_text
            abstracts_added += 1
        src["access_tier"] = compute_access_tier(src)
        ingested_ids.append(sid)
        mutated = True
        summary_rows.append(
            {
                "source_id": sid,
                "status": "new",
                "verification_status": "unverified",
                "access_tier": str(src.get("access_tier") or "none"),
                "year": year_val,
                "citations": citations_val,
                "has_abstract": bool(abstract_text),
                "title": title,
                "doi": doi,
                "venue": str(src.get("venue") or ""),
                "url": str(src.get("url") or ""),
                "providers": list(raw.get("providers") or ()),
                **retrieval_fields,
                **display_rank_fields,
            }
        )

    return {
        "mutated": mutated,
        "is_error": False,
        "result_text": (
            f"Ingested {len(ingested_ids)} new unverified source(s) "
            f"({abstracts_added} with abstracts), {len(existing_ids)} already in corpus."
        ),
        "written_blobs": written_blobs,
        "removed_buffers": [],
        "extra": {
            "ingested_ids": ingested_ids,
            "existing_ids": existing_ids,
            "abstracts_added": abstracts_added,
            "rows": summary_rows,
            "search_meta": dict(payload.get("search_meta") or {}),
            "warnings": list(payload.get("warnings") or ()),
        },
    }


def apply_batch_tag_sources(
    durable: ScienceWorkbenchState,
    rt: ScienceWorkbenchRuntime,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically persist scan ``fields`` and/or add non-substantive tags without downgrading verification."""
    del rt
    source_ids = [str(s).strip() for s in (payload.get("source_ids") or ()) if str(s or "").strip()]
    add_tags = normalize_tags(payload.get("add_tags"))
    fields_by_source = payload.get("fields_by_source")
    try:
        field_prefix = validate_field_prefix(str(payload.get("field_prefix") or ""))
    except ValueError as exc:
        return {
            "mutated": False,
            "is_error": True,
            "result_text": f"ERROR: {exc}",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"tagged_ids": [], "fields_saved_ids": []},
        }
    has_fields = isinstance(fields_by_source, Mapping) and bool(fields_by_source)

    if not add_tags and not has_fields:
        return {
            "mutated": False,
            "is_error": False,
            "result_text": "No tags or scan fields specified.",
            "written_blobs": {},
            "removed_buffers": [],
            "extra": {"tagged_ids": [], "fields_saved_ids": []},
        }

    tagged_ids: list[str] = []
    fields_saved_ids: list[str] = []
    mutated = False

    if add_tags:
        for sid in source_ids:
            src = durable.sources.get(sid)
            if not isinstance(src, dict):
                continue
            merged = normalize_tags([*(src.get("tags") or ()), *add_tags])
            if merged != list(src.get("tags") or ()):
                src["tags"] = merged
                mutated = True
            tagged_ids.append(sid)

    if has_fields:
        for raw_sid, fmap in fields_by_source.items():
            sid = str(raw_sid).strip()
            src = durable.sources.get(sid)
            if not isinstance(src, dict) or not isinstance(fmap, Mapping) or not fmap:
                continue
            if merge_source_fields(src, fmap, prefix=field_prefix):
                mutated = True
            fields_saved_ids.append(sid)

    parts: list[str] = []
    if fields_saved_ids:
        parts.append(f"Saved structured fields on {len(fields_saved_ids)} source(s)")
    if tagged_ids and add_tags:
        parts.append(f"tagged {len(tagged_ids)} source(s) with {', '.join(add_tags)}")
    return {
        "mutated": mutated,
        "is_error": False,
        "result_text": ("; ".join(parts) + ".") if parts else "No matching sources updated.",
        "written_blobs": {},
        "removed_buffers": [],
        "extra": {
            "tagged_ids": tagged_ids,
            "tags": add_tags,
            "fields_saved_ids": fields_saved_ids,
        },
    }
