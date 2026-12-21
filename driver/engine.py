"""Core standalone effect engine for the Science Workbench IPC driver.

Dispatches all 9 custom ``science.corpus.*`` effects against the decoupled
``science_workbench_lib`` CAS, database, query, span, config, transcript,
binding, and verifier-pool modules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
import threading
from typing import Any

from driver.queries import (
    format_db_search_completion,
    run_detail_snapshot,
    run_export_bibtex,
    run_export_corpus_inspector,
    run_format_scan_results,
    run_get_source,
    run_get_source_for_reader,
    run_list_sources,
    run_panel_snapshot,
    run_plan_scan,
    run_search_corpus,
    run_validate_scan_output,
    select_initial_detail_source_ids,
)
from science_workbench_lib._compat import (
    atomic_write_json,
    file_lock,
    resolve_project_name,
    resolve_state_root,
)
from science_workbench_lib.cas_ops import durable_from_manifest, manifest_from_durable
from science_workbench_lib.citation_renderer import expand_science_citations
from science_workbench_lib.config import (
    ScienceWorkbenchConfig,
    format_local_tools_guidance,
    materialize_and_load_config,
)
from science_workbench_lib.corpus_driver import (
    CorpusCasMutateRequest,
    CorpusCasSyncRequest,
    ListCorporaRequest,
    LoadScienceConfigRequest,
    ReadParentTranscriptRequest,
    ResolveScienceBindingRequest,
    SaveCorpusManifestRequest,
    SaveScienceConfigRequest,
    VerifierPoolRequest,
    WriteParentTranscriptRequest,
    WriteScienceBindingRequest,
    _hydrate_all_blobs_unlocked,
    _load_manifest_unlocked,
    _persist_written_blobs_unlocked,
    _read_blob,
    _run_cas_mutate,
    _run_cas_sync,
    _run_list_corpora,
    _run_load_config,
    _run_read_parent_transcript,
    _run_resolve_binding,
    _run_save_config,
    _run_save_manifest,
    _run_verifier_pool,
    _run_write_binding,
    _run_write_parent_transcript,
    corpus_dir,
)
from science_workbench_lib.databases import HttpGetFn, default_http_get
from science_workbench_lib.span_driver import _clip_worker
from science_workbench_lib.state import (
    ScienceWorkbenchRuntime,
    ScienceWorkbenchState,
    count_lines,
    populate_demo_dataset,
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
    render_virtual_buffer,
    sha256_text,
    utc_now_iso,
    workbench_stats,
)

EFFECT_CAS_SYNC = "science.corpus.cas_sync"
EFFECT_CAS_MUTATE = "science.corpus.cas_mutate"
EFFECT_QUERY = "science.corpus.query"
EFFECT_DB_SEARCH = "science.corpus.db_search"
EFFECT_VERIFIER_POOL = "science.corpus.verifier_pool"
EFFECT_BINDING = "science.corpus.binding"
EFFECT_TRANSCRIPT = "science.corpus.transcript"
EFFECT_CONFIG = "science.corpus.config"
EFFECT_CLIP_SPAN = "science.corpus.clip_span"

ALL_EFFECTS: tuple[str, ...] = (
    EFFECT_CAS_SYNC,
    EFFECT_CAS_MUTATE,
    EFFECT_QUERY,
    EFFECT_DB_SEARCH,
    EFFECT_VERIFIER_POOL,
    EFFECT_BINDING,
    EFFECT_TRANSCRIPT,
    EFFECT_CONFIG,
    EFFECT_CLIP_SPAN,
)

HTTP_EFFECTS: frozenset[str] = frozenset({EFFECT_DB_SEARCH})

ProgressFn = Callable[[dict[str, Any]], None]


class OperationCancelled(Exception):
    """Raised cooperatively when ``driver/cancel`` cancels an active operation."""


def _eff_state_root(req: Mapping[str, Any]) -> str:
    raw = str(req.get("state_root") or "").strip()
    return raw if raw else str(resolve_state_root(None))


def _eff_project(req: Mapping[str, Any]) -> str:
    return resolve_project_name(str(req.get("project_name") or req.get("project") or ""))


def _eff_config_dir(req: Mapping[str, Any]) -> str:
    raw = str(req.get("config_dir") or "").strip()
    if raw:
        return raw
    if str(req.get("state_root") or "").strip():
        return ""
    return str(os.environ.get("AZO_PLUGIN_CONFIG_DIR") or "").strip()


def _eff_corpus_key(req: Mapping[str, Any]) -> str:
    raw = str(req.get("corpus_key") or "").strip()
    return raw or "default"


def _summary_from_manifest(
    manifest: Mapping[str, Any] | None,
    *,
    corpus_key: str,
    cas_version: int,
) -> dict[str, Any]:
    durable, _, _ = durable_from_manifest(
        manifest,
        corpus_key=corpus_key,
        blobs_by_buf=None,
        populate_inline_abstracts=False,
    )
    return {
        "corpus_key": str(durable.corpus_key or corpus_key),
        "cas_version": int(cas_version or 0),
        "stats": workbench_stats(durable),
        "source_ids": list(durable.sources.keys()),
        "span_ids": list(durable.spans.keys()),
        "note_ids": list(durable.notes.keys()),
    }


def _load_corpus_for_read(
    *,
    state_root: str,
    project_name: str,
    corpus_key: str,
    hydrate: str = "none",  # "none" | "abstracts" | "all" | "single:<sid>"
) -> tuple[ScienceWorkbenchState, ScienceWorkbenchRuntime, int, dict[str, Any] | None]:
    """Load a consistent corpus snapshot under ``.corpus.lock`` with selective blob hydration."""
    cdir = corpus_dir(state_root or None, project_name, corpus_key)
    if not cdir.is_dir():
        return ScienceWorkbenchState(corpus_key=corpus_key), ScienceWorkbenchRuntime(), 0, None

    with file_lock(cdir / ".corpus.lock"):
        manifest = _load_manifest_unlocked(cdir)
        if manifest is None:
            return ScienceWorkbenchState(corpus_key=corpus_key), ScienceWorkbenchRuntime(), 0, None
        cas_version = max(1, int(manifest.get("cas_version") or 1))
        blobs: dict[str, str] = {}
        sources = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}

        if hydrate == "all":
            blobs = _hydrate_all_blobs_unlocked(cdir, manifest)
        elif hydrate == "abstracts":
            for sid, src in sources.items():
                if not isinstance(src, dict):
                    continue
                abs_rel = str(src.get("abstract_blob_rel") or "").strip()
                if abs_rel:
                    txt = _read_blob(cdir, abs_rel)
                    if txt is not None:
                        blobs[ref_abstract_buffer_id(sid)] = txt
        elif hydrate.startswith("single:"):
            target_sid = hydrate[len("single:") :]
            src = sources.get(target_sid)
            if isinstance(src, dict):
                for kind, fn in (("fulltext", ref_fulltext_buffer_id), ("abstract", ref_abstract_buffer_id)):
                    rel = str(src.get(f"{kind}_blob_rel") or "").strip()
                    if rel:
                        txt = _read_blob(cdir, rel)
                        if txt is not None:
                            blobs[fn(target_sid)] = txt

    durable, rt, ver = durable_from_manifest(
        manifest,
        corpus_key=corpus_key,
        blobs_by_buf=blobs,
        populate_inline_abstracts=True,
    )
    return durable, rt, max(ver, cas_version), manifest


def _hydrate_selected_abstracts_for_panel(
    state_root: str,
    project_name: str,
    corpus_key: str,
    durable: ScienceWorkbenchState,
    selected_ids: list[str] | None,
) -> None:
    """Populate inline abstracts from CAS blobs ONLY for the few initially hydrated sources."""
    sids = select_initial_detail_source_ids(durable, selected_ids=selected_ids)
    missing = [
        sid
        for sid in sids
        if sid in durable.sources
        and not str(durable.sources[sid].get("abstract") or "").strip()
        and str(durable.sources[sid].get("abstract_blob_rel") or "").strip()
    ]
    if not missing:
        return
    cdir = corpus_dir(state_root or None, project_name, corpus_key)
    if not cdir.is_dir():
        return
    with file_lock(cdir / ".corpus.lock"):
        for sid in missing:
            rel = str(durable.sources[sid].get("abstract_blob_rel") or "").strip()
            if rel:
                txt = _read_blob(cdir, rel)
                if txt is not None:
                    durable.sources[sid]["abstract"] = txt


def _build_panel_snapshot_for_req(
    *,
    state_root: str,
    project_name: str,
    corpus_key: str,
    durable: ScienceWorkbenchState,
    req: Mapping[str, Any],
) -> dict[str, Any]:
    args = req.get("args") if isinstance(req.get("args"), Mapping) else {}
    raw_sel = req.get("selected_ids") or args.get("selected_ids")
    sel_ids = [str(x) for x in raw_sel] if isinstance(raw_sel, list) else None
    include_bib = bool(req.get("include_bibtex_doc") or args.get("include_bibtex_doc", False))
    _hydrate_selected_abstracts_for_panel(state_root, project_name, corpus_key, durable, sel_ids)
    return run_panel_snapshot(
        durable,
        corpus_key=corpus_key,
        selected_ids=sel_ids,
        include_bibtex_doc=include_bib,
    )


def _load_cfg_for_req(req: Mapping[str, Any]) -> ScienceWorkbenchConfig:
    if isinstance(req.get("config"), Mapping):
        return ScienceWorkbenchConfig.from_dict(req["config"])
    cfg, _, _, _ = materialize_and_load_config(
        req.get("state_root") or None,
        config_dir=_eff_config_dir(req) or None,
    )
    return cfg


# ---------------------------------------------------------------------------
# Individual Effect Handlers
# ---------------------------------------------------------------------------


def handle_config(req: Mapping[str, Any]) -> dict[str, Any]:
    action = str(req.get("action") or "load").strip().lower()
    state_root = str(req.get("state_root") or "").strip()
    config_dir = _eff_config_dir(req)
    if action == "load":
        res = _run_load_config(LoadScienceConfigRequest(state_root=state_root, config_dir=config_dir))
        cfg = ScienceWorkbenchConfig.from_dict(res.get("config"))
        res["local_tools_guidance"] = format_local_tools_guidance(cfg, config_path=str(res.get("path") or ""))
        return res
    if action == "save":
        raw_cfg = req.get("config")
        if not isinstance(raw_cfg, Mapping):
            return {"status": "error", "is_error": True, "error": "config save requires a 'config' object."}
        res = _run_save_config(
            SaveScienceConfigRequest(state_root=state_root, config_dir=config_dir, config=dict(raw_cfg))
        )
        cfg = ScienceWorkbenchConfig.from_dict(res.get("config"))
        res["local_tools_guidance"] = format_local_tools_guidance(cfg, config_path=str(res.get("path") or ""))
        return res
    raise ValueError(f"Unknown science.corpus.config action: {action!r} (expected 'load' or 'save').")


def handle_binding(req: Mapping[str, Any]) -> dict[str, Any]:
    action = str(req.get("action") or "resolve").strip().lower()
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    root_session_id = str(req.get("root_session_id") or "").strip()
    if action == "write":
        corpus_key = _eff_corpus_key(req)
        mode = str(req.get("mode") or "science").strip() or "science"
        return _run_write_binding(
            WriteScienceBindingRequest(
                state_root=state_root,
                project_name=project_name,
                root_session_id=root_session_id,
                corpus_key=corpus_key,
                mode=mode,
            )
        )
    if action == "resolve":
        res = _run_resolve_binding(
            ResolveScienceBindingRequest(
                state_root=state_root,
                project_name=project_name,
                root_session_id=root_session_id,
                config_dir=_eff_config_dir(req),
            )
        )
        include_manifest = bool(req.get("include_manifest", False))
        include_blobs = bool(req.get("include_blobs", False))
        if res.get("bound"):
            res["summary"] = _summary_from_manifest(
                res.get("manifest"),
                corpus_key=str(res.get("corpus_key") or ""),
                cas_version=int(res.get("cas_version") or 0),
            )
            if not include_manifest:
                res["manifest"] = None
            if not include_blobs:
                res["blobs"] = {}
        return res
    raise ValueError(f"Unknown science.corpus.binding action: {action!r} (expected 'write' or 'resolve').")


def handle_transcript(req: Mapping[str, Any]) -> dict[str, Any]:
    action = str(req.get("action") or "read").strip().lower()
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    if action == "write":
        return _run_write_parent_transcript(
            WriteParentTranscriptRequest(
                state_root=state_root,
                project_name=project_name,
                session_id=str(req.get("session_id") or "").strip(),
                text=str(req.get("text") or ""),
                seq=int(req.get("seq") or 0),
            )
        )
    if action == "read":
        return _run_read_parent_transcript(
            ReadParentTranscriptRequest(
                state_root=state_root,
                project_name=project_name,
                parent_session_id=str(req.get("parent_session_id") or req.get("session_id") or "").strip(),
                root_session_id=str(req.get("root_session_id") or "").strip(),
            )
        )
    raise ValueError(f"Unknown science.corpus.transcript action: {action!r} (expected 'write' or 'read').")


def handle_clip_span(req: Mapping[str, Any]) -> dict[str, Any]:
    return _clip_worker(
        path=str(req.get("path") or ""),
        prefix=str(req.get("prefix") or ""),
        suffix=str(req.get("suffix") or ""),
        cwd=str(req.get("cwd") or ""),
    )


def handle_cas_sync(req: Mapping[str, Any]) -> dict[str, Any]:
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    corpus_key = _eff_corpus_key(req)
    known_version = int(req.get("known_version") or 0)
    known_blob_shas = dict(req.get("known_blob_shas") or {})
    include_manifest = bool(req.get("include_manifest", True))
    include_blobs = bool(req.get("include_blobs", True))
    include_panel_snapshot = bool(req.get("include_panel_snapshot", False))
    render_buffers = [str(b).strip() for b in (req.get("render_buffers") or ()) if str(b or "").strip()]

    sync_res = _run_cas_sync(
        CorpusCasSyncRequest(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            known_version=known_version,
            known_blob_shas=known_blob_shas,
            seed_manifest=req.get("seed_manifest"),
            seed_blobs=dict(req.get("seed_blobs") or {}),
            mirror_transcript_session_id=str(req.get("mirror_transcript_session_id") or ""),
            mirror_transcript_text=str(req.get("mirror_transcript_text") or ""),
        )
    )

    manifest = sync_res.get("manifest")
    cas_version = int(sync_res.get("cas_version") or 0)
    durable: ScienceWorkbenchState | None = None
    rt: ScienceWorkbenchRuntime | None = None

    need_durable = include_panel_snapshot or bool(render_buffers) or bool(sync_res.get("exists"))
    if need_durable:
        if manifest is not None and not render_buffers:
            durable, rt, _ = durable_from_manifest(
                manifest,
                corpus_key=corpus_key,
                blobs_by_buf=sync_res.get("blobs") or {},
                populate_inline_abstracts=True,
            )
        elif sync_res.get("exists"):
            hydrate_mode = "all" if any(b.startswith("ref_") for b in render_buffers) else "none"
            durable, rt, cas_version, loaded_m = _load_corpus_for_read(
                state_root=state_root,
                project_name=project_name,
                corpus_key=corpus_key,
                hydrate=hydrate_mode,
            )
            if manifest is None:
                manifest = loaded_m
        else:
            durable = ScienceWorkbenchState(corpus_key=corpus_key)
            rt = ScienceWorkbenchRuntime()

    summary = (
        {
            "corpus_key": str(durable.corpus_key or corpus_key),
            "cas_version": cas_version,
            "stats": workbench_stats(durable),
            "source_ids": list(durable.sources.keys()),
            "span_ids": list(durable.spans.keys()),
            "note_ids": list(durable.notes.keys()),
        }
        if durable is not None
        else _summary_from_manifest(None, corpus_key=corpus_key, cas_version=0)
    )

    out: dict[str, Any] = {
        "status": "complete",
        "exists": bool(sync_res.get("exists", False)),
        "unchanged": bool(sync_res.get("unchanged", True)),
        "corpus_key": corpus_key,
        "cas_version": cas_version,
        "summary": summary,
        "removed_buffers": list(sync_res.get("removed_buffers") or ()),
    }
    if include_manifest and not sync_res.get("unchanged"):
        out["manifest"] = sync_res.get("manifest")
    if include_blobs and not sync_res.get("unchanged"):
        out["blobs"] = sync_res.get("blobs") or {}
    if render_buffers and durable is not None and rt is not None:
        out["rendered_buffers"] = {
            bid: render_virtual_buffer(durable, rt, bid, corpus_key=corpus_key)
            for bid in render_buffers
        }
    if include_panel_snapshot and durable is not None:
        out["panel_snapshot"] = _build_panel_snapshot_for_req(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            durable=durable,
            req=req,
        )
    return out


def _run_save_corpus_op(
    *,
    state_root: str,
    project_name: str,
    corpus_key: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    target_key = str(payload.get("target_corpus_key") or payload.get("corpus_key") or corpus_key).strip() or corpus_key
    durable, rt, cas_version, manifest = _load_corpus_for_read(
        state_root=state_root,
        project_name=project_name,
        corpus_key=corpus_key,
        hydrate="all",
    )
    if manifest is None:
        manifest = manifest_from_durable(
            durable,
            corpus_key=target_key,
            project_name=project_name,
            cas_version=max(1, cas_version),
        )
    blobs: dict[str, str] = {}
    for sid in durable.sources:
        for kind, fn in (("fulltext", ref_fulltext_buffer_id), ("abstract", ref_abstract_buffer_id)):
            bid = fn(sid)
            txt = rt.ref_texts.get(bid)
            if txt:
                blobs[bid] = txt
    res = _run_save_manifest(
        SaveCorpusManifestRequest(
            state_root=state_root,
            project_name=project_name,
            corpus_key=target_key,
            manifest=manifest,
            blobs=blobs,
        )
    )
    return {
        "status": "complete",
        "mutated": True,
        "is_error": False,
        "result_text": (
            f"Saved corpus '{target_key}' ({res['source_count']} sources, "
            f"{res['span_count']} spans, {res['note_count']} notes, {res['blob_count']} text blobs)."
        ),
        "corpus_key": corpus_key,
        "cas_version": cas_version,
        "summary": _summary_from_manifest(manifest, corpus_key=corpus_key, cas_version=cas_version),
        "extra": res,
    }


def _run_populate_demo_op(
    *,
    state_root: str,
    project_name: str,
    corpus_key: str,
    include_manifest: bool,
    include_panel_snapshot: bool,
    req: Mapping[str, Any],
) -> dict[str, Any]:
    cdir = corpus_dir(state_root or None, project_name, corpus_key)
    cdir.mkdir(parents=True, exist_ok=True)
    with file_lock(cdir / ".corpus.lock"):
        manifest = _load_manifest_unlocked(cdir)
        cur_ver = max(1, int(manifest.get("cas_version") or 1)) if manifest is not None else 0
        durable, rt, _ = durable_from_manifest(
            manifest, corpus_key=corpus_key, blobs_by_buf=None, populate_inline_abstracts=True
        )
        counts = populate_demo_dataset(durable, rt)
        written_blobs: dict[str, str] = {}
        for sid, src in durable.sources.items():
            abs_txt = str(src.get("abstract") or "").strip()
            if abs_txt:
                written_blobs[ref_abstract_buffer_id(sid)] = abs_txt
        _persist_written_blobs_unlocked(cdir, durable, written_blobs)
        new_ver = cur_ver + 1
        out_manifest = manifest_from_durable(
            durable, corpus_key=corpus_key, project_name=project_name, cas_version=new_ver
        )
        out_manifest["updated_at"] = utc_now_iso()
        atomic_write_json(cdir / "manifest.json", out_manifest, indent=2)

    out: dict[str, Any] = {
        "status": "complete",
        "mutated": True,
        "is_error": False,
        "result_text": (
            f"Loaded demo dataset (+{counts['added_sources']} sources, +{counts['added_spans']} spans, "
            f"+{counts['added_notes']} notes; total {counts['total_sources']} sources)."
        ),
        "corpus_key": corpus_key,
        "cas_version": new_ver,
        "summary": _summary_from_manifest(out_manifest, corpus_key=corpus_key, cas_version=new_ver),
        "extra": counts,
    }
    if include_manifest:
        out["manifest"] = out_manifest
    if include_panel_snapshot:
        out["panel_snapshot"] = _build_panel_snapshot_for_req(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            durable=durable,
            req=req,
        )
    return out


_PANEL_OP_ALIASES: dict[str, str] = {
    "toggle_pin": "toggle_pin",
    "cycle_verification": "cycle_status",
    "cycle_status": "cycle_status",
    "set_source_status": "set_source_status",
    "set_span_status": "set_span_status",
    "delete_sources": "delete_sources",
    "delete_spans": "delete_spans",
    "delete_span_buffer": "delete_spans",
}

_CAS_OP_ALIASES: dict[str, str] = {
    "import_corpus": "apply_import",
    "record_reader_run": "append_reader_log",
    "save_scan_fields": "batch_tag_sources",
}


def handle_cas_mutate(req: Mapping[str, Any]) -> dict[str, Any]:
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    corpus_key = _eff_corpus_key(req)
    raw_op = str(req.get("op") or "").strip()
    payload = dict(req.get("payload") or {})
    include_manifest = bool(req.get("include_manifest", False))
    include_blobs = bool(req.get("include_blobs", False))
    include_panel_snapshot = bool(req.get("include_panel_snapshot", False))

    if raw_op == "save_corpus":
        return _run_save_corpus_op(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            payload=payload,
        )
    if raw_op == "populate_demo":
        return _run_populate_demo_op(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            include_manifest=include_manifest,
            include_panel_snapshot=include_panel_snapshot,
            req=req,
        )

    if raw_op in _PANEL_OP_ALIASES:
        panel_action = _PANEL_OP_ALIASES[raw_op]
        if raw_op == "delete_span_buffer" and not payload.get("target_ids"):
            raw_bid = str(payload.get("buffer_id") or payload.get("span_id") or "").strip()
            if raw_bid.startswith("scispan_"):
                raw_bid = raw_bid[len("scispan_") :]
            if raw_bid:
                payload["target_ids"] = [raw_bid]
        elif "source_id" in payload and not payload.get("target_ids"):
            payload["target_ids"] = [str(payload["source_id"])]
        elif "span_id" in payload and not payload.get("target_ids"):
            payload["target_ids"] = [str(payload["span_id"])]
        payload["action"] = panel_action
        op = "panel_mutation"
    else:
        op = _CAS_OP_ALIASES.get(raw_op, raw_op)

    if op == "apply_import" and not payload.get("source_corpus_key") and payload.get("corpus_key"):
        payload["source_corpus_key"] = str(payload["corpus_key"])

    # Convenience: attribute_span with auxiliary file path + prefix + suffix auto-clips before locking!
    if op == "attribute_span" and payload.get("path") and not payload.get("citation"):
        clip_res = _clip_worker(
            path=str(payload.get("path") or ""),
            prefix=str(payload.get("prefix") or ""),
            suffix=str(payload.get("suffix") or ""),
            cwd=str(payload.get("cwd") or ""),
        )
        if clip_res.get("status") != "complete":
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR ({clip_res.get('code', 'clip_error')}): {clip_res.get('message', 'File clip failed.')}",
                "corpus_key": corpus_key,
                "cas_version": 0,
                "extra": {"code": clip_res.get("code", "clip_error")},
            }
        payload["mode"] = "exact_file"
        payload["citation"] = clip_res["citation"]
        payload["citation_json"] = clip_res["citation_json"]

    max_span_chars = int(req.get("max_span_chars") or 0)
    if max_span_chars <= 0:
        cfg = _load_cfg_for_req(req)
        max_span_chars = cfg.limits.max_span_chars

    res = _run_cas_mutate(
        CorpusCasMutateRequest(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            op=op,
            payload=payload,
            max_span_chars=max_span_chars,
            expected_version=req.get("expected_version"),
            known_blob_shas=dict(req.get("known_blob_shas") or {}),
            seed_manifest=req.get("seed_manifest"),
            seed_blobs=dict(req.get("seed_blobs") or {}),
        )
    )
    if res.get("status") == "conflict":
        return res

    manifest = res.get("manifest")
    cas_version = int(res.get("cas_version") or 0)
    summary = _summary_from_manifest(manifest, corpus_key=corpus_key, cas_version=cas_version)

    out: dict[str, Any] = {
        "status": "complete",
        "mutated": bool(res.get("mutated", False)),
        "is_error": bool(res.get("is_error", False)),
        "result_text": str(res.get("result_text") or ""),
        "corpus_key": corpus_key,
        "cas_version": cas_version,
        "summary": summary,
        "removed_buffers": list(res.get("removed_buffers") or ()),
        "extra": dict(res.get("extra") or {}),
    }
    if include_manifest:
        out["manifest"] = manifest
    if include_blobs:
        out["blobs"] = res.get("blobs") or {}
    if include_panel_snapshot and manifest is not None:
        durable, _, _ = durable_from_manifest(
            manifest, corpus_key=corpus_key, blobs_by_buf=None, populate_inline_abstracts=False
        )
        out["panel_snapshot"] = _build_panel_snapshot_for_req(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            durable=durable,
            req=req,
        )
    return out


def handle_query(req: Mapping[str, Any]) -> dict[str, Any]:
    action = str(req.get("action") or "").strip().lower()
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    corpus_key = _eff_corpus_key(req)
    args = req.get("args") if isinstance(req.get("args"), Mapping) else req

    if action == "list_corpora":
        res = _run_list_corpora(ListCorporaRequest(state_root=state_root, project_name=project_name))
        corpora = res.get("corpora") or []
        if not corpora:
            text = f"No saved corpora found for project '{project_name}'. Use save_corpus(corpus_key=...) to create one."
        else:
            lines = [f"Saved corpora in project '{project_name}' ({len(corpora)}):"]
            for c in corpora:
                active = " (active)" if c.get("corpus_key") == corpus_key else ""
                lines.append(
                    f"- {c['corpus_key']}{active}: {c['sources']} sources "
                    f"({c['verified_sources']} verified, {c['fulltext_sources']} full_text), "
                    f"{c['spans']} spans, {c['notes']} notes"
                    + (f" | updated {c['updated_at']}" if c.get("updated_at") else "")
                )
            text = "\n".join(lines)
        return {"status": "complete", "is_error": False, "project_name": project_name, "corpora": corpora, "text": text}

    if action == "validate_scan_output":
        return {
            "status": "complete",
            **run_validate_scan_output(
                raw_text=str(args.get("raw_text") or ""),
                json_schema=args.get("json_schema") or {},
            ),
        }

    if action == "format_scan_results":
        return {
            "status": "complete",
            **run_format_scan_results(
                plan_id=str(args.get("plan_id") or ""),
                prompt=str(args.get("prompt") or ""),
                json_schema=args.get("json_schema") or {},
                results=list(args.get("results") or ()),
                errors=list(args.get("errors") or ()),
                skipped_no_abstract=list(args.get("skipped_no_abstract") or ()),
                removed_ids=list(args.get("removed_ids") or ()),
                filter_field=str(args.get("filter_field") or ""),
                tag_matches=str(args.get("tag_matches") or ""),
                tagged_ids=list(args.get("tagged_ids") or ()),
                fields_saved_ids=list(args.get("fields_saved_ids") or ()),
                field_prefix=str(args.get("field_prefix") or ""),
                tag_error=str(args.get("tag_error") or ""),
                sort_by=str(args.get("sort_by") or ""),
                group_by=str(args.get("group_by") or ""),
                scanner_profile=str(args.get("scanner_profile") or ""),
                planned_count=args.get("planned_count"),
                results_buffer_id=str(args.get("results_buffer_id") or ""),
                circuit_broken_reason=str(args.get("circuit_broken_reason") or ""),
            ),
        }

    if action == "list_sources":
        durable, rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        res = run_list_sources(
            durable,
            rt,
            corpus_key=corpus_key,
            verification_status=args.get("verification_status"),
            access_tier=args.get("access_tier"),
            pinned_only=bool(args.get("pinned_only", False)),
            incomplete_only=bool(args.get("incomplete_only", False)),
            tag=args.get("tag"),
            exclude_tags=args.get("exclude_tags"),
            query=args.get("query"),
            where=str(args.get("where") or ""),
            sort_by=str(args.get("sort_by") or ""),
            group_by=str(args.get("group_by") or ""),
            limit=int(args.get("limit") if args.get("limit") is not None else 100),
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "get_source":
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        preview_chars = int(args.get("tool_preview_chars") or 0)
        if preview_chars <= 0:
            preview_chars = _load_cfg_for_req(req).limits.tool_preview_chars
        res = run_get_source(
            durable,
            source_id=str(args.get("source_id") or ""),
            tool_preview_chars=preview_chars,
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "search_corpus":
        scope_str = str(args.get("scope") or "all").lower()
        need_full = "all" in scope_str or "fulltext" in scope_str
        need_abs = "all" in scope_str or "abstract" in scope_str
        hydrate = "all" if need_full else ("abstracts" if need_abs else "none")
        durable, rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate=hydrate
        )
        res = run_search_corpus(
            durable,
            rt,
            pattern=str(args.get("pattern") or ""),
            scope=str(args.get("scope") or "all"),
            source_ids=args.get("source_ids"),
            verification_status=str(args.get("verification_status") or ""),
            access_tier=str(args.get("access_tier") or ""),
            where=str(args.get("where") or ""),
            case_sensitive=bool(args.get("case_sensitive", False)),
            literal=bool(args.get("literal", False)),
            context_lines=int(args.get("context_lines") if args.get("context_lines") is not None else 1),
            max_matches_per_item=int(args.get("max_matches_per_item") if args.get("max_matches_per_item") is not None else 5),
            max_items=int(args.get("max_items") if args.get("max_items") is not None else 40),
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "render_virtual_buffer":
        buf_id = str(args.get("buffer_id") or "").strip()
        hydrate = "none"
        if buf_id.startswith("ref_"):
            parts = buf_id[len("ref_") :].rsplit("_", 1)
            if len(parts) == 2 and parts[0]:
                hydrate = f"single:{parts[0]}"
            else:
                hydrate = "all"
        durable, rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate=hydrate
        )
        text = render_virtual_buffer(durable, rt, buf_id, corpus_key=corpus_key)
        return {
            "status": "complete",
            "is_error": False,
            "buffer_id": buf_id,
            "exists": text is not None,
            "text": text,
            "sha256": sha256_text(text) if text is not None else "",
            "chars": len(text) if text is not None else 0,
            "lines": count_lines(text) if text is not None else 0,
            "cas_version": cas_ver,
        }

    if action == "panel_snapshot":
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        res = _build_panel_snapshot_for_req(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            durable=durable,
            req=req,
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "detail_snapshot":
        item_id = str(args.get("item_id") or req.get("item_id") or "").strip()
        kind = str(args.get("kind") or req.get("kind") or "").strip().lower()
        hydrate = f"single:{item_id}" if item_id.startswith("src_") else "none"
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate=hydrate
        )
        res = run_detail_snapshot(durable, corpus_key=corpus_key, item_id=item_id, kind=kind)
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "export_bibtex":
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        res = run_export_bibtex(
            durable,
            source_ids=args.get("source_ids"),
            export_path=str(args.get("export_path") or args.get("path") or ""),
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "export_corpus_inspector":
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        list_res = _run_list_corpora(ListCorporaRequest(state_root=state_root, project_name=project_name))
        res = run_export_corpus_inspector(
            durable,
            corpus_key=corpus_key,
            project_name=project_name,
            corpora=list_res.get("corpora") or (),
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "plan_scan":
        durable, rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="abstracts"
        )
        cfg = _load_cfg_for_req(req)
        res = run_plan_scan(
            durable,
            rt,
            cfg,
            args,
            rlm_readonly=bool(args.get("rlm_readonly", False)),
            include_prompts=bool(args.get("include_prompts", True)),
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "get_source_for_reader":
        sid = str(args.get("source_id") or "").strip()
        if sid.startswith("span_"):
            meta_durable, _rt0, _cv0, _ = _load_corpus_for_read(
                state_root=state_root,
                project_name=project_name,
                corpus_key=corpus_key,
                hydrate="none",
            )
            sp = meta_durable.spans.get(sid)
            if sp is not None and sp.get("source_id"):
                sid = str(sp["source_id"]).strip()
        durable, rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            hydrate=f"single:{sid}" if sid else "none",
        )
        max_inline = int(args.get("max_reader_inline_chars") or 0)
        if max_inline <= 0:
            max_inline = _load_cfg_for_req(req).limits.max_reader_inline_chars
        res = run_get_source_for_reader(
            durable,
            rt,
            source_id=sid,
            allow_abstract_only=bool(args.get("allow_abstract_only", False)),
            max_reader_inline_chars=max_inline,
        )
        return {"status": "complete", "cas_version": cas_ver, **res}

    if action == "expand_citations":
        durable, _rt, cas_ver, _ = _load_corpus_for_read(
            state_root=state_root, project_name=project_name, corpus_key=corpus_key, hydrate="none"
        )
        text = str(args.get("text") or "")
        expanded = expand_science_citations(
            text,
            source_ids=durable.sources.keys(),
            span_ids=durable.spans.keys(),
            note_ids=durable.notes.keys(),
        )
        return {
            "status": "complete",
            "is_error": False,
            "text": expanded,
            "changed": expanded != text,
            "cas_version": cas_ver,
        }

    raise ValueError(f"Unknown science.corpus.query action: {action!r}.")


def handle_db_search(
    req: Mapping[str, Any],
    *,
    http_get: HttpGetFn = default_http_get,
    arxiv_delay_s: float = 3.0,
    progress_cb: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    if cancel_event is not None and cancel_event.is_set():
        raise OperationCancelled()

    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    corpus_key = _eff_corpus_key(req)
    op = str(req.get("op") or "search_databases").strip().lower()
    if op not in {"search_databases", "search_doi"}:
        raise ValueError(f"Unknown science.corpus.db_search op: {op!r} (expected 'search_databases' or 'search_doi').")

    payload = dict(req.get("payload") or {})
    # Allow top-level fields if caller omitted nested 'payload'
    if not payload:
        reserved = {
            "op",
            "state_root",
            "project_name",
            "project",
            "corpus_key",
            "config_dir",
            "include_manifest",
            "include_blobs",
            "include_panel_snapshot",
            "results_buffer_id",
        }
        payload = {k: v for k, v in req.items() if k not in reserved}

    if not payload.get("contact_email"):
        try:
            cfg = _load_cfg_for_req(req)
            if cfg.databases.contact_email:
                payload["contact_email"] = cfg.databases.contact_email
        except Exception:
            pass

    if progress_cb is not None:
        progress_cb({"stage": "searching", "op": op, "corpus_key": corpus_key})

    def _cancellable_http_get(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled()
        res = http_get(url, headers, timeout)
        if cancel_event is not None and cancel_event.is_set():
            raise OperationCancelled()
        return res

    res = _run_cas_mutate(
        CorpusCasMutateRequest(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            op=op,
            payload=payload,
            known_blob_shas=dict(req.get("known_blob_shas") or {}),
            seed_manifest=req.get("seed_manifest"),
            seed_blobs=dict(req.get("seed_blobs") or {}),
        ),
        http_get=_cancellable_http_get,
        arxiv_delay_s=arxiv_delay_s,
    )
    if cancel_event is not None and cancel_event.is_set():
        raise OperationCancelled()

    if progress_cb is not None:
        extra = res.get("extra") if isinstance(res.get("extra"), Mapping) else {}
        progress_cb(
            {
                "stage": "complete",
                "op": op,
                "ingested": len(extra.get("ingested_ids") or ()),
                "existing": len(extra.get("existing_ids") or ()),
            }
        )

    is_err = bool(res.get("is_error", False))
    manifest = res.get("manifest")
    cas_version = int(res.get("cas_version") or 0)
    summary_text, results_buf_md = (
        (str(res.get("result_text") or ""), "")
        if is_err
        else format_db_search_completion(
            tool_name=op,
            val=res,
            results_buffer_id=str(req.get("results_buffer_id") or ""),
        )
    )

    out: dict[str, Any] = {
        "status": "complete",
        "op": op,
        "mutated": bool(res.get("mutated", False)),
        "is_error": is_err,
        "result_text": str(res.get("result_text") or ""),
        "summary_text": summary_text,
        "results_buffer_markdown": results_buf_md,
        "corpus_key": corpus_key,
        "cas_version": cas_version,
        "summary": _summary_from_manifest(manifest, corpus_key=corpus_key, cas_version=cas_version),
        "extra": dict(res.get("extra") or {}),
    }
    if bool(req.get("include_manifest", False)):
        out["manifest"] = manifest
    if bool(req.get("include_blobs", False)):
        out["blobs"] = res.get("blobs") or {}
    if bool(req.get("include_panel_snapshot", False)) and manifest is not None:
        durable, _, _ = durable_from_manifest(
            manifest, corpus_key=corpus_key, blobs_by_buf=None, populate_inline_abstracts=False
        )
        out["panel_snapshot"] = _build_panel_snapshot_for_req(
            state_root=state_root,
            project_name=project_name,
            corpus_key=corpus_key,
            durable=durable,
            req=req,
        )
    return out


def handle_verifier_pool(req: Mapping[str, Any]) -> dict[str, Any]:
    state_root = _eff_state_root(req)
    project_name = _eff_project(req)
    root_session_id = str(req.get("root_session_id") or "").strip()
    corpus_key = _eff_corpus_key(req)
    raw_action = str(req.get("action") or "status").strip().lower()
    source_id = str(req.get("source_id") or "").strip()

    if raw_action == "acquire":
        action = "submit" if source_id else "claim_next"
    else:
        action = raw_action

    raw_limit = req.get("max_concurrent")
    if raw_limit is None:
        raw_limit = req.get("limit")
    if raw_limit is None:
        max_concurrent = -1  # sentinel: honor stored limit_override or default (4)
    else:
        max_concurrent = int(raw_limit)

    res = _run_verifier_pool(
        VerifierPoolRequest(
            state_root=state_root,
            project_name=project_name,
            root_session_id=root_session_id,
            corpus_key=corpus_key,
            action=action,
            job_id=str(req.get("job_id") or ""),
            source_id=source_id,
            owner_session_id=str(req.get("owner_session_id") or root_session_id),
            child_session_id=str(req.get("child_session_id") or ""),
            notes=str(req.get("notes") or ""),
            max_concurrent=max_concurrent,
            live_job_ids=tuple(str(x) for x in (req.get("live_job_ids") or ()) if str(x or "").strip()),
            known_blob_shas=dict(req.get("known_blob_shas") or {}),
            seed_manifest=req.get("seed_manifest"),
            seed_blobs=dict(req.get("seed_blobs") or {}),
        )
    )
    if not bool(req.get("include_manifest", False)) and "manifest" in res:
        res = dict(res)
        res["manifest"] = None
    if not bool(req.get("include_blobs", False)) and "blobs" in res:
        res = dict(res)
        res["blobs"] = {}
    return res


def dispatch_effect(
    effect_id: str,
    req: Mapping[str, Any],
    *,
    http_get: HttpGetFn = default_http_get,
    arxiv_delay_s: float = 3.0,
    progress_cb: ProgressFn | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Dispatch a single ``science.corpus.*`` effect synchronously."""
    if not isinstance(req, Mapping):
        raise ValueError(f"Request for '{effect_id}' must be a JSON object.")
    if effect_id == EFFECT_CAS_SYNC:
        return handle_cas_sync(req)
    if effect_id == EFFECT_CAS_MUTATE:
        return handle_cas_mutate(req)
    if effect_id == EFFECT_QUERY:
        return handle_query(req)
    if effect_id == EFFECT_DB_SEARCH:
        return handle_db_search(
            req,
            http_get=http_get,
            arxiv_delay_s=arxiv_delay_s,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    if effect_id == EFFECT_VERIFIER_POOL:
        return handle_verifier_pool(req)
    if effect_id == EFFECT_BINDING:
        return handle_binding(req)
    if effect_id == EFFECT_TRANSCRIPT:
        return handle_transcript(req)
    if effect_id == EFFECT_CONFIG:
        return handle_config(req)
    if effect_id == EFFECT_CLIP_SPAN:
        return handle_clip_span(req)
    raise ValueError(f"Unsupported effect_id: {effect_id!r}")
