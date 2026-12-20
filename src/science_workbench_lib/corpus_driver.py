"""Off-loop thread-pool driver for Science Workbench corpus persistence, config, and file ingestion.

Project-scoped corpora are stored under Agent Zoo's canonical state root:
``<state_root>/projects/<project_name>/plugins/science-workbench/corpora/<corpus_key>/``
with:
- ``manifest.json`` (sources, spans, notes, counters, timestamps)
- ``blobs/<sha256>.txt`` (content-addressed tracked full-text and abstract UTF-8 files)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

from science_workbench_lib._compat import (
    IoRequest,
    ThreadPoolDriver,
    atomic_write_json,
    atomic_write_text,
    file_lock,
    resolve_state_root,
)

from science_workbench_lib.cas_ops import (
    apply_add_research_note,
    apply_append_reader_log,
    apply_attribute_span,
    apply_batch_ingest_sources,
    apply_batch_tag_sources,
    apply_import_manifest_cas,
    apply_ingest_verification,
    apply_panel_mutation,
    apply_register_source,
    apply_remove_source,
    apply_set_source_text,
    apply_update_claim_status,
    apply_update_source,
    durable_from_manifest,
    manifest_from_durable,
)
from science_workbench_lib.databases import (
    HttpGetFn,
    _coerce_str_list,
    _safe_int,
    classify_corpus_polarity,
    default_http_get,
    lookup_doi,
    run_database_search,
    search_crossref,
)
from science_workbench_lib.config import (
    CONFIG_PLUGIN_NAME,
    ScienceWorkbenchConfig,
    materialize_and_load_config,
    save_config,
)
from science_workbench_lib.span_driver import (
    ClipScienceSpanRequest,
    _clip_worker,
)
from science_workbench_lib.state import (
    append_verification_log,
    count_lines,
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
    sha256_text,
    utc_now_iso,
    validate_target_buffer,
)

MAX_INGEST_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap for UTF-8 text ingestion
MAX_WORKERS = 4
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_corpus_segment(raw: str, *, kind: str = "corpus_key") -> str:
    clean = str(raw or "").strip()
    if not clean or "/" in clean or "\\" in clean or clean in {".", ".."} or ".." in clean:
        raise ValueError(f"Invalid {kind}: {raw!r}. Use letters, digits, '.', '_', or '-'.")
    if not _SAFE_KEY_RE.match(clean):
        raise ValueError(
            f"Invalid {kind} {raw!r}: must start with alphanumeric and contain only [A-Za-z0-9._-] (max 128 chars)."
        )
    return clean


def corpus_root_dir(state_root: str | Path | None, project_name: str) -> Path:
    root = resolve_state_root(state_root or None)
    proj = validate_corpus_segment(project_name or "default", kind="project_name")
    return root / "projects" / proj / "plugins" / CONFIG_PLUGIN_NAME / "corpora"


def plugin_project_dir(state_root: str | Path | None, project_name: str) -> Path:
    root = resolve_state_root(state_root or None)
    proj = validate_corpus_segment(project_name or "default", kind="project_name")
    return root / "projects" / proj / "plugins" / CONFIG_PLUGIN_NAME


def bindings_dir(state_root: str | Path | None, project_name: str) -> Path:
    return plugin_project_dir(state_root, project_name) / "bindings"


def transcripts_dir(state_root: str | Path | None, project_name: str) -> Path:
    return plugin_project_dir(state_root, project_name) / "transcripts"


def tree_pool_dir(state_root: str | Path | None, project_name: str, root_session_id: str) -> Path:
    rsid = validate_corpus_segment(root_session_id, kind="root_session_id")
    return plugin_project_dir(state_root, project_name) / "trees" / rsid


def corpus_dir(state_root: str | Path | None, project_name: str, corpus_key: str) -> Path:
    key = validate_corpus_segment(corpus_key, kind="corpus_key")
    return corpus_root_dir(state_root, project_name) / key


def _write_blob_if_missing(cdir: Path, text: str) -> tuple[str, str]:
    digest = sha256_text(text)
    blob_rel = f"blobs/{digest}.txt"
    blob_path = cdir / blob_rel
    if not blob_path.exists():
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(blob_path, text)
    return digest, blob_rel


def _read_blob(cdir: Path, blob_rel: str) -> str | None:
    rel = str(blob_rel or "").strip().replace("\\", "/")
    if not rel.startswith("blobs/") or not rel.endswith(".txt"):
        return None
    sha_part = rel[len("blobs/") : -len(".txt")]
    if not _SAFE_SHA_RE.match(sha_part):
        return None
    path = cdir / rel
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# IO Request Types
# ---------------------------------------------------------------------------


@dataclass
class LoadScienceConfigRequest(IoRequest):
    """Materialize default ``config.yaml`` if missing and load Science Workbench config."""

    state_root: str = ""
    config_dir: str = ""


@dataclass
class SaveScienceConfigRequest(IoRequest):
    """Atomically persist updated Science Workbench settings to ``config.yaml``."""

    state_root: str = ""
    config_dir: str = ""
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class WriteParentTranscriptRequest(IoRequest):
    """Atomically persist a parent session's trimmed prose-only transcript for ``science-reader``."""

    state_root: str
    project_name: str
    session_id: str
    text: str
    seq: int = 0


@dataclass
class ReadParentTranscriptRequest(IoRequest):
    """Read the latest live prose-only parent transcript on demand."""

    state_root: str
    project_name: str
    parent_session_id: str
    root_session_id: str = ""


@dataclass
class SaveCorpusBlobRequest(IoRequest):
    """Persist UTF-8 source text (abstract or fulltext) into the corpus blob store."""

    state_root: str
    project_name: str
    corpus_key: str
    source_id: str
    kind: str
    text: str
    manifest: dict[str, Any] | None = None


@dataclass
class IngestFileToCorpusRequest(IoRequest):
    """Read a local UTF-8 text/Markdown file and persist it into the corpus blob store."""

    state_root: str
    project_name: str
    corpus_key: str
    source_id: str
    kind: str
    path: str
    cwd: str = ""
    ocr_command: str = "marker_single"
    pdf_text_command: str = "pdftotext -layout"


@dataclass
class HydrateCorpusBuffersRequest(IoRequest):
    """Load persisted corpus blobs back into in-memory ``ref_*`` buffers on restore/reload."""

    state_root: str
    project_name: str
    corpus_key: str
    blob_map: dict[str, str] = field(default_factory=dict)


@dataclass
class SaveCorpusManifestRequest(IoRequest):
    """Atomically write ``manifest.json`` and ensure all referenced blobs exist."""

    state_root: str
    project_name: str
    corpus_key: str
    manifest: dict[str, Any] = field(default_factory=dict)
    blobs: dict[str, str] = field(default_factory=dict)  # buffer_id -> text


@dataclass
class ListCorporaRequest(IoRequest):
    """List all saved corpora under the active project."""

    state_root: str
    project_name: str


@dataclass
class ImportCorpusRequest(IoRequest):
    """Load a saved corpus manifest and all its tracked text blobs for import."""

    state_root: str
    project_name: str
    source_corpus_key: str
    target_corpus_key: str


@dataclass
class WriteScienceBindingRequest(IoRequest):
    """Persist root ``science`` session -> active ``corpus_key`` binding for descendant RLMs."""

    state_root: str
    project_name: str
    root_session_id: str
    corpus_key: str
    mode: str = "science"


@dataclass
class ResolveScienceBindingRequest(IoRequest):
    """Check whether ``root_session_id`` has an active science binding; if so, load config + corpus."""

    state_root: str
    project_name: str
    root_session_id: str
    config_dir: str = ""


@dataclass
class CorpusCasSyncRequest(IoRequest):
    """Read-through CAS sync returning updated manifest + delta blobs when version changed."""

    state_root: str
    project_name: str
    corpus_key: str
    known_version: int = 0
    known_blob_shas: dict[str, str] = field(default_factory=dict)
    seed_manifest: dict[str, Any] | None = None
    seed_blobs: dict[str, str] = field(default_factory=dict)
    mirror_transcript_session_id: str = ""
    mirror_transcript_text: str = ""


@dataclass
class CorpusCasMutateRequest(IoRequest):
    """Execute an atomic CAS mutation on the shared corpus under ``.corpus.lock``."""

    state_root: str
    project_name: str
    corpus_key: str
    op: str
    payload: dict[str, Any] = field(default_factory=dict)
    max_span_chars: int = 16_000
    expected_version: int | None = None
    known_blob_shas: dict[str, str] = field(default_factory=dict)
    seed_manifest: dict[str, Any] | None = None
    seed_blobs: dict[str, str] = field(default_factory=dict)


@dataclass
class DatabaseSearchMutateRequest(CorpusCasMutateRequest):
    """External scholarly database HTTP search + atomic CAS ingest (runs on ``ScienceHttpDriver``)."""


@dataclass
class VerifierPoolRequest(IoRequest):
    """Tree-scoped (``root_session_id``) verifier concurrency cap & FIFO queue operation."""

    state_root: str
    project_name: str
    root_session_id: str
    corpus_key: str
    action: str  # "submit" | "claim_next" | "release" | "reconcile" | "status"
    job_id: str = ""
    source_id: str = ""
    owner_session_id: str = ""
    child_session_id: str = ""
    notes: str = ""
    max_concurrent: int = 4
    live_job_ids: tuple[str, ...] = ()
    known_blob_shas: dict[str, str] = field(default_factory=dict)
    seed_manifest: dict[str, Any] | None = None
    seed_blobs: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Off-Loop Worker Implementations
# ---------------------------------------------------------------------------


def _run_load_config(req: LoadScienceConfigRequest) -> dict[str, Any]:
    cfg, path, created, warning = materialize_and_load_config(
        req.state_root or None,
        config_dir=req.config_dir or None,
    )
    return {
        "status": "complete",
        "config": cfg.to_dict(),
        "path": path,
        "created": created,
        "warning": warning,
    }


def _run_save_config(req: SaveScienceConfigRequest) -> dict[str, Any]:
    cfg = ScienceWorkbenchConfig.from_dict(req.config)
    path = save_config(
        cfg,
        req.state_root or None,
        config_dir=req.config_dir or None,
    )
    return {
        "status": "complete",
        "config": cfg.to_dict(),
        "path": path,
    }


def _run_save_blob(req: SaveCorpusBlobRequest) -> dict[str, Any]:
    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    cdir.mkdir(parents=True, exist_ok=True)
    lock_path = cdir / ".corpus.lock"
    with file_lock(lock_path):
        digest, blob_rel = _write_blob_if_missing(cdir, req.text)
        if req.manifest is not None:
            manifest = dict(req.manifest)
            manifest["updated_at"] = utc_now_iso()
            atomic_write_json(cdir / "manifest.json", manifest, indent=2)
    return {
        "status": "complete",
        "source_id": req.source_id,
        "kind": req.kind,
        "sha256": digest,
        "chars": len(req.text),
        "lines": count_lines(req.text),
        "blob_rel": blob_rel,
        "corpus_key": req.corpus_key,
    }


def _run_ingest_file(req: IngestFileToCorpusRequest) -> dict[str, Any]:
    resolved = Path(req.path).expanduser()
    if not resolved.is_absolute():
        resolved = (Path(req.cwd) / resolved) if req.cwd else resolved
    try:
        resolved = resolved.resolve(strict=True)
    except OSError as exc:
        return {"status": "error", "code": "not_found", "message": f"File not found: {req.path} ({exc})"}

    if not resolved.is_file():
        return {"status": "error", "code": "invalid_file", "message": f"Not a regular file: {resolved}"}

    size = resolved.stat().st_size
    if size > MAX_INGEST_BYTES:
        return {
            "status": "error",
            "code": "file_too_large",
            "message": f"File is {size:,} bytes (limit: {MAX_INGEST_BYTES:,} bytes).",
        }

    raw_bytes = resolved.read_bytes()
    if raw_bytes.startswith(b"%PDF-") or resolved.suffix.lower() == ".pdf":
        return {
            "status": "error",
            "code": "binary_pdf",
            "message": (
                f"{resolved.name} is a binary PDF, not extracted text. "
                f"Convert it to UTF-8 text/Markdown first using `{req.pdf_text_command}` "
                f"or `{req.ocr_command}`, then pass the resulting text/Markdown file to set_source_text."
            ),
        }
    if b"\x00" in raw_bytes[:4096]:
        return {
            "status": "error",
            "code": "binary_file",
            "message": f"{resolved.name} appears to be a binary file; set_source_text requires UTF-8 text or Markdown.",
        }

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            return {"status": "error", "code": "invalid_utf8", "message": f"Failed to decode UTF-8: {exc}"}

    if not text.strip():
        return {"status": "error", "code": "empty_file", "message": f"File {resolved.name} is empty."}

    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    cdir.mkdir(parents=True, exist_ok=True)
    with file_lock(cdir / ".corpus.lock"):
        digest, blob_rel = _write_blob_if_missing(cdir, text)

    return {
        "status": "complete",
        "source_id": req.source_id,
        "kind": req.kind,
        "text": text,
        "sha256": digest,
        "chars": len(text),
        "lines": count_lines(text),
        "blob_rel": blob_rel,
        "resolved_path": str(resolved),
        "corpus_key": req.corpus_key,
    }


def _run_hydrate_buffers(req: HydrateCorpusBuffersRequest) -> dict[str, Any]:
    try:
        cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    except ValueError as exc:
        return {"status": "error", "code": "invalid_key", "message": str(exc)}

    buffers: dict[str, str] = {}
    missing: list[str] = []
    for buf_id, blob_rel in (req.blob_map or {}).items():
        text = _read_blob(cdir, blob_rel)
        if text is not None:
            buffers[buf_id] = text
        else:
            missing.append(buf_id)
    return {
        "status": "complete",
        "corpus_key": req.corpus_key,
        "buffers": buffers,
        "missing": missing,
    }


def _run_save_manifest(req: SaveCorpusManifestRequest) -> dict[str, Any]:
    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    cdir.mkdir(parents=True, exist_ok=True)
    lock_path = cdir / ".corpus.lock"
    manifest = dict(req.manifest)
    manifest["schema"] = "azo.science-corpus"
    manifest["version"] = 2
    manifest["corpus_key"] = req.corpus_key
    manifest["project_name"] = req.project_name
    manifest["updated_at"] = utc_now_iso()

    with file_lock(lock_path):
        existing = _load_manifest_unlocked(cdir)
        existing_ver = (
            int(existing.get("cas_version") or 0)
            if isinstance(existing, dict) and isinstance(existing.get("cas_version"), int)
            else 0
        )
        req_ver = int(manifest.get("cas_version") or 0) if isinstance(manifest.get("cas_version"), int) else 0
        manifest["cas_version"] = max(existing_ver + 1, req_ver, 1)

        src_map = (
            {str(k): dict(v) for k, v in manifest["sources"].items() if isinstance(v, dict)}
            if isinstance(manifest.get("sources"), dict)
            else {}
        )
        blob_rels: dict[str, str] = {}
        for buf_id, text in (req.blobs or {}).items():
            if text:
                digest, rel = _write_blob_if_missing(cdir, text)
                blob_rels[buf_id] = rel
                m = _REF_BUF_RE.match(buf_id)
                if m and m.group(1) in src_map:
                    kind = m.group(2)
                    src_map[m.group(1)][f"{kind}_blob_rel"] = rel
                    src_map[m.group(1)][f"{kind}_sha256"] = digest
        if src_map:
            manifest["sources"] = src_map
        atomic_write_json(cdir / "manifest.json", manifest, indent=2)

    return {
        "status": "complete",
        "corpus_key": req.corpus_key,
        "cas_version": manifest["cas_version"],
        "path": str(cdir / "manifest.json"),
        "blob_count": len(blob_rels),
        "source_count": len(manifest.get("sources") or {}),
        "span_count": len(manifest.get("spans") or {}),
        "note_count": len(manifest.get("notes") or {}),
    }


def _run_list_corpora(req: ListCorporaRequest) -> dict[str, Any]:
    root = corpus_root_dir(req.state_root or None, req.project_name)
    if not root.is_dir():
        return {"status": "complete", "project_name": req.project_name, "corpora": []}

    entries: list[dict[str, Any]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        manifest_path = sub / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        sources = data.get("sources") if isinstance(data.get("sources"), dict) else {}
        spans = data.get("spans") if isinstance(data.get("spans"), dict) else {}
        notes = data.get("notes") if isinstance(data.get("notes"), dict) else {}
        verified_n = sum(1 for s in sources.values() if isinstance(s, dict) and s.get("verification_status") == "verified")
        fulltext_n = sum(1 for s in sources.values() if isinstance(s, dict) and s.get("access_tier") == "full_text")
        entries.append(
            {
                "corpus_key": str(data.get("corpus_key") or sub.name),
                "updated_at": str(data.get("updated_at") or ""),
                "sources": len(sources),
                "verified_sources": verified_n,
                "fulltext_sources": fulltext_n,
                "spans": len(spans),
                "notes": len(notes),
            }
        )
    entries.sort(key=lambda item: (item.get("updated_at") or "", item.get("corpus_key") or ""), reverse=True)
    return {
        "status": "complete",
        "project_name": req.project_name,
        "corpora": entries,
    }


def _run_import_corpus(req: ImportCorpusRequest) -> dict[str, Any]:
    src_dir = corpus_dir(req.state_root or None, req.project_name, req.source_corpus_key)
    manifest_path = src_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "status": "error",
            "code": "corpus_not_found",
            "message": f"No saved corpus named {req.source_corpus_key!r} in project {req.project_name!r}.",
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "error", "code": "corrupt_manifest", "message": f"Failed to read corpus manifest: {exc}"}

    if not isinstance(manifest, dict):
        return {"status": "error", "code": "corrupt_manifest", "message": "Corpus manifest is not a JSON object."}

    sources = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    target_dir = corpus_dir(req.state_root or None, req.project_name, req.target_corpus_key)
    same_dir = src_dir.resolve() == target_dir.resolve()

    loaded_blobs: dict[str, str] = {}  # blob_rel -> text
    if not same_dir:
        target_dir.mkdir(parents=True, exist_ok=True)
    with file_lock((target_dir if not same_dir else src_dir) / ".corpus.lock"):
        for src in sources.values():
            if not isinstance(src, dict):
                continue
            for rel_field in ("abstract_blob_rel", "fulltext_blob_rel"):
                rel = str(src.get(rel_field) or "").strip()
                if not rel or rel in loaded_blobs:
                    continue
                text = _read_blob(src_dir, rel)
                if text is not None:
                    loaded_blobs[rel] = text
                    if not same_dir:
                        _write_blob_if_missing(target_dir, text)

    return {
        "status": "complete",
        "source_corpus_key": req.source_corpus_key,
        "target_corpus_key": req.target_corpus_key,
        "manifest": manifest,
        "blobs_by_rel": loaded_blobs,
    }


# ---------------------------------------------------------------------------
# CAS-Backed Shared Corpus, Root Bindings, & Tree-Scoped Verifier Pool
# ---------------------------------------------------------------------------

_REF_BUF_RE = re.compile(r"^ref_(src_\d+)_(fulltext|abstract)$")
_HEAD_STALE_SKIP_S = 3.0


def _read_text_file_validated(
    path: str,
    *,
    cwd: str = "",
    ocr_command: str = "marker_single",
    pdf_text_command: str = "pdftotext -layout",
) -> dict[str, Any]:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (Path(cwd) / resolved) if cwd else resolved
    try:
        resolved = resolved.resolve(strict=True)
    except OSError as exc:
        return {"status": "error", "code": "not_found", "message": f"File not found: {path} ({exc})"}
    if not resolved.is_file():
        return {"status": "error", "code": "invalid_file", "message": f"Not a regular file: {resolved}"}
    size = resolved.stat().st_size
    if size > MAX_INGEST_BYTES:
        return {
            "status": "error",
            "code": "file_too_large",
            "message": f"File is {size:,} bytes (limit: {MAX_INGEST_BYTES:,} bytes).",
        }
    raw_bytes = resolved.read_bytes()
    if raw_bytes.startswith(b"%PDF-") or resolved.suffix.lower() == ".pdf":
        return {
            "status": "error",
            "code": "binary_pdf",
            "message": (
                f"{resolved.name} is a binary PDF, not extracted text. "
                f"Convert it to UTF-8 text/Markdown first using `{pdf_text_command}` "
                f"or `{ocr_command}`, then pass the resulting text/Markdown file to set_source_text."
            ),
        }
    if b"\x00" in raw_bytes[:4096]:
        return {
            "status": "error",
            "code": "binary_file",
            "message": f"{resolved.name} appears to be a binary file; set_source_text requires UTF-8 text or Markdown.",
        }
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            return {"status": "error", "code": "invalid_utf8", "message": f"Failed to decode UTF-8: {exc}"}
    if not text.strip():
        return {"status": "error", "code": "empty_file", "message": f"File {resolved.name} is empty."}
    return {"status": "ok", "text": text, "resolved_path": str(resolved)}


def _load_manifest_unlocked(cdir: Path) -> dict[str, Any] | None:
    manifest_path = cdir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _seed_corpus_unlocked(
    cdir: Path,
    *,
    corpus_key: str,
    project_name: str,
    seed_manifest: dict[str, Any] | None,
    seed_blobs: dict[str, str] | None,
) -> dict[str, Any] | None:
    if not isinstance(seed_manifest, dict):
        return None
    sources = seed_manifest.get("sources") or {}
    spans = seed_manifest.get("spans") or {}
    notes = seed_manifest.get("notes") or {}
    if not (sources or spans or notes):
        return None
    cdir.mkdir(parents=True, exist_ok=True)
    seeded = dict(seed_manifest)
    seeded["schema"] = "azo.science-corpus"
    seeded["version"] = 2
    seeded["cas_version"] = max(1, int(seeded.get("cas_version") or 1))
    seeded["corpus_key"] = corpus_key
    seeded["project_name"] = project_name
    seeded["updated_at"] = utc_now_iso()
    src_map = {str(k): dict(v) for k, v in sources.items() if isinstance(v, dict)}
    for buf_id, text in (seed_blobs or {}).items():
        if not text:
            continue
        digest, blob_rel = _write_blob_if_missing(cdir, text)
        m = _REF_BUF_RE.match(buf_id)
        if m and m.group(1) in src_map:
            kind = m.group(2)
            src_map[m.group(1)][f"{kind}_blob_rel"] = blob_rel
            src_map[m.group(1)][f"{kind}_sha256"] = digest
    seeded["sources"] = src_map
    atomic_write_json(cdir / "manifest.json", seeded, indent=2)
    return seeded


def _is_legacy_unmigrated_manifest(manifest: dict[str, Any] | None) -> bool:
    """Return True if ``manifest`` was written pre-CAS (missing a positive integer ``cas_version``)."""
    if not isinstance(manifest, dict):
        return False
    raw = manifest.get("cas_version")
    return not isinstance(raw, int) or isinstance(raw, bool) or raw <= 0


def _merge_legacy_blob_refs(
    seed_manifest: dict[str, Any],
    legacy_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Preserve any existing disk blob references from ``legacy_manifest`` on matching seeded sources."""
    merged = dict(seed_manifest)
    seed_sources = seed_manifest.get("sources")
    legacy_sources = legacy_manifest.get("sources")
    if not isinstance(seed_sources, dict) or not isinstance(legacy_sources, dict):
        return merged
    out_sources: dict[str, dict[str, Any]] = {}
    for sid, raw in seed_sources.items():
        if not isinstance(raw, dict):
            continue
        rec = dict(raw)
        old = legacy_sources.get(sid)
        if isinstance(old, dict):
            for field in (
                "fulltext_blob_rel",
                "fulltext_sha256",
                "abstract_blob_rel",
                "abstract_sha256",
            ):
                if not str(rec.get(field) or "").strip() and str(old.get(field) or "").strip():
                    rec[field] = old[field]
        out_sources[str(sid)] = rec
    merged["sources"] = out_sources
    return merged


def _load_or_migrate_manifest_unlocked(
    cdir: Path,
    *,
    corpus_key: str,
    project_name: str,
    seed_manifest: dict[str, Any] | None,
    seed_blobs: dict[str, str] | None,
) -> dict[str, Any] | None:
    """Load CAS manifest, or cleanly migrate pre-CAS disk/checkpoint state into CAS v1."""
    manifest = _load_manifest_unlocked(cdir)
    if manifest is None:
        return _seed_corpus_unlocked(
            cdir,
            corpus_key=corpus_key,
            project_name=project_name,
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        )
    if _is_legacy_unmigrated_manifest(manifest):
        # Legacy pre-CAS manifests lacked `cas_version` and were only flushed on set_source_text,
        # save_corpus, and verifier file ingest. When a resumed legacy root session supplies its
        # durable checkpoint (`seed_manifest`), promote it cleanly so unsaved spans/notes/edits
        # are never overwritten by a stale pre-CAS manifest.json.
        if isinstance(seed_manifest, dict) and (
            seed_manifest.get("sources") or seed_manifest.get("spans") or seed_manifest.get("notes")
        ):
            combined = _merge_legacy_blob_refs(seed_manifest, manifest)
            return _seed_corpus_unlocked(
                cdir,
                corpus_key=corpus_key,
                project_name=project_name,
                seed_manifest=combined,
                seed_blobs=seed_blobs,
            )
        upgraded = dict(manifest)
        upgraded["schema"] = "azo.science-corpus"
        upgraded["version"] = 2
        upgraded["cas_version"] = 1
        upgraded["corpus_key"] = corpus_key
        upgraded["project_name"] = project_name
        upgraded["updated_at"] = utc_now_iso()
        atomic_write_json(cdir / "manifest.json", upgraded, indent=2)
        return upgraded
    return manifest


def _collect_delta_blobs_unlocked(
    cdir: Path,
    manifest: dict[str, Any],
    known_blob_shas: dict[str, str] | None,
) -> tuple[dict[str, str], list[str]]:
    known = dict(known_blob_shas or {})
    sources = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    delta_blobs: dict[str, str] = {}
    valid_bufs: set[str] = set()

    for sid, src in sources.items():
        if not isinstance(src, dict):
            continue
        for kind, buf_id in (
            ("fulltext", ref_fulltext_buffer_id(sid)),
            ("abstract", ref_abstract_buffer_id(sid)),
        ):
            blob_rel = str(src.get(f"{kind}_blob_rel") or "").strip()
            expected_sha = str(src.get(f"{kind}_sha256") or "").strip()
            if blob_rel:
                valid_bufs.add(buf_id)
                if expected_sha and known.get(buf_id) == expected_sha:
                    continue
                text = _read_blob(cdir, blob_rel)
                if text is not None:
                    actual_sha = sha256_text(text)
                    if known.get(buf_id) != actual_sha:
                        delta_blobs[buf_id] = text
            elif kind == "abstract" and str(src.get("abstract") or "").strip():
                valid_bufs.add(buf_id)
                abs_txt = str(src["abstract"])
                if known.get(buf_id) != sha256_text(abs_txt):
                    delta_blobs[buf_id] = abs_txt

    removed = [bid for bid in known if bid not in valid_bufs]
    return delta_blobs, removed


def _hydrate_all_blobs_unlocked(cdir: Path, manifest: dict[str, Any]) -> dict[str, str]:
    blobs, _ = _collect_delta_blobs_unlocked(cdir, manifest, {})
    return blobs


def _hydrate_blobs_for_op_unlocked(
    cdir: Path,
    manifest: dict[str, Any] | None,
    op: str,
    payload: Mapping[str, Any],
) -> tuple[dict[str, str], bool]:
    """Hydrate only the blob(s) needed by a CAS mutation op (O(1) for metadata/claim/note ops).

    Returns ``(blobs_by_buf, populate_inline_abstracts)``.
    """
    if manifest is None:
        return {}, False
    if op == "apply_import":
        return _hydrate_all_blobs_unlocked(cdir, manifest), True

    sources = manifest.get("sources") if isinstance(manifest.get("sources"), dict) else {}
    target_sids: list[str] = []
    target_kinds: tuple[str, ...] = ()

    if op == "attribute_span":
        if str(payload.get("mode") or "").strip().lower() == "exact_file":
            return {}, False
        sid = str(payload.get("source_id") or "").strip()
        if sid:
            target_sids.append(sid)
            try:
                resolved_target = validate_target_buffer(str(payload.get("target_buffer") or "fulltext"))
            except ValueError:
                resolved_target = "fulltext"
            target_kinds = (resolved_target,)
    elif op in {"set_source_text", "ingest_verification"}:
        sid = str(payload.get("source_id") or "").strip()
        if sid:
            target_sids.append(sid)
            target_kinds = ("fulltext", "abstract")
    elif op == "update_source" and payload.get("abstract") is not None:
        sid = str(payload.get("source_id") or "").strip()
        if sid:
            target_sids.append(sid)
            target_kinds = ("abstract",)
    else:
        return {}, False

    blobs: dict[str, str] = {}
    for sid in target_sids:
        src = sources.get(sid)
        if not isinstance(src, dict):
            continue
        for kind in target_kinds:
            buf_id = ref_fulltext_buffer_id(sid) if kind == "fulltext" else ref_abstract_buffer_id(sid)
            blob_rel = str(src.get(f"{kind}_blob_rel") or "").strip()
            if blob_rel:
                text = _read_blob(cdir, blob_rel)
                if text is not None:
                    blobs[buf_id] = text
            elif kind == "abstract" and str(src.get("abstract") or "").strip():
                blobs[buf_id] = str(src["abstract"])
    return blobs, False


def _persist_written_blobs_unlocked(
    cdir: Path,
    durable: Any,
    written_blobs: dict[str, str],
) -> None:
    for buf_id, text in (written_blobs or {}).items():
        if not text:
            continue
        digest, blob_rel = _write_blob_if_missing(cdir, text)
        m = _REF_BUF_RE.match(buf_id)
        if m:
            sid, kind = m.group(1), m.group(2)
            src = durable.sources.get(sid)
            if isinstance(src, dict):
                src[f"{kind}_blob_rel"] = blob_rel
                src[f"{kind}_sha256"] = digest


def _run_write_binding(req: WriteScienceBindingRequest) -> dict[str, Any]:
    rsid = validate_corpus_segment(req.root_session_id, kind="root_session_id")
    ckey = validate_corpus_segment(req.corpus_key, kind="corpus_key")
    bdir = bindings_dir(req.state_root or None, req.project_name)
    bdir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "azo.science-binding",
        "root_session_id": rsid,
        "mode": str(req.mode or "science"),
        "corpus_key": ckey,
        "project_name": req.project_name,
        "updated_at": utc_now_iso(),
    }
    with file_lock(bdir / ".bindings.lock"):
        atomic_write_json(bdir / f"{rsid}.json", record, indent=2)
    return {"status": "complete", "root_session_id": rsid, "corpus_key": ckey}


def _run_resolve_binding(req: ResolveScienceBindingRequest) -> dict[str, Any]:
    raw_rsid = str(req.root_session_id or "").strip()
    if not raw_rsid:
        return {"status": "complete", "bound": False}
    try:
        rsid = validate_corpus_segment(raw_rsid, kind="root_session_id")
    except ValueError:
        return {"status": "complete", "bound": False}

    bdir = bindings_dir(req.state_root or None, req.project_name)
    bpath = bdir / f"{rsid}.json"
    if not bpath.is_file():
        return {"status": "complete", "bound": False}

    try:
        with file_lock(bdir / ".bindings.lock"):
            if not bpath.is_file():
                return {"status": "complete", "bound": False}
            binding = json.loads(bpath.read_text(encoding="utf-8"))
    except Exception:
        return {"status": "complete", "bound": False}

    if not isinstance(binding, dict) or binding.get("mode") != "science":
        return {"status": "complete", "bound": False}

    ckey = str(binding.get("corpus_key") or rsid).strip() or rsid
    cfg, cfg_path, _created, warning = materialize_and_load_config(
        req.state_root or None,
        config_dir=req.config_dir or None,
    )

    manifest = None
    blobs: dict[str, str] = {}
    cas_version = 0
    try:
        cdir = corpus_dir(req.state_root or None, req.project_name, ckey)
        if cdir.is_dir():
            with file_lock(cdir / ".corpus.lock"):
                manifest = _load_manifest_unlocked(cdir)
                if manifest is not None:
                    cas_version = max(1, int(manifest.get("cas_version") or 1))
                    blobs = _hydrate_all_blobs_unlocked(cdir, manifest)
    except ValueError:
        pass

    return {
        "status": "complete",
        "bound": True,
        "root_session_id": rsid,
        "corpus_key": ckey,
        "config": cfg.to_dict(),
        "config_path": cfg_path,
        "warning": warning,
        "cas_version": cas_version,
        "manifest": manifest,
        "blobs": blobs,
    }


def _run_cas_sync(req: CorpusCasSyncRequest) -> dict[str, Any]:
    if req.mirror_transcript_session_id and req.mirror_transcript_text:
        try:
            _run_write_parent_transcript(
                WriteParentTranscriptRequest(
                    state_root=req.state_root,
                    project_name=req.project_name,
                    session_id=req.mirror_transcript_session_id,
                    text=req.mirror_transcript_text,
                )
            )
        except Exception:
            pass
    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    if not cdir.is_dir() and not req.seed_manifest:
        return {
            "status": "complete",
            "exists": False,
            "unchanged": True,
            "corpus_key": req.corpus_key,
            "cas_version": 0,
            "manifest": None,
            "blobs": {},
            "removed_buffers": [],
        }

    cdir.mkdir(parents=True, exist_ok=True)
    with file_lock(cdir / ".corpus.lock"):
        manifest = _load_or_migrate_manifest_unlocked(
            cdir,
            corpus_key=req.corpus_key,
            project_name=req.project_name,
            seed_manifest=req.seed_manifest,
            seed_blobs=req.seed_blobs,
        )
        if manifest is None:
            return {
                "status": "complete",
                "exists": False,
                "unchanged": True,
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
            }
        cur_ver = max(1, int(manifest.get("cas_version") or 1))
        delta_blobs, removed = _collect_delta_blobs_unlocked(cdir, manifest, req.known_blob_shas)
        if cur_ver == int(req.known_version or 0) and not delta_blobs and not removed:
            return {
                "status": "complete",
                "exists": True,
                "unchanged": True,
                "corpus_key": req.corpus_key,
                "cas_version": cur_ver,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
            }
        return {
            "status": "complete",
            "exists": True,
            "unchanged": False,
            "corpus_key": req.corpus_key,
            "cas_version": cur_ver,
            "manifest": manifest,
            "blobs": delta_blobs,
            "removed_buffers": removed,
        }


def _run_cas_mutate(
    req: CorpusCasMutateRequest,
    *,
    http_get: HttpGetFn = default_http_get,
    arxiv_delay_s: float = 3.0,
) -> dict[str, Any]:
    payload = dict(req.payload or {})

    # Pre-lock file reads / HTTP calls so slow external IO never holds .corpus.lock.
    if req.op == "search_databases":
        cdir_pre = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
        seed_ids = _coerce_str_list(payload.get("snowball_from"))
        snowball_seeds: list[dict[str, Any]] = []
        missing_seeds: list[str] = []
        pos_meta: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        neg_meta: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        cdir_pre.mkdir(parents=True, exist_ok=True)
        # Hold .corpus.lock ONLY to snapshot lightweight source metadata (no blob reads under lock!).
        with file_lock(cdir_pre / ".corpus.lock"):
            pre_manifest = _load_or_migrate_manifest_unlocked(
                cdir_pre,
                corpus_key=req.corpus_key,
                project_name=req.project_name,
                seed_manifest=req.seed_manifest,
                seed_blobs=req.seed_blobs,
            )
            pre_sources = (
                pre_manifest.get("sources")
                if isinstance(pre_manifest, dict) and isinstance(pre_manifest.get("sources"), dict)
                else {}
            )
            for sid in seed_ids:
                raw_seed = pre_sources.get(sid)
                if isinstance(raw_seed, dict):
                    snowball_seeds.append(dict(raw_seed))
                else:
                    missing_seeds.append(sid)

            for sid, raw_src in pre_sources.items():
                if not isinstance(raw_src, dict):
                    continue
                pol = classify_corpus_polarity(raw_src)
                if pol == "neutral":
                    continue
                has_abs_hint = bool(
                    str(raw_src.get("abstract") or "").strip() or str(raw_src.get("abstract_blob_rel") or "").strip()
                )
                has_id_hint = bool(str(raw_src.get("doi") or "").strip() or "OpenAlex:" in str(raw_src.get("notes") or ""))
                m_num = re.search(r"(\d+)$", str(sid))
                snum = int(m_num.group(1)) if m_num else 10**9
                entry = {
                    "id": sid,
                    "title": str(raw_src.get("title") or ""),
                    "abstract": str(raw_src.get("abstract") or "").strip(),
                    "abstract_blob_rel": str(raw_src.get("abstract_blob_rel") or "").strip(),
                    "findings": str(raw_src.get("findings") or ""),
                    "doi": str(raw_src.get("doi") or ""),
                    "notes": str(raw_src.get("notes") or ""),
                }
                if pol == "positive":
                    rank_key = (
                        0 if raw_src.get("pinned") else 1,
                        0 if has_abs_hint else 1,
                        0 if has_id_hint else 1,
                        snum,
                        str(sid),
                    )
                    pos_meta.append((rank_key, entry))
                else:
                    rank_key = (0 if has_abs_hint else 1, snum, str(sid))
                    neg_meta.append((rank_key, entry))

        # Sort, cap to <=50 each, and hydrate immutable content-addressed blobs safely via _read_blob OUTSIDE lock.
        pos_meta.sort(key=lambda kv: kv[0])
        neg_meta.sort(key=lambda kv: kv[0])
        corpus_positives: list[dict[str, Any]] = []
        corpus_negatives: list[dict[str, Any]] = []
        for target_list, src_pairs in ((corpus_positives, pos_meta[:50]), (corpus_negatives, neg_meta[:50])):
            for _rk, entry in src_pairs:
                abs_rel = entry.pop("abstract_blob_rel", "")
                if not entry["abstract"] and abs_rel:
                    blob_txt = _read_blob(cdir_pre, abs_rel)
                    if blob_txt is not None:
                        entry["abstract"] = blob_txt.strip()
                target_list.append(entry)

        queries = _coerce_str_list(payload.get("queries"))
        if payload.get("query"):
            q_single = str(payload["query"]).strip()
            if q_single and q_single not in queries:
                queries.insert(0, q_single)

        if not queries and not snowball_seeds:
            err_msg = "Provide query/queries or valid snowball_from source IDs."
            if missing_seeds:
                err_msg = f"Unknown snowball_from source_id(s): {', '.join(missing_seeds)}."
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: {err_msg}",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {},
            }

        max_res = _safe_int(payload.get("max_results_per_source"))
        sb_max = _safe_int(payload.get("snowball_max_per_seed"))
        try:
            candidates, search_meta = run_database_search(
                queries=queries,
                sources=payload.get("sources") or ("openalex", "arxiv"),
                max_results_per_source=max_res if max_res is not None else 50,
                year_from=_safe_int(payload.get("year_from")),
                year_to=_safe_int(payload.get("year_to")),
                sort=str(payload.get("sort") or "relevance"),
                snowball_seeds=snowball_seeds,
                snowball_direction=str(payload.get("snowball_direction") or "both"),
                snowball_max_per_seed=sb_max if sb_max is not None else 25,
                corpus_positives=corpus_positives,
                corpus_negatives=corpus_negatives,
                rerank_weights=payload.get("rerank_weights"),
                contact_email=str(payload.get("contact_email") or ""),
                http_get=http_get,
                arxiv_delay_s=arxiv_delay_s,
            )
        except Exception as exc:
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: Database search failed: {exc}",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        warnings = list(search_meta.get("warnings") or ())
        if missing_seeds:
            warnings.append(f"Ignored unknown snowball_from source_id(s): {', '.join(missing_seeds)}.")
        payload = {
            "candidates": candidates,
            "tags": payload.get("tags"),
            "ingest": bool(payload.get("ingest", True)),
            "search_meta": search_meta,
            "warnings": warnings,
        }
    elif req.op == "search_doi":
        doi_val = str(payload.get("doi") or "").strip()
        query_val = str(payload.get("query") or "").strip()
        contact_email = str(payload.get("contact_email") or "")
        if not doi_val and not query_val:
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": "ERROR: search_doi requires either 'doi' or 'query'.",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        max_res_doi = _safe_int(payload.get("max_results"))
        try:
            if doi_val:
                rec, meta = lookup_doi(doi_val, contact_email=contact_email, http_get=http_get)
                candidates = [rec] if rec is not None else []
            else:
                candidates, meta = search_crossref(
                    query_val,
                    max_results=max_res_doi if max_res_doi is not None else 10,
                    year_from=_safe_int(payload.get("year_from")),
                    year_to=_safe_int(payload.get("year_to")),
                    contact_email=contact_email,
                    http_get=http_get,
                )
        except Exception as exc:
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: DOI search failed: {exc}",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        payload = {
            "candidates": candidates,
            "tags": payload.get("tags"),
            "ingest": bool(payload.get("ingest", True)),
            "search_meta": meta,
            "warnings": list(meta.get("warnings") or ()),
        }
    elif req.op == "set_source_text" and payload.get("path"):
        file_res = _read_text_file_validated(
            str(payload["path"]),
            cwd=str(payload.get("cwd") or ""),
            ocr_command=str(payload.get("ocr_command") or "marker_single"),
            pdf_text_command=str(payload.get("pdf_text_command") or "pdftotext -layout"),
        )
        if file_res["status"] != "ok":
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR ({file_res['code']}): {file_res['message']}",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {"code": file_res["code"]},
            }
        payload["text"] = file_res["text"]
        payload["resolved_path"] = file_res["resolved_path"]
    elif req.op == "ingest_verification" and payload.get("fulltext_path") and not payload.get("acquired_fulltext"):
        file_res = _read_text_file_validated(
            str(payload["fulltext_path"]),
            cwd=str(payload.get("cwd") or ""),
            ocr_command=str(payload.get("ocr_command") or "marker_single"),
            pdf_text_command=str(payload.get("pdf_text_command") or "pdftotext -layout"),
        )
        if file_res["status"] == "ok":
            payload["acquired_fulltext"] = file_res["text"]
            payload["fulltext_resolved_path"] = file_res["resolved_path"]
        else:
            payload["fulltext_ingest_error"] = file_res["message"]
    elif req.op == "apply_import":
        imp_res = _run_import_corpus(
            ImportCorpusRequest(
                state_root=req.state_root,
                project_name=req.project_name,
                source_corpus_key=str(payload.get("source_corpus_key") or ""),
                target_corpus_key=req.corpus_key,
            )
        )
        if imp_res.get("status") != "complete":
            return {
                "status": "complete",
                "mutated": False,
                "is_error": True,
                "result_text": f"ERROR: {imp_res.get('message', 'Import failed.')}",
                "corpus_key": req.corpus_key,
                "cas_version": 0,
                "manifest": None,
                "blobs": {},
                "removed_buffers": [],
                "extra": {},
            }
        payload["manifest"] = imp_res["manifest"]
        payload["blobs_by_rel"] = imp_res["blobs_by_rel"]

    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)
    cdir.mkdir(parents=True, exist_ok=True)
    with file_lock(cdir / ".corpus.lock"):
        manifest = _load_or_migrate_manifest_unlocked(
            cdir,
            corpus_key=req.corpus_key,
            project_name=req.project_name,
            seed_manifest=req.seed_manifest,
            seed_blobs=req.seed_blobs,
        )
        cur_ver = max(1, int(manifest.get("cas_version") or 1)) if manifest is not None else 0
        if req.expected_version is not None and cur_ver != int(req.expected_version):
            return {
                "status": "conflict",
                "expected_version": int(req.expected_version),
                "actual_version": cur_ver,
                "corpus_key": req.corpus_key,
            }

        existing_blobs, populate_inline_abs = _hydrate_blobs_for_op_unlocked(cdir, manifest, req.op, payload)
        durable, mem_rt, _ = durable_from_manifest(
            manifest,
            corpus_key=req.corpus_key,
            blobs_by_buf=existing_blobs,
            populate_inline_abstracts=populate_inline_abs,
        )

        if req.op == "register_source":
            outcome = apply_register_source(durable, mem_rt, payload)
        elif req.op == "update_source":
            outcome = apply_update_source(durable, mem_rt, payload, max_span_chars=req.max_span_chars)
        elif req.op == "set_source_text":
            outcome = apply_set_source_text(durable, mem_rt, payload, max_span_chars=req.max_span_chars)
        elif req.op == "remove_source":
            outcome = apply_remove_source(durable, mem_rt, payload)
        elif req.op == "attribute_span":
            outcome = apply_attribute_span(durable, mem_rt, payload, max_span_chars=req.max_span_chars)
        elif req.op == "update_claim_status":
            outcome = apply_update_claim_status(durable, mem_rt, payload)
        elif req.op == "add_research_note":
            outcome = apply_add_research_note(durable, mem_rt, payload)
        elif req.op == "ingest_verification":
            outcome = apply_ingest_verification(durable, mem_rt, payload, max_span_chars=req.max_span_chars)
        elif req.op == "append_reader_log":
            outcome = apply_append_reader_log(durable, mem_rt, payload)
        elif req.op == "panel_mutation":
            outcome = apply_panel_mutation(durable, mem_rt, payload)
        elif req.op in {"search_databases", "search_doi", "batch_ingest_sources"}:
            outcome = apply_batch_ingest_sources(durable, mem_rt, payload)
        elif req.op == "batch_tag_sources":
            outcome = apply_batch_tag_sources(durable, mem_rt, payload)
        elif req.op == "apply_import":
            outcome = apply_import_manifest_cas(
                durable,
                mem_rt,
                manifest=payload["manifest"],
                blobs_by_rel=payload["blobs_by_rel"],
                source_corpus_key=str(payload.get("source_corpus_key") or ""),
                mode=str(payload.get("mode") or "merge"),
                max_span_chars=req.max_span_chars,
            )
        else:
            raise ValueError(f"Unknown CAS corpus op: {req.op!r}")

        mutated = bool(outcome.get("mutated", False))
        new_ver = cur_ver
        out_manifest = manifest
        if mutated:
            _persist_written_blobs_unlocked(cdir, durable, outcome.get("written_blobs") or {})
            new_ver = cur_ver + 1
            out_manifest = manifest_from_durable(
                durable,
                corpus_key=req.corpus_key,
                project_name=req.project_name,
                cas_version=new_ver,
            )
            out_manifest["updated_at"] = utc_now_iso()
            atomic_write_json(cdir / "manifest.json", out_manifest, indent=2)

        delta_blobs: dict[str, str] = {}
        removed_bufs: list[str] = list(outcome.get("removed_buffers") or ())
        if out_manifest is not None:
            delta_blobs, sync_removed = _collect_delta_blobs_unlocked(cdir, out_manifest, req.known_blob_shas)
            for bid in sync_removed:
                if bid not in removed_bufs:
                    removed_bufs.append(bid)

        return {
            "status": "complete",
            "mutated": mutated,
            "is_error": bool(outcome.get("is_error", False)),
            "result_text": str(outcome.get("result_text") or ""),
            "corpus_key": req.corpus_key,
            "cas_version": new_ver,
            "manifest": out_manifest,
            "blobs": delta_blobs,
            "removed_buffers": removed_bufs,
            "extra": dict(outcome.get("extra") or {}),
        }


def _load_pool_unlocked(pdir: Path, root_session_id: str) -> dict[str, Any]:
    ppath = pdir / "verifier_pool.json"
    if ppath.is_file():
        try:
            data = json.loads(ppath.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("cas_version", 1)
                data.setdefault("root_session_id", root_session_id)
                data.setdefault("active", {})
                data.setdefault("queue", [])
                return data
        except Exception:
            pass
    return {
        "cas_version": 0,
        "root_session_id": root_session_id,
        "active": {},
        "queue": [],
    }


def _save_pool_unlocked(pdir: Path, pool: dict[str, Any]) -> None:
    pool["cas_version"] = int(pool.get("cas_version") or 0) + 1
    pool["updated_at"] = utc_now_iso()
    atomic_write_json(pdir / "verifier_pool.json", pool, indent=2)


def _mark_source_verifying_in_corpus(
    cdir: Path,
    *,
    corpus_key: str,
    project_name: str,
    source_id: str,
    child_session_id: str,
    notes: str,
    known_blob_shas: dict[str, str] | None,
    seed_manifest: dict[str, Any] | None,
    seed_blobs: dict[str, str] | None,
) -> tuple[dict[str, Any] | None, int, dict[str, Any] | None, str, dict[str, str], list[str]]:
    """Mark ``source_id`` as ``verifying`` inside the CAS corpus manifest under ``.corpus.lock``."""
    cdir.mkdir(parents=True, exist_ok=True)
    with file_lock(cdir / ".corpus.lock"):
        manifest = _load_or_migrate_manifest_unlocked(
            cdir,
            corpus_key=corpus_key,
            project_name=project_name,
            seed_manifest=seed_manifest,
            seed_blobs=seed_blobs,
        )
        cur_ver = max(1, int(manifest.get("cas_version") or 1)) if manifest is not None else 0
        durable, _, _ = durable_from_manifest(
            manifest,
            corpus_key=corpus_key,
            blobs_by_buf=None,
            populate_inline_abstracts=False,
        )
        src = durable.sources.get(source_id)
        if src is None:
            return None, cur_ver, manifest, "", {}, []
        prior_status = str(src.get("verification_status") or "unverified")
        src["verification_status"] = "verifying"
        src["status"] = "verifying"
        append_verification_log(
            src,
            status="verifying",
            actor="science-verifier",
            reason=f"Dispatched verification worker {child_session_id}" + (f" ({notes.strip()[:80]})" if notes.strip() else ""),
        )
        new_ver = cur_ver + 1
        out_manifest = manifest_from_durable(
            durable,
            corpus_key=corpus_key,
            project_name=project_name,
            cas_version=new_ver,
        )
        out_manifest["updated_at"] = utc_now_iso()
        atomic_write_json(cdir / "manifest.json", out_manifest, indent=2)
        delta_blobs, removed = _collect_delta_blobs_unlocked(cdir, out_manifest, known_blob_shas)
        return dict(src), new_ver, out_manifest, prior_status, delta_blobs, removed


def _run_verifier_pool(req: VerifierPoolRequest) -> dict[str, Any]:
    """Execute tree-scoped verifier concurrency pool operations.

    Lock ordering invariant: always acquire ``.pool.lock`` BEFORE ``.corpus.lock``.
    """
    pdir = tree_pool_dir(req.state_root or None, req.project_name, req.root_session_id)
    pdir.mkdir(parents=True, exist_ok=True)
    cdir = corpus_dir(req.state_root or None, req.project_name, req.corpus_key)

    with file_lock(pdir / ".pool.lock"):
        pool = _load_pool_unlocked(pdir, req.root_session_id)
        active: dict[str, dict[str, Any]] = pool["active"]
        queue: list[dict[str, Any]] = pool["queue"]

        stored_limit = pool.get("limit_override")
        if req.action == "set_limit":
            new_cap = max(0, int(req.max_concurrent))
            pool["limit_override"] = new_cap
            _save_pool_unlocked(pdir, pool)
            return {
                "status": "complete",
                "limit": new_cap,
                "active_count": len(active),
                "queued_count": len(queue),
                "active": dict(active),
                "queue": list(queue),
            }

        if req.max_concurrent < 0 and isinstance(stored_limit, int) and not isinstance(stored_limit, bool):
            cap = max(0, stored_limit)
        elif req.max_concurrent < 0:
            cap = 4
        else:
            cap = max(0, int(req.max_concurrent))
        unlimited = cap == 0

        if req.action == "status":
            return {
                "status": "complete",
                "active_count": len(active),
                "queued_count": len(queue),
                "active": dict(active),
                "queue": list(queue),
                "limit": stored_limit if isinstance(stored_limit, int) else cap,
            }

        if req.action == "reconcile":
            live_set = set(req.live_job_ids or ())
            removed = 0
            for jid, rec in list(active.items()):
                if rec.get("owner_session_id") == req.owner_session_id and jid not in live_set:
                    active.pop(jid, None)
                    removed += 1
            new_q = []
            for entry in queue:
                if entry.get("owner_session_id") == req.owner_session_id and entry.get("job_id") not in live_set:
                    removed += 1
                    continue
                new_q.append(entry)
            pool["queue"] = new_q
            if removed:
                _save_pool_unlocked(pdir, pool)
            return {
                "status": "complete",
                "removed": removed,
                "active_count": len(active),
                "queued_count": len(pool["queue"]),
            }

        if req.action == "release":
            released = False
            if req.job_id in active:
                active.pop(req.job_id, None)
                released = True
            new_q = [e for e in queue if e.get("job_id") != req.job_id]
            if len(new_q) != len(queue):
                pool["queue"] = new_q
                released = True
            if released:
                _save_pool_unlocked(pdir, pool)
            owner_has_queued = any(e.get("owner_session_id") == req.owner_session_id for e in pool["queue"])
            other_owners_active = any(a.get("owner_session_id") != req.owner_session_id for a in active.values())
            return {
                "status": "complete",
                "released": released,
                "active_count": len(active),
                "queued_count": len(pool["queue"]),
                "owner_has_queued": owner_has_queued,
                "other_owners_active": other_owners_active,
            }

        if req.action == "submit":
            # Check duplicate in active or queue for this tree.
            for rec in active.values():
                if rec.get("source_id") == req.source_id:
                    return {
                        "status": "duplicate",
                        "state": "running",
                        "job_id": str(rec.get("job_id") or ""),
                        "child_session_id": str(rec.get("child_session_id") or ""),
                        "owner_session_id": str(rec.get("owner_session_id") or ""),
                    }
            for idx, entry in enumerate(queue, start=1):
                if entry.get("source_id") == req.source_id:
                    return {
                        "status": "duplicate",
                        "state": "queued",
                        "position": idx,
                        "job_id": str(entry.get("job_id") or ""),
                        "owner_session_id": str(entry.get("owner_session_id") or ""),
                    }

            # Verify source exists in CAS corpus before allocating slot / queuing.
            can_launch_now = unlimited or (len(active) < cap and not queue)
            if can_launch_now:
                src, new_ver, out_manifest, prior_status, delta_blobs, removed = _mark_source_verifying_in_corpus(
                    cdir,
                    corpus_key=req.corpus_key,
                    project_name=req.project_name,
                    source_id=req.source_id,
                    child_session_id=req.child_session_id,
                    notes=req.notes,
                    known_blob_shas=req.known_blob_shas,
                    seed_manifest=req.seed_manifest,
                    seed_blobs=req.seed_blobs,
                )
                if src is None:
                    return {"status": "not_found", "message": f"Unknown source_id {req.source_id!r}."}
                active[req.job_id] = {
                    "job_id": req.job_id,
                    "source_id": req.source_id,
                    "owner_session_id": req.owner_session_id,
                    "child_session_id": req.child_session_id,
                    "started_at": utc_now_iso(),
                }
                _save_pool_unlocked(pdir, pool)
                return {
                    "status": "launch",
                    "job_id": req.job_id,
                    "source": src,
                    "prior_status": prior_status,
                    "cas_version": new_ver,
                    "manifest": out_manifest,
                    "blobs": delta_blobs,
                    "removed_buffers": removed,
                    "active_count": len(active),
                    "queued_count": len(queue),
                    "limit": cap,
                }

            # At capacity -> check source exists (read-only under corpus lock) and enqueue.
            cdir.mkdir(parents=True, exist_ok=True)
            with file_lock(cdir / ".corpus.lock"):
                manifest = _load_or_migrate_manifest_unlocked(
                    cdir,
                    corpus_key=req.corpus_key,
                    project_name=req.project_name,
                    seed_manifest=req.seed_manifest,
                    seed_blobs=req.seed_blobs,
                )
                cur_ver = max(1, int(manifest.get("cas_version") or 1)) if manifest is not None else 0
                sources = manifest.get("sources") if isinstance(manifest, dict) and isinstance(manifest.get("sources"), dict) else {}
                raw_src = sources.get(req.source_id)
                if not isinstance(raw_src, dict):
                    return {"status": "not_found", "message": f"Unknown source_id {req.source_id!r}."}
                src_copy = dict(raw_src)
                delta_blobs, removed = _collect_delta_blobs_unlocked(cdir, manifest, req.known_blob_shas)

            queue.append(
                {
                    "job_id": req.job_id,
                    "source_id": req.source_id,
                    "owner_session_id": req.owner_session_id,
                    "child_session_id": req.child_session_id,
                    "notes": req.notes,
                    "enqueued_at": utc_now_iso(),
                    "first_free_ts": 0.0,
                }
            )
            _save_pool_unlocked(pdir, pool)
            other_owners_active = any(a.get("owner_session_id") != req.owner_session_id for a in active.values())
            return {
                "status": "queued",
                "job_id": req.job_id,
                "position": len(queue),
                "active_count": len(active),
                "queued_count": len(queue),
                "limit": cap,
                "other_owners_active": other_owners_active,
                "source": src_copy,
                "prior_status": str(src_copy.get("verification_status") or "unverified"),
                "cas_version": cur_ver,
                "manifest": manifest,
                "blobs": delta_blobs,
                "removed_buffers": removed,
            }

        if req.action == "claim_next":
            now = time.time()
            claimed: list[dict[str, Any]] = []
            last_manifest = None
            last_ver = 0
            last_blobs: dict[str, str] = {}
            last_removed: list[str] = []
            pool_dirty = False

            while queue and (unlimited or len(active) < cap):
                # Prefer strict FIFO at head; if head is owned by another session and has waited
                # > _HEAD_STALE_SKIP_S while capacity was free, allow skipping so a dead sibling
                # cannot head-of-line block.
                pick_idx: int | None = None
                for idx, entry in enumerate(queue):
                    if entry.get("owner_session_id") == req.owner_session_id:
                        pick_idx = idx
                        break
                    first_free = float(entry.get("first_free_ts") or 0.0)
                    if first_free <= 0.0:
                        entry["first_free_ts"] = now
                        pool_dirty = True
                        break
                    if (now - first_free) < _HEAD_STALE_SKIP_S:
                        break
                if pick_idx is None:
                    break

                entry = queue.pop(pick_idx)
                pool_dirty = True
                jid = str(entry.get("job_id") or "")
                sid = str(entry.get("source_id") or "")
                csid = str(entry.get("child_session_id") or "")
                notes = str(entry.get("notes") or "")
                src, new_ver, out_manifest, prior_status, delta_blobs, removed = _mark_source_verifying_in_corpus(
                    cdir,
                    corpus_key=req.corpus_key,
                    project_name=req.project_name,
                    source_id=sid,
                    child_session_id=csid,
                    notes=notes,
                    known_blob_shas=req.known_blob_shas,
                    seed_manifest=req.seed_manifest,
                    seed_blobs=req.seed_blobs,
                )
                if src is None:
                    claimed.append({"job_id": jid, "source_id": sid, "missing_source": True})
                    continue
                active[jid] = {
                    "job_id": jid,
                    "source_id": sid,
                    "owner_session_id": req.owner_session_id,
                    "child_session_id": csid,
                    "started_at": utc_now_iso(),
                }
                last_manifest = out_manifest
                last_ver = new_ver
                last_blobs.update(delta_blobs)
                for rb in removed:
                    if rb not in last_removed:
                        last_removed.append(rb)
                claimed.append(
                    {
                        "job_id": jid,
                        "source_id": sid,
                        "source": src,
                        "prior_status": prior_status,
                        "missing_source": False,
                    }
                )

            if pool_dirty:
                _save_pool_unlocked(pdir, pool)

            owner_has_queued = any(e.get("owner_session_id") == req.owner_session_id for e in queue)
            other_owners_active = any(a.get("owner_session_id") != req.owner_session_id for a in active.values())
            other_owner_at_head = bool(queue and queue[0].get("owner_session_id") != req.owner_session_id)
            return {
                "status": "complete",
                "claimed": claimed,
                "active_count": len(active),
                "queued_count": len(queue),
                "owner_has_queued": owner_has_queued,
                "other_owners_active": other_owners_active,
                "other_owner_at_head": other_owner_at_head,
                "cas_version": last_ver,
                "manifest": last_manifest,
                "blobs": last_blobs,
                "removed_buffers": last_removed,
            }

        raise ValueError(f"Unknown VerifierPoolRequest action: {req.action!r}")


def _run_write_parent_transcript(req: WriteParentTranscriptRequest) -> dict[str, Any]:
    sid = validate_corpus_segment(req.session_id, kind="session_id")
    tdir = transcripts_dir(req.state_root or None, req.project_name)
    tdir.mkdir(parents=True, exist_ok=True)
    path = tdir / f"{sid}.md"
    with file_lock(tdir / f".{sid}.lock"):
        atomic_write_text(path, str(req.text or ""))
    return {"status": "complete", "session_id": sid, "seq": int(req.seq or 0), "path": str(path)}


def _run_read_parent_transcript(req: ReadParentTranscriptRequest) -> dict[str, Any]:
    tdir = transcripts_dir(req.state_root or None, req.project_name)
    candidates: list[str] = []
    for raw in (req.parent_session_id, req.root_session_id):
        clean = str(raw or "").strip()
        if clean and clean not in candidates:
            candidates.append(clean)
    for raw_sid in candidates:
        try:
            sid = validate_corpus_segment(raw_sid, kind="session_id")
        except ValueError:
            continue
        path = tdir / f"{sid}.md"
        if path.is_file():
            try:
                return {
                    "status": "complete",
                    "found": True,
                    "session_id": sid,
                    "text": path.read_text(encoding="utf-8"),
                }
            except Exception:
                continue
    return {
        "status": "complete",
        "found": False,
        "session_id": req.parent_session_id or req.root_session_id,
        "text": "# Parent Session Transcript (Prose Only — Chronological)\n\n(No parent transcript is currently available.)\n",
    }


class ScienceHttpDriver(ThreadPoolDriver):
    """Dedicated thread-pool driver for external scholarly database HTTP searches + CAS ingest.

    Keeps slow external network calls and arXiv rate-limit sleeps isolated from
    ``ScienceCorpusDriver``'s fast local CAS, config, and transcript disk pool.
    """

    durability = "ephemeral"
    request_types = (DatabaseSearchMutateRequest,)
    max_workers = MAX_WORKERS
    worker_prefix = "science-http"

    def __init__(
        self,
        *,
        max_workers: int = MAX_WORKERS,
        http_get: HttpGetFn = default_http_get,
        arxiv_delay_s: float = 3.0,
    ) -> None:
        super().__init__(max_workers=max_workers)
        self._http_get = http_get
        self._arxiv_delay_s = arxiv_delay_s

    def execute(self, req: IoRequest) -> dict[str, Any]:
        if isinstance(req, DatabaseSearchMutateRequest):
            return _run_cas_mutate(req, http_get=self._http_get, arxiv_delay_s=self._arxiv_delay_s)
        raise TypeError(f"ScienceHttpDriver does not support {type(req).__name__}")


class ScienceCorpusDriver(ThreadPoolDriver):
    """Unified thread-pool driver for Science Workbench config, corpus persistence, and file clips."""

    durability = "ephemeral"
    request_types = (
        LoadScienceConfigRequest,
        SaveScienceConfigRequest,
        WriteParentTranscriptRequest,
        ReadParentTranscriptRequest,
        SaveCorpusBlobRequest,
        IngestFileToCorpusRequest,
        HydrateCorpusBuffersRequest,
        SaveCorpusManifestRequest,
        ListCorporaRequest,
        ImportCorpusRequest,
        WriteScienceBindingRequest,
        ResolveScienceBindingRequest,
        CorpusCasSyncRequest,
        CorpusCasMutateRequest,
        VerifierPoolRequest,
        ClipScienceSpanRequest,
    )
    max_workers = MAX_WORKERS
    worker_prefix = "science-corpus"

    def __init__(
        self,
        *,
        max_workers: int = MAX_WORKERS,
        http_get: HttpGetFn = default_http_get,
        arxiv_delay_s: float = 3.0,
    ) -> None:
        super().__init__(max_workers=max_workers)
        self._http_get = http_get
        self._arxiv_delay_s = arxiv_delay_s

    def execute(self, req: IoRequest) -> dict[str, Any]:
        if isinstance(req, LoadScienceConfigRequest):
            return _run_load_config(req)
        if isinstance(req, SaveScienceConfigRequest):
            return _run_save_config(req)
        if isinstance(req, WriteParentTranscriptRequest):
            return _run_write_parent_transcript(req)
        if isinstance(req, ReadParentTranscriptRequest):
            return _run_read_parent_transcript(req)
        if isinstance(req, SaveCorpusBlobRequest):
            return _run_save_blob(req)
        if isinstance(req, IngestFileToCorpusRequest):
            return _run_ingest_file(req)
        if isinstance(req, HydrateCorpusBuffersRequest):
            return _run_hydrate_buffers(req)
        if isinstance(req, SaveCorpusManifestRequest):
            return _run_save_manifest(req)
        if isinstance(req, ListCorporaRequest):
            return _run_list_corpora(req)
        if isinstance(req, ImportCorpusRequest):
            return _run_import_corpus(req)
        if isinstance(req, WriteScienceBindingRequest):
            return _run_write_binding(req)
        if isinstance(req, ResolveScienceBindingRequest):
            return _run_resolve_binding(req)
        if isinstance(req, CorpusCasSyncRequest):
            return _run_cas_sync(req)
        if isinstance(req, CorpusCasMutateRequest):
            return _run_cas_mutate(req, http_get=self._http_get, arxiv_delay_s=self._arxiv_delay_s)
        if isinstance(req, VerifierPoolRequest):
            return _run_verifier_pool(req)
        if isinstance(req, ClipScienceSpanRequest):
            return _clip_worker(req.path, req.prefix, req.suffix, req.cwd)
        raise TypeError(f"ScienceCorpusDriver does not support {type(req).__name__}")
