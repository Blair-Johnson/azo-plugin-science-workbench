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
from typing import Any

from agent_utils.core.io import IoRequest
from agent_zoo.durability import (
    ThreadPoolDriver,
    atomic_write_json,
    atomic_write_text,
    file_lock,
    resolve_state_root,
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
    count_lines,
    sha256_text,
    utc_now_iso,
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


@dataclass
class SaveScienceConfigRequest(IoRequest):
    """Atomically persist updated Science Workbench settings to ``config.yaml``."""

    state_root: str = ""
    config: dict[str, Any] = field(default_factory=dict)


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


# ---------------------------------------------------------------------------
# Off-Loop Worker Implementations
# ---------------------------------------------------------------------------


def _run_load_config(req: LoadScienceConfigRequest) -> dict[str, Any]:
    cfg, path, created, warning = materialize_and_load_config(req.state_root or None)
    return {
        "status": "complete",
        "config": cfg.to_dict(),
        "path": path,
        "created": created,
        "warning": warning,
    }


def _run_save_config(req: SaveScienceConfigRequest) -> dict[str, Any]:
    cfg = ScienceWorkbenchConfig.from_dict(req.config)
    path = save_config(cfg, req.state_root or None)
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
        blob_rels: dict[str, str] = {}
        for buf_id, text in (req.blobs or {}).items():
            if text:
                digest, rel = _write_blob_if_missing(cdir, text)
                blob_rels[buf_id] = rel
        atomic_write_json(cdir / "manifest.json", manifest, indent=2)

    return {
        "status": "complete",
        "corpus_key": req.corpus_key,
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


class ScienceCorpusDriver(ThreadPoolDriver):
    """Unified thread-pool driver for Science Workbench config, corpus persistence, and file clips."""

    durability = "ephemeral"
    request_types = (
        LoadScienceConfigRequest,
        SaveScienceConfigRequest,
        SaveCorpusBlobRequest,
        IngestFileToCorpusRequest,
        HydrateCorpusBuffersRequest,
        SaveCorpusManifestRequest,
        ListCorporaRequest,
        ImportCorpusRequest,
        ClipScienceSpanRequest,
    )
    max_workers = MAX_WORKERS
    worker_prefix = "science-corpus"

    def __init__(self, *, max_workers: int = MAX_WORKERS) -> None:
        super().__init__(max_workers=max_workers)

    def execute(self, req: IoRequest) -> dict[str, Any]:
        if isinstance(req, LoadScienceConfigRequest):
            return _run_load_config(req)
        if isinstance(req, SaveScienceConfigRequest):
            return _run_save_config(req)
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
        if isinstance(req, ClipScienceSpanRequest):
            return _clip_worker(req.path, req.prefix, req.suffix, req.cwd)
        raise TypeError(f"ScienceCorpusDriver does not support {type(req).__name__}")
