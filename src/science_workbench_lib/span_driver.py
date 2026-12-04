"""Off-loop thread-pool driver for exact UTF-8 + SHA-256 anchored file span clipping."""

from __future__ import annotations

import codecs
from collections import deque
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
import tempfile
from typing import Any

from agent_utils.core.io import IoRequest
from agent_zoo.durability import ThreadPoolDriver

from science_workbench_lib.state import encode_json

CHUNK_BYTES = 1024 * 1024
MAX_ANCHOR_BYTES = 64 * 1024
MAX_SPAN_BYTES = 16 * 1024 * 1024
MAX_WORKERS = 4


class ScienceClipError(ValueError):
    """Structured error raised when an exact file span cannot be clipped."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ClipScienceSpanRequest(IoRequest):
    """Read and anchor-match an exact UTF-8 file span on a ``ScienceSpanDriver`` worker thread."""

    path: str
    prefix: str
    suffix: str
    cwd: str = ""


def _stat_signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _extremes(data: bytes, anchor: bytes, base: int, floor: int, positions: Any, first: bool) -> None:
    """Keep the first/last two occurrences, including overlapping matches."""
    start = max(0, floor - base)
    if first:
        while len(positions) < 2:
            index = data.find(anchor, start)
            if index < 0:
                break
            positions.append(base + index)
            start = index + 1
    else:
        end = len(data)
        found: list[int] = []
        for _ in range(2):
            index = data.rfind(anchor, start, end)
            if index < 0:
                break
            found.append(base + index)
            end = index + len(anchor) - 1
        positions.extend(reversed(found))


def _scan_snapshot(source: Any, snapshot: Any, prefix: bytes, suffix: bytes) -> tuple[int, int, int, str]:
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    starts: list[int] = []
    ends: deque[int] = deque(maxlen=2)
    tail, total = b"", 0
    overlap = max(len(prefix), len(suffix)) - 1
    floors = [0, 0]
    while chunk := source.read(CHUNK_BYTES):
        digest.update(chunk)
        decoder.decode(chunk)
        snapshot.write(chunk)
        data, base = tail + chunk, total - len(tail)
        for i, (anchor, positions) in enumerate(((prefix, starts), (suffix, ends))):
            _extremes(data, anchor, base, floors[i], positions, i == 0)
            floors[i] = max(0, base + len(data) - len(anchor) + 1)
        total += len(chunk)
        tail = data[-overlap:] if overlap else b""
    decoder.decode(b"", final=True)
    minimum_gap = max(0, len(prefix) - len(suffix))
    if not starts or not ends or ends[-1] < starts[0] + minimum_gap:
        raise ScienceClipError("no_match", "No span matches both anchors in order.")
    if (
        (len(starts) > 1 and ends[-1] >= starts[1] + minimum_gap)
        or (len(ends) > 1 and ends[-2] >= starts[0] + minimum_gap)
    ):
        raise ScienceClipError("ambiguous", "More than one span matches; use more specific anchors.")
    return starts[0], ends[-1] + len(suffix), total, digest.hexdigest()


def extract_file_span(path: str, prefix: str, suffix: str, cwd: str = "") -> dict[str, Any]:
    """Read one byte snapshot; verify file stability, UTF-8 validity, SHA-256, and unique anchors."""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = (Path(cwd) / resolved) if cwd else resolved
    resolved = resolved.resolve(strict=True)
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(resolved, flags), "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ScienceClipError("invalid_file", "Only regular UTF-8 text files are supported.")
        with tempfile.TemporaryFile(mode="w+b") as snapshot:
            start, end, size, digest = _scan_snapshot(
                source,
                snapshot,
                prefix.encode("utf-8"),
                suffix.encode("utf-8"),
            )
            if (
                _stat_signature(before) != _stat_signature(os.fstat(source.fileno()))
                or _stat_signature(before) != _stat_signature(resolved.stat())
                or size != before.st_size
            ):
                raise ScienceClipError("file_changed", "File changed while reading; retry against a stable file.")
            if end - start > MAX_SPAN_BYTES:
                raise ScienceClipError(
                    "span_too_large",
                    f"Span exceeds {MAX_SPAN_BYTES} bytes; narrow the anchors.",
                )
            snapshot.seek(0)
            remaining, char_start, line_start = start, 0, 1
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            while remaining:
                chunk = snapshot.read(min(CHUNK_BYTES, remaining))
                char_start += len(decoder.decode(chunk))
                line_start += chunk.count(b"\n")
                remaining -= len(chunk)
            char_start += len(decoder.decode(b"", final=True))
            text = snapshot.read(end - start).decode("utf-8")
    return {
        "schema": "azo.science-span",
        "version": 1,
        "file": {
            "path": str(resolved),
            "encoding": "utf-8",
            "size_bytes": size,
            "hash": {"algorithm": "sha256", "hex": digest},
        },
        "match": {
            "mode": "exact",
            "prefix": prefix,
            "suffix": suffix,
            "anchors_included": True,
        },
        "span": {
            "text": text,
            "byte_start": start,
            "byte_end": end,
            "char_start": char_start,
            "char_end": char_start + len(text),
            "line_start": line_start,
            "line_end": line_start + text[:-1].count("\n"),
        },
    }


def _clip_worker(path: str, prefix: str, suffix: str, cwd: str) -> dict[str, Any]:
    try:
        citation = extract_file_span(path, prefix, suffix, cwd)
        return {
            "status": "complete",
            "citation": citation,
            "citation_json": encode_json(citation),
        }
    except ScienceClipError as exc:
        return {"status": "error", "code": exc.code, "message": str(exc)}
    except UnicodeError:
        return {"status": "error", "code": "invalid_utf8", "message": "File and anchors must be valid UTF-8 text."}
    except OSError as exc:
        return {"status": "error", "code": "io_error", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}


class ScienceSpanDriver(ThreadPoolDriver):
    """Bounded thread-pool driver executing ``ClipScienceSpanRequest`` file extractions."""

    durability = "ephemeral"
    request_types = (ClipScienceSpanRequest,)
    max_workers = MAX_WORKERS
    worker_prefix = "science-span"

    def __init__(self, *, max_workers: int = MAX_WORKERS) -> None:
        super().__init__(max_workers=max_workers)

    def execute(self, req: IoRequest) -> dict[str, Any]:
        if not isinstance(req, ClipScienceSpanRequest):
            raise TypeError(f"ScienceSpanDriver expected ClipScienceSpanRequest, got {type(req).__name__}")
        return _clip_worker(req.path, req.prefix, req.suffix, req.cwd)
