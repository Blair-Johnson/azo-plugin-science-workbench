"""Standalone stdlib compatibility layer for Science Workbench.

Replaces ``agent_zoo`` / ``agent_utils`` durability and typing helpers with pure
Python stdlib primitives so ``driver/`` and ``science_workbench_lib`` execute with
zero dependency on the legacy Python ``agent_zoo`` / ``agent_utils`` runtime, while
remaining 100% compatible when imported inside a legacy ``agent_zoo`` process.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import quote

try:  # Optional legacy Agent Zoo runtime interoperability
    from agent_utils.core.io import IoRequest, OpId  # type: ignore[import-not-found]
    from agent_utils.core.state import DurableSpec, State  # type: ignore[import-not-found]
except ImportError:  # Standalone IPC driver environment
    OpId = Any  # type: ignore[misc,assignment]
    State = Any  # type: ignore[misc,assignment]

    @dataclass
    class IoRequest:  # type: ignore[no-redef]
        """Lightweight standalone marker base class for driver requests."""

    @dataclass(frozen=True)
    class DurableSpec:  # type: ignore[no-redef]
        """Lightweight standalone shim for durable state descriptors."""

        name: str
        cls: type[Any]
        version: int = 1
        on_fork: Callable[[Any], Any] | None = None


try:
    from agent_zoo.durability import ThreadPoolDriver  # type: ignore[import-not-found]
except ImportError:

    class ThreadPoolDriver:  # type: ignore[no-redef]
        """Lightweight standalone shim when legacy ``agent_zoo`` is not installed."""

        durability: str = "ephemeral"
        request_types: tuple[type[Any], ...] = ()
        max_workers: int = 4
        worker_prefix: str = "worker"

        def __init__(self, *, max_workers: int = 4) -> None:
            self.max_workers = max_workers


def resolve_state_root(state_root: str | Path | None = None) -> Path:
    """Resolve the Agent Zoo state root directory.

    Precedence:
    1. Explicit ``state_root`` argument (if non-empty).
    2. ``AZO_PLUGIN_STATE_ROOT`` (injected by ``azo-plugin-host``).
    3. ``AZO_STATE_ROOT`` (legacy CLI override).
    4. ``~/.agent-zoo``.
    """
    if state_root is not None:
        raw = str(state_root).strip()
        if raw:
            return Path(raw).expanduser()
    for env_key in ("AZO_PLUGIN_STATE_ROOT", "AZO_STATE_ROOT"):
        env_val = str(os.environ.get(env_key) or "").strip()
        if env_val:
            return Path(env_val).expanduser()
    return Path.home() / ".agent-zoo"


def resolve_project_name(project_name: str | None = None) -> str:
    """Resolve the active project slug (explicit -> ``AZO_PLUGIN_PROJECT`` -> ``default``)."""
    raw = str(project_name or "").strip()
    if raw:
        return raw
    env_val = str(os.environ.get("AZO_PLUGIN_PROJECT") or "").strip()
    return env_val or "default"


def resolve_config_dir(
    *,
    state_root: str | Path | None = None,
    config_dir: str | Path | None = None,
    plugin_name: str = "science-workbench",
) -> Path:
    """Resolve the plugin config directory.

    Precedence:
    1. Explicit ``config_dir`` argument (if non-empty).
    2. Explicit ``state_root`` -> ``<state_root>/plugin-configs/<plugin_name>``.
    3. ``AZO_PLUGIN_CONFIG_DIR`` (injected by ``azo-plugin-host``).
    4. ``<resolve_state_root()>/plugin-configs/<plugin_name>``.
    """
    if config_dir is not None:
        raw_cfg = str(config_dir).strip()
        if raw_cfg:
            return Path(raw_cfg).expanduser()
    if state_root is not None:
        raw_sr = str(state_root).strip()
        if raw_sr:
            return Path(raw_sr).expanduser() / "plugin-configs" / plugin_name
    env_cfg = str(os.environ.get("AZO_PLUGIN_CONFIG_DIR") or "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    return resolve_state_root(None) / "plugin-configs" / plugin_name


@contextmanager
def file_lock(lock_path: str | Path) -> Iterator[None]:
    """Cross-process exclusive advisory file lock via ``fcntl.flock``."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def atomic_write_text(path: str | Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + ``fsync`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def atomic_write_json(path: str | Path, obj: Any, *, indent: int | None = 2) -> None:
    """Atomically write deterministic UTF-8 JSON (rejecting NaN/Infinity)."""
    payload = json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False)
    if not payload.endswith("\n"):
        payload += "\n"
    atomic_write_text(path, payload)


def internal_panel_uri(
    panel_id: str,
    *,
    tab_id: str | None = None,
    item_id: str | None = None,
) -> str:
    """Build canonical ``azo://panel/<panel_id>[/tab/<tab_id>][/item/<item_id>]`` URI."""
    pid = str(panel_id or "").strip()
    parts = [f"azo://panel/{quote(pid, safe='._-')}"]
    if tab_id is not None and str(tab_id).strip():
        parts.append(f"tab/{quote(str(tab_id).strip(), safe='._-')}")
    if item_id is not None and str(item_id).strip():
        parts.append(f"item/{quote(str(item_id).strip(), safe='._-')}")
    return "/".join(parts)
