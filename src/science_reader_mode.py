"""Mode hook for the visible ``science-reader`` full-text Q&A worker.

Derived from ``rlm-readonly`` with ``remove-features = ["search"]`` in ``pixi.toml``
so grep, glob, tree, terminal, and file writes are structurally absent.
"""

from __future__ import annotations

from typing import Any


def register_features(builder: Any, *, config: Any) -> None:
    """No extra tools needed; structural restrictions live in mode definition."""
    del builder, config
