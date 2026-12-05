"""Mode hook for the visible ``science-verifier`` RLM worker."""

from __future__ import annotations

from typing import Any


def register_features(builder: Any, *, config: Any) -> None:
    """Keep the full ``rlm`` toolset (web search, terminal, buffers, finish_rlm)."""
    del builder, config
