"""Mode hook for the visible ``science-verifier`` RLM worker."""

from __future__ import annotations

from typing import Any


def register_features(builder: Any, *, config: Any) -> None:
    """Keep the full ``rlm`` toolset (web search, terminal, buffers, finish_rlm), without the RLM corpus bridge."""
    del config
    if hasattr(builder, "has") and builder.has("science_rlm_bridge"):
        builder.remove("science_rlm_bridge")
