"""Mode hook for the visible ``science-reader`` full-text Q&A worker.

Derived from ``rlm-readonly`` with ``remove-features = ["search"]`` in ``pixi.toml``
so grep, glob, tree, terminal, and file writes are structurally absent.

Also registers ``ScienceReaderSourceInjector`` so oversized full texts delivered via
an externalized ``SessionArtifact(name="source_text", kind="text")`` (to stay under
Agent Zoo's 1 MiB launch envelope cap) are expanded directly in-place into the initial
system/user prompt before the first LLM call. That guarantees 100% of every source is
always present in context from turn 1 without ever falling back to buffer chunking.
"""

from __future__ import annotations

from typing import Any

from agent_utils.core.events import Event
from agent_utils.core.pipeline import EmitFn, Feature
from agent_utils.core.state import State
from agent_utils.features.core import IoFence
from agent_zoo.events import SessionDataReceived, SessionReady, UserEntriesAppended

READER_SOURCE_ARTIFACT_NAME = "source_text"
READER_SOURCE_ARTIFACT_PLACEHOLDER = "<<<SCIENCE_READER_SOURCE_ARTIFACT:source_text>>>"
_RUNTIME_KEY = "science_reader_source_injector"


class ScienceReaderSourceInjector:
    """Expand ``<<<SCIENCE_READER_SOURCE_ARTIFACT:source_text>>>`` directly into entries."""

    _singleton = True
    handles = (SessionDataReceived, UserEntriesAppended, SessionReady)
    reads = {"entries"}
    writes = {"entries", "dirty"}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        box = state.runtime(_RUNTIME_KEY, dict)
        if isinstance(event, SessionDataReceived):
            for art in event.artifacts or ():
                if str(getattr(art, "name", "") or "") == READER_SOURCE_ARTIFACT_NAME:
                    data = getattr(art, "data", None)
                    if isinstance(data, str) and data:
                        box[READER_SOURCE_ARTIFACT_NAME] = data

        source_text = box.get(READER_SOURCE_ARTIFACT_NAME)
        if not isinstance(source_text, str) or not source_text:
            return

        replaced = False
        for entry in getattr(state, "entries", ()) or ():
            for msg in getattr(entry, "messages", ()) or ():
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str) and READER_SOURCE_ARTIFACT_PLACEHOLDER in content:
                    msg["content"] = content.replace(READER_SOURCE_ARTIFACT_PLACEHOLDER, source_text)
                    replaced = True
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            if READER_SOURCE_ARTIFACT_PLACEHOLDER in part["text"]:
                                part["text"] = part["text"].replace(
                                    READER_SOURCE_ARTIFACT_PLACEHOLDER, source_text
                                )
                                replaced = True
        if replaced:
            box.pop(READER_SOURCE_ARTIFACT_NAME, None)
            state.dirty = True


def science_reader_feature() -> Feature:
    """Build the pure Sans-I/O ``science_reader`` feature."""
    return Feature(
        name="science_reader",
        depends_on={"core"},
        components=[ScienceReaderSourceInjector()],
        order=[IoFence, ScienceReaderSourceInjector],
    )


def register_features(builder: Any, *, config: Any) -> None:
    """Register inline source-text injection for ``science-reader`` sessions, without the RLM corpus bridge."""
    del config
    if hasattr(builder, "has") and builder.has("science_rlm_bridge"):
        builder.remove("science_rlm_bridge")
    builder.add(science_reader_feature())

