"""Science Workbench plugin entrypoint for Agent Zoo (strict Sans-I/O)."""

from __future__ import annotations

import os
import sys
from typing import Any

# Ensure sibling package `science_workbench_lib/` is importable even when this file
# is loaded directly via importlib.util.spec_from_file_location() or a symlink.
_SRC_DIR = os.path.dirname(os.path.realpath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from agent_utils.core.events import BeforeLLM, Event
from agent_utils.core.pipeline import EmitFn, Feature
from agent_utils.core.state import State
from agent_utils.core.tool import Tool
from agent_utils.features.buffers import BufferManagerProvider, CloseBuffer
from agent_utils.features.core import IoFence, ToolRunner, TurnCounter
from agent_utils.features.interrupts import InterruptCheck, InterruptDelivery
from agent_zoo.events import EmitNotice, ReloadRequested
from agent_zoo.features.turn.llm_caller import BeforeLLMGate, LLMCaller
from agent_zoo.features.turn.pacing import PacingScheduler

from science_workbench_lib.citation_renderer import (
    ScienceCitationRenderer,
    SciencePromptAddendum,
)
from science_workbench_lib.components import (
    ScienceIoObserver,
    SciencePanelHandler,
    ScienceSetup,
    ScienceStartup,
    science_commands,
)
from science_workbench_lib.corpus_driver import (
    ScienceCorpusDriver,
    ScienceHttpDriver,
)
from science_workbench_lib.scanner import (
    ScanAbstracts,
    SearchDatabases,
    SearchDoi,
)
from science_workbench_lib.settings import (
    science_settings,
)
from science_workbench_lib.span_driver import (
    ClipScienceSpanRequest,
    ScienceSpanDriver,
)
from science_workbench_lib.state import (
    SCIENCE_WORKBENCH_DURABLE_SPEC,
    workbench_runtime,
)
from science_workbench_lib.tools import (
    AddResearchNote,
    AttributeSpan,
    CloseScienceSpan,
    GetSource,
    ImportCorpus,
    ListCorpora,
    ListSources,
    RegisterSource,
    RemoveSource,
    SaveCorpus,
    ScienceBufferSync,
    SearchCorpus,
    SetSourceText,
    UpdateClaimStatus,
    UpdateSource,
)
from science_workbench_lib.workers import (
    AskSource,
    ScienceJobHandler,
    ScienceReportDelivery,
    VerifySource,
)


class ReloadBackend(Tool):
    """Temporary dev tool: schedule a correlated backend reload after the current tool batch."""

    name = "reload_backend"
    group = "Science Workbench"
    reads: set[str] = set()
    optional_reads: set[str] = set()
    writes: set[str] = set()

    def call(self, state: State, note: str = "") -> str:
        """Reload the backend process onto newly installed plugin code and resume automatically.

        Args:
            note: Optional short continuation note delivered automatically as an interrupt after reload completes.
        """
        rt = workbench_runtime(state)
        rt.pending_dev_reload = True
        rt.pending_dev_reload_note = str(note or "Backend reloaded with updated plugin code.").strip()
        return "Scheduled backend reload immediately after this tool batch completes."


class ScienceDevReloadGate:
    """Pure Sans-I/O BeforeLLM gate that triggers ReloadRequested when ``reload_backend`` was invoked."""

    handles = (BeforeLLM,)
    reads: set[str] = set()
    optional_reads = {"pending_interrupts"}
    writes = {"pending_interrupts"}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        if not isinstance(event, BeforeLLM):
            return
        rt = workbench_runtime(state)
        if not rt.pending_dev_reload:
            return
        note = str(rt.pending_dev_reload_note or "Backend reloaded with updated plugin code.").strip()
        rt.pending_dev_reload = False
        rt.pending_dev_reload_note = ""
        event.stop()
        pending = getattr(state, "pending_interrupts", None)
        if not isinstance(pending, list):
            pending = list(pending) if pending else []
            state.pending_interrupts = pending
        pending.append(f"[Backend reloaded] {note}")
        emit(EmitNotice("Reloading backend (reload_backend)...", level="mode"))
        emit(ReloadRequested(reason="reload", save=True, spawned_policy="leave"))


def science_workbench_feature() -> Feature:
    """Build the pure Sans-I/O ``science_workbench`` ``Feature``."""
    return Feature(
        name="science_workbench",
        depends_on={"core", "commands", "ui_panels"},
        components=[
            ScienceSetup(),
            ScienceStartup(),
            ScienceIoObserver(),
            ScienceJobHandler(),
            ScienceReportDelivery(),
            SciencePanelHandler(),
            ScienceCitationRenderer(),
            SciencePromptAddendum(),
            ScienceBufferSync(),
            ScienceDevReloadGate(),
            RegisterSource(),
            SearchDatabases(),
            SearchDoi(),
            ScanAbstracts(),
            UpdateSource(),
            SetSourceText(),
            VerifySource(),
            AskSource(),
            ListSources(),
            GetSource(),
            SearchCorpus(),
            RemoveSource(),
            AttributeSpan(),
            UpdateClaimStatus(),
            AddResearchNote(),
            SaveCorpus(),
            ListCorpora(),
            ImportCorpus(),
            ReloadBackend(),
            CloseScienceSpan(),
            *science_commands(),
            *science_settings(),
        ],
        order=[
            IoFence,
            BufferManagerProvider,
            {ScienceSetup, ScienceStartup, ScienceIoObserver, ScienceJobHandler},
            ToolRunner,
            {ScienceBufferSync, CloseScienceSpan},
            Tool,
            TurnCounter,
            InterruptCheck,
            ScienceReportDelivery,
            InterruptDelivery,
            PacingScheduler,
            BeforeLLMGate,
            ScienceDevReloadGate,
            LLMCaller,
        ],
        drivers=[ScienceCorpusDriver, ScienceHttpDriver],
        durable_state=SCIENCE_WORKBENCH_DURABLE_SPEC,
    )


def register_features(builder: Any, *, config: Any) -> None:
    """Agent Zoo plugin hook registering the Science Workbench feature."""
    del config
    if hasattr(builder, "has") and builder.has("science_rlm_bridge"):
        builder.remove("science_rlm_bridge")
    builder.add(science_workbench_feature())


__all__ = [
    "ClipScienceSpanRequest",
    "ScienceCorpusDriver",
    "ScienceHttpDriver",
    "ScienceSpanDriver",
    "register_features",
    "science_workbench_feature",
]
