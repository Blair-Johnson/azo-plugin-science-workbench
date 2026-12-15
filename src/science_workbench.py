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

from agent_utils.core.pipeline import Feature
from agent_utils.core.tool import Tool
from agent_utils.features.buffers import BufferManagerProvider, CloseBuffer
from agent_utils.features.core import IoFence, ToolRunner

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
    VerifySource,
)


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
            SciencePanelHandler(),
            ScienceCitationRenderer(),
            SciencePromptAddendum(),
            ScienceBufferSync(),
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
