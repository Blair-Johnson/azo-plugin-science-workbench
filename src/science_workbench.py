"""Science Workbench plugin entrypoint for Agent Zoo (pure Python stdlib, strict Sans-I/O)."""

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
from agent_utils.features.buffers import BufferManagerProvider, CloseBuffer
from agent_utils.features.core import IoFence, ToolRunner

from science_workbench_lib.components import (
    ScienceIoObserver,
    SciencePanelHandler,
    ScienceSetup,
    ScienceStartup,
    science_commands,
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
    ListSources,
    RegisterSource,
    RemoveSource,
    UpdateClaimStatus,
    UpdateSource,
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
            SciencePanelHandler(),
            RegisterSource(),
            UpdateSource(),
            ListSources(),
            GetSource(),
            RemoveSource(),
            AttributeSpan(),
            UpdateClaimStatus(),
            AddResearchNote(),
            CloseScienceSpan(),
            *science_commands(),
        ],
        order=[
            IoFence,
            BufferManagerProvider,
            {ScienceSetup, ScienceStartup, ScienceIoObserver},
            ToolRunner,
            CloseScienceSpan,
            CloseBuffer,
        ],
        drivers=[ScienceSpanDriver],
        durable_state=SCIENCE_WORKBENCH_DURABLE_SPEC,
    )


def register_features(builder: Any, *, config: Any) -> None:
    """Agent Zoo plugin hook registering the Science Workbench feature."""
    del config
    builder.add(science_workbench_feature())


__all__ = [
    "ClipScienceSpanRequest",
    "ScienceSpanDriver",
    "register_features",
    "science_workbench_feature",
]
