"""Conditional Science Workbench bridge for RLM sub-agent sessions (strict Sans-I/O).

Loaded on ``rlm`` / ``rlm-readonly`` pipelines via ``[tool.agent-zoo.plugin]``.
At session startup (``SessionReady`` / ``SessionRestored``), inspects the inherited
``root_session_id`` (propagated across arbitrary ``science -> rlm -> rlm`` nesting depths):

- If the root session has an active ``science``-mode binding, activates live CAS-backed
  Science Workbench corpus tools (and ``verify_source`` / ``ask_source`` on read-write RLMs)
  sharing the exact same underlying corpus and tree-scoped verifier concurrency cap.
- If the root session is NOT a ``science``-mode session (or this session is itself
  ``science-reader`` / ``science-verifier`` / ``science``), every science tool reports
  ``available(state) == False`` and zero prompt text is injected.

Tool availability is resolved under a startup turn blocker BEFORE turn 1 so ``tool_schemas``
and ``entries[0]`` remain byte-identical across turns (preserving LLM prompt caching).
"""

from __future__ import annotations

from collections.abc import Mapping
import os
import sys
from typing import Any

# Ensure sibling package `science_workbench_lib/` is importable even when loaded by file path.
_SRC_DIR = os.path.dirname(os.path.realpath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from agent_utils.core.events import (
    Event,
    InputReceived,
    IoCompleted,
    IoFailed,
    IoInterrupted,
    RenderRequested,
    RunToolCall,
    SessionRestored,
    TurnSettled,
)
from agent_utils.core.pipeline import EmitFn, Feature
from agent_utils.core.state import MODEL_RENDER_CHANNEL, State
from agent_utils.core.tool import Tool
from agent_utils.features.buffers import BufferManagerProvider
from agent_utils.features.core import IoFence, RenderTransformRegistrar, ToolRunner, TurnCounter
from agent_utils.features.interrupts import InterruptCheck, InterruptDelivery
from agent_zoo.core.feature_state import rlm_state, session_contract, session_state
from agent_zoo.durability import acquire_turn_blocker, release_turn_blocker
from agent_zoo.events import HistoryEdited, PacingCheck, SessionReady, UserEntriesAppended
from agent_zoo.features.turn.pacing import PacingScheduler

from science_workbench_lib.config import ScienceWorkbenchConfig, format_local_tools_guidance
from science_workbench_lib.corpus_driver import (
    ResolveScienceBindingRequest,
    ScienceCorpusDriver,
    ScienceHttpDriver,
)
from science_workbench_lib.parent_transcript import (
    handle_parent_transcript_write_event,
    submit_parent_transcript_mirror,
)
from science_workbench_lib.scanner import (
    ScanAbstracts,
    SearchDatabases,
    SearchDoi,
)
from science_workbench_lib.state import (
    SCIENCE_WORKBENCH_DURABLE_SPEC,
    apply_cas_snapshot,
    bind_science_namespaces,
    science_tools_available,
    workbench_config,
    workbench_runtime,
    workbench_state,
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
    _project_name,
    _state_root_str,
)
from science_workbench_lib.workers import (
    AskSource,
    ScienceJobHandler,
    ScienceReportDelivery,
    VerifySource,
    ensure_science_job_provider,
)

_BINDING_BLOCKER_KEY = "science_rlm_binding"
_TAG_RESOLVE_BINDING = "science_resolve_binding"
_EXCLUDED_MODES = frozenset({"science", "science-verifier", "science-reader"})
_READONLY_MODES = frozenset({"rlm-readonly", "rlm_readonly"})


def _resolve_inherited_root_session_id(state: State) -> str:
    """Resolve the tree's root session ID from contract, RLM state, or parent metadata."""
    try:
        if "core.session_contract" in state.features:
            contract = session_contract(state)
            if contract is not None and contract.root_session_id:
                return str(contract.root_session_id).strip()
    except Exception:
        pass
    try:
        r_root = str(rlm_state(state).root_session_id or "").strip()
        if r_root:
            return r_root
    except Exception:
        pass
    try:
        smeta = session_state(state)
        parent = str(smeta.parent_session_id or "").strip()
        own = str(smeta.session_id or "").strip()
        if parent and parent != own:
            return parent
    except Exception:
        pass
    return ""


class ScienceRlmBridgeStartup:
    """Resolve root science binding before turn 1 so RLM corpus tools activate cache-safely."""

    handles = (SessionReady, SessionRestored, IoCompleted, IoFailed, IoInterrupted)
    optional_reads = {"buffer_manager", "config"}
    writes: set[str] = set()
    init: dict[str, Any] = {}

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        rt = workbench_runtime(state)
        rt.is_rlm_bridge = True

        if isinstance(event, (SessionReady, SessionRestored)):
            self._handle_startup(state, emit)
            return

        if isinstance(event, IoInterrupted):
            if event.op_id in rt.binding_ops:
                rt.binding_ops.pop(event.op_id, None)
                release_turn_blocker(state, _BINDING_BLOCKER_KEY)
            return

        if isinstance(event, (IoCompleted, IoFailed)):
            kind = rt.binding_ops.get(event.op_id)
            if kind != "resolve_binding":
                return
            rt.binding_ops.pop(event.op_id, None)
            event.stop()
            self._handle_binding_resolved(event, state, emit)

    @staticmethod
    def _handle_startup(state: State, emit: EmitFn) -> None:
        del emit
        rt = workbench_runtime(state)
        workbench_state(state)

        try:
            mode_name = str(session_state(state).mode_name or "").strip().lower()
        except Exception:
            mode_name = ""

        if mode_name in _EXCLUDED_MODES:
            rt.rlm_binding_checked = True
            rt.rlm_science_bound = False
            release_turn_blocker(state, _BINDING_BLOCKER_KEY)
            return

        rt.rlm_readonly = mode_name in _READONLY_MODES
        root_sid = _resolve_inherited_root_session_id(state)
        if not root_sid:
            rt.rlm_binding_checked = True
            rt.rlm_science_bound = False
            release_turn_blocker(state, _BINDING_BLOCKER_KEY)
            return

        # Coalesce duplicate in-flight binding lookups.
        if any(k == "resolve_binding" for k in rt.binding_ops.values()):
            return

        rt.root_session_id = root_sid
        acquire_turn_blocker(state, _BINDING_BLOCKER_KEY, "resolving science workbench root binding")
        op_id = state.io.submit(
            ResolveScienceBindingRequest(
                state_root=_state_root_str(state),
                project_name=_project_name(state),
                root_session_id=root_sid,
            ),
            tag=_TAG_RESOLVE_BINDING,
            meta={"root_session_id": root_sid},
        )
        rt.binding_ops[op_id] = "resolve_binding"

    @staticmethod
    def _handle_binding_resolved(
        event: IoCompleted | IoFailed,
        state: State,
        emit: EmitFn,
    ) -> None:
        rt = workbench_runtime(state)
        rt.rlm_binding_checked = True
        try:
            if isinstance(event, IoCompleted) and isinstance(event.value, Mapping) and event.value.get("bound") is True:
                val = event.value
                durable = workbench_state(state)
                rt.rlm_science_bound = True
                rt.root_session_id = str(val.get("root_session_id") or rt.root_session_id)
                ckey = str(val.get("corpus_key") or rt.root_session_id).strip()
                if ckey:
                    durable.corpus_key = ckey
                if isinstance(val.get("config"), Mapping):
                    rt.config = ScienceWorkbenchConfig.from_dict(val["config"])
                    rt.config_path = str(val.get("config_path") or "")
                    rt.config_warning = str(val.get("warning") or "")
                    rt.config_loaded = True
                if val.get("manifest") is not None:
                    apply_cas_snapshot(
                        state,
                        cas_version=int(val.get("cas_version") or 0),
                        manifest=val.get("manifest"),
                        blobs=val.get("blobs") or {},
                    )
                bind_science_namespaces(state)
                ensure_science_job_provider(state)
            else:
                rt.rlm_science_bound = False
        finally:
            release_turn_blocker(state, _BINDING_BLOCKER_KEY)

        emit(RenderRequested(channels=(MODEL_RENDER_CHANNEL,)))
        emit(PacingCheck(reason="science_rlm_binding_resolved"))


class ScienceRlmPromptAddendum(RenderTransformRegistrar):
    """Inject static shared-corpus guidance into ``MODEL_RENDER_CHANNEL`` only for science-descended RLMs.

    Cache-stability invariant: ``state.entries[0]`` never interpolates mutable corpus counts
    or keys, and only activates when ``rt.rlm_science_bound`` was settled before turn 1.
    """

    handles = (RenderRequested,)
    reads = {"entries"}
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        assert isinstance(event, RenderRequested)
        if event.channels is not None and MODEL_RENDER_CHANNEL not in event.channels:
            return
        if not state.entries:
            return
        if not science_tools_available(state, write=False, bridge_only=True):
            return
        state.entries[0].append_render_transform(
            MODEL_RENDER_CHANNEL,
            self._transform,
            name="science workbench rlm corpus bridge",
        )

    @staticmethod
    def _transform(messages: list[dict[str, Any]], state: State) -> list[dict[str, Any]]:
        if not messages or not science_tools_available(state, write=False, bridge_only=True):
            return messages
        rt = workbench_runtime(state)
        cfg = workbench_config(state)
        if rt.rlm_readonly:
            body = (
                "## Shared Science Workbench Corpus (Read-Only Access)\n\n"
                "You were launched from a **Science Workbench** research tree and have live read-only access "
                "to the shared corpus:\n"
                "- **Search & inspect:** `search_corpus`, `list_sources`, `get_source`, `list_corpora`, `scan_abstracts`.\n"
                "- **Live readonly buffers (`view` / `grep`):** `science_sources`, `science_spans`, `science_notes`, "
                "`ref_<src_id>_fulltext`, `ref_<src_id>_abstract`, `scispan_<span_id>`, `scinote_<note_id>`.\n"
                "- Cite registered items as bare tokens (`[src_01]`, `[span_01]`, `[note_01]`); never fabricate IDs."
            )
        else:
            tools_block = format_local_tools_guidance(cfg, config_path=rt.config_path)
            body = (
                "## Shared Science Workbench Corpus (Live CAS Access)\n\n"
                "You were launched from a **Science Workbench** research tree and share live CAS-backed access "
                "to the primary session's corpus (your additions and edits are immediately visible to the parent "
                "and sibling workers):\n"
                "- **Search first to avoid duplicates:** `search_corpus`, `list_sources`, `get_source`, and live "
                "readonly buffers (`science_sources`, `science_spans`, `science_notes`, `ref_<src_id>_fulltext`, "
                "`ref_<src_id>_abstract`, `scispan_<span_id>`, `scinote_<note_id>`).\n"
                "- **Discover, triage & register:** use `search_databases` (OpenAlex/arXiv/Crossref + citation snowballing), "
                "`search_doi` (Crossref/DataCite), and `scan_abstracts` (two-phase plan -> execute single-abstract triage) "
                "to harvest and shortlist candidates; use `register_source` for ad-hoc sources and "
                "`verify_source(source_id)` for independent verification + full-text acquisition (never self-certify; "
                "verifiers queue automatically under the tree concurrency cap).\n"
                "- **Full-text reading & provenance:** use `ask_source(source_id, questions=[...])` for deep full-text "
                "paper Q&A, `attribute_span` to anchor quantitative claims verbatim with regex spans, and "
                "`add_research_note` for synthesis observations.\n"
                "- Cite registered items as bare tokens (`[src_01]`, `[span_01]`, `[note_01]`); never construct `azo://` links.\n\n"
                f"{tools_block}"
            )
        first = dict(messages[0])
        first["content"] = f"{first.get('content', '')}\n\n{body}"
        return [first, *messages[1:]]


class ScienceRlmTranscriptMirror:
    """Keep a science-descended RLM parent's prose transcript mirrored for any ``science-reader`` it spawns."""

    handles = (
        InputReceived,
        UserEntriesAppended,
        HistoryEdited,
        RunToolCall,
        TurnSettled,
        IoCompleted,
        IoFailed,
        IoInterrupted,
    )
    reads: set[str] = set()
    writes: set[str] = set()

    def handle(self, event: Event, state: State, emit: EmitFn) -> None:
        del emit
        if handle_parent_transcript_write_event(event, state):
            return
        if isinstance(event, (IoCompleted, IoFailed, IoInterrupted)):
            return
        if science_tools_available(state, write=True, bridge_only=True):
            submit_parent_transcript_mirror(state)


def _bridge_tool(tool: Any) -> Any:
    tool._bridge_only = True
    return tool


def science_rlm_bridge_feature() -> Feature:
    """Build the pure Sans-I/O conditional Science Workbench RLM bridge ``Feature``."""
    return Feature(
        name="science_rlm_bridge",
        depends_on={"core"},
        components=[
            ScienceRlmBridgeStartup(),
            ScienceRlmTranscriptMirror(),
            ScienceRlmPromptAddendum(),
            ScienceJobHandler(),
            ScienceReportDelivery(),
            ScienceBufferSync(),
            _bridge_tool(RegisterSource()),
            _bridge_tool(SearchDatabases()),
            _bridge_tool(SearchDoi()),
            _bridge_tool(ScanAbstracts()),
            _bridge_tool(UpdateSource()),
            _bridge_tool(SetSourceText()),
            _bridge_tool(VerifySource()),
            _bridge_tool(AskSource()),
            _bridge_tool(ListSources()),
            _bridge_tool(GetSource()),
            _bridge_tool(SearchCorpus()),
            _bridge_tool(RemoveSource()),
            _bridge_tool(AttributeSpan()),
            _bridge_tool(UpdateClaimStatus()),
            _bridge_tool(AddResearchNote()),
            _bridge_tool(SaveCorpus()),
            _bridge_tool(ListCorpora()),
            _bridge_tool(ImportCorpus()),
            CloseScienceSpan(),
        ],
        order=[
            IoFence,
            BufferManagerProvider,
            {ScienceRlmBridgeStartup, ScienceRlmTranscriptMirror, ScienceJobHandler},
            ToolRunner,
            {ScienceBufferSync, CloseScienceSpan},
            Tool,
            TurnCounter,
            InterruptCheck,
            ScienceReportDelivery,
            InterruptDelivery,
            PacingScheduler,
        ],
        drivers=[ScienceCorpusDriver, ScienceHttpDriver],
        durable_state=SCIENCE_WORKBENCH_DURABLE_SPEC,
    )


def register_features(builder: Any, *, config: Any) -> None:
    """Agent Zoo plugin hook registering the conditional Science Workbench RLM bridge.

    Only attaches to RLM pipelines (those containing ``rlm_child``) and never attaches
    to ``science``, ``science-verifier``, or ``science-reader`` mode pipelines.
    """
    del config
    if hasattr(builder, "has"):
        if not builder.has("rlm_child"):
            return
        if builder.has("science_workbench") or builder.has("science_reader") or builder.has("science_verifier"):
            return
    builder.add(science_rlm_bridge_feature())


__all__ = [
    "ScienceRlmBridgeStartup",
    "ScienceRlmPromptAddendum",
    "register_features",
    "science_rlm_bridge_feature",
]
