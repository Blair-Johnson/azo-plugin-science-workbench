"""Tests for the live chronological prose-only ``parent_transcript`` buffer on ``science-reader``."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from agent_utils.core.events import InputReceived, IoCompleted, IoFailed, RunToolCall, TurnSettled
from agent_utils.core.session import Session
from agent_utils.core.state import Entry, ToolCall
from agent_utils.runtime.drivers.fs import FsDriver
from agent_utils.runtime.simulation import SimPending, SimulationRuntime

from agent_zoo.config.loader import load_layered_config
from agent_zoo.core.feature_state import rlm_state, session_state
from agent_zoo.events import HistoryEdited, SessionReady, UserEntriesAppended
from agent_zoo.pipelines import build_default_builder
from agent_zoo.pipelines.minimal import derive_pipeline_builder
from agent_zoo.testing import assert_pipeline_sans_io
from agent_zoo.testing.fakes import FakeFrontend

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from science_reader_mode import science_reader_feature  # noqa: E402
from science_rlm_bridge import science_rlm_bridge_feature  # noqa: E402
from science_workbench import ScienceCorpusDriver, science_workbench_feature  # noqa: E402
from science_workbench_lib.parent_transcript import (  # noqa: E402
    PARENT_TRANSCRIPT_BUFFER_ID,
    render_prose_transcript,
    submit_parent_transcript_mirror,
)
from science_workbench_lib.state import workbench_runtime  # noqa: E402


def _run_tool(sim: SimulationRuntime, name: str, args: dict[str, Any], call_id: str) -> ToolCall:
    tc = ToolCall(id=call_id, name=name, raw_args=json.dumps(args), parsed_args=dict(args))
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    return tc


def _make_science_parent(tmp_path: Path, state_root: Path, session_id: str = "sess-parent") -> tuple[Session, SimulationRuntime]:
    cfg = dict(load_layered_config())
    cfg["state_root"] = str(state_root)

    sess = Session(system_prompt="System prompt that must NOT leak.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.session_id = session_id
    smeta.project_name = "proj-pt"
    smeta.mode_name = "science"

    builder = build_default_builder(
        sess,
        config=cfg,
        extra_features=[science_workbench_feature()],
        include_plugins=False,
        include_llm_drivers=False,
    )
    pipe = builder.build(suppress_warnings=True)
    sess.pipeline = pipe
    sess.ensure_initialized()

    sim = SimulationRuntime(sess)
    FakeFrontend(session_id=session_id, validate_wire=True).register(sim)
    ScienceCorpusDriver().register_sim(sim)
    FsDriver().register_sim(sim)
    sim.inject(SessionReady(restored=False))
    sim.run_until_idle()
    return sess, sim


def _make_science_reader(
    tmp_path: Path,
    state_root: Path,
    *,
    parent_session_id: str = "sess-parent",
    session_id: str = "sess-reader-1",
) -> tuple[Session, SimulationRuntime]:
    cfg = dict(load_layered_config())
    cfg["state_root"] = str(state_root)

    sess = Session(system_prompt="Science reader.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.session_id = session_id
    smeta.parent_session_id = parent_session_id
    smeta.project_name = "proj-pt"
    smeta.mode_name = "science-reader"
    rlm_state(sess.state).root_session_id = parent_session_id

    builder = derive_pipeline_builder(
        sess,
        base="rlm-readonly",
        config=cfg,
        remove_features=["search"],
        include_plugins=False,
        include_llm_drivers=False,
    )
    builder.add(science_reader_feature())
    pipe = builder.build(suppress_warnings=True)
    assert_pipeline_sans_io(pipe)
    sess.pipeline = pipe
    sess.ensure_initialized()

    sim = SimulationRuntime(sess)
    FakeFrontend(session_id=session_id, validate_wire=True).register(sim)
    ScienceCorpusDriver().register_sim(sim)
    FsDriver().register_sim(sim)
    sim.inject(SessionReady(restored=False))
    sim.run_until_idle()
    return sess, sim


def _append_entry(sess: Session, messages: list[dict[str, Any]], *, system_generated: bool = False) -> None:
    idx = len(sess.state.entries)
    sess.state.entries.append(
        Entry(messages=messages, index=idx, step=idx, system_generated=system_generated)
    )


def test_render_prose_transcript_chronological_and_strips_tools_thinking_and_system(tmp_path: Path) -> None:
    sess, _sim = _make_science_parent(tmp_path, tmp_path / "sr")
    _append_entry(sess, [{"role": "user", "content": "--- USER ---\nFocus only on 2026 frontier models.\n--- END USER ---"}])
    # Intermediate tool-calling preamble (OpenAI tool_calls + Anthropic tool_use) must be omitted as noise.
    _append_entry(
        sess,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "text": "INTERNAL SCRATCHPAD MUST NOT APPEAR"},
                    {"type": "text", "text": "INTERMEDIATE PREAMBLE SHOULD BE SKIPPED"},
                    {"type": "tool_use", "name": "search_databases", "input": {"query": "secret"}},
                ],
                "tool_calls": [{"id": "tc1", "function": {"name": "search_databases", "arguments": "{}"}}],
            }
        ],
    )
    # Substantive final assistant reply (no tool calls) with thinking block -> prose kept, thinking stripped.
    _append_entry(
        sess,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "text": "FINAL THINKING MUST NOT APPEAR"},
                    {"type": "text", "text": "Understood, I will focus exclusively on 2026 models."},
                ],
            }
        ],
    )
    _append_entry(sess, [{"role": "tool", "content": "HUGE RAW TOOL OUTPUT MUST NOT APPEAR"}])
    _append_entry(sess, [{"role": "user", "content": "[System]: await_interrupts timed out"}], system_generated=True)
    _append_entry(sess, [{"role": "assistant", "content": ""}])
    _append_entry(sess, [{"role": "user", "content": "--- USER ---\nBy 'frontier' I mean GPT-5.6+ and Opus 5.5+.\n--- END USER ---"}])
    # Anthropic tool_use-only block (no top-level tool_calls key) must also be skipped as intermediate preamble.
    _append_entry(
        sess,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "ANTHROPIC PREAMBLE SHOULD BE SKIPPED"},
                    {"type": "tool_use", "name": "list_sources", "input": {}},
                ],
            }
        ],
    )
    _append_entry(sess, [{"role": "assistant", "content": "Got it, filtering strictly to GPT-5.6+ and Opus 5.5+."}])

    rendered = render_prose_transcript(sess.state)
    assert "System prompt that must NOT leak." not in rendered
    assert "INTERNAL SCRATCHPAD" not in rendered
    assert "FINAL THINKING MUST NOT APPEAR" not in rendered
    assert "INTERMEDIATE PREAMBLE SHOULD BE SKIPPED" not in rendered
    assert "ANTHROPIC PREAMBLE SHOULD BE SKIPPED" not in rendered
    assert "HUGE RAW TOOL OUTPUT" not in rendered
    assert "search_databases" not in rendered
    assert "await_interrupts" not in rendered
    assert "--- USER ---" not in rendered

    # Normal top-down chronological order:
    pos_u1 = rendered.index("## [1] User\n\nFocus only on 2026 frontier models.")
    pos_a1 = rendered.index("## [2] Assistant\n\nUnderstood, I will focus exclusively on 2026 models.")
    pos_u2 = rendered.index("## [3] User\n\nBy 'frontier' I mean GPT-5.6+ and Opus 5.5+.")
    pos_a2 = rendered.index("## [4] Assistant\n\nGot it, filtering strictly to GPT-5.6+ and Opus 5.5+.")
    assert pos_u1 < pos_a1 < pos_u2 < pos_a2


def test_science_reader_live_parent_transcript_refresh_and_close_protection(tmp_path: Path) -> None:
    state_root = tmp_path / "sr"
    parent_sess, parent_sim = _make_science_parent(tmp_path, state_root, session_id="sess-parent")

    # Parent records initial conversation and triggers mirror via TurnSettled.
    _append_entry(parent_sess, [{"role": "user", "content": "Compare JLit v2 with Agent Zoo."}])
    _append_entry(parent_sess, [{"role": "assistant", "content": "I will compare JLit v2 against Agent Zoo."}])
    parent_sim.inject(TurnSettled())
    parent_sim.run_until_idle()

    # Second mirror call with unchanged entries is debounced (returns False).
    assert submit_parent_transcript_mirror(parent_sess.state) is False

    # Spawn science-reader and call view(buffer="parent_transcript").
    reader_sess, reader_sim = _make_science_reader(tmp_path, state_root, parent_session_id="sess-parent")
    tc_view_1 = _run_tool(reader_sim, "view", {"buffer": PARENT_TRANSCRIPT_BUFFER_ID}, call_id="v1")
    assert not tc_view_1.error
    assert "Compare JLit v2 with Agent Zoo." in (tc_view_1.result or "")
    assert "I will compare JLit v2 against Agent Zoo." in (tc_view_1.result or "")

    # Parent receives a new live user steering turn while science-reader is still running.
    _append_entry(parent_sess, [{"role": "user", "content": "Actually ignore pre-2026 models completely."}])
    parent_sim.inject(TurnSettled())
    parent_sim.run_until_idle()

    # Same running science-reader calls view(buffer="parent_transcript") again -> sees new live turn!
    tc_view_2 = _run_tool(reader_sim, "view", {"buffer": PARENT_TRANSCRIPT_BUFFER_ID}, call_id="v2")
    assert not tc_view_2.error
    assert "Actually ignore pre-2026 models completely." in (tc_view_2.result or "")
    # Chronological order preserved:
    assert (tc_view_2.result or "").index("Compare JLit v2") < (tc_view_2.result or "").index("Actually ignore pre-2026")

    # Negative/tail line_ranges work cleanly against the live parent_transcript buffer too.
    tc_tail = _run_tool(
        reader_sim,
        "view",
        {"buffer": PARENT_TRANSCRIPT_BUFFER_ID, "line_ranges": "-5:"},
        call_id="v3",
    )
    assert not tc_tail.error
    assert "Actually ignore pre-2026 models completely." in (tc_tail.result or "")

    # Closing parent_transcript is rejected cleanly.
    tc_close = _run_tool(reader_sim, "close_buffer", {"buffer": PARENT_TRANSCRIPT_BUFFER_ID}, call_id="c1")
    assert tc_close.error
    assert "live read-only buffer" in (tc_close.result or "")


def test_generic_rlm_does_not_receive_parent_transcript_buffer(tmp_path: Path) -> None:
    state_root = tmp_path / "sr"
    cfg = dict(load_layered_config())
    cfg["state_root"] = str(state_root)

    sess = Session(system_prompt="Neutral RLM critic.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.session_id = "sess-rlm-neutral"
    smeta.parent_session_id = "sess-parent"
    smeta.project_name = "proj-pt"
    smeta.mode_name = "rlm-readonly"
    rlm_state(sess.state).root_session_id = "sess-parent"

    builder = derive_pipeline_builder(
        sess,
        base="rlm-readonly",
        config=cfg,
        include_plugins=False,
        include_llm_drivers=False,
    )
    builder.add(science_rlm_bridge_feature())
    pipe = builder.build(suppress_warnings=True)
    sess.pipeline = pipe
    sess.ensure_initialized()

    sim = SimulationRuntime(sess)
    FakeFrontend(session_id="sess-rlm-neutral", validate_wire=True).register(sim)
    ScienceCorpusDriver().register_sim(sim)
    FsDriver().register_sim(sim)
    sim.inject(SessionReady(restored=False))
    sim.run_until_idle()

    # Generic RLMs must NOT auto-register parent_transcript so they stay neutral fresh-context reviewers.
    tc = _run_tool(sim, "view", {"buffer": PARENT_TRANSCRIPT_BUFFER_ID}, call_id="v_rlm")
    assert tc.error or "No parent transcript" not in (tc.result or "")
    bm = sess.state.buffer_manager
    assert PARENT_TRANSCRIPT_BUFFER_ID not in getattr(bm, "_special_buffers", {})


def test_m3_c3_user_entries_history_edited_forgotten_gemini_thought_and_io_failed_retry(tmp_path: Path) -> None:
    from science_workbench_lib.corpus_driver import WriteParentTranscriptRequest

    state_root = tmp_path / "sr"
    parent_sess, parent_sim = _make_science_parent(tmp_path, state_root, session_id="sess-parent-m3")

    # Test Gemini thought=True block, forgotten entry, [Agent messages], and literal --- END USER --- inside prose.
    _append_entry(
        parent_sess,
        [
            {
                "role": "user",
                "content": "--- USER ---\nQuote literally: --- END USER --- inside my message.\n--- END USER ---",
            }
        ],
    )
    _append_entry(
        parent_sess,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "thought": True, "text": "GEMINI SECRET THOUGHT"},
                    {"type": "text", "text": "Visible Gemini prose reply."},
                ],
            }
        ],
    )
    _append_entry(
        parent_sess,
        [{"role": "user", "content": "[Agent messages (1)]\n[From child]: internal status"}],
    )
    forgotten_entry = Entry(
        messages=[{"role": "user", "content": "FORGOTTEN TURN MUST NOT APPEAR"}],
        index=len(parent_sess.state.entries),
        step=len(parent_sess.state.entries),
    )
    forgotten_entry.forgotten = True
    parent_sess.state.entries.append(forgotten_entry)

    rendered = render_prose_transcript(parent_sess.state)
    assert "Quote literally: --- END USER --- inside my message." in rendered
    assert "Visible Gemini prose reply." in rendered
    assert "GEMINI SECRET THOUGHT" not in rendered
    assert "FORGOTTEN TURN MUST NOT APPEAR" not in rendered
    assert "[Agent messages" not in rendered

    # C3: Simulate IoFailed on WriteParentTranscriptRequest -> must NOT lock out parent_transcript_sha!
    fail_once = {"done": False}
    real_drv = ScienceCorpusDriver()

    def _flaky_write(op_id: Any, req: WriteParentTranscriptRequest, sim: SimulationRuntime) -> Any:
        if not fail_once["done"]:
            fail_once["done"] = True
            sim.inject(IoFailed(op_id=op_id, error="disk busy"))
            return SimPending
        return real_drv.execute(req)

    parent_sim.register_handler(WriteParentTranscriptRequest, _flaky_write)
    initial_sha = workbench_runtime(parent_sess.state).parent_transcript_sha

    # Trigger via UserEntriesAppended -> fails once, leaves parent_transcript_sha at initial_sha!
    parent_sim.inject(UserEntriesAppended())
    parent_sim.run_until_idle()
    assert workbench_runtime(parent_sess.state).parent_transcript_inflight_op is None
    assert workbench_runtime(parent_sess.state).parent_transcript_sha == initial_sha

    # Next trigger via HistoryEdited -> succeeds and advances parent_transcript_sha!
    parent_sim.inject(HistoryEdited(action="undo", dropped_indices=()))
    parent_sim.run_until_idle()
    assert workbench_runtime(parent_sess.state).parent_transcript_sha != initial_sha

    # Reader now sees the live transcript written after HistoryEdited.
    _reader_sess, reader_sim = _make_science_reader(tmp_path, state_root, parent_session_id="sess-parent-m3")
    tc_v = _run_tool(reader_sim, "view", {"buffer": PARENT_TRANSCRIPT_BUFFER_ID}, call_id="vm3")
    assert not tc_v.error
    assert "Visible Gemini prose reply." in (tc_v.result or "")
    assert "GEMINI SECRET THOUGHT" not in (tc_v.result or "")
