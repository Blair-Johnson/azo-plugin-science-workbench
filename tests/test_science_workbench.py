"""Comprehensive pytest suite for ``azo-plugin-science-workbench``."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

from agent_utils.core.events import (
    IoCompleted,
    IoFailed,
    IoProgress,
    RenderRequested,
    RunToolCall,
    SessionRestored,
)
from agent_utils.core.session import Session
from agent_utils.core.state import MODEL_RENDER_CHANNEL, Entry, ToolCall
from agent_utils.runtime.drivers.fs import FsDriver
from agent_utils.runtime.simulation import SimPending, SimulationRuntime

from agent_zoo.config.loader import load_layered_config
from agent_zoo.core.feature_state import session_state
from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
from agent_zoo.pipelines.minimal import derive_pipeline_builder
from agent_zoo.events import (
    AdoptSession,
    LiveSessionInfo,
    ObserveSession,
    SessionObservation,
    SessionReady,
    SessionSpawnResult,
    SlashCommand,
    SpawnSession,
    UiActionEvent,
)
from agent_zoo.features.ui_panels import UI_EFFECT_STATE_KEY
from agent_zoo.pipelines import build_default_builder
from agent_zoo.plugins.installer.files import validate_manifest_files
from agent_zoo.plugins.installer.ops import check_plugin
from agent_zoo.plugins.installer.records import load_plugin_manifest
from agent_zoo.plugins.loader import apply_plugin_files
from agent_zoo.testing import assert_pipeline_sans_io
from agent_zoo.testing.fakes import FakeFrontend

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ENTRY = REPO_ROOT / "src" / "science_workbench.py"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from science_workbench import (  # noqa: E402
    ScienceCorpusDriver,
    science_workbench_feature,
)
from science_workbench_lib.citation_renderer import expand_science_citations  # noqa: E402
from science_workbench_lib.config import (  # noqa: E402
    DEFAULT_OCR_COMMAND,
    DEFAULT_PDF_TEXT_COMMAND,
    ScienceWorkbenchConfig,
    materialize_and_load_config,
)
from science_workbench_lib.panels import build_catalog_panel, build_sources_panel  # noqa: E402
from science_workbench_lib.state import (  # noqa: E402
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    SCIENCE_WORKBENCH_DURABLE_SPEC,
    ref_abstract_buffer_id,
    ref_fulltext_buffer_id,
    span_buffer_id,
    workbench_runtime,
    workbench_state,
)


def _build_session(
    tmp_path: Path,
    *,
    via_file_loader: bool = False,
    start_drivers: bool = True,
    session_id: str = "sess-science-test",
    project_name: str = "proj-alpha",
    state_root: Path | None = None,
    extra_config: dict[str, Any] | None = None,
) -> tuple[Session, SimulationRuntime, FakeFrontend, ScienceCorpusDriver, FsDriver, list[tuple[Any, Any]]]:
    cfg = load_layered_config()
    eff_state_root = state_root or (tmp_path / "state_root")
    cfg = dict(cfg)
    cfg["state_root"] = str(eff_state_root)
    if extra_config:
        cfg.update(extra_config)

    sess = Session(system_prompt="Science workbench test.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.session_id = session_id
    smeta.project_name = project_name

    builder = build_default_builder(
        sess,
        config=cfg,
        extra_features=[] if via_file_loader else [science_workbench_feature()],
        include_plugins=False,
        include_llm_drivers=False,
    )
    if via_file_loader:
        apply_plugin_files(builder, [PLUGIN_ENTRY], session=sess, config=cfg, strict=True)
    pipe = builder.build(suppress_warnings=True)
    sess.pipeline = pipe
    sess.ensure_initialized()

    sim = SimulationRuntime(sess)
    frontend = FakeFrontend(session_id=session_id, validate_wire=True)
    frontend.register(sim)

    captured_session_ops: list[tuple[Any, Any]] = []

    def _capture_session_op(op_id: Any, req: Any, _sim: Any) -> Any:
        captured_session_ops.append((op_id, req))
        return SimPending

    for req_cls in (SpawnSession, ObserveSession, AdoptSession):
        sim.register_handler(req_cls, _capture_session_op)

    corpus_driver = ScienceCorpusDriver()
    fs_driver = FsDriver()
    if start_drivers:
        corpus_driver.register_sim(sim)
        fs_driver.register_sim(sim)
    return sess, sim, frontend, corpus_driver, fs_driver, captured_session_ops


def _run_tool(sim: SimulationRuntime, name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    tc = ToolCall(id=call_id, name=name, raw_args=json.dumps(args), parsed_args=dict(args))
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    return tc


def _read_buf(sess: Session, buffer_id: str) -> str:
    return sess.state.buffer_manager.resolve_for_read(sess.state, buffer_id).text


def _captured_of(captured: list[tuple[Any, Any]], req_type: type) -> list[tuple[Any, Any]]:
    return [(op_id, req) for op_id, req in captured if isinstance(req, req_type)]


def _all_interrupt_texts(sess: Session) -> list[str]:
    texts = [str(x) for x in (getattr(sess.state, "pending_interrupts", None) or ())]
    for entry in sess.state.entries:
        if getattr(entry, "system_generated", False):
            for msg in getattr(entry, "messages", None) or ():
                if isinstance(msg, dict) and msg.get("content"):
                    texts.append(str(msg["content"]))
    return texts


# ---------------------------------------------------------------------------
# 1. Manifest, Modes (including science-reader anti-grep isolation), & Sans-I/O
# ---------------------------------------------------------------------------


def test_manifest_three_visible_modes_and_reader_isolation(tmp_path: Path) -> None:
    manifest = load_plugin_manifest(REPO_ROOT)
    assert manifest is not None
    assert manifest.name == "science-workbench"
    assert manifest.default_policy == "enabled"
    assert manifest.default_modes == ("rlm", "rlm-readonly")
    assert manifest.files.get("rlm") == ["src/science_rlm_bridge.py"]
    assert len(manifest.modes) == 3

    by_name = {m.name: m for m in manifest.modes}
    assert set(by_name) == {"science", "science-verifier", "science-reader"}

    assert by_name["science"].base == "default"
    assert by_name["science"].visible is True
    assert "verify_source" in by_name["science"].system_prompt_addendum
    assert "ask_source" in by_name["science"].system_prompt_addendum
    assert "azo://" not in by_name["science"].system_prompt_addendum or "Do NOT construct" in by_name["science"].system_prompt_addendum

    assert by_name["science-verifier"].base == "rlm"
    assert by_name["science-verifier"].visible is True

    reader_mode = by_name["science-reader"]
    assert reader_mode.base == "rlm-readonly"
    assert reader_mode.visible is True
    assert "search" in reader_mode.remove_features

    validate_manifest_files(REPO_ROOT, manifest)
    report = check_plugin(REPO_ROOT)
    assert report["ok"] is True, report["errors"]

    # Structurally verify that building a science-reader pipeline removes grep/glob/tree/terminal/edits!
    cfg = load_layered_config()
    sess = Session(system_prompt="Reader test.", cwd=str(tmp_path))
    sess.state.config = cfg
    builder = derive_pipeline_builder(
        sess,
        base=reader_mode.base,
        config=cfg,
        remove_features=reader_mode.remove_features,
        include_plugins=False,
        include_llm_drivers=False,
    )
    pipe = builder.build(suppress_warnings=True)
    tool_names = {getattr(c, "name", "") for c in pipe.components if hasattr(c, "schema")}
    for forbidden in ("grep", "glob", "tree", "terminal_run", "edit", "write"):
        assert forbidden not in tool_names, f"science-reader must NOT expose {forbidden!r}"
    assert "view" in tool_names
    assert "finish_rlm" in tool_names


def test_file_path_loading_and_strict_sans_io_audit(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path, via_file_loader=True)
    try:
        assert_pipeline_sans_io(
            sess.pipeline,
            session=sess,
            events=[
                SessionReady(session_id="sess-audit"),
                SlashCommand(raw="/sources"),
                SlashCommand(raw="/sources corpus"),
                UiActionEvent(panel_id=PANEL_SOURCES_ID, kind="action", action_id="toggle_pin", item_id="src_01"),
                UiActionEvent(panel_id=PANEL_SOURCES_ID, kind="action", action_id="open_full"),
                UiActionEvent(panel_id=PANEL_CATALOG_ID, kind="action", action_id="copy_bib", selected_ids=("src_01",)),
                UiActionEvent(panel_id=PANEL_CATALOG_ID, kind="closed"),
            ],
        )
        frontend.raise_if_failed()
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 2. User-Facing YAML Config Materialization, Reload & Prompt Injection
# ---------------------------------------------------------------------------


def test_config_yaml_materialization_and_user_edit_preservation(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    cfg1, path1, created1, warn1 = materialize_and_load_config(state_root)
    assert created1 is True
    assert warn1 == ""
    assert Path(path1).is_file()
    assert cfg1.local_tools.ocr_command == DEFAULT_OCR_COMMAND
    assert cfg1.local_tools.pdf_text_command == DEFAULT_PDF_TEXT_COMMAND

    # User edits config.yaml with custom profile and OCR tool; reload preserves edits.
    Path(path1).write_text(
        "profiles:\n"
        "  verifier: fast-research\n"
        "  reader: deep-reader\n"
        "local_tools:\n"
        "  ocr_command: \"docling --to md\"\n"
        "  pdf_text_command: \"pdftotext -layout\"\n"
        "  guidance: \"Always prefer docling for equations.\"\n"
        "limits:\n"
        "  max_batch_questions: 8\n",
        encoding="utf-8",
    )
    cfg2, path2, created2, warn2 = materialize_and_load_config(state_root)
    assert created2 is False
    assert warn2 == ""
    assert path2 == path1
    assert cfg2.profiles.verifier == "fast-research"
    assert cfg2.profiles.reader == "deep-reader"
    assert cfg2.local_tools.ocr_command == "docling --to md"
    assert cfg2.limits.max_batch_questions == 8

    # Session startup loads config and injects guidance into MODEL_RENDER_CHANNEL system prompt.
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path, state_root=state_root)
    try:
        sim.inject(SessionReady(session_id="sess-cfg"))
        sim.run_until_idle()
        rt = workbench_runtime(sess.state)
        assert rt.config_loaded is True
        assert rt.config.local_tools.ocr_command == "docling --to md"

        sim.inject(RenderRequested(channels=(MODEL_RENDER_CHANNEL,)))
        sim.run_until_idle()
        rendered_sys = sess.state.entries[0].render(sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"]
        assert "docling --to md" in rendered_sys
        assert "Always prefer docling for equations." in rendered_sys
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 3. Source Registry, Post-Edit Downgrade, & Tracked Readonly ref_* Buffers
# ---------------------------------------------------------------------------


def test_source_lifecycle_downgrade_and_ref_buffers(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-src"))
        sim.run_until_idle()

        tc_reg = _run_tool(
            sim,
            "register_source",
            {
                "title": "Chinchilla Scaling",
                "authors": "Hoffmann et al.",
                "year": 2022,
                "abstract": "Compute-optimal models scale parameters and tokens equally.",
            },
            "tc_reg",
        )
        assert not tc_reg.error
        assert "[src_01]" in tc_reg.result
        assert "unverified" in tc_reg.result
        assert "azo://" not in tc_reg.result

        # Readonly abstract buffer immediately readable via buffer_manager!
        assert "parameters and tokens equally" in _read_buf(sess, ref_abstract_buffer_id("src_01"))

        # Cannot self-certify verified via update_source.
        tc_bad = _run_tool(
            sim,
            "update_source",
            {"source_id": "src_01", "verification_status": "verified"},
            "tc_bad",
        )
        assert "ERROR:" in tc_bad.result

        # Simulate verified state via panel human override (`V` key: unverified -> verified).
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="manual_verify",
                item_id="src_01",
            )
        )
        sim.run_until_idle()
        src = workbench_state(sess.state).sources["src_01"]
        assert src["verification_status"] == "verified"
        assert src["verification_log"][-1]["actor"] == "human"

        # Non-substantive updates (tags, findings, notes, pinned) MUST NOT downgrade.
        tc_non = _run_tool(
            sim,
            "update_source",
            {
                "source_id": "src_01",
                "add_tags": ["scaling"],
                "append_findings": "20 tokens per param",
                "pinned": True,
            },
            "tc_non",
        )
        assert "downgraded" not in tc_non.result
        assert src["verification_status"] == "verified"

        # Substantive metadata correction MUST downgrade verified -> unverified!
        tc_sub = _run_tool(
            sim,
            "update_source",
            {"source_id": "src_01", "doi": "10.48550/arXiv.2203.15556"},
            "tc_sub",
        )
        assert "downgraded verified -> unverified" in tc_sub.result
        assert src["verification_status"] == "unverified"
        assert "doi" in src["verification_log"][-1]["changed_fields"]

        # Reject binary PDF passed directly to set_source_text with helpful OCR guidance.
        fake_pdf = tmp_path / "paper.pdf"
        fake_pdf.write_bytes(b"%PDF-1.7\n%binary content")
        tc_pdf = _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "path": str(fake_pdf)},
            "tc_pdf",
        )
        assert tc_pdf.error is True
        assert "marker_single" in tc_pdf.result
        assert "pdftotext" in tc_pdf.result

        # Attach full text from UTF-8 Markdown file.
        paper_md = tmp_path / "chinchilla.md"
        paper_md.write_text(
            "# Chinchilla\n\nSection 3: We train 400 models from 70M to 16B parameters.\n"
            "Result: Optimal ratio is approximately 20 tokens per parameter.\n",
            encoding="utf-8",
        )
        tc_ft = _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "path": str(paper_md)},
            "tc_ft",
        )
        assert tc_ft.error is False
        assert ref_fulltext_buffer_id("src_01") in tc_ft.result
        assert src["access_tier"] == "full_text"
        assert "70M to 16B parameters" in _read_buf(sess, ref_fulltext_buffer_id("src_01"))

        # Also support attaching text directly from an existing scratch buffer via buffer_id!
        scratch_id, _ = sess.state.buffer_manager.create_scratch_buffer("Updated full text via buffer_id.\n")
        tc_buf = _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "buffer_id": scratch_id},
            "tc_buf",
        )
        assert not tc_buf.error
        assert "Updated full text via buffer_id." in _read_buf(sess, ref_fulltext_buffer_id("src_01"))

        # close_buffer refuses to close managed ref_* buffers.
        tc_close = _run_tool(sim, "close_buffer", {"buffer": ref_fulltext_buffer_id("src_01")}, "tc_close")
        assert tc_close.error is True
        assert "managed read-only reference buffer" in tc_close.result
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 4. Regex-Anchored Spans + Automatic Stale Invalidation on Fulltext Update
# ---------------------------------------------------------------------------


def test_regex_spans_and_stale_invalidation_on_text_replacement(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-spans"))
        sim.run_until_idle()

        _run_tool(sim, "register_source", {"title": "Paper A"}, "t1")
        _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_01",
                "kind": "fulltext",
                "text": (
                    "Intro paragraph.\n"
                    "Method: We use 42 layers and learning rate 3e-4.\n"
                    "Conclusion: Accuracy reached 94.2% on ImageNet.\n"
                ),
            },
            "t2",
        )

        # Anchor two regex spans on fulltext.
        tc_s1 = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Model uses 42 layers with lr=3e-4.",
                "start_regex": r"Method: We use 42 layers",
                "end_regex": r"learning rate 3e-4\.",
                "target_buffer": "fulltext",
            },
            "t3",
        )
        assert not tc_s1.error
        assert "[span_01]" in tc_s1.result
        assert span_buffer_id("span_01") in workbench_state(sess.state).span_buffers

        tc_s2 = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Achieves 94.2% accuracy on ImageNet.",
                "start_regex": r"Conclusion: Accuracy reached",
                "end_regex": r"94\.2% on ImageNet\.",
                "target_buffer": "fulltext",
            },
            "t4",
        )
        assert not tc_s2.error

        # Now replace fulltext because the originally retrieved paper was a draft with wrong accuracy!
        tc_replace = _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_01",
                "kind": "fulltext",
                "text": (
                    "Revised Intro.\n"
                    "Extra line.\n"
                    "Method: We use 42 layers and learning rate 3e-4.\n"
                    "Conclusion: Accuracy reached 88.1% on CIFAR-100.\n"
                ),
                "reason": "Replaced wrong draft with camera-ready PDF",
            },
            "t5",
        )
        assert not tc_replace.error
        assert "re-validated spans: span_01" in tc_replace.result
        assert "STALE spans" in tc_replace.result
        assert "span_02" in tc_replace.result

        dur = workbench_state(sess.state)
        # span_01 still matches and updated its line number (now L3)!
        assert dur.spans["span_01"]["match_status"] == "matched"
        assert dur.spans["span_01"]["line_start"] == 3
        assert span_buffer_id("span_01") in dur.span_buffers

        # span_02 is stale, its out-of-date quote is CLEARED, and its scispan buffer is deleted!
        assert dur.spans["span_02"]["match_status"] == "stale"
        assert dur.spans["span_02"]["verification_status"] == "stale"
        assert dur.spans["span_02"]["quote"] == ""
        assert span_buffer_id("span_02") not in dur.span_buffers

        # Refuses marking stale span as supported!
        tc_sup = _run_tool(
            sim,
            "update_claim_status",
            {"span_id": "span_02", "verification_status": "supported"},
            "t6",
        )
        assert "ERROR:" in tc_sup.result
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 5. Automatic USER_RENDER_CHANNEL Citation Hyperlink Rendering
# ---------------------------------------------------------------------------


def test_citation_renderer_pure_and_pipeline_projection(tmp_path: Path) -> None:
    raw = (
        "See [src_01], [src_01, span_01], and @note_01.\n"
        "Verified [src_01]: works with prose colons and [src_01] (2020).\n"
        "[src_01]: https://example.com/ref-def-untouched\n"
        "Unregistered [src_99] stays plain.\n"
        "Already linked [src_01](https://example.com) stays untouched.\n"
        "Standalone backticked `[src_01]`, `[src_01, span_01]`, and `note_01` become clickable.\n"
        "Bare prose src_01 and span_01 link, while ref_src_01_fulltext and scispan_span_01 do not.\n"
        "Code call `get_source('src_01')` and unregistered `[src_99]` stay untouched.\n"
        "```python\n"
        "x = '[src_01]' # fenced code untouched\n"
        "```\n"
    )
    out = expand_science_citations(raw, source_ids={"src_01"}, span_ids={"span_01"}, note_ids={"note_01"})
    assert "[src_01](azo://panel/science.sources/item/src_01)" in out
    assert "Verified [src_01](azo://panel/science.sources/item/src_01): works with prose colons" in out
    assert "[src_01]: https://example.com/ref-def-untouched" in out
    assert "[span_01](azo://panel/science.sources/tab/claims/item/span_01)" in out
    assert "[@note_01](azo://panel/science.sources/tab/notes/item/note_01)" in out
    assert "Unregistered [src_99] stays plain." in out
    assert "Already linked [src_01](https://example.com) stays untouched." in out
    assert (
        "Standalone backticked [src_01](azo://panel/science.sources/item/src_01), "
        "[src_01](azo://panel/science.sources/item/src_01), [span_01](azo://panel/science.sources/tab/claims/item/span_01), "
        "and [note_01](azo://panel/science.sources/tab/notes/item/note_01) become clickable."
    ) in out
    assert (
        "Bare prose [src_01](azo://panel/science.sources/item/src_01) and "
        "[span_01](azo://panel/science.sources/tab/claims/item/span_01) link, "
        "while ref_src_01_fulltext and scispan_span_01 do not."
    ) in out
    assert "Code call `get_source('src_01')` and unregistered `[src_99]` stay untouched." in out
    assert "x = '[src_01]' # fenced code untouched" in out

    # Pipeline integration: USER_RENDER_CHANNEL expands, MODEL_RENDER_CHANNEL & stored entry untouched!
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-cite"))
        sim.run_until_idle()
        _run_tool(sim, "register_source", {"title": "Scaling Laws"}, "t1")

        entry = Entry(
            index=len(sess.state.entries),
            messages=[{"role": "assistant", "content": "Confirmed in [src_01] (not [src_99])."}],
            step=1,
        )
        sess.state.entries.append(entry)
        sim.inject(RenderRequested())
        sim.run_until_idle()

        user_msg = entry.render(sess.state, channel=USER_RENDER_CHANNEL)[0]["content"]
        model_msg = entry.render(sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"]
        assert "[src_01](azo://panel/science.sources/item/src_01)" in user_msg
        assert "[src_99]" in user_msg and "src_99)" not in user_msg
        assert model_msg == "Confirmed in [src_01] (not [src_99])."
        assert entry.messages[0]["content"] == "Confirmed in [src_01] (not [src_99])."
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 6. Visible verify_source Worker + Honest Failure Handling + Restart Recovery
# ---------------------------------------------------------------------------


def test_verify_source_dispatch_ingestion_honest_failure_and_recovery(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-ver"))
        sim.run_until_idle()

        _run_tool(sim, "register_source", {"title": "Draft Paper Title"}, "t1")
        _run_tool(sim, "register_source", {"title": "Ghost Paper That Does Not Exist"}, "t2")

        # Dispatch verify_source on src_01
        tc_v1 = _run_tool(sim, "verify_source", {"source_id": "src_01", "notes": "Check NeurIPS version"}, "t3")
        assert not tc_v1.error
        assert workbench_state(sess.state).sources["src_01"]["verification_status"] == "verifying"

        # Duplicate dispatch blocked while already verifying
        tc_dup = _run_tool(sim, "verify_source", {"source_id": "src_01"}, "t4")
        assert "ERROR:" in tc_dup.result and "already running" in tc_dup.result

        spawns = _captured_of(captured, SpawnSession)
        assert len(spawns) == 1
        op1, req1 = spawns[0]
        assert req1.spec.kind == "rlm"
        assert req1.spec.pipeline_key == "science-verifier"
        assert req1.spec.title.startswith("verify: src_01")
        assert req1.watch is True

        # Simulate worker completing with verified report + acquired_fulltext buffer!
        report_json = json.dumps(
            {
                "verification_status": "verified",
                "access_tier": "full_text",
                "source_format": "markdown",
                "canonical_metadata": {
                    "title": "Verified Canonical Paper Title",
                    "authors": "Alice Smith, Bob Jones",
                    "year": 2025,
                    "venue": "NeurIPS 2025",
                    "doi": "10.5555/verified.2025.001",
                    "url": "https://arxiv.org/abs/2501.00001",
                },
                "sources_consulted": ["https://api.crossref.org/...", "https://arxiv.org/abs/2501.00001"],
                "content_matches_metadata": True,
                "reason": "Crossref and arXiv agree on all metadata; arXiv HTML full text matches title and authors.",
                "abstract_text": "Clean verified abstract text.",
            }
        )
        sim.inject(
            IoCompleted(
                op_id=op1,
                value={
                    "summary": "Verified src_01 across Crossref and arXiv with full text.",
                    "outputs": {
                        "verification_report": report_json,
                        "acquired_fulltext": "# Verified Canonical Paper Title\n\nFull unabbreviated body text here.\n",
                    },
                },
            )
        )
        sim.run_until_idle()

        src1 = workbench_state(sess.state).sources["src_01"]
        assert src1["verification_status"] == "verified"
        assert src1["access_tier"] == "full_text"
        assert src1["title"] == "Verified Canonical Paper Title"
        assert src1["doi"] == "10.5555/verified.2025.001"
        assert "Full unabbreviated body text" in _read_buf(sess, ref_fulltext_buffer_id("src_01"))
        assert any("src_01 Smith et al. (2025) -> verified" in msg for msg in _all_interrupt_texts(sess))

        # Honest failure test: src_02 returns unverifiable
        _run_tool(sim, "verify_source", {"source_id": "src_02"}, "t5")
        spawns2 = _captured_of(captured, SpawnSession)
        op2, _ = spawns2[-1]
        sim.inject(
            IoCompleted(
                op_id=op2,
                value={
                    "summary": "Could not locate paper in public indices.",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "unverifiable",
                                "access_tier": "none",
                                "sources_consulted": ["Crossref", "Semantic Scholar", "arXiv"],
                                "reason": "No matching title or DOI found across three registries.",
                            }
                        )
                    },
                },
            )
        )
        sim.run_until_idle()
        src2 = workbench_state(sess.state).sources["src_02"]
        assert src2["verification_status"] == "unverifiable"
        assert src2["access_tier"] == "none"
        assert "No matching title" in src2["verification_summary"]

        # Restart recovery test: in-flight job on SessionRestored -> ObserveSession -> AdoptSession!
        _run_tool(sim, "register_source", {"title": "Recoverable Paper"}, "t6")
        _run_tool(sim, "verify_source", {"source_id": "src_03"}, "t7")
        _, spawn_req_3 = _captured_of(captured, SpawnSession)[-1]
        rt = workbench_runtime(sess.state)
        rt.reconciled_key = None
        rt.job_ops.clear()
        captured.clear()

        sim.inject(SessionRestored())
        sim.run_until_idle()
        observes = _captured_of(captured, ObserveSession)
        assert len(observes) == 1
        obs_op, obs_req = observes[0]
        assert obs_req.include_result is True
        assert obs_req.result_key == spawn_req_3.result_key

        sim.inject(
            IoCompleted(
                op_id=obs_op,
                value=SessionObservation(
                    session_id=obs_req.session_id,
                    instance_id="inst-live-99",
                    result_key=obs_req.result_key,
                    alive=True,
                    live_info=LiveSessionInfo(
                        session_id=obs_req.session_id,
                        instance_id="inst-live-99",
                        websocket_url="ws://127.0.0.1:9999",
                    ),
                ),
            )
        )
        sim.run_until_idle()
        adopts = _captured_of(captured, AdoptSession)
        assert len(adopts) == 1
        assert adopts[0][1].instance_id == "inst-live-99"
        assert adopts[0][1].result_key == spawn_req_3.result_key
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 7. Visible ask_source (Batch, Full-Text Discipline, Fresh vs Resume) & Interactive Jump-In
# ---------------------------------------------------------------------------


def test_ask_source_batch_fresh_resume_and_interactive_attach(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-ask"))
        sim.run_until_idle()

        _run_tool(
            sim,
            "register_source",
            {"title": "Mamba Paper", "abstract": "Selective state spaces with linear scaling."},
            "t1",
        )

        # Refuses abstract-only by default!
        tc_refuse = _run_tool(
            sim,
            "ask_source",
            {"source_id": "src_01", "questions": ["What is the exact state dimension N?"]},
            "t2",
        )
        assert "ERROR:" in tc_refuse.result
        assert "abstract_only" in tc_refuse.result

        # Works when full text is attached; supports batch questions!
        _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_01",
                "kind": "fulltext",
                "text": "# Mamba\nSection 3: We set state dimension N=16 and expansion factor E=2.\n",
            },
            "t3",
        )
        tc_batch = _run_tool(
            sim,
            "ask_source",
            {
                "source_id": "src_01",
                "questions": [
                    "What is the state dimension N?",
                    "What is the expansion factor E?",
                ],
            },
            "t4",
        )
        assert not tc_batch.error
        assert "2 questions" in tc_batch.result
        assert "fresh" in tc_batch.result

        spawns = _captured_of(captured, SpawnSession)
        op1, req1 = spawns[-1]
        assert req1.spec.pipeline_key == "science-reader"
        assert req1.source.kind == "fresh"
        assert "N=16 and expansion factor E=2" in req1.spec.first_user_message
        assert "1. What is the state dimension N?" in req1.spec.first_user_message
        assert "2. What is the expansion factor E?" in req1.spec.first_user_message

        # Complete first ask_source -> stores last_reader_session_id & sha256
        sim.inject(
            IoCompleted(
                op_id=op1,
                value={
                    "summary": "Answered N=16 and E=2.",
                    "outputs": {"answers": "1. N=16 (Section 3)\n2. E=2 (Section 3)"},
                },
            )
        )
        sim.run_until_idle()
        assert any("N=16" in msg for msg in _all_interrupt_texts(sess))

        # Default follow-up is FRESH (resume_last=False)
        _run_tool(sim, "ask_source", {"source_id": "src_01", "questions": "Follow-up 1"}, "t5")
        op2, req2 = _captured_of(captured, SpawnSession)[-1]
        assert req2.source.kind == "fresh"

        # Long answer (>24000 chars) spills cleanly into a scratch buffer instead of truncating!
        huge_answer = "Detailed answer line.\n" * 1300
        sim.inject(
            IoCompleted(
                op_id=op2,
                value={"summary": "Long structured answer.", "outputs": {"answers": huge_answer}},
            )
        )
        sim.run_until_idle()
        assert any("stored in buffer" in msg for msg in _all_interrupt_texts(sess))

        # Explicit resume_last=True resumes the prior session when SHA-256 is unchanged!
        _run_tool(
            sim,
            "ask_source",
            {"source_id": "src_01", "questions": "Follow-up 2", "resume_last": True},
            "t6",
        )
        op3, req3 = _captured_of(captured, SpawnSession)[-1]
        assert req3.source.kind == "resume"
        assert req3.source.session_id == req2.session_id

        # Updating fulltext invalidates resume_last (starts fresh transparently)!
        _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "text": "# Mamba v2\nUpdated N=32.\n"},
            "t7",
        )
        tc_after_edit = _run_tool(
            sim,
            "ask_source",
            {"source_id": "src_01", "questions": "What is N now?", "resume_last": True},
            "t8",
        )
        op4, req4 = _captured_of(captured, SpawnSession)[-1]
        assert req4.source.kind == "fresh"
        assert "started fresh" in tc_after_edit.result

        # Interactive jump-in via pressing `a` in Sources panel -> emits attach_session UI effect!
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="ask_interactive",
                item_id="src_01",
            )
        )
        sim.run_until_idle()
        int_op, int_req = _captured_of(captured, SpawnSession)[-1]
        assert int_req.spec.kind == "default"
        assert int_req.spec.pipeline_key == "science-reader"
        assert int_req.wait_ready is True
        assert int_req.watch is False
        assert int_req.result_key == ""
        assert int_req.spec.first_user_message == ""
        assert "Updated N=32." in int_req.spec.startup_system_message
        assert "finish_rlm" not in int_req.spec.startup_system_message

        sim.inject(
            IoCompleted(
                op_id=int_op,
                value=SessionSpawnResult(
                    session_id=int_req.session_id,
                    instance_id="inst-interactive-42",
                ),
            )
        )
        sim.run_until_idle()
        attach_views = [v.attach for v in frontend.views if v.attach is not None]
        assert attach_views
        attach_state = attach_views[-1]
        assert attach_state["session_id"] == int_req.session_id
        assert attach_state["kind"] == "default"
        frontend.raise_if_failed()
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 8. Project-Scoped Corpus Persistence (project + corpus_key) & Cross-Session Import
# ---------------------------------------------------------------------------


def test_project_corpus_save_list_import_and_isolation(tmp_path: Path) -> None:
    state_root = tmp_path / "shared_state"

    # Session A creates sources, full text, regex span, note, and saves corpus "ssm-lit"
    sess_a, sim_a, fe_a, drv_a, fs_a, _ = _build_session(
        tmp_path,
        session_id="sess-a",
        project_name="rf-research",
        state_root=state_root,
    )
    try:
        sim_a.inject(SessionReady(session_id="sess-a"))
        sim_a.run_until_idle()

        _run_tool(sim_a, "register_source", {"title": "RFMamba", "year": 2025, "doi": "10.1000/rfm"}, "a1")
        _run_tool(
            sim_a,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "text": "RFMamba achieves 91.5% SNR accuracy.\n"},
            "a2",
        )
        _run_tool(
            sim_a,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "RFMamba achieves 91.5% SNR accuracy.",
                "start_regex": r"RFMamba achieves",
                "end_regex": r"91\.5% SNR accuracy\.",
            },
            "a3",
        )
        _run_tool(
            sim_a,
            "add_research_note",
            {"title": "RF Summary", "body": "Strong results in [src_01].", "source_ids": ["src_01"]},
            "a4",
        )
        tc_save = _run_tool(sim_a, "save_corpus", {"corpus_key": "ssm-lit"}, "a5")
        assert not tc_save.error
        assert "Saved corpus 'ssm-lit'" in tc_save.result
    finally:
        drv_a.close()
        fs_a.close()

    # Session B (fresh session in SAME project) lists and imports "ssm-lit"
    sess_b, sim_b, fe_b, drv_b, fs_b, _ = _build_session(
        tmp_path,
        session_id="sess-b",
        project_name="rf-research",
        state_root=state_root,
    )
    try:
        sim_b.inject(SessionReady(session_id="sess-b"))
        sim_b.run_until_idle()

        tc_list = _run_tool(sim_b, "list_corpora", {}, "b1")
        assert not tc_list.error
        assert "ssm-lit" in tc_list.result

        tc_imp = _run_tool(sim_b, "import_corpus", {"corpus_key": "ssm-lit"}, "b2")
        assert not tc_imp.error
        assert "+1 sources (1 full-text buffers ready)" in tc_imp.result
        assert "+1 spans" in tc_imp.result
        assert "+1 notes" in tc_imp.result

        # Full-text buffer AND regex span buffer are immediately live in Session B!
        assert "91.5% SNR accuracy" in _read_buf(sess_b, ref_fulltext_buffer_id("src_01"))
        assert "91.5% SNR accuracy" in _read_buf(sess_b, span_buffer_id("span_01"))
    finally:
        drv_b.close()
        fs_b.close()

    # Session C (DIFFERENT project) does NOT see rf-research's corpora!
    sess_c, sim_c, fe_c, drv_c, fs_c, _ = _build_session(
        tmp_path,
        session_id="sess-c",
        project_name="other-project",
        state_root=state_root,
    )
    try:
        sim_c.inject(SessionReady(session_id="sess-c"))
        sim_c.run_until_idle()
        tc_list_c = _run_tool(sim_c, "list_corpora", {}, "c1")
        assert "No saved corpora" in tc_list_c.result
    finally:
        drv_c.close()
        fs_c.close()


# ---------------------------------------------------------------------------
# 9. Panels, Keybindings & Slash Commands
# ---------------------------------------------------------------------------


def test_panels_keybindings_and_slash_commands(tmp_path: Path) -> None:
    sess, sim, frontend, drv, fs_drv, _ = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-ui"))
        sim.run_until_idle()

        from science_workbench_lib.components import science_commands
        from science_workbench_lib.state import populate_demo_dataset, workbench_config, workbench_runtime

        # Verify trimmed slash command family (no demo/config/verify/mark/ask/corpus list).
        cmd_paths = {c.path for c in science_commands()}
        assert cmd_paths == {
            "/sources",
            "/sources full",
            "/sources hide",
            "/sources export",
            "/sources corpus",
            "/sources corpus save",
            "/sources corpus import",
        }

        dur = workbench_state(sess.state)
        populate_demo_dataset(dur, workbench_runtime(sess.state))
        sim.inject(SlashCommand(raw="/sources"))
        sim.run_until_idle()
        assert len(dur.sources) == 6
        assert len(dur.spans) == 4
        assert len(dur.notes) == 3

        src_panel = build_sources_panel(dur).to_dict()
        action_keys = {a["key"]: a["id"] for a in src_panel["actions"] if a.get("key")}
        assert action_keys["a"] == "ask"
        assert action_keys["v"] == "verify"
        assert action_keys["V"] == "mark_status"
        assert action_keys["i"] == "insert_cite"
        assert action_keys["y"] == "copy_bibtex"
        assert action_keys["f"] == "full_view"
        assert action_keys["p"] == "pin"

        # Columns include both Text (access) and Verify!
        sources_table = src_panel["root"]["tabs"][0]["body"]["first"]
        col_ids = [c["id"] for c in sources_table["columns"]]
        assert "access" in col_ids
        assert "verify" in col_ids
        # Row activate inserts bare [src_XX], not raw azo:// link!
        first_row = sources_table["rows"][0]
        assert first_row["meta"]["cite"].startswith("[src_")

        # `V` manual override cycles status and writes actor="human" log entry
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="manual_verify",
                item_id="src_01",
            )
        )
        sim.run_until_idle()
        assert dur.sources["src_01"]["verification_log"][-1]["actor"] == "human"

        # /sources corpus save + /sources corpus opens a scrollable InspectorDocument!
        sim.inject(SlashCommand(raw="/sources corpus save snap1"))
        sim.run_until_idle()
        sim.inject(SlashCommand(raw="/sources corpus"))
        sim.run_until_idle()
        assert frontend.inspectors, "expected /sources corpus to publish an InspectorDocument"
        corpus_doc = frontend.inspectors[-1].document
        assert "Corpora" in corpus_doc.title
        assert "snap1" in corpus_doc.body
        assert "Active Session Corpus" in corpus_doc.body

        # Native /config SettingsRequest round-trip lists & persists Science Workbench knobs to config.yaml.
        from agent_zoo.events import SettingsRequest

        sim.inject(SettingsRequest(request_id="list-sci", action="list"))
        sim.run_until_idle()
        list_reply = next(
            r for r in frontend.replies if r.payload.get("request_id") == "list-sci"
        )
        assert list_reply.payload.get("ok") is True
        binding = str(list_reply.payload["binding"])
        settings_by_key = {row["key"]: row for row in list_reply.payload["settings"]}
        assert "science_workbench.profiles.verifier" in settings_by_key
        assert "science_workbench.local_tools.ocr_command" in settings_by_key
        assert "science_workbench.limits.max_batch_questions" in settings_by_key
        assert "science_workbench.limits.max_inline_answer_chars" not in settings_by_key

        sim.inject(
            SettingsRequest(
                request_id="set-sci-ocr",
                action="set",
                binding=binding,
                key="science_workbench.local_tools.ocr_command",
                value="docling --pdf",
            )
        )
        sim.run_until_idle()
        set_reply = next(
            r for r in frontend.replies if r.payload.get("request_id") == "set-sci-ocr"
        )
        assert set_reply.payload.get("ok") is True
        assert workbench_config(sess.state).local_tools.ocr_command == "docling --pdf"
        reloaded_cfg, _, _, _ = materialize_and_load_config(tmp_path / "state_root")
        assert reloaded_cfg.local_tools.ocr_command == "docling --pdf"

        # Panel detail nodes automatically render bare [src_XX] citations inside note bodies as clickable links!
        notes_tab = src_panel["root"]["tabs"][2]
        first_note_detail_md = notes_tab["body"]["first"]["rows"][0]["detail"]["children"][1]["content"]
        assert "[src_01](azo://panel/science.sources/item/src_01)" in first_note_detail_md

        frontend.raise_if_failed()
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 10. Second-Pass Audit Regression Tests
# ---------------------------------------------------------------------------


def test_audit_multipoint_enforcement_mismatch_withhold_and_merge_remap(tmp_path: Path) -> None:
    state_root = tmp_path / "audit_state"
    sess, sim, frontend, drv, fs_drv, captured = _build_session(
        tmp_path,
        session_id="sess-audit-1",
        project_name="audit-proj",
        state_root=state_root,
    )
    try:
        sim.inject(SessionReady(session_id="sess-audit-1"))
        sim.run_until_idle()

        _run_tool(sim, "register_source", {"title": "Single-Source Paper"}, "t1")
        _run_tool(sim, "register_source", {"title": "Wrong-PDF Paper"}, "t2")
        _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_02", "kind": "fulltext", "text": "Original good text.\n"},
            "t3",
        )

        # 1. Claiming "verified" with only 1 consulted source auto-downgrades to "partial".
        _run_tool(sim, "verify_source", {"source_id": "src_01"}, "t4")
        op1, _ = _captured_of(captured, SpawnSession)[-1]
        sim.inject(
            IoCompleted(
                op_id=op1,
                value={
                    "summary": "Found on arXiv only.",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "verified",
                                "access_tier": "abstract_only",
                                "sources_consulted": ["https://arxiv.org/abs/2501.99999"],
                                "content_matches_metadata": True,
                                "reason": "Confirmed on arXiv.",
                            }
                        )
                    },
                },
            )
        )
        sim.run_until_idle()
        src1 = workbench_state(sess.state).sources["src_01"]
        assert src1["verification_status"] == "partial"
        assert "fewer than 2 independent sources" in src1["verification_summary"]

        # 2. Content mismatch MUST mark conflict and MUST NOT overwrite existing tracked full text!
        _run_tool(sim, "verify_source", {"source_id": "src_02"}, "t5")
        op2, _ = _captured_of(captured, SpawnSession)[-1]
        sim.inject(
            IoCompleted(
                op_id=op2,
                value={
                    "summary": "PDF did not match metadata.",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "verified",
                                "sources_consulted": ["https://a", "https://b"],
                                "content_matches_metadata": False,
                                "reason": "PDF belongs to a different paper.",
                            }
                        ),
                        "acquired_fulltext": "CORRUPTED WRONG PAPER TEXT",
                    },
                },
            )
        )
        sim.run_until_idle()
        src2 = workbench_state(sess.state).sources["src_02"]
        assert src2["verification_status"] == "conflict"
        assert "Original good text." in _read_buf(sess, ref_fulltext_buffer_id("src_02"))
        assert "CORRUPTED" not in _read_buf(sess, ref_fulltext_buffer_id("src_02"))

        # Save corpus with a note referencing [src_01]
        _run_tool(
            sim,
            "add_research_note",
            {"title": "Audit Note", "body": "See [src_01] for details.", "source_ids": ["src_01"]},
            "t6",
        )
        _run_tool(sim, "save_corpus", {"corpus_key": "audit-pack"}, "t7")
    finally:
        drv.close()
        fs_drv.close()

    # 3. Merging audit-pack into a session that already has src_01 remaps src_01 -> src_02 in note bodies too!
    sess2, sim2, fe2, drv2, fs2, _ = _build_session(
        tmp_path,
        session_id="sess-audit-2",
        project_name="audit-proj",
        state_root=state_root,
    )
    try:
        sim2.inject(SessionReady(session_id="sess-audit-2"))
        sim2.run_until_idle()
        _run_tool(sim2, "register_source", {"title": "Pre-existing Local Paper"}, "m1")
        tc_imp = _run_tool(sim2, "import_corpus", {"corpus_key": "audit-pack", "mode": "merge"}, "m2")
        assert not tc_imp.error
        dur2 = workbench_state(sess2.state)
        imported_note = next(nt for nt in dur2.notes.values() if nt["title"] == "Audit Note")
        # Single-Source Paper became src_02, so the note's inline [src_01] was cleanly rewritten to [src_02]!
        assert imported_note["source_ids"] == ["src_02"]
        assert "[src_02]" in imported_note["body"]
    finally:
        drv2.close()
        fs2.close()


def test_short_source_label_handles_anonymous_parenthetical_and_distinct_worker_ids() -> None:
    from science_workbench_lib.workers import _short_source_label, _worker_session_id

    # Anonymous / parenthetical submission strings must fall back to paper title, never "submission)"!
    lbl = _short_source_label(
        {
            "id": "src_29",
            "authors": "Anonymous (ICLR 2025 submission)",
            "year": 2025,
            "title": "RFMamba: Selective State Spaces for RF",
        }
    )
    assert ")" not in lbl or lbl.endswith("(2025)")
    assert "submission" not in lbl
    assert "RFMamba" in lbl

    # Clean author formatting without double "et al."
    assert (
        _short_source_label({"id": "src_01", "authors": "Kaplan et al.", "year": 2020, "title": "Scaling"})
        == "src_01 Kaplan et al. (2020)"
    )
    assert (
        _short_source_label({"id": "src_02", "authors": "Alice Smith, Bob Jones", "year": 2024, "title": "X"})
        == "src_02 Smith et al. (2024)"
    )

    # Worker session IDs use distinct short hex suffixes (no colliding "rlm_sciv" prefix),
    # and remain distinct even for identical inputs within the same second.
    id1 = _worker_session_id("rlm", parent_sid="sess1", job_id="sciver_001", source_id="src_01")
    id2 = _worker_session_id("rlm", parent_sid="sess1", job_id="sciver_002", source_id="src_02")
    id1_dup = _worker_session_id("rlm", parent_sid="sess1", job_id="sciver_001", source_id="src_01")
    assert id1.startswith("rlm_") and len(id1) == 12
    assert id1[:8] != id2[:8]
    assert id1 != id1_dup


# ---------------------------------------------------------------------------
# 11. Job IDs, Buffer-Backed Reader Delivery, reader_log, rlm_status/cancel_rlm, & Batch Bursts
# ---------------------------------------------------------------------------


def _extract_job_id(text: str) -> str:
    m = re.search(r"job_id=([A-Za-z0-9_]+)", str(text or ""))
    assert m is not None, f"Expected job_id=... in {text!r}"
    return m.group(1)


def test_science_workers_job_ids_reader_log_status_cancel_and_batch_delivery(tmp_path: Path) -> None:
    from agent_utils.core.events import TurnSettled
    from agent_zoo.events import SessionStopResult, StopSession
    from agent_zoo.features.turn.idle_policy import has_active_child_jobs

    sess, sim, frontend, drv, fs_drv, captured = _build_session(tmp_path)
    stop_ops: list[tuple[Any, Any]] = []
    sim.register_handler(StopSession, lambda op_id, req, _sim: (stop_ops.append((op_id, req)), SimPending)[1])
    try:
        sim.inject(SessionReady(session_id="sess-obs"))
        sim.run_until_idle()

        # Register 4 sources with full text so we can test verify + ask + batching + cancel.
        for i in range(1, 5):
            _run_tool(sim, "register_source", {"title": f"Paper {i}", "authors": f"Author{i}", "year": 2026}, f"reg_{i}")
            _run_tool(
                sim,
                "set_source_text",
                {"source_id": f"src_{i:02d}", "kind": "fulltext", "text": f"# Paper {i}\nFull text body {i}.\n"},
                f"ft_{i}",
            )

        # Legacy max_inline_answer_chars in config.yaml is silently ignored; reader reports
        # are always delivered in full via ScienceReportDelivery and archived in a scratch buffer.
        workbench_runtime(sess.state).config = ScienceWorkbenchConfig.from_dict(
            {"limits": {"max_inline_answer_chars": 24_000}}
        )

        # 1. verify_source and ask_source both return job_id and register in rlm_status + idle_policy.
        tc_v = _run_tool(sim, "verify_source", {"source_id": "src_01"}, "v1")
        assert not tc_v.error
        assert "Dispatched verifier for [src_01]" in tc_v.result
        jid_v1 = _extract_job_id(tc_v.result)
        assert re.fullmatch(r"sciver_001_[0-9a-f]{12}", jid_v1)
        v_op, v_req = _captured_of(captured, SpawnSession)[-1]
        assert v_req.result_key == jid_v1

        tc_a = _run_tool(sim, "ask_source", {"source_id": "src_02", "questions": ["Q1?", "Q2?"]}, "a1")
        assert not tc_a.error
        assert "Dispatched reader for [src_02]" in tc_a.result
        jid_a2 = _extract_job_id(tc_a.result)
        assert re.fullmatch(r"sciask_002_[0-9a-f]{12}", jid_a2)
        a_op, a_req = _captured_of(captured, SpawnSession)[-1]
        assert a_req.result_key == jid_a2

        assert has_active_child_jobs(sess.state) is True

        # rlm_status sees both science workers (by listing AND by job_id OR child_session_id!).
        tc_st = _run_tool(sim, "rlm_status", {"include_completed": False, "refresh": False}, "st1")
        assert not tc_st.error
        assert jid_v1 in tc_st.result
        assert jid_a2 in tc_st.result
        assert "source=science-workbench" in tc_st.result

        tc_st_child = _run_tool(sim, "rlm_status", {"job_id": v_req.session_id, "refresh": False}, "st2")
        assert not tc_st_child.error
        assert jid_v1 in tc_st_child.result

        # 2. cancel_rlm cancels an active science worker cleanly.
        tc_v3 = _run_tool(sim, "verify_source", {"source_id": "src_03"}, "v3")
        jid_v3 = _extract_job_id(tc_v3.result)
        assert jid_v3.startswith("sciver_003_")
        _, v3_req = _captured_of(captured, SpawnSession)[-1]
        tc_cancel = _run_tool(sim, "cancel_rlm", {"job_id": jid_v3, "reason": "no longer needed"}, "c3")
        assert not tc_cancel.error
        assert jid_v3 in tc_cancel.result
        assert len(stop_ops) == 1
        stop_op_id, stop_req = stop_ops[-1]
        assert stop_req.result_key == v3_req.result_key == jid_v3
        sim.inject(IoCompleted(op_id=stop_op_id, value=SessionStopResult(status="stopped")))
        sim.run_until_idle()
        assert workbench_state(sess.state).active_jobs[jid_v3]["status"] == "cancelled"
        assert workbench_state(sess.state).sources["src_03"]["verification_status"] == "unverified"

        # 3. Complete verifier (with 1,200-char single-line Evidence) + large reader (12,000 chars)
        #    + short reader (120 chars) ALL in a single batch while active_llm is busy!
        tc_a4 = _run_tool(sim, "ask_source", {"source_id": "src_04", "questions": ["Short Q?"]}, "a4")
        jid_a4 = _extract_job_id(tc_a4.result)
        assert jid_a4.startswith("sciask_004_")
        a4_op, _ = _captured_of(captured, SpawnSession)[-1]

        # Seed an assistant entry and hold delivery with active_llm so all 3 batch together.
        sess.state.entries.append(
            Entry(messages=[{"role": "assistant", "content": "working"}], index=len(sess.state.entries), step=1)
        )
        sess.state.active_llm = "op_llm_busy"

        long_evidence = (
            "Verified across arXiv API, OpenAlex, and Crossref with full author alignment. " * 15
        ).strip()
        assert 1000 < len(long_evidence) < 2000
        sim.inject(
            IoCompleted(
                op_id=v_op,
                value={
                    "summary": "Verified src_01",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "verified",
                                "reason": long_evidence,
                                "sources_consulted": ["https://arxiv.org/abs/2601.00001", "https://openalex.org/W1"],
                            }
                        )
                    },
                },
            )
        )
        # 12,000-char reader answer (previously pasted inline without a buffer and mangled!)
        medium_huge_answers = "\n".join(
            f"Q1 detail line {i}: " + ("evidence " * 12).strip() for i in range(100)
        )
        assert 10_000 < len(medium_huge_answers) < 20_000
        sim.inject(
            IoCompleted(
                op_id=a_op,
                value={
                    "summary": "Answered Q1 and Q2 thoroughly from Section 3.",
                    "outputs": {"answers": medium_huge_answers},
                },
            )
        )
        # Short reader answer (always gets a scratch buffer AND shows inline!)
        sim.inject(
            IoCompleted(
                op_id=a4_op,
                value={
                    "summary": "Short concise answer.",
                    "outputs": {"answers": "Short Q answer: 42 Hz (Section 2)."},
                },
            )
        )
        sim.run_until_idle()

        # Release active_llm -> TurnSettled delivers all 3 in one merged batch!
        sess.state.active_llm = None
        sim.inject(TurnSettled())
        sim.run_until_idle()

        delivered = sess.state.entries[-1].messages[0]["content"]
        # All 3 completion headers + job IDs survived intact!
        assert f"job={jid_v1}" in delivered
        assert f"job={jid_a2}" in delivered
        assert f"job={jid_a4}" in delivered
        # 1,200-char single-line Evidence was NOT cut in the middle!
        assert long_evidence in delivered
        # 12,000-char reader answer is delivered IN FULL via ScienceReportDelivery without truncation!
        assert medium_huge_answers in delivered
        assert "Preview:" not in delivered
        assert "[Interrupt truncated by safety cap before delivery.]" not in delivered
        # Short reader BOTH stored in a buffer AND shown inline!
        assert "42 Hz (Section 2)" in delivered

        buf2 = workbench_state(sess.state).active_jobs[jid_a2].get("answer_buffer_id", "")
        buf4 = workbench_state(sess.state).active_jobs[jid_a4].get("answer_buffer_id", "")
        assert buf2 and buf2 in delivered
        assert buf4 and buf4 in delivered
        assert _read_buf(sess, buf2) == medium_huge_answers
        assert _read_buf(sess, buf4) == "Short Q answer: 42 Hz (Section 2)."

        # 4. get_source surfaces reader_log with job_id and buffer_id!
        tc_gs = _run_tool(sim, "get_source", {"source_id": "src_02"}, "gs2")
        assert not tc_gs.error
        assert "recent_reader_log:" in tc_gs.result
        assert jid_a2 in tc_gs.result
        assert f"buffer={buf2}" in tc_gs.result

        # 5. All science workers terminal -> idle_policy reports False.
        assert has_active_child_jobs(sess.state) is False
        frontend.raise_if_failed()
    finally:
        drv.close()
        fs_drv.close()


def test_science_cancel_edge_cases_and_large_corpus_chunked_ws_delivery(tmp_path: Path) -> None:
    import asyncio
    import aiohttp
    from agent_zoo.events import SessionStopResult, StopSession
    from agent_zoo.transport.session_io import SessionIO
    from agent_zoo.transport.websocket import SessionWebSocketServer
    from agent_zoo.transport.ws_client_state import ModernWsClientState
    from science_workbench_lib.panels import build_catalog_panel, build_sources_panel

    sess, sim, frontend, drv, fs_drv, captured = _build_session(tmp_path)
    stop_ops: list[tuple[Any, Any]] = []
    sim.register_handler(StopSession, lambda op_id, req, _sim: (stop_ops.append((op_id, req)), SimPending)[1])
    try:
        sim.inject(SessionReady(session_id="sess-cancel-edge"))
        sim.run_until_idle()

        for i in range(1, 4):
            _run_tool(sim, "register_source", {"title": f"Edge Paper {i}", "year": 2026}, f"er_{i}")
            _run_tool(
                sim,
                "set_source_text",
                {"source_id": f"src_{i:02d}", "kind": "fulltext", "text": f"Full text {i}\n"},
                f"eft_{i}",
            )

        # Case A (Finding #1): StopSession returns status="result_ready" with completed result -> MUST complete!
        tc_ea1 = _run_tool(sim, "ask_source", {"source_id": "src_01", "questions": ["Q?"]}, "ea1")
        jid_ea1 = _extract_job_id(tc_ea1.result)
        _run_tool(sim, "cancel_rlm", {"job_id": jid_ea1, "reason": "stop"}, "ec1")
        stop_op1, _ = stop_ops[-1]
        sim.inject(
            IoCompleted(
                op_id=stop_op1,
                value=SessionStopResult(
                    status="result_ready",
                    result={"summary": "Finished just in time.", "outputs": {"answers": "Final answer."}},
                ),
            )
        )
        sim.run_until_idle()
        assert workbench_state(sess.state).active_jobs[jid_ea1]["status"] == "completed"
        assert any("Finished just in time." in m for m in _all_interrupt_texts(sess))

        # Case B (Finding #1 + #5): StopSession returns not_cancelled / IoFailed -> reverts to running!
        tc_ev2 = _run_tool(sim, "verify_source", {"source_id": "src_02"}, "ev2")
        jid_ev2 = _extract_job_id(tc_ev2.result)
        _run_tool(sim, "cancel_rlm", {"job_id": jid_ev2, "reason": "try stop"}, "ec2")
        # While cancelling, duplicate verify_source MUST be rejected (Finding #5).
        tc_dup = _run_tool(sim, "verify_source", {"source_id": "src_02"}, "ev2_dup")
        assert "ERROR:" in tc_dup.result
        stop_op2, _ = stop_ops[-1]
        sim.inject(IoCompleted(op_id=stop_op2, value=SessionStopResult(status="not_cancelled", note="busy")))
        sim.run_until_idle()
        assert workbench_state(sess.state).active_jobs[jid_ev2]["status"] == "running"

        # Case C (Finding #3): Watched spawn op fails while status=="cancelling" -> cancels cleanly (restores prior_status)!
        tc_ev3 = _run_tool(sim, "verify_source", {"source_id": "src_03"}, "ev3")
        jid_ev3 = _extract_job_id(tc_ev3.result)
        v3_op, _ = _captured_of(captured, SpawnSession)[-1]
        _run_tool(sim, "cancel_rlm", {"job_id": jid_ev3, "reason": "user abort"}, "ec3")
        sim.inject(IoFailed(op_id=v3_op, error="terminated by signal"))
        sim.run_until_idle()
        assert workbench_state(sess.state).active_jobs[jid_ev3]["status"] == "cancelled"
        assert workbench_state(sess.state).sources["src_03"]["verification_status"] == "unverified"

        # Case D (Structural state-chunking-v1): Even a >1.5 MiB untruncated panel (120 verbose
        # sources + 240 verbose spans) transfers intact over WebSocket with zero clipping!
        dur = workbench_state(sess.state)
        for idx in range(4, 121):
            sid = f"src_{idx:03d}"
            dur.sources[sid] = {
                "id": sid,
                "title": f"Large Corpus Paper {idx} on State Space Models",
                "authors": "Alice Smith, Bob Jones, Carol Lee",
                "year": 2026,
                "venue": "IEEE Transactions on Signal Processing",
                "doi": f"10.1109/TSP.2026.{idx:05d}",
                "url": f"https://arxiv.org/abs/2601.{idx:05d}",
                "abstract": ("Detailed scientific abstract describing selective state spaces. " * 30).strip(),
                "findings": ("Key empirical finding with quantitative ablation results. " * 25).strip(),
                "verification_status": "verified",
                "status": "verified",
                "access_tier": "full_text",
                "verification_summary": ("Confirmed across arXiv, OpenAlex, and Crossref. " * 20).strip(),
                "verification_log": [
                    {"timestamp": "2026-12-05T03:47:00Z", "status": "verified", "actor": "science-verifier", "reason": "x" * 1000}
                ],
                "tags": ["ssm", "rf"],
                "pinned": idx % 10 == 0,
            }
            for j in range(2):
                sp_id = f"span_{idx:03d}_{j}"
                dur.spans[sp_id] = {
                    "id": sp_id,
                    "source_id": sid,
                    "claim": f"Paper {idx} achieves state-of-the-art accuracy on benchmark {j}.",
                    "quote": ("Verbatim excerpt from Table II showing strong gains across SNR regimes. " * 20).strip(),
                    "verification_status": "supported",
                    "mode": "regex_buffer",
                    "target_buffer": "fulltext",
                    "location": "Table II",
                }
        panel_dict = build_sources_panel(dur).to_dict()
        raw_bytes = len(json.dumps(panel_dict, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert raw_bytes > 1_048_576, f"Expected >1 MiB untruncated panel, got {raw_bytes}"

        async def _verify_chunked_ws_transfer() -> None:
            io = SessionIO(session_id="sess-big-science")
            io.set("ui.panel.science.sources", panel_dict)
            srv = SessionWebSocketServer(io, host="127.0.0.1", port=0)
            await srv.start()
            try:
                proto = ModernWsClientState(max_frame_bytes=1_048_576)
                async with aiohttp.ClientSession() as http:
                    async with http.ws_connect(srv.websocket_url) as ws:
                        proto.feed_text(await ws.receive_str())
                        sub = proto.build_subscribe_modern_frame(
                            state_keys=(),
                            state_prefixes=("ui.",),
                            max_frame_bytes=1_048_576,
                            state_chunking=True,
                        )
                        proto.mark_modern_subscribed()
                        await ws.send_json(sub)
                        seen: list[str] = []
                        while "ui.panel.science.sources" not in proto.state:
                            raw = await asyncio.wait_for(ws.receive_str(), timeout=5.0)
                            assert len(raw.encode("utf-8")) <= 1_048_576
                            r = proto.feed_text(raw)
                            assert r.protocol_error is None
                            seen.append(r.frame["type"])
                        assert "state_chunk_start" in seen
                        assert "state_chunk_end" in seen
                        assert proto.state["ui.panel.science.sources"] == panel_dict
            finally:
                await srv.stop()

        asyncio.run(_verify_chunked_ws_transfer())
        # Catalog panel also builds full untruncated payload cleanly.
        assert build_catalog_panel(dur).panel_id == PANEL_CATALOG_ID
        frontend.raise_if_failed()
    finally:
        drv.close()
        fs_drv.close()


def test_special_index_and_note_buffers_and_search_corpus(tmp_path: Path) -> None:
    """Verify readonly science_sources/science_spans/science_notes/scinote_* buffers and search_corpus."""
    from agent_utils.features.buffers import Grep, View
    from science_workbench_lib.state import (
        SCIENCE_NOTES_BUFFER_ID,
        SCIENCE_SOURCES_BUFFER_ID,
        SCIENCE_SPANS_BUFFER_ID,
        bind_science_namespaces,
        note_buffer_id,
    )

    sess, sim, _fe, drv, fs_drv, _captured = _build_session(tmp_path)
    try:
        bind_science_namespaces(sess.state)
        r1 = _run_tool(
            sim,
            "register_source",
            {
                "title": "RadMamba: Selective State Spaces for Raw Radar IQ",
                "authors": "Alice Smith, Bob Jones",
                "year": 2026,
                "venue": "IEEE TSP",
                "abstract": "RadMamba processes streaming radar IQ chirps in linear time.",
                "tags": ["radar", "ssm"],
            },
        ).result
        assert "src_01" in r1
        r2 = _run_tool(
            sim,
            "register_source",
            {
                "title": "ChirpFormer: Transformer Baselines for FMCW Radar",
                "authors": "Carol Lee",
                "year": 2025,
                "abstract": "Evaluates attention baselines on range-Doppler cubes.",
                "tags": ["radar", "transformer"],
            },
        ).result
        assert "src_02" in r2

        _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_01",
                "kind": "fulltext",
                "text": (
                    "Section 1 Introduction\n"
                    "We introduce RadMamba for streaming FMCW chirp processing.\n"
                    "Section 4 Results\n"
                    "At 16 chirps, RadMamba achieves 94.2% macro-F1 versus 87.5% for CNN.\n"
                    "Checkpoint selection used the test split (caveat).\n"
                ),
            },
        )
        _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_02",
                "kind": "fulltext",
                "text": (
                    "Section 1 Overview\n"
                    "ChirpFormer requires quadratic memory over long chirp budgets.\n"
                ),
            },
        )
        _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "RadMamba beats CNN at 16 chirps (94.2% vs 87.5%)",
                "start_regex": r"At 16 chirps",
                "end_regex": r"for CNN\.",
                "location": "Section 4",
            },
        )
        note_res = _run_tool(
            sim,
            "add_research_note",
            {
                "title": "Streaming radar comparison",
                "body": "Comparing [src_01] and [src_02]: RadMamba wins on chirp budget latency, but test-split checkpointing is a caveat.",
                "source_ids": ["src_01", "src_02"],
            },
        ).result
        assert "note_01" in note_res
        assert "scinote_note_01" in note_res

        src_idx = _read_buf(sess, SCIENCE_SOURCES_BUFFER_ID)
        assert "src_01" in src_idx and "ref_src_01_fulltext" in src_idx and "RadMamba" in src_idx
        assert "src_02" in src_idx and "ChirpFormer" in src_idx

        sp_idx = _read_buf(sess, SCIENCE_SPANS_BUFFER_ID)
        assert "span_01" in sp_idx and "94.2%" in sp_idx and "scispan_span_01" in sp_idx

        nt_idx = _read_buf(sess, SCIENCE_NOTES_BUFFER_ID)
        assert "note_01" in nt_idx and "Streaming radar comparison" in nt_idx and "test-split checkpointing" in nt_idx

        single_note = _read_buf(sess, note_buffer_id("note_01"))
        assert "Streaming radar comparison" in single_note
        assert "linked_sources: src_01, src_02" in single_note

        # Standard View and Grep tools work seamlessly on special index & note buffers.
        view_out = _run_tool(sim, "view", {"buffer": SCIENCE_NOTES_BUFFER_ID}).result
        assert "Streaming radar comparison" in view_out
        grep_out = _run_tool(sim, "grep", {"pattern": r"94\.2%", "buffer": SCIENCE_SPANS_BUFFER_ID}).result
        assert "94.2%" in grep_out

        # close_buffer refuses to close readonly index and note buffers.
        close_idx = _run_tool(sim, "close_buffer", {"buffer": SCIENCE_SOURCES_BUFFER_ID}).result
        assert "ERROR" in close_idx and "read-only" in close_idx
        close_nt = _run_tool(sim, "close_buffer", {"buffer": "scinote_note_01"}).result
        assert "ERROR" in close_nt and "read-only" in close_nt

        # search_corpus searches across all tracked full texts, abstracts, metadata, spans, and notes.
        all_hits = _run_tool(sim, "search_corpus", {"pattern": "chirp"}).result
        assert "ref_src_01_fulltext" in all_hits
        assert "ref_src_02_fulltext" in all_hits
        assert "span_01" in all_hits
        assert "scinote_note_01" in all_hits

        # Scope & source_ids filters work cleanly.
        ft_only = _run_tool(
            sim,
            "search_corpus",
            {"pattern": r"94\.2%", "scope": "fulltext", "source_ids": ["src_01"]},
        ).result
        assert "ref_src_01_fulltext" in ft_only
        assert "L4>" in ft_only
        assert "src_02" not in ft_only

        notes_only = _run_tool(sim, "search_corpus", {"pattern": "checkpointing", "scope": "notes"}).result
        assert "note_01" in notes_only and "scinote_note_01" in notes_only

        bad_scope = _run_tool(sim, "search_corpus", {"pattern": "foo", "scope": "bogus"}).result
        assert "ERROR" in bad_scope
        bad_rx = _run_tool(sim, "search_corpus", {"pattern": "[unclosed"}).result
        assert "ERROR" in bad_rx
    finally:
        drv.close()
        fs_drv.close()


def test_ephemeral_temp_paths_not_persisted_in_local_path(tmp_path: Path) -> None:
    """Ingesting OCR output from /tmp or /var/folders must not leak temp paths into local_path."""
    from science_workbench_lib.state import is_ephemeral_temp_path
    from science_workbench_lib.workers import _apply_verifier_report

    assert is_ephemeral_temp_path("/tmp/ocr_run/paper.md")
    assert is_ephemeral_temp_path("/private/var/folders/xx/yy/T/marker/paper.md")
    assert is_ephemeral_temp_path("/var/tmp/extract.txt")
    assert not is_ephemeral_temp_path("/Users/alice/papers/radmamba.md")
    assert not is_ephemeral_temp_path("papers/radmamba.md")

    sess, sim, _fe, drv, fs_drv, _captured = _build_session(tmp_path)
    try:
        _run_tool(sim, "register_source", {"title": "Temp OCR Test Paper"})
        # Simulate set_source_text(path=...) where tmp_path lives under /private/var/folders or /tmp.
        ocr_file = tmp_path / "ocr_output.md"
        ocr_file.write_text("# Temp OCR Paper\nFull extracted markdown content.\n", encoding="utf-8")
        res = _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "path": str(ocr_file)},
        ).result
        assert "ref_src_01_fulltext" in res
        dur = workbench_state(sess.state)
        if is_ephemeral_temp_path(str(ocr_file.resolve())):
            assert dur.sources["src_01"]["local_path"] == ""

        # Verifier canonical_metadata.local_path pointing at /tmp is also ignored.
        _apply_verifier_report(
            sess.state,
            {"job_id": "sciver_001", "source_id": "src_01"},
            outputs={
                "verification_report": json.dumps(
                    {
                        "verification_status": "verified",
                        "access_tier": "full_text",
                        "canonical_metadata": {
                            "title": "Temp OCR Test Paper",
                            "local_path": "/tmp/verifier_ocr_scratch/paper.md",
                        },
                        "sources_consulted": ["https://arxiv.org/abs/2601.00001", "https://doi.org/10.1000/test"],
                        "content_matches_metadata": True,
                        "reason": "Verified across 2 sources.",
                    }
                )
            },
            summary="Verified",
            emit=lambda _ev: None,
        )
        assert dur.sources["src_01"]["local_path"] == ""

        # Legacy ephemeral local_path values are hidden from get_source and UI detail panel.
        dur.sources["src_01"]["local_path"] = "/tmp/old_session_ocr/paper.md"
        got = _run_tool(sim, "get_source", {"source_id": "src_01"}).result
        assert "/tmp/old_session_ocr/paper.md" not in got
        panel_json = json.dumps(build_sources_panel(dur).to_dict())
        assert "/tmp/old_session_ocr/paper.md" not in panel_json
    finally:
        drv.close()
        fs_drv.close()


def test_ask_source_and_interactive_reader_always_inject_full_text_in_context(tmp_path: Path) -> None:
    """Readers ALWAYS receive 100% of source text directly in context — never input://source_text chunking."""
    import science_reader_mode
    from agent_utils.core.state import Entry, State
    from agent_zoo.events import SessionDataReceived, UserEntriesAppended
    from agent_zoo.features.ui_panels import UiActionEvent
    from science_workbench_lib.config import ScienceLimitsConfig
    from science_workbench_lib.workers import (
        DIRECT_LAUNCH_INLINE_JSON_BYTES,
        READER_SOURCE_ARTIFACT_PLACEHOLDER,
    )

    sess, sim, _fe, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        # Even if an old config.yaml sets a low legacy max_reader_inline_chars (e.g. 50k or 280k),
        # a 360,000-char paper (like a long arXiv paper) MUST still be inlined directly in first_user_message!
        workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
            limits=ScienceLimitsConfig(max_reader_inline_chars=50_000)
        )
        _run_tool(sim, "register_source", {"title": "Long 360k-char Paper"})
        medium_long_text = "Section: Experimental Details for RadMamba.\n" * 8_500  # ~365k chars
        assert 350_000 < len(medium_long_text) < 400_000
        _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "text": medium_long_text},
        )

        tc1 = _run_tool(
            sim,
            "ask_source",
            {"source_id": "src_01", "questions": ["What are the exact experimental details?"]},
            "tc_ask_1",
        )
        assert not tc1.error
        spawns = _captured_of(captured, SpawnSession)
        assert len(spawns) == 1
        req = spawns[-1][1]
        assert "input://source_text" not in req.spec.first_user_message
        assert "list_buffers" not in req.spec.first_user_message
        assert medium_long_text in req.spec.first_user_message
        assert req.inputs == ()

        # Now test a gigantic >700k-char document that would exceed DIRECT_LAUNCH_INLINE_JSON_BYTES:
        # It must carry the full text via SessionArtifact(kind="text") + placeholder (staying well
        # under Agent Zoo's 1 MiB launch JSON limit) AND ScienceReaderSourceInjector must expand
        # 100% of the text directly into the reader's first entry before the LLM runs!
        _run_tool(sim, "register_source", {"title": "Giant 750k-char Dissertation"})
        giant_text = "Chapter 1: Deep Theoretical Analysis of State Spaces.\n" * 14_500  # ~754k chars
        assert len(giant_text) > DIRECT_LAUNCH_INLINE_JSON_BYTES
        _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_02", "kind": "fulltext", "text": giant_text},
        )

        tc2 = _run_tool(
            sim,
            "ask_source",
            {"source_id": "src_02", "questions": ["Summarize Chapter 1."]},
            "tc_ask_2",
        )
        assert not tc2.error
        req2 = _captured_of(captured, SpawnSession)[-1][1]
        assert "input://source_text" not in req2.spec.first_user_message
        assert READER_SOURCE_ARTIFACT_PLACEHOLDER in req2.spec.first_user_message
        assert len(req2.inputs) == 1
        assert req2.inputs[0].name == "source_text"
        assert req2.inputs[0].kind == "text"
        assert req2.inputs[0].data == giant_text

        # Simulate child science-reader startup: SessionDataReceived arrives before UserEntriesAppended.
        child_state = State()
        injector = science_reader_mode.ScienceReaderSourceInjector()
        injector.handle(
            SessionDataReceived(
                sender_session_id="parent",
                sender_instance_id="",
                channel="startup_inputs",
                artifacts=req2.inputs,
                message="",
            ),
            child_state,
            lambda _ev: None,
        )
        child_state.entries.append(
            Entry(
                messages=[{"role": "user", "content": req2.spec.first_user_message}],
                index=0,
                step=0,
            )
        )
        injector.handle(UserEntriesAppended(entries=({"entry_index": 0},)), child_state, lambda _ev: None)
        expanded_user = child_state.entries[0].messages[0]["content"]
        assert READER_SOURCE_ARTIFACT_PLACEHOLDER not in expanded_user
        assert giant_text in expanded_user

        # Same for interactive reader (startup_system_message expanded immediately on SessionDataReceived).
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="ask_interactive",
                item_id="src_02",
            )
        )
        sim.run_until_idle()
        req3 = _captured_of(captured, SpawnSession)[-1][1]
        assert "input://source_text" not in req3.spec.startup_system_message
        assert READER_SOURCE_ARTIFACT_PLACEHOLDER in req3.spec.startup_system_message
        assert len(req3.inputs) == 1 and req3.inputs[0].kind == "text"

        int_state = State()
        int_state.entries.append(
            Entry(
                messages=[{"role": "system", "content": req3.spec.startup_system_message}],
                index=0,
                step=0,
            )
        )
        injector.handle(
            SessionDataReceived(
                sender_session_id="parent",
                sender_instance_id="",
                channel="startup_inputs",
                artifacts=req3.inputs,
                message="",
            ),
            int_state,
            lambda _ev: None,
        )
        expanded_sys = int_state.entries[0].messages[0]["content"]
        assert READER_SOURCE_ARTIFACT_PLACEHOLDER not in expanded_sys
        assert giant_text in expanded_sys
    finally:
        drv.close()
        fs_drv.close()


def test_science_prompt_addendum_is_cache_stable_across_corpus_mutations(tmp_path: Path) -> None:
    """System prompt rendering must stay byte-identical across corpus state mutations."""
    sess, sim, _frontend, drv, fs_drv, _captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-cache-stable"))
        sim.run_until_idle()

        def _render_system() -> str:
            sim.inject(RenderRequested(channels=(MODEL_RENDER_CHANNEL,)))
            sim.run_until_idle()
            return str(sess.state.entries[0].render(sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"])

        baseline = _render_system()
        assert "## Science Workbench Environment" in baseline
        assert "search_corpus" in baseline
        assert "science_sources" in baseline
        assert "sess-cache-stable" not in baseline
        assert "0 sources" not in baseline

        # Register source, add fulltext, attribute span, add note, update metadata, rename corpus key, remove source.
        _run_tool(sim, "register_source", {"title": "Cache Stability Paper"}, "cs1")
        assert _render_system() == baseline

        _run_tool(
            sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "text": "Measured cache hit rate reached 98.1%."},
            "cs2",
        )
        assert _render_system() == baseline

        _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Hit rate reached 98.1%",
                "start_regex": "Measured cache",
                "end_regex": r"98\.1%\.",
                "target_buffer": "fulltext",
            },
            "cs3",
        )
        assert _render_system() == baseline

        _run_tool(sim, "add_research_note", {"title": "Note 1", "content": "Prompt prefix stayed invariant."}, "cs4")
        assert _render_system() == baseline

        _run_tool(sim, "update_source", {"source_id": "src_01", "year": 2026}, "cs5")
        assert _render_system() == baseline

        _run_tool(sim, "save_corpus", {"corpus_key": "renamed-corpus"}, "cs6")
        assert _render_system() == baseline

        _run_tool(sim, "remove_source", {"source_id": "src_01"}, "cs7")
        assert _render_system() == baseline
    finally:
        drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 15. Live CAS Shared Corpus, Conditional RLM Bridge (Nested), & Tree Verifier Cap
# ---------------------------------------------------------------------------


def _build_rlm_bridge_session(
    tmp_path: Path,
    *,
    state_root: Path,
    project_name: str = "testproj",
    mode_name: str = "rlm",
    root_session_id: str = "",
    parent_session_id: str = "",
    tree_depth: int = 1,
    capture_timers: bool = False,
) -> tuple[Session, SimulationRuntime, ScienceCorpusDriver, list[tuple[Any, Any]]]:
    import science_rlm_bridge
    from agent_zoo.core.feature_state import rlm_state, session_contract, session_state

    cfg = load_layered_config()
    cfg["state_root"] = str(state_root)
    cfg["store_root"] = str(state_root)
    cfg["project_name"] = project_name

    sess = Session(system_prompt="RLM system prompt.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.project_name = project_name
    smeta.mode_name = mode_name
    if parent_session_id:
        smeta.parent_session_id = parent_session_id
    if root_session_id:
        rstate = rlm_state(sess.state)
        rstate.root_session_id = root_session_id
        rstate.depth = tree_depth
        contract = session_contract(sess.state)
        contract.active = True
        contract.result_key = f"rlm_job_{tree_depth}"
        contract.root_session_id = root_session_id
        contract.tree_depth = tree_depth

    base = "rlm-readonly" if mode_name in {"rlm-readonly", "rlm_readonly", "science-reader"} else "rlm"
    builder = derive_pipeline_builder(
        sess,
        base=base,
        config=cfg,
        include_plugins=False,
        include_llm_drivers=False,
    )
    science_rlm_bridge.register_features(builder, config=cfg)
    sess.pipeline = builder.build(suppress_warnings=True)

    sim = SimulationRuntime(sess)
    captured: list[tuple[Any, Any]] = []
    captured_req_types: tuple[type, ...] = (SpawnSession, ObserveSession, AdoptSession)
    if capture_timers:
        from agent_utils.core.io import StartTimer

        captured_req_types = (*captured_req_types, StartTimer)
    for req_cls in captured_req_types:
        sim.register_handler(req_cls, lambda op_id, req, _sim: (captured.append((op_id, req)), SimPending)[1])

    drv = ScienceCorpusDriver()
    drv.register_sim(sim)
    return sess, sim, drv, captured


def test_cas_shared_corpus_live_across_parent_rlm_and_nested_rlm(tmp_path: Path) -> None:
    """Parent science session, child RLM, and nested grandchild RLM share one live CAS corpus."""
    from agent_utils.core.events import TurnSettled
    from agent_zoo.core.feature_state import session_state
    from agent_zoo.features.turn._helpers import has_turn_blockers
    from science_workbench_lib.state import science_tools_available
    from science_workbench_lib.corpus_driver import CorpusCasMutateRequest

    state_root = tmp_path / "shared_state"
    root_sess, root_sim, _fe, root_drv, fs_drv, _cap = _build_session(tmp_path)
    root_sess.state.config["state_root"] = str(state_root)
    root_sess.state.config["store_root"] = str(state_root)
    root_sess.state.config["project_name"] = "sharedproj"
    session_state(root_sess.state).project_name = "sharedproj"

    child_drv = None
    grand_drv = None
    try:
        root_sim.inject(SessionReady(session_id="root-sci-1"))
        root_sim.run_until_idle()

        tc_r1 = _run_tool(
            root_sim,
            "register_source",
            {"title": "Root Anchor Paper", "authors": "Alice", "year": 2025, "doi": "10.1000/root.1"},
            "r1",
        )
        assert not tc_r1.error and "[src_01]" in tc_r1.result
        tc_ft1 = _run_tool(
            root_sim,
            "set_source_text",
            {"source_id": "src_01", "kind": "fulltext", "text": "Key finding: CAS latency is 0.4 ms.\n"},
            "r2",
        )
        assert not tc_ft1.error

        # Spawn child RLM descended from root-sci-1
        child_sess, child_sim, child_drv, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="sharedproj",
            mode_name="rlm",
            root_session_id="root-sci-1",
            parent_session_id="root-sci-1",
            tree_depth=1,
        )
        # Before SessionReady, bridge tools are hidden.
        assert science_tools_available(child_sess.state, write=True, bridge_only=True) is False
        child_sim.inject(SessionReady(session_id="rlm-child-1"))
        child_sim.run_until_idle()
        assert has_turn_blockers(child_sess.state) is False
        assert science_tools_available(child_sess.state, write=True) is True
        assert workbench_state(child_sess.state).corpus_key == "root-sci-1"

        # Child RLM sees prompt addendum and all science tools available in tool_schemas.
        child_sys = child_sess.state.entries[0].render(child_sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"]
        assert "Shared Science Workbench Corpus (Live CAS Access)" in child_sys
        assert "root-sci-1" not in child_sys  # cache-stable: no mutable corpus key in entries[0]
        for tool_name in ("register_source", "verify_source", "ask_source", "search_corpus", "attribute_span"):
            assert child_sess.state.tool_schemas[tool_name]["available"] is True

        # Child RLM reads parent's source via search_corpus and view(buffer=...)
        tc_c_search = _run_tool(child_sim, "search_corpus", {"pattern": "0\\.4 ms"}, "cs1")
        assert not tc_c_search.error and "src_01" in tc_c_search.result
        tc_c_view = _run_tool(child_sim, "view", {"buffer": ref_fulltext_buffer_id("src_01")}, "cv1")
        assert not tc_c_view.error and "CAS latency is 0.4 ms" in tc_c_view.result

        # Child RLM registers src_02, attributes span_01 on src_01, and adds note_01
        tc_c_reg = _run_tool(
            child_sim,
            "register_source",
            {"title": "Child Discovered Paper", "authors": "Bob", "year": 2026},
            "cr1",
        )
        assert not tc_c_reg.error and "[src_02]" in tc_c_reg.result
        tc_c_span = _run_tool(
            child_sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "CAS latency is 0.4 ms",
                "start_regex": "CAS latency",
                "end_regex": r"0\.4 ms\.",
            },
            "csp1",
        )
        assert not tc_c_span.error and "[span_01]" in tc_c_span.result
        tc_c_note = _run_tool(
            child_sim,
            "add_research_note",
            {"title": "Child Synthesis", "body": "Confirmed [src_01] and found [src_02].", "source_ids": ["src_01", "src_02"]},
            "cn1",
        )
        assert not tc_c_note.error and "[note_01]" in tc_c_note.result

        # Prompt system message stayed byte-identical on child RLM across all corpus writes!
        child_sim.inject(RenderRequested(channels=(MODEL_RENDER_CHANNEL,)))
        child_sim.run_until_idle()
        assert child_sess.state.entries[0].render(child_sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"] == child_sys

        # Nested grandchild RLM (depth=2) also inherits root-sci-1 and sees everything live!
        grand_sess, grand_sim, grand_drv, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="sharedproj",
            mode_name="rlm",
            root_session_id="root-sci-1",
            parent_session_id="rlm-child-1",
            tree_depth=2,
        )
        grand_sim.inject(SessionReady(session_id="rlm-grand-1"))
        grand_sim.run_until_idle()
        assert science_tools_available(grand_sess.state, write=True) is True
        tc_g_list = _run_tool(grand_sim, "list_sources", {}, "gl1")
        assert "src_01" in tc_g_list.result and "src_02" in tc_g_list.result
        tc_g_reg = _run_tool(grand_sim, "register_source", {"title": "Grandchild Paper", "year": 2026}, "gr1")
        assert not tc_g_reg.error and "[src_03]" in tc_g_reg.result

        # Primary session immediately sees child + grandchild additions via tools AND view(science_sources)!
        tc_p_view = _run_tool(root_sim, "view", {"buffer": "science_sources"}, "pv1")
        assert not tc_p_view.error
        assert "src_01" in tc_p_view.result and "src_02" in tc_p_view.result and "src_03" in tc_p_view.result
        assert "span_01" in workbench_state(root_sess.state).spans
        assert "note_01" in workbench_state(root_sess.state).notes

        # CAS expected_version conflict check works directly in driver
        conflict_res = root_drv.execute(
            CorpusCasMutateRequest(
                state_root=str(state_root),
                project_name="sharedproj",
                corpus_key="root-sci-1",
                op="register_source",
                payload={"title": "Stale Version Paper"},
                expected_version=1,
            )
        )
        assert conflict_res["status"] == "conflict"
        assert conflict_res["actual_version"] > 1

        # Background CAS sync on TurnSettled keeps primary session in sync cleanly
        root_sim.inject(TurnSettled())
        root_sim.run_until_idle()
    finally:
        root_drv.close()
        fs_drv.close()
        if child_drv is not None:
            child_drv.close()
        if grand_drv is not None:
            grand_drv.close()


def test_rlm_bridge_conditional_activation_and_mode_exclusions(tmp_path: Path) -> None:
    """Non-science RLMs, science-reader, and science-verifier never get bridge tools; rlm-readonly gets read-only."""
    from agent_zoo.core.feature_state import session_state
    from agent_zoo.features.turn._helpers import has_turn_blockers
    from science_workbench_lib.state import science_tools_available

    state_root = tmp_path / "cond_state"
    root_sess, root_sim, _fe, root_drv, fs_drv, _ = _build_session(tmp_path)
    root_sess.state.config["state_root"] = str(state_root)
    root_sess.state.config["store_root"] = str(state_root)
    root_sess.state.config["project_name"] = "condproj"
    session_state(root_sess.state).project_name = "condproj"

    drivers: list[ScienceCorpusDriver] = []
    try:
        root_sim.inject(SessionReady(session_id="sci-root-ok"))
        root_sim.run_until_idle()
        _run_tool(root_sim, "register_source", {"title": "Visible Paper"}, "r1")

        # 1. RLM from a NON-science root -> ZERO science tools, ZERO prompt addendum
        non_sess, non_sim, d1, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="condproj",
            mode_name="rlm",
            root_session_id="normal-default-root",
            parent_session_id="normal-default-root",
        )
        drivers.append(d1)
        non_sim.inject(SessionReady(session_id="rlm-normal"))
        non_sim.run_until_idle()
        assert has_turn_blockers(non_sess.state) is False
        assert science_tools_available(non_sess.state, write=False) is False
        assert non_sess.state.tool_schemas["register_source"]["available"] is False
        assert non_sess.state.tool_schemas["list_sources"]["available"] is False
        assert non_sess.state.tool_schemas["verify_source"]["available"] is False
        non_sys = non_sess.state.entries[0].render(non_sess.state, channel=MODEL_RENDER_CHANNEL)[0]["content"]
        assert "Shared Science Workbench Corpus" not in non_sys

        # 2. Standalone RLM with no root_session_id -> ZERO science tools, ZERO blockers
        solo_sess, solo_sim, d2, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="condproj",
            mode_name="rlm",
            root_session_id="",
        )
        drivers.append(d2)
        solo_sim.inject(SessionReady(session_id="rlm-solo"))
        solo_sim.run_until_idle()
        assert has_turn_blockers(solo_sess.state) is False
        assert science_tools_available(solo_sess.state, write=False) is False

        # 3. rlm-readonly descended from science root -> read tools ONLY, write tools disabled
        ro_sess, ro_sim, d3, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="condproj",
            mode_name="rlm-readonly",
            root_session_id="sci-root-ok",
            parent_session_id="sci-root-ok",
        )
        drivers.append(d3)
        ro_sim.inject(SessionReady(session_id="rlm-ro-1"))
        ro_sim.run_until_idle()
        assert science_tools_available(ro_sess.state, write=False) is True
        assert science_tools_available(ro_sess.state, write=True) is False
        assert ro_sess.state.tool_schemas["list_sources"]["available"] is True
        assert ro_sess.state.tool_schemas["search_corpus"]["available"] is True
        assert ro_sess.state.tool_schemas["register_source"]["available"] is False
        assert ro_sess.state.tool_schemas["verify_source"]["available"] is False
        tc_ro_list = _run_tool(ro_sim, "list_sources", {}, "rol1")
        assert not tc_ro_list.error and "Visible Paper" in tc_ro_list.result
        tc_ro_reg = _run_tool(ro_sim, "register_source", {"title": "Blocked"}, "ror1")
        assert tc_ro_reg.error and "not currently available" in tc_ro_reg.result

        # 4. science-reader and science-verifier excluded even with science root_session_id
        for excluded_mode in ("science-reader", "science-verifier"):
            ex_sess, ex_sim, d_ex, _ = _build_rlm_bridge_session(
                tmp_path,
                state_root=state_root,
                project_name="condproj",
                mode_name=excluded_mode,
                root_session_id="sci-root-ok",
                parent_session_id="sci-root-ok",
            )
            drivers.append(d_ex)
            ex_sim.inject(SessionReady(session_id=f"sess-{excluded_mode}"))
            ex_sim.run_until_idle()
            assert science_tools_available(ex_sess.state, write=False) is False

        # 5. Strict Sans-I/O verification on both rlm and rlm-readonly bridge pipelines
        assert_pipeline_sans_io(ro_sess.pipeline)
        assert_pipeline_sans_io(non_sess.pipeline)

        # 6. Regression: applying both science_rlm_bridge.py and mode hooks never duplicates or hides tools!
        cfg = load_layered_config()
        bridge_entry = REPO_ROOT / "src" / "science_rlm_bridge.py"
        verifier_entry = REPO_ROOT / "src" / "science_verifier_mode.py"
        reader_entry = REPO_ROOT / "src" / "science_reader_mode.py"
        for order in ([PLUGIN_ENTRY, bridge_entry], [bridge_entry, PLUGIN_ENTRY]):
            sci_s = Session(system_prompt="Science overlap check.", cwd=str(tmp_path))
            sci_s.state.config = dict(cfg)
            # Simulate a checkpoint that previously persisted a stale _science_rlm_bridge_mode attr.
            sci_s.state._science_rlm_bridge_mode = True
            b = build_default_builder(sci_s, config=cfg, include_plugins=False, include_llm_drivers=False)
            apply_plugin_files(b, order, session=sci_s, config=cfg, strict=True)
            sci_s.pipeline = b.build(suppress_warnings=True)
            assert sum(1 for c in sci_s.pipeline.components if getattr(c, "name", "") == "register_source") == 1
            assert not any(c.__class__.__name__ == "ScienceRlmBridgeStartup" for c in sci_s.pipeline.components)
            sim_chk = SimulationRuntime(sci_s)
            sim_chk.inject(SessionReady(session_id="chk-sci"))
            sim_chk.inject(RenderRequested())
            sim_chk.run_until_idle()
            assert not hasattr(sci_s.state, "_science_rlm_bridge_mode")
            for tname in ("register_source", "list_sources", "verify_source", "ask_source", "search_corpus"):
                assert sci_s.state.tool_schemas[tname]["available"] is True

        for base_mode, hook_path in (("rlm", verifier_entry), ("rlm-readonly", reader_entry)):
            m_s = Session(system_prompt="Worker overlap check.", cwd=str(tmp_path))
            m_s.state.config = dict(cfg)
            b = derive_pipeline_builder(m_s, base=base_mode, config=cfg, include_plugins=False, include_llm_drivers=False)
            apply_plugin_files(b, [bridge_entry, hook_path], session=m_s, config=cfg, strict=True)
            pipe = b.build(suppress_warnings=True)
            assert not any(c.__class__.__name__ == "ScienceRlmBridgeStartup" for c in pipe.components)
            assert sum(1 for c in pipe.components if getattr(c, "name", "") == "register_source") == 0
    finally:
        root_drv.close()
        fs_drv.close()
        for d in drivers:
            d.close()


def test_tree_scoped_verifier_concurrency_cap_queue_and_isolation(tmp_path: Path) -> None:
    """Verifier cap queues excess submissions within a single root science tree without affecting other trees."""
    from agent_zoo.core.feature_state import session_state
    from agent_zoo.features.settings import SettingsContext
    from science_workbench_lib.config import ScienceLimitsConfig, save_config
    from science_workbench_lib.settings import science_settings
    from science_workbench_lib.state import workbench_config

    state_root = tmp_path / "pool_state"
    # Persist max_concurrent_verifiers=2 in config.yaml so all sessions load cap=2.
    save_config(
        ScienceWorkbenchConfig(limits=ScienceLimitsConfig(max_concurrent_verifiers=2)),
        state_root=state_root,
    )

    # Tree A: primary science session + child RLM sharing cap=2
    sess_a, sim_a, _fe_a, drv_a, fs_a, cap_a = _build_session(tmp_path)
    sess_a.state.config["state_root"] = str(state_root)
    sess_a.state.config["store_root"] = str(state_root)
    sess_a.state.config["project_name"] = "poolproj"
    session_state(sess_a.state).project_name = "poolproj"

    # Tree B: completely independent root science session in the SAME project & state_root
    sess_b, sim_b, _fe_b, drv_b, fs_b, cap_b = _build_session(tmp_path)
    sess_b.state.config["state_root"] = str(state_root)
    sess_b.state.config["store_root"] = str(state_root)
    sess_b.state.config["project_name"] = "poolproj"
    session_state(sess_b.state).project_name = "poolproj"

    child_drv = None
    try:
        sim_a.inject(SessionReady(session_id="tree-root-A"))
        sim_a.run_until_idle()
        sim_b.inject(SessionReady(session_id="tree-root-B"))
        sim_b.run_until_idle()
        assert workbench_config(sess_a.state).limits.max_concurrent_verifiers == 2

        for i in range(1, 6):
            _run_tool(sim_a, "register_source", {"title": f"Tree A Paper {i}", "year": 2026}, f"ra_{i}")
        for i in range(1, 4):
            _run_tool(sim_b, "register_source", {"title": f"Tree B Paper {i}", "year": 2026}, f"rb_{i}")

        # Tree A submits 4 verifiers: first 2 spawn immediately, next 2 queue!
        tc_v1 = _run_tool(sim_a, "verify_source", {"source_id": "src_01"}, "va1")
        tc_v2 = _run_tool(sim_a, "verify_source", {"source_id": "src_02"}, "va2")
        tc_v3 = _run_tool(sim_a, "verify_source", {"source_id": "src_03"}, "va3")
        tc_v4 = _run_tool(sim_a, "verify_source", {"source_id": "src_04"}, "va4")
        assert "Dispatched verifier" in tc_v1.result
        assert "Dispatched verifier" in tc_v2.result
        assert "Queued verifier" in tc_v3.result and "position #1" in tc_v3.result
        assert "Queued verifier" in tc_v4.result and "position #2" in tc_v4.result
        jid_a3 = _extract_job_id(tc_v3.result)
        jid_a4 = _extract_job_id(tc_v4.result)
        assert len(_captured_of(cap_a, SpawnSession)) == 2

        # Queued verifiers show up in rlm_status as waiting!
        tc_st = _run_tool(sim_a, "rlm_status", {"include_completed": False, "refresh": False}, "st_a")
        assert not tc_st.error
        assert jid_a3 in tc_st.result and "waiting" in tc_st.result

        # Child RLM in Tree A shares the EXACT SAME cap & dedup pool!
        child_a, child_sim_a, child_drv, cap_child_a = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="poolproj",
            mode_name="rlm",
            root_session_id="tree-root-A",
            parent_session_id="tree-root-A",
            capture_timers=True,
        )
        child_sim_a.inject(SessionReady(session_id="tree-A-rlm-1"))
        child_sim_a.run_until_idle()

        tc_dup_run = _run_tool(child_sim_a, "verify_source", {"source_id": "src_01"}, "cdup1")
        assert tc_dup_run.error and "already running" in tc_dup_run.result
        tc_dup_q = _run_tool(child_sim_a, "verify_source", {"source_id": "src_03"}, "cdup2")
        assert tc_dup_q.error and "already queued" in tc_dup_q.result
        tc_c5 = _run_tool(child_sim_a, "verify_source", {"source_id": "src_05"}, "cv5")
        assert not tc_c5.error and "Queued verifier" in tc_c5.result and "position #3" in tc_c5.result
        assert len(_captured_of(cap_child_a, SpawnSession)) == 0

        # Tree B is COMPLETELY INDEPENDENT: its first 2 verifiers launch immediately even while Tree A is full!
        tc_b1 = _run_tool(sim_b, "verify_source", {"source_id": "src_01"}, "vb1")
        tc_b2 = _run_tool(sim_b, "verify_source", {"source_id": "src_02"}, "vb2")
        tc_b3 = _run_tool(sim_b, "verify_source", {"source_id": "src_03"}, "vb3")
        assert "Dispatched verifier" in tc_b1.result
        assert "Dispatched verifier" in tc_b2.result
        assert "Queued verifier" in tc_b3.result and "position #1" in tc_b3.result
        jid_b3 = _extract_job_id(tc_b3.result)
        assert len(_captured_of(cap_b, SpawnSession)) == 2

        # Tree A and Tree B run in the same project -> their result_keys MUST NOT collide!
        keys_a = {req.result_key for _, req in _captured_of(cap_a, SpawnSession)}
        keys_b = {req.result_key for _, req in _captured_of(cap_b, SpawnSession)}
        assert keys_a.isdisjoint(keys_b)

        # Cancel queued verifier #4 in Tree A before it spawns
        tc_cancel_q = _run_tool(sim_a, "cancel_rlm", {"job_id": jid_a4, "reason": "not needed"}, "can4")
        assert not tc_cancel_q.error and "Cancelled queued" in tc_cancel_q.result
        assert workbench_state(sess_a.state).active_jobs[jid_a4]["status"] == "cancelled"

        # Complete verifier #1 in Tree A -> queued verifier #3 automatically dequeues and spawns!
        op_a1, _ = _captured_of(cap_a, SpawnSession)[0]
        sim_a.inject(
            IoCompleted(
                op_id=op_a1,
                value={
                    "summary": "Verified src_01",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "verified",
                                "access_tier": "abstract_only",
                                "sources_consulted": ["Crossref", "arXiv"],
                                "content_matches_metadata": True,
                                "reason": "Verified.",
                            }
                        )
                    },
                },
            )
        )
        sim_a.run_until_idle()
        assert len(_captured_of(cap_a, SpawnSession)) == 3
        assert _captured_of(cap_a, SpawnSession)[2][1].result_key == jid_a3
        assert workbench_state(sess_a.state).active_jobs[jid_a3]["status"] == "spawning"

        # Also complete verifier #2 in Tree A and fire child_a's drain timer -> child_a claims the freed slot for src_05!
        op_a2, _ = _captured_of(cap_a, SpawnSession)[1]
        sim_a.inject(
            IoCompleted(
                op_id=op_a2,
                value={
                    "summary": "Verified src_02",
                    "outputs": {
                        "verification_report": json.dumps(
                            {
                                "verification_status": "verified",
                                "access_tier": "abstract_only",
                                "sources_consulted": ["Crossref", "OpenAlex"],
                                "content_matches_metadata": True,
                                "reason": "Verified.",
                            }
                        )
                    },
                },
            )
        )
        sim_a.run_until_idle()
        child_timer = workbench_runtime(child_a.state).verifier_drain_timer
        assert child_timer is not None
        from agent_utils.core.events import TimerFired

        child_sim_a.inject(TimerFired(op_id=child_timer))
        child_sim_a.run_until_idle()
        assert len(_captured_of(cap_child_a, SpawnSession)) == 1
        assert workbench_runtime(child_a.state).verifier_drain_timer is None

        # Raising max_concurrent_verifiers via native /config SettingsDispatcher persists & triggers queue draining!
        from agent_zoo.events import SettingsRequest

        provider = science_settings()[0]
        sctx = SettingsContext(state=sess_b.state, config=sess_b.state.config)
        by_key = {s.key: s for s in provider.build(sctx)}
        assert "science_workbench.limits.max_concurrent_verifiers" in by_key
        setting = by_key["science_workbench.limits.max_concurrent_verifiers"]
        assert setting.get(sctx) == 2

        sim_b.inject(
            SettingsRequest(
                request_id="req_list_b",
                action="list",
            )
        )
        sim_b.run_until_idle()
        dispatcher = next(c for c in sess_b.pipeline.components if c.__class__.__name__ == "SettingsDispatcher")
        binding_tok = dispatcher.registry.binding
        sim_b.inject(
            SettingsRequest(
                request_id="req_set_b",
                action="set",
                binding=binding_tok,
                key="science_workbench.limits.max_concurrent_verifiers",
                value=4,
            )
        )
        sim_b.run_until_idle()
        # Tree B's queued src_03 automatically launched when cap increased 2 -> 4 via /config!
        assert workbench_config(sess_b.state).limits.max_concurrent_verifiers == 4
        assert len(_captured_of(cap_b, SpawnSession)) == 3
        assert workbench_state(sess_b.state).active_jobs[jid_b3]["status"] == "spawning"
    finally:
        drv_a.close()
        fs_a.close()
        drv_b.close()
        fs_b.close()
        if child_drv is not None:
            child_drv.close()


def test_legacy_pre_cas_corpus_and_session_migration(tmp_path: Path) -> None:
    """Legacy pre-CAS manifests and resumed legacy sessions migrate cleanly without losing checkpoint edits."""
    from agent_zoo.core.feature_state import session_state
    from science_workbench_lib.corpus_driver import corpus_dir
    from science_workbench_lib.state import (
        create_note_record,
        create_source_record,
        create_span_record,
        match_regex_span,
        sha256_text,
    )

    state_root = tmp_path / "legacy_state"
    legacy_sid = "legacy-sci-10674c1d"
    legacy_fulltext = "Theorem 1: Legacy pre-CAS corpora migrate cleanly with zero data loss.\n"
    ft_sha = sha256_text(legacy_fulltext)
    ft_rel = f"blobs/{ft_sha}.txt"

    # 1. Write a realistic pre-CAS v2 manifest.json on disk (NO cas_version, NO span_buffers)
    #    containing ONLY src_01 (stale compared to the session checkpoint that added src_02/span_01/note_01).
    cdir = corpus_dir(str(state_root), "legproj", legacy_sid)
    (cdir / "blobs").mkdir(parents=True, exist_ok=True)
    (cdir / ft_rel).write_text(legacy_fulltext, encoding="utf-8")
    legacy_disk_manifest = {
        "schema": "azo.science-corpus",
        "version": 2,
        "corpus_key": legacy_sid,
        "project_name": "legproj",
        "updated_at": "2026-12-06T23:59:00Z",
        "sources": {
            "src_01": {
                "id": "src_01",
                "title": "Legacy Anchor Paper",
                "authors": "Ada Lovelace",
                "year": 2025,
                "verification_status": "verified",
                "status": "verified",
                "access_tier": "full_text",
                "fulltext_sha256": ft_sha,
                "fulltext_blob_rel": ft_rel,
                "fulltext_chars": len(legacy_fulltext),
                "fulltext_lines": 1,
            }
        },
        "spans": {},
        "notes": {},
        "next_source_num": 2,
        "next_span_num": 1,
        "next_note_num": 1,
    }
    (cdir / "manifest.json").write_text(json.dumps(legacy_disk_manifest, indent=2), encoding="utf-8")

    # Also create a second legacy named corpus for import_corpus verification.
    named_dir = corpus_dir(str(state_root), "legproj", "legacy-named-corpus")
    (named_dir / "blobs").mkdir(parents=True, exist_ok=True)
    named_ft = "Section 2: Named legacy corpora import with rebuilt span buffers.\n"
    named_sha = sha256_text(named_ft)
    named_rel = f"blobs/{named_sha}.txt"
    (named_dir / named_rel).write_text(named_ft, encoding="utf-8")
    named_match = match_regex_span(named_ft, "Named legacy corpora", r"span buffers\.")
    (named_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "azo.science-corpus",
                "version": 2,
                "corpus_key": "legacy-named-corpus",
                "project_name": "legproj",
                "updated_at": "2026-12-05T03:25:00Z",
                "sources": {
                    "src_01": {
                        "id": "src_01",
                        "title": "Named Archive Paper",
                        "authors": "Grace Hopper",
                        "year": 2024,
                        "verification_status": "verified",
                        "status": "verified",
                        "access_tier": "full_text",
                        "fulltext_sha256": named_sha,
                        "fulltext_blob_rel": named_rel,
                        "fulltext_chars": len(named_ft),
                        "fulltext_lines": 1,
                    }
                },
                "spans": {
                    "span_01": {
                        "id": "span_01",
                        "source_id": "src_01",
                        "claim": "Named legacy corpora rebuild span buffers on import",
                        "quote": named_match["quote"],
                        "mode": "regex_buffer",
                        "target_buffer": "fulltext",
                        "start_regex": "Named legacy corpora",
                        "end_regex": r"span buffers\.",
                        "buffer_sha256": named_match["buffer_sha256"],
                        "char_start": named_match["char_start"],
                        "char_end": named_match["char_end"],
                        "line_start": named_match["line_start"],
                        "line_end": named_match["line_end"],
                        "verification_status": "supported",
                        "match_status": "valid",
                        "buffer_id": span_buffer_id("span_01"),
                    }
                },
                "notes": {
                    "note_01": {
                        "id": "note_01",
                        "title": "Archive Note",
                        "body": "See [src_01] for details.",
                        "source_ids": ["src_01"],
                    }
                },
                "next_source_num": 2,
                "next_span_num": 2,
                "next_note_num": 2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Simulate resuming legacy_sid whose checkpoint has unsaved edits ahead of legacy manifest.json.
    sess, sim, _fe, drv, fs_drv, _ = _build_session(tmp_path)
    sess.state.config["state_root"] = str(state_root)
    sess.state.config["store_root"] = str(state_root)
    sess.state.config["project_name"] = "legproj"
    session_state(sess.state).project_name = "legproj"
    session_state(sess.state).session_id = legacy_sid

    durable = workbench_state(sess.state)
    durable.corpus_key = legacy_sid
    # Populate restored checkpoint state (src_01 + unsaved src_02, span_01, note_01) with empty runtime ref_texts!
    durable.sources["src_01"] = dict(legacy_disk_manifest["sources"]["src_01"])
    durable.next_source_num = 2
    create_source_record(durable, title="Unsaved Post-Flush Paper", authors="Alan Turing", year=2026)
    m1 = match_regex_span(legacy_fulltext, "Legacy pre-CAS corpora", r"zero data loss\.")
    create_span_record(
        durable,
        source_id="src_01",
        claim="Zero data loss on legacy resume",
        quote=m1["quote"],
        mode="regex_buffer",
        target_buffer="fulltext",
        start_regex="Legacy pre-CAS corpora",
        end_regex=r"zero data loss\.",
        buffer_sha256=m1["buffer_sha256"],
        char_start=m1["char_start"],
        char_end=m1["char_end"],
        line_start=m1["line_start"],
        line_end=m1["line_end"],
        verification_status="supported",
    )
    create_note_record(
        durable,
        title="Unsaved Checkpoint Note",
        body="Synthesizing [src_01] and [src_02].",
        source_ids=["src_01", "src_02"],
    )

    child_drv = None
    fresh_drv = None
    fresh_fs = None
    try:
        sim.inject(SessionReady(session_id=legacy_sid, restored=True))
        sim.run_until_idle()

        # Verify zero checkpoint data loss AND blob hydration AND on-disk CAS upgrade!
        assert set(durable.sources) == {"src_01", "src_02"}
        assert set(durable.spans) == {"span_01"}
        assert set(durable.notes) == {"note_01"}
        assert span_buffer_id("span_01") in durable.span_buffers
        assert workbench_runtime(sess.state).ref_texts.get(ref_fulltext_buffer_id("src_01")) == legacy_fulltext
        assert workbench_runtime(sess.state).corpus_cas_version == 1

        migrated_disk = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        assert migrated_disk["cas_version"] == 1
        assert set(migrated_disk["sources"]) == {"src_01", "src_02"}
        assert set(migrated_disk["spans"]) == {"span_01"}
        assert set(migrated_disk["notes"]) == {"note_01"}

        # 3. Child RLM spawned from the resumed legacy session sees all migrated state + fulltext live!
        child_sess, child_sim, child_drv, _ = _build_rlm_bridge_session(
            tmp_path,
            state_root=state_root,
            project_name="legproj",
            mode_name="rlm",
            root_session_id=legacy_sid,
            parent_session_id=legacy_sid,
        )
        child_sim.inject(SessionReady(session_id="rlm-after-legacy-resume"))
        child_sim.run_until_idle()
        tc_c_list = _run_tool(child_sim, "list_sources", {}, "cl1")
        assert not tc_c_list.error
        assert "Legacy Anchor Paper" in tc_c_list.result
        assert "Unsaved Post-Flush Paper" in tc_c_list.result
        tc_c_view = _run_tool(child_sim, "view", {"buffer": ref_fulltext_buffer_id("src_01")}, "cv1")
        assert not tc_c_view.error and "zero data loss" in tc_c_view.result

        # Child RLM registers src_03 -> CAS advances to v2; later restore must NOT overwrite CAS v2!
        tc_c_reg = _run_tool(child_sim, "register_source", {"title": "Post-Migration Child Paper", "year": 2026}, "cr3")
        assert not tc_c_reg.error and "[src_03]" in tc_c_reg.result
        workbench_runtime(sess.state).corpus_cas_version = 0  # simulate fresh process restart with older checkpoint
        sim.inject(SessionRestored())
        sim.run_until_idle()
        assert "src_03" in workbench_state(sess.state).sources
        assert workbench_runtime(sess.state).corpus_cas_version == 2

        # 4. Importing a legacy named pre-CAS corpus into a brand-new science session works cleanly!
        fresh_sess, fresh_sim, _fe2, fresh_drv, fresh_fs, _ = _build_session(tmp_path)
        fresh_sess.state.config["state_root"] = str(state_root)
        fresh_sess.state.config["store_root"] = str(state_root)
        fresh_sess.state.config["project_name"] = "legproj"
        session_state(fresh_sess.state).project_name = "legproj"
        fresh_sim.inject(SessionReady(session_id="fresh-sci-import"))
        fresh_sim.run_until_idle()

        tc_imp = _run_tool(fresh_sim, "import_corpus", {"corpus_key": "legacy-named-corpus"}, "imp1")
        assert not tc_imp.error
        assert "+1 sources (1 full-text buffers ready), +1 spans, +1 notes" in tc_imp.result
        tc_iv = _run_tool(fresh_sim, "view", {"buffer": ref_fulltext_buffer_id("src_01")}, "iv1")
        assert not tc_iv.error and "Named legacy corpora" in tc_iv.result
        tc_sv = _run_tool(fresh_sim, "view", {"buffer": span_buffer_id("span_01")}, "sv1")
        assert not tc_sv.error and "Named legacy corpora" in tc_sv.result
    finally:
        drv.close()
        fs_drv.close()
        if child_drv is not None:
            child_drv.close()
        if fresh_drv is not None:
            fresh_drv.close()
        if fresh_fs is not None:
            fresh_fs.close()


def test_worker_result_keys_never_collide_across_sessions_legacy_records_rewinds_or_resumes(tmp_path: Path) -> None:
    """Verify verify_source and ask_source publish cleanly to a shared project RecordStoreSessionResultStore."""
    from agent_zoo.drivers.sessions.result_store import RecordStoreSessionResultStore
    from agent_zoo.events import (
        ExternalSessionExited,
        ObserveSession,
        PublishSessionData,
        SessionObservation,
        SessionStopResult,
        StopSession,
    )
    from science_workbench_lib.state import SCIENCE_WORKBENCH_DURABLE_SPEC

    coord_root = tmp_path / "coordination"
    result_store = RecordStoreSessionResultStore(coord_root)

    # Pre-populate legacy bare keys (simulating an older science session in the same project, e.g. --project farscape)
    for legacy_key, legacy_inst in (
        ("sciver_001", "legacy-inst-ver-1"),
        ("sciver_002", "legacy-inst-ver-2"),
        ("sciask_001", "legacy-inst-ask-1"),
        ("sciask_002", "legacy-inst-ask-2"),
    ):
        result_store.publish_data(
            PublishSessionData(
                session_id=f"rlm_{legacy_key}",
                instance_id=legacy_inst,
                result_key=legacy_key,
                final=True,
                summary=f"Legacy result for {legacy_key}",
                outputs={"verification_report": "{}"},
            )
        )

    state_root = tmp_path / "state"
    sess1, sim1, _fe1, drv1, fs1, cap1 = _build_session(
        tmp_path, session_id="farscape-sess-1", project_name="farscape", state_root=state_root
    )
    sess2, sim2, _fe2, drv2, fs2, cap2 = _build_session(
        tmp_path, session_id="farscape-sess-2", project_name="farscape", state_root=state_root
    )
    obs_reqs: list[ObserveSession] = []
    stop_reqs: list[StopSession] = []
    sim1.register_handler(
        ObserveSession,
        lambda op_id, req, _sim: (
            obs_reqs.append(req),
            SessionObservation(session_id=req.session_id, instance_id=req.instance_id, result_key=req.result_key, alive=True),
        )[1],
    )
    sim1.register_handler(StopSession, lambda op_id, req, _sim: (stop_reqs.append(req), SessionStopResult(status="stopped"))[1])

    try:
        sim1.inject(SessionReady(session_id="farscape-sess-1"))
        sim1.run_until_idle()
        sim2.inject(SessionReady(session_id="farscape-sess-2"))
        sim2.run_until_idle()

        for sim in (sim1, sim2):
            _run_tool(sim, "register_source", {"title": "Deep Research Agents", "year": 2026}, "r1")
            _run_tool(sim, "set_source_text", {"source_id": "src_01", "kind": "fulltext", "text": "Full text body.\n"}, "ft1")

        # Both sessions run verify_source + ask_source in the SAME project -> zero result_key collisions!
        tc_v1 = _run_tool(sim1, "verify_source", {"source_id": "src_01"}, "v1")
        tc_a1 = _run_tool(sim1, "ask_source", {"source_id": "src_01", "questions": ["Q1?"]}, "a1")
        tc_v2 = _run_tool(sim2, "verify_source", {"source_id": "src_01"}, "v2")
        tc_a2 = _run_tool(sim2, "ask_source", {"source_id": "src_01", "questions": ["Q2?"]}, "a2")
        assert not tc_v1.error and not tc_a1.error and not tc_v2.error and not tc_a2.error

        spawns = [req for _, req in (*_captured_of(cap1, SpawnSession), *_captured_of(cap2, SpawnSession))]
        assert len(spawns) == 4
        rkeys = [req.result_key for req in spawns]
        assert len(set(rkeys)) == 4
        for rk in rkeys:
            assert rk not in {"sciver_001", "sciver_002", "sciask_001", "sciask_002"}

        # rlm_status(refresh=True) observes using the EXACT spawned result_key (never bare sciver_001!)
        jid_v1 = _extract_job_id(tc_v1.result)
        jid_a1 = _extract_job_id(tc_a1.result)
        tc_stv = _run_tool(sim1, "rlm_status", {"job_id": jid_v1, "refresh": True}, "st_refresh_v")
        tc_sta = _run_tool(sim1, "rlm_status", {"job_id": jid_a1, "refresh": True}, "st_refresh_a")
        assert not tc_stv.error and not tc_sta.error
        assert {r.result_key for r in obs_reqs} == {jid_v1, jid_a1}

        # Concurrent ask_source(..., resume_last=True) while prior reader is still active MUST fall back to fresh!
        durable1 = workbench_state(sess1.state)
        durable1.sources["src_01"]["last_reader_session_id"] = spawns[1].session_id
        durable1.sources["src_01"]["last_reader_text_sha256"] = durable1.active_jobs[jid_a1]["text_sha256"]
        durable1.sources["src_01"]["last_reader_buffer"] = "fulltext"
        tc_a_busy = _run_tool(
            sim1,
            "ask_source",
            {"source_id": "src_01", "questions": ["Concurrent Q?"], "resume_last": True},
            "a_busy",
        )
        assert not tc_a_busy.error
        assert "currently busy; started fresh session" in tc_a_busy.result
        _, busy_req = _captured_of(cap1, SpawnSession)[-1]
        assert busy_req.session_id != spawns[1].session_id
        assert busy_req.result_key not in set(rkeys)

        # Simulate every spawned worker publishing its final result to the shared project result_store:
        # none may raise "session result ... already published by instance ...".
        for idx, req in enumerate(spawns, 1):
            published = result_store.publish_data(
                PublishSessionData(
                    session_id=req.session_id,
                    instance_id=f"new-inst-{idx}",
                    result_key=req.result_key,
                    final=True,
                    summary=f"Completed {req.result_key}",
                    outputs={"verification_report": "{}"} if "sciver" in req.result_key else {"answers": "ok"},
                )
            )
            assert published["instance_id"] == f"new-inst-{idx}"
            assert result_store.load_result(req.result_key)["instance_id"] == f"new-inst-{idx}"

        # ExternalSessionExited completes a suffixed ask_source job cleanly via its result_key!
        sim1.inject(
            ExternalSessionExited(
                session_id=spawns[1].session_id,
                instance_id="new-inst-2",
                result_key=jid_a1,
                returncode=0,
                result={"summary": "Reader finished via ExternalSessionExited", "outputs": {"answers": "External answer."}},
            )
        )
        sim1.run_until_idle()
        assert durable1.active_jobs[jid_a1]["status"] == "completed"

        # Simulate checkpoint/revision rollback resetting durable.next_job_num back to 1 in sess1 +
        # ask_source(resume_last=True) after prior reader completed: new result_key MUST still be unique!
        durable1.next_job_num = 1
        tc_a_resume = _run_tool(
            sim1,
            "ask_source",
            {"source_id": "src_01", "questions": ["Follow-up Q?"], "resume_last": True},
            "a_res",
        )
        assert not tc_a_resume.error
        _, resume_req = _captured_of(cap1, SpawnSession)[-1]
        assert resume_req.session_id == spawns[1].session_id
        assert resume_req.result_key not in set(rkeys)
        assert resume_req.result_key != "sciask_001"
        res_pub = result_store.publish_data(
            PublishSessionData(
                session_id=resume_req.session_id,
                instance_id="resume-inst-99",
                result_key=resume_req.result_key,
                final=True,
                summary="Follow-up done",
                outputs={"answers": "follow-up ok"},
            )
        )
        assert res_pub["instance_id"] == "resume-inst-99"

        # Forking science durable state MUST clear parent's active_jobs while preserving corpus sources!
        assert callable(SCIENCE_WORKBENCH_DURABLE_SPEC.on_fork)
        forked_durable = SCIENCE_WORKBENCH_DURABLE_SPEC.on_fork(durable1)
        assert forked_durable.active_jobs == {}
        assert "src_01" in forked_durable.sources
        assert durable1.active_jobs  # original parent's active_jobs untouched

        # Legacy checkpoint job with bare job_id="sciver_001" still cancels cleanly without migration errors.
        durable1.active_jobs["sciver_001"] = {
            "job_id": "sciver_001",
            "job_type": "verify",
            "source_id": "src_01",
            "prior_status": "unverified",
            "child_session_id": "rlm_legacy01",
            "instance_id": "inst_legacy01",
            "status": "running",
        }
        tc_legacy_cancel = _run_tool(sim1, "cancel_rlm", {"job_id": "sciver_001", "reason": "legacy stop"}, "c_leg")
        assert not tc_legacy_cancel.error
        assert any(r.result_key == "sciver_001" for r in stop_reqs)
    finally:
        drv1.close()
        fs1.close()
        drv2.close()
        fs2.close()


def test_science_report_delivery_untruncated_multireport_co_drain_and_reload_durability(tmp_path: Path) -> None:
    """ScienceReportDelivery delivers full >40k-char reader reports untruncated, merges co-pending interrupts,
    and preserves queued reports durably across shutdown/SessionRestored."""
    sess, sim, frontend, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-full-report"))
        sim.run_until_idle()

        for i in (1, 2):
            _run_tool(sim, "register_source", {"title": f"Deep Paper {i}", "authors": f"Author{i}", "year": 2026}, f"reg{i}")
            _run_tool(
                sim,
                "set_source_text",
                {"source_id": f"src_0{i}", "kind": "fulltext", "text": f"# Deep Paper {i}\nFull text {i}.\n"},
                f"ft{i}",
            )

        _run_tool(sim, "ask_source", {"source_id": "src_01", "questions": ["Q1?"]}, "ask1")
        op1, _ = _captured_of(captured, SpawnSession)[-1]
        _run_tool(sim, "ask_source", {"source_id": "src_02", "questions": ["Q2?"]}, "ask2")
        op2, _ = _captured_of(captured, SpawnSession)[-1]

        # Seed assistant entry and block delivery with active_llm + shutdown to verify durability.
        sess.state.entries.append(
            Entry(messages=[{"role": "assistant", "content": "Waiting for readers."}], index=len(sess.state.entries), step=1)
        )
        sess.state.shutdown = True

        huge_1 = "\n".join(f"Paper1-Line-{i:03d}: " + ("exact-evidence " * 8).strip() for i in range(300))
        huge_2 = "\n".join(f"Paper2-Line-{i:03d}: " + ("caveat-boundary " * 8).strip() for i in range(250))
        assert len(huge_1) > 35_000
        assert len(huge_2) > 30_000

        sim.inject(IoCompleted(op_id=op1, value={"summary": "Paper 1 full report.", "outputs": {"answers": huge_1}}))
        sim.inject(IoCompleted(op_id=op2, value={"summary": "Paper 2 full report.", "outputs": {"answers": huge_2}}))
        sim.run_until_idle()

        # Held durably in pending_reader_reports while shutdown=True; persistence_fingerprint & busy predicate reflect it.
        from agent_utils.core.events import TurnSettled
        from agent_zoo.core.feature_state import turn_state
        from agent_zoo.events import LLMFailed
        from science_workbench_lib.workers import ScienceJobHandler, ScienceReportDelivery

        assert len(workbench_state(sess.state).pending_reader_reports) == 2
        fp_queued = ScienceJobHandler.persistence_fingerprint(sess.state)
        assert fp_queued and len(fp_queued) == 2 and len(fp_queued[1]) == 2
        assert turn_state(sess.state).busy_predicates["science_pending_reader_reports"](sess.state) is True

        # Co-queue a startup interrupt (M1) AND an over-length standard interrupt (C1) that triggers format_interrupt_batch truncation.
        sess.state.features["core.startup_interrupts"] = ["[Startup notice] Reloaded onto new plugin."]
        sess.state.pending_interrupts.append(
            "[Huge std notice]\n" + "\n".join(f"std-line-{i}: " + ("payload " * 10) for i in range(200))
        )
        sess.state.shutdown = False
        entries_before = len(sess.state.entries)
        sim.inject(SessionRestored())
        sim.run_until_idle()

        # Exactly ONE merged system-generated user entry appended (no consecutive user entries).
        assert len(sess.state.entries) == entries_before + 1
        last_e = sess.state.entries[-1]
        delivered = last_e.messages[0]["content"]
        assert last_e.system_generated is True
        assert last_e.role == "user"
        # C1: must NOT carry InterruptDelivery's interrupt_sources key or exact truncation trailer!
        assert "interrupt_sources" not in (last_e.metadata or {})
        assert (last_e.metadata or {}).get("science_delivery_source") == "science_reader_report"
        assert "[Interrupt truncated by safety cap before delivery.]" not in delivered
        assert "[Standard interrupt notice truncated before merging with science reader report.]" in delivered
        # M1: startup_interrupts was co-drained into the same entry!
        assert "[Startup notice] Reloaded onto new plugin." in delivered
        assert "core.startup_interrupts" not in sess.state.features
        assert huge_1 in delivered
        assert huge_2 in delivered
        assert workbench_state(sess.state).pending_reader_reports == []
        assert sess.state.pending_interrupts == []
        assert turn_state(sess.state).busy_predicates["science_pending_reader_reports"](sess.state) is False

        # C2 + LLMFailed(context_limit=True): verify TurnSettled does NOT emit duplicate InterruptQueued,
        # and LLMFailed(context_limit=True) defers report delivery until after compaction/retry.
        sess.state.entries.append(
            Entry(messages=[{"role": "assistant", "content": "Next turn."}], index=len(sess.state.entries), step=2)
        )
        workbench_state(sess.state).pending_reader_reports.append(
            {"text": "[Science reader complete: src_01]\nFull body.", "source_id": "src_01", "job_id": "j_ctx", "buffer_id": "b_ctx"}
        )
        delivery = ScienceReportDelivery()
        emitted_ctx: list[Any] = []
        delivery.handle(LLMFailed(error="context limit", context_limit=True), sess.state, emitted_ctx.append)
        assert len(workbench_state(sess.state).pending_reader_reports) == 1
        assert emitted_ctx == []

        emitted_ts: list[Any] = []
        delivery.handle(TurnSettled(), sess.state, emitted_ts.append)
        assert workbench_state(sess.state).pending_reader_reports == []
        assert not any(type(ev).__name__ == "InterruptQueued" for ev in emitted_ts)
    finally:
        drv.close()
        fs_drv.close()


def test_empty_failed_reader_logged_as_failed_and_excluded_from_reader_count(tmp_path: Path) -> None:
    """An ask_source worker returning empty answers (e.g., 402 API crash) must be marked failed,
    preserve prior last_reader_session_id, and NOT increment reader_count."""
    from science_workbench_lib.query_expr import resolve_source_field

    sess, sim, _frontend, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-reader-fail"))
        sim.run_until_idle()

        _run_tool(sim, "register_source", {"title": "Target Paper", "year": 2026}, "r1")
        _run_tool(sim, "set_source_text", {"source_id": "src_01", "kind": "fulltext", "text": "# Target\nBody.\n"}, "r2")
        _run_tool(sim, "ask_source", {"source_id": "src_01", "questions": ["Q1?"]}, "a1")
        op1, _ = _captured_of(captured, SpawnSession)[-1]

        sim.inject(
            IoCompleted(
                op_id=op1,
                value={"summary": "RLM task failed: ClientError: 402 RESOURCE_EXHAUSTED", "outputs": {}},
            )
        )
        sim.run_until_idle()

        src = workbench_state(sess.state).sources["src_01"]
        assert src.get("last_reader_session_id", "") == ""
        assert src["reader_log"][-1]["status"] == "failed"
        assert "402 RESOURCE_EXHAUSTED" in src["reader_log"][-1]["error"]
        assert resolve_source_field(src, "reader_count", durable=workbench_state(sess.state)) == 0
        assert any("[Science reader failed:" in m for m in _all_interrupt_texts(sess))
    finally:
        drv.close()
        fs_drv.close()


def test_attribute_span_autocompiler_paragraph_expansion_nudge_and_revalidation(tmp_path: Path) -> None:
    """Verify literal `quote`, literal `start_text`..`end_text`, `expand_paragraphs=True`, typographic/LaTeX flex,
    exact verbatim provenance, self-healing `stale` invalidation, ambiguity line numbers, and short-span nudges."""
    from science_workbench_lib.panels import build_catalog_panel, build_sources_panel

    sess, sim, _frontend, drv, fs_drv, _captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-span-auto"))
        sim.run_until_idle()

        paper_text = (
            "# Empirical Study\n\n"
            "Section 3.1 presents our main evaluation across 830 queries and 100,195 documents. "
            "Break rates average 31\\% under content feedback and 21\\% under format feedback, "
            "even when local incorporation exceeds 90\\%. This finding holds across five distinct systems "
            "and persists through four iterative revision rounds.\n\n"
            "Section 3.2 examines ablation controls with a repeated marker: Table 1 summary.\n\n"
            "Section 4 concludes with a second mention of Table 1 summary and exact caveats about "
            "the evaluation methodology, sample size constraints, and temporal drift across providers.\n"
        )
        _run_tool(sim, "register_source", {"title": "Empirical Study", "year": 2026}, "r1")
        _run_tool(sim, "set_source_text", {"source_id": "src_01", "kind": "fulltext", "text": paper_text}, "r2")

        # 1. Literal `quote` with LaTeX `\%` flex (caller passes plain `%`!) + short-span standalone nudge!
        tc_short = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Break rates average 31% under content feedback.",
                "quote": "Break rates average 31% under content feedback and 21% under format feedback",
            },
            "s1",
        )
        assert not tc_short.error
        assert "Attributed [span_01]" in tc_short.result
        assert "Captured span is short" in tc_short.result
        sp1 = workbench_state(sess.state).spans["span_01"]
        # Exact verbatim slice from source (preserves `\%` from the source!)
        assert sp1["quote"] == "Break rates average 31\\% under content feedback and 21\\% under format feedback"
        assert sp1["start_regex"] and sp1["end_regex"]

        # 2. Same anchor with `expand_paragraphs=True` captures the entire standalone paragraph with ZERO short-span nudge!
        tc_exp = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Main evaluation break rates across 830 queries and 5 systems.",
                "quote": "Break rates average 31% under content feedback",
                "expand_paragraphs": True,
            },
            "s2",
        )
        assert not tc_exp.error
        assert "paragraph-expanded" in tc_exp.result
        assert "Captured span is short" not in tc_exp.result
        sp2 = workbench_state(sess.state).spans["span_02"]
        assert sp2["quote"].startswith("Section 3.1 presents our main evaluation")
        assert sp2["quote"].endswith("four iterative revision rounds.")
        assert sp2["quote"] in paper_text

        # 3. Literal `start_text` + `end_text` supports multi-paragraph long spans without regex escaping!
        tc_long = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Multi-paragraph sections 3.2 through 4.",
                "start_text": "Section 3.2 examines ablation controls",
                "end_text": "temporal drift across providers.",
            },
            "s3",
        )
        assert not tc_long.error
        assert "Captured span is short" not in tc_long.result
        sp3 = workbench_state(sess.state).spans["span_03"]
        assert sp3["quote"].startswith("Section 3.2 examines ablation controls")
        assert sp3["quote"].endswith("temporal drift across providers.")
        assert "\n\n" in sp3["quote"]

        # 4. Ambiguous literal `quote` reports exact line numbers!
        tc_amb = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Ambiguous quote check.",
                "quote": "Table 1 summary",
            },
            "s4",
        )
        assert tc_amb.error
        assert "L5" in tc_amb.result and "L7" in tc_amb.result

        # 5. Self-healing revalidation: replacing text without the break-rate sentence marks span_01 & span_02 stale!
        _run_tool(
            sim,
            "set_source_text",
            {
                "source_id": "src_01",
                "kind": "fulltext",
                "text": "# Revised Study\n\nSection 3.2 examines ablation controls with a repeated marker: Table 1 summary.\n\nSection 4 concludes with temporal drift across providers.\n",
            },
            "r3",
        )
        durable = workbench_state(sess.state)
        assert durable.spans["span_01"]["verification_status"] == "stale"
        assert durable.spans["span_02"]["verification_status"] == "stale"
        assert durable.spans["span_03"]["verification_status"] != "stale"

        # 6. Panel open-drawer header badge shows live verified/full/stale summary without duplicating in collapsed_summary!
        src_panel = build_sources_panel(durable)
        cat_panel = build_catalog_panel(durable)
        assert "0/1 verified" in (src_panel.badge or "")
        assert "1 full text" in (src_panel.badge or "")
        assert "2 stale" in (src_panel.badge or "")
        assert src_panel.badge == cat_panel.badge
        assert "verified" not in (src_panel.collapsed_summary or "")
        assert "3 spans" in (src_panel.collapsed_summary or "")
    finally:
        drv.close()
        fs_drv.close()


def test_pass7_review_regressions_crlf_formfeed_validation_citations_and_extract_failure(tmp_path: Path) -> None:
    """Cover Pass-7 review findings: CRLF + form-feed paragraph expansion, strict arg validation,
    bare citation boundary hygiene, captioned table & already-expanded nudges, and extract_result_failure routing."""
    from science_workbench_lib.query_expr import resolve_source_field

    # 1. Bare citation hygiene: filenames, hyphenated IDs, paths, and dotted attrs stay untouched!
    raw = (
        "See src_01. Also (src_01, span_01), **src_01**, and `src_01`.\n"
        "Preserve src_01.pdf, foo-src_01, src_01-draft, src_01/fulltext, obj.src_01, and [`src_01`](https://example.com).\n"
    )
    rendered = expand_science_citations(raw, source_ids={"src_01"}, span_ids={"span_01"}, note_ids=set())
    assert "See [src_01](azo://panel/science.sources/item/src_01)." in rendered
    assert "([src_01](azo://panel/science.sources/item/src_01), [span_01](azo://panel/science.sources/tab/claims/item/span_01))" in rendered
    assert "**[src_01](azo://panel/science.sources/item/src_01)**" in rendered
    assert "Preserve src_01.pdf, foo-src_01, src_01-draft, src_01/fulltext, obj.src_01, and [`src_01`](https://example.com)." in rendered

    sess, sim, _frontend, drv, fs_drv, captured = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-pass7"))
        sim.run_until_idle()

        # 2. CRLF + pdftotext form-feed (\x0c) paragraph expansion + captioned Markdown table + mixed occurrence flex!
        crlf_text = (
            "Intro paragraph one.\r\n\r\n"
            "\x0cPage 2 reports 31% break rate on content feedback across five systems.\r\n\r\n"
            "Table 1: Main evaluation results across models and benchmarks.\r\n"
            "| Model | Accuracy | Recall |\r\n"
            "|---|---|---|\r\n"
            "| Alpha | 92.1% | 88.4% |\r\n"
            "| Beta | 85.0% | 81.2% |\r\n\r\n"
            "Appendix repeats 31\\% break rate in a second check.\r\n"
        )
        _run_tool(sim, "register_source", {"title": "CRLF Paper", "year": 2026}, "r1")
        _run_tool(sim, "set_source_text", {"source_id": "src_01", "kind": "fulltext", "text": crlf_text}, "r2")

        # CRLF + \x0c expands ONLY the enclosing paragraph (not the whole doc!) and trims \x0c cleanly,
        # suppressing short-span nudge because expand_paragraphs=True already expanded the full paragraph.
        tc_crlf = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Page 2 break rate.",
                "quote": "31% break rate on content feedback",
                "expand_paragraphs": True,
            },
            "s_crlf",
        )
        assert not tc_crlf.error
        assert "paragraph-expanded" in tc_crlf.result
        assert "Captured span is short" not in tc_crlf.result
        sp_crlf = workbench_state(sess.state).spans["span_01"]
        assert sp_crlf["quote"].startswith("Page 2 reports")
        assert "\x0c" not in sp_crlf["quote"]
        assert "Table 1" not in sp_crlf["quote"]

        # Captioned Markdown table ending in `|` should NOT trigger a false mid-sentence fragment nudge!
        tc_tbl = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Table 1 accuracy results.",
                "start_text": "Table 1: Main evaluation results",
                "end_text": "| Beta | 85.0% | 81.2% |",
            },
            "s_tbl",
        )
        assert not tc_tbl.error
        assert "mid-sentence fragment" not in tc_tbl.result

        # Mixed exact (31%) + LaTeX (31\%) occurrence=2 retries typographic_flex=True cleanly!
        tc_occ2 = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Appendix repeat of 31% break rate.",
                "quote": "31% break rate",
                "occurrence": 2,
                "expand_paragraphs": True,
            },
            "s_occ2",
        )
        assert not tc_occ2.error
        assert "Appendix repeats 31\\%" in workbench_state(sess.state).spans["span_03"]["quote"]

        # 3. Strict arg validation: path+quote, expand_paragraphs="false", occurrence=[1], occurrence=1.5 all fail cleanly!
        for call_id, bad_args, expected_substr in (
            ("b1", {"source_id": "src_01", "claim": "c", "path": "x.txt", "prefix": "a", "suffix": "b", "quote": "Intro"}, "Cannot combine"),
            ("b2", {"source_id": "src_01", "claim": "c", "quote": "Intro paragraph one.", "expand_paragraphs": "false"}, "boolean"),
            ("b3", {"source_id": "src_01", "claim": "c", "quote": "Intro paragraph one.", "occurrence": [1]}, "positive 1-indexed integer"),
            ("b4", {"source_id": "src_01", "claim": "c", "quote": "Intro paragraph one.", "occurrence": 1.5}, "positive 1-indexed integer"),
        ):
            tc_bad = _run_tool(sim, "attribute_span", bad_args, call_id)
            assert tc_bad.error, f"{call_id} should have errored"
            assert expected_substr in tc_bad.result

        # 4. extract_result_failure routing: metadata={"failed": True, "error": ...} fails even with stale non-empty outputs!
        _run_tool(sim, "ask_source", {"source_id": "src_01", "questions": ["Q1?"]}, "ask_fail")
        op_a, _ = _captured_of(captured, SpawnSession)[-1]
        sim.inject(
            IoCompleted(
                op_id=op_a,
                value={
                    "summary": "RLM task failed: 402",
                    "outputs": {"answers": "stale partial output"},
                    "metadata": {"failed": True, "error": "402 RESOURCE_EXHAUSTED"},
                },
            )
        )
        sim.run_until_idle()
        src = workbench_state(sess.state).sources["src_01"]
        assert src.get("last_reader_session_id", "") == ""
        assert src["reader_log"][-1]["status"] == "failed"
        assert "402 RESOURCE_EXHAUSTED" in src["reader_log"][-1]["error"]
        assert resolve_source_field(src, "reader_count", durable=workbench_state(sess.state)) == 0
        assert any("[Science reader failed:" in m for m in _all_interrupt_texts(sess))
    finally:
        drv.close()
        fs_drv.close()


def test_source_and_span_detail_cards_prioritize_reading_content_over_audit_plumbing() -> None:
    """Source detail cards must place Abstract/Findings/Spans/Notes above Verification Provenance,
    Reader Runs, and Tracked Text Buffers; span cards must place Verbatim Span & Verifier Notes above Regex Provenance."""
    from science_workbench_lib.panels import _claim_detail_node, _source_detail_node
    from science_workbench_lib.state import ScienceWorkbenchState

    durable = ScienceWorkbenchState()
    src = {
        "id": "src_01",
        "title": "Human-First Card Layout Paper",
        "authors": "Alice Smith, Bob Jones",
        "year": 2026,
        "venue": "ACL 2026",
        "citations": 42,
        "verification_status": "verified",
        "access_tier": "full_text",
        "url": "https://example.org/paper",
        "abstract": "This abstract explains the core contribution clearly.",
        "findings": "Main empirical finding here.",
        "notes": "Researcher takeaway.",
        "fulltext_sha256": "abc123",
        "fulltext_chars": 50000,
        "fulltext_lines": 800,
        "verification_summary": "Cross-checked across OpenAlex and Crossref.",
        "verification_sources": ["https://openalex.org/W1"],
        "verification_log": [{"timestamp": "2026-12-16", "actor": "science-verifier", "status": "verified", "reason": "ok"}],
        "reader_log": [{"timestamp": "2026-12-16", "status": "completed", "job_id": "sciask_1", "buffer_id": "buf_1", "summary": "Read."}],
    }
    sp = {
        "id": "span_01",
        "source_id": "src_01",
        "claim": "Core quantitative claim.",
        "quote": "Verbatim paragraph proving the claim in full.",
        "location": "Section 3",
        "mode": "regex_buffer",
        "target_buffer": "fulltext",
        "start_regex": "Verbatim",
        "end_regex": "full\\.",
        "line_start": 10,
        "line_end": 12,
        "verification_status": "supported",
        "verifier_notes": "Confirmed directly against Table 1.",
    }
    nt = {"id": "note_01", "title": "Cross-Paper Note", "body": "Links [src_01].", "source_ids": ["src_01"]}
    durable.sources["src_01"] = src
    durable.spans["span_01"] = sp
    durable.notes["note_01"] = nt

    src_card = _source_detail_node(durable, src, detailed=True)
    md = src_card.children[1].content
    assert "full text" in (src_card.children[0].meta or "")
    pos_abs = md.index("### Abstract")
    pos_find = md.index("### Key Findings")
    pos_spans = md.index("### Attributed Claims & Spans")
    pos_lnotes = md.index("### Linked Notes")
    pos_notes = md.index("### Notes")
    pos_prov = md.index("### Verification Provenance")
    pos_runs = md.index("### Reader Runs")
    pos_bufs = md.index("### Tracked Text Buffers")
    pos_bib = md.index("### BibTeX")
    assert pos_abs < pos_find < pos_spans < pos_lnotes < pos_notes < pos_prov < pos_runs < pos_bufs < pos_bib

    sp_card = _claim_detail_node(durable, sp, detailed=True)
    sp_md = sp_card.children[1].content
    assert sp_md.index("### Verbatim Span") < sp_md.index("### Verifier Notes") < sp_md.index("### Regex Anchor Provenance")
