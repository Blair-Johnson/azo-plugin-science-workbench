"""Comprehensive pytest suite for ``azo-plugin-science-workbench``."""

from __future__ import annotations

import json
from pathlib import Path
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
    assert manifest.default_policy == "on-demand"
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
                SlashCommand(raw="/sources demo"),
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

        # Simulate verified state via /sources mark (human override).
        sim.inject(SlashCommand(raw="/sources mark src_01 verified Checked manually"))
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
        "Inline code `[src_01]` stays untouched.\n"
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
    assert "Inline code `[src_01]` stays untouched." in out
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

        sim.inject(SlashCommand(raw="/sources demo"))
        sim.run_until_idle()
        dur = workbench_state(sess.state)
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

        # Slash commands /sources corpus and /sources config
        sim.inject(SlashCommand(raw="/sources corpus"))
        sim.inject(SlashCommand(raw="/sources config"))
        sim.run_until_idle()
        assert any("Active corpus:" in n.text for n in frontend.notices)
        assert any("Science Workbench config:" in n.text for n in frontend.notices)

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

    # Worker session IDs use distinct short hex suffixes (no colliding "rlm_sciv" prefix).
    id1 = _worker_session_id("rlm", parent_sid="sess1", job_id="sciver_001", source_id="src_01")
    id2 = _worker_session_id("rlm", parent_sid="sess1", job_id="sciver_002", source_id="src_02")
    assert id1.startswith("rlm_") and len(id1) == 12
    assert id1[:8] != id2[:8]
