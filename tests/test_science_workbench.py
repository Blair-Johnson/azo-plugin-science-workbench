"""Comprehensive pytest suite for ``azo-plugin-science-workbench``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from agent_utils.core.events import RunToolCall, SessionRestored
from agent_utils.core.session import Session
from agent_utils.core.state import ToolCall
from agent_utils.runtime.drivers.fs import FsDriver
from agent_utils.runtime.simulation import SimulationRuntime

from agent_zoo.config.loader import load_layered_config
from agent_zoo.events import SessionReady, SlashCommand, UiActionEvent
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
    ClipScienceSpanRequest,
    ScienceSpanDriver,
    science_workbench_feature,
)
from science_workbench_lib.panels import build_catalog_panel, build_sources_panel  # noqa: E402
from science_workbench_lib.state import (  # noqa: E402
    PANEL_CATALOG_ID,
    PANEL_SOURCES_ID,
    SCIENCE_WORKBENCH_DURABLE_SPEC,
    populate_demo_dataset,
    workbench_state,
)


def _build_session(
    tmp_path: Path,
    *,
    via_file_loader: bool = False,
    start_drivers: bool = True,
) -> tuple[Session, SimulationRuntime, FakeFrontend, ScienceSpanDriver, FsDriver]:
    cfg = load_layered_config()
    sess = Session(system_prompt="Science workbench test.", cwd=str(tmp_path))
    sess.state.config = cfg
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
    frontend = FakeFrontend(session_id="sess-science-test", validate_wire=True)
    frontend.register(sim)

    span_driver = ScienceSpanDriver()
    fs_driver = FsDriver()
    if start_drivers:
        span_driver.register_sim(sim)
        fs_driver.register_sim(sim)
    return sess, sim, frontend, span_driver, fs_driver


def _run_tool(sim: SimulationRuntime, name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    tc = ToolCall(id=call_id, name=name, raw_args=json.dumps(args), parsed_args=dict(args))
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    return tc


# ---------------------------------------------------------------------------
# 1. Manifest, Direct File Loading & Sans-I/O Contract Tests
# ---------------------------------------------------------------------------


def test_manifest_and_mode_schema_valid() -> None:
    manifest = load_plugin_manifest(REPO_ROOT)
    assert manifest is not None
    assert manifest.name == "science-workbench"
    assert manifest.default_policy == "on-demand"
    assert len(manifest.modes) == 1

    mode = manifest.modes[0]
    assert mode.name == "science"
    assert mode.base == "default"
    assert mode.isolation == "standard"
    assert mode.visible is True
    assert mode.hook == "src/science_workbench.py"
    assert "register_source" in mode.system_prompt_addendum
    assert "attribute_span" in mode.system_prompt_addendum
    assert "azo://panel/science.sources/item/src_01" in mode.system_prompt_addendum
    assert "azo://panel/science.sources/tab/claims/item/span_01" in mode.system_prompt_addendum
    assert "add_research_note" in mode.system_prompt_addendum
    assert "update_claim_status" in mode.system_prompt_addendum

    assert not (REPO_ROOT / "src" / "science_workbench_lib" / "web_driver.py").exists()

    validate_manifest_files(REPO_ROOT, manifest)
    report = check_plugin(REPO_ROOT)
    assert report["ok"] is True, report["errors"]


def test_file_path_loading_and_strict_sans_io_audit(tmp_path: Path) -> None:
    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path, via_file_loader=True)
    try:
        # Static AST + runtime Sans-I/O audit across lifecycle, tool, action, and slash command events.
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
        span_drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 2. Startup / Restore / Fork Durability
# ---------------------------------------------------------------------------


def test_session_ready_opens_docked_sources_panel_by_default(tmp_path: Path) -> None:
    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-ready"))
        sim.run_until_idle()

        panel = frontend.published_state.get(f"ui.panel.{PANEL_SOURCES_ID}")
        assert isinstance(panel, dict)
        assert panel["schema_version"] == 1
        assert panel["panel_id"] == PANEL_SOURCES_ID
        assert panel["surface"] == "bottom_split"
        assert panel["size"] == {"unit": "percent", "value": 34}
        assert panel["title"] == "Science Workbench"
        assert panel["accent_tone"] == "accent"
        assert panel["badge"] == "0"
        assert panel["opened_seq"] >= 1
        frontend.raise_if_failed()
    finally:
        span_drv.close()
        fs_drv.close()


def test_session_restored_respects_active_view_and_durable_fork_copy(tmp_path: Path) -> None:
    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        durable = workbench_state(sess.state)
        populate_demo_dataset(durable)
        durable.active_view = "full"

        sim.inject(SessionRestored())
        sim.run_until_idle()

        assert f"ui.panel.{PANEL_CATALOG_ID}" in frontend.published_state
        assert frontend.published_state[f"ui.panel.{PANEL_CATALOG_ID}"]["surface"] == "fullscreen"

        # DurableSpec uses on_fork="copy"; verify serialization round-trip preserves everything cleanly.
        assert SCIENCE_WORKBENCH_DURABLE_SPEC.on_fork == "copy"
        assert len(durable.sources) == 6
        assert len(durable.spans) == 4
        assert len(durable.notes) == 3
    finally:
        span_drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 3. Agent Tools + Exact Local File Clipping + Readonly scispan_* Buffer
# ---------------------------------------------------------------------------


def test_tools_full_workflow_including_exact_file_span_and_readonly_buffer(tmp_path: Path) -> None:
    paper_file = tmp_path / "chinchilla_excerpt.txt"
    paper_text = (
        "Introduction\n"
        "We investigate the optimal model size and number of tokens for training a transformer language model.\n"
        "Our empirical analysis demonstrates that parameters and training tokens should scale equally.\n"
        "Conclusion\n"
    )
    paper_file.write_text(paper_text, encoding="utf-8")
    expected_sha = hashlib.sha256(paper_text.encode("utf-8")).hexdigest()

    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        sim.inject(SessionReady(session_id="sess-tools"))
        sim.run_until_idle()

        # 1. register_source
        tc_reg = _run_tool(
            sim,
            "register_source",
            {
                "title": "Training Compute-Optimal LLMs",
                "authors": "Hoffmann, Borgeaud, Mensch",
                "year": 2022,
                "venue": "NeurIPS 2022",
                "doi": "10.48550/arXiv.2203.15556",
                "url": "https://arxiv.org/abs/2203.15556",
                "local_path": str(paper_file),
                "abstract": "Studies compute-optimal scaling.",
                "tags": ["scaling-laws", "chinchilla"],
                "citations": 5180,
            },
            call_id="tc_reg",
        )
        assert tc_reg.error is False
        reg_text = tc_reg.result or ""
        assert "Registered src_01" in reg_text
        assert "[src_01](azo://panel/science.sources/item/src_01)" in reg_text
        assert not reg_text.lstrip().startswith("{")

        # Duplicate registration returns existing ID instead of creating src_02
        tc_dup = _run_tool(
            sim,
            "register_source",
            {"title": "Training Compute-Optimal LLMs", "doi": "10.48550/arXiv.2203.15556"},
            call_id="tc_dup",
        )
        assert tc_dup.error is False
        assert "Already registered as src_01" in (tc_dup.result or "")
        assert len(workbench_state(sess.state).sources) == 1

        # Panel auto-published with badge "1"
        panel = frontend.published_state[f"ui.panel.{PANEL_SOURCES_ID}"]
        assert panel["badge"] == "1"

        # 2. update_source (with additive enrichment add_tags / append_findings / append_notes)
        tc_upd = _run_tool(
            sim,
            "update_source",
            {
                "source_id": "src_01",
                "status": "verified",
                "pinned": True,
                "findings": "N ~ C^0.5, D ~ C^0.5 (~20 tokens/param)",
                "append_notes": "Key reference.",
                "add_tags": ["compute-optimal"],
            },
            call_id="tc_upd",
        )
        assert tc_upd.error is False
        upd_text = tc_upd.result or ""
        assert "Updated src_01:" in upd_text
        assert "status=verified" in upd_text
        assert "+tags" in upd_text
        assert not upd_text.lstrip().startswith("{")
        rec = workbench_state(sess.state).sources["src_01"]
        assert rec["status"] == "verified"
        assert rec["pinned"] is True
        assert "compute-optimal" in rec["tags"] and "chinchilla" in rec["tags"]

        # 3. attribute_span (passage mode)
        tc_pass = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Chinchilla 70B outperforms Gopher 280B at matched compute.",
                "quote": "Chinchilla uniformly and significantly outperforms Gopher on a large range of downstream evaluation tasks.",
                "location": "Abstract",
            },
            call_id="tc_pass",
        )
        assert tc_pass.error is False
        pass_text = tc_pass.result or ""
        assert "Attributed span_01 -> src_01" in pass_text
        assert "[span_01](azo://panel/science.sources/tab/claims/item/span_01)" in pass_text

        # 4. attribute_span (exact local file mode -> ScienceSpanDriver + scispan_* readonly buffer)
        tc_file = _run_tool(
            sim,
            "attribute_span",
            {
                "source_id": "src_01",
                "claim": "Parameters and training tokens should scale equally.",
                "path": "chinchilla_excerpt.txt",
                "prefix": "Our empirical analysis",
                "suffix": "scale equally.",
            },
            call_id="tc_file",
        )
        assert tc_file.error is False
        file_text = tc_file.result or ""
        assert "Attributed span_02 -> src_01" in file_text
        assert "buffer=scispan_span_02" in file_text
        assert f"sha256:{expected_sha[:12]}" in file_text
        assert "[span_02](azo://panel/science.sources/tab/claims/item/span_02)" in file_text
        sp2 = workbench_state(sess.state).spans["span_02"]
        assert sp2["file_sha256"] == expected_sha
        assert sp2["line_start"] == 3 and sp2["line_end"] == 3
        assert (
            sp2["quote"]
            == "Our empirical analysis demonstrates that parameters and training tokens should scale equally."
        )

        # Verify readonly special buffer works through BufferManager & view()
        bm = sess.state.buffer_manager
        buf_view = bm.resolve_for_read(sess.state, "scispan_span_02")
        buf_doc = json.loads(buf_view.text)
        assert buf_doc["schema"] == "azo.science-span"
        assert buf_doc["file"]["hash"]["hex"] == expected_sha
        assert buf_doc["span"]["line_start"] == 3

        tc_view = _run_tool(sim, "view", {"buffer": "scispan_span_02"}, call_id="tc_view")
        assert tc_view.error is False
        assert expected_sha in (tc_view.result or "")

        # 5. update_claim_status
        tc_claim = _run_tool(
            sim,
            "update_claim_status",
            {
                "span_id": "span_02",
                "verification_status": "supported",
                "verifier_notes": "Exact SHA-256 clipped quote confirms equal scaling claim.",
            },
            call_id="tc_claim",
        )
        assert tc_claim.error is False
        assert "Updated span_02 -> supported (src_01)" in (tc_claim.result or "")

        # 6. add_research_note
        tc_note = _run_tool(
            sim,
            "add_research_note",
            {
                "title": "Equal Scaling Confirmation",
                "body": "Verified directly against local excerpt of [src_01](azo://panel/science.sources/item/src_01).",
                "source_ids": ["src_01"],
            },
            call_id="tc_note",
        )
        assert tc_note.error is False
        assert "Added note_01" in (tc_note.result or "")
        assert "[note_01](azo://panel/science.sources/tab/notes/item/note_01)" in (tc_note.result or "")

        # 7. list_sources compact index + get_source + incomplete_only + remove_source
        tc_partial = _run_tool(
            sim,
            "register_source",
            {"title": "Partial Preprint Stub"},
            call_id="tc_partial",
        )
        assert tc_partial.error is False
        assert "missing: authors, year, venue, doi, abstract" in (tc_partial.result or "")

        tc_inc = _run_tool(sim, "list_sources", {"incomplete_only": True}, call_id="tc_inc")
        assert tc_inc.error is False
        assert "src_02" in (tc_inc.result or "")
        assert "src_01" not in (tc_inc.result or "")

        tc_list = _run_tool(
            sim,
            "list_sources",
            {"status": "verified", "pinned_only": True, "tag": "CHINCHILLA", "query": "compute-optimal"},
            call_id="tc_list",
        )
        assert tc_list.error is False
        list_text = tc_list.result or ""
        assert "Sources (1 shown / 2 total):" in list_text
        assert "src_01" in list_text
        assert "2 spans" in list_text

        tc_get = _run_tool(sim, "get_source", {"source_id": "src_01"}, call_id="tc_get")
        assert tc_get.error is False
        get_text = tc_get.result or ""
        assert "src_01 [pinned] [verified]" in get_text
        assert "Studies compute-optimal scaling." in get_text
        assert "span_02 [supported]" in get_text

        tc_rm = _run_tool(sim, "remove_source", {"source_id": "src_02"}, call_id="tc_rm")
        assert tc_rm.error is False
        assert "Removed src_02." in (tc_rm.result or "")
        assert "src_02" not in workbench_state(sess.state).sources

        # 8. close_buffer on scispan_span_02 releases buffer cleanly while keeping span record
        tc_close = _run_tool(sim, "close_buffer", {"buffer": "scispan_span_02"}, call_id="tc_close")
        assert tc_close.error is False
        assert "Closed science span buffer scispan_span_02" in (tc_close.result or "")
        with pytest.raises(KeyError):
            bm.resolve_for_read(sess.state, "scispan_span_02")
        assert "span_02" in workbench_state(sess.state).spans

        frontend.raise_if_failed()
    finally:
        span_drv.close()
        fs_drv.close()


def test_attribute_span_error_cases(tmp_path: Path) -> None:
    ambig_file = tmp_path / "ambig.txt"
    ambig_file.write_text("alpha beta alpha beta\n", encoding="utf-8")
    bad_utf8 = tmp_path / "bad.bin"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")

    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        _run_tool(sim, "register_source", {"title": "Test Doc"}, call_id="tc_r")

        # Unknown source
        tc1 = _run_tool(
            sim,
            "attribute_span",
            {"source_id": "src_99", "claim": "c", "quote": "q"},
            call_id="tc_e1",
        )
        assert tc1.error is True
        assert "Unknown source_id" in (tc1.result or "")

        # Ambiguous anchors
        tc2 = _run_tool(
            sim,
            "attribute_span",
            {"source_id": "src_01", "claim": "c", "path": "ambig.txt", "prefix": "alpha", "suffix": "beta"},
            call_id="tc_e2",
        )
        assert tc2.error is True
        assert "(ambiguous)" in (tc2.result or "")

        # No match
        tc3 = _run_tool(
            sim,
            "attribute_span",
            {"source_id": "src_01", "claim": "c", "path": "ambig.txt", "prefix": "missing", "suffix": "beta"},
            call_id="tc_e3",
        )
        assert tc3.error is True
        assert "(no_match)" in (tc3.result or "")

        # Invalid UTF-8
        tc4 = _run_tool(
            sim,
            "attribute_span",
            {"source_id": "src_01", "claim": "c", "path": "bad.bin", "prefix": "a", "suffix": "b"},
            call_id="tc_e4",
        )
        assert tc4.error is True
        assert "(invalid_utf8)" in (tc4.result or "")

        # Missing file
        tc5 = _run_tool(
            sim,
            "attribute_span",
            {"source_id": "src_01", "claim": "c", "path": "does_not_exist.txt", "prefix": "a", "suffix": "b"},
            call_id="tc_e5",
        )
        assert tc5.error is True
        assert "ERROR" in (tc5.result or "")
    finally:
        span_drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 4. Rich Styling, HeaderNode, Row Meta & Strict JSON Serialization
# ---------------------------------------------------------------------------


def test_panel_schemas_rich_styling_headers_and_meta(tmp_path: Path) -> None:
    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        durable = workbench_state(sess.state)
        populate_demo_dataset(durable)

        sources_spec = build_sources_panel(durable).to_dict()
        catalog_spec = build_catalog_panel(durable).to_dict()

        # Strict JSON round-trip & zero companion-web links
        sources_json = json.dumps(sources_spec, allow_nan=False)
        catalog_json = json.dumps(catalog_spec, allow_nan=False)
        assert json.loads(sources_json) == sources_spec
        assert json.loads(catalog_json) == catalog_spec
        assert "127.0.0.1" not in sources_json
        assert "127.0.0.1" not in catalog_json
        assert "open_web" not in sources_json
        assert "open_web" not in catalog_json

        # Panel 1: science.sources
        assert sources_spec["surface"] == "bottom_split"
        assert sources_spec["accent_tone"] == "accent"
        assert sources_spec["size"] == {"unit": "percent", "value": 34}
        assert [t["id"] for t in sources_spec["root"]["tabs"]] == ["sources", "claims", "notes"]
        assert [a["key"] for a in sources_spec["actions"]] == ["a", "y", "f", "v", "p"]
        assert sources_spec["actions"][0]["action"] == {
            "type": "insert_text",
            "text": "{{meta.link}}",
            "enter_insert": False,
        }
        assert sources_spec["actions"][1]["action"] == {
            "type": "copy_text",
            "text": "{{meta.bibtex}}",
            "label": "BibTeX",
        }
        assert sources_spec["actions"][2]["action"] == {
            "type": "open_url",
            "url": "{{meta.full_uri|azo://panel/science.catalog}}",
        }

        # Sources table styling & row metadata
        src_table = sources_spec["root"]["tabs"][0]["body"]["first"]
        assert src_table["id"] == "sources_table"
        assert src_table["searchable"] is True
        src_cols = {c["id"]: c for c in src_table["columns"]}
        assert src_cols["id"]["width"] == 8
        assert src_cols["id"]["tone"] == "tool"
        assert src_cols["id"]["bold"] is True
        assert src_cols["year"]["width"] == 6
        assert src_cols["year"]["align"] == "right"
        assert src_cols["year"]["tone"] == "muted"
        assert src_cols["author"]["width"] == 16
        assert src_cols["author"]["tone"] == "title"
        assert src_cols["title"]["flex"] == 1
        assert src_cols["title"]["tone"] == "text"
        assert src_cols["venue"]["width"] == 14
        assert src_cols["venue"]["tone"] == "muted"
        assert src_cols["spans"]["width"] == 6
        assert src_cols["spans"]["align"] == "right"
        assert src_cols["spans"]["tone"] == "info"
        assert src_cols["status"]["width"] == 10

        assert len(src_table["rows"]) == 6
        rows_by_id = {r["id"]: r for r in src_table["rows"]}
        assert rows_by_id["src_01"]["marker"] == "★"
        assert rows_by_id["src_01"]["marker_tone"] == "warn"
        assert rows_by_id["src_01"]["cell_tones"] == {"status": "ok"}
        assert rows_by_id["src_04"]["cell_tones"] == {"status": "warn"}
        assert rows_by_id["src_05"]["cell_tones"] == {"status": "error"}
        assert rows_by_id["src_06"]["cell_tones"] == {"status": "muted"}
        assert rows_by_id["src_01"]["meta"]["link"] == "[src_01](azo://panel/science.sources/item/src_01)"
        assert rows_by_id["src_01"]["meta"]["full_uri"] == "azo://panel/science.catalog/tab/all/item/src_01"
        assert "@article{" in rows_by_id["src_01"]["meta"]["bibtex"]

        # Source detail card uses HeaderNode + MarkdownNode + ActionBarNode
        src_detail_children = rows_by_id["src_01"]["detail"]["children"]
        assert src_detail_children[0]["type"] == "header"
        assert src_detail_children[0]["badge"] == "@src_01"
        assert src_detail_children[0]["badge_tone"] == "tool"
        assert src_detail_children[0]["subtitle_tone"] == "title"
        assert src_detail_children[0]["divider"] is True
        assert "10.48550/arXiv.2001.08361" in src_detail_children[0]["caption"]
        assert src_detail_children[1]["type"] == "markdown"
        assert "azo://panel/science.sources/tab/claims/item/" in src_detail_children[1]["content"]
        assert src_detail_children[2]["type"] == "action_bar"
        src_card_labels = [item["label"] for item in src_detail_children[2]["items"]]
        assert src_card_labels == ["insert link", "copy BibTeX", "unpin", "verify"]
        assert src_detail_children[2]["items"][3]["action"] == {
            "type": "emit_event",
            "action_id": "cycle_verify",
            "payload": {"item_id": "src_01"},
        }

        # Claims table styling, HeaderNode & row meta
        claims_table = sources_spec["root"]["tabs"][1]["body"]["first"]
        claim_cols = {c["id"]: c for c in claims_table["columns"]}
        assert claim_cols["id"]["tone"] == "tool"
        assert claim_cols["id"]["bold"] is True
        assert claim_cols["source"]["tone"] == "title"
        assert claim_cols["claim"]["tone"] == "text"
        assert claim_cols["location"]["width"] == 18
        assert claim_cols["location"]["tone"] == "muted"
        claim_rows = {r["id"]: r for r in claims_table["rows"]}
        assert claim_rows["span_01"]["cell_tones"] == {"status": "ok"}
        assert claim_rows["span_02"]["cell_tones"] == {"status": "error"}
        assert claim_rows["span_04"]["cell_tones"] == {"status": "warn"}
        assert claim_rows["span_01"]["meta"]["link"] == "[span_01](azo://panel/science.sources/tab/claims/item/span_01)"
        assert claim_rows["span_01"]["meta"]["full_uri"] == "azo://panel/science.catalog/tab/claims/item/span_01"
        assert "@inproceedings{" in claim_rows["span_01"]["meta"]["bibtex"]
        claim_header = claim_rows["span_01"]["detail"]["children"][0]
        assert claim_header["type"] == "header"
        assert claim_header["badge"] == "@span_01"
        assert claim_header["badge_tone"] == "ok"
        assert claim_header["subtitle_tone"] == "title"
        assert claim_header["divider"] is True

        # Notes table HeaderNode & row meta
        notes_table = sources_spec["root"]["tabs"][2]["body"]["first"]
        note_row = notes_table["rows"][0]
        assert note_row["meta"]["link"] == "[note_01](azo://panel/science.sources/tab/notes/item/note_01)"
        assert note_row["meta"]["full_uri"].startswith("azo://panel/science.catalog/tab/all")
        note_header = note_row["detail"]["children"][0]
        assert note_header["type"] == "header"
        assert note_header["badge"] == "@note_01"
        assert note_header["badge_tone"] == "accent"
        assert note_header["divider"] is True

        # Panel 2: science.catalog
        assert catalog_spec["surface"] == "fullscreen"
        assert catalog_spec["accent_tone"] == "accent"
        assert [t["id"] for t in catalog_spec["root"]["tabs"]] == ["all", "pinned", "claims", "bibtex"]
        assert [a["key"] for a in catalog_spec["actions"]] == ["a", "y", "v", "d", "p"]
        assert catalog_spec["actions"][1]["label"] == "copy bibtex"
        assert catalog_spec["actions"][1]["action"]["action_id"] == "copy_bib"
        assert catalog_spec["actions"][2]["action"]["action_id"] == "mark_supported"

        cat_table = catalog_spec["root"]["tabs"][0]["body"]["first"]
        assert cat_table["id"] == "catalog_table"
        assert cat_table["selectable"] == "multi"
        cat_cols = {c["id"]: c for c in cat_table["columns"]}
        assert cat_cols["cites"]["width"] == 6
        assert cat_cols["cites"]["align"] == "right"
        assert cat_cols["cites"]["tone"] == "info"
        assert cat_cols["tags"]["width"] == 20
        assert cat_cols["tags"]["tone"] == "muted"

        pinned_table = catalog_spec["root"]["tabs"][1]["body"]["first"]
        assert len(pinned_table["rows"]) == 3
        cat_claims_table = catalog_spec["root"]["tabs"][2]["body"]["first"]
        assert cat_claims_table["selectable"] == "multi"
        assert len(cat_claims_table["rows"]) == 4
        assert "@article{" in catalog_spec["root"]["tabs"][3]["body"]["content"]
    finally:
        span_drv.close()
        fs_drv.close()


# ---------------------------------------------------------------------------
# 5. UiPanelHandler Actions, Clipboard Copy Effects, Panel Notices & Commands
# ---------------------------------------------------------------------------


def test_slash_commands_panel_actions_clipboard_and_notices(tmp_path: Path) -> None:
    sess, sim, frontend, span_drv, fs_drv = _build_session(tmp_path)
    try:
        # 1. /sources demo populates 6 sources, 4 claims, 3 notes & opens science.sources
        sim.inject(SlashCommand(raw="/sources demo"))
        sim.run_until_idle()
        durable = workbench_state(sess.state)
        assert len(durable.sources) == 6
        assert len(durable.spans) == 4
        assert len(durable.notes) == 3
        assert durable.active_view == "split"
        assert frontend.published_state[f"ui.panel.{PANEL_SOURCES_ID}"]["badge"] == "6"

        # Idempotent second call does not duplicate records
        sim.inject(SlashCommand(raw="/sources demo"))
        sim.run_until_idle()
        assert len(durable.sources) == 6
        assert len(durable.spans) == 4
        assert len(durable.notes) == 3

        # 2. Detail card button payload={"item_id": ...} + notify_panel feedback
        prev_status = durable.sources["src_06"]["status"]
        assert prev_status == "unverified"
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="cycle_verify",
                item_id="src_01",
                payload={"item_id": "src_06"},
            )
        )
        sim.run_until_idle()
        assert durable.sources["src_06"]["status"] == "reading"
        assert durable.sources["src_01"]["status"] == "verified"
        effect = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert effect["type"] == "notice"
        assert effect["panel_id"] == PANEL_SOURCES_ID
        assert effect["text"] == "src_06 -> reading"

        # Pin toggle emits notify_panel feedback
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="toggle_pin",
                payload={"item_id": "src_06"},
            )
        )
        sim.run_until_idle()
        assert durable.sources["src_06"]["pinned"] is True
        effect = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert effect["type"] == "notice"
        assert effect["panel_id"] == PANEL_SOURCES_ID
        assert effect["text"] == "Pinned src_06"

        # 3. Action: open_full with item_id -> opens fullscreen catalog and emits navigate effect
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="action",
                action_id="open_full",
                item_id="src_03",
            )
        )
        sim.run_until_idle()
        assert durable.active_view == "full"
        assert frontend.published_state[f"ui.panel.{PANEL_CATALOG_ID}"]["surface"] == "fullscreen"
        nav_eff = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert nav_eff["type"] == "navigate"
        assert nav_eff["panel_id"] == PANEL_CATALOG_ID
        assert nav_eff["tab_id"] == "all"
        assert nav_eff["item_id"] == "src_03"

        # 4. Bulk copy_bib in fullscreen catalog -> ui.effect copy_text for checked rows
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="copy_bib",
                selected_ids=("src_01", "src_02"),
            )
        )
        sim.run_until_idle()
        bib_effect = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert bib_effect["type"] == "copy_text"
        assert bib_effect["panel_id"] == PANEL_CATALOG_ID
        assert bib_effect["label"] == "BibTeX (2)"
        assert "src_01" in bib_effect["text"]
        assert "src_02" in bib_effect["text"]
        assert "src_03" not in bib_effect["text"]

        # Highlighted single source copy_bib when no rows are checked
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="copy_bib",
                item_id="src_03",
            )
        )
        sim.run_until_idle()
        bib_single = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert bib_single["type"] == "copy_text"
        assert bib_single["label"] == "BibTeX (1)"
        assert "src_03" in bib_single["text"]
        assert "src_01" not in bib_single["text"]

        # BibTeX tab copies ALL sources even if item_id is set
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="copy_bib",
                tab_id="bibtex",
                item_id="src_03",
            )
        )
        sim.run_until_idle()
        bib_all = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert bib_all["type"] == "copy_text"
        assert bib_all["label"] == "BibTeX (6)"
        assert "src_01" in bib_all["text"]
        assert "src_06" in bib_all["text"]

        # 5. Bulk verify / dispute / queue_verify in fullscreen catalog with notify_panel
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="mark_supported",
                selected_ids=("src_04", "src_06"),
            )
        )
        sim.run_until_idle()
        assert durable.sources["src_04"]["status"] == "verified"
        assert durable.sources["src_06"]["status"] == "verified"
        effect = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert effect["type"] == "notice"
        assert effect["panel_id"] == PANEL_CATALOG_ID
        assert "verified" in effect["text"]

        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="mark_disputed",
                selected_ids=("span_04",),
            )
        )
        sim.run_until_idle()
        assert durable.spans["span_04"]["verification_status"] == "disputed"
        effect = frontend.published_state[UI_EFFECT_STATE_KEY]
        assert effect["type"] == "notice"
        assert effect["text"] == "span_04 -> disputed"

        sim.inject(
            UiActionEvent(
                panel_id=PANEL_CATALOG_ID,
                kind="action",
                action_id="queue_verify",
                selected_ids=("span_04",),
            )
        )
        sim.run_until_idle()
        assert "Queued for provenance verification." in durable.spans["span_04"]["verifier_notes"]

        # 6. Closing fullscreen catalog restores docked science.sources!
        sim.inject(UiActionEvent(panel_id=PANEL_CATALOG_ID, kind="closed"))
        sim.run_until_idle()
        assert frontend.published_state[f"ui.panel.{PANEL_CATALOG_ID}"] is None
        assert durable.active_view == "split"
        assert isinstance(frontend.published_state[f"ui.panel.{PANEL_SOURCES_ID}"], dict)

        # 7. /sources hide closes both panels
        sim.inject(SlashCommand(raw="/sources hide"))
        sim.run_until_idle()
        assert durable.active_view == "none"
        assert frontend.published_state[f"ui.panel.{PANEL_SOURCES_ID}"] is None
        assert frontend.published_state[f"ui.panel.{PANEL_CATALOG_ID}"] is None

        # 8. Navigate event while closed immediately re-opens science.sources on requested tab!
        sim.inject(
            UiActionEvent(
                panel_id=PANEL_SOURCES_ID,
                kind="navigate",
                tab_id="claims",
                item_id="span_01",
            )
        )
        sim.run_until_idle()
        assert durable.active_view == "split"
        assert durable.active_sources_tab == "claims"
        reopened = frontend.published_state[f"ui.panel.{PANEL_SOURCES_ID}"]
        assert isinstance(reopened, dict)
        assert reopened["root"]["active_tab"] == "claims"
        assert reopened["focus_on_open"] is True

        # 9. /sources export writes BibTeX via FsDriver
        sim.inject(SlashCommand(raw="/sources export refs.bib"))
        sim.run_until_idle()
        bib_path = tmp_path / "refs.bib"
        assert bib_path.is_file()
        bib_content = bib_path.read_text(encoding="utf-8")
        assert "Kaplan" in bib_content
        assert "Hoffmann" in bib_content

        # 10. /sources full and /sources commands
        sim.inject(SlashCommand(raw="/sources full"))
        sim.run_until_idle()
        assert durable.active_view == "full"

        sim.inject(SlashCommand(raw="/sources"))
        sim.run_until_idle()
        assert durable.active_view == "split"
        assert frontend.published_state[f"ui.panel.{PANEL_CATALOG_ID}"] is None

        frontend.raise_if_failed()
    finally:
        span_drv.close()
        fs_drv.close()
