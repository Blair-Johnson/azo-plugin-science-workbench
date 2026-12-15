"""Tests for persisted scan ``fields`` and shared AST-based ``where`` queries across Science Workbench tools."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from test_database_search_and_scan import _build_test_session, _run_tool  # noqa: E402
from science_workbench_lib.config import (  # noqa: E402
    ScienceLimitsConfig,
    ScienceProfilesConfig,
    ScienceWorkbenchConfig,
)
from science_workbench_lib.corpus_driver import CorpusCasMutateRequest  # noqa: E402
from science_workbench_lib.query_expr import (  # noqa: E402
    compile_where_expr,
    parse_fields_arg,
)
from science_workbench_lib.state import workbench_runtime, workbench_state  # noqa: E402


def test_compile_where_expr_semantics_and_safety() -> None:
    src = {
        "id": "src_01",
        "title": "Follow the Entities: A Corpus Map",
        "year": 2026,
        "citations": 42,
        "verification_status": "unverified",
        "access_tier": "abstract_only",
        "pinned": False,
        "tags": ["wave3_core", "harvest_2026"],
        "fields": {
            "relevance_score": 5,
            "must_read": True,
            "focus_area": "lit_search_and_retrieval",
            "models_mentioned": ["GPT-5.6 Sol", "Claude Opus 5"],
            "year": 1999,  # intentionally collides with built-in year
        },
    }
    unscanned = {
        "id": "src_02",
        "title": "Unscanned Paper",
        "year": 2024,
        "citations": None,
        "verification_status": "verified",
        "access_tier": "full_text",
        "pinned": True,
        "tags": [],
        "fields": {},
    }

    # JSON-style true/false/null aliases + chained numeric comparison + list/string membership
    assert compile_where_expr("must_read == true and 4 <= relevance_score <= 5")(src)
    assert not compile_where_expr("must_read == true and 4 <= relevance_score <= 5")(unscanned)
    assert compile_where_expr("focus_area in ['lit_search_and_retrieval', 'provenance']")(src)
    assert compile_where_expr("'gpt-5.6 sol' in models_mentioned")(src)
    assert compile_where_expr("'corpus map' in title")(src)
    assert compile_where_expr("'wave3_core' in tags and not pinned")(src)
    assert compile_where_expr("citations == null and verification_status == 'verified'")(unscanned)
    # Built-in year vs explicit fields.year disambiguation
    assert compile_where_expr("year == 2026 and fields.year == 1999")(src)
    # Bool never equals int (True != 1)
    assert not compile_where_expr("must_read == 1")(src)
    assert not compile_where_expr("pinned == 0")(src)
    # Missing fields evaluate cleanly to False on ordered comparisons without raising
    assert not compile_where_expr("relevance_score >= 3")(unscanned)
    assert not compile_where_expr("citations > 10")(unscanned)
    assert not compile_where_expr("'foo' in models_mentioned")(unscanned)
    assert compile_where_expr("'foo' not in models_mentioned")(unscanned)

    # Disallowed / unsafe AST constructs rejected at compile time
    for bad in (
        "__import__('os')",
        "len(tags) > 0",
        "src.__class__",
        "fields._secret == 1",
        "title.lower() == 'x'",
        "1 + 2 == 3",
        "tags[0] == 'a'",
        "a == [x for x in tags]",
        "",
    ):
        with pytest.raises(ValueError):
            compile_where_expr(bad)


def test_parse_fields_arg_accepts_dict_and_json_string_and_sanitizes() -> None:
    parsed = parse_fields_arg('{"score": 5, "note": "good", "tags": ["a", "b"]}')
    assert parsed == {"score": 5, "note": "good", "tags": ["a", "b"]}
    assert parse_fields_arg({"x": float("nan")}) == {"x": None}
    with pytest.raises(ValueError):
        parse_fields_arg({"_private": 1})
    with pytest.raises(ValueError):
        parse_fields_arg("[1, 2, 3]")


def test_end_to_end_scan_persists_fields_and_powers_list_update_remove_cascade_and_search(
    tmp_path: Path,
) -> None:
    canned_pass1 = {
        "CorpusMap Paper": {
            "relevant": True,
            "relevance_score": 5,
            "focus_area": "lit_search",
            "models": ["GPT-5.6 Sol"],
        },
        "BibAgent Paper": {
            "relevant": True,
            "relevance_score": 4,
            "focus_area": "provenance",
            "models": ["Claude Opus 5"],
        },
        "Verified Offtopic": {
            "relevant": False,
            "relevance_score": 1,
            "focus_area": "exclude",
            "models": [],
        },
        "Unverified Junk 1": {
            "relevant": False,
            "relevance_score": 1,
            "focus_area": "exclude",
            "models": [],
        },
        "Unverified Junk 2": {
            "relevant": False,
            "relevance_score": 2,
            "focus_area": "exclude",
            "models": [],
        },
    }

    def _llm(op_id: Any, req: Any, sim: Any) -> Any:
        user_msg = str(req.messages[-1].get("content") or "")
        if "PASS2_DEEP" in user_msg:
            return {"content": json.dumps({"tier": "must_read", "action": "verify_now"})}
        for title, obj in canned_pass1.items():
            if title in user_msg:
                return {"content": json.dumps(obj)}
        return {"content": json.dumps({"relevant": False, "relevance_score": 1, "focus_area": "exclude", "models": []})}

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_llm)
    papers = [
        ("CorpusMap Paper", 2026, 80, "Bipartite entity map over BM25 for exhaustive corpus retrieval."),
        ("BibAgent Paper", 2026, 21, "Traceable citation verification and miscitation detection."),
        ("Verified Offtopic", 2025, 50, "Unrelated robotics manipulation study."),
        ("Unverified Junk 1", 2025, 2, "Unrelated spam paper one."),
        ("Unverified Junk 2", 2024, 1, "Unrelated spam paper two."),
    ]
    for idx, (title, yr, cites, abstract) in enumerate(papers, 1):
        _run_tool(
            sim,
            "register_source",
            {"title": title, "year": yr, "citations": cites, "abstract": abstract, "tags": ["harvest"]},
            call_id=f"reg_{idx}",
        )

    # Mark src_03 ("Verified Offtopic") as verified in CAS so batch remove_source must protect it!
    durable = workbench_state(sess.state)
    sess.state.io.submit(
        CorpusCasMutateRequest(
            state_root=str(tmp_path / "state_root"),
            project_name="proj-scan",
            corpus_key=durable.corpus_key,
            op="panel_mutation",
            payload={"action": "cycle_status", "target_ids": ["src_03"]},
        )
    )
    sim.run_until_idle()
    _run_tool(sim, "list_sources", {}, call_id="sync_verified")
    assert durable.sources["src_03"]["verification_status"] == "verified"

    # 1. Run Pass 1 scan_abstracts (save_fields=True default, no tag_matches!) -> persists fields onto all 5 sources!
    tp1 = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "Pass 1 triage",
            "schema": '{"relevant": "bool", "relevance_score": "int", "focus_area": ["lit_search", "provenance", "exclude"], "models": "list[str]"}',
            "tags": ["harvest"],
            "filter_field": "relevant",
        },
        call_id="p1",
    )
    assert not tp1.error
    plan1 = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp1.result or "").group(1)

    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=4),
    )
    te1 = _run_tool(sim, "scan_abstracts", {"plan_id": plan1}, call_id="e1")
    assert not te1.error
    assert "Saved structured fields on 5 source(s)" in (te1.result or "")
    # Saving scan fields MUST preserve verified status on src_03!
    assert durable.sources["src_03"]["verification_status"] == "verified"
    assert durable.sources["src_01"]["fields"]["relevance_score"] == 5
    assert durable.sources["src_01"]["fields"]["focus_area"] == "lit_search"

    # get_source exposes persisted fields cleanly
    tg = _run_tool(sim, "get_source", {"source_id": "src_01"}, call_id="gs1")
    assert not tg.error and "fields:" in (tg.result or "") and "lit_search" in (tg.result or "")

    # 2. list_sources zero-cost re-slicing, ranking, grouping, and breakdown over persisted scan fields!
    tl = _run_tool(
        sim,
        "list_sources",
        {
            "where": "relevance_score >= 4",
            "sort_by": "-relevance_score",
            "group_by": "focus_area",
        },
        call_id="ls_where",
    )
    assert not tl.error
    assert "2 shown / 2 matched / 5 total" in (tl.result or "")
    assert "### lit_search (1)" in (tl.result or "")
    assert "### provenance (1)" in (tl.result or "")
    assert "Breakdown:" in (tl.result or "")
    assert "[src_01]" in (tl.result or "") and "[src_02]" in (tl.result or "")
    assert "[src_04]" not in (tl.result or "")

    # 3. search_corpus scoped via where=...
    ts = _run_tool(
        sim,
        "search_corpus",
        {"pattern": "BM25|citation|robotics", "scope": "abstract", "where": "focus_area == 'lit_search'"},
        call_id="sc_where",
    )
    assert not ts.error
    assert "[src_01]" in (ts.result or "")
    assert "[src_02]" not in (ts.result or "")
    assert "[src_03]" not in (ts.result or "")

    # 4. Cascading Pass 2 scan_abstracts directly using where="..." and field_prefix="p2_"!
    tp2 = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "PASS2_DEEP extract action",
            "schema": '{"tier": "str", "action": "str"}',
            "where": "relevance_score >= 4 and 'GPT-5.6 Sol' in models",
            "field_prefix": "p2_",
        },
        call_id="p2",
    )
    assert not tp2.error
    assert "Scope: 1 scannable abstract(s)" in (tp2.result or "")
    plan2 = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp2.result or "").group(1)
    te2 = _run_tool(sim, "scan_abstracts", {"plan_id": plan2}, call_id="e2")
    assert not te2.error
    assert durable.sources["src_01"]["fields"]["p2_tier"] == "must_read"
    assert durable.sources["src_01"]["fields"]["relevance_score"] == 5  # Pass 1 field preserved!

    # 5. Atomic batch update_source via where=... (dry_run + real tagging + remove_tags + fields; rejects substantive fields!)
    tu_bad = _run_tool(
        sim,
        "update_source",
        {"where": "relevance_score >= 4", "title": "Overwritten"},
        call_id="u_bad",
    )
    assert tu_bad.error and "non-substantive" in (tu_bad.result or "")

    tu_dry = _run_tool(
        sim,
        "update_source",
        {"where": "relevance_score >= 4", "add_tags": ["shortlist"], "dry_run": True},
        call_id="u_dry",
    )
    assert not tu_dry.error and "DRY RUN: Would update 2 source(s)" in (tu_dry.result or "")
    assert "shortlist" not in durable.sources["src_01"]["tags"]

    tu_real = _run_tool(
        sim,
        "update_source",
        {
            "where": "relevance_score >= 4",
            "add_tags": ["shortlist"],
            "remove_tags": ["harvest"],
            "fields": {"reviewed_by": "agent"},
        },
        call_id="u_real",
    )
    assert not tu_real.error and "Updated 2/2" in (tu_real.result or "")
    assert "shortlist" in durable.sources["src_01"]["tags"]
    assert "harvest" not in durable.sources["src_01"]["tags"]
    assert durable.sources["src_02"]["fields"]["reviewed_by"] == "agent"

    # 6. Atomic batch remove_source via where=...
    # 6a. Refuses when a verified source matches (src_03) without force=True!
    tr_refuse = _run_tool(
        sim,
        "remove_source",
        {"where": "focus_area == 'exclude'"},
        call_id="r_refuse",
    )
    assert tr_refuse.error
    assert "Refused batch removal" in (tr_refuse.result or "")
    assert "[src_03]" in (tr_refuse.result or "")
    assert len(durable.sources) == 5  # Atomic: 0 deleted!

    # 6b. dry_run previews protected + unverified without deleting
    tr_dry = _run_tool(
        sim,
        "remove_source",
        {"where": "focus_area == 'exclude'", "dry_run": True},
        call_id="r_dry",
    )
    assert not tr_dry.error
    assert "DRY RUN: Would remove 3 source(s)" in (tr_dry.result or "")
    assert "Protected (1" in (tr_dry.result or "")
    assert len(durable.sources) == 5

    # 6c. Narrowing where to unverified cleanly deletes src_04 and src_05 while keeping src_03!
    tr_ok = _run_tool(
        sim,
        "remove_source",
        {"where": "focus_area == 'exclude' and verification_status == 'unverified'"},
        call_id="r_ok",
    )
    assert not tr_ok.error
    assert "Removed 2 source(s)" in (tr_ok.result or "")
    assert sorted(durable.sources.keys()) == ["src_01", "src_02", "src_03"]

    # 6d. force=True allows removing protected verified source explicitly via source_ids
    tr_force = _run_tool(
        sim,
        "remove_source",
        {"source_ids": ["src_03"], "force": True},
        call_id="r_force",
    )
    assert not tr_force.error
    assert sorted(durable.sources.keys()) == ["src_01", "src_02"]
