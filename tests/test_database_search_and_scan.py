"""Offline unit & Sans-I/O integration tests for search_databases, search_doi, and scan_abstracts."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

from agent_utils.core.events import IoCompleted, IoFailed, IoInterrupted, RunToolCall
from agent_utils.core.session import Session
from agent_utils.core.state import ToolCall
from agent_utils.runtime.drivers.fs import FsDriver
from agent_utils.runtime.simulation import SimPending, SimulationRuntime

from agent_zoo.config.loader import load_layered_config
from agent_zoo.core.feature_state import session_state
from agent_zoo.events import LLMChat, SessionReady, ShutdownRequested
from agent_zoo.pipelines import build_default_builder
from agent_zoo.testing import assert_pipeline_sans_io
from agent_zoo.testing.fakes import FakeFrontend

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from science_workbench import ScienceCorpusDriver, ScienceHttpDriver, science_workbench_feature  # noqa: E402
from science_workbench_lib.config import (  # noqa: E402
    ScienceDatabasesConfig,
    ScienceLimitsConfig,
    ScienceProfilesConfig,
    ScienceWorkbenchConfig,
    materialize_and_load_config,
    save_config,
)
from science_workbench_lib.corpus_driver import CorpusCasMutateRequest  # noqa: E402
from science_workbench_lib.databases import (  # noqa: E402
    _SafeRedirectHandler,
    _build_arxiv_search_query,
    _read_bounded,
    dedupe_and_merge_candidates,
    lookup_doi,
    reconstruct_openalex_abstract,
    run_database_search,
    search_arxiv,
    search_openalex,
    snowball_openalex,
    strip_jats_xml,
    titles_match_conservatively,
)
from science_workbench_lib.scanner import (  # noqa: E402
    ScanAbstracts,
    _resolve_scanner_model_key,
    _validate_parsed_scan_output,
    normalize_scan_schema,
)
from science_workbench_lib.settings import science_settings  # noqa: E402
from science_workbench_lib.state import (  # noqa: E402
    ref_abstract_buffer_id,
    workbench_config,
    workbench_runtime,
    workbench_state,
)


_ARXIV_ATOM_SAMPLE = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2611.41869v1</id>
    <published>2026-11-30T12:00:00Z</published>
    <title>MExAS: Measuring Exhaustive Agentic Search</title>
    <summary>Frontier search agents struggle with exhaustive retrieval over large corpora.</summary>
    <author><name>Lyuxin David Zhang</name></author>
    <author><name>Dan Roth</name></author>
    <arxiv:primary_category term="cs.AI" />
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-10T00:00:00Z</published>
    <title>Old Paper From 2024</title>
    <summary>An older paper that should be filtered out by year_from=2025.</summary>
    <author><name>Jane Doe</name></author>
    <arxiv:primary_category term="cs.CL" />
  </entry>
</feed>
"""


def _openalex_works_payload() -> bytes:
    return json.dumps(
        {
            "meta": {"count": 2},
            "results": [
                {
                    "id": "https://openalex.org/W1000001",
                    "doi": "https://doi.org/10.48550/arXiv.2611.41869",
                    "display_name": "MExAS: Measuring Exhaustive Agentic Search",
                    "publication_year": 2026,
                    "cited_by_count": 42,
                    "authorships": [
                        {"author": {"display_name": "Lyuxin David Zhang"}},
                        {"author": {"display_name": "Dan Roth"}},
                    ],
                    "primary_location": {
                        "source": {"display_name": "arXiv"},
                        "landing_page_url": "https://arxiv.org/abs/2611.41869",
                    },
                    "open_access": {"oa_url": "https://arxiv.org/pdf/2611.41869"},
                    "abstract_inverted_index": {
                        "Frontier": [0],
                        "search": [1],
                        "agents": [2],
                        "struggle": [3],
                        "on": [4],
                        "exhaustive": [5],
                        "corpora.": [6],
                    },
                    "referenced_works": ["https://openalex.org/W2000001"],
                },
                {
                    "id": "https://openalex.org/W1000002",
                    "doi": "https://doi.org/10.18653/2026.emnlp-main.1681",
                    "display_name": "Who is the Agent to Blame?",
                    "publication_year": 2026,
                    "cited_by_count": 15,
                    "authorships": [{"author": {"display_name": "Eran Hirsch"}}],
                    "primary_location": {
                        "source": {"display_name": "EMNLP 2026"},
                        "landing_page_url": "https://aclanthology.org/2026.emnlp-main.1681/",
                    },
                    "open_access": {"oa_url": "https://arxiv.org/pdf/2608.24306"},
                    "abstract_inverted_index": {
                        "Orchestrators": [0],
                        "introduce": [1],
                        "most": [2],
                        "citation": [3],
                        "errors.": [4],
                    },
                    "referenced_works": [],
                },
            ],
        }
    ).encode("utf-8")


def _make_fake_http(captured_calls: list[tuple[str, dict[str, str]]]):
    def _fake_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        del timeout
        captured_calls.append((url, dict(headers)))
        if url.startswith("https://export.arxiv.org/api/query"):
            return 200, _ARXIV_ATOM_SAMPLE, {}
        if "api.openalex.org/works/W1000001" in url or "10.48550%2Farxiv.2611.41869" in url.lower():
            return (
                200,
                json.dumps(
                    {
                        "id": "https://openalex.org/W1000001",
                        "doi": "https://doi.org/10.48550/arXiv.2611.41869",
                        "display_name": "MExAS: Measuring Exhaustive Agentic Search",
                        "publication_year": 2026,
                        "referenced_works": ["https://openalex.org/W2000001"],
                    }
                ).encode("utf-8"),
                {},
            )
        if "api.openalex.org/works?" in url and "cites%3AW1000001" in url:
            return (
                200,
                json.dumps(
                    {
                        "meta": {"count": 1},
                        "results": [
                            {
                                "id": "https://openalex.org/W3000001",
                                "doi": "https://doi.org/10.48550/arXiv.2612.99999",
                                "display_name": "Follow-up Paper Citing MExAS",
                                "publication_year": 2026,
                                "cited_by_count": 3,
                                "authorships": [{"author": {"display_name": "Alice Followup"}}],
                                "primary_location": {"source": {"display_name": "arXiv"}},
                                "open_access": {},
                                "abstract_inverted_index": {"Builds": [0], "on": [1], "MExAS.": [2]},
                                "referenced_works": [],
                            }
                        ],
                    }
                ).encode("utf-8"),
                {},
            )
        if "api.openalex.org/works?" in url and "openalex%3AW2000001" in url:
            return (
                200,
                json.dumps(
                    {
                        "meta": {"count": 1},
                        "results": [
                            {
                                "id": "https://openalex.org/W2000001",
                                "doi": "https://doi.org/10.48550/arXiv.2505.11111",
                                "display_name": "Foundational Exhaustive Search Paper",
                                "publication_year": 2025,
                                "cited_by_count": 120,
                                "authorships": [{"author": {"display_name": "Bob Foundation"}}],
                                "primary_location": {"source": {"display_name": "NeurIPS 2025"}},
                                "open_access": {},
                                "abstract_inverted_index": {"Earlier": [0], "exhaustive": [1], "benchmark.": [2]},
                                "referenced_works": [],
                            }
                        ],
                    }
                ).encode("utf-8"),
                {},
            )
        if "api.openalex.org/works?" in url:
            return 200, _openalex_works_payload(), {}
        if "api.crossref.org/works/10.48550" in url.lower():
            return 404, b"Resource not found.", {}
        if "api.datacite.org/dois/10.48550" in url.lower():
            return (
                200,
                json.dumps(
                    {
                        "data": {
                            "id": "10.48550/arxiv.2611.41869",
                            "attributes": {
                                "doi": "10.48550/arxiv.2611.41869",
                                "titles": [{"title": "MExAS: Measuring Exhaustive Agentic Search"}],
                                "creators": [{"givenName": "Lyuxin David", "familyName": "Zhang"}],
                                "publicationYear": 2026,
                                "publisher": "arXiv",
                                "url": "https://arxiv.org/abs/2611.41869",
                                "descriptions": [
                                    {
                                        "descriptionType": "Abstract",
                                        "description": "DataCite abstract for MExAS.",
                                    }
                                ],
                            },
                        }
                    }
                ).encode("utf-8"),
                {},
            )
        if "api.crossref.org/works/10.18653" in url.lower():
            return (
                200,
                json.dumps(
                    {
                        "message": {
                            "DOI": "10.18653/2026.emnlp-main.1681",
                            "title": ["Who is the Agent to Blame?"],
                            "author": [{"given": "Eran", "family": "Hirsch"}],
                            "issued": {"date-parts": [[2026, 10]]},
                            "container-title": ["Proceedings of EMNLP 2026"],
                            "URL": "https://aclanthology.org/2026.emnlp-main.1681/",
                            "is-referenced-by-count": 7,
                            "abstract": "<jats:p>Abstract: Orchestrators cause most errors.</jats:p>",
                            "reference-count": 2,
                            "reference": [{"DOI": "10.1000/ref1"}, {"DOI": "10.1000/ref2"}],
                        }
                    }
                ).encode("utf-8"),
                {},
            )
        return 404, b"not found", {}

    return _fake_http


def _build_test_session(
    tmp_path: Path,
    *,
    http_get: Any = None,
    llm_handler: Any = None,
) -> tuple[Session, SimulationRuntime, ScienceCorpusDriver]:
    cfg = dict(load_layered_config())
    cfg["state_root"] = str(tmp_path / "state_root")
    # Provide a deterministic fake model profile in llm.models so build_llm_chat resolves cleanly in tests.
    llm_cfg = dict(cfg.get("llm") or {})
    models_map = dict(llm_cfg.get("models") or {})
    models_map["cheap-scanner"] = {"openai": {"request": {"model": "gpt-6-luna"}}}
    llm_cfg["models"] = models_map
    llm_cfg["default"] = "cheap-scanner"
    cfg["llm"] = llm_cfg

    sess = Session(system_prompt="Science workbench test.", cwd=str(tmp_path))
    sess.state.config = cfg
    smeta = session_state(sess.state)
    smeta.session_id = "sess-db-scan-test"
    smeta.project_name = "proj-scan"

    builder = build_default_builder(
        sess,
        config=cfg,
        extra_features=[science_workbench_feature()],
        include_plugins=False,
        include_llm_drivers=False,
    )
    pipe = builder.build(suppress_warnings=True)
    assert_pipeline_sans_io(pipe)
    sess.pipeline = pipe
    sess.ensure_initialized()

    sim = SimulationRuntime(sess)
    FakeFrontend(session_id="sess-db-scan-test", validate_wire=True).register(sim)

    corpus_driver = ScienceCorpusDriver()
    http_driver = ScienceHttpDriver(
        http_get=http_get if http_get is not None else _make_fake_http([]),
        arxiv_delay_s=0.0,
    )
    corpus_driver.register_sim(sim)
    http_driver.register_sim(sim)
    FsDriver().register_sim(sim)

    if llm_handler is not None:
        sim.register_handler(LLMChat, llm_handler)

    sim.inject(SessionReady(restored=False))
    sim.run_until_idle()
    return sess, sim, corpus_driver


def _run_tool(sim: SimulationRuntime, name: str, args: dict[str, Any], call_id: str = "tc_1") -> ToolCall:
    tc = ToolCall(id=call_id, name=name, raw_args=json.dumps(args), parsed_args=dict(args))
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    return tc


# ---------------------------------------------------------------------------
# Unit tests: databases.py helpers & clients
# ---------------------------------------------------------------------------


def test_openalex_abstract_and_jats_cleaning() -> None:
    text = reconstruct_openalex_abstract({"world.": [1], "Hello": [0]})
    assert text == "Hello world."
    assert strip_jats_xml("<jats:title>Abstract</jats:title><jats:p>A &amp; B</jats:p>") == "A & B"


def test_conservative_dedup_with_numeral_veto() -> None:
    assert titles_match_conservatively("Llama 2: Open Foundation Models", "Llama 2 — Open Foundation Models")
    assert not titles_match_conservatively("Llama 2: Open Foundation Models", "Llama 3: Open Foundation Models")
    assert not titles_match_conservatively("Survey Part II", "Survey Part III")

    merged = dedupe_and_merge_candidates(
        [
            {
                "title": "Llama 2: Open Foundation Models",
                "doi": "",
                "abstract": "Short",
                "provider": "arxiv",
                "tags": ["db:arxiv"],
            },
            {
                "title": "Llama 3: Open Foundation Models",
                "doi": "",
                "abstract": "Different paper",
                "provider": "arxiv",
                "tags": ["db:arxiv"],
            },
            {
                "title": "Llama 2: Open Foundation Models",
                "doi": "10.1000/llama2",
                "abstract": "Much longer abstract from OpenAlex",
                "citations": 500,
                "provider": "openalex",
                "tags": ["db:openalex"],
            },
        ]
    )
    assert len(merged) == 2
    llama2 = next(m for m in merged if "2" in m["title"])
    assert llama2["doi"] == "10.1000/llama2"
    assert llama2["abstract"] == "Much longer abstract from OpenAlex"
    assert llama2["citations"] == 500
    assert set(llama2["tags"]) == {"db:arxiv", "db:openalex"}


def test_openalex_env_api_key_and_arxiv_year_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    fake_http = _make_fake_http(calls)

    monkeypatch.setenv("OPENALEX_API_KEY", "oa-secret-test-key")
    oa_recs, oa_meta = search_openalex(
        "exhaustive search",
        contact_email="researcher@example.edu",
        http_get=fake_http,
    )
    assert len(oa_recs) == 2
    assert oa_meta["api_key_used"] is True
    assert calls[0][1]["Authorization"] == "Bearer oa-secret-test-key"
    assert "mailto:researcher@example.edu" in calls[0][1]["User-Agent"]

    arx_recs, _ = search_arxiv("exhaustive search", year_from=2025, http_get=fake_http)
    assert len(arx_recs) == 1
    assert arx_recs[0]["arxiv_id"] == "2611.41869"


def test_lookup_doi_crossref_and_datacite_fallback() -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    fake_http = _make_fake_http(calls)

    rec1, meta1 = lookup_doi("10.18653/2026.emnlp-main.1681", contact_email="a@b.org", http_get=fake_http)
    assert rec1 is not None
    assert meta1["provider"] == "crossref"
    assert rec1["venue"] == "Proceedings of EMNLP 2026"
    assert rec1["abstract"] == "Orchestrators cause most errors."
    assert rec1["reference_count"] == 2

    rec2, meta2 = lookup_doi("10.48550/arXiv.2611.41869", http_get=fake_http)
    assert rec2 is not None
    assert meta2["provider"] == "datacite"
    assert rec2["arxiv_id"] == "2611.41869"


def test_snowball_openalex_backward_and_forward() -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    recs, meta = snowball_openalex(
        [{"id": "src_01", "doi": "10.48550/arXiv.2611.41869", "title": "MExAS: Measuring Exhaustive Agentic Search"}],
        direction="both",
        http_get=_make_fake_http(calls),
    )
    assert meta["seeds_resolved"] == 1
    titles = {r["title"] for r in recs}
    assert "Follow-up Paper Citing MExAS" in titles
    assert "Foundational Exhaustive Search Paper" in titles


# ---------------------------------------------------------------------------
# Integration tests: search_databases, search_doi, scan_abstracts, /config
# ---------------------------------------------------------------------------


def test_search_databases_ingests_unverified_and_supports_snowballing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    calls: list[tuple[str, dict[str, str]]] = []
    sess, sim, _ = _build_test_session(tmp_path, http_get=_make_fake_http(calls))

    tc = _run_tool(
        sim,
        "search_databases",
        {
            "query": "exhaustive agentic search",
            "sources": ["openalex", "arxiv"],
            "year_from": 2025,
            "tags": ["harvest_1"],
        },
        call_id="tc_search_1",
    )
    assert not tc.error
    assert "+2 new unverified source(s)" in (tc.result or "")
    assert "OPENALEX_API_KEY" in (tc.result or "")  # keyless hint shown

    durable = workbench_state(sess.state)
    rt = workbench_runtime(sess.state)
    assert len(durable.sources) == 2
    for sid, src in durable.sources.items():
        assert src["verification_status"] == "unverified"
        assert src["access_tier"] == "abstract_only"
        assert "harvest_1" in src["tags"]
        assert rt.ref_texts[ref_abstract_buffer_id(sid)]

    # Commit src_01 as verified in CAS, re-run search_databases returning src_01, and assert verified is preserved!
    sess.state.io.submit(
        CorpusCasMutateRequest(
            state_root=str(tmp_path / "state_root"),
            project_name="proj-scan",
            corpus_key=durable.corpus_key,
            op="panel_mutation",
            payload={"action": "cycle_status", "target_ids": ["src_01"]},
        )
    )
    sim.run_until_idle()
    tc_reingest = _run_tool(
        sim,
        "search_databases",
        {
            "query": "exhaustive agentic search",
            "sources": ["openalex"],
            "tags": ["second_pass"],
        },
        call_id="tc_reingest",
    )
    assert not tc_reingest.error
    assert "+0 new unverified source(s)" in (tc_reingest.result or "")
    assert durable.sources["src_01"]["verification_status"] == "verified"
    assert "second_pass" in durable.sources["src_01"]["tags"]

    tc2 = _run_tool(
        sim,
        "search_databases",
        {
            "snowball_from": ["src_01"],
            "snowball_direction": "both",
            "tags": ["snowball_round"],
        },
        call_id="tc_snowball",
    )
    assert not tc2.error
    assert "+2 new unverified source(s)" in (tc2.result or "")
    assert len(durable.sources) == 4
    assert durable.sources["src_01"]["verification_status"] == "verified"


def test_search_doi_tool_crossref_and_datacite(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    sess, sim, _ = _build_test_session(tmp_path, http_get=_make_fake_http(calls))

    tc = _run_tool(
        sim,
        "search_doi",
        {"doi": "10.48550/arXiv.2611.41869", "tags": ["doi_hit"]},
        call_id="tc_doi_1",
    )
    assert not tc.error
    assert "Provider: datacite" in (tc.result or "")
    durable = workbench_state(sess.state)
    assert len(durable.sources) == 1
    src = durable.sources["src_01"]
    assert src["verification_status"] == "unverified"
    assert src["access_tier"] == "abstract_only"
    assert "doi_hit" in src["tags"]


def test_scan_abstracts_excludes_profile_arg_and_normalizes_schemas() -> None:
    params = inspect.signature(ScanAbstracts.call).parameters
    assert "profile" not in params
    assert "plan_id" in params

    s1 = normalize_scan_schema(
        {"relevant": "bool", "models": "list[str]", "category": ["empirical", "survey"], "reason": "str: brief"}
    )
    assert s1["type"] == "object"
    assert s1["additionalProperties"] is False
    assert set(s1["required"]) == {"relevant", "models", "category", "reason"}
    assert s1["properties"]["category"] == {"type": "string", "enum": ["empirical", "survey"]}
    assert s1["properties"]["reason"] == {"type": "string", "description": "brief"}

    s2 = normalize_scan_schema(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "score": {"type": "number"}},
        }
    )
    assert s2["additionalProperties"] is False
    assert set(s2["required"]) == {"ok", "score"}


def test_scan_abstracts_two_phase_plan_and_one_abstract_per_call_execution(tmp_path: Path) -> None:
    llm_calls: list[LLMChat] = []
    fail_once_done = {"done": False}

    def _fake_llm_handler(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        llm_calls.append(req)
        user_content = str(req.messages[-1]["content"])
        m = re.search(r"Source ID:\s*(src_\d+)", user_content)
        sid = m.group(1) if m else "unknown"
        # Verify strictly 1 abstract per call (only one "Source ID:" marker!)
        assert user_content.count("Source ID:") == 1
        assert list(req.tools) == []
        assert req.call_kind == "aux"
        assert isinstance(req.response_format, dict)
        assert req.response_format.get("type") == "json_schema"

        # Simulate one malformed JSON error on first attempt for src_02 to test single retry.
        if sid == "src_02" and not fail_once_done["done"]:
            fail_once_done["done"] = True
            return {"content": "not valid json at all"}

        is_rel = sid in {"src_01", "src_02"}
        return {
            "content": json.dumps(
                {
                    "relevant": is_rel,
                    "models": ["GPT-6.1-Sol"] if sid == "src_01" else [],
                    "note": f"Evaluated {sid}",
                }
            ),
            "usage": {"input_tokens": 200, "output_tokens": 40},
        }

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_fake_llm_handler)

    # Register 4 sources: 3 with abstracts (2 matching tag/year, 1 excluded), 1 without abstract.
    _run_tool(
        sim,
        "register_source",
        {
            "title": "MExAS Paper",
            "year": 2026,
            "citations": 50,
            "abstract": "Evaluates GPT-6.1-Sol and Claude Opus 5.5 on exhaustive search.",
            "tags": ["harvest"],
        },
        call_id="r1",
    )
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Orchestrator Blame Paper",
            "year": 2026,
            "citations": 15,
            "abstract": "Localizes citation mistakes in multi-agent deep research.",
            "tags": ["harvest"],
        },
        call_id="r2",
    )
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Old 2022 Paper",
            "year": 2022,
            "citations": 100,
            "abstract": "An older paper outside year_from=2025.",
            "tags": ["harvest"],
        },
        call_id="r3",
    )
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Missing Abstract 2026 Paper",
            "year": 2026,
            "tags": ["harvest"],
        },
        call_id="r4",
    )
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Unrelated 2026 Paper",
            "year": 2026,
            "citations": 5,
            "abstract": "Cooking recipes with sourdough starter.",
            "tags": ["harvest"],
        },
        call_id="r5",
    )

    # Phase 1: Dry-run plan (must make 0 LLM calls!).
    tc_plan = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "Identify 2026 papers about deep research agents and list frontier models evaluated.",
            "schema": {"relevant": "bool", "models": "list[str]", "note": "str"},
            "tags": ["harvest"],
            "year_from": 2025,
            "filter_field": "relevant",
            "tag_matches": "shortlist_v1",
        },
        call_id="tc_plan",
    )
    assert not tc_plan.error
    assert len(llm_calls) == 0
    plan_out = tc_plan.result or ""
    assert "DRY RUN — 0 LLM calls executed" in plan_out
    assert "3 scannable abstract(s)" in plan_out
    assert "Skipped (no abstract): 1" in plan_out
    assert "budget / fast tier" in plan_out
    assert "WARNING: science_workbench.profiles.scanner is unset" in plan_out

    m_pid = re.search(r"plan_id=(scanplan_[0-9a-f]+)", plan_out)
    assert m_pid is not None
    plan_id = m_pid.group(1)

    m_buf = re.search(r"scratch buffer (buf_[0-9a-zA-Z_]+)", plan_out)
    assert m_buf is not None
    plan_buf_text = sess.state.buffer_manager.resolve_for_read(sess.state, m_buf.group(1)).text
    assert "[src_01]" in plan_buf_text
    assert "[src_02]" in plan_buf_text
    assert "[src_05]" in plan_buf_text
    assert "[src_03]" not in plan_buf_text  # excluded by year_from=2025
    assert "## Skipped (No Abstract)" in plan_buf_text and "[src_04]" in plan_buf_text

    # Configure scanner profile in runtime config (as /config does) and execute Phase 2.
    rt = workbench_runtime(sess.state)
    rt.config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=2),
    )

    tc_exec = _run_tool(
        sim,
        "scan_abstracts",
        {"plan_id": plan_id},
        call_id="tc_exec",
    )
    assert not tc_exec.error
    # 3 papers + 1 retry on src_02 = 4 isolated LLM calls
    assert len(llm_calls) == 4
    exec_out = tc_exec.result or ""
    assert "3/3 succeeded, 0 failed, 1 skipped (no abstract)" in exec_out
    assert "Matches (relevant=true): 2/3" in exec_out
    assert "Auto-tagged 2 matched source(s) with 'shortlist_v1'" in exec_out

    # Verify CAS auto-tagging applied ONLY to matched sources (src_01, src_02).
    durable = workbench_state(sess.state)
    assert "shortlist_v1" in durable.sources["src_01"]["tags"]
    assert "shortlist_v1" in durable.sources["src_02"]["tags"]
    assert "shortlist_v1" not in durable.sources["src_05"]["tags"]

    # Verify results scratch buffer contains full JSON & table.
    m_res_buf = re.search(r"scratch buffer (buf_[0-9a-zA-Z_]+)", exec_out)
    assert m_res_buf is not None
    res_buf_text = sess.state.buffer_manager.resolve_for_read(sess.state, m_res_buf.group(1)).text
    assert "GPT-6.1-Sol" in res_buf_text
    assert "## Full Structured JSON" in res_buf_text


def test_config_and_settings_exclude_api_key_and_expose_scanner_profile(tmp_path: Path) -> None:
    state_root = tmp_path / "sr"
    cfg, _path, created, warn = materialize_and_load_config(state_root)
    assert created is True
    assert warn == ""
    assert cfg.profiles.scanner == ""
    assert cfg.databases.contact_email == ""
    assert cfg.limits.max_concurrent_scanners == 16
    assert not hasattr(cfg.limits, "max_scan_sources")

    # Legacy max_scan_sources in existing config.yaml is ignored gracefully.
    legacy = ScienceWorkbenchConfig.from_dict({"limits": {"max_concurrent_scanners": 12, "max_scan_sources": 50}})
    assert legacy.limits.max_concurrent_scanners == 12

    updated = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="fast-mini"),
        databases=ScienceDatabasesConfig(contact_email="lab@gtri.gatech.edu"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=8),
    )
    save_config(updated, state_root)
    reloaded, _, _, _ = materialize_and_load_config(state_root)
    assert reloaded.profiles.scanner == "fast-mini"
    assert reloaded.databases.contact_email == "lab@gtri.gatech.edu"
    assert reloaded.limits.max_concurrent_scanners == 8

    # Check /config setting provider keys (no api key setting and no artificial max_scan_sources cap).
    providers = science_settings()
    sess, _sim, _ = _build_test_session(tmp_path)
    from agent_zoo.features.settings import SettingsContext

    ctx = SettingsContext(state=sess.state, config=sess.state.config)
    setting_keys = [s.key for s in providers[0].build(ctx)]
    assert "science_workbench.profiles.scanner" in setting_keys
    assert "science_workbench.databases.contact_email" in setting_keys
    assert "science_workbench.limits.max_concurrent_scanners" in setting_keys
    assert "science_workbench.limits.max_scan_sources" not in setting_keys
    assert not any("api_key" in k for k in setting_keys)


# ---------------------------------------------------------------------------
# Hardening regression tests (C1, C2, M1, M4, M5, M6, M7, m1, m3, m5)
# ---------------------------------------------------------------------------


def test_c2_redirect_strips_authorization_and_read_bounded_and_xml_entity_guard() -> None:
    import io
    import urllib.request

    handler = _SafeRedirectHandler()
    orig_req = urllib.request.Request(
        "https://api.openalex.org/works",
        headers={"Authorization": "Bearer super-secret", "User-Agent": "test"},
    )
    # Cross-origin redirect MUST strip Authorization.
    redir_cross = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.example.com/steal")
    assert redir_cross is not None
    assert not any(k.lower() == "authorization" for k in redir_cross.headers)
    assert not any(k.lower() == "authorization" for k in redir_cross.unredirected_hdrs)

    # Same-origin redirect keeps Authorization.
    redir_same = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://api.openalex.org/works?page=2")
    assert redir_same is not None
    assert any(k.lower() == "authorization" for k in (*redir_same.headers, *redir_same.unredirected_hdrs))

    # Oversized body rejected by _read_bounded.
    with pytest.raises(ValueError, match="safety limit"):
        _read_bounded(io.BytesIO(b"x" * 20), max_bytes=10)

    # arXiv XML DOCTYPE / ENTITY rejected cleanly as warning.
    def _evil_xml(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        return 200, b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><feed/>', {}

    recs, meta = search_arxiv("test", http_get=_evil_xml)
    assert recs == []
    assert any("DOCTYPE/ENTITY" in w for w in meta["warnings"])


def test_m1_partial_provider_transport_error_preserves_other_hits_and_datacite_fallback() -> None:
    def _flaky_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        if "export.arxiv.org" in url:
            raise TimeoutError("arXiv timed out")
        if "api.crossref.org" in url:
            raise TimeoutError("Crossref timed out")
        return _make_fake_http([])(url, headers, timeout)

    merged, meta = run_database_search(
        queries=["exhaustive search"],
        sources=["openalex", "arxiv"],
        http_get=_flaky_http,
        arxiv_delay_s=0.0,
    )
    # OpenAlex hits preserved despite arXiv timeout!
    assert len(merged) == 2
    assert any("arXiv request error" in w for w in meta["warnings"])

    # Crossref timeout still falls back to DataCite!
    rec, doi_meta = lookup_doi("10.48550/arXiv.2611.41869", http_get=_flaky_http)
    assert rec is not None
    assert doi_meta["provider"] == "datacite"


def test_m7_non_ascii_titles_and_freeform_notes_arxiv_do_not_false_merge(tmp_path: Path) -> None:
    assert not titles_match_conservatively("α-divergence in RL", "β-divergence in RL")
    assert not titles_match_conservatively("λ-Calculus Semantics", "π-Calculus Semantics")
    assert titles_match_conservatively("α-divergence in RL", "α—divergence in RL")

    calls: list[tuple[str, dict[str, str]]] = []
    sess, sim, _ = _build_test_session(tmp_path, http_get=_make_fake_http(calls))
    # User registers an unrelated paper whose free-form notes mention MExAS's arXiv ID.
    _run_tool(
        sim,
        "register_source",
        {
            "title": "My Unrelated Paper",
            "year": 2026,
            "notes": "Compare against arXiv:2611.41869 in Section 5.",
        },
        call_id="r_note",
    )
    tc = _run_tool(sim, "search_doi", {"doi": "10.48550/arXiv.2611.41869"}, call_id="d_mexas")
    assert not tc.error
    assert "+1 new unverified source(s)" in (tc.result or "")
    assert len(workbench_state(sess.state).sources) == 2


def test_m4_strict_recursive_schema_and_rejects_string_false_match(tmp_path: Path) -> None:
    schema = normalize_scan_schema(
        {
            "relevant": "bool",
            "confidence": "int?",
            "tier": [1, 2, 3],
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        }
    )
    assert schema["properties"]["claims"]["items"]["additionalProperties"] is False
    assert schema["properties"]["claims"]["items"]["required"] == ["text"]
    assert schema["properties"]["tier"] == {"type": "integer", "enum": [1, 2, 3]}
    assert schema["properties"]["confidence"] == {"anyOf": [{"type": "integer"}, {"type": "null"}]}

    # Validation rejects string "false" for boolean field (preventing bool("false") == True bug!).
    ok_bad, err_bad = _validate_parsed_scan_output(
        {"relevant": "false", "confidence": None, "tier": 1, "claims": []},
        schema,
    )
    assert not ok_bad
    assert "boolean" in err_bad

    # Validation rejects unknown extra keys and bool-as-int.
    ok_extra, _ = _validate_parsed_scan_output(
        {"relevant": True, "confidence": True, "tier": 1, "claims": []},
        schema,
    )
    assert not ok_extra

    ok_good, _ = _validate_parsed_scan_output(
        {"relevant": False, "confidence": None, "tier": 2, "claims": [{"text": "claim 1"}]},
        schema,
    )
    assert ok_good


def test_c1_m5_m6_scan_abstracts_interrupted_conflicting_args_and_circuit_breaker(tmp_path: Path) -> None:
    pending_llm_ops: list[Any] = []

    def _pend_llm(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        pending_llm_ops.append(op_id)
        return SimPending

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_pend_llm)
    for i in range(1, 5):
        _run_tool(
            sim,
            "register_source",
            {"title": f"Paper {i}", "year": 2026, "abstract": f"Abstract body {i}.", "tags": ["t"]},
            call_id=f"reg_{i}",
        )

    tp = _run_tool(sim, "scan_abstracts", {"prompt": "Check", "tags": ["t"]}, call_id="plan_1")
    assert not tp.error
    plan_id = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp.result or "").group(1)

    # M5: Passing conflicting plan-phase args alongside plan_id must error explicitly.
    tc_conflict = _run_tool(
        sim,
        "scan_abstracts",
        {"plan_id": plan_id, "prompt": "Different prompt", "limit": 1},
        call_id="exec_conflict",
    )
    assert tc_conflict.error
    assert "Do not pass plan-phase parameter(s)" in (tc_conflict.result or "")

    # C1: Interrupting a NON-last concurrent in-flight LLM op must complete tc cleanly (no deadlock!).
    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=3),
    )
    tc_int = ToolCall(
        id="exec_int",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc_int))
    sim.run_until_idle()
    assert len(pending_llm_ops) == 3
    # Interrupt the SECOND op (not waiting_op which is the first!).
    sim.inject(IoInterrupted(op_id=pending_llm_ops[1], reason="user_cancel"))
    sim.run_until_idle()
    assert tc_int.result is not None
    assert tc_int.error is True
    assert "interrupted" in tc_int.result
    assert workbench_runtime(sess.state).scan_runs == {}

    # m5: Circuit breaker stops remaining calls after 4 consecutive failures with 0 successes.
    fail_calls = {"n": 0}

    def _always_fail(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        fail_calls["n"] += 1
        sim.inject(IoFailed(op_id=op_id, error="HTTP 400: unsupported response_format"))
        return SimPending

    sim.register_handler(LLMChat, _always_fail)
    # Add 2 more papers (total 6) and build new plan.
    for i in range(5, 7):
        _run_tool(
            sim,
            "register_source",
            {"title": f"Paper {i}", "year": 2026, "abstract": f"Abstract body {i}.", "tags": ["t"]},
            call_id=f"reg_{i}",
        )
    tp2 = _run_tool(sim, "scan_abstracts", {"prompt": "Check all", "tags": ["t"]}, call_id="plan_2")
    pid2 = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp2.result or "").group(1)
    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=1),
    )
    tc_cb = _run_tool(sim, "scan_abstracts", {"plan_id": pid2}, call_id="exec_cb")
    assert tc_cb.error is True
    assert "circuit breaker" in (tc_cb.result or "").lower()
    assert fail_calls["n"] == 4  # Stopped well before 6*2=12 calls!


def test_m1_m3_empty_model_profile_and_arxiv_query_error_entry(tmp_path: Path) -> None:
    assert _build_arxiv_search_query('(alpha OR beta) NOT gamma') == "( all:alpha OR all:beta ) ANDNOT all:gamma"
    assert _build_arxiv_search_query("All: A Survey") == "all:All AND all:A AND all:Survey"

    def _err_atom(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        return (
            200,
            b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
            b"<entry><title>Error</title><summary>Malformed query syntax</summary></entry></feed>",
            {},
        )

    recs, meta = search_arxiv("bad", http_get=_err_atom)
    assert recs == []
    assert any("Malformed query syntax" in w for w in meta["warnings"])

    sess, _sim, _ = _build_test_session(tmp_path)
    # Agent profile with empty llm resolves to default model or None (never the raw agent profile name).
    sess.state.config["profiles"] = {"inherit-profile": {"llm": ""}}
    resolved_key = _resolve_scanner_model_key(sess.state, "inherit-profile")
    assert resolved_key in {None, "cheap-scanner"}


def test_schema_accepts_json_encoded_string_and_rejects_bad_json() -> None:
    schema = normalize_scan_schema('{"uses_frontier": "bool", "models": "list[str]", "note": "str"}')
    assert schema["properties"]["uses_frontier"] == {"type": "boolean"}
    assert schema["properties"]["models"] == {"type": "array", "items": {"type": "string"}}
    assert normalize_scan_schema("   ")["properties"]["relevant"] == {"type": "boolean"}
    with pytest.raises(ValueError, match="Invalid JSON"):
        normalize_scan_schema("{not valid json")


def test_search_databases_detaches_on_deadline_and_delivers_interrupt_on_completion(tmp_path: Path) -> None:
    from science_workbench_lib.corpus_driver import DatabaseSearchMutateRequest

    held_ops: list[tuple[Any, DatabaseSearchMutateRequest]] = []
    real_http_driver = ScienceHttpDriver(http_get=_make_fake_http([]), arxiv_delay_s=0.0)

    sess, sim, _ = _build_test_session(tmp_path)

    def _hold_db(op_id: Any, req: DatabaseSearchMutateRequest, sim: SimulationRuntime) -> Any:
        held_ops.append((op_id, req))
        return SimPending

    sim.register_handler(DatabaseSearchMutateRequest, _hold_db)

    tc = ToolCall(
        id="tc_db_detach",
        name="search_databases",
        raw_args=json.dumps({"query": "exhaustive agentic search", "sources": ["openalex"]}),
        parsed_args={"query": "exhaustive agentic search", "sources": ["openalex"]},
    )
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    assert len(held_ops) == 1
    assert tc.result is None
    assert tc._owner is not None

    # Simulate ToolRunner batch deadline expiry -> MUST detach cleanly without cancelling!
    emitted: list[Any] = []
    cont = tc._owner.on_deadline(tc, sess.state, emitted.append)
    assert cont is True
    assert tc.error is False
    assert tc.waiting_op is None
    assert tc._owner is None
    assert "Running in background (auto-notifies on completion)" in (tc.result or "")
    assert "job=search_databases_1" in (tc.result or "")

    # Now complete the held IO op -> corpus hydrates & interrupt is queued!
    op_id, req = held_ops[0]
    val = real_http_driver.execute(req)
    sim.inject(IoCompleted(op_id=op_id, value=val))
    sim.run_until_idle()

    assert len(workbench_state(sess.state).sources) == 2
    delivered_texts = list(getattr(sess.state, "pending_interrupts", None) or ()) + [
        str(m.get("content") or "")
        for entry in sess.state.entries
        for m in entry.messages
    ]
    assert any("[search_databases completed | job=search_databases_1]" in msg for msg in delivered_texts)
    assert any("+2 new unverified source(s)" in msg for msg in delivered_texts)


def test_scan_abstracts_detaches_mid_run_on_deadline_and_delivers_tagged_interrupt(tmp_path: Path) -> None:
    held_llm: list[tuple[Any, LLMChat]] = []

    def _hold_llm(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        held_llm.append((op_id, req))
        return SimPending

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_hold_llm)
    for i in range(1, 4):
        _run_tool(
            sim,
            "register_source",
            {"title": f"Paper {i}", "year": 2026, "abstract": f"Abstract {i} about scaling.", "tags": ["pool"]},
            call_id=f"reg_d_{i}",
        )

    tp = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "Check relevance",
            "schema": '{"relevant": "bool", "note": "str"}',
            "tags": ["pool"],
            "filter_field": "relevant",
            "tag_matches": "bg_shortlist",
        },
        call_id="plan_bg",
    )
    assert not tp.error
    plan_id = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp.result or "").group(1)

    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=2),
    )

    tc = ToolCall(
        id="exec_bg",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc))
    sim.run_until_idle()
    # 2 in-flight, 1 queued
    assert len(held_llm) == 2
    assert tc.result is None

    # Complete 1st abstract before deadline
    op1, _ = held_llm[0]
    sim.inject(IoCompleted(op_id=op1, value={"content": json.dumps({"relevant": True, "note": "yes 1"})}))
    sim.run_until_idle()
    assert len(held_llm) == 3  # 3rd abstract popped from queue!

    # Now batch deadline fires mid-scan!
    emitted: list[Any] = []
    cont = tc._owner.on_deadline(tc, sess.state, emitted.append)
    assert cont is True
    assert tc.error is False
    assert tc.waiting_op is None
    assert tc._owner is None
    assert "Running in background (auto-notifies on completion)" in (tc.result or "")
    assert "Progress: 1/3 abstracts completed" in (tc.result or "")

    # Complete remaining 2 abstracts in the background -> CAS tagging runs & interrupt delivers!
    op2, _ = held_llm[1]
    op3, _ = held_llm[2]
    sim.inject(IoCompleted(op_id=op2, value={"content": json.dumps({"relevant": False, "note": "no 2"})}))
    sim.inject(IoCompleted(op_id=op3, value={"content": json.dumps({"relevant": True, "note": "yes 3"})}))
    sim.run_until_idle()

    durable = workbench_state(sess.state)
    assert "bg_shortlist" in durable.sources["src_01"]["tags"]
    assert "bg_shortlist" not in durable.sources["src_02"]["tags"]
    assert "bg_shortlist" in durable.sources["src_03"]["tags"]
    delivered_texts = list(getattr(sess.state, "pending_interrupts", None) or ()) + [
        str(m.get("content") or "")
        for entry in sess.state.entries
        for m in entry.messages
    ]
    assert any("[scan_abstracts completed | job=scan_abstracts_1" in msg for msg in delivered_texts)
    assert any("Auto-tagged 2 matched source(s) with 'bg_shortlist'" in msg for msg in delivered_texts)


def test_live_progress_buffer_rolling_updates_and_cancel_job_preserves_partial_results(tmp_path: Path) -> None:
    held_llm: list[tuple[Any, LLMChat]] = []

    def _hold_llm(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        held_llm.append((op_id, req))
        return SimPending

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_hold_llm)
    for i in range(1, 5):
        _run_tool(
            sim,
            "register_source",
            {"title": f"Rolling Paper {i}", "year": 2026, "abstract": f"Abstract {i} content.", "tags": ["roll"]},
            call_id=f"reg_roll_{i}",
        )

    tp = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "Check rolling",
            "schema": '{"relevant": "bool", "reason": "str"}',
            "tags": ["roll"],
            "filter_field": "relevant",
            "tag_matches": "should_not_apply_on_cancel",
        },
        call_id="plan_roll",
    )
    assert not tp.error
    plan_id = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp.result or "").group(1)

    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=2),
    )

    tc = ToolCall(
        id="exec_roll",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc, ts=100.0))
    sim.run_until_idle()
    assert len(held_llm) == 2

    # Detach on deadline -> progress buffer is created & returned!
    emitted: list[Any] = []
    assert tc._owner.on_deadline(tc, sess.state, emitted.append) is True
    m_buf = re.search(r"progress_buffer=(buf_[0-9a-f]+)", tc.result or "")
    assert m_buf is not None
    prog_buf_id = m_buf.group(1)
    assert "job=scan_abstracts_1" in (tc.result or "")

    bm = sess.state.buffer_manager
    initial_text = bm.get(prog_buf_id).text
    assert "status: running" in initial_text
    assert "progress: 0/4" in initial_text
    assert "## Currently In Flight (2)" in initial_text

    # Complete 1st abstract + fail 2nd once (triggers retry) -> live progress buffer updates immediately!
    op1, _ = held_llm[0]
    op2, _ = held_llm[1]
    sim.inject(IoCompleted(op_id=op1, value={"content": json.dumps({"relevant": True, "reason": "strong match"})}), delay=5.0)
    sim.inject(IoFailed(op_id=op2, error="HTTP 429 rate limit"), delay=6.0)
    sim.run_until_idle()

    mid_text = bm.get(prog_buf_id).text
    assert "progress: 1/4" in mid_text
    assert "succeeded=1" in mid_text
    assert "retries=1" in mid_text
    assert "matches (relevant=true): 1/1" in mid_text
    assert "rate:" in mid_text and "eta:" in mid_text
    assert "HTTP 429 rate limit" in mid_text
    assert "[src_01] (2026) [MATCH] Rolling Paper 1" in mid_text

    # Now cancel mid-run via cancel_job -> partial result preserved in BOTH progress buffer and partial results buffer!
    tc_cancel = _run_tool(sim, "scan_abstracts", {"cancel_job": "scan_abstracts_1"}, call_id="cancel_roll")
    assert not tc_cancel.error
    assert "Cancelled scan_abstracts_1" in (tc_cancel.result or "")
    assert "1/4 succeeded" in (tc_cancel.result or "")
    m_partial = re.search(r"Partial structured results saved in (buf_[0-9a-f]+)", tc_cancel.result or "")
    assert m_partial is not None
    partial_buf_id = m_partial.group(1)

    final_prog_text = bm.get(prog_buf_id).text
    assert "status: cancelled" in final_prog_text
    assert f"results_buffer: {partial_buf_id}" in final_prog_text

    partial_text = bm.get(partial_buf_id).text
    assert "strong match" in partial_text
    assert "Rolling Paper 1" in partial_text
    # Auto-tagging must be skipped on cancelled scan.
    assert "should_not_apply_on_cancel" not in workbench_state(sess.state).sources["src_01"]["tags"]
    assert workbench_runtime(sess.state).scan_runs == {}
    assert workbench_runtime(sess.state).background_status_active is False


def test_scan_abstracts_sort_by_group_by_and_distribution_breakdown(tmp_path: Path) -> None:
    canned = {
        "Low Score Paper": {"relevant": True, "relevance_score": 3, "category": "harness", "models": ["A"], "note": "ok"},
        "High Score Low Cites": {"relevant": True, "relevance_score": 5, "category": "search", "models": ["B"], "note": "great"},
        "High Score High Cites": {"relevant": True, "relevance_score": 5, "category": "search", "models": ["C"], "note": "best"},
        "Non Match High Score": {"relevant": False, "relevance_score": 4, "category": "other", "models": [], "note": "off-topic"},
    }

    def _llm(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        user_text = str(req.messages[-1].get("content") or "")
        for title, obj in canned.items():
            if title in user_text:
                return {"content": json.dumps(obj)}
        return {"content": json.dumps({"relevant": False, "relevance_score": 1, "category": "other", "models": [], "note": "x"})}

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_llm)
    papers = [
        ("Low Score Paper", 2026, 200),
        ("High Score Low Cites", 2026, 5),
        ("High Score High Cites", 2026, 120),
        ("Non Match High Score", 2025, 999),
    ]
    for i, (title, yr, cites) in enumerate(papers, 1):
        _run_tool(
            sim,
            "register_source",
            {"title": title, "year": yr, "citations": cites, "abstract": f"Abstract for {title}.", "tags": ["org"]},
            call_id=f"reg_org_{i}",
        )

    schema_str = '{"relevant": "bool", "relevance_score": "int", "category": ["search", "harness", "other"], "models": "list[str]", "note": "str"}'

    # Invalid sort_by (non-scalar array field) and unknown group_by must fail at plan time.
    bad_sort = _run_tool(
        sim,
        "scan_abstracts",
        {"prompt": "Classify", "schema": schema_str, "tags": ["org"], "sort_by": "models"},
        call_id="bad_sort",
    )
    assert bad_sort.error and "non-scalar" in (bad_sort.result or "")

    bad_group = _run_tool(
        sim,
        "scan_abstracts",
        {"prompt": "Classify", "schema": schema_str, "tags": ["org"], "group_by": "nonexistent"},
        call_id="bad_group",
    )
    assert bad_group.error and "Unknown group_by" in (bad_group.result or "")

    # Valid plan with default smart sort_by (-relevance_score -> -citations) and group_by="category".
    tp = _run_tool(
        sim,
        "scan_abstracts",
        {
            "prompt": "Classify",
            "schema": schema_str,
            "tags": ["org"],
            "filter_field": "relevant",
            "group_by": "category",
        },
        call_id="plan_org",
    )
    assert not tp.error
    assert "sort_by=-relevance_score, group_by=category" in (tp.result or "")
    plan_id = re.search(r"plan_id=(scanplan_[0-9a-f]+)", tp.result or "").group(1)

    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=4),
    )
    te = _run_tool(sim, "scan_abstracts", {"plan_id": plan_id}, call_id="exec_org")
    assert not te.error
    out = te.result or ""
    assert "Organized by: sort_by=-relevance_score, group_by=category" in out
    assert "- Breakdown:" in out
    assert "category: search (2), harness (1), other (1)" in out
    assert "relevance_score: 5 (2), 4 (1), 3 (1)" in out

    # Inline top preview MUST rank matches by score desc, then citations desc (src_03 before src_02 before src_01 before src_04).
    pos_3 = out.index("[src_03]")
    pos_2 = out.index("[src_02]")
    pos_1 = out.index("[src_01]")
    pos_4 = out.index("[src_04]")
    assert pos_3 < pos_2 < pos_1 < pos_4

    # Results scratch buffer must contain ## Summary Breakdown and grouped ### subsections!
    m_buf = re.search(r"scratch buffer (buf_[0-9a-f]+)", out)
    assert m_buf is not None
    buf_text = sess.state.buffer_manager.get(m_buf.group(1)).text
    assert "## Summary Breakdown" in buf_text
    assert "## Results by category" in buf_text
    assert "### search (2; 2 matched)" in buf_text
    assert "### harness (1; 1 matched)" in buf_text
    assert "### other (1; 0 matched)" in buf_text
    # Within ### search, High Score High Cites (src_03, 120 cites) must appear before High Score Low Cites (src_02, 5 cites).
    assert buf_text.index("| [src_03] |") < buf_text.index("| [src_02] |")


def test_review_c1_m5_m6_list_type_validation_nan_safety_and_md_sanitization() -> None:
    from science_workbench_lib.scanner import (
        _compute_scan_breakdown,
        _format_scan_results_buffer,
        _sort_scan_results,
    )

    schema = {
        "type": "object",
        "properties": {
            "tag": {"type": ["string", "null"]},
            "score": {"type": "number"},
        },
        "required": ["tag", "score"],
        "additionalProperties": False,
    }
    # C1: list-typed schema rejects list/dict values instead of passing them into dict keys.
    ok_list, _ = _validate_parsed_scan_output({"tag": ["unhashable"], "score": 5}, schema)
    assert not ok_list
    ok_str, _ = _validate_parsed_scan_output({"tag": "ok", "score": 5}, schema)
    assert ok_str
    ok_null, _ = _validate_parsed_scan_output({"tag": None, "score": 5}, schema)
    assert ok_null

    # M5: NaN / Infinity rejected by number validator.
    ok_nan, _ = _validate_parsed_scan_output({"tag": "x", "score": float("nan")}, schema)
    assert not ok_nan
    ok_inf, _ = _validate_parsed_scan_output({"tag": "x", "score": float("inf")}, schema)
    assert not ok_inf

    # Defensive safety: even if untrusted/legacy dicts hold list/NaN/newlines, sorting/breakdown/grouping never crash or inject headings.
    tricky = [
        {"source_id": "src_01", "title": "A", "year": 2026, "citations": 10, "data": {"tag": "Cat A\n## Fake Heading\n```", "score": float("nan")}},
        {"source_id": "src_02", "title": "B", "year": None, "citations": 5, "data": {"tag": ["x"], "score": 4.0}},
        {"source_id": "src_03", "title": "C", "year": 2025, "citations": 1, "data": {"tag": None, "score": 5.0}},
    ]
    sorted_items = _sort_scan_results(tricky, filter_field="", sort_by="-score", json_schema=schema)
    assert [it["source_id"] for it in sorted_items] == ["src_03", "src_02", "src_01"]  # NaN sorts last!
    bd = _compute_scan_breakdown(sorted_items, json_schema=schema, group_by="tag")
    assert bd
    buf = _format_scan_results_buffer(
        plan_id="scanplan_test",
        prompt="p",
        scanner_profile="m",
        json_schema=schema,
        results=sorted_items,
        errors=[],
        skipped_no_abstract=[],
        removed_ids=[],
        filter_field="",
        tagged_ids=[],
        tag_matches="",
        sort_by="-score",
        group_by="tag",
        breakdowns=bd,
    )
    assert "\n## Fake Heading" not in buf
    assert "### Cat A ## Fake Heading '''" in buf
    # group_by="year" omits redundant Year column and sorts (unset) last!
    buf_yr = _format_scan_results_buffer(
        plan_id="scanplan_test",
        prompt="p",
        scanner_profile="m",
        json_schema=schema,
        results=sorted_items,
        errors=[],
        skipped_no_abstract=[],
        removed_ids=[],
        filter_field="",
        tagged_ids=[],
        tag_matches="",
        sort_by="-score",
        group_by="year",
    )
    assert "| Source | Cites | Title |" in buf_yr
    assert buf_yr.index("### 2026") < buf_yr.index("### 2025") < buf_yr.index("### (unset)")


def test_review_c2_c3_m7_m8_detached_sync_tag_cancel_iolost_and_shutdown(tmp_path: Path) -> None:
    from agent_utils.core.events import IoLost
    from science_workbench_lib.corpus_driver import CorpusCasSyncRequest

    held_sync: list[tuple[Any, CorpusCasSyncRequest]] = []
    held_tag: list[tuple[Any, CorpusCasMutateRequest]] = []
    real_corpus = ScienceCorpusDriver()

    def _llm_ok(op_id: Any, req: LLMChat, sim: SimulationRuntime) -> Any:
        return {"content": json.dumps({"relevant": True, "relevance_score": 5, "reason": "match"})}

    sess, sim, _ = _build_test_session(tmp_path, llm_handler=_llm_ok)
    _run_tool(
        sim,
        "register_source",
        {"title": "Paper 1", "year": 2026, "abstract": "Good abstract.", "tags": ["s"]},
        call_id="r_c2",
    )

    # C2: Detach during plan-phase sync_op -> completing sync_op MUST clear background_status_active and update progress buffer!
    def _hold_sync(op_id: Any, req: CorpusCasSyncRequest, sim: SimulationRuntime) -> Any:
        held_sync.append((op_id, req))
        return SimPending

    sim.register_handler(CorpusCasSyncRequest, _hold_sync)
    tc_plan = ToolCall(
        id="tc_sync_detach",
        name="scan_abstracts",
        raw_args=json.dumps({"prompt": "Check", "tags": ["s"], "tag_matches": "shortlist"}),
        parsed_args={"prompt": "Check", "tags": ["s"], "tag_matches": "shortlist"},
    )
    sim.inject(RunToolCall(tc_plan))
    sim.run_until_idle()
    assert len(held_sync) == 1
    assert tc_plan._owner.on_deadline(tc_plan, sess.state, lambda _e: None) is True
    m_prog = re.search(r"progress_buffer=(buf_[0-9a-f]+)", tc_plan.result or "")
    assert m_prog is not None
    prog_id = m_prog.group(1)
    assert sess.state.buffer_manager.get(prog_id).readonly is True
    assert workbench_runtime(sess.state).background_status_active is True

    # Complete sync_op -> plan finishes, progress buffer moves to completed, status clears!
    op_s, req_s = held_sync.pop(0)
    sim.inject(IoCompleted(op_id=op_s, value=real_corpus.execute(req_s)))
    sim.run_until_idle()
    assert workbench_runtime(sess.state).background_status_active is False
    assert "status: completed" in sess.state.buffer_manager.get(prog_id).text

    # Restore normal sync handler and hold batch_tag_sources!
    sim.register_handler(CorpusCasSyncRequest, lambda op_id, req, sim: real_corpus.execute(req))
    plan_id = next(iter(workbench_state(sess.state).scan_plans.keys()))

    def _hold_tag(op_id: Any, req: CorpusCasMutateRequest, sim: SimulationRuntime) -> Any:
        if req.op == "batch_tag_sources":
            held_tag.append((op_id, req))
            return SimPending
        return real_corpus.execute(req)

    sim.register_handler(CorpusCasMutateRequest, _hold_tag)
    workbench_runtime(sess.state).config = ScienceWorkbenchConfig(
        profiles=ScienceProfilesConfig(scanner="cheap-scanner"),
        limits=ScienceLimitsConfig(max_concurrent_scanners=2),
    )

    # M8: cancel_job rejects conflicting args!
    tc_bad_cancel = _run_tool(
        sim,
        "scan_abstracts",
        {"cancel_job": "all", "plan_id": plan_id},
        call_id="bad_cancel",
    )
    assert tc_bad_cancel.error and "Do not pass other parameter" in (tc_bad_cancel.result or "")

    # C3: Execute plan -> reaches batch_tag_sources -> detach on deadline -> cancel_job during tag_op MUST preserve all completed results!
    tc_exec = ToolCall(
        id="tc_tag_cancel",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc_exec))
    sim.run_until_idle()
    assert len(held_tag) == 1
    assert tc_exec._owner.on_deadline(tc_exec, sess.state, lambda _e: None) is True
    tag_job_id = re.search(r"job=(scan_abstracts_\d+)", tc_exec.result or "").group(1)

    tc_c = _run_tool(sim, "scan_abstracts", {"cancel_job": tag_job_id}, call_id="cancel_during_tag")
    assert not tc_c.error
    assert "1/1 succeeded" in (tc_c.result or "")
    m_saved = re.search(r"Completed structured results preserved in (buf_[0-9a-f]+)", tc_c.result or "")
    assert m_saved is not None
    assert "Paper 1" in sess.state.buffer_manager.get(m_saved.group(1)).text
    assert workbench_runtime(sess.state).background_status_active is False

    # C3: Execute plan again -> detach during tag_op -> IoLost on tag_op preserves completed results via _complete_scan_output!
    held_tag.clear()
    tc_exec2 = ToolCall(
        id="tc_tag_lost",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc_exec2))
    sim.run_until_idle()
    assert len(held_tag) == 1
    assert tc_exec2._owner.on_deadline(tc_exec2, sess.state, lambda _e: None) is True
    op_tag2, _ = held_tag.pop(0)
    sim.inject(IoLost(op_id=op_tag2))
    sim.run_until_idle()
    delivered = [str(m.get("content") or "") for e in sess.state.entries for m in e.messages]
    assert any("Completed scan_abstracts" in txt and "Corpus tagging interrupted" in txt for txt in delivered)

    # M7: ShutdownRequested updates active durable progress buffer to status: interrupted!
    held_tag.clear()
    tc_exec3 = ToolCall(
        id="tc_tag_shutdown",
        name="scan_abstracts",
        raw_args=json.dumps({"plan_id": plan_id}),
        parsed_args={"plan_id": plan_id},
    )
    sim.inject(RunToolCall(tc_exec3))
    sim.run_until_idle()
    assert tc_exec3._owner.on_deadline(tc_exec3, sess.state, lambda _e: None) is True
    prog_id3 = re.search(r"progress_buffer=(buf_[0-9a-f]+)", tc_exec3.result or "").group(1)
    sim.inject(ShutdownRequested())
    sim.run_until_idle()
    assert "status: interrupted" in sess.state.buffer_manager.get(prog_id3).text
    assert workbench_runtime(sess.state).background_status_active is False


def test_review_m4_set_status_does_not_clobber_active_foreground_llm(tmp_path: Path) -> None:
    from agent_zoo.events import SetStatus
    from science_workbench_lib.scanner import _sync_science_background_status

    sess, _sim, _ = _build_test_session(tmp_path)
    rt = workbench_runtime(sess.state)
    rt.scan_runs["r1"] = {
        "detached": True,
        "results": {},
        "errors": {},
        "in_flight": {"op1": "src_01"},
        "ordered_ids": ["src_01"],
        "planned_count": 1,
    }
    # When active_llm is set (main agent is thinking), _sync_science_background_status MUST NOT emit SetStatus!
    sess.state.active_llm = object()
    emitted: list[Any] = []
    _sync_science_background_status(sess.state, emitted.append)
    assert not any(isinstance(e, SetStatus) for e in emitted)

    # Once foreground work finishes, detached background job shows cyan status bar cleanly.
    sess.state.active_llm = None
    _sync_science_background_status(sess.state, emitted.append)
    assert any(isinstance(e, SetStatus) and e.active and "scan_abstracts: 0/1" in e.label for e in emitted)

    # When detached job clears while foreground work IS active, it MUST NOT blank the foreground spinner!
    rt.scan_runs.clear()
    sess.state.active_llm = object()
    emitted.clear()
    _sync_science_background_status(sess.state, emitted.append)
    assert not any(isinstance(e, SetStatus) for e in emitted)


def test_corpus_guided_reranking_abstract_rocchio_citation_overlap_and_explicit_sort(tmp_path: Path) -> None:
    from science_workbench_lib.databases import score_and_rerank_candidates

    # Pure unit check: two candidates with equally generic titles, distinguishable ONLY via abstracts + citation overlap!
    positives = [
        {
            "id": "src_pos_1",
            "title": "Study One",
            "abstract": "We study exhaustive agentic search and citation verification over scientific literature corpora using bibliographic coupling.",
            "openalex_id": "W100",
        },
        {
            "id": "src_pos_2",
            "title": "Study Two",
            "abstract": "Systematic literature screening with single-abstract classifiers improves recall and prevents citation fabrication.",
            "openalex_id": "W200",
        },
    ]
    negatives = [
        {
            "id": "src_neg_1",
            "title": "Robotics Manipulation",
            "abstract": "Dexterous robotic grasping and torque control for warehouse bin picking.",
        }
    ]
    cands = [
        {
            "title": "Benchmark Analysis A",
            "abstract": "Dexterous robotic grasping and torque control for warehouse bin picking and actuator latency.",
            "openalex_id": "W901",
            "referenced_works": ["W999"],
        },
        {
            "title": "Benchmark Analysis B",
            "abstract": "Exhaustive agentic search over scientific literature corpora with bibliographic coupling and citation verification.",
            "openalex_id": "W902",
            "referenced_works": ["W100", "W200", "W500"],
        },
    ]

    # Fake OpenAlex batched citation lookup for W100 and W200
    def _fake_oa(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        payload = {
            "results": [
                {"id": "https://openalex.org/W100", "referenced_works": ["https://openalex.org/W500", "https://openalex.org/W902"]},
                {"id": "https://openalex.org/W200", "referenced_works": ["https://openalex.org/W500"]},
            ]
        }
        return 200, json.dumps(payload).encode("utf-8"), {}

    # 1. sort="relevance" preserves provider order (A before B) while still attaching signals!
    scored_rel, meta_rel = score_and_rerank_candidates(
        [dict(c) for c in cands],
        corpus_positives=positives,
        corpus_negatives=negatives,
        sort="relevance",
        fetch_citation_graph=True,
        http_get=_fake_oa,
    )
    assert meta_rel["reranked"] is False
    assert scored_rel[0]["title"] == "Benchmark Analysis A"
    assert scored_rel[1]["corpus_affinity"] > scored_rel[0]["corpus_affinity"]
    # W902 cites W100 & W200 (+2) AND is cited by W100 (+1) = 3 direct corpus_links; shares W500 (+1 shared_refs)!
    assert scored_rel[1]["corpus_links"] == 3
    assert scored_rel[1]["shared_refs"] == 1

    # 2. Explicit sort="corpus" reranks B ahead of A via RRF!
    scored_corp, meta_corp = score_and_rerank_candidates(
        [dict(c) for c in cands],
        corpus_positives=positives,
        corpus_negatives=negatives,
        sort="corpus",
        fetch_citation_graph=True,
        http_get=_fake_oa,
    )
    assert meta_corp["reranked"] is True
    assert scored_corp[0]["title"] == "Benchmark Analysis B"

    # 3. End-to-end tool check: retrieval fields persist onto ingested sources' fields!
    def _search_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        if "filter=openalex:" in url or "filter=doi:" in url:
            return _fake_oa(url, headers, timeout)
        if "api.openalex.org/works" in url:
            return (
                200,
                json.dumps(
                    {
                        "meta": {"count": 2},
                        "results": [
                            {
                                "id": "https://openalex.org/W901",
                                "display_name": "Benchmark Analysis A",
                                "publication_year": 2026,
                                "cited_by_count": 50,
                                "authorships": [],
                                "abstract_inverted_index": {"Dexterous": [0], "robotic": [1], "grasping": [2], "torque": [3]},
                                "referenced_works": ["https://openalex.org/W999"],
                            },
                            {
                                "id": "https://openalex.org/W902",
                                "display_name": "Benchmark Analysis B",
                                "publication_year": 2026,
                                "cited_by_count": 2,
                                "authorships": [],
                                "abstract_inverted_index": {
                                    "Exhaustive": [0],
                                    "agentic": [1],
                                    "search": [2],
                                    "citation": [3],
                                    "verification": [4],
                                    "scientific": [5],
                                    "literature": [6],
                                },
                                "referenced_works": ["https://openalex.org/W100", "https://openalex.org/W500"],
                            },
                        ],
                    }
                ).encode("utf-8"),
                {},
            )
        return 404, b"{}", {}

    sess, sim, _ = _build_test_session(tmp_path, http_get=_search_http)
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Seed Verified Paper",
            "year": 2026,
            "abstract": "Exhaustive agentic search and citation verification over scientific literature corpora.",
            "notes": "OpenAlex: W100",
            "pinned": True,
        },
        call_id="reg_pos",
    )
    tc = _run_tool(
        sim,
        "search_databases",
        {"query": "benchmark analysis", "sources": ["openalex"], "sort": "corpus"},
        call_id="db_corp_sort",
    )
    assert not tc.error
    out = tc.result or ""
    assert "reranked by corpus signals" in out
    # Benchmark Analysis B must rank first in Preview despite having fewer citations (2 vs 50)!
    assert out.index("Benchmark Analysis B") < out.index("Benchmark Analysis A")
    # Persisted retrieval fields must be queryable via list_sources(where=...)!
    tl = _run_tool(sim, "list_sources", {"where": "corpus_links >= 1"}, call_id="ls_links")
    assert not tl.error and "Benchmark Analysis B" in (tl.result or "")


def test_scan_abstracts_large_dry_run_surfaces_corpus_calibration_anchors(tmp_path: Path) -> None:
    sess, sim, _ = _build_test_session(tmp_path)
    # 1 pinned positive anchor, 1 excluded negative anchor, and 20 unverified candidates.
    _run_tool(
        sim,
        "register_source",
        {"title": "Verified Anchor", "year": 2026, "abstract": "Anchor abstract.", "pinned": True, "tags": ["pool"]},
        call_id="r_pos",
    )
    _run_tool(
        sim,
        "register_source",
        {"title": "Excluded Negative", "year": 2026, "abstract": "Negative abstract.", "tags": ["pool", "excluded"]},
        call_id="r_neg",
    )
    for i in range(1, 21):
        _run_tool(
            sim,
            "register_source",
            {"title": f"Candidate {i}", "year": 2026, "abstract": f"Abstract body {i}.", "tags": ["pool"]},
            call_id=f"r_c_{i}",
        )

    # Small pilot (<20 abstracts) -> NO calibration tip noise!
    t_small = _run_tool(
        sim,
        "scan_abstracts",
        {"prompt": "Screen", "source_ids": ["src_01", "src_02", "src_03"], "save_fields": False},
        call_id="p_small",
    )
    assert not t_small.error
    assert "Calibration tip" not in (t_small.result or "")

    # Large batch (>=20 abstracts) -> emits Calibration tip citing positive & negative anchors + save_fields=False!
    t_large = _run_tool(
        sim,
        "scan_abstracts",
        {"prompt": "Screen all", "tags": ["pool"]},
        call_id="p_large",
    )
    assert not t_large.error
    out = t_large.result or ""
    assert "Calibration tip" in out
    assert "known positive anchors ([src_01])" in out
    assert "known negative/excluded examples ([src_02])" in out
    assert "save_fields=False" in out


def test_review_d8bab5b_self_overlap_rocchio_balance_doi_batch_and_arxiv_only() -> None:
    from science_workbench_lib.databases import score_and_rerank_candidates

    # 1. Self-matching verified paper MUST NOT count its own references as shared_refs or self-citation links!
    pos = [
        {"id": "src_01", "title": "Seed Paper", "abstract": "Agentic literature review harness.", "openalex_id": "W100"},
    ]
    cands = [
        {"title": "Seed Paper", "abstract": "Agentic literature review harness.", "openalex_id": "W100", "referenced_works": ["W1", "W2", "W3", "W100"]},
        {"title": "Unrelated Paper", "abstract": "Quantum optics lattice cooling.", "openalex_id": "W200", "referenced_works": ["W99"]},
    ]
    oa_calls: list[str] = []

    def _oa(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        oa_calls.append(url)
        return (
            200,
            json.dumps(
                {
                    "results": [
                        {"id": "https://openalex.org/W100", "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2", "https://openalex.org/W3", "https://openalex.org/W100"]}
                    ]
                }
            ).encode("utf-8"),
            {},
        )

    scored, meta = score_and_rerank_candidates(
        cands,
        corpus_positives=pos,
        sort="corpus",
        fetch_citation_graph=True,
        http_get=_oa,
    )
    seed_hit = next(c for c in scored if c["openalex_id"] == "W100")
    assert "shared_refs" not in seed_hit
    assert "corpus_links" not in seed_hit
    assert meta["any_citation_signal"] is False

    # 2. Rocchio balance: 15 diverse positives + 1 overlapping negative still yields positive corpus_affinity!
    diverse_pos = [
        {"id": f"src_{i}", "title": f"Topic {i}", "abstract": f"Scientific literature review benchmark topic_{i} alpha_{i} citation verification."}
        for i in range(1, 16)
    ]
    one_neg = [{"id": "src_neg", "title": "Neg", "abstract": "Scientific literature review robotics grasping torque."}]
    cand_test = [{"title": "Target", "abstract": "Citation verification benchmark for scientific literature review."}]
    scored_r, meta_r = score_and_rerank_candidates(
        cand_test,
        corpus_positives=diverse_pos,
        corpus_negatives=one_neg,
        sort="corpus",
        fetch_citation_graph=False,
    )
    assert meta_r["reranked"] is True
    assert scored_r[0]["corpus_affinity"] > 0.1

    # 3. OpenAlex DOI batch skips SICI DOIs containing ',' or '|' and deduplicates duplicate OpenAlex works across batches!
    pos_sici = [
        {"id": "src_a", "title": "A", "abstract": "x", "openalex_id": "W100"},
        {"id": "src_b", "title": "B", "abstract": "x", "doi": "10.1002/(SICI)1097-0258(1999)18,1:1<1::AID>3.0.CO;2-X"},
        {"id": "src_c", "title": "C", "abstract": "x", "doi": "10.48550/arXiv.2601.00001"},
    ]
    batch_urls: list[str] = []

    def _oa_sici(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        batch_urls.append(url)
        # Return W100 in BOTH wid and doi batches -> must NOT double-count W999!
        return (
            200,
            json.dumps({"results": [{"id": "https://openalex.org/W100", "referenced_works": ["https://openalex.org/W999"]}]}).encode("utf-8"),
            {},
        )

    scored_s, _ = score_and_rerank_candidates(
        [{"title": "Cand", "abstract": "y", "openalex_id": "W999", "referenced_works": []}],
        corpus_positives=pos_sici,
        sort="relevance",
        fetch_citation_graph=True,
        http_get=_oa_sici,
    )
    assert all("SICI" not in u for u in batch_urls)
    assert scored_s[0]["corpus_links"] == 1  # deduplicated (not 2)!

    # 4. arXiv-only sort="corpus" makes ZERO OpenAlex HTTP calls, and 0-hit sort="corpus" emits no false empty-corpus warning!
    arxiv_http_urls: list[str] = []

    def _arxiv_only_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        arxiv_http_urls.append(url)
        return 200, b'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>', {}

    recs_empty, meta_empty = run_database_search(
        queries=["nothing_here"],
        sources=["arxiv"],
        sort="corpus",
        corpus_positives=pos,
        http_get=_arxiv_only_http,
        arxiv_delay_s=0.0,
    )
    assert recs_empty == []
    assert not any("api.openalex.org" in u for u in arxiv_http_urls)
    assert not any("no verified/pinned papers" in w for w in meta_empty["warnings"])


def test_review_d8bab5b_duplicate_non_regression_calibration_pilot_and_reload_backend(tmp_path: Path) -> None:
    from agent_utils.core.events import BeforeLLM
    from agent_zoo.events import ReloadRequested
    from science_workbench_lib.cas_ops import apply_batch_ingest_sources

    sess, sim, _ = _build_test_session(tmp_path)
    durable = workbench_state(sess.state)
    rt = workbench_runtime(sess.state)

    # 1. Duplicate re-ingestion must NOT regress monotonic counts or overwrite abstract affinity with no-abstract hit!
    apply_batch_ingest_sources(
        durable,
        rt,
        {
            "candidates": [
                {
                    "title": "High Signal Paper",
                    "doi": "10.1234/high",
                    "abstract": "Rich abstract text.",
                    "seed_overlap": 3,
                    "corpus_links": 4,
                    "shared_refs": 6,
                    "corpus_affinity": 0.78,
                }
            ],
            "ingest": True,
        },
    )
    apply_batch_ingest_sources(
        durable,
        rt,
        {
            "candidates": [
                {
                    "title": "High Signal Paper",
                    "doi": "10.1234/high",
                    "abstract": "",  # Crossref hit without abstract!
                    "seed_overlap": 1,
                    "corpus_links": 1,
                    "shared_refs": 2,
                    "corpus_affinity": 0.08,
                }
            ],
            "ingest": True,
        },
    )
    f = durable.sources["src_01"]["fields"]
    assert f["seed_overlap"] == 3
    assert f["corpus_links"] == 4
    assert f["shared_refs"] == 6
    assert f["corpus_affinity"] == 0.78

    # 2. Calibration pilot with 0 positive/negative anchors produces 8 candidates (not 2!) and mentions omitting scope filters.
    sess2, sim2, _ = _build_test_session(tmp_path / "c2")
    for i in range(1, 22):
        _run_tool(
            sim2,
            "register_source",
            {"title": f"Fresh {i}", "year": 2026, "abstract": f"Fresh abstract {i}.", "tags": ["batch1"]},
            call_id=f"rf_{i}",
        )
    tp = _run_tool(sim2, "scan_abstracts", {"prompt": "Screen fresh", "tags": ["batch1"]}, call_id="pf_21")
    assert not tp.error
    m_ids = re.search(r"source_ids=(\[[^\]]+\])", tp.result or "")
    assert m_ids is not None
    pilot_list = json.loads(m_ids.group(1).replace("'", '"'))
    assert len(pilot_list) == 8
    assert "omitting scope filters" in (tp.result or "")

    # 3. reload_backend schedules reload and ScienceDevReloadGate emits ReloadRequested + InterruptQueued on BeforeLLM!
    tr = _run_tool(sim2, "reload_backend", {"note": "continue testing"}, call_id="dev_rel_1")
    assert not tr.error
    assert workbench_runtime(sess2.state).pending_dev_reload is True
    # Trigger BeforeLLM -> ScienceDevReloadGate intercepts and initiates ReloadRequested (sets state.shutdown=True)!
    sim2.inject(BeforeLLM())
    sim2.run_until_idle()
    assert workbench_runtime(sess2.state).pending_dev_reload is False
    assert sess2.state.shutdown is True
    saved_ints = list(getattr(sess2.state, "pending_interrupts", None) or ()) + list(
        (getattr(sess2.state, "features", None) or {}).get("core.startup_interrupts") or ()
    )
    assert any("[Backend reloaded] continue testing" in str(m) for m in saved_ints)


def test_rerank_weights_validation_per_provider_rank_and_compact_score_breakdown(tmp_path: Path) -> None:
    from science_workbench_lib.databases import parse_rerank_weights, score_and_rerank_candidates

    # 1. parse_rerank_weights accepts JSON string and dict, rejects unknown keys / invalid ranges.
    w = parse_rerank_weights('{"coupling": 0, "lexical": 2.0, "rrf_k": 5}')
    assert w["coupling"] == 0.0 and w["lexical"] == 2.0 and w["rrf_k"] == 5.0
    for bad in ('{"bogus": 1}', '{"lexical": -1}', '{"rrf_k": 0}', '{"neg_beta": 1.0}', "{bad json", "[1,2]"):
        with pytest.raises(ValueError):
            parse_rerank_weights(bad)

    # 2. Custom rerank_weights cleanly flips an OpenAlex coupling-heavy survey vs a high-lexical arXiv preprint!
    pos = [
        {
            "id": "src_p1",
            "title": "Evidence-Grounded Literature Review Agents",
            "abstract": "Multi-agent literature review generation with PRISMA screening and citation verification.",
            "openalex_id": "W10",
        }
    ]
    cands = [
        {
            "title": "Generic Recommender Survey",
            "abstract": "Systematic literature review of recommender systems and collaborative filtering.",
            "openalex_id": "W501",
            "referenced_works": ["W1", "W2", "W3"],
            "_provider_rank": 1,
        },
        {
            "title": "PRISMA Literature Review Agent",
            "abstract": "Multi-agent literature review generation with PRISMA screening and citation verification.",
            "openalex_id": "",
            "referenced_works": [],
            "_provider_rank": 1,  # arXiv #1 ties OpenAlex #1!
        },
    ]

    def _oa(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        return (
            200,
            json.dumps(
                {"results": [{"id": "https://openalex.org/W10", "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2", "https://openalex.org/W3"]}]}
            ).encode("utf-8"),
            {},
        )

    # Default (rrf_k=10, lexical=1.0, coupling=0.45) puts high-lexical arXiv preprint #1!
    scored_def, meta_def = score_and_rerank_candidates(
        [dict(c) for c in cands],
        corpus_positives=pos,
        sort="corpus",
        fetch_citation_graph=True,
        http_get=_oa,
    )
    assert meta_def["rrf_used"] is True
    assert scored_def[0]["title"] == "PRISMA Literature Review Agent"
    assert "rrf_score" in scored_def[0] and "lex" in scored_def[0]["rrf_parts"]

    # Overriding rerank_weights to emphasize coupling=3.0, lexical=0.2 flips the survey to #1!
    scored_coup, _ = score_and_rerank_candidates(
        [dict(c) for c in cands],
        corpus_positives=pos,
        sort="corpus",
        fetch_citation_graph=True,
        rerank_weights='{"coupling": 3.0, "lexical": 0.2}',
        http_get=_oa,
    )
    assert scored_coup[0]["title"] == "Generic Recommender Survey"
    assert "coup" in scored_coup[0]["rrf_parts"]

    # 3. Tool output prints the 1-line RRF formula legend and compact per-row score breakdown!
    def _tool_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        if "filter=openalex" in url or "filter=doi" in url:
            return _oa(url, headers, timeout)
        if "api.openalex.org/works" in url:
            return (
                200,
                json.dumps(
                    {
                        "meta": {"count": 1},
                        "results": [
                            {
                                "id": "https://openalex.org/W501",
                                "display_name": "Generic Recommender Survey",
                                "publication_year": 2026,
                                "cited_by_count": 10,
                                "authorships": [],
                                "abstract_inverted_index": {"Systematic": [0], "literature": [1], "review": [2], "recommender": [3]},
                                "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2", "https://openalex.org/W3"],
                            }
                        ],
                    }
                ).encode("utf-8"),
                {},
            )
        return 404, b"{}", {}

    sess, sim, _ = _build_test_session(tmp_path, http_get=_tool_http)
    _run_tool(
        sim,
        "register_source",
        {
            "title": "Evidence-Grounded Literature Review Agents",
            "year": 2026,
            "abstract": "Multi-agent literature review generation with PRISMA screening and citation verification.",
            "doi": "10.1234/p1",
            "pinned": True,
        },
        call_id="rp_w",
    )
    tc = _run_tool(
        sim,
        "search_databases",
        {
            "query": "literature review",
            "sources": ["openalex"],
            "sort": "corpus",
            "rerank_weights": '{"coupling": 0.8, "lexical": 1.5, "rrf_k": 10}',
        },
        call_id="db_w",
    )
    assert not tc.error
    out = tc.result or ""
    assert "Score(k=10): 1.35*cit + 0.8*coup + 1.5*lex + 0.45*prov" in out
    assert "score=" in out and "coup=" in out and "lex=" in out


def test_scan_abstracts_unbounded_without_limit_and_fast_targeted_cas_hydration(tmp_path: Path) -> None:
    from science_workbench_lib.scanner import filter_sources_for_scan
    from science_workbench_lib.state import ScienceWorkbenchRuntime, ScienceWorkbenchState
    from science_workbench_lib.corpus_driver import _hydrate_blobs_for_op_unlocked, _write_blob_if_missing
    from science_workbench_lib.citation_renderer import ScienceCitationRenderer
    from agent_utils.core.events import RenderRequested
    from agent_zoo.core.render_channels import USER_RENDER_CHANNEL

    # 1. filter_sources_for_scan does NOT truncate >200 abstracts unless explicit limit is given.
    durable = ScienceWorkbenchState(corpus_key="unbounded")
    rt = ScienceWorkbenchRuntime()
    for i in range(1, 251):
        sid = f"src_{i:02d}"
        durable.sources[sid] = {
            "id": sid,
            "title": f"Paper {i}",
            "abstract": f"Abstract body for paper {i}.",
            "verification_status": "unverified",
            "access_tier": "abstract_only",
            "tags": [],
            "fields": {},
        }
    sel_all = filter_sources_for_scan(durable, rt)
    assert len(sel_all["scannable_ids"]) == 250
    assert sel_all["truncated_ids"] == []
    assert sel_all["effective_cap"] is None

    sel_lim = filter_sources_for_scan(durable, rt, limit=15)
    assert len(sel_lim["scannable_ids"]) == 15
    assert len(sel_lim["truncated_ids"]) == 235
    assert sel_lim["effective_cap"] == 15

    # 2. Targeted per-op blob hydration reads 0 blobs for update_claim_status and 1 blob for attribute_span.
    cdir = tmp_path / "cdir"
    d1, r1 = _write_blob_if_missing(cdir, "Full text of paper 1 with target passage.")
    d2, r2 = _write_blob_if_missing(cdir, "Full text of paper 2 untouched.")
    manifest = {
        "sources": {
            "src_01": {"id": "src_01", "fulltext_blob_rel": r1, "fulltext_sha256": d1},
            "src_02": {"id": "src_02", "fulltext_blob_rel": r2, "fulltext_sha256": d2},
        }
    }
    b_claim, pop_claim = _hydrate_blobs_for_op_unlocked(cdir, manifest, "update_claim_status", {"span_id": "span_01"})
    assert b_claim == {} and pop_claim is False

    b_span, pop_span = _hydrate_blobs_for_op_unlocked(
        cdir, manifest, "attribute_span", {"source_id": "src_01", "target_buffer": "fulltext"}
    )
    assert list(b_span.keys()) == ["ref_src_01_fulltext"] and pop_span is False

    # 3. ScienceCitationRenderer memoizes unchanged ID sets and invalidates immediately when a new ID is added.
    sess, sim, _ = _build_test_session(tmp_path)
    _run_tool(sim, "register_source", {"title": "Cached Paper", "year": 2026}, call_id="rc1")
    from agent_utils.core.state import Entry

    entry = Entry(index=len(sess.state.entries), step=1, messages=[{"role": "assistant", "content": "Check [src_01] and [src_02]."}])
    sess.state.entries.append(entry)
    sim.inject(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
    sim.run_until_idle()
    out1 = entry.render(sess.state, channel=USER_RENDER_CHANNEL)[0]["content"]
    assert "azo://panel/science.sources/item/src_01" in out1
    assert "[src_02](" not in out1

    # Register src_02 -> next RenderRequested must invalidate cache for entries referencing src_02!
    _run_tool(sim, "register_source", {"title": "Second Paper", "year": 2026}, call_id="rc2")
    sim.inject(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
    sim.run_until_idle()
    out2 = entry.render(sess.state, channel=USER_RENDER_CHANNEL)[0]["content"]
    assert "azo://panel/science.sources/item/src_02" in out2


def test_cas_tools_detach_cleanly_on_deadline_and_coalesce_mid_batch_renders(tmp_path: Path) -> None:
    from agent_utils.core.events import IoCompleted, RunToolCall, ToolBatchCompleted
    from agent_utils.core.state import ToolCall
    from agent_utils.runtime.simulation import SimPending
    from science_workbench_lib.corpus_driver import (
        CorpusCasMutateRequest,
        CorpusCasSyncRequest,
        _run_cas_mutate,
        _run_cas_sync,
    )
    from science_workbench_lib.state import workbench_runtime, workbench_state

    sess, sim, _ = _build_test_session(tmp_path)
    rt = workbench_runtime(sess.state)
    emitted: list[Any] = []

    # 1. _CasMutateTool.on_deadline detaches cleanly without cancelling the CAS op and notifies via InterruptQueued!
    held_mut: list[tuple[Any, CorpusCasMutateRequest]] = []
    orig_mut_handler = sim._handlers.get(CorpusCasMutateRequest)
    sim.register_handler(
        CorpusCasMutateRequest,
        lambda op_id, req, _sim: (held_mut.append((op_id, req)), SimPending)[1],
    )

    tc_mut = ToolCall(id="det_mut_1", name="register_source", raw_args="{}", parsed_args={"title": "Detached Paper", "year": 2026})
    sim.inject(RunToolCall(tool_call=tc_mut))
    sim.run_until_idle()
    assert len(held_mut) == 1
    assert tc_mut.waiting_op is not None
    op_id, mut_req = held_mut.pop(0)
    owner = tc_mut._owner
    assert owner is not None
    assert owner.on_deadline(tc_mut, sess.state, emitted.append) is True
    assert tc_mut.error is False
    assert "Running in background (auto-notifies on completion)" in (tc_mut.result or "")
    assert op_id in rt.corpus_ops and rt.corpus_ops[op_id].get("detached") is True

    # Complete the held CAS op -> must commit [src_01] and deliver InterruptQueued!
    mut_val = _run_cas_mutate(mut_req)
    sim.inject(IoCompleted(op_id=op_id, value=mut_val))
    sim.run_until_idle()
    assert "src_01" in workbench_state(sess.state).sources
    delivered_1 = [str(m.get("content") or "") for e in sess.state.entries for m in e.messages]
    pending_1 = [str(getattr(m, "message", m)) for m in (getattr(sess.state, "pending_interrupts", ()) or ())]
    assert any("[register_source completed]" in txt for txt in delivered_1 + pending_1)

    # Restore normal mutate handler for step 3
    if orig_mut_handler is not None:
        sim.register_handler(CorpusCasMutateRequest, orig_mut_handler)

    # 2. _CasReadTool.on_deadline also detaches cleanly and notifies via InterruptQueued!
    held_sync: list[tuple[Any, CorpusCasSyncRequest]] = []
    orig_sync_handler = sim._handlers.get(CorpusCasSyncRequest)
    sim.register_handler(
        CorpusCasSyncRequest,
        lambda op_id, req, _sim: (held_sync.append((op_id, req)), SimPending)[1],
    )

    tc_read = ToolCall(id="det_read_1", name="list_sources", raw_args="{}", parsed_args={})
    sim.inject(RunToolCall(tool_call=tc_read))
    sim.run_until_idle()
    assert len(held_sync) == 1
    read_op, sync_req = held_sync.pop(0)
    read_owner = tc_read._owner
    assert read_owner is not None
    assert read_owner.on_deadline(tc_read, sess.state, emitted.append) is True
    assert tc_read.error is False
    assert "Running in background (auto-notifies on completion)" in (tc_read.result or "")
    assert read_op in rt.corpus_ops and rt.corpus_ops[read_op].get("detached") is True

    sync_val = _run_cas_sync(sync_req)
    sim.inject(IoCompleted(op_id=read_op, value=sync_val))
    sim.run_until_idle()
    delivered_2 = [str(m.get("content") or "") for e in sess.state.entries for m in e.messages]
    pending_2 = [str(getattr(m, "message", m)) for m in (getattr(sess.state, "pending_interrupts", ()) or ())]
    assert any("[list_sources completed]" in txt and "Detached Paper" in txt for txt in delivered_2 + pending_2)

    if orig_sync_handler is not None:
        sim.register_handler(CorpusCasSyncRequest, orig_sync_handler)

    # 3. Mid-batch CAS mutations coalesce panel publishes / RenderRequested across a 2-tool batch into 1 flush!
    import science_workbench_lib.tools as tools_mod
    import science_workbench_lib.components as comp_mod

    pub_calls: list[int] = []
    orig_tools_pub = tools_mod.publish_active_panels
    orig_comp_pub = comp_mod.publish_active_panels

    def _spy_pub(st: Any, **kw: Any) -> Any:
        pub_calls.append(1)
        return orig_tools_pub(st, **kw)

    tools_mod.publish_active_panels = _spy_pub
    comp_mod.publish_active_panels = _spy_pub
    try:
        tc_a = ToolCall(id="mb_1", name="register_source", raw_args="{}", parsed_args={"title": "Mid-Batch A", "year": 2026})
        tc_b = ToolCall(id="mb_2", name="register_source", raw_args="{}", parsed_args={"title": "Mid-Batch B", "year": 2026})
        sess.state.pending_tool_calls = [tc_a, tc_b]
        sess.state.tool_cursor = 0
        rt.cas_render_deferred = False
        sim.inject(RunToolCall(tool_call=tc_a))
        sim.run_until_idle()
        assert "src_02" in workbench_state(sess.state).sources
        assert "src_03" in workbench_state(sess.state).sources
        assert rt.cas_render_deferred is False
        assert len(pub_calls) == 1  # Coalesced: 1 publish for 2 sequential CAS mutations!
    finally:
        tools_mod.publish_active_panels = orig_tools_pub
        comp_mod.publish_active_panels = orig_comp_pub


def test_review_pass5_m1_through_m4_and_minors(tmp_path: Path) -> None:
    from agent_utils.core.events import IoLost, IoInterrupted, RenderRequested, RunToolCall, SessionRestored, ToolBatchCompleted
    from agent_utils.core.state import ToolCall
    from agent_utils.runtime.simulation import SimPending
    from agent_zoo.core.render_channels import USER_RENDER_CHANNEL
    from agent_zoo.events import ShutdownRequested
    from science_workbench_lib.corpus_driver import (
        CorpusCasMutateRequest,
        CorpusCasSyncRequest,
        _hydrate_blobs_for_op_unlocked,
        _write_blob_if_missing,
    )
    from science_workbench_lib.databases import parse_rerank_weights, score_and_rerank_candidates
    from science_workbench_lib.scanner import filter_sources_for_scan
    from science_workbench_lib.state import ScienceWorkbenchRuntime, ScienceWorkbenchState, workbench_runtime

    # M2 + m5: Multi-query _provider_rank must NOT suffer pooled competition-rank cliff,
    # snowball-only candidates without _provider_rank get prov=0, weights capped <= 100 and not all-zero.
    for bad in ('{"lexical": 1e308}', '{"citation": 0, "coupling": 0, "lexical": 0, "provider": 0}'):
        with pytest.raises(ValueError):
            parse_rerank_weights(bad)

    cands = [
        {"title": f"Query {q} Rank 1", "abstract": "unrelated topic", "_provider_rank": 1}
        for q in range(5)
    ] + [
        {"title": "Query 1 Rank 2", "abstract": "unrelated topic", "_provider_rank": 2},
        {"title": "Snowball Only", "abstract": "unrelated topic"},
    ]
    scored, meta = score_and_rerank_candidates(
        cands,
        corpus_positives=[{"id": "src_p1", "title": "Agentic Search", "abstract": "Agentic literature review harness."}],
        sort="corpus",
        has_queries=True,
        has_snowball=True,
    )
    by_title = {c["title"]: c for c in scored}
    # Rank 2 must get 0.45 * (10 / 11) = 0.41, NOT pooled rank 6 (0.45 * 10 / 15 = 0.30)!
    assert by_title["Query 1 Rank 2"]["rrf_parts"]["prov"] == pytest.approx(0.41, abs=0.01)
    assert "prov" not in by_title["Snowball Only"]["rrf_parts"]

    # Explicit rerank_weights under non-corpus sort emits a clear warning.
    _, meta_warn = score_and_rerank_candidates(
        [{"title": "A", "abstract": "B"}],
        sort="date",
        rerank_weights='{"lexical": 2.0}',
    )
    assert any("rerank_weights was provided but ignored" in w for w in meta_warn["warnings"])

    # M4: attribute_span target_buffer="abs" hydrates abstract blob, and exact_file hydrates nothing.
    cdir = tmp_path / "cdir_m4"
    d_ft, r_ft = _write_blob_if_missing(cdir, "Full text body.")
    d_ab, r_ab = _write_blob_if_missing(cdir, "  Raw abstract body with whitespace.  ")
    manifest = {
        "sources": {
            "src_01": {
                "id": "src_01",
                "fulltext_blob_rel": r_ft,
                "fulltext_sha256": d_ft,
                "abstract_blob_rel": r_ab,
                "abstract_sha256": d_ab,
            }
        }
    }
    b_abs, _ = _hydrate_blobs_for_op_unlocked(cdir, manifest, "attribute_span", {"source_id": "src_01", "target_buffer": "abs"})
    assert list(b_abs.keys()) == ["ref_src_01_abstract"]
    b_ex, _ = _hydrate_blobs_for_op_unlocked(cdir, manifest, "attribute_span", {"source_id": "src_01", "mode": "exact_file"})
    assert b_ex == {}

    # m3: filter_sources_for_scan strictly rejects invalid limit values.
    d_empty = ScienceWorkbenchState(corpus_key="lim_check")
    r_empty = ScienceWorkbenchRuntime()
    for bad_lim in (0, -5, "abc", True):
        with pytest.raises(ValueError, match="positive integer"):
            filter_sources_for_scan(d_empty, r_empty, limit=bad_lim)  # type: ignore[arg-type]

    # M1 + m1 + m4: detached IoLost/IoInterrupted deliver interrupts, on_deadline uses ts=None (not 0.0),
    # ShutdownRequested cancels/clears and suppresses detached delivery, and empty corpus clears citation cache.
    sess, sim, _ = _build_test_session(tmp_path)
    rt = workbench_runtime(sess.state)
    held_mut: list[tuple[Any, CorpusCasMutateRequest]] = []
    sim.register_handler(CorpusCasMutateRequest, lambda op_id, req, _sim: (held_mut.append((op_id, req)), SimPending)[1])

    tc = ToolCall(id="m1_tc", name="register_source", raw_args="{}", parsed_args={"title": "Lost Paper", "year": 2026})
    sim.inject(RunToolCall(tool_call=tc, ts=100.0))
    sim.run_until_idle()
    op_id, _ = held_mut.pop(0)
    assert tc._owner.on_deadline(tc, sess.state, lambda _e: None) is True
    assert tc.finished_at is None  # m1: must NOT be 0.0!

    # Detached IoLost must notify asynchronously and clean up corpus_ops!
    sim.inject(IoLost(op_id=op_id))
    sim.run_until_idle()
    assert op_id not in rt.corpus_ops
    delivered = [str(m.get("content") or "") for e in sess.state.entries for m in e.messages]
    pending = [str(getattr(m, "message", m)) for m in (getattr(sess.state, "pending_interrupts", ()) or ())]
    assert any("[register_source failed]" in txt and "lost" in txt for txt in delivered + pending)

    # ShutdownRequested clears pending ops and cas_render_deferred.
    tc2 = ToolCall(id="m1_sd", name="register_source", raw_args="{}", parsed_args={"title": "SD Paper", "year": 2026})
    sim.inject(RunToolCall(tool_call=tc2, ts=101.0))
    sim.run_until_idle()
    op2, _ = held_mut.pop(0)
    rt.cas_render_deferred = True
    sim.inject(ShutdownRequested())
    sim.run_until_idle()
    assert op2 not in rt.corpus_ops
    assert rt.cas_render_deferred is False

    # m4: Empty corpus clears citation_cache and citation_cache_sets cleanly.
    rt.citation_cache["dummy [src_01]"] = ("expanded", frozenset({"src_01"}))
    rt.citation_cache_chars = 20
    rt.citation_cache_sets = (frozenset({"src_01"}), frozenset(), frozenset())
    sim.inject(RenderRequested(channels=(USER_RENDER_CHANNEL,)))
    sim.run_until_idle()
    assert rt.citation_cache == {}
    assert rt.citation_cache_chars == 0
    assert rt.citation_cache_sets is None


def test_cycle1_loo_affinity_excluded_demotion_stub_abstract_and_arxiv_warning(tmp_path: Path) -> None:
    from science_workbench_lib.databases import (
        _is_citation_header_abstract,
        _parse_openalex_work,
        score_and_rerank_candidates,
        search_arxiv,
    )

    # 1. OpenAlex bibliographic citation-header abstract is stripped, while real abstracts are preserved.
    bogus = (
        "Zijian Chen, Xueguang Ma, Shengyao Zhuang, Ping Nie, Jimmy Lin. "
        "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2026."
    )
    assert _is_citation_header_abstract(bogus, authors=["Zijian Chen", "Xueguang Ma", "Jimmy Lin"]) is True
    real = (
        "We introduce BrowseComp-Plus, a fair and disentangled evaluation benchmark for deep search agents. "
        "Presented at Proceedings of the 64th Annual Meeting of the ACL 2026."
    )
    assert _is_citation_header_abstract(real, authors=["Zijian Chen", "Xueguang Ma"]) is False

    parsed_oa = _parse_openalex_work(
        {
            "id": "https://openalex.org/W7166830541",
            "display_name": "BrowseComp-Plus",
            "publication_year": 2026,
            "authorships": [
                {"author": {"display_name": "Zijian Chen"}},
                {"author": {"display_name": "Xueguang Ma"}},
                {"author": {"display_name": "Jimmy Lin"}},
            ],
            "abstract_inverted_index": {w: [i] for i, w in enumerate(bogus.split())},
        }
    )
    assert parsed_oa is not None
    assert parsed_oa["abstract"] == ""
    assert "bibliographic citation header only" in parsed_oa["notes"]

    # 2. arXiv 0-hit warning on >=4-word strict-AND query.
    empty_feed = b'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>0</opensearch:totalResults></feed>'
    recs, ameta = search_arxiv(
        "deep research agent harness memory context engineering",
        http_get=lambda _u, _h, _t: (200, empty_feed, {}),
    )
    assert recs == []
    assert any("strict AND" in w and "2-3 core keywords" in w for w in ameta["warnings"])

    # 3. Leave-one-out positive affinity prevents a self-matched verified paper from crushing new candidates,
    #    and already-excluded candidates are demoted below non-excluded hits in sort="corpus".
    pos = [
        {
            "id": "src_p1",
            "title": "IntrAgent: Content-Grounded Literature Review Agent",
            "abstract": "Multi-agent literature review verification with verbatim section reading and citation grounding.",
            "doi": "10.1000/intragent",
        },
        {
            "id": "src_p2",
            "title": "Deep Research Agent Harness",
            "abstract": "Agentic literature review retrieval and citation verification harness for scholarly discovery.",
            "doi": "10.1000/harness",
        },
    ]
    neg = [
        {
            "id": "src_n1",
            "title": "Agentic Software Engineering: A Systematic Literature Review",
            "abstract": "Systematic literature review of software engineering testing tools.",
            "doi": "10.1000/se-slr",
        }
    ]
    cands = [
        {
            "title": "IntrAgent: Content-Grounded Literature Review Agent",
            "abstract": "Multi-agent literature review verification with verbatim section reading and citation grounding.",
            "doi": "10.1000/intragent",
            "_provider_rank": 1,
        },
        {
            "title": "Agentic Software Engineering: A Systematic Literature Review",
            "abstract": "Systematic literature review of software engineering testing tools.",
            "doi": "10.1000/se-slr",
            "shared_refs": 15,
            "referenced_works": [f"W{i}" for i in range(15)],
            "_provider_rank": 1,
        },
        {
            "title": "PARIS: PRISMA Literature Review Agent",
            "abstract": "Multi-agent literature review and citation verification harness for systematic scholarly synthesis.",
            "doi": "10.1000/paris",
            "_provider_rank": 2,
        },
    ]
    scored, _ = score_and_rerank_candidates(cands, corpus_positives=pos, corpus_negatives=neg, sort="corpus")
    # Already-excluded survey MUST be demoted to the end!
    assert scored[-1]["title"] == "Agentic Software Engineering: A Systematic Literature Review"
    # New candidate PARIS must NOT have its lexical score crushed by IntrAgent's self-match!
    by_t = {c["title"]: c for c in scored}
    assert by_t["PARIS: PRISMA Literature Review Agent"]["rrf_parts"]["lex"] >= 0.85


def test_pass6_citation_header_diacritics_short_surnames_excluded_denom_and_arxiv_clauses() -> None:
    from science_workbench_lib.databases import (
        _candidate_identity_keys,
        _is_citation_header_abstract,
        score_and_rerank_candidates,
        search_arxiv,
    )

    # M6: Volume N: clause, NFKD diacritics, 2-letter East Asian surnames, word-boundary matching, no zero-match false positives.
    assert _is_citation_header_abstract(
        "Wei Li, Jun Wu, Bo Xu, Hao Yu. Volume 1: 2026.",
        authors=["Wei Li", "Jun Wu", "Bo Xu", "Hao Yu"],
    ) is True
    assert _is_citation_header_abstract(
        "Lukas Müller, Anna García. Proceedings of ACL 2026.",
        authors=["Lukas Muller", "Anna Garcia"],
    ) is True
    # Substring false positive ("lin" inside "linguistics", "man" inside "human") must NOT strip genuine short abstracts.
    assert _is_citation_header_abstract(
        "A shared task overview of human translation quality in computational linguistics at Proceedings of WMT 2024.",
        authors=["Jimmy Lin", "Alex Man"],
    ) is False
    # Zero author matches must NOT blindly strip short <=260 char third-person abstracts.
    assert _is_citation_header_abstract(
        "An overview of multimodal evaluation benchmarks presented at Proceedings of ACL 2026.",
        authors=[],
    ) is False

    # m2: _candidate_identity_keys extracts OpenAlex ID from stored corpus `notes` in deterministic priority order.
    keys = _candidate_identity_keys(
        {"title": "Some Long Enough Title Here", "notes": "OpenAlex: W7166830541 | OA URL: https://example.org"}
    )
    assert keys[0] == "oa:W7166830541"
    assert keys[1].startswith("title:")

    # m3: quoted 2-clause query and lowercase `or` must NOT trigger strict-AND warning.
    empty_feed = b'<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>0</opensearch:totalResults></feed>'
    _, meta_quoted = search_arxiv(
        '"deep research agent" memory',
        http_get=lambda _u, _h, _t: (200, empty_feed, {}),
    )
    assert meta_quoted["warnings"] == []
    _, meta_or = search_arxiv(
        "agentic literature review or citation verification",
        http_get=lambda _u, _h, _t: (200, empty_feed, {}),
    )
    assert meta_or["warnings"] == []

    # M4: Excluded hit must NOT inflate max_coup/max_aff for active candidates and must be demoted in snowball-only relevance.
    pos = [
        {"id": "src_p1", "title": "Agentic Citation Verification", "abstract": "Verifying scientific citations with agents."},
        {"id": "src_p2", "title": "Scholarly Literature Review Agents", "abstract": "Multi-agent literature review retrieval and verification."},
    ]
    neg = [
        {"id": "src_n1", "title": "Excluded Mega Survey", "abstract": "Survey.", "doi": "10.1000/exc"},
    ]
    cands = [
        {
            "title": "Excluded Mega Survey",
            "abstract": "Survey.",
            "doi": "10.1000/exc",
            "seed_overlap": 5,
            "shared_refs": 20,
            "referenced_works": [f"W{i}" for i in range(20)],
            "_provider_rank": 1,
        },
        {
            "title": "Active Target Paper",
            "abstract": "Multi-agent literature review citation verification.",
            "doi": "10.1000/active",
            "seed_overlap": 1,
            "shared_refs": 3,
            "referenced_works": [f"W{i}" for i in range(9)],
            "_provider_rank": 2,
        },
    ]
    scored_corpus, _ = score_and_rerank_candidates(cands, corpus_positives=pos, corpus_negatives=neg, sort="corpus")
    assert scored_corpus[0]["title"] == "Active Target Paper"
    # Active Target Paper gets full normalized cit (1.35) and coup (0.45) — NOT crushed by excluded hit!
    assert scored_corpus[0]["rrf_parts"]["cit"] == 1.35
    assert scored_corpus[0]["rrf_parts"]["coup"] == 0.45

    scored_sb, _ = score_and_rerank_candidates(
        [dict(c) for c in cands],
        corpus_positives=pos,
        corpus_negatives=neg,
        sort="relevance",
        has_snowball=True,
        has_queries=False,
    )
    assert scored_sb[0]["title"] == "Active Target Paper"
    assert scored_sb[-1]["title"] == "Excluded Mega Survey"
