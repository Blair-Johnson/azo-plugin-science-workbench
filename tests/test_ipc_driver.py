"""End-to-end NDJSON JSON-RPC 2.0 tests for the standalone Science Workbench IPC driver."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from driver.engine import ALL_EFFECTS  # noqa: E402
from driver.ipc_driver import IPC_DRIVER_PROTOCOL_VERSION, ScienceIpcDriver  # noqa: E402


class SubprocessRpcClient:
    """Minimal NDJSON JSON-RPC 2.0 host harness speaking to ``scripts/run-driver.sh``."""

    def __init__(self, *, state_root: Path, config_dir: Path, project: str = "demo_proj") -> None:
        env = dict(os.environ)
        env.update(
            {
                "AZO_PLUGIN_SLUG": "science-workbench",
                "AZO_PLUGIN_DRIVER": "corpus",
                "AZO_PLUGIN_STATE_ROOT": str(state_root),
                "AZO_PLUGIN_CONFIG_DIR": str(config_dir),
                "AZO_PLUGIN_PROJECT": project,
                "AZO_PLUGIN_MODE": "science",
                "AZO_SCIENCE_ARXIV_DELAY_S": "0.0",
            }
        )
        script = REPO_ROOT / "scripts" / "run-driver.sh"
        self.proc = subprocess.Popen(
            [str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        self._next_id = 1
        self._next_op = 1
        self._responses: dict[int, dict[str, Any]] = {}
        self._terminals: dict[str, dict[str, Any]] = {}
        self._progress: dict[str, list[dict[str, Any]]] = {}
        self._cond = threading.Condition()
        self._eof = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                msg = json.loads(line.decode("utf-8"))
                with self._cond:
                    if "method" in msg:
                        method = msg["method"]
                        params = msg.get("params") or {}
                        op_id = str(params.get("op_id") or "")
                        if method == "driver/terminal":
                            assert op_id not in self._terminals, f"Duplicate terminal for {op_id}"
                            self._terminals[op_id] = params
                        elif method == "driver/progress":
                            self._progress.setdefault(op_id, []).append(params)
                    elif "id" in msg:
                        self._responses[int(msg["id"])] = msg
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._eof = True
                self._cond.notify_all()

    def send(self, obj: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        raw = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any], *, timeout: float = 10.0) -> dict[str, Any]:
        rpc_id = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        with self._cond:
            while rpc_id not in self._responses and not self._eof:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timed out waiting for response to {method} (id={rpc_id})")
                self._cond.wait(rem)
            assert rpc_id in self._responses, f"Driver exited before replying to {method}"
            return self._responses.pop(rpc_id)

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def initialize_and_start(self) -> dict[str, Any]:
        resp = self.request(
            "initialize",
            {
                "protocol_version": IPC_DRIVER_PROTOCOL_VERSION,
                "session_id": "sess_test",
                "driver_id": "drv.plugin.science-workbench.corpus",
                "effects": list(ALL_EFFECTS),
                "posts": [],
            },
        )
        assert "result" in resp, resp
        self.notify("driver/start", {})
        return resp["result"]

    def execute(self, effect_id: str, req: dict[str, Any], *, timeout: float = 10.0) -> dict[str, Any]:
        op_id = f"op_{self._next_op}"
        self._next_op += 1
        ack = self.request("driver/execute", {"op_id": op_id, "effect_id": effect_id, "req": req}, timeout=timeout)
        assert ack.get("result") == {"ok": True}, ack
        deadline = time.monotonic() + timeout
        with self._cond:
            while op_id not in self._terminals and not self._eof:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timed out waiting for terminal of {effect_id} ({op_id})")
                self._cond.wait(rem)
            assert op_id in self._terminals, f"Driver exited before settling {effect_id} ({op_id})"
            term = self._terminals.pop(op_id)
        assert term["effect_id"] == effect_id
        outcome = term["outcome"]
        assert outcome["status"] == "completed", outcome
        return outcome["res"]

    def close(self) -> int:
        try:
            self.notify("driver/close", {"mode": "terminate"})
        except Exception:
            pass
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait(timeout=5.0)
        self._reader.join(timeout=2.0)
        return rc


# ---------------------------------------------------------------------------
# Subprocess Protocol & Full Local Effects Suite
# ---------------------------------------------------------------------------


def test_subprocess_lifecycle_config_binding_transcript_and_clip_span(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    config_dir = tmp_path / "plugin-config"
    client = SubprocessRpcClient(state_root=state_root, config_dir=config_dir, project="proj_a")
    try:
        # Bad protocol_version rejected cleanly
        bad = client.request("initialize", {"protocol_version": 99, "effects": []})
        assert "error" in bad

        init_res = client.initialize_and_start()
        assert init_res["protocol_version"] == 1
        assert set(init_res["effects"]) == set(ALL_EFFECTS)

        # Unknown effect rejected in driver/execute
        bad_exec = client.request(
            "driver/execute",
            {"op_id": "op_bad", "effect_id": "science.corpus.nope", "req": {}},
        )
        assert "error" in bad_exec

        # 1. Config load (materializes commented YAML in AZO_PLUGIN_CONFIG_DIR) & merge-preserving save
        cfg_load = client.execute("science.corpus.config", {"action": "load"})
        assert cfg_load["created"] is True
        cfg_path = Path(cfg_load["path"])
        assert cfg_path == config_dir / "config.yaml"
        assert "# Science Workbench Configuration" in cfg_path.read_text(encoding="utf-8")
        assert cfg_load["config"]["limits"]["max_concurrent_verifiers"] == 4
        assert "Local PDF & Document Extraction Tools" in cfg_load["local_tools_guidance"]

        # Inject an unrelated top-level key and verify save preserves it
        cfg_path.write_text(cfg_path.read_text(encoding="utf-8") + "\ncustom_section:\n  keep: 42\n", encoding="utf-8")
        updated_cfg = dict(cfg_load["config"])
        updated_cfg["profiles"] = dict(updated_cfg["profiles"], scanner="fast-model")
        updated_cfg["databases"] = {"contact_email": "researcher@example.edu"}
        cfg_save = client.execute("science.corpus.config", {"action": "save", "config": updated_cfg})
        assert cfg_save["config"]["profiles"]["scanner"] == "fast-model"
        assert "custom_section:" in cfg_path.read_text(encoding="utf-8")

        # 2. Binding write & resolve
        unbound = client.execute("science.corpus.binding", {"action": "resolve", "root_session_id": "sess_missing"})
        assert unbound["bound"] is False

        bw = client.execute(
            "science.corpus.binding",
            {"action": "write", "root_session_id": "sess_root_1", "corpus_key": "corp_1"},
        )
        assert bw["corpus_key"] == "corp_1"

        br = client.execute("science.corpus.binding", {"action": "resolve", "root_session_id": "sess_root_1"})
        assert br["bound"] is True
        assert br["corpus_key"] == "corp_1"
        assert br["config"]["profiles"]["scanner"] == "fast-model"

        # 3. Transcript write & read (with fallback to root_session_id)
        tw = client.execute(
            "science.corpus.transcript",
            {"action": "write", "session_id": "sess_root_1", "text": "# Transcript\nHello paper!", "seq": 3},
        )
        assert tw["seq"] == 3
        tr = client.execute(
            "science.corpus.transcript",
            {"action": "read", "parent_session_id": "sess_child_missing", "root_session_id": "sess_root_1"},
        )
        assert tr["found"] is True
        assert "Hello paper!" in tr["text"]

        # 4. Clip span (streaming UTF-8 + SHA-256)
        doc = tmp_path / "notes.md"
        doc.write_text("Intro line\nResult: accuracy reached 94.2% on MMLU.\nOutro line\n", encoding="utf-8")
        clip_ok = client.execute(
            "science.corpus.clip_span",
            {"path": str(doc), "prefix": "Result: accuracy", "suffix": "on MMLU."},
        )
        assert clip_ok["status"] == "complete"
        assert clip_ok["citation"]["span"]["text"] == "Result: accuracy reached 94.2% on MMLU."
        assert clip_ok["citation"]["span"]["line_start"] == 2
        assert len(clip_ok["citation"]["file"]["hash"]["hex"]) == 64

        clip_err = client.execute(
            "science.corpus.clip_span",
            {"path": str(doc), "prefix": "DOES NOT EXIST", "suffix": "nope"},
        )
        assert clip_err["status"] == "error"
        assert clip_err["code"] == "no_match"

        # 5. Reconcile unknown op returns interrupted
        rec = client.request(
            "driver/reconcile",
            {"ops": [{"op_id": "op_ghost", "effect_id": "science.corpus.cas_sync", "cancelling": False}], "timeout_ms": 5000},
        )
        assert rec["result"]["results"] == [{"op_id": "op_ghost", "status": "interrupted"}]
    finally:
        t0 = time.monotonic()
        rc = client.close()
        elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 2.0


def test_subprocess_cas_mutations_queries_panels_buffers_and_scanner(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    config_dir = tmp_path / "cfg"
    client = SubprocessRpcClient(state_root=state_root, config_dir=config_dir, project="sci_proj")
    try:
        client.initialize_and_start()
        ck = "sess_corpus"

        # Register two sources + check duplicate detection
        r1 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "register_source",
                "payload": {
                    "title": "Training Compute-Optimal Large Language Models",
                    "authors": "Jordan Hoffmann, Sebastian Borgeaud",
                    "year": 2022,
                    "venue": "NeurIPS 2022",
                    "doi": "10.48550/arXiv.2203.15556",
                    "citations": 5180,
                    "abstract": "For every doubling of model size the number of training tokens should also be doubled (1.4T tokens).",
                    "tags": ["scaling-laws", "core"],
                    "pinned": True,
                },
            },
        )
        assert r1["mutated"] is True
        assert r1["extra"]["source_id"] == "src_01"
        assert r1["summary"]["source_ids"] == ["src_01"]

        r1_dup = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "register_source",
                "payload": {"title": "Duplicate", "doi": "https://doi.org/10.48550/arXiv.2203.15556"},
            },
        )
        assert r1_dup["mutated"] is False
        assert r1_dup["extra"]["duplicate"] is True

        r2 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "register_source",
                "payload": {
                    "title": "Data-Constrained Scaling Laws",
                    "authors": "Niklas Muennighoff",
                    "year": 2023,
                    "venue": "NeurIPS 2023",
                    "citations": 690,
                    "abstract": "Training for up to 4 epochs of repeated data yields negligible degradation.",
                    "tags": ["scaling-laws", "candidate"],
                },
            },
        )
        assert r2["extra"]["source_id"] == "src_02"

        # Optimistic concurrency expected_version conflict check
        conflict = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_source",
                "expected_version": 999,
                "payload": {"source_id": "src_01", "notes": "stale"},
            },
        )
        assert conflict["status"] == "conflict"
        assert conflict["expected_version"] == 999

        # Ingest fulltext via local file & reject binary PDF
        fake_pdf = tmp_path / "paper.pdf"
        fake_pdf.write_bytes(b"%PDF-1.7\n\x00binary")
        pdf_res = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {"source_id": "src_01", "kind": "fulltext", "path": str(fake_pdf)},
            },
        )
        assert pdf_res["is_error"] is True
        assert pdf_res["extra"]["code"] == "binary_pdf"

        ft_file = tmp_path / "chinchilla.md"
        ft_file.write_text(
            "# Chinchilla\n\n"
            "We train over 400 language models ranging from 70M to 16B parameters on 5 to 500 billion tokens. "
            "Our empirical frontier shows that parameters and tokens should scale equally (~20 tokens per parameter).\n\n"
            "Second paragraph discusses downstream evaluation across MMLU and BIG-bench.\n",
            encoding="utf-8",
        )
        ft_res = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {"source_id": "src_01", "kind": "fulltext", "path": str(ft_file)},
            },
        )
        assert ft_res["mutated"] is True
        assert ft_res["is_error"] is False

        # Verification ingest: 1-source auto-downgrades to partial, 2-source verifies!
        v_partial = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "ingest_verification",
                "payload": {
                    "source_id": "src_01",
                    "verification_status": "verified",
                    "sources_consulted": ["https://arxiv.org/abs/2203.15556"],
                    "reason": "Checked arXiv only.",
                },
            },
        )
        assert v_partial["extra"]["status"] == "partial"

        v_ok = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "ingest_verification",
                "payload": {
                    "source_id": "src_01",
                    "verification_status": "verified",
                    "sources_consulted": ["https://arxiv.org/abs/2203.15556", "https://api.crossref.org/works/10.48550/arXiv.2203.15556"],
                    "reason": "Cross-checked across arXiv and Crossref.",
                },
            },
        )
        assert v_ok["extra"]["status"] == "verified"

        # Attribute span with expand_paragraphs + literal start_text/end_text + update_claim_status
        sp1 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "attribute_span",
                "payload": {
                    "source_id": "src_01",
                    "claim": "Compute-optimal training uses ~20 tokens per parameter.",
                    "quote": "parameters and tokens should scale equally (~20 tokens per parameter).",
                    "expand_paragraphs": True,
                },
            },
        )
        assert sp1["mutated"] is True
        assert sp1["extra"]["span_id"] == "span_01"

        cs = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_claim_status",
                "payload": {
                    "span_id": "span_01",
                    "verification_status": "supported",
                    "verifier_notes": "Confirmed in Section 1.",
                },
            },
        )
        assert cs["mutated"] is True

        # Add research note & record reader run
        nt1 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "add_research_note",
                "payload": {
                    "title": "Scaling Frontier Synthesis",
                    "body": "Comparing [src_01] with [src_02] grounded by [span_01].",
                    "source_ids": ["src_01", "src_02"],
                },
            },
        )
        assert nt1["extra"]["note_id"] == "note_01"

        reader_info = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "get_source_for_reader", "args": {"source_id": "src_01"}},
        )
        assert reader_info["is_error"] is False
        assert reader_info["buffer_kind"] == "fulltext"
        assert "Chinchilla" in reader_info["text"]
        assert reader_info["can_resume_last"] is False

        # Abstract-only refusal vs opt-in
        reader_refused = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "get_source_for_reader", "args": {"source_id": "src_02"}},
        )
        assert reader_refused["is_error"] is True
        assert reader_refused["code"] == "abstract_only"

        reader_optin = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "get_source_for_reader",
                "args": {"source_id": "src_02", "allow_abstract_only": True},
            },
        )
        assert reader_optin["is_error"] is False
        assert reader_optin["buffer_kind"] == "abstract"

        # Record reader run and check can_resume_last becomes True
        client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "record_reader_run",
                "payload": {
                    "source_id": "src_01",
                    "job_id": "read_001",
                    "status": "completed",
                    "buffer_kind": "fulltext",
                    "question_count": 3,
                    "child_session_id": "child_read_1",
                    "text_sha256": reader_info["text_sha256"],
                    "summary": "Extracted scaling exponents.",
                },
            },
        )
        reader_info2 = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "get_source_for_reader", "args": {"source_id": "src_01"}},
        )
        assert reader_info2["can_resume_last"] is True
        assert reader_info2["last_reader_session_id"] == "child_read_1"

        # Plan scan -> validate output -> format results -> save_scan_fields -> query with where/sort_by/group_by
        plan_res = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "plan_scan",
                "args": {
                    "prompt": "Classify scaling law focus area and relevance score 1-5.",
                    "schema": {"relevant": "bool", "relevance_score": "int", "focus_area": ["compute", "data"]},
                    "sort_by": "-relevance_score",
                    "group_by": "focus_area",
                },
            },
        )
        assert plan_res["is_error"] is False
        assert plan_res["plan_id"].startswith("scanplan_")
        assert len(plan_res["items"]) == 2
        assert "DRY RUN" in plan_res["text"]

        val_ok = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "validate_scan_output",
                "args": {
                    "raw_text": '```json\n{"relevant": true, "relevance_score": 5, "focus_area": "compute"}\n```',
                    "json_schema": plan_res["plan"]["json_schema"],
                },
            },
        )
        assert val_ok["valid"] is True

        val_bad = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "validate_scan_output",
                "args": {
                    "raw_text": '{"relevant": "yes", "relevance_score": 5, "focus_area": "compute"}',
                    "json_schema": plan_res["plan"]["json_schema"],
                },
            },
        )
        assert val_bad["valid"] is False

        fmt_res = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "format_scan_results",
                "args": {
                    "plan_id": plan_res["plan_id"],
                    "prompt": plan_res["plan"]["prompt"],
                    "json_schema": plan_res["plan"]["json_schema"],
                    "filter_field": "relevant",
                    "sort_by": "-relevance_score",
                    "group_by": "focus_area",
                    "results": [
                        {
                            "source_id": "src_01",
                            "title": "Training Compute-Optimal Large Language Models",
                            "year": 2022,
                            "citations": 5180,
                            "data": {"relevant": True, "relevance_score": 5, "focus_area": "compute"},
                        },
                        {
                            "source_id": "src_02",
                            "title": "Data-Constrained Scaling Laws",
                            "year": 2023,
                            "citations": 690,
                            "data": {"relevant": True, "relevance_score": 4, "focus_area": "data"},
                        },
                    ],
                },
            },
        )
        assert fmt_res["matched_ids"] == ["src_01", "src_02"]
        assert "### compute (1; 1 matched)" in fmt_res["results_buffer_markdown"]

        # Persist scan fields without downgrading src_01's verified status!
        save_f = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "save_scan_fields",
                "payload": {
                    "source_ids": ["src_01", "src_02"],
                    "add_tags": ["triaged"],
                    "fields_by_source": fmt_res["fields_by_source"],
                },
            },
        )
        assert save_f["mutated"] is True
        assert save_f["summary"]["stats"]["verified_sources"] == 1

        # Query list_sources with AST where + sort_by + group_by + breakdown histograms
        ls_res = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "list_sources",
                "args": {
                    "where": "relevance_score >= 4 and reader_count >= 1",
                    "sort_by": "-relevance_score",
                    "group_by": "focus_area",
                },
            },
        )
        assert ls_res["matched_ids"] == ["src_01"]
        assert "### compute (1)" in ls_res["text"]
        assert "Coverage: 1 verified (1 read, 1 w/ spans)" in ls_res["text"]

        # Query get_source & search_corpus
        gs_res = client.execute("science.corpus.query", {"corpus_key": ck, "action": "get_source", "args": {"source_id": "src_01"}})
        assert "ref_src_01_fulltext" in gs_res["text"]
        assert "focus_area" in gs_res["text"]

        sc_res = client.execute(
            "science.corpus.query",
            {
                "corpus_key": ck,
                "action": "search_corpus",
                "args": {"pattern": "20 tokens per parameter", "scope": "all", "literal": True},
            },
        )
        assert sc_res["total_hits"] >= 2  # fulltext + span

        # Virtual buffers (all 7 types)
        for bid, needle in (
            ("science_sources", "Training Compute-Optimal"),
            ("science_spans", "span_01"),
            ("science_notes", "Scaling Frontier Synthesis"),
            ("ref_src_01_fulltext", "400 language models"),
            ("ref_src_01_abstract", "1.4T tokens"),
            ("scispan_span_01", "azo.science-span"),
            ("scinote_note_01", "Scaling Frontier Synthesis"),
        ):
            vb = client.execute(
                "science.corpus.query",
                {"corpus_key": ck, "action": "render_virtual_buffer", "args": {"buffer_id": bid}},
            )
            assert vb["exists"] is True, bid
            assert needle in vb["text"], (bid, vb["text"])

        # UI-agnostic corpus snapshot for WASM `ui:panels-v2` builders + on-demand `detail_snapshot`
        snap = client.execute("science.corpus.query", {"corpus_key": ck, "action": "panel_snapshot"})
        assert snap["is_error"] is False
        assert snap["source_ids"] == ["src_01", "src_02"]
        assert len(snap["sources"]) == 2
        assert len(snap["spans"]) == 1
        assert len(snap["notes"]) == 1
        assert "src_01" in snap["detail_sources"]
        assert "src_01" in snap["bibtex_by_source"]
        assert "@inproceedings{" in snap["bibtex_document"]

        det_src = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "detail_snapshot", "item_id": "src_01", "kind": "source"},
        )
        assert det_src["found"] is True
        assert det_src["kind"] == "source"
        assert "1.4T tokens" in det_src["source"]["abstract"]
        assert len(det_src["spans"]) == 1
        assert len(det_src["notes"]) == 1
        assert "@inproceedings{" in det_src["bibtex"]

        det_span = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "detail_snapshot", "item_id": "span_01", "kind": "span"},
        )
        assert det_span["found"] is True
        assert det_span["kind"] == "span"
        assert det_span["source"]["id"] == "src_01"

        det_note = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "detail_snapshot", "item_id": "note_01", "kind": "note"},
        )
        assert det_note["found"] is True
        assert det_note["kind"] == "note"
        assert det_note["note"]["id"] == "note_01"

        det_bib = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "detail_snapshot", "item_id": "__bibtex__", "kind": "bibtex"},
        )
        assert det_bib["kind"] == "bibtex"
        assert det_bib["source_count"] == 2
        assert "@inproceedings{" in det_bib["bibtex_document"]

        exp = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "expand_citations", "args": {"text": "See [src_01, span_01] and [src_99]."}},
        )
        assert "[src_01](azo://panel/science.sources/item/src_01)" in exp["text"]
        assert "[span_01](azo://panel/science.sources/tab/claims/item/span_01)" in exp["text"]
        assert "[src_99]" in exp["text"]

        bib_path = tmp_path / "out.bib"
        bib = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "export_bibtex", "args": {"export_path": str(bib_path)}},
        )
        assert bib["count"] == 2
        assert "@inproceedings{" in bib["bibtex"]
        assert bib_path.is_file()

        # CAS sync fast-path (unchanged) + render_buffers + include_panel_snapshot
        sync1 = client.execute(
            "science.corpus.cas_sync",
            {
                "corpus_key": ck,
                "known_version": 0,
                "include_panel_snapshot": True,
                "render_buffers": ["science_sources"],
            },
        )
        assert sync1["exists"] is True
        assert sync1["unchanged"] is False
        assert "science_sources" in sync1["rendered_buffers"]
        assert sync1["panel_snapshot"]["source_ids"] == ["src_01", "src_02"]
        assert len(sync1["panel_snapshot"]["sources"]) == 2

        blob_shas = {k: __import__("hashlib").sha256(v.encode("utf-8")).hexdigest() for k, v in sync1["blobs"].items()}
        sync2 = client.execute(
            "science.corpus.cas_sync",
            {
                "corpus_key": ck,
                "known_version": sync1["cas_version"],
                "known_blob_shas": blob_shas,
                "include_panel_snapshot": True,
            },
        )
        assert sync2["unchanged"] is True
        assert sync2["panel_snapshot"]["source_ids"] == ["src_01", "src_02"]

        # CAS sync on non-existent corpus with include_panel_snapshot returns valid empty snapshot
        sync_empty = client.execute(
            "science.corpus.cas_sync",
            {"corpus_key": "never_created_corpus", "known_version": 0, "include_panel_snapshot": True},
        )
        assert sync_empty["exists"] is False
        assert sync_empty["panel_snapshot"]["sources"] == []
        assert sync_empty["panel_snapshot"]["stats"]["sources"] == 0

        # batch_toggle_verified sets all selected sources -> verified, then back -> unverified
        bt1 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {
                    "action": "batch_toggle_verified",
                    "target_ids": ["src_01", "src_02"],
                    "actor": "human",
                },
                "include_panel_snapshot": True,
            },
        )
        assert bt1["mutated"] is True
        assert all(s["verification_status"] == "verified" for s in bt1["panel_snapshot"]["sources"])
        bt2 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {
                    "action": "batch_toggle_verified",
                    "target_ids": ["src_01", "src_02"],
                    "actor": "human",
                },
                "include_panel_snapshot": True,
            },
        )
        assert bt2["mutated"] is True
        assert all(s["verification_status"] == "unverified" for s in bt2["panel_snapshot"]["sources"])
        # Restore src_01 to verified for downstream protected-delete assertions
        client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_status",
                "payload": {"target_ids": ["src_01"], "status": "verified", "actor": "human"},
            },
        )

        # Save corpus + list_corpora + export_corpus_inspector + import_corpus into fresh corpus
        saved = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": ck, "op": "save_corpus", "payload": {"target_corpus_key": "snap_v1"}},
        )
        assert saved["mutated"] is True
        lc = client.execute("science.corpus.query", {"corpus_key": ck, "action": "list_corpora"})
        assert any(c["corpus_key"] == "snap_v1" for c in lc["corpora"])
        insp = client.execute("science.corpus.query", {"corpus_key": ck, "action": "export_corpus_inspector"})
        assert "snap_v1" in insp["body"]

        imp = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": "fresh_session", "op": "import_corpus", "payload": {"source_corpus_key": "snap_v1", "mode": "replace"}},
        )
        assert imp["extra"]["added_sources"] == 2
        assert imp["extra"]["added_spans"] == 1
        assert imp["extra"]["added_notes"] == 1

        # Protected batch remove_source refuses verified/spanned src_01 without force
        rm_refused = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": ck, "op": "remove_source", "payload": {"where": "year >= 2020"}},
        )
        assert rm_refused["is_error"] is True
        assert "Refused batch removal" in rm_refused["result_text"]

        # Panel mutation aliases: toggle_pin, cycle_verification, delete_span_buffer
        tp = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": ck, "op": "toggle_pin", "payload": {"source_id": "src_01"}},
        )
        assert tp["mutated"] is True
        ds = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": ck, "op": "delete_span_buffer", "payload": {"buffer_id": "scispan_span_01"}},
        )
        assert ds["summary"]["span_ids"] == []

        # Verifier pool FIFO queueing, set_limit, release, claim_next, reconcile
        client.execute(
            "science.corpus.verifier_pool",
            {"root_session_id": "tree_1", "corpus_key": ck, "action": "set_limit", "limit": 1},
        )
        acq1 = client.execute(
            "science.corpus.verifier_pool",
            {
                "root_session_id": "tree_1",
                "corpus_key": ck,
                "action": "acquire",
                "job_id": "vj_1",
                "source_id": "src_01",
                "owner_session_id": "tree_1",
                "child_session_id": "verif_1",
            },
        )
        assert acq1["status"] == "launch"
        assert acq1["active_count"] == 1

        acq2 = client.execute(
            "science.corpus.verifier_pool",
            {
                "root_session_id": "tree_1",
                "corpus_key": ck,
                "action": "acquire",
                "job_id": "vj_2",
                "source_id": "src_02",
                "owner_session_id": "tree_1",
                "child_session_id": "verif_2",
            },
        )
        assert acq2["status"] == "queued"
        assert acq2["position"] == 1

        rel = client.execute(
            "science.corpus.verifier_pool",
            {"root_session_id": "tree_1", "corpus_key": ck, "action": "release", "job_id": "vj_1", "owner_session_id": "tree_1"},
        )
        assert rel["released"] is True
        assert rel["owner_has_queued"] is True

        claimed = client.execute(
            "science.corpus.verifier_pool",
            {"root_session_id": "tree_1", "corpus_key": ck, "action": "acquire", "owner_session_id": "tree_1"},
        )
        assert len(claimed["claimed"]) == 1
        assert claimed["claimed"][0]["job_id"] == "vj_2"

        reconciled = client.execute(
            "science.corpus.verifier_pool",
            {"root_session_id": "tree_1", "corpus_key": ck, "action": "reconcile", "owner_session_id": "tree_1", "live_job_ids": []},
        )
        assert reconciled["removed"] == 1
        assert reconciled["active_count"] == 0
    finally:
        assert client.close() == 0


def test_subprocess_downgrade_stale_spans_exact_file_demo_and_legacy_migration(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    config_dir = tmp_path / "cfg"
    client = SubprocessRpcClient(state_root=state_root, config_dir=config_dir, project="edge_proj")
    try:
        client.initialize_and_start()

        # 1. Legacy pre-CAS manifest migration (no cas_version) + transcript mirroring during cas_sync
        legacy_dir = state_root / "projects" / "edge_proj" / "plugins" / "science-workbench" / "corpora" / "legacy_corp"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        (legacy_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "azo.science-corpus",
                    "version": 1,
                    "corpus_key": "legacy_corp",
                    "sources": {"src_01": {"id": "src_01", "title": "Legacy Paper", "status": "verified"}},
                    "spans": {},
                    "notes": {},
                    "next_source_num": 2,
                }
            ),
            encoding="utf-8",
        )
        mig = client.execute(
            "science.corpus.cas_sync",
            {
                "corpus_key": "legacy_corp",
                "known_version": 0,
                "mirror_transcript_session_id": "legacy_sess",
                "mirror_transcript_text": "# Mirrored\nDiscussion context.",
            },
        )
        assert mig["exists"] is True
        assert mig["cas_version"] == 1
        assert mig["summary"]["source_ids"] == ["src_01"]
        tr = client.execute(
            "science.corpus.transcript",
            {"action": "read", "parent_session_id": "legacy_sess"},
        )
        assert tr["found"] is True
        assert "Discussion context." in tr["text"]

        # 2. populate_demo + substantive edit downgrade + stale span invalidation + exact_file span
        ck = "demo_corp"
        demo = client.execute("science.corpus.cas_mutate", {"corpus_key": ck, "op": "populate_demo", "payload": {}})
        assert demo["mutated"] is True
        assert demo["summary"]["stats"]["sources"] == 6
        assert demo["summary"]["stats"]["spans"] == 4
        assert demo["summary"]["stats"]["notes"] == 3

        # Set fulltext on src_01 and anchor spans via start_text/end_text and exact_file
        client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {
                    "source_id": "src_01",
                    "kind": "fulltext",
                    "text": "Section 1: Alpha baseline achieves 81.0%.\nSection 2: Beta model achieves 92.5% accuracy.\n",
                },
            },
        )
        sp_lit = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "attribute_span",
                "payload": {
                    "source_id": "src_01",
                    "claim": "Beta achieves 92.5% accuracy.",
                    "start_text": "Section 2: Beta model",
                    "end_text": "92.5% accuracy.",
                },
            },
        )
        assert sp_lit["mutated"] is True
        sp_id = sp_lit["extra"]["span_id"]

        aux_file = tmp_path / "table.txt"
        aux_file.write_text("Header\nTable 1: F1 = 0.941 across 5 seeds.\nFooter\n", encoding="utf-8")
        sp_file = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "attribute_span",
                "payload": {
                    "source_id": "src_01",
                    "claim": "Table 1 reports F1 = 0.941.",
                    "path": str(aux_file),
                    "prefix": "Table 1:",
                    "suffix": "5 seeds.",
                },
            },
        )
        assert sp_file["mutated"] is True

        # Replace fulltext so sp_lit becomes STALE and quote is cleared
        repl = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {
                    "source_id": "src_01",
                    "kind": "fulltext",
                    "text": "Completely replaced document without the prior results section.\n",
                },
            },
        )
        assert sp_id in repl["extra"]["stale_spans"]

        # Refuses marking stale span as supported
        bad_claim = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_claim_status",
                "payload": {"span_id": sp_id, "verification_status": "supported"},
            },
        )
        assert bad_claim["is_error"] is True
        assert "stale" in bad_claim["result_text"].lower()

        # Substantive edit downgrades verified src_02 -> unverified
        dg = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_source",
                "payload": {"source_id": "src_02", "venue": "NeurIPS 2022 (Revised)"},
            },
        )
        assert dg["extra"]["downgraded"] is True

        # Batch update_source dry_run + live mutation + force remove_source
        dry_u = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_source",
                "payload": {"where": "year >= 2023", "add_tags": ["recent"], "dry_run": True},
            },
        )
        assert dry_u["mutated"] is False
        assert "DRY RUN:" in dry_u["result_text"]

        live_u = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "update_source",
                "payload": {
                    "where": "year >= 2023",
                    "add_tags": ["recent"],
                    "fields": '{"bucket": "modern"}',
                },
            },
        )
        assert live_u["mutated"] is True

        cyc = client.execute(
            "science.corpus.cas_mutate",
            {"corpus_key": ck, "op": "cycle_verification", "payload": {"source_id": "src_06"}},
        )
        assert cyc["mutated"] is True
        assert cyc["extra"]["status"] == "verified"

        rm_force = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "remove_source",
                "payload": {"where": "bucket == 'modern'", "force": True},
            },
        )
        assert rm_force["mutated"] is True
        assert len(rm_force["extra"]["removed_ids"]) >= 2
    finally:
        assert client.close() == 0


# ---------------------------------------------------------------------------
# In-Process Piped Driver Tests: Mocked DB Search + Dual-Pool Isolation + Cancel
# ---------------------------------------------------------------------------


def _run_piped_driver(
    *,
    http_get: Any,
    arxiv_delay_s: float = 0.0,
) -> tuple[Any, Any, queue.Queue[dict[str, Any]], threading.Thread]:
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    stdin_fh = os.fdopen(in_r, "rb", buffering=0)
    stdout_fh = os.fdopen(out_w, "wb", buffering=0)
    writer_fh = os.fdopen(in_w, "wb", buffering=0)
    reader_fh = os.fdopen(out_r, "rb", buffering=0)

    drv = ScienceIpcDriver(
        stdin=stdin_fh,
        stdout=stdout_fh,
        http_get=http_get,
        arxiv_delay_s=arxiv_delay_s,
    )
    server_t = threading.Thread(target=drv.serve_forever, daemon=True)
    server_t.start()

    inbound: queue.Queue[dict[str, Any]] = queue.Queue()

    def _read_out() -> None:
        try:
            while True:
                line = reader_fh.readline()
                if not line:
                    break
                inbound.put(json.loads(line.decode("utf-8")))
        finally:
            reader_fh.close()

    threading.Thread(target=_read_out, daemon=True).start()
    return writer_fh, inbound, server_t, (stdin_fh, stdout_fh)


def _send_pipe(writer_fh: Any, msg: dict[str, Any]) -> None:
    writer_fh.write((json.dumps(msg) + "\n").encode("utf-8"))
    writer_fh.flush()


def test_db_search_openalex_arxiv_crossref_datacite_rocchio_and_rrf(tmp_path: Path) -> None:
    def _mock_http_get(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        del headers, timeout
        if "api.openalex.org/works?" in url and "search=" in url:
            body = {
                "meta": {"count": 2},
                "results": [
                    {
                        "id": "https://openalex.org/W1001",
                        "display_name": "Llama 2: Open Foundation Language Models",
                        "publication_year": 2023,
                        "cited_by_count": 4000,
                        "doi": "https://doi.org/10.48550/arXiv.2307.09288",
                        "authorships": [{"author": {"display_name": "Hugo Touvron"}}],
                        "primary_location": {"source": {"display_name": "arXiv"}},
                        "abstract_inverted_index": {
                            "Compute": [0],
                            "optimal": [1],
                            "scaling": [2],
                            "laws": [3],
                            "for": [4],
                            "open": [5],
                            "models.": [6],
                        },
                        "referenced_works": ["https://openalex.org/W9999"],
                    },
                    {
                        "id": "https://openalex.org/W1002",
                        "display_name": "Llama 3: Open Foundation Language Models",
                        "publication_year": 2024,
                        "cited_by_count": 2000,
                        "doi": "https://doi.org/10.48550/arXiv.2407.21783",
                        "authorships": [{"author": {"display_name": "Meta AI"}}],
                        "primary_location": {"source": {"display_name": "arXiv"}},
                        "abstract_inverted_index": {"Overtrained": [0], "scaling": [1], "tokens.": [2]},
                        "referenced_works": [],
                    },
                ],
            }
            return 200, json.dumps(body).encode("utf-8"), {"content-type": "application/json"}
        if "export.arxiv.org/api/query" in url:
            xml = """<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
              <opensearch:totalResults>1</opensearch:totalResults>
              <entry>
                <id>http://arxiv.org/abs/2307.09288v2</id>
                <title>Llama 2: Open Foundation Language Models</title>
                <summary>Compute optimal scaling laws for open models from arXiv.</summary>
                <published>2023-07-18T00:00:00Z</published>
                <author><name>Hugo Touvron</name></author>
              </entry>
            </feed>"""
            return 200, xml.encode("utf-8"), {"content-type": "application/atom+xml"}
        if "api.crossref.org/works/10.5281%2Fzenodo.12345" in url:
            return 404, b"not found", {}
        if "api.datacite.org/dois/10.5281%2Fzenodo.12345" in url:
            dc = {
                "data": {
                    "attributes": {
                        "doi": "10.5281/zenodo.12345",
                        "titles": [{"title": "Zenodo Benchmark Dataset"}],
                        "creators": [{"name": "Jane Doe"}],
                        "publicationYear": 2025,
                        "publisher": "Zenodo",
                        "descriptions": [{"description": "Open benchmark dataset for scaling analysis."}],
                        "url": "https://zenodo.org/records/12345",
                    }
                }
            }
            return 200, json.dumps(dc).encode("utf-8"), {"content-type": "application/json"}
        return 200, json.dumps({"meta": {"count": 0}, "results": []}).encode("utf-8"), {}

    writer, inbound, server_t, fhs = _run_piped_driver(http_get=_mock_http_get, arxiv_delay_s=0.0)
    try:
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocol_version": 1, "session_id": "s1", "driver_id": "d1", "effects": list(ALL_EFFECTS), "posts": []},
            },
        )
        assert inbound.get(timeout=5)["result"]["protocol_version"] == 1
        _send_pipe(writer, {"jsonrpc": "2.0", "method": "driver/start", "params": {}})

        # Seed a verified positive corpus source to exercise Rocchio LOO + RRF reranking
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "driver/execute",
                "params": {
                    "op_id": "op_seed",
                    "effect_id": "science.corpus.cas_mutate",
                    "req": {
                        "state_root": str(tmp_path),
                        "project_name": "p1",
                        "corpus_key": "c1",
                        "op": "register_source",
                        "payload": {
                            "title": "Compute Optimal Scaling Laws",
                            "abstract": "Compute optimal scaling laws for open models and training tokens.",
                            "pinned": True,
                        },
                    },
                },
            },
        )
        assert inbound.get(timeout=5)["result"] == {"ok": True}
        assert inbound.get(timeout=5)["params"]["outcome"]["status"] == "completed"

        # Execute search_databases across OpenAlex + arXiv (verifies dedup + numeral veto + progress + RRF!)
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "driver/execute",
                "params": {
                    "op_id": "op_db1",
                    "effect_id": "science.corpus.db_search",
                    "req": {
                        "state_root": str(tmp_path),
                        "project_name": "p1",
                        "corpus_key": "c1",
                        "op": "search_databases",
                        "payload": {
                            "query": "scaling laws",
                            "sources": ["openalex", "arxiv"],
                            "sort": "corpus",
                            "tags": ["harvest"],
                        },
                    },
                },
            },
        )
        assert inbound.get(timeout=5)["result"] == {"ok": True}
        progress_items = []
        term_msg = None
        for _ in range(10):
            m = inbound.get(timeout=5)
            if m.get("method") == "driver/progress":
                progress_items.append(m["params"]["item"])
            elif m.get("method") == "driver/terminal":
                term_msg = m
                break
        assert term_msg is not None
        assert len(progress_items) >= 1
        res = term_msg["params"]["outcome"]["res"]
        assert res["is_error"] is False
        # Llama 2 (OpenAlex+arXiv deduped into 1) + Llama 3 (numeral signature veto prevents merge!) = 2 new sources
        assert len(res["extra"]["ingested_ids"]) == 2
        assert "search_databases: +2 new unverified source(s)" in res["summary_text"]
        assert "| Source |" in res["results_buffer_markdown"]

        # Execute search_doi with Crossref 404 -> DataCite fallback!
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "driver/execute",
                "params": {
                    "op_id": "op_doi1",
                    "effect_id": "science.corpus.db_search",
                    "req": {
                        "state_root": str(tmp_path),
                        "project_name": "p1",
                        "corpus_key": "c1",
                        "op": "search_doi",
                        "payload": {"doi": "10.5281/zenodo.12345"},
                    },
                },
            },
        )
        assert inbound.get(timeout=5)["result"] == {"ok": True}
        term_doi = None
        for _ in range(10):
            m = inbound.get(timeout=5)
            if m.get("method") == "driver/terminal":
                term_doi = m
                break
        assert term_doi is not None
        doi_res = term_doi["params"]["outcome"]["res"]
        assert len(doi_res["extra"]["ingested_ids"]) == 1
        assert "Zenodo Benchmark Dataset" in doi_res["summary_text"]

        _send_pipe(writer, {"jsonrpc": "2.0", "method": "driver/close", "params": {"mode": "terminate"}})
        writer.close()
        server_t.join(timeout=3.0)
    finally:
        for fh in fhs:
            try:
                fh.close()
            except Exception:
                pass


def test_dual_pool_isolation_and_cancel_with_reconcile(tmp_path: Path) -> None:
    """Verify slow HTTP db_search never blocks local CAS ops, reports still_active in reconcile, and cancels cleanly."""
    http_entered = threading.Event()
    http_release = threading.Event()

    def _blocking_http(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes, dict[str, str]]:
        del url, headers, timeout
        http_entered.set()
        http_release.wait(timeout=5.0)
        return 200, json.dumps({"meta": {"count": 0}, "results": []}).encode("utf-8"), {}

    writer, inbound, server_t, fhs = _run_piped_driver(http_get=_blocking_http, arxiv_delay_s=0.0)
    try:
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocol_version": 1, "session_id": "s2", "driver_id": "d2", "effects": list(ALL_EFFECTS), "posts": []},
            },
        )
        assert inbound.get(timeout=5)["result"]["protocol_version"] == 1

        # Start slow HTTP op
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "driver/execute",
                "params": {
                    "op_id": "op_slow_http",
                    "effect_id": "science.corpus.db_search",
                    "req": {
                        "state_root": str(tmp_path),
                        "project_name": "p2",
                        "corpus_key": "c2",
                        "op": "search_databases",
                        "payload": {"query": "slow", "sources": ["openalex"]},
                    },
                },
            },
        )
        assert http_entered.wait(timeout=5.0)

        # Dispatch fast local CAS query while HTTP op is blocked -> must settle immediately!
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "driver/execute",
                "params": {
                    "op_id": "op_fast_cas",
                    "effect_id": "science.corpus.query",
                    "req": {
                        "state_root": str(tmp_path),
                        "project_name": "p2",
                        "corpus_key": "c2",
                        "action": "list_sources",
                    },
                },
            },
        )
        saw_fast_terminal = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not saw_fast_terminal:
            m = inbound.get(timeout=3.0)
            if m.get("method") == "driver/terminal" and m["params"]["op_id"] == "op_fast_cas":
                assert m["params"]["outcome"]["status"] == "completed"
                saw_fast_terminal = True
        assert saw_fast_terminal

        # Reconcile reports op_slow_http as still_active
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "driver/reconcile",
                "params": {
                    "ops": [{"op_id": "op_slow_http", "effect_id": "science.corpus.db_search", "cancelling": False}],
                    "timeout_ms": 5000,
                },
            },
        )
        rec_msg = None
        while rec_msg is None:
            m = inbound.get(timeout=3.0)
            if m.get("id") == 4:
                rec_msg = m
        assert rec_msg["result"]["results"] == [{"op_id": "op_slow_http", "status": "still_active"}]

        # Cancel op_slow_http and release HTTP mock -> must settle as cancelled!
        _send_pipe(
            writer,
            {
                "jsonrpc": "2.0",
                "method": "driver/cancel",
                "params": {"op_id": "op_slow_http", "effect_id": "science.corpus.db_search"},
            },
        )
        http_release.set()

        cancel_term = None
        while cancel_term is None:
            m = inbound.get(timeout=3.0)
            if m.get("method") == "driver/terminal" and m["params"]["op_id"] == "op_slow_http":
                cancel_term = m
        assert cancel_term["params"]["outcome"] == {"status": "cancelled"}

        _send_pipe(writer, {"jsonrpc": "2.0", "method": "driver/close", "params": {"mode": "terminate"}})
        writer.close()
        server_t.join(timeout=3.0)
    finally:
        http_release.set()
        for fh in fhs:
            try:
                fh.close()
            except Exception:
                pass


def test_span_panel_actions_and_custom_actor_reason(tmp_path: Path) -> None:
    """Verify span_* cycling (skipping stale), custom actor/reason, and span->source resolution."""
    state_root = tmp_path / "state"
    config_dir = tmp_path / "config"
    ck = "span_panel_ck"
    client = SubprocessRpcClient(state_root=state_root, config_dir=config_dir)
    try:
        client.initialize_and_start()
        reg = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "register_source",
                "payload": {
                    "title": "Attention Is All You Need",
                    "authors": "Vaswani et al.",
                    "year": 2017,
                },
            },
        )
        assert reg["mutated"] is True
        sid = reg["extra"]["source_id"]

        ft = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {
                    "source_id": sid,
                    "kind": "fulltext",
                    "text": "The Transformer dispenses with recurrence and convolutions entirely.",
                },
            },
        )
        assert ft["mutated"] is True

        sp = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "attribute_span",
                "payload": {
                    "source_id": sid,
                    "claim": "Transformer avoids recurrence.",
                    "quote": "dispenses with recurrence and convolutions entirely.",
                },
            },
        )
        span_id = sp["extra"]["span_id"]

        # 1. Cycle span status: unverified -> supported -> disputed -> unverified
        c1 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {
                    "action": "cycle_status",
                    "target_ids": [span_id],
                    "actor": "human",
                    "reason": "Checked table 1.",
                },
            },
        )
        assert c1["mutated"] is True
        assert c1["extra"]["status"] == "supported"
        assert c1["extra"]["updated_spans"] == 1

        c2 = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {"action": "cycle_status", "target_ids": [span_id]},
            },
        )
        assert c2["extra"]["status"] == "disputed"

        # 2. Custom actor/reason honored on source cycle_status
        cs = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {
                    "action": "cycle_status",
                    "target_ids": [sid],
                    "actor": "human",
                    "reason": "Manual audit override",
                },
            },
        )
        assert cs["extra"]["status"] == "verified"
        src_detail = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "get_source", "args": {"source_id": sid}},
        )
        vlog = src_detail["source"]["verification_log"][-1]
        assert vlog["actor"] == "human"
        assert vlog["reason"] == "Manual audit override"

        # 3. export_bibtex and get_source_for_reader resolve span_* -> parent source_id
        bib = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "export_bibtex", "args": {"source_ids": [span_id]}},
        )
        assert bib["count"] == 1
        assert "Attention Is All You Need" in bib["bibtex"]

        rdr = client.execute(
            "science.corpus.query",
            {"corpus_key": ck, "action": "get_source_for_reader", "args": {"source_id": span_id}},
        )
        assert rdr["is_error"] is False
        assert rdr["source"]["id"] == sid
        assert "dispenses with recurrence" in rdr["text"]

        # 4. Stale span is skipped on cycle_status
        client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "set_source_text",
                "payload": {
                    "source_id": sid,
                    "kind": "fulltext",
                    "text": "Completely unrelated replacement text.",
                },
            },
        )
        c_stale = client.execute(
            "science.corpus.cas_mutate",
            {
                "corpus_key": ck,
                "op": "panel_mutation",
                "payload": {"action": "cycle_status", "target_ids": [span_id]},
            },
        )
        assert c_stale["mutated"] is False
        assert c_stale["extra"]["skipped_stale"] == 1
    finally:
        client.close()

