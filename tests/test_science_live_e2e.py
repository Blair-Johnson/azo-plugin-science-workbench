"""Real live-subprocess E2E test for Science Workbench + core agent-zoo integration.

Launches real ``agent_zoo.host.runner --mode science`` OS subprocesses over real WebSockets,
real ``science-verifier`` and ``science-reader`` child OS subprocesses via ``AgentZooSessionDriver``,
real on-disk corpus/config persistence, real ``USER_RENDER_CHANNEL`` citation expansion on
``core.transcript``, and real ``ui.action(ask_interactive)`` -> ``core.attach`` handoff to a live
interactive ``science-reader`` WebSocket session.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import aiohttp
import pytest
import yaml

from agent_zoo.host.registry import get_live_session, list_live_sessions
from agent_zoo.testing.wire_contract import validate_modern_core_attach

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_ZOO_ROOT = REPO_ROOT.parent / "agent-zoo"
_BUF_ID_RE = re.compile(r"\bbuf_[0-9a-f]{6,}\b")


class _ScriptedOpenAIServer:
    """Deterministic local OpenAI-compatible HTTP server for live E2E subprocess testing."""

    def __init__(self, handler_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self._handler_fn = handler_fn
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                with server_ref._lock:
                    server_ref.requests.append(payload)
                reply = server_ref._handler_fn(payload)
                msg_content = reply.get("content", "")
                tool_calls = reply.get("tool_calls") or []
                finish_reason = "tool_calls" if tool_calls else "stop"
                message: dict[str, Any] = {"role": "assistant", "content": msg_content}
                if tool_calls:
                    message["tool_calls"] = tool_calls
                body = json.dumps(
                    {
                        "id": "chatcmpl-science-e2e",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "mock-model",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self.api_base = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _ScriptedOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _tool_names(payload: dict[str, Any]) -> set[str]:
    return {
        str((t.get("function") or {}).get("name") or "")
        for t in (payload.get("tools") or [])
        if isinstance(t, dict)
    }


def _all_text(messages: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for msg in messages:
        c = msg.get("content")
        if isinstance(c, str):
            out.append(c)
    return "\n".join(out)


def _find_buf_ids(messages: list[dict[str, Any]]) -> list[str]:
    found: list[str] = []
    for msg in messages:
        if msg.get("role") == "tool":
            for m in _BUF_ID_RE.findall(str(msg.get("content") or "")):
                if m not in found:
                    found.append(m)
    return found


def _write_e2e_config(tmp_path: Path, *, api_base: str, local_root: Path) -> Path:
    cfg_path = tmp_path / "e2e_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "llm": {
                    "default": "scripted-model",
                    "models": {
                        "scripted-model": {
                            "context_window_tokens": 128_000,
                            "litellm": {
                                "request": {
                                    "model": "openai/mock-model",
                                    "api_base": api_base,
                                    "api_key": "test-key",
                                    "stream": False,
                                }
                            },
                        }
                    },
                },
                "default": {"initial_pace": "interactive"},
                "context_compaction": {"enabled": False},
                "persistence": {
                    "local_state_root": str(local_root),
                    "shutdown_quiesce_budget_seconds": 0.2,
                },
            }
        ),
        encoding="utf-8",
    )
    return cfg_path


def _runner_env(state_root: Path, local_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    src_entries = [str(AGENT_ZOO_ROOT / "src")]
    if env.get("PYTHONPATH"):
        src_entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(src_entries)
    env["AGENT_ZOO_HOME"] = str(state_root)
    env["AGENT_ZOO_STATE_ROOT"] = str(state_root)
    env["AGENT_ZOO_LOCAL_STATE_ROOT"] = str(local_root)
    env["AGENT_ZOO_BACKEND_PYTHON"] = sys.executable
    return env


def _wait_ready(proc: subprocess.Popen[str], ready_file: Path, *, timeout_s: float = 25.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while not ready_file.is_file():
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise AssertionError(
                f"Runner exited ({proc.returncode}) before ready:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {ready_file}")
        time.sleep(0.05)
    return json.loads(ready_file.read_text(encoding="utf-8"))


def _terminate_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


async def _ws_drive(
    ws_url: str,
    *,
    send_frames: list[dict[str, Any]] | None = None,
    stop_when: Callable[[dict[str, Any]], bool],
    timeout_s: float = 35.0,
) -> dict[str, Any]:
    collected: dict[str, Any] = {"state": {}, "transcript_items": [], "notices": []}
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(ws_url, timeout=aiohttp.ClientWSTimeout(ws_close=10.0)) as ws:
            hello = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
            assert hello["type"] == "hello"
            await ws.send_json(
                {
                    "type": "subscribe",
                    "render_channels": ["user"],
                    "state_keys": ["core.meta", "core.status", "core.attach", "core.commands"],
                    "state_prefixes": ["ui."],
                    "event_streams": ["core", "core.transcript"],
                    "transcript_hydration": {"mode": "chunked-v1"},
                }
            )
            for frame in send_frames or ():
                await ws.send_json(frame)

            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if stop_when(collected):
                    return collected
                rem = max(0.05, min(0.5, deadline - time.monotonic()))
                try:
                    msg = await ws.receive(timeout=rem)
                except asyncio.TimeoutError:
                    if stop_when(collected):
                        return collected
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                data = json.loads(msg.data)
                mtype = data.get("type")
                if mtype == "state":
                    key = data.get("key")
                    if key:
                        collected["state"][key] = data.get("value")
                elif mtype == "event":
                    ev_type = data.get("event_type") or ""
                    payload = data.get("payload") or {}
                    if ev_type == "notice":
                        collected["notices"].append(str(payload.get("text") or ""))
                    elif data.get("stream") == "core.transcript":
                        for key in ("items", "added", "updated"):
                            if isinstance(payload.get(key), list):
                                collected["transcript_items"].extend(payload[key])
                        if isinstance(payload.get("ops"), list):
                            for op in payload["ops"]:
                                if isinstance(op, dict):
                                    if isinstance(op.get("item"), dict):
                                        collected["transcript_items"].append(op["item"])
                                    elif isinstance(op.get("items"), list):
                                        collected["transcript_items"].extend(op["items"])
                        if isinstance(payload.get("item"), dict):
                            collected["transcript_items"].append(payload["item"])
    return collected


def test_live_science_workflow_verifier_reader_citations_and_interactive_attach(tmp_path: Path) -> None:
    """Full live-subprocess E2E: science -> science-verifier -> science-reader -> interactive core.attach."""
    state_root = tmp_path / "state_root"
    store_root = tmp_path / "store_root"
    local_root = tmp_path / "local_root"
    workdir = tmp_path / "work"
    for d in (state_root, store_root, local_root, workdir):
        d.mkdir(parents=True, exist_ok=True)

    # Install azo-plugin-science-workbench into this isolated state_root (fast, no pixi solve).
    host_manifest = tmp_path / "host_pixi.toml"
    host_manifest.write_text(
        '[workspace]\nname = "azo-e2e-host"\nchannels = ["conda-forge"]\nplatforms = ["osx-arm64", "linux-64"]\n',
        encoding="utf-8",
    )
    inst_res = subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "agent_zoo.plugins.installer.ops",
            "install",
            str(REPO_ROOT),
            "--force",
            "--skip-pixi-install",
            "--host-manifest",
            str(host_manifest),
        ],
        env=_runner_env(state_root, local_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert inst_res.returncode == 0, f"Plugin install failed:\n{inst_res.stdout}\n{inst_res.stderr}"

    observed_reader_tools: list[set[str]] = []
    observed_interactive_prompts: list[str] = []
    step_lock = threading.Lock()
    step_counts = {"verifier": 0, "reader": 0}

    def llm_handler(payload: dict[str, Any]) -> dict[str, Any]:
        names = _tool_names(payload)
        msgs = payload.get("messages") or []
        all_txt = _all_text(msgs)

        # 1. Interactive science-reader session (human chat, no finish_rlm needed!)
        if "Interactive Paper Interrogation Session" in all_txt:
            observed_reader_tools.append(names)
            observed_interactive_prompts.append(all_txt)
            return {
                "content": "From the full text, the exact learning rate is 3e-4 with 42 layers."
            }

        # 2. science-reader batch worker (has finish_rlm, NO grep/glob/tree/terminal_run)
        if "finish_rlm" in names and "Questions to Answer" in all_txt:
            observed_reader_tools.append(names)
            with step_lock:
                step_counts["reader"] += 1
                rstep = step_counts["reader"]
            bufs = _find_buf_ids(msgs)
            if rstep == 1:
                return {
                    "content": "",
                    "tool_calls": [_tc("rc_1", "create_buffer", {"count": 1})],
                }
            if rstep == 2:
                return {
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "rc_2",
                            "append_lines",
                            {
                                "buffer": bufs[0],
                                "text": (
                                    "1. Layer count: 42 layers (Section 2).\n"
                                    "2. Learning rate: 3e-4 (Section 2)."
                                ),
                            },
                        )
                    ],
                }
            return {
                "content": "",
                "tool_calls": [
                    _tc(
                        "rc_3",
                        "finish_rlm",
                        {
                            "outputs": {bufs[0]: "answers"},
                            "summary": "Extracted layer count (42) and learning rate (3e-4).",
                        },
                    )
                ],
            }

        # 3. science-verifier worker (has finish_rlm + Reference Due-Diligence prompt)
        if "finish_rlm" in names and "Reference Due-Diligence" in all_txt:
            with step_lock:
                step_counts["verifier"] += 1
                vstep = step_counts["verifier"]
            bufs = _find_buf_ids(msgs)
            if vstep == 1:
                return {
                    "content": "",
                    "tool_calls": [_tc("vc_1", "create_buffer", {"count": 2})],
                }
            if vstep == 2:
                report = {
                    "verification_status": "verified",
                    "access_tier": "full_text",
                    "source_format": "markdown",
                    "canonical_metadata": {
                        "title": "Verified Deep Research Benchmark",
                        "authors": "Ada Lovelace, Grace Hopper",
                        "year": 2025,
                        "venue": "ICML 2025",
                        "doi": "10.5555/e2e.2025.42",
                        "url": "https://arxiv.org/abs/2501.00042",
                    },
                    "sources_consulted": [
                        "https://api.crossref.org/works/10.5555/e2e.2025.42",
                        "https://arxiv.org/abs/2501.00042",
                    ],
                    "content_matches_metadata": True,
                    "reason": "Crossref and arXiv both match canonical metadata and full text.",
                    "abstract_text": "We evaluate 42-layer architectures at learning rate 3e-4.",
                }
                return {
                    "content": "",
                    "tool_calls": [
                        _tc("vc_2", "append_lines", {"buffer": bufs[0], "text": json.dumps(report)}),
                        _tc(
                            "vc_3",
                            "append_lines",
                            {
                                "buffer": bufs[1],
                                "text": (
                                    "# Verified Deep Research Benchmark\n\n"
                                    "Section 2: Our model uses 42 layers and learning rate 3e-4.\n"
                                ),
                            },
                        ),
                    ],
                }
            return {
                "content": "",
                "tool_calls": [
                    _tc(
                        "vc_4",
                        "finish_rlm",
                        {
                            "outputs": {
                                bufs[0]: "verification_report",
                                bufs[1]: "acquired_fulltext",
                            },
                            "summary": "Verified src_01 across Crossref and arXiv with full text.",
                        },
                    )
                ],
            }

        # 4. Parent science session flow
        if "Science reader complete" in all_txt:
            return {
                "content": "Verified and read [src_01]: it uses 42 layers with learning rate 3e-4."
            }
        if "Science verification:" in all_txt and "-> verified" in all_txt:
            if "Dispatched reader for [src_01]" not in all_txt:
                return {
                    "content": "",
                    "tool_calls": [
                        _tc(
                            "p_ask",
                            "ask_source",
                            {
                                "source_id": "src_01",
                                "questions": [
                                    "How many layers does the model use?",
                                    "What is the learning rate?",
                                ],
                            },
                        )
                    ],
                }
            return {
                "content": "",
                "tool_calls": [_tc("p_wait_r", "await_interrupts", {"description": "Waiting for reader", "timeout": 20})],
            }
        if "Registered [src_01]" in all_txt:
            if "Dispatched verifier for [src_01]" not in all_txt:
                return {
                    "content": "",
                    "tool_calls": [_tc("p_ver", "verify_source", {"source_id": "src_01"})],
                }
            return {
                "content": "",
                "tool_calls": [_tc("p_wait_v", "await_interrupts", {"description": "Waiting for verifier", "timeout": 20})],
            }
        return {
            "content": "",
            "tool_calls": [_tc("p_reg", "register_source", {"title": "Deep Research Benchmark Draft"})],
        }

    parent_proc: subprocess.Popen[str] | None = None
    child_procs_to_clean: list[int] = []
    with _ScriptedOpenAIServer(llm_handler) as server:
        cfg_file = _write_e2e_config(tmp_path, api_base=server.api_base, local_root=local_root)
        parent_sid = f"sci_e2e_{uuid.uuid4().hex[:8]}"
        parent_inst = f"inst_{uuid.uuid4().hex[:8]}"
        ready_file = tmp_path / "parent.ready.json"

        argv = [
            sys.executable,
            "-P",
            "-m",
            "agent_zoo.host.runner",
            "--websocket-only",
            "--mode",
            "science",
            "--project",
            "sci-e2e-proj",
            "--state-root",
            str(state_root),
            "--store-root",
            str(store_root),
            "--local-state-root",
            str(local_root),
            "--workdir",
            str(workdir),
            "--config",
            str(cfg_file),
            "--session-id",
            parent_sid,
            "--instance-id",
            parent_inst,
            "--ready-file",
            str(ready_file),
        ]
        parent_proc = subprocess.Popen(
            argv,
            cwd=str(workdir),
            env=_runner_env(state_root, local_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            ready = _wait_ready(parent_proc, ready_file)
            ws_url = str(ready["websocket_url"])

            # Step A: Drive parent through register -> verify_source (live child!) -> ask_source (live child!) -> final reply
            res1 = asyncio.run(
                _ws_drive(
                    ws_url,
                    send_frames=[
                        {
                            "type": "send",
                            "channel": "user_text",
                            "payload": {"text": "Register, verify, and interrogate the benchmark paper."},
                        }
                    ],
                    stop_when=lambda c: any(
                        isinstance(it, dict)
                        and it.get("role") == "assistant"
                        and "azo://panel/science.sources/item/src_01" in str(it.get("body") or "")
                        for it in c["transcript_items"]
                    ),
                    timeout_s=45.0,
                )
            )
            # 1. Panel published & config.yaml materialized
            assert "ui.panel.science.sources" in res1["state"]
            assert (state_root / "plugin-configs" / "science-workbench" / "config.yaml").is_file()
            # 2. Automatic USER_RENDER_CHANNEL citation link appeared in live core.transcript!
            assert any(
                "azo://panel/science.sources/item/src_01" in str(it.get("body") or "")
                for it in res1["transcript_items"]
                if isinstance(it, dict) and it.get("role") == "assistant"
            ), (
                f"Expected clickable link in transcript; got {len(server.requests)} LLM reqs, "
                f"reader_tools={len(observed_reader_tools)}, "
                f"transcript_items={[(it.get('role'), str(it.get('body') or '')[:120]) for it in res1['transcript_items'] if isinstance(it, dict)]}"
            )
            # 3. Live science-reader subprocess had ZERO grep/glob/tree/terminal/edit tools!
            assert observed_reader_tools, "Expected live science-reader subprocess to call LLM"
            for forbidden in ("grep", "glob", "tree", "terminal_run", "edit", "write"):
                assert forbidden not in observed_reader_tools[0], f"Live science-reader exposed {forbidden!r}"

            # Step B: Send real ui_action(ask_interactive) over WebSocket -> real interactive science-reader -> core.attach!
            res2 = asyncio.run(
                _ws_drive(
                    ws_url,
                    send_frames=[
                        {
                            "type": "send",
                            "channel": "control",
                            "payload": {
                                "type": "ui_action",
                                "panel_id": "science.sources",
                                "kind": "action",
                                "action_id": "ask_interactive",
                                "item_id": "src_01",
                            },
                        }
                    ],
                    stop_when=lambda c: isinstance(c["state"].get("core.attach"), dict)
                    and str(c["state"]["core.attach"].get("session_id") or "").startswith("ask_"),
                    timeout_s=35.0,
                )
            )
            attach_payload = res2["state"].get("core.attach")
            assert isinstance(attach_payload, dict), f"Missing core.attach in state: {res2['state'].keys()}"
            validate_modern_core_attach(attach_payload)
            interactive_sid = str(attach_payload["session_id"])

            # Locate the live interactive science-reader in the real live registry!
            live_entry = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                live_entry = get_live_session(store_root, interactive_sid)
                if live_entry is not None and live_entry.websocket_url:
                    break
                time.sleep(0.1)
            assert live_entry is not None and live_entry.websocket_url, (
                f"Interactive reader {interactive_sid!r} not found in live registry: "
                f"{list_live_sessions(store_root)}"
            )
            if live_entry.pid:
                child_procs_to_clean.append(int(live_entry.pid))

            # Connect directly to the live interactive science-reader over WebSocket and ask a human question!
            res3 = asyncio.run(
                _ws_drive(
                    str(live_entry.websocket_url),
                    send_frames=[
                        {
                            "type": "send",
                            "channel": "user_text",
                            "payload": {"text": "What learning rate and layer count did they use?"},
                        }
                    ],
                    stop_when=lambda c: any(
                        isinstance(it, dict)
                        and it.get("role") == "assistant"
                        and "3e-4" in str(it.get("body") or "")
                        for it in c["transcript_items"]
                    ),
                    timeout_s=25.0,
                )
            )
            assert any(
                "3e-4" in str(it.get("body") or "")
                for it in res3["transcript_items"]
                if isinstance(it, dict) and it.get("role") == "assistant"
            )
            assert observed_interactive_prompts, "Expected interactive reader to receive full text in system prompt"
            assert "Our model uses 42 layers and learning rate 3e-4." in observed_interactive_prompts[0]
            # Interactive reader ALSO has ZERO grep/glob/tree/terminal/edit tools!
            for forbidden in ("grep", "glob", "tree", "terminal_run", "edit", "write"):
                assert forbidden not in observed_reader_tools[-1]
        finally:
            if parent_proc is not None:
                _terminate_proc(parent_proc)
            for pid in child_procs_to_clean:
                try:
                    os.kill(pid, 15)
                except OSError:
                    pass
