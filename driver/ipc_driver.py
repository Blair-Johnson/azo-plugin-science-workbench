"""Standalone NDJSON JSON-RPC 2.0 IPC Driver for Science Workbench (IPC Protocol v1).

Implements ``azo-plugin-host``'s exact Async IPC Driver Protocol v1:
- ``initialize`` (validates ``protocol_version == 1`` and reports exact handled effects)
- ``driver/start``
- ``driver/execute`` (immediate JSON-RPC ack + async ``driver/progress`` / ``driver/terminal``)
- ``driver/cancel`` (cooperative + queued-future cancellation with single-settlement guarantee)
- ``driver/reconcile``
- ``driver/close`` (fast graceful shutdown well inside ``DRIVER_SHUTDOWN_GRACE_MS``)

Uses dual ``ThreadPoolExecutor``s (``science-cas`` vs ``science-http``) so slow external
scholarly database HTTP requests and arXiv rate-limit pauses never block local CAS,
query, config, transcript, binding, or verifier-pool operations.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
import signal
import sys
import threading
from typing import Any, BinaryIO

from driver.engine import ALL_EFFECTS, HTTP_EFFECTS, OperationCancelled, dispatch_effect
from science_workbench_lib.databases import HttpGetFn, default_http_get

IPC_DRIVER_PROTOCOL_VERSION = 1


@dataclass
class _ActiveOp:
    op_id: str
    effect_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Future[Any] | None = None
    settled: bool = False


class ScienceIpcDriver:
    """NDJSON JSON-RPC 2.0 stdio server implementing IPC Driver Protocol v1."""

    def __init__(
        self,
        *,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: BinaryIO | None = None,
        cas_workers: int = 4,
        http_workers: int = 4,
        http_get: HttpGetFn = default_http_get,
        arxiv_delay_s: float = 3.0,
    ) -> None:
        self._stdin = stdin if stdin is not None else sys.stdin.buffer
        self._stdout = stdout if stdout is not None else sys.stdout.buffer
        self._stderr = stderr if stderr is not None else sys.stderr.buffer
        self._http_get = http_get
        self._arxiv_delay_s = arxiv_delay_s

        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_ops: dict[str, _ActiveOp] = {}
        self._initialized = False
        self._started = False
        self._closing = False
        self._session_id = ""
        self._driver_id = ""

        self._cas_pool = ThreadPoolExecutor(
            max_workers=max(1, int(cas_workers)),
            thread_name_prefix="science-cas",
        )
        self._http_pool = ThreadPoolExecutor(
            max_workers=max(1, int(http_workers)),
            thread_name_prefix="science-http",
        )

    # ------------------------------------------------------------------
    # Thread-safe NDJSON Framing
    # ------------------------------------------------------------------

    def _log_stderr(self, message: str) -> None:
        try:
            self._stderr.write((message.rstrip() + "\n").encode("utf-8", errors="replace"))
            self._stderr.flush()
        except Exception:
            pass

    def _write_json_line(self, payload: dict[str, Any]) -> bool:
        try:
            line = (json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        except Exception as exc:
            self._log_stderr(f"[science-ipc] failed to encode JSON line: {exc}")
            return False
        with self._write_lock:
            try:
                self._stdout.write(line)
                self._stdout.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                return False

    def _send_result(self, rpc_id: Any, result: dict[str, Any]) -> None:
        self._write_json_line({"jsonrpc": "2.0", "id": rpc_id, "result": result})

    def _send_error(self, rpc_id: Any, code: int, message: str) -> None:
        self._write_json_line(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": int(code), "message": str(message)},
            }
        )

    def _send_notification(self, method: str, params: dict[str, Any]) -> None:
        self._write_json_line({"jsonrpc": "2.0", "method": method, "params": params})

    def _emit_progress(self, op_id: str, effect_id: str, item: dict[str, Any]) -> None:
        with self._state_lock:
            op = self._active_ops.get(op_id)
            if op is None or op.settled or self._closing:
                return
        self._send_notification(
            "driver/progress",
            {"op_id": op_id, "effect_id": effect_id, "item": item},
        )

    def _settle_op(self, op_id: str, outcome: dict[str, Any]) -> bool:
        """Atomically settle ``op_id`` and emit ``driver/terminal`` at most once."""
        with self._state_lock:
            op = self._active_ops.get(op_id)
            if op is None or op.settled:
                return False
            op.settled = True
            self._active_ops.pop(op_id, None)
            effect_id = op.effect_id
        self._send_notification(
            "driver/terminal",
            {"op_id": op_id, "effect_id": effect_id, "outcome": outcome},
        )
        return True

    # ------------------------------------------------------------------
    # RPC Method Handlers
    # ------------------------------------------------------------------

    def _handle_initialize(self, rpc_id: Any, params: Any) -> None:
        if not isinstance(params, dict):
            self._send_error(rpc_id, -32602, "initialize params must be a JSON object")
            return
        proto = params.get("protocol_version")
        if proto != IPC_DRIVER_PROTOCOL_VERSION:
            self._send_error(
                rpc_id,
                -32602,
                f"unsupported protocol_version {proto!r} (expected {IPC_DRIVER_PROTOCOL_VERSION})",
            )
            return
        with self._state_lock:
            self._initialized = True
            self._session_id = str(params.get("session_id") or "")
            self._driver_id = str(params.get("driver_id") or "")
        self._send_result(
            rpc_id,
            {
                "protocol_version": IPC_DRIVER_PROTOCOL_VERSION,
                "effects": list(ALL_EFFECTS),
            },
        )

    def _handle_start(self, rpc_id: Any) -> None:
        with self._state_lock:
            self._started = True
        if rpc_id is not None:
            self._send_result(rpc_id, {"ok": True})

    def _handle_execute(self, rpc_id: Any, params: Any) -> None:
        if not isinstance(params, dict):
            self._send_error(rpc_id, -32602, "driver/execute params must be a JSON object")
            return
        op_id = str(params.get("op_id") or "").strip()
        effect_id = str(params.get("effect_id") or "").strip()
        req = params.get("req")
        if not op_id:
            self._send_error(rpc_id, -32602, "driver/execute missing non-empty string 'op_id'")
            return
        if effect_id not in ALL_EFFECTS:
            self._send_error(rpc_id, -32602, f"unsupported effect_id '{effect_id}'")
            return
        if not isinstance(req, dict):
            self._send_error(rpc_id, -32602, "driver/execute 'req' must be a JSON object")
            return

        with self._state_lock:
            if self._closing:
                self._send_error(rpc_id, -32000, "driver is closing")
                return
            if op_id in self._active_ops:
                self._send_error(rpc_id, -32602, f"duplicate active op_id '{op_id}'")
                return
            op = _ActiveOp(op_id=op_id, effect_id=effect_id)
            self._active_ops[op_id] = op

        # Ack receipt BEFORE dispatching worker so host observes execute-ok before progress/terminal.
        self._send_result(rpc_id, {"ok": True})

        pool = self._http_pool if effect_id in HTTP_EFFECTS else self._cas_pool
        try:
            fut = pool.submit(self._execute_worker, op, req)
        except RuntimeError as exc:
            self._settle_op(op_id, {"status": "failed", "error": f"executor rejected task: {exc}", "source": "driver"})
            return

        with self._state_lock:
            op.future = fut
            if op.cancel_event.is_set() and not op.settled and fut.cancel():
                # Cancelled while queued before starting
                need_settle = True
            else:
                need_settle = False
        if need_settle:
            self._settle_op(op_id, {"status": "cancelled"})

    def _execute_worker(self, op: _ActiveOp, req: dict[str, Any]) -> None:
        if op.cancel_event.is_set():
            self._settle_op(op.op_id, {"status": "cancelled"})
            return

        def _progress(item: dict[str, Any]) -> None:
            self._emit_progress(op.op_id, op.effect_id, item)

        try:
            res = dispatch_effect(
                op.effect_id,
                req,
                http_get=self._http_get,
                arxiv_delay_s=self._arxiv_delay_s,
                progress_cb=_progress,
                cancel_event=op.cancel_event,
            )
        except OperationCancelled:
            self._settle_op(op.op_id, {"status": "cancelled"})
            return
        except Exception as exc:
            self._settle_op(
                op.op_id,
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "source": "driver",
                },
            )
            return

        if op.cancel_event.is_set():
            self._settle_op(op.op_id, {"status": "cancelled"})
            return
        self._settle_op(op.op_id, {"status": "completed", "res": res})

    def _handle_cancel(self, params: Any) -> None:
        if not isinstance(params, dict):
            return
        op_id = str(params.get("op_id") or "").strip()
        if not op_id:
            return
        settle_now = False
        with self._state_lock:
            op = self._active_ops.get(op_id)
            if op is None or op.settled:
                return
            op.cancel_event.set()
            if op.future is not None and op.future.cancel():
                settle_now = True
        if settle_now:
            self._settle_op(op_id, {"status": "cancelled"})

    def _handle_reconcile(self, rpc_id: Any, params: Any) -> None:
        if not isinstance(params, dict):
            self._send_error(rpc_id, -32602, "driver/reconcile params must be a JSON object")
            return
        ops = params.get("ops")
        if not isinstance(ops, list):
            ops = []
        results: list[dict[str, Any]] = []
        for item in ops:
            if not isinstance(item, dict):
                continue
            op_id = str(item.get("op_id") or "").strip()
            if not op_id:
                continue
            cancelling = bool(item.get("cancelling", False))
            with self._state_lock:
                op = self._active_ops.get(op_id)
                if op is None or op.settled:
                    results.append({"op_id": op_id, "status": "interrupted"})
                elif cancelling:
                    op.cancel_event.set()
                    if op.future is not None and op.future.cancel():
                        op.settled = True
                        self._active_ops.pop(op_id, None)
                        results.append(
                            {
                                "op_id": op_id,
                                "status": "terminal",
                                "outcome": {"status": "cancelled"},
                            }
                        )
                    else:
                        results.append({"op_id": op_id, "status": "still_active"})
                else:
                    results.append({"op_id": op_id, "status": "still_active"})
        self._send_result(rpc_id, {"results": results})

    def _handle_close(self, rpc_id: Any, _params: Any) -> None:
        with self._state_lock:
            self._closing = True
            for op in self._active_ops.values():
                op.cancel_event.set()
        if rpc_id is not None:
            self._send_result(rpc_id, {"ok": True})

    # ------------------------------------------------------------------
    # Main Loop & Cleanup
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        with self._state_lock:
            self._closing = True
            for op in self._active_ops.values():
                op.cancel_event.set()
            self._active_ops.clear()
        self._cas_pool.shutdown(wait=False, cancel_futures=True)
        self._http_pool.shutdown(wait=False, cancel_futures=True)

    def serve_forever(self) -> int:
        try:
            while True:
                raw_line = self._stdin.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped.decode("utf-8"))
                except Exception as exc:
                    self._log_stderr(f"[science-ipc] malformed JSON line: {exc}")
                    continue
                if not isinstance(msg, dict):
                    continue
                method = msg.get("method")
                rpc_id = msg.get("id")
                params = msg.get("params")
                if not isinstance(method, str):
                    continue
                if method == "initialize":
                    self._handle_initialize(rpc_id, params)
                elif method == "driver/start":
                    self._handle_start(rpc_id)
                elif method == "driver/execute":
                    self._handle_execute(rpc_id, params)
                elif method == "driver/cancel":
                    self._handle_cancel(params)
                elif method == "driver/reconcile":
                    self._handle_reconcile(rpc_id, params)
                elif method == "driver/close":
                    self._handle_close(rpc_id, params)
                    break
                elif rpc_id is not None:
                    self._send_error(rpc_id, -32601, f"unknown method '{method}'")
        finally:
            self.shutdown()
        return 0


def main() -> int:
    # Ensure clean exit on SIGTERM without dumping tracebacks to stderr
    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass

    arxiv_delay = float(os.environ.get("AZO_SCIENCE_ARXIV_DELAY_S") or "3.0")
    driver = ScienceIpcDriver(arxiv_delay_s=arxiv_delay)
    try:
        return driver.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        driver.shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
