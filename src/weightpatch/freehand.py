"""Zero-fork Microsoft FreeHand bridge for `weightpatch` (`.wsk`).

Connects FreeHand's minimalist 7-line prompt + single Bash tool to a live
`PatchPlugin`-backed OpenAI-chat server without modifying FreeHand's prompt
or tool schemas:

  1. `on_session_start` hook -> mounts repo `.weightpatch/*.wsk` habits (< 5 ms).
  2. `post_bash` hook        -> detects repeated failing commands and triggers
                                `POST /v1/patches/break_loop` on the live server.
  3. `post_turn` hook        -> records active patches & safety budget.
  4. `make_openai_patch_server()` -> serves `/v1/chat/completions` alongside
                                `/v1/patches/*` with atomic turn-level locking.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from weightpatch.plugin import PatchPlugin
from weightpatch.store import PatchStore

_WS_RE = re.compile(r"\s+")


def normalize_command(command: str) -> str:
    """Collapse whitespace so minor formatting jitter still counts as a repeat."""
    return _WS_RE.sub(" ", command.strip())


class LoopDetector:
    """Tracks repeated failing bash commands per FreeHand session."""

    def __init__(self, state_path: str | Path, *, threshold: int = 2, window: int = 12):
        self.state_path = Path(state_path)
        self.threshold = max(2, int(threshold))
        self.window = max(self.threshold, int(window))

    def _load(self) -> dict[str, list[dict[str, Any]]]:
        if not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def record(self, session: str, command: str, exit_code: int) -> dict[str, Any]:
        """Record one `post_bash` event and report whether a failing loop triggered."""
        norm = normalize_command(command)
        data = self._load()
        history = list(data.get(session, []))
        history.append({"cmd": norm, "exit_code": int(exit_code), "ts": round(time.time(), 3)})
        history = history[-self.window :]
        data[session] = history
        self._save(data)

        if int(exit_code) == 0 or not norm:
            return {"loop_detected": False, "repeat_count": 0, "command": norm}

        repeat_count = sum(1 for item in history if item["cmd"] == norm and int(item["exit_code"]) != 0)
        return {
            "loop_detected": repeat_count >= self.threshold,
            "repeat_count": repeat_count,
            "command": norm,
        }


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def handle_freehand_hook(
    event: dict[str, Any],
    *,
    server_url: str = "http://127.0.0.1:8088",
    state_path: str | Path | None = None,
    loop_threshold: int = 2,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Handle one FreeHand JSON hook event (`on_session_start`, `post_bash`, `post_turn`)."""
    base = server_url.rstrip("/")
    kind = str(event.get("event", "")).strip()
    session = str(event.get("session", "default"))
    cwd = str(event.get("cwd", "."))

    if kind == "on_session_start":
        store_dir = Path(cwd) / ".weightpatch"
        payload = {"store_dir": str(store_dir), "session": session}
        res = _http_json(f"{base}/v1/patches/mount_repo", method="POST", payload=payload, timeout=timeout)
        return {"event": kind, "action": "mount_repo", "result": res}

    if kind == "post_bash":
        detector_path = Path(state_path) if state_path else Path(cwd) / ".weightpatch" / "freehand_loops.json"
        detector = LoopDetector(detector_path, threshold=loop_threshold)
        cmd = str(event.get("command", ""))
        exit_code = int(event.get("exit_code", 0))
        check = detector.record(session, cmd, exit_code)
        if not check["loop_detected"]:
            return {"event": kind, "action": "none", **check}
        res = _http_json(
            f"{base}/v1/patches/break_loop",
            method="POST",
            payload={
                "session": session,
                "cwd": cwd,
                "command": cmd,
                "normalized_command": check["command"],
                "exit_code": exit_code,
                "repeat_count": check["repeat_count"],
            },
            timeout=timeout,
        )
        return {"event": kind, "action": "break_loop", **check, "result": res}

    if kind == "post_turn":
        status = _http_json(f"{base}/v1/patches", method="GET", timeout=timeout)
        return {
            "event": kind,
            "action": "status",
            "active_count": len(status.get("active_patches", [])),
            "norm_budget_pct": status.get("norm_budget_pct", 0.0),
        }

    return {"event": kind, "action": "ignored"}


def freehand_hooks_config(server_url: str = "http://127.0.0.1:8088", *, loop_threshold: int = 2) -> dict[str, Any]:
    """Return the exact `~/.freehand/config.json` hooks block wiring `wsk` into FreeHand."""
    cmd = f"wsk freehand-hook --server {server_url} --loop-threshold {loop_threshold}"
    return {
        "hooks": {
            "on_session_start": [{"command": cmd, "timeout_s": 10}],
            "post_bash": [{"command": cmd, "timeout_s": 15}],
            "post_turn": [{"command": cmd, "timeout_s": 5}],
        }
    }


def make_openai_patch_server(
    plugin: PatchPlugin,
    chat_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    model_id: str | None = None,
    loop_breaker_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Serve OpenAI `/v1/chat/completions` + `/v1/patches/*` with atomic turn locking.

    FreeHand points `api_base` at `http://<host>:<port>/v1` with `api=openai-chat`.
    Weight mutations (`apply`, `mount_repo`, `break_loop`, `DELETE`) acquire the
    same lock as `chat_fn` so patches hot-swap cleanly between turns.
    """
    lock = threading.Lock()
    served_model = model_id or getattr(plugin.runtime, "model_id", None) or "weightpatch-model"

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for hk, hv in plugin.active_header().items():
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": served_model, "object": "model"}]})
            elif self.path == "/v1/patches":
                with lock:
                    self._send(200, plugin.status())
            elif self.path == "/v1/patches/tools":
                self._send(200, {"tools": plugin.mcp_tool_schemas()})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as err:
                self._send(400, {"error": f"invalid_json: {err}"})
                return

            if self.path == "/v1/chat/completions":
                try:
                    with lock:
                        resp = chat_fn(body)
                    self._send(200, resp)
                except Exception as err:
                    self._send(500, {"error": {"message": str(err), "type": "server_error"}})
                return

            if self.path == "/v1/patches/apply":
                try:
                    with lock:
                        res = plugin.apply_file(body["path"])
                    self._send(200, res)
                except Exception as err:
                    self._send(400, {"error": str(err)})
                return

            if self.path == "/v1/patches/mount_repo":
                try:
                    with lock:
                        store_dir = body.get("store_dir")
                        if store_dir:
                            plugin.store = PatchStore(store_dir)
                        ratios = plugin.mount_repo_patches()
                        st = plugin.status()
                    self._send(200, {"mounted": len(st["active_patches"]), "norm_ratios": ratios, "status": st})
                except Exception as err:
                    self._send(400, {"error": str(err)})
                return

            if self.path == "/v1/patches/break_loop":
                try:
                    with lock:
                        if loop_breaker_fn is None:
                            res = {"handled": False, "reason": "no_loop_breaker_configured"}
                        else:
                            res = loop_breaker_fn(body)
                    self._send(200, res)
                except Exception as err:
                    self._send(400, {"error": str(err)})
                return

            self._send(404, {"error": "not_found"})

        def do_DELETE(self) -> None:
            prefix = "/v1/patches/"
            if not self.path.startswith(prefix) or len(self.path) <= len(prefix):
                self._send(404, {"error": "not_found"})
                return
            name = self.path[len(prefix) :]
            try:
                with lock:
                    res = plugin.revert_name(name)
                self._send(200, res)
            except KeyError as err:
                self._send(404, {"error": str(err)})
            except Exception as err:
                self._send(400, {"error": str(err)})

    return ThreadingHTTPServer((host, port), Handler)
