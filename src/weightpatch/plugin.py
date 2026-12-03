"""Engine-agnostic HTTP + MCP plugin adapter for live `.wsk` patch visibility and control.

Designed to attach to existing fast inference servers (`mlx-lm`, `vLLM`, PyTorch servers)
without replacing the inference engine:
  - `GET  /v1/patches`           -> live mounted patches, Frobenius norm budget, and store status
  - `POST /v1/patches/apply`     -> hot-apply a `.wsk` file path from disk (zero restart)
  - `DELETE /v1/patches/<name>`  -> bit-exact revert of a named patch (zero restart)
  - `active_header()`            -> returns `{"X-WeightPatch-Active": "name@id,..."}` for chat responses
  - `mcp_tool_schemas()`         -> JSON schemas for `commit_weight_patch` and `revert_weight_patch`
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from weightpatch.format import load_wsk
from weightpatch.store import PatchStore


class PatchPlugin:
    """Engine-agnostic controller wrapping any PatchRuntime or MLXPatchRuntime plus a PatchStore."""

    def __init__(self, runtime: Any, store: PatchStore | str | Path = ".weightpatch"):
        self.runtime = runtime
        self.store = store if isinstance(store, PatchStore) else PatchStore(store)
        self._last_ratios: dict[str, float] = {}

    def mount_repo_patches(self) -> dict[str, float]:
        """Auto-load and stack every `.wsk` patch in `.weightpatch/` on startup or repo switch."""
        patches = self.store.load_all()
        if not patches:
            self.runtime.rollback_all()
            self._last_ratios = {}
            return {}
        self._last_ratios = self.runtime.stack(patches)
        return self._last_ratios

    def apply_file(self, path: str | Path) -> dict[str, Any]:
        patch = load_wsk(path)
        self._last_ratios = self.runtime.apply(patch)
        return {"applied": patch.name, "patch_id": patch.fingerprint(), "norm_ratios": self._last_ratios}

    def revert_name(self, name: str, *, delete_file: bool = False) -> dict[str, Any]:
        self._last_ratios = self.runtime.revert(name)
        self.store.record_revert(name, delete_file=delete_file)
        return {"reverted": name, "norm_ratios": self._last_ratios}

    def status(self) -> dict[str, Any]:
        st = self.runtime.status()
        max_used = max(self._last_ratios.values(), default=0.0)
        return {
            **st,
            "norm_ratios": self._last_ratios,
            "max_norm_used": round(max_used, 6),
            "norm_budget_pct": round((max_used / max(st["max_norm_ratio"], 1e-8)) * 100.0, 2),
            "store_root": str(self.store.root),
            "store_patches": len(self.store.list_patches()),
        }

    def active_header(self) -> dict[str, str]:
        """Response header to attach to `/v1/chat/completions` replies so UIs show active patches."""
        active = self.runtime.status().get("active_patches", [])
        if not active:
            return {"X-WeightPatch-Active": "none"}
        val = ",".join(f"{p['name']}@{p['patch_id']}" for p in active)
        return {"X-WeightPatch-Active": val}

    @staticmethod
    def mcp_tool_schemas() -> list[dict[str, Any]]:
        """Standard MCP tool schemas so any coding agent can inspect, commit, or revert patches."""
        return [
            {
                "name": "list_weight_patches",
                "description": "List all currently mounted live .wsk weight patches and Frobenius norm budget used.",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "apply_weight_patch",
                "description": "Hot-apply a verified .wsk patch file into the live model weights with zero restart.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Path to a .wsk file."}},
                    "required": ["path"],
                },
            },
            {
                "name": "revert_weight_patch",
                "description": "Remove an active .wsk patch and restore pristine model weights bit-exactly.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Patch name to revert."},
                        "delete_file": {"type": "boolean", "default": False},
                    },
                    "required": ["name"],
                },
            },
        ]


def make_admin_http_server(plugin: PatchPlugin, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Create a lightweight stdlib HTTP sidecar exposing `/v1/patches` (bind port=0 for ephemeral test port)."""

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

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/v1/patches":
                self._send(200, plugin.status())
            elif self.path == "/v1/patches/tools":
                self._send(200, {"tools": plugin.mcp_tool_schemas()})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/v1/patches/apply":
                self._send(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                res = plugin.apply_file(body["path"])
                self._send(200, res)
            except Exception as err:
                self._send(400, {"error": str(err)})

        def do_DELETE(self) -> None:
            prefix = "/v1/patches/"
            if not self.path.startswith(prefix) or len(self.path) <= len(prefix):
                self._send(404, {"error": "not_found"})
                return
            name = self.path[len(prefix):]
            try:
                res = plugin.revert_name(name)
                self._send(200, res)
            except KeyError as err:
                self._send(404, {"error": str(err)})
            except Exception as err:
                self._send(400, {"error": str(err)})

    return ThreadingHTTPServer((host, port), Handler)
