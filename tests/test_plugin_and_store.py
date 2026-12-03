"""Tests for PatchStore (.weightpatch/ ledger), PatchPlugin HTTP endpoints, and wsk status/log/revert CLI."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import torch

import weightpatch as wp
from weightpatch.cli import main as cli_main
from test_weightpatch import TinyLM


class TestStoreAndPlugin(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)
        self.lm = TinyLM().to(torch.bfloat16)
        self.path = "model.layers.2.mlp.down_proj"
        self.rt = wp.PatchRuntime(self.lm, model_id="tiny-lm", max_norm_ratio=0.10)

    def test_store_ledger_and_cli_status_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store_dir = Path(td) / ".weightpatch"
            store = wp.PatchStore(store_dir)
            p1 = wp.Patch(
                name="fix-loop",
                deltas=(wp.LayerDelta(self.path, torch.randn(48, 1), torch.randn(96, 1), gain=0.001),),
                model_id="tiny-lm",
                description="Break 8x repeat loop",
            )
            saved = store.commit(p1, norm_ratio=0.004)
            self.assertTrue(saved.is_file())
            self.assertEqual(len(store.list_patches()), 1)
            self.assertEqual(len(store.read_ledger()), 1)
            self.assertEqual(cli_main(["status", "--dir", str(store_dir)]), 0)
            self.assertEqual(cli_main(["log", "--dir", str(store_dir)]), 0)

            self.assertEqual(cli_main(["revert", "fix-loop", "--dir", str(store_dir), "--delete-file"]), 0)
            self.assertEqual(len(store.list_patches()), 0)
            self.assertEqual(len(store.read_ledger()), 2)

    def test_http_admin_plugin_endpoints_and_headers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store_dir = Path(td) / ".weightpatch"
            store = wp.PatchStore(store_dir)
            p1 = wp.Patch(
                name="fix-flattop",
                deltas=(wp.LayerDelta(self.path, torch.randn(48, 1), torch.randn(96, 1), gain=0.001),),
                model_id="tiny-lm",
            )
            wsk_file = store.commit(p1)
            plugin = wp.PatchPlugin(self.rt, store=store)
            srv = wp.make_admin_http_server(plugin, port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Apply via POST /v1/patches/apply
                req = urllib.request.Request(
                    f"{base}/v1/patches/apply",
                    data=json.dumps({"path": str(wsk_file)}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("fix-flattop@", resp.headers.get("X-WeightPatch-Active", ""))
                    body = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(body["applied"], "fix-flattop")

                # Query live status via GET /v1/patches and CLI --server
                self.assertEqual(cli_main(["status", "--server", base]), 0)
                with urllib.request.urlopen(f"{base}/v1/patches/tools", timeout=5) as resp:
                    tools = json.loads(resp.read().decode("utf-8"))["tools"]
                    self.assertEqual(len(tools), 3)

                # Revert live via DELETE /v1/patches/fix-flattop
                self.assertEqual(cli_main(["revert", "fix-flattop", "--server", base]), 0)
                with urllib.request.urlopen(f"{base}/v1/patches", timeout=5) as resp:
                    self.assertEqual(resp.headers.get("X-WeightPatch-Active"), "none")
                    st = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(len(st["active_patches"]), 0)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
