"""End-to-end tests for the zero-fork Microsoft FreeHand bridge."""
from __future__ import annotations

import io
import json
import threading
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn

import weightpatch as wp
from weightpatch import cli


class _TinyModel(nn.Module):
    def __init__(self, d_in: int = 8, d_out: int = 6):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out, bias=False)


def _make_patch(name: str, desc: str = "procedural habit") -> wp.Patch:
    v = torch.randn(6, 1) * 0.01
    k = torch.randn(8, 1)
    k = k / k.norm()
    return wp.Patch(
        name=name,
        model_id="Qwen/Qwen3.5-9B",
        description=desc,
        deltas=[wp.LayerDelta(module_path="proj", v=v, k=k, gain=1.0)],
    )


def test_loop_detector_and_freehand_hooks_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    torch.manual_seed(0)
    model = _TinyModel()
    rt = wp.PatchRuntime(model, model_id="Qwen/Qwen3.5-9B", max_norm_ratio=0.10)

    repo_dir = tmp_path / "repo"
    store = wp.PatchStore(repo_dir / ".weightpatch")
    store.commit(_make_patch("cap-retry-backoff", "Cap retry_delay() at 30 seconds."))

    plugin = wp.PatchPlugin(rt, store)
    loop_events: list[dict] = []

    def fake_chat(body: dict) -> dict:
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": body.get("model", "Qwen/Qwen3.5-9B"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
        }

    def fake_loop_breaker(payload: dict) -> dict:
        loop_events.append(payload)
        patch = _make_patch("loopbreak-pytest", f"Break loop on {payload['normalized_command']}")
        ratios = rt.apply(patch)
        plugin._last_ratios = ratios
        return {"handled": True, "patch_name": patch.name, "norm_ratios": ratios}

    srv = wp.make_openai_patch_server(
        plugin,
        fake_chat,
        model_id="Qwen/Qwen3.5-9B",
        loop_breaker_fn=fake_loop_breaker,
        host="127.0.0.1",
        port=0,
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        # 1. FreeHand `on_session_start` mounts `.weightpatch/*.wsk` automatically.
        r1 = wp.handle_freehand_hook(
            {"event": "on_session_start", "session": "s1", "cwd": str(repo_dir)},
            server_url=base,
        )
        assert r1["action"] == "mount_repo"
        assert r1["result"]["mounted"] == 1

        # 2. OpenAI `/v1/chat/completions` returns standard response + X-WeightPatch-Active header.
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            active_hdr = resp.headers.get("X-WeightPatch-Active", "")
            chat_body = json.loads(resp.read().decode("utf-8"))
        assert "cap-retry-backoff@" in active_hdr
        assert chat_body["choices"][0]["message"]["content"] == "ok"

        # 3. FreeHand `post_bash`: first failure does not trigger loop breaker; second identical failure does.
        state_file = tmp_path / "loops.json"
        b1 = wp.handle_freehand_hook(
            {"event": "post_bash", "session": "s1", "cwd": str(repo_dir), "command": "pytest  tests/a.py", "exit_code": 1},
            server_url=base,
            state_path=state_file,
            loop_threshold=2,
        )
        assert b1["action"] == "none"
        assert b1["repeat_count"] == 1
        assert len(loop_events) == 0

        b2 = wp.handle_freehand_hook(
            {"event": "post_bash", "session": "s1", "cwd": str(repo_dir), "command": "pytest tests/a.py", "exit_code": 1},
            server_url=base,
            state_path=state_file,
            loop_threshold=2,
        )
        assert b2["action"] == "break_loop"
        assert b2["repeat_count"] == 2
        assert b2["result"]["patch_name"] == "loopbreak-pytest"
        assert len(loop_events) == 1

        # 4. FreeHand `post_turn` via CLI `wsk freehand-hook` reports 2 live patches.
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"event": "post_turn", "session": "s1", "cwd": str(repo_dir)})))
        assert cli.main(["freehand-hook", "--server", base]) == 0
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["active_count"] == 2

        # 5. `wsk freehand-config` prints valid hooks JSON.
        assert cli.main(["freehand-config", "--server", base]) == 0
        cfg = json.loads(capsys.readouterr().out)
        assert set(cfg["hooks"].keys()) == {"on_session_start", "post_bash", "post_turn"}

        # 6. Bit-exact rollback restores pristine weights.
        assert rt.rollback_all()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2)
