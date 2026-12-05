#!/usr/bin/env python3
"""OpenAI-compatible `Qwen/Qwen3.5-9B` server with live `weightpatch` hooks for Microsoft FreeHand.

Usage (A100 or Apple Silicon MPS):
    python examples/freehand_bridge/serve_qwen_freehand.py \
        --model Qwen/Qwen3.5-9B \
        --store .weightpatch \
        --port 8088

Then point Microsoft FreeHand at `http://127.0.0.1:8088/v1` (`api=openai-chat`)
and paste `wsk freehand-config --server http://127.0.0.1:8088` into `~/.freehand/config.json`.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import weightpatch as wp

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract Qwen `<tool_call>{...}</tool_call>` blocks into OpenAI Chat `tool_calls`."""
    tool_calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
            name = str(obj.get("name", "")).strip()
            arguments = obj.get("arguments", {})
            if not name:
                continue
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
                    },
                }
            )
        except Exception:
            continue
    cleaned = _TOOL_CALL_RE.sub("", text).strip()
    return cleaned, tool_calls


def pick_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def main() -> int:
    ap = argparse.ArgumentParser(description="Serve a HuggingFace Qwen model with live weightpatch hooks for FreeHand.")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--store", type=Path, default=Path(".weightpatch"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--layer", type=int, default=None, help="MLP layer index for live loop-breaking (default: last-4).")
    ap.add_argument("--max-norm-ratio", type=float, default=0.05)
    ap.add_argument("--repulse-gain", type=float, default=0.35)
    args = ap.parse_args()

    device, dtype = pick_device()
    print(f"[weightpatch-freehand] Loading {args.model} on {device} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(device).eval()

    num_layers = len(model.model.layers)
    target_layer = args.layer if args.layer is not None else max(0, num_layers - 5)
    target_module = f"model.layers.{target_layer}.mlp.down_proj"

    rt = wp.PatchRuntime(model, model_id=args.model, max_norm_ratio=args.max_norm_ratio)
    store = wp.PatchStore(args.store)
    plugin = wp.PatchPlugin(rt, store)
    plugin.mount_repo_patches()

    last_prompt_ids: dict[str, torch.Tensor] = {}

    def chat_fn(body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages", [])
        tools = body.get("tools")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.0))

        template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            template_kwargs["tools"] = tools
        prompt_text = tok.apply_chat_template(messages, **template_kwargs)
        enc = tok(prompt_text, return_tensors="pt").to(device)
        last_prompt_ids["latest"] = enc["input_ids"].detach().clone()

        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                pad_token_id=tok.eos_token_id,
            )
        new_ids = gen[0, enc["input_ids"].shape[1] :]
        text = tok.decode(new_ids, skip_special_tokens=True)
        content, tool_calls = parse_qwen_tool_calls(text)

        msg: dict[str, Any] = {"role": "assistant", "content": content or (None if tool_calls else "")}
        if tool_calls:
            msg["tool_calls"] = tool_calls

        prompt_tok = int(enc["input_ids"].shape[1])
        comp_tok = int(new_ids.shape[0])
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": args.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": prompt_tok + comp_tok,
            },
        }

    def loop_breaker_fn(payload: dict[str, Any]) -> dict[str, Any]:
        """Compile and mount a repulsive Fisher rank-1 patch against a repeated failing bash command."""
        prompt_ids = last_prompt_ids.get("latest")
        cmd = str(payload.get("normalized_command") or payload.get("command") or "").strip()
        if prompt_ids is None or not cmd:
            return {"handled": False, "reason": "missing_prompt_or_command"}

        cmd_ids = tok.encode(cmd, add_special_tokens=False)
        if not cmd_ids:
            return {"handled": False, "reason": "empty_command_tokens"}
        bad_token_id = int(cmd_ids[0])
        # Push away from the stuck command's opening token toward a diagnostic newline/comment token.
        alt_ids = tok.encode("# inspect\n", add_special_tokens=False)
        good_token_id = int(alt_ids[0]) if alt_ids and int(alt_ids[0]) != bad_token_id else int(tok.eos_token_id)

        patch_name = f"loopbreak-{uuid.uuid4().hex[:6]}"
        patch = wp.compile_rank1_patch(
            model,
            module_path=target_module,
            input_ids=prompt_ids,
            name=patch_name,
            target_token_id=good_token_id,
            wrong_token_id=bad_token_id,
            model_id=args.model,
            gain=args.repulse_gain,
            description=f"Break FreeHand bash loop on `{cmd[:60]}` (exit {payload.get('exit_code')}).",
            metadata={"source": "freehand_post_bash", "repeat_count": payload.get("repeat_count", 2)},
        )
        ratios = rt.apply(patch)
        plugin._last_ratios = ratios
        return {
            "handled": True,
            "patch_name": patch_name,
            "layer": target_module,
            "norm_ratios": ratios,
        }

    srv = wp.make_openai_patch_server(
        plugin,
        chat_fn,
        model_id=args.model,
        loop_breaker_fn=loop_breaker_fn,
        host=args.host,
        port=args.port,
    )
    print(f"[weightpatch-freehand] Listening on http://{args.host}:{args.port}/v1 (target={target_module})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
