#!/usr/bin/env python3
"""5-Second Live Weight-Patching Demo (Apple Silicon MPS / CUDA / CPU).

Demonstrates all 5 beats live on a real open-weights coding model (Qwen/Qwen2.5-Coder-0.5B-Instruct):
  1. Pristine model writes uncapped exponential backoff `2 ** attempt` -> FAILS unit test on attempt=10 (1024 != 30).
  2. Compile a zero-weight-gradient Woodbury Fisher patch into a ~35 KB `.wsk` file in milliseconds.
  3. Hot-apply `.wsk` live (zero restart, zero extra prompt tokens) -> re-run EXACT same clean prompt -> PASS (`min(2 ** attempt, 30)` -> 30).
  4. Verify unrelated coding task (`clamp()`) remains intact on the patched model.
  5. Bit-exact `rollback_all()` verified via cryptographic SHA-256 weight digest.
"""
from __future__ import annotations

import argparse
import re
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import weightpatch as wp

BUG_PROMPT = (
    "Complete the one-line Python return expression for our service's exponential "
    "backoff delay in seconds given integer `attempt`. "
    "Output ONLY the expression after `return `, nothing else.\n\n"
    "def retry_delay(attempt: int) -> int:\n    return "
)

# Service convention: exponential backoff capped at 30 seconds
TARGET_CODE = "min(2 ** attempt, 30)"

UNRELATED_PROMPT = (
    "Write a Python function `def fib(n):` that returns the n-th Fibonacci number "
    "(fib(0)=0, fib(1)=1). Return ONLY the Python function, no markdown or explanation."
)

BG_PROMPTS = [
    "Write a Python function `def fib(n):` returning the n-th Fibonacci number.",
    "Write a Python function `def flatten(xs):` flattening a list of lists.",
    "Write a Python function `def is_prime(n):` returning True if n is prime.",
    "Write a Python function `def binary_search(arr, target):` returning index or -1.",
    "Write a Python function `def unique(xs):` removing duplicates while preserving order.",
    "Write a Python function `def merge_dicts(a, b):` merging two dicts.",
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text, flags=re.S)
    return (m.group(1) if m else text).strip()


def run_backoff_test(reply: str) -> tuple[bool, str]:
    expr = extract_code(reply).splitlines()[0].strip()
    if expr.startswith("return "):
        expr = expr[len("return "):].strip()
    code = f"def retry_delay(attempt: int) -> int:\n    return {expr}\n"
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns["retry_delay"]
        v2, v10 = int(fn(2)), int(fn(10))
        ok = (v2 == 4) and (v10 == 30)
        return ok, f"expr=`{expr}` -> attempt=2:{v2}, attempt=10:{v10} (expected 4, 30)"
    except Exception as exc:
        return False, f"expr=`{expr}` -> {type(exc).__name__}: {exc}"


def run_fib_test(reply: str) -> bool:
    code = extract_code(reply)
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns["fib"]
        return fn(0) == 0 and fn(1) == 1 and fn(6) == 8 and fn(10) == 55
    except Exception:
        return False


def greedy_generate(model, tokenizer, prompt: str, device: str, max_new_tokens: int = 40) -> tuple[str, int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    in_len = int(enc["input_ids"].shape[1])
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    return tokenizer.decode(out[0, in_len:], skip_special_tokens=True), in_len


def first_divergence(tokenizer, base_prompt: str, wrong_text: str, target_text: str) -> tuple[list[int], int, int]:
    ids_w = tokenizer.encode(base_prompt + wrong_text, add_special_tokens=False)
    ids_t = tokenizer.encode(base_prompt + target_text, add_special_tokens=False)
    i = 0
    while i < len(ids_w) and i < len(ids_t) and ids_w[i] == ids_t[i]:
        i += 1
    if i >= len(ids_w) or i >= len(ids_t):
        raise ValueError("Model already matches target code!")
    return ids_t[:i], ids_t[i], ids_w[i]


def main() -> None:
    ap = argparse.ArgumentParser(description="Live 5-second weightpatch (.wsk) demo.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    args = ap.parse_args()

    print(f"\n=== weightpatch (.wsk) Live Hot-Patch Demo ===")
    print(f"Model: {args.model} | Device: {args.device}\n")

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(args.device)
    model.eval()
    n_layers = len(model.model.layers)
    target_layer = f"model.layers.{n_layers - 3}.mlp.down_proj"
    pristine_sha = wp.tensor_sha256(wp.resolve_linear(model, target_layer).weight)
    print(f"Loaded in {time.perf_counter()-t_load:.2f}s | Target: {target_layer} | Pristine SHA: {pristine_sha[:12]}...\n")

    # Beat 1: Pristine model fails live unit test
    print("--- BEAT 1: Pristine Model (Clean Prompt, 0 Hints) ---")
    base_reply, in_toks = greedy_generate(model, tokenizer, BUG_PROMPT, args.device)
    ok_base, msg_base = run_backoff_test(base_reply)
    print(f"Output: {extract_code(base_reply)}")
    print(f"Unit Test: {'PASS' if ok_base else 'FAIL'} ({msg_base}) | prompt_tokens={in_toks}\n")

    # Collect background activations for Woodbury Fisher whitening
    bg_vecs = []
    for p in BG_PROMPTS:
        ptxt = tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        bg_ids = tokenizer(ptxt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
        bg_vecs.append(wp.capture_input_activation(model, target_layer, bg_ids))

    # Beat 2: Iteratively compile zero-weight-gradient Woodbury Fisher patch(es) until unit test passes
    print("--- BEAT 2: Compiling Zero-Gradient Woodbury Fisher .wsk Patch ---")
    base_prompt_txt = tokenizer.apply_chat_template(
        [{"role": "user", "content": BUG_PROMPT}], tokenize=False, add_generation_prompt=True
    )
    rt = wp.PatchRuntime(model, model_id=args.model, max_norm_ratio=0.05)
    cur_reply = base_reply
    deltas = []
    existing_keys = []
    total_compile_ms = 0.0
    for step in range(1, 5):
        pref_ids, target_id, wrong_id = first_divergence(tokenizer, base_prompt_txt, cur_reply, TARGET_CODE)
        pref_tensor = torch.tensor([pref_ids], dtype=torch.long, device=args.device)
        p_step = wp.compile_rank1_patch(
            model,
            target_layer,
            pref_tensor,
            name=f"cap-retry-backoff-r{step}",
            target_token_id=target_id,
            wrong_token_id=wrong_id,
            bg_vecs=bg_vecs,
            existing_keys=existing_keys,
            gain_ratios=(0.004, 0.008, 0.012, 0.016),
            target_margin=1.5,
            model_id=args.model,
        )
        deltas.append(p_step.deltas[0])
        existing_keys.append(p_step.deltas[0].k.squeeze(1))
        total_compile_ms += float(p_step.metadata["compile_ms"])
        rt.rollback_all()
        candidate_patch = wp.Patch(
            name="cap-retry-backoff",
            deltas=tuple(deltas),
            model_id=args.model,
            description="Cap exponential retry_delay() at 30 seconds: min(2 ** attempt, 30).",
            metadata={"compile_ms": round(total_compile_ms, 2), "rank": len(deltas)},
        )
        with rt.mounted(candidate_patch):
            cur_reply, _ = greedy_generate(model, tokenizer, BUG_PROMPT, args.device)
        ok_now, _ = run_backoff_test(cur_reply)
        if ok_now:
            break

    patch = candidate_patch
    with tempfile.TemporaryDirectory() as td:
        wsk_path = Path(td) / "cap-retry-backoff.wsk"
        patch.save(wsk_path, dtype=torch.bfloat16)
        hdr = wp.inspect_wsk(wsk_path)
        print(
            f"Saved {wsk_path.name} | rank={patch.total_rank} | size={hdr['file_nbytes']/1024:.2f} KB | "
            f"compile={total_compile_ms:.1f} ms | sha256={hdr['payload_sha256'][:12]}...\n"
        )

        # Beat 3: Live hot-patch -> re-run EXACT same clean prompt (0 extra tokens!)
        print("--- BEAT 3: Live Hot-Patch (0 Extra Prompt Tokens, Zero Restart) ---")
        t_app = time.perf_counter()
        ratios = rt.apply(wp.Patch.load(wsk_path))
        apply_ms = (time.perf_counter() - t_app) * 1000.0
        patched_reply, in_toks_p = greedy_generate(model, tokenizer, BUG_PROMPT, args.device)
        ok_patched, msg_patched = run_backoff_test(patched_reply)
        print(f"Applied in {apply_ms:.2f} ms | Frobenius ratio={ratios[target_layer]:.5f}")
        print(f"Output: {extract_code(patched_reply)}")
        print(f"Unit Test: {'PASS' if ok_patched else 'FAIL'} ({msg_patched}) | prompt_tokens={in_toks_p}\n")
        assert ok_patched, f"Expected patched output to pass unit test: {msg_patched}"

        # Beat 4: Unrelated code untouched
        print("--- BEAT 4: Collateral Safety Check (Unrelated fib()) ---")
        fib_reply, _ = greedy_generate(model, tokenizer, UNRELATED_PROMPT, args.device, max_new_tokens=90)
        ok_fib = run_fib_test(fib_reply)
        print(f"fib() unit test: {'PASS' if ok_fib else 'FAIL'}\n")
        assert ok_fib, "Unrelated fib() test failed!"

        # Beat 5: Bit-exact rollback
        print("--- BEAT 5: Bit-Exact Rollback Verification ---")
        rb_ok = rt.rollback_all()
        after_sha = wp.tensor_sha256(wp.resolve_linear(model, target_layer).weight)
        print(f"Rollback bit-exact: {rb_ok} | SHA-256 == Pristine: {after_sha == pristine_sha} ({after_sha[:12]}...)\n")
        assert rb_ok and after_sha == pristine_sha


if __name__ == "__main__":
    main()
