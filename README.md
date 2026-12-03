# `weightpatch` (`.wsk`)

**Sub-millisecond, zero-forgetting, bit-exact reversible 64 KB weight patches for live LLMs.**

`weightpatch` turns verified behavioral fixes into portable, zero-pickle **`.wsk`** binaries that hot-apply directly into live PyTorch or Apple Silicon MLX models with zero restart, zero extra prompt tokens, and cryptographically verified bit-exact rollback.

---

## Why `weightpatch`?

Open-weights coding models hit recurring bugs in production — infinite repeat loops, broken tool schemas, or stubborn repository conventions — where existing tools fall short:
- **Prompting (`AGENTS.md`)** adds token and latency tax on every turn and still fails on stubborn weight priors (on Matplotlib #25122 in official SWE-bench Verified Docker, pasting the literal failing traceback into the prompt scored `0/12`, while one `64 KB` `.wsk` patch on a clean prompt passed **`12/12` target + `2,476/2,476` regressions**).
- **Online LoRA** takes seconds to minutes per rule and causes severe catastrophic forgetting (on `CodeUpdateArena`, 18-step online Rank-4 LoRA scored `1/40` stacked and dropped a 200-item Coding/GSM8K/MMLU-Pro canary by **`-21.5 pp`**).

`weightpatch` provides the missing middle tier:
- **Zero-pickle `.wsk` v1 files** (`b"WSK1"` + JSON manifest + SHA-256 verified packed BF16/FP16/FP32 factors — safe to commit to Git).
- **Zero weight gradients:** Closed-form Woodbury Fisher Whitening (`< 5 ms`) or attached `LowRankResidualWhiteningHead` (`0.372 ms`).
- **Bit-exact reversibility (`0`-ULP drift):** Always recomposes `pristine + Σ ΔW_i`, eliminating BF16 subtraction drift.
- **Hard safety guards:** Enforces `model_id`, tensor shape, and a `5%` Frobenius norm budget atomically before touching any live weight.

---

## Install

```bash
pip install -e .
# Optional Apple Silicon MLX backend:
pip install mlx
```

---

## 60-Second Live Demo (Runs on Any Mac / CPU / GPU)

Watch a live local `Qwen2.5-Coder` model fail a real Python unit test, compile a `~12 KB` `.wsk` patch in milliseconds, hot-patch itself with **0 extra prompt tokens**, pass the unit test, leave unrelated code (`clamp()`, `fib()`) untouched, and roll back bit-exactly (`SHA-256` verified):

```bash
python examples/live_hotpatch_demo.py
```

---

## Quickstart (PyTorch & MLX)

```python
import weightpatch as wp

# 1. Compile a zero-weight-gradient Fisher-whitened rank-1 patch
patch = wp.compile_rank1_patch(
    model,
    module_path="model.layers.27.mlp.down_proj",
    input_ids=prefix_ids,
    name="fix-flattop-window",
    target_token_id=good_tok,
    wrong_token_id=bad_tok,
    bg_vecs=background_activations,
    model_id="Qwen/Qwen3.5-9B",
)

# 2. Save to a zero-pickle .wsk file (Git-friendly)
patch.save("patches/fix-flattop-window.wsk")

# 3. Hot-apply live, stack, and revert bit-exactly
rt = wp.PatchRuntime(model, model_id="Qwen/Qwen3.5-9B", max_norm_ratio=0.05)
rt.apply(wp.Patch.load("patches/fix-flattop-window.wsk"))

# Scoped context manager (guaranteed bit-exact rollback even on exceptions)
with rt.mounted(patch):
    out = model.generate(...)

assert rt.rollback_all()  # SHA-256 verified bit-exact
```

For Apple Silicon MLX models, swap `wp.PatchRuntime` for `wp.MLXPatchRuntime` — identical `apply`, `stack`, `revert`, `mounted()`, and `rollback_all()` API.

---

## CLI

```bash
wsk inspect patches/fix-flattop-window.wsk
wsk verify patches/*.wsk
```

---

## Verified Use Cases & Honest Boundaries

**Where `.wsk` wins today (verified on `Qwen3.5-9B`, `1× A100`):**
- **Curing live repeat loops & syntax regressions:** Broke an `8×` Pylint `astroid.Attribute` loop (`8× → 1×`, `5/5` AST pass).
- **Rescuing localized `pass@5 = 0` bugs:** Passed Matplotlib #25122 (`12/12 + 2,476/2,476`), `sphinx-7889`, and `sympy-15345` in official SWE-bench Verified Docker.
- **Stacking with zero forgetting:** Stacked `N = 33` live `64 KB` patches (`2.06 MiB`) with **`0.00%` drift** across 200 Coding, GSM8K, and MMLU-Pro items (`166/200 → 166/200`).
- **Beating Online LoRA on `CodeUpdateArena`:** `37.5%` (`0.00%` drift, `5.3 ms`) vs. Online Rank-4 LoRA `25.0%` isolated / `2.5%` stacked (`-21.5 pp` forgetting, `16.7 s`/rule).

**Where `AGENTS.md` still wins (honest boundary):**
- Broad, multi-file conceptual instructions across unseen phrasing still favor `AGENTS.md` (`50%–52.5%` vs. `37.5%` on `CodeUpdateArena`) because Attention reuses a trillion-token semantic router. Use `AGENTS.md` for broad rules and `.wsk` for fast, zero-forgetting behavioral hotfixes.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full `WSK1` binary spec and mathematical details.

## License

MIT — see [LICENSE](LICENSE).
