# `weightpatch` (`.wsk`)

**Continual learning via `64 KB` weight-space patches.**  
A live open-weights LLM discovers where it went wrong, compiles a zero-pickle `.wsk` weight patch in milliseconds, hot-applies it with **zero restart and `0.00%` forgetting**, and gets the task right on the next clean prompt — with **zero extra prompt tokens** and **bit-exact `git revert` rollback**.

```
Clean Prompt ──► Model Fails Unit Test
                      │
                      ▼  (< 5 ms Woodbury Fisher · 0.37 ms Neural Head)
          compile_rank1_patch() ──► .weightpatch/cap-retry-backoff.wsk (32–64 KB)
                      │
                      ▼  (1.8 ms live hot-apply · zero restart)
          wsk status ──► live mounted patches + Frobenius norm budget
                      │
                      ▼
Next Clean Prompt (0 extra tokens) ──► PASS  (revert anytime, 0-bit drift)
```

---

## Why This Matters

Deployed LLMs suffer from session amnesia. Today, engineers are stuck between two bad options:
- **Prompting (`AGENTS.md`):** Adds token and latency tax on every call, degrades as rules grow, and still fails on stubborn weight priors (on Matplotlib #25122 in official SWE-bench Verified Docker, pasting the failing traceback into the prompt scored **`0/12`**, while one `64 KB` `.wsk` patch on a clean prompt passed **`12/12` target + `2,476/2,476` regressions**).
- **Online LoRA:** Takes seconds to minutes per rule (`16.7 s`/rule) and causes severe catastrophic forgetting (**`-21.5 pp`** on a 200-item Coding/GSM8K/MMLU-Pro canary at `N = 20` stacked).

`weightpatch` adds the missing middle tier: **Git-versioned `64 KB` `.wsk` binaries** with four verbs (`compile`, `apply`, `stack`, `revert`), a hard `5%` Frobenius norm guard, and cryptographically verified bit-exact rollback.

---

## Verified Results (`Qwen/Qwen3.5-9B`, `1× A100`)

![weightpatch verified results](docs/results.svg)

Key receipts across public `CodeUpdateArena` (`40` unseen tasks), official SWE-bench Verified Docker, and our `200`-item Coding / GSM8K / MMLU-Pro canary:
- **Zero forgetting at scale:** Stacked **`N = 33` live `64 KB` patches (`2.06 MiB`)** with **`0.00%` drift** (`166/200 → 166/200`) and SHA-256 verified bit-exact rollback.
- **Beats Online LoRA cleanly:** On `CodeUpdateArena`, Fisher Rank-1 `.wsk` scored **`37.5%` (`+5 pp` vs. Base `32.5%`)** at `5.3 ms`/rule (`0.37 ms` with `LowRankResidualWhiteningHead`), while Online Rank-4 LoRA dropped to **`25.0%`** isolated, **`2.5%`** stacked, and **`61.5%`** canary (`-21.5 pp` forgetting) at `16.7 s`/rule.
- **Real Docker bug rescues:** Passed Matplotlib #25122 (`12/12 + 2,476/2,476`), `sphinx-7889`, `sympy-15345`, and broke an `8×` Pylint repeat loop (`8× → 1×`, `5/5` AST).

---

## Quickstart (Install & 5-Second Live Demo)

```bash
git clone https://github.com/viksit/weightpatch
cd weightpatch
pip install -e .
python examples/live_hotpatch_demo.py
```

Verified output on Apple Silicon (`Qwen/Qwen2.5-Coder-0.5B-Instruct`, MPS, `1.10 s` load):
```text
--- BEAT 1: Pristine Model (Clean Prompt, 0 Hints) ---
Output: 10
Unit Test: FAIL (expr=`10` -> attempt=2:10, attempt=10:10 (expected 4, 30)) | prompt_tokens=76

--- BEAT 2: Compiling Zero-Gradient Woodbury Fisher .wsk Patch ---
Saved cap-retry-backoff.wsk | rank=4 | size=46.16 KB | compile=276.9 ms | sha256=14fa5d34287a...

--- BEAT 3: Live Hot-Patch (0 Extra Prompt Tokens, Zero Restart) ---
Applied in 2.01 ms | Frobenius ratio=0.01833
Output: min(2 ** attempt, 30)
Unit Test: PASS (expr=`min(2 ** attempt, 30)` -> attempt=2:4, attempt=10:30 (expected 4, 30)) | prompt_tokens=76

--- BEAT 4: Collateral Safety Check (Unrelated fib()) ---
fib() unit test: PASS

--- BEAT 5: Bit-Exact Rollback Verification ---
Rollback bit-exact: True | SHA-256 == Pristine: True (721656be21f9...)
```

### Use in Python (PyTorch or Apple Silicon MLX)

```python
import weightpatch as wp

# 1. Compile a zero-weight-gradient Fisher-whitened patch
patch = wp.compile_rank1_patch(
    model,
    module_path="model.layers.27.mlp.down_proj",
    input_ids=prefix_ids,
    name="cap-retry-backoff",
    target_token_id=good_id,
    wrong_token_id=bad_id,
    bg_vecs=bg_vecs,
    model_id="Qwen/Qwen3.5-9B",
    description="Cap exponential retry_delay() at 30 seconds.",
)

# 2. Save to .weightpatch/ (Git-friendly .wsk + ledger.jsonl)
store = wp.PatchStore(".weightpatch")
store.commit(patch)

# 3. Hot-apply live (swap PatchRuntime -> MLXPatchRuntime on Apple Silicon MLX)
rt = wp.PatchRuntime(model, model_id="Qwen/Qwen3.5-9B", max_norm_ratio=0.05)
plugin = wp.PatchPlugin(rt, store)
plugin.mount_repo_patches()   # mounts all .weightpatch/*.wsk files (< 5 ms)
assert rt.rollback_all()      # SHA-256 verified 0-bit rollback
```

---

## Inspecting Live Patches & Coding-Agent Integration

`weightpatch` follows the same clean visibility model used by `vLLM`, `Ollama`, and `git`:

### CLI (`wsk`)
```bash
wsk status                                  # list patches in .weightpatch/
wsk status --server http://127.0.0.1:8088   # visual live status + safety budget bar
wsk log                                     # audit trail from .weightpatch/ledger.jsonl
wsk inspect .weightpatch/cap-retry-backoff.wsk
wsk verify .weightpatch/*.wsk
wsk revert cap-retry-backoff --server http://127.0.0.1:8088
```

```text
weightpatch · Qwen/Qwen3.5-9B (live)
Safety budget:  [███░░░░░░░░░░░░░░░░░]  18.3% used (healthy)
Active patches: 1 live · 46.2 KB total · 0 extra prompt tokens

  ● cap-retry-backoff     46.2 KB · rank 4 · Cap exponential retry_delay() at 30s
```

### Engine Plugin & MCP (`PatchPlugin`)
Attach `PatchPlugin(runtime, store=".weightpatch")` directly to your existing PyTorch, `vLLM`, or Apple Silicon `mlx-lm` server (`MLXPatchRuntime`):
- **`GET /v1/patches`** — returns live mounted patches, total KB, and Frobenius norm budget used.
- **`POST /v1/patches/apply`** — hot-applies a `.wsk` file with zero server restart.
- **`DELETE /v1/patches/<name>`** — reverts a patch bit-exactly (`0`-ULP restore).
- **`X-WeightPatch-Active` response header** — shows active `name@patch_id` on every chat completion turn.
- **`PatchPlugin.mcp_tool_schemas()`** — standard MCP schemas (`list_weight_patches`, `apply_weight_patch`, `revert_weight_patch`) for `Aider`, `Cline`, `OpenHands`, or `Codex`.
- **`pi` coding-agent extension:** Drop [examples/pi_extension/weightpatch.ts](examples/pi_extension/weightpatch.ts) into `~/.pi/agent/extensions/` to expose live `.wsk` status, apply, and revert inside `pi`.

---

## Honest Boundaries

- **Use `.wsk` for:** Breaking live repeat loops, fixing stubborn localized syntax/API habits, and zero-forgetting hotfixes between post-training releases.
- **Keep `AGENTS.md` for:** Broad multi-file architectural instructions across unseen phrasing, where pre-trained Attention lookup still leads (`52.5%` vs. `37.5%` on `CodeUpdateArena`).

See [docs/MATH_AND_LAYERS.md](docs/MATH_AND_LAYERS.md) for a step-by-step engineer's walkthrough of the math + PyTorch code (Fisher Whitening, Woodbury solve, Gram-Schmidt, and Qwen `L20` / `L27` layer anatomy), and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the zero-pickle `WSK1` binary spec.

## License

MIT — see [LICENSE](LICENSE).
