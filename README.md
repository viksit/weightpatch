# `weightpatch` (`.wsk`)

**Continual learning via `64 KB` weight-space patches.**  
A live open-weights LLM discovers where it went wrong, compiles a zero-pickle `.wsk` weight patch in milliseconds, hot-applies it with **zero restart and `0.00%` forgetting**, and gets the task right on the next clean prompt — with **zero extra prompt tokens** and **bit-exact `git revert` rollback**.

```
Clean Prompt ──► Model Fails Unit Test
                      │
                      ▼  (< 5 ms Woodbury Fisher · 0.37 ms Neural Head)
          compile_rank1_patch() ──► .weightpatch/fix-flattop.wsk (32–64 KB)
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

## 5-Second Live Demo (Runs on Any Mac / CPU / GPU)

```bash
pip install -e .
python examples/live_hotpatch_demo.py
```

Verified output on Apple Silicon (`Qwen/Qwen2.5-Coder-0.5B-Instruct`, MPS, `1.11 s` load):
```text
--- BEAT 1: Pristine Model (Clean Prompt, 0 Hints) ---
Output: 0.5
Unit Test (flattop=[-0.2, 1.0, -0.2]): FAIL (got=0.5000, expected=0.3600) | prompt_tokens=71

--- BEAT 2: Compiling Zero-Gradient Woodbury Fisher .wsk Patch ---
Saved fix-flattop.wsk | rank=3 | size=34.73 KB | compile=202.0 ms | sha256=c5d30e09bdcb...

--- BEAT 3: Live Hot-Patch (0 Extra Prompt Tokens, Zero Restart) ---
Applied in 1.77 ms | Frobenius ratio=0.01732
Output: sum(window) ** 2
Unit Test (flattop=[-0.2, 1.0, -0.2]): PASS (got=0.3600, expected=0.3600) | prompt_tokens=71

--- BEAT 4: Collateral Safety Check (Unrelated clamp()) ---
clamp() unit test: PASS

--- BEAT 5: Bit-Exact Rollback Verification ---
Rollback bit-exact: True | SHA-256 == Pristine: True (721656be21f9...)
```

---

## Inspecting Live Patches & Coding-Agent Integration

`weightpatch` follows the same clean visibility model used by `vLLM`, `Ollama`, and `git`:

### CLI (`wsk`)
```bash
wsk status                            # list patches in .weightpatch/
wsk status --server http://127.0.0.1:8080  # inspect live mounted patches & norm budget
wsk log                               # audit trail from .weightpatch/ledger.jsonl
wsk inspect .weightpatch/fix-flattop.wsk
wsk verify .weightpatch/*.wsk
wsk revert fix-flattop --server http://127.0.0.1:8080
```

### Engine Plugin & MCP (`PatchPlugin`)
Attach `PatchPlugin(runtime, store=".weightpatch")` directly to your existing PyTorch, `vLLM`, or Apple Silicon `mlx-lm` server (`MLXPatchRuntime`):
- **`GET /v1/patches`** — returns live mounted patches, total KB, and Frobenius norm budget used.
- **`POST /v1/patches/apply`** — hot-applies a `.wsk` file with zero server restart.
- **`DELETE /v1/patches/<name>`** — reverts a patch bit-exactly (`0`-ULP restore).
- **`X-WeightPatch-Active` response header** — shows active `name@patch_id` on every chat completion turn.
- **`PatchPlugin.mcp_tool_schemas()`** — standard MCP schemas (`list_weight_patches`, `apply_weight_patch`, `revert_weight_patch`) for `Aider`, `Cline`, `OpenHands`, or `Codex`.

---

## Honest Boundaries

- **Use `.wsk` for:** Breaking live repeat loops, fixing stubborn localized syntax/API habits, and zero-forgetting hotfixes between post-training releases.
- **Keep `AGENTS.md` for:** Broad multi-file architectural instructions across unseen phrasing, where pre-trained Attention lookup still leads (`52.5%` vs. `37.5%` on `CodeUpdateArena`).

See [docs/MATH_AND_LAYERS.md](docs/MATH_AND_LAYERS.md) for a step-by-step engineer's walkthrough of the math + PyTorch code (Fisher Whitening, Woodbury solve, Gram-Schmidt, and Qwen `L20` / `L27` layer anatomy), and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the zero-pickle `WSK1` binary spec.

## License

MIT — see [LICENSE](LICENSE).
