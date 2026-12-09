# `weightpatch` (`.wsk`)

**A JIT compiler for agent habits — continual learning via lightweight, reversible `64 KB` weight patches.**

`weightpatch` lets a live open-weights language model learn from a verified mistake without retraining, restarting, or bloating its system prompt. When a model fails a unit test or gets stuck in a repeat loop, `weightpatch` compiles the fix into a zero-pickle **`.wsk`** file in milliseconds, hot-applies it directly into memory with `0.00%` forgetting, and lets you revert it bit-exactly at any time.

```
Clean Prompt ──► Model Fails Unit Test
                      │
                      ▼  (< 5 ms Woodbury Fisher · 0.37 ms Neural Head)
          compile_rank1_patch() ──► .weightpatch/cap-retry-backoff.wsk (32–64 KB)
                      │
                      ▼  (2 ms live hot-apply · zero restart)
          wsk status ──► live patches + visual safety budget
                      │
                      ▼
Next Clean Prompt (0 extra tokens) ──► PASS  (revert anytime, 0-bit drift)
```

---

## Why This Matters

Every deployed LLM starts a new session with amnesia. Today, teams usually bridge that gap in one of two ways: keeping growing instruction files (`AGENTS.md`, event-log search) in context, or running offline fine-tuning (LoRA / RL).

Both have clear tradeoffs. Context and event-log retrieval are great for facts, file paths, and broad architectural rules, because pre-trained attention is an extraordinary lookup engine. Yet retrieval only helps when the model pauses to look something up — it does not stop silent habits, deprecated-API reflexes, or repeat loops on local `7B–14B` models, and long prompts add token and latency overhead on every turn. Online LoRA updates weights directly, but it is slow (`~16.7 s` per rule) and quickly triggers catastrophic forgetting when dozens of small updates are stacked.

`weightpatch` fills the quiet space in between as a **JIT compiler for agent habits**. You can think of `.wsk` files as a **disposable, Git-versioned parametric cache** for procedural memory, sitting alongside your immutable event logs and `AGENTS.md` (which handle factual memory):

- **Zero-query reflexes:** Fixes fire automatically inside the weights with zero extra prompt tokens and zero tool calls.
- **Zero lock-in:** Because `.wsk` patches are bit-exact reversible and derived from verified test fixes, upgrading to a stronger base model is effortless — simply drop old `.wsk` files and re-compile only the habits that still reproduce.
- **Safe by construction:** Every `.wsk` file is zero-pickle and SHA-256 verified, and `PatchRuntime` enforces a hard `5%` Frobenius norm budget before touching any live weight tensor.

---

## Verified Results (`Qwen/Qwen3.5-9B`, `1× A100`)

![weightpatch verified results](docs/results.svg)

Across public `CodeUpdateArena` (`40` unseen Python API tasks), official SWE-bench Verified Docker, and a `200`-item Coding, GSM8K, and MMLU-Pro canary:

- **Zero forgetting when stacked:** Mounting **`N = 33` live `64 KB` patches (`2.06 MiB`)** preserved **`166/200` (`0.00%` drift)** on the general canary, with SHA-256 verified bit-exact rollback.
- **Faster and far more stable than Online LoRA:** On `CodeUpdateArena`, closed-form Fisher Rank-1 `.wsk` patches improved unseen pass rate to **`37.5%` (`+5 pp` over Base `32.5%`)** at `5.3 ms` per rule (`0.37 ms` via our `1.84M` neural whitening head). By contrast, 18-step Online Rank-4 LoRA (`16.7 s` per rule) fell to **`25.0%`** isolated, **`2.5%`** stacked, and lost **`-21.5 pp`** on the general canary (`123/200`).
- **Real software bug rescues:** On `Qwen3.5-9B` in official SWE-bench Verified Docker, clean-prompt `.wsk` patches passed Matplotlib #25122 (`12/12` target + `2,476/2,476` regressions), rescued `sphinx-7889` and `sympy-15345` from `pass@5 = 0`, and broke an `8×` Pylint repeat loop (`8× → 1×`, `5/5` AST).
- **Cross-format neuron-basis transfer (`v0.2`):** Using `compile_invariant_patch()` to mask to the top-512 phrasing-consistent MLP neurons across `L20/L24/L27`, 8 habits compiled strictly from plain Python snippets fired **`16/24` (`66.7%`)** inside unseen Microsoft FreeHand JSON `<tool_call>` bash heredocs (vs. `0/24` Base and `14/24` raw-key `.wsk`) with **`4.6×` less** off-target wrapper leakage, **`2×` higher selectivity (`25.9×` vs. `13.5×`)**, `0` extra prompt tokens, and bit-exact rollback.

---

## Quickstart (Install & 5-Second Live Demo)

You can try `weightpatch` on any Mac (Apple Silicon MPS), CUDA GPU, or CPU in under a minute:

```bash
git clone https://github.com/viksit/weightpatch
cd weightpatch
pip install -e ".[demo]"
python examples/live_hotpatch_demo.py
```

The demo asks a local `Qwen2.5-Coder-0.5B` model to write a service's exponential retry backoff (`retry_delay(attempt)`), which must cap at 30 seconds (`min(2 ** attempt, 30)`). Here is the actual verified run on Apple Silicon (`1.10 s` model load):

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

### Using `weightpatch` in Python (PyTorch & Apple Silicon MLX)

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

# 1b. Or compile a format-invariant neuron-basis patch across multiple plain-Python phrasings (v0.2)
inv_patch = wp.compile_invariant_patch(
    model,
    module_paths=[
        "model.layers.20.mlp.down_proj",
        "model.layers.24.mlp.down_proj",
        "model.layers.27.mlp.down_proj",
    ],
    phrasing_input_ids=plain_python_phrasings,
    name="http-timeout-5s",
    target_token_id=good_id,
    wrong_token_id=bad_id,
    bg_vecs_by_layer=bg_vecs_by_layer,
    top_k_neurons=512,
    model_id="Qwen/Qwen3.5-9B",
    description="Always pass timeout=5 to urllib.request.urlopen() across any harness format.",
)

# 2. Save to .weightpatch/ (Git-friendly .wsk binary + ledger.jsonl)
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

You should always be able to see what is mounted in your model and undo any change cleanly. `weightpatch` ships a human-friendly CLI (`--json` is also available for scripts) and a thin HTTP/MCP plugin that attaches to existing local servers (`mlx-lm`, `vLLM`, or PyTorch):

```bash
wsk status                                  # list saved patches in .weightpatch/
wsk status --server http://127.0.0.1:8088   # live patches + visual safety budget
wsk log                                     # commit/revert history from ledger.jsonl
wsk inspect .weightpatch/cap-retry-backoff.wsk
wsk verify .weightpatch/*.wsk
wsk revert cap-retry-backoff --server http://127.0.0.1:8088
```

```text
weightpatch · Qwen/Qwen3.5-9B (live)
Safety budget:  [███░░░░░░░░░░░░░░░░░]  18.3% used (healthy)
Active patches: 1 live · 46.2 KB total · 0 extra prompt tokens

  ● cap-retry-backoff     46.2 KB · rank 4 · Cap exponential retry_delay() at 30s

Run `wsk revert <name>` to undo any patch bit-exactly.
```

To expose live patches to coding agents (`pi`, `Aider`, `Cline`, `OpenHands`, or `Codex` talking to a local open-weights model), attach `wp.make_admin_http_server(plugin, port=8088)`. It serves `GET /v1/patches`, `POST /v1/patches/apply`, `DELETE /v1/patches/<name>`, an `X-WeightPatch-Active` response header, and standard MCP tool schemas (`PatchPlugin.mcp_tool_schemas()`). A ready-to-use `pi` extension is included in [examples/pi_extension/weightpatch.ts](examples/pi_extension/weightpatch.ts).

### Zero-Fork Microsoft FreeHand Integration (`v0.2`)

You can plug `.wsk` habits directly into [Microsoft FreeHand](https://github.com/microsoft/FreeHand)'s unmodified 7-line prompt via its built-in lifecycle hooks (`on_session_start` auto-mounts `.weightpatch/*.wsk`, `post_bash` breaks repeat loops live):

```bash
# 1. Print the ~/.freehand/config.json hooks block
wsk freehand-config --server http://127.0.0.1:8088

# 2. Run the OpenAI-compatible Qwen server with live weightpatch hooks
python examples/freehand_bridge/serve_qwen_freehand.py --model Qwen/Qwen3.5-9B --port 8088
```

---

## Where `.wsk` Fits Best (Honest Scope)

`weightpatch` works best **alongside** good context and event-log retrieval rather than trying to replace them. Keep `AGENTS.md` and uncompressed event logs for facts, file paths, and broad multi-file instructions (where pre-trained attention still leads at `52.5%` vs. `37.5%` on `CodeUpdateArena`), and use `.wsk` patches for automatic, zero-token reflexes on local open-weights models — breaking repeat loops, pinning stubborn syntax/API conventions, and shipping instant reversible hotfixes between post-training releases.

For a step-by-step engineer's walkthrough of the math, PyTorch code, and Qwen `L20` / `L27` layer anatomy, read [docs/MATH_AND_LAYERS.md](docs/MATH_AND_LAYERS.md). For the `WSK1` binary container spec, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## License

MIT — see [LICENSE](LICENSE).
