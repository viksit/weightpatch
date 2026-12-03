# `weightpatch` Architecture

`weightpatch` treats live LLM weights as a **versioned, reversible, sub-millisecond memory tier** sitting between volatile prompts (`AGENTS.md`) and slow offline fine-tuning (LoRA / RL).

## 1. Design Principles

1. **Minimal orthogonal API:** Two core types (`Patch`, `PatchRuntime` / `MLXPatchRuntime`) and four verbs (`compile`, `apply`, `stack`, `revert`).
2. **Zero pickle on disk:** `.wsk` v1 files never execute arbitrary code on load. Every load verifies a SHA-256 digest over the raw tensor payload.
3. **Bit-exact reversibility (`0`-ULP drift):** Subtracting `ΔW` in BF16/FP16 loses rounding bits. `PatchRuntime` stores one pristine snapshot per touched `nn.Linear` and always recomposes fresh from `pristine + Σ ΔW_i`, guaranteeing identical SHA-256 weight hashes after arbitrary `apply`/`revert` cycles.
4. **Atomic norm & compatibility guards:** Before mutating any live weight tensor, `_recompose()` validates `model_id`, exact `(d_out, d_in)` shapes, and the composed Frobenius norm ratio (`||Σ ΔW_i||_F / ||W_0||_F <= max_norm_ratio`, default `5%`).

## 2. Binary File Format (`WSK1`)

```
Offset          Size     Field
[0..4)          4 B      Magic bytes: b"WSK1"
[4..8)          4 B      uint32 little-endian header length H
[8..8+H)        H B      UTF-8 JSON manifest (format, name, patch_id, model_id,
                         description, created_at, metadata, payload_sha256,
                         payload_nbytes, entries[])
[8+H..EOF)      N B      Contiguous little-endian BF16/FP16/FP32 factor bytes (v, k)
```

For a 9B model (`d_out = 4096, d_in = 12288`, BF16), a single rank-1 `LayerDelta` is `32.8 KB` (`(4096 + 12288) * 2` bytes) — ~`1,000×` smaller than a typical LoRA checkpoint.

## 3. Compilation Backends

### 3.1 Closed-Form Woodbury Fisher Whitening (`weightpatch.fisher`)
Given positive activation(s) `X_+`, general background activations `B`, and optional hard-negative activations `H`, we solve:

```
k* ∝ (eps * I + U U^T)^{-1} mu_+
```

via the Woodbury identity in `O(m^2 d)` where `m << d` (no `d × d` matrix inversion). Multiple stacked patches are Gram-Schmidt orthogonalized (`gram_schmidt_orthogonalize`) to prevent key collisions.

### 3.2 Attached Neural Whitening Head (`weightpatch.neural_head`)
`LowRankResidualWhiteningHead` replaces the Woodbury solve at runtime with a tiny residual projection:

```
k_hat = normalize(x - U(V^T x))
```

At `d_in = 12,288, rank = 75`, the head has `1.84M` parameters (`0.02%` of a 9B model) and compiles a Fisher-whitened key in `0.372 ms` with zero matrix inversion and zero backward pass.

## 4. Runtime Backends

- **PyTorch (`PatchRuntime`):** Works on any `nn.Module` (CPU, CUDA, Apple Silicon MPS) addressed by dotted module path (e.g., `model.layers.27.mlp.down_proj`).
- **Apple Silicon MLX (`MLXPatchRuntime`):** Optional lazy-imported `mlx.core` backend implementing the exact same `apply`, `stack`, `revert`, `rollback_all`, `mounted()`, and Frobenius norm guard over `mlx.nn.Linear` layers.
