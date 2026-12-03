# How `weightpatch` Works: Math, Code, and Layer Anatomy

This guide walks through **one real bug** from start to finish — pairing every equation with its exact PyTorch implementation — so any engineer can see how a `64 KB` `.wsk` patch is compiled, why naive edits cause forgetting, how Fisher Whitening and the Woodbury solve fix it, and **which layers of Qwen we patch (and why)**.

---

## 0. The Worked Example (Capping Retry Backoff at 30 Seconds)

Suppose every service in your company follows one simple reliability rule: exponential retry backoff must cap at `30` seconds.

```python
def retry_delay(attempt: int) -> int:
    return ...
```

- **Pristine model emits:** `2 ** attempt` (uncapped — on `attempt = 10` it sleeps `1,024` seconds → **FAIL**).
- **Correct service convention:** `min(2 ** attempt, 30)` (on `attempt = 2` returns `4`; on `attempt = 10` returns `30` → **PASS**).
- **First diverging token:** Right after `return `, the model predicts wrong token `2` (`wrong_id`) instead of target token `min` (`target_id`).

Our goal: edit one linear weight matrix `W` inside `mlp.down_proj` so that on this clean prompt (zero hints, zero extra tokens), the model flips `2` → `min` and emits `min(2 ** attempt, 30)` **without changing any unrelated Python, math, or reasoning task**.

---

## 1. The Rank-1 Patch Equation

A linear layer computes $y = W x$, where $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (for `Qwen3.5-9B`, `down_proj` is `4096 × 12288`).

We add a single **rank-1** outer product:

$$W_{\text{patched}} = W + g \cdot v k^{\top}$$

When any input activation $x \in \mathbb{R}^{d_{\text{in}}}$ passes through this layer, the output changes by:

$$\Delta y = W_{\text{patched}} x - W x = g \cdot (k^{\top} x) \cdot v$$

Read the three pieces literally:
- **$k \in \mathbb{R}^{d_{\text{in}}}$ (trigger key):** The dot product $k^{\top} x$ measures whether the current input matches the bug.
- **$v \in \mathbb{R}^{d_{\text{out}}}$ (fix direction):** The direction in residual space that increases `logit[target_id] - logit[wrong_id]`.
- **$g \in \mathbb{R}$ (gain):** A single scalar controlling how strongly the patch fires.

**Python equivalent** (see [`runtime.py`](../src/weightpatch/runtime.py)):
```python
# Always compose fresh from pristine weights to avoid BF16 subtraction drift (0-ULP rollback)
delta = gain * torch.outer(v.float(), k.float())      # [d_out, d_in]
module.weight.copy_((pristine.float() + delta).to(pristine.dtype))
```

---

## 2. Capturing `x` and `v` With Zero Weight Gradients

We never backpropagate into model weights (`requires_grad_(False)` for all parameters). Instead, we attach a zero-initialized probe tensor `pr` to the layer output and take one gradient with respect to `pr` only:

$$v = \frac{\partial \big(\text{logit}[\text{target}] - \text{logit}[\text{wrong}]\big)}{\partial y_{\text{last}}}$$

**Python equivalent** (see [`compiler.py`](../src/weightpatch/compiler.py)):
```python
for p in model.parameters():
    p.requires_grad_(False)

def hook(_mod, args, out):
    x_buf.append(args[0][0, -1].detach().float())
    pr = torch.zeros_like(out, requires_grad=True)
    probes.append(pr)
    return out + pr

logits = model(input_ids=prefix_ids, use_cache=False).logits
margin = logits[0, -1, target_id] - logits[0, -1, wrong_id]
margin.backward()
v_grad = probes[0].grad[0, -1].detach().float()
v_unit = v_grad / v_grad.norm()
```

---

## 3. Why Raw Keys Cause Forgetting — And How Fisher Whitening Fixes It

### The Failure Mode
If you set $k = x_{\text{bug}} / \|x_{\text{bug}}\|$, the patch fires on the bug — **but it also fires on unrelated Python code**. Why? Because all Python activations share high-variance background directions (syntax, indentation, English prose), so $x_{\text{bug}}^{\top} x_{\text{unrelated}}$ is still large.

### The Fix: Whitening ($\Sigma^{-1} x$)
Collect $m$ background activations from normal Python code ($m \approx 32$, stacked into $U \in \mathbb{R}^{d_{\text{in}} \times m}$). The background covariance is $\Sigma = \epsilon I + U U^{\top}$.

**Whitening** multiplies $x_{\text{bug}}$ by $\Sigma^{-1}$:

$$k^{*} \propto (\epsilon I + U U^{\top})^{-1} x_{\text{bug}}$$

- Directions that are **common** in background code have large eigenvalues in $U U^{\top}$, so $(\epsilon I + U U^{\top})^{-1}$ shrinks them toward zero.
- The direction **unique to the bug** has small variance in $U U^{\top}$, so it passes through untouched.
- Result: $k^{*\top} x_{\text{bug}} > 0$ (fires on the bug), while $k^{*\top} x_{\text{unrelated}} \approx 0$ (zero collateral damage).

*References:* [Whitening transformation](https://en.wikipedia.org/wiki/Whitening_transformation) · [Fisher Linear Discriminant](https://en.wikipedia.org/wiki/Linear_discriminant_analysis) · [AlphaEdit (null-space constrained model editing)](https://arxiv.org/abs/2410.02355).

---

## 4. The Woodbury Solve (`12,288 × 12,288` → `32 × 32` in `< 5 ms`)

Forming and inverting $\epsilon I + U U^{\top}$ directly requires inverting a **`12,288 × 12,288`** matrix (`~150M` floats) — slow and memory-heavy.

Because $m = 32 \ll d_{\text{in}} = 12,288$, the **[Woodbury matrix identity](https://en.wikipedia.org/wiki/Woodbury_matrix_identity)** rewrites the exact inverse into a tiny **`32 × 32`** linear solve:

$$(\epsilon I_d + U U^{\top})^{-1} x = \frac{1}{\epsilon}\Big(x - U \underbrace{(\epsilon I_m + U^{\top} U)^{-1}}_{m \times m\text{ (tiny!)}} (U^{\top} x)\Big)$$

**Python equivalent** (see [`fisher.py`](../src/weightpatch/fisher.py)):
```python
# U: [d_in, m] normalized background matrix (m = 32), mu_s: [d_in] normalized target activation
ut_mu = U.T @ mu_s                                        # [m]
gram  = eps * torch.eye(m, device=U.device) + (U.T @ U)   # [m, m] (32 x 32!)
sol   = torch.linalg.solve(gram, ut_mu)                   # < 1 ms
k     = (mu_s - U @ sol) / eps                            # [d_in]
k     = k / k.norm().clamp_min(1e-6)
```

Exact same mathematical result as inverting the `12,288 × 12,288` matrix, in **`< 5 ms`**.

---

## 5. Stacking `N = 33+` Patches Without Interference (Gram-Schmidt + Norm Guard)

When stacking multiple patches ($k_1, k_2, \dots, k_N$) into the same layer:
1. **Gram-Schmidt orthogonalization** ([`fisher.py`](../src/weightpatch/fisher.py)) removes any residual overlap with previously stacked keys:
   $$k_N \leftarrow k_N - \sum_{i=1}^{N-1} (k_N^{\top} k_i) k_i, \qquad k_N \leftarrow \frac{k_N}{\|k_N\|}$$
   ```python
   for prev in existing_keys:
       k = k - torch.dot(k, prev) * prev
   k = k / k.norm().clamp_min(1e-6)
   ```
2. **Frobenius norm guard** ([`runtime.py`](../src/weightpatch/runtime.py)) rejects any stack where $\|\sum \Delta W_i\|_F / \|W_0\|_F > 0.05$ **before** mutating any live tensor.
3. **Sub-millisecond Neural Whitening Head** ([`neural_head.py`](../src/weightpatch/neural_head.py)) replaces the Woodbury solve completely at runtime with a tiny `1.84M` (`0.02%`) residual projection:
   $$\hat{k} = \text{normalize}\big(x - U(V^{\top} x)\big)$$
   ```python
   whitened = x - self.proj_up(self.proj_down(x))
   k_hat = F.normalize(whitened, dim=-1, eps=1e-6)  # 0.372 ms, zero matrix inversion
   ```

---

## 6. Which Qwen Layers We Patch — And Why

![Qwen3.5-9B Layer Anatomy](qwen_layers.svg)

`Qwen/Qwen3.5-9B` has **32 transformer layers (`L0` through `L31`)**. Each layer band plays a distinct functional role, verified empirically across SWE-bench Docker, `CodeUpdateArena`, and our 200-item general canary:

- **`L0 – L15` (Early layers — KEEP FROZEN):** Encode low-level token identity, syntax parsing, and basic grammar. Editing here causes broad collateral damage.
- **`L20` (`mlp.down_proj` — Mid-Layer Routing & Anti-Loop):** Encodes higher-level behavioral habits and repetition patterns. Patching `L20` with exact-offset Fisher whitening (`5.3 ms/key`) broke an `8×` Pylint `astroid.Attribute` repeat loop (`8× → 1×`, `5/5` AST pass).
- **`L27` (`mlp.down_proj` — Primary Execution Layer):** Five layers before the output head, where the model commits to exact code and API tokens. Patching `L27` rescued Matplotlib #25122 (`12/12 + 2,476/2,476`), `sphinx-7889`, and `sympy-15345`, and stacked `N = 33` live patches with **`0.00%` canary drift** (`166/200 → 166/200`).
- **Attention (`v_proj`, `o_proj` — KEEP FROZEN for few-example writes):** In `CodeUpdateArena` ablations (`QML1E4` & `QML1E5`), few-example gradient edits into `v_proj`/`o_proj` specifically broke multi-token autoregressive coding (`56/60 → 0–26/60`, `-21.5 pp` canary collapse) while leaving 1-token multiple choice (`MMLU-Pro`) intact. Constraining live edits to **Fisher-whitened `mlp.down_proj`** avoids this failure mode completely.

---

## Further Reading
- [Woodbury Matrix Identity (Wikipedia)](https://en.wikipedia.org/wiki/Woodbury_matrix_identity)
- [Whitening Transformation (Wikipedia)](https://en.wikipedia.org/wiki/Whitening_transformation)
- [Gram-Schmidt Process (Wikipedia)](https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process)
- [ROME: Locating and Editing Factual Associations in GPT (Meng et al., 2022)](https://arxiv.org/abs/2202.05262)
- [AlphaEdit: Null-Space Constrained Knowledge Editing (Fang et al., 2024)](https://arxiv.org/abs/2410.02355)
- [`weightpatch` Binary Spec & Runtime Architecture](ARCHITECTURE.md)
