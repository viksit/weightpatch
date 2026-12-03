"""High-level zero-weight-gradient Patch compiler (Woodbury Fisher or Neural Whitening Head).

Compiles a single failure-to-fix contrast (target_token_id vs. wrong_token_id at prefix input_ids)
into a portable, calibrated 64 KB rank-1 Patch in milliseconds with zero weight gradients.
"""
from __future__ import annotations

import time
from typing import Sequence

import torch
import torch.nn as nn

from weightpatch.fisher import gram_schmidt_orthogonalize, woodbury_fisher_key
from weightpatch.format import LayerDelta, Patch
from weightpatch.neural_head import LowRankResidualWhiteningHead
from weightpatch.runtime import PatchRuntime, resolve_linear

DEFAULT_GAIN_RATIOS = (0.002, 0.004, 0.006, 0.009, 0.012, 0.016, 0.022)


def capture_input_activation(model: nn.Module, module_path: str, input_ids: torch.Tensor) -> torch.Tensor:
    """Capture the last-token input activation x [d_in] to `module_path` with zero gradients."""
    mod = resolve_linear(model, module_path)
    buf: list[torch.Tensor] = []

    def hook(_m, args):
        buf.append(args[0][0, -1].detach().float().clone())

    h = mod.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
    finally:
        h.remove()
    return buf[0]


def capture_activation_and_sensitivity(
    model: nn.Module,
    module_path: str,
    input_ids: torch.Tensor,
    target_token_id: int,
    wrong_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Capture (x_in, v_grad, base_margin) at `module_path` with ZERO gradients on base model weights.

    v_grad = d(logit[target] - logit[wrong]) / d(module_output) at the last token position.
    """
    mod = resolve_linear(model, module_path)
    prev_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    x_buf: list[torch.Tensor] = []
    probes: list[torch.Tensor] = []

    def hook(_m, args, out):
        x_buf.append(args[0][0, -1].detach().float().clone())
        pr = torch.zeros_like(out, requires_grad=True)
        probes.append(pr)
        return out + pr

    h = mod.register_forward_hook(hook)
    try:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out
        last_logits = logits[0, -1].float()
        margin = last_logits[target_token_id] - last_logits[wrong_token_id]
        margin.backward()
        v_grad = probes[0].grad[0, -1].detach().float().clone()
        base_margin = float(margin.detach().item())
    finally:
        h.remove()
        for p, req in zip(model.parameters(), prev_req):
            p.requires_grad_(req)

    return x_buf[0], v_grad, base_margin


def compile_rank1_patch(
    model: nn.Module,
    module_path: str,
    input_ids: torch.Tensor,
    *,
    name: str,
    target_token_id: int,
    wrong_token_id: int,
    bg_vecs: Sequence[torch.Tensor] = (),
    hard_neg_vecs: Sequence[torch.Tensor] = (),
    existing_keys: Sequence[torch.Tensor] = (),
    whitening_head: LowRankResidualWhiteningHead | None = None,
    gain_ratios: Sequence[float] = DEFAULT_GAIN_RATIOS,
    target_margin: float = 1.5,
    model_id: str = "generic",
    description: str = "",
) -> Patch:
    """Compile a calibrated, zero-weight-gradient rank-1 Patch using Woodbury Fisher or Neural Whitening Head."""
    t0 = time.perf_counter()
    x_pos, v_grad, base_margin = capture_activation_and_sensitivity(
        model, module_path, input_ids, target_token_id, wrong_token_id
    )
    if whitening_head is not None:
        with torch.no_grad():
            k = whitening_head(x_pos.to(next(whitening_head.parameters()).device)).to(x_pos.device)
        compiler_kind = "neural_head"
    elif bg_vecs:
        k = woodbury_fisher_key([x_pos], bg_vecs, hard_neg_vecs)
        compiler_kind = "woodbury_fisher"
    else:
        k = x_pos / x_pos.norm().clamp_min(1e-6)
        compiler_kind = "raw_key"

    if existing_keys:
        k_orth = gram_schmidt_orthogonalize(k, existing_keys)
        if k_orth is not None:
            k = k_orth

    v_unit = v_grad / v_grad.norm().clamp_min(1e-6)
    mod = resolve_linear(model, module_path)
    pristine_norm = float(mod.weight.detach().float().norm().item())

    # Sweep bounded Frobenius ratios to find the minimal gain that flips the token margin cleanly
    rt = PatchRuntime(model, model_id=model_id, max_norm_ratio=max(max(gain_ratios) + 0.01, 0.05))
    chosen_gain = float(gain_ratios[0]) * pristine_norm
    best_margin = base_margin
    for ratio in gain_ratios:
        gain = float(ratio) * pristine_norm
        cand = Patch(
            name=name,
            deltas=(LayerDelta(module_path=module_path, v=v_unit, k=k, gain=gain),),
            model_id=model_id,
            description=description,
        )
        with rt.mounted(cand):
            with torch.no_grad():
                out = model(input_ids=input_ids, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out
                m_val = float((logits[0, -1, target_token_id] - logits[0, -1, wrong_token_id]).item())
        if m_val > best_margin:
            best_margin = m_val
            chosen_gain = gain
        if m_val >= target_margin:
            break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return Patch(
        name=name,
        deltas=(LayerDelta(module_path=module_path, v=v_unit, k=k, gain=chosen_gain),),
        model_id=model_id,
        description=description,
        metadata={
            "compiler": compiler_kind,
            "compile_ms": elapsed_ms,
            "base_margin": round(base_margin, 4),
            "patched_margin": round(best_margin, 4),
            "target_token_id": int(target_token_id),
            "wrong_token_id": int(wrong_token_id),
        },
    )
