"""Closed-form Woodbury Fisher Whitening and Gram-Schmidt key orthogonalization.

Solves k* proportional to (eps * I + U U^T)^{-1} mu_+ in O(m^2 * d) where m << d
(typically <5 ms on GPU, <2 ms on Apple Silicon / CPU), avoiding any d x d inversion.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch


def woodbury_fisher_key(
    pos_vecs: Sequence[torch.Tensor],
    bg_vecs: Sequence[torch.Tensor],
    hard_neg_vecs: Sequence[torch.Tensor] = (),
    *,
    lam_hard: float = 40.0,
    alpha_within: float = 0.25,
    eps: float = 0.05,
) -> torch.Tensor:
    """Compute a unit-norm discriminative Fisher-whitened key from positive, background, and optional hard-negative activations."""
    if not pos_vecs:
        raise ValueError("pos_vecs must be non-empty")
    if not bg_vecs:
        raise ValueError("bg_vecs must be non-empty")

    device = pos_vecs[0].device
    P = torch.stack([v.float().to(device) for v in pos_vecs], dim=0)  # [M+, d]
    mu_pos = P.mean(dim=0)  # [d]
    B = torch.stack([v.float().to(device) for v in bg_vecs], dim=0)  # [B, d]

    scale = B.norm(dim=1).mean().clamp_min(1e-6)
    mu_s = mu_pos / scale

    u_parts = [(B / scale) / math.sqrt(len(bg_vecs))]
    if len(pos_vecs) > 1 and alpha_within > 0.0:
        within = P - mu_pos.unsqueeze(0)
        u_parts.append((within / scale) * math.sqrt(alpha_within / len(pos_vecs)))
    if hard_neg_vecs and lam_hard > 0.0:
        H = torch.stack([v.float().to(device) for v in hard_neg_vecs], dim=0)
        u_parts.append((H / scale) * math.sqrt(lam_hard / len(hard_neg_vecs)))

    U = torch.cat(u_parts, dim=0).T  # [d, m]
    m = U.shape[1]
    eye_m = torch.eye(m, device=device, dtype=torch.float32)

    # Woodbury identity: (eps I + U U^T)^{-1} mu = (1/eps) * (mu - U (eps I_m + U^T U)^{-1} (U^T mu))
    ut_mu = U.T @ mu_s
    gram = eps * eye_m + (U.T @ U)
    sol = torch.linalg.solve(gram, ut_mu)
    k = (mu_s - U @ sol) / eps
    k = k / k.norm().clamp_min(1e-6)

    # Align sign with mu_pos so positive activation produces positive projection
    if float(torch.dot(k, mu_pos).item()) < 0.0:
        k = -k
    return k


def gram_schmidt_orthogonalize(
    k: torch.Tensor,
    existing_keys: Sequence[torch.Tensor],
    *,
    min_residual_norm: float = 0.25,
) -> torch.Tensor | None:
    """Project out previously stacked unit keys; return None if residual collapses below min_residual_norm."""
    out = k.float().clone()
    for prev in existing_keys:
        p = prev.float().to(out.device)
        p = p / p.norm().clamp_min(1e-6)
        out = out - torch.dot(out, p) * p
    res_norm = float(out.norm().item())
    if res_norm < min_residual_norm:
        return None
    out = out / res_norm
    if float(torch.dot(out, k.float()).item()) < 0.0:
        out = -out
    return out
