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


def invariant_neuron_subspace(
    X_phrasings: torch.Tensor,
    bg_vecs: torch.Tensor | None = None,
    *,
    top_k_neurons: int = 512,
    rank: int = 2,
    eps: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract a format-invariant orthonormal key subspace from phrasing activations.

    Projects out background subspace (via thin QR), scores each neuron by
    consistency ``|mean| / (std + eps)`` across phrasings, keeps only the top-k
    consistent neurons, and returns ``(K_inv, mask)`` via thin SVD.
    """
    X_proj = X_phrasings.float()
    if X_proj.ndim != 2 or X_proj.shape[0] < 2:
        raise ValueError(
            f"Expected X_phrasings of shape [M, d_in] with M >= 2, got {tuple(X_phrasings.shape)}"
        )
    if top_k_neurons < 1:
        raise ValueError(f"top_k_neurons must be >= 1, got {top_k_neurons}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    m, d_in = X_proj.shape

    if bg_vecs is not None and bg_vecs.numel() > 0:
        bg = bg_vecs.unsqueeze(0) if bg_vecs.ndim == 1 else bg_vecs
        if bg.ndim != 2 or bg.shape[1] != d_in:
            raise ValueError(
                f"Expected bg_vecs of shape [N_bg, {d_in}], got {tuple(bg_vecs.shape)}"
            )
        bg_f = bg.float().to(X_proj.device)
        bg_f = bg_f[bg_f.norm(dim=1) > 1e-12]
        if bg_f.shape[0] > 0:
            Q, _ = torch.linalg.qr(bg_f.T, mode="reduced")
            Q_bg = Q.T  # [r_bg, d_in]
            X_proj = X_proj - (X_proj @ Q_bg.T) @ Q_bg

    score = X_proj.mean(dim=0).abs() / (X_proj.std(dim=0, unbiased=False) + eps)
    k_keep = min(int(top_k_neurons), d_in)
    _, top_idx = torch.topk(score, k=k_keep)
    mask = torch.zeros(d_in, dtype=torch.bool, device=X_proj.device)
    mask[top_idx] = True

    X_masked = X_proj * mask.to(X_proj.dtype)
    _, _, Vh = torch.linalg.svd(X_masked, full_matrices=False)
    r_out = min(int(rank), m, d_in)
    K_inv = Vh[:r_out].clone()

    # Align each singular direction positively with the mean masked phrasing activation
    mu_masked = X_masked.mean(dim=0)
    for i in range(r_out):
        if float(torch.dot(K_inv[i], mu_masked).item()) < 0.0:
            K_inv[i] = -K_inv[i]

    return K_inv.contiguous(), mask
