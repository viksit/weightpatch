"""Live, bit-exact reversible PatchRuntime for applying and stacking .wsk patches.

Systems invariants enforced by construction:
  1. Bit-exact reversibility: every touched nn.Linear keeps its pristine weight tensor
     and SHA-256 digest. Composition ALWAYS recomputes `pristine + sum(deltas)`, so
     repeated apply/revert cycles never accumulate BF16/FP16 rounding drift.
  2. Frobenius norm guard: refuses any stack that exceeds `max_norm_ratio` (default 5%)
     of any touched module's pristine Frobenius norm.
  3. Compatibility guard: verifies model_id (when bound) and exact (d_out, d_in) tensor
     shapes before mutating any live weight.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch
import torch.nn as nn

from weightpatch.format import LayerDelta, Patch


class WeightPatchError(RuntimeError):
    """Base error for weightpatch runtime operations."""


class PatchCompatibilityError(WeightPatchError):
    """Raised when a patch's model_id or tensor shape does not match the target model."""


class NormBudgetExceededError(WeightPatchError):
    """Raised when stacking patches exceeds the configured Frobenius norm safety limit."""


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def resolve_linear(model: nn.Module, module_path: str) -> nn.Linear:
    """Resolve a dotted module path (e.g., 'model.layers.27.mlp.down_proj') to an nn.Linear."""
    cur: object = model
    for part in module_path.split("."):
        if part.isdigit() and isinstance(cur, (nn.ModuleList, nn.Sequential)):
            cur = cur[int(part)]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise PatchCompatibilityError(f"Module path not found on model: '{module_path}' (failed at '{part}')")
    if not isinstance(cur, nn.Linear):
        raise PatchCompatibilityError(f"Target '{module_path}' is {type(cur).__name__}, expected nn.Linear")
    return cur


@dataclass
class _ModuleSlot:
    module: nn.Linear
    pristine: torch.Tensor
    pristine_sha256: str
    pristine_norm: float


class PatchRuntime:
    """Manages live mounting, stacking, norm-budget enforcement, and bit-exact rollback on an nn.Module."""

    def __init__(
        self,
        model: nn.Module,
        *,
        model_id: str | None = None,
        max_norm_ratio: float = 0.05,
    ):
        self.model = model
        self.model_id = model_id
        self.max_norm_ratio = float(max_norm_ratio)
        self._slots: dict[str, _ModuleSlot] = {}
        self._active: dict[str, Patch] = {}  # patch_key -> Patch (insertion-ordered)

    def _ensure_slot(self, module_path: str) -> _ModuleSlot:
        if module_path not in self._slots:
            mod = resolve_linear(self.model, module_path)
            w0 = mod.weight.detach().clone()
            self._slots[module_path] = _ModuleSlot(
                module=mod,
                pristine=w0,
                pristine_sha256=tensor_sha256(w0),
                pristine_norm=float(w0.float().norm().item()),
            )
        return self._slots[module_path]

    def _validate_patch(self, patch: Patch) -> None:
        if self.model_id and patch.model_id not in ("generic", "", self.model_id):
            raise PatchCompatibilityError(
                f"Patch '{patch.name}' targets model_id='{patch.model_id}', "
                f"but runtime is bound to model_id='{self.model_id}'"
            )
        for d in patch.deltas:
            slot = self._ensure_slot(d.module_path)
            expected = tuple(slot.pristine.shape)
            if d.shape != expected:
                raise PatchCompatibilityError(
                    f"Shape mismatch on '{d.module_path}': patch has {d.shape}, model has {expected}"
                )

    def _recompose(self, candidate_active: dict[str, Patch]) -> dict[str, float]:
        """Atomically validate Frobenius norm limits and install `pristine + sum(deltas)` for all touched modules."""
        deltas_by_mod: dict[str, list[LayerDelta]] = {p: [] for p in self._slots}
        for patch in candidate_active.values():
            for d in patch.deltas:
                deltas_by_mod.setdefault(d.module_path, []).append(d)

        # Pass 1: Compute composed weights and verify norm guard BEFORE mutating any live tensor
        staged: dict[str, torch.Tensor] = {}
        ratios: dict[str, float] = {}
        with torch.no_grad():
            for mod_path, slot in self._slots.items():
                mod_deltas = deltas_by_mod.get(mod_path, [])
                if not mod_deltas:
                    staged[mod_path] = slot.pristine
                    ratios[mod_path] = 0.0
                    continue
                acc = torch.zeros_like(slot.pristine, dtype=torch.float32)
                for d in mod_deltas:
                    v = d.v.to(device=slot.pristine.device, dtype=torch.float32)
                    k = d.k.to(device=slot.pristine.device, dtype=torch.float32)
                    acc.add_(v @ k.T, alpha=d.gain)
                ratio = float(acc.norm().item()) / max(slot.pristine_norm, 1e-8)
                if ratio > self.max_norm_ratio:
                    raise NormBudgetExceededError(
                        f"Module '{mod_path}' composed norm ratio {ratio:.5f} exceeds limit {self.max_norm_ratio:.5f}"
                    )
                staged[mod_path] = (slot.pristine.float() + acc).to(slot.pristine.dtype)
                ratios[mod_path] = round(ratio, 6)

            # Pass 2: Atomic commit to live tensors
            for mod_path, new_w in staged.items():
                self._slots[mod_path].module.weight.copy_(new_w)

        return ratios

    def apply(self, patch: Patch) -> dict[str, float]:
        """Hot-apply a single Patch (adding it to the active stack) with norm and shape verification."""
        self._validate_patch(patch)
        key = f"{patch.name}:{patch.fingerprint()}"
        candidate = dict(self._active)
        candidate[key] = patch
        ratios = self._recompose(candidate)
        self._active = candidate
        return ratios

    def stack(self, patches: Sequence[Patch]) -> dict[str, float]:
        """Atomically validate and mount multiple patches together."""
        for p in patches:
            self._validate_patch(p)
        candidate = dict(self._active)
        for p in patches:
            candidate[f"{p.name}:{p.fingerprint()}"] = p
        ratios = self._recompose(candidate)
        self._active = candidate
        return ratios

    def revert(self, patch_or_name: Patch | str) -> dict[str, float]:
        """Remove a specific patch from the live stack and recompose cleanly from pristine weights."""
        if isinstance(patch_or_name, Patch):
            target_key = f"{patch_or_name.name}:{patch_or_name.fingerprint()}"
            if target_key not in self._active:
                raise KeyError(f"Patch '{target_key}' is not currently active")
            candidate = {k: v for k, v in self._active.items() if k != target_key}
        else:
            matches = [k for k, v in self._active.items() if k == patch_or_name or v.name == patch_or_name]
            if not matches:
                raise KeyError(f"No active patch matching '{patch_or_name}'")
            candidate = {k: v for k, v in self._active.items() if k not in matches}
        ratios = self._recompose(candidate)
        self._active = candidate
        return ratios

    def rollback_all(self) -> bool:
        """Restore every touched module to its exact pristine weights and verify SHA-256 bit-exactness."""
        ok = True
        with torch.no_grad():
            for slot in self._slots.values():
                slot.module.weight.copy_(slot.pristine)
                ok = ok and (tensor_sha256(slot.module.weight) == slot.pristine_sha256)
        self._active.clear()
        return ok

    @contextmanager
    def mounted(self, patches: Patch | Sequence[Patch]) -> Iterator[dict[str, float]]:
        """Context manager that applies patch(es) and guarantees exact revert on exit (even on error)."""
        plist = [patches] if isinstance(patches, Patch) else list(patches)
        keys = [f"{p.name}:{p.fingerprint()}" for p in plist]
        ratios = self.stack(plist)
        try:
            yield ratios
        finally:
            candidate = {k: v for k, v in self._active.items() if k not in keys}
            self._recompose(candidate)
            self._active = candidate

    def status(self) -> dict:
        return {
            "model_id": self.model_id,
            "max_norm_ratio": self.max_norm_ratio,
            "active_patches": [
                {"name": p.name, "patch_id": p.fingerprint(), "rank": p.total_rank, "kb": round(p.size_bytes() / 1024.0, 2), "description": p.description}
                for p in self._active.values()
            ],
            "touched_modules": list(self._slots.keys()),
        }
