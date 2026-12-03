"""Apple Silicon MLX runtime backend (`MLXPatchRuntime`) for .wsk v1 weight patches.

Implements the exact same systems invariants as PyTorch `PatchRuntime`:
  - Bit-exact reversibility (`pristine + sum(deltas)`, SHA-256 verified rollback).
  - Atomic Frobenius norm budget guard (`NormBudgetExceededError`).
  - Model-ID and exact (d_out, d_in) shape compatibility checks (`PatchCompatibilityError`).
  - Exception-safe `with rt.mounted(patch):` context manager.

`mlx.core` is imported lazily so PyTorch-only environments do not require MLX.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np

from weightpatch.format import LayerDelta, Patch
from weightpatch.runtime import NormBudgetExceededError, PatchCompatibilityError


def _require_mlx():
    try:
        import mlx.core as mx  # type: ignore
        return mx
    except ImportError as exc:
        raise ImportError(
            "MLX backend requires Apple Silicon `mlx` (`pip install mlx`)."
        ) from exc


def _array_to_numpy(arr: Any) -> np.ndarray:
    """Convert an mlx.core.array (or numpy array) to contiguous float32/raw numpy for SHA-256 / inspection."""
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(arr)
    return np.ascontiguousarray(np.array(arr, copy=False))


def _array_sha256(arr: Any) -> str:
    return hashlib.sha256(_array_to_numpy(arr).view(np.uint8).tobytes()).hexdigest()


def resolve_mlx_linear(model: Any, module_path: str) -> Any:
    """Resolve a dotted module path (e.g., 'model.layers.27.mlp.down_proj') to an MLX Linear module."""
    cur = model
    for part in module_path.split("."):
        if part.isdigit() and isinstance(cur, (list, tuple)):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            raise PatchCompatibilityError(f"MLX module path not found: '{module_path}' (failed at '{part}')")
    if not hasattr(cur, "weight"):
        raise PatchCompatibilityError(f"Target '{module_path}' has no `.weight` attribute")
    return cur


@dataclass
class _MLXSlot:
    module: Any
    pristine: Any
    pristine_dtype: Any
    pristine_sha256: str
    pristine_norm: float


class MLXPatchRuntime:
    """Live, bit-exact reversible .wsk patch runtime for Apple Silicon MLX models."""

    def __init__(
        self,
        model: Any,
        *,
        model_id: str | None = None,
        max_norm_ratio: float = 0.05,
        _mx_backend: Any = None,
    ):
        self.model = model
        self.model_id = model_id
        self.max_norm_ratio = float(max_norm_ratio)
        self._mx = _mx_backend if _mx_backend is not None else _require_mlx()
        self._slots: dict[str, _MLXSlot] = {}
        self._active: dict[str, Patch] = {}

    def _ensure_slot(self, module_path: str) -> _MLXSlot:
        if module_path not in self._slots:
            mx = self._mx
            mod = resolve_mlx_linear(self.model, module_path)
            w0 = mx.array(mod.weight)
            mx.eval(w0)
            w0_f32 = w0.astype(mx.float32)
            norm_val = float(mx.sqrt(mx.sum(w0_f32 * w0_f32)).item())
            self._slots[module_path] = _MLXSlot(
                module=mod,
                pristine=w0,
                pristine_dtype=w0.dtype,
                pristine_sha256=_array_sha256(w0),
                pristine_norm=norm_val,
            )
        return self._slots[module_path]

    def _validate_patch(self, patch: Patch) -> None:
        if self.model_id and patch.model_id not in ("generic", "", self.model_id):
            raise PatchCompatibilityError(
                f"Patch '{patch.name}' targets model_id='{patch.model_id}', "
                f"but MLX runtime is bound to model_id='{self.model_id}'"
            )
        for d in patch.deltas:
            slot = self._ensure_slot(d.module_path)
            expected = tuple(int(x) for x in slot.pristine.shape)
            if d.shape != expected:
                raise PatchCompatibilityError(
                    f"Shape mismatch on '{d.module_path}': patch has {d.shape}, MLX model has {expected}"
                )

    def _recompose(self, candidate_active: dict[str, Patch]) -> dict[str, float]:
        mx = self._mx
        deltas_by_mod: dict[str, list[LayerDelta]] = {p: [] for p in self._slots}
        for patch in candidate_active.values():
            for d in patch.deltas:
                deltas_by_mod.setdefault(d.module_path, []).append(d)

        staged: dict[str, Any] = {}
        ratios: dict[str, float] = {}
        for mod_path, slot in self._slots.items():
            mod_deltas = deltas_by_mod.get(mod_path, [])
            if not mod_deltas:
                staged[mod_path] = slot.pristine
                ratios[mod_path] = 0.0
                continue
            acc = mx.zeros(slot.pristine.shape, dtype=mx.float32)
            for d in mod_deltas:
                v = mx.array(d.v.float().numpy(), dtype=mx.float32)
                k = mx.array(d.k.float().numpy(), dtype=mx.float32)
                acc = acc + float(d.gain) * (v @ k.T)
            mx.eval(acc)
            ratio = float(mx.sqrt(mx.sum(acc * acc)).item()) / max(slot.pristine_norm, 1e-8)
            if ratio > self.max_norm_ratio:
                raise NormBudgetExceededError(
                    f"MLX module '{mod_path}' composed norm ratio {ratio:.5f} exceeds limit {self.max_norm_ratio:.5f}"
                )
            new_w = (slot.pristine.astype(mx.float32) + acc).astype(slot.pristine_dtype)
            mx.eval(new_w)
            staged[mod_path] = new_w
            ratios[mod_path] = round(ratio, 6)

        for mod_path, new_w in staged.items():
            self._slots[mod_path].module.weight = new_w

        return ratios

    def apply(self, patch: Patch) -> dict[str, float]:
        self._validate_patch(patch)
        key = f"{patch.name}:{patch.fingerprint()}"
        candidate = dict(self._active)
        candidate[key] = patch
        ratios = self._recompose(candidate)
        self._active = candidate
        return ratios

    def stack(self, patches: Sequence[Patch]) -> dict[str, float]:
        for p in patches:
            self._validate_patch(p)
        candidate = dict(self._active)
        for p in patches:
            candidate[f"{p.name}:{p.fingerprint()}"] = p
        ratios = self._recompose(candidate)
        self._active = candidate
        return ratios

    def revert(self, patch_or_name: Patch | str) -> dict[str, float]:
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
        ok = True
        for slot in self._slots.values():
            slot.module.weight = slot.pristine
            ok = ok and (_array_sha256(slot.module.weight) == slot.pristine_sha256)
        self._active.clear()
        return ok

    @contextmanager
    def mounted(self, patches: Patch | Sequence[Patch]) -> Iterator[dict[str, float]]:
        plist = [patches] if isinstance(patches, Patch) else list(patches)
        keys = [f"{p.name}:{p.fingerprint()}" for p in plist]
        ratios = self.stack(plist)
        try:
            yield ratios
        finally:
            candidate = {k: v for k, v in self._active.items() if k not in keys}
            self._recompose(candidate)
            self._active = candidate

    def status(self) -> dict[str, Any]:
        return {
            "backend": "mlx",
            "model_id": self.model_id,
            "max_norm_ratio": self.max_norm_ratio,
            "active_patches": [
                {"name": p.name, "patch_id": p.fingerprint(), "rank": p.total_rank, "kb": round(p.size_bytes() / 1024.0, 2), "description": p.description}
                for p in self._active.values()
            ],
            "touched_modules": list(self._slots.keys()),
        }
