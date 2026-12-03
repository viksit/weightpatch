"""Tests for MLXPatchRuntime (runs on any machine using a numpy-backed MLX API shim if mlx is absent)."""
from __future__ import annotations

import types
import unittest

import numpy as np
import torch

import weightpatch as wp


class _NumpyMLXShim:
    """Minimal subset of `mlx.core` used by MLXPatchRuntime for portable CI testing."""

    float32 = np.float32

    @staticmethod
    def array(x, dtype=None):
        return np.array(x, dtype=dtype, copy=True)

    @staticmethod
    def zeros(shape, dtype=np.float32):
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def eval(*_args):
        return None

    @staticmethod
    def sqrt(x):
        return np.sqrt(x)

    @staticmethod
    def sum(x):
        return np.sum(x)


class _DummyMLXLinear:
    def __init__(self, d_out: int, d_in: int):
        rng = np.random.default_rng(0)
        self.weight = rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.1


class TestMLXBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.layer = _DummyMLXLinear(32, 64)
        self.model = types.SimpleNamespace(
            model=types.SimpleNamespace(
                layers=[types.SimpleNamespace(mlp=types.SimpleNamespace(down_proj=self.layer))]
            )
        )
        self.path = "model.layers.0.mlp.down_proj"
        self.rt = wp.MLXPatchRuntime(
            self.model, model_id="mlx-qwen", max_norm_ratio=0.05, _mx_backend=_NumpyMLXShim()
        )

    def test_mlx_apply_stack_revert_and_bit_exact_rollback(self) -> None:
        pristine_bytes = self.layer.weight.tobytes()
        p1 = wp.Patch(
            name="p1",
            deltas=(wp.LayerDelta(self.path, torch.randn(32, 1), torch.randn(64, 1), gain=0.001),),
            model_id="mlx-qwen",
        )
        p2 = wp.Patch(
            name="p2",
            deltas=(wp.LayerDelta(self.path, torch.randn(32, 1), torch.randn(64, 1), gain=0.001),),
            model_id="mlx-qwen",
        )
        ratios = self.rt.stack([p1, p2])
        self.assertGreater(ratios[self.path], 0.0)
        self.assertLessEqual(ratios[self.path], 0.05)
        self.assertNotEqual(self.layer.weight.tobytes(), pristine_bytes)

        self.rt.revert("p1")
        self.assertEqual(len(self.rt.status()["active_patches"]), 1)
        self.assertTrue(self.rt.rollback_all())
        self.assertEqual(self.layer.weight.tobytes(), pristine_bytes)

    def test_mlx_norm_and_compatibility_guards(self) -> None:
        pristine_bytes = self.layer.weight.tobytes()
        huge = wp.Patch(
            name="huge",
            deltas=(wp.LayerDelta(self.path, torch.ones(32, 1), torch.ones(64, 1), gain=25.0),),
            model_id="mlx-qwen",
        )
        with self.assertRaises(wp.NormBudgetExceededError):
            self.rt.apply(huge)
        self.assertEqual(self.layer.weight.tobytes(), pristine_bytes)

        wrong_model = wp.Patch(
            name="wrong",
            deltas=(wp.LayerDelta(self.path, torch.randn(32, 1), torch.randn(64, 1), gain=0.001),),
            model_id="other-model",
        )
        with self.assertRaises(wp.PatchCompatibilityError):
            self.rt.apply(wrong_model)


if __name__ == "__main__":
    unittest.main()
