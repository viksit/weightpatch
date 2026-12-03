"""Comprehensive unit, integration, and CLI tests for weightpatch (.wsk)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import weightpatch as wp
from weightpatch.cli import main as cli_main


class TinyLM(nn.Module):
    """Minimal transformer-like LM with dotted `model.layers.<i>.mlp.down_proj` structure."""

    def __init__(self, vocab_size: int = 64, d_model: int = 48, d_ff: int = 96, n_layers: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        layers = nn.ModuleList()
        for _ in range(n_layers):
            blk = nn.Module()
            mlp = nn.Module()
            mlp.up_proj = nn.Linear(d_model, d_ff, bias=False)
            mlp.down_proj = nn.Linear(d_ff, d_model, bias=False)
            blk.mlp = mlp
            layers.append(blk)
        self.model = nn.Module()
        self.model.layers = layers
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for blk in self.model.layers:
            h = h + blk.mlp.down_proj(F.silu(blk.mlp.up_proj(h)))
        return self.lm_head(h)


class TestWeightPatch(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.lm = TinyLM().to(torch.bfloat16)
        self.target_path = "model.layers.2.mlp.down_proj"

    def test_wsk_binary_roundtrip_and_tamper_detection(self) -> None:
        delta = wp.LayerDelta(
            module_path=self.target_path,
            v=torch.randn(48, 1),
            k=torch.randn(96, 1),
            gain=0.125,
        )
        patch = wp.Patch(
            name="fix-loop",
            deltas=(delta,),
            model_id="tiny-lm",
            description="Test BF16 roundtrip",
            metadata={"source": "unit-test"},
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fix-loop.wsk"
            patch.save(p, dtype=torch.bfloat16)
            hdr = wp.inspect_wsk(p)
            self.assertEqual(hdr["format"], "wsk-v1")
            self.assertEqual(hdr["name"], "fix-loop")
            self.assertEqual(hdr["patch_id"], patch.fingerprint(torch.bfloat16))

            loaded = wp.Patch.load(p)
            self.assertEqual(loaded.name, patch.name)
            self.assertEqual(loaded.model_id, "tiny-lm")
            self.assertTrue(torch.equal(loaded.deltas[0].v, delta.v.to(torch.bfloat16)))
            self.assertTrue(torch.equal(loaded.deltas[0].k, delta.k.to(torch.bfloat16)))
            self.assertAlmostEqual(loaded.deltas[0].gain, 0.125, places=6)

            # Flip 1 byte in payload -> must fail SHA-256 verification
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0xFF
            p.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                wp.load_wsk(p)

    def test_woodbury_fisher_suppresses_background_leakage(self) -> None:
        d = 96
        torch.manual_seed(7)
        bg = [torch.randn(d) for _ in range(24)]
        # Positive shares strong component with bg[0] plus a unique signal direction
        unique = torch.randn(d)
        pos = [2.0 * bg[0] + unique]
        k_raw = pos[0] / pos[0].norm()
        k_fisher = wp.woodbury_fisher_key(pos, bg, eps=0.002)

        raw_bg_rms = torch.stack([torch.dot(k_raw, b).pow(2) for b in bg]).mean().sqrt().item()
        fisher_bg_rms = torch.stack([torch.dot(k_fisher, b).pow(2) for b in bg]).mean().sqrt().item()
        self.assertLess(fisher_bg_rms, raw_bg_rms * 0.35)
        self.assertGreater(float(torch.dot(k_fisher, pos[0]).item()), 0.0)

        # Gram-Schmidt orthogonality
        k2 = wp.gram_schmidt_orthogonalize(torch.randn(d), [k_fisher])
        self.assertIsNotNone(k2)
        self.assertLess(abs(float(torch.dot(k2, k_fisher).item())), 1e-5)
        # Collinear vector collapses to None
        self.assertIsNone(wp.gram_schmidt_orthogonalize(k_fisher * 3.0, [k_fisher]))

    def test_neural_whitening_head_distillation(self) -> None:
        torch.manual_seed(11)
        d = 64
        bg = torch.randn(16, d)
        xs = torch.randn(20, d)
        ks = torch.stack([wp.woodbury_fisher_key([xs[i]], list(bg), eps=0.05) for i in range(20)], dim=0)

        head = wp.LowRankResidualWhiteningHead(d_in=d, rank=16)
        stats = head.fit_from_episodes(xs, ks, bg_vecs=bg, steps=180, lr=5e-3)
        self.assertGreater(stats["train_cos"], 0.85)
        out = head(xs[0])
        self.assertAlmostEqual(float(out.norm().item()), 1.0, places=4)

    def test_compile_apply_stack_and_bit_exact_rollback(self) -> None:
        ids = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
        with torch.no_grad():
            base_logits = self.lm(ids)[0, -1].float()
        wrong_id = int(torch.argmax(base_logits).item())
        target_id = (wrong_id + 1) % base_logits.shape[0]

        bg_vecs = [
            wp.capture_input_activation(self.lm, self.target_path, torch.tensor([[i, i + 1, i + 2]], dtype=torch.long))
            for i in range(1, 13)
        ]

        pristine_sha = wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight)
        patch = wp.compile_rank1_patch(
            self.lm,
            self.target_path,
            ids,
            name="flip-tok",
            target_token_id=target_id,
            wrong_token_id=wrong_id,
            bg_vecs=bg_vecs,
            gain_ratios=(0.01, 0.02, 0.04, 0.08),
            target_margin=0.5,
            model_id="tiny-lm",
        )
        # Compiler itself must leave model pristine
        self.assertEqual(wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight), pristine_sha)
        self.assertGreater(patch.metadata["patched_margin"], patch.metadata["base_margin"])

        rt = wp.PatchRuntime(self.lm, model_id="tiny-lm", max_norm_ratio=0.20)
        # 25 repeated apply/revert cycles -> must remain bit-exact!
        for _ in range(25):
            rt.apply(patch)
            rt.revert("flip-tok")
        self.assertTrue(rt.rollback_all())
        self.assertEqual(wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight), pristine_sha)

        # Exception inside `with rt.mounted(patch):` still guarantees bit-exact rollback
        try:
            with rt.mounted(patch):
                self.assertNotEqual(wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight), pristine_sha)
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertEqual(wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight), pristine_sha)

    def test_norm_guard_and_compatibility_guard_are_atomic(self) -> None:
        rt = wp.PatchRuntime(self.lm, model_id="tiny-lm", max_norm_ratio=0.05)
        pristine_sha = wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight)

        # Wrong model_id rejected
        bad_model = wp.Patch(
            name="wrong-model",
            deltas=(wp.LayerDelta(self.target_path, torch.randn(48, 1), torch.randn(96, 1), gain=0.001),),
            model_id="other-lm",
        )
        with self.assertRaises(wp.PatchCompatibilityError):
            rt.apply(bad_model)

        # Wrong shape rejected
        bad_shape = wp.Patch(
            name="wrong-shape",
            deltas=(wp.LayerDelta(self.target_path, torch.randn(10, 1), torch.randn(96, 1), gain=0.001),),
            model_id="tiny-lm",
        )
        with self.assertRaises(wp.PatchCompatibilityError):
            rt.apply(bad_shape)

        # Oversized gain rejected atomically without mutating live weights
        huge = wp.Patch(
            name="huge",
            deltas=(wp.LayerDelta(self.target_path, torch.ones(48, 1), torch.ones(96, 1), gain=50.0),),
            model_id="tiny-lm",
        )
        with self.assertRaises(wp.NormBudgetExceededError):
            rt.apply(huge)
        self.assertEqual(wp.tensor_sha256(wp.resolve_linear(self.lm, self.target_path).weight), pristine_sha)

    def test_cli_inspect_and_verify(self) -> None:
        patch = wp.Patch(
            name="cli-patch",
            deltas=(wp.LayerDelta(self.target_path, torch.randn(48, 1), torch.randn(96, 1), gain=0.01),),
            model_id="tiny-lm",
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cli.wsk"
            patch.save(p)
            self.assertEqual(cli_main(["inspect", str(p)]), 0)
            self.assertEqual(cli_main(["verify", str(p)]), 0)
            # Tamper and confirm non-zero exit
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0x01
            p.write_bytes(bytes(raw))
            self.assertEqual(cli_main(["verify", str(p)]), 1)


if __name__ == "__main__":
    unittest.main()
