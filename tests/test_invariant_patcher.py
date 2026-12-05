"""Unit tests for Interpretability-Addressed Invariant Neuron-Basis patching."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import weightpatch as wp


class _TinyLM(nn.Module):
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


class TestInvariantNeuronPatcher(unittest.TestCase):
    def test_invariant_neuron_subspace_suppresses_noisy_neurons_and_improves_selectivity(self) -> None:
        torch.manual_seed(42)
        m, d_in = 8, 64
        n_concept = 8

        # Neurons 0..7 are consistent concept neurons across all phrasings.
        # Neurons 8..63 have high phrasing-dependent variance (noisy format-sensitive neurons),
        # with nonzero mean drift on neurons 8..15 that pollutes a naive raw mean key.
        X_phrasings = torch.zeros(m, d_in)
        X_phrasings[:, :n_concept] = 3.0 + 0.05 * torch.randn(m, n_concept)
        noisy = torch.randn(m, d_in - n_concept) * 4.5
        noisy[:, :8] += 2.0  # slight mean bias masked by huge variance
        X_phrasings[:, n_concept:] = noisy

        # Background vectors lie in the format-noise subspace (neurons 16..31).
        bg_vecs = torch.zeros(6, d_in)
        bg_vecs[:, 16:32] = torch.randn(6, 16)

        K_inv, mask = wp.invariant_neuron_subspace(
            X_phrasings,
            bg_vecs,
            top_k_neurons=n_concept,
            rank=2,
            eps=1e-3,
        )

        self.assertEqual(K_inv.shape, (2, d_in))
        self.assertEqual(mask.shape, (d_in,))
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(int(mask.sum().item()), n_concept)
        self.assertTrue(bool(mask[:n_concept].all().item()))

        # Rows of K_inv must be unit-norm and orthonormal.
        gram = K_inv @ K_inv.T
        self.assertTrue(torch.allclose(gram, torch.eye(2), atol=1e-5))

        # No leakage onto noisy neurons or background vectors.
        self.assertLess(float(K_inv[:, n_concept:].abs().max().item()), 1e-6)
        self.assertLess(float((K_inv @ bg_vecs.T).abs().max().item()), 1e-6)

        # Higher selectivity on unseen concept vs format-noise activation than raw mean key.
        k_raw = X_phrasings.mean(dim=0)
        k_raw = k_raw / k_raw.norm().clamp_min(1e-6)

        concept_energy_inv = float((K_inv[0, :n_concept] ** 2).sum().item())
        concept_energy_raw = float((k_raw[:n_concept] ** 2).sum().item())
        self.assertGreater(concept_energy_inv, 0.99)
        self.assertGreater(concept_energy_inv, concept_energy_raw + 0.25)

        test_concept = torch.zeros(d_in)
        test_concept[:n_concept] = 3.0
        test_noise = torch.zeros(d_in)
        test_noise[n_concept:] = torch.randn(d_in - n_concept) * 4.5

        inv_selectivity = float((K_inv @ test_concept).norm() / ((K_inv @ test_noise).norm() + 1e-6))
        raw_selectivity = float(abs(torch.dot(k_raw, test_concept)) / (abs(torch.dot(k_raw, test_noise)) + 1e-6))
        self.assertGreater(inv_selectivity, raw_selectivity * 5.0)

    def test_invariant_neuron_subspace_clamping_and_validation(self) -> None:
        X = torch.randn(2, 16)
        K_inv, mask = wp.invariant_neuron_subspace(X, bg_vecs=None, top_k_neurons=100, rank=4)
        self.assertEqual(K_inv.shape, (2, 16))
        self.assertEqual(int(mask.sum().item()), 16)

        with self.assertRaises(ValueError):
            wp.invariant_neuron_subspace(torch.randn(1, 16))
        with self.assertRaises(ValueError):
            wp.invariant_neuron_subspace(torch.randn(3, 16), top_k_neurons=0)
        with self.assertRaises(ValueError):
            wp.invariant_neuron_subspace(torch.randn(3, 16), rank=0)

    def test_compile_invariant_patch_multilayer_wsk_mount_and_rollback(self) -> None:
        torch.manual_seed(7)
        lm = _TinyLM().to(torch.bfloat16)
        module_paths = [
            "model.layers.1.mlp.down_proj",
            "model.layers.2.mlp.down_proj",
        ]
        phrasings = [
            torch.tensor([[1, 5, 9]], dtype=torch.long),
            torch.tensor([[2, 5, 9, 12]], dtype=torch.long),
            torch.tensor([[3, 7, 9, 12, 14]], dtype=torch.long),
            torch.tensor([[4, 8, 9, 12]], dtype=torch.long),
        ]

        with torch.no_grad():
            base_logits = torch.stack([lm(ids)[0, -1].float() for ids in phrasings], dim=0)
        mean_logits = base_logits.mean(dim=0)
        wrong_id = int(torch.argmax(mean_logits).item())
        target_id = (wrong_id + 3) % mean_logits.shape[0]
        base_mean_margin = float((base_logits[:, target_id] - base_logits[:, wrong_id]).mean().item())

        bg_vecs_by_layer = {
            mp: torch.stack(
                [
                    wp.capture_input_activation(
                        lm, mp, torch.tensor([[i, (i * 3) % 60 + 1, (i * 5) % 60 + 1]], dtype=torch.long)
                    )
                    for i in range(10, 18)
                ],
                dim=0,
            )
            for mp in module_paths
        }

        pristine_shas = {
            mp: wp.tensor_sha256(wp.resolve_linear(lm, mp).weight)
            for mp in module_paths
        }

        patch = wp.compile_invariant_patch(
            lm,
            module_paths=module_paths,
            phrasing_input_ids=phrasings,
            name="inv-concept",
            target_token_id=target_id,
            wrong_token_id=wrong_id,
            bg_vecs_by_layer=bg_vecs_by_layer,
            top_k_neurons=32,
            rank=2,
            max_layer_norm_ratio=0.02,
            model_id="tiny-lm",
            description="Multi-layer format-invariant patch",
            metadata={"suite": "unit"},
        )

        # Compiler must leave all base weights bit-exact pristine.
        for mp in module_paths:
            self.assertEqual(wp.tensor_sha256(wp.resolve_linear(lm, mp).weight), pristine_shas[mp])

        self.assertEqual(patch.metadata["method"], "invariant_neuron_basis")
        self.assertEqual(patch.metadata["suite"], "unit")
        self.assertEqual(len(patch.deltas), 2)
        for delta, mp in zip(patch.deltas, module_paths):
            self.assertEqual(delta.module_path, mp)
            self.assertEqual(delta.rank, 2)
            self.assertEqual(delta.v.shape, (48, 2))
            self.assertEqual(delta.k.shape, (96, 2))

        with tempfile.TemporaryDirectory() as td:
            wsk_path = Path(td) / "inv-concept.wsk"
            wp.save_wsk(patch, wsk_path, dtype=torch.bfloat16)
            loaded = wp.load_wsk(wsk_path)

            self.assertEqual(loaded.name, "inv-concept")
            self.assertEqual(loaded.model_id, "tiny-lm")
            self.assertEqual(loaded.metadata["method"], "invariant_neuron_basis")
            self.assertEqual(len(loaded.deltas), 2)
            for d in loaded.deltas:
                self.assertEqual(d.rank, 2)

            rt = wp.PatchRuntime(lm, model_id="tiny-lm")  # default 5% norm guard
            with rt.mounted(loaded) as ratios:
                for mp in module_paths:
                    self.assertGreater(ratios[mp], 0.0)
                    self.assertLessEqual(ratios[mp], 0.05)
                    self.assertAlmostEqual(ratios[mp], 0.02, delta=0.002)
                    self.assertNotEqual(wp.tensor_sha256(wp.resolve_linear(lm, mp).weight), pristine_shas[mp])

                with torch.no_grad():
                    patched_logits = torch.stack([lm(ids)[0, -1].float() for ids in phrasings], dim=0)
                patched_mean_margin = float((patched_logits[:, target_id] - patched_logits[:, wrong_id]).mean().item())
                self.assertGreater(patched_mean_margin, base_mean_margin)

            # Context exit must restore bit-exact pristine SHA-256 on every layer.
            for mp in module_paths:
                self.assertEqual(wp.tensor_sha256(wp.resolve_linear(lm, mp).weight), pristine_shas[mp])

            # Repeated apply / rollback_all must remain bit-exact.
            for _ in range(5):
                rt.apply(loaded)
                self.assertTrue(rt.rollback_all())
                for mp in module_paths:
                    self.assertEqual(wp.tensor_sha256(wp.resolve_linear(lm, mp).weight), pristine_shas[mp])


if __name__ == "__main__":
    unittest.main()
