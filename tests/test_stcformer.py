"""Regression checks for the French benchmark and Appendix F.3."""

import math
import unittest
from pathlib import Path

import torch

from baselines.STCFormer.arch import STCFormer
from baselines.STCFormer.arch.info_loss import patch_cluster_info_loss


class STCFormerTest(unittest.TestCase):
    def test_time_patch_mean(self):
        # Perfect separation gives -log(2), identical assignments give zero.
        assignments = torch.tensor([[[[1., 0.], [0., 1.]], [[.5, .5], [.5, .5]]]])
        expected = -math.log(2) / 2
        for repeats in (1, 6):
            loss = patch_cluster_info_loss(assignments.repeat(2, repeats, 1, 1))
            self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_french_defaults_and_layer_sum(self):
        root = Path(__file__).resolve().parents[1] / "datasets" / "French_Temperature_dim1"
        model = STCFormer(num_n=234, in_len=48, out_len=24, root_path=str(root))
        self.assertEqual(model.num_time_patches, 12)
        self.assertEqual(model.encoder.output_norm.normalized_shape, (256,))
        x = torch.randn(1, 48, 234, 1, requires_grad=True)
        result = model(x, epoch=5, return_cluster_state=True)
        self.assertEqual(result["prediction"].shape, (1, 24, 234, 1))
        assignments = result["soft_assignments"]
        self.assertEqual(len(assignments), 3)
        for layer in assignments:
            self.assertEqual(layer.shape, (1, 12, 117, 6))
        loss = result["auxiliary_losses"]["info_loss"]
        expected = 0.1 * sum(patch_cluster_info_loss(layer) for layer in assignments)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
