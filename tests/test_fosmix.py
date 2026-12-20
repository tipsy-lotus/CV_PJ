import unittest
from pathlib import Path

import torch

from experiments.runtime import read_config
from models.fosmix import FOSMix, cosine_basis, match_coefficients, fosmix_losses


class FOSMixTests(unittest.TestCase):
    def test_transform_and_rank_transfer(self):
        d = cosine_basis(64)
        x = torch.rand(2, 3, 64, 64)
        torch.testing.assert_close(d.T @ (d @ x @ d.T) @ d, x, atol=2e-5, rtol=1e-5)
        coeff = torch.tensor([[[[2., -1., 4.]]], [[[8., 5., -2.]]]])
        result = match_coefficients(coeff, torch.tensor([1, 0]))
        expected = torch.tensor([[[[5., -2., 8.]]], [[[4., 2., -1.]]]])
        torch.testing.assert_close(result, expected)

    def test_gradient_routing(self):
        cfg = read_config(Path("configs/ablations/A_fosmix.yaml"))
        model = torch.nn.Conv2d(3, 4, 1)
        mixer = FOSMix(64)
        mixer.generator = torch.nn.Conv2d(3, 3, 1)
        x = torch.rand(2, 3, 64, 64)
        y = torch.randint(4, (2, 64, 64))
        y[:, :5] = 255
        loss, consistency = fosmix_losses(model, mixer, x, y, cfg)
        consistency.backward(inputs=list(model.parameters()), retain_graph=True)
        self.assertIsNone(mixer.generator.weight.grad)
        self.assertGreater(model.weight.grad.abs().sum().item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(mixer.generator.weight.grad).all())
        self.assertGreater(mixer.generator.weight.grad.abs().sum().item(), 0)
