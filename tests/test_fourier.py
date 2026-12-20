import unittest
from pathlib import Path

import torch
import yaml

from datasets.fourier import fourier_style_mix
from experiments.config import validate_config


class FourierTests(unittest.TestCase):
    def test_switch(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        config = yaml.safe_load((root / "defaults.yaml").read_text(encoding="utf8"))
        options = yaml.safe_load((root / "ablations/A_fourier.yaml").read_text(encoding="utf8"))
        config["modules"].update(options["modules"])
        config["fourier"] = options["fourier"]
        validate_config(config)
        config["fourier"]["max_weight"] = 1.1
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_source_geometry_and_donor_strength(self):
        # Two differently located impulses with distinct amplitudes.
        x = torch.zeros(2, 3, 16, 17)
        x[0, :, 2, 3] = 0.4
        x[1, :, 9, 7] = 0.8
        self.assertIs(fourier_style_mix(x, probability=0), x)
        single = x[:1]
        self.assertIs(fourier_style_mix(single, probability=1), single)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            y = fourier_style_mix(x, probability=1)
        self.assertTrue(0.4 < y[0, 0, 2, 3] <= 0.52)
        self.assertTrue(0.68 <= y[1, 0, 9, 7] < 0.8)
        torch.testing.assert_close(y, (x > 0) * y[:, :1].amax((2, 3), keepdim=True))
