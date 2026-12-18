import csv
import tempfile
import unittest
from pathlib import Path

import torch

from datasets.manifest import read_validation_pairs
from experiments.runtime import evaluate
from experiments.train import restore_val100_best, write_history


class TeamValidationTests(unittest.TestCase):
    def test_restore_retained_best(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"epoch": i, "val100_present_mean_dice": score}
                    for i, score in enumerate([.1, .2, .9, .3, .8, .6], 1)]
            for epoch, name in [(5, "checkpoint_epoch_005.pth"), (6, "last_checkpoint.pth")]:
                torch.save({"epoch": epoch, "model": {"weight": epoch}, "config": {}}, root / name)
            self.assertEqual(restore_val100_best(root, rows, 6, None), rows[4])
            saved = torch.load(root / "best_val100_checkpoint.pth", weights_only=True)
            self.assertEqual(saved["model"]["weight"], 5)
            self.assertEqual(restore_val100_best(root, rows, 6, 5), rows[4])

    def test_manifest_and_legacy_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pairs.csv").write_text("id,image,mask\n0012,a.png,b.png\n")
            self.assertEqual(read_validation_pairs(root)[0].id, "0012")
            write_history(root, [{"epoch": 1}, {"epoch": 2, "val100_mean_dice": 0.5}])
            with (root / "metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["val100_mean_dice"] for r in rows], ["", "0.5"])

    def test_water_false_positive_and_ignore(self):
        prediction = torch.tensor([[[0, 2, 3]]])
        logits = torch.nn.functional.one_hot(prediction, 4).movedim(-1, 1).float()
        target = torch.tensor([[[0, 0, 255]]])
        scores = evaluate(torch.nn.Identity(), [(logits, target)], {"training": {"amp": False}},
                          torch.device("cpu"), with_boundary=False, report_present_dice=True)
        self.assertAlmostEqual(scores["mean_dice"], 1 / 3)
        self.assertAlmostEqual(scores["present_mean_dice"], 2 / 3)
        self.assertIsNone(scores["class_dice"]["trees"])
