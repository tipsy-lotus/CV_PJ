"""Evaluate fixed VAL100 labels on their native grids, without updating model state."""
import csv
import hashlib

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

from experiments.predict import TestImages
from experiments.runtime import amp_enabled


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RealValidation:
    def __init__(self, folder, cfg):
        manifest = folder/'counts.csv'
        fingerprint = digest(manifest)
        if fingerprint != "da9ab9c5dbbb044f6358d819a404f0e819fe37f5dc611ca2259be10760cea314":
            raise ValueError("Expected the project's VAL100 counts.csv from 2026-12-16")
        dataset = TestImages(folder/'images', cfg['data']['size'])
        with manifest.open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 100 or len(dataset) != 100:
            raise ValueError('Expected VAL100')
        self.samples = []
        for j, row in enumerate(rows):
            x, key, h, w = dataset[j]
            mask = folder / "masks" / f"{key}_mask.png"
            if (key != row["id"] or digest(mask) != row["mask_sha256"]
                    or digest(dataset.paths[j]) != row["source_sha256"]):
                raise ValueError(f'Bad pair {key}')
            with Image.open(mask) as im:
                a = np.array(im)
            if a.shape != (h, w) or not set(np.unique(a)) <= {0, 1, 2, 3, 255}:
                raise ValueError(key)
            self.samples.append((x, a))
        cfg['evaluation']['val100_sha256'] = fingerprint

    @torch.inference_mode()
    def evaluate(self, model, cfg, device):
        model.eval()
        cm = np.zeros((4, 4), dtype=np.int64)
        for j in range(0, len(self.samples), 4):
            batch = self.samples[j:j+4]
            x = torch.stack([image for image, _ in batch]).to(device)
            with torch.autocast(device.type, enabled=amp_enabled(cfg, device)):
                logits = model(x)
            if logits.shape[:2] != (len(batch), 4) or not torch.isfinite(logits).all():
                raise ValueError('Invalid logits')
            for z, (_, target) in zip(logits, batch):
                resized = interpolate(z[None].float(), target.shape, mode="bilinear", align_corners=False)
                pred = resized.argmax(1)[0].byte().cpu().numpy()
                valid = target != 255
                cm += np.bincount(target[valid] * 4 + pred[valid], minlength=16).reshape(4, 4)
        if cm.sum(1).tolist() != [23338094, 90144, 0, 10966254]:
            raise ValueError('Unexpected VAL100 version')
        ix = [0, 1, 3]  # No positive water labels. Water predictions still count as errors.
        tp = cm.diagonal()[ix]
        denom = (cm.sum(0)+cm.sum(1))[ix]
        d = (2*tp/denom).tolist()
        return dict(val100_dice3=sum(d)/3, val100_other=d[0], val100_buildings=d[1],
                    val100_trees=d[2], val100_water_pixels=int(cm[:,2].sum()),
                    val100_miou3=float((tp/(denom-tp)).mean()))
