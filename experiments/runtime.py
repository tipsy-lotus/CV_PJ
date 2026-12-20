import json
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics.segmentation import SegmentationMetrics
from losses.segmentation import segmentation_loss
from models import build_model


def read_config(path):
    defaults = Path(__file__).resolve().parents[1] / "configs" / "defaults.yaml"
    config = yaml.safe_load(defaults.read_text(encoding="utf-8"))
    overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
    for section, options in overrides.items():
        config.setdefault(section, {}).update(options)
    from experiments.config import validate_config
    validate_config(config)
    return config


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose auto, cpu, cuda, or cuda:<index>")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    return device


def make_loader(dataset, config, device, *, train_seed=None):
    batch_size = config["training"]["batch_size"]
    train = train_seed is not None
    from datasets.sampling import class_aware_sampler
    sampler = class_aware_sampler(dataset, train_seed) if train and config["modules"]["class_aware_sampling"] else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=train and len(dataset) % batch_size == 1,
        generator=torch.Generator().manual_seed(train_seed if train else 0),
        num_workers=config["training"]["workers"],
        pin_memory=device.type == "cuda",
    )


def amp_enabled(config, device):
    return config["training"]["amp"] and device.type == "cuda"


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), config


def replace_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def save_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@torch.inference_mode()
def evaluate(model, loader, config, device, description="validation", *, with_loss=False,
             with_boundary=True, report_present_dice=False):
    model.eval()
    radius = config["evaluation"]["boundary_radius"] if with_boundary else None
    metrics = SegmentationMetrics(device, radius)
    total_loss = torch.zeros((), device=device)
    track_other = config.get("model", {}).get("variant") in ("multi_prototype", "single_prototype")
    if track_other:
        hits = torch.zeros(model.classifier.other_count, device=device, dtype=torch.long)
    for images, targets in tqdm(loader, desc=description, leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp_enabled(config, device)):
            if track_other:
                logits, other = model(images, return_other=True)
                winners = other.argmax(1)
                for k in range(len(hits)):
                    hits[k] += ((targets == 0) & (winners == k)).sum()
            else:
                logits = model(images)
        if with_loss:
            total_loss += segmentation_loss(logits, targets, config["loss"]) * len(images)
        metrics.update(logits.argmax(1), targets)
    results = metrics.compute()
    if report_present_dice:
        from constants import CLASSES
        support = metrics.confusion.sum(1).tolist()
        values = [results["class_dice"][name] for name, count in zip(CLASSES, support) if count]
        results["present_mean_dice"] = sum(values) / len(values)
    if track_other:
        results["other_prototype_hits"] = hits.tolist()
    if with_loss:
        results["loss"] = total_loss.item() / len(loader.dataset)
    return results
