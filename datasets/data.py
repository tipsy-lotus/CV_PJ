import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from constants import CLASSES, IGNORE_INDEX

CORRUPTIONS = ("brightness", "contrast", "color", "blur", "noise")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp"}
TRANSPOSE = (
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
)


@dataclass(frozen=True)
class Pair:
    id: str
    image: Path
    mask: Path


def read_pairs(root):
    splits = {"train": [], "validation": []}
    seen = set()
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "split", "image", "mask"}.issubset(reader.fieldnames or []):
            raise ValueError("pairs.csv must contain id, split, image, mask")
        for row in reader:
            if not all(row[key] for key in ("id", "split", "image", "mask")):
                raise ValueError(f"Incomplete manifest row at line {reader.line_num}")
            split = "validation" if row["split"] == "val" else row["split"]
            if split not in splits or row["id"] in seen:
                raise ValueError(f"Unknown split or duplicate ID at line {reader.line_num}")
            seen.add(row["id"])
            splits[split].append(Pair(row["id"], root / row["image"], root / row["mask"]))
    if not all(splits.values()):
        raise ValueError("pairs.csv must contain train and validation samples")
    return splits


def choose_pairs(pairs, limit, seed):
    if limit is None or limit >= len(pairs):
        return pairs
    if limit < 1:
        raise ValueError("Sample limit must be positive")
    indices = sorted(random.Random(seed).sample(range(len(pairs)), limit))
    return [pairs[index] for index in indices]


def image_tensor(image, size):
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


def corrupt(image, kind, sample_id, seed):
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(0.65)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(1.40)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    pixels = np.asarray(image, dtype=np.float32)
    if kind == "color":
        pixels *= (0.8, 1.0, 1.2)
    elif kind == "noise":
        digest = hashlib.blake2b(f"{seed}:{sample_id}".encode(), digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "little"))
        pixels += rng.normal(0, 15, pixels.shape).astype(np.float32)
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


class SyntheWorld(Dataset):
    def __init__(self, pairs, size, *, crop_min_scale=None, corruption=None, seed=42, color_jitter=False):
        self.pairs = pairs
        self.color_jitter = color_jitter
        self.size = size
        self.crop_min_scale = crop_min_scale
        self.corruption = corruption
        self.seed = seed
        for pair in pairs:
            for path in (pair.image, pair.mask):
                if not path.is_file():
                    raise FileNotFoundError(f"Missing file for {pair.id}: {path}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        with Image.open(pair.image) as source:
            image = source.convert("RGB")
        with Image.open(pair.mask) as source:
            if source.mode not in {"L", "P"} or image.size != source.size:
                raise ValueError(f"Expected an aligned 8-bit mask for {pair.id}")
            mask = source.copy()
        pixels = np.asarray(mask)
        if np.any((pixels >= len(CLASSES)) & (pixels != IGNORE_INDEX)):
            raise ValueError(f"Unknown class ID in mask for {pair.id}")
        if self.crop_min_scale is not None:
            image, mask = self.augment(image, mask)
        if self.color_jitter and self.crop_min_scale is not None:
            from torchvision.transforms import ColorJitter
            image = ColorJitter(.25, .25, .25, .03)(image)
        if self.corruption is not None:
            image = corrupt(image, self.corruption, pair.id, self.seed)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        return image_tensor(image, self.size), torch.from_numpy(np.array(mask)).long()

    def augment(self, image, mask):
        if random.random() < 0.5:
            scale = random.uniform(self.crop_min_scale, 1)
            width, height = image.size
            crop_width = max(1, round(width * scale))
            crop_height = max(1, round(height * scale))
            left = random.randint(0, width - crop_width)
            top = random.randint(0, height - crop_height)
            box = (left, top, left + crop_width, top + crop_height)
            image, mask = image.crop(box), mask.crop(box)
        for operation in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
            if random.random() < 0.5:
                image, mask = image.transpose(operation), mask.transpose(operation)
        turns = random.randrange(4)
        if turns:
            operation = TRANSPOSE[turns - 1]
            image, mask = image.transpose(operation), mask.transpose(operation)
        return image, mask
