import csv
import random
from dataclasses import dataclass
from pathlib import Path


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
