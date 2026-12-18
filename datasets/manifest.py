import csv
import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    id: str
    image: Path
    mask: Path


def read_validation_pairs(root):
    """Read the team's validation-only manifest, preserving leading zeros."""
    pairs = []
    seen = set()
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "image", "mask"}.issubset(reader.fieldnames or ()):
            raise ValueError("VAL100 pairs.csv requires id, image, mask")
        for row in reader:
            if (not all(row[key] for key in ("id", "image", "mask"))
                    or row["id"] in seen or row.get("split", "val") not in ("val", "validation")):
                raise ValueError(f"Invalid VAL100 row or duplicate ID at line {reader.line_num}")
            seen.add(row["id"])
            pairs.append(Pair(row["id"], root / row["image"], root / row["mask"]))
    if not pairs:
        raise ValueError("Empty VAL100 manifest")
    return pairs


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


def read_cluster_ids(path, pairs):
    contents = path.read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    if not {"id", "cluster"}.issubset(reader.fieldnames or ()):
        raise ValueError(f"{path} must contain id and cluster columns")

    assignments = {}
    for row in reader:
        sample_id = row["id"]
        if not sample_id or sample_id in assignments:
            raise ValueError(f"{path}:{reader.line_num}: missing or duplicate image ID")
        try:
            cluster_id = int(row["cluster"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}:{reader.line_num}: expected a positive cluster ID") from error
        if cluster_id < 1:
            raise ValueError(f"{path}:{reader.line_num}: expected a positive cluster ID")
        assignments[sample_id] = cluster_id

    missing = [pair.id for pair in pairs if pair.id not in assignments]
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} training IDs, including {missing[0]}")
    return [assignments[pair.id] for pair in pairs], hashlib.sha256(contents).hexdigest()
