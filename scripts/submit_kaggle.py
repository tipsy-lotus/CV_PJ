import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from constants import CLASSES

FIELDS = ("id", "class", "predicted")


def encode_rle(binary):
    flat = np.pad(binary.ravel(order="C"), 1)
    bounds = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds[1::2] -= bounds[::2]
    return " ".join(map(str, bounds)) or " "


@lru_cache(maxsize=4)
def load_mask(path):
    with Image.open(path) as source:
        mask = np.array(source)
    if mask.ndim != 2 or mask.dtype != np.uint8 or (mask >= len(CLASSES)).any():
        raise ValueError(f"Expected an 8-bit PNG of class IDs 0–3: {path}")
    return mask


def submission_rows(sample, expected):
    if sample is None:
        yield from sorted(expected)
        return
    remaining = set(expected)
    with sample.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected sample header {','.join(FIELDS)}")
        for row in reader:
            stem, _, class_id = row["id"].rpartition("_")
            key = (stem, int(row["class"]))
            if class_id != str(key[1]) or key not in remaining:
                raise ValueError(f"Unexpected or duplicate sample row: {row['id']}")
            remaining.remove(key)
            yield key
    if remaining:
        raise ValueError(f"Sample is missing {len(remaining)} prediction rows")


def main():
    parser = argparse.ArgumentParser(description="Convert original-size PNG class masks to Kaggle RLE.")
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    masks = {path.stem: path for path in args.masks.glob("*.png")}
    if not masks:
        parser.error(f"No PNG masks in {args.masks}")
    if args.sample_submission and args.output.resolve() == args.sample_submission.resolve():
        parser.error("Use a different path for the output CSV")
    expected = {(stem, class_id) for stem in masks for class_id in range(len(CLASSES))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for stem, class_id in submission_rows(args.sample_submission, expected):
                mask = load_mask(masks[stem])
                writer.writerow((f"{stem}_{class_id}", class_id, encode_rle(mask == class_id)))
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {len(expected)} rows to {args.output}")


if __name__ == "__main__":
    main()
