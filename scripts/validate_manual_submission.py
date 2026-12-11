"""Validate a manually generated CSV with the existing server RLE validator; no POST."""
import argparse
from pathlib import Path

from datasets.data import IMAGE_EXTENSIONS
from scripts.watch_submission import atomic_json, digest, validate_submission


def validate(csv_path, masks, test_dir, expected_images):
    paths = [p for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    images = {p.stem: p for p in paths}
    if len(images) != len(paths) or len(images) != expected_images:
        raise ValueError('Unexpected image count or duplicate test IDs')
    if {p.stem for p in masks.glob('*.png')} != set(images):
        raise ValueError('Mask IDs do not exactly match test image IDs')
    return validate_submission(csv_path, masks, images)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--masks', type=Path, required=True)
    p.add_argument('--test-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-images', type=int, default=946)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Preserve previous validation; use a new output')
    result = validate(args.csv, args.masks, args.test_dir, args.expected_images)
    if args.checkpoint is not None:
        result['selected_checkpoint_sha256'] = digest(args.checkpoint)
    result.update(csv=str(args.csv), uploaded=False, score=None,
                  scope='IDs/dimensions/RLE consistency; selected checkpoint hash is recorded, not proof of inference origin')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print(f"PASS: {result['images']} images, {result['rows']} rows, all RLE round trips; no upload")


if __name__ == '__main__':
    main()
