"""Compare a Kaggle RLE prediction with PNG predictions, without ground truth."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', type=Path, required=True)
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    csv.field_size_limit(20000000)
    rows = {}
    with args.submission.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['id', 'class', 'predicted']
        for row in reader:
            stem, _, suffix = row['id'].rpartition('_')
            cls = int(row['class'])
            assert 0 <= cls < 4 and suffix == str(cls)
            assert cls not in rows.setdefault(stem, {})
            rows[stem][cls] = row['predicted']
    masks = {path.stem: path for path in args.masks.glob('*.png')}
    assert set(rows) == set(masks)
    confusion = np.zeros((4, 4), dtype=np.int64)
    changed = []
    for stem, by_class in rows.items():
        assert set(by_class) == set(range(4))
        with Image.open(masks[stem]) as source:
            prediction = np.array(source)
        assert prediction.ndim == 2 and prediction.min() >= 0 and prediction.max() < 4
        reference = np.full(prediction.size, 255, dtype=np.uint8)
        for cls, encoded in by_class.items():
            tokens = encoded.split()
            values = np.asarray(tokens, dtype=np.int64)
            assert len(values) % 2 == 0
            starts, lengths = values[::2] - 1, values[1::2]
            assert np.all(starts >= 0) and np.all(lengths > 0)
            assert np.all(starts + lengths <= reference.size)
            assert np.all(starts[1:] >= starts[:-1] + lengths[:-1])
            for start, length in zip(starts, lengths):
                assert np.all(reference[start:start + length] == 255)
                reference[start:start + length] = cls
        assert np.all(reference < 4), stem
        prediction = prediction.ravel(order='C')
        confusion += np.bincount(reference.astype(np.int64) * 4 + prediction, minlength=16).reshape(4, 4)
        changed.append(int(np.count_nonzero(reference != prediction)))
    denominator = confusion.sum(0) + confusion.sum(1)
    agreement = np.divide(2 * confusion.diagonal(), denominator,
                          out=np.full(4, np.nan), where=denominator > 0)
    report = dict(
        meaning='Prediction agreement only, not segmentation accuracy or Kaggle score',
        submission=str(args.submission), masks=str(args.masks), images=len(rows),
        total_pixels=int(confusion.sum()), changed_pixels=sum(changed),
        changed_pixel_fraction=float(sum(changed) / confusion.sum()),
        class_agreement_dice={name: None if np.isnan(value) else float(value)
                              for name, value in zip(['other', 'buildings', 'water', 'trees'], agreement)},
        original_csv_class_pixels=confusion.sum(1).tolist(), png_class_pixels=confusion.sum(0).tolist(),
        changed_pixels_per_image=dict(min=min(changed), median=float(np.median(changed)), max=max(changed)),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
