"""Summarize the style distances and label composition of existing appearance clusters."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from constants import CLASSES, IGNORE_INDEX
from datasets.manifest import read_pairs
from scripts.analyze_domain import CLUSTER_FEATURES


def read_style_features(path):
    ids, labels, features = [], [], []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "cluster", *CLUSTER_FEATURES}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing style CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            sample_id = row["id"]
            if not sample_id or sample_id in seen:
                raise ValueError(f"Missing or duplicate sample ID at style CSV line {reader.line_num}")
            label = int(row["cluster"])
            values = [float(row[name]) for name in CLUSTER_FEATURES]
            if label < 1 or not np.isfinite(values).all():
                raise ValueError(f"Invalid cluster or style features for {sample_id}")
            seen.add(sample_id)
            ids.append(sample_id)
            labels.append(label)
            features.append(values)
    if not ids:
        raise ValueError("The style CSV contains no training samples")
    return ids, np.array(labels), np.array(features)


def style_distances(features, indices, cluster_count):
    scaled = StandardScaler().fit_transform(features)
    centers = np.stack([scaled[indices == index].mean(axis=0) for index in range(cluster_count)])
    return np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)


def plot_distances(path, clusters, distances):
    # Adapt the annotated square cells and sequential palette from ModelViz 09_REL_019.
    figure, axis = plt.subplots(figsize=(6, 4.7), layout="constrained")
    heatmap = axis.imshow(distances, cmap="cividis", vmin=0, vmax=distances.max() or 1)
    labels = [f"Cluster {label}" for label in clusters]
    cells = range(len(clusters))
    axis.set_xticks(cells, labels)
    axis.set_yticks(cells, labels)
    axis.tick_params(which="both", length=0)
    borders = np.arange(len(clusters) + 1) - 0.5
    axis.set_xticks(borders, minor=True)
    axis.set_yticks(borders, minor=True)
    axis.grid(which="minor", color="white", linewidth=1)
    for (row, column), distance in np.ndenumerate(distances):
        color = "white" if heatmap.norm(distance) < 0.55 else "#17212b"
        axis.text(column, row, f"{distance:.2f}", ha="center", va="center", color=color)
    axis.set_title("Style distances between cluster centers", pad=12)
    figure.colorbar(heatmap, ax=axis, label="Euclidean distance in standardized feature space")
    figure.savefig(path, dpi=240, facecolor="white")
    plt.close(figure)


def class_distribution(data_root, ids, indices, clusters, sizes):
    train = {pair.id: pair.mask for pair in read_pairs(data_root)["train"]}
    missing = [sample_id for sample_id in ids if sample_id not in train]
    if missing:
        raise ValueError(f"{len(missing)} style IDs are absent from the train split, e.g. {missing[0]}")

    totals = np.zeros((len(clusters), len(CLASSES)), dtype=np.int64)
    ignored = np.zeros(len(clusters), dtype=np.int64)
    for sample_id, index in tqdm(zip(ids, indices), total=len(ids), desc="Training masks", unit="mask"):
        path = train[sample_id]
        with Image.open(path) as mask:
            if mask.mode not in {"L", "P"}:
                raise ValueError(f"Expected an 8-bit class-index mask for {sample_id}: {path}")
            counts = np.bincount(np.asarray(mask).ravel(), minlength=IGNORE_INDEX + 1)
        if counts[:len(CLASSES)].sum() + counts[IGNORE_INDEX] != counts.sum():
            raise ValueError(f"Unexpected class IDs in mask for {sample_id}: {path}")
        totals[index] += counts[:len(CLASSES)]
        ignored[index] += counts[IGNORE_INDEX]

    output = []
    for cluster, size, counts, ignored_pixels in zip(clusters, sizes, totals, ignored):
        valid_pixels = int(counts.sum())
        row = {"cluster": int(cluster), "images": int(size),
               "valid_pixels": valid_pixels, "ignored_pixels": int(ignored_pixels)}
        for name, count in reversed(list(zip(CLASSES, counts))):
            row[f"{name}_pixels"] = int(count)
            row[f"{name}_pct"] = 100 * int(count) / valid_pixels if valid_pixels else None
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("logs/domain_analysis/style_features.csv"))
    parser.add_argument("--data-root", type=Path, help="Directory with pairs.csv and masks; omit for distances only")
    parser.add_argument("--output", type=Path, default=Path("outputs/cluster_profiles"))
    args = parser.parse_args()

    ids, labels, features = read_style_features(args.features)
    clusters, indices, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    distances = style_distances(features, indices, len(clusters))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cluster_style_distances.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cluster", *clusters])
        for label, row in zip(clusters, distances):
            writer.writerow([label, *row])
    plot_distances(args.output / "cluster_style_distances.png", clusters, distances)
    print(f"Style distances for {len(ids):,} images across {len(clusters)} clusters: {args.output}")

    if args.data_root is not None:
        rows = class_distribution(args.data_root, ids, indices, clusters, sizes)
        with (args.output / "cluster_class_distribution.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Class pixel distributions: {args.output / 'cluster_class_distribution.csv'}")


if __name__ == "__main__":
    main()
