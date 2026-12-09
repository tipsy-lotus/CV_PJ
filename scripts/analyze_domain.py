"""Profile RGB appearance within the SyntheWorld training split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

from datasets.manifest import choose_pairs, read_pairs


RGB = ("red", "green", "blue")
HISTOGRAM_CHANNELS = (*RGB, "brightness", "saturation")
HISTOGRAM_BINS = 32
HISTOGRAM_EDGES = np.linspace(0, 1, HISTOGRAM_BINS + 1)
BAND_NAMES = ("low", "mid", "high")
BAND_CUTOFFS = (0.10, 0.25)  # cycles/pixel
CLUSTER_FEATURES = (
    "brightness_mean", "brightness_std", "red_minus_green", "blue_minus_green",
    "saturation_mean", "saturation_std", "local_contrast", "gradient_mean",
    "fft_low_ratio", "fft_high_ratio",
)


def load_rgb(pair, size):
    with Image.open(pair.image) as source:
        return source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def spectrum_geometry(size):
    frequencies = np.fft.fftshift(np.fft.fftfreq(size))
    radius = np.hypot(frequencies[:, None], frequencies[None, :])
    band_indices = np.digitize(radius, BAND_CUTOFFS).ravel()
    window = np.hanning(size)
    return band_indices, np.outer(window, window)


def image_statistics(image, band_indices, window):
    rgb = np.asarray(image, dtype=np.float32) / 255
    means = rgb.mean(axis=(0, 1), dtype=np.float64)
    deviations = rgb.std(axis=(0, 1), dtype=np.float64)
    brightness = (rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).clip(0, 1)
    maximum = rgb.max(axis=2)
    saturation = np.divide(maximum - rgb.min(axis=2), maximum,
                           out=np.zeros_like(maximum), where=maximum > 0)

    # Use an 8 by 8 grid of equally sized tiles. Trim the incomplete outer pixels.
    tile = brightness.shape[0] // 8
    tiles = brightness[:8 * tile, :8 * tile].reshape(8, tile, 8, tile)
    local_contrast = tiles.std(axis=(1, 3), dtype=np.float64).mean()
    base = brightness[:-1, :-1]
    gradient = np.hypot(brightness[1:, :-1] - base, brightness[:-1, 1:] - base)

    # Center and taper the signal so image seams and mean brightness do not dominate the FFT.
    centered = (brightness - np.average(brightness, weights=window)) * window
    amplitude = np.abs(np.fft.fftshift(np.fft.fft2(centered)))
    center = len(amplitude) // 2
    amplitude[center, center] = 0
    power = np.square(amplitude).ravel()
    total_power = float(power.sum())
    energy = total_power / brightness.size ** 2
    ratios = np.zeros(3)
    if energy > 1e-15:
        ratios = np.bincount(band_indices, weights=power, minlength=3) / total_power
        amplitude /= amplitude.sum()
    else:
        amplitude.fill(0)
        energy = 0.0

    features = {f"{channel}_mean": float(value) for channel, value in zip(RGB, means)}
    features.update({f"{channel}_std": float(value) for channel, value in zip(RGB, deviations)})
    features.update(
        brightness_mean=float(brightness.mean(dtype=np.float64)),
        brightness_std=float(brightness.std(dtype=np.float64)),
        saturation_mean=float(saturation.mean(dtype=np.float64)),
        saturation_std=float(saturation.std(dtype=np.float64)),
        red_minus_green=float(means[0] - means[1]),
        blue_minus_green=float(means[2] - means[1]),
        local_contrast=float(local_contrast),
        gradient_mean=float(gradient.mean(dtype=np.float64)),
        gradient_std=float(gradient.std(dtype=np.float64)),
        fft_energy=energy,
    )
    features.update({f"fft_{band}_ratio": float(value) for band, value in zip(BAND_NAMES, ratios)})
    channels = (*(rgb[..., index] for index in range(3)), brightness, saturation)
    histograms = np.stack([
        np.histogram(channel, bins=HISTOGRAM_BINS, range=(0, 1))[0] for channel in channels
    ])
    return features, histograms, amplitude


def cluster_styles(records, cluster_count, seed):
    matrix = np.array([[record[name] for name in CLUSTER_FEATURES] for record in records])
    scaled = StandardScaler().fit_transform(matrix)
    count = min(cluster_count, len(np.unique(scaled, axis=0)))
    model = KMeans(n_clusters=count, n_init=10, random_state=seed).fit(scaled)
    distances = np.linalg.norm(scaled - model.cluster_centers_[model.labels_], axis=1)
    coordinates = np.zeros((len(records), 2))
    explained = [0.0, 0.0]
    if count > 1:
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(scaled)
        explained = pca.explained_variance_ratio_.tolist()
    return model.labels_ + 1, distances, coordinates, explained


def save_figure(figure, path):
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def plot_color(records, histograms, output):
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    panels = (
        (axes[0, 0], [f"{channel}_mean" for channel in RGB], RGB, "RGB means per image"),
        (axes[0, 1], [f"{channel}_std" for channel in RGB], RGB, "RGB standard deviations per image"),
        (axes[0, 2], ["brightness_mean", "saturation_mean"], ["Brightness", "Saturation"], "Means per image"),
        (axes[1, 2], ["local_contrast", "gradient_mean"], ["Local contrast", "Gradient"], "Contrast and texture per image"),
    )
    for axis, features, labels, title in panels:
        axis.boxplot([[row[name] for row in records] for name in features], whis=(5, 95), showfliers=False)
        axis.set_xticks(range(1, len(labels) + 1), labels)
        axis.set(ylabel="Value", title=title)
        axis.grid(axis="y", alpha=0.2)
    axes[1, 0].set(title="RGB pixel histograms", xlabel="Normalized intensity", ylabel="Pixels per bin (%)")
    axes[1, 1].set(title="Brightness and saturation histograms", xlabel="Normalized value", ylabel="Pixels per bin (%)")
    for index, (name, color) in enumerate(zip(HISTOGRAM_CHANNELS, ("#b7433d", "#408356", "#347ab6", "#48465e", "#c17725"))):
        axis = axes[1, 0] if index < 3 else axes[1, 1]
        axis.stairs(100 * histograms[index], HISTOGRAM_EDGES, label=name, color=color, linewidth=1.7)
    for axis in axes[1, :2]:
        axis.legend(frameon=False)
    save_figure(figure, output / "01_color_distributions.png")


def plot_spectrum(records, mean_amplitude, output):
    figure, (spectrum, bands) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    positive = mean_amplitude[mean_amplitude > 0]
    if positive.size:
        size = mean_amplitude.shape[0]
        half_bin = 0.5 / size
        lower = -(size // 2) / size - half_bin
        upper = ((size - 1) // 2) / size + half_bin
        colormap = plt.get_cmap("magma").with_extremes(bad="#000004")
        image = spectrum.imshow(mean_amplitude, cmap=colormap, origin="lower",
                                extent=(lower, upper, lower, upper),
                                norm=LogNorm(vmin=np.quantile(positive, 0.05), vmax=positive.max()))
        figure.colorbar(image, ax=spectrum, label="Mean normalized amplitude")
        spectrum.set(xlabel="Horizontal frequency (cycles/pixel)", ylabel="Vertical frequency (cycles/pixel)")
    else:
        spectrum.text(0.5, 0.5, "No non-DC spectrum", ha="center", va="center", transform=spectrum.transAxes)
        spectrum.set_axis_off()
    spectrum.set_title("Mean 2D luminance spectrum")
    labels = ["Low\n<0.10", "Mid\n[0.10, 0.25)", "High\n≥0.25"]
    textured = [row for row in records if row["fft_energy"] > 0]
    if textured:
        bands.boxplot([[100 * row[f"fft_{band}_ratio"] for row in textured] for band in BAND_NAMES],
                      whis=(5, 95), showfliers=False)
    bands.set_xticks([1, 2, 3], labels)
    bands.set(title=f"Spectral energy per image ({len(textured):,} with nonzero energy)",
              xlabel="Radial frequency (cycles/pixel)", ylabel="Share of non-DC energy (%)", ylim=(-2, 102))
    bands.grid(axis="y", alpha=0.2)
    save_figure(figure, output / "02_frequency_distributions.png")


def plot_clusters(pairs, labels, coordinates, explained, clusters, output):
    colors = plt.get_cmap("tab10").colors
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for cluster in clusters:
        cluster_id = cluster["cluster"]
        points = coordinates[labels == cluster_id]
        axis.scatter(points[:, 0], points[:, 1], s=10, alpha=0.5, edgecolors="none",
                     color=colors[(cluster_id - 1) % len(colors)], label=f"Cluster {cluster_id} (n={len(points):,})")
    axis.set(xlabel=f"PC1 ({explained[0]:.1%})", ylabel=f"PC2 ({explained[1]:.1%})",
             title="Training-image appearance clusters")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), markerscale=1.8)
    save_figure(figure, output / "03_style_clusters.png")

    columns = max(len(cluster["representatives"]) for cluster in clusters)
    figure, axes = plt.subplots(len(clusters), columns, squeeze=False,
                               figsize=(2.5 * columns, 2.6 * len(clusters)), layout="constrained")
    by_id = {pair.id: pair for pair in pairs}
    for cluster, row in zip(clusters, axes):
        for axis in row:
            axis.set_axis_off()
        for column, sample in enumerate(cluster["representatives"]):
            axis = row[column]
            axis.imshow(load_rgb(by_id[sample], 192))
            title = sample if len(sample) <= 27 else sample[:24] + "…"
            if column == 0:
                title = f'Cluster {cluster["cluster"]} (n={cluster["count"]:,})\n{title}'
            axis.set_title(title, fontsize=9)
    save_figure(figure, output / "04_cluster_representatives.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing pairs.csv")
    parser.add_argument("--output", type=Path, default=Path("logs/domain_analysis"))
    parser.add_argument("--size", type=int, default=256, help="Resize each RGB image to this square size")
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--representatives", type=int, default=4, help="Examples per cluster")
    parser.add_argument("--limit", type=int, help="Seeded subset of training images for a quick run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size < 8 or args.clusters < 1 or args.representatives < 1:
        parser.error("Require size >= 8 and positive cluster and representative counts")
    if args.limit is not None and args.limit < 1:
        parser.error("Require a positive limit")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("Require a seed between 0 and 2**32 - 1")

    train_pairs = read_pairs(args.data_root)["train"]
    pairs = choose_pairs(train_pairs, args.limit, args.seed)
    band_indices, window = spectrum_geometry(args.size)
    amplitude_sum = np.zeros((args.size, args.size))
    histograms = np.empty((len(pairs), len(HISTOGRAM_CHANNELS), HISTOGRAM_BINS), dtype=np.uint32)
    records = []
    for index, pair in enumerate(tqdm(pairs, desc="Training RGB statistics", unit="image")):
        try:
            features, histograms[index], amplitude = image_statistics(
                load_rgb(pair, args.size), band_indices, window,
            )
        except OSError as error:
            raise ValueError(f"Could not read training image {pair.id}: {pair.image}") from error
        amplitude_sum += amplitude
        records.append({"id": pair.id, "image": pair.image.as_posix(), **features})

    labels, distances, coordinates, explained = cluster_styles(records, args.clusters, args.seed)
    clusters = []
    for cluster_id in np.unique(labels):
        members = np.flatnonzero(labels == cluster_id)
        closest = members[np.argsort(distances[members], kind="stable")[:args.representatives]]
        clusters.append({
            "cluster": int(cluster_id), "count": len(members), "fraction": len(members) / len(records),
            "representatives": [records[index]["id"] for index in closest],
            "feature_means": {name: float(np.mean([records[index][name] for index in members]))
                              for name in CLUSTER_FEATURES},
        })
    textured_count = sum(row["fft_energy"] > 0 for row in records)
    quantile_levels = (0.05, 0.50, 0.95)
    feature_quantiles = {
        name: np.quantile([row[name] for row in records], quantile_levels).tolist()
        for name in records[0] if name not in {"id", "image"}
    }
    for row, label, distance, (pc1, pc2) in zip(records, labels, distances, coordinates):
        row.update(cluster=int(label), center_distance=float(distance), pc1=float(pc1), pc2=float(pc2))
    summary = {
        "split": "train", "training_images_in_manifest": len(train_pairs), "images_analyzed": len(pairs),
        "manifest_sha256": hashlib.sha256((args.data_root / "pairs.csv").read_bytes()).hexdigest(),
        "limit": args.limit, "seed": args.seed, "image_size": args.size,
        "preprocessing": "RGB [0, 1], square bilinear resize, no training augmentation",
        "brightness": "0.2126 R + 0.7152 G + 0.0722 B",
        "local_contrast": "Mean luminance standard deviation over an 8-by-8 grid of equal tiles",
        "frequency_bands_cycles_per_pixel": dict(zip(("low_to_mid", "mid_to_high"), BAND_CUTOFFS)),
        "fft": "Mean-centered luminance, separable Hann window, squared FFT magnitude for band energy, DC excluded",
        "images_with_nonzero_spectral_energy": textured_count,
        "quantile_levels": quantile_levels, "feature_quantiles": feature_quantiles,
        "requested_clusters": args.clusters, "clusters_found": len(clusters),
        "clustering": "K-means on z-scored features; PCA used only for the scatter plot",
        "cluster_features": CLUSTER_FEATURES, "pca_explained_variance_ratio": explained,
        "note": "Appearance groups within one synthetic training source.",
        "clusters": clusters,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "style_features.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(args.output / "style_histograms.npz",
                        ids=np.array([pair.id for pair in pairs]), channels=HISTOGRAM_CHANNELS,
                        bin_edges=HISTOGRAM_EDGES, counts=histograms)
    plot_color(records, histograms.mean(axis=0) / args.size ** 2, args.output)
    plot_spectrum(records, amplitude_sum / max(textured_count, 1), args.output)
    plot_clusters(pairs, labels, coordinates, explained, clusters, args.output)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Analyzed {len(pairs):,} training RGB images in {len(clusters)} appearance clusters. Results: {args.output}")


if __name__ == "__main__":
    main()
