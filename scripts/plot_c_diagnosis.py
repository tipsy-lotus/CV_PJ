"""Plot cached training-only diagnostics; no dataset scan or model execution."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", type=Path, default=Path("docs/results/c_train_statistics.json"))
    parser.add_argument("--sampling", type=Path, default=Path("docs/results/c_sampling_diagnostics.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(args.statistics.read_text(encoding="utf-8"))
    sampling = json.loads(args.sampling.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    classes = ["Other", "Buildings", "Water", "Trees"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    values = np.array(summary["fractions"]) * 100
    bars = axes[0].bar(classes, values, color=["gray", "firebrick", "royalblue", "forestgreen"])
    axes[0].bar_label(bars, fmt="%.2f%%")
    axes[0].set_ylim(0, 48)
    axes[0].set_ylabel("Share of valid pixels (%)")
    axes[0].set_title("Training class distribution")
    names = ["Original", "Presence sampler", "Class", "Scale", "CSAS"]
    water = [summary["fractions"][2], summary["old_sampler"]["sampled_pixel_fractions"][2]]
    water += [sampling["methods"][key]["sampled_pixel_fraction"][2] for key in ["class", "scale", "csas"]]
    bars = axes[1].bar(names, np.array(water) * 100, color="royalblue")
    axes[1].bar_label(bars, fmt="%.2f%%")
    axes[1].set_ylim(0, 2.5)
    axes[1].set_title("Water exposure in simulated draws")
    axes[1].tick_params(axis="x", rotation=25)
    for i, class_id in enumerate([1, 2, 3]):
        low, high = sampling["thresholds"][class_id]
        axes[2].plot([low * 512**2, high * 512**2], [i, i], marker="o", linewidth=3)
    axes[2].set_xscale("log")
    axes[2].set_yticks(range(3), classes[1:])
    axes[2].set_xlabel("Region area at 512 x 512 (pixels)")
    axes[2].set_title("Meaningful-region Q25 to Q75")
    fig.suptitle("Train labels only; semantic components are not instances")
    for suffix in ["png", "svg"]:
        fig.savefig(args.output / ("training_diagnostics." + suffix), dpi=180)
    plt.close(fig)
    print(args.output / "training_diagnostics.png")


if __name__ == "__main__":
    main()
