"""Summarize realized pre-augmentation sampling and optional isolated CPU cost."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path, help="Optional cached per-image training JSON for benchmark")
    args = parser.parse_args()
    runs = []
    for directory in sorted(args.root.iterdir()):
        if not (directory / "config.yaml").exists():
            continue
        diagnostic_path = directory / "sampling_diagnostics.json"
        diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        epochs = [json.loads(path.read_text(encoding="utf-8"))
                  for path in sorted(directory.glob("sampling_epoch_*.json"))]
        for epoch in epochs:
            counts = np.asarray(epoch["per_image_draw_count"])
            if counts.sum() != epoch["draws"] or counts.max() != epoch["max_repeats"]:
                raise ValueError(f"Inconsistent realized draw log: {directory}")
        runs.append(dict(
            name=directory.name, mode=diagnostic["mode"], epochs=len(epochs),
            preparation_seconds=diagnostic["preparation_seconds"],
            coverage_range=[min(e["unique_fraction"] for e in epochs), max(e["unique_fraction"] for e in epochs)] if epochs else None,
            maximum_repeat=max((e["max_repeats"] for e in epochs), default=None),
            mean_pixel_fraction=np.mean([e["pixel_fraction"] for e in epochs], axis=0).tolist() if epochs else None,
            mean_region_counts=np.mean([e["region_counts"] for e in epochs], axis=0).tolist() if epochs else None,
        ))
    report = dict(
        definition="Actual draws before geometric augmentation; image, not instance, exposure",
        classes=["other", "buildings", "water", "trees"],
        region_classes=["buildings", "water", "trees"],
        region_bins=["micro", "small", "medium", "large"], runs=runs,
        preparation_note="Last startup preparation, includes fingerprint verification/cache access; not epoch sampling time",
    )
    if args.records:
        import torch
        from datasets.class_scale import sampling_probabilities
        torch.set_num_threads(1)
        start = perf_counter()
        records = json.loads(args.records.read_text(encoding="utf-8"))
        parse_seconds = perf_counter() - start
        import yaml
        config = yaml.safe_load((args.root / "C3_scale_formal" / "config.yaml").read_text(encoding="utf-8"))
        start = perf_counter()
        probability = sampling_probabilities(
            records, config["evaluation"]["region_thresholds"], "scale",
            config["class_scale"]["uniform_mix"], config["class_scale"]["cap"],
            config["evaluation"]["region_min_area"],
        )
        scoring_seconds = perf_counter() - start
        tensor = torch.as_tensor(probability, dtype=torch.double)
        timings = []
        # Warmup is excluded. This benchmark does not load images or update a model.
        for trial in range(21):
            generator = torch.Generator().manual_seed(42 + trial)
            start = perf_counter()
            torch.multinomial(tensor, len(records), replacement=True, generator=generator)
            elapsed = perf_counter() - start
            if trial:
                timings.append(elapsed)
        report["isolated_cpu_benchmark"] = dict(
            samples=len(records), repetitions=20, torch_threads=1,
            cached_json_parse_seconds=parse_seconds, probability_scoring_seconds=scoring_seconds,
            median_draw_seconds=float(np.median(timings)), max_draw_seconds=max(timings),
            excludes="Image IO, augmentation, exposure-log serialization, training, validation; post-training measurement",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Recorded exposure for {len(runs)} runs; benchmark={bool(args.records)}")


if __name__ == "__main__":
    main()
