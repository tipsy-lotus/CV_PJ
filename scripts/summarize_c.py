"""Export C experiment records; incomplete runs never receive final scores."""
import argparse
import csv
import json
from pathlib import Path

import yaml


def read_history(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def collect(root, baseline):
    records = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory / "config.yaml").exists():
            continue
        config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        history = read_history(directory / "metrics.csv")
        final_path = directory / "final_results.json"
        final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else None
        env_path = directory / "environment.json"
        environment = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}
        if final:
            if len(history) != config["training"]["epochs"]:
                raise ValueError(f"Final results disagree with recorded epoch count: {directory}")
            best = max(history, key=lambda row: float(row["mean_dice"]))
            if abs(float(best["mean_dice"]) - final["best_mean_dice"]) > 1e-9:
                raise ValueError(f"Final results disagree with best recorded Dice: {directory}")
        records.append(dict(
            name=directory.name, path=str(directory),
            stage="formal" if "formal" in directory.name else "short",
            status="completed" if final else "incomplete",
            completed_epochs=len(history), planned_epochs=config["training"]["epochs"],
            config=config, git_commit_at_start=environment.get("git_commit"),
            git_dirty_at_start=environment.get("git_dirty"),
            best_epoch=final["best_epoch"] if final else None,
            validation=final["validation"] if final else None,
            total_epoch_seconds=sum(float(row["seconds"]) for row in history),
            peak_cuda_mib=max((float(row["peak_cuda_mb"]) for row in history), default=None),
        ))
    history = read_history(baseline)
    best = max(history, key=lambda row: float(row["mean_dice"]))
    return dict(historical_baseline=dict(
        source=str(baseline), epoch=int(best["epoch"]), mean_dice=float(best["mean_dice"]),
        miou=float(best["miou"]), configuration="user-confirmed shared defaults; model selected separately by experiment YAML; see docs/results/README.md",
    ), runs=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("docs/results/baseline_metrics.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = collect(args.root, args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["# C experiment ledger", "",
             "Historical baseline uses user-confirmed shared defaults; model provenance and the DeepLabV3+ Kaggle reference are documented in docs/results/README.md.", "",
             "| Experiment | Stage | Status | Epochs | Macro Global Dice | mIoU | Small-region F1 | Peak MiB |",
             "|---|---|---|---:|---:|---:|---:|---:|"]

    def number(value):
        return "pending" if value is None else f"{value:.6f}"

    for record in report["runs"]:
        metrics = record["validation"] or {}
        lines.append(
            f"| {record['name']} | {record['stage']} | {record['status']} | "
            f"{record['completed_epochs']}/{record['planned_epochs']} | "
            f"{number(metrics.get('mean_dice'))} | {number(metrics.get('miou'))} | "
            f"{number(metrics.get('small_region_f1'))} | {number(record['peak_cuda_mib'])} |")
    (args.output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(report['runs'])} runs; missing final results remain pending.")


if __name__ == "__main__":
    main()
