"""Verify completed local C runs and record checkpoint hashes without copying weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import yaml


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    records = []
    disabled = ["color_jitter", "mixstyle", "fourier_style_mix", "adaptive_style",
                "boundary_head", "boundary_guided_skip"]
    for directory in sorted(args.root.iterdir()):
        if not (directory / "final_results.json").exists():
            continue
        config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        final = json.loads((directory / "final_results.json").read_text(encoding="utf-8"))
        with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        assert config["model"] == {"name": "unet", "encoder": "resnet34"}
        assert not any(config["modules"][name] for name in disabled)
        assert config["training"]["amp"] and len(history) == config["training"]["epochs"]
        assert [int(row["epoch"]) for row in history] == list(range(1, len(history) + 1))
        assert final["best_mean_dice"] == max(float(row["mean_dice"]) for row in history)
        item = dict(name=directory.name, epochs=len(history), best_epoch=final["best_epoch"],
                    data_fingerprint=config["data"]["statistics_fingerprint"], checkpoints={})
        for filename in ["last_checkpoint.pth", "best_checkpoint.pth"]:
            path = directory / filename
            # Only load trusted checkpoints produced by this local project.
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            expected = len(history) if filename.startswith("last") else final["best_epoch"]
            assert checkpoint["epoch"] == expected and checkpoint["config"] == config
            assert all(torch.isfinite(value).all().item() for value in checkpoint["model"].values())
            if filename.startswith("last"):
                assert checkpoint["optimizer"]["state"] and checkpoint["scaler"]
                assert checkpoint["amp"] is True and len(checkpoint["history"]) == len(history)
                assert checkpoint["best_results"] == final["validation"]
            item["checkpoints"][filename] = dict(
                sha256=digest(path), bytes=path.stat().st_size, epoch=checkpoint["epoch"],
                finite_model=True, full_resume_state=filename.startswith("last"),
            )
            del checkpoint
        verified = directory / "evaluation_verified.json"
        if verified.exists():
            evaluation = json.loads(verified.read_text(encoding="utf-8"))
            assert evaluation["validation_count"] == config["data"]["val_count"]
            assert evaluation["clean"] == {key: value for key, value in final["validation"].items() if key != "loss"}
            item["independent_full_validation_exact_match"] = True
        records.append(item)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(runs=records), indent=2), encoding="utf-8")
    print(f"Verified {len(records)} completed runs and {2 * len(records)} checkpoints.")


if __name__ == "__main__":
    main()
