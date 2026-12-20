import argparse
import hashlib
import json
from pathlib import Path

from datasets.data import CORRUPTIONS, SyntheWorld, choose_pairs, read_pairs
from experiments.runtime import device_for, evaluate, load_model, make_loader, replace_json
from experiments.selection import SYNTHETIC_SHA, scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate a baseline on SyntheWorld validation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--val100", type=Path, help="Recheck S1, S2 and S3 on both full validation sets")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--robust", action="store_true", help="Include five fixed corruptions")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = device_for(args.device)
    model, config = load_model(args.checkpoint, device)
    if args.workers is not None:
        config["training"]["workers"] = args.workers
    root = args.data_root or Path(config["data"]["root"])
    if args.val100:
        if args.val_limit is not None or hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest() != SYNTHETIC_SHA:
            parser.error("S3 requires the full frozen SyntheWorld validation split")
        from experiments.real_validation import RealValidation
        real = RealValidation(args.val100, config)
    limit = args.val_limit if args.val_limit is not None else config["data"]["val_count"]
    if args.val100:
        limit = None
    pairs = choose_pairs(read_pairs(root)["validation"], limit, config["experiment"]["seed"])
    corruptions = CORRUPTIONS if args.robust else ()
    results = {"validation_count": len(pairs), "checkpoint": str(args.checkpoint)}
    for scenario in ("clean", *corruptions):
        dataset = SyntheWorld(
            pairs, config["data"]["size"], corruption=None if scenario == "clean" else scenario,
            seed=config["evaluation"]["perturbation_seed"],
        )
        loader = make_loader(dataset, config, device)
        results[scenario] = evaluate(model, loader, config, device, scenario,
                                     with_boundary=scenario == "clean")
    if args.robust:
        results["robust_miou"] = sum(results[name]["miou"] for name in corruptions) / len(corruptions)
    if args.val100:
        results["val100"] = real.evaluate(model, config, device)
        clean = results["clean"]
        results["scores"] = scores({
            **results["val100"], "mean_dice": clean["mean_dice"],
            **{"dice_" + k: v for k, v in clean["class_dice"].items()},
        })
        results["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    output = args.output or args.checkpoint.parent / ("robustness.json" if args.robust else "evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    replace_json(output, results)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
