import argparse
import copy
import hashlib
import json
from pathlib import Path

from datasets.data import CORRUPTIONS, SyntheWorld, choose_pairs, read_pairs
from experiments.runtime import device_for, evaluate, load_model, make_loader, replace_json


def region_reference(config, path):
    """Add training-derived metric thresholds in memory; never rewrite weights."""
    from experiments.runtime import read_config
    from experiments.config import validate_region_options
    reference = read_config(path)['evaluation']
    options = {key: copy.deepcopy(reference[key]) for key in ('region_thresholds', 'region_min_area')}
    validate_region_options(options)
    result = copy.deepcopy(config)
    result['evaluation'].update(options)
    return result, dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        evaluation=options, note='Evaluation-only override; checkpoint/model/training unchanged')


def main():
    parser = argparse.ArgumentParser(description="Evaluate a baseline on SyntheWorld validation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--robust", action="store_true", help="Include five fixed corruptions")
    parser.add_argument("--region-reference", type=Path, help="YAML providing training-derived region thresholds for frozen-weight evaluation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = device_for(args.device)
    model, config = load_model(args.checkpoint, device)
    reference_record = None
    if args.region_reference is not None:
        config, reference_record = region_reference(config, args.region_reference)
    if args.workers is not None:
        config["training"]["workers"] = args.workers
    root = args.data_root or Path(config["data"]["root"])
    limit = args.val_limit if args.val_limit is not None else config["data"]["val_count"]
    pairs = choose_pairs(read_pairs(root)["validation"], limit, config["experiment"]["seed"])
    corruptions = CORRUPTIONS if args.robust else ()
    results = {"validation_count": len(pairs), "checkpoint": str(args.checkpoint)}
    if reference_record is not None:
        results['region_reference'] = reference_record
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
    output = args.output or args.checkpoint.parent / ("robustness.json" if args.robust else "evaluation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    replace_json(output, results)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
