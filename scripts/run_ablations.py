"""Print or sequentially execute experiments with one shared resource budget."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["A", "B", "C", "AB", "AC", "BC", "ABC"],
                        choices=["baseline", "A", "B", "C", "AB", "AC", "BC", "ABC"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--execute", action="store_true", help="Execute; otherwise only print commands")
    args = parser.parse_args()
    for name in args.variants:
        config = "configs/baseline.yaml" if name == "baseline" else f"configs/ablations/{name}.yaml"
        command = [sys.executable, "-m", "experiments.train", "--config", config,
                   "--data-root", str(args.data_root), "--batch-size", str(args.batch_size),
                   "--workers", str(args.workers), "--device", args.device]
        print(subprocess.list2cmdline(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
