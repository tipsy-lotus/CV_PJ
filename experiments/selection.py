"""One primary checkpoint score and two diagnostics. No test or leaderboard inputs."""
import argparse
import csv
import json
import math
from pathlib import Path


VERSION = "selection_v2.0"
SYNTHETIC_SHA = "15ea8103792d9399242d8c1434c85a46e92aeb342fc4696aeee127853a8926d7"


def _unit(row, key):
    x = float(row[key])
    if not 0 <= x <= 1:
        raise ValueError(f"Invalid {key}: {x}")
    return x


def scores(row):
    other, building, trees = (_unit(row, "val100_" + k) for k in ("other", "buildings", "trees"))
    primary = (other + building + trees) / 3
    synthetic = _unit(row, "mean_dice")
    classes = ("other", "buildings", "water", "trees")
    expected = sum(_unit(row, "dice_" + k) for k in classes) / 4
    if not math.isclose(_unit(row, "val100_dice3"), primary, abs_tol=1e-10, rel_tol=0):
        raise ValueError("val100_dice3 disagrees with class Dice")
    if not math.isclose(synthetic, expected, abs_tol=1e-10, rel_tol=0):
        raise ValueError("mean_dice disagrees with class Dice")
    return {"S1": primary, "S2": 0.4 * other + 0.2 * building + 0.4 * trees,
            "S3": 0.8 * primary + 0.2 * synthetic}


def summarize(rows, epochs=40):
    if not rows or [int(r["epoch"]) for r in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"Expected one row per epoch, ordered 1 to {epochs}")
    table = []
    for i, row in enumerate(rows, 1):
        values = scores(row)
        for key, value in values.items():
            if key in row and float(row[key]) != value:
                raise ValueError(f"Incorrect {key} at epoch {i}")
        table.append({"epoch": i, **values})
    # max returns the earliest equal value. Neither auxiliary score breaks ties.
    winner = max(table, key=lambda r: r["S1"])
    diagnostics = {k: max(table, key=lambda r: r[k]) for k in ("S2", "S3")}
    return {"protocol": VERSION, "selection_metric": "S1", "selected": winner,
            "diagnostic_peaks": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay scores on a complete 40-epoch VAL100 log.")
    parser.add_argument("metrics", type=Path)
    with parser.parse_args().metrics.open(encoding="utf-8-sig", newline="") as stream:
        print(json.dumps(summarize(list(csv.DictReader(stream))), indent=2, allow_nan=False))
