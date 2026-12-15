"""Evaluate the whole pipeline on held-out synthetic plates (TEST_SEEDS).

Per plant: was a tip found, how far is it from the true tip (mm), and how far from the true tip
did the robot's droplet land (mm). A found tip within radius_mm of the true tip is a hit. Per
plate: the pixel F1 of the predicted root mask.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from root_tip_robot import PROJECT_ROOT
from root_tip_robot.coords import pixel_to_robot
from root_tip_robot.model import DEFAULT_MODEL, load_checkpoint, pick_device
from root_tip_robot.pipeline import PlateRun, run_plate
from root_tip_robot.synth import IMAGE_SIZE, TEST_SEEDS, Plate, make_plate
from root_tip_robot.train import f1_score

FIELDS = ["seed", "plant", "has_root", "found", "hit", "tip_error_mm", "drop_error_mm", "reached", "time_s"]


def score_plate(plate: Plate, run: PlateRun, radius_mm: float = 2.0) -> list[dict]:
    """One row per plant: has_root, found, hit, tip_error_mm, drop_error_mm, reached, time_s (nan when not
    applicable)."""
    drops = {drop.plant: drop for drop in run.drops}
    rows = []
    for plant, tip in zip(plate.plants, run.tips):
        has_root, found = plant.tip_px is not None, tip.tip_px is not None
        tip_error = math.dist(plant.tip_px, tip.tip_px) * plate.mm_per_px if has_root and found else math.nan
        drop = drops.get(plant.index)
        drop_error = math.nan
        if has_root and drop is not None:
            drop_error = float(np.linalg.norm(drop.landing - pixel_to_robot(*plant.tip_px, plate.mm_per_px)[:2]) * 1000)
        rows.append({"plant": plant.index, "has_root": has_root, "found": found,
                     "hit": bool(has_root and found and tip_error <= radius_mm), "tip_error_mm": tip_error,
                     "drop_error_mm": drop_error, "reached": bool(drop.reached) if drop else False,
                     "time_s": drop.time if drop else math.nan})
    return rows


def _stat(values, q):
    values = [v for v in values if not math.isnan(v)]
    return float(np.percentile(values, q)) if values else math.nan


def summarise(rows: list[dict], mask_f1s: list[float]) -> dict:
    """The headline numbers over all rows."""
    rooted = [r for r in rows if r["has_root"]]
    tip_errors = [r["tip_error_mm"] for r in rooted]
    drop_errors = [r["drop_error_mm"] for r in rooted]
    return {
        "mask_f1": float(np.mean(mask_f1s)) if mask_f1s else math.nan,
        "tip_recall": sum(r["hit"] for r in rooted) / len(rooted) if rooted else math.nan,
        "false_tips": sum(1 for r in rows if r["found"] and not r["has_root"]),
        "tip_error_median_mm": _stat(tip_errors, 50), "tip_error_p90_mm": _stat(tip_errors, 90),
        "drop_error_median_mm": _stat(drop_errors, 50), "drop_error_p90_mm": _stat(drop_errors, 90),
    }


def evaluate_model(model_path: Path = DEFAULT_MODEL, seeds=TEST_SEEDS, size: int = IMAGE_SIZE,
                   out: Path | None = None, device: str | None = None) -> tuple[list[dict], dict]:
    """Run the pipeline on the plates of `seeds`; optionally write the rows to a CSV file."""
    device = device or pick_device()
    net = load_checkpoint(model_path, device)
    rows, mask_f1s = [], []
    for seed in seeds:
        plate = make_plate(seed, size)
        run = run_plate(net, plate, device=device)
        mask_f1s.append(f1_score(run.mask, plate.mask))
        rows += [{"seed": seed, **row} for row in score_plate(plate, run)]
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return rows, summarise(rows, mask_f1s)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on held-out synthetic plates.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--count", type=int, default=len(TEST_SEEDS),
                        help=f"how many test plates, 1 to {len(TEST_SEEDS)} (default: all)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "results.csv")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if not 1 <= args.count <= len(TEST_SEEDS):
        parser.error(f"--count must be between 1 and {len(TEST_SEEDS)} (the test set has {len(TEST_SEEDS)} plates)")
    if not args.model.is_file():
        parser.error(f"no model at {args.model}: train one with `uv run train` or pass --model")
    seeds = TEST_SEEDS[:args.count]
    rows, summary = evaluate_model(args.model, seeds, out=args.out, device=args.device)
    plants = sum(r["has_root"] for r in rows)
    print(f"{len(seeds)} test plates, {len(rows)} plants, {plants} with a root")
    print(f"root mask F1 (mean per plate)     {summary['mask_f1']:.3f}")
    print(f"tips found within 2 mm            {summary['tip_recall']:.1%}")
    print(f"tips found on plants without root {summary['false_tips']}")
    print(f"tip error median / p90 (mm)       {summary['tip_error_median_mm']:.2f} / {summary['tip_error_p90_mm']:.2f}")
    print(f"drop error median / p90 (mm)      {summary['drop_error_median_mm']:.2f} / {summary['drop_error_p90_mm']:.2f}")
    print(f"rows written to {args.out}")


if __name__ == "__main__":
    main()
