"""The demo: one held-out synthetic plate, from image to inoculated root tips.

Writes, in the output folder:
- summary.png: the plate, the predicted roots with the true and found tips, and the robot's
  path with its drops;
- demo.gif: the pipette's trip over the plate as seen from above, one frame per 0.1 s.
and prints a table per plant.
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from root_tip_robot import PROJECT_ROOT  # noqa: E402
from root_tip_robot.coords import PLATE_ORIGIN, pixel_to_robot  # noqa: E402
from root_tip_robot.evaluate import score_plate, summarise  # noqa: E402
from root_tip_robot.gantry import DT, HOME  # noqa: E402
from root_tip_robot.model import DEFAULT_MODEL, load_checkpoint, pick_device  # noqa: E402
from root_tip_robot.pipeline import PlateRun, run_plate  # noqa: E402
from root_tip_robot.synth import IMAGE_SIZE, Plate, make_plate  # noqa: E402
from root_tip_robot.train import f1_score  # noqa: E402

# The GIF shows the robot's deck from above: the plate and the pipette's waiting position.
VIEW_X = (PLATE_ORIGIN[0] - 0.005, PLATE_ORIGIN[0] + 0.125)  # m
VIEW_Y = (PLATE_ORIGIN[1] - 0.005, HOME[1] + 0.01)  # m
PX_PER_M = 400 / (VIEW_X[1] - VIEW_X[0])
FRAME_STEPS = 2  # control steps per frame: 0.02 s of robot time, shown for 0.1 s (5 times slower)
TRACK, DROP, PIPETTE, TRUE_TIP, TEXT = (90, 200, 255), (60, 120, 255), (255, 255, 255), (60, 220, 60), (230, 230, 230)


def _canvas_xy(x, y):
    return (x - VIEW_X[0]) * PX_PER_M, (y - VIEW_Y[0]) * PX_PER_M


def _overlay(plate: Plate, mask: np.ndarray) -> np.ndarray:
    """The plate in RGB with the predicted roots in red."""
    rgb = np.repeat(plate.image[:, :, None], 3, axis=2).astype(np.float32)
    rgb[mask] = 0.4 * rgb[mask] + 0.6 * np.array([255, 40, 40])
    return rgb.astype(np.uint8)


def _write_gif(plate: Plate, run: PlateRun, path: Path) -> None:
    width, height = (round(v) for v in _canvas_xy(VIEW_X[1], VIEW_Y[1]))
    background = Image.new("RGB", (width, height), (45, 45, 45))
    corner = _canvas_xy(*pixel_to_robot(0, 0, plate.mm_per_px)[:2])
    side = round(plate.image.shape[0] * plate.mm_per_px / 1000 * PX_PER_M)
    background.paste(Image.fromarray(_overlay(plate, run.mask)).resize((side, side)), tuple(round(v) for v in corner))
    draw = ImageDraw.Draw(background)
    for plant in plate.plants:
        if plant.tip_px:
            x, y = _canvas_xy(*pixel_to_robot(*plant.tip_px, plate.mm_per_px)[:2])
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=TRUE_TIP, width=2)
    drop_steps = np.cumsum([round(drop.time / DT) for drop in run.drops])
    steps = list(range(0, len(run.path), FRAME_STEPS)) + [len(run.path) - 1]
    frames = []
    for step in steps:
        frame = background.copy()
        draw = ImageDraw.Draw(frame)
        track = [_canvas_xy(x, y) for x, y, _ in run.path[:step + 1:2]]
        if len(track) > 1:
            draw.line(track, fill=TRACK, width=2)
        for drop, at in zip(run.drops, drop_steps):
            if at <= step:
                x, y = _canvas_xy(*drop.landing)
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=DROP)
        x, y = _canvas_xy(*run.path[step][:2])
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=PIPETTE, outline=(0, 0, 0))
        draw.text((8, height - 18), f"t = {step * DT:4.2f} s (5x slower)   drops: {int(np.sum(drop_steps <= step))}",
                  fill=TEXT)
        frames.append(frame)
    # One palette for every frame, built from the background plus every drawing colour, so the
    # colours stay exact and each frame only stores what changed.
    source = background.copy()
    ImageDraw.Draw(source).rectangle([0, 0, 9, 49], fill=TRACK)
    for i, colour in enumerate((DROP, PIPETTE, TEXT, (0, 0, 0))):
        ImageDraw.Draw(source).rectangle([10 + 10 * i, 0, 19 + 10 * i, 49], fill=colour)
    palette = source.quantize(colors=128, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [100] * (len(frames) - 1) + [2000]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def _write_summary(plate: Plate, run: PlateRun, summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    extent_mm = plate.image.shape[0] * plate.mm_per_px
    axes[0].imshow(plate.image, cmap="gray", extent=(0, extent_mm, extent_mm, 0))
    axes[0].set_title("Synthetic plate")
    axes[1].imshow(_overlay(plate, run.mask), extent=(0, extent_mm, extent_mm, 0))
    axes[1].set_title(f"Predicted roots (red), mask F1 {summary['mask_f1']:.3f}")
    for plant, tip in zip(plate.plants, run.tips):
        if plant.tip_px:
            axes[1].plot(plant.tip_px[1] * plate.mm_per_px, plant.tip_px[0] * plate.mm_per_px, "o", mfc="none",
                         mec="lime", ms=12, mew=2)
        if tip.tip_px:
            axes[1].plot(tip.tip_px[1] * plate.mm_per_px, tip.tip_px[0] * plate.mm_per_px, "x", color="yellow",
                         ms=9, mew=2)
    ax = axes[2]
    origin = np.array(PLATE_ORIGIN)
    ax.add_patch(plt.Rectangle((0, 0), extent_mm, extent_mm, fill=False, ec="0.5"))
    track = (run.path[:, :2] - origin) * 1000
    ax.plot(track[:, 0], track[:, 1], lw=0.8, color="tab:blue", label="pipette path")
    for plant in plate.plants:
        if plant.tip_px:
            ax.plot(plant.tip_px[1] * plate.mm_per_px, plant.tip_px[0] * plate.mm_per_px, "o", mfc="none",
                    mec="green", ms=12, mew=2)
    landings = np.array([(d.landing - origin) * 1000 for d in run.drops]).reshape(-1, 2)
    ax.plot(landings[:, 0], landings[:, 1], "+", color="tab:red", ms=12, mew=2, label="drops")
    ax.set_xlim(-5, extent_mm + 5)
    ax.set_ylim((HOME[1] - origin[1]) * 1000 + 5, -5)
    ax.set_aspect("equal")
    ax.set_xlabel("robot x from plate corner (mm)")
    ax.set_ylabel("robot y from plate corner (mm)")
    ax.set_title(f"Robot: drop error median {summary['drop_error_median_mm']:.2f} mm")
    ax.legend(loc="lower left")
    for a in axes[:2]:
        a.set_xlabel("mm")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def run_demo(model_path: Path = DEFAULT_MODEL, seed: int = 20_000, out: Path = PROJECT_ROOT / "outputs",
             gif: bool = True, size: int = IMAGE_SIZE, device: str | None = None) -> dict:
    """Run one plate end to end, write summary.png (and demo.gif) to `out`, return rows and summary."""
    device = device or pick_device()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plate = make_plate(seed, size)
    run = run_plate(load_checkpoint(model_path, device), plate, device=device)
    rows = score_plate(plate, run)
    summary = summarise(rows, [f1_score(run.mask, plate.mask)])
    _write_summary(plate, run, summary, out / "summary.png")
    if gif:
        _write_gif(plate, run, out / "demo.gif")
    return {"rows": rows, "summary": summary}


def _fmt(value, spec):
    """value formatted by spec, or a dash of the same width for a missing (NaN) value."""
    if isinstance(value, float) and math.isnan(value):
        return format("-", ">" + spec.split(".")[0])
    return format(value, spec)


def per_plant_table(rows: list[dict]) -> list[str]:
    """The demo's per-plant table: a header line and one line per plant, columns aligned."""
    lines = ["plant  root  found  tip error (mm)  drop error (mm)  settled  time (s)"]
    for r in rows:
        lines.append(f"{r['plant']:>5}  {'yes' if r['has_root'] else 'no':>4}  {'yes' if r['found'] else 'no':>5}"
                     f"  {_fmt(r['tip_error_mm'], '14.2f')}  {_fmt(r['drop_error_mm'], '15.2f')}"
                     f"  {'yes' if r['reached'] else 'no':>7}  {_fmt(r['time_s'], '8.2f')}")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Run the pipeline on one held-out synthetic plate.")
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"no model at {args.model}: train one with `uv run train` or pass --model")
    result = run_demo(args.model, args.seed, args.out, gif=not args.no_gif, device=args.device)
    print(f"plate {args.seed}")
    print("\n".join(per_plant_table(result["rows"])))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
