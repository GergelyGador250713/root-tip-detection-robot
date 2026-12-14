"""Synthetic plates: square agar plates with five seedlings, their root masks and true root tips.

A plate is fully determined by an integer seed, so the training, validation and test sets are
just ranges of seeds. Every size draws the same plate layout: lengths are given at 1024 px and
scaled. Each seedling grows one primary root downwards with a few lateral roots; its tip, the
lowest point of the root, is recorded, which is what the robot has to reach. About one seedling
in ten has no root. Seeds, shoots, droplets and the dish rim are drawn on the image only, so the
mask holds roots alone.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, zoom

from root_tip_robot import PROJECT_ROOT

IMAGE_SIZE = 1024  # px, the side of a plate image
PLATE_MM = 120.0  # mm, the side of the square dish
SEED_ROW = 0.15  # seeds sit on this row (fraction of the height)
PLANT_X = (0.1, 0.3, 0.5, 0.7, 0.9)  # nominal seed columns (fraction of the width)
COLUMN_HALF_WIDTH = 0.1  # each plant stays within PLANT_X ± this (fraction of the width)
NO_ROOT = 0.1  # share of seeds that didn't germinate

TRAIN_SEEDS = range(0, 10_000)
VAL_SEEDS = range(10_000, 10_200)
TEST_SEEDS = range(20_000, 20_050)


@dataclass
class Plant:
    index: int  # 0-4, left to right
    seed_px: tuple[int, int]  # (row, col) of the seed's centre
    tip_px: tuple[int, int] | None  # (row, col) of the root tip, None without a root
    length_px: float  # primary root length from the seed centre, 0.0 without a root


@dataclass
class Plate:
    image: np.ndarray  # uint8 (H, W)
    mask: np.ndarray  # bool (H, W), roots only
    plants: list[Plant]  # five, left to right
    mm_per_px: float


def _background(rng, size):
    """Agar: a grey level, a smooth light gradient, slow blotches and a darker rim."""
    rows, cols = np.mgrid[0:size, 0:size] / size
    angle = rng.uniform(0, 2 * math.pi)
    gradient = rng.uniform(5, 15) * ((rows - 0.5) * math.sin(angle) + (cols - 0.5) * math.cos(angle))
    blotches = zoom(rng.normal(0, 4, (6, 6)), size / 6, order=3)[:size, :size]
    edge = np.minimum.reduce([rows, cols, 1 - rows, 1 - cols])
    rim = np.clip(edge / 0.03, 0, 1) ** 0.5  # 0 at the border, 1 from 3 % inwards
    return rng.uniform(90, 140) + gradient + blotches - (1 - rim) * 50


def _walk(rng, start, heading, length, bounds, step, bottom, curl=0.015, gravity=0.03):
    """A smooth downward path: a list of (row, col) points.

    The heading wanders (curl) and is pulled back towards straight down (gravity), and it stays
    within 60° of down, so every step goes down and the last point is the lowest. bounds are the
    columns the path may not leave; near them it steers back towards the middle."""
    points, (row, col), turn = [start], start, 0.0
    for _ in range(max(1, int(length / step))):
        turn = 0.9 * turn + rng.normal(0, curl)
        heading += turn + gravity * (math.pi / 2 - heading)
        if col < bounds[0] + 4 * step:
            heading += 0.3 * (math.pi / 2 - 0.5 - heading) if heading > math.pi / 2 - 0.5 else 0.0
        elif col > bounds[1] - 4 * step:
            heading += 0.3 * (math.pi / 2 + 0.5 - heading) if heading < math.pi / 2 + 0.5 else 0.0
        heading = float(np.clip(heading, math.pi / 6, 5 * math.pi / 6))
        row, col = row + step * math.sin(heading), float(np.clip(col + step * math.cos(heading), *bounds))
        if row >= bottom:
            break
        points.append((row, col))
    return points


def _draw_root(draw, points, width_start, width_end):
    """Draw a path as a line that thins from width_start to width_end (px)."""
    n = len(points) - 1
    for i in range(n):
        width = width_start + (width_end - width_start) * i / max(n, 1)
        (r0, c0), (r1, c1) = points[i], points[i + 1]
        draw.line([(c0, r0), (c1, r1)], fill=255, width=max(1, round(width)))


def _plant(rng, index, size, scale):
    """One seedling: its seed, root layer (uint8, 0/255), primary path and lateral paths."""
    seed = (SEED_ROW * size + rng.normal(0, 0.005) * size, (PLANT_X[index] + rng.uniform(-0.02, 0.02)) * size)
    lo = (PLANT_X[index] - COLUMN_HALF_WIDTH + 0.02) * size
    hi = (PLANT_X[index] + COLUMN_HALF_WIDTH - 0.02) * size
    layer = Image.new("L", (size, size), 0)
    if rng.random() < NO_ROOT:
        return seed, np.zeros((size, size), bool), None, []
    draw = ImageDraw.Draw(layer)
    step = max(1.0, 2 * scale)
    width = rng.uniform(2, 5) * scale
    primary = _walk(rng, seed, math.pi / 2, rng.uniform(100, 800) * scale, (lo, hi), step, 0.96 * size)
    _draw_root(draw, primary, width, 1)
    tip_row = primary[-1][0]
    laterals = []
    for _ in range(rng.integers(0, 7)):
        at = int(rng.uniform(0.1, 0.8) * (len(primary) - 1))
        side = rng.choice([-1, 1])
        heading = math.pi / 2 - side * math.radians(rng.uniform(30, 70))
        length = rng.uniform(0.1, 0.4) * (len(primary) - 1) * step
        path = _walk(rng, primary[at], heading, length, (lo, hi), step, tip_row - 3 * step, gravity=0.01)
        if len(path) > 2:
            lateral_width = max(1.0, rng.uniform(0.4, 0.7) * width * (1 - at / len(primary)))
            _draw_root(draw, path, lateral_width, 1)
            laterals.append(path)
    return seed, np.asarray(layer) > 0, primary, laterals


def make_plate(seed: int, size: int = IMAGE_SIZE) -> Plate:
    """The plate drawn by `seed`, at `size` × `size` pixels."""
    rng = np.random.default_rng(seed)
    scale = size / IMAGE_SIZE
    image = _background(rng, size)
    mask = np.zeros((size, size), bool)
    seeds_layer = Image.new("L", (size, size), 0)
    shoots_layer = Image.new("L", (size, size), 0)
    seeds_draw, shoots_draw = ImageDraw.Draw(seeds_layer), ImageDraw.Draw(shoots_layer)
    plants = []
    for index in range(5):
        seed, roots, primary, _ = _plant(rng, index, size, scale)
        ry, rx = max(1.0, 6 * scale), max(1.0, 4 * scale)
        seeds_draw.ellipse([seed[1] - rx, seed[0] - ry, seed[1] + rx, seed[0] + ry], fill=255)
        if rng.random() < 0.6:  # a short shoot above the seed
            top = (seed[0] - rng.uniform(15, 60) * scale, seed[1] + rng.uniform(-15, 15) * scale)
            shoots_draw.line([(seed[1], seed[0]), (top[1], top[0])], fill=255, width=max(1, round(4 * scale)))
        seed_px = (int(round(seed[0])), int(round(seed[1])))
        if primary is None:
            plants.append(Plant(index, seed_px, None, 0.0))
            continue
        mask |= roots
        length = float(sum(math.dist(a, b) for a, b in zip(primary[:-1], primary[1:])))
        plants.append(Plant(index, seed_px, None, length))
    seeds = np.asarray(seeds_layer) > 0
    mask &= ~seeds  # the seed covers the top of its root
    for plant in plants:
        if plant.length_px > 0:
            column = mask[:, int((PLANT_X[plant.index] - COLUMN_HALF_WIDTH) * size):
                          int((PLANT_X[plant.index] + COLUMN_HALF_WIDTH) * size)]
            rows, cols = np.nonzero(column)
            lowest = rows == rows.max()
            col = int(cols[lowest][lowest.sum() // 2])  # the middle of the lowest row
            plant.tip_px = (int(rows.max()), col + int((PLANT_X[plant.index] - COLUMN_HALF_WIDTH) * size))
    # Roots, seeds and shoots are brighter than the agar; droplets show as faint rings.
    texture = gaussian_filter(rng.normal(0, 1, (size, size)), max(1.0, 3 * scale))
    image += mask * rng.uniform(45, 100) * (1 + 0.1 * texture)
    image += seeds * rng.uniform(50, 90) + (np.asarray(shoots_layer) > 0) * rng.uniform(40, 80)
    rings = Image.new("L", (size, size), 0)
    rings_draw = ImageDraw.Draw(rings)
    for _ in range(rng.integers(2, 8)):
        r, c, radius = rng.uniform(0.2, 0.95) * size, rng.uniform(0.05, 0.95) * size, rng.uniform(3, 15) * scale
        rings_draw.ellipse([c - radius, r - radius, c + radius, r + radius], outline=255)
    image += (np.asarray(rings) > 0) * rng.uniform(5, 15)
    image = gaussian_filter(image, rng.uniform(0, 1) * max(scale, 0.5))
    image += rng.normal(0, rng.uniform(2, 5), (size, size))
    return Plate(np.clip(image, 0, 255).astype(np.uint8), mask, plants, PLATE_MM / size)


def save_plate(plate: Plate, folder: Path, name: str) -> None:
    """Write name.png (the image), name_mask.png (0/255) and name.json (plants and scale)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate.image).save(folder / f"{name}.png")
    Image.fromarray(plate.mask.astype(np.uint8) * 255).save(folder / f"{name}_mask.png")
    record = {"mm_per_px": plate.mm_per_px, "plants": [asdict(p) for p in plate.plants]}
    (folder / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


def load_plate(folder: Path, name: str) -> Plate:
    """The plate written by save_plate."""
    folder = Path(folder)
    record = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    plants = [Plant(p["index"], tuple(p["seed_px"]), tuple(p["tip_px"]) if p["tip_px"] else None, p["length_px"])
              for p in record["plants"]]
    image = np.asarray(Image.open(folder / f"{name}.png"))
    mask = np.asarray(Image.open(folder / f"{name}_mask.png")) > 0
    return Plate(image, mask, plants, record["mm_per_px"])


def main():
    parser = argparse.ArgumentParser(description="Draw synthetic plates and save them as PNG and JSON.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "plates")
    args = parser.parse_args()
    seeds = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "test": TEST_SEEDS}[args.split][:args.count]
    for seed in seeds:
        save_plate(make_plate(seed, args.size), args.out, f"plate_{seed:05d}")
    print(f"{len(seeds)} plates written to {args.out}")


if __name__ == "__main__":
    main()
