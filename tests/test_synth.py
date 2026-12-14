import math
import time

import numpy as np
import pytest
from skimage.measure import label, regionprops

from root_tip_robot.synth import COLUMN_HALF_WIDTH, PLANT_X, load_plate, make_plate, save_plate


def column_slice(index, size):
    return slice(int((PLANT_X[index] - COLUMN_HALF_WIDTH) * size), int((PLANT_X[index] + COLUMN_HALF_WIDTH) * size))


def column_of(x, size):
    return min(range(5), key=lambda i: abs(PLANT_X[i] * size - x))


def test_same_seed_same_plate():
    a, b = make_plate(3, 256), make_plate(3, 256)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask) and a.plants == b.plants


def test_different_seeds_differ():
    assert not np.array_equal(make_plate(3, 256).image, make_plate(4, 256).image)


def test_shapes_and_scale():
    p = make_plate(0, 256)
    assert p.image.shape == p.mask.shape == (256, 256)
    assert p.image.dtype == np.uint8 and p.mask.dtype == bool
    assert len(p.plants) == 5 and [pl.index for pl in p.plants] == [0, 1, 2, 3, 4]
    assert p.mm_per_px == pytest.approx(120.0 / 256)


def test_tip_is_lowest_mask_pixel_of_its_column():
    for seed in range(20):
        p = make_plate(seed, 256)
        for plant in p.plants:
            rows = np.nonzero(p.mask[:, column_slice(plant.index, 256)].any(axis=1))[0]
            if plant.tip_px is None:
                assert rows.size == 0 and plant.length_px == 0.0
            else:
                assert p.mask[plant.tip_px] and plant.tip_px[0] == rows.max()


def test_plants_stay_in_their_columns():
    for seed in range(20):
        for region in regionprops(label(make_plate(seed, 256).mask, connectivity=2)):
            cols = region.coords[:, 1]
            assert column_of(cols.min(), 256) == column_of(cols.max(), 256)


def test_about_ten_percent_without_root():
    plants = [pl for s in range(200) for pl in make_plate(s, 128).plants]
    assert 0.05 <= sum(pl.tip_px is None for pl in plants) / len(plants) <= 0.15


def test_roots_brighter_than_agar():
    p = make_plate(0, 256)
    assert p.image[p.mask].mean() > p.image[~p.mask].mean() + 20


def test_seed_pixels_not_in_mask():
    p = make_plate(0, 256)
    for plant in p.plants:
        assert not p.mask[plant.seed_px]


def test_root_at_least_as_long_as_seed_to_tip():
    for plant in make_plate(1, 256).plants:
        if plant.tip_px:
            assert plant.length_px >= math.dist(plant.seed_px, plant.tip_px) - 2


def test_save_and_load_round_trip(tmp_path):
    p = make_plate(5, 128)
    save_plate(p, tmp_path, "p")
    q = load_plate(tmp_path, "p")
    assert np.array_equal(p.image, q.image) and np.array_equal(p.mask, q.mask)
    assert p.plants == q.plants and p.mm_per_px == q.mm_per_px


def test_full_size_plate_is_fast():
    start = time.perf_counter()
    make_plate(0)
    assert time.perf_counter() - start < 2.0
