import math

import numpy as np
import pytest
from skimage.draw import line

from root_tip_robot.synth import make_plate
from root_tip_robot.tips import find_tips

COL = 26  # the middle of plant column 0 on a 256 px mask


def blank():
    return np.zeros((256, 256), bool)


def draw(mask, r0, c0, r1, c1):
    rr, cc = line(r0, c0, r1, c1)
    mask[rr, cc] = True
    return mask


def test_straight_root():
    tip = find_tips(draw(blank(), 40, COL, 140, COL))[0]
    assert tip.plant == 0 and tip.tip_px == (140, COL) and tip.length_px == pytest.approx(100, abs=1)


def test_lateral_does_not_win():
    mask = draw(draw(blank(), 40, COL, 160, COL), 80, COL, 120, COL + 20)
    assert find_tips(mask)[0].tip_px[0] == 160


def test_small_gap_is_bridged():
    mask = draw(draw(blank(), 40, COL, 100, COL), 110, COL, 160, COL)
    assert find_tips(mask)[0].tip_px[0] == 160


def test_large_gap_is_not_bridged():
    mask = draw(draw(blank(), 40, COL, 100, COL), 140, COL, 200, COL)
    assert find_tips(mask)[0].tip_px[0] == 100


def test_empty_column_has_no_tip():
    tips = find_tips(blank())
    assert len(tips) == 5 and all(t.tip_px is None and t.length_px == 0.0 for t in tips)
    assert [t.plant for t in tips] == [0, 1, 2, 3, 4]


def test_speck_is_ignored():
    mask = blank()
    mask[100:103, 128:131] = True
    assert find_tips(mask)[2].tip_px is None


def test_true_masks_give_true_tips():
    for seed in range(30):
        plate = make_plate(seed, 512)
        for plant, tip in zip(plate.plants, find_tips(plate.mask)):
            if plant.tip_px is None:
                assert tip.tip_px is None
            else:
                assert math.dist(plant.tip_px, tip.tip_px) <= 3, (seed, plant.index)


def test_false_piece_above_root_is_ignored():
    mask = draw(draw(blank(), 30, COL, 50, COL), 80, COL, 200, COL)  # a 20 px piece 30 px above the root
    assert find_tips(mask)[0].tip_px == (200, COL)


def test_false_piece_below_tip_is_ignored():
    mask = draw(blank(), 40, COL, 160, COL)
    mask[200:205, COL - 2:COL + 3] = True  # a 25 px blob 40 px below the tip
    assert find_tips(mask)[0].tip_px == (160, COL)
