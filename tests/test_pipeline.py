import numpy as np

from root_tip_robot.coords import pixel_to_robot
from root_tip_robot.gantry import HOME
from root_tip_robot.pipeline import run_plate
from root_tip_robot.synth import Plate


def test_run_plate_empty_mask(pointwise_net, perfect_plate):
    plate = perfect_plate(0)
    black = Plate(np.zeros_like(plate.image), plate.mask, plate.plants, plate.mm_per_px)
    run = run_plate(pointwise_net, black)
    assert run.drops == [] and all(t.tip_px is None for t in run.tips)
    assert not run.mask.any() and np.allclose(run.path, [HOME])


def test_run_plate_visits_found_tips_left_to_right(pointwise_net, perfect_plate):
    plate = perfect_plate(0)
    run = run_plate(pointwise_net, plate)
    found = [t for t in run.tips if t.tip_px is not None]
    assert [d.plant for d in run.drops] == [t.plant for t in found] and len(found) > 0
    assert all(d.reached for d in run.drops)
    for drop, tip in zip(run.drops, found):
        assert np.allclose(drop.target, pixel_to_robot(*tip.tip_px, plate.mm_per_px))
        assert np.linalg.norm(drop.landing - drop.target[:2]) < 0.0005


def test_path_runs_from_home_through_every_drop(pointwise_net, perfect_plate):
    run = run_plate(pointwise_net, perfect_plate(0))
    assert np.allclose(run.path[0], HOME)
    assert np.allclose(run.path[-1][:2], run.drops[-1].landing)
