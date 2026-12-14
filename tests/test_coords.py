import numpy as np
import pytest

from root_tip_robot.coords import DROP_Z, pixel_to_robot, robot_to_pixel
from root_tip_robot.gantry import HIGH, LOW

MM_PER_PX = 120.0 / 1024


def test_pixel_robot_round_trip():
    xyz = pixel_to_robot(100.0, 300.0, MM_PER_PX)
    assert robot_to_pixel(xyz[0], xyz[1], MM_PER_PX) == pytest.approx((100.0, 300.0))


def test_top_left_is_origin():
    assert pixel_to_robot(0, 0, MM_PER_PX) == pytest.approx([0.0, 0.0, DROP_Z])


def test_columns_go_along_x_and_rows_along_y():
    xyz = pixel_to_robot(1024, 512, MM_PER_PX)
    assert xyz[0] == pytest.approx(0.060) and xyz[1] == pytest.approx(0.120)


def test_plate_corners_inside_envelope():
    for row, col in [(0, 0), (0, 1023), (1023, 0), (1023, 1023)]:
        xyz = pixel_to_robot(row, col, MM_PER_PX)
        assert np.all(xyz >= LOW) and np.all(xyz <= HIGH)
