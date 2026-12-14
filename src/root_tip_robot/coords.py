"""Plate pixels and robot coordinates.

The plate lies flat in the robot's work envelope with its image's top-left corner at
PLATE_ORIGIN. Image columns run along the robot's x axis and rows along its y axis; the
pipette drops from the height DROP_Z.
"""

import numpy as np

PLATE_ORIGIN = (0.0, 0.0)  # m, robot (x, y) of the image's top-left corner
DROP_Z = 0.17  # m, pipette height when it drops


def pixel_to_robot(row: float, col: float, mm_per_px: float) -> np.ndarray:
    """The robot target (x, y, z) in m above image pixel (row, col)."""
    return np.array([PLATE_ORIGIN[0] + col * mm_per_px / 1000, PLATE_ORIGIN[1] + row * mm_per_px / 1000, DROP_Z])


def robot_to_pixel(x: float, y: float, mm_per_px: float) -> tuple[float, float]:
    """The image (row, col) under robot position (x, y)."""
    return (y - PLATE_ORIGIN[1]) * 1000 / mm_per_px, (x - PLATE_ORIGIN[0]) * 1000 / mm_per_px
