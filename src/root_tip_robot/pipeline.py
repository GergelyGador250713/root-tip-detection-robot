"""One plate, end to end: segment the roots, find the tips, and inoculate each tip with the robot.

The pipette starts at HOME and visits the found tips from left to right; at each tip it drops
when the PID controller has settled it there (or the move timed out). A drop lands where the
pipette is at that moment.
"""

from dataclasses import dataclass

import numpy as np

from root_tip_robot.coords import pixel_to_robot
from root_tip_robot.gantry import HOME, Gantry
from root_tip_robot.infer import predict_mask
from root_tip_robot.pid import PIDController, move_to
from root_tip_robot.synth import Plate
from root_tip_robot.tips import Tip, find_tips


@dataclass
class Drop:
    plant: int
    target: np.ndarray  # (3,) m, the robot position above the found tip
    landing: np.ndarray  # (2,) m, robot (x, y) where the droplet landed
    reached: bool  # the pipette settled at the target before the move's timeout
    time: float  # s, duration of the move to this tip


@dataclass
class PlateRun:
    mask: np.ndarray  # bool, the predicted root mask
    tips: list[Tip]  # five, left to right
    drops: list[Drop]  # one per found tip, in the order visited
    path: np.ndarray  # (n, 3) m, the pipette's positions over the whole trip, one per control step


def run_plate(net, plate: Plate, controller: PIDController | None = None, device: str = "cpu") -> PlateRun:
    """Segment `plate` with `net`, find its root tips and drive the pipette to each of them."""
    mask = predict_mask(net, plate.image, device=device)
    tips = find_tips(mask)
    gantry, controller = Gantry(HOME), controller or PIDController()
    path, drops = [gantry.state.position.copy()], []
    for tip in tips:
        if tip.tip_px is None:
            continue
        target = pixel_to_robot(*tip.tip_px, plate.mm_per_px)
        result = move_to(gantry, controller, target)
        path.extend(result.path[1:])
        drops.append(Drop(tip.plant, target, gantry.state.position[:2].copy(), result.reached, result.time))
    return PlateRun(mask, tips, drops, np.array(path))
