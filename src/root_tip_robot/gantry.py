"""A three-axis pipetting gantry, simulated in NumPy.

Each axis is driven by a motor voltage (-24 V to +24 V, a new value every 10 ms) and behaves
like a DC motor drive with friction:

- From rest, an axis only starts to move when the voltage exceeds its static dead band
  (static friction). Once moving, only the lower sliding friction holds it back.
- The speed follows a target speed proportional to the voltage beyond the friction, with a
  short lag: about 0.5 m/s at full voltage on x and y, 0.14 m/s up on z.
- Gravity acts on z like a constant -1.5 V: z needs about +1.5 V to hold still, sinks slowly
  at 0 V, and moves down faster than up.
- Each axis stops at the limits of the work envelope.

The numbers are of the same size as those of a lab pipetting robot's simulator, but the model
is written for this project.
"""

from dataclasses import dataclass

import numpy as np

DT = 0.01  # s, one control step
V_MAX = 24.0  # V, motor supply
LOW = np.array([-0.19, -0.17, 0.14])  # m, work envelope
HIGH = np.array([0.26, 0.22, 0.26])
HOME = np.array([0.10, 0.20, 0.25])  # m, where the pipette waits

STATIC_DEAD_BAND = np.array([0.65, 0.52, 0.70])  # V, needed to start moving from rest
SLIDING = STATIC_DEAD_BAND * 2 / 3  # V, lost to friction while moving
GRAVITY = np.array([0.0, 0.0, 1.5])  # V, the voltage that holds z against gravity
# m/s per V beyond friction: 0.5 m/s at +24 V on x and y, 0.14 m/s at +24 V up on z.
SPEED_PER_VOLT = np.array([0.5, 0.5, 0.14]) / (V_MAX - GRAVITY - SLIDING)
TAU = 0.03  # s, lag of the speed behind its target
STILL = 1e-4  # m/s, an axis slower than this is at rest


@dataclass
class GantryState:
    position: np.ndarray  # (3,) m
    velocity: np.ndarray  # (3,) m/s


class Gantry:
    def __init__(self, position=HOME):
        self.reset(position)

    def reset(self, position=HOME) -> GantryState:
        """Put the pipette at `position`, at rest."""
        self.state = GantryState(np.array(position, float), np.zeros(3))
        return self.state

    def step(self, voltage) -> GantryState:
        """Apply the motor voltages (x, y, z) for one control step."""
        position, velocity = self.state.position.copy(), self.state.velocity.copy()
        drive = np.clip(np.asarray(voltage, float), -V_MAX, V_MAX) - GRAVITY
        stuck = (np.abs(velocity) < STILL) & (np.abs(drive) <= STATIC_DEAD_BAND)
        target = SPEED_PER_VOLT * np.sign(drive) * np.maximum(np.abs(drive) - SLIDING, 0.0)
        velocity += (target - velocity) * (1 - np.exp(-DT / TAU))
        velocity[stuck] = 0.0
        position += velocity * DT
        at_limit = (position <= LOW) | (position >= HIGH)
        position = np.clip(position, LOW, HIGH)
        velocity[at_limit] = 0.0
        self.state = GantryState(position, velocity)
        return self.state
