"""PID control of the gantry: one PID per axis.

- Proportional: Kp × error (V per m).
- Derivative on the measured speed, -Kd × velocity: no noisy finite difference, and no
  voltage kick when the goal changes.
- Integral only near the goal (conditional integration), clamped so that it adds at most
  integral_limit volts: it pushes the last fraction of a millimetre past static friction
  without winding up during long moves.
- Feed-forward on z: the voltage that holds z against gravity.

move_to drives the pipette to a goal and reports when it is there: within `tolerance` and
slower than `max_speed`, or when the timeout runs out.
"""

from dataclasses import dataclass

import numpy as np

from root_tip_robot.gantry import DT, V_MAX, Gantry


@dataclass(frozen=True)
class Gains:
    kp: tuple[float, float, float]  # V/m
    ki: tuple[float, float, float]  # V/(m·s)
    kd: tuple[float, float, float]  # V/(m/s)
    feed_forward: tuple[float, float, float]  # V
    integral_band: tuple[float, float, float]  # m, integrate only closer than this
    integral_limit: tuple[float, float, float]  # V, the most the integral may add


# Chosen from six gain sets, each driven to the same 300 random goals: all six reached every goal,
# and this one had the smallest 90th-percentile error (0.16 mm) at a median of 0.59 s per move.
DEFAULT_GAINS = Gains(kp=(2500.0, 2500.0, 6000.0), ki=(1500.0, 1500.0, 3000.0), kd=(60.0, 60.0, 20.0),
                      feed_forward=(0.0, 0.0, 1.5), integral_band=(0.005, 0.005, 0.005),
                      integral_limit=(3.0, 3.0, 3.0))


def pid_update(error, velocity, integral, gains: Gains, dt: float = DT):
    """One control step for the three axes: returns (voltage, new integral)."""
    kp, ki, kd = (np.asarray(g, float) for g in (gains.kp, gains.ki, gains.kd))
    near = np.abs(error) < np.asarray(gains.integral_band)
    integral = np.where(near, integral + error * dt, integral)
    bound = np.asarray(gains.integral_limit) / np.where(ki > 0, ki, np.inf)
    integral = np.clip(integral, -bound, bound)
    voltage = np.asarray(gains.feed_forward) + kp * error + ki * integral - kd * velocity
    return np.clip(voltage, -V_MAX, V_MAX), integral


class PIDController:
    def __init__(self, gains: Gains = DEFAULT_GAINS):
        self.gains = gains
        self.reset()

    def reset(self):
        self.integral = np.zeros(3)

    def act(self, position, velocity, goal) -> np.ndarray:
        """The motor voltages (x, y, z) for the current state and goal."""
        error = np.asarray(goal, float) - np.asarray(position, float)
        voltage, self.integral = pid_update(error, np.asarray(velocity, float), self.integral, self.gains)
        return voltage


@dataclass
class MoveResult:
    reached: bool  # True when the pipette settled at the goal before the timeout
    time: float  # s, until it settled (or the timeout)
    position: np.ndarray  # (3,) m, where it ended
    path: np.ndarray  # (n, 3) m, every position from the start to the end


def move_to(gantry: Gantry, controller: PIDController, goal, tolerance: float = 0.0005,
            max_speed: float = 0.002, timeout: float = 10.0) -> MoveResult:
    """Drive the pipette from where it is to `goal` (m)."""
    goal = np.asarray(goal, float)
    controller.reset()
    path = [gantry.state.position.copy()]
    steps = round(timeout / DT)
    for step in range(steps + 1):
        state = gantry.state
        if np.linalg.norm(goal - state.position) < tolerance and np.linalg.norm(state.velocity) < max_speed:
            return MoveResult(True, step * DT, state.position.copy(), np.array(path))
        if step == steps:
            break
        gantry.step(controller.act(state.position, state.velocity, goal))
        path.append(gantry.state.position.copy())
    return MoveResult(False, timeout, gantry.state.position.copy(), np.array(path))
