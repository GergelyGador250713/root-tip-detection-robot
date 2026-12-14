import numpy as np
import pytest

from root_tip_robot.gantry import DT, HIGH, HOME, LOW, Gantry
from root_tip_robot.pid import DEFAULT_GAINS, PIDController, move_to, pid_update


def test_voltage_clipped():
    v, _ = pid_update(np.array([1.0, -1.0, 1.0]), np.zeros(3), np.zeros(3), DEFAULT_GAINS)
    assert np.all(np.abs(v) <= 24.0)


def test_integral_only_near_goal():
    _, integral = pid_update(np.array([0.1, 0.0001, 0.0]), np.zeros(3), np.zeros(3), DEFAULT_GAINS)
    assert integral[0] == 0.0 and integral[1] != 0.0


def test_feed_forward_on_z_at_goal():
    v, _ = pid_update(np.zeros(3), np.zeros(3), np.zeros(3), DEFAULT_GAINS)
    assert v[2] == pytest.approx(DEFAULT_GAINS.feed_forward[2]) and v[0] == 0.0


def test_controller_pushes_towards_goal():
    v = PIDController().act(HOME, np.zeros(3), HOME + np.array([0.01, -0.01, 0.0]))
    assert v[0] > 0 and v[1] < 0


def test_reaches_random_goals():
    rng = np.random.default_rng(0)
    goals = rng.uniform(LOW + 0.01, HIGH - 0.01, size=(50, 3))
    gantry, controller = Gantry(), PIDController()
    results = [move_to(gantry, controller, goal) for goal in goals]  # each starts where the last ended
    assert all(r.reached for r in results)
    assert np.median([r.time for r in results]) < 2.0
    assert max(np.linalg.norm(r.position - g) for r, g in zip(results, goals)) < 0.0005


def test_move_to_records_the_path():
    gantry = Gantry()
    goal = HOME + np.array([-0.05, -0.05, -0.05])
    result = move_to(gantry, PIDController(), goal)
    assert result.path.shape[1] == 3 and np.allclose(result.path[0], HOME)
    assert np.allclose(result.path[-1], result.position) and np.allclose(result.position, gantry.state.position)


def test_move_to_unreachable_times_out():
    goal = np.array([HIGH[0] + 0.05, 0.0, 0.2])
    result = move_to(Gantry(), PIDController(), goal, timeout=2.0)
    assert not result.reached and result.time == pytest.approx(2.0, abs=DT)
