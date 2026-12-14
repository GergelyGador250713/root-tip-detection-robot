import numpy as np
import pytest

from root_tip_robot.gantry import DT, HIGH, HOME, Gantry

MID = np.array([0.0, 0.0, 0.20])


def run(gantry, voltage, seconds):
    for _ in range(round(seconds / DT)):
        state = gantry.step(voltage)
    return state


def test_starts_at_home_at_rest():
    gantry = Gantry()
    assert np.array_equal(gantry.state.position, HOME) and not gantry.state.velocity.any()


def test_top_speed_x():
    state = run(Gantry(MID), [24, 0, 1.5], 0.5)
    assert state.velocity[0] == pytest.approx(0.50, rel=0.05)


def test_x_and_y_are_symmetric():
    forward = run(Gantry(MID), [24, 0, 1.5], 0.3).velocity[0]
    backward = run(Gantry(MID), [-24, 0, 1.5], 0.3).velocity[0]
    assert backward == pytest.approx(-forward)


def test_stiction_holds_x_below_dead_band():
    state = run(Gantry(), [0.6, 0, 1.5], 1.0)
    assert state.position[0] == HOME[0]


def test_x_moves_above_dead_band():
    state = run(Gantry(), [0.8, 0, 1.5], 1.0)
    assert state.position[0] > HOME[0]


@pytest.mark.parametrize("v", [0.9, 1.5, 2.1])
def test_z_holds_between_0_9_and_2_1_volts(v):
    assert run(Gantry(), [0, 0, v], 1.0).position[2] == HOME[2]


def test_z_sinks_at_zero_volts():
    gantry = Gantry()
    z1 = run(gantry, [0, 0, 0], 1.0).position[2]
    z3 = run(gantry, [0, 0, 0], 2.0).position[2]
    assert (z1 - z3) / 2.0 == pytest.approx(0.0067, rel=0.15)


def test_z_down_faster_than_up():
    up = run(Gantry(MID), [0, 0, 24], 0.2).velocity[2]
    down = run(Gantry(MID), [0, 0, -24], 0.2).velocity[2]
    assert abs(down) > up and up == pytest.approx(0.14, rel=0.05)


def test_axis_stops_at_limit():
    state = run(Gantry(), [24, 0, 1.5], 3.0)
    assert state.position[0] == pytest.approx(HIGH[0]) and state.velocity[0] == 0


def test_voltage_is_clipped():
    at_100 = run(Gantry(MID), [100, 0, 1.5], 0.3)
    at_24 = run(Gantry(MID), [24, 0, 1.5], 0.3)
    assert np.allclose(at_100.position, at_24.position)


def test_reset_moves_back_and_stops():
    gantry = Gantry()
    run(gantry, [24, 24, 24], 0.2)
    state = gantry.reset(MID)
    assert np.array_equal(state.position, MID) and not state.velocity.any()
