from __future__ import annotations

import json
import math
import unittest

import numpy as np

from racing_event.config import CarConfig
from racing_event.physics import CarState, CarStateBatch, cornering_speed, peak_grip, step_car
from tools.record_physics_trace import TRACE_PATH, drive

DT = 1.0 / 30.0


def slide_angle(state: CarState) -> float:
    return math.atan2(state.lateral_velocity, max(state.speed, 1.0))


class PhysicsTests(unittest.TestCase):
    def test_throttle_accelerates_and_brake_reduces_speed(self) -> None:
        config = CarConfig()
        state = CarState(0.0, 0.0, 0.0)
        for _ in range(20):
            state = step_car(state, np.asarray([0.0, 1.0]), config, 1.0 / 30.0)
        self.assertGreater(state.speed, 0.0)
        before_braking = state.speed
        for _ in range(10):
            state = step_car(state, np.asarray([0.0, -1.0]), config, 1.0 / 30.0)
        self.assertLess(state.speed, before_braking)

    def test_steering_rate_is_limited(self) -> None:
        config = CarConfig()
        state = CarState(0.0, 0.0, 0.0)
        next_state = step_car(state, np.asarray([1.0, 0.0]), config, 1.0 / 30.0)
        self.assertLessEqual(abs(next_state.steering_angle), config.steering_rate_rad_s / 30.0 + 1.0e-12)

    def test_same_state_and_action_are_bitwise_repeatable(self) -> None:
        config = CarConfig()
        action = np.asarray([0.25, 0.7])
        left = step_car(CarState(1.0, 2.0, 0.3, speed=4.0), action, config, 1.0 / 30.0)
        right = step_car(CarState(1.0, 2.0, 0.3, speed=4.0), action, config, 1.0 / 30.0)
        self.assertEqual(left.__dict__, right.__dict__)

    def test_longitudinal_braking_reduces_available_lateral_grip(self) -> None:
        config = CarConfig()
        state = CarState(
            0.0,
            0.0,
            0.0,
            speed=50.0,
            steering_angle=config.max_steering_rad,
        )
        coasting = step_car(state, np.asarray([1.0, 0.0]), config, 1.0 / 30.0)
        braking = step_car(state, np.asarray([1.0, -1.0]), config, 1.0 / 30.0)
        self.assertLess(abs(braking.yaw_rate), abs(coasting.yaw_rate))

    def test_full_throttle_in_a_slow_corner_slides_and_countersteer_catches_it(self) -> None:
        config = CarConfig()
        state = CarState(0.0, 0.0, 0.0, speed=15.0)
        for _ in range(45):
            state = step_car(state, [0.4, 1.0], config, DT)
        self.assertGreater(abs(slide_angle(state)), math.radians(15))
        for _ in range(60):
            state = step_car(state, [slide_angle(state) / config.max_steering_rad, 0.3], config, DT)
        self.assertLess(abs(slide_angle(state)), math.radians(2))
        self.assertGreater(state.speed, 10.0)

    def test_sliding_costs_speed(self) -> None:
        config = CarConfig()
        straight = step_car(CarState(0.0, 0.0, 0.0, speed=20.0), [0.0, 0.0], config, DT)
        sliding = step_car(CarState(0.0, 0.0, 0.0, speed=20.0, lateral_velocity=8.0), [0.0, 0.0], config, DT)
        lost = math.hypot(20.0, 8.0) - math.hypot(sliding.speed, sliding.lateral_velocity)
        self.assertGreater(lost, 20.0 - straight.speed)

    def test_a_spin_dies_out(self) -> None:
        state = CarState(0.0, 0.0, 0.0, speed=20.0, lateral_velocity=-15.0, yaw_rate=4.0)
        for _ in range(120):
            state = step_car(state, [0.0, 0.0], CarConfig(), DT)
        self.assertLess(abs(state.yaw_rate) + abs(state.lateral_velocity), 0.01)

    def test_grass_slows_the_car_but_does_not_trap_it(self) -> None:
        config = CarConfig()
        moving = CarState(0.0, 0.0, 0.0, speed=40.0)
        self.assertLess(
            step_car(moving, [0.0, 0.0], config, DT, True).speed, step_car(moving, [0.0, 0.0], config, DT).speed
        )
        state = CarState(0.0, 0.0, 0.0)
        for _ in range(90):
            state = step_car(state, [0.0, 1.0], config, DT, True)
        self.assertGreater(state.speed, 5.0)

    def test_gravity_pulls_the_car_down_a_slope(self) -> None:
        def roll(slope):
            return step_car(CarState(0.0, 0.0, 0.0, speed=20.0), [0.0, 0.0], CarConfig(), 1.0, slope=slope)

        flat, up, down, bank = roll((0.0, 0.0)), roll((0.1, 0.0)), roll((-0.1, 0.0)), roll((0.0, 0.1))
        pull = 9.81 * math.sin(math.atan(0.1))
        self.assertAlmostEqual(flat.speed - up.speed, pull, delta=0.05)
        self.assertAlmostEqual(down.speed - flat.speed, pull, delta=0.05)
        self.assertLess(bank.y, flat.y)

    def test_cornering_speed_uses_exactly_the_available_grip(self) -> None:
        config = CarConfig()
        speed = cornering_speed(config, np.array([0.05, -0.02]))
        np.testing.assert_allclose(speed**2 * [0.05, 0.02], peak_grip(config, speed))
        self.assertAlmostEqual(float(cornering_speed(config, 0.0)), config.max_speed_mps)

    def test_a_batch_moves_each_car_as_if_it_were_alone(self) -> None:
        config = CarConfig()
        cars = [
            CarState(1.0, 2.0, 0.3, speed=24.0, steering_angle=0.2),
            CarState(-3.0, 1.0, -0.4, speed=31.0, steering_angle=-0.15, lateral_velocity=2.0),
        ]
        actions, off_track = np.array([[0.8, 0.9], [-0.6, -0.8]]), np.array([False, True])
        batch = step_car(CarStateBatch(*np.array([car.fields for car in cars]).T), actions, config, DT, off_track)
        alone = [step_car(*single, config, DT, off) for *single, off in zip(cars, actions, off_track)]
        np.testing.assert_array_equal(np.array(batch.fields).T, [car.fields for car in alone])

    def test_recorded_drives_still_match(self) -> None:
        """The browser copy is checked against the same recording."""

        trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
        for recorded in trace["drives"]:
            states = drive(recorded["start"], recorded["segments"], CarConfig(**trace["car"]))
            for actual, expected in zip(states, recorded["states"], strict=True):
                for name, value in expected.items():
                    self.assertAlmostEqual(actual[name], value, places=6, msg=name)

    def test_bad_input_is_rejected(self) -> None:
        state = CarState(0.0, 0.0, 0.0)
        for action, dt in (([0.0, 0.0], 0.0), ([0.0], DT), ([np.nan, 0.0], DT), ([[0.0, 0.0]], DT)):
            with self.subTest(action=action, dt=dt), self.assertRaises(ValueError):
                step_car(state, action, CarConfig(), dt)


if __name__ == "__main__":
    unittest.main()
