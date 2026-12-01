"""Unit tests for Question 39: 2D steepest-descent hill climbing."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from scripts.run_hill_climbing_2d import main as hill_climbing_2d_main
from src.hill_climbing_2d import (
    SAMPLE_OUTPUT,
    SAMPLE_START,
    format_result,
    generate_neighbors,
    sphere_function,
    steepest_descent_hill_climbing,
)


class TestHillClimbing2D(unittest.TestCase):
    """Verify neighbor generation, descent, stopping, and the CLI output."""

    def test_sphere_function_and_orthogonal_neighbors(self) -> None:
        self.assertEqual(sphere_function(3.0, -4.0), 25.0)
        self.assertEqual(
            generate_neighbors((1.0, 2.0), 0.5),
            [(1.0, 2.5), (1.0, 1.5), (0.5, 2.0), (1.5, 2.0)],
        )

    def test_sample_reaches_global_minimum_and_decreases_each_step(self) -> None:
        result = steepest_descent_hill_climbing(start=SAMPLE_START, step_size=0.5)

        self.assertEqual(result.point, (0.0, 0.0))
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.iterations, 40)
        self.assertEqual(len(result.history), result.iterations + 1)
        self.assertEqual(format_result(result), SAMPLE_OUTPUT)
        values = [sphere_function(*point) for point in result.history]
        self.assertTrue(all(next_value < value for value, next_value in zip(values, values[1:])))

    def test_stops_immediately_at_minimum_and_seeded_random_start_repeats(self) -> None:
        minimum = steepest_descent_hill_climbing(start=(0.0, 0.0), step_size=0.5)
        self.assertEqual(minimum.iterations, 0)
        self.assertEqual(minimum.function_evaluations, 5)

        off_grid = steepest_descent_hill_climbing(start=(0.26, 0.1), step_size=0.5)
        self.assertEqual(off_grid.point, (-0.24, 0.1))
        self.assertEqual(
            format_result(off_grid),
            "Minimum found at (-0.24, 0.1), f(x,y) = 0.0676",
        )

        first = steepest_descent_hill_climbing(seed=17)
        second = steepest_descent_hill_climbing(seed=17)
        self.assertEqual(first.start, second.start)
        self.assertEqual(first.point, second.point)

    def test_invalid_steps_and_bounds_raise_value_error(self) -> None:
        for invalid_step in (0.0, -0.5, float("inf")):
            with self.subTest(step=invalid_step), self.assertRaises(ValueError):
                steepest_descent_hill_climbing(start=(1.0, 1.0), step_size=invalid_step)

        with self.assertRaises(ValueError):
            steepest_descent_hill_climbing(start=(1.0, 1.0), bounds=(2.0, -2.0))

    def test_cli_sample_and_json_modes(self) -> None:
        output = []
        with patch("builtins.print", side_effect=output.append):
            hill_climbing_2d_main(["--sample"])
        self.assertEqual(output[0], SAMPLE_OUTPUT)
        self.assertIn("Iterations: 40", output)

        output = []
        with patch("builtins.print", side_effect=output.append):
            hill_climbing_2d_main(["--start", "0", "0", "--json"])
        payload = json.loads(output[0])
        self.assertEqual(payload["point"], [0.0, 0.0])
        self.assertEqual(payload["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
