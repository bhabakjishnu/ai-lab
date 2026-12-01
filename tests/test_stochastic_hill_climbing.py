"""Unit tests for Question 40: Stochastic (First-Choice) Hill Climbing."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_stochastic_hill_climbing import main as stochastic_hc_cli_main
from src.stochastic_hill_climbing import (
    DEFAULT_MAX_FAILS,
    DEFAULT_RANDOM_SEED,
    SAMPLE_OUTPUT,
    TerminationReason,
    compare_stochastic_vs_steepest,
    format_ascii_climb_plot,
    format_climb_trace,
    format_comparison_table,
    format_sample_output,
    generate_random_neighbor,
    get_theoretical_foundations,
    get_viva_qa_reference,
    objective_function,
    plot_stochastic_hill_climbing,
    steepest_ascent_hill_climbing,
    stochastic_hill_climbing,
)


class TestStochasticHillClimbing(unittest.TestCase):
    """Comprehensive tests for Question 40 Stochastic Hill Climbing."""

    def test_objective_function_and_validation(self) -> None:
        self.assertEqual(objective_function(0.0), 0.0)
        self.assertAlmostEqual(objective_function(math.pi / 2), math.pi / 2, places=10)
        self.assertAlmostEqual(objective_function(7.97), 7.97 * math.sin(7.97), places=10)

        for bad_x in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_x=bad_x), self.assertRaises(ValueError):
                objective_function(bad_x)

    def test_generate_random_neighbor_respects_radius_bounds_and_seed(self) -> None:
        rng1 = random.Random(123)
        rng2 = random.Random(123)
        neighbor1 = generate_random_neighbor(5.0, step_radius=0.5, bounds=(0.0, 10.0), rng=rng1)
        neighbor2 = generate_random_neighbor(5.0, step_radius=0.5, bounds=(0.0, 10.0), rng=rng2)
        self.assertEqual(neighbor1, neighbor2)
        self.assertGreaterEqual(neighbor1, 4.5)
        self.assertLessEqual(neighbor1, 5.5)

        for idx in range(50):
            clamped = generate_random_neighbor(
                0.1, step_radius=0.5, bounds=(0.0, 10.0), rng=random.Random(idx)
            )
            self.assertGreaterEqual(clamped, 0.0)
            self.assertLessEqual(clamped, 0.6)

    def test_syllabus_sample_reaches_peak_near_7_97(self) -> None:
        result = stochastic_hill_climbing(
            max_fails=DEFAULT_MAX_FAILS,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertEqual(format_sample_output(result), SAMPLE_OUTPUT)
        self.assertAlmostEqual(result.best_x, 7.97439, places=4)
        self.assertGreater(result.best_fx, 7.91)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_FAILS_REACHED)
        self.assertEqual(result.consecutive_fails_at_stop, DEFAULT_MAX_FAILS)

    def test_lazy_single_neighbor_evaluation_and_monotonic_improvement(self) -> None:
        eval_calls = 0

        def tracked_objective(x: float) -> float:
            nonlocal eval_calls
            eval_calls += 1
            return objective_function(x)

        result = stochastic_hill_climbing(
            start_x=6.0,
            step_radius=0.5,
            max_fails=50,
            max_iterations=500,
            seed=7,
            objective_fn=tracked_objective,
        )
        # Constraint check: exactly 1 initial evaluation + 1 evaluation per iteration.
        self.assertEqual(eval_calls, 1 + result.iterations)
        self.assertEqual(result.function_evaluations, eval_calls)
        self.assertEqual(len(result.history), result.accepted_moves + 1)

        values = [fx for _, fx in result.history]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))
        self.assertTrue(all(step.improvement > 0 for step in result.steps))

    def test_max_fails_stops_immediately_on_plateau(self) -> None:
        result = stochastic_hill_climbing(
            start_x=5.0,
            step_radius=0.5,
            max_fails=25,
            max_iterations=1000,
            objective_fn=lambda _: 42.0,
            seed=1,
        )
        self.assertEqual(result.accepted_moves, 0)
        self.assertEqual(result.iterations, 25)
        self.assertEqual(result.total_fails, 25)
        self.assertEqual(result.consecutive_fails_at_stop, 25)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_FAILS_REACHED)
        self.assertEqual(result.best_x, 5.0)
        self.assertEqual(result.best_fx, 42.0)

    def test_max_iterations_cap_prevents_exceeding_budget(self) -> None:
        result = stochastic_hill_climbing(
            start_x=0.0,
            step_radius=0.5,
            max_fails=100,
            max_iterations=15,
            bounds=None,
            objective_fn=lambda x: x,
            seed=42,
        )
        self.assertEqual(result.iterations, 15)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        self.assertEqual(result.function_evaluations, 16)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(step_radius=0.0)
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(step_radius=-0.2)
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(max_fails=0)
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(max_iterations=0)
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(max_fails=True)
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(bounds=(5.0, 5.0))
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(start_x=12.0, bounds=(0.0, 10.0))
        with self.assertRaises(ValueError):
            stochastic_hill_climbing(start_x=float("nan"))
        with self.assertRaises(ValueError):
            steepest_ascent_hill_climbing(num_neighbors=1)

    def test_steepest_ascent_and_comparison_benchmark(self) -> None:
        steepest = steepest_ascent_hill_climbing(
            start_x=6.0, step_radius=0.5, num_neighbors=20
        )
        self.assertAlmostEqual(steepest.best_x, 7.975, delta=0.05)
        self.assertGreater(steepest.best_fx, 7.9)

        comparison = compare_stochastic_vs_steepest(
            trials=10, steepest_neighbors=100, seed=29
        )
        self.assertEqual(comparison.stochastic.trials, 10)
        self.assertEqual(comparison.steepest_ascent.trials, 10)
        self.assertGreater(comparison.evaluation_ratio, 1.0)
        table = format_comparison_table(comparison)
        self.assertIn("STOCHASTIC VS. STEEPEST ASCENT BENCHMARK", table)
        self.assertIn("Evaluation Ratio", table)

    def test_formatting_plotting_and_reference_outputs(self) -> None:
        result = stochastic_hill_climbing(max_fails=20, seed=DEFAULT_RANDOM_SEED)
        trace = format_climb_trace(result)
        self.assertIn("STOCHASTIC HILL CLIMBING", trace)
        self.assertIn("Peak Found", trace)

        ascii_plot = format_ascii_climb_plot(result)
        self.assertIn("ASCII Climb Trajectory", ascii_plot)
        self.assertIn("P", ascii_plot)

        self.assertIn("First-Choice Hill Climbing", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "stochastic_hc.png"
            saved = plot_stochastic_hill_climbing(result, save_path=plot_path, show=False)
            self.assertEqual(saved, plot_path)
            self.assertTrue(plot_path.exists())

    def test_cli_modes(self) -> None:
        out: list[str] = []
        with patch("builtins.print", side_effect=out.append):
            rc = stochastic_hc_cli_main(["--sample"])
        self.assertEqual(rc, 0)
        self.assertEqual(out[0], SAMPLE_OUTPUT)

        out = []
        with patch("builtins.print", side_effect=out.append):
            rc = stochastic_hc_cli_main(["--start", "6.0", "--max-fails", "30", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out[0])
        self.assertEqual(payload["max_fails"], 30)
        self.assertIn("best_x", payload)


if __name__ == "__main__":
    unittest.main()
