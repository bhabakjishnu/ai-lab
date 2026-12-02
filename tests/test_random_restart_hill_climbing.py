"""Unit tests for Question 41: Random-Restart Hill Climbing."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_random_restart_hill_climbing import main as rrhc_cli_main
from src.random_restart_hill_climbing import (
    DEFAULT_BOUNDS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RESTARTS,
    SAMPLE_OUTPUT,
    TRUE_GLOBAL_MAX_FX,
    TRUE_GLOBAL_MAX_X,
    TerminationReason,
    analyze_restart_convergence,
    basic_hill_climbing,
    format_ascii_landscape_plot,
    format_convergence_table,
    format_restart_summary,
    format_sample_output,
    get_theoretical_foundations,
    get_viva_qa_reference,
    objective_function,
    plot_random_restart_hill_climbing,
    random_restart_hill_climbing,
)


class TestRandomRestartHillClimbing(unittest.TestCase):
    """Comprehensive tests for Question 41 Random-Restart Hill Climbing."""

    def test_objective_function_global_max_and_validation(self) -> None:
        self.assertAlmostEqual(objective_function(TRUE_GLOBAL_MAX_X), TRUE_GLOBAL_MAX_FX, places=10)
        # Verify global maximum across fine grid over [0, 10] is near x=5.15, f(x)=1.9
        grid = [i * 0.01 for i in range(1001)]
        best_x = max(grid, key=objective_function)
        self.assertAlmostEqual(best_x, TRUE_GLOBAL_MAX_X, places=2)
        self.assertAlmostEqual(objective_function(best_x), TRUE_GLOBAL_MAX_FX, places=4)

        for bad_val in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                objective_function(bad_val)  # type: ignore[arg-type]

    def test_basic_hill_climbing_gets_trapped_in_local_maxima(self) -> None:
        # Starting at x=0.25 climbs to the local peak around 0.58 (f ≈ 1.20), not 5.15.
        local_run = basic_hill_climbing(start_x=0.25, step_size=0.01, bounds=DEFAULT_BOUNDS)
        self.assertEqual(local_run.termination_reason, TerminationReason.LOCAL_MAXIMUM_REACHED)
        self.assertLess(local_run.best_x, 1.0)
        self.assertLess(local_run.best_fx, 1.5)
        self.assertGreater(local_run.steps, 0)
        self.assertGreaterEqual(local_run.function_evaluations, 1)

        # History must be strictly monotonically increasing.
        values = [fx for _, fx in local_run.history]
        self.assertTrue(all(b > a for a, b in zip(values, values[1:])))

    def test_basic_hill_climbing_respects_bounds_and_max_steps(self) -> None:
        # Boundary clamping: linear increasing f(x)=x stops cleanly at x=10.0.
        boundary_run = basic_hill_climbing(
            start_x=9.985,
            step_size=0.01,
            bounds=(0.0, 10.0),
            objective_fn=lambda x: x,
        )
        self.assertAlmostEqual(boundary_run.best_x, 10.0, places=6)
        self.assertEqual(boundary_run.termination_reason, TerminationReason.LOCAL_MAXIMUM_REACHED)

        # Max steps cap terminates early on unboundedly increasing function within domain.
        capped_run = basic_hill_climbing(
            start_x=0.0,
            step_size=0.01,
            bounds=(0.0, 10.0),
            max_steps=5,
            objective_fn=lambda x: x,
        )
        self.assertEqual(capped_run.steps, 5)
        self.assertEqual(capped_run.termination_reason, TerminationReason.MAX_STEPS_REACHED)
        self.assertAlmostEqual(capped_run.best_x, 0.05, places=6)

    def test_syllabus_sample_50_restarts_finds_global_maximum(self) -> None:
        result = random_restart_hill_climbing(
            num_restarts=DEFAULT_RESTARTS,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertEqual(result.num_restarts, 50)
        self.assertEqual(len(result.restarts), 50)
        self.assertEqual(format_sample_output(result), SAMPLE_OUTPUT)
        self.assertAlmostEqual(result.global_best_x, 5.15, delta=0.01)
        self.assertAlmostEqual(result.global_best_fx, 1.9, delta=0.01)
        self.assertGreater(len(result.distinct_peaks), 5)
        self.assertGreaterEqual(len(result.global_best_progression), 1)

        # Progression must be strictly increasing in peak_fx.
        prog_values = [u.peak_fx for u in result.global_best_progression]
        self.assertTrue(all(b > a for a, b in zip(prog_values, prog_values[1:])))
        self.assertEqual(prog_values[-1], result.global_best_fx)
        self.assertEqual(result.best_climb.restart_index, result.best_restart_index)

    def test_explicit_start_points_and_global_tracking(self) -> None:
        starts = [0.25, 5.10, 8.50]
        result = random_restart_hill_climbing(
            num_restarts=3,
            start_points=starts,
            step_size=0.01,
            bounds=(0.0, 10.0),
        )
        self.assertEqual([c.start_x for c in result.restarts], starts)
        self.assertEqual(result.best_restart_index, 2)
        self.assertAlmostEqual(result.global_best_x, 5.15, delta=0.01)
        self.assertEqual(result.total_steps, sum(c.steps for c in result.restarts))
        self.assertEqual(
            result.total_evaluations, sum(c.function_evaluations for c in result.restarts)
        )

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            basic_hill_climbing(start_x=-0.1, bounds=(0.0, 10.0))
        with self.assertRaises(ValueError):
            basic_hill_climbing(start_x=10.1, bounds=(0.0, 10.0))
        with self.assertRaises(ValueError):
            basic_hill_climbing(start_x=5.0, step_size=0.0)
        with self.assertRaises(ValueError):
            basic_hill_climbing(start_x=5.0, max_steps=0)
        with self.assertRaises(ValueError):
            basic_hill_climbing(start_x=5.0, bounds=(5.0, 5.0))
        with self.assertRaises(ValueError):
            random_restart_hill_climbing(num_restarts=0)
        with self.assertRaises(ValueError):
            random_restart_hill_climbing(num_restarts=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            random_restart_hill_climbing(num_restarts=2, start_points=[1.0])
        with self.assertRaises(ValueError):
            random_restart_hill_climbing(num_restarts=2, start_points=[1.0, 12.0])

    def test_convergence_analysis_formatting_plotting_and_viva(self) -> None:
        rows = analyze_restart_convergence(restart_counts=(1, 10), trials_per_count=3, seed=42)
        self.assertEqual(len(rows), 2)
        table = format_convergence_table(rows)
        self.assertIn("RANDOM-RESTART CONVERGENCE & COST ANALYSIS", table)

        result = random_restart_hill_climbing(num_restarts=15, seed=DEFAULT_RANDOM_SEED)
        summary = format_restart_summary(result, max_rows=6)
        self.assertIn("RANDOM-RESTART HILL CLIMBING", summary)
        self.assertIn("intermediate restarts omitted", summary)

        ascii_plot = format_ascii_landscape_plot(result)
        self.assertIn("ASCII Landscape", ascii_plot)
        self.assertIn("G", ascii_plot)

        self.assertIn("Probabilistically", get_theoretical_foundations().title() + get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 3)
        questions = " ".join(item["question"].lower() for item in viva)
        self.assertIn("complete", questions)
        self.assertIn("cost", questions)
        self.assertIn("local", questions)

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "rrhc_plot.png"
            saved = plot_random_restart_hill_climbing(result, save_path=plot_path, show=False)
            self.assertEqual(saved, plot_path)
            self.assertTrue(plot_path.exists())

    def test_cli_modes(self) -> None:
        out: list[str] = []
        with patch("builtins.print", side_effect=out.append):
            rc = rrhc_cli_main(["--sample"])
        self.assertEqual(rc, 0)
        self.assertEqual(out[0], SAMPLE_OUTPUT)

        out = []
        with patch("builtins.print", side_effect=out.append):
            rc = rrhc_cli_main(["--restarts", "10", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out[0])
        self.assertEqual(payload["num_restarts"], 10)
        self.assertEqual(len(payload["restarts"]), 10)
        self.assertIn("global_best_x", payload)
