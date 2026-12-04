"""Unit tests for Question 43: Simulated Annealing (1D Optimization)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_simulated_annealing_1d import main as sa_cli_main
from src.simulated_annealing_1d import (
    DEFAULT_ALPHA,
    DEFAULT_BOUNDS,
    DEFAULT_INITIAL_TEMP,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MIN_TEMP,
    DEFAULT_RANDOM_SEED,
    SAMPLE_OUTPUT,
    TRUE_GLOBAL_MAX_FX,
    TRUE_GLOBAL_MAX_X,
    CoolingSchedule,
    TerminationReason,
    calculate_acceptance_probability,
    compare_cooling_schedules,
    cool_temperature,
    format_annealing_summary,
    format_ascii_cooling_plot,
    format_sample_output,
    format_schedule_comparison_table,
    get_theoretical_foundations,
    get_viva_qa_reference,
    objective_function,
    plot_simulated_annealing,
    simulated_annealing_1d,
)


class TestSimulatedAnnealing1D(unittest.TestCase):
    """Comprehensive tests for Question 43 Simulated Annealing (1D Optimization)."""

    def test_objective_function_global_max_and_validation(self) -> None:
        self.assertAlmostEqual(
            objective_function(TRUE_GLOBAL_MAX_X), TRUE_GLOBAL_MAX_FX, places=10
        )
        grid = [i * 0.01 for i in range(1001)]
        best_x = max(grid, key=objective_function)
        self.assertAlmostEqual(best_x, TRUE_GLOBAL_MAX_X, places=2)
        self.assertAlmostEqual(objective_function(best_x), TRUE_GLOBAL_MAX_FX, places=4)

        for bad_val in (float("nan"), float("inf"), float("-inf"), True):
            with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                objective_function(bad_val)  # type: ignore[arg-type]

    def test_acceptance_probability_metropolis_criterion(self) -> None:
        # Improving or zero moves always accepted (P = 1.0).
        self.assertEqual(calculate_acceptance_probability(0.0, 100.0), 1.0)
        self.assertEqual(calculate_acceptance_probability(1.25, 0.01), 1.0)

        # Worse moves follow P = exp(delta_e / T).
        p_hot = calculate_acceptance_probability(-1.0, 1000.0)
        self.assertAlmostEqual(p_hot, math.exp(-1.0 / 1000.0), places=12)
        self.assertGreater(p_hot, 0.99)

        p_mid = calculate_acceptance_probability(-2.0, 1.0)
        self.assertAlmostEqual(p_mid, math.exp(-2.0), places=12)

        # Zero temperature or extreme negative exponent rejects worse moves cleanly.
        self.assertEqual(calculate_acceptance_probability(-0.5, 0.0), 0.0)
        self.assertEqual(calculate_acceptance_probability(-1000.0, 1e-3), 0.0)

        with self.assertRaises(ValueError):
            calculate_acceptance_probability(-1.0, -0.5)

    def test_cooling_schedules_behavior_and_validation(self) -> None:
        # Geometric: T * alpha
        t1 = cool_temperature(
            1000.0, 0.99, iteration=0, initial_temp=1000.0, schedule=CoolingSchedule.GEOMETRIC
        )
        self.assertAlmostEqual(t1, 990.0, places=10)

        # Linear: decreases monotonically down to 0 at max_iterations
        t_lin_mid = cool_temperature(
            500.0, 0.99, iteration=4, initial_temp=1000.0, schedule=CoolingSchedule.LINEAR, max_iterations=10
        )
        self.assertAlmostEqual(t_lin_mid, 500.0, places=10)
        t_lin_end = cool_temperature(
            100.0, 0.99, iteration=9, initial_temp=1000.0, schedule=CoolingSchedule.LINEAR, max_iterations=10
        )
        self.assertEqual(t_lin_end, 0.0)

        # Logarithmic: T0 / (1 + alpha * ln(1 + iter + 1))
        t_log = cool_temperature(
            1000.0, 1.0, iteration=0, initial_temp=1000.0, schedule=CoolingSchedule.LOGARITHMIC
        )
        self.assertAlmostEqual(t_log, 1000.0 / (1.0 + math.log(2.0)), places=10)

        with self.assertRaises(ValueError):
            cool_temperature(
                1000.0, 1.0, iteration=0, initial_temp=1000.0, schedule=CoolingSchedule.GEOMETRIC
            )
        with self.assertRaises(ValueError):
            cool_temperature(
                1000.0, 0.99, iteration=-1, initial_temp=1000.0, schedule=CoolingSchedule.GEOMETRIC
            )

    def test_syllabus_sample_finds_global_optimum_and_escapes_local_optima(self) -> None:
        result = simulated_annealing_1d(
            initial_temp=DEFAULT_INITIAL_TEMP,
            alpha=DEFAULT_ALPHA,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            min_temp=DEFAULT_MIN_TEMP,
            bounds=DEFAULT_BOUNDS,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertEqual(format_sample_output(result), SAMPLE_OUTPUT)
        self.assertAlmostEqual(result.best_x, TRUE_GLOBAL_MAX_X, delta=0.01)
        self.assertAlmostEqual(result.best_fx, TRUE_GLOBAL_MAX_FX, delta=0.01)
        self.assertAlmostEqual(result.final_x, TRUE_GLOBAL_MAX_X, delta=0.01)
        self.assertEqual(result.termination_reason, TerminationReason.TEMPERATURE_COOLED)
        self.assertLessEqual(result.final_temp, DEFAULT_MIN_TEMP)
        self.assertEqual(len(result.history), result.iterations_run)
        self.assertGreater(result.worse_moves_accepted, 0)
        self.assertEqual(
            result.accepted_moves + result.rejected_moves, result.iterations_run
        )

        # Verify temperatures strictly decrease and best_fx is non-decreasing.
        temps = [s.temperature for s in result.history]
        self.assertTrue(all(b < a for a, b in zip(temps, temps[1:])))
        best_fxs = [s.best_fx for s in result.history]
        self.assertTrue(all(b >= a for a, b in zip(best_fxs, best_fxs[1:])))

        # Starting trapped on a local peak (x=0.58) must still escape to global peak (~5.15).
        escaped = simulated_annealing_1d(
            initial_temp=1000.0,
            alpha=0.99,
            max_iterations=3000,
            start_x=0.58,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertAlmostEqual(escaped.best_x, TRUE_GLOBAL_MAX_X, delta=0.02)

    def test_termination_max_iterations_and_fixed_step_within_bounds(self) -> None:
        capped = simulated_annealing_1d(
            initial_temp=1000.0,
            alpha=0.99,
            max_iterations=100,
            min_temp=1e-6,
            adaptive_step=False,
            step_size=0.5,
            seed=7,
        )
        self.assertEqual(capped.iterations_run, 100)
        self.assertEqual(capped.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        self.assertGreater(capped.final_temp, 1e-6)
        low, high = DEFAULT_BOUNDS
        for step in capped.history:
            self.assertTrue(low <= step.candidate_x <= high)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            simulated_annealing_1d(initial_temp=0.0)
        with self.assertRaises(ValueError):
            simulated_annealing_1d(alpha=0.0)
        with self.assertRaises(ValueError):
            simulated_annealing_1d(alpha=1.0, cooling_schedule=CoolingSchedule.GEOMETRIC)
        with self.assertRaises(ValueError):
            simulated_annealing_1d(max_iterations=0)
        with self.assertRaises(ValueError):
            simulated_annealing_1d(max_iterations=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulated_annealing_1d(min_temp=-0.1)
        with self.assertRaises(ValueError):
            simulated_annealing_1d(bounds=(5.0, 5.0))
        with self.assertRaises(ValueError):
            simulated_annealing_1d(start_x=-0.5, bounds=(0.0, 10.0))
        with self.assertRaises(ValueError):
            simulated_annealing_1d(step_size=0.0)

    def test_schedule_comparison_formatting_plotting_and_viva(self) -> None:
        rows = compare_cooling_schedules(trials=3, max_iterations=500, seed=42)
        self.assertEqual(len(rows), 4)
        table = format_schedule_comparison_table(rows)
        self.assertIn("COOLING SCHEDULE COMPARISON", table)

        result = simulated_annealing_1d(seed=DEFAULT_RANDOM_SEED)
        summary = format_annealing_summary(result, max_rows=10)
        self.assertIn("SIMULATED ANNEALING (1D MULTIMODAL OPTIMIZATION)", summary)
        self.assertIn(SAMPLE_OUTPUT, summary)

        ascii_plot = format_ascii_cooling_plot(result)
        self.assertIn("ASCII Landscape", ascii_plot)
        self.assertIn("B", ascii_plot)

        theory = get_theoretical_foundations()
        self.assertIn("Metallurgy Analogy", theory)
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 3)
        questions = " ".join(item["question"].lower() for item in viva)
        self.assertIn("temperature", questions)
        self.assertIn("cooling schedule", questions)
        self.assertIn("metallurgy", questions)

        payload = result.to_dict()
        self.assertEqual(payload["formatted_output"], SAMPLE_OUTPUT)
        self.assertEqual(len(payload["history"]), result.iterations_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "sa_plot.png"
            saved = plot_simulated_annealing(result, save_path=plot_path, show=False)
            self.assertEqual(saved, plot_path)
            self.assertTrue(plot_path.exists())

    def test_cli_modes(self) -> None:
        out: list[str] = []
        with patch("builtins.print", side_effect=out.append):
            rc = sa_cli_main(["--sample"])
        self.assertEqual(rc, 0)
        self.assertEqual(out[0], SAMPLE_OUTPUT)

        out = []
        with patch("builtins.print", side_effect=out.append):
            rc = sa_cli_main(["--temp", "500", "--alpha", "0.95", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(out[0])
        self.assertEqual(payload["initial_temp"], 500.0)
        self.assertEqual(payload["alpha"], 0.95)
        self.assertIn("best_x", payload)
