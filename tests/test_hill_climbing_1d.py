"""Unit tests for Question 38: Simple Hill Climbing (1D Continuous Optimization)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.hill_climbing_1d import (
    BENCHMARK_FUNCTIONS,
    SAMPLE_OUTPUT,
    SAMPLE_START_X,
    SAMPLE_STEP_SIZE,
    HillClimbingStrategy,
    TerminationReason,
    compare_step_sizes,
    default_objective,
    double_peak_objective,
    format_ascii_climb_plot,
    format_climb_trace,
    format_random_restart_summary,
    format_sample_output,
    format_step_size_comparison,
    generate_neighbors,
    get_benchmark_spec,
    get_theoretical_foundations,
    get_viva_qa_reference,
    multimodal_objective,
    plateau_objective,
    plot_hill_climbing,
    random_restart_hill_climbing,
    simple_hill_climbing,
    steepest_ascent_hill_climbing,
)


class TestSimpleHillClimbing1D(unittest.TestCase):
    """Comprehensive unit tests for 1D Simple Hill Climbing optimization."""

    def test_sample_problem_exact_output(self) -> None:
        """Verify canonical sample: f(x) = -x^2 + 4x, start_x = 0.0, step = 0.1."""
        result = simple_hill_climbing(
            objective_fn=default_objective,
            start_x=SAMPLE_START_X,
            step_size=SAMPLE_STEP_SIZE,
        )
        self.assertEqual(result.strategy, HillClimbingStrategy.SIMPLE)
        self.assertEqual(result.termination_reason, TerminationReason.LOCAL_MAXIMUM_REACHED)
        self.assertAlmostEqual(result.best_x, 2.0, places=9)
        self.assertAlmostEqual(result.best_fx, 4.0, places=9)
        self.assertEqual(result.iterations, 20)
        self.assertEqual(len(result.history), 21)
        self.assertEqual(format_sample_output(result), SAMPLE_OUTPUT)

    def test_climbing_from_right_of_peak(self) -> None:
        """Verify hill climbing descends leftward in x (uphill in f(x)) from x_0 > 2.0."""
        result = simple_hill_climbing(default_objective, start_x=5.0, step_size=0.25)
        self.assertAlmostEqual(result.best_x, 2.0, places=9)
        self.assertAlmostEqual(result.best_fx, 4.0, places=9)
        self.assertEqual(result.iterations, 12)
        # Every accepted step must strictly increase f(x)
        for prev_pt, next_pt in zip(result.history, result.history[1:]):
            self.assertGreater(next_pt[1], prev_pt[1])

    def test_already_at_maximum_terminates_immediately(self) -> None:
        """Starting directly at the local maximum should take 0 moves and terminate cleanly."""
        result = simple_hill_climbing(default_objective, start_x=2.0, step_size=0.1)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.function_evaluations, 3)  # start + left + right
        self.assertAlmostEqual(result.best_x, 2.0, places=9)
        self.assertAlmostEqual(result.best_fx, 4.0, places=9)
        self.assertEqual(result.termination_reason, TerminationReason.LOCAL_MAXIMUM_REACHED)
        self.assertFalse(result.steps[-1].accepted)

    def test_random_start_reproducibility(self) -> None:
        """Verify start_x=None samples deterministically when seed is provided."""
        res_a = simple_hill_climbing(
            default_objective,
            start_x=None,
            step_size=0.1,
            bounds=(-5.0, 9.0),
            seed=123,
        )
        res_b = simple_hill_climbing(
            default_objective,
            start_x=None,
            step_size=0.1,
            bounds=(-5.0, 9.0),
            seed=123,
        )
        self.assertEqual(res_a.start_x, res_b.start_x)
        self.assertAlmostEqual(res_a.best_x, 2.0, delta=0.1)
        self.assertGreaterEqual(res_a.best_fx, 3.99)

    def test_generate_neighbors_unbounded_and_bounded(self) -> None:
        """Verify neighbor generation respects step size and optional bounds."""
        self.assertEqual(generate_neighbors(1.0, 0.25), [0.75, 1.25])
        self.assertEqual(generate_neighbors(0.0, 0.5, bounds=(0.0, 2.0)), [0.5])
        self.assertEqual(generate_neighbors(2.0, 0.5, bounds=(0.0, 2.0)), [1.5])
        self.assertEqual(generate_neighbors(1.0, 0.5, bounds=(0.0, 2.0)), [0.5, 1.5])

    def test_plateau_terminates_when_slope_flattens(self) -> None:
        """Verify algorithm terminates immediately on a flat zero-slope plateau."""
        result = simple_hill_climbing(plateau_objective, start_x=2.5, step_size=0.1)
        self.assertEqual(result.iterations, 0)
        self.assertAlmostEqual(result.best_x, 2.5, places=9)
        self.assertAlmostEqual(result.best_fx, 2.0, places=9)
        self.assertEqual(result.termination_reason, TerminationReason.LOCAL_MAXIMUM_REACHED)

        # Constant flat function anywhere
        const_res = simple_hill_climbing(lambda x: 7.0, start_x=1.0, step_size=0.5)
        self.assertEqual(const_res.iterations, 0)
        self.assertEqual(const_res.best_fx, 7.0)

    def test_max_iterations_guard_on_unbounded_linear_function(self) -> None:
        """Verify unbounded monotonic function hits max_iterations safely instead of looping forever."""
        result = simple_hill_climbing(lambda x: x, start_x=0.0, step_size=0.5, max_iterations=15)
        self.assertEqual(result.iterations, 15)
        self.assertEqual(result.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        self.assertAlmostEqual(result.best_x, 7.5, places=9)

    def test_steepest_ascent_vs_simple_at_local_minimum(self) -> None:
        """At local minimum x=0 of asymmetric valley, steepest ascent picks steeper side."""
        # f(x) = x^2 + x: at x=0, f(-1)=0 vs f(1)=2 -> steepest picks +1; simple checks -1 first
        valley = lambda x: x**2 + 0.5 * x  # noqa: E731
        simple_res = simple_hill_climbing(valley, start_x=0.0, step_size=1.0, max_iterations=1)
        steep_res = steepest_ascent_hill_climbing(valley, start_x=0.0, step_size=1.0, max_iterations=1)
        # f(-1) = 0.5 > 0 (simple accepts -1 first), f(+1) = 1.5 > 0.5 (steepest picks +1)
        self.assertAlmostEqual(simple_res.best_x, -1.0, places=9)
        self.assertAlmostEqual(steep_res.best_x, 1.0, places=9)

    def test_local_maxima_trap_and_random_restart_escape(self) -> None:
        """Single climb from x=0 on double_peak traps at x~=1; random restart finds x~=4."""
        trapped = simple_hill_climbing(double_peak_objective, start_x=0.0, step_size=0.1)
        self.assertAlmostEqual(trapped.best_x, 1.0, delta=0.15)
        self.assertLess(trapped.best_fx, 3.5)

        rr = random_restart_hill_climbing(
            objective_fn=double_peak_objective,
            bounds=(-2.0, 7.0),
            num_restarts=12,
            step_size=0.1,
            seed=42,
        )
        self.assertAlmostEqual(rr.best_result.best_x, 4.0, delta=0.15)
        self.assertGreater(rr.best_result.best_fx, 4.9)
        self.assertGreaterEqual(len(rr.distinct_peaks), 2)

    def test_step_size_comparison_tradeoff(self) -> None:
        """Smaller step size increases iteration count while maintaining or improving accuracy."""
        entries = compare_step_sizes(
            objective_fn=default_objective,
            start_x=0.33,
            step_sizes=(0.5, 0.1, 0.01),
            true_max_x=2.0,
            true_max_fx=4.0,
        )
        self.assertEqual(len(entries), 3)
        # Iterations must strictly increase as step size shrinks from 0.5 -> 0.1 -> 0.01
        self.assertLess(entries[0].iterations, entries[1].iterations)
        self.assertLess(entries[1].iterations, entries[2].iterations)
        self.assertLessEqual(entries[2].absolute_x_error, 0.01)

    def test_invalid_inputs_raise_value_error(self) -> None:
        """Validate defensive error handling on bad step sizes, NaN, and bounds."""
        with self.assertRaises(ValueError):
            simple_hill_climbing(default_objective, start_x=0.0, step_size=0.0)
        with self.assertRaises(ValueError):
            simple_hill_climbing(default_objective, start_x=0.0, step_size=-0.1)
        with self.assertRaises(ValueError):
            simple_hill_climbing(default_objective, start_x=float("nan"), step_size=0.1)
        with self.assertRaises(ValueError):
            simple_hill_climbing(default_objective, start_x=10.0, step_size=0.1, bounds=(0.0, 5.0))
        with self.assertRaises(ValueError):
            simple_hill_climbing(default_objective, start_x=0.0, step_size=0.1, bounds=(5.0, 0.0))
        with self.assertRaises(ValueError):
            get_benchmark_spec("nonexistent_function")
        with self.assertRaises(ValueError):
            random_restart_hill_climbing(num_restarts=0)

    def test_formatting_serialization_and_viva_helpers(self) -> None:
        """Verify formatters, JSON serialization, benchmarks, and viva reference."""
        result = simple_hill_climbing(default_objective, start_x=0.0, step_size=0.1)
        payload = result.to_dict()
        self.assertEqual(payload["formatted_output"], SAMPLE_OUTPUT)
        self.assertEqual(payload["best_x"], 2.0)
        self.assertEqual(payload["best_fx"], 4.0)

        trace_str = format_climb_trace(result, max_rows=8)
        self.assertIn("SIMPLE HILL CLIMBING (1D OPTIMIZATION)", trace_str)
        self.assertIn("omitted for readability", trace_str)
        self.assertIn(SAMPLE_OUTPUT, trace_str)

        ascii_plot = format_ascii_climb_plot(result, objective_fn=default_objective)
        self.assertIn("ASCII Climb Trajectory", ascii_plot)
        self.assertIn("[S] Start", ascii_plot)
        self.assertIn("[M] Max", ascii_plot)

        rr = random_restart_hill_climbing(multimodal_objective, num_restarts=4, seed=7)
        rr_text = format_random_restart_summary(rr)
        self.assertIn("RANDOM-RESTART HILL CLIMBING", rr_text)

        comp_text = format_step_size_comparison(compare_step_sizes(step_sizes=(0.5, 0.1)))
        self.assertIn("Step Size", comp_text)

        self.assertEqual(set(BENCHMARK_FUNCTIONS.keys()), {"quadratic", "multimodal", "double_peak", "plateau"})
        self.assertIn("O(1)", get_theoretical_foundations())
        qa = get_viva_qa_reference()
        self.assertGreaterEqual(len(qa), 4)
        self.assertTrue(any("Objective Function" in item["question"] for item in qa))

    def test_matplotlib_plot_generation_saves_png(self) -> None:
        """Verify Optional Challenge Matplotlib plot renders and saves cleanly in headless mode."""
        result = simple_hill_climbing(default_objective, start_x=0.0, step_size=0.1)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "hill_climb_plot.png"
            fig = plot_hill_climbing(
                result,
                objective_fn=default_objective,
                save_path=str(out_path),
                show=False,
            )
            self.assertIsNotNone(fig)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
