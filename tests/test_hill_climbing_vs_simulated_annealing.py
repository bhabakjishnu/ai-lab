"""Unit tests for Question 48: Hill Climbing vs Simulated Annealing Performance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.hill_climbing_vs_simulated_annealing import (
    DEFAULT_EVAL_BUDGET,
    DEFAULT_NUM_TRIALS,
    BenchmarkFunction,
    CoolingSchedule,
    ackley_function,
    aggregate_algorithm_stats,
    export_comparison_csv,
    format_comparison_summary,
    format_sample_output,
    format_trial_table,
    format_tuning_table,
    get_benchmark_spec,
    get_theoretical_foundations,
    get_viva_qa_reference,
    griewank_function,
    multimodal_1d_funnel_function,
    plot_comparison_results,
    rastrigin_function,
    run_comparison_experiment,
    run_random_restart_hill_climbing,
    run_simulated_annealing,
    tune_sa_hyperparameters,
)


class TestHillClimbingVsSimulatedAnnealing(unittest.TestCase):
    """Comprehensive tests for Question 48 RR-HC vs SA comparison."""

    def test_benchmark_functions_and_specs(self) -> None:
        self.assertAlmostEqual(ackley_function((0.0, 0.0)), 0.0, places=12)
        self.assertAlmostEqual(rastrigin_function((0.0, 0.0)), 0.0, places=12)
        self.assertAlmostEqual(griewank_function((0.0, 0.0)), 0.0, places=12)
        self.assertAlmostEqual(multimodal_1d_funnel_function((0.0,)), 0.0, places=12)

        self.assertGreater(ackley_function((1.0, 1.0)), 2.0)
        self.assertGreater(rastrigin_function((1.5, -1.5)), 10.0)
        self.assertGreater(griewank_function((2.0, 2.0)), 0.1)
        self.assertGreater(multimodal_1d_funnel_function((2.5,)), 0.5)

        spec = get_benchmark_spec(BenchmarkFunction.ACKLEY, dimension=2)
        self.assertEqual(spec.dimension, 2)
        self.assertEqual(spec.bounds, (-5.0, 5.0))
        self.assertEqual(spec.global_min_x, (0.0, 0.0))
        self.assertEqual(spec.global_min_fx, 0.0)

        with self.assertRaises(ValueError):
            ackley_function(())
        with self.assertRaises(ValueError):
            rastrigin_function(())
        with self.assertRaises(ValueError):
            griewank_function(())
        with self.assertRaises(ValueError):
            multimodal_1d_funnel_function((0.0, 0.0))
        with self.assertRaises(ValueError):
            get_benchmark_spec(BenchmarkFunction.MULTIMODAL_1D, dimension=2)
        with self.assertRaises(ValueError):
            get_benchmark_spec(BenchmarkFunction.ACKLEY, dimension=0)

    def test_single_trials_and_budget_bounds(self) -> None:
        spec = get_benchmark_spec(BenchmarkFunction.ACKLEY, dimension=2)

        hc_res = run_random_restart_hill_climbing(
            spec,
            eval_budget=600,
            seed=42,
            record_trajectory=True,
        )
        self.assertEqual(hc_res.evaluations, 600)
        self.assertGreater(hc_res.restarts_used, 1)
        self.assertGreater(len(hc_res.trajectory), 0)
        self.assertAlmostEqual(hc_res.error, abs(hc_res.best_fx - spec.global_min_fx))
        for coord in hc_res.best_x:
            self.assertGreaterEqual(coord, spec.bounds[0])
            self.assertLessEqual(coord, spec.bounds[1])

        hc_diag = run_random_restart_hill_climbing(
            spec,
            eval_budget=400,
            include_diagonals=True,
            max_restarts=2,
            seed=7,
        )
        self.assertLessEqual(hc_diag.restarts_used, 2)
        self.assertLessEqual(hc_diag.evaluations, 400)

        for schedule in CoolingSchedule:
            sa_res = run_simulated_annealing(
                spec,
                eval_budget=600,
                cooling_schedule=schedule,
                seed=42,
                record_trajectory=(schedule == CoolingSchedule.GEOMETRIC),
            )
            self.assertEqual(sa_res.evaluations, 600)
            self.assertGreaterEqual(sa_res.accepted_moves, 1)
            self.assertAlmostEqual(sa_res.error, abs(sa_res.best_fx - spec.global_min_fx))
            for coord in sa_res.best_x:
                self.assertGreaterEqual(coord, spec.bounds[0])
                self.assertLessEqual(coord, spec.bounds[1])

        with self.assertRaises(ValueError):
            run_random_restart_hill_climbing(spec, eval_budget=0)
        with self.assertRaises(ValueError):
            run_random_restart_hill_climbing(spec, step_size=0.0)
        with self.assertRaises(ValueError):
            run_random_restart_hill_climbing(spec, success_tolerance=-0.1)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, eval_budget=0)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, initial_temp=0.0)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, alpha=1.0)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, step_size=-1.0)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, min_step_ratio=0.0)
        with self.assertRaises(ValueError):
            run_simulated_annealing(spec, min_temp=-1.0)

    def test_100_trial_comparison_fairness_and_accuracy(self) -> None:
        result = run_comparison_experiment(
            num_trials=DEFAULT_NUM_TRIALS,
            benchmark=BenchmarkFunction.ACKLEY,
            dimension=2,
            eval_budget=DEFAULT_EVAL_BUDGET,
            seed=42,
        )

        self.assertEqual(result.num_trials, 100)
        self.assertEqual(len(result.trials), 100)
        self.assertEqual(result.rr_hc_stats.trials, 100)
        self.assertEqual(result.sa_stats.trials, 100)

        # Fairness constraint: evaluations must be equal across algorithms
        self.assertAlmostEqual(result.eval_ratio, 1.0, places=6)
        self.assertAlmostEqual(result.eval_fairness_diff_pct, 0.0, places=6)
        self.assertEqual(result.rr_hc_stats.total_evaluations, 100 * DEFAULT_EVAL_BUDGET)
        self.assertEqual(result.sa_stats.total_evaluations, 100 * DEFAULT_EVAL_BUDGET)

        # Statistical ordering & consistency
        for stats in (result.rr_hc_stats, result.sa_stats):
            self.assertLessEqual(stats.min_error, stats.q1_error)
            self.assertLessEqual(stats.q1_error, stats.median_error)
            self.assertLessEqual(stats.median_error, stats.q3_error)
            self.assertLessEqual(stats.q3_error, stats.max_error)
            self.assertGreaterEqual(stats.std_error, 0.0)
            self.assertAlmostEqual(
                stats.success_rate,
                100.0 * stats.success_count / stats.trials,
                places=6,
            )

        # On 2D Ackley at 1500 evaluations, SA wins decisively on accuracy
        self.assertEqual(result.winner, "SA")
        self.assertLess(result.sa_stats.mean_error, result.rr_hc_stats.mean_error)
        self.assertGreater(result.sa_stats.success_rate, result.rr_hc_stats.success_rate)
        self.assertGreater(result.sa_trial_wins, result.rr_hc_trial_wins)
        self.assertEqual(
            result.sa_trial_wins + result.rr_hc_trial_wins + result.trial_ties,
            100,
        )

        sample_line = format_sample_output(result)
        self.assertRegex(
            sample_line,
            r"^RR-HC Avg Error: \d+\.\d+\. SA Avg Error: \d+\.\d+\. SA wins\.$",
        )

        # Deterministic reproducibility & JSON serialization
        repeat = run_comparison_experiment(
            num_trials=10,
            benchmark=BenchmarkFunction.ACKLEY,
            dimension=2,
            eval_budget=500,
            seed=99,
        )
        repeat2 = run_comparison_experiment(
            num_trials=10,
            benchmark=BenchmarkFunction.ACKLEY,
            dimension=2,
            eval_budget=500,
            seed=99,
        )
        self.assertEqual(repeat.sa_stats.mean_error, repeat2.sa_stats.mean_error)
        self.assertEqual(repeat.rr_hc_stats.mean_error, repeat2.rr_hc_stats.mean_error)
        serialized = json.dumps(repeat.to_dict())
        parsed = json.loads(serialized)
        self.assertEqual(parsed["num_trials"], 10)
        self.assertEqual(len(parsed["trials"]), 10)

        with self.assertRaises(ValueError):
            aggregate_algorithm_stats("empty", [], [], [], [])
        with self.assertRaises(ValueError):
            run_comparison_experiment(num_trials=0)
        with self.assertRaises(ValueError):
            run_comparison_experiment(eval_budget=1)

    def test_csv_export_formatting_tuning_and_plotting(self) -> None:
        result = run_comparison_experiment(
            num_trials=15,
            benchmark=BenchmarkFunction.ACKLEY,
            dimension=2,
            eval_budget=600,
            seed=42,
        )
        summary = format_comparison_summary(result)
        self.assertIn("HILL CLIMBING vs SIMULATED ANNEALING PERFORMANCE COMPARISON", summary)
        self.assertIn("Mean Error", summary)
        self.assertIn("Success Rate (%)", summary)

        trace = format_trial_table(result, max_rows=5)
        self.assertIn("TRIAL-BY-TRIAL COMPARISON TRACE", trace)
        self.assertIn("additional trials omitted", trace)

        tuning = tune_sa_hyperparameters(
            benchmark=BenchmarkFunction.ACKLEY,
            dimension=2,
            num_trials=5,
            eval_budget=400,
            temp_grid=(1.0, 5.0),
            alpha_grid=(0.99, 0.995),
            seed=42,
        )
        self.assertEqual(len(tuning), 4)
        tuning_table = format_tuning_table(tuning)
        self.assertIn("SIMULATED ANNEALING HYPERPARAMETER TUNING SWEEP", tuning_table)

        theory = get_theoretical_foundations()
        self.assertIn("Equal Function Evaluation Fairness", theory)
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "nested" / "trials.csv"
            written = export_comparison_csv(result, csv_path)
            self.assertTrue(written.exists())
            with written.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 15)
            self.assertIn("rr_hc_error", rows[0])
            self.assertIn("sa_error", rows[0])
            self.assertEqual(int(rows[0]["rr_hc_evaluations"]), 600)
            self.assertEqual(int(rows[0]["sa_evaluations"]), 600)

            plot_2d = Path(tmpdir) / "comparison_2d.png"
            saved_2d = plot_comparison_results(result, save_path=plot_2d, show=False)
            self.assertIsNotNone(saved_2d)
            self.assertTrue(plot_2d.exists())
            self.assertGreater(plot_2d.stat().st_size, 0)

            res_1d = run_comparison_experiment(
                num_trials=5,
                benchmark=BenchmarkFunction.MULTIMODAL_1D,
                dimension=1,
                eval_budget=300,
                seed=7,
            )
            plot_1d = Path(tmpdir) / "comparison_1d.png"
            plot_comparison_results(res_1d, save_path=plot_1d, show=False)
            self.assertTrue(plot_1d.exists())

            res_3d = run_comparison_experiment(
                num_trials=5,
                benchmark=BenchmarkFunction.ACKLEY,
                dimension=3,
                eval_budget=300,
                seed=7,
            )
            plot_3d = Path(tmpdir) / "comparison_3d.png"
            plot_comparison_results(res_3d, save_path=plot_3d, show=False)
            self.assertTrue(plot_3d.exists())


if __name__ == "__main__":
    unittest.main()
