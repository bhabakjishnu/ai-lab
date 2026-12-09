"""Command-line runner for Question 48: Hill Climbing vs Simulated Annealing Performance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

# Ensure repository root is importable when this script is executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.hill_climbing_vs_simulated_annealing import (
    DEFAULT_BENCHMARK,
    DEFAULT_COOLING_SCHEDULE,
    DEFAULT_CSV_PATH,
    DEFAULT_DIMENSION,
    DEFAULT_EVAL_BUDGET,
    DEFAULT_NUM_TRIALS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SA_MIN_TEMP,
    BenchmarkFunction,
    CoolingSchedule,
    export_comparison_csv,
    format_comparison_summary,
    format_sample_output,
    format_trial_table,
    format_tuning_table,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_comparison_results,
    run_comparison_experiment,
    tune_sa_hyperparameters,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 48."""
    parser = argparse.ArgumentParser(
        description="Question 48: Hill Climbing vs Simulated Annealing Performance Comparison"
    )
    parser.add_argument(
        "-n",
        "--trials",
        type=int,
        default=DEFAULT_NUM_TRIALS,
        help=f"Number of independent trials per algorithm (default: {DEFAULT_NUM_TRIALS}).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        choices=[b.value for b in BenchmarkFunction],
        default=DEFAULT_BENCHMARK.value,
        help=f"Multimodal benchmark function to minimize (default: {DEFAULT_BENCHMARK.value}).",
    )
    parser.add_argument(
        "-d",
        "--dimension",
        type=int,
        default=DEFAULT_DIMENSION,
        help=f"Problem dimensionality (default: {DEFAULT_DIMENSION}).",
    )
    parser.add_argument(
        "-b",
        "--eval-budget",
        type=int,
        default=DEFAULT_EVAL_BUDGET,
        help=f"Equal objective evaluation budget per trial (default: {DEFAULT_EVAL_BUDGET}).",
    )
    parser.add_argument(
        "--hc-step-size",
        type=float,
        default=None,
        help="Override RR-HC local neighborhood step size.",
    )
    parser.add_argument(
        "--hc-diagonals",
        action="store_true",
        help="Include 2D diagonal neighbors in RR-HC local search.",
    )
    parser.add_argument(
        "--sa-initial-temp",
        "--temp",
        type=float,
        default=None,
        help="Override SA initial temperature T0.",
    )
    parser.add_argument(
        "--sa-alpha",
        "--alpha",
        type=float,
        default=None,
        help="Override SA geometric cooling rate alpha in (0, 1).",
    )
    parser.add_argument(
        "--sa-min-temp",
        type=float,
        default=DEFAULT_SA_MIN_TEMP,
        help=f"Minimum SA temperature floor (default: {DEFAULT_SA_MIN_TEMP}).",
    )
    parser.add_argument(
        "--sa-step-size",
        type=float,
        default=None,
        help="Override SA initial Gaussian proposal scale.",
    )
    parser.add_argument(
        "--cooling",
        type=str,
        choices=[c.value for c in CoolingSchedule],
        default=DEFAULT_COOLING_SCHEDULE.value,
        help=f"SA cooling schedule (default: {DEFAULT_COOLING_SCHEDULE.value}).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Override global-minimum success tolerance.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Master random seed (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the 100-trial sample comparison and print concise output.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print per-trial comparison table.",
    )
    parser.add_argument(
        "--trace-rows",
        type=int,
        default=20,
        help="Maximum rows shown in --trace output (default: 20).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run SA hyperparameter tuning sweep over (T0, alpha).",
    )
    parser.add_argument(
        "--csv",
        "--export-csv",
        dest="csv_path",
        type=str,
        nargs="?",
        const=str(DEFAULT_CSV_PATH),
        default=None,
        help="Optional challenge: export per-trial results to a CSV file.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib comparison figure to the given path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full comparison metrics in JSON format.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Question 48 and exit.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Print university viva voce Q&A reference and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 48 Hill Climbing vs Simulated Annealing CLI."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print("UNIVERSITY VIVA VOCE REFERENCE: QUESTION 48")
        print("=" * 72)
        for idx, item in enumerate(get_viva_qa_reference(), start=1):
            print(f"Q{idx}. {item['question']}")
            print(f"A{idx}. {item['answer']}\n")
        return 0

    benchmark = BenchmarkFunction(args.benchmark)
    cooling = CoolingSchedule(args.cooling)

    if args.tune:
        tuning_entries = tune_sa_hyperparameters(
            benchmark=benchmark,
            dimension=args.dimension,
            num_trials=min(args.trials, 30),
            eval_budget=args.eval_budget,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps([entry.to_dict() for entry in tuning_entries], indent=2))
        else:
            print(format_tuning_table(tuning_entries))
        return 0

    result = run_comparison_experiment(
        num_trials=args.trials,
        benchmark=benchmark,
        dimension=args.dimension,
        eval_budget=args.eval_budget,
        hc_step_size=args.hc_step_size,
        hc_include_diagonals=args.hc_diagonals,
        sa_initial_temp=args.sa_initial_temp,
        sa_alpha=args.sa_alpha,
        sa_min_temp=args.sa_min_temp,
        sa_step_size=args.sa_step_size,
        cooling_schedule=cooling,
        success_tolerance=args.tolerance,
        seed=args.seed,
    )

    csv_written: Optional[Path] = None
    if args.csv_path is not None:
        csv_written = export_comparison_csv(result, args.csv_path)

    if args.json:
        payload = result.to_dict()
        if csv_written is not None:
            payload["csv_path"] = str(csv_written)
        print(json.dumps(payload, indent=2))
        return 0

    if args.sample:
        print(format_sample_output(result))
        if args.trace:
            print()
            print(format_trial_table(result, max_rows=args.trace_rows))
        if csv_written is not None:
            print(f"Exported trial results to CSV: {csv_written}")
        return 0

    print(format_comparison_summary(result))

    if args.trace:
        print()
        print(format_trial_table(result, max_rows=args.trace_rows))

    if csv_written is not None:
        print(f"Exported trial results to CSV: {csv_written}")

    if args.save_plot:
        saved = plot_comparison_results(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
