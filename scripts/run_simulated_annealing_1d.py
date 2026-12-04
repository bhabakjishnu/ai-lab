"""Command-line runner for Question 43: Simulated Annealing (1D Optimization)."""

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

from src.simulated_annealing_1d import (
    DEFAULT_ALPHA,
    DEFAULT_BOUNDS,
    DEFAULT_INITIAL_TEMP,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MIN_TEMP,
    DEFAULT_RANDOM_SEED,
    DEFAULT_STEP_SIZE,
    CoolingSchedule,
    compare_cooling_schedules,
    format_annealing_summary,
    format_ascii_cooling_plot,
    format_sample_output,
    format_schedule_comparison_table,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_simulated_annealing,
    simulated_annealing_1d,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 43: Simulated Annealing (1D Optimization)."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 43: Simulated Annealing (1D Optimization) on a multimodal 1D function"
        )
    )
    parser.add_argument(
        "-t",
        "--temp",
        type=float,
        default=DEFAULT_INITIAL_TEMP,
        help=f"Initial temperature T (default: {DEFAULT_INITIAL_TEMP}).",
    )
    parser.add_argument(
        "-a",
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Cooling rate alpha (default: {DEFAULT_ALPHA}).",
    )
    parser.add_argument(
        "-n",
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Maximum iterations (default: {DEFAULT_MAX_ITERATIONS}).",
    )
    parser.add_argument(
        "--min-temp",
        type=float,
        default=DEFAULT_MIN_TEMP,
        help=f"Minimum temperature stopping threshold (default: {DEFAULT_MIN_TEMP}).",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        choices=[s.value for s in CoolingSchedule],
        default=CoolingSchedule.GEOMETRIC.value,
        help=f"Cooling schedule (default: {CoolingSchedule.GEOMETRIC.value}).",
    )
    parser.add_argument(
        "--start-x",
        type=float,
        default=None,
        help="Optional explicit starting x coordinate within bounds.",
    )
    parser.add_argument(
        "--bounds",
        nargs=2,
        type=float,
        metavar=("MIN_X", "MAX_X"),
        default=list(DEFAULT_BOUNDS),
        help=f"Bounded domain [min_x, max_x] (default: {DEFAULT_BOUNDS[0]} {DEFAULT_BOUNDS[1]}).",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=DEFAULT_STEP_SIZE,
        help=f"Neighbor proposal step scale (default: {DEFAULT_STEP_SIZE}).",
    )
    parser.add_argument(
        "--fixed-step",
        action="store_true",
        help="Use fixed step_size instead of temperature-adaptive proposal scaling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the syllabus sample (T=1000, alpha=0.99) and print exact sample output.",
    )
    parser.add_argument(
        "--compare-schedules",
        action="store_true",
        help="Benchmark Geometric, Linear, and Logarithmic cooling schedules.",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Display an ASCII landscape showing start, final, and best states.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional challenge: save Matplotlib Temperature vs Objective Value plot.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Simulated Annealing.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Print university viva voce questions and answers.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output.",
    )
    return parser.parse_args(argv)


def _format_viva_section() -> str:
    """Format viva Q&A pairs for console output."""
    lines = [
        "======================================================================",
        "UNIVERSITY VIVA VOCE GUIDE: SIMULATED ANNEALING (1D OPTIMIZATION)",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Simulated Annealing (1D Optimization) CLI workflow."""
    args = parse_args(argv)
    bounds = (float(args.bounds[0]), float(args.bounds[1]))

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.compare_schedules:
        rows = compare_cooling_schedules(
            initial_temp=args.temp,
            max_iterations=args.max_iterations,
            min_temp=args.min_temp,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_schedule_comparison_table(rows))
        return 0

    if args.sample:
        result = simulated_annealing_1d(
            initial_temp=DEFAULT_INITIAL_TEMP,
            alpha=DEFAULT_ALPHA,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            min_temp=DEFAULT_MIN_TEMP,
            bounds=DEFAULT_BOUNDS,
            seed=DEFAULT_RANDOM_SEED,
        )
        print(format_sample_output(result))
        return 0

    result = simulated_annealing_1d(
        initial_temp=args.temp,
        alpha=args.alpha,
        max_iterations=args.max_iterations,
        min_temp=args.min_temp,
        bounds=bounds,
        start_x=args.start_x,
        step_size=args.step_size,
        adaptive_step=not args.fixed_step,
        cooling_schedule=CoolingSchedule(args.schedule),
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_annealing_summary(result))
    if args.visual:
        print()
        print(format_ascii_cooling_plot(result))

    if args.save_plot:
        saved = plot_simulated_annealing(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
