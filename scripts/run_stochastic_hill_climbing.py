"""Command-line runner for Question 40: Stochastic Hill Climbing on f(x) = x * sin(x)."""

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

from src.stochastic_hill_climbing import (
    DEFAULT_BOUNDS,
    DEFAULT_MAX_FAILS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_STEEPEST_NEIGHBORS,
    DEFAULT_STEP_RADIUS,
    compare_stochastic_vs_steepest,
    format_ascii_climb_plot,
    format_climb_trace,
    format_comparison_table,
    format_sample_output,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_stochastic_hill_climbing,
    stochastic_hill_climbing,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 40: Stochastic Hill Climbing."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 40: Stochastic (First-Choice) Hill Climbing on f(x) = x * sin(x)"
        )
    )
    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Optional explicit starting x coordinate (default: seeded random in bounds).",
    )
    parser.add_argument(
        "--step-radius",
        type=float,
        default=DEFAULT_STEP_RADIUS,
        help=f"Random neighbor sampling radius (default: {DEFAULT_STEP_RADIUS}).",
    )
    parser.add_argument(
        "--max-fails",
        type=int,
        default=DEFAULT_MAX_FAILS,
        help=f"Maximum consecutive failed proposals (default: {DEFAULT_MAX_FAILS}).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Maximum total iterations / evaluations (default: {DEFAULT_MAX_ITERATIONS}).",
    )
    parser.add_argument(
        "--bounds",
        nargs=2,
        type=float,
        metavar=("MIN_X", "MAX_X"),
        default=list(DEFAULT_BOUNDS),
        help=f"Domain bounds [min_x, max_x] (default: {DEFAULT_BOUNDS[0]} {DEFAULT_BOUNDS[1]}).",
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
        help="Run the syllabus sample (max_fails=100) and print the exact sample output.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Optional challenge: compare execution time and evaluations with Steepest Ascent.",
    )
    parser.add_argument(
        "--compare-trials",
        type=int,
        default=25,
        help="Number of shared-start trials for --compare (default: 25).",
    )
    parser.add_argument(
        "--compare-neighbors",
        type=int,
        default=DEFAULT_STEEPEST_NEIGHBORS,
        help=f"Neighbors evaluated per step by Steepest Ascent (default: {DEFAULT_STEEPEST_NEIGHBORS}).",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Display an ASCII landscape trajectory plot.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save a Matplotlib plot of f(x) and the climb path to this path.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Stochastic Hill Climbing.",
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
        "UNIVERSITY VIVA VOCE GUIDE: STOCHASTIC HILL CLIMBING",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Stochastic Hill Climbing CLI workflow."""
    args = parse_args(argv)
    bounds = (float(args.bounds[0]), float(args.bounds[1]))

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.compare:
        comparison = compare_stochastic_vs_steepest(
            trials=args.compare_trials,
            step_radius=args.step_radius,
            max_fails=args.max_fails,
            max_iterations=args.max_iterations,
            steepest_neighbors=args.compare_neighbors,
            bounds=bounds,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(comparison.to_dict(), indent=2))
        else:
            print(format_comparison_table(comparison))
        return 0

    if args.sample:
        result = stochastic_hill_climbing(
            start_x=None,
            step_radius=DEFAULT_STEP_RADIUS,
            max_fails=DEFAULT_MAX_FAILS,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            bounds=DEFAULT_BOUNDS,
            seed=DEFAULT_RANDOM_SEED,
        )
        print(format_sample_output(result))
        return 0

    result = stochastic_hill_climbing(
        start_x=args.start,
        step_radius=args.step_radius,
        max_fails=args.max_fails,
        max_iterations=args.max_iterations,
        bounds=bounds,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_climb_trace(result))
    if args.visual:
        print()
        print(format_ascii_climb_plot(result, bounds=bounds))

    if args.save_plot:
        saved = plot_stochastic_hill_climbing(
            result, bounds=bounds, save_path=args.save_plot, show=False
        )
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
