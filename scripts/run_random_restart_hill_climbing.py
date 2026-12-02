"""Command-line runner for Question 41: Random-Restart Hill Climbing."""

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

from src.random_restart_hill_climbing import (
    DEFAULT_BOUNDS,
    DEFAULT_MAX_STEPS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RESTARTS,
    DEFAULT_STEP_SIZE,
    analyze_restart_convergence,
    format_ascii_landscape_plot,
    format_convergence_table,
    format_restart_summary,
    format_sample_output,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_random_restart_hill_climbing,
    random_restart_hill_climbing,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 41: Random-Restart Hill Climbing."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 41: Random-Restart Hill Climbing on a multimodal 1D function over [0, 10]"
        )
    )
    parser.add_argument(
        "-n",
        "--restarts",
        type=int,
        default=DEFAULT_RESTARTS,
        help=f"Number of random restarts N (default: {DEFAULT_RESTARTS}).",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=DEFAULT_STEP_SIZE,
        help=f"Step size for basic hill climbing (default: {DEFAULT_STEP_SIZE}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum uphill steps per restart (default: {DEFAULT_MAX_STEPS}).",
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
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the syllabus sample (Restarts = 50) and print the exact sample output.",
    )
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="Analyze global-optimum success rate and cost across restart budgets N.",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Display an ASCII landscape showing starts, local peaks, and global max.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional challenge: save Matplotlib plot marking all starts and peaks.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Random-Restart Hill Climbing.",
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
        "UNIVERSITY VIVA VOCE GUIDE: RANDOM-RESTART HILL CLIMBING",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Random-Restart Hill Climbing CLI workflow."""
    args = parse_args(argv)
    bounds = (float(args.bounds[0]), float(args.bounds[1]))

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.convergence:
        rows = analyze_restart_convergence(
            step_size=args.step_size,
            bounds=bounds,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_convergence_table(rows))
        return 0

    if args.sample:
        result = random_restart_hill_climbing(
            num_restarts=DEFAULT_RESTARTS,
            step_size=DEFAULT_STEP_SIZE,
            bounds=DEFAULT_BOUNDS,
            max_steps=DEFAULT_MAX_STEPS,
            seed=DEFAULT_RANDOM_SEED,
        )
        print(format_sample_output(result))
        return 0

    result = random_restart_hill_climbing(
        num_restarts=args.restarts,
        step_size=args.step_size,
        bounds=bounds,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_restart_summary(result))
    if args.visual:
        print()
        print(format_ascii_landscape_plot(result))

    if args.save_plot:
        saved = plot_random_restart_hill_climbing(
            result, save_path=args.save_plot, show=False
        )
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
