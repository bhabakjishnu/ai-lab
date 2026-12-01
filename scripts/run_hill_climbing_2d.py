"""Command-line runner for Question 39: Hill Climbing on the 2D sphere function."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

# Ensure repository root is importable when this file is executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.hill_climbing_2d import (
    DEFAULT_RANDOM_SEED,
    DEFAULT_STEP_SIZE,
    SAMPLE_OUTPUT,
    SAMPLE_START,
    format_result,
    steepest_descent_hill_climbing,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for the 2D hill-climbing practical."""
    parser = argparse.ArgumentParser(
        description="Question 39: Steepest-descent hill climbing on f(x,y) = x² + y²"
    )
    parser.add_argument(
        "--start",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="Starting coordinates; omitted to choose a seeded random start.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=DEFAULT_STEP_SIZE,
        help=f"Neighbor step size (default: {DEFAULT_STEP_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Seed for a reproducible random start (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument("--sample", action="store_true", help="Run the syllabus sample.")
    parser.add_argument("--json", action="store_true", help="Print structured JSON output.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the optimization and print its final state and search metrics."""
    args = parse_args(argv)
    if args.sample:
        start = SAMPLE_START
    elif args.start is not None:
        start = (args.start[0], args.start[1])
    else:
        start = None
    result = steepest_descent_hill_climbing(
        start=start,
        step_size=args.step,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(SAMPLE_OUTPUT if args.sample else format_result(result))
        print(f"Iterations: {result.iterations}")
        print(f"Function evaluations: {result.function_evaluations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
