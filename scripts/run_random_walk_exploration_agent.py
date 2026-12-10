"""Command-line runner for Question 49: Random Walk Exploration Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple

# Ensure repository root is importable when this script is executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.random_walk_exploration_agent import (
    DEFAULT_GRID_SIZE,
    DEFAULT_NUM_TRIALS,
    DEFAULT_RANDOM_SEED,
    Coordinate,
    ExplorationStrategy,
    compare_exploration_strategies,
    format_comparison_summary,
    format_discovery_log,
    format_exploration_summary,
    format_sample_output,
    format_scaling_table,
    format_step_trace,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_exploration_results,
    run_grid_scaling_study,
    run_random_walk_exploration,
)


def _parse_start_pos(raw: Optional[str]) -> Optional[Coordinate]:
    """Parse ``'row,col'`` coordinate string into a tuple."""
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"Start coordinate must be formatted as 'row,col'; got {raw!r}."
        )
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Start coordinate values must be integers; got {raw!r}."
        ) from exc


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 49."""
    parser = argparse.ArgumentParser(
        description="Question 49: Random Walk Exploration Agent in an Unknown Grid"
    )
    parser.add_argument(
        "-g",
        "--grid-size",
        type=int,
        default=DEFAULT_GRID_SIZE,
        help=f"Square grid dimension N for an NxN grid (default: {DEFAULT_GRID_SIZE}).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Optional explicit row count overriding --grid-size.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Optional explicit column count overriding --grid-size.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Starting coordinate as 'row,col' (default: center cell, e.g., 2,2 for 5x5).",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Optional challenge: prefer unvisited adjacent cells when available.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional maximum step safety cap.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for reproducible simulation (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Print only the concise Question 49 sample output line.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print step-by-step random walk execution trace.",
    )
    parser.add_argument(
        "--trace-rows",
        type=int,
        default=30,
        help="Maximum rows shown in --trace output (default: 30; 0 for all).",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Print the ordered log of newly discovered coordinates.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare Pure Random Walk vs Memory-Guided Walk over multiple trials.",
    )
    parser.add_argument(
        "-n",
        "--trials",
        type=int,
        default=DEFAULT_NUM_TRIALS,
        help=f"Number of paired trials for --compare (default: {DEFAULT_NUM_TRIALS}).",
    )
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="Run multi-grid cover-time scaling study (3x3 through 7x7).",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib 4-panel visualization figure to the given path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit simulation telemetry in JSON format.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Question 49 and exit.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Print university viva voce Q&A reference and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 49 Random Walk Exploration Agent CLI."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print("UNIVERSITY VIVA VOCE REFERENCE: QUESTION 49")
        print("=" * 72)
        for idx, item in enumerate(get_viva_qa_reference(), start=1):
            print(f"Q{idx}. {item['question']}")
            print(f"A{idx}. {item['answer']}\n")
        return 0

    start_pos: Optional[Coordinate] = _parse_start_pos(args.start)
    strategy = (
        ExplorationStrategy.MEMORY_GUIDED
        if args.memory
        else ExplorationStrategy.PURE_RANDOM_WALK
    )

    if args.scaling:
        scaling_entries = run_grid_scaling_study(
            num_trials=min(args.trials, 30),
            seed=args.seed,
        )
        if args.json:
            print(json.dumps([entry.to_dict() for entry in scaling_entries], indent=2))
        else:
            print(format_scaling_table(scaling_entries))
        return 0

    result = run_random_walk_exploration(
        grid_size=args.grid_size,
        rows=args.rows,
        cols=args.cols,
        start_pos=start_pos,
        strategy=strategy,
        seed=args.seed,
        max_steps=args.max_steps,
    )

    comparison = (
        compare_exploration_strategies(
            grid_size=args.grid_size,
            rows=args.rows,
            cols=args.cols,
            start_pos=start_pos,
            num_trials=args.trials,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        if args.compare
        else None
    )

    if args.json:
        payload = result.to_dict()
        if comparison is not None:
            payload["comparison"] = comparison.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    if args.sample:
        print(format_sample_output(result))
        if args.log:
            print()
            print(format_discovery_log(result))
        if args.trace:
            print()
            print(format_step_trace(result, max_rows=args.trace_rows))
        return 0

    print(format_exploration_summary(result))

    if args.log:
        print()
        print(format_discovery_log(result))

    if args.trace:
        print()
        print(format_step_trace(result, max_rows=args.trace_rows))

    if comparison is not None:
        print()
        print(format_comparison_summary(comparison))

    if args.save_plot:
        saved = plot_exploration_results(
            result,
            comparison=comparison,
            save_path=args.save_plot,
            show=False,
        )
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
