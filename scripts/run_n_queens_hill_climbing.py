"""Command-line runner for Question 42: N-Queens using Hill Climbing."""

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

from src.n_queens_hill_climbing import (
    DEFAULT_BOARD_SIZE,
    DEFAULT_MAX_RESTARTS,
    DEFAULT_MAX_STEPS,
    DEFAULT_RANDOM_SEED,
    SAMPLE_INITIAL_BOARD,
    analyze_local_minima_rate,
    format_climb_trace,
    format_local_minima_analysis,
    format_n_queens_outcome,
    format_random_restart_outcome,
    format_random_restart_summary,
    get_theoretical_foundations,
    get_viva_qa_reference,
    parse_board_string,
    plot_n_queens_board,
    random_restart_n_queens,
    steepest_ascent_n_queens,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 42: N-Queens using Hill Climbing."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 42: Solve N-Queens using Steepest-Ascent Hill Climbing "
            "(with optional Random-Restart challenge)"
        )
    )
    parser.add_argument(
        "-n",
        "--size",
        type=int,
        default=DEFAULT_BOARD_SIZE,
        help=f"Board size N for random initial board (default: {DEFAULT_BOARD_SIZE}).",
    )
    parser.add_argument(
        "--board",
        type=str,
        default=None,
        help="Explicit initial board array, e.g. '[0,1,2,3,4,5,6,7]' or '0 1 2 3 4 5 6 7'.",
    )
    parser.add_argument(
        "--tie-breaking",
        choices=("first", "random"),
        default="first",
        help="Tie-breaking among equally good best neighbors (default: first).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"Maximum hill climbing steps per run (default: {DEFAULT_MAX_STEPS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible initial board / random restarts.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the syllabus sample board [0,1,2,3,4,5,6,7] and print concise output.",
    )
    parser.add_argument(
        "--random-restart",
        action="store_true",
        help="Optional challenge: run Random-Restart Hill Climbing until 0 attacks.",
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=DEFAULT_MAX_RESTARTS,
        help=f"Maximum restarts for --random-restart (default: {DEFAULT_MAX_RESTARTS}).",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Run Monte Carlo trials to measure local-minimum trap frequency.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100,
        help="Number of trials for --analyze (default: 100).",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save a Matplotlib chessboard & attack-curve plot to the given path.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for N-Queens Hill Climbing.",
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
        "UNIVERSITY VIVA VOCE GUIDE: N-QUEENS USING HILL CLIMBING",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the N-Queens Steepest-Ascent Hill Climbing CLI workflow."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.analyze:
        stats = analyze_local_minima_rate(
            board_size=args.size,
            trials=args.trials,
            tie_breaking=args.tie_breaking,
            seed=DEFAULT_RANDOM_SEED if args.seed is None else args.seed,
        )
        if args.json:
            print(json.dumps(stats, indent=2))
        else:
            print(format_local_minima_analysis(stats))
        return 0

    initial_board = parse_board_string(args.board) if args.board is not None else None

    if args.sample:
        result = steepest_ascent_n_queens(
            initial_board=SAMPLE_INITIAL_BOARD,
            max_steps=args.max_steps,
            tie_breaking="first",
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(format_n_queens_outcome(result))
        return 0

    if args.random_restart:
        rr_result = random_restart_n_queens(
            board_size=args.size,
            max_restarts=args.max_restarts,
            max_steps_per_restart=args.max_steps,
            tie_breaking=args.tie_breaking if args.board else "random",
            initial_board=initial_board,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(rr_result.to_dict(), indent=2))
            return 0
        print(format_random_restart_summary(rr_result))
        print(format_random_restart_outcome(rr_result))
        if args.save_plot and rr_result.runs:
            winning_run = rr_result.runs[-1]
            saved = plot_n_queens_board(winning_run, save_path=args.save_plot, show=False)
            print(f"Saved Matplotlib visualization to: {saved}")
        return 0

    result = steepest_ascent_n_queens(
        initial_board=initial_board,
        board_size=args.size,
        max_steps=args.max_steps,
        tie_breaking=args.tie_breaking,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_climb_trace(result))
    if args.save_plot:
        saved = plot_n_queens_board(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
