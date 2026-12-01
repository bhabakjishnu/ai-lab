"""Command-Line Interface and Experiment Runner for Simple Hill Climbing (Question 38).

Practical Type: Optimization
Difficulty: 🟢 Beginner
Syllabus Area: Local Search Algorithms

Problem Statement:
    Write a Python program using Hill Climbing to find the local maximum of a 1D
    mathematical continuous function, e.g., f(x) = -x^2 + 4x. The algorithm starts
    at a random x, generates small step neighbors, and moves to the neighbor with
    a higher f(x) until no improvement can be made.

Task Requirements:
    1. Define objective function f(x).
    2. Generate local neighbors based on step size.
    3. Update current state if neighbor is strictly better.
    4. Terminate at local maximum.
    5. Constraints / Conditions: Terminate when slope flattens.
    6. Expected Output: The x value of the maximum and f(x).
    7. Sample Input: Start x: 0, Step: 0.1
    8. Sample Output: Local Maximum at x = 2.0, f(x) = 4.0
    9. Viva Topics: Objective function vs Heuristic function, Concept of step size,
       Issue of local maxima.
   10. Optional Challenge: Visualize the climb using matplotlib.

Usage Examples:
    # 1. Exact Syllabus Sample Output:
    python scripts/run_hill_climbing_1d.py --sample

    # 2. Default Execution (Start x=0.0, Step=0.1 on f(x) = -x^2 + 4x):
    python scripts/run_hill_climbing_1d.py

    # 3. Custom Start x & Step Size:
    python scripts/run_hill_climbing_1d.py --start -1.5 --step 0.05

    # 4. Random Starting Point with Seed:
    python scripts/run_hill_climbing_1d.py --random-start --seed 42

    # 5. Step Size Trade-Off Comparison:
    python scripts/run_hill_climbing_1d.py --compare-steps

    # 6. Random-Restart Hill Climbing (Escaping Local Maxima):
    python scripts/run_hill_climbing_1d.py --function double_peak --random-restart --restarts 8

    # 7. Terminal ASCII Trajectory Visualization:
    python scripts/run_hill_climbing_1d.py --visual

    # 8. Optional Challenge: Save Matplotlib Climb Visualization:
    python scripts/run_hill_climbing_1d.py --save-plot reports/hill_climbing_1d.png

    # 9. University Viva Voce Guide & Theoretical Foundations:
    python scripts/run_hill_climbing_1d.py --viva
    python scripts/run_hill_climbing_1d.py --theory

    # 10. Structured JSON Output:
    python scripts/run_hill_climbing_1d.py --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

# Ensure repository root is on sys.path for direct script execution
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.hill_climbing_1d import (
    BENCHMARK_FUNCTIONS,
    DEFAULT_RANDOM_SEED,
    SAMPLE_START_X,
    SAMPLE_STEP_SIZE,
    HillClimbingStrategy,
    compare_step_sizes,
    format_ascii_climb_plot,
    format_climb_trace,
    format_random_restart_summary,
    format_sample_output,
    format_step_size_comparison,
    get_benchmark_spec,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_hill_climbing,
    random_restart_hill_climbing,
    simple_hill_climbing,
    steepest_ascent_hill_climbing,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments for the 1D Hill Climbing runner."""
    parser = argparse.ArgumentParser(
        prog="python scripts/run_hill_climbing_1d.py",
        description="Question 38: Simple Hill Climbing (1D Continuous Optimization)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run canonical sample (Start x=0, Step=0.1) and print exact syllabus output.",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Starting value x_0 (defaults to benchmark default, or 0.0 for quadratic).",
    )
    parser.add_argument(
        "--random-start",
        action="store_true",
        help="Sample starting x uniformly from the benchmark domain using --seed.",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=None,
        help=f"Step size delta for neighbor generation (default: {SAMPLE_STEP_SIZE}).",
    )
    parser.add_argument(
        "--function",
        choices=sorted(BENCHMARK_FUNCTIONS.keys()),
        default="quadratic",
        help="Built-in 1D objective function to maximize (default: quadratic).",
    )
    parser.add_argument(
        "--strategy",
        choices=[s.value for s in HillClimbingStrategy],
        default=HillClimbingStrategy.SIMPLE.value,
        help="Hill climbing neighbor selection variant (default: simple).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for reproducible starts or restarts (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--compare-steps",
        action="store_true",
        help="Compare accuracy and iteration counts across multiple step sizes.",
    )
    parser.add_argument(
        "--random-restart",
        action="store_true",
        help="Run Random-Restart Hill Climbing to overcome local maxima traps.",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=8,
        help="Number of independent restarts when --random-restart is active (default: 8).",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Display an ASCII landscape trajectory plot in the terminal.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Display interactive Matplotlib visualization of the hill climb (Optional Challenge).",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib visualization figure to the specified file path.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Display theoretical foundations for Local Search & Hill Climbing.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Display University Viva Voce examination questions and model answers.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output containing metrics and climb trace.",
    )

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point for the Question 38 CLI experiment runner."""
    args = parse_args(argv)

    # 1. Exact syllabus sample mode
    if args.sample:
        result = simple_hill_climbing(start_x=SAMPLE_START_X, step_size=SAMPLE_STEP_SIZE)
        print(format_sample_output(result))
        return 0

    # 2. Viva Voce guide mode
    if args.viva:
        print("=" * 78)
        print("  UNIVERSITY VIVA VOCE GUIDE: SIMPLE HILL CLIMBING (QUESTION 38)")
        print("=" * 78)
        for idx, qa in enumerate(get_viva_qa_reference(), start=1):
            print(f"\n[Q{idx}] {qa['question']}")
            print(f"Ans: {qa['answer']}")
        print("\n" + "=" * 78)
        return 0

    # 3. Theoretical foundations mode
    if args.theory:
        print(get_theoretical_foundations())
        return 0

    spec = get_benchmark_spec(args.function)
    step_size = args.step if args.step is not None else spec.default_step_size
    strategy = HillClimbingStrategy(args.strategy)

    # 4. Step size trade-off comparison mode
    if args.compare_steps:
        start_val = args.start if args.start is not None else spec.default_start_x
        print("=" * 82)
        print(f"  STEP SIZE TRADE-OFF ANALYSIS - {spec.name.upper()}")
        print("=" * 82)
        print(f"  Formula: {spec.formula}   |   Start x_0 = {start_val}")
        entries = compare_step_sizes(
            objective_fn=spec.fn,
            start_x=start_val,
            true_max_x=spec.known_global_max_x,
            true_max_fx=spec.known_global_max_fx,
            function_name=spec.name,
            formula=spec.formula,
        )
        print(format_step_size_comparison(entries))
        print("\nKey Insight: Halving step_size doubles precision near the peak,")
        print("while doubling iterations O(|x* - x_0| / step_size).")
        return 0

    # 5. Random-Restart Hill Climbing mode
    if args.random_restart:
        rr_result = random_restart_hill_climbing(
            objective_fn=spec.fn,
            bounds=spec.default_bounds,
            num_restarts=args.restarts,
            step_size=step_size,
            strategy=strategy,
            seed=args.seed,
            function_name=spec.name,
            formula=spec.formula,
        )
        print(format_random_restart_summary(rr_result))
        if args.save_plot or args.plot:
            plot_hill_climbing(
                rr_result.best_result,
                objective_fn=spec.fn,
                save_path=args.save_plot,
                show=args.plot,
            )
            if args.save_plot:
                print(f"\nSaved Matplotlib visualization to: {args.save_plot}")
        return 0

    # 6. Standard Single-Run Execution
    if args.random_start:
        start_x: Optional[float] = None
        bounds = spec.default_bounds
    else:
        start_x = args.start if args.start is not None else spec.default_start_x
        bounds = None

    runner = (
        simple_hill_climbing
        if strategy == HillClimbingStrategy.SIMPLE
        else steepest_ascent_hill_climbing
    )
    result = runner(
        objective_fn=spec.fn,
        start_x=start_x,
        step_size=step_size,
        bounds=bounds,
        seed=args.seed,
        function_name=spec.name,
        formula=spec.formula,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_climb_trace(result))

    if args.visual:
        print()
        print(format_ascii_climb_plot(result, objective_fn=spec.fn))

    if args.save_plot or args.plot:
        plot_hill_climbing(
            result,
            objective_fn=spec.fn,
            save_path=args.save_plot,
            show=args.plot,
        )
        if args.save_plot:
            print(f"\nSaved Matplotlib visualization to: {args.save_plot}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
