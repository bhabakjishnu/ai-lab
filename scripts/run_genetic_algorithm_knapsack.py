"""Command-line runner for Question 46: Genetic Algorithm - 0/1 Knapsack Problem."""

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

from src.genetic_algorithm_knapsack import (
    BENCHMARK_CAPACITY,
    BENCHMARK_ITEMS,
    DEFAULT_CAPACITY,
    DEFAULT_CROSSOVER_RATE,
    DEFAULT_ELITISM_COUNT,
    DEFAULT_ITEMS,
    DEFAULT_MAX_GENERATIONS,
    DEFAULT_MUTATION_RATE,
    DEFAULT_PENALTY_FACTOR,
    DEFAULT_POPULATION_SIZE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TOURNAMENT_SIZE,
    CrossoverMethod,
    KnapsackItem,
    PenaltyStrategy,
    SelectionStrategy,
    compare_crossover_methods,
    compare_penalty_strategies,
    format_crossover_comparison_table,
    format_evolution_trace,
    format_knapsack_summary,
    format_penalty_comparison_table,
    format_sample_output,
    get_theoretical_foundations,
    get_viva_qa_reference,
    normalize_items,
    parse_items_spec,
    plot_knapsack_evolution,
    run_knapsack_ga,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 46: GA 0/1 Knapsack Problem."""
    parser = argparse.ArgumentParser(
        description="Question 46: Genetic Algorithm - 0/1 Knapsack Problem"
    )
    parser.add_argument(
        "--items",
        type=str,
        default=None,
        help=(
            "Comma-separated 'weight:value' (or 'name:weight:value') pairs, "
            "e.g. '2:3,3:4,4:5,5:8'."
        ),
    )
    parser.add_argument(
        "-W",
        "--capacity",
        type=float,
        default=None,
        help=f"Maximum knapsack capacity (default: {DEFAULT_CAPACITY}).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Use the 10-item benchmark knapsack instance (Capacity=165).",
    )
    parser.add_argument(
        "-p",
        "--pop-size",
        type=int,
        default=DEFAULT_POPULATION_SIZE,
        help=f"Population size (default: {DEFAULT_POPULATION_SIZE}).",
    )
    parser.add_argument(
        "-m",
        "--mutation-rate",
        type=float,
        default=DEFAULT_MUTATION_RATE,
        help=f"Per-bit mutation rate in [0, 1] (default: {DEFAULT_MUTATION_RATE}).",
    )
    parser.add_argument(
        "-c",
        "--crossover-rate",
        type=float,
        default=DEFAULT_CROSSOVER_RATE,
        help=f"Crossover probability in [0, 1] (default: {DEFAULT_CROSSOVER_RATE}).",
    )
    parser.add_argument(
        "--elitism",
        type=int,
        default=DEFAULT_ELITISM_COUNT,
        help=f"Top chromosomes preserved per generation (default: {DEFAULT_ELITISM_COUNT}).",
    )
    parser.add_argument(
        "--tournament-size",
        type=int,
        default=DEFAULT_TOURNAMENT_SIZE,
        help=f"Tournament size k (default: {DEFAULT_TOURNAMENT_SIZE}).",
    )
    parser.add_argument(
        "-n",
        "--max-generations",
        type=int,
        default=DEFAULT_MAX_GENERATIONS,
        help=f"Maximum evolutionary generations (default: {DEFAULT_MAX_GENERATIONS}).",
    )
    parser.add_argument(
        "--selection",
        type=str,
        choices=[s.value for s in SelectionStrategy],
        default=SelectionStrategy.TOURNAMENT.value,
        help=f"Parent selection strategy (default: {SelectionStrategy.TOURNAMENT.value}).",
    )
    parser.add_argument(
        "--crossover",
        type=str,
        choices=[m.value for m in CrossoverMethod],
        default=CrossoverMethod.SINGLE_POINT.value,
        help=f"Crossover operator (default: {CrossoverMethod.SINGLE_POINT.value}).",
    )
    parser.add_argument(
        "--uniform-crossover",
        action="store_true",
        help="Optional challenge shortcut: use Uniform Crossover instead of Single-Point.",
    )
    parser.add_argument(
        "--penalty",
        type=str,
        choices=[p.value for p in PenaltyStrategy],
        default=PenaltyStrategy.ZERO.value,
        help=f"Penalty strategy for overweight solutions (default: {PenaltyStrategy.ZERO.value}).",
    )
    parser.add_argument(
        "--penalty-factor",
        type=float,
        default=DEFAULT_PENALTY_FACTOR,
        help=f"Penalty multiplier for linear/quadratic penalties (default: {DEFAULT_PENALTY_FACTOR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the syllabus sample (Items=[(2,3),(3,4),(4,5),(5,8)], Cap=5) and print concise output.",
    )
    parser.add_argument(
        "--evolution",
        action="store_true",
        help="Print generation-by-generation evolution trace.",
    )
    parser.add_argument(
        "--compare-crossovers",
        action="store_true",
        help="Optional challenge: compare Single-Point, Two-Point, and Uniform Crossover.",
    )
    parser.add_argument(
        "--compare-penalties",
        action="store_true",
        help="Compare Zero, Linear, and Quadratic penalty functions.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib convergence and feasibility chart to a file.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for GA 0/1 Knapsack optimization.",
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


def _resolve_problem_instance(
    args: argparse.Namespace,
) -> Tuple[Tuple[KnapsackItem, ...], float]:
    """Determine the item list and capacity from CLI arguments."""
    if args.items is not None:
        items = parse_items_spec(args.items)
        capacity = float(args.capacity if args.capacity is not None else DEFAULT_CAPACITY)
        return items, capacity
    if args.benchmark:
        items = normalize_items(BENCHMARK_ITEMS)
        capacity = float(args.capacity if args.capacity is not None else BENCHMARK_CAPACITY)
        return items, capacity
    items = normalize_items(DEFAULT_ITEMS)
    capacity = float(args.capacity if args.capacity is not None else DEFAULT_CAPACITY)
    return items, capacity


def _format_viva_section() -> str:
    """Format viva Q&A pairs for console output."""
    lines = [
        "======================================================================",
        "UNIVERSITY VIVA VOCE GUIDE: GENETIC ALGORITHM - 0/1 KNAPSACK PROBLEM",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 46 Genetic Algorithm 0/1 Knapsack CLI workflow."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    crossover_method = (
        CrossoverMethod.UNIFORM
        if args.uniform_crossover
        else CrossoverMethod(args.crossover)
    )

    if args.compare_crossovers:
        items, capacity = (
            _resolve_problem_instance(args)
            if (args.items is not None or args.benchmark or args.capacity is not None)
            else (normalize_items(BENCHMARK_ITEMS), float(BENCHMARK_CAPACITY))
        )
        results = compare_crossover_methods(
            items=items,
            capacity=capacity,
            population_size=max(args.pop_size, 40),
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {method.value: res.to_dict() for method, res in results.items()},
                    indent=2,
                )
            )
        else:
            print(format_crossover_comparison_table(results))
        return 0

    if args.compare_penalties:
        items, capacity = (
            _resolve_problem_instance(args)
            if (args.items is not None or args.benchmark or args.capacity is not None)
            else (normalize_items(BENCHMARK_ITEMS), float(BENCHMARK_CAPACITY))
        )
        results_pen = compare_penalty_strategies(
            items=items,
            capacity=capacity,
            population_size=max(args.pop_size, 40),
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            penalty_factor=args.penalty_factor,
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        strategy.value: res.to_dict()
                        for strategy, res in results_pen.items()
                    },
                    indent=2,
                )
            )
        else:
            print(format_penalty_comparison_table(results_pen))
        return 0

    if args.sample:
        result = run_knapsack_ga(
            items=DEFAULT_ITEMS,
            capacity=DEFAULT_CAPACITY,
            crossover_method=crossover_method,
            seed=args.seed,
        )
        print(format_sample_output(result))
        if args.evolution:
            print()
            print(format_evolution_trace(result, max_rows=20))
        return 0

    items, capacity = _resolve_problem_instance(args)
    result = run_knapsack_ga(
        items=items,
        capacity=capacity,
        population_size=args.pop_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        elitism_count=args.elitism,
        tournament_size=args.tournament_size,
        max_generations=args.max_generations,
        selection_strategy=SelectionStrategy(args.selection),
        crossover_method=crossover_method,
        penalty_strategy=PenaltyStrategy(args.penalty),
        penalty_factor=args.penalty_factor,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_knapsack_summary(result))

    if args.evolution:
        print()
        print(format_evolution_trace(result, max_rows=25))

    if args.save_plot:
        saved = plot_knapsack_evolution(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
