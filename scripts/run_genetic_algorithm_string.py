"""Command-line runner for Question 45: Genetic Algorithm - Target String Matching."""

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

from src.genetic_algorithm_string import (
    DEFAULT_CROSSOVER_RATE,
    DEFAULT_ELITISM_COUNT,
    DEFAULT_MAX_GENERATIONS,
    DEFAULT_MUTATION_RATE,
    DEFAULT_POPULATION_SIZE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TARGET,
    DEFAULT_TOURNAMENT_SIZE,
    CrossoverMethod,
    SelectionStrategy,
    compare_mutation_rates,
    compare_selection_strategies,
    format_evolution_trace,
    format_ga_summary,
    format_mutation_comparison_table,
    format_sample_output,
    format_strategy_comparison_table,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_ga_evolution,
    run_genetic_algorithm,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 45: GA Target String Matching."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 45: Genetic Algorithm - Target String Matching"
        )
    )
    parser.add_argument(
        "-t",
        "--target",
        type=str,
        default=DEFAULT_TARGET,
        help=f"Target string to match (default: {DEFAULT_TARGET!r}).",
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
        help=f"Per-character mutation rate in [0, 1] (default: {DEFAULT_MUTATION_RATE}).",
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
        help=f"Number of top individuals preserved per generation (default: {DEFAULT_ELITISM_COUNT}).",
    )
    parser.add_argument(
        "--tournament-size",
        type=int,
        default=DEFAULT_TOURNAMENT_SIZE,
        help=f"Tournament size k for tournament selection (default: {DEFAULT_TOURNAMENT_SIZE}).",
    )
    parser.add_argument(
        "-n",
        "--max-generations",
        type=int,
        default=DEFAULT_MAX_GENERATIONS,
        help=f"Maximum generations before stopping (default: {DEFAULT_MAX_GENERATIONS}).",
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
        "--charset",
        type=str,
        default=None,
        help="Optional explicit character alphabet; inferred automatically if omitted.",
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
        help="Run the syllabus sample (Target='HELLO', Pop=100, Mut=0.01) and print concise output.",
    )
    parser.add_argument(
        "--evolution",
        action="store_true",
        help="Optional challenge: print the best string of each generation.",
    )
    parser.add_argument(
        "--compare-strategies",
        action="store_true",
        help="Compare Tournament, Roulette, and Rank parent selection strategies.",
    )
    parser.add_argument(
        "--compare-mutations",
        action="store_true",
        help="Benchmark multiple mutation rates (0.0, 0.005, 0.01, 0.05, 0.2).",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib fitness and diversity evolution chart to a file.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Genetic Algorithm string matching.",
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
        "UNIVERSITY VIVA VOCE GUIDE: GENETIC ALGORITHM - TARGET STRING MATCHING",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 45 Genetic Algorithm CLI workflow."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.compare_strategies:
        results = compare_selection_strategies(
            target=args.target,
            population_size=args.pop_size,
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {strategy.value: res.to_dict() for strategy, res in results.items()},
                    indent=2,
                )
            )
        else:
            print(format_strategy_comparison_table(results))
        return 0

    if args.compare_mutations:
        results_list = compare_mutation_rates(
            target=args.target,
            population_size=args.pop_size,
            max_generations=args.max_generations,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps([res.to_dict() for res in results_list], indent=2))
        else:
            print(format_mutation_comparison_table(results_list))
        return 0

    if args.sample:
        result = run_genetic_algorithm(
            target=DEFAULT_TARGET,
            population_size=DEFAULT_POPULATION_SIZE,
            mutation_rate=DEFAULT_MUTATION_RATE,
            seed=args.seed,
        )
        print(format_sample_output(result))
        if args.evolution:
            print()
            print(format_evolution_trace(result))
        return 0

    result = run_genetic_algorithm(
        target=args.target,
        population_size=args.pop_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        elitism_count=args.elitism,
        tournament_size=args.tournament_size,
        max_generations=args.max_generations,
        selection_strategy=SelectionStrategy(args.selection),
        crossover_method=CrossoverMethod(args.crossover),
        charset=args.charset,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_ga_summary(result))

    if args.evolution:
        print()
        print(format_evolution_trace(result))

    if args.save_plot:
        saved = plot_ga_evolution(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
