"""Command-line runner for Question 47: Genetic Algorithm - N-Queens."""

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

from src.genetic_algorithm_n_queens import (
    DEFAULT_BOARD_SIZE,
    DEFAULT_CROSSOVER_RATE,
    DEFAULT_ELITISM_COUNT,
    DEFAULT_MAX_GENERATIONS,
    DEFAULT_MUTATION_RATE,
    DEFAULT_POPULATION_SIZE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TOURNAMENT_SIZE,
    CrossoverMethod,
    RepresentationMode,
    SelectionStrategy,
    compare_crossover_methods,
    compare_representations,
    compare_selection_strategies,
    format_crossover_comparison_table,
    format_evolution_trace,
    format_nqueens_summary,
    format_representation_comparison_table,
    format_sample_output,
    format_selection_comparison_table,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_nqueens_evolution,
    run_nqueens_ga,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 47: Genetic Algorithm - N-Queens."""
    parser = argparse.ArgumentParser(
        description="Question 47: Genetic Algorithm - N-Queens"
    )
    parser.add_argument(
        "-N",
        "--board-size",
        type=int,
        default=DEFAULT_BOARD_SIZE,
        help=f"Board dimension N (number of queens, default: {DEFAULT_BOARD_SIZE}).",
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
        help=f"Per-offspring mutation probability in [0, 1] (default: {DEFAULT_MUTATION_RATE}).",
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
        "--representation",
        type=str,
        choices=[mode.value for mode in RepresentationMode],
        default=RepresentationMode.STANDARD.value,
        help=f"Chromosome encoding mode (default: {RepresentationMode.STANDARD.value}).",
    )
    parser.add_argument(
        "--permutation",
        action="store_true",
        help="Optional challenge shortcut: use permutation encoding (N! search space).",
    )
    parser.add_argument(
        "--selection",
        type=str,
        choices=[strategy.value for strategy in SelectionStrategy],
        default=SelectionStrategy.TOURNAMENT.value,
        help=f"Parent selection strategy (default: {SelectionStrategy.TOURNAMENT.value}).",
    )
    parser.add_argument(
        "--crossover",
        type=str,
        choices=[method.value for method in CrossoverMethod],
        default=None,
        help="Crossover operator (defaults to single_point for standard, order for permutation).",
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
        help="Run the syllabus sample (N=8, Pop=500) and print concise output.",
    )
    parser.add_argument(
        "--evolution",
        action="store_true",
        help="Print generation-by-generation evolution trace.",
    )
    parser.add_argument(
        "--compare-representations",
        action="store_true",
        help="Optional challenge: compare Standard (N^N) vs Permutation (N!) encodings.",
    )
    parser.add_argument(
        "--compare-selections",
        action="store_true",
        help="Compare Tournament, Roulette Wheel, and Rank parent selection.",
    )
    parser.add_argument(
        "--compare-crossovers",
        action="store_true",
        help="Compare crossover operators compatible with the chosen representation.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save Matplotlib N-Queens board and convergence chart to a file.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for N-Queens Genetic Algorithm.",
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
        "UNIVERSITY VIVA VOCE GUIDE: GENETIC ALGORITHM - N-QUEENS",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 47 Genetic Algorithm N-Queens CLI workflow."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    representation = (
        RepresentationMode.PERMUTATION
        if args.permutation
        else RepresentationMode(args.representation)
    )
    crossover_method = CrossoverMethod(args.crossover) if args.crossover is not None else None

    if args.compare_representations:
        results_rep = compare_representations(
            board_size=args.board_size,
            population_size=args.pop_size,
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            selection_strategy=SelectionStrategy(args.selection),
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {mode.value: res.to_dict() for mode, res in results_rep.items()},
                    indent=2,
                )
            )
        else:
            print(format_representation_comparison_table(results_rep))
        return 0

    if args.compare_selections:
        results_sel = compare_selection_strategies(
            board_size=args.board_size,
            population_size=args.pop_size,
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            representation=representation,
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {strat.value: res.to_dict() for strat, res in results_sel.items()},
                    indent=2,
                )
            )
        else:
            print(format_selection_comparison_table(results_sel))
        return 0

    if args.compare_crossovers:
        results_cross = compare_crossover_methods(
            board_size=args.board_size,
            population_size=args.pop_size,
            mutation_rate=args.mutation_rate,
            max_generations=args.max_generations,
            representation=representation,
            seed=args.seed,
        )
        if args.json:
            print(
                json.dumps(
                    {method.value: res.to_dict() for method, res in results_cross.items()},
                    indent=2,
                )
            )
        else:
            print(format_crossover_comparison_table(results_cross))
        return 0

    if args.sample:
        result = run_nqueens_ga(
            board_size=DEFAULT_BOARD_SIZE,
            population_size=DEFAULT_POPULATION_SIZE,
            representation=representation,
            crossover_method=crossover_method,
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
            return 0
        print(format_sample_output(result))
        if args.evolution:
            print()
            print(format_evolution_trace(result, max_rows=20))
        return 0

    result = run_nqueens_ga(
        board_size=args.board_size,
        population_size=args.pop_size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        elitism_count=args.elitism,
        tournament_size=args.tournament_size,
        max_generations=args.max_generations,
        representation=representation,
        selection_strategy=SelectionStrategy(args.selection),
        crossover_method=crossover_method,
        seed=args.seed,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    print(format_nqueens_summary(result))

    if args.evolution:
        print()
        print(format_evolution_trace(result, max_rows=25))

    if args.save_plot:
        saved = plot_nqueens_evolution(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
