"""Command-line runner for Question 44: TSP using Simulated Annealing."""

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

from src.tsp_simulated_annealing import (
    DEFAULT_ALPHA,
    DEFAULT_INITIAL_TEMP,
    DEFAULT_MAP_BOUNDS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MIN_TEMP,
    DEFAULT_NUM_CITIES,
    DEFAULT_RANDOM_SEED,
    MAX_BRUTE_FORCE_CITIES,
    CoolingSchedule,
    NeighborMove,
    brute_force_optimal_tsp,
    compare_neighbor_strategies,
    format_ascii_tour_map,
    format_sample_output,
    format_strategy_comparison_table,
    format_tour_path,
    format_tsp_summary,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_tsp_route,
    solve_tsp_simulated_annealing,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 44: TSP using Simulated Annealing."""
    parser = argparse.ArgumentParser(
        description=(
            "Question 44: Traveling Salesperson Problem (TSP) using Simulated Annealing"
        )
    )
    parser.add_argument(
        "-c",
        "--cities",
        type=int,
        default=DEFAULT_NUM_CITIES,
        help=f"Number of cities N (default: {DEFAULT_NUM_CITIES}).",
    )
    parser.add_argument(
        "--bounds",
        nargs=2,
        type=float,
        metavar=("MIN_COORD", "MAX_COORD"),
        default=list(DEFAULT_MAP_BOUNDS),
        help=(
            f"2D coordinate map bounds [min, max] "
            f"(default: {DEFAULT_MAP_BOUNDS[0]} {DEFAULT_MAP_BOUNDS[1]})."
        ),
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
        help=f"Minimum temperature threshold (default: {DEFAULT_MIN_TEMP}).",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        choices=[s.value for s in CoolingSchedule],
        default=CoolingSchedule.GEOMETRIC.value,
        help=f"Cooling schedule (default: {CoolingSchedule.GEOMETRIC.value}).",
    )
    parser.add_argument(
        "--move",
        type=str,
        choices=[m.value for m in NeighborMove],
        default=NeighborMove.SWAP.value,
        help=f"Permutation neighborhood operator (default: {NeighborMove.SWAP.value}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help=f"Random seed for city generation and SA moves (default: {DEFAULT_RANDOM_SEED}).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run the 10-city syllabus sample and print initial vs optimized distance.",
    )
    parser.add_argument(
        "--compare-moves",
        action="store_true",
        help="Benchmark Swap, 2-Opt, and Insert permutation neighborhood operators.",
    )
    parser.add_argument(
        "--exact-check",
        action="store_true",
        help=(
            f"Verify SA distance against brute-force global optimum "
            f"(supported for N <= {MAX_BRUTE_FORCE_CITIES})."
        ),
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Display an ASCII 2D city map showing the optimized visit order.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional challenge: save Matplotlib 2D route & convergence plot.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for TSP & Simulated Annealing.",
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
        "UNIVERSITY VIVA VOCE GUIDE: TSP USING SIMULATED ANNEALING",
        "======================================================================",
    ]
    for idx, qa in enumerate(get_viva_qa_reference(), start=1):
        lines.append(f"Q{idx}: {qa['question']}")
        lines.append(f"A{idx}: {qa['answer']}")
        lines.append("")
    lines.append("======================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 44 TSP Simulated Annealing CLI workflow."""
    args = parse_args(argv)
    bounds = (float(args.bounds[0]), float(args.bounds[1]))

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print(_format_viva_section())
        return 0

    if args.compare_moves:
        rows = compare_neighbor_strategies(
            num_cities=args.cities,
            initial_temp=args.temp,
            alpha=args.alpha,
            min_temp=args.min_temp,
            max_iterations=args.max_iterations,
            base_seed=args.seed,
        )
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(format_strategy_comparison_table(rows))
        return 0

    if args.sample:
        result = solve_tsp_simulated_annealing(
            num_cities=DEFAULT_NUM_CITIES,
            bounds=DEFAULT_MAP_BOUNDS,
            initial_temp=DEFAULT_INITIAL_TEMP,
            alpha=DEFAULT_ALPHA,
            min_temp=DEFAULT_MIN_TEMP,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            cooling_schedule=CoolingSchedule.GEOMETRIC,
            neighbor_move=NeighborMove.SWAP,
            seed=args.seed,
        )
        print(format_sample_output(result))
        return 0

    result = solve_tsp_simulated_annealing(
        num_cities=args.cities,
        bounds=bounds,
        initial_temp=args.temp,
        alpha=args.alpha,
        min_temp=args.min_temp,
        max_iterations=args.max_iterations,
        cooling_schedule=CoolingSchedule(args.schedule),
        neighbor_move=NeighborMove(args.move),
        seed=args.seed,
    )

    if args.json:
        payload = result.to_dict()
        if args.exact_check:
            opt_tour, opt_dist = brute_force_optimal_tsp(result.distance_matrix)
            payload["exact_optimal_tour"] = list(opt_tour)
            payload["exact_optimal_distance"] = opt_dist
            payload["optimality_gap_pct"] = (
                100.0 * (result.best_distance - opt_dist) / opt_dist
                if opt_dist > 0.0
                else 0.0
            )
        print(json.dumps(payload, indent=2))
        return 0

    print(format_tsp_summary(result))

    if args.exact_check:
        opt_tour, opt_dist = brute_force_optimal_tsp(result.distance_matrix)
        gap_pct = (
            100.0 * (result.best_distance - opt_dist) / opt_dist
            if opt_dist > 0.0
            else 0.0
        )
        print()
        print(f"Exact Brute-Force Optimum : {opt_dist:.4f} (gap: {gap_pct:.2f}%)")
        print(f"Exact Optimal Route       : {format_tour_path(opt_tour, result.cities)}")

    if args.visual:
        print()
        print(format_ascii_tour_map(result))

    if args.save_plot:
        saved = plot_tsp_route(result, save_path=args.save_plot, show=False)
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
