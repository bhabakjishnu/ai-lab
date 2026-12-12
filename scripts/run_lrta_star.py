"""Command-line runner for Question 51: Learning Real-Time A* (LRTA*) Base Algorithm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

# Ensure repository root is importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.lrta_star import (
    BENCHMARK_GRAPHS,
    DEFAULT_GOAL_NODE,
    DEFAULT_INITIAL_H,
    DEFAULT_SIMPLE_GRAPH,
    DEFAULT_START_NODE,
    SAMPLE_GRID_ASCII,
    TieBreakStrategy,
    format_grid_ascii,
    format_h_table_comparison,
    format_multi_trial_table,
    format_sample_output,
    format_simulation_summary,
    format_step_trace,
    get_theoretical_foundations,
    get_viva_qa_reference,
    normalize_weighted_graph,
    parse_edge_list_string,
    parse_initial_h_string,
    plot_lrta_star_results,
    run_lrta_star,
    run_lrta_star_grid,
    run_lrta_star_trials,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for Question 51."""
    parser = argparse.ArgumentParser(
        description="Question 51: Learning Real-Time A* (LRTA*) Base Algorithm"
    )
    parser.add_argument(
        "--graph",
        choices=sorted(BENCHMARK_GRAPHS.keys()),
        default="simple",
        help="Built-in graph preset (default: simple).",
    )
    parser.add_argument(
        "--edges",
        type=str,
        default=None,
        help="Custom edges as comma-separated pairs (e.g. 'A-B:1,A-C:2,B-D:1,C-E:1,E-G:1').",
    )
    parser.add_argument(
        "--directed",
        action="store_true",
        help="Treat --edges as directed edges.",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help=f"Start node label (default: {DEFAULT_START_NODE}).",
    )
    parser.add_argument(
        "--goal",
        type=str,
        default=None,
        help=f"Goal node label (default: {DEFAULT_GOAL_NODE}).",
    )
    parser.add_argument(
        "--initial-h",
        type=str,
        default=None,
        help="Custom initial H values (e.g. 'A:1,B:1,C:2,D:1,E:1,G:0').",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run Sample Input mode: 2D Grid World with Obstacles and Manhattan initial H.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of repeated trials with shared learned H table (Optional Challenge).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Safety maximum steps per episode (default: 1000).",
    )
    parser.add_argument(
        "--tie-break",
        choices=[t.value for t in TieBreakStrategy],
        default=TieBreakStrategy.NEIGHBOR_ORDER.value,
        help="Deterministic neighbor tie-breaking order.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Print concise Question 51 sample output (Path and Reached Goal / Updated H table).",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print step-by-step lookahead evaluation and H(S) mutation trace.",
    )
    parser.add_argument(
        "--compare-h",
        action="store_true",
        help="Print side-by-side Initial H vs Updated H table.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save 4-panel Matplotlib diagnostic visualization to the specified path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit simulation telemetry as JSON.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Question 51 and exit.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Print university viva voce Q&A reference and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 51 LRTA* CLI."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print("UNIVERSITY VIVA VOCE REFERENCE: QUESTION 51")
        print("=" * 76)
        for idx, item in enumerate(get_viva_qa_reference(), start=1):
            print(f"Q{idx}. {item['question']}")
            print(f"A{idx}. {item['answer']}\n")
        return 0

    tie_break = TieBreakStrategy(args.tie_break)

    if args.grid:
        grid_result = run_lrta_star_grid(
            SAMPLE_GRID_ASCII,
            num_trials=args.trials,
            max_steps=args.max_steps,
            tie_break=tie_break,
        )
        if args.json:
            print(json.dumps(grid_result.to_dict(), indent=2))
            return 0
        if args.sample:
            print(format_sample_output(grid_result.search_result))
            return 0

        print(format_grid_ascii(grid_result))
        if args.trace:
            print()
            print(format_step_trace(grid_result.search_result))
        if grid_result.multi_trial_result is not None:
            print()
            print(format_multi_trial_table(grid_result.multi_trial_result))
        if args.save_plot:
            saved = plot_lrta_star_results(
                grid_result.search_result,
                multi_trial=grid_result.multi_trial_result,
                grid_result=grid_result,
                save_path=args.save_plot,
                show=False,
            )
            print(f"Saved Matplotlib visualization to: {saved}")
        return 0

    custom_h: Optional[Dict[str, float]] = (
        parse_initial_h_string(args.initial_h) if args.initial_h else None
    )

    if args.edges:
        edges = parse_edge_list_string(args.edges)
        adj = normalize_weighted_graph(edges=edges, directed=args.directed)
        start = args.start or edges[0][0]
        goal = args.goal or DEFAULT_GOAL_NODE
        initial_h = custom_h
    else:
        spec = BENCHMARK_GRAPHS[args.graph]
        if args.graph == "simple" and not args.directed:
            adj = DEFAULT_SIMPLE_GRAPH
        else:
            adj = normalize_weighted_graph(
                edges=spec["edges"],
                directed=bool(args.directed or spec["directed"]),
            )
        start = args.start or spec["start"]
        goal = args.goal or spec["goal"]
        initial_h = custom_h if custom_h is not None else dict(spec["initial_h"])

    result = run_lrta_star(
        graph=adj,
        start=start,
        goal=goal,
        initial_h=initial_h,
        max_steps=args.max_steps,
        tie_break=tie_break,
    )

    multi_result = (
        run_lrta_star_trials(
            graph=adj,
            start=start,
            goal=goal,
            initial_h=initial_h,
            num_trials=args.trials,
            max_steps=args.max_steps,
            tie_break=tie_break,
        )
        if args.trials > 1
        else None
    )

    if args.json:
        payload = result.to_dict()
        if multi_result is not None:
            payload["multi_trial"] = multi_result.to_dict()
        print(json.dumps(payload, indent=2))
        return 0

    if args.sample:
        print(format_sample_output(result))
        if args.trace:
            print()
            print(format_step_trace(result))
        return 0

    print(format_simulation_summary(result))

    if args.trace:
        print()
        print(format_step_trace(result))

    if args.compare_h:
        print()
        print(format_h_table_comparison(result.initial_h, result.final_h))

    if multi_result is not None:
        print()
        print(format_multi_trial_table(multi_result))

    if args.save_plot:
        saved = plot_lrta_star_results(
            result,
            graph=adj,
            multi_trial=multi_result,
            save_path=args.save_plot,
            show=False,
        )
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
