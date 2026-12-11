"""Command-line runner for Question 50: Online DFS Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

# Ensure repository root is importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.online_dfs_agent import (
    BENCHMARK_GRAPHS,
    BRANCHING_MAZE_ASCII,
    DEFAULT_GOAL_NODE,
    DEFAULT_SAMPLE_GRAPH,
    DEFAULT_START_NODE,
    SAMPLE_MAZE_ASCII,
    HiddenGraphEnvironment,
    OnlineDFSAgent,
    OnlineDFSMode,
    compare_online_vs_offline,
    format_benchmark_table,
    format_maze_ascii,
    format_move_trace,
    format_sample_output,
    format_simulation_summary,
    get_theoretical_foundations,
    get_viva_qa_reference,
    parse_edge_list_string,
    plot_online_dfs_results,
    run_online_dfs_maze,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line options for Question 50."""
    parser = argparse.ArgumentParser(
        description="Question 50: Online Depth-First Search (Online DFS) Agent"
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help=f"Starting node label (default: {DEFAULT_START_NODE}).",
    )
    parser.add_argument(
        "--goal",
        type=str,
        default=None,
        help=f"Goal node label (default: {DEFAULT_GOAL_NODE}).",
    )
    parser.add_argument(
        "--explore-all",
        action="store_true",
        help="Explore the entire reachable graph instead of stopping at a goal node.",
    )
    parser.add_argument(
        "--edges",
        type=str,
        default=None,
        help="Custom hidden edges as comma-separated pairs (e.g., 'A-B,A-C,B-D,B-C,C-E').",
    )
    parser.add_argument(
        "--directed",
        action="store_true",
        help="Treat graph edges as directed (useful for testing non-safely-explorable traps).",
    )
    parser.add_argument(
        "--graph",
        choices=sorted(BENCHMARK_GRAPHS.keys()),
        default="sample",
        help="Built-in hidden graph preset (default: sample).",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in OnlineDFSMode],
        default=OnlineDFSMode.VISITED_AWARE.value,
        help="Online DFS execution mode: visited_aware (default) or aima_opaque.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Print only the concise Question 50 sample output line.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print step-by-step physical movement and unbacktracked stack trace.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare Online DFS vs Offline Optimal BFS across all built-in topologies.",
    )
    parser.add_argument(
        "--maze",
        action="store_true",
        help="Run the Optional Challenge: Online DFS on a 2D unknown maze.",
    )
    parser.add_argument(
        "--branching-maze",
        action="store_true",
        help="Use the larger 5x7 branching maze for --maze.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Save 4-panel Matplotlib visualization to the given path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit simulation telemetry in JSON format.",
    )
    parser.add_argument(
        "--theory",
        action="store_true",
        help="Print theoretical foundations for Question 50 and exit.",
    )
    parser.add_argument(
        "--viva",
        action="store_true",
        help="Print university viva voce Q&A reference and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the Question 50 Online DFS Agent CLI."""
    args = parse_args(argv)

    if args.theory:
        print(get_theoretical_foundations())
        return 0

    if args.viva:
        print("UNIVERSITY VIVA VOCE REFERENCE: QUESTION 50")
        print("=" * 74)
        for idx, item in enumerate(get_viva_qa_reference(), start=1):
            print(f"Q{idx}. {item['question']}")
            print(f"A{idx}. {item['answer']}\n")
        return 0

    if args.maze:
        maze_lines = BRANCHING_MAZE_ASCII if args.branching_maze else SAMPLE_MAZE_ASCII
        maze_result = run_online_dfs_maze(maze_lines)
        if args.json:
            print(json.dumps(maze_result.to_dict(), indent=2))
        else:
            print(format_maze_ascii(maze_result))
        return 0

    mode = OnlineDFSMode(args.mode)

    if args.edges:
        edges = parse_edge_list_string(args.edges)
        env = HiddenGraphEnvironment.from_edges(edges, directed=args.directed)
        start = args.start or edges[0][0]
        goal = None if args.explore_all else (args.goal or DEFAULT_GOAL_NODE)
    else:
        spec = BENCHMARK_GRAPHS[args.graph]
        if args.graph == "sample" and not args.directed:
            env = HiddenGraphEnvironment(DEFAULT_SAMPLE_GRAPH, directed=False)
        else:
            env = HiddenGraphEnvironment.from_edges(
                spec["edges"],
                directed=bool(args.directed or spec["directed"]),
            )
        start = args.start or spec["start"]
        goal = None if args.explore_all else (args.goal or spec["goal"])

    agent = OnlineDFSAgent(env, start=start, mode=mode)
    result = agent.search(goal=goal)

    benchmarks = compare_online_vs_offline(mode=mode) if args.compare else None

    if args.json:
        payload = result.to_dict()
        if benchmarks is not None:
            payload["benchmarks"] = [entry.to_dict() for entry in benchmarks]
        print(json.dumps(payload, indent=2))
        return 0

    if args.sample:
        print(format_sample_output(result))
        if args.trace:
            print()
            print(format_move_trace(result))
        return 0

    print(format_simulation_summary(result))

    if args.trace:
        print()
        print(format_move_trace(result))

    if benchmarks is not None:
        print()
        print(format_benchmark_table(benchmarks))

    if args.save_plot:
        saved = plot_online_dfs_results(
            result,
            environment=env,
            benchmarks=benchmarks,
            save_path=args.save_plot,
            show=False,
        )
        print(f"Saved Matplotlib visualization to: {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
