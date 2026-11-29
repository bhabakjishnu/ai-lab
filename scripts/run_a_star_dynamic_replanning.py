"""Command-Line Interface and Experiment Runner for Dynamic A* Replanning (Question 36).

Practical Type: Simulation
Difficulty: 🔴 Expert
Syllabus Area: Informed Search and Heuristics

Problem Statement:
    Implement an A* pathfinding agent in a grid that initially assumes unknown terrain
    is open. As it moves along its planned path, it may 'discover' an obstacle not on
    its map. When this happens, it must update its map and recalculate the A* path
    from its current position.

Task Requirements:
    1. Maintain 'True Map' (hidden) and 'Agent Map' (initially empty).
    2. Agent plans path on Agent Map.
    3. Agent executes path step-by-step.
    4. If an obstacle is encountered in True Map, update Agent Map and replan.
    5. Constraints / Conditions: Replan only when blocked.
    6. Expected Output: Trace of agent's movement and replanning events.
    7. Optional Challenge: Implement canonical D* Lite logic instead of naive replanning.

Usage Examples:
    # 1. Exact Syllabus Sample Output:
    python scripts/run_a_star_dynamic_replanning.py --sample

    # 2. Detailed Human-Readable Trace:
    python scripts/run_a_star_dynamic_replanning.py

    # 3. Side-by-Side True Map vs Agent Map Visualization:
    python scripts/run_a_star_dynamic_replanning.py --dual-map

    # 4. Multi-Algorithm Benchmark (Iterative A* vs D* Lite):
    python scripts/run_a_star_dynamic_replanning.py --compare

    # 5. Canonical Benchmark Suite (Sample, Complex Maze, Corridor Trap, Unreachable):
    python scripts/run_a_star_dynamic_replanning.py --benchmarks

    # 6. Execute D* Lite (Incremental Search):
    python scripts/run_a_star_dynamic_replanning.py --dstar

    # 7. Terminal ASCII Step-by-Step Animation:
    python scripts/run_a_star_dynamic_replanning.py --animate --delay 0.05

    # 8. University Viva Voce Examination Preparation Guide:
    python scripts/run_a_star_dynamic_replanning.py --viva

    # 9. Theoretical Foundations Analysis:
    python scripts/run_a_star_dynamic_replanning.py --theory

    # 10. Structured JSON Output:
    python scripts/run_a_star_dynamic_replanning.py --json

    # 11. Custom Grid Navigation:
    python scripts/run_a_star_dynamic_replanning.py --grid ". . .\n. X .\n. . ." --start 0,0 --goal 2,2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is on sys.path for direct script execution
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.a_star_dynamic_replanning import (
    COMPLEX_GOAL,
    COMPLEX_START,
    COMPLEX_TRUE_MAP,
    CORRIDOR_TRAP_GOAL,
    CORRIDOR_TRAP_START,
    CORRIDOR_TRAP_TRUE_MAP,
    SAMPLE_GOAL,
    SAMPLE_OUTPUT,
    SAMPLE_START,
    SAMPLE_TRUE_MAP,
    UNREACHABLE_GOAL,
    UNREACHABLE_START,
    UNREACHABLE_TRUE_MAP,
    AlgorithmComparisonResult,
    DynamicReplanningResult,
    Grid,
    GridCoordinate,
    ReplanningAlgorithm,
    compare_iterative_astar_vs_dstar_lite,
    format_comparison_table,
    format_sample_trace,
    format_step_trace,
    generate_animation_frames,
    get_theoretical_foundations,
    get_viva_qa_reference,
    parse_grid,
    render_dual_map_view,
    simulate_dynamic_replanning,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for dynamic A* replanning simulation."""
    parser = argparse.ArgumentParser(
        description="A* Search with Dynamic Map Updates (Iterative Replanning & D* Lite)"
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--sample",
        action="store_true",
        help="Print exact syllabus sample output (Moved to (2,2). Obstacle detected at (2,3). Replanning...)",
    )
    mode_group.add_argument(
        "--compare",
        action="store_true",
        help="Run comparative benchmark between Iterative A* and D* Lite",
    )
    mode_group.add_argument(
        "--benchmarks",
        action="store_true",
        help="Execute the full canonical benchmark suite",
    )
    mode_group.add_argument(
        "--dual-map",
        action="store_true",
        help="Display side-by-side True Physical Map vs Agent Belief Map",
    )
    mode_group.add_argument(
        "--animate",
        action="store_true",
        help="Animate agent movement and map discovery step-by-step",
    )
    mode_group.add_argument(
        "--viva",
        action="store_true",
        help="Display University Viva Voce examination questions & answers",
    )
    mode_group.add_argument(
        "--theory",
        action="store_true",
        help="Display theoretical analysis of Freespace Assumption and D* Lite",
    )
    mode_group.add_argument(
        "--json",
        action="store_true",
        help="Output full simulation results as structured JSON",
    )

    parser.add_argument(
        "--dstar",
        action="store_true",
        help="Use D* Lite incremental heuristic search algorithm instead of Iterative A*",
    )
    parser.add_argument(
        "--astar",
        action="store_true",
        help="Use Iterative A* replanning (default)",
    )
    parser.add_argument(
        "--grid",
        type=str,
        default=None,
        help="Custom grid as multiline ASCII string or comma-separated rows",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Starting coordinate formatted as 'r,c' (e.g., '2,1')",
    )
    parser.add_argument(
        "--goal",
        type=str,
        default=None,
        help="Goal coordinate formatted as 'r,c' (e.g., '2,4')",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.03,
        help="Animation delay in seconds between frames (default: 0.03s)",
    )
    parser.add_argument(
        "--sensing-radius",
        type=int,
        default=1,
        help="Sensing radius around the agent (default: 1)",
    )

    return parser.parse_args(argv)


def run_benchmarks() -> None:
    """Execute all four canonical benchmark maps."""
    benchmarks = [
        ("Syllabus Sample Input (5x5)", SAMPLE_TRUE_MAP, SAMPLE_START, SAMPLE_GOAL),
        ("Corridor Trap Benchmark (5x5)", CORRIDOR_TRAP_TRUE_MAP, CORRIDOR_TRAP_START, CORRIDOR_TRAP_GOAL),
        ("Complex Maze with Dead-Ends (7x7)", COMPLEX_TRUE_MAP, COMPLEX_START, COMPLEX_GOAL),
        ("Unreachable Enclosed Goal (5x5)", UNREACHABLE_TRUE_MAP, UNREACHABLE_START, UNREACHABLE_GOAL),
    ]

    print("=" * 76)
    print("  CANONICAL DYNAMIC PATHFINDING BENCHMARK SUITE")
    print("=" * 76)

    for name, true_grid, start, goal in benchmarks:
        print(f"\n>>> Running Benchmark: {name}")
        print(f"    Start: {start}  -->  Goal: {goal}")
        comp = compare_iterative_astar_vs_dstar_lite(true_grid, start, goal)
        print(format_comparison_table(comp))


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point for the dynamic A* replanning CLI runner."""
    args = parse_args(argv)

    # 1. Exact Sample Mode
    if args.sample:
        # Run standard sample
        res = simulate_dynamic_replanning(
            SAMPLE_TRUE_MAP,
            SAMPLE_START,
            SAMPLE_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )
        print(format_sample_trace(res))
        return

    # 2. Theory Mode
    if args.theory:
        print(get_theoretical_foundations())
        return

    # 3. Viva Voce Mode
    if args.viva:
        print(get_viva_qa_reference())
        return

    # 4. Canonical Benchmark Suite Mode
    if args.benchmarks:
        run_benchmarks()
        return

    # Determine Grid, Start, Goal
    if args.grid is not None:
        grid, det_start, det_goal = parse_grid(args.grid)
        start_coord = det_start
        goal_coord = det_goal
    else:
        grid = SAMPLE_TRUE_MAP
        start_coord = SAMPLE_START
        goal_coord = SAMPLE_GOAL

    if args.start is not None:
        parts = [int(p.strip()) for p in args.start.split(",")]
        start_coord = (parts[0], parts[1])
    if args.goal is not None:
        parts = [int(p.strip()) for p in args.goal.split(",")]
        goal_coord = (parts[0], parts[1])

    if start_coord is None or goal_coord is None:
        start_coord = (0, 0)
        goal_coord = (len(grid) - 1, len(grid[0]) - 1)

    # 5. Comparative Benchmark Mode
    if args.compare:
        comp = compare_iterative_astar_vs_dstar_lite(
            grid, start_coord, goal_coord, sensing_radius=args.sensing_radius
        )
        print(format_comparison_table(comp))
        return

    # Select Algorithm
    algo = ReplanningAlgorithm.DSTAR_LITE if args.dstar else ReplanningAlgorithm.ITERATIVE_ASTAR

    result = simulate_dynamic_replanning(
        true_map=grid,
        start=start_coord,
        goal=goal_coord,
        algorithm=algo,
        sensing_radius=args.sensing_radius,
    )

    # 6. JSON Export Mode
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    # 7. Animation Mode
    if args.animate:
        frames = generate_animation_frames(result)
        for frame in frames:
            print(frame)
            time.sleep(args.delay)
        return

    # 8. Dual Map Mode
    if args.dual_map:
        print(
            render_dual_map_view(
                true_map=result.true_map,
                agent_map=result.final_agent_map,
                agent_pos=result.start,
                goal=result.goal,
                trajectory=result.trajectory,
            )
        )
        print(f"\nFinal Outcome: {'SUCCESS' if result.success else 'FAILED'}")
        print(f"Total Steps: {result.total_steps}  |  Replans: {result.replan_count}")
        return

    # Default: Standard Step Trace + Dual Map
    print(format_step_trace(result, verbose=True))
    print("\nFinal State Map Comparison:")
    print(
        render_dual_map_view(
            true_map=result.true_map,
            agent_map=result.final_agent_map,
            agent_pos=result.trajectory[-1],
            goal=result.goal,
            trajectory=result.trajectory,
        )
    )


if __name__ == "__main__":
    main()
