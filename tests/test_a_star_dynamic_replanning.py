"""Unit tests for A* Search with Dynamic Map Updates (Question 36).

Validates:
    1. Syllabus Sample Output exact match: "Moved to (2,2). Obstacle detected at (2,3). Replanning..."
    2. Dynamic Iterative A* Replanning on 2D grids under the Freespace Assumption.
    3. Replan-only-when-blocked constraint enforcement.
    4. Canonical D* Lite (Incremental Heuristic Search) implementation and path parity.
    5. Graceful handling of enclosed/unreachable goals.
    6. Multi-obstacle and corridor dead-end backtracking navigation.
    7. Grid parsing, dual-map rendering, animation frames, and JSON serialization.
    8. University Viva Voce guide and theoretical foundations analysis.
"""

from __future__ import annotations

import json
import unittest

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
    IterativeAStarAgent,
    DStarLiteAgent,
    ReplanningAlgorithm,
    StepEventType,
    a_star_search,
    clone_grid,
    compare_iterative_astar_vs_dstar_lite,
    create_empty_agent_map,
    euclidean_distance,
    format_comparison_table,
    format_sample_trace,
    format_step_trace,
    generate_animation_frames,
    get_orthogonal_neighbors,
    get_theoretical_foundations,
    get_viva_qa_reference,
    manhattan_distance,
    octile_distance,
    parse_grid,
    render_ascii_grid,
    render_dual_map_view,
    simulate_dynamic_replanning,
)


class TestAStarDynamicReplanning(unittest.TestCase):
    """Test suite for Question 36: Dynamic A* Replanning & D* Lite."""

    def test_syllabus_sample_exact_output(self) -> None:
        """Verify the exact syllabus sample output string and replanning trace."""
        result = simulate_dynamic_replanning(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        self.assertTrue(result.success, "Agent should successfully reach the goal.")
        self.assertEqual(result.replan_count, 1, "Should trigger exactly 1 replan event.")
        self.assertEqual(result.trajectory_cost, 5.0, "Path around (2, 3) costs 5 steps.")

        # Check exact syllabus sample output string
        sample_str = format_sample_trace(result)
        self.assertEqual(sample_str, SAMPLE_OUTPUT)
        self.assertIn("Moved to (2,2). Obstacle detected at (2,3). Replanning...", result.trace_log)

    def test_replan_only_when_blocked_constraint(self) -> None:
        """Verify that discovering an obstacle NOT on the planned path does NOT trigger replanning."""
        # Map where (0, 0) has an obstacle, but agent starts at (2, 0) and moves to (2, 4)
        true_map = [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],  # Direct path is completely clear
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        start = (2, 0)
        goal = (2, 4)

        result = simulate_dynamic_replanning(
            true_map=true_map,
            start=start,
            goal=goal,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
            replan_only_when_blocked=True,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.replan_count, 0, "No replanning should be triggered for clear paths.")
        self.assertEqual(result.total_steps, 4)
        self.assertEqual(result.trajectory, [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)])

    def test_unreachable_enclosed_goal(self) -> None:
        """Verify that an enclosed goal is reported as unreachable without infinite looping."""
        result = simulate_dynamic_replanning(
            true_map=UNREACHABLE_TRUE_MAP,
            start=UNREACHABLE_START,
            goal=UNREACHABLE_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        self.assertFalse(result.success, "Enclosed goal must report success=False.")
        self.assertGreater(result.replan_count, 0, "Agent should attempt replans upon hitting walls.")
        # Check that UNREACHABLE step event was logged
        has_unreachable_event = any(s.event_type == StepEventType.UNREACHABLE for s in result.step_history)
        self.assertTrue(has_unreachable_event, "Step history must record UNREACHABLE event.")

    def test_no_obstacles_zero_replanning(self) -> None:
        """Verify zero replans when the ground truth map is completely open."""
        open_grid = [[0 for _ in range(5)] for _ in range(5)]
        start = (0, 0)
        goal = (4, 4)

        result = simulate_dynamic_replanning(
            true_map=open_grid,
            start=start,
            goal=goal,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.replan_count, 0)
        self.assertEqual(result.total_steps, 8)
        self.assertEqual(result.trajectory[0], start)
        self.assertEqual(result.trajectory[-1], goal)

    def test_corridor_trap_backtracking(self) -> None:
        """Verify navigation through a dead-end corridor requiring backtracking."""
        result = simulate_dynamic_replanning(
            true_map=CORRIDOR_TRAP_TRUE_MAP,
            start=CORRIDOR_TRAP_START,
            goal=CORRIDOR_TRAP_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        self.assertTrue(result.success)
        self.assertGreaterEqual(result.replan_count, 1)
        self.assertEqual(result.trajectory[-1], CORRIDOR_TRAP_GOAL)

    def test_dstar_lite_implementation_and_path_parity(self) -> None:
        """Verify that D* Lite finds a valid path matching Iterative A* cost on sample map."""
        astar_res = simulate_dynamic_replanning(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        dstar_res = simulate_dynamic_replanning(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
            algorithm=ReplanningAlgorithm.DSTAR_LITE,
        )

        self.assertTrue(dstar_res.success)
        self.assertEqual(dstar_res.trajectory_cost, astar_res.trajectory_cost)
        self.assertEqual(dstar_res.total_steps, astar_res.total_steps)
        self.assertEqual(dstar_res.trajectory[-1], SAMPLE_GOAL)

    def test_comparative_benchmark_runner(self) -> None:
        """Verify comparative benchmark execution between Iterative A* and D* Lite."""
        comp = compare_iterative_astar_vs_dstar_lite(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
        )

        self.assertIsInstance(comp, AlgorithmComparisonResult)
        self.assertTrue(comp.trajectories_match)
        self.assertEqual(comp.start, SAMPLE_START)
        self.assertEqual(comp.goal, SAMPLE_GOAL)

        table_str = format_comparison_table(comp)
        self.assertIn("BENCHMARK: ITERATIVE A* REPLANNING vs. D* LITE", table_str)
        self.assertIn("Iterative A*", table_str)
        self.assertIn("D* Lite", table_str)

    def test_complex_maze_benchmark(self) -> None:
        """Verify performance on 7x7 complex maze with multiple dead-ends."""
        result = simulate_dynamic_replanning(
            true_map=COMPLEX_TRUE_MAP,
            start=COMPLEX_START,
            goal=COMPLEX_GOAL,
            algorithm=ReplanningAlgorithm.ITERATIVE_ASTAR,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.trajectory[0], COMPLEX_START)
        self.assertEqual(result.trajectory[-1], COMPLEX_GOAL)
        self.assertGreater(result.replan_count, 1)

    def test_grid_parsing_utilities(self) -> None:
        """Verify parsing of ASCII multiline string grids and numeric 2D grids."""
        ascii_map = """
        S . .
        . X .
        . . G
        """
        grid, start, goal = parse_grid(ascii_map)
        self.assertEqual(len(grid), 3)
        self.assertEqual(len(grid[0]), 3)
        self.assertEqual(start, (0, 0))
        self.assertEqual(goal, (2, 2))
        self.assertEqual(grid[1][1], 1)
        self.assertEqual(grid[0][0], 0)

        # Numeric grid
        num_grid = [[0, 1], [0, 0]]
        parsed_num, s_num, g_num = parse_grid(num_grid)
        self.assertEqual(parsed_num, num_grid)
        self.assertIsNone(s_num)
        self.assertIsNone(g_num)

    def test_grid_helpers(self) -> None:
        """Verify clone_grid and create_empty_agent_map."""
        orig = [[0, 1], [1, 0]]
        cloned = clone_grid(orig)
        self.assertEqual(cloned, orig)
        cloned[0][0] = 99
        self.assertEqual(orig[0][0], 0, "Mutating clone must not affect original grid.")

        empty = create_empty_agent_map(3, 4)
        self.assertEqual(len(empty), 3)
        self.assertEqual(len(empty[0]), 4)
        self.assertTrue(all(cell == 0 for row in empty for cell in row))

        nbrs = get_orthogonal_neighbors((1, 1), 3, 3)
        self.assertEqual(len(nbrs), 4)
        self.assertIn((0, 1), nbrs)
        self.assertIn((2, 1), nbrs)
        self.assertIn((1, 0), nbrs)
        self.assertIn((1, 2), nbrs)

    def test_distance_metrics(self) -> None:
        """Verify distance formulas."""
        self.assertEqual(manhattan_distance((0, 0), (3, 4)), 7.0)
        self.assertEqual(euclidean_distance((0, 0), (3, 4)), 5.0)
        self.assertAlmostEqual(octile_distance((0, 0), (2, 2)), 2.828, places=3)

    def test_a_star_standalone_search(self) -> None:
        """Verify core a_star_search helper."""
        grid = [
            [0, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ]
        path, cost, exp, _ = a_star_search(grid, (0, 0), (2, 0))
        self.assertIsNotNone(path)
        self.assertEqual(cost, 6.0)
        self.assertEqual(
            path,
            [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0)],
        )

        # Identical start and goal
        same_path, same_cost, _, _ = a_star_search(grid, (1, 2), (1, 2))
        self.assertEqual(same_path, [(1, 2)])
        self.assertEqual(same_cost, 0.0)

    def test_render_and_animation_frames(self) -> None:
        """Verify ASCII rendering and animation frames generation."""
        res = simulate_dynamic_replanning(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
        )

        ascii_grid = render_ascii_grid(res.true_map, agent_pos=(2, 1), goal_pos=(2, 4))
        self.assertIn("A", ascii_grid)
        self.assertIn("G", ascii_grid)

        dual_view = render_dual_map_view(
            true_map=res.true_map,
            agent_map=res.final_agent_map,
            agent_pos=res.start,
            goal=res.goal,
        )
        self.assertIn("TRUE PHYSICAL MAP", dual_view)
        self.assertIn("AGENT BELIEF MAP", dual_view)

        frames = generate_animation_frames(res)
        self.assertEqual(len(frames), len(res.step_history))

        trace_text = format_step_trace(res)
        self.assertIn("DYNAMIC PATHFINDING TRACE", trace_text)
        self.assertIn("SUCCESS", trace_text)

    def test_serialization_to_dict_and_json(self) -> None:
        """Verify serialization of DynamicReplanningResult and AlgorithmComparisonResult."""
        comp = compare_iterative_astar_vs_dstar_lite(
            true_map=SAMPLE_TRUE_MAP,
            start=SAMPLE_START,
            goal=SAMPLE_GOAL,
        )

        d_dict = comp.to_dict()
        self.assertIn("iterative_astar", d_dict)
        self.assertIn("dstar_lite", d_dict)

        # JSON round-trip
        json_str = json.dumps(d_dict)
        data = json.loads(json_str)
        self.assertTrue(data["trajectories_match"])
        self.assertEqual(data["iterative_astar"]["total_steps"], 5)

    def test_theoretical_foundations_and_viva_qa(self) -> None:
        """Verify presence of key theoretical topics and viva Q&A answers."""
        theory = get_theoretical_foundations()
        self.assertIn("Freespace Assumption", theory)
        self.assertIn("Repeated A* from Scratch", theory)
        self.assertIn("D* Lite", theory)
        self.assertIn("rhs", theory)

        viva = get_viva_qa_reference()
        self.assertIn("Freespace Assumption", viva)
        self.assertIn("Iterative A* Replanning", viva)
        self.assertIn("D* Lite", viva)
        self.assertIn("locally consistent", viva)


if __name__ == "__main__":
    unittest.main()
