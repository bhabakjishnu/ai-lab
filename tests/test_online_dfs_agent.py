"""Unit tests for Question 50: Online DFS Agent."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import src
from src.online_dfs_agent import (
    BENCHMARK_GRAPHS,
    BRANCHING_MAZE_ASCII,
    DEFAULT_GOAL_NODE,
    DEFAULT_SAMPLE_GRAPH,
    DEFAULT_START_NODE,
    SAMPLE_MAZE_ASCII,
    HiddenGraphEnvironment,
    HiddenMazeEnvironment,
    OnlineDFSAgent,
    OnlineDFSMode,
    TeleportationError,
    compare_online_vs_offline,
    compute_offline_shortest_path,
    format_benchmark_table,
    format_maze_ascii,
    format_move_trace,
    format_sample_output,
    format_simulation_summary,
    get_theoretical_foundations,
    get_viva_qa_reference,
    parse_edge_list_string,
    parse_maze_ascii,
    plot_online_dfs_results,
    run_online_dfs,
    run_online_dfs_maze,
)


class TestHiddenEnvironmentsAndAntiTeleportation(unittest.TestCase):
    """Tests for hidden environment constraints and anti-teleportation checks."""

    def test_graph_environment_blocks_teleportation_and_tracks_moves(self) -> None:
        env = HiddenGraphEnvironment(DEFAULT_SAMPLE_GRAPH)
        self.assertEqual(env.perceive_neighbors("A"), ("B", "C"))
        self.assertEqual(env.execute_move("A", "B"), "B")
        self.assertEqual(env.physical_moves, 1)

        with self.assertRaises(TeleportationError):
            env.execute_move("A", "E")

        with self.assertRaises(ValueError):
            HiddenGraphEnvironment({})

    def test_maze_environment_blocks_teleportation_and_walls(self) -> None:
        grid, start, goal = parse_maze_ascii(SAMPLE_MAZE_ASCII)
        env = HiddenMazeEnvironment(grid, start, goal)
        self.assertEqual(env.execute_move(start, (1, 0)), (1, 0))
        with self.assertRaises(TeleportationError):
            env.execute_move((0, 0), (2, 0))
        with self.assertRaises(TeleportationError):
            env.execute_move((0, 0), (0, 2))  # Wall cell


class TestOnlineDFSGraphAgent(unittest.TestCase):
    """Tests for Online DFS graph traversal, backtracking, and edge cases."""

    def test_sample_input_produces_exact_expected_output(self) -> None:
        env = HiddenGraphEnvironment(DEFAULT_SAMPLE_GRAPH)
        agent = OnlineDFSAgent(env, start=DEFAULT_START_NODE)
        result = agent.search(goal=DEFAULT_GOAL_NODE)

        self.assertTrue(result.found)
        self.assertFalse(result.trapped)
        self.assertEqual(result.final_location, "E")
        self.assertEqual(
            format_sample_output(result),
            "Moves: A -> B -> D -> B (backtrack) -> C -> E",
        )
        self.assertEqual(result.total_physical_moves, 5)
        self.assertEqual(result.forward_moves, 4)
        self.assertEqual(result.backtrack_moves, 1)
        self.assertEqual(result.dead_ends_hit, 1)
        self.assertEqual(result.offline_optimal_steps, 2)
        self.assertAlmostEqual(result.competitive_ratio or 0.0, 2.5)
        self.assertEqual(result.active_path, ("A", "B", "C", "E"))

        # Verify every single move obeyed physical adjacency
        for rec in result.move_sequence:
            self.assertTrue(env.can_move(rec.from_node, rec.to_node))

    def test_untried_dict_and_unbacktracked_stack_state_persistence(self) -> None:
        env = HiddenGraphEnvironment(DEFAULT_SAMPLE_GRAPH)
        agent = OnlineDFSAgent(env, start="A")
        self.assertEqual(agent.location, "A")
        self.assertIn("A", agent.untried)
        self.assertEqual(agent.untried["A"], ["B", "C"])
        self.assertEqual(agent.unbacktracked, [])

        result = agent.search(goal="E")
        self.assertEqual(agent.location, "E")
        self.assertEqual(result.unbacktracked_remaining, ("A", "B", "C"))
        self.assertIn("D", result.untried_remaining)
        self.assertEqual(result.untried_remaining["D"], ())

    def test_start_equals_goal_requires_zero_physical_moves(self) -> None:
        result = run_online_dfs(start="A", goal="A")
        self.assertTrue(result.found)
        self.assertEqual(result.total_physical_moves, 0)
        self.assertEqual(format_sample_output(result), "Moves: A")
        self.assertEqual(result.competitive_ratio, 1.0)

    def test_unreachable_goal_exhausts_component_and_returns_to_start(self) -> None:
        disconnected = {
            "A": ["B"],
            "B": ["A", "C"],
            "C": ["B"],
            "Z": [],
        }
        result = run_online_dfs(adjacency=disconnected, start="A", goal="Z")
        self.assertFalse(result.found)
        self.assertFalse(result.trapped)
        self.assertEqual(result.final_location, "A")
        self.assertEqual(result.unbacktracked_remaining, ())
        self.assertEqual(set(result.visited_order), {"A", "B", "C"})
        # 2 forward moves + 2 physical backtracks = 4 <= 2 * (3 - 1)
        self.assertEqual(result.total_physical_moves, 4)

    def test_full_exploration_mode_visits_entire_connected_component(self) -> None:
        result = run_online_dfs(start="A", goal=None)
        self.assertTrue(result.found)
        self.assertEqual(set(result.visited_order), {"A", "B", "C", "D", "E"})
        self.assertEqual(result.final_location, "A")
        self.assertLessEqual(result.total_physical_moves, 2 * (5 - 1))

    def test_aima_opaque_mode_finds_goal(self) -> None:
        result = run_online_dfs(start="A", goal="E", mode=OnlineDFSMode.AIMA_OPAQUE)
        self.assertTrue(result.found)
        self.assertEqual(result.final_location, "E")
        self.assertGreaterEqual(result.backtrack_moves, 1)

    def test_non_safely_explorable_directed_trap_is_detected(self) -> None:
        spec = BENCHMARK_GRAPHS["trapped-directed"]
        result = run_online_dfs(
            edges=spec["edges"],
            start=spec["start"],
            goal=spec["goal"],
            directed=True,
        )
        self.assertFalse(result.found)
        self.assertTrue(result.trapped)
        self.assertEqual(result.final_location, "B")
        self.assertIsNone(result.competitive_ratio)
        self.assertIn("non-safely-explorable", result.error_message or "")

    def test_edge_list_parser_and_invalid_inputs(self) -> None:
        edges = parse_edge_list_string("A-B, A->C, B-D")
        self.assertEqual(edges, [("A", "B"), ("A", "C"), ("B", "D")])
        with self.assertRaises(ValueError):
            parse_edge_list_string("AB")
        with self.assertRaises(ValueError):
            run_online_dfs(start="UNKNOWN", goal="E")


class TestOptionalChallengeMaze(unittest.TestCase):
    """Tests for Optional Challenge: Online DFS on a 2D unknown maze."""

    def test_sample_maze_solves_with_physical_backtracking_and_no_teleportation(self) -> None:
        result = run_online_dfs_maze(SAMPLE_MAZE_ASCII)
        self.assertTrue(result.found)
        self.assertGreaterEqual(result.backtrack_moves, 1)
        self.assertGreaterEqual(result.dead_ends_hit, 1)
        self.assertEqual(result.final_path[0], result.start)
        self.assertEqual(result.final_path[-1], result.goal)

        for rec in result.move_sequence:
            dist = abs(rec.from_pos[0] - rec.to_pos[0]) + abs(rec.from_pos[1] - rec.to_pos[1])
            self.assertEqual(dist, 1)
            self.assertEqual(result.grid_snapshot[rec.to_pos[0]][rec.to_pos[1]], 0)

        ascii_art = format_maze_ascii(result)
        self.assertIn("S", ascii_art)
        self.assertIn("G", ascii_art)
        self.assertIn("x", ascii_art)

    def test_branching_and_unsolvable_mazes(self) -> None:
        branch_res = run_online_dfs_maze(BRANCHING_MAZE_ASCII)
        self.assertTrue(branch_res.found)

        unsolvable = (
            "S.#",
            ".##",
            "#.G",
        )
        unsolv_res = run_online_dfs_maze(unsolvable)
        self.assertFalse(unsolv_res.found)
        self.assertEqual(unsolv_res.final_path, ())
        self.assertIsNone(unsolv_res.competitive_ratio)

        with self.assertRaises(ValueError):
            parse_maze_ascii(["S..", ".#."])  # Missing goal G


class TestBenchmarksFormattingExportsAndVisualization(unittest.TestCase):
    """Tests for benchmarks, formatting, exports, and Matplotlib plotting."""

    def test_compare_online_vs_offline_and_formatting(self) -> None:
        entries = compare_online_vs_offline()
        self.assertEqual(len(entries), len(BENCHMARK_GRAPHS))
        table = format_benchmark_table(entries)
        self.assertIn("ONLINE DFS BENCHMARK", table)
        self.assertIn("TRAP", table)

        res = run_online_dfs()
        summary = format_simulation_summary(res)
        trace = format_move_trace(res)
        self.assertIn("QUESTION 50: ONLINE DEPTH-FIRST SEARCH", summary)
        self.assertIn("D -> B", trace)
        self.assertIn("backtrack", trace)
        self.assertIsNotNone(compute_offline_shortest_path(DEFAULT_SAMPLE_GRAPH, "A", "E"))

    def test_plot_online_dfs_results_saves_png(self) -> None:
        env = HiddenGraphEnvironment(DEFAULT_SAMPLE_GRAPH)
        res = OnlineDFSAgent(env, start="A").search(goal="E")
        benchmarks = compare_online_vs_offline()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "q50_plot.png"
            saved = plot_online_dfs_results(
                res,
                environment=env,
                benchmarks=benchmarks,
                save_path=out_path,
                show=False,
            )
            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 1000)

    def test_theoretical_foundations_viva_and_top_level_exports(self) -> None:
        theory = get_theoretical_foundations()
        self.assertIn("Safely Explorable", theory)
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 5)
        self.assertIs(src.run_online_dfs, run_online_dfs)
        self.assertIs(src.OnlineDFSAgent, OnlineDFSAgent)


if __name__ == "__main__":
    unittest.main()
