"""Unit tests for Question 51: Learning Real-Time A* (LRTA*) Base Algorithm."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import src
from src.lrta_star import (
    BENCHMARK_GRAPHS,
    DEFAULT_GOAL_NODE,
    DEFAULT_INITIAL_H,
    DEFAULT_SIMPLE_GRAPH,
    DEFAULT_START_NODE,
    SAMPLE_GRID_ASCII,
    LRTAStarAgent,
    TieBreakStrategy,
    compute_offline_dijkstra_path,
    format_grid_ascii,
    format_h_table_comparison,
    format_multi_trial_table,
    format_sample_output,
    format_simulation_summary,
    format_step_trace,
    get_theoretical_foundations,
    get_viva_qa_reference,
    lrta_star_step,
    normalize_weighted_graph,
    parse_edge_list_string,
    parse_grid_ascii,
    parse_initial_h_string,
    plot_lrta_star_results,
    run_lrta_star,
    run_lrta_star_grid,
    run_lrta_star_trials,
)


class TestLRTAStarCoreStep(unittest.TestCase):
    """Tests for the core O(N) LRTA* update rule and dictionary mutation."""

    def test_core_step_mutates_h_in_place_and_picks_min_neighbor(self) -> None:
        h_table = {"S": 1.0, "A": 4.0, "B": 2.0}
        neighbors = [("A", 1.0), ("B", 2.0)]  # A: 1+4=5, B: 2+2=4 -> min=4 via B
        best, cost, h_bef, h_aft, evals = lrta_star_step(neighbors, "S", h_table)

        self.assertEqual(best, "B")
        self.assertEqual(cost, 2.0)
        self.assertEqual(h_bef, 1.0)
        self.assertEqual(h_aft, 4.0)
        self.assertEqual(h_table["S"], 4.0)  # Mutated in-place
        self.assertEqual(len(evals), 2)

    def test_core_step_tie_break_lexicographic_vs_neighbor_order(self) -> None:
        h_a = {"S": 0.0, "Z": 2.0, "A": 2.0}
        neighbors = [("Z", 1.0), ("A", 1.0)]

        best_order, *_ = lrta_star_step(
            neighbors, "S", dict(h_a), tie_break=TieBreakStrategy.NEIGHBOR_ORDER
        )
        best_lex, *_ = lrta_star_step(
            neighbors, "S", dict(h_a), tie_break=TieBreakStrategy.LEXICOGRAPHIC
        )
        self.assertEqual(best_order, "Z")
        self.assertEqual(best_lex, "A")

    def test_core_step_handles_isolated_node_with_no_neighbors(self) -> None:
        h_table = {"X": 2.0}
        best, cost, h_bef, h_aft, evals = lrta_star_step([], "X", h_table)
        self.assertIsNone(best)
        self.assertEqual(cost, 0.0)
        self.assertEqual(h_bef, 2.0)
        self.assertTrue(math.isinf(h_aft))
        self.assertTrue(math.isinf(h_table["X"]))
        self.assertEqual(evals, ())

    def test_agent_step_method_updates_location_and_h_table(self) -> None:
        agent = LRTAStarAgent(
            neighbors_fn=lambda s: DEFAULT_SIMPLE_GRAPH[s],
            initial_h=DEFAULT_INITIAL_H,
        )
        agent.current_state = "A"
        rec = agent.step()
        self.assertEqual(rec.state, "A")
        self.assertEqual(rec.next_state, "B")
        self.assertEqual(rec.h_before, 1.0)
        self.assertEqual(rec.h_after, 2.0)
        self.assertTrue(rec.h_updated)
        self.assertEqual(agent.current_state, "B")
        self.assertEqual(agent.h_table["A"], 2.0)


class TestLRTAStarGraphSearch(unittest.TestCase):
    """Tests for LRTA* graph execution, loop avoidance, and admissibility."""

    def test_default_simple_graph_reaches_goal_and_strictly_updates_h(self) -> None:
        result = run_lrta_star(
            DEFAULT_SIMPLE_GRAPH,
            start=DEFAULT_START_NODE,
            goal=DEFAULT_GOAL_NODE,
            initial_h=DEFAULT_INITIAL_H,
        )
        self.assertTrue(result.reached_goal)
        self.assertEqual(result.termination_reason, "goal_reached")
        self.assertEqual(result.path, ("A", "B", "D", "B", "A", "C", "E", "G"))
        self.assertEqual(result.steps, 7)
        self.assertEqual(result.total_cost, 7.0)
        self.assertTrue(result.strictly_updated)
        self.assertEqual(result.final_h["A"], 3.0)
        self.assertEqual(result.final_h["B"], 3.0)
        self.assertEqual(result.final_h["D"], 3.0)
        self.assertEqual(result.final_h["C"], 2.0)
        self.assertEqual(result.final_h["E"], 1.0)
        self.assertEqual(result.final_h["G"], 0.0)
        self.assertEqual(result.offline_optimal_cost, 3.0)
        self.assertEqual(result.offline_optimal_path, ("A", "C", "E", "G"))

    def test_start_equals_goal_requires_zero_steps(self) -> None:
        result = run_lrta_star(DEFAULT_SIMPLE_GRAPH, start="G", goal="G", initial_h=DEFAULT_INITIAL_H)
        self.assertTrue(result.reached_goal)
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.path, ("G",))
        self.assertEqual(result.h_updates_count, 0)
        self.assertEqual(result.competitive_ratio, 1.0)

    def test_escapes_local_minimum_and_preserves_admissibility(self) -> None:
        for preset_name, spec in BENCHMARK_GRAPHS.items():
            with self.subTest(preset=preset_name):
                adj = normalize_weighted_graph(edges=spec["edges"], directed=spec["directed"])
                res = run_lrta_star(
                    adj,
                    start=spec["start"],
                    goal=spec["goal"],
                    initial_h=spec["initial_h"],
                )
                self.assertTrue(res.reached_goal)
                self.assertTrue(res.strictly_updated)
                # Verify learned H never overshoots true shortest distance h*(n)
                for node, learned_h in res.final_h.items():
                    true_h, _ = compute_offline_dijkstra_path(adj, node, spec["goal"])
                    self.assertIsNotNone(true_h)
                    assert true_h is not None
                    self.assertLessEqual(learned_h, true_h + 1e-9)

    def test_unreachable_goal_terminates_safely_at_max_steps(self) -> None:
        disconnected = {
            "A": [("B", 1.0)],
            "B": [("A", 1.0)],
            "Z": [],
        }
        res = run_lrta_star(
            disconnected,
            start="A",
            goal="Z",
            initial_h={"A": 1.0, "B": 1.0, "Z": 0.0},
            max_steps=10,
        )
        self.assertFalse(res.reached_goal)
        self.assertEqual(res.termination_reason, "max_steps_exceeded")
        self.assertEqual(res.steps, 10)
        self.assertTrue(res.strictly_updated)

    def test_normalize_distinguishes_tuple_coords_from_weighted_pairs(self) -> None:
        unweighted_grid_adj = {
            (0, 0): [(0, 1), (1, 0)],
            (0, 1): [(0, 0)],
            (1, 0): [(0, 0)],
        }
        norm_unweighted = normalize_weighted_graph(unweighted_grid_adj)
        self.assertEqual(norm_unweighted[(0, 0)], (((0, 1), 1.0), ((1, 0), 1.0)))

        weighted_grid_adj = {
            (0, 0): [((0, 1), 2.5), ((1, 0), 1.5)],
            (0, 1): [((0, 0), 2.5)],
            (1, 0): [((0, 0), 1.5)],
        }
        norm_weighted = normalize_weighted_graph(weighted_grid_adj)
        self.assertEqual(norm_weighted[(0, 0)], (((0, 1), 2.5), ((1, 0), 1.5)))


class TestLRTAStarMultiTrialAndGrid(unittest.TestCase):
    """Tests for Optional Challenge (multi-trial convergence) and 2D obstacle grid."""

    def test_multi_trial_converges_to_optimal_path_on_default_graph(self) -> None:
        multi = run_lrta_star_trials(num_trials=3)
        self.assertEqual(multi.num_trials, 3)
        self.assertEqual(multi.trials[0].steps, 7)
        self.assertFalse(multi.trials[0].is_optimal)
        self.assertEqual(multi.trials[1].path, ("A", "C", "E", "G"))
        self.assertEqual(multi.trials[1].steps, 3)
        self.assertTrue(multi.trials[1].is_optimal)
        self.assertEqual(multi.trials[1].h_updates_count, 0)
        self.assertEqual(multi.converged_trial, 2)

    def test_local_minimum_benchmark_progressively_converges(self) -> None:
        spec = BENCHMARK_GRAPHS["local-minimum"]
        multi = run_lrta_star_trials(
            edges=spec["edges"],
            start=spec["start"],
            goal=spec["goal"],
            initial_h=spec["initial_h"],
            num_trials=4,
        )
        self.assertGreater(multi.trials[0].total_cost, multi.optimal_cost or 0.0)
        self.assertTrue(multi.trials[-1].is_optimal)
        self.assertEqual(multi.trials[-1].h_updates_count, 0)
        self.assertIsNotNone(multi.converged_trial)

    def test_grid_world_with_obstacles_escapes_pocket_and_converges(self) -> None:
        single = run_lrta_star_grid(SAMPLE_GRID_ASCII, num_trials=1)
        res = single.search_result
        self.assertTrue(res.reached_goal)
        self.assertEqual(res.start, (2, 0))
        self.assertEqual(res.goal, (2, 4))
        self.assertTrue(res.strictly_updated)
        # Verify U-pocket cell (2, 1) had Manhattan H=3 and strictly updated to 5
        self.assertEqual(res.initial_h[(2, 1)], 3.0)
        self.assertEqual(res.final_h[(2, 1)], 5.0)
        # Ensure path never enters obstacle cells
        for cell in res.path:
            self.assertNotIn(cell, single.obstacles)

        multi_grid = run_lrta_star_grid(SAMPLE_GRID_ASCII, num_trials=4)
        assert multi_grid.multi_trial_result is not None
        self.assertEqual(multi_grid.multi_trial_result.optimal_cost, 8.0)
        self.assertEqual(multi_grid.multi_trial_result.trials[0].steps, 10)
        self.assertEqual(multi_grid.multi_trial_result.trials[-1].steps, 8)
        self.assertTrue(multi_grid.multi_trial_result.trials[-1].is_optimal)
        self.assertEqual(multi_grid.multi_trial_result.trials[-1].h_updates_count, 0)


class TestLRTAStarValidationFormattingAndExports(unittest.TestCase):
    """Tests for input validation, formatting, plotting, viva notes, and exports."""

    def test_validation_and_parsers_reject_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            normalize_weighted_graph({})
        with self.assertRaises(ValueError):
            normalize_weighted_graph(edges=[("A", "B", 0.0)])  # Zero cost violates positive requirement
        with self.assertRaises(ValueError):
            normalize_weighted_graph(edges=[("A", "B", -1.0)])
        with self.assertRaises(ValueError):
            run_lrta_star(DEFAULT_SIMPLE_GRAPH, start="MISSING", goal="G")
        with self.assertRaises(ValueError):
            run_lrta_star(DEFAULT_SIMPLE_GRAPH, start="A", goal="MISSING")
        with self.assertRaises(ValueError):
            run_lrta_star(DEFAULT_SIMPLE_GRAPH, initial_h={"A": -2.0})
        with self.assertRaises(ValueError):
            parse_edge_list_string("invalid")
        with self.assertRaises(ValueError):
            parse_initial_h_string("A:-1")
        with self.assertRaises(ValueError):
            parse_grid_ascii(". . .\n. .")

        edges = parse_edge_list_string("A-B:1, A-C:2.5")
        self.assertEqual(edges, [("A", "B", 1.0), ("A", "C", 2.5)])
        parsed_h = parse_initial_h_string("A:1, B:0.5")
        self.assertEqual(parsed_h, {"A": 1.0, "B": 0.5})

    def test_formatting_plotting_theory_viva_and_package_exports(self) -> None:
        multi = run_lrta_star_trials(num_trials=3)
        res = run_lrta_star()
        grid_res = run_lrta_star_grid(num_trials=4)

        sample_out = format_sample_output(res)
        self.assertIn("Reached Goal.", sample_out)
        self.assertIn("Updated H table:", sample_out)

        summary = format_simulation_summary(res)
        self.assertIn("QUESTION 51: LEARNING REAL-TIME A* (LRTA*)", summary)

        trace = format_step_trace(res)
        self.assertIn("STEP-BY-STEP LRTA* LOOKAHEAD", trace)

        cmp_table = format_h_table_comparison(res.initial_h, res.final_h)
        self.assertIn("HEURISTIC TABLE LEARNING SUMMARY", cmp_table)

        multi_table = format_multi_trial_table(multi)
        self.assertIn("MULTI-TRIAL LRTA* PATH CONVERGENCE", multi_table)

        grid_ascii = format_grid_ascii(grid_res)
        self.assertIn("SAMPLE GRID WORLD WITH OBSTACLES", grid_ascii)

        self.assertIn("Infinite Loops", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 5)

        with tempfile.TemporaryDirectory() as tmpdir:
            graph_plot = Path(tmpdir) / "lrta_graph.png"
            grid_plot = Path(tmpdir) / "lrta_grid.png"
            plot_lrta_star_results(res, multi_trial=multi, save_path=graph_plot, show=False)
            plot_lrta_star_results(
                grid_res.search_result,
                multi_trial=grid_res.multi_trial_result,
                grid_result=grid_res,
                save_path=grid_plot,
                show=False,
            )
            self.assertTrue(graph_plot.exists())
            self.assertTrue(grid_plot.exists())

        # Verify public exports in src/__init__.py
        self.assertIs(src.run_lrta_star, run_lrta_star)
        self.assertIs(src.run_lrta_star_trials, run_lrta_star_trials)
        self.assertIs(src.run_lrta_star_grid, run_lrta_star_grid)
        self.assertIs(src.LRTAStarAgent, LRTAStarAgent)


if __name__ == "__main__":
    unittest.main()
