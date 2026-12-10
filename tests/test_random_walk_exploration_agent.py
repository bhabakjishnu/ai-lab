"""Unit tests for Question 49: Random Walk Exploration Agent."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

import src
from src.random_walk_exploration_agent import (
    DEFAULT_GRID_SIZE,
    DEFAULT_START_POS,
    ExplorationStrategy,
    MoveDirection,
    compare_exploration_strategies,
    format_ascii_grid,
    format_comparison_summary,
    format_discovery_log,
    format_exploration_summary,
    format_sample_output,
    format_scaling_table,
    format_step_trace,
    get_theoretical_foundations,
    get_valid_moves,
    get_viva_qa_reference,
    is_within_bounds,
    plot_exploration_results,
    resolve_grid_dimensions,
    resolve_start_position,
    run_grid_scaling_study,
    run_random_walk_exploration,
    select_next_move,
)


class TestGridAndMoveGeneration(unittest.TestCase):
    """Tests for grid validation, boundary checking, and dynamic move generation."""

    def test_resolve_dimensions_and_start_defaults(self) -> None:
        self.assertEqual(resolve_grid_dimensions(5), (5, 5))
        self.assertEqual(resolve_grid_dimensions(5, rows=3, cols=7), (3, 7))
        self.assertEqual(resolve_start_position(5, 5), (2, 2))
        self.assertEqual(resolve_start_position(4, 6), (2, 3))
        self.assertEqual(resolve_start_position(5, 5, start_pos=(0, 4)), (0, 4))

    def test_invalid_dimensions_and_out_of_bounds_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            resolve_grid_dimensions(0)
        with self.assertRaises(ValueError):
            resolve_grid_dimensions(5, rows=-1)
        with self.assertRaises(ValueError):
            resolve_grid_dimensions(5, cols=0)
        with self.assertRaises(ValueError):
            resolve_start_position(5, 5, start_pos=(-1, 2))
        with self.assertRaises(ValueError):
            resolve_start_position(5, 5, start_pos=(2, 5))
        with self.assertRaises(ValueError):
            get_valid_moves((5, 0), 5, 5)
        with self.assertRaises(ValueError):
            get_valid_moves((0, 0), 0, 5)

    def test_is_within_bounds(self) -> None:
        self.assertTrue(is_within_bounds((0, 0), 5, 5))
        self.assertTrue(is_within_bounds((4, 4), 5, 5))
        self.assertFalse(is_within_bounds((-1, 0), 5, 5))
        self.assertFalse(is_within_bounds((0, 5), 5, 5))

    def test_dynamic_valid_moves_center_edge_corner_and_1x1(self) -> None:
        center_moves = get_valid_moves((2, 2), 5, 5)
        self.assertEqual(len(center_moves), 4)
        self.assertEqual(
            [(m.direction, m.coordinate) for m in center_moves],
            [
                (MoveDirection.UP, (1, 2)),
                (MoveDirection.DOWN, (3, 2)),
                (MoveDirection.LEFT, (2, 1)),
                (MoveDirection.RIGHT, (2, 3)),
            ],
        )

        corner_moves = get_valid_moves((0, 0), 5, 5)
        self.assertEqual(len(corner_moves), 2)
        self.assertEqual(
            {m.direction for m in corner_moves},
            {MoveDirection.DOWN, MoveDirection.RIGHT},
        )

        edge_moves = get_valid_moves((4, 2), 5, 5)
        self.assertEqual(len(edge_moves), 3)
        self.assertEqual(
            {m.direction for m in edge_moves},
            {MoveDirection.UP, MoveDirection.LEFT, MoveDirection.RIGHT},
        )

        self.assertEqual(get_valid_moves((0, 0), 1, 1), [])

    def test_select_next_move_raises_on_1x1(self) -> None:
        rng = random.Random(42)
        with self.assertRaises(RuntimeError):
            select_next_move(
                (0, 0),
                1,
                1,
                {(0, 0)},
                ExplorationStrategy.PURE_RANDOM_WALK,
                rng,
            )


class TestPureRandomWalkSimulation(unittest.TestCase):
    """Tests for blind Random Walk exploration on 5x5 and custom grids."""

    def test_default_5x5_exploration_from_center_covers_all_25_cells(self) -> None:
        result = run_random_walk_exploration(
            grid_size=DEFAULT_GRID_SIZE,
            start_pos=DEFAULT_START_POS,
            strategy=ExplorationStrategy.PURE_RANDOM_WALK,
            seed=42,
        )
        self.assertEqual((result.rows, result.cols), (5, 5))
        self.assertEqual(result.total_cells, 25)
        self.assertEqual(result.start_pos, (2, 2))
        self.assertTrue(result.fully_explored)
        self.assertFalse(result.stopped_by_limit)
        self.assertEqual(result.unique_visited, 25)
        self.assertEqual(len(result.discovered_set), 25)
        self.assertAlmostEqual(result.coverage_ratio, 1.0)
        self.assertEqual(len(result.discovery_log), 25)

        # Verify discovery log starts at (2,2) step 0 and ends at the final step.
        self.assertEqual(result.discovery_log[0].coordinate, (2, 2))
        self.assertEqual(result.discovery_log[0].discovered_at_step, 0)
        self.assertIsNone(result.discovery_log[0].direction)
        self.assertEqual(result.discovery_log[-1].discovered_at_step, result.total_steps)
        self.assertEqual(result.discovery_log[-1].discovery_order, 25)

        # Verify step continuity, valid bounds, and visit accounting invariants.
        self.assertEqual(len(result.steps), result.total_steps)
        self.assertEqual(len(result.trajectory), result.total_steps + 1)
        self.assertEqual(sum(result.visit_counts.values()), result.total_steps + 1)
        self.assertEqual(result.revisits, result.total_steps - (result.unique_visited - 1))

        for rec in result.steps:
            self.assertTrue(is_within_bounds(rec.from_pos, 5, 5))
            self.assertTrue(is_within_bounds(rec.to_pos, 5, 5))
            dist = abs(rec.from_pos[0] - rec.to_pos[0]) + abs(rec.from_pos[1] - rec.to_pos[1])
            self.assertEqual(dist, 1)

        self.assertRegex(
            format_sample_output(result),
            r"^Grid fully explored in \d+ steps\.$",
        )

    def test_deterministic_reproducibility_with_seed(self) -> None:
        r1 = run_random_walk_exploration(grid_size=5, seed=123)
        r2 = run_random_walk_exploration(grid_size=5, seed=123)
        self.assertEqual(r1.total_steps, r2.total_steps)
        self.assertEqual(r1.trajectory, r2.trajectory)
        self.assertEqual(r1.discovery_log, r2.discovery_log)

    def test_1x1_grid_edge_case(self) -> None:
        result = run_random_walk_exploration(grid_size=1, seed=42)
        self.assertTrue(result.fully_explored)
        self.assertEqual(result.total_steps, 0)
        self.assertEqual(result.unique_visited, 1)
        self.assertEqual(result.revisits, 0)
        self.assertEqual(format_sample_output(result), "Grid fully explored in 0 steps.")

    def test_rectangular_grid_exploration(self) -> None:
        result = run_random_walk_exploration(rows=3, cols=6, start_pos=(0, 0), seed=99)
        self.assertEqual(result.total_cells, 18)
        self.assertTrue(result.fully_explored)
        self.assertEqual(result.unique_visited, 18)

    def test_max_steps_limit_halts_early(self) -> None:
        with self.assertRaises(ValueError):
            run_random_walk_exploration(grid_size=5, max_steps=0)

        result = run_random_walk_exploration(grid_size=5, max_steps=5, seed=42)
        self.assertFalse(result.fully_explored)
        self.assertTrue(result.stopped_by_limit)
        self.assertEqual(result.total_steps, 5)
        self.assertIn("Grid partially explored", format_sample_output(result))


class TestMemoryGuidedOptionalChallenge(unittest.TestCase):
    """Tests for Optional Challenge: Memory-Guided Random Walk preferring unvisited cells."""

    def test_memory_guided_prefers_unvisited_neighbors_when_available(self) -> None:
        result = run_random_walk_exploration(
            grid_size=5,
            start_pos=(2, 2),
            strategy=ExplorationStrategy.MEMORY_GUIDED,
            seed=42,
        )
        self.assertTrue(result.fully_explored)
        self.assertEqual(result.unique_visited, 25)

        # Reconstruct discovered set step by step and verify that whenever an unvisited
        # adjacent cell existed, the agent never chose an already-visited neighbor.
        discovered = {(2, 2)}
        for rec in result.steps:
            unvisited_neighbors = [
                opt.coordinate
                for opt in get_valid_moves(rec.from_pos, 5, 5)
                if opt.coordinate not in discovered
            ]
            if unvisited_neighbors:
                self.assertTrue(rec.used_memory_preference)
                self.assertTrue(rec.newly_discovered)
                self.assertIn(rec.to_pos, unvisited_neighbors)
            else:
                self.assertFalse(rec.used_memory_preference)
            discovered.add(rec.to_pos)

    def test_comparison_and_scaling_studies(self) -> None:
        with self.assertRaises(ValueError):
            compare_exploration_strategies(grid_size=5, num_trials=0)

        comparison = compare_exploration_strategies(grid_size=5, num_trials=30, seed=42)
        self.assertEqual(comparison.optimal_lower_bound_steps, 24)
        self.assertEqual(comparison.pure_stats.success_count, 30)
        self.assertEqual(comparison.memory_stats.success_count, 30)
        self.assertGreater(comparison.speedup_factor, 1.5)
        self.assertGreater(comparison.step_reduction_percent, 30.0)
        self.assertLess(
            comparison.memory_stats.mean_steps,
            comparison.pure_stats.mean_steps,
        )

        with self.assertRaises(ValueError):
            run_grid_scaling_study(grid_sizes=(), num_trials=10)
        with self.assertRaises(ValueError):
            run_grid_scaling_study(grid_sizes=(3, 4), num_trials=0)

        scaling = run_grid_scaling_study(grid_sizes=(3, 4, 5), num_trials=15, seed=42)
        self.assertEqual([entry.grid_size for entry in scaling], [3, 4, 5])
        self.assertEqual([entry.total_cells for entry in scaling], [9, 16, 25])
        self.assertLess(scaling[0].pure_mean_steps, scaling[2].pure_mean_steps)


class TestFormattingPlottingAndExports(unittest.TestCase):
    """Tests for formatting helpers, JSON serialization, plots, viva reference, and exports."""

    def test_formatting_and_json_serialization(self) -> None:
        result = run_random_walk_exploration(grid_size=5, seed=42)
        comparison = compare_exploration_strategies(grid_size=5, num_trials=10, seed=42)
        scaling = run_grid_scaling_study(grid_sizes=(3, 4), num_trials=5, seed=42)

        summary = format_exploration_summary(result)
        self.assertIn("QUESTION 49: RANDOM WALK EXPLORATION AGENT", summary)
        self.assertIn("VISIT COUNT HEATMAP", summary)
        self.assertIn("DISCOVERY ORDER MAP", summary)

        with self.assertRaises(ValueError):
            format_ascii_grid(result, mode="invalid")

        self.assertIn("DISCOVERY LOG", format_discovery_log(result, max_rows=10))
        self.assertIn("STEP-BY-STEP RANDOM WALK TRACE", format_step_trace(result, max_rows=10))
        self.assertIn("RANDOM WALK EXPLORATION COMPARISON", format_comparison_summary(comparison))
        self.assertIn("GRID SCALING STUDY", format_scaling_table(scaling))

        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["rows"], 5)
        self.assertEqual(payload["total_cells"], 25)
        self.assertTrue(payload["fully_explored"])

        comp_payload = json.loads(json.dumps(comparison.to_dict()))
        self.assertEqual(comp_payload["num_trials"], 10)
        self.assertGreater(comp_payload["speedup_factor"], 1.0)

        self.assertIn("THEORETICAL FOUNDATIONS", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)
        self.assertTrue(all("question" in item and "answer" in item for item in viva))

    def test_plot_generation_with_and_without_comparison(self) -> None:
        result = run_random_walk_exploration(grid_size=5, seed=42)
        comparison = compare_exploration_strategies(grid_size=5, num_trials=10, seed=42)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "rw_single.png"
            p2 = Path(tmpdir) / "rw_compare.png"
            saved1 = plot_exploration_results(result, save_path=p1, show=False)
            saved2 = plot_exploration_results(result, comparison=comparison, save_path=p2, show=False)
            self.assertEqual(saved1, p1)
            self.assertEqual(saved2, p2)
            self.assertTrue(p1.exists() and p1.stat().st_size > 0)
            self.assertTrue(p2.exists() and p2.stat().st_size > 0)

    def test_package_exports(self) -> None:
        self.assertIs(src.run_random_walk_exploration, run_random_walk_exploration)
        self.assertIs(src.RWExplorationStrategy, ExplorationStrategy)


if __name__ == "__main__":
    unittest.main()
