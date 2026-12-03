"""Unit tests for Question 42: N-Queens using Steepest-Ascent Hill Climbing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_n_queens_hill_climbing import main as n_queens_cli_main
from src.n_queens_hill_climbing import (
    DEFAULT_BOARD_SIZE,
    SAMPLE_INITIAL_BOARD,
    TerminationReason,
    analyze_local_minima_rate,
    count_attacking_pairs,
    find_attacking_pairs,
    format_board_compact,
    format_climb_trace,
    format_local_minima_analysis,
    format_n_queens_outcome,
    format_random_restart_outcome,
    format_random_restart_summary,
    generate_neighbors,
    generate_random_board,
    get_theoretical_foundations,
    get_viva_qa_reference,
    parse_board_string,
    plot_n_queens_board,
    random_restart_n_queens,
    render_ascii_board,
    steepest_ascent_n_queens,
    validate_board,
)


class TestNQueensHillClimbing(unittest.TestCase):
    """Comprehensive tests for Question 42 N-Queens Steepest-Ascent Hill Climbing."""

    def test_count_attacking_pairs_and_find_pairs(self) -> None:
        # 8 queens on main diagonal -> C(8, 2) = 28 attacking pairs
        self.assertEqual(count_attacking_pairs(SAMPLE_INITIAL_BOARD), 28)
        # 8 queens in same column -> 28 attacking pairs
        self.assertEqual(count_attacking_pairs([0] * 8), 28)
        # Known 8-queens solutions -> 0 attacking pairs
        self.assertEqual(count_attacking_pairs([2, 5, 3, 1, 7, 4, 6, 0]), 0)
        self.assertEqual(count_attacking_pairs([0, 4, 7, 5, 2, 6, 1, 3]), 0)
        # Known 4-queens solution -> 0 attacking pairs
        self.assertEqual(count_attacking_pairs([1, 3, 0, 2]), 0)
        # 1-queen trivial board -> 0 attacking pairs
        self.assertEqual(count_attacking_pairs([0]), 0)
        # Known 1-attack local minimum
        self.assertEqual(count_attacking_pairs([4, 0, 0, 5, 7, 2, 6, 3]), 1)
        self.assertEqual(find_attacking_pairs([4, 0, 0, 5, 7, 2, 6, 3]), [(1, 2)])

    def test_board_validation_and_parsing_edge_cases(self) -> None:
        self.assertEqual(parse_board_string("[0,1,2,3,4,5,6,7]"), list(SAMPLE_INITIAL_BOARD))
        self.assertEqual(parse_board_string("1 3 0 2"), [1, 3, 0, 2])

        for bad_board in ([], [-1, 0], [0, 2], [0, True], "0123"):
            with self.subTest(bad_board=bad_board), self.assertRaises(ValueError):
                validate_board(bad_board)  # type: ignore[arg-type]

        for bad_raw in ("", "[]", "0, a, 2", "0, 5"):
            with self.subTest(bad_raw=bad_raw), self.assertRaises(ValueError):
                parse_board_string(bad_raw)

    def test_generate_neighbors_count_and_single_queen_moves(self) -> None:
        board = [0, 1, 2, 3, 4, 5, 6, 7]
        neighbors = generate_neighbors(board)
        self.assertEqual(len(neighbors), 8 * 7)

        seen = set()
        for nb, move in neighbors:
            seen.add(tuple(nb))
            diffs = [r for r in range(8) if nb[r] != board[r]]
            self.assertEqual(diffs, [move.row])
            self.assertEqual(board[move.row], move.from_col)
            self.assertEqual(nb[move.row], move.to_col)
            self.assertNotEqual(move.from_col, move.to_col)
        self.assertEqual(len(seen), 56)

        # N=4 -> 4 * 3 = 12 neighbors; N=1 -> 0 neighbors
        self.assertEqual(len(generate_neighbors([1, 3, 0, 2])), 12)
        self.assertEqual(len(generate_neighbors([0])), 0)

    def test_sample_input_gets_stuck_in_local_minimum(self) -> None:
        result = steepest_ascent_n_queens(
            initial_board=SAMPLE_INITIAL_BOARD,
            tie_breaking="first",
        )
        self.assertEqual(result.board_size, 8)
        self.assertEqual(result.initial_board, SAMPLE_INITIAL_BOARD)
        self.assertEqual(result.initial_attacks, 28)
        self.assertFalse(result.solved)
        self.assertTrue(result.is_local_minimum)
        self.assertEqual(result.termination_reason, TerminationReason.LOCAL_MINIMUM_REACHED)
        self.assertEqual(result.final_attacks, 1)
        self.assertEqual(result.final_board, (4, 0, 0, 5, 7, 2, 6, 3))
        self.assertEqual(
            format_n_queens_outcome(result),
            "Stuck in local minimum with 1 attack. Board: [4,0,0,5,7,2,6,3]",
        )

        # Verify strict decrease along trajectory
        trace_attacks = [step.attacks for step in result.history]
        self.assertTrue(all(b < a for a, b in zip(trace_attacks, trace_attacks[1:])))

        # Verify no neighbor has fewer attacks than final_attacks (true local minimum)
        neighbor_scores = [count_attacking_pairs(nb) for nb, _ in generate_neighbors(result.final_board)]
        self.assertTrue(all(score >= result.final_attacks for score in neighbor_scores))

    def test_already_solved_and_trivial_boards(self) -> None:
        solved_board = [2, 5, 3, 1, 7, 4, 6, 0]
        result = steepest_ascent_n_queens(initial_board=solved_board)
        self.assertTrue(result.solved)
        self.assertFalse(result.is_local_minimum)
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.neighbors_evaluated, 0)
        self.assertEqual(result.termination_reason, TerminationReason.SOLVED)
        self.assertEqual(
            format_n_queens_outcome(result),
            "Solution found with 0 attacks. Board: [2,5,3,1,7,4,6,0]",
        )

        one_queen = steepest_ascent_n_queens(initial_board=[0])
        self.assertTrue(one_queen.solved)
        self.assertEqual(one_queen.final_attacks, 0)

    def test_random_initial_board_and_tie_breaking_options(self) -> None:
        b1 = generate_random_board(DEFAULT_BOARD_SIZE, seed=123)
        b2 = generate_random_board(DEFAULT_BOARD_SIZE, seed=123)
        self.assertEqual(b1, b2)
        self.assertEqual(len(b1), 8)

        run_random_tie = steepest_ascent_n_queens(
            initial_board=SAMPLE_INITIAL_BOARD,
            tie_breaking="random",
            seed=7,
        )
        self.assertLess(run_random_tie.final_attacks, 28)
        self.assertEqual(run_random_tie.tie_breaking, "random")

        with self.assertRaises(ValueError):
            steepest_ascent_n_queens(max_steps=0)
        with self.assertRaises(ValueError):
            steepest_ascent_n_queens(tie_breaking="invalid")  # type: ignore[arg-type]

    def test_random_restart_optional_challenge_solves_8_queens(self) -> None:
        for seed in (1, 7, 42):
            with self.subTest(seed=seed):
                rr = random_restart_n_queens(
                    board_size=8,
                    max_restarts=100,
                    tie_breaking="random",
                    seed=seed,
                )
                self.assertTrue(rr.solved)
                self.assertEqual(rr.best_attacks, 0)
                self.assertEqual(count_attacking_pairs(rr.best_board), 0)
                self.assertIsNotNone(rr.winning_restart)
                self.assertIn("Solution found in", format_random_restart_outcome(rr))

        # Starting restart #1 from trapped sample input still finds 0-attack solution via restarts
        rr_from_sample = random_restart_n_queens(
            board_size=8,
            max_restarts=100,
            initial_board=SAMPLE_INITIAL_BOARD,
            seed=42,
        )
        self.assertTrue(rr_from_sample.solved)
        self.assertGreaterEqual(rr_from_sample.restarts_used, 2)

        # Unsolvable N=3 exhausts restarts gracefully without crashing
        rr_n3 = random_restart_n_queens(board_size=3, max_restarts=5, seed=42)
        self.assertFalse(rr_n3.solved)
        self.assertEqual(rr_n3.restarts_used, 5)
        self.assertGreater(rr_n3.best_attacks, 0)
        self.assertIn("No 0-attack solution", format_random_restart_outcome(rr_n3))

    def test_analysis_rendering_plotting_and_reference_guides(self) -> None:
        stats = analyze_local_minima_rate(board_size=8, trials=25, seed=42)
        self.assertEqual(stats["trials"], 25)
        self.assertEqual(
            int(stats["solved_count"]) + int(stats["stuck_count"]),  # type: ignore[arg-type]
            25,
        )
        self.assertIn("EMPIRICAL LOCAL MINIMA ANALYSIS", format_local_minima_analysis(stats))

        result = steepest_ascent_n_queens(initial_board=SAMPLE_INITIAL_BOARD)
        trace_text = format_climb_trace(result)
        self.assertIn("STEEPEST-ASCENT HILL CLIMBING: 8-QUEENS", trace_text)
        self.assertIn(format_board_compact(result.final_board), trace_text)

        ascii_board = render_ascii_board(result.final_board)
        self.assertIn("Legend: Q = safe queen, * = conflicting queen", ascii_board)
        self.assertIn("0 attacking pairs", render_ascii_board([2, 5, 3, 1, 7, 4, 6, 0]))

        rr = random_restart_n_queens(board_size=8, max_restarts=50, seed=42)
        self.assertIn("RANDOM-RESTART HILL CLIMBING: 8-QUEENS", format_random_restart_summary(rr))

        payload = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(payload["final_attacks"], 1)
        self.assertTrue(payload["is_local_minimum"])

        rr_payload = json.loads(json.dumps(rr.to_dict()))
        self.assertTrue(rr_payload["solved"])

        self.assertIn("State-Space Representation", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "n_queens.png"
            saved = plot_n_queens_board(result, save_path=out_path, show=False)
            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

        with patch("sys.stdout"):
            self.assertEqual(n_queens_cli_main(["--sample"]), 0)


if __name__ == "__main__":
    unittest.main()
