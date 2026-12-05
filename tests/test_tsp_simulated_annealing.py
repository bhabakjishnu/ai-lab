"""Unit tests for Question 44: TSP using Simulated Annealing."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_tsp_simulated_annealing import main as tsp_cli_main
from src.tsp_simulated_annealing import (
    DEFAULT_ALPHA,
    DEFAULT_INITIAL_TEMP,
    DEFAULT_MAP_BOUNDS,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MIN_TEMP,
    DEFAULT_NUM_CITIES,
    DEFAULT_RANDOM_SEED,
    City,
    CoolingSchedule,
    NeighborMove,
    TerminationReason,
    brute_force_optimal_tsp,
    build_distance_matrix,
    calculate_acceptance_probability,
    calculate_route_distance,
    calculate_route_distance_from_cities,
    compare_neighbor_strategies,
    cool_temperature,
    format_ascii_tour_map,
    format_sample_output,
    format_strategy_comparison_table,
    format_tour_path,
    format_tsp_summary,
    generate_insert_neighbor,
    generate_neighbor,
    generate_random_cities,
    generate_swap_neighbor,
    generate_two_opt_neighbor,
    get_theoretical_foundations,
    get_viva_qa_reference,
    plot_tsp_route,
    solve_tsp_simulated_annealing,
    validate_cities,
    validate_tour,
)


class TestTSPSimulatedAnnealing(unittest.TestCase):
    """Comprehensive tests for Question 44 TSP using Simulated Annealing."""

    def test_generate_random_cities_reproducible_and_bounded(self) -> None:
        cities_a = generate_random_cities(num_cities=10, bounds=(0.0, 100.0), seed=42)
        cities_b = generate_random_cities(num_cities=10, bounds=(0.0, 100.0), seed=42)
        self.assertEqual(cities_a, cities_b)
        self.assertEqual(len(cities_a), 10)
        for idx, city in enumerate(cities_a):
            self.assertEqual(city.index, idx)
            self.assertEqual(city.name, f"C{idx}")
            self.assertGreaterEqual(city.x, 0.0)
            self.assertLessEqual(city.x, 100.0)
            self.assertGreaterEqual(city.y, 0.0)
            self.assertLessEqual(city.y, 100.0)

        for bad_n in (0, 1, 2, -5, True):
            with self.subTest(bad_n=bad_n), self.assertRaises(ValueError):
                generate_random_cities(num_cities=bad_n)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            generate_random_cities(bounds=(50.0, 10.0))

    def test_distance_matrix_and_closed_loop_route_distance(self) -> None:
        # Unit square: (0,0) -> (3,0) -> (3,4) -> (0,4) -> (0,0) has perimeter 14.0
        square_cities = [
            City(0, "C0", 0.0, 0.0),
            City(1, "C1", 3.0, 0.0),
            City(2, "C2", 3.0, 4.0),
            City(3, "C3", 0.0, 4.0),
        ]
        matrix = build_distance_matrix(square_cities)
        self.assertEqual(len(matrix), 4)
        for i in range(4):
            self.assertEqual(matrix[i][i], 0.0)
            for j in range(4):
                self.assertAlmostEqual(matrix[i][j], matrix[j][i], places=12)

        self.assertAlmostEqual(matrix[0][2], 5.0, places=12)
        perimeter = calculate_route_distance([0, 1, 2, 3], matrix)
        self.assertAlmostEqual(perimeter, 14.0, places=12)
        self.assertAlmostEqual(
            calculate_route_distance_from_cities([0, 1, 2, 3], square_cities),
            14.0,
            places=12,
        )

        # Diagonal crossing order (0 -> 2 -> 1 -> 3 -> 0) is strictly longer (5 + 4 + 5 + 4 = 18)
        crossed = calculate_route_distance([0, 2, 1, 3], matrix)
        self.assertAlmostEqual(crossed, 18.0, places=12)

    def test_validation_errors_for_cities_and_tours(self) -> None:
        cities = generate_random_cities(num_cities=4, seed=7)
        self.assertEqual(len(validate_cities(cities)), 4)

        with self.assertRaises(ValueError):
            validate_cities(cities[:2])
        with self.assertRaises(ValueError):
            validate_cities([City(0, "C0", 0.0, 0.0), City(2, "C2", 1.0, 1.0), City(3, "C3", 2.0, 2.0)])
        with self.assertRaises(ValueError):
            validate_cities([City(0, "C0", float("nan"), 0.0), cities[1], cities[2]])

        self.assertEqual(validate_tour([3, 1, 0, 2], 4), (3, 1, 0, 2))
        for bad_tour in ([0, 1, 2], [0, 0, 1, 2], [0, 1, 2, 4], [0, 1, 2, True]):
            with self.subTest(bad_tour=bad_tour), self.assertRaises(ValueError):
                validate_tour(bad_tour, 4)  # type: ignore[arg-type]

    def test_permutation_neighbor_operators_preserve_validity(self) -> None:
        base_tour = list(range(10))
        rng = random.Random(123)

        for _ in range(30):
            swapped, (i, j) = generate_swap_neighbor(base_tour, rng)
            self.assertEqual(sorted(swapped), base_tour)
            self.assertNotEqual(i, j)
            diffs = [idx for idx in range(10) if swapped[idx] != base_tour[idx]]
            self.assertEqual(sorted(diffs), sorted((i, j)))

            two_opt, (a, b) = generate_two_opt_neighbor(base_tour, rng)
            self.assertEqual(sorted(two_opt), base_tour)
            self.assertLess(a, b)
            self.assertEqual(two_opt[a : b + 1], base_tour[a : b + 1][::-1])

            inserted, _ = generate_insert_neighbor(base_tour, rng)
            self.assertEqual(sorted(inserted), base_tour)

        for move in NeighborMove:
            cand, _ = generate_neighbor(base_tour, rng, move=move)
            self.assertEqual(sorted(cand), base_tour)

    def test_metropolis_acceptance_probability_for_minimization(self) -> None:
        # Shorter or equal tours (delta <= 0) always accepted.
        self.assertEqual(calculate_acceptance_probability(0.0, 100.0), 1.0)
        self.assertEqual(calculate_acceptance_probability(-12.5, 0.01), 1.0)

        # Longer tours (delta > 0) accepted with exp(-delta / T).
        p_hot = calculate_acceptance_probability(5.0, 1000.0)
        self.assertAlmostEqual(p_hot, math.exp(-5.0 / 1000.0), places=12)
        self.assertGreater(p_hot, 0.99)

        p_cold = calculate_acceptance_probability(10.0, 2.0)
        self.assertAlmostEqual(p_cold, math.exp(-5.0), places=12)

        # Zero temperature or extreme exponent cleanly returns 0.0.
        self.assertEqual(calculate_acceptance_probability(1.0, 0.0), 0.0)
        self.assertEqual(calculate_acceptance_probability(1000.0, 1e-3), 0.0)

        with self.assertRaises(ValueError):
            calculate_acceptance_probability(1.0, -1.0)

    def test_cooling_schedules_behavior_and_validation(self) -> None:
        self.assertAlmostEqual(
            cool_temperature(1000.0, 0.99, iteration=0, initial_temp=1000.0),
            990.0,
            places=10,
        )
        self.assertAlmostEqual(
            cool_temperature(
                500.0,
                0.99,
                iteration=4,
                initial_temp=1000.0,
                schedule=CoolingSchedule.LINEAR,
                max_iterations=10,
            ),
            500.0,
            places=10,
        )
        self.assertAlmostEqual(
            cool_temperature(
                1000.0,
                1.0,
                iteration=0,
                initial_temp=1000.0,
                schedule=CoolingSchedule.LOGARITHMIC,
            ),
            1000.0 / (1.0 + math.log(2.0)),
            places=10,
        )
        with self.assertRaises(ValueError):
            cool_temperature(1000.0, 1.0, iteration=0, initial_temp=1000.0)

    def test_10_city_tsp_sa_reaches_global_optimum_and_improves_distance(self) -> None:
        result = solve_tsp_simulated_annealing(
            num_cities=DEFAULT_NUM_CITIES,
            bounds=DEFAULT_MAP_BOUNDS,
            initial_temp=DEFAULT_INITIAL_TEMP,
            alpha=DEFAULT_ALPHA,
            min_temp=DEFAULT_MIN_TEMP,
            max_iterations=DEFAULT_MAX_ITERATIONS,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertEqual(result.num_cities, 10)
        self.assertEqual(sorted(result.initial_tour), list(range(10)))
        self.assertEqual(sorted(result.best_tour), list(range(10)))
        self.assertLess(result.best_distance, result.initial_distance)
        self.assertGreater(result.improvement_pct, 40.0)
        self.assertEqual(result.termination_reason, TerminationReason.TEMPERATURE_COOLED)
        self.assertLessEqual(result.final_temp, DEFAULT_MIN_TEMP)
        self.assertEqual(len(result.history), result.iterations_run)
        self.assertEqual(result.accepted_moves + result.rejected_moves, result.iterations_run)
        self.assertGreater(result.worse_moves_accepted, 0)

        # Verify monotonic temperature decay and non-increasing best distance.
        temps = [step.temperature for step in result.history]
        self.assertTrue(all(b < a for a, b in zip(temps, temps[1:])))
        bests = [step.best_distance for step in result.history]
        self.assertTrue(all(b <= a for a, b in zip(bests, bests[1:])))

        # Verify exact match against exhaustive brute force for seed=42.
        _, exact_dist = brute_force_optimal_tsp(result.distance_matrix)
        self.assertAlmostEqual(result.best_distance, exact_dist, places=6)

        # Verify sample output format.
        sample_str = format_sample_output(result)
        self.assertRegex(
            sample_str,
            r"^Initial Dist: \d+\.\d{2}\. Optimized Dist: \d+\.\d{2}\.$",
        )

    def test_termination_max_iterations_and_explicit_initial_tour(self) -> None:
        cities = generate_random_cities(num_cities=6, seed=99)
        custom_tour = [5, 3, 1, 4, 2, 0]
        capped = solve_tsp_simulated_annealing(
            cities=cities,
            initial_tour=custom_tour,
            initial_temp=1000.0,
            alpha=0.995,
            max_iterations=50,
            min_temp=1e-6,
            neighbor_move=NeighborMove.TWO_OPT,
            seed=11,
        )
        self.assertEqual(capped.initial_tour, tuple(custom_tour))
        self.assertEqual(capped.iterations_run, 50)
        self.assertEqual(capped.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        self.assertLessEqual(capped.best_distance, capped.initial_distance)

    def test_brute_force_guard_for_large_n(self) -> None:
        matrix_11 = [[0.0] * 11 for _ in range(11)]
        with self.assertRaises(ValueError):
            brute_force_optimal_tsp(matrix_11)

    def test_strategy_comparison_formatting_and_plotting(self) -> None:
        rows = compare_neighbor_strategies(
            num_cities=8, max_iterations=400, trials=3, base_seed=10
        )
        self.assertEqual(len(rows), 3)
        table = format_strategy_comparison_table(rows)
        self.assertIn("NEIGHBOR STRATEGY COMPARISON", table)
        self.assertIn("Swap", table)
        self.assertIn("2-Opt", table)

        result = solve_tsp_simulated_annealing(max_iterations=500, seed=42)
        summary = format_tsp_summary(result)
        self.assertIn("TRAVELING SALESPERSON PROBLEM", summary)
        self.assertIn("Initial Distance", summary)
        self.assertIn("Optimized Distance", summary)

        route_str = format_tour_path(result.best_tour, result.cities)
        parts = route_str.split(" -> ")
        self.assertEqual(len(parts), 11)
        self.assertEqual(parts[0], parts[-1])

        ascii_map = format_ascii_tour_map(result)
        self.assertIn("2D City Map", ascii_map)
        self.assertIn("S", ascii_map)

        payload = result.to_dict()
        serialized = json.dumps(payload)
        self.assertIn("best_distance", serialized)
        self.assertIn("initial_route_str", serialized)

        self.assertIn("Combinatorial Explosion", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "tsp_route.png"
            saved = plot_tsp_route(result, save_path=out_path, show=False)
            self.assertEqual(saved, out_path)
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)

    def test_cli_runner_modes(self) -> None:
        stdout_trap = io.StringIO()
        with patch("sys.stdout", stdout_trap):
            code = tsp_cli_main(["--sample", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertRegex(
            stdout_trap.getvalue().strip(),
            r"^Initial Dist: \d+\.\d{2}\. Optimized Dist: \d+\.\d{2}\.$",
        )

        stdout_trap = io.StringIO()
        with patch("sys.stdout", stdout_trap):
            code = tsp_cli_main(["--json", "--exact-check", "--max-iterations", "300"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout_trap.getvalue())
        self.assertIn("exact_optimal_distance", payload)
        self.assertIn("optimality_gap_pct", payload)

        for flag in ("--theory", "--viva", "--visual", "--compare-moves"):
            args = [flag] if flag in ("--theory", "--viva") else [flag, "--max-iterations", "200"]
            stdout_trap = io.StringIO()
            with patch("sys.stdout", stdout_trap):
                code = tsp_cli_main(args)
            self.assertEqual(code, 0)
            self.assertTrue(len(stdout_trap.getvalue().strip()) > 0)


if __name__ == "__main__":
    unittest.main()
