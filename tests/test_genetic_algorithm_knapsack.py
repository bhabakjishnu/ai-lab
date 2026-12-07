"""Unit tests for Question 46: Genetic Algorithm - 0/1 Knapsack Problem."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from src.genetic_algorithm_knapsack import (
    BENCHMARK_CAPACITY,
    BENCHMARK_ITEMS,
    DEFAULT_CAPACITY,
    DEFAULT_ITEMS,
    DEFAULT_RANDOM_SEED,
    CrossoverMethod,
    KnapsackItem,
    PenaltyStrategy,
    SelectionStrategy,
    apply_crossover,
    binary_string_to_chromosome,
    calculate_weight_and_value,
    chromosome_to_binary_string,
    compare_crossover_methods,
    compare_penalty_strategies,
    crossover_single_point,
    crossover_two_point,
    crossover_uniform,
    evaluate_chromosome,
    evaluate_fitness,
    evaluate_population,
    format_crossover_comparison_table,
    format_evolution_trace,
    format_knapsack_summary,
    format_penalty_comparison_table,
    format_sample_output,
    generate_initial_population,
    generate_random_chromosome,
    get_theoretical_foundations,
    get_viva_qa_reference,
    mutate_chromosome,
    normalize_items,
    parse_items_spec,
    plot_knapsack_evolution,
    run_knapsack_ga,
    select_parent,
    select_parent_rank,
    select_parent_roulette,
    select_parent_tournament,
    solve_knapsack_exact,
)


class TestGeneticAlgorithmKnapsack(unittest.TestCase):
    """Comprehensive tests for Question 46 GA 0/1 Knapsack solver."""

    def test_item_normalization_parsing_and_validation(self) -> None:
        items = normalize_items([(2, 3), {"weight": 3, "value": 4, "name": "Gem"}])
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0], KnapsackItem(2, 3, "Item 1"))
        self.assertEqual(items[1], KnapsackItem(3.0, 4.0, "Gem"))

        parsed = parse_items_spec("2:3, A:3:4, 4:5, 5:8")
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[1].name, "A")
        self.assertEqual((parsed[3].weight, parsed[3].value), (5.0, 8.0))

        with self.assertRaises(ValueError):
            KnapsackItem(0, 5)
        with self.assertRaises(ValueError):
            KnapsackItem(2, -1)
        with self.assertRaises(ValueError):
            normalize_items([])
        with self.assertRaises(ValueError):
            parse_items_spec("invalid-token")

    def test_binary_representation_and_population_generation(self) -> None:
        self.assertEqual(chromosome_to_binary_string([0, 0, 0, 1]), "0001")
        self.assertEqual(binary_string_to_chromosome("0001"), [0, 0, 0, 1])

        with self.assertRaises(ValueError):
            binary_string_to_chromosome("0120")
        with self.assertRaises(ValueError):
            chromosome_to_binary_string([0, 2])

        rng_a = random.Random(42)
        rng_b = random.Random(42)
        pop_a = generate_initial_population(20, 4, rng_a)
        pop_b = generate_initial_population(20, 4, rng_b)
        self.assertEqual(pop_a, pop_b)
        self.assertEqual(len(pop_a), 20)
        for chrom in pop_a:
            self.assertEqual(len(chrom), 4)
            self.assertTrue(all(bit in (0, 1) for bit in chrom))

        single = generate_random_chromosome(1, random.Random(1))
        self.assertIn(single, ([0], [1]))

    def test_fitness_evaluation_and_penalty_strategies(self) -> None:
        # Sample items: [(2, 3), (3, 4), (4, 5), (5, 8)], Cap = 5
        self.assertEqual(calculate_weight_and_value([0, 0, 0, 1], DEFAULT_ITEMS), (5.0, 8.0))
        self.assertEqual(calculate_weight_and_value([1, 1, 0, 0], DEFAULT_ITEMS), (5.0, 7.0))
        self.assertEqual(calculate_weight_and_value([1, 1, 1, 1], DEFAULT_ITEMS), (14.0, 20.0))

        # Default ZERO penalty: total value if weight <= capacity else 0
        self.assertEqual(
            evaluate_fitness([0, 0, 0, 1], DEFAULT_ITEMS, DEFAULT_CAPACITY),
            8.0,
        )
        self.assertEqual(
            evaluate_fitness([1, 0, 0, 1], DEFAULT_ITEMS, DEFAULT_CAPACITY),
            0.0,
        )

        # Soft linear and quadratic penalties on overweight chromosome [1, 0, 0, 1] (w=7, v=11, excess=2)
        self.assertEqual(
            evaluate_fitness(
                [1, 0, 0, 1],
                DEFAULT_ITEMS,
                DEFAULT_CAPACITY,
                penalty_strategy=PenaltyStrategy.LINEAR,
                penalty_factor=2.0,
            ),
            7.0,
        )
        self.assertEqual(
            evaluate_fitness(
                [1, 0, 0, 1],
                DEFAULT_ITEMS,
                DEFAULT_CAPACITY,
                penalty_strategy=PenaltyStrategy.QUADRATIC,
                penalty_factor=2.0,
            ),
            3.0,
        )

        pop_evals = evaluate_population(
            [[0, 0, 0, 1], [1, 1, 1, 1]],
            DEFAULT_ITEMS,
            DEFAULT_CAPACITY,
        )
        self.assertTrue(pop_evals[0].is_feasible)
        self.assertFalse(pop_evals[1].is_feasible)
        self.assertEqual(pop_evals[1].overweight, 9.0)
        self.assertEqual(pop_evals[1].fitness, 0.0)

        ev = evaluate_chromosome([0, 0, 0, 1], normalize_items(DEFAULT_ITEMS), 5.0)
        self.assertEqual(ev.to_dict()["binary_string"], "0001")

    def test_selection_strategies_handle_all_zero_fitness(self) -> None:
        pop = [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1]]
        zero_fits = [0.0, 0.0, 0.0, 0.0]
        rng = random.Random(7)

        for strategy in SelectionStrategy:
            parent = select_parent(pop, zero_fits, rng, strategy=strategy)
            self.assertIn(parent, pop)

        skewed = [0.0, 0.0, 0.0, 8.0]
        self.assertIn(select_parent_tournament(pop, skewed, rng, tournament_size=3), pop)
        self.assertIn(select_parent_roulette(pop, skewed, rng), pop)
        self.assertIn(select_parent_rank(pop, skewed, rng), pop)

        with self.assertRaises(ValueError):
            select_parent([], [], rng)

    def test_crossover_operators_preserve_gene_counts(self) -> None:
        p1 = [1, 1, 1, 0, 0, 0]
        p2 = [0, 0, 0, 1, 1, 1]
        rng = random.Random(12)

        for fn in (crossover_single_point, crossover_two_point, crossover_uniform):
            c1, c2 = fn(p1, p2, rng)
            self.assertEqual(len(c1), len(p1))
            self.assertEqual(len(c2), len(p2))
            for idx in range(len(p1)):
                self.assertEqual(c1[idx] + c2[idx], p1[idx] + p2[idx])

        # Uniform crossover mixes bits independently without a single contiguous cut
        mixed_c1, mixed_c2 = crossover_uniform(
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0],
            random.Random(3),
            swap_prob=0.5,
        )
        self.assertEqual(len(mixed_c1), 8)
        self.assertTrue(any(bit == 0 for bit in mixed_c1))
        self.assertTrue(any(bit == 1 for bit in mixed_c1))
        self.assertEqual([a + b for a, b in zip(mixed_c1, mixed_c2)], [1] * 8)

        # Crossover rate 0.0 clones parents
        clone1, clone2 = apply_crossover(
            p1, p2, random.Random(1), method=CrossoverMethod.UNIFORM, crossover_rate=0.0
        )
        self.assertEqual((clone1, clone2), (p1, p2))

        with self.assertRaises(ValueError):
            crossover_single_point([1, 0], [1, 0, 1], rng)

    def test_bit_flip_mutation(self) -> None:
        chrom = [0, 1, 0, 1, 0]
        unchanged, zero_count = mutate_chromosome(chrom, 0.0, random.Random(1))
        self.assertEqual(unchanged, chrom)
        self.assertEqual(zero_count, 0)

        flipped, full_count = mutate_chromosome(chrom, 1.0, random.Random(1))
        self.assertEqual(flipped, [1, 0, 1, 0, 1])
        self.assertEqual(full_count, 5)

    def test_exact_knapsack_solver(self) -> None:
        best_bits, best_val, best_w = solve_knapsack_exact(DEFAULT_ITEMS, DEFAULT_CAPACITY)
        self.assertEqual(best_bits, (0, 0, 0, 1))
        self.assertEqual(best_val, 8.0)
        self.assertEqual(best_w, 5.0)

        bench_bits, bench_val, bench_w = solve_knapsack_exact(
            BENCHMARK_ITEMS, BENCHMARK_CAPACITY
        )
        self.assertEqual(bench_val, 309.0)
        self.assertLessEqual(bench_w, BENCHMARK_CAPACITY)
        self.assertEqual(len(bench_bits), len(BENCHMARK_ITEMS))

        # Float branch-and-bound path
        float_bits, float_val, float_w = solve_knapsack_exact(
            [(1.5, 4.0), (2.5, 5.0), (3.5, 7.0)],
            4.0,
        )
        self.assertEqual(float_bits, (1, 1, 0))
        self.assertEqual(float_val, 9.0)
        self.assertEqual(float_w, 4.0)

    def test_sample_knapsack_ga_reproduces_expected_output(self) -> None:
        for method in (CrossoverMethod.SINGLE_POINT, CrossoverMethod.UNIFORM):
            with self.subTest(method=method):
                result = run_knapsack_ga(
                    items=DEFAULT_ITEMS,
                    capacity=DEFAULT_CAPACITY,
                    crossover_method=method,
                    seed=DEFAULT_RANDOM_SEED,
                )
                self.assertEqual(result.best_chromosome, (0, 0, 0, 1))
                self.assertEqual(result.best_binary_string, "0001")
                self.assertEqual(result.best_value, 8.0)
                self.assertEqual(result.best_weight, 5.0)
                self.assertTrue(result.is_feasible)
                self.assertEqual(result.optimal_value, 8.0)
                self.assertEqual(
                    format_sample_output(result),
                    "Best: [0, 0, 0, 1] Value: 8, Weight: 5",
                )

    def test_edge_cases_and_invalid_parameters(self) -> None:
        # Capacity 0 -> empty knapsack [0, 0, 0, 0]
        zero_cap = run_knapsack_ga(
            items=DEFAULT_ITEMS,
            capacity=0,
            population_size=20,
            max_generations=20,
            seed=42,
        )
        self.assertEqual(zero_cap.best_chromosome, (0, 0, 0, 0))
        self.assertEqual(zero_cap.best_value, 0.0)
        self.assertEqual(zero_cap.best_weight, 0.0)
        self.assertTrue(zero_cap.is_feasible)

        # Capacity covers all items -> [1, 1, 1, 1]
        full_cap = run_knapsack_ga(
            items=DEFAULT_ITEMS,
            capacity=100,
            population_size=30,
            max_generations=30,
            seed=42,
        )
        self.assertEqual(full_cap.best_chromosome, (1, 1, 1, 1))
        self.assertEqual(full_cap.best_value, 20.0)
        self.assertEqual(full_cap.best_weight, 14.0)

        with self.assertRaises(ValueError):
            run_knapsack_ga(population_size=1)
        with self.assertRaises(ValueError):
            run_knapsack_ga(population_size=10, elitism_count=10)
        with self.assertRaises(ValueError):
            run_knapsack_ga(mutation_rate=1.5)

    def test_comparisons_formatting_plotting_and_viva_helpers(self) -> None:
        crossover_cmp = compare_crossover_methods(max_generations=30)
        self.assertEqual(set(crossover_cmp.keys()), set(CrossoverMethod))
        cx_table = format_crossover_comparison_table(crossover_cmp)
        self.assertIn("CROSSOVER OPERATOR COMPARISON", cx_table)
        self.assertIn("uniform", cx_table)

        penalty_cmp = compare_penalty_strategies(max_generations=30)
        self.assertEqual(set(penalty_cmp.keys()), set(PenaltyStrategy))
        pen_table = format_penalty_comparison_table(penalty_cmp)
        self.assertIn("PENALTY FUNCTION COMPARISON", pen_table)
        self.assertIn("quadratic", pen_table)

        res = crossover_cmp[CrossoverMethod.UNIFORM]
        summary = format_knapsack_summary(res)
        self.assertIn("GENETIC ALGORITHM - 0/1 KNAPSACK PROBLEM (QUESTION 46)", summary)
        trace = format_evolution_trace(res, max_rows=8)
        self.assertIn("KNAPSACK GA EVOLUTION TRACE", trace)

        payload = json.loads(json.dumps(res.to_dict()))
        self.assertEqual(payload["num_items"], 10)
        self.assertEqual(payload["crossover_method"], "uniform")

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "knapsack_ga.png"
            saved = plot_knapsack_evolution(res, save_path=plot_path, show=False)
            self.assertEqual(saved, plot_path)
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 0)

        theory = get_theoretical_foundations()
        self.assertIn("PENALTY", theory.upper())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)


if __name__ == "__main__":
    unittest.main()
