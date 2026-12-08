"""Unit tests for Question 47: Genetic Algorithm - N-Queens."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from src.genetic_algorithm_n_queens import (
    DEFAULT_BOARD_SIZE,
    DEFAULT_POPULATION_SIZE,
    CrossoverMethod,
    RepresentationMode,
    SelectionStrategy,
    TerminationReason,
    apply_crossover,
    compare_crossover_methods,
    compare_representations,
    compare_selection_strategies,
    count_attacking_pairs,
    crossover_order,
    crossover_pmx,
    crossover_single_point,
    crossover_two_point,
    crossover_uniform,
    evaluate_chromosome,
    evaluate_fitness,
    evaluate_population,
    find_attacking_pairs,
    format_board_ascii,
    format_board_compact,
    format_crossover_comparison_table,
    format_evolution_trace,
    format_nqueens_summary,
    format_representation_comparison_table,
    format_sample_output,
    format_selection_comparison_table,
    generate_initial_population,
    generate_random_chromosome,
    get_theoretical_foundations,
    get_viva_qa_reference,
    max_non_attacking_pairs,
    mutate_chromosome,
    parse_chromosome_string,
    plot_nqueens_evolution,
    resolve_crossover_method,
    run_nqueens_ga,
    search_space_size,
    select_parent,
    validate_chromosome,
)


class TestGeneticAlgorithmNQueens(unittest.TestCase):
    """Comprehensive tests for Question 47 GA N-Queens solver."""

    def test_validation_parsing_and_search_space(self) -> None:
        self.assertEqual(max_non_attacking_pairs(8), 28)
        self.assertEqual(max_non_attacking_pairs(4), 6)
        self.assertEqual(max_non_attacking_pairs(1), 0)

        self.assertEqual(search_space_size(8, RepresentationMode.STANDARD), 8**8)
        self.assertEqual(search_space_size(8, RepresentationMode.PERMUTATION), 40_320)

        parsed = parse_chromosome_string("[4,2,0,6,1,7,5,3]")
        self.assertEqual(parsed, [4, 2, 0, 6, 1, 7, 5, 3])
        self.assertEqual(
            parse_chromosome_string("4 2 0 6 1 7 5 3", RepresentationMode.PERMUTATION),
            [4, 2, 0, 6, 1, 7, 5, 3],
        )

        with self.assertRaises(ValueError):
            validate_chromosome([0, 0, 1, 2], RepresentationMode.PERMUTATION)
        with self.assertRaises(ValueError):
            validate_chromosome([0, 8, 2, 3])
        with self.assertRaises(ValueError):
            validate_chromosome([True, 1, 2, 3])
        with self.assertRaises(ValueError):
            validate_chromosome([])
        with self.assertRaises(ValueError):
            parse_chromosome_string("")
        with self.assertRaises(ValueError):
            parse_chromosome_string("1, x, 2, 3")

    def test_fitness_strictly_counts_non_attacking_pairs(self) -> None:
        # Known valid 8-Queens solution from sample output: 28 non-attacking pairs, 0 attacks.
        sample_solution = [4, 2, 0, 6, 1, 7, 5, 3]
        self.assertEqual(evaluate_fitness(sample_solution), 28)
        self.assertEqual(count_attacking_pairs(sample_solution), 0)
        self.assertEqual(find_attacking_pairs(sample_solution), [])
        ev = evaluate_chromosome(sample_solution)
        self.assertTrue(ev.is_solution)
        self.assertEqual(ev.max_fitness, 28)
        self.assertEqual(ev.to_dict()["fitness"], 28)

        # All queens on row 0 -> all C(8,2) = 28 pairs attack each other -> 0 fitness.
        all_row_zero = [0] * 8
        self.assertEqual(evaluate_fitness(all_row_zero), 0)
        self.assertEqual(count_attacking_pairs(all_row_zero), 28)

        # Main diagonal -> all 28 pairs attack each other -> 0 fitness.
        diagonal = list(range(8))
        self.assertEqual(evaluate_fitness(diagonal), 0)
        self.assertEqual(count_attacking_pairs(diagonal), 28)

        # 4-Queens: [1, 3, 0, 2] is valid (6/6), [0, 1, 0, 2] has row+diag conflicts.
        self.assertEqual(evaluate_fitness([1, 3, 0, 2]), 6)
        pop_fits = evaluate_population([[1, 3, 0, 2], [0, 0, 0, 0]])
        self.assertEqual(pop_fits, [6, 0])

    def test_population_generation_and_selection_bias(self) -> None:
        rng = random.Random(42)
        std_pop = generate_initial_population(25, 8, rng=rng, representation=RepresentationMode.STANDARD)
        self.assertEqual(len(std_pop), 25)
        for chrom in std_pop:
            self.assertEqual(len(chrom), 8)
            self.assertTrue(all(0 <= r < 8 for r in chrom))

        perm_pop = generate_initial_population(25, 8, rng=rng, representation=RepresentationMode.PERMUTATION)
        for chrom in perm_pop:
            self.assertEqual(sorted(chrom), list(range(8)))

        single = generate_random_chromosome(8, seed=1, representation=RepresentationMode.PERMUTATION)
        self.assertEqual(sorted(single), list(range(8)))

        # Verify selection strategies bias toward high fitness and handle all-zero fitness.
        pop = [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [1, 3, 0, 2]]
        zero_fits = [0, 0, 0, 0]
        for strategy in SelectionStrategy:
            picked = select_parent(pop, zero_fits, rng, strategy=strategy)
            self.assertIn(picked, pop)

        skewed_fits = [0, 0, 0, 6]
        roulette_picks = [
            select_parent(pop, skewed_fits, rng, strategy=SelectionStrategy.ROULETTE)
            for _ in range(20)
        ]
        self.assertTrue(all(pick == [1, 3, 0, 2] for pick in roulette_picks))

        tournament_picks = [
            select_parent(pop, skewed_fits, rng, strategy=SelectionStrategy.TOURNAMENT, tournament_size=3)
            for _ in range(50)
        ]
        self.assertGreater(tournament_picks.count([1, 3, 0, 2]), 25)

    def test_crossover_operators_and_representation_compatibility(self) -> None:
        rng = random.Random(7)
        parent_a = [0, 1, 2, 3, 4, 5, 6, 7]
        parent_b = [7, 6, 5, 4, 3, 2, 1, 0]

        for method in (CrossoverMethod.SINGLE_POINT, CrossoverMethod.TWO_POINT, CrossoverMethod.UNIFORM):
            child_a, child_b = apply_crossover(
                parent_a, parent_b, rng, crossover_method=method, crossover_rate=1.0
            )
            self.assertEqual(len(child_a), 8)
            self.assertEqual(len(child_b), 8)

        # Single-point splice guarantees prefix from one parent and suffix from the other.
        ca, cb = crossover_single_point(parent_a, parent_b, random.Random(3))
        self.assertTrue(any(ca == parent_a[:k] + parent_b[k:] for k in range(1, 8)))
        self.assertTrue(any(cb == parent_b[:k] + parent_a[k:] for k in range(1, 8)))

        ca2, cb2 = crossover_two_point(parent_a, parent_b, random.Random(3))
        self.assertEqual(len(ca2), 8)
        self.assertEqual(len(cb2), 8)

        cau, cbu = crossover_uniform(parent_a, parent_b, random.Random(3), swap_prob=0.5)
        for i in range(8):
            self.assertEqual({cau[i], cbu[i]}, {parent_a[i], parent_b[i]})

        # Permutation crossovers (OX1 and PMX) must preserve exact permutation invariants.
        perm_a = [4, 2, 0, 6, 1, 7, 5, 3]
        perm_b = [0, 4, 7, 5, 2, 6, 1, 3]
        for fn in (crossover_order, crossover_pmx):
            oc1, oc2 = fn(perm_a, perm_b, random.Random(11))
            self.assertEqual(sorted(oc1), list(range(8)))
            self.assertEqual(sorted(oc2), list(range(8)))

        # Crossover rate 0.0 copies parents untouched.
        unmodified_a, unmodified_b = apply_crossover(parent_a, parent_b, rng, crossover_rate=0.0)
        self.assertEqual(unmodified_a, parent_a)
        self.assertEqual(unmodified_b, parent_b)

        with self.assertRaises(ValueError):
            resolve_crossover_method(RepresentationMode.PERMUTATION, CrossoverMethod.SINGLE_POINT)
        with self.assertRaises(ValueError):
            resolve_crossover_method(RepresentationMode.STANDARD, CrossoverMethod.ORDER)

    def test_mutation_changes_queen_row_or_swaps_in_permutation_mode(self) -> None:
        base = [0, 1, 2, 3, 4, 5, 6, 7]
        rng = random.Random(19)

        # Standard mutation at rate 1.0 modifies exactly one queen's row to a new value.
        mutated = mutate_chromosome(base, rng, mutation_rate=1.0, representation=RepresentationMode.STANDARD)
        diffs = [i for i in range(8) if mutated[i] != base[i]]
        self.assertEqual(len(diffs), 1)
        self.assertTrue(0 <= mutated[diffs[0]] < 8)

        # Permutation mutation at rate 1.0 swaps exactly two queens' rows.
        mutated_perm = mutate_chromosome(
            base, rng, mutation_rate=1.0, representation=RepresentationMode.PERMUTATION
        )
        self.assertEqual(sorted(mutated_perm), list(range(8)))
        swap_diffs = [i for i in range(8) if mutated_perm[i] != base[i]]
        self.assertEqual(len(swap_diffs), 2)

        # Mutation rate 0.0 performs no modification.
        self.assertEqual(mutate_chromosome(base, rng, mutation_rate=0.0), base)

    def test_run_nqueens_ga_solves_sample_and_stops_at_optimum(self) -> None:
        result = run_nqueens_ga(
            board_size=DEFAULT_BOARD_SIZE,
            population_size=DEFAULT_POPULATION_SIZE,
            seed=42,
        )
        self.assertTrue(result.solved)
        self.assertEqual(result.termination_reason, TerminationReason.OPTIMAL_FOUND)
        self.assertEqual(result.best_fitness, 28)
        self.assertEqual(result.max_fitness, 28)
        self.assertEqual(result.attacking_pairs, 0)
        self.assertEqual(evaluate_fitness(result.best_chromosome), 28)
        self.assertEqual(result.solution_generation, result.generations_run)
        self.assertEqual(result.history[-1].generation, result.generations_run)
        self.assertTrue(format_sample_output(result).startswith(f"Solution found Gen {result.solution_generation}: ["))

        # Optional challenge: permutation representation also solves cleanly and shrinks space.
        perm_result = run_nqueens_ga(
            board_size=8,
            population_size=120,
            representation=RepresentationMode.PERMUTATION,
            seed=42,
        )
        self.assertTrue(perm_result.solved)
        self.assertEqual(perm_result.search_space_size, 40_320)
        self.assertEqual(sorted(perm_result.best_chromosome), list(range(8)))
        self.assertEqual(evaluate_fitness(perm_result.best_chromosome), 28)

    def test_edge_cases_stopping_and_invalid_parameters(self) -> None:
        # Optimal solution already present at generation 0 stops immediately.
        optimal = [4, 2, 0, 6, 1, 7, 5, 3]
        init_pop = [optimal] + [[0] * 8 for _ in range(9)]
        res0 = run_nqueens_ga(
            board_size=8,
            population_size=10,
            initial_population=init_pop,
            seed=42,
        )
        self.assertTrue(res0.solved)
        self.assertEqual(res0.generations_run, 0)
        self.assertEqual(res0.solution_generation, 0)

        # Trivial N=1 board solves at Gen 0 with 0/0 fitness.
        res1 = run_nqueens_ga(board_size=1, population_size=4, seed=42)
        self.assertTrue(res1.solved)
        self.assertEqual(res1.best_chromosome, (0,))
        self.assertEqual(res1.best_fitness, 0)

        # Unsolvable N=2 and N=3 stop gracefully at max_generations.
        res3 = run_nqueens_ga(board_size=3, population_size=10, max_generations=5, seed=42)
        self.assertFalse(res3.solved)
        self.assertEqual(res3.termination_reason, TerminationReason.MAX_GENERATIONS_REACHED)
        self.assertEqual(res3.generations_run, 5)
        self.assertIsNone(res3.solution_generation)

        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=3, population_size=10, max_generations=None)
        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=0, population_size=10)
        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=8, population_size=0)
        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=8, population_size=10, elitism_count=10)
        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=8, population_size=10, mutation_rate=1.5)
        with self.assertRaises(ValueError):
            run_nqueens_ga(board_size=8, population_size=4, initial_population=[[0] * 8])

    def test_comparisons_formatting_plotting_and_viva_helpers(self) -> None:
        rep_cmp = compare_representations(board_size=8, population_size=150, max_generations=150, seed=42)
        self.assertIn(RepresentationMode.STANDARD, rep_cmp)
        self.assertIn(RepresentationMode.PERMUTATION, rep_cmp)
        self.assertIn("REPRESENTATION COMPARISON", format_representation_comparison_table(rep_cmp))

        sel_cmp = compare_selection_strategies(board_size=8, population_size=150, max_generations=150, seed=42)
        self.assertEqual(set(sel_cmp.keys()), set(SelectionStrategy))
        self.assertIn("SELECTION STRATEGY COMPARISON", format_selection_comparison_table(sel_cmp))

        cross_cmp = compare_crossover_methods(board_size=8, population_size=150, max_generations=150, seed=42)
        self.assertIn(CrossoverMethod.SINGLE_POINT, cross_cmp)
        self.assertIn("CROSSOVER OPERATOR COMPARISON", format_crossover_comparison_table(cross_cmp))

        sample = rep_cmp[RepresentationMode.PERMUTATION]
        self.assertIn("GENETIC ALGORITHM: 8-QUEENS SOLVER", format_nqueens_summary(sample))
        self.assertIn("Q", format_board_ascii(sample.best_chromosome))
        self.assertIn(format_board_compact(sample.best_chromosome), format_sample_output(sample))
        self.assertIn("N-QUEENS GA EVOLUTION TRACE", format_evolution_trace(sample, max_rows=5))

        payload = json.loads(json.dumps(sample.to_dict()))
        self.assertEqual(payload["board_size"], 8)
        self.assertEqual(payload["representation"], "permutation")

        self.assertIn("THEORETICAL FOUNDATIONS", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 4)
        self.assertTrue(any("suited" in item["question"].lower() for item in viva))

        with tempfile.TemporaryDirectory() as tmpdir:
            plot_path = Path(tmpdir) / "nqueens_ga.png"
            saved = plot_nqueens_evolution(sample, save_path=plot_path, show=False)
            self.assertEqual(saved, plot_path)
            self.assertTrue(plot_path.exists())
            self.assertGreater(plot_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
