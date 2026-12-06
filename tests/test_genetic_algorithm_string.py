"""Unit tests for Question 45: Genetic Algorithm - Target String Matching."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from src.genetic_algorithm_string import (
    ALPHANUMERIC_SPACE_CHARSET,
    DEFAULT_MUTATION_RATE,
    DEFAULT_POPULATION_SIZE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TARGET,
    UPPERCASE_CHARSET,
    CrossoverMethod,
    SelectionStrategy,
    TerminationReason,
    apply_crossover,
    compare_mutation_rates,
    compare_selection_strategies,
    crossover_single_point,
    crossover_two_point,
    crossover_uniform,
    evaluate_fitness,
    evaluate_population,
    format_evolution_trace,
    format_ga_summary,
    format_match_mask,
    format_mutation_comparison_table,
    format_sample_output,
    format_strategy_comparison_table,
    generate_initial_population,
    generate_random_individual,
    get_theoretical_foundations,
    get_viva_qa_reference,
    infer_charset,
    mutate_string,
    plot_ga_evolution,
    resolve_charset,
    run_genetic_algorithm,
    select_parent,
    select_parent_rank,
    select_parent_roulette,
    select_parent_tournament,
)


class TestGeneticAlgorithmString(unittest.TestCase):
    """Comprehensive tests for Question 45 Genetic Algorithm string matching."""

    def test_charset_inference_and_validation(self) -> None:
        self.assertEqual(infer_charset("HELLO"), UPPERCASE_CHARSET)
        self.assertEqual(infer_charset("Hello 45"), ALPHANUMERIC_SPACE_CHARSET)
        punct_charset = infer_charset("Hi, AI!")
        for ch in "Hi, AI!":
            self.assertIn(ch, punct_charset)

        self.assertEqual(resolve_charset("AAB", "ABA"), "AB")

        with self.assertRaises(ValueError):
            infer_charset("")
        with self.assertRaises(ValueError):
            resolve_charset("HELLO", "")
        with self.assertRaises(ValueError):
            resolve_charset("HELLO", "ABCD")

    def test_population_generation_length_and_reproducibility(self) -> None:
        rng_a = random.Random(42)
        rng_b = random.Random(42)
        pop_a = generate_initial_population(25, 7, UPPERCASE_CHARSET, rng_a)
        pop_b = generate_initial_population(25, 7, UPPERCASE_CHARSET, rng_b)
        self.assertEqual(pop_a, pop_b)
        self.assertEqual(len(pop_a), 25)
        for ind in pop_a:
            self.assertEqual(len(ind), 7)
            self.assertTrue(all(ch in UPPERCASE_CHARSET for ch in ind))

        single = generate_random_individual(1, "XYZ", random.Random(1))
        self.assertEqual(len(single), 1)
        self.assertIn(single, "XYZ")

        for bad_pop in (0, 1, -3, True):
            with self.subTest(bad_pop=bad_pop), self.assertRaises(ValueError):
                generate_initial_population(bad_pop, 5, UPPERCASE_CHARSET, rng_a)  # type: ignore[arg-type]

    def test_fitness_evaluation_positional_and_length_mismatch(self) -> None:
        self.assertEqual(evaluate_fitness("HELLO", "HELLO"), 5)
        self.assertEqual(evaluate_fitness("ZZZZZ", "HELLO"), 0)
        self.assertEqual(evaluate_fitness("CELLO", "HELLO"), 4)
        # Anagrams: positional match only counts exact index matches.
        self.assertEqual(evaluate_fitness("LLOHE", "HELLO"), 0)
        self.assertEqual(evaluate_fitness("OELLH", "HELLO"), 3)  # E, L, L at pos 1,2,3
        self.assertEqual(evaluate_fitness("EHLLO", "HELLO"), 3)  # L, L, O at pos 2,3,4
        self.assertEqual(evaluate_fitness("OLLEH", "HELLO"), 1)  # middle L at pos 2

        scores = evaluate_population(["HELLO", "CELLO", "AAAAA"], "HELLO")
        self.assertEqual(scores, [5, 4, 0])

        with self.assertRaises(ValueError):
            evaluate_fitness("HELL", "HELLO")

    def test_selection_strategies_handle_zero_fitness_and_valid_parents(self) -> None:
        pop = ["AAAA", "BBBB", "CCCC", "DDDD"]
        zero_fitnesses = [0, 0, 0, 0]
        rng = random.Random(7)

        for strategy in SelectionStrategy:
            parent = select_parent(pop, zero_fitnesses, rng, strategy=strategy)
            self.assertIn(parent, pop)

        skewed = [0, 0, 0, 4]
        self.assertIn(select_parent_tournament(pop, skewed, rng, tournament_size=3), pop)
        self.assertIn(select_parent_roulette(pop, skewed, rng), pop)
        self.assertIn(select_parent_rank(pop, skewed, rng), pop)

        with self.assertRaises(ValueError):
            select_parent([], [], rng)

    def test_crossover_operators_and_length_one_edge_case(self) -> None:
        rng = random.Random(10)
        p1, p2 = "AAAAA", "BBBBB"

        c1, c2 = crossover_single_point(p1, p2, rng)
        self.assertEqual(len(c1), 5)
        self.assertEqual(len(c2), 5)
        # Single-point cut preserves complementary lengths of A and B.
        self.assertEqual(c1.count("A") + c2.count("A"), 5)
        self.assertEqual(c1.count("B") + c2.count("B"), 5)
        self.assertTrue(c1.startswith("A") and c1.endswith("B"))

        # Length-1 edge case must return parents cleanly without randint error.
        self.assertEqual(crossover_single_point("A", "B", rng), ("A", "B"))
        self.assertEqual(crossover_two_point("AB", "CD", rng)[0].__len__(), 2)

        t1, t2 = crossover_two_point("AAAAAA", "BBBBBB", rng)
        self.assertEqual(len(t1), 6)
        self.assertEqual(t1.count("A") + t2.count("A"), 6)

        u1, u2 = crossover_uniform(p1, p2, rng)
        self.assertEqual(len(u1), 5)
        self.assertEqual(len(u2), 5)

        # Crossover rate 0.0 copies parents verbatim.
        no_cross = apply_crossover(p1, p2, rng, crossover_rate=0.0)
        self.assertEqual(no_cross, (p1, p2))

        with self.assertRaises(ValueError):
            crossover_single_point("ABC", "ABCD", rng)

    def test_mutation_rates_and_counts(self) -> None:
        rng = random.Random(99)
        unchanged, count_zero = mutate_string("HELLO", 0.0, UPPERCASE_CHARSET, rng)
        self.assertEqual(unchanged, "HELLO")
        self.assertEqual(count_zero, 0)

        mutated, count_all = mutate_string("HELLO", 1.0, UPPERCASE_CHARSET, rng)
        self.assertEqual(len(mutated), 5)
        self.assertEqual(count_all, 5)
        self.assertTrue(all(ch in UPPERCASE_CHARSET for ch in mutated))

        with self.assertRaises(ValueError):
            mutate_string("HELLO", 1.5, UPPERCASE_CHARSET, rng)

    def test_sample_run_matches_hello_deterministically(self) -> None:
        result = run_genetic_algorithm(
            target=DEFAULT_TARGET,
            population_size=DEFAULT_POPULATION_SIZE,
            mutation_rate=DEFAULT_MUTATION_RATE,
            seed=DEFAULT_RANDOM_SEED,
        )
        self.assertTrue(result.found)
        self.assertEqual(result.matched_generation, 5)
        self.assertEqual(result.best_individual, "HELLO")
        self.assertEqual(result.best_fitness, 5)
        self.assertEqual(result.max_fitness, 5)
        self.assertEqual(result.termination_reason, TerminationReason.TARGET_MATCHED)
        self.assertEqual(format_sample_output(result), "Target matched at Generation 5.")
        self.assertEqual(len(result.history), result.generations_run + 1)
        self.assertTrue(result.history[-1].matched_target)

        # Reproducibility check.
        repeat = run_genetic_algorithm(seed=DEFAULT_RANDOM_SEED)
        self.assertEqual(result.matched_generation, repeat.matched_generation)
        self.assertEqual(result.history, repeat.history)

    def test_generation_zero_immediate_match_and_max_generations_cap(self) -> None:
        # Degenerate charset guarantees immediate match in initial population (Gen 0).
        gen0_res = run_genetic_algorithm(
            target="AAA",
            population_size=4,
            mutation_rate=0.0,
            charset="A",
            seed=1,
        )
        self.assertTrue(gen0_res.found)
        self.assertEqual(gen0_res.matched_generation, 0)
        self.assertEqual(gen0_res.generations_run, 0)
        self.assertEqual(format_sample_output(gen0_res), "Target matched at Generation 0.")

        # Very low max_generations cap on long string triggers MAX_GENERATIONS_REACHED.
        capped = run_genetic_algorithm(
            target="SUPERCALIFRAGILISTIC",
            population_size=10,
            mutation_rate=0.01,
            max_generations=2,
            seed=42,
        )
        self.assertFalse(capped.found)
        self.assertIsNone(capped.matched_generation)
        self.assertEqual(capped.generations_run, 2)
        self.assertEqual(
            capped.termination_reason, TerminationReason.MAX_GENERATIONS_REACHED
        )
        self.assertIn("Target not matched within 2 generations", format_sample_output(capped))

    def test_single_char_mixed_phrase_and_all_operators(self) -> None:
        one_char = run_genetic_algorithm(target="Z", population_size=20, mutation_rate=0.05, seed=7)
        self.assertTrue(one_char.found)
        self.assertEqual(one_char.best_individual, "Z")

        phrase = run_genetic_algorithm(
            target="AI Lab 45!",
            population_size=120,
            mutation_rate=0.04,
            max_generations=400,
            seed=42,
        )
        self.assertTrue(phrase.found)
        self.assertEqual(phrase.best_individual, "AI Lab 45!")

        for strategy in SelectionStrategy:
            for crossover in CrossoverMethod:
                res = run_genetic_algorithm(
                    target="CODE",
                    population_size=60,
                    mutation_rate=0.02,
                    max_generations=300,
                    selection_strategy=strategy,
                    crossover_method=crossover,
                    seed=42,
                )
                self.assertTrue(res.found, msg=f"Failed for {strategy} + {crossover}")

    def test_input_validation_errors(self) -> None:
        invalid_kwargs = [
            {"target": ""},
            {"population_size": 1},
            {"population_size": True},
            {"mutation_rate": -0.01},
            {"mutation_rate": 1.1},
            {"mutation_rate": float("nan")},
            {"crossover_rate": -0.1},
            {"elitism_count": -1},
            {"elitism_count": 100, "population_size": 100},
            {"tournament_size": 0},
            {"tournament_size": 101, "population_size": 100},
            {"max_generations": 0},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_genetic_algorithm(**kwargs)  # type: ignore[arg-type]

    def test_comparisons_formatting_json_plotting_and_viva(self) -> None:
        strat_results = compare_selection_strategies(target="HELLO", seed=42)
        self.assertEqual(set(strat_results.keys()), set(SelectionStrategy))
        strat_table = format_strategy_comparison_table(strat_results)
        self.assertIn("SELECTION STRATEGY COMPARISON", strat_table)
        self.assertIn("tournament", strat_table)

        mut_results = compare_mutation_rates(
            rates=(0.0, 0.01, 0.1), target="HELLO", seed=42
        )
        self.assertEqual(len(mut_results), 3)
        mut_table = format_mutation_comparison_table(mut_results)
        self.assertIn("MUTATION RATE COMPARISON", mut_table)

        res = strat_results[SelectionStrategy.TOURNAMENT]
        self.assertEqual(format_match_mask("CELLO", "HELLO"), ".^^^^")
        self.assertIn("GENETIC ALGORITHM - TARGET STRING MATCHING", format_ga_summary(res))
        self.assertIn("GENERATION-BY-GENERATION EVOLUTION TRACE", format_evolution_trace(res))
        self.assertIn("GENERATION-BY-GENERATION EVOLUTION TRACE", format_evolution_trace(res, max_rows=3))
        self.assertIn("GENERATION-BY-GENERATION EVOLUTION TRACE", format_evolution_trace(res, max_rows=1))

        payload = json.loads(json.dumps(res.to_dict()))
        self.assertEqual(payload["target"], "HELLO")
        self.assertEqual(payload["matched_generation"], 5)
        self.assertEqual(payload["formatted_output"], "Target matched at Generation 5.")

        self.assertIn("Schema Theorem", get_theoretical_foundations())
        viva = get_viva_qa_reference()
        self.assertGreaterEqual(len(viva), 3)
        joined_viva = " ".join(item["question"] + " " + item["answer"] for item in viva)
        self.assertIn("Mutation", joined_viva)
        self.assertIn("diversity", joined_viva)
        self.assertIn("fitness", joined_viva.lower())

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "ga_evolution.png"
            saved = plot_ga_evolution(res, save_path=out_file, show=False)
            self.assertEqual(saved, out_file)
            self.assertTrue(out_file.exists())
            self.assertGreater(out_file.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
