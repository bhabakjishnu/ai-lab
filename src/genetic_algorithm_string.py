"""Genetic Algorithm for Target String Matching (Question 45).

This module implements a classic Genetic Algorithm (GA) from the Local Search
Algorithms syllabus area to evolve a population of random fixed-length strings
into a user-specified target string.

Fitness Function:
    Number of characters matching the target string at their exact positional
    indices:
        f(s) = sum_{i=0}^{L-1} [s[i] == target[i]]

Evolutionary Loop:
    1. Generate an initial population of ``P`` random strings of length ``L``.
    2. Evaluate fitness ``f(s)`` for every individual in the population.
    3. Select parent strings using fitness-driven selection (Tournament,
       Roulette Wheel, or Rank Selection).
    4. Apply Crossover (Single-Point by default, plus optional Two-Point and
       Uniform crossover) and per-character Mutation at ``mutation_rate``.
    5. Repeat generation by generation until an individual matches ``target``
       exactly (``f(s) == L``) or ``max_generations`` is reached.

Complexity:
    Time Complexity: ``O(Generations * PopSize * Length)``, because each
    generation evaluates, selects, crosses over, and mutates ``PopSize``
    strings of length ``Length``.
    Space Complexity: ``O(PopSize * Length + Generations)`` including the
    per-generation evolution trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import string
import time
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_TARGET: str = "HELLO"
DEFAULT_POPULATION_SIZE: int = 100
DEFAULT_MUTATION_RATE: float = 0.01
DEFAULT_CROSSOVER_RATE: float = 0.9
DEFAULT_ELITISM_COUNT: int = 2
DEFAULT_TOURNAMENT_SIZE: int = 3
DEFAULT_MAX_GENERATIONS: int = 1000
DEFAULT_RANDOM_SEED: int = 42

UPPERCASE_CHARSET: str = string.ascii_uppercase
ALPHANUMERIC_SPACE_CHARSET: str = string.ascii_letters + string.digits + " "
PRINTABLE_CHARSET: str = (
    string.ascii_letters + string.digits + string.punctuation + " "
)


class SelectionStrategy(str, Enum):
    """Supported parent selection mechanisms for the Genetic Algorithm."""

    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    RANK = "rank"


class CrossoverMethod(str, Enum):
    """Supported string crossover operators."""

    SINGLE_POINT = "single_point"
    TWO_POINT = "two_point"
    UNIFORM = "uniform"


class TerminationReason(str, Enum):
    """Reason why the evolutionary loop terminated."""

    TARGET_MATCHED = "target_matched"
    MAX_GENERATIONS_REACHED = "max_generations_reached"


@dataclass(frozen=True)
class GenerationSnapshot:
    """Immutable telemetry record for one GA generation.

    Attributes:
        generation: Generation index (0 = initial random population).
        best_individual: Highest-fitness string in this generation.
        best_fitness: Positional match count of ``best_individual``.
        best_accuracy: Normalized fitness ``best_fitness / len(target)``.
        mean_fitness: Average positional match count across the population.
        worst_fitness: Minimum fitness observed in this generation.
        unique_individuals: Number of distinct strings (population diversity).
        diversity_ratio: ``unique_individuals / population_size`` in ``(0, 1]``.
        matched_target: Whether ``best_individual == target``.
    """

    generation: int
    best_individual: str
    best_fitness: int
    best_accuracy: float
    mean_fitness: float
    worst_fitness: int
    unique_individuals: int
    diversity_ratio: float
    matched_target: bool

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this snapshot."""
        return {
            "generation": self.generation,
            "best_individual": self.best_individual,
            "best_fitness": self.best_fitness,
            "best_accuracy": self.best_accuracy,
            "mean_fitness": self.mean_fitness,
            "worst_fitness": self.worst_fitness,
            "unique_individuals": self.unique_individuals,
            "diversity_ratio": self.diversity_ratio,
            "matched_target": self.matched_target,
        }


@dataclass(frozen=True)
class GeneticAlgorithmResult:
    """Complete outcome and telemetry of a GA target string matching run.

    Attributes:
        target: Target string to evolve toward.
        target_length: Character length ``L`` of ``target``.
        charset: Deduplicated character alphabet used for gene sampling/mutation.
        population_size: Number of individuals per generation.
        mutation_rate: Per-character mutation probability in ``[0.0, 1.0]``.
        crossover_rate: Probability of applying crossover to a parent pair.
        elitism_count: Top individuals preserved verbatim each generation.
        tournament_size: Candidate pool size when using tournament selection.
        max_generations: Configured maximum number of evolutionary generations.
        selection_strategy: Parent selection operator used.
        crossover_method: Crossover operator used.
        seed: Random seed for reproducibility (or ``None`` if unseeded).
        found: ``True`` if an exact match was found.
        matched_generation: Generation index where ``target`` first appeared,
            or ``None`` if not matched within ``max_generations``.
        generations_run: Highest generation index reached.
        best_individual: Best string discovered across the run.
        best_fitness: Highest positional match count achieved.
        max_fitness: Maximum possible fitness (``len(target)``).
        initial_best_individual: Best string in the initial random population.
        initial_best_fitness: Best fitness in the initial random population.
        total_evaluations: Total individual fitness evaluations performed.
        total_mutations: Cumulative character mutations applied.
        termination_reason: Why the evolutionary loop stopped.
        history: Per-generation ``GenerationSnapshot`` trace.
        elapsed_seconds: Wall-clock runtime in seconds.
    """

    target: str
    target_length: int
    charset: str
    population_size: int
    mutation_rate: float
    crossover_rate: float
    elitism_count: int
    tournament_size: int
    max_generations: int
    selection_strategy: SelectionStrategy
    crossover_method: CrossoverMethod
    seed: Optional[int]
    found: bool
    matched_generation: Optional[int]
    generations_run: int
    best_individual: str
    best_fitness: int
    max_fitness: int
    initial_best_individual: str
    initial_best_fitness: int
    total_evaluations: int
    total_mutations: int
    termination_reason: TerminationReason
    history: Tuple[GenerationSnapshot, ...]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable summary of this GA run."""
        return {
            "target": self.target,
            "target_length": self.target_length,
            "charset": self.charset,
            "population_size": self.population_size,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate,
            "elitism_count": self.elitism_count,
            "tournament_size": self.tournament_size,
            "max_generations": self.max_generations,
            "selection_strategy": self.selection_strategy.value,
            "crossover_method": self.crossover_method.value,
            "seed": self.seed,
            "found": self.found,
            "matched_generation": self.matched_generation,
            "generations_run": self.generations_run,
            "best_individual": self.best_individual,
            "best_fitness": self.best_fitness,
            "max_fitness": self.max_fitness,
            "initial_best_individual": self.initial_best_individual,
            "initial_best_fitness": self.initial_best_fitness,
            "total_evaluations": self.total_evaluations,
            "total_mutations": self.total_mutations,
            "termination_reason": self.termination_reason.value,
            "formatted_output": format_sample_output(self),
            "elapsed_seconds": self.elapsed_seconds,
            "history": [snapshot.to_dict() for snapshot in self.history],
        }


def _deduplicate_charset(charset: str) -> str:
    """Preserve order while removing duplicate characters from ``charset``."""
    return "".join(dict.fromkeys(charset))


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Validate that ``value`` is an integer >= ``minimum`` (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_probability(value: float, name: str) -> float:
    """Validate that ``value`` is a finite float in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    prob = float(value)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return prob


def infer_charset(target: str) -> str:
    """Infer an appropriate gene alphabet that covers all characters in ``target``.

    Uses the compact 26-letter uppercase alphabet when ``target`` contains only
    ``A-Z`` (such as ``"HELLO"``), expands to alphanumeric + space when needed,
    and falls back to printable ASCII plus any extra characters in ``target``.
    """
    if not isinstance(target, str) or len(target) == 0:
        raise ValueError("target must be a non-empty string")
    if all(ch in UPPERCASE_CHARSET for ch in target):
        return UPPERCASE_CHARSET
    if all(ch in ALPHANUMERIC_SPACE_CHARSET for ch in target):
        return ALPHANUMERIC_SPACE_CHARSET
    return _deduplicate_charset(PRINTABLE_CHARSET + target)


def resolve_charset(target: str, charset: Optional[str] = None) -> str:
    """Validate or infer the character alphabet for ``target``."""
    if not isinstance(target, str) or len(target) == 0:
        raise ValueError("target must be a non-empty string")
    if charset is None:
        return infer_charset(target)
    if not isinstance(charset, str) or len(charset) == 0:
        raise ValueError("charset must be a non-empty string")
    deduped = _deduplicate_charset(charset)
    missing = [ch for ch in dict.fromkeys(target) if ch not in deduped]
    if missing:
        raise ValueError(
            f"charset is missing target character(s): {''.join(missing)!r}"
        )
    return deduped


def generate_random_individual(
    length: int,
    charset: Sequence[str],
    rng: random.Random,
) -> str:
    """Generate a single random string of exact ``length`` from ``charset``."""
    valid_len = _validate_positive_int(length, "length", minimum=1)
    if not charset:
        raise ValueError("charset must be non-empty")
    return "".join(rng.choices(charset, k=valid_len))


def generate_initial_population(
    population_size: int,
    length: int,
    charset: Sequence[str],
    rng: random.Random,
) -> List[str]:
    """Task 1: Generate an initial population of random fixed-length strings."""
    pop_size = _validate_positive_int(population_size, "population_size", minimum=2)
    return [
        generate_random_individual(length, charset, rng) for _ in range(pop_size)
    ]


def evaluate_fitness(individual: str, target: str) -> int:
    """Task 2: Count characters in ``individual`` matching ``target`` by position."""
    if len(individual) != len(target):
        raise ValueError(
            f"Individual length {len(individual)} does not match target length {len(target)}"
        )
    return sum(1 for a, b in zip(individual, target) if a == b)


def evaluate_population(population: Sequence[str], target: str) -> List[int]:
    """Evaluate positional-match fitness for every string in ``population``."""
    return [evaluate_fitness(individual, target) for individual in population]


def select_parent_tournament(
    population: Sequence[str],
    fitnesses: Sequence[int],
    rng: random.Random,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> str:
    """Select one parent via k-way tournament selection."""
    k = min(
        _validate_positive_int(tournament_size, "tournament_size", minimum=1),
        len(population),
    )
    contender_indices = rng.sample(range(len(population)), k)
    best_idx = max(contender_indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def select_parent_roulette(
    population: Sequence[str],
    fitnesses: Sequence[int],
    rng: random.Random,
) -> str:
    """Select one parent via fitness-proportionate roulette wheel selection.

    Adds ``+1`` smoothing to every fitness weight so selection remains well
    defined even in early generations where all individuals have fitness ``0``.
    """
    weights = [fit + 1 for fit in fitnesses]
    return rng.choices(population, weights=weights, k=1)[0]


def select_parent_rank(
    population: Sequence[str],
    fitnesses: Sequence[int],
    rng: random.Random,
) -> str:
    """Select one parent with probability proportional to fitness rank."""
    ranked_indices = sorted(range(len(population)), key=lambda idx: fitnesses[idx])
    weights = [0] * len(population)
    for rank, idx in enumerate(ranked_indices, start=1):
        weights[idx] = rank
    return rng.choices(population, weights=weights, k=1)[0]


def select_parent(
    population: Sequence[str],
    fitnesses: Sequence[int],
    rng: random.Random,
    strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> str:
    """Task 3: Select a parent string from ``population`` using ``strategy``."""
    if len(population) == 0 or len(population) != len(fitnesses):
        raise ValueError("population and fitnesses must be non-empty and equal length")
    if strategy == SelectionStrategy.TOURNAMENT:
        return select_parent_tournament(population, fitnesses, rng, tournament_size)
    if strategy == SelectionStrategy.ROULETTE:
        return select_parent_roulette(population, fitnesses, rng)
    if strategy == SelectionStrategy.RANK:
        return select_parent_rank(population, fitnesses, rng)
    raise ValueError(f"Unsupported selection strategy: {strategy!r}")


def crossover_single_point(
    parent1: str, parent2: str, rng: random.Random
) -> Tuple[str, str]:
    """Task 4a: Perform single-point crossover on two equal-length parent strings."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    length = len(parent1)
    if length < 2:
        return parent1, parent2
    cut = rng.randint(1, length - 1)
    child1 = parent1[:cut] + parent2[cut:]
    child2 = parent2[:cut] + parent1[cut:]
    return child1, child2


def crossover_two_point(
    parent1: str, parent2: str, rng: random.Random
) -> Tuple[str, str]:
    """Perform two-point crossover by swapping a middle slice between parents."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    length = len(parent1)
    if length < 3:
        return crossover_single_point(parent1, parent2, rng)
    cut1, cut2 = sorted(rng.sample(range(1, length), 2))
    child1 = parent1[:cut1] + parent2[cut1:cut2] + parent1[cut2:]
    child2 = parent2[:cut1] + parent1[cut1:cut2] + parent2[cut2:]
    return child1, child2


def crossover_uniform(
    parent1: str, parent2: str, rng: random.Random
) -> Tuple[str, str]:
    """Perform uniform crossover by mixing each character position with p=0.5."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    chars1: List[str] = []
    chars2: List[str] = []
    for c1, c2 in zip(parent1, parent2):
        if rng.random() < 0.5:
            chars1.append(c1)
            chars2.append(c2)
        else:
            chars1.append(c2)
            chars2.append(c1)
    return "".join(chars1), "".join(chars2)


_CROSSOVER_DISPATCH = {
    CrossoverMethod.SINGLE_POINT: crossover_single_point,
    CrossoverMethod.TWO_POINT: crossover_two_point,
    CrossoverMethod.UNIFORM: crossover_uniform,
}


def apply_crossover(
    parent1: str,
    parent2: str,
    rng: random.Random,
    method: CrossoverMethod = CrossoverMethod.SINGLE_POINT,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
) -> Tuple[str, str]:
    """Apply ``method`` crossover with probability ``crossover_rate``."""
    rate = _validate_probability(crossover_rate, "crossover_rate")
    if rng.random() >= rate:
        return parent1, parent2
    operator = _CROSSOVER_DISPATCH.get(method)
    if operator is None:
        raise ValueError(f"Unsupported crossover method: {method!r}")
    return operator(parent1, parent2, rng)


def mutate_string(
    individual: str,
    mutation_rate: float,
    charset: Sequence[str],
    rng: random.Random,
) -> Tuple[str, int]:
    """Task 4b: Mutate characters independently with probability ``mutation_rate``.

    Returns:
        Tuple ``(mutated_string, num_mutations)`` preserving ``len(individual)``.
    """
    rate = _validate_probability(mutation_rate, "mutation_rate")
    if not charset:
        raise ValueError("charset must be non-empty")
    chars = list(individual)
    mutations = 0
    for idx in range(len(chars)):
        if rng.random() < rate:
            chars[idx] = rng.choice(charset)
            mutations += 1
    return "".join(chars), mutations


def _build_snapshot(
    generation: int,
    population: Sequence[str],
    fitnesses: Sequence[int],
    target: str,
) -> GenerationSnapshot:
    """Create an immutable ``GenerationSnapshot`` from evaluated population data."""
    pop_size = len(population)
    best_idx = max(range(pop_size), key=lambda idx: fitnesses[idx])
    best_individual = population[best_idx]
    best_fitness = fitnesses[best_idx]
    worst_fitness = min(fitnesses)
    mean_fitness = sum(fitnesses) / pop_size
    unique_count = len(set(population))
    return GenerationSnapshot(
        generation=generation,
        best_individual=best_individual,
        best_fitness=best_fitness,
        best_accuracy=best_fitness / len(target),
        mean_fitness=mean_fitness,
        worst_fitness=worst_fitness,
        unique_individuals=unique_count,
        diversity_ratio=unique_count / pop_size,
        matched_target=(best_individual == target),
    )


def run_genetic_algorithm(
    target: str = DEFAULT_TARGET,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    elitism_count: int = DEFAULT_ELITISM_COUNT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    selection_strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    crossover_method: CrossoverMethod = CrossoverMethod.SINGLE_POINT,
    charset: Optional[str] = None,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> GeneticAlgorithmResult:
    """Task 5: Run the Genetic Algorithm until ``target`` is matched or capped.

    Args:
        target: Non-empty target string to evolve toward.
        population_size: Number of individuals per generation (``>= 2``).
        mutation_rate: Per-character mutation probability in ``[0.0, 1.0]``.
        crossover_rate: Probability of applying crossover in ``[0.0, 1.0]``.
        elitism_count: Number of top individuals carried unchanged to the next
            generation (``0 <= elitism_count < population_size``).
        tournament_size: Contenders per tournament (``1 <= k <= population_size``).
        max_generations: Maximum generations to evolve (``>= 1``).
        selection_strategy: Parent selection operator.
        crossover_method: Crossover operator (defaults to ``SINGLE_POINT``).
        charset: Optional explicit character alphabet; inferred automatically
            from ``target`` when ``None``.
        seed: Optional random seed for deterministic runs.

    Returns:
        ``GeneticAlgorithmResult`` containing matched generation, evolution
        snapshots, best string, and diversity/mutation telemetry.
    """
    if not isinstance(target, str) or len(target) == 0:
        raise ValueError("target must be a non-empty string")
    pop_size = _validate_positive_int(population_size, "population_size", minimum=2)
    mut_rate = _validate_probability(mutation_rate, "mutation_rate")
    cross_rate = _validate_probability(crossover_rate, "crossover_rate")
    elitism = _validate_positive_int(elitism_count, "elitism_count", minimum=0)
    if elitism >= pop_size:
        raise ValueError(
            f"elitism_count ({elitism}) must be < population_size ({pop_size})"
        )
    tourn_k = _validate_positive_int(tournament_size, "tournament_size", minimum=1)
    if tourn_k > pop_size:
        raise ValueError(
            f"tournament_size ({tourn_k}) must be <= population_size ({pop_size})"
        )
    max_gens = _validate_positive_int(max_generations, "max_generations", minimum=1)
    resolved_charset = resolve_charset(target, charset)

    # Eagerly validate enums.
    if not isinstance(selection_strategy, SelectionStrategy):
        selection_strategy = SelectionStrategy(selection_strategy)
    if not isinstance(crossover_method, CrossoverMethod):
        crossover_method = CrossoverMethod(crossover_method)

    start_time = time.perf_counter()
    rng = random.Random(seed)
    target_len = len(target)

    # Step 1 & 2: Generate initial random population and evaluate fitness.
    population = generate_initial_population(
        pop_size, target_len, resolved_charset, rng
    )
    fitnesses = evaluate_population(population, target)
    total_evaluations = pop_size
    total_mutations = 0

    snapshot_0 = _build_snapshot(0, population, fitnesses, target)
    history: List[GenerationSnapshot] = [snapshot_0]
    initial_best = snapshot_0.best_individual
    initial_best_fit = snapshot_0.best_fitness

    found = snapshot_0.matched_target
    matched_generation: Optional[int] = 0 if found else None
    generations_run = 0

    # Step 5: Evolutionary loop until target is matched or max_generations hit.
    for gen in range(1, max_gens + 1):
        if found:
            break

        next_population: List[str] = []
        if elitism > 0:
            elite_indices = sorted(
                range(pop_size), key=lambda idx: fitnesses[idx], reverse=True
            )[:elitism]
            for idx in elite_indices:
                next_population.append(population[idx])

        while len(next_population) < pop_size:
            parent1 = select_parent(
                population,
                fitnesses,
                rng,
                strategy=selection_strategy,
                tournament_size=tourn_k,
            )
            parent2 = select_parent(
                population,
                fitnesses,
                rng,
                strategy=selection_strategy,
                tournament_size=tourn_k,
            )
            child1, child2 = apply_crossover(
                parent1,
                parent2,
                rng,
                method=crossover_method,
                crossover_rate=cross_rate,
            )

            mutated1, m1 = mutate_string(child1, mut_rate, resolved_charset, rng)
            total_mutations += m1
            next_population.append(mutated1)

            if len(next_population) < pop_size:
                mutated2, m2 = mutate_string(
                    child2, mut_rate, resolved_charset, rng
                )
                total_mutations += m2
                next_population.append(mutated2)

        population = next_population
        fitnesses = evaluate_population(population, target)
        total_evaluations += pop_size
        generations_run = gen

        snapshot = _build_snapshot(gen, population, fitnesses, target)
        history.append(snapshot)

        if snapshot.matched_target:
            found = True
            matched_generation = gen
            break

    elapsed = time.perf_counter() - start_time
    final_snapshot = history[-1]
    termination_reason = (
        TerminationReason.TARGET_MATCHED
        if found
        else TerminationReason.MAX_GENERATIONS_REACHED
    )

    return GeneticAlgorithmResult(
        target=target,
        target_length=target_len,
        charset=resolved_charset,
        population_size=pop_size,
        mutation_rate=mut_rate,
        crossover_rate=cross_rate,
        elitism_count=elitism,
        tournament_size=tourn_k,
        max_generations=max_gens,
        selection_strategy=selection_strategy,
        crossover_method=crossover_method,
        seed=seed,
        found=found,
        matched_generation=matched_generation,
        generations_run=generations_run,
        best_individual=final_snapshot.best_individual,
        best_fitness=final_snapshot.best_fitness,
        max_fitness=target_len,
        initial_best_individual=initial_best,
        initial_best_fitness=initial_best_fit,
        total_evaluations=total_evaluations,
        total_mutations=total_mutations,
        termination_reason=termination_reason,
        history=tuple(history),
        elapsed_seconds=elapsed,
    )


def compare_selection_strategies(
    target: str = DEFAULT_TARGET,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> Dict[SelectionStrategy, GeneticAlgorithmResult]:
    """Compare Tournament, Roulette, and Rank selection on the same target."""
    return {
        strategy: run_genetic_algorithm(
            target=target,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            selection_strategy=strategy,
            seed=seed,
        )
        for strategy in SelectionStrategy
    }


def compare_mutation_rates(
    rates: Sequence[float] = (0.0, 0.005, 0.01, 0.05, 0.2),
    target: str = DEFAULT_TARGET,
    population_size: int = DEFAULT_POPULATION_SIZE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> List[GeneticAlgorithmResult]:
    """Benchmark multiple mutation rates to illustrate exploration vs stability."""
    return [
        run_genetic_algorithm(
            target=target,
            population_size=population_size,
            mutation_rate=rate,
            max_generations=max_generations,
            seed=seed,
        )
        for rate in rates
    ]


def format_sample_output(result: GeneticAlgorithmResult) -> str:
    """Format the concise syllabus output string for Question 45."""
    if result.found and result.matched_generation is not None:
        return f"Target matched at Generation {result.matched_generation}."
    return (
        f"Target not matched within {result.max_generations} generations "
        f"(best: {result.best_individual!r}, "
        f"fitness {result.best_fitness}/{result.max_fitness})."
    )


def format_match_mask(candidate: str, target: str) -> str:
    """Return a positional mask string (``^`` for match, ``.`` for mismatch)."""
    return "".join("^" if a == b else "." for a, b in zip(candidate, target))


def format_evolution_trace(
    result: GeneticAlgorithmResult, max_rows: Optional[int] = None
) -> str:
    """Optional Challenge: Format the best string of each generation."""
    lines = [
        "======================================================================",
        f"GENERATION-BY-GENERATION EVOLUTION TRACE (Target: {result.target!r})",
        "======================================================================",
        f"{'Gen':>5}  {'Best String':<{max(12, result.target_length)}}  "
        f"{'Match':<{max(6, result.target_length)}}  {'Fitness':>9}  "
        f"{'Mean':>7}  {'Diversity':>9}",
        "----------------------------------------------------------------------",
    ]
    snapshots = result.history
    if max_rows is not None and max_rows > 0 and len(snapshots) > max_rows:
        if max_rows == 1:
            snapshots = (snapshots[-1],)
        else:
            step = (len(snapshots) - 1) / (max_rows - 1)
            indices = sorted({round(i * step) for i in range(max_rows)})
            snapshots = tuple(snapshots[idx] for idx in indices)

    width = max(12, result.target_length)
    mask_width = max(6, result.target_length)
    for snap in snapshots:
        mask = format_match_mask(snap.best_individual, result.target)
        fit_str = f"{snap.best_fitness}/{result.max_fitness}"
        div_str = f"{snap.diversity_ratio * 100:>5.1f}%"
        lines.append(
            f"{snap.generation:>5}  {snap.best_individual:<{width}}  "
            f"{mask:<{mask_width}}  {fit_str:>9}  "
            f"{snap.mean_fitness:>7.2f}  {div_str:>9}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_ga_summary(result: GeneticAlgorithmResult) -> str:
    """Format a comprehensive summary report for a GA target-matching run."""
    status = (
        f"MATCHED at Generation {result.matched_generation}"
        if result.found
        else f"NOT MATCHED (cap={result.max_generations})"
    )
    lines = [
        "======================================================================",
        "GENETIC ALGORITHM - TARGET STRING MATCHING (QUESTION 45)",
        "======================================================================",
        f"Target String      : {result.target!r} (length={result.target_length})",
        f"Alphabet Size      : {len(result.charset)} characters",
        f"Population Size    : {result.population_size}",
        f"Mutation Rate      : {result.mutation_rate}",
        f"Crossover          : {result.crossover_method.value} (rate={result.crossover_rate})",
        f"Selection          : {result.selection_strategy.value} "
        f"(elitism={result.elitism_count}, k={result.tournament_size})",
        f"Random Seed        : {result.seed}",
        "----------------------------------------------------------------------",
        f"Status             : {status}",
        f"Initial Best       : {result.initial_best_individual!r} "
        f"(fitness={result.initial_best_fitness}/{result.max_fitness})",
        f"Final Best         : {result.best_individual!r} "
        f"(fitness={result.best_fitness}/{result.max_fitness})",
        f"Generations Run    : {result.generations_run}",
        f"Total Evaluations  : {result.total_evaluations}",
        f"Total Mutations    : {result.total_mutations}",
        f"Elapsed Time       : {result.elapsed_seconds * 1000:.2f} ms",
        "----------------------------------------------------------------------",
        f"Sample Output      : {format_sample_output(result)}",
        "======================================================================",
    ]
    return "\n".join(lines)


def format_strategy_comparison_table(
    results: Dict[SelectionStrategy, GeneticAlgorithmResult]
) -> str:
    """Format a comparison table across selection strategies."""
    lines = [
        "======================================================================",
        "SELECTION STRATEGY COMPARISON",
        "======================================================================",
        f"{'Strategy':<14}  {'Matched':<9}  {'Gen':>6}  {'Best Fitness':>12}  "
        f"{'Evaluations':>11}  {'Final Diversity':>15}",
        "----------------------------------------------------------------------",
    ]
    for strategy, res in results.items():
        gen_str = str(res.matched_generation) if res.matched_generation is not None else "-"
        fit_str = f"{res.best_fitness}/{res.max_fitness}"
        div_str = f"{res.history[-1].diversity_ratio * 100:.1f}%"
        lines.append(
            f"{strategy.value:<14}  {str(res.found):<9}  {gen_str:>6}  "
            f"{fit_str:>12}  {res.total_evaluations:>11}  {div_str:>15}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_mutation_comparison_table(
    results: Sequence[GeneticAlgorithmResult],
) -> str:
    """Format a comparison table across multiple mutation rates."""
    lines = [
        "======================================================================",
        "MUTATION RATE COMPARISON (EXPLORATION VS EXPLOITATION)",
        "======================================================================",
        f"{'Mut Rate':>9}  {'Matched':<9}  {'Gen':>6}  {'Best String':<14}  "
        f"{'Mutations':>10}  {'Final Diversity':>15}",
        "----------------------------------------------------------------------",
    ]
    for res in results:
        gen_str = str(res.matched_generation) if res.matched_generation is not None else "-"
        div_str = f"{res.history[-1].diversity_ratio * 100:.1f}%"
        lines.append(
            f"{res.mutation_rate:>9.4f}  {str(res.found):<9}  {gen_str:>6}  "
            f"{res.best_individual:<14}  {res.total_mutations:>10}  {div_str:>15}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def plot_ga_evolution(
    result: GeneticAlgorithmResult,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot fitness convergence and population diversity across generations."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gens = [snap.generation for snap in result.history]
    best_fits = [snap.best_fitness for snap in result.history]
    mean_fits = [snap.mean_fitness for snap in result.history]
    diversities = [snap.diversity_ratio * 100.0 for snap in result.history]

    fig, (ax_fit, ax_div) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax_fit.plot(gens, best_fits, color="darkgreen", lw=2.2, label="Best Fitness")
    ax_fit.plot(gens, mean_fits, color="steelblue", lw=1.6, ls="--", label="Mean Fitness")
    ax_fit.axhline(
        result.max_fitness,
        color="crimson",
        ls=":",
        lw=1.3,
        label=f"Target Fitness ({result.max_fitness})",
    )
    ax_fit.set_title(f"Fitness Evolution (Target={result.target!r})")
    ax_fit.set_xlabel("Generation")
    ax_fit.set_ylabel("Matching Characters")
    ax_fit.set_ylim(0, result.max_fitness + 0.5)
    ax_fit.grid(True, linestyle="--", alpha=0.35)
    ax_fit.legend(loc="lower right")

    ax_div.plot(
        gens,
        diversities,
        color="darkorange",
        lw=2.0,
        label="Unique Strings (%)",
    )
    ax_div.set_title(
        f"Population Diversity (Pop={result.population_size}, Mut={result.mutation_rate})"
    )
    ax_div.set_xlabel("Generation")
    ax_div.set_ylabel("Unique Individuals (%)")
    ax_div.set_ylim(0, 105)
    ax_div.grid(True, linestyle="--", alpha=0.35)
    ax_div.legend(loc="best")

    fig.tight_layout()

    output_path: Optional[Path] = None
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def get_theoretical_foundations() -> str:
    """Return structured theoretical foundations for Question 45."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: GENETIC ALGORITHM - TARGET STRING MATCHING",
            "======================================================================",
            "1. Genotype, Phenotype & Schema Theorem:",
            "   Each candidate string of length L is a chromosome whose genes are",
            "   characters from alphabet A. With |A|^L total strings (e.g. 26^5 =",
            "   11,881,376 for 5 uppercase letters), random guessing is slow, but",
            "   positional fitness lets a GA combine short fit substrings (building",
            "   blocks) via crossover in O(Generations * PopSize * Length) time.",
            "",
            "2. Selection, Crossover & Mutation Balance:",
            "   - Selection biases reproduction toward higher-fitness parents.",
            "   - Crossover (Single-Point) recombines complementary substrings from",
            "     two parents (exploitation / building-block assembly).",
            "   - Mutation randomly flips characters at rate mu, restoring lost",
            "     alleles and preventing premature convergence (exploration).",
            "",
            "3. Fitness Function Design:",
            "   Counting matching characters in exact positions yields a smooth,",
            "   graduated fitness landscape 0 .. L instead of an all-or-nothing",
            "   binary needle-in-a-haystack reward, giving selection a gradient.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 45."""
    return [
        {
            "question": "What is the role of Mutation versus Crossover in a Genetic Algorithm?",
            "answer": (
                "Crossover is primarily an exploitation/recombination operator: it "
                "combines partial solutions (good character substrings) already present "
                "in two fit parents. However, crossover alone cannot introduce a "
                "character at a position if no individual in the population has it. "
                "Mutation is an exploration operator that randomly alters genes with "
                "probability mu, preserving diversity and reintroducing missing "
                "characters so the population does not get stuck in premature convergence."
            ),
        },
        {
            "question": "Why is population diversity critical, and what happens if it collapses?",
            "answer": (
                "Population diversity measures how many distinct chromosomes exist in "
                "a generation. If selection pressure is too strong or mutation rate is "
                "too low (or zero), one suboptimal string can rapidly take over the "
                "entire population. Once all strings are nearly identical, crossover "
                "produces clones and evolution stalls—a failure mode called premature "
                "convergence."
            ),
        },
        {
            "question": "Why is positional character count a good fitness function compared to exact match?",
            "answer": (
                "An exact-match fitness (1 if s == target else 0) creates a flat "
                "plateau where 'HELLX' and 'ZZZZZ' receive identical score 0, giving "
                "selection no gradient to climb. Positional match counting provides "
                "incremental partial credit (0 through L), guiding selection smoothly "
                "toward the target string."
            ),
        },
        {
            "question": "What is the time complexity of this Genetic Algorithm?",
            "answer": (
                "Each generation evaluates PopSize strings of length L, selects "
                "parents, and performs crossover and character-level mutation in "
                "O(PopSize * Length) time. Across G generations, total time complexity "
                "is O(Generations * PopSize * Length)."
            ),
        },
    ]
