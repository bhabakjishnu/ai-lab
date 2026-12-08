"""Genetic Algorithm for the N-Queens Problem (Question 47).

This module implements a Genetic Algorithm (GA) from the Local Search Algorithms
syllabus area to solve the 8-Queens (and general N-Queens) constraint
satisfaction problem.

State Representation:
    1. **Standard Representation** (Task Requirement 1):
       A chromosome is a fixed-length integer array ``[c_0, c_1, ..., c_{N-1}]``
       where index ``col`` identifies the column (``0 <= col < N``) and gene
       value ``c_col`` specifies the queen's 0-based row (``0 <= c_col < N``).
       This eliminates column conflicts by construction and yields a search
       space of ``N^N`` states (``8^8 = 16,777,216`` for 8-Queens).
    2. **Permutation Representation** (Optional Challenge):
       A chromosome is a permutation of ``[0, 1, ..., N-1]`` where every row
       and every column contains exactly one queen. This eliminates both row
       and column conflicts by construction and shrinks the search space to
       ``N!`` (``8! = 40,320`` for 8-Queens — over 416x smaller than ``8^8``).

Fitness Function (Task Requirement 2):
    Fitness is calculated strictly as the number of non-attacking pairs of
    queens on the board:
        f(c) = count of pairs (i, j) with 0 <= i < j < N such that
               c[i] != c[j] and abs(c[i] - c[j]) != (j - i)
    The maximum achievable fitness is ``C(N, 2) = N * (N - 1) // 2`` (``28``
    for ``N = 8``). Evolution terminates immediately upon finding a chromosome
    with ``f(c) == max_fitness``.

Genetic Operators:
    - Selection (Task Requirement 3): Tournament (default), Roulette Wheel
      (fitness-proportionate), and Rank selection — all biased towards higher
      fitness.
    - Crossover: Single-Point (array slicing, default for standard mode),
      Two-Point, and Uniform Crossover for standard chromosomes; Order Crossover
      (OX1, default for permutation mode) and Partially Mapped Crossover (PMX)
      for permutation chromosomes.
    - Mutation (Task Requirement 4): Randomly changes a queen's row in standard
      mode (``c[col] = new_row``), or swaps two queens' rows in permutation
      mode to preserve permutation validity.

Complexity:
    Time Complexity: ``O(Generations * PopSize * N^2)``, because each
    generation evaluates ``PopSize`` chromosomes and each fitness evaluation
    checks ``N * (N - 1) / 2 = O(N^2)`` queen pairs.
    Space Complexity: ``O(PopSize * N + Generations)`` including the
    per-generation evolution trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_BOARD_SIZE: int = 8
DEFAULT_POPULATION_SIZE: int = 500
DEFAULT_MUTATION_RATE: float = 0.2
DEFAULT_CROSSOVER_RATE: float = 0.85
DEFAULT_ELITISM_COUNT: int = 2
DEFAULT_TOURNAMENT_SIZE: int = 3
DEFAULT_MAX_GENERATIONS: int = 1_000
DEFAULT_UNIFORM_SWAP_PROB: float = 0.5
DEFAULT_RANDOM_SEED: int = 42


class RepresentationMode(str, Enum):
    """Chromosome encoding mode for the N-Queens Genetic Algorithm."""

    STANDARD = "standard"
    PERMUTATION = "permutation"


class SelectionStrategy(str, Enum):
    """Supported parent selection mechanisms biased towards higher fitness."""

    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    RANK = "rank"


class CrossoverMethod(str, Enum):
    """Supported crossover operators for standard and permutation encodings."""

    SINGLE_POINT = "single_point"
    TWO_POINT = "two_point"
    UNIFORM = "uniform"
    ORDER = "order"
    PMX = "pmx"


class TerminationReason(str, Enum):
    """Reason why the N-Queens Genetic Algorithm terminated."""

    OPTIMAL_FOUND = "optimal_found"
    MAX_GENERATIONS_REACHED = "max_generations_reached"


STANDARD_CROSSOVERS: Tuple[CrossoverMethod, ...] = (
    CrossoverMethod.SINGLE_POINT,
    CrossoverMethod.TWO_POINT,
    CrossoverMethod.UNIFORM,
)
PERMUTATION_CROSSOVERS: Tuple[CrossoverMethod, ...] = (
    CrossoverMethod.ORDER,
    CrossoverMethod.PMX,
)


@dataclass(frozen=True)
class ChromosomeEvaluation:
    """Evaluation breakdown for a single N-Queens chromosome.

    Attributes:
        chromosome: Tuple of ``N`` row indices indexed by column.
        fitness: Number of non-attacking queen pairs.
        max_fitness: Maximum possible non-attacking pairs ``N * (N - 1) // 2``.
        attacking_pairs: Number of attacking queen pairs (``max_fitness - fitness``).
        is_solution: ``True`` when ``fitness == max_fitness`` (0 attacks).
    """

    chromosome: Tuple[int, ...]
    fitness: int
    max_fitness: int
    attacking_pairs: int
    is_solution: bool

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "chromosome": list(self.chromosome),
            "fitness": self.fitness,
            "max_fitness": self.max_fitness,
            "attacking_pairs": self.attacking_pairs,
            "is_solution": self.is_solution,
        }


@dataclass(frozen=True)
class GenerationSnapshot:
    """Population telemetry captured at the end of a single GA generation."""

    generation: int
    best_chromosome: Tuple[int, ...]
    best_fitness: int
    average_fitness: float
    worst_fitness: int
    attacking_pairs: int
    unique_individuals: int

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this snapshot."""
        return {
            "generation": self.generation,
            "best_chromosome": list(self.best_chromosome),
            "best_fitness": self.best_fitness,
            "average_fitness": round(self.average_fitness, 4),
            "worst_fitness": self.worst_fitness,
            "attacking_pairs": self.attacking_pairs,
            "unique_individuals": self.unique_individuals,
        }


@dataclass(frozen=True)
class NQueensGAResult:
    """Complete outcome and telemetry from an N-Queens Genetic Algorithm run."""

    board_size: int
    population_size: int
    representation: RepresentationMode
    selection_strategy: SelectionStrategy
    crossover_method: CrossoverMethod
    mutation_rate: float
    crossover_rate: float
    elitism_count: int
    tournament_size: int
    max_generations: Optional[int]
    generations_run: int
    solution_generation: Optional[int]
    solved: bool
    termination_reason: TerminationReason
    best_chromosome: Tuple[int, ...]
    best_fitness: int
    max_fitness: int
    attacking_pairs: int
    evaluations_count: int
    search_space_size: int
    seed: Optional[int]
    history: List[GenerationSnapshot]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "board_size": self.board_size,
            "population_size": self.population_size,
            "representation": self.representation.value,
            "selection_strategy": self.selection_strategy.value,
            "crossover_method": self.crossover_method.value,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate,
            "elitism_count": self.elitism_count,
            "tournament_size": self.tournament_size,
            "max_generations": self.max_generations,
            "generations_run": self.generations_run,
            "solution_generation": self.solution_generation,
            "solved": self.solved,
            "termination_reason": self.termination_reason.value,
            "best_chromosome": list(self.best_chromosome),
            "best_fitness": self.best_fitness,
            "max_fitness": self.max_fitness,
            "attacking_pairs": self.attacking_pairs,
            "evaluations_count": self.evaluations_count,
            "search_space_size": self.search_space_size,
            "seed": self.seed,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "formatted_output": format_sample_output(self),
            "history": [snapshot.to_dict() for snapshot in self.history],
        }


def max_non_attacking_pairs(board_size: int = DEFAULT_BOARD_SIZE) -> int:
    """Return the total number of queen pairs ``C(N, 2) = N * (N - 1) // 2``."""
    _validate_positive_int(board_size, "board_size")
    return board_size * (board_size - 1) // 2


def search_space_size(
    board_size: int = DEFAULT_BOARD_SIZE,
    representation: RepresentationMode = RepresentationMode.STANDARD,
) -> int:
    """Return the size of the encoded search space (``N^N`` or ``N!``)."""
    _validate_positive_int(board_size, "board_size")
    mode = RepresentationMode(representation)
    if mode == RepresentationMode.PERMUTATION:
        return math.factorial(board_size)
    return board_size**board_size


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _validate_probability(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric probability, got {value!r}.")
    prob = float(value)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}.")
    return prob


def validate_chromosome(
    chromosome: Sequence[int],
    representation: RepresentationMode = RepresentationMode.STANDARD,
) -> List[int]:
    """Validate and copy an N-Queens chromosome ``[c_0, c_1, ..., c_{N-1}]``.

    Each index ``col`` represents a column and ``chromosome[col]`` is the
    0-based row of the queen in that column. In ``PERMUTATION`` mode, all row
    values must also be distinct.
    """
    if isinstance(chromosome, (str, bytes)) or not isinstance(chromosome, Sequence):
        raise ValueError("chromosome must be a sequence of integers.")
    n = len(chromosome)
    if n < 1:
        raise ValueError("chromosome must contain at least 1 gene.")

    validated: List[int] = []
    for col, row in enumerate(chromosome):
        if isinstance(row, bool) or not isinstance(row, int):
            raise ValueError(
                f"Invalid row at column {col}: expected int, got {type(row).__name__}."
            )
        if row < 0 or row >= n:
            raise ValueError(
                f"Row {row} at column {col} is out of bounds [0, {n - 1}]."
            )
        validated.append(row)

    mode = RepresentationMode(representation)
    if mode == RepresentationMode.PERMUTATION and len(set(validated)) != n:
        raise ValueError(
            "Permutation chromosome must contain each row 0..N-1 exactly once."
        )
    return validated


def parse_chromosome_string(
    raw: str,
    representation: RepresentationMode = RepresentationMode.STANDARD,
) -> List[int]:
    """Parse a chromosome string like ``'[4,2,0,6,1,7,5,3]'`` or ``'4 2 0 6 1 7 5 3'``."""
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("Chromosome string cannot be empty.")
    tokens = [tok for tok in cleaned.replace(",", " ").split() if tok]
    try:
        values = [int(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(f"Chromosome values must be integers: {raw!r}") from exc
    return validate_chromosome(values, representation=representation)


def generate_random_chromosome(
    board_size: int = DEFAULT_BOARD_SIZE,
    rng: Optional[random.Random] = None,
    representation: RepresentationMode = RepresentationMode.STANDARD,
    seed: Optional[int] = None,
) -> List[int]:
    """Generate a single random N-Queens chromosome."""
    _validate_positive_int(board_size, "board_size")
    generator = rng if rng is not None else random.Random(seed)
    mode = RepresentationMode(representation)
    if mode == RepresentationMode.PERMUTATION:
        chromosome = list(range(board_size))
        generator.shuffle(chromosome)
        return chromosome
    return [generator.randrange(board_size) for _ in range(board_size)]


def generate_initial_population(
    population_size: int = DEFAULT_POPULATION_SIZE,
    board_size: int = DEFAULT_BOARD_SIZE,
    rng: Optional[random.Random] = None,
    representation: RepresentationMode = RepresentationMode.STANDARD,
    seed: Optional[int] = None,
) -> List[List[int]]:
    """Generate an initial population of ``population_size`` N-Queens chromosomes."""
    _validate_positive_int(population_size, "population_size")
    _validate_positive_int(board_size, "board_size")
    generator = rng if rng is not None else random.Random(seed)
    mode = RepresentationMode(representation)
    return [
        generate_random_chromosome(
            board_size=board_size,
            rng=generator,
            representation=mode,
        )
        for _ in range(population_size)
    ]


def find_attacking_pairs(chromosome: Sequence[int]) -> List[Tuple[int, int]]:
    """Return ``(col_i, col_j)`` pairs of queens attacking each other.

    Two queens ``(col_i, row_i)`` and ``(col_j, row_j)`` with ``col_i < col_j``
    attack each other iff they share the same row (``row_i == row_j``) or the
    same diagonal (``abs(row_i - row_j) == col_j - col_i``).
    """
    validated = validate_chromosome(chromosome)
    n = len(validated)
    pairs: List[Tuple[int, int]] = []
    for col_i in range(n):
        row_i = validated[col_i]
        for col_j in range(col_i + 1, n):
            row_j = validated[col_j]
            if row_i == row_j or abs(row_i - row_j) == (col_j - col_i):
                pairs.append((col_i, col_j))
    return pairs


def count_attacking_pairs(chromosome: Sequence[int]) -> int:
    """Count the number of attacking queen pairs in ``O(N^2)`` time."""
    validated = validate_chromosome(chromosome)
    n = len(validated)
    attacks = 0
    for col_i in range(n):
        row_i = validated[col_i]
        for col_j in range(col_i + 1, n):
            row_j = validated[col_j]
            if row_i == row_j or abs(row_i - row_j) == (col_j - col_i):
                attacks += 1
    return attacks


def evaluate_fitness(chromosome: Sequence[int]) -> int:
    """Calculate chromosome fitness strictly as the number of non-attacking pairs.

    For an ``N``-queen chromosome ``[c_0, c_1, ..., c_{N-1}]``, checks all
    ``C(N, 2) = N * (N - 1) // 2`` pairs ``(i, j)`` with ``i < j`` and counts
    those that neither share a row (``c[i] != c[j]``) nor share a diagonal
    (``abs(c[i] - c[j]) != (j - i)``).

    Time Complexity: ``O(N^2)``
    Space Complexity: ``O(1)`` auxiliary space.
    """
    validated = validate_chromosome(chromosome)
    n = len(validated)
    non_attacking = 0
    for col_i in range(n):
        row_i = validated[col_i]
        for col_j in range(col_i + 1, n):
            row_j = validated[col_j]
            if row_i != row_j and abs(row_i - row_j) != (col_j - col_i):
                non_attacking += 1
    return non_attacking


def evaluate_chromosome(chromosome: Sequence[int]) -> ChromosomeEvaluation:
    """Return a full ``ChromosomeEvaluation`` summary for one chromosome."""
    validated = validate_chromosome(chromosome)
    n = len(validated)
    max_fit = max_non_attacking_pairs(n)
    fitness = evaluate_fitness(validated)
    attacks = max_fit - fitness
    return ChromosomeEvaluation(
        chromosome=tuple(validated),
        fitness=fitness,
        max_fitness=max_fit,
        attacking_pairs=attacks,
        is_solution=(fitness == max_fit),
    )


def evaluate_population(population: Sequence[Sequence[int]]) -> List[int]:
    """Evaluate non-attacking pair fitness for every chromosome in ``population``."""
    if not population:
        raise ValueError("population cannot be empty.")
    return [evaluate_fitness(chromosome) for chromosome in population]


def select_parent_tournament(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
    rng: random.Random,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> List[int]:
    """Select one parent via k-way tournament selection biased toward high fitness."""
    _validate_selection_inputs(population, fitnesses)
    _validate_positive_int(tournament_size, "tournament_size")
    k = min(tournament_size, len(population))
    contenders = rng.sample(range(len(population)), k)
    best_idx = max(contenders, key=lambda idx: fitnesses[idx])
    return list(population[best_idx])


def select_parent_roulette(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
    rng: random.Random,
) -> List[int]:
    """Select one parent via fitness-proportionate roulette wheel selection."""
    _validate_selection_inputs(population, fitnesses)
    total_fitness = sum(max(0, fit) for fit in fitnesses)
    if total_fitness <= 0:
        return list(population[rng.randrange(len(population))])
    threshold = rng.uniform(0.0, float(total_fitness))
    cumulative = 0.0
    for idx, fit in enumerate(fitnesses):
        cumulative += max(0, fit)
        if cumulative >= threshold:
            return list(population[idx])
    return list(population[-1])


def select_parent_rank(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
    rng: random.Random,
) -> List[int]:
    """Select one parent via linear rank-based selection (1..P weights)."""
    _validate_selection_inputs(population, fitnesses)
    pop_len = len(population)
    ranked_indices = sorted(range(pop_len), key=lambda idx: fitnesses[idx])
    total_rank_weight = pop_len * (pop_len + 1) / 2.0
    threshold = rng.uniform(0.0, total_rank_weight)
    cumulative = 0.0
    for rank_pos, pop_idx in enumerate(ranked_indices, start=1):
        cumulative += rank_pos
        if cumulative >= threshold:
            return list(population[pop_idx])
    return list(population[ranked_indices[-1]])


def select_parent(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
    rng: random.Random,
    strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> List[int]:
    """Dispatch parent selection using the requested selection strategy."""
    chosen = SelectionStrategy(strategy)
    if chosen == SelectionStrategy.TOURNAMENT:
        return select_parent_tournament(population, fitnesses, rng, tournament_size)
    if chosen == SelectionStrategy.ROULETTE:
        return select_parent_roulette(population, fitnesses, rng)
    return select_parent_rank(population, fitnesses, rng)


def _validate_selection_inputs(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
) -> None:
    if not population:
        raise ValueError("population cannot be empty.")
    if len(population) != len(fitnesses):
        raise ValueError("population and fitnesses must have the same length.")


def crossover_single_point(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Perform single-point crossover via Python array slicing."""
    _validate_crossover_parents(parent_a, parent_b)
    n = len(parent_a)
    if n < 2:
        return list(parent_a), list(parent_b)
    point = rng.randint(1, n - 1)
    child_a = list(parent_a[:point]) + list(parent_b[point:])
    child_b = list(parent_b[:point]) + list(parent_a[point:])
    return child_a, child_b


def crossover_two_point(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Perform two-point crossover via array slicing across two cut indices."""
    _validate_crossover_parents(parent_a, parent_b)
    n = len(parent_a)
    if n < 3:
        return crossover_single_point(parent_a, parent_b, rng)
    left, right = sorted(rng.sample(range(1, n), 2))
    child_a = list(parent_a[:left]) + list(parent_b[left:right]) + list(parent_a[right:])
    child_b = list(parent_b[:left]) + list(parent_a[left:right]) + list(parent_b[right:])
    return child_a, child_b


def crossover_uniform(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
    swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
) -> Tuple[List[int], List[int]]:
    """Perform uniform crossover by mixing each column gene independently."""
    _validate_crossover_parents(parent_a, parent_b)
    prob = _validate_probability(swap_prob, "swap_prob")
    child_a: List[int] = []
    child_b: List[int] = []
    for gene_a, gene_b in zip(parent_a, parent_b):
        if rng.random() < prob:
            child_a.append(gene_b)
            child_b.append(gene_a)
        else:
            child_a.append(gene_a)
            child_b.append(gene_b)
    return child_a, child_b


def crossover_order(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Perform Order Crossover (OX1) preserving permutation validity.

    Copies a contiguous slice ``[start:end]`` from one parent directly into the
    child and fills the remaining columns in the relative order they appear in
    the other parent (wrapping around from ``end``).
    """
    _validate_crossover_parents(parent_a, parent_b)
    n = len(parent_a)
    if n < 2:
        return list(parent_a), list(parent_b)

    left, right = sorted(rng.sample(range(n), 2))
    end = right + 1

    def _ox_child(primary: Sequence[int], secondary: Sequence[int]) -> List[int]:
        child = [-1] * n
        child[left:end] = list(primary[left:end])
        used = set(child[left:end])
        fill_order = [
            gene for gene in list(secondary[end:]) + list(secondary[:end]) if gene not in used
        ]
        fill_positions = list(range(end, n)) + list(range(0, left))
        for pos, gene in zip(fill_positions, fill_order):
            child[pos] = gene
        return child

    return _ox_child(parent_a, parent_b), _ox_child(parent_b, parent_a)


def crossover_pmx(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Perform Partially Mapped Crossover (PMX) preserving permutation validity."""
    _validate_crossover_parents(parent_a, parent_b)
    n = len(parent_a)
    if n < 2:
        return list(parent_a), list(parent_b)

    left, right = sorted(rng.sample(range(n), 2))
    end = right + 1

    def _pmx_child(primary: Sequence[int], secondary: Sequence[int]) -> List[int]:
        child = [-1] * n
        child[left:end] = list(primary[left:end])
        mapping = {primary[idx]: secondary[idx] for idx in range(left, end)}
        placed = set(child[left:end])

        for idx in list(range(0, left)) + list(range(end, n)):
            candidate = secondary[idx]
            while candidate in placed:
                candidate = mapping[candidate]
            child[idx] = candidate
            placed.add(candidate)
        return child

    return _pmx_child(parent_a, parent_b), _pmx_child(parent_b, parent_a)


def _validate_crossover_parents(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
) -> None:
    if len(parent_a) != len(parent_b):
        raise ValueError("Parents must have equal chromosome length.")
    if len(parent_a) < 1:
        raise ValueError("Parents must contain at least 1 gene.")


def resolve_crossover_method(
    representation: RepresentationMode,
    crossover_method: Optional[CrossoverMethod] = None,
) -> CrossoverMethod:
    """Resolve and validate the crossover operator for the chosen representation."""
    mode = RepresentationMode(representation)
    if crossover_method is None:
        return (
            CrossoverMethod.ORDER
            if mode == RepresentationMode.PERMUTATION
            else CrossoverMethod.SINGLE_POINT
        )
    method = CrossoverMethod(crossover_method)
    if mode == RepresentationMode.PERMUTATION and method not in PERMUTATION_CROSSOVERS:
        raise ValueError(
            f"Crossover {method.value!r} is incompatible with permutation mode; "
            f"use one of {[m.value for m in PERMUTATION_CROSSOVERS]}."
        )
    if mode == RepresentationMode.STANDARD and method not in STANDARD_CROSSOVERS:
        raise ValueError(
            f"Crossover {method.value!r} requires permutation mode; "
            f"use one of {[m.value for m in STANDARD_CROSSOVERS]} for standard mode."
        )
    return method


def apply_crossover(
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    rng: random.Random,
    crossover_method: CrossoverMethod = CrossoverMethod.SINGLE_POINT,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
) -> Tuple[List[int], List[int]]:
    """Apply the configured crossover operator with probability ``crossover_rate``."""
    rate = _validate_probability(crossover_rate, "crossover_rate")
    method = CrossoverMethod(crossover_method)
    if rng.random() >= rate:
        return list(parent_a), list(parent_b)

    if method == CrossoverMethod.SINGLE_POINT:
        return crossover_single_point(parent_a, parent_b, rng)
    if method == CrossoverMethod.TWO_POINT:
        return crossover_two_point(parent_a, parent_b, rng)
    if method == CrossoverMethod.UNIFORM:
        return crossover_uniform(parent_a, parent_b, rng, swap_prob=swap_prob)
    if method == CrossoverMethod.ORDER:
        return crossover_order(parent_a, parent_b, rng)
    return crossover_pmx(parent_a, parent_b, rng)


def mutate_chromosome(
    chromosome: Sequence[int],
    rng: random.Random,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    representation: RepresentationMode = RepresentationMode.STANDARD,
) -> List[int]:
    """Mutate a chromosome according to its representation mode.

    - In ``STANDARD`` mode (Task Requirement 4), with probability
      ``mutation_rate`` picks one random queen column and reassigns her row
      to a different random row in ``0..N-1`` (when ``N > 1``).
    - In ``PERMUTATION`` mode, with probability ``mutation_rate`` swaps the
      rows of two distinct randomly chosen columns, keeping the chromosome a
      valid permutation.
    """
    rate = _validate_probability(mutation_rate, "mutation_rate")
    mode = RepresentationMode(representation)
    mutated = validate_chromosome(chromosome, representation=mode)
    n = len(mutated)
    if n < 2 or rng.random() >= rate:
        return mutated

    if mode == RepresentationMode.PERMUTATION:
        col_i, col_j = rng.sample(range(n), 2)
        mutated[col_i], mutated[col_j] = mutated[col_j], mutated[col_i]
        return mutated

    col = rng.randrange(n)
    current_row = mutated[col]
    new_row = rng.randrange(n - 1)
    if new_row >= current_row:
        new_row += 1
    mutated[col] = new_row
    return mutated


def _build_snapshot(
    generation: int,
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[int],
    max_fit: int,
) -> Tuple[GenerationSnapshot, Tuple[int, ...], int]:
    best_idx = max(range(len(population)), key=lambda idx: fitnesses[idx])
    best_chrom = tuple(population[best_idx])
    best_fit = fitnesses[best_idx]
    avg_fit = sum(fitnesses) / len(fitnesses)
    worst_fit = min(fitnesses)
    unique_count = len({tuple(ind) for ind in population})
    snapshot = GenerationSnapshot(
        generation=generation,
        best_chromosome=best_chrom,
        best_fitness=best_fit,
        average_fitness=avg_fit,
        worst_fitness=worst_fit,
        attacking_pairs=max_fit - best_fit,
        unique_individuals=unique_count,
    )
    return snapshot, best_chrom, best_fit


def run_nqueens_ga(
    board_size: int = DEFAULT_BOARD_SIZE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    elitism_count: int = DEFAULT_ELITISM_COUNT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
    max_generations: Optional[int] = DEFAULT_MAX_GENERATIONS,
    representation: RepresentationMode = RepresentationMode.STANDARD,
    selection_strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    crossover_method: Optional[CrossoverMethod] = None,
    uniform_swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    rng: Optional[random.Random] = None,
    initial_population: Optional[Sequence[Sequence[int]]] = None,
) -> NQueensGAResult:
    """Evolve an N-Queens population until an optimal 0-attack board is found.

    Implements the Genetic Algorithm stopping strictly as soon as a chromosome
    reaches ``max_non_attacking_pairs(board_size)`` (``28`` for 8-Queens), or
    when ``max_generations`` (if specified) is exhausted.

    Time Complexity: ``O(Generations * PopSize * N^2)``.
    Space Complexity: ``O(PopSize * N + Generations)``.
    """
    _validate_positive_int(board_size, "board_size")
    _validate_positive_int(population_size, "population_size")
    mut_rate = _validate_probability(mutation_rate, "mutation_rate")
    cross_rate = _validate_probability(crossover_rate, "crossover_rate")
    swap_prob = _validate_probability(uniform_swap_prob, "uniform_swap_prob")
    _validate_positive_int(tournament_size, "tournament_size")
    if isinstance(elitism_count, bool) or not isinstance(elitism_count, int) or elitism_count < 0:
        raise ValueError("elitism_count must be a non-negative integer.")
    if elitism_count >= population_size and population_size > 1:
        raise ValueError("elitism_count must be smaller than population_size.")
    if max_generations is not None:
        if isinstance(max_generations, bool) or not isinstance(max_generations, int) or max_generations < 0:
            raise ValueError("max_generations must be a non-negative integer or None.")
    elif board_size in (2, 3):
        raise ValueError(
            f"No {board_size}-Queens solution exists; max_generations cannot be None."
        )

    mode = RepresentationMode(representation)
    selection = SelectionStrategy(selection_strategy)
    crossover = resolve_crossover_method(mode, crossover_method)
    generator = rng if rng is not None else random.Random(seed)
    max_fit = max_non_attacking_pairs(board_size)
    space_size = search_space_size(board_size, mode)

    start_time = time.perf_counter()

    if initial_population is not None:
        if len(initial_population) != population_size:
            raise ValueError(
                f"initial_population length ({len(initial_population)}) must match "
                f"population_size ({population_size})."
            )
        population = [
            validate_chromosome(ind, representation=mode)
            for ind in initial_population
        ]
        for ind in population:
            if len(ind) != board_size:
                raise ValueError(
                    f"All initial chromosomes must have length {board_size}, got {len(ind)}."
                )
    else:
        population = generate_initial_population(
            population_size=population_size,
            board_size=board_size,
            rng=generator,
            representation=mode,
        )

    fitnesses = evaluate_population(population)
    evaluations_count = len(population)

    history: List[GenerationSnapshot] = []
    snapshot0, best_chrom, best_fit = _build_snapshot(0, population, fitnesses, max_fit)
    history.append(snapshot0)

    if best_fit == max_fit:
        elapsed = time.perf_counter() - start_time
        return NQueensGAResult(
            board_size=board_size,
            population_size=population_size,
            representation=mode,
            selection_strategy=selection,
            crossover_method=crossover,
            mutation_rate=mut_rate,
            crossover_rate=cross_rate,
            elitism_count=elitism_count,
            tournament_size=tournament_size,
            max_generations=max_generations,
            generations_run=0,
            solution_generation=0,
            solved=True,
            termination_reason=TerminationReason.OPTIMAL_FOUND,
            best_chromosome=best_chrom,
            best_fitness=best_fit,
            max_fitness=max_fit,
            attacking_pairs=0,
            evaluations_count=evaluations_count,
            search_space_size=space_size,
            seed=seed,
            history=history,
            elapsed_seconds=elapsed,
        )

    generation = 0
    while max_generations is None or generation < max_generations:
        generation += 1
        ranked_indices = sorted(
            range(population_size),
            key=lambda idx: fitnesses[idx],
            reverse=True,
        )
        next_population: List[List[int]] = [
            list(population[idx]) for idx in ranked_indices[:elitism_count]
        ]

        while len(next_population) < population_size:
            parent_a = select_parent(
                population,
                fitnesses,
                generator,
                strategy=selection,
                tournament_size=tournament_size,
            )
            parent_b = select_parent(
                population,
                fitnesses,
                generator,
                strategy=selection,
                tournament_size=tournament_size,
            )
            child_a, child_b = apply_crossover(
                parent_a,
                parent_b,
                generator,
                crossover_method=crossover,
                crossover_rate=cross_rate,
                swap_prob=swap_prob,
            )
            next_population.append(
                mutate_chromosome(
                    child_a,
                    generator,
                    mutation_rate=mut_rate,
                    representation=mode,
                )
            )
            if len(next_population) < population_size:
                next_population.append(
                    mutate_chromosome(
                        child_b,
                        generator,
                        mutation_rate=mut_rate,
                        representation=mode,
                    )
                )

        population = next_population
        fitnesses = evaluate_population(population)
        evaluations_count += len(population)

        snapshot, gen_best_chrom, gen_best_fit = _build_snapshot(
            generation, population, fitnesses, max_fit
        )
        history.append(snapshot)

        if gen_best_fit > best_fit:
            best_fit = gen_best_fit
            best_chrom = gen_best_chrom

        if gen_best_fit == max_fit:
            elapsed = time.perf_counter() - start_time
            return NQueensGAResult(
                board_size=board_size,
                population_size=population_size,
                representation=mode,
                selection_strategy=selection,
                crossover_method=crossover,
                mutation_rate=mut_rate,
                crossover_rate=cross_rate,
                elitism_count=elitism_count,
                tournament_size=tournament_size,
                max_generations=max_generations,
                generations_run=generation,
                solution_generation=generation,
                solved=True,
                termination_reason=TerminationReason.OPTIMAL_FOUND,
                best_chromosome=gen_best_chrom,
                best_fitness=gen_best_fit,
                max_fitness=max_fit,
                attacking_pairs=0,
                evaluations_count=evaluations_count,
                search_space_size=space_size,
                seed=seed,
                history=history,
                elapsed_seconds=elapsed,
            )

    elapsed = time.perf_counter() - start_time
    return NQueensGAResult(
        board_size=board_size,
        population_size=population_size,
        representation=mode,
        selection_strategy=selection,
        crossover_method=crossover,
        mutation_rate=mut_rate,
        crossover_rate=cross_rate,
        elitism_count=elitism_count,
        tournament_size=tournament_size,
        max_generations=max_generations,
        generations_run=generation,
        solution_generation=None,
        solved=False,
        termination_reason=TerminationReason.MAX_GENERATIONS_REACHED,
        best_chromosome=best_chrom,
        best_fitness=best_fit,
        max_fitness=max_fit,
        attacking_pairs=max_fit - best_fit,
        evaluations_count=evaluations_count,
        search_space_size=space_size,
        seed=seed,
        history=history,
        elapsed_seconds=elapsed,
    )


def compare_representations(
    board_size: int = DEFAULT_BOARD_SIZE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    selection_strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[RepresentationMode, NQueensGAResult]:
    """Compare Standard (``N^N``) vs Permutation (``N!``) encodings on N-Queens."""
    return {
        RepresentationMode.STANDARD: run_nqueens_ga(
            board_size=board_size,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            representation=RepresentationMode.STANDARD,
            selection_strategy=selection_strategy,
            crossover_method=CrossoverMethod.SINGLE_POINT,
            seed=seed,
        ),
        RepresentationMode.PERMUTATION: run_nqueens_ga(
            board_size=board_size,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            representation=RepresentationMode.PERMUTATION,
            selection_strategy=selection_strategy,
            crossover_method=CrossoverMethod.ORDER,
            seed=seed,
        ),
    }


def compare_selection_strategies(
    board_size: int = DEFAULT_BOARD_SIZE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    representation: RepresentationMode = RepresentationMode.STANDARD,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[SelectionStrategy, NQueensGAResult]:
    """Compare Tournament, Roulette Wheel, and Rank selection on N-Queens."""
    return {
        strategy: run_nqueens_ga(
            board_size=board_size,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            representation=representation,
            selection_strategy=strategy,
            seed=seed,
        )
        for strategy in SelectionStrategy
    }


def compare_crossover_methods(
    board_size: int = DEFAULT_BOARD_SIZE,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    representation: RepresentationMode = RepresentationMode.STANDARD,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[CrossoverMethod, NQueensGAResult]:
    """Compare all compatible crossover operators for the chosen representation."""
    mode = RepresentationMode(representation)
    methods = PERMUTATION_CROSSOVERS if mode == RepresentationMode.PERMUTATION else STANDARD_CROSSOVERS
    return {
        method: run_nqueens_ga(
            board_size=board_size,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            representation=mode,
            crossover_method=method,
            seed=seed,
        )
        for method in methods
    }


def format_board_compact(chromosome: Sequence[int]) -> str:
    """Format a chromosome as a compact array string (e.g. ``[4,2,0,6,1,7,5,3]``)."""
    return "[" + ",".join(str(row) for row in chromosome) + "]"


def format_board_ascii(chromosome: Sequence[int]) -> str:
    """Render an ASCII N x N chessboard for a column-indexed chromosome ``c[col] = row``."""
    validated = validate_chromosome(chromosome)
    n = len(validated)
    header = "    " + " ".join(str(col) for col in range(n))
    border = "  +" + "-" * (2 * n + 1) + "+"
    lines = [header, border]
    for row in range(n):
        cells = " ".join("Q" if validated[col] == row else "." for col in range(n))
        lines.append(f"{row:>2}| {cells} |")
    lines.append(border)
    return "\n".join(lines)


def format_sample_output(result: NQueensGAResult) -> str:
    """Format the concise output line matching the Question 47 sample specification."""
    board_str = format_board_compact(result.best_chromosome)
    if result.solved and result.solution_generation is not None:
        return f"Solution found Gen {result.solution_generation}: {board_str}"
    return (
        f"No optimal solution found after {result.generations_run} gens "
        f"(fitness {result.best_fitness}/{result.max_fitness}): {board_str}"
    )


def format_nqueens_summary(result: NQueensGAResult) -> str:
    """Format a human-readable summary report and ASCII board for a GA run."""
    lines = [
        "======================================================================",
        f"GENETIC ALGORITHM: {result.board_size}-QUEENS SOLVER",
        "======================================================================",
        f"Representation     : {result.representation.value} (space = {result.search_space_size:,})",
        f"Population Size    : {result.population_size}",
        f"Selection Strategy : {result.selection_strategy.value}",
        f"Crossover Operator : {result.crossover_method.value} (rate={result.crossover_rate:.2f})",
        f"Mutation Rate      : {result.mutation_rate:.2f}",
        f"Elitism Count      : {result.elitism_count}",
        f"Generations Run    : {result.generations_run}",
        f"Best Fitness       : {result.best_fitness} / {result.max_fitness} non-attacking pairs",
        f"Attacking Pairs    : {result.attacking_pairs}",
        f"Evaluations        : {result.evaluations_count:,}",
        f"Outcome            : {format_sample_output(result)}",
        "",
        "Board Layout (chromosome[col] = row):",
        format_board_ascii(result.best_chromosome),
        "======================================================================",
    ]
    return "\n".join(lines)


def format_evolution_trace(
    result: NQueensGAResult,
    max_rows: Optional[int] = 25,
) -> str:
    """Format a tabular generation-by-generation evolution trace."""
    lines = [
        "======================================================================",
        "N-QUEENS GA EVOLUTION TRACE",
        "======================================================================",
        f"{'Gen':>4} | {'BestFit':>7} | {'AvgFit':>7} | {'Attacks':>7} | {'Unique':>6} | Best Chromosome",
        "-" * 70,
    ]
    snapshots = result.history
    if max_rows is not None and len(snapshots) > max_rows:
        head_count = max(1, max_rows // 2)
        tail_count = max(1, max_rows - head_count)
        selected = snapshots[:head_count] + [None] + snapshots[-tail_count:]
    else:
        selected = list(snapshots)

    for snap in selected:
        if snap is None:
            lines.append(" ... |     ... |     ... |     ... |    ... | ...")
            continue
        lines.append(
            f"{snap.generation:>4} | "
            f"{snap.best_fitness:>3}/{result.max_fitness:<3} | "
            f"{snap.average_fitness:>7.2f} | "
            f"{snap.attacking_pairs:>7} | "
            f"{snap.unique_individuals:>6} | "
            f"{format_board_compact(snap.best_chromosome)}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_representation_comparison_table(
    results: Dict[RepresentationMode, NQueensGAResult],
) -> str:
    """Format a side-by-side comparison of Standard vs Permutation encodings."""
    lines = [
        "=========================================================================",
        "REPRESENTATION COMPARISON: STANDARD (N^N) vs PERMUTATION (N!)",
        "=========================================================================",
        f"{'Mode':<12} | {'SearchSpace':>11} | {'Solved':<6} | {'Gen':>5} | {'Evals':>8} | {'BestFit':>7}",
        "-" * 73,
    ]
    for mode, res in results.items():
        gen_str = str(res.solution_generation) if res.solution_generation is not None else f">{res.generations_run}"
        lines.append(
            f"{mode.value:<12} | "
            f"{res.search_space_size:>11,} | "
            f"{'Yes' if res.solved else 'No':<6} | "
            f"{gen_str:>5} | "
            f"{res.evaluations_count:>8,} | "
            f"{res.best_fitness:>3}/{res.max_fitness:<3}"
        )
    lines.append("=========================================================================")
    return "\n".join(lines)


def format_selection_comparison_table(
    results: Dict[SelectionStrategy, NQueensGAResult],
) -> str:
    """Format a comparison table across selection strategies."""
    lines = [
        "======================================================================",
        "SELECTION STRATEGY COMPARISON (N-QUEENS GA)",
        "======================================================================",
        f"{'Strategy':<12} | {'Solved':<6} | {'Gen':>5} | {'Evals':>8} | {'BestFit':>7} | Board",
        "-" * 70,
    ]
    for strategy, res in results.items():
        gen_str = str(res.solution_generation) if res.solution_generation is not None else f">{res.generations_run}"
        lines.append(
            f"{strategy.value:<12} | "
            f"{'Yes' if res.solved else 'No':<6} | "
            f"{gen_str:>5} | "
            f"{res.evaluations_count:>8,} | "
            f"{res.best_fitness:>3}/{res.max_fitness:<3} | "
            f"{format_board_compact(res.best_chromosome)}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_crossover_comparison_table(
    results: Dict[CrossoverMethod, NQueensGAResult],
) -> str:
    """Format a comparison table across crossover operators."""
    lines = [
        "======================================================================",
        "CROSSOVER OPERATOR COMPARISON (N-QUEENS GA)",
        "======================================================================",
        f"{'Crossover':<14} | {'Solved':<6} | {'Gen':>5} | {'Evals':>8} | {'BestFit':>7} | Board",
        "-" * 70,
    ]
    for method, res in results.items():
        gen_str = str(res.solution_generation) if res.solution_generation is not None else f">{res.generations_run}"
        lines.append(
            f"{method.value:<14} | "
            f"{'Yes' if res.solved else 'No':<6} | "
            f"{gen_str:>5} | "
            f"{res.evaluations_count:>8,} | "
            f"{res.best_fitness:>3}/{res.max_fitness:<3} | "
            f"{format_board_compact(res.best_chromosome)}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def plot_nqueens_evolution(
    result: NQueensGAResult,
    save_path: Optional[Path | str] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot the N-Queens chessboard solution and GA fitness convergence curve."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    n = result.board_size
    chromosome = result.best_chromosome
    conflicts = find_attacking_pairs(chromosome)
    attacked_cols = {col for pair in conflicts for col in pair}

    fig, (ax_board, ax_curve) = plt.subplots(1, 2, figsize=(11.8, 5.2))

    checker = np.fromfunction(lambda r, c: (r + c) % 2, (n, n), dtype=int)
    ax_board.imshow(checker, cmap="YlOrBr", alpha=0.35, vmin=0, vmax=2)

    for col_i, col_j in conflicts:
        ax_board.plot(
            [col_i, col_j],
            [chromosome[col_i], chromosome[col_j]],
            color="crimson",
            linewidth=2.0,
            linestyle="--",
            alpha=0.85,
            zorder=3,
        )

    for col, row in enumerate(chromosome):
        color = "crimson" if col in attacked_cols else "darkgreen"
        ax_board.scatter([col], [row], s=320, color=color, edgecolors="black", zorder=4)
        ax_board.text(
            col,
            row,
            "Q",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=11,
            zorder=5,
        )

    ax_board.set_xticks(range(n))
    ax_board.set_yticks(range(n))
    ax_board.set_xlabel("Column (Gene Index)")
    ax_board.set_ylabel("Row (Gene Value)")
    status = (
        f"Solved Gen {result.solution_generation} ({result.best_fitness}/{result.max_fitness})"
        if result.solved
        else f"Best {result.best_fitness}/{result.max_fitness} ({result.attacking_pairs} attacks)"
    )
    ax_board.set_title(f"{n}-Queens GA Board ({result.representation.value}): {status}")

    gens = [snap.generation for snap in result.history]
    best_fits = [snap.best_fitness for snap in result.history]
    avg_fits = [snap.average_fitness for snap in result.history]

    ax_curve.plot(gens, best_fits, marker="o", markersize=4, color="darkgreen", linewidth=2.0, label="Best Fitness")
    ax_curve.plot(gens, avg_fits, linestyle="--", color="steelblue", linewidth=1.8, label="Average Fitness")
    ax_curve.axhline(
        result.max_fitness,
        color="goldenrod",
        linestyle=":",
        linewidth=1.5,
        label=f"Optimal ({result.max_fitness})",
    )
    ax_curve.set_title("Non-Attacking Pairs Across Generations")
    ax_curve.set_xlabel("Generation")
    ax_curve.set_ylabel("Fitness (Non-Attacking Pairs)")
    ax_curve.set_ylim(0, result.max_fitness + 1.5)
    ax_curve.grid(True, linestyle="--", alpha=0.4)
    ax_curve.legend(loc="lower right")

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
    """Return structured theoretical foundations for Question 47."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: GENETIC ALGORITHM - N-QUEENS",
            "======================================================================",
            "1. Chromosome Representation & Search Space:",
            "   Standard encoding represents an N-Queens board as [c_0, ..., c_{N-1}]",
            "   where column i holds a queen at row c_i in {0, ..., N-1}. Because",
            "   each column holds exactly one queen, column conflicts are impossible",
            "   and the search space shrinks from C(N^2, N) (~4.43B) to N^N (16.78M).",
            "",
            "2. Combinatorial Fitness Function:",
            "   Total queen pairs = C(N, 2) = N * (N - 1) / 2 (28 for N = 8).",
            "   Fitness counts non-attacking pairs (i < j) where c[i] != c[j] and",
            "   |c[i] - c[j]| != (j - i). Optimal solutions achieve fitness = C(N, 2).",
            "",
            "3. Genetic Operators & Array Splicing:",
            "   - Selection: Tournament, Roulette, or Rank selection biases reproduction",
            "     toward higher non-attacking pair counts.",
            "   - Crossover: Single-point splicing (p1[:k] + p2[k:]) recombines partial",
            "     non-attacking column segments from two parents.",
            "   - Mutation: Randomly changes one queen's row to inject lost row alleles",
            "     and escape premature convergence.",
            "",
            "4. Optional Challenge — Permutation Encoding:",
            "   Restricting chromosomes to permutations of [0, ..., N-1] eliminates",
            "   both column AND row conflicts, reducing the space 416x from 8^8",
            "   (16,777,216) down to 8! (40,320). Standard slicing can duplicate rows,",
            "   so permutation mode uses Order Crossover (OX1) / PMX and Swap Mutation.",
            "",
            "5. Time & Space Complexity:",
            "   O(Generations * PopSize * N^2) time; O(PopSize * N) population memory.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 47."""
    return [
        {
            "question": "Why are Genetic Algorithms suited for the N-Queens problem?",
            "answer": (
                "N-Queens has a rugged combinatorial landscape with many local minima "
                "where single-queen greedy Hill Climbing gets trapped (~86% of random "
                "8-Queens starts). A GA maintains a diverse population of candidate "
                "boards simultaneously, uses fitness-biased selection to preserve "
                "conflict-free sub-boards (building blocks), and uses crossover and "
                "mutation to escape local optima without restarting from scratch."
            ),
        },
        {
            "question": "How effective is crossover on the standard [c1, ..., c8] representation?",
            "answer": (
                "Single-point array splicing (parent_a[:k] + parent_b[k:]) combines "
                "a conflict-free left prefix of columns with a right suffix from "
                "another parent. However, because row uniqueness is not enforced in "
                "the N^N representation, crossover can introduce duplicate rows "
                "(horizontal attacks) across the splice boundary and can break long-range "
                "diagonal schemas. Elitism, higher population size, or permutation "
                "crossover (OX1/PMX) mitigates this."
            ),
        },
        {
            "question": "How does a permutation-based representation limit the search space?",
            "answer": (
                "By requiring chromosomes to be permutations of [0, 1, ..., N-1], "
                "every row and every column has exactly one queen by construction. "
                "Only diagonal conflicts remain to be solved, shrinking the 8-Queens "
                "search space from 8^8 = 16,777,216 down to 8! = 40,320 states (~416x "
                "smaller), which typically converges in fewer generations when paired "
                "with Order Crossover (OX1) and Swap Mutation."
            ),
        },
        {
            "question": "Why is the time complexity O(Generations * PopSize * N^2)?",
            "answer": (
                "Each generation evaluates PopSize chromosomes, and computing the "
                "non-attacking pairs fitness checks all C(N, 2) = N*(N-1)/2 pairs in "
                "O(N^2) time, while selection, crossover, and mutation are O(N) per "
                "offspring. Summing across Generations yields O(Generations * PopSize * N^2)."
            ),
        },
        {
            "question": "Why must the GA stop immediately upon reaching maximum fitness?",
            "answer": (
                "N-Queens is a constraint satisfaction problem rather than an unbounded "
                "optimization task: once fitness reaches N*(N-1)//2 (28 for N=8), zero "
                "attacking pairs remain and a globally optimal valid board has been "
                "found, so continuing evolution wastes compute and risks losing diversity."
            ),
        },
    ]
