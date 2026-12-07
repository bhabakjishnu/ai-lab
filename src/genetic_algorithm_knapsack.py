"""Genetic Algorithm for the 0/1 Knapsack Problem (Question 46).

This module implements a Genetic Algorithm (GA) from the Local Search Algorithms
syllabus area to solve the constrained 0/1 Knapsack optimization problem. Given
a list of items with ``(weight, value)`` pairs and a maximum knapsack capacity,
the GA evolves a population of binary chromosomes (where bit ``i == 1`` selects
item ``i`` and ``0`` excludes it) to maximize total value without exceeding the
weight limit.

Fitness & Penalty Function:
    By default (``PenaltyStrategy.ZERO``), invalid solutions whose total weight
    exceeds ``capacity`` receive fitness ``0`` (death penalty):
        f(x) = sum(v_i * x_i)   if sum(w_i * x_i) <= capacity else 0

    Optional soft penalty strategies (``PenaltyStrategy.LINEAR`` and
    ``PenaltyStrategy.QUADRATIC``) are also provided to demonstrate how graded
    penalties guide search across infeasible boundaries on tightly constrained
    or large knapsack instances.

Genetic Operators:
    - Representation: Fixed-length binary chromosome ``[0, 1, ...]`` of length
      ``N = len(items)`` (also convertible to/from bitstrings like ``"0001"``).
    - Selection: Tournament selection (default), Roulette Wheel, or Rank.
    - Crossover: Single-Point (default), Two-Point, and Uniform Crossover
      (Optional Challenge).
    - Mutation: Bit-flip mutation at per-gene rate ``mutation_rate``.

Complexity:
    Time Complexity: ``O(Generations * PopSize * Items)``, because each
    generation evaluates, selects, crosses over, and mutates ``PopSize``
    binary chromosomes of length ``Items``.
    Space Complexity: ``O(PopSize * Items + Generations)`` including the
    per-generation evolution trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union


DEFAULT_ITEMS: Tuple[Tuple[int, int], ...] = (
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 8),
)
DEFAULT_CAPACITY: int = 5

# 10-item benchmark instance (optimal value = 309, weight = 165) for richer
# crossover and penalty comparisons in notebooks and CLI experiments.
BENCHMARK_ITEMS: Tuple[Tuple[int, int], ...] = (
    (23, 92),
    (31, 57),
    (29, 49),
    (44, 68),
    (53, 60),
    (38, 43),
    (63, 67),
    (85, 84),
    (89, 87),
    (82, 72),
)
BENCHMARK_CAPACITY: int = 165

DEFAULT_POPULATION_SIZE: int = 40
DEFAULT_MUTATION_RATE: float = 0.05
DEFAULT_CROSSOVER_RATE: float = 0.85
DEFAULT_ELITISM_COUNT: int = 2
DEFAULT_TOURNAMENT_SIZE: int = 3
DEFAULT_MAX_GENERATIONS: int = 80
DEFAULT_PENALTY_FACTOR: float = 2.0
DEFAULT_UNIFORM_SWAP_PROB: float = 0.5
DEFAULT_RANDOM_SEED: int = 42


class SelectionStrategy(str, Enum):
    """Supported parent selection mechanisms for the Genetic Algorithm."""

    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    RANK = "rank"


class CrossoverMethod(str, Enum):
    """Supported binary chromosome crossover operators."""

    SINGLE_POINT = "single_point"
    TWO_POINT = "two_point"
    UNIFORM = "uniform"


class PenaltyStrategy(str, Enum):
    """Penalty function options for capacity-violating chromosomes."""

    ZERO = "zero"
    LINEAR = "linear"
    QUADRATIC = "quadratic"


@dataclass(frozen=True)
class KnapsackItem:
    """Immutable representation of a single 0/1 Knapsack item.

    Attributes:
        weight: Positive weight of the item.
        value: Non-negative utility/value of the item.
        name: Optional human-readable label for reporting.
    """

    weight: float
    value: float
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise ValueError(f"Item weight must be a number, got {self.weight!r}")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise ValueError(f"Item value must be a number, got {self.value!r}")
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"Item weight must be > 0, got {self.weight!r}")
        if not math.isfinite(self.value) or self.value < 0:
            raise ValueError(f"Item value must be >= 0, got {self.value!r}")

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this item."""
        return {
            "name": self.name,
            "weight": _clean_number(self.weight),
            "value": _clean_number(self.value),
        }


ItemLike = Union[KnapsackItem, Tuple[float, float], Mapping[str, object]]


@dataclass(frozen=True)
class ChromosomeEvaluation:
    """Evaluation breakdown for one binary knapsack chromosome.

    Attributes:
        chromosome: Binary tuple of 0/1 gene values.
        total_weight: Sum of weights of selected items.
        total_value: Sum of values of selected items.
        fitness: Penalized objective score used for GA selection.
        is_feasible: ``True`` when ``total_weight <= capacity``.
        overweight: Excess weight beyond capacity (``0.0`` when feasible).
    """

    chromosome: Tuple[int, ...]
    total_weight: float
    total_value: float
    fitness: float
    is_feasible: bool
    overweight: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "chromosome": list(self.chromosome),
            "binary_string": chromosome_to_binary_string(self.chromosome),
            "total_weight": _clean_number(self.total_weight),
            "total_value": _clean_number(self.total_value),
            "fitness": _clean_number(self.fitness),
            "is_feasible": self.is_feasible,
            "overweight": _clean_number(self.overweight),
        }


@dataclass(frozen=True)
class GenerationSnapshot:
    """Immutable telemetry record for one GA generation.

    Attributes:
        generation: Generation index (0 = initial random population).
        best_chromosome: Highest-fitness (preferring feasible) chromosome.
        best_fitness: Fitness score of ``best_chromosome``.
        best_value: Total value of ``best_chromosome``.
        best_weight: Total weight of ``best_chromosome``.
        best_feasible: Whether ``best_chromosome`` satisfies ``capacity``.
        mean_fitness: Average population fitness in this generation.
        worst_fitness: Minimum population fitness in this generation.
        feasible_count: Number of valid individuals within capacity.
        unique_chromosomes: Count of distinct binary strings in this generation.
        diversity_ratio: ``unique_chromosomes / population_size`` in ``(0, 1]``.
    """

    generation: int
    best_chromosome: Tuple[int, ...]
    best_fitness: float
    best_value: float
    best_weight: float
    best_feasible: bool
    mean_fitness: float
    worst_fitness: float
    feasible_count: int
    unique_chromosomes: int
    diversity_ratio: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this snapshot."""
        return {
            "generation": self.generation,
            "best_chromosome": list(self.best_chromosome),
            "best_binary_string": chromosome_to_binary_string(self.best_chromosome),
            "best_fitness": _clean_number(self.best_fitness),
            "best_value": _clean_number(self.best_value),
            "best_weight": _clean_number(self.best_weight),
            "best_feasible": self.best_feasible,
            "mean_fitness": round(self.mean_fitness, 4),
            "worst_fitness": _clean_number(self.worst_fitness),
            "feasible_count": self.feasible_count,
            "unique_chromosomes": self.unique_chromosomes,
            "diversity_ratio": round(self.diversity_ratio, 4),
        }


@dataclass(frozen=True)
class KnapsackGAResult:
    """Complete outcome and telemetry of a GA 0/1 Knapsack run.

    Attributes:
        items: Normalized sequence of ``KnapsackItem`` objects.
        capacity: Maximum allowed knapsack weight.
        population_size: Number of chromosomes per generation.
        mutation_rate: Per-bit mutation probability in ``[0.0, 1.0]``.
        crossover_rate: Probability of applying crossover to a parent pair.
        elitism_count: Top individuals preserved verbatim each generation.
        tournament_size: Candidate pool size for tournament selection.
        max_generations: Number of evolutionary generations executed.
        selection_strategy: Parent selection operator used.
        crossover_method: Crossover operator used.
        penalty_strategy: Penalty strategy for overweight chromosomes.
        penalty_factor: Penalty multiplier for soft penalty strategies.
        seed: Random seed for reproducibility (or ``None`` if unseeded).
        best_chromosome: Best feasible binary chromosome found across the run
            (or least-violating chromosome if no feasible one was observed).
        best_binary_string: Compact binary string form of ``best_chromosome``.
        best_value: Total value of ``best_chromosome``.
        best_weight: Total weight of ``best_chromosome``.
        best_fitness: Fitness score of ``best_chromosome``.
        is_feasible: ``True`` when ``best_weight <= capacity``.
        best_generation: Generation where ``best_chromosome`` was first found.
        initial_best_chromosome: Best chromosome in generation 0.
        initial_best_value: Total value of ``initial_best_chromosome``.
        initial_best_weight: Total weight of ``initial_best_chromosome``.
        optimal_value: Exact optimal value when reference solver applies.
        total_evaluations: Total chromosome fitness evaluations performed.
        total_mutations: Cumulative bit-flip mutations applied.
        history: Per-generation ``GenerationSnapshot`` trace.
        elapsed_seconds: Wall-clock runtime in seconds.
    """

    items: Tuple[KnapsackItem, ...]
    capacity: float
    population_size: int
    mutation_rate: float
    crossover_rate: float
    elitism_count: int
    tournament_size: int
    max_generations: int
    selection_strategy: SelectionStrategy
    crossover_method: CrossoverMethod
    penalty_strategy: PenaltyStrategy
    penalty_factor: float
    seed: Optional[int]
    best_chromosome: Tuple[int, ...]
    best_binary_string: str
    best_value: float
    best_weight: float
    best_fitness: float
    is_feasible: bool
    best_generation: int
    initial_best_chromosome: Tuple[int, ...]
    initial_best_value: float
    initial_best_weight: float
    optimal_value: Optional[float]
    total_evaluations: int
    total_mutations: int
    history: Tuple[GenerationSnapshot, ...]
    elapsed_seconds: float

    def selected_indices(self) -> List[int]:
        """Return 0-based indices of items selected in ``best_chromosome``."""
        return [idx for idx, bit in enumerate(self.best_chromosome) if bit == 1]

    def selected_items(self) -> List[KnapsackItem]:
        """Return ``KnapsackItem`` objects chosen in ``best_chromosome``."""
        return [self.items[idx] for idx in self.selected_indices()]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable summary of this GA Knapsack run."""
        return {
            "items": [item.to_dict() for item in self.items],
            "num_items": len(self.items),
            "capacity": _clean_number(self.capacity),
            "population_size": self.population_size,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate,
            "elitism_count": self.elitism_count,
            "tournament_size": self.tournament_size,
            "max_generations": self.max_generations,
            "selection_strategy": self.selection_strategy.value,
            "crossover_method": self.crossover_method.value,
            "penalty_strategy": self.penalty_strategy.value,
            "penalty_factor": self.penalty_factor,
            "seed": self.seed,
            "best_chromosome": list(self.best_chromosome),
            "best_binary_string": self.best_binary_string,
            "best_value": _clean_number(self.best_value),
            "best_weight": _clean_number(self.best_weight),
            "best_fitness": _clean_number(self.best_fitness),
            "is_feasible": self.is_feasible,
            "best_generation": self.best_generation,
            "initial_best_chromosome": list(self.initial_best_chromosome),
            "initial_best_value": _clean_number(self.initial_best_value),
            "initial_best_weight": _clean_number(self.initial_best_weight),
            "optimal_value": (
                _clean_number(self.optimal_value)
                if self.optimal_value is not None
                else None
            ),
            "selected_indices": self.selected_indices(),
            "selected_items": [item.to_dict() for item in self.selected_items()],
            "total_evaluations": self.total_evaluations,
            "total_mutations": self.total_mutations,
            "formatted_output": format_sample_output(self),
            "elapsed_seconds": self.elapsed_seconds,
            "history": [snapshot.to_dict() for snapshot in self.history],
        }


def _clean_number(value: float) -> Union[int, float]:
    """Return an ``int`` when ``value`` is exact integer-valued, else ``float``."""
    if float(value).is_integer():
        return int(value)
    return round(float(value), 6)


def _format_num(value: float) -> str:
    """Format an integer-valued float cleanly without trailing ``.0``."""
    cleaned = _clean_number(value)
    if isinstance(cleaned, int):
        return str(cleaned)
    return f"{cleaned:.2f}".rstrip("0").rstrip(".")


def _validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """Validate that ``value`` is an integer >= ``minimum`` (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _validate_non_negative_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite float >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {value!r}")
    return num


def _validate_probability(value: float, name: str) -> float:
    """Validate that ``value`` is a finite float in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    prob = float(value)
    if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return prob


def normalize_items(items: Sequence[ItemLike]) -> Tuple[KnapsackItem, ...]:
    """Convert item tuples, mappings, or ``KnapsackItem`` instances into a tuple.

    Args:
        items: Non-empty sequence of items as ``KnapsackItem``, ``(weight, value)``
            tuples, or dicts with ``"weight"`` and ``"value"`` keys.

    Returns:
        Normalized tuple of validated ``KnapsackItem`` instances.
    """
    if not items:
        raise ValueError("items must be a non-empty sequence")
    normalized: List[KnapsackItem] = []
    for idx, entry in enumerate(items, start=1):
        if isinstance(entry, KnapsackItem):
            item = (
                entry
                if entry.name is not None
                else KnapsackItem(entry.weight, entry.value, name=f"Item {idx}")
            )
        elif isinstance(entry, Mapping):
            if "weight" not in entry or "value" not in entry:
                raise ValueError(
                    f"Item mapping at index {idx - 1} must contain 'weight' and 'value'"
                )
            raw_name = entry.get("name")
            name = str(raw_name) if raw_name is not None else f"Item {idx}"
            item = KnapsackItem(
                weight=float(entry["weight"]),  # type: ignore[arg-type]
                value=float(entry["value"]),  # type: ignore[arg-type]
                name=name,
            )
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            item = KnapsackItem(
                weight=entry[0],
                value=entry[1],
                name=f"Item {idx}",
            )
        else:
            raise ValueError(
                f"Unsupported item specification at index {idx - 1}: {entry!r}"
            )
        normalized.append(item)
    return tuple(normalized)


def parse_items_spec(spec: str) -> Tuple[KnapsackItem, ...]:
    """Parse a comma-separated item string like ``'2:3,3:4,4:5,5:8'``.

    Each token may use ``weight:value`` or ``name:weight:value``.
    """
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Item specification string must be non-empty")
    parsed: List[KnapsackItem] = []
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("No items found in item specification string")
    for idx, token in enumerate(tokens, start=1):
        parts = [p.strip() for p in token.split(":")]
        if len(parts) == 2:
            weight = float(parts[0])
            value = float(parts[1])
            name = f"Item {idx}"
        elif len(parts) == 3:
            name = parts[0] or f"Item {idx}"
            weight = float(parts[1])
            value = float(parts[2])
        else:
            raise ValueError(
                f"Invalid item token {token!r}; expected 'weight:value' or 'name:weight:value'"
            )
        parsed.append(KnapsackItem(weight=weight, value=value, name=name))
    return tuple(parsed)


def chromosome_to_binary_string(chromosome: Sequence[int]) -> str:
    """Convert a binary gene list/tuple like ``[0, 0, 0, 1]`` into ``'0001'``."""
    _validate_chromosome(chromosome, expected_length=None)
    return "".join(str(bit) for bit in chromosome)


def binary_string_to_chromosome(bitstring: str) -> List[int]:
    """Convert a binary string like ``'0001'`` into ``[0, 0, 0, 1]``."""
    if not isinstance(bitstring, str) or len(bitstring) == 0:
        raise ValueError("bitstring must be a non-empty string of '0' and '1'")
    if any(ch not in ("0", "1") for ch in bitstring):
        raise ValueError(f"bitstring must contain only '0' and '1', got {bitstring!r}")
    return [int(ch) for ch in bitstring]


def _validate_chromosome(
    chromosome: Sequence[int], expected_length: Optional[int]
) -> None:
    """Ensure ``chromosome`` is a non-empty binary sequence of ``0`` and ``1``."""
    if isinstance(chromosome, (str, bytes)):
        raise ValueError(
            "Chromosome must be a sequence of binary integers [0, 1, ...], not a string"
        )
    if len(chromosome) == 0:
        raise ValueError("Chromosome cannot be empty")
    if expected_length is not None and len(chromosome) != expected_length:
        raise ValueError(
            f"Chromosome length {len(chromosome)} does not match item count {expected_length}"
        )
    for bit in chromosome:
        if isinstance(bit, bool) or bit not in (0, 1):
            raise ValueError(f"Chromosome genes must be 0 or 1, got {bit!r}")


def generate_random_chromosome(num_items: int, rng: random.Random) -> List[int]:
    """Task 1: Generate a single random binary chromosome of length ``num_items``."""
    n = _validate_positive_int(num_items, "num_items", minimum=1)
    return [rng.randint(0, 1) for _ in range(n)]


def generate_initial_population(
    population_size: int,
    num_items: int,
    rng: random.Random,
) -> List[List[int]]:
    """Task 1: Generate an initial population of random binary chromosomes."""
    pop_size = _validate_positive_int(population_size, "population_size", minimum=2)
    return [generate_random_chromosome(num_items, rng) for _ in range(pop_size)]


def calculate_weight_and_value(
    chromosome: Sequence[int], items: Sequence[ItemLike]
) -> Tuple[float, float]:
    """Compute ``(total_weight, total_value)`` for a binary ``chromosome``."""
    normalized = normalize_items(items)
    _validate_chromosome(chromosome, expected_length=len(normalized))
    total_weight = sum(
        item.weight for bit, item in zip(chromosome, normalized) if bit == 1
    )
    total_value = sum(
        item.value for bit, item in zip(chromosome, normalized) if bit == 1
    )
    return float(total_weight), float(total_value)


def evaluate_fitness(
    chromosome: Sequence[int],
    items: Sequence[ItemLike],
    capacity: float,
    penalty_strategy: PenaltyStrategy = PenaltyStrategy.ZERO,
    penalty_factor: float = DEFAULT_PENALTY_FACTOR,
) -> float:
    """Task 2: Evaluate fitness of a binary chromosome with constraint penalty.

    Under ``PenaltyStrategy.ZERO`` (default, matching the syllabus specification):
        ``total_value`` if ``total_weight <= capacity``, else ``0.0``.
    Under ``PenaltyStrategy.LINEAR``:
        ``max(0.0, total_value - penalty_factor * excess_weight)``.
    Under ``PenaltyStrategy.QUADRATIC``:
        ``max(0.0, total_value - penalty_factor * (excess_weight ** 2))``.
    """
    cap = _validate_non_negative_float(capacity, "capacity")
    factor = _validate_non_negative_float(penalty_factor, "penalty_factor")
    total_weight, total_value = calculate_weight_and_value(chromosome, items)
    if total_weight <= cap:
        return float(total_value)

    excess = total_weight - cap
    if penalty_strategy == PenaltyStrategy.ZERO:
        return 0.0
    if penalty_strategy == PenaltyStrategy.LINEAR:
        return max(0.0, float(total_value) - factor * excess)
    if penalty_strategy == PenaltyStrategy.QUADRATIC:
        return max(0.0, float(total_value) - factor * (excess ** 2))
    raise ValueError(f"Unsupported penalty strategy: {penalty_strategy!r}")


def evaluate_chromosome(
    chromosome: Sequence[int],
    items: Sequence[KnapsackItem],
    capacity: float,
    penalty_strategy: PenaltyStrategy = PenaltyStrategy.ZERO,
    penalty_factor: float = DEFAULT_PENALTY_FACTOR,
) -> ChromosomeEvaluation:
    """Evaluate weight, value, feasibility, and penalized fitness for a chromosome."""
    _validate_chromosome(chromosome, expected_length=len(items))
    total_weight = float(
        sum(item.weight for bit, item in zip(chromosome, items) if bit == 1)
    )
    total_value = float(
        sum(item.value for bit, item in zip(chromosome, items) if bit == 1)
    )
    is_feasible = total_weight <= capacity
    overweight = max(0.0, total_weight - capacity)

    if is_feasible:
        fitness = total_value
    elif penalty_strategy == PenaltyStrategy.ZERO:
        fitness = 0.0
    elif penalty_strategy == PenaltyStrategy.LINEAR:
        fitness = max(0.0, total_value - penalty_factor * overweight)
    elif penalty_strategy == PenaltyStrategy.QUADRATIC:
        fitness = max(0.0, total_value - penalty_factor * (overweight ** 2))
    else:
        raise ValueError(f"Unsupported penalty strategy: {penalty_strategy!r}")

    return ChromosomeEvaluation(
        chromosome=tuple(chromosome),
        total_weight=total_weight,
        total_value=total_value,
        fitness=fitness,
        is_feasible=is_feasible,
        overweight=overweight,
    )


def evaluate_population(
    population: Sequence[Sequence[int]],
    items: Sequence[ItemLike],
    capacity: float,
    penalty_strategy: PenaltyStrategy = PenaltyStrategy.ZERO,
    penalty_factor: float = DEFAULT_PENALTY_FACTOR,
) -> List[ChromosomeEvaluation]:
    """Evaluate every chromosome in ``population`` against ``items`` and ``capacity``."""
    normalized = normalize_items(items)
    cap = _validate_non_negative_float(capacity, "capacity")
    factor = _validate_non_negative_float(penalty_factor, "penalty_factor")
    return [
        evaluate_chromosome(
            chromosome,
            normalized,
            cap,
            penalty_strategy=penalty_strategy,
            penalty_factor=factor,
        )
        for chromosome in population
    ]


def _selection_key(ev: ChromosomeEvaluation) -> Tuple[float, int, float]:
    """Rank evaluations by fitness, preferring feasible & lighter solutions on ties."""
    return (ev.fitness, 1 if ev.is_feasible else 0, -ev.overweight)


def select_parent_tournament(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    rng: random.Random,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> List[int]:
    """Select one parent via k-way tournament selection."""
    k = min(
        _validate_positive_int(tournament_size, "tournament_size", minimum=1),
        len(population),
    )
    contenders = rng.sample(range(len(population)), k)
    best_idx = max(contenders, key=lambda idx: fitnesses[idx])
    return list(population[best_idx])


def select_parent_roulette(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    rng: random.Random,
) -> List[int]:
    """Select one parent via fitness-proportionate roulette wheel selection.

    Adds ``+1.0`` smoothing to weights so selection remains well-defined when
    all individuals receive zero fitness due to capacity penalties.
    """
    weights = [max(0.0, float(fit)) + 1.0 for fit in fitnesses]
    return list(rng.choices(population, weights=weights, k=1)[0])


def select_parent_rank(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    rng: random.Random,
) -> List[int]:
    """Select one parent with probability proportional to fitness rank."""
    ranked_indices = sorted(range(len(population)), key=lambda idx: fitnesses[idx])
    weights = [0] * len(population)
    for rank, idx in enumerate(ranked_indices, start=1):
        weights[idx] = rank
    return list(rng.choices(population, weights=weights, k=1)[0])


def select_parent(
    population: Sequence[Sequence[int]],
    fitnesses: Sequence[float],
    rng: random.Random,
    strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
) -> List[int]:
    """Select a parent chromosome from ``population`` using ``strategy``."""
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
    parent1: Sequence[int], parent2: Sequence[int], rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Task 3a: Perform single-point crossover on two equal-length binary parents."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    length = len(parent1)
    if length < 2:
        return list(parent1), list(parent2)
    cut = rng.randint(1, length - 1)
    child1 = list(parent1[:cut]) + list(parent2[cut:])
    child2 = list(parent2[:cut]) + list(parent1[cut:])
    return child1, child2


def crossover_two_point(
    parent1: Sequence[int], parent2: Sequence[int], rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Perform two-point crossover by swapping a contiguous slice between parents."""
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    length = len(parent1)
    if length < 3:
        return crossover_single_point(parent1, parent2, rng)
    cut1, cut2 = sorted(rng.sample(range(1, length), 2))
    child1 = list(parent1[:cut1]) + list(parent2[cut1:cut2]) + list(parent1[cut2:])
    child2 = list(parent2[:cut1]) + list(parent1[cut1:cut2]) + list(parent2[cut2:])
    return child1, child2


def crossover_uniform(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random,
    swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
) -> Tuple[List[int], List[int]]:
    """Optional Challenge: Uniform crossover mixing each gene independently.

    Unlike single-point crossover, uniform crossover has zero positional bias:
    each locus independently exchanges alleles between ``parent1`` and
    ``parent2`` with probability ``swap_prob`` (default ``0.5``).
    """
    if len(parent1) != len(parent2):
        raise ValueError("Parents must have equal length for crossover")
    prob = _validate_probability(swap_prob, "swap_prob")
    child1: List[int] = []
    child2: List[int] = []
    for g1, g2 in zip(parent1, parent2):
        if rng.random() < prob:
            child1.append(int(g2))
            child2.append(int(g1))
        else:
            child1.append(int(g1))
            child2.append(int(g2))
    return child1, child2


def apply_crossover(
    parent1: Sequence[int],
    parent2: Sequence[int],
    rng: random.Random,
    method: CrossoverMethod = CrossoverMethod.SINGLE_POINT,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    uniform_swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
) -> Tuple[List[int], List[int]]:
    """Apply ``method`` with probability ``crossover_rate``, else clone parents."""
    rate = _validate_probability(crossover_rate, "crossover_rate")
    if rng.random() >= rate:
        return list(parent1), list(parent2)
    if method == CrossoverMethod.SINGLE_POINT:
        return crossover_single_point(parent1, parent2, rng)
    if method == CrossoverMethod.TWO_POINT:
        return crossover_two_point(parent1, parent2, rng)
    if method == CrossoverMethod.UNIFORM:
        return crossover_uniform(parent1, parent2, rng, swap_prob=uniform_swap_prob)
    raise ValueError(f"Unsupported crossover method: {method!r}")


def mutate_chromosome(
    chromosome: Sequence[int],
    mutation_rate: float,
    rng: random.Random,
) -> Tuple[List[int], int]:
    """Task 3b: Flip each binary gene independently with probability ``mutation_rate``."""
    _validate_chromosome(chromosome, expected_length=None)
    rate = _validate_probability(mutation_rate, "mutation_rate")
    if rate == 0.0:
        return list(chromosome), 0

    mutated = list(chromosome)
    mutation_count = 0
    for idx, bit in enumerate(mutated):
        if rng.random() < rate:
            mutated[idx] = 1 - bit
            mutation_count += 1
    return mutated, mutation_count


def solve_knapsack_exact(
    items: Sequence[ItemLike],
    capacity: float,
) -> Tuple[Tuple[int, ...], float, float]:
    """Compute the exact global optimum for verification/benchmarking.

    Uses 0/1 Knapsack dynamic programming when weights and capacity are exact
    integers (and ``capacity <= 10000``), or exact branch-and-bound for small
    instances (``len(items) <= 22``). Raises ``ValueError`` if neither exact
    method applies in bounded memory/time.
    """
    normalized = normalize_items(items)
    cap = _validate_non_negative_float(capacity, "capacity")
    n = len(normalized)

    all_int_weights = float(cap).is_integer() and all(
        float(item.weight).is_integer() for item in normalized
    )
    if all_int_weights and int(cap) <= 10000:
        int_cap = int(cap)
        dp = [0.0] * (int_cap + 1)
        keep: List[List[bool]] = [[False] * (int_cap + 1) for _ in range(n)]
        for i, item in enumerate(normalized):
            w = int(item.weight)
            v = float(item.value)
            for c in range(int_cap, w - 1, -1):
                candidate = dp[c - w] + v
                if candidate > dp[c]:
                    dp[c] = candidate
                    keep[i][c] = True

        chosen = [0] * n
        rem = int_cap
        for i in range(n - 1, -1, -1):
            if keep[i][rem]:
                chosen[i] = 1
                rem -= int(normalized[i].weight)
        total_w, total_v = calculate_weight_and_value(chosen, normalized)
        return tuple(chosen), total_v, total_w

    if n <= 22:
        best_val = -1.0
        best_w = 0.0
        best_bits = [0] * n

        # Sort indices by value/weight ratio descending for tight upper bounds.
        order = sorted(
            range(n),
            key=lambda idx: normalized[idx].value / normalized[idx].weight,
            reverse=True,
        )

        def upper_bound(pos: int, cur_w: float, cur_v: float) -> float:
            rem_cap = cap - cur_w
            bound = cur_v
            for k in range(pos, n):
                item = normalized[order[k]]
                if item.weight <= rem_cap:
                    rem_cap -= item.weight
                    bound += item.value
                else:
                    bound += item.value * (rem_cap / item.weight)
                    break
            return bound

        current = [0] * n

        def dfs(pos: int, cur_w: float, cur_v: float) -> None:
            nonlocal best_val, best_w, best_bits
            if cur_w > cap:
                return
            if pos == n:
                if cur_v > best_val:
                    best_val = cur_v
                    best_w = cur_w
                    best_bits = list(current)
                return
            if upper_bound(pos, cur_w, cur_v) <= best_val:
                return
            idx = order[pos]
            item = normalized[idx]
            if cur_w + item.weight <= cap:
                current[idx] = 1
                dfs(pos + 1, cur_w + item.weight, cur_v + item.value)
                current[idx] = 0
            dfs(pos + 1, cur_w, cur_v)

        dfs(0, 0.0, 0.0)
        return tuple(best_bits), best_val, best_w

    raise ValueError(
        "Exact solver supports integer capacity <= 10000 or <= 22 items"
    )


def _snapshot_from_evaluations(
    generation: int,
    evaluations: Sequence[ChromosomeEvaluation],
) -> GenerationSnapshot:
    """Summarize population telemetry for one generation."""
    best_eval = max(evaluations, key=_selection_key)
    fitnesses = [ev.fitness for ev in evaluations]
    feasible_count = sum(1 for ev in evaluations if ev.is_feasible)
    unique_count = len({ev.chromosome for ev in evaluations})
    pop_size = len(evaluations)

    return GenerationSnapshot(
        generation=generation,
        best_chromosome=best_eval.chromosome,
        best_fitness=best_eval.fitness,
        best_value=best_eval.total_value,
        best_weight=best_eval.total_weight,
        best_feasible=best_eval.is_feasible,
        mean_fitness=sum(fitnesses) / pop_size,
        worst_fitness=min(fitnesses),
        feasible_count=feasible_count,
        unique_chromosomes=unique_count,
        diversity_ratio=unique_count / pop_size,
    )


def _pick_better_overall(
    candidate: ChromosomeEvaluation,
    incumbent: ChromosomeEvaluation,
) -> ChromosomeEvaluation:
    """Prefer any feasible solution with higher value; else minimize overweight."""
    if candidate.is_feasible and not incumbent.is_feasible:
        return candidate
    if not candidate.is_feasible and incumbent.is_feasible:
        return incumbent
    if candidate.is_feasible and incumbent.is_feasible:
        if candidate.total_value != incumbent.total_value:
            return candidate if candidate.total_value > incumbent.total_value else incumbent
        return candidate if candidate.total_weight < incumbent.total_weight else incumbent
    # Both infeasible: prefer higher fitness, then lower overweight.
    return candidate if _selection_key(candidate) > _selection_key(incumbent) else incumbent


def run_knapsack_ga(
    items: Sequence[ItemLike] = DEFAULT_ITEMS,
    capacity: float = DEFAULT_CAPACITY,
    population_size: int = DEFAULT_POPULATION_SIZE,
    mutation_rate: float = DEFAULT_MUTATION_RATE,
    crossover_rate: float = DEFAULT_CROSSOVER_RATE,
    elitism_count: int = DEFAULT_ELITISM_COUNT,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
    max_generations: int = DEFAULT_MAX_GENERATIONS,
    selection_strategy: SelectionStrategy = SelectionStrategy.TOURNAMENT,
    crossover_method: CrossoverMethod = CrossoverMethod.SINGLE_POINT,
    penalty_strategy: PenaltyStrategy = PenaltyStrategy.ZERO,
    penalty_factor: float = DEFAULT_PENALTY_FACTOR,
    uniform_swap_prob: float = DEFAULT_UNIFORM_SWAP_PROB,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    include_exact_reference: bool = True,
) -> KnapsackGAResult:
    """Solve the 0/1 Knapsack Problem using a Genetic Algorithm.

    Evolves a population of binary chromosomes over ``max_generations``
    generations in ``O(Generations * PopSize * Items)`` time.

    Args:
        items: Sequence of ``(weight, value)`` tuples, dicts, or ``KnapsackItem``.
        capacity: Maximum knapsack weight capacity (``>= 0``).
        population_size: Number of chromosomes per generation (``>= 2``).
        mutation_rate: Bit-flip probability per gene in ``[0.0, 1.0]``.
        crossover_rate: Probability of crossing over each parent pair.
        elitism_count: Top individuals copied directly into the next generation.
        tournament_size: Contender count for tournament selection.
        max_generations: Number of evolutionary generations to evolve (``>= 1``).
        selection_strategy: Parent selection operator.
        crossover_method: Crossover operator (``SINGLE_POINT``, ``TWO_POINT``,
            or ``UNIFORM``).
        penalty_strategy: Penalty mode for overweight chromosomes.
        penalty_factor: Multiplier for ``LINEAR`` and ``QUADRATIC`` penalties.
        uniform_swap_prob: Gene-swap probability when using Uniform Crossover.
        seed: Optional random seed for deterministic reproduction.
        include_exact_reference: Compute exact optimal value when feasible.

    Returns:
        ``KnapsackGAResult`` containing the best chromosome, total value/weight,
        telemetry, and generation-by-generation evolution history.
    """
    start_time = time.perf_counter()

    normalized_items = normalize_items(items)
    num_items = len(normalized_items)
    cap = _validate_non_negative_float(capacity, "capacity")
    pop_size = _validate_positive_int(population_size, "population_size", minimum=2)
    mut_rate = _validate_probability(mutation_rate, "mutation_rate")
    cx_rate = _validate_probability(crossover_rate, "crossover_rate")
    elitism = _validate_positive_int(elitism_count, "elitism_count", minimum=0)
    if elitism >= pop_size:
        raise ValueError(
            f"elitism_count ({elitism}) must be less than population_size ({pop_size})"
        )
    t_size = _validate_positive_int(tournament_size, "tournament_size", minimum=1)
    max_gens = _validate_positive_int(max_generations, "max_generations", minimum=1)
    p_factor = _validate_non_negative_float(penalty_factor, "penalty_factor")
    swap_prob = _validate_probability(uniform_swap_prob, "uniform_swap_prob")

    rng = random.Random(seed)
    population = generate_initial_population(pop_size, num_items, rng)

    evaluations = evaluate_population(
        population,
        normalized_items,
        cap,
        penalty_strategy=penalty_strategy,
        penalty_factor=p_factor,
    )
    total_evaluations = len(evaluations)
    total_mutations = 0

    initial_snapshot = _snapshot_from_evaluations(0, evaluations)
    history: List[GenerationSnapshot] = [initial_snapshot]

    best_overall = max(evaluations, key=_selection_key)
    best_generation = 0
    for ev in evaluations:
        best_overall = _pick_better_overall(ev, best_overall)

    for gen in range(1, max_gens + 1):
        ranked = sorted(evaluations, key=_selection_key, reverse=True)
        next_population: List[List[int]] = [
            list(ranked[idx].chromosome) for idx in range(elitism)
        ]

        fitnesses = [ev.fitness for ev in evaluations]
        while len(next_population) < pop_size:
            parent1 = select_parent(
                population,
                fitnesses,
                rng,
                strategy=selection_strategy,
                tournament_size=t_size,
            )
            parent2 = select_parent(
                population,
                fitnesses,
                rng,
                strategy=selection_strategy,
                tournament_size=t_size,
            )
            child1, child2 = apply_crossover(
                parent1,
                parent2,
                rng,
                method=crossover_method,
                crossover_rate=cx_rate,
                uniform_swap_prob=swap_prob,
            )
            mutated1, m1 = mutate_chromosome(child1, mut_rate, rng)
            total_mutations += m1
            next_population.append(mutated1)

            if len(next_population) < pop_size:
                mutated2, m2 = mutate_chromosome(child2, mut_rate, rng)
                total_mutations += m2
                next_population.append(mutated2)

        population = next_population
        evaluations = evaluate_population(
            population,
            normalized_items,
            cap,
            penalty_strategy=penalty_strategy,
            penalty_factor=p_factor,
        )
        total_evaluations += len(evaluations)

        snap = _snapshot_from_evaluations(gen, evaluations)
        history.append(snap)

        for ev in evaluations:
            improved = _pick_better_overall(ev, best_overall)
            if improved is not best_overall and (
                improved.total_value != best_overall.total_value
                or improved.is_feasible != best_overall.is_feasible
                or improved.total_weight < best_overall.total_weight
            ):
                best_overall = improved
                best_generation = gen

    optimal_value: Optional[float] = None
    if include_exact_reference:
        try:
            _, optimal_value, _ = solve_knapsack_exact(normalized_items, cap)
        except ValueError:
            optimal_value = None

    elapsed = time.perf_counter() - start_time

    return KnapsackGAResult(
        items=normalized_items,
        capacity=cap,
        population_size=pop_size,
        mutation_rate=mut_rate,
        crossover_rate=cx_rate,
        elitism_count=elitism,
        tournament_size=t_size,
        max_generations=max_gens,
        selection_strategy=selection_strategy,
        crossover_method=crossover_method,
        penalty_strategy=penalty_strategy,
        penalty_factor=p_factor,
        seed=seed,
        best_chromosome=best_overall.chromosome,
        best_binary_string=chromosome_to_binary_string(best_overall.chromosome),
        best_value=best_overall.total_value,
        best_weight=best_overall.total_weight,
        best_fitness=best_overall.fitness,
        is_feasible=best_overall.is_feasible,
        best_generation=best_generation,
        initial_best_chromosome=initial_snapshot.best_chromosome,
        initial_best_value=initial_snapshot.best_value,
        initial_best_weight=initial_snapshot.best_weight,
        optimal_value=optimal_value,
        total_evaluations=total_evaluations,
        total_mutations=total_mutations,
        history=tuple(history),
        elapsed_seconds=elapsed,
    )


def compare_crossover_methods(
    items: Sequence[ItemLike] = BENCHMARK_ITEMS,
    capacity: float = BENCHMARK_CAPACITY,
    population_size: int = 60,
    mutation_rate: float = 0.03,
    max_generations: int = 80,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> Dict[CrossoverMethod, KnapsackGAResult]:
    """Optional Challenge: Compare Single-Point, Two-Point, and Uniform Crossover."""
    return {
        method: run_knapsack_ga(
            items=items,
            capacity=capacity,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            crossover_method=method,
            seed=seed,
        )
        for method in CrossoverMethod
    }


def compare_penalty_strategies(
    items: Sequence[ItemLike] = BENCHMARK_ITEMS,
    capacity: float = BENCHMARK_CAPACITY,
    population_size: int = 60,
    mutation_rate: float = 0.03,
    max_generations: int = 80,
    penalty_factor: float = DEFAULT_PENALTY_FACTOR,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> Dict[PenaltyStrategy, KnapsackGAResult]:
    """Compare Zero, Linear, and Quadratic penalty functions on constrained knapsacks."""
    return {
        strategy: run_knapsack_ga(
            items=items,
            capacity=capacity,
            population_size=population_size,
            mutation_rate=mutation_rate,
            max_generations=max_generations,
            penalty_strategy=strategy,
            penalty_factor=penalty_factor,
            seed=seed,
        )
        for strategy in PenaltyStrategy
    }


def format_sample_output(result: KnapsackGAResult) -> str:
    """Format the concise syllabus output string for Question 46."""
    bits = list(result.best_chromosome)
    return (
        f"Best: {bits} Value: {_format_num(result.best_value)}, "
        f"Weight: {_format_num(result.best_weight)}"
    )


def format_evolution_trace(
    result: KnapsackGAResult, max_rows: Optional[int] = None
) -> str:
    """Format the per-generation evolution trace for a GA Knapsack run."""
    lines = [
        "======================================================================",
        f"KNAPSACK GA EVOLUTION TRACE (Capacity={_format_num(result.capacity)}, "
        f"Crossover={result.crossover_method.value})",
        "======================================================================",
        f"{'Gen':>5}  {'Best Bits':<14}  {'Value':>7}  {'Weight':>7}  "
        f"{'Feasible':<8}  {'MeanFit':>8}  {'Diversity':>9}",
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

    for snap in snapshots:
        bits = chromosome_to_binary_string(snap.best_chromosome)
        if len(bits) > 14:
            bits = bits[:11] + "..."
        div_str = f"{snap.diversity_ratio * 100:>5.1f}%"
        lines.append(
            f"{snap.generation:>5}  {bits:<14}  "
            f"{_format_num(snap.best_value):>7}  "
            f"{_format_num(snap.best_weight):>7}  "
            f"{str(snap.best_feasible):<8}  "
            f"{snap.mean_fitness:>8.2f}  {div_str:>9}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_knapsack_summary(result: KnapsackGAResult) -> str:
    """Format a comprehensive summary report for a GA 0/1 Knapsack run."""
    selected = result.selected_indices()
    selected_desc = (
        ", ".join(
            f"{result.items[idx].name}(w={_format_num(result.items[idx].weight)},"
            f"v={_format_num(result.items[idx].value)})"
            for idx in selected
        )
        or "None"
    )
    opt_line = (
        f"Exact Optimal      : {_format_num(result.optimal_value)}"
        if result.optimal_value is not None
        else "Exact Optimal      : N/A"
    )
    lines = [
        "======================================================================",
        "GENETIC ALGORITHM - 0/1 KNAPSACK PROBLEM (QUESTION 46)",
        "======================================================================",
        f"Items Count        : {len(result.items)}",
        f"Knapsack Capacity  : {_format_num(result.capacity)}",
        f"Population Size    : {result.population_size}",
        f"Max Generations    : {result.max_generations}",
        f"Mutation Rate      : {result.mutation_rate}",
        f"Crossover          : {result.crossover_method.value} (rate={result.crossover_rate})",
        f"Selection          : {result.selection_strategy.value} "
        f"(elitism={result.elitism_count}, k={result.tournament_size})",
        f"Penalty Strategy   : {result.penalty_strategy.value} "
        f"(factor={result.penalty_factor})",
        f"Random Seed        : {result.seed}",
        "----------------------------------------------------------------------",
        f"Initial Best       : {list(result.initial_best_chromosome)} "
        f"(Value={_format_num(result.initial_best_value)}, "
        f"Weight={_format_num(result.initial_best_weight)})",
        f"Best Chromosome    : {list(result.best_chromosome)} "
        f"(binary={result.best_binary_string!r})",
        f"Best Value / Weight: {_format_num(result.best_value)} / "
        f"{_format_num(result.best_weight)} (feasible={result.is_feasible})",
        f"First Best Gen     : {result.best_generation}",
        opt_line,
        f"Selected Items     : {selected_desc}",
        f"Total Evaluations  : {result.total_evaluations}",
        f"Total Mutations    : {result.total_mutations}",
        f"Elapsed Time       : {result.elapsed_seconds * 1000:.2f} ms",
        "----------------------------------------------------------------------",
        f"Sample Output      : {format_sample_output(result)}",
        "======================================================================",
    ]
    return "\n".join(lines)


def format_crossover_comparison_table(
    results: Dict[CrossoverMethod, KnapsackGAResult]
) -> str:
    """Format a comparison table across Single-Point, Two-Point, and Uniform Crossover."""
    lines = [
        "======================================================================",
        "CROSSOVER OPERATOR COMPARISON (SINGLE-POINT VS TWO-POINT VS UNIFORM)",
        "======================================================================",
        f"{'Crossover':<14}  {'Best Value':>10}  {'Weight':>7}  {'Feasible':<8}  "
        f"{'Best Gen':>8}  {'Optimal':>8}",
        "----------------------------------------------------------------------",
    ]
    for method, res in results.items():
        opt_str = (
            _format_num(res.optimal_value) if res.optimal_value is not None else "-"
        )
        lines.append(
            f"{method.value:<14}  {_format_num(res.best_value):>10}  "
            f"{_format_num(res.best_weight):>7}  {str(res.is_feasible):<8}  "
            f"{res.best_generation:>8}  {opt_str:>8}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_penalty_comparison_table(
    results: Dict[PenaltyStrategy, KnapsackGAResult]
) -> str:
    """Format a comparison table across Zero, Linear, and Quadratic penalties."""
    lines = [
        "======================================================================",
        "PENALTY FUNCTION COMPARISON (CONSTRAINED OPTIMIZATION)",
        "======================================================================",
        f"{'Penalty':<12}  {'Best Value':>10}  {'Weight':>7}  {'Feasible':<8}  "
        f"{'Best Gen':>8}  {'Final Feasible%':>15}",
        "----------------------------------------------------------------------",
    ]
    for strategy, res in results.items():
        feas_pct = (res.history[-1].feasible_count / res.population_size) * 100.0
        lines.append(
            f"{strategy.value:<12}  {_format_num(res.best_value):>10}  "
            f"{_format_num(res.best_weight):>7}  {str(res.is_feasible):<8}  "
            f"{res.best_generation:>8}  {feas_pct:>14.1f}%"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def plot_knapsack_evolution(
    result: KnapsackGAResult,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot fitness convergence and feasible population ratio across generations."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gens = [snap.generation for snap in result.history]
    best_fits = [snap.best_fitness for snap in result.history]
    mean_fits = [snap.mean_fitness for snap in result.history]
    feasible_pct = [
        (snap.feasible_count / result.population_size) * 100.0
        for snap in result.history
    ]

    fig, (ax_fit, ax_feas) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax_fit.plot(gens, best_fits, color="darkgreen", lw=2.2, label="Best Fitness")
    ax_fit.plot(
        gens, mean_fits, color="steelblue", lw=1.6, ls="--", label="Mean Fitness"
    )
    if result.optimal_value is not None:
        ax_fit.axhline(
            result.optimal_value,
            color="crimson",
            ls=":",
            lw=1.4,
            label=f"Exact Optimum ({_format_num(result.optimal_value)})",
        )
    ax_fit.set_title(
        f"Knapsack GA Convergence ({result.crossover_method.value}, "
        f"Penalty={result.penalty_strategy.value})"
    )
    ax_fit.set_xlabel("Generation")
    ax_fit.set_ylabel("Fitness (Value)")
    ax_fit.grid(True, linestyle="--", alpha=0.35)
    ax_fit.legend(loc="lower right")

    ax_feas.plot(
        gens,
        feasible_pct,
        color="darkorange",
        lw=2.0,
        label="Feasible Chromosomes (%)",
    )
    ax_feas.set_title(
        f"Feasible Population Ratio (Cap={_format_num(result.capacity)}, "
        f"Pop={result.population_size})"
    )
    ax_feas.set_xlabel("Generation")
    ax_feas.set_ylabel("Feasible Individuals (%)")
    ax_feas.set_ylim(0, 105)
    ax_feas.grid(True, linestyle="--", alpha=0.35)
    ax_feas.legend(loc="best")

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
    """Return structured theoretical foundations for Question 46."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: GENETIC ALGORITHM - 0/1 KNAPSACK PROBLEM",
            "======================================================================",
            "1. Binary Chromosome Encoding:",
            "   For N items, each candidate subset is encoded as a binary vector",
            "   x in {0, 1}^N where x_i = 1 includes item i and x_i = 0 omits it.",
            "   The search space has 2^N states, making brute force exponential,",
            "   while GA explores combinations in O(Generations * PopSize * Items).",
            "",
            "2. Constrained Optimization & Penalty Functions:",
            "   0/1 Knapsack maximizes sum(v_i * x_i) subject to sum(w_i * x_i) <= C.",
            "   - Death Penalty (Zero): f(x) = value if weight <= C else 0.",
            "     Simple and strict, though heavily constrained instances can lose",
            "     gradient when many random offspring violate capacity.",
            "   - Soft Penalty (Linear / Quadratic): f(x) = max(0, value - alpha * excess^k).",
            "     Preserves relative ranking among slightly overweight chromosomes.",
            "",
            "3. Single-Point vs. Uniform Crossover:",
            "   - Single-Point splits chromosomes at one cut index, keeping adjacent",
            "     genes linked (positional bias).",
            "   - Uniform Crossover decides each bit independently with p = 0.5,",
            "     eliminating positional linkage bias since item order is arbitrary.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 46."""
    return [
        {
            "question": "How do penalty functions handle infeasible solutions in Genetic Algorithms?",
            "answer": (
                "Because crossover and mutation can generate offspring whose total "
                "weight exceeds capacity C, GAs transform the constrained problem "
                "into an unconstrained fitness maximization via penalty functions. "
                "A death penalty assigns fitness 0 to any invalid chromosome, while "
                "graded (linear or quadratic) penalties subtract a term proportional "
                "to the constraint violation so near-feasible solutions still guide search."
            ),
        },
        {
            "question": "What gene encoding strategy is used for the 0/1 Knapsack Problem and why?",
            "answer": (
                "A direct fixed-length binary array/string of length N (one bit per "
                "item) is used: gene i = 1 means item i is packed, and 0 means it is "
                "left out. Binary encoding maps naturally to bit-flip mutation and "
                "binary crossover without needing permutation-repair operators like PMX."
            ),
        },
        {
            "question": "Why can Uniform Crossover outperform Single-Point Crossover on Knapsack?",
            "answer": (
                "In 0/1 Knapsack, the ordering of items in the list has no inherent "
                "meaning. Single-point crossover preserves contiguous blocks of adjacent "
                "indices (positional linkage bias), whereas uniform crossover swaps each "
                "gene independently with probability 0.5, allowing any subset of item "
                "decisions to recombine freely."
            ),
        },
        {
            "question": "What is the time complexity of this GA Knapsack solver?",
            "answer": (
                "Each generation evaluates PopSize chromosomes of N items, selects "
                "parents, and performs crossover and bit-flip mutation in "
                "O(PopSize * Items) time. Across G generations, total complexity is "
                "O(Generations * PopSize * Items)."
            ),
        },
    ]
