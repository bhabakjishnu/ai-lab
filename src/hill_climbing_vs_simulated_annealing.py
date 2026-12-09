"""Hill Climbing vs Simulated Annealing Performance Comparison (Question 48).

Syllabus Area: Local Search Algorithms
Difficulty: Expert
Practical Type: Comparison
Core AI Concept: Evaluation of Metaheuristics

Problem Statement:
    Optimize a highly multimodal function using both Random-Restart Hill Climbing
    (RR-HC) and Simulated Annealing (SA). Compare their success rates at finding
    the global minimum and their average error from the true global minimum across
    100 independent trials while keeping total function evaluations roughly equal
    for fairness.

Theoretical Foundations:
------------------------
1. Multimodal Landscapes & Local-Optima Traps:
   - A multimodal objective function f(x) contains numerous local minima separated
     by higher-cost energy barriers.
   - The default benchmark is the N-dimensional Ackley function (default d = 2 on
     [-5.0, 5.0]^2):
         f(x) = -20 * exp(-0.2 * sqrt(mean(x_i^2)))
                - exp(mean(cos(2 * pi * x_i))) + e + 20
     which features ~100 local minima traps surrounding a narrow global minimum
     funnel at x* = (0, ..., 0) with f(x*) = 0.0.

2. Random-Restart Hill Climbing (RR-HC):
   - Performs greedy steepest-descent local search from a random start state
     until reaching a local minimum (no improving neighbor), then restarts from
     a new uniform random coordinate until the evaluation budget is spent.
   - Trade-off: RR-HC has zero memory across restarts; every restart must pay
     evaluations to climb/descend its local basin and can only discover the
     global minimum if a random seed lands inside the global attraction basin.

3. Simulated Annealing (SA):
   - Maintains a single trajectory that probabilistically accepts uphill
     (worse) moves according to the Metropolis criterion:
         P(accept) = 1                     if delta_E <= 0
         P(accept) = exp(-delta_E / T)     if delta_E > 0
     where delta_E = f(x_next) - f(x_current) for minimization.
   - At high temperature T, SA glides over local cosine ridges to locate the
     macroscopic global funnel; as T cools toward 0, SA transitions from global
     exploration to local exploitation inside the global minimum basin.

4. Fair Evaluation Budget Constraint:
   - Comparing algorithms by iteration count or wall-clock time alone is biased
     because RR-HC evaluates 2*d neighbors per hill-climbing step whereas SA
     evaluates 1 neighbor per iteration.
   - Enforcing an identical maximum objective-evaluation budget B per trial
     ensures total function evaluations remain equal (ratio ~ 1.00).

Complexity:
    Time Complexity: O(Trials * EvalBudget * d) where d is problem dimension.
    Space Complexity: O(Trials) for aggregated trial metrics, or
    O(EvalBudget * d) when retaining per-evaluation trajectories for plotting.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


Vector = Tuple[float, ...]
Bounds = Tuple[float, float]
ObjectiveFunction = Callable[[Sequence[float]], float]


class BenchmarkFunction(str, Enum):
    """Supported multimodal minimization benchmarks."""

    ACKLEY = "ackley"
    RASTRIGIN = "rastrigin"
    GRIEWANK = "griewank"
    MULTIMODAL_1D = "multimodal_1d"


class CoolingSchedule(str, Enum):
    """Supported temperature-decay schedules for Simulated Annealing."""

    GEOMETRIC = "geometric"
    LINEAR = "linear"
    LOGARITHMIC = "logarithmic"


DEFAULT_BENCHMARK: BenchmarkFunction = BenchmarkFunction.ACKLEY
DEFAULT_DIMENSION: int = 2
DEFAULT_NUM_TRIALS: int = 100
DEFAULT_EVAL_BUDGET: int = 1_500
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_HC_STEP_SIZE: float = 0.05
DEFAULT_HC_INCLUDE_DIAGONALS: bool = False
DEFAULT_SA_INITIAL_TEMP: float = 5.0
DEFAULT_SA_ALPHA: float = 0.994
DEFAULT_SA_MIN_TEMP: float = 1e-8
DEFAULT_SA_STEP_SIZE: float = 1.0
DEFAULT_SA_MIN_STEP_RATIO: float = 0.01
DEFAULT_SUCCESS_TOLERANCE: float = 0.1
DEFAULT_COOLING_SCHEDULE: CoolingSchedule = CoolingSchedule.GEOMETRIC
DEFAULT_CSV_PATH: Path = Path("data/processed/hill_climbing_vs_simulated_annealing_trials.csv")
SAMPLE_OUTPUT_FORMAT: str = "RR-HC Avg Error: 0.5. SA Avg Error: 0.02. SA wins."


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata and mathematical definition for a multimodal benchmark function.

    Attributes:
        benchmark: Enum identifier of the benchmark.
        name: Human-readable display name.
        dimension: Number of continuous decision variables.
        bounds: Inclusive domain ``(low, high)`` applied to every coordinate.
        global_min_x: True global minimum coordinate vector.
        global_min_fx: True global minimum objective value.
        formula: Human-readable mathematical expression.
        default_hc_step_size: Recommended finite-difference step for RR-HC.
        default_sa_initial_temp: Recommended initial temperature ``T_0`` for SA.
        default_sa_alpha: Recommended geometric cooling factor for SA.
        default_sa_step_size: Recommended initial Gaussian proposal scale for SA.
        default_success_tolerance: Default error threshold counting as global hit.
        fn: Callable objective function accepting a sequence of floats.
    """

    benchmark: BenchmarkFunction
    name: str
    dimension: int
    bounds: Bounds
    global_min_x: Vector
    global_min_fx: float
    formula: str
    default_hc_step_size: float
    default_sa_initial_temp: float
    default_sa_alpha: float
    default_sa_step_size: float
    default_success_tolerance: float
    fn: ObjectiveFunction

    def evaluate(self, x: Sequence[float]) -> float:
        """Evaluate the benchmark function at coordinate vector ``x``."""
        return float(self.fn(x))


@dataclass(frozen=True)
class RRHCTrialResult:
    """Outcome of a single Random-Restart Hill Climbing optimization trial."""

    trial_index: int
    best_x: Vector
    best_fx: float
    error: float
    evaluations: int
    restarts_used: int
    steps_taken: int
    success: bool
    elapsed_seconds: float
    trajectory: Tuple[Tuple[Vector, float], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "trial_index": self.trial_index,
            "best_x": list(self.best_x),
            "best_fx": self.best_fx,
            "error": self.error,
            "evaluations": self.evaluations,
            "restarts_used": self.restarts_used,
            "steps_taken": self.steps_taken,
            "success": self.success,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True)
class SATrialResult:
    """Outcome of a single Simulated Annealing optimization trial."""

    trial_index: int
    best_x: Vector
    best_fx: float
    final_x: Vector
    final_fx: float
    error: float
    evaluations: int
    accepted_moves: int
    worse_moves_considered: int
    worse_moves_accepted: int
    final_temp: float
    success: bool
    elapsed_seconds: float
    trajectory: Tuple[Tuple[Vector, float], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "trial_index": self.trial_index,
            "best_x": list(self.best_x),
            "best_fx": self.best_fx,
            "final_x": list(self.final_x),
            "final_fx": self.final_fx,
            "error": self.error,
            "evaluations": self.evaluations,
            "accepted_moves": self.accepted_moves,
            "worse_moves_considered": self.worse_moves_considered,
            "worse_moves_accepted": self.worse_moves_accepted,
            "final_temp": self.final_temp,
            "success": self.success,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True)
class TrialComparisonRecord:
    """Paired outcome comparing RR-HC and SA for one experimental trial."""

    trial_index: int
    rr_hc: RRHCTrialResult
    sa: SATrialResult
    winner: str

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "trial_index": self.trial_index,
            "winner": self.winner,
            "rr_hc": self.rr_hc.to_dict(),
            "sa": self.sa.to_dict(),
        }


@dataclass(frozen=True)
class AlgorithmStats:
    """Aggregated accuracy and evaluation statistics across ``N`` trials."""

    algorithm_name: str
    trials: int
    mean_error: float
    std_error: float
    median_error: float
    min_error: float
    max_error: float
    q1_error: float
    q3_error: float
    success_count: int
    success_rate: float
    mean_evaluations: float
    min_evaluations: int
    max_evaluations: int
    total_evaluations: int
    mean_best_fx: float

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "algorithm_name": self.algorithm_name,
            "trials": self.trials,
            "mean_error": self.mean_error,
            "std_error": self.std_error,
            "median_error": self.median_error,
            "min_error": self.min_error,
            "max_error": self.max_error,
            "q1_error": self.q1_error,
            "q3_error": self.q3_error,
            "success_count": self.success_count,
            "success_rate": self.success_rate,
            "mean_evaluations": self.mean_evaluations,
            "min_evaluations": self.min_evaluations,
            "max_evaluations": self.max_evaluations,
            "total_evaluations": self.total_evaluations,
            "mean_best_fx": self.mean_best_fx,
        }


@dataclass(frozen=True)
class ComparisonExperimentResult:
    """Full statistical comparison between RR-HC and SA across ``N`` trials."""

    benchmark: BenchmarkFunction
    benchmark_name: str
    dimension: int
    bounds: Bounds
    true_global_min_x: Vector
    true_global_min_fx: float
    num_trials: int
    eval_budget: int
    success_tolerance: float
    cooling_schedule: CoolingSchedule
    hc_step_size: float
    hc_include_diagonals: bool
    sa_initial_temp: float
    sa_alpha: float
    sa_min_temp: float
    sa_step_size: float
    seed: Optional[int]
    rr_hc_stats: AlgorithmStats
    sa_stats: AlgorithmStats
    mean_rr_hc_restarts: float
    mean_sa_worse_accepted: float
    eval_ratio: float
    eval_fairness_diff_pct: float
    sa_trial_wins: int
    rr_hc_trial_wins: int
    trial_ties: int
    winner: str
    trials: List[TrialComparisonRecord]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dictionary (excluding raw trajectories)."""
        return {
            "benchmark": self.benchmark.value,
            "benchmark_name": self.benchmark_name,
            "dimension": self.dimension,
            "bounds": list(self.bounds),
            "true_global_min_x": list(self.true_global_min_x),
            "true_global_min_fx": self.true_global_min_fx,
            "num_trials": self.num_trials,
            "eval_budget": self.eval_budget,
            "success_tolerance": self.success_tolerance,
            "cooling_schedule": self.cooling_schedule.value,
            "hc_step_size": self.hc_step_size,
            "hc_include_diagonals": self.hc_include_diagonals,
            "sa_initial_temp": self.sa_initial_temp,
            "sa_alpha": self.sa_alpha,
            "sa_min_temp": self.sa_min_temp,
            "sa_step_size": self.sa_step_size,
            "seed": self.seed,
            "rr_hc_stats": self.rr_hc_stats.to_dict(),
            "sa_stats": self.sa_stats.to_dict(),
            "mean_rr_hc_restarts": self.mean_rr_hc_restarts,
            "mean_sa_worse_accepted": self.mean_sa_worse_accepted,
            "eval_ratio": self.eval_ratio,
            "eval_fairness_diff_pct": self.eval_fairness_diff_pct,
            "sa_trial_wins": self.sa_trial_wins,
            "rr_hc_trial_wins": self.rr_hc_trial_wins,
            "trial_ties": self.trial_ties,
            "winner": self.winner,
            "formatted_output": format_sample_output(self),
            "elapsed_seconds": self.elapsed_seconds,
            "trials": [record.to_dict() for record in self.trials],
        }


@dataclass(frozen=True)
class SATuningEntry:
    """Result of one SA hyperparameter configuration in a tuning sweep."""

    initial_temp: float
    alpha: float
    sa_step_size: float
    cooling_schedule: CoolingSchedule
    sa_mean_error: float
    sa_success_rate: float
    rr_hc_mean_error: float
    rr_hc_success_rate: float
    mean_sa_worse_accepted: float
    winner: str

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "initial_temp": self.initial_temp,
            "alpha": self.alpha,
            "sa_step_size": self.sa_step_size,
            "cooling_schedule": self.cooling_schedule.value,
            "sa_mean_error": self.sa_mean_error,
            "sa_success_rate": self.sa_success_rate,
            "rr_hc_mean_error": self.rr_hc_mean_error,
            "rr_hc_success_rate": self.rr_hc_success_rate,
            "mean_sa_worse_accepted": self.mean_sa_worse_accepted,
            "winner": self.winner,
        }


# ============================================================================
# Multimodal Benchmark Functions
# ============================================================================


def ackley_function(x: Sequence[float]) -> float:
    """Evaluate the N-dimensional Ackley multimodal benchmark function.

    Global minimum is ``f(0, ..., 0) = 0.0``.
    """
    n = len(x)
    if n == 0:
        raise ValueError("Input vector must have at least 1 dimension.")
    sum_sq = sum(val * val for val in x) / n
    sum_cos = sum(math.cos(2.0 * math.pi * val) for val in x) / n
    return (
        -20.0 * math.exp(-0.2 * math.sqrt(sum_sq))
        - math.exp(sum_cos)
        + math.e
        + 20.0
    )


def rastrigin_function(x: Sequence[float]) -> float:
    """Evaluate the N-dimensional Rastrigin multimodal benchmark function.

    Global minimum is ``f(0, ..., 0) = 0.0``.
    """
    n = len(x)
    if n == 0:
        raise ValueError("Input vector must have at least 1 dimension.")
    return 10.0 * n + sum(
        val * val - 10.0 * math.cos(2.0 * math.pi * val) for val in x
    )


def griewank_function(x: Sequence[float]) -> float:
    """Evaluate the N-dimensional Griewank multimodal benchmark function.

    Global minimum is ``f(0, ..., 0) = 0.0``.
    """
    n = len(x)
    if n == 0:
        raise ValueError("Input vector must have at least 1 dimension.")
    sum_sq = sum(val * val for val in x) / 4000.0
    prod_cos = 1.0
    for idx, val in enumerate(x, start=1):
        prod_cos *= math.cos(val / math.sqrt(idx))
    return sum_sq - prod_cos + 1.0


def multimodal_1d_funnel_function(x: Sequence[float]) -> float:
    """Evaluate a 1D highly multimodal funnel function with global min 0 at x=0.

    Formula:
        f(x) = 0.02 * x^2 + 0.5 * (1 - cos(2 * pi * x))
    """
    if len(x) != 1:
        raise ValueError(f"multimodal_1d expects 1D input, got {len(x)}D.")
    val = x[0]
    return 0.02 * val * val + 0.5 * (1.0 - math.cos(2.0 * math.pi * val))


def get_benchmark_spec(
    benchmark: BenchmarkFunction | str = DEFAULT_BENCHMARK,
    dimension: int = DEFAULT_DIMENSION,
) -> BenchmarkSpec:
    """Return the ``BenchmarkSpec`` for a supported multimodal function.

    Args:
        benchmark: Benchmark enum or string identifier.
        dimension: Number of dimensions (must be 1 for ``multimodal_1d``, >= 1 otherwise).

    Returns:
        Configured ``BenchmarkSpec`` instance.
    """
    resolved = (
        benchmark
        if isinstance(benchmark, BenchmarkFunction)
        else BenchmarkFunction(str(benchmark).strip().lower())
    )
    if dimension < 1:
        raise ValueError(f"dimension must be >= 1, got {dimension}.")

    if resolved == BenchmarkFunction.ACKLEY:
        return BenchmarkSpec(
            benchmark=resolved,
            name=f"Ackley ({dimension}D)",
            dimension=dimension,
            bounds=(-5.0, 5.0),
            global_min_x=tuple(0.0 for _ in range(dimension)),
            global_min_fx=0.0,
            formula=(
                "f(x) = -20*exp(-0.2*sqrt(mean(x_i^2))) - exp(mean(cos(2*pi*x_i))) + e + 20"
            ),
            default_hc_step_size=0.05,
            default_sa_initial_temp=5.0,
            default_sa_alpha=0.994,
            default_sa_step_size=1.0,
            default_success_tolerance=0.1,
            fn=ackley_function,
        )
    if resolved == BenchmarkFunction.RASTRIGIN:
        return BenchmarkSpec(
            benchmark=resolved,
            name=f"Rastrigin ({dimension}D)",
            dimension=dimension,
            bounds=(-5.12, 5.12),
            global_min_x=tuple(0.0 for _ in range(dimension)),
            global_min_fx=0.0,
            formula="f(x) = 10*d + sum(x_i^2 - 10*cos(2*pi*x_i))",
            default_hc_step_size=0.05,
            default_sa_initial_temp=10.0,
            default_sa_alpha=0.995,
            default_sa_step_size=0.8,
            default_success_tolerance=0.25,
            fn=rastrigin_function,
        )
    if resolved == BenchmarkFunction.GRIEWANK:
        return BenchmarkSpec(
            benchmark=resolved,
            name=f"Griewank ({dimension}D)",
            dimension=dimension,
            bounds=(-10.0, 10.0),
            global_min_x=tuple(0.0 for _ in range(dimension)),
            global_min_fx=0.0,
            formula="f(x) = sum(x_i^2)/4000 - prod(cos(x_i/sqrt(i))) + 1",
            default_hc_step_size=0.1,
            default_sa_initial_temp=1.0,
            default_sa_alpha=0.994,
            default_sa_step_size=2.0,
            default_success_tolerance=0.05,
            fn=griewank_function,
        )
    if resolved == BenchmarkFunction.MULTIMODAL_1D:
        if dimension != 1:
            raise ValueError(
                f"Benchmark 'multimodal_1d' requires dimension=1, got {dimension}."
            )
        return BenchmarkSpec(
            benchmark=resolved,
            name="Multimodal 1D Funnel",
            dimension=1,
            bounds=(-10.0, 10.0),
            global_min_x=(0.0,),
            global_min_fx=0.0,
            formula="f(x) = 0.02*x^2 + 0.5*(1 - cos(2*pi*x))",
            default_hc_step_size=0.02,
            default_sa_initial_temp=2.0,
            default_sa_alpha=0.99,
            default_sa_step_size=1.5,
            default_success_tolerance=0.05,
            fn=multimodal_1d_funnel_function,
        )
    raise ValueError(f"Unsupported benchmark: {benchmark}")


# ============================================================================
# Helper Functions
# ============================================================================


def _clamp_coordinate(value: float, bounds: Bounds) -> float:
    """Clamp a single coordinate to the inclusive ``[low, high]`` bounds."""
    low, high = bounds
    return min(high, max(low, value))


def _clamp_vector(vec: Sequence[float], bounds: Bounds) -> Vector:
    """Clamp every coordinate of ``vec`` to ``bounds``."""
    return tuple(_clamp_coordinate(v, bounds) for v in vec)


def _generate_hc_directions(dimension: int, include_diagonals: bool) -> List[Vector]:
    """Generate unit-step neighbor direction vectors for Hill Climbing."""
    directions: List[Vector] = []
    for axis in range(dimension):
        for sign in (-1.0, 1.0):
            vec = [0.0] * dimension
            vec[axis] = sign
            directions.append(tuple(vec))

    if include_diagonals and dimension == 2:
        for dx in (-1.0, 1.0):
            for dy in (-1.0, 1.0):
                directions.append((dx, dy))
    return directions


def _sample_uniform_vector(
    rng: random.Random,
    dimension: int,
    bounds: Bounds,
) -> Vector:
    """Sample a coordinate vector uniformly inside ``[low, high]^dimension``."""
    low, high = bounds
    return tuple(rng.uniform(low, high) for _ in range(dimension))


def _advance_temperature(
    schedule: CoolingSchedule,
    initial_temp: float,
    current_temp: float,
    alpha: float,
    iteration: int,
    max_iterations: int,
) -> float:
    """Compute the next temperature according to the selected cooling schedule."""
    if schedule == CoolingSchedule.GEOMETRIC:
        return current_temp * alpha
    if schedule == CoolingSchedule.LINEAR:
        fraction = min(1.0, iteration / max(1, max_iterations))
        return max(0.0, initial_temp * (1.0 - fraction))
    if schedule == CoolingSchedule.LOGARITHMIC:
        return initial_temp / math.log(iteration + math.e)
    raise ValueError(f"Unsupported cooling schedule: {schedule}")


def _metropolis_acceptance_probability(delta_e: float, temperature: float) -> float:
    """Compute Metropolis acceptance probability for minimization (``delta_E = new - old``)."""
    if delta_e <= 0.0:
        return 1.0
    if temperature <= 0.0:
        return 0.0
    exponent = -delta_e / temperature
    if exponent < -745.0:
        return 0.0
    return math.exp(exponent)


# ============================================================================
# Core Optimization Algorithms (Budget-Matched)
# ============================================================================


def run_random_restart_hill_climbing(
    spec: BenchmarkSpec,
    *,
    eval_budget: int = DEFAULT_EVAL_BUDGET,
    step_size: Optional[float] = None,
    include_diagonals: bool = DEFAULT_HC_INCLUDE_DIAGONALS,
    max_restarts: Optional[int] = None,
    success_tolerance: Optional[float] = None,
    trial_index: int = 1,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
    record_trajectory: bool = False,
) -> RRHCTrialResult:
    """Minimize ``spec`` using Random-Restart Hill Climbing under an evaluation budget.

    Each restart samples a uniform random start state in ``spec.bounds`` and
    performs greedy steepest-descent local search over axis-aligned neighbors
    ``x +- step_size * e_i`` until reaching a local minimum (no improving
    neighbor) or exhausting ``eval_budget``. Whenever a local minimum is reached
    with remaining budget, a fresh random restart begins immediately so total
    function evaluations remain aligned with Simulated Annealing.

    Args:
        spec: Multimodal benchmark specification.
        eval_budget: Maximum objective function evaluations allowed for the trial.
        step_size: Fixed local neighborhood step size (defaults to ``spec.default_hc_step_size``).
        include_diagonals: Include 2D diagonal neighbors alongside cardinal axes.
        max_restarts: Optional cap on restarts; ``None`` restarts until ``eval_budget`` ends.
        success_tolerance: Error threshold below which the trial is a global-min hit.
        trial_index: 1-based trial identifier for reporting.
        seed: Optional seed used if ``rng`` is not provided.
        rng: Optional ``random.Random`` instance for deterministic sampling.
        record_trajectory: Whether to store visited ``(x, f(x))`` points for plotting.

    Returns:
        ``RRHCTrialResult`` summarizing accuracy, evaluations, and restarts.
    """
    if eval_budget < 1:
        raise ValueError(f"eval_budget must be >= 1, got {eval_budget}.")

    effective_step = (
        spec.default_hc_step_size if step_size is None else float(step_size)
    )
    if effective_step <= 0.0:
        raise ValueError(f"step_size must be positive, got {effective_step}.")

    effective_tol = (
        spec.default_success_tolerance
        if success_tolerance is None
        else float(success_tolerance)
    )
    if effective_tol < 0.0:
        raise ValueError(f"success_tolerance must be >= 0, got {effective_tol}.")

    local_rng = rng if rng is not None else random.Random(seed)
    directions = _generate_hc_directions(spec.dimension, include_diagonals)
    t_start = time.perf_counter()

    evaluations = 0
    restarts_used = 0
    steps_taken = 0
    best_x: Vector = spec.global_min_x
    best_fx = float("inf")
    trajectory: List[Tuple[Vector, float]] = []

    while evaluations < eval_budget:
        if max_restarts is not None and restarts_used >= max_restarts:
            break

        restarts_used += 1
        current_x = _sample_uniform_vector(local_rng, spec.dimension, spec.bounds)
        current_fx = spec.evaluate(current_x)
        evaluations += 1

        if record_trajectory:
            trajectory.append((current_x, current_fx))
        if current_fx < best_fx:
            best_fx = current_fx
            best_x = current_x

        # Steepest-descent climb inside the current local basin
        while evaluations < eval_budget:
            best_neighbor: Optional[Vector] = None
            best_neighbor_fx = current_fx

            for direction in directions:
                if evaluations >= eval_budget:
                    break
                candidate = _clamp_vector(
                    [
                        current_x[i] + direction[i] * effective_step
                        for i in range(spec.dimension)
                    ],
                    spec.bounds,
                )
                candidate_fx = spec.evaluate(candidate)
                evaluations += 1
                if candidate_fx < best_neighbor_fx:
                    best_neighbor_fx = candidate_fx
                    best_neighbor = candidate

            if best_neighbor is None:
                # Reached local minimum; trigger next random restart
                break

            current_x = best_neighbor
            current_fx = best_neighbor_fx
            steps_taken += 1
            if record_trajectory:
                trajectory.append((current_x, current_fx))
            if current_fx < best_fx:
                best_fx = current_fx
                best_x = current_x

    elapsed = time.perf_counter() - t_start
    error = abs(best_fx - spec.global_min_fx)
    return RRHCTrialResult(
        trial_index=trial_index,
        best_x=best_x,
        best_fx=best_fx,
        error=error,
        evaluations=evaluations,
        restarts_used=restarts_used,
        steps_taken=steps_taken,
        success=error <= effective_tol,
        elapsed_seconds=elapsed,
        trajectory=tuple(trajectory) if record_trajectory else (),
    )


def run_simulated_annealing(
    spec: BenchmarkSpec,
    *,
    eval_budget: int = DEFAULT_EVAL_BUDGET,
    initial_temp: Optional[float] = None,
    alpha: Optional[float] = None,
    min_temp: float = DEFAULT_SA_MIN_TEMP,
    step_size: Optional[float] = None,
    min_step_ratio: float = DEFAULT_SA_MIN_STEP_RATIO,
    cooling_schedule: CoolingSchedule = DEFAULT_COOLING_SCHEDULE,
    success_tolerance: Optional[float] = None,
    trial_index: int = 1,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
    record_trajectory: bool = False,
) -> SATrialResult:
    """Minimize ``spec`` using Simulated Annealing under an evaluation budget.

    Uses temperature-scaled Gaussian proposals inside ``spec.bounds`` and the
    Metropolis acceptance rule ``exp(-delta_E / T)`` for uphill moves. Runs for
    ``eval_budget`` objective evaluations (1 initial evaluation + ``eval_budget - 1``
    annealing iterations), keeping evaluations strictly matched with RR-HC.

    Args:
        spec: Multimodal benchmark specification.
        eval_budget: Maximum objective function evaluations allowed for the trial.
        initial_temp: Starting temperature ``T_0``.
        alpha: Geometric decay factor in ``(0, 1)``.
        min_temp: Lower temperature floor near zero.
        step_size: Initial Gaussian proposal standard deviation.
        min_step_ratio: Minimum fraction of ``step_size`` retained at low temperature.
        cooling_schedule: Temperature decay law (geometric, linear, logarithmic).
        success_tolerance: Error threshold below which the trial is a global-min hit.
        trial_index: 1-based trial identifier for reporting.
        seed: Optional seed used if ``rng`` is not provided.
        rng: Optional ``random.Random`` instance for deterministic sampling.
        record_trajectory: Whether to store visited ``(x, f(x))`` points for plotting.

    Returns:
        ``SATrialResult`` summarizing accuracy, evaluations, and acceptance telemetry.
    """
    if eval_budget < 1:
        raise ValueError(f"eval_budget must be >= 1, got {eval_budget}.")

    effective_t0 = (
        spec.default_sa_initial_temp if initial_temp is None else float(initial_temp)
    )
    effective_alpha = spec.default_sa_alpha if alpha is None else float(alpha)
    effective_step = spec.default_sa_step_size if step_size is None else float(step_size)
    effective_tol = (
        spec.default_success_tolerance
        if success_tolerance is None
        else float(success_tolerance)
    )

    if effective_t0 <= 0.0:
        raise ValueError(f"initial_temp must be positive, got {effective_t0}.")
    if not (0.0 < effective_alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {effective_alpha}.")
    if min_temp < 0.0:
        raise ValueError(f"min_temp must be >= 0, got {min_temp}.")
    if effective_step <= 0.0:
        raise ValueError(f"step_size must be positive, got {effective_step}.")
    if not (0.0 < min_step_ratio <= 1.0):
        raise ValueError(f"min_step_ratio must lie in (0, 1], got {min_step_ratio}.")
    if effective_tol < 0.0:
        raise ValueError(f"success_tolerance must be >= 0, got {effective_tol}.")

    local_rng = rng if rng is not None else random.Random(seed)
    t_start = time.perf_counter()

    current_x = _sample_uniform_vector(local_rng, spec.dimension, spec.bounds)
    current_fx = spec.evaluate(current_x)
    evaluations = 1

    best_x = current_x
    best_fx = current_fx
    temperature = effective_t0
    accepted_moves = 0
    worse_moves_considered = 0
    worse_moves_accepted = 0
    trajectory: List[Tuple[Vector, float]] = []
    if record_trajectory:
        trajectory.append((current_x, current_fx))

    max_iterations = max(0, eval_budget - 1)
    iteration = 0

    while evaluations < eval_budget:
        iteration += 1
        temp_ratio = max(0.0, temperature / effective_t0)
        proposal_scale = effective_step * max(min_step_ratio, math.sqrt(temp_ratio))

        candidate_x = _clamp_vector(
            [
                current_x[i] + local_rng.gauss(0.0, proposal_scale)
                for i in range(spec.dimension)
            ],
            spec.bounds,
        )
        candidate_fx = spec.evaluate(candidate_x)
        evaluations += 1

        delta_e = candidate_fx - current_fx
        is_worse = delta_e > 0.0
        if is_worse:
            worse_moves_considered += 1

        prob = _metropolis_acceptance_probability(delta_e, temperature)
        if delta_e <= 0.0 or local_rng.random() < prob:
            current_x = candidate_x
            current_fx = candidate_fx
            accepted_moves += 1
            if is_worse:
                worse_moves_accepted += 1
            if record_trajectory:
                trajectory.append((current_x, current_fx))
            if current_fx < best_fx:
                best_fx = current_fx
                best_x = current_x

        next_temp = _advance_temperature(
            cooling_schedule,
            effective_t0,
            temperature,
            effective_alpha,
            iteration,
            max_iterations,
        )
        temperature = max(min_temp, next_temp)

    elapsed = time.perf_counter() - t_start
    error = abs(best_fx - spec.global_min_fx)
    return SATrialResult(
        trial_index=trial_index,
        best_x=best_x,
        best_fx=best_fx,
        final_x=current_x,
        final_fx=current_fx,
        error=error,
        evaluations=evaluations,
        accepted_moves=accepted_moves,
        worse_moves_considered=worse_moves_considered,
        worse_moves_accepted=worse_moves_accepted,
        final_temp=temperature,
        success=error <= effective_tol,
        elapsed_seconds=elapsed,
        trajectory=tuple(trajectory) if record_trajectory else (),
    )


# ============================================================================
# Statistical Aggregation & Multi-Trial Comparison Experiment
# ============================================================================


def _compute_quartiles(sorted_values: Sequence[float]) -> Tuple[float, float]:
    """Return ``(Q1, Q3)`` quartiles using Python's ``statistics.quantiles``."""
    if len(sorted_values) < 2:
        val = sorted_values[0]
        return val, val
    q1, _, q3 = statistics.quantiles(sorted_values, n=4, method="inclusive")
    return q1, q3


def aggregate_algorithm_stats(
    algorithm_name: str,
    errors: Sequence[float],
    evaluations: Sequence[int],
    best_fxs: Sequence[float],
    successes: Sequence[bool],
) -> AlgorithmStats:
    """Compute descriptive accuracy and evaluation statistics across trials."""
    n = len(errors)
    if n == 0:
        raise ValueError("Cannot aggregate statistics over zero trials.")

    sorted_errors = sorted(errors)
    q1, q3 = _compute_quartiles(sorted_errors)
    success_count = sum(1 for flag in successes if flag)
    return AlgorithmStats(
        algorithm_name=algorithm_name,
        trials=n,
        mean_error=statistics.mean(errors),
        std_error=statistics.stdev(errors) if n > 1 else 0.0,
        median_error=statistics.median(errors),
        min_error=sorted_errors[0],
        max_error=sorted_errors[-1],
        q1_error=q1,
        q3_error=q3,
        success_count=success_count,
        success_rate=100.0 * success_count / n,
        mean_evaluations=statistics.mean(evaluations),
        min_evaluations=min(evaluations),
        max_evaluations=max(evaluations),
        total_evaluations=sum(evaluations),
        mean_best_fx=statistics.mean(best_fxs),
    )


def _determine_winner(
    rr_hc_stats: AlgorithmStats,
    sa_stats: AlgorithmStats,
    tie_epsilon: float = 1e-12,
) -> str:
    """Determine overall winner based on average error, tie-broken by success rate."""
    diff = rr_hc_stats.mean_error - sa_stats.mean_error
    if diff > tie_epsilon:
        return "SA"
    if diff < -tie_epsilon:
        return "RR-HC"
    if sa_stats.success_rate > rr_hc_stats.success_rate + tie_epsilon:
        return "SA"
    if rr_hc_stats.success_rate > sa_stats.success_rate + tie_epsilon:
        return "RR-HC"
    return "Tie"


def run_comparison_experiment(
    *,
    num_trials: int = DEFAULT_NUM_TRIALS,
    benchmark: BenchmarkFunction | str = DEFAULT_BENCHMARK,
    dimension: int = DEFAULT_DIMENSION,
    eval_budget: int = DEFAULT_EVAL_BUDGET,
    hc_step_size: Optional[float] = None,
    hc_include_diagonals: bool = DEFAULT_HC_INCLUDE_DIAGONALS,
    sa_initial_temp: Optional[float] = None,
    sa_alpha: Optional[float] = None,
    sa_min_temp: float = DEFAULT_SA_MIN_TEMP,
    sa_step_size: Optional[float] = None,
    cooling_schedule: CoolingSchedule = DEFAULT_COOLING_SCHEDULE,
    success_tolerance: Optional[float] = None,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    record_sample_trajectory: bool = True,
) -> ComparisonExperimentResult:
    """Run ``num_trials`` paired comparisons of RR-HC and SA at equal evaluation budget.

    Args:
        num_trials: Number of independent trials per algorithm (default: 100).
        benchmark: Multimodal benchmark function to minimize.
        dimension: Search space dimension (default: 2).
        eval_budget: Objective evaluation budget per trial for BOTH algorithms.
        hc_step_size: Fixed local neighborhood step size for RR-HC.
        hc_include_diagonals: Whether 2D RR-HC includes diagonal neighbors.
        sa_initial_temp: Starting temperature ``T_0`` for SA.
        sa_alpha: Geometric cooling factor for SA.
        sa_min_temp: Minimum temperature floor for SA.
        sa_step_size: Initial Gaussian perturbation scale for SA.
        cooling_schedule: SA temperature decay schedule.
        success_tolerance: Global-minimum hit error tolerance.
        seed: Master random seed (``None`` for non-deterministic runs).
        record_sample_trajectory: Record trial-1 trajectories for plotting.

    Returns:
        ``ComparisonExperimentResult`` containing aggregated statistics and per-trial data.
    """
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}.")
    if eval_budget < 2:
        raise ValueError(f"eval_budget must be >= 2 for fair comparison, got {eval_budget}.")

    spec = get_benchmark_spec(benchmark=benchmark, dimension=dimension)
    eff_hc_step = spec.default_hc_step_size if hc_step_size is None else float(hc_step_size)
    eff_sa_t0 = (
        spec.default_sa_initial_temp if sa_initial_temp is None else float(sa_initial_temp)
    )
    eff_sa_alpha = spec.default_sa_alpha if sa_alpha is None else float(sa_alpha)
    eff_sa_step = spec.default_sa_step_size if sa_step_size is None else float(sa_step_size)
    eff_tol = (
        spec.default_success_tolerance
        if success_tolerance is None
        else float(success_tolerance)
    )

    t_start = time.perf_counter()
    master_rng = random.Random(seed)
    trials: List[TrialComparisonRecord] = []

    sa_trial_wins = 0
    rr_hc_trial_wins = 0
    trial_ties = 0

    for idx in range(1, num_trials + 1):
        hc_seed = master_rng.randrange(0, 2**63)
        sa_seed = master_rng.randrange(0, 2**63)
        keep_traj = record_sample_trajectory and idx == 1

        rr_hc_res = run_random_restart_hill_climbing(
            spec,
            eval_budget=eval_budget,
            step_size=eff_hc_step,
            include_diagonals=hc_include_diagonals,
            success_tolerance=eff_tol,
            trial_index=idx,
            rng=random.Random(hc_seed),
            record_trajectory=keep_traj,
        )
        sa_res = run_simulated_annealing(
            spec,
            eval_budget=eval_budget,
            initial_temp=eff_sa_t0,
            alpha=eff_sa_alpha,
            min_temp=sa_min_temp,
            step_size=eff_sa_step,
            cooling_schedule=cooling_schedule,
            success_tolerance=eff_tol,
            trial_index=idx,
            rng=random.Random(sa_seed),
            record_trajectory=keep_traj,
        )

        if sa_res.error + 1e-12 < rr_hc_res.error:
            trial_winner = "SA"
            sa_trial_wins += 1
        elif rr_hc_res.error + 1e-12 < sa_res.error:
            trial_winner = "RR-HC"
            rr_hc_trial_wins += 1
        else:
            trial_winner = "Tie"
            trial_ties += 1

        trials.append(
            TrialComparisonRecord(
                trial_index=idx,
                rr_hc=rr_hc_res,
                sa=sa_res,
                winner=trial_winner,
            )
        )

    rr_hc_stats = aggregate_algorithm_stats(
        algorithm_name="Random-Restart Hill Climbing",
        errors=[t.rr_hc.error for t in trials],
        evaluations=[t.rr_hc.evaluations for t in trials],
        best_fxs=[t.rr_hc.best_fx for t in trials],
        successes=[t.rr_hc.success for t in trials],
    )
    sa_stats = aggregate_algorithm_stats(
        algorithm_name="Simulated Annealing",
        errors=[t.sa.error for t in trials],
        evaluations=[t.sa.evaluations for t in trials],
        best_fxs=[t.sa.best_fx for t in trials],
        successes=[t.sa.success for t in trials],
    )

    eval_ratio = (
        rr_hc_stats.mean_evaluations / sa_stats.mean_evaluations
        if sa_stats.mean_evaluations > 0
        else 1.0
    )
    eval_fairness_diff_pct = (
        100.0
        * abs(rr_hc_stats.mean_evaluations - sa_stats.mean_evaluations)
        / max(rr_hc_stats.mean_evaluations, sa_stats.mean_evaluations, 1.0)
    )

    winner = _determine_winner(rr_hc_stats, sa_stats)
    elapsed = time.perf_counter() - t_start

    return ComparisonExperimentResult(
        benchmark=spec.benchmark,
        benchmark_name=spec.name,
        dimension=spec.dimension,
        bounds=spec.bounds,
        true_global_min_x=spec.global_min_x,
        true_global_min_fx=spec.global_min_fx,
        num_trials=num_trials,
        eval_budget=eval_budget,
        success_tolerance=eff_tol,
        cooling_schedule=cooling_schedule,
        hc_step_size=eff_hc_step,
        hc_include_diagonals=hc_include_diagonals,
        sa_initial_temp=eff_sa_t0,
        sa_alpha=eff_sa_alpha,
        sa_min_temp=sa_min_temp,
        sa_step_size=eff_sa_step,
        seed=seed,
        rr_hc_stats=rr_hc_stats,
        sa_stats=sa_stats,
        mean_rr_hc_restarts=statistics.mean(t.rr_hc.restarts_used for t in trials),
        mean_sa_worse_accepted=statistics.mean(
            t.sa.worse_moves_accepted for t in trials
        ),
        eval_ratio=eval_ratio,
        eval_fairness_diff_pct=eval_fairness_diff_pct,
        sa_trial_wins=sa_trial_wins,
        rr_hc_trial_wins=rr_hc_trial_wins,
        trial_ties=trial_ties,
        winner=winner,
        trials=trials,
        elapsed_seconds=elapsed,
    )


# ============================================================================
# SA Hyperparameter Tuning Sweep (Viva Extension)
# ============================================================================


def tune_sa_hyperparameters(
    *,
    benchmark: BenchmarkFunction | str = DEFAULT_BENCHMARK,
    dimension: int = DEFAULT_DIMENSION,
    num_trials: int = 25,
    eval_budget: int = DEFAULT_EVAL_BUDGET,
    temp_grid: Iterable[float] = (1.0, 5.0, 20.0),
    alpha_grid: Iterable[float] = (0.985, 0.994, 0.998),
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> List[SATuningEntry]:
    """Evaluate SA sensitivity across ``(initial_temp, alpha)`` hyperparameter combinations."""
    entries: List[SATuningEntry] = []
    for t0 in temp_grid:
        for alpha in alpha_grid:
            res = run_comparison_experiment(
                num_trials=num_trials,
                benchmark=benchmark,
                dimension=dimension,
                eval_budget=eval_budget,
                sa_initial_temp=float(t0),
                sa_alpha=float(alpha),
                seed=seed,
                record_sample_trajectory=False,
            )
            entries.append(
                SATuningEntry(
                    initial_temp=float(t0),
                    alpha=float(alpha),
                    sa_step_size=res.sa_step_size,
                    cooling_schedule=res.cooling_schedule,
                    sa_mean_error=res.sa_stats.mean_error,
                    sa_success_rate=res.sa_stats.success_rate,
                    rr_hc_mean_error=res.rr_hc_stats.mean_error,
                    rr_hc_success_rate=res.rr_hc_stats.success_rate,
                    mean_sa_worse_accepted=res.mean_sa_worse_accepted,
                    winner=res.winner,
                )
            )
    entries.sort(key=lambda item: (item.sa_mean_error, -item.sa_success_rate))
    return entries


# ============================================================================
# CSV Export (Optional Challenge)
# ============================================================================


def export_comparison_csv(
    result: ComparisonExperimentResult,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> Path:
    """Export all per-trial RR-HC and SA metrics to a CSV file.

    Args:
        result: Completed ``ComparisonExperimentResult``.
        csv_path: Destination CSV file path.

    Returns:
        Resolved ``Path`` to the written CSV file.
    """
    output_path = Path(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "trial_index",
        "benchmark",
        "dimension",
        "eval_budget",
        "true_global_min_fx",
        "rr_hc_best_fx",
        "rr_hc_error",
        "rr_hc_evaluations",
        "rr_hc_restarts",
        "rr_hc_steps",
        "rr_hc_success",
        "sa_best_fx",
        "sa_error",
        "sa_evaluations",
        "sa_accepted_moves",
        "sa_worse_considered",
        "sa_worse_accepted",
        "sa_final_temp",
        "sa_success",
        "trial_winner",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in result.trials:
            writer.writerow(
                {
                    "trial_index": record.trial_index,
                    "benchmark": result.benchmark.value,
                    "dimension": result.dimension,
                    "eval_budget": result.eval_budget,
                    "true_global_min_fx": f"{result.true_global_min_fx:.6f}",
                    "rr_hc_best_fx": f"{record.rr_hc.best_fx:.8f}",
                    "rr_hc_error": f"{record.rr_hc.error:.8f}",
                    "rr_hc_evaluations": record.rr_hc.evaluations,
                    "rr_hc_restarts": record.rr_hc.restarts_used,
                    "rr_hc_steps": record.rr_hc.steps_taken,
                    "rr_hc_success": int(record.rr_hc.success),
                    "sa_best_fx": f"{record.sa.best_fx:.8f}",
                    "sa_error": f"{record.sa.error:.8f}",
                    "sa_evaluations": record.sa.evaluations,
                    "sa_accepted_moves": record.sa.accepted_moves,
                    "sa_worse_considered": record.sa.worse_moves_considered,
                    "sa_worse_accepted": record.sa.worse_moves_accepted,
                    "sa_final_temp": f"{record.sa.final_temp:.8e}",
                    "sa_success": int(record.sa.success),
                    "trial_winner": record.winner,
                }
            )
    return output_path


# ============================================================================
# Formatting & Reporting
# ============================================================================


def format_sample_output(result: ComparisonExperimentResult) -> str:
    """Format concise single-line summary matching Question 48 sample output."""
    winner_text = "Tie." if result.winner == "Tie" else f"{result.winner} wins."
    return (
        f"RR-HC Avg Error: {result.rr_hc_stats.mean_error:.4f}. "
        f"SA Avg Error: {result.sa_stats.mean_error:.4f}. "
        f"{winner_text}"
    )


def format_comparison_summary(result: ComparisonExperimentResult) -> str:
    """Format a comprehensive statistical comparison report across all trials."""
    hc = result.rr_hc_stats
    sa = result.sa_stats
    lines = [
        "==========================================================================",
        "HILL CLIMBING vs SIMULATED ANNEALING PERFORMANCE COMPARISON",
        "==========================================================================",
        f"Benchmark Function   : {result.benchmark_name} on [{result.bounds[0]}, {result.bounds[1]}]^{result.dimension}",
        f"True Global Minimum  : f({', '.join('0' for _ in range(result.dimension))}) = {result.true_global_min_fx:.4f}",
        f"Trials Executed      : {result.num_trials}",
        f"Eval Budget / Trial  : {result.eval_budget:,} (Fairness Ratio = {result.eval_ratio:.4f}, Diff = {result.eval_fairness_diff_pct:.2f}%)",
        f"Success Tolerance    : error <= {result.success_tolerance:.4f}",
        f"RR-HC Config         : step={result.hc_step_size}, diagonals={result.hc_include_diagonals}, avg_restarts={result.mean_rr_hc_restarts:.1f}",
        f"SA Config            : T0={result.sa_initial_temp}, alpha={result.sa_alpha}, step={result.sa_step_size}, schedule={result.cooling_schedule.value}, avg_worse_accepted={result.mean_sa_worse_accepted:.1f}",
        "",
        "Statistical Accuracy Comparison:",
        f"{'Metric':<26} | {'RR-HC':>16} | {'Simulated Annealing':>19}",
        "-" * 68,
        f"{'Mean Error':<26} | {hc.mean_error:>16.6f} | {sa.mean_error:>19.6f}",
        f"{'Std Dev Error':<26} | {hc.std_error:>16.6f} | {sa.std_error:>19.6f}",
        f"{'Median Error':<26} | {hc.median_error:>16.6f} | {sa.median_error:>19.6f}",
        f"{'IQR (Q1 .. Q3)':<26} | {hc.q1_error:>6.3f} .. {hc.q3_error:<6.3f} | {sa.q1_error:>8.4f} .. {sa.q3_error:<7.4f}",
        f"{'Best (Min) Error':<26} | {hc.min_error:>16.6f} | {sa.min_error:>19.6f}",
        f"{'Worst (Max) Error':<26} | {hc.max_error:>16.6f} | {sa.max_error:>19.6f}",
        f"{'Success Rate (%)':<26} | {hc.success_rate:>15.2f}% | {sa.success_rate:>18.2f}%",
        f"{'Success Count':<26} | {f'{hc.success_count}/{hc.trials}':>16} | {f'{sa.success_count}/{sa.trials}':>19}",
        f"{'Mean Evaluations':<26} | {hc.mean_evaluations:>16.1f} | {sa.mean_evaluations:>19.1f}",
        f"{'Total Evaluations':<26} | {hc.total_evaluations:>16,} | {sa.total_evaluations:>19,}",
        "-" * 68,
        f"Head-to-Head Wins    : SA={result.sa_trial_wins}, RR-HC={result.rr_hc_trial_wins}, Ties={result.trial_ties}",
        f"Runtime              : {result.elapsed_seconds:.3f}s",
        f"Verdict              : {format_sample_output(result)}",
        "==========================================================================",
    ]
    return "\n".join(lines)


def format_trial_table(
    result: ComparisonExperimentResult,
    max_rows: Optional[int] = 20,
) -> str:
    """Format a tabular breakdown of individual trial outcomes."""
    rows = result.trials if max_rows is None else result.trials[:max_rows]
    lines = [
        "TRIAL-BY-TRIAL COMPARISON TRACE",
        f"{'Trial':>5} | {'RR-HC Err':>11} | {'RR-HC Evals':>11} | {'Restarts':>8} | {'SA Err':>11} | {'SA Evals':>8} | {'WorseAcc':>8} | {'Winner':<6}",
        "-" * 84,
    ]
    for rec in rows:
        lines.append(
            f"{rec.trial_index:>5} | "
            f"{rec.rr_hc.error:>11.6f} | "
            f"{rec.rr_hc.evaluations:>11} | "
            f"{rec.rr_hc.restarts_used:>8} | "
            f"{rec.sa.error:>11.6f} | "
            f"{rec.sa.evaluations:>8} | "
            f"{rec.sa.worse_moves_accepted:>8} | "
            f"{rec.winner:<6}"
        )
    if max_rows is not None and len(result.trials) > max_rows:
        lines.append(f"... ({len(result.trials) - max_rows} additional trials omitted)")
    return "\n".join(lines)


def format_tuning_table(entries: Sequence[SATuningEntry]) -> str:
    """Format an SA hyperparameter tuning sweep table."""
    lines = [
        "SIMULATED ANNEALING HYPERPARAMETER TUNING SWEEP",
        f"{'T0':>8} | {'Alpha':>7} | {'SA Mean Err':>11} | {'SA Succ%':>8} | {'RR-HC Err':>10} | {'HC Succ%':>8} | {'WorseAcc':>8} | {'Winner':<6}",
        "-" * 84,
    ]
    for entry in entries:
        lines.append(
            f"{entry.initial_temp:>8.2f} | "
            f"{entry.alpha:>7.3f} | "
            f"{entry.sa_mean_error:>11.6f} | "
            f"{entry.sa_success_rate:>7.1f}% | "
            f"{entry.rr_hc_mean_error:>10.6f} | "
            f"{entry.rr_hc_success_rate:>7.1f}% | "
            f"{entry.mean_sa_worse_accepted:>8.1f} | "
            f"{entry.winner:<6}"
        )
    return "\n".join(lines)


# ============================================================================
# Visualization (Matplotlib)
# ============================================================================


def plot_comparison_results(
    result: ComparisonExperimentResult,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Generate a multi-panel Matplotlib diagnostic figure comparing RR-HC and SA.

    Panels:
        1. Landscape view + Trial 1 trajectories (2D contour for d=2, 1D curve for d=1,
           or per-trial error scatter for d>=3).
        2. Final Error Distribution (Boxplot comparing RR-HC vs SA across all trials).
        3. Success Rate & Mean Error bar chart.
        4. Empirical Cumulative Distribution Function (ECDF) of trial errors.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"Question 48: RR-HC vs Simulated Annealing on {result.benchmark_name} "
        f"({result.num_trials} Trials, {result.eval_budget} Evals/Trial)",
        fontsize=13,
        fontweight="bold",
    )

    spec = get_benchmark_spec(result.benchmark, result.dimension)
    hc_errors = [t.rr_hc.error for t in result.trials]
    sa_errors = [t.sa.error for t in result.trials]
    sample_trial = result.trials[0]

    # Panel 1: Landscape + Trajectories
    ax_land = axes[0, 0]
    lo, hi = result.bounds
    if result.dimension == 2:
        grid = np.linspace(lo, hi, 140)
        xs, ys = np.meshgrid(grid, grid)
        zs = np.array(
            [
                [spec.evaluate((float(xs[r, c]), float(ys[r, c]))) for c in range(len(grid))]
                for r in range(len(grid))
            ]
        )
        contour = ax_land.contourf(xs, ys, zs, levels=28, cmap="viridis", alpha=0.88)
        fig.colorbar(contour, ax=ax_land, fraction=0.046, pad=0.04)

        if sample_trial.rr_hc.trajectory:
            hc_pts = np.array([pt[0] for pt in sample_trial.rr_hc.trajectory])
            ax_land.scatter(
                hc_pts[:, 0],
                hc_pts[:, 1],
                c="tomato",
                s=10,
                alpha=0.55,
                label="RR-HC Samples",
            )
        if sample_trial.sa.trajectory:
            sa_pts = np.array([pt[0] for pt in sample_trial.sa.trajectory])
            ax_land.plot(
                sa_pts[:, 0],
                sa_pts[:, 1],
                color="white",
                linewidth=1.1,
                alpha=0.85,
                label="SA Trajectory",
            )
            ax_land.scatter(
                [sa_pts[-1, 0]],
                [sa_pts[-1, 1]],
                c="cyan",
                s=55,
                marker="*",
                zorder=5,
                label="SA Final",
            )
        ax_land.scatter(
            [result.true_global_min_x[0]],
            [result.true_global_min_x[1]],
            c="gold",
            edgecolors="black",
            s=90,
            marker="X",
            zorder=6,
            label="Global Min (0, 0)",
        )
        ax_land.set_xlabel("x1")
        ax_land.set_ylabel("x2")
        ax_land.set_title("2D Multimodal Landscape & Trial 1 Paths")
        ax_land.legend(loc="upper right", fontsize=8)
    elif result.dimension == 1:
        xs = np.linspace(lo, hi, 500)
        ys = np.array([spec.evaluate((float(v),)) for v in xs])
        ax_land.plot(xs, ys, color="navy", linewidth=1.5, label=result.benchmark_name)
        if sample_trial.rr_hc.trajectory:
            hc_x = [pt[0][0] for pt in sample_trial.rr_hc.trajectory]
            hc_y = [pt[1] for pt in sample_trial.rr_hc.trajectory]
            ax_land.scatter(hc_x, hc_y, c="tomato", s=14, alpha=0.6, label="RR-HC")
        if sample_trial.sa.trajectory:
            sa_x = [pt[0][0] for pt in sample_trial.sa.trajectory]
            sa_y = [pt[1] for pt in sample_trial.sa.trajectory]
            ax_land.scatter(sa_x, sa_y, c="seagreen", s=14, alpha=0.6, label="SA")
        ax_land.set_xlabel("x")
        ax_land.set_ylabel("f(x)")
        ax_land.set_title("1D Multimodal Function & Trial 1 Samples")
        ax_land.legend(loc="upper right", fontsize=8)
    else:
        trial_ids = [t.trial_index for t in result.trials]
        ax_land.plot(trial_ids, hc_errors, color="tomato", alpha=0.75, label="RR-HC")
        ax_land.plot(trial_ids, sa_errors, color="seagreen", alpha=0.85, label="SA")
        ax_land.set_xlabel("Trial")
        ax_land.set_ylabel("Error from Global Minimum")
        ax_land.set_title(f"Per-Trial Error ({result.dimension}D Landscape)")
        ax_land.legend(loc="upper right", fontsize=8)

    # Panel 2: Error Boxplot
    ax_box = axes[0, 1]
    bp = ax_box.boxplot(
        [hc_errors, sa_errors],
        tick_labels=["RR-HC", "Simulated Annealing"],
        patch_artist=True,
    )
    bp["boxes"][0].set_facecolor("salmon")
    bp["boxes"][1].set_facecolor("mediumseagreen")
    ax_box.axhline(
        result.success_tolerance,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"Success Threshold ({result.success_tolerance})",
    )
    ax_box.set_ylabel("Final Error |f(x_best) - f(x*)|")
    ax_box.set_title("Error Distribution Across Trials")
    ax_box.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_box.legend(loc="upper right", fontsize=8)

    # Panel 3: Success Rate & Mean Error Comparison
    ax_bar = axes[1, 0]
    labels = ["RR-HC", "Simulated Annealing"]
    succ_rates = [result.rr_hc_stats.success_rate, result.sa_stats.success_rate]
    bars = ax_bar.bar(labels, succ_rates, color=["salmon", "mediumseagreen"], width=0.5)
    ax_bar.set_ylim(0, 112)
    ax_bar.set_ylabel("Global Minimum Success Rate (%)")
    ax_bar.set_title("Success Rate Comparison")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, rate, mean_err in zip(
        bars,
        succ_rates,
        [result.rr_hc_stats.mean_error, result.sa_stats.mean_error],
    ):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{rate:.1f}%\n(Avg Err: {mean_err:.4f})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Panel 4: Empirical CDF of Errors
    ax_cdf = axes[1, 1]
    hc_sorted = sorted(hc_errors)
    sa_sorted = sorted(sa_errors)
    y_probs = [100.0 * (i + 1) / len(hc_sorted) for i in range(len(hc_sorted))]
    ax_cdf.plot(hc_sorted, y_probs, color="tomato", linewidth=2.0, label="RR-HC")
    ax_cdf.plot(sa_sorted, y_probs, color="seagreen", linewidth=2.0, label="Simulated Annealing")
    ax_cdf.axvline(
        result.success_tolerance,
        color="gray",
        linestyle="--",
        linewidth=1.1,
        label=f"Tolerance ({result.success_tolerance})",
    )
    ax_cdf.set_xlabel("Final Error")
    ax_cdf.set_ylabel("Cumulative % of Trials <= Error")
    ax_cdf.set_title("Empirical CDF of Final Errors")
    ax_cdf.grid(True, linestyle="--", alpha=0.4)
    ax_cdf.legend(loc="lower right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output_path: Optional[Path] = None
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


# ============================================================================
# Theoretical Foundations & University Viva Voce Guide
# ============================================================================


def get_theoretical_foundations() -> str:
    """Return structured theoretical foundations for Question 48."""
    return "\n".join(
        [
            "==========================================================================",
            "THEORETICAL FOUNDATIONS: HILL CLIMBING vs SIMULATED ANNEALING",
            "==========================================================================",
            "1. Why Multimodal Functions Defeat Single-Start Hill Climbing:",
            "   Multimodal surfaces contain many local minima separated by uphill",
            "   barriers. Greedy Hill Climbing accepts only improving moves (delta_E < 0),",
            "   so it terminates deterministically in whichever local basin owns its",
            "   starting coordinate.",
            "",
            "2. Random-Restart Hill Climbing (RR-HC):",
            "   RR-HC escapes local minima via repeated independent restarts. Its",
            "   success probability grows as 1 - (1 - p)^R across R restarts, where p",
            "   is the fractional area of the global minimum basin. On landscapes",
            "   with narrow global funnels (like 2D Ackley), p is small and each",
            "   climb consumes 2*d evaluations per step checking cardinal neighbors,",
            "   yielding few restarts per budget.",
            "",
            "3. Simulated Annealing (SA):",
            "   SA follows a single continuous trajectory using Metropolis acceptance",
            "   P(accept) = exp(-delta_E / T) for uphill steps and temperature-scaled",
            "   proposals. High temperature enables barrier-crossing across local",
            "   cosine ridges toward the macroscopic funnel; slow cooling refines",
            "   the solution inside the global basin.",
            "",
            "4. Equal Function Evaluation Fairness:",
            "   Both algorithms are capped at the exact same evaluation budget B per",
            "   trial so neither gains an unfair computational advantage.",
            "==========================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 48."""
    return [
        {
            "question": "How do you tune hyperparameters in Simulated Annealing (T0, alpha, step size)?",
            "answer": (
                "Initial temperature T0 should be calibrated to the scale of typical "
                "objective barriers so early uphill moves are accepted with high "
                "probability (~60-80%), enabling global exploration. Cooling rate "
                "alpha (commonly 0.99-0.999) balances exploration duration against "
                "final convergence within the evaluation budget: cooling too fast "
                "quenches SA into a local minimum (premature freezing), while cooling "
                "too slowly wastes evaluations wandering at high temperature. Proposal "
                "step size should start broad enough to jump between basins and decay "
                "with sqrt(T/T0) to achieve high precision near the global optimum."
            ),
        },
        {
            "question": "What are the core trade-offs between Simulated Annealing and Random-Restart Hill Climbing?",
            "answer": (
                "RR-HC is simple, parallelizable, and requires almost no hyperparameter "
                "tuning beyond step size, making it strong when the global basin has "
                "large volume or evaluations are dirt cheap. However, RR-HC is completely "
                "memoryless across restarts and spends 2*d evaluations per step just to "
                "compute finite-difference steepest descent. SA uses only 1 evaluation "
                "per candidate move, leverages global landscape structure (macro-funnels) "
                "via controlled uphill acceptance, and consistently achieves lower error "
                "on deceptive high-multimodality landscapes—at the cost of sensitivity "
                "to cooling schedule hyperparameters."
            ),
        },
        {
            "question": "Why must total function evaluations be kept equal when comparing metaheuristics?",
            "answer": (
                "In real-world optimization, objective function evaluation is the "
                "dominant computational bottleneck. Comparing 1,000 SA iterations "
                "(1,000 evaluations) against 1,000 steepest-descent HC steps in d "
                "dimensions (2*d*1,000 evaluations) would unfairly grant HC 2*d times "
                "more landscape information. Fixing an identical evaluation budget B "
                "per trial guarantees an apples-to-apples comparison."
            ),
        },
        {
            "question": "Why does SA typically outperform RR-HC on Ackley, and when might RR-HC compete?",
            "answer": (
                "Ackley has a global macroscopic funnel overlaid with dense cosine "
                "ripples (~100 local traps). RR-HC gets trapped in whichever local "
                "ripple it lands in unless a restart happens to land near (0, 0). "
                "SA climbs out of shallow ripples at high T and drifts down the "
                "macroscopic funnel. Conversely, on landscapes with no global funnel "
                "structure (needle-in-a-haystack or disconnected random basins) or "
                "very few local optima, RR-HC's uniform multi-start coverage can "
                "match or outperform SA."
            ),
        },
    ]
