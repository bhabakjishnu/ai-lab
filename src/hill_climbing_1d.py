"""Simple Hill Climbing (1D Continuous Optimization) Solver.

This module implements Simple Hill Climbing (and comparative Steepest-Ascent /
Random-Restart Hill Climbing) to find local maxima of 1D continuous
mathematical functions, satisfying Question 38 of the AI Lab syllabus.

Theoretical Background & AI Concepts:
-------------------------------------
1. Local Search Algorithms:
   - Unlike systematic pathfinding algorithms (BFS, DFS, A*) that maintain search
     trees and care about the sequence of actions from start to goal, local
     search algorithms operate purely on the *current state* and move to
     neighboring states to optimize an objective function.
   - Space complexity is O(1) because only the current state (and immediate
     neighbors) needs to be stored in memory.

2. Simple Hill Climbing (First-Choice Local Search):
   - Starts at an initial point x (user-supplied or sampled randomly).
   - Generates immediate local neighbors at distance +/- step_size:
         neighbors(x) = [x - step_size, x + step_size]
   - Evaluates neighbors sequentially and transitions immediately to the *first*
     neighbor y such that f(y) > f(x) (strictly better objective value).
   - Terminates when no neighbor offers a strict improvement (the discrete
     slope flattens at a local maximum or plateau).

3. Objective Function vs. Heuristic Function:
   - An *objective function* f(x) measures the true intrinsic quality/utility
     of a state x to be maximized (or minimized as a cost function).
   - A *heuristic function* h(n) estimates the remaining cost from state n to
     a goal state in pathfinding. Hill climbing can use either an objective
     function (in optimization) or a heuristic (in state-space search).

4. Step Size Trade-Off & Complexity:
   - Too large a step_size: Fast traversal, but may overshoot the exact peak
     and terminate with lower precision (grid quantization error <= step_size).
   - Too small a step_size: High precision near the peak, but requires
     O(|x* - x_0| / step_size) iterations and can stall on tiny flat regions.
   - Time Complexity: Depends directly on step size and distance to the peak:
     O(D / delta), where D = |x* - x_0| and delta = step_size.

5. Limitations of Hill Climbing (Viva Topics):
   - Local Maxima: Peaks that are higher than all immediate neighbors, yet lower
     than the global maximum. Simple Hill Climbing gets trapped because every
     uphill move looks worse from that peak.
   - Plateaus / Flat Local Maxima: Regions where f(x) is constant (zero slope),
     causing strict-improvement hill climbing to halt prematurely.
   - Mitigation: Random-Restart Hill Climbing runs multiple independent climbs
     from random starting points and returns the best peak discovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


ObjectiveFunction = Callable[[float], float]

SAMPLE_START_X: float = 0.0
SAMPLE_STEP_SIZE: float = 0.1
SAMPLE_OUTPUT: str = "Local Maximum at x = 2.0, f(x) = 4.0"

DEFAULT_BOUNDS: Tuple[float, float] = (-2.0, 6.0)
DEFAULT_MAX_ITERATIONS: int = 100_000
DEFAULT_RANDOM_SEED: int = 42


class HillClimbingStrategy(str, Enum):
    """Supported 1D Hill Climbing neighbor selection strategies."""

    SIMPLE = "simple"
    STEEPEST_ASCENT = "steepest_ascent"


class TerminationReason(str, Enum):
    """Reason why a Hill Climbing run terminated."""

    LOCAL_MAXIMUM_REACHED = "local_maximum_reached"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"


@dataclass(frozen=True)
class BenchmarkFunctionSpec:
    """Metadata and callable specification for a named 1D benchmark function.

    Attributes:
        key: Short CLI/API identifier (e.g., ``'quadratic'``).
        name: Human-readable title.
        formula: Symbolic mathematical expression.
        fn: Callable evaluating f(x) -> float.
        default_bounds: Recommended visualization and random-start domain.
        default_start_x: Canonical starting value for deterministic demos.
        default_step_size: Recommended step size.
        known_global_max_x: Analytical or high-precision global maximizer x*.
        known_global_max_fx: Analytical or high-precision global maximum f(x*).
        description: Conceptual summary highlighting landscape features.
    """

    key: str
    name: str
    formula: str
    fn: ObjectiveFunction
    default_bounds: Tuple[float, float]
    default_start_x: float
    default_step_size: float
    known_global_max_x: float
    known_global_max_fx: float
    description: str


@dataclass(frozen=True)
class HillClimbingStep:
    """Immutable record of a single iteration in 1D Hill Climbing.

    Attributes:
        iteration: 1-based iteration index.
        current_x: Current x position before testing neighbors.
        current_fx: Objective value f(current_x).
        candidate_x: Neighbor position selected (or best candidate if rejected).
        candidate_fx: Objective value f(candidate_x).
        delta_x: Step displacement (candidate_x - current_x).
        delta_fx: Objective gain (candidate_fx - current_fx).
        evaluations_in_step: Number of neighbor evaluations performed.
        accepted: Whether the move was accepted (strictly better).
    """

    iteration: int
    current_x: float
    current_fx: float
    candidate_x: Optional[float]
    candidate_fx: Optional[float]
    delta_x: float
    delta_fx: float
    evaluations_in_step: int
    accepted: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize step record to a JSON-friendly dictionary."""
        return {
            "iteration": self.iteration,
            "current_x": self.current_x,
            "current_fx": self.current_fx,
            "candidate_x": self.candidate_x,
            "candidate_fx": self.candidate_fx,
            "delta_x": self.delta_x,
            "delta_fx": self.delta_fx,
            "evaluations_in_step": self.evaluations_in_step,
            "accepted": self.accepted,
        }


@dataclass(frozen=True)
class HillClimbingResult:
    """Complete result and execution trace of a 1D Hill Climbing optimization run.

    Attributes:
        strategy: Algorithm variant used (simple or steepest_ascent).
        function_name: Name of the objective function optimized.
        formula: Symbolic formula string if available.
        start_x: Initial x position where the climb began.
        start_fx: Objective value at start_x.
        step_size: Fixed step size used to generate neighbors.
        best_x: Final x value at termination (local maximum estimate).
        best_fx: Objective value f(best_x).
        iterations: Number of accepted moves taken.
        function_evaluations: Total calls made to f(x).
        termination_reason: Why the while loop halted.
        bounds: Optional domain bounds enforced during search.
        history: Ordered list of (x, f(x)) points visited from start to peak.
        steps: Detailed per-iteration trace records.
        runtime_ms: Wall-clock duration in milliseconds.
    """

    strategy: HillClimbingStrategy
    function_name: str
    formula: str
    start_x: float
    start_fx: float
    step_size: float
    best_x: float
    best_fx: float
    iterations: int
    function_evaluations: int
    termination_reason: TerminationReason
    bounds: Optional[Tuple[float, float]]
    history: List[Tuple[float, float]] = field(default_factory=list)
    steps: List[HillClimbingStep] = field(default_factory=list)
    runtime_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to a JSON-friendly dictionary."""
        return {
            "strategy": self.strategy.value,
            "function_name": self.function_name,
            "formula": self.formula,
            "start_x": self.start_x,
            "start_fx": self.start_fx,
            "step_size": self.step_size,
            "best_x": round(self.best_x, 10),
            "best_fx": round(self.best_fx, 10),
            "raw_best_x": self.best_x,
            "raw_best_fx": self.best_fx,
            "iterations": self.iterations,
            "function_evaluations": self.function_evaluations,
            "termination_reason": self.termination_reason.value,
            "bounds": list(self.bounds) if self.bounds is not None else None,
            "history": [[x, fx] for x, fx in self.history],
            "steps": [step.to_dict() for step in self.steps],
            "runtime_ms": round(self.runtime_ms, 4),
            "formatted_output": format_sample_output(self),
        }


@dataclass(frozen=True)
class StepSizeComparisonEntry:
    """Benchmark entry comparing Hill Climbing behavior across step sizes."""

    step_size: float
    best_x: float
    best_fx: float
    iterations: int
    function_evaluations: int
    absolute_x_error: float
    absolute_fx_error: float
    termination_reason: TerminationReason


@dataclass(frozen=True)
class RandomRestartResult:
    """Aggregated outcome from running Random-Restart Hill Climbing."""

    function_name: str
    formula: str
    num_restarts: int
    step_size: float
    bounds: Tuple[float, float]
    best_result: HillClimbingResult
    restart_results: List[HillClimbingResult]
    distinct_peaks: List[Tuple[float, float]]


# ---------------------------------------------------------------------------
# Built-in 1D Objective Functions
# ---------------------------------------------------------------------------


def default_objective(x: float) -> float:
    """Default syllabus objective function: f(x) = -x^2 + 4x.

    Concave downward parabola with a unique global maximum at x = 2.0, f(2.0) = 4.0.
    """
    return -(x**2) + 4.0 * x


def multimodal_objective(x: float) -> float:
    """Multimodal 1D objective with multiple local maxima traps.

    f(x) = -0.08 * (x - 2)^2 + 2.5 * cos(2 * x) + 1.5 * sin(x)
    Demonstrates why Simple Hill Climbing can get trapped in suboptimal local peaks
    depending on the starting point.
    """
    return -0.08 * ((x - 2.0) ** 2) + 2.5 * math.cos(2.0 * x) + 1.5 * math.sin(x)


def double_peak_objective(x: float) -> float:
    """Asymmetric bimodal Gaussian mixture: a local peak near x=1 and global peak near x=4.

    f(x) = 3.0 * exp(-(x - 1)^2) + 5.0 * exp(-(x - 4)^2)
    """
    return 3.0 * math.exp(-((x - 1.0) ** 2)) + 5.0 * math.exp(-((x - 4.0) ** 2))


def plateau_objective(x: float) -> float:
    """Piecewise function containing a flat plateau before a higher peak.

    - For x < 2.0: rises linearly f(x) = x
    - For 2.0 <= x <= 4.0: flat plateau f(x) = 2.0 (slope = 0)
    - For x > 4.0: Gaussian peak rising to f(6.0) = 5.0
    Demonstrates premature termination when the slope flattens on a plateau.
    """
    if x < 2.0:
        return float(x)
    if x <= 4.0:
        return 2.0
    return 2.0 + 3.0 * math.exp(-((x - 6.0) ** 2))


BENCHMARK_FUNCTIONS: Dict[str, BenchmarkFunctionSpec] = {
    "quadratic": BenchmarkFunctionSpec(
        key="quadratic",
        name="Syllabus Quadratic",
        formula="f(x) = -x^2 + 4x",
        fn=default_objective,
        default_bounds=(-2.0, 6.0),
        default_start_x=SAMPLE_START_X,
        default_step_size=SAMPLE_STEP_SIZE,
        known_global_max_x=2.0,
        known_global_max_fx=4.0,
        description="Unimodal concave parabola with unique global maximum at (2.0, 4.0).",
    ),
    "multimodal": BenchmarkFunctionSpec(
        key="multimodal",
        name="Multimodal Wave",
        formula="f(x) = -0.08(x - 2)^2 + 2.5cos(2x) + 1.5sin(x)",
        fn=multimodal_objective,
        default_bounds=(-6.0, 10.0),
        default_start_x=-4.5,
        default_step_size=0.1,
        known_global_max_x=0.3547,
        known_global_max_fx=2.1999,
        description="Wavy landscape with several local maxima that trap single-start climbs.",
    ),
    "double_peak": BenchmarkFunctionSpec(
        key="double_peak",
        name="Asymmetric Double Peak",
        formula="f(x) = 3e^(-(x-1)^2) + 5e^(-(x-4)^2)",
        fn=double_peak_objective,
        default_bounds=(-2.0, 7.0),
        default_start_x=0.0,
        default_step_size=0.1,
        known_global_max_x=4.0,
        known_global_max_fx=5.0006,
        description="Classic local vs. global maximum trap (local peak ~3.0 at x=1, global ~5.0 at x=4).",
    ),
    "plateau": BenchmarkFunctionSpec(
        key="plateau",
        name="Plateau & Peak",
        formula="f(x) = x (x<2), 2 (2<=x<=4), 2+3e^(-(x-6)^2) (x>4)",
        fn=plateau_objective,
        default_bounds=(0.0, 8.0),
        default_start_x=0.0,
        default_step_size=0.2,
        known_global_max_x=6.0,
        known_global_max_fx=5.0,
        description="Contains a flat zero-slope plateau on [2, 4] that stalls hill climbing.",
    ),
}


def get_benchmark_spec(name: str) -> BenchmarkFunctionSpec:
    """Look up a built-in benchmark objective function by key."""
    normalized = name.strip().lower()
    if normalized not in BENCHMARK_FUNCTIONS:
        available = ", ".join(sorted(BENCHMARK_FUNCTIONS.keys()))
        raise ValueError(f"Unknown benchmark function '{name}'. Available: {available}")
    return BENCHMARK_FUNCTIONS[normalized]


# ---------------------------------------------------------------------------
# Validation & Neighbor Generation
# ---------------------------------------------------------------------------


def _validate_parameters(
    step_size: float,
    bounds: Optional[Tuple[float, float]],
    max_iterations: int,
    tolerance: float,
) -> None:
    """Validate numerical optimization hyperparameters before starting search."""
    if not math.isfinite(step_size) or step_size <= 0.0:
        raise ValueError(f"step_size must be a positive finite number, got {step_size!r}")
    if max_iterations <= 0:
        raise ValueError(f"max_iterations must be positive, got {max_iterations!r}")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be a non-negative finite number, got {tolerance!r}")
    if bounds is not None:
        low, high = bounds
        if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
            raise ValueError(f"bounds must satisfy finite low < high, got {bounds!r}")


def generate_neighbors(
    x: float,
    step_size: float,
    bounds: Optional[Tuple[float, float]] = None,
) -> List[float]:
    """Generate immediate 1D local neighbors at distance +/- step_size.

    Args:
        x: Current position in 1D continuous space.
        step_size: Positive step displacement delta.
        bounds: Optional inclusive (min_x, max_x) domain constraints. Neighbors
            outside bounds are excluded so the search never leaves the valid domain.

    Returns:
        List of valid neighbor coordinates (typically ``[x - step_size, x + step_size]``).
    """
    if not math.isfinite(x):
        raise ValueError(f"Current position x must be finite, got {x!r}")
    if not math.isfinite(step_size) or step_size <= 0.0:
        raise ValueError(f"step_size must be positive and finite, got {step_size!r}")

    candidates = [x - step_size, x + step_size]
    if bounds is None:
        return candidates

    low, high = bounds
    return [c for c in candidates if low - 1e-12 <= c <= high + 1e-12]


def _clean_float(value: float, precision: int = 10) -> float:
    """Round IEEE-754 floating point artifacts cleanly for display/serialization."""
    rounded = round(value, precision)
    # Normalize -0.0 to 0.0 for clean presentation
    return 0.0 if rounded == 0.0 else rounded


# ---------------------------------------------------------------------------
# Core Hill Climbing Engine
# ---------------------------------------------------------------------------


def _run_hill_climbing(
    objective_fn: ObjectiveFunction,
    start_x: Optional[float],
    step_size: float,
    strategy: HillClimbingStrategy,
    bounds: Optional[Tuple[float, float]],
    max_iterations: int,
    tolerance: float,
    seed: Optional[int],
    randomize_neighbor_order: bool,
    function_name: str,
    formula: str,
) -> HillClimbingResult:
    """Shared execution loop for Simple and Steepest-Ascent 1D Hill Climbing.

    Centralizing the while-loop, evaluation counting, and step-trace construction
    prevents code duplication while cleanly parameterizing neighbor selection.
    """
    import time

    _validate_parameters(step_size, bounds, max_iterations, tolerance)

    t0 = time.perf_counter()

    if start_x is None:
        sample_bounds = bounds if bounds is not None else DEFAULT_BOUNDS
        rng = random.Random(seed)
        current_x = rng.uniform(sample_bounds[0], sample_bounds[1])
    else:
        if not math.isfinite(start_x):
            raise ValueError(f"start_x must be finite, got {start_x!r}")
        if bounds is not None and not (bounds[0] - 1e-12 <= start_x <= bounds[1] + 1e-12):
            raise ValueError(f"start_x={start_x} lies outside bounds={bounds}")
        current_x = float(start_x)

    rng_order = random.Random(seed) if randomize_neighbor_order else None

    initial_x = current_x
    current_fx = float(objective_fn(current_x))
    initial_fx = current_fx
    evaluations = 1

    history: List[Tuple[float, float]] = [(current_x, current_fx)]
    steps: List[HillClimbingStep] = []
    accepted_moves = 0
    termination_reason = TerminationReason.LOCAL_MAXIMUM_REACHED

    # Core Hill Climbing while loop: ascend while strictly improving neighbors exist
    while accepted_moves < max_iterations:
        neighbors = generate_neighbors(current_x, step_size, bounds=bounds)
        if not neighbors:
            termination_reason = TerminationReason.LOCAL_MAXIMUM_REACHED
            break

        if rng_order is not None:
            rng_order.shuffle(neighbors)

        chosen_x: Optional[float] = None
        chosen_fx: Optional[float] = None
        best_rejected_x: Optional[float] = None
        best_rejected_fx: Optional[float] = None
        evals_this_step = 0

        if strategy == HillClimbingStrategy.SIMPLE:
            # First-improvement rule: accept the very first strictly better neighbor
            for cand_x in neighbors:
                cand_fx = float(objective_fn(cand_x))
                evaluations += 1
                evals_this_step += 1
                if best_rejected_fx is None or cand_fx > best_rejected_fx:
                    best_rejected_x = cand_x
                    best_rejected_fx = cand_fx
                if cand_fx > current_fx + tolerance:
                    chosen_x = cand_x
                    chosen_fx = cand_fx
                    break
        else:
            # Steepest-ascent rule: inspect all neighbors and choose the highest gain
            best_cand_x = current_x
            best_cand_fx = current_fx
            for cand_x in neighbors:
                cand_fx = float(objective_fn(cand_x))
                evaluations += 1
                evals_this_step += 1
                if best_rejected_fx is None or cand_fx > best_rejected_fx:
                    best_rejected_x = cand_x
                    best_rejected_fx = cand_fx
                if cand_fx > best_cand_fx + tolerance:
                    best_cand_x = cand_x
                    best_cand_fx = cand_fx
            if best_cand_fx > current_fx + tolerance:
                chosen_x = best_cand_x
                chosen_fx = best_cand_fx

        if chosen_x is not None and chosen_fx is not None:
            accepted_moves += 1
            steps.append(
                HillClimbingStep(
                    iteration=accepted_moves,
                    current_x=current_x,
                    current_fx=current_fx,
                    candidate_x=chosen_x,
                    candidate_fx=chosen_fx,
                    delta_x=chosen_x - current_x,
                    delta_fx=chosen_fx - current_fx,
                    evaluations_in_step=evals_this_step,
                    accepted=True,
                )
            )
            current_x = chosen_x
            current_fx = chosen_fx
            history.append((current_x, current_fx))
        else:
            # Slope flattened or local maximum reached: no neighbor is strictly better
            rejected_delta_x = (best_rejected_x - current_x) if best_rejected_x is not None else 0.0
            rejected_delta_fx = (best_rejected_fx - current_fx) if best_rejected_fx is not None else 0.0
            steps.append(
                HillClimbingStep(
                    iteration=accepted_moves + 1,
                    current_x=current_x,
                    current_fx=current_fx,
                    candidate_x=best_rejected_x,
                    candidate_fx=best_rejected_fx,
                    delta_x=rejected_delta_x,
                    delta_fx=rejected_delta_fx,
                    evaluations_in_step=evals_this_step,
                    accepted=False,
                )
            )
            termination_reason = TerminationReason.LOCAL_MAXIMUM_REACHED
            break
    else:
        termination_reason = TerminationReason.MAX_ITERATIONS_REACHED

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return HillClimbingResult(
        strategy=strategy,
        function_name=function_name,
        formula=formula,
        start_x=initial_x,
        start_fx=initial_fx,
        step_size=step_size,
        best_x=current_x,
        best_fx=current_fx,
        iterations=accepted_moves,
        function_evaluations=evaluations,
        termination_reason=termination_reason,
        bounds=bounds,
        history=history,
        steps=steps,
        runtime_ms=elapsed_ms,
    )


def simple_hill_climbing(
    objective_fn: ObjectiveFunction = default_objective,
    start_x: Optional[float] = SAMPLE_START_X,
    step_size: float = SAMPLE_STEP_SIZE,
    bounds: Optional[Tuple[float, float]] = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = 0.0,
    seed: Optional[int] = None,
    randomize_neighbor_order: bool = False,
    function_name: str = "Syllabus Quadratic",
    formula: str = "f(x) = -x^2 + 4x",
) -> HillClimbingResult:
    """Execute Simple Hill Climbing (1D Optimization) to find a local maximum.

    Starts from ``start_x`` (or samples uniformly from ``bounds`` when ``start_x``
    is ``None``), generates neighbors ``[x - step_size, x + step_size]``, and
    moves to the first neighbor with a strictly higher ``objective_fn`` value
    until no neighbor improves ``f(x)``.

    Args:
        objective_fn: Objective function f(x) -> float to maximize.
        start_x: Starting coordinate; if None, randomly sampled within bounds.
        step_size: Positive step size for generating local neighbors.
        bounds: Optional inclusive (low, high) domain bounds.
        max_iterations: Safety cap on accepted climb steps.
        tolerance: Minimum strict improvement required (default 0.0).
        seed: Optional random seed for reproducible start sampling or neighbor order.
        randomize_neighbor_order: If True, shuffle neighbor check order each step.
        function_name: Display name for reporting.
        formula: Formula string for reporting.

    Returns:
        HillClimbingResult containing the local maximum, metrics, and full trace.
    """
    return _run_hill_climbing(
        objective_fn=objective_fn,
        start_x=start_x,
        step_size=step_size,
        strategy=HillClimbingStrategy.SIMPLE,
        bounds=bounds,
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
        randomize_neighbor_order=randomize_neighbor_order,
        function_name=function_name,
        formula=formula,
    )


def steepest_ascent_hill_climbing(
    objective_fn: ObjectiveFunction = default_objective,
    start_x: Optional[float] = SAMPLE_START_X,
    step_size: float = SAMPLE_STEP_SIZE,
    bounds: Optional[Tuple[float, float]] = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = 0.0,
    seed: Optional[int] = None,
    function_name: str = "Syllabus Quadratic",
    formula: str = "f(x) = -x^2 + 4x",
) -> HillClimbingResult:
    """Execute Steepest-Ascent Hill Climbing (1D Optimization).

    Evaluates all local neighbors ``[x - step_size, x + step_size]`` and moves
    to the neighbor offering the largest strictly positive gain in ``f(x)``.
    """
    return _run_hill_climbing(
        objective_fn=objective_fn,
        start_x=start_x,
        step_size=step_size,
        strategy=HillClimbingStrategy.STEEPEST_ASCENT,
        bounds=bounds,
        max_iterations=max_iterations,
        tolerance=tolerance,
        seed=seed,
        randomize_neighbor_order=False,
        function_name=function_name,
        formula=formula,
    )


def random_restart_hill_climbing(
    objective_fn: ObjectiveFunction = multimodal_objective,
    bounds: Tuple[float, float] = (-6.0, 10.0),
    num_restarts: int = 10,
    step_size: float = 0.1,
    strategy: HillClimbingStrategy = HillClimbingStrategy.SIMPLE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    seed: int = DEFAULT_RANDOM_SEED,
    function_name: str = "Multimodal Wave",
    formula: str = "f(x) = -0.08(x - 2)^2 + 2.5cos(2x) + 1.5sin(x)",
) -> RandomRestartResult:
    """Run multiple independent Hill Climbing trials from random starts to escape local maxima.

    Args:
        objective_fn: Multimodal 1D function to maximize.
        bounds: Inclusive (low, high) range from which random start_x values are drawn.
        num_restarts: Number of independent restarts (>= 1).
        step_size: Step size used in each climb.
        strategy: Simple or Steepest-Ascent Hill Climbing.
        max_iterations: Safety step cap per restart.
        seed: Random seed for reproducible restart points.
        function_name: Display name for reporting.
        formula: Formula string for reporting.

    Returns:
        RandomRestartResult containing all individual climbs and the global best peak found.
    """
    if num_restarts <= 0:
        raise ValueError(f"num_restarts must be positive, got {num_restarts!r}")
    _validate_parameters(step_size, bounds, max_iterations, 0.0)

    rng = random.Random(seed)
    restart_results: List[HillClimbingResult] = []
    for _ in range(num_restarts):
        sx = rng.uniform(bounds[0], bounds[1])
        res = _run_hill_climbing(
            objective_fn=objective_fn,
            start_x=sx,
            step_size=step_size,
            strategy=strategy,
            bounds=bounds,
            max_iterations=max_iterations,
            tolerance=0.0,
            seed=seed,
            randomize_neighbor_order=False,
            function_name=function_name,
            formula=formula,
        )
        restart_results.append(res)

    best_result = max(restart_results, key=lambda r: r.best_fx)

    # Deduplicate discovered peaks within 2 * step_size tolerance
    distinct_peaks: List[Tuple[float, float]] = []
    for res in sorted(restart_results, key=lambda r: r.best_fx, reverse=True):
        if all(abs(res.best_x - px) > max(step_size * 2.0, 1e-4) for px, _ in distinct_peaks):
            distinct_peaks.append((res.best_x, res.best_fx))

    return RandomRestartResult(
        function_name=function_name,
        formula=formula,
        num_restarts=num_restarts,
        step_size=step_size,
        bounds=bounds,
        best_result=best_result,
        restart_results=restart_results,
        distinct_peaks=distinct_peaks,
    )


def compare_step_sizes(
    objective_fn: ObjectiveFunction = default_objective,
    start_x: float = SAMPLE_START_X,
    step_sizes: Sequence[float] = (1.0, 0.5, 0.1, 0.05, 0.01),
    true_max_x: float = 2.0,
    true_max_fx: float = 4.0,
    bounds: Optional[Tuple[float, float]] = None,
    function_name: str = "Syllabus Quadratic",
    formula: str = "f(x) = -x^2 + 4x",
) -> List[StepSizeComparisonEntry]:
    """Compare convergence speed and precision across multiple step sizes."""
    entries: List[StepSizeComparisonEntry] = []
    for delta in step_sizes:
        res = simple_hill_climbing(
            objective_fn=objective_fn,
            start_x=start_x,
            step_size=delta,
            bounds=bounds,
            function_name=function_name,
            formula=formula,
        )
        entries.append(
            StepSizeComparisonEntry(
                step_size=delta,
                best_x=res.best_x,
                best_fx=res.best_fx,
                iterations=res.iterations,
                function_evaluations=res.function_evaluations,
                absolute_x_error=abs(res.best_x - true_max_x),
                absolute_fx_error=abs(res.best_fx - true_max_fx),
                termination_reason=res.termination_reason,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Formatting & Terminal ASCII Visualization
# ---------------------------------------------------------------------------


def format_sample_output(result: HillClimbingResult) -> str:
    """Format the exact syllabus output line: ``Local Maximum at x = 2.0, f(x) = 4.0``."""
    return f"Local Maximum at x = {_clean_float(result.best_x)}, f(x) = {_clean_float(result.best_fx)}"


def format_climb_trace(result: HillClimbingResult, max_rows: int = 40) -> str:
    """Render a detailed step-by-step trace table and optimization summary."""
    lines: List[str] = [
        "=" * 78,
        f"  SIMPLE HILL CLIMBING (1D OPTIMIZATION) - {result.function_name.upper()}",
        "=" * 78,
        f"  Objective Function   : {result.formula}",
        f"  Strategy             : {result.strategy.value}",
        f"  Start Position (x_0) : {_clean_float(result.start_x, 6)}  (f(x_0) = {_clean_float(result.start_fx, 6)})",
        f"  Step Size (delta)    : {result.step_size}",
        f"  Accepted Steps       : {result.iterations}",
        f"  Function Evaluations : {result.function_evaluations}",
        f"  Termination Reason   : {result.termination_reason.value}",
        "-" * 78,
        f"  {'Iter':>4} | {'x':>11} | {'f(x)':>12} | {'Candidate':>11} | {'f(Cand)':>12} | {'Status':<10}",
        "-" * 78,
    ]

    steps_to_show = result.steps
    truncated = False
    if len(steps_to_show) > max_rows > 4:
        half = max_rows // 2
        head = steps_to_show[:half]
        tail = steps_to_show[-half:]
        steps_to_show = head + tail
        truncated = True

    for idx, step in enumerate(steps_to_show):
        if truncated and idx == max_rows // 2:
            omitted = len(result.steps) - max_rows
            lines.append(f"  ... ({omitted} intermediate step(s) omitted for readability) ...")

        cand_x_str = f"{_clean_float(step.candidate_x, 6):11.6f}" if step.candidate_x is not None else "        N/A"
        cand_fx_str = f"{_clean_float(step.candidate_fx, 6):12.6f}" if step.candidate_fx is not None else "         N/A"
        status = "MOVED (+)" if step.accepted else "STOPPED"
        lines.append(
            f"  {step.iteration:>4} | {step.current_x:11.6f} | {step.current_fx:12.6f} | "
            f"{cand_x_str} | {cand_fx_str} | {status:<10}"
        )

    lines.extend(
        [
            "-" * 78,
            f"  {format_sample_output(result)}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def format_step_size_comparison(entries: Sequence[StepSizeComparisonEntry]) -> str:
    """Format a comparison table evaluating the impact of step size on accuracy and work."""
    lines: List[str] = [
        "-" * 82,
        f"  {'Step Size':>10} | {'Best x':>11} | {'Best f(x)':>11} | {'Steps':>7} | {'Evals':>7} | {'|x - x*|':>11}",
        "-" * 82,
    ]
    for entry in entries:
        lines.append(
            f"  {entry.step_size:10.4f} | {_clean_float(entry.best_x, 6):11.6f} | "
            f"{_clean_float(entry.best_fx, 6):11.6f} | {entry.iterations:7d} | "
            f"{entry.function_evaluations:7d} | {entry.absolute_x_error:11.6f}"
        )
    lines.append("-" * 82)
    return "\n".join(lines)


def format_random_restart_summary(rr_result: RandomRestartResult) -> str:
    """Format a summary table for Random-Restart Hill Climbing trials."""
    lines: List[str] = [
        "=" * 78,
        f"  RANDOM-RESTART HILL CLIMBING ({rr_result.num_restarts} TRIALS) - {rr_result.function_name}",
        "=" * 78,
        f"  Formula   : {rr_result.formula}",
        f"  Domain    : [{rr_result.bounds[0]}, {rr_result.bounds[1]}]   Step Size: {rr_result.step_size}",
        "-" * 78,
        f"  {'Trial':>5} | {'Start x':>10} | {'Peak x':>11} | {'Peak f(x)':>12} | {'Steps':>7} | {'Best?':<6}",
        "-" * 78,
    ]
    best_fx = rr_result.best_result.best_fx
    for idx, res in enumerate(rr_result.restart_results, start=1):
        is_best = "YES *" if abs(res.best_fx - best_fx) <= 1e-9 else ""
        lines.append(
            f"  {idx:>5} | {res.start_x:10.4f} | {_clean_float(res.best_x, 6):11.6f} | "
            f"{_clean_float(res.best_fx, 6):12.6f} | {res.iterations:7d} | {is_best:<6}"
        )
    lines.extend(
        [
            "-" * 78,
            f"  Distinct Peaks Discovered : {len(rr_result.distinct_peaks)}",
            f"  Global Best Found         : {format_sample_output(rr_result.best_result)}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def format_ascii_climb_plot(
    result: HillClimbingResult,
    objective_fn: ObjectiveFunction = default_objective,
    width: int = 64,
    height: int = 16,
) -> str:
    """Render an ASCII landscape curve with the hill-climbing trajectory overlaid."""
    if result.bounds is not None:
        x_min, x_max = result.bounds
    else:
        xs = [pt[0] for pt in result.history]
        span = max(max(xs) - min(xs), 4.0)
        pad = 0.35 * span
        x_min = min(xs) - pad
        x_max = max(xs) + pad

    sample_xs = [x_min + (x_max - x_min) * i / (width - 1) for i in range(width)]
    sample_ys = [float(objective_fn(xv)) for xv in sample_xs]

    all_ys = sample_ys + [pt[1] for pt in result.history]
    y_min = min(all_ys)
    y_max = max(all_ys)
    if abs(y_max - y_min) < 1e-12:
        y_min -= 1.0
        y_max += 1.0

    canvas = [[" " for _ in range(width)] for _ in range(height)]

    def to_grid(xv: float, yv: float) -> Tuple[int, int]:
        col = int(round((xv - x_min) / (x_max - x_min) * (width - 1)))
        row = int(round((y_max - yv) / (y_max - y_min) * (height - 1)))
        col = max(0, min(width - 1, col))
        row = max(0, min(height - 1, row))
        return row, col

    # Draw underlying curve
    for col, (xv, yv) in enumerate(zip(sample_xs, sample_ys)):
        row, _ = to_grid(xv, yv)
        canvas[row][col] = "."

    # Overlay climb trajectory
    for xv, yv in result.history:
        row, col = to_grid(xv, yv)
        canvas[row][col] = "*"

    # Mark Start and Local Maximum explicitly
    s_row, s_col = to_grid(result.start_x, result.start_fx)
    canvas[s_row][s_col] = "S"
    p_row, p_col = to_grid(result.best_x, result.best_fx)
    canvas[p_row][p_col] = "M"

    lines = [
        f"  ASCII Climb Trajectory ({result.formula})",
        f"  y_max = {y_max:8.3f} +{'-' * width}+",
    ]
    pad_label = " " * 19
    for idx, row_chars in enumerate(canvas):
        prefix = pad_label if idx != height - 1 else f"  y_min = {y_min:8.3f} "
        lines.append(f"{prefix}|{''.join(row_chars)}|")
    lines.append(f"{pad_label}+{'-' * width}+")
    lines.append(f"{pad_label}x in [{x_min:.2f}, {x_max:.2f}]   Legend: [.] f(x)  [*] Path  [S] Start  [M] Max")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional Challenge: Matplotlib Visualization
# ---------------------------------------------------------------------------


def plot_hill_climbing(
    result: HillClimbingResult,
    objective_fn: ObjectiveFunction = default_objective,
    save_path: Optional[str] = None,
    show: bool = False,
    num_curve_samples: int = 400,
) -> Any:
    """Plot the 1D objective function, climb trajectory, and convergence curve.

    Implements the Optional Challenge using ``matplotlib``. When ``show`` is
    False, uses the non-interactive ``Agg`` backend safely so tests and
    headless runs work without a display server.

    Args:
        result: Completed HillClimbingResult to visualize.
        objective_fn: Objective function used to draw the smooth background curve.
        save_path: Optional file path (e.g., ``'reports/hill_climb.png'``) to save image.
        show: Whether to open an interactive Matplotlib window.
        num_curve_samples: Resolution of the smooth background curve.

    Returns:
        The created Matplotlib ``Figure`` object.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if result.bounds is not None:
        x_min, x_max = result.bounds
    else:
        xs = [pt[0] for pt in result.history]
        span = max(max(xs) - min(xs), 4.0)
        pad = 0.35 * span
        x_min = min(xs) - pad
        x_max = max(xs) + pad

    step_curve = (x_max - x_min) / max(num_curve_samples - 1, 1)
    curve_x = [x_min + i * step_curve for i in range(num_curve_samples)]
    curve_y = [float(objective_fn(xv)) for xv in curve_x]

    path_x = [pt[0] for pt in result.history]
    path_y = [pt[1] for pt in result.history]

    fig, (ax_curve, ax_conv) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)

    # Left panel: Objective landscape & climb path
    ax_curve.plot(curve_x, curve_y, color="#1f77b4", linewidth=2.2, label=result.formula)
    ax_curve.plot(
        path_x,
        path_y,
        color="#ff7f0e",
        linestyle="--",
        marker="o",
        markersize=5,
        linewidth=1.6,
        label=f"Climb Path ({result.iterations} steps)",
        zorder=4,
    )
    ax_curve.scatter(
        [result.start_x],
        [result.start_fx],
        color="#2ca02c",
        s=95,
        zorder=5,
        label=f"Start ({_clean_float(result.start_x, 3)}, {_clean_float(result.start_fx, 3)})",
    )
    ax_curve.scatter(
        [result.best_x],
        [result.best_fx],
        color="#d62728",
        marker="*",
        s=220,
        zorder=6,
        label=f"Local Max ({_clean_float(result.best_x, 4)}, {_clean_float(result.best_fx, 4)})",
    )
    ax_curve.set_title(f"1D Simple Hill Climbing: {result.function_name}", fontweight="bold")
    ax_curve.set_xlabel("x")
    ax_curve.set_ylabel("f(x)")
    ax_curve.grid(True, linestyle=":", alpha=0.6)
    ax_curve.legend(loc="best", fontsize=8.5)

    # Right panel: Convergence of f(x) vs iteration
    iterations_axis = list(range(len(path_y)))
    ax_conv.plot(iterations_axis, path_y, color="#2ca02c", marker="s", markersize=4.5, linewidth=2.0)
    ax_conv.axhline(
        result.best_fx,
        color="#d62728",
        linestyle=":",
        linewidth=1.2,
        label=f"Peak f(x) = {_clean_float(result.best_fx, 4)}",
    )
    ax_conv.set_title("Objective Value Convergence", fontweight="bold")
    ax_conv.set_xlabel("Accepted Step")
    ax_conv.set_ylabel("f(x)")
    ax_conv.grid(True, linestyle=":", alpha=0.6)
    ax_conv.legend(loc="best", fontsize=8.5)

    fig.tight_layout()

    if save_path:
        from pathlib import Path

        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ---------------------------------------------------------------------------
# Theoretical Foundations & University Viva Reference
# ---------------------------------------------------------------------------


def get_theoretical_foundations() -> str:
    """Return a structured theoretical reference for Question 38."""
    return """==============================================================================
  THEORETICAL FOUNDATIONS: SIMPLE HILL CLIMBING (1D OPTIMIZATION)
==============================================================================
1. Algorithm Overview (Local Search)
   Hill Climbing is an iterative local improvement algorithm. Starting from an
   initial state x_0, it evaluates immediate neighbors x +/- delta and moves
   exclusively to states that strictly improve the objective value f(x).
   - Memory Complexity: O(1) (tracks only the current state, no search tree).
   - Time Complexity  : O(|x* - x_0| / delta), directly proportional to the
     distance to the nearest peak and inversely proportional to step size delta.

2. Simple Hill Climbing vs. Steepest-Ascent Hill Climbing
   - Simple Hill Climbing: Checks neighbors sequentially and immediately accepts
     the FIRST neighbor that strictly improves f(x).
   - Steepest-Ascent Hill Climbing: Evaluates ALL neighbors in the neighborhood
     and selects the single neighbor with the highest improvement.

3. Termination Condition (Slope Flattening)
   Search stops when f(x - delta) <= f(x) and f(x + delta) <= f(x), meaning
   the discrete directional slope has flattened or turned downward.

4. Key Limitations & Mitigation
   - Local Maxima: A peak higher than immediate neighbors but lower than the
     global maximum traps standard Hill Climbing permanently.
   - Plateaus: Flat regions where neighbors have identical f(x) cause immediate
     termination unless sideways moves or random restarts are permitted.
   - Solution: Random-Restart Hill Climbing executes multiple independent runs
     from random starting points and retains the highest peak found.
=============================================================================="""


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return structured Viva Voce questions and model answers for Question 38."""
    return [
        {
            "question": "What is the difference between an Objective Function and a Heuristic Function?",
            "answer": (
                "An objective function f(x) measures the true intrinsic quality or value of a state "
                "that we directly optimize (maximize reward/fitness or minimize cost), such as "
                "f(x) = -x^2 + 4x. A heuristic function h(n) estimates the remaining distance or cost "
                "from a node n to a goal state in informed pathfinding (like A* or GBFS)."
            ),
        },
        {
            "question": "How does the step size (delta) affect Hill Climbing performance and accuracy?",
            "answer": (
                "Step size controls the trade-off between convergence speed and solution precision. "
                "A small step size finds the peak accurately (error bounded by +/- delta) but takes "
                "more iterations O(D / delta) and can stall on tiny flat regions. A large step size "
                "travels quickly in fewer iterations but risks overshooting the exact peak."
            ),
        },
        {
            "question": "What is the issue of local maxima in Hill Climbing, and how is it overcome?",
            "answer": (
                "Because Hill Climbing is greedy and only accepts strictly better immediate neighbors, "
                "it halts as soon as it reaches any local maximum—even if a much taller global maximum "
                "exists elsewhere. Common remedies include Random-Restart Hill Climbing, Simulated "
                "Annealing (allowing occasional downhill moves), and Beam Search."
            ),
        },
        {
            "question": "What is the difference between Simple Hill Climbing and Steepest-Ascent Hill Climbing?",
            "answer": (
                "Simple Hill Climbing checks neighbors one by one and moves to the first neighbor "
                "that improves f(x), saving evaluations in high-dimensional spaces. Steepest-Ascent "
                "evaluates every neighbor and moves to the best overall neighbor."
            ),
        },
        {
            "question": "Why does Hill Climbing have O(1) space complexity?",
            "answer": (
                "Unlike BFS, DFS, or A*, Hill Climbing does not store a frontier queue, visited set, "
                "or full search tree. It only maintains the current state and tests its immediate "
                "neighbors, making it a constant-memory O(1) algorithm."
            ),
        },
    ]
