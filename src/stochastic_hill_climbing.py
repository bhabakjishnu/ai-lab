"""Stochastic (First-Choice) Hill Climbing for 1D optimization (Question 40).

This module modifies classical Hill Climbing into **Stochastic / First-Choice
Hill Climbing** and evaluates it on the multimodal objective function:

    f(x) = x * sin(x)

Instead of generating and evaluating all neighbors on every step (Steepest
Ascent), Stochastic Hill Climbing samples **one** random neighbor within a
step radius at a time and moves immediately to the first neighbor that strictly
improves the objective value. Two termination guards prevent infinite loops:

1. ``max_fails``: maximum consecutive non-improving neighbor proposals.
2. ``max_iterations``: hard cap on total neighbor evaluations/iterations,
   bounding runtime to O(Iterations).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ObjectiveFunction = Callable[[float], float]
Bounds = Tuple[float, float]

DEFAULT_BOUNDS: Bounds = (0.0, 10.0)
DEFAULT_STEP_RADIUS: float = 0.5
DEFAULT_MAX_FAILS: int = 100
DEFAULT_MAX_ITERATIONS: int = 10_000
DEFAULT_RANDOM_SEED: int = 29
DEFAULT_STEEPEST_NEIGHBORS: int = 200
SAMPLE_OUTPUT: str = "Peak found at x = 7.97"


class TerminationReason(str, Enum):
    """Reason why a Stochastic or Steepest-Ascent Hill Climbing run ended."""

    MAX_FAILS_REACHED = "max_fails_reached"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    LOCAL_MAXIMUM_REACHED = "local_maximum_reached"


@dataclass(frozen=True)
class StochasticStep:
    """Immutable record of an accepted move during Stochastic Hill Climbing.

    Attributes:
        step: 1-based accepted move index.
        iteration: 1-based evaluation iteration at which the move occurred.
        previous_x: State before the move.
        previous_fx: Objective value before the move.
        current_x: Accepted neighbor state.
        current_fx: Accepted neighbor objective value.
        improvement: Strictly positive gain ``current_fx - previous_fx``.
        fails_before_move: Consecutive failed proposals immediately prior to this move.
    """

    step: int
    iteration: int
    previous_x: float
    previous_fx: float
    current_x: float
    current_fx: float
    improvement: float
    fails_before_move: int

    def to_dict(self) -> Dict[str, float | int]:
        """Return a JSON-serializable dictionary representation of this move."""
        return {
            "step": self.step,
            "iteration": self.iteration,
            "previous_x": self.previous_x,
            "previous_fx": self.previous_fx,
            "current_x": self.current_x,
            "current_fx": self.current_fx,
            "improvement": self.improvement,
            "fails_before_move": self.fails_before_move,
        }


@dataclass(frozen=True)
class StochasticHillClimbingResult:
    """Complete execution summary and trajectory for Stochastic Hill Climbing.

    Attributes:
        start_x: Initial coordinate.
        start_fx: Objective value at ``start_x``.
        best_x: Peak coordinate reached.
        best_fx: Peak objective value reached.
        step_radius: Neighborhood sampling radius ``[-step_radius, +step_radius]``.
        max_fails: Configured consecutive failure limit.
        max_iterations: Configured hard iteration cap.
        iterations: Total neighbor proposals evaluated.
        accepted_moves: Number of strictly improving transitions taken.
        total_fails: Cumulative rejected proposals across the run.
        consecutive_fails_at_stop: Consecutive rejections when the run ended.
        function_evaluations: Total objective evaluations (initial + iterations).
        termination_reason: Enum explaining why the loop stopped.
        elapsed_seconds: Wall-clock duration in seconds.
        history: Ordered list of accepted states beginning with ``start_x``.
        steps: Detailed log of each accepted transition.
    """

    start_x: float
    start_fx: float
    best_x: float
    best_fx: float
    step_radius: float
    max_fails: int
    max_iterations: int
    iterations: int
    accepted_moves: int
    total_fails: int
    consecutive_fails_at_stop: int
    function_evaluations: int
    termination_reason: TerminationReason
    elapsed_seconds: float
    history: List[Tuple[float, float]]
    steps: List[StochasticStep]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "start_x": self.start_x,
            "start_fx": self.start_fx,
            "best_x": self.best_x,
            "best_fx": self.best_fx,
            "step_radius": self.step_radius,
            "max_fails": self.max_fails,
            "max_iterations": self.max_iterations,
            "iterations": self.iterations,
            "accepted_moves": self.accepted_moves,
            "total_fails": self.total_fails,
            "consecutive_fails_at_stop": self.consecutive_fails_at_stop,
            "function_evaluations": self.function_evaluations,
            "termination_reason": self.termination_reason.value,
            "elapsed_seconds": self.elapsed_seconds,
            "formatted_output": format_sample_output(self),
            "history": [[x, fx] for x, fx in self.history],
            "steps": [step.to_dict() for step in self.steps],
        }


@dataclass(frozen=True)
class AlgorithmBenchmarkEntry:
    """Aggregated performance summary for one local search strategy."""

    algorithm: str
    trials: int
    avg_elapsed_ms: float
    total_elapsed_ms: float
    avg_evaluations: float
    avg_accepted_moves: float
    avg_best_fx: float
    best_overall_x: float
    best_overall_fx: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this entry."""
        return {
            "algorithm": self.algorithm,
            "trials": self.trials,
            "avg_elapsed_ms": self.avg_elapsed_ms,
            "total_elapsed_ms": self.total_elapsed_ms,
            "avg_evaluations": self.avg_evaluations,
            "avg_accepted_moves": self.avg_accepted_moves,
            "avg_best_fx": self.avg_best_fx,
            "best_overall_x": self.best_overall_x,
            "best_overall_fx": self.best_overall_fx,
        }


@dataclass(frozen=True)
class StochasticVsSteepestComparison:
    """Benchmark comparison between Stochastic and Steepest-Ascent Hill Climbing."""

    stochastic: AlgorithmBenchmarkEntry
    steepest_ascent: AlgorithmBenchmarkEntry
    steepest_neighbors_per_step: int
    speedup_ratio: float
    evaluation_ratio: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of the comparison."""
        return {
            "stochastic": self.stochastic.to_dict(),
            "steepest_ascent": self.steepest_ascent.to_dict(),
            "steepest_neighbors_per_step": self.steepest_neighbors_per_step,
            "speedup_ratio": self.speedup_ratio,
            "evaluation_ratio": self.evaluation_ratio,
        }


def objective_function(x: float) -> float:
    """Evaluate the Question 40 objective function ``f(x) = x * sin(x)``."""
    if not math.isfinite(x):
        raise ValueError("x must be a finite number")
    return x * math.sin(x)


def _validate_bounds(bounds: Optional[Bounds]) -> Optional[Bounds]:
    """Validate optional ``(min_x, max_x)`` domain bounds."""
    if bounds is None:
        return None
    if len(bounds) != 2 or not all(math.isfinite(bound) for bound in bounds):
        raise ValueError("bounds must contain exactly two finite numbers")
    if bounds[0] >= bounds[1]:
        raise ValueError("bounds must satisfy min_x < max_x")
    return (float(bounds[0]), float(bounds[1]))


def _validate_common_parameters(
    step_radius: float,
    max_iterations: int,
    bounds: Optional[Bounds],
    start_x: Optional[float],
) -> None:
    """Validate shared numeric parameters for 1D hill climbing variants."""
    if not math.isfinite(step_radius) or step_radius <= 0:
        raise ValueError("step_radius must be a finite positive number")
    if isinstance(max_iterations, bool) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    validated_bounds = _validate_bounds(bounds)
    if start_x is not None:
        if not math.isfinite(start_x):
            raise ValueError("start_x must be a finite number")
        if validated_bounds is not None and not (
            validated_bounds[0] <= start_x <= validated_bounds[1]
        ):
            raise ValueError(
                f"start_x ({start_x}) must lie within bounds {validated_bounds}"
            )


def _clamp_to_bounds(x: float, bounds: Optional[Bounds]) -> float:
    """Clamp ``x`` to ``bounds`` when domain boundaries are configured."""
    if bounds is None:
        return x
    return min(bounds[1], max(bounds[0], x))


def _resolve_start_x(
    start_x: Optional[float],
    bounds: Optional[Bounds],
    rng: random.Random,
) -> float:
    """Return an explicit start coordinate or sample one inside ``bounds``."""
    if start_x is not None:
        return float(start_x)
    low, high = bounds if bounds is not None else DEFAULT_BOUNDS
    return rng.uniform(low, high)


def generate_random_neighbor(
    x: float,
    step_radius: float = DEFAULT_STEP_RADIUS,
    bounds: Optional[Bounds] = DEFAULT_BOUNDS,
    rng: Optional[random.Random] = None,
) -> float:
    """Sample a single random neighbor within ``[x - step_radius, x + step_radius]``.

    Unlike Steepest Ascent, which constructs the entire neighborhood at once,
    this helper draws exactly one perturbation so Stochastic Hill Climbing
    evaluates candidates lazily one by one.
    """
    if not math.isfinite(x):
        raise ValueError("x must be a finite number")
    if not math.isfinite(step_radius) or step_radius <= 0:
        raise ValueError("step_radius must be a finite positive number")
    validated_bounds = _validate_bounds(bounds)

    generator = rng if rng is not None else random.Random()
    low = x - step_radius
    high = x + step_radius
    if validated_bounds is not None:
        low = max(validated_bounds[0], low)
        high = min(validated_bounds[1], high)
    return generator.uniform(low, high)


def stochastic_hill_climbing(
    start_x: Optional[float] = None,
    step_radius: float = DEFAULT_STEP_RADIUS,
    max_fails: int = DEFAULT_MAX_FAILS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    bounds: Optional[Bounds] = DEFAULT_BOUNDS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
) -> StochasticHillClimbingResult:
    """Maximize ``objective_fn`` using First-Choice (Stochastic) Hill Climbing.

    At each iteration, a single random neighbor is drawn from
    ``[current_x - step_radius, current_x + step_radius]`` (clipped to
    ``bounds`` when provided). If its objective value strictly exceeds
    ``current_fx``, the search immediately moves there and resets the
    consecutive failure counter. Otherwise, the failure counter increments until
    either ``max_fails`` consecutive rejections occur or ``max_iterations``
    evaluations are reached.
    """
    _validate_common_parameters(step_radius, max_iterations, bounds, start_x)
    if isinstance(max_fails, bool) or max_fails < 1:
        raise ValueError("max_fails must be a positive integer")
    validated_bounds = _validate_bounds(bounds)

    rng = random.Random(seed)
    t_start = time.perf_counter()

    current_x = _clamp_to_bounds(
        _resolve_start_x(start_x, validated_bounds, rng), validated_bounds
    )
    current_fx = float(objective_fn(current_x))
    initial_x, initial_fx = current_x, current_fx

    history: List[Tuple[float, float]] = [(current_x, current_fx)]
    steps: List[StochasticStep] = []

    iterations = 0
    consecutive_fails = 0
    total_fails = 0
    function_evaluations = 1

    while consecutive_fails < max_fails and iterations < max_iterations:
        iterations += 1
        neighbor_x = generate_random_neighbor(
            current_x,
            step_radius=step_radius,
            bounds=validated_bounds,
            rng=rng,
        )
        neighbor_fx = float(objective_fn(neighbor_x))
        function_evaluations += 1

        if neighbor_fx > current_fx:
            steps.append(
                StochasticStep(
                    step=len(steps) + 1,
                    iteration=iterations,
                    previous_x=current_x,
                    previous_fx=current_fx,
                    current_x=neighbor_x,
                    current_fx=neighbor_fx,
                    improvement=neighbor_fx - current_fx,
                    fails_before_move=consecutive_fails,
                )
            )
            current_x = neighbor_x
            current_fx = neighbor_fx
            history.append((current_x, current_fx))
            consecutive_fails = 0
        else:
            consecutive_fails += 1
            total_fails += 1

    termination_reason = (
        TerminationReason.MAX_FAILS_REACHED
        if consecutive_fails >= max_fails
        else TerminationReason.MAX_ITERATIONS_REACHED
    )
    elapsed_seconds = time.perf_counter() - t_start

    return StochasticHillClimbingResult(
        start_x=initial_x,
        start_fx=initial_fx,
        best_x=current_x,
        best_fx=current_fx,
        step_radius=step_radius,
        max_fails=max_fails,
        max_iterations=max_iterations,
        iterations=iterations,
        accepted_moves=len(steps),
        total_fails=total_fails,
        consecutive_fails_at_stop=consecutive_fails,
        function_evaluations=function_evaluations,
        termination_reason=termination_reason,
        elapsed_seconds=elapsed_seconds,
        history=history,
        steps=steps,
    )


def _sample_discrete_neighborhood(
    x: float,
    step_radius: float,
    num_neighbors: int,
    bounds: Optional[Bounds],
) -> List[float]:
    """Generate ``num_neighbors`` evenly spaced candidates in ``[-step_radius, +step_radius]``."""
    if num_neighbors == 2:
        offsets = [-step_radius, step_radius]
    else:
        # Evenly cover [-step_radius, +step_radius], omitting zero offset.
        half = num_neighbors // 2
        offsets = [
            (i / half) * step_radius
            for i in range(-half, half + 1)
            if i != 0
        ]
        if len(offsets) < num_neighbors:
            offsets.append(step_radius / (half + 1))

    candidates: List[float] = []
    seen = set()
    for offset in offsets:
        candidate = _clamp_to_bounds(x + offset, bounds)
        if candidate != x and candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return candidates


def steepest_ascent_hill_climbing(
    start_x: Optional[float] = None,
    step_radius: float = DEFAULT_STEP_RADIUS,
    num_neighbors: int = DEFAULT_STEEPEST_NEIGHBORS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    bounds: Optional[Bounds] = DEFAULT_BOUNDS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
) -> StochasticHillClimbingResult:
    """Maximize ``objective_fn`` by evaluating all ``num_neighbors`` per step.

    Provided for the Question 40 optional challenge comparing Steepest Ascent
    against Stochastic (First-Choice) Hill Climbing.
    """
    _validate_common_parameters(step_radius, max_iterations, bounds, start_x)
    if isinstance(num_neighbors, bool) or num_neighbors < 2:
        raise ValueError("num_neighbors must be an integer >= 2")
    validated_bounds = _validate_bounds(bounds)

    rng = random.Random(seed)
    t_start = time.perf_counter()

    current_x = _clamp_to_bounds(
        _resolve_start_x(start_x, validated_bounds, rng), validated_bounds
    )
    current_fx = float(objective_fn(current_x))
    initial_x, initial_fx = current_x, current_fx

    history: List[Tuple[float, float]] = [(current_x, current_fx)]
    steps: List[StochasticStep] = []

    iterations = 0
    function_evaluations = 1
    termination_reason = TerminationReason.LOCAL_MAXIMUM_REACHED

    while iterations < max_iterations:
        iterations += 1
        neighbors = _sample_discrete_neighborhood(
            current_x, step_radius, num_neighbors, validated_bounds
        )
        if not neighbors:
            break

        best_neighbor = current_x
        best_neighbor_fx = current_fx
        for candidate_x in neighbors:
            candidate_fx = float(objective_fn(candidate_x))
            function_evaluations += 1
            if candidate_fx > best_neighbor_fx:
                best_neighbor = candidate_x
                best_neighbor_fx = candidate_fx

        if best_neighbor_fx <= current_fx:
            termination_reason = TerminationReason.LOCAL_MAXIMUM_REACHED
            break

        steps.append(
            StochasticStep(
                step=len(steps) + 1,
                iteration=iterations,
                previous_x=current_x,
                previous_fx=current_fx,
                current_x=best_neighbor,
                current_fx=best_neighbor_fx,
                improvement=best_neighbor_fx - current_fx,
                fails_before_move=0,
            )
        )
        current_x = best_neighbor
        current_fx = best_neighbor_fx
        history.append((current_x, current_fx))
    else:
        termination_reason = TerminationReason.MAX_ITERATIONS_REACHED

    elapsed_seconds = time.perf_counter() - t_start

    return StochasticHillClimbingResult(
        start_x=initial_x,
        start_fx=initial_fx,
        best_x=current_x,
        best_fx=current_fx,
        step_radius=step_radius,
        max_fails=num_neighbors,
        max_iterations=max_iterations,
        iterations=iterations,
        accepted_moves=len(steps),
        total_fails=0,
        consecutive_fails_at_stop=0,
        function_evaluations=function_evaluations,
        termination_reason=termination_reason,
        elapsed_seconds=elapsed_seconds,
        history=history,
        steps=steps,
    )


def _aggregate_benchmark(
    algorithm: str, results: Sequence[StochasticHillClimbingResult]
) -> AlgorithmBenchmarkEntry:
    """Compute summary statistics across a list of hill climbing trials."""
    count = len(results)
    total_ms = sum(item.elapsed_seconds * 1000.0 for item in results)
    best_trial = max(results, key=lambda item: item.best_fx)
    return AlgorithmBenchmarkEntry(
        algorithm=algorithm,
        trials=count,
        avg_elapsed_ms=total_ms / count,
        total_elapsed_ms=total_ms,
        avg_evaluations=sum(item.function_evaluations for item in results) / count,
        avg_accepted_moves=sum(item.accepted_moves for item in results) / count,
        avg_best_fx=sum(item.best_fx for item in results) / count,
        best_overall_x=best_trial.best_x,
        best_overall_fx=best_trial.best_fx,
    )


def compare_stochastic_vs_steepest(
    trials: int = 25,
    step_radius: float = DEFAULT_STEP_RADIUS,
    max_fails: int = DEFAULT_MAX_FAILS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    steepest_neighbors: int = DEFAULT_STEEPEST_NEIGHBORS,
    bounds: Bounds = DEFAULT_BOUNDS,
    seed: int = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
) -> StochasticVsSteepestComparison:
    """Benchmark Stochastic vs Steepest-Ascent Hill Climbing from identical starts.

    Each trial draws a shared random starting point inside ``bounds`` so both
    algorithms traverse the same basin of attraction, giving a fair comparison
    of wall-clock runtime, function evaluations, and peak quality.
    """
    if isinstance(trials, bool) or trials < 1:
        raise ValueError("trials must be a positive integer")
    validated_bounds = _validate_bounds(bounds)
    assert validated_bounds is not None

    start_rng = random.Random(seed)
    starts = [
        start_rng.uniform(validated_bounds[0], validated_bounds[1])
        for _ in range(trials)
    ]

    stochastic_results = [
        stochastic_hill_climbing(
            start_x=start,
            step_radius=step_radius,
            max_fails=max_fails,
            max_iterations=max_iterations,
            bounds=validated_bounds,
            seed=seed + idx,
            objective_fn=objective_fn,
        )
        for idx, start in enumerate(starts)
    ]
    steepest_results = [
        steepest_ascent_hill_climbing(
            start_x=start,
            step_radius=step_radius,
            num_neighbors=steepest_neighbors,
            max_iterations=max_iterations,
            bounds=validated_bounds,
            seed=seed + idx,
            objective_fn=objective_fn,
        )
        for idx, start in enumerate(starts)
    ]

    stochastic_entry = _aggregate_benchmark(
        "Stochastic (First-Choice)", stochastic_results
    )
    steepest_entry = _aggregate_benchmark(
        f"Steepest Ascent (k={steepest_neighbors})", steepest_results
    )
    speedup_ratio = (
        steepest_entry.total_elapsed_ms / stochastic_entry.total_elapsed_ms
        if stochastic_entry.total_elapsed_ms > 0
        else 1.0
    )
    evaluation_ratio = (
        steepest_entry.avg_evaluations / stochastic_entry.avg_evaluations
        if stochastic_entry.avg_evaluations > 0
        else 1.0
    )

    return StochasticVsSteepestComparison(
        stochastic=stochastic_entry,
        steepest_ascent=steepest_entry,
        steepest_neighbors_per_step=steepest_neighbors,
        speedup_ratio=speedup_ratio,
        evaluation_ratio=evaluation_ratio,
    )


def format_sample_output(result: StochasticHillClimbingResult) -> str:
    """Format the discovered peak in the syllabus sample format."""
    return f"Peak found at x = {result.best_x:.2f}"


def format_climb_trace(
    result: StochasticHillClimbingResult, max_rows: int = 30
) -> str:
    """Render a readable tabular summary and accepted-move trace."""
    lines = [
        "======================================================================",
        "STOCHASTIC HILL CLIMBING (FIRST-CHOICE LOCAL SEARCH) ON f(x)=x*sin(x)",
        "======================================================================",
        f"Start State          : x = {result.start_x:.6f}, f(x) = {result.start_fx:.6f}",
        f"Peak Found           : x = {result.best_x:.6f}, f(x) = {result.best_fx:.6f}",
        f"Sample Format        : {format_sample_output(result)}",
        f"Step Radius          : +/-{result.step_radius}",
        f"Max Fails Limit      : {result.max_fails}",
        f"Max Iterations Limit : {result.max_iterations}",
        f"Total Iterations     : {result.iterations}",
        f"Accepted Moves       : {result.accepted_moves}",
        f"Total Failed Trials  : {result.total_fails}",
        f"Function Evaluations : {result.function_evaluations}",
        f"Termination Reason   : {result.termination_reason.value}",
        f"Elapsed Time         : {result.elapsed_seconds * 1000:.3f} ms",
        "----------------------------------------------------------------------",
        "Accepted Climb Trajectory:",
        f"{'Move':>4}  {'Iter':>6}  {'x_prev':>10}  {'x_new':>10}  {'f(x_new)':>11}  {'Gain':>9}  {'Fails':>5}",
    ]

    steps_to_show = result.steps
    omitted = 0
    if len(result.steps) > max_rows:
        head = max_rows // 2
        tail = max_rows - head
        steps_to_show = list(result.steps[:head]) + list(result.steps[-tail:])
        omitted = len(result.steps) - max_rows

    for index, step in enumerate(steps_to_show):
        if omitted and index == max_rows // 2:
            lines.append(f"  ... ({omitted} intermediate accepted moves omitted) ...")
        lines.append(
            f"{step.step:>4}  {step.iteration:>6}  {step.previous_x:>10.4f}  "
            f"{step.current_x:>10.4f}  {step.current_fx:>11.4f}  "
            f"{step.improvement:>9.4f}  {step.fails_before_move:>5}"
        )

    if not result.steps:
        lines.append("  (No improving neighbor found within max_fails limit.)")

    lines.append("======================================================================")
    return "\n".join(lines)


def format_comparison_table(comparison: StochasticVsSteepestComparison) -> str:
    """Format the Stochastic vs. Steepest-Ascent benchmark as an ASCII table."""
    s = comparison.stochastic
    a = comparison.steepest_ascent
    lines = [
        "======================================================================",
        f"STOCHASTIC VS. STEEPEST ASCENT BENCHMARK ({s.trials} SHARED-START TRIALS)",
        "======================================================================",
        f"{'Algorithm':<30} {'Avg ms':>9} {'Avg Evals':>10} {'Avg Moves':>10} {'Avg Peak':>10} {'Best x':>8}",
        "-" * 70,
        f"{s.algorithm:<30} {s.avg_elapsed_ms:>9.4f} {s.avg_evaluations:>10.2f} "
        f"{s.avg_accepted_moves:>10.2f} {s.avg_best_fx:>10.4f} {s.best_overall_x:>8.4f}",
        f"{a.algorithm:<30} {a.avg_elapsed_ms:>9.4f} {a.avg_evaluations:>10.2f} "
        f"{a.avg_accepted_moves:>10.2f} {a.avg_best_fx:>10.4f} {a.best_overall_x:>8.4f}",
        "-" * 70,
        f"Evaluation Ratio (Steepest / Stochastic) : {comparison.evaluation_ratio:.2f}x",
        f"Runtime Speedup  (Steepest / Stochastic) : {comparison.speedup_ratio:.2f}x",
        f"Note: Steepest Ascent evaluates all k={comparison.steepest_neighbors_per_step} neighbors per step;",
        "      Stochastic evaluates 1 random neighbor at a time (O(1) per attempt).",
        "======================================================================",
    ]
    return "\n".join(lines)


def format_ascii_climb_plot(
    result: StochasticHillClimbingResult,
    bounds: Bounds = DEFAULT_BOUNDS,
    objective_fn: ObjectiveFunction = objective_function,
    width: int = 64,
    height: int = 16,
) -> str:
    """Render an ASCII landscape of ``f(x)`` overlaid with the climb path."""
    validated_bounds = _validate_bounds(bounds)
    assert validated_bounds is not None
    low, high = validated_bounds

    xs = [low + (high - low) * i / (width - 1) for i in range(width)]
    ys = [float(objective_fn(x)) for x in xs]
    all_ys = ys + [fx for _, fx in result.history]
    y_min = min(all_ys)
    y_max = max(all_ys)
    span = y_max - y_min if y_max > y_min else 1.0

    grid = [[" " for _ in range(width)] for _ in range(height)]

    def to_col(x_val: float) -> int:
        ratio = (x_val - low) / (high - low)
        return max(0, min(width - 1, round(ratio * (width - 1))))

    def to_row(y_val: float) -> int:
        ratio = (y_val - y_min) / span
        return max(0, min(height - 1, height - 1 - round(ratio * (height - 1))))

    for col, y_val in enumerate(ys):
        grid[to_row(y_val)][col] = "."
    for x_val, y_val in result.history:
        grid[to_row(y_val)][to_col(x_val)] = "*"
    grid[to_row(result.start_fx)][to_col(result.start_x)] = "S"
    grid[to_row(result.best_fx)][to_col(result.best_x)] = "P"

    lines = [
        f"ASCII Climb Trajectory on [{low:.1f}, {high:.1f}] (S=Start, *=Move, P=Peak):",
        f"{y_max:>7.2f} |" + "".join(grid[0]),
    ]
    for row in grid[1:-1]:
        lines.append("        |" + "".join(row))
    lines.append(f"{y_min:>7.2f} |" + "".join(grid[-1]))
    lines.append("        +" + "-" * width)
    lines.append(f"        {low:<8.2f}{' ' * (width - 16)}{high:>8.2f}")
    return "\n".join(lines)


def plot_stochastic_hill_climbing(
    result: StochasticHillClimbingResult,
    bounds: Bounds = DEFAULT_BOUNDS,
    objective_fn: ObjectiveFunction = objective_function,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot ``f(x) = x * sin(x)`` and the accepted stochastic climb trajectory."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    validated_bounds = _validate_bounds(bounds)
    assert validated_bounds is not None
    x_grid = np.linspace(validated_bounds[0], validated_bounds[1], 400)
    y_grid = [float(objective_fn(float(val))) for val in x_grid]

    path_x = [point[0] for point in result.history]
    path_y = [point[1] for point in result.history]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x_grid, y_grid, color="steelblue", linewidth=2.0, label="f(x) = x * sin(x)")
    ax.plot(
        path_x,
        path_y,
        "o-",
        color="crimson",
        markersize=4,
        linewidth=1.3,
        label=f"Accepted moves ({result.accepted_moves})",
    )
    ax.scatter(
        [result.start_x],
        [result.start_fx],
        color="darkorange",
        s=90,
        zorder=5,
        label=f"Start ({result.start_x:.2f}, {result.start_fx:.2f})",
    )
    ax.scatter(
        [result.best_x],
        [result.best_fx],
        color="darkgreen",
        marker="*",
        s=150,
        zorder=6,
        label=f"Peak ({result.best_x:.2f}, {result.best_fx:.2f})",
    )
    ax.set_title("Stochastic (First-Choice) Hill Climbing on f(x) = x * sin(x)")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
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
    """Return structured theoretical notes for Question 40."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: STOCHASTIC HILL CLIMBING",
            "======================================================================",
            "1. First-Choice Hill Climbing:",
            "   Instead of enumerating all neighbors and picking the single steepest",
            "   improvement, Stochastic Hill Climbing samples one random neighbor",
            "   within [-step_radius, +step_radius] and immediately accepts the",
            "   first candidate where f(neighbor) > f(current).",
            "",
            "2. Preventing Infinite Loops:",
            "   In continuous spaces there are infinitely many neighbors near a peak.",
            "   Limiting consecutive non-improving proposals (max_fails) and total",
            "   iterations (max_iterations) guarantees termination in O(Iterations).",
            "",
            "3. Efficiency vs. Optimality Trade-off:",
            "   - Steepest Ascent evaluates O(k) neighbors per move, which becomes",
            "     prohibitive when branching factor or dimensionality d grows (O(3^d)).",
            "   - First-Choice evaluates O(1) neighbor per attempt and often climbs",
            "     much faster when many neighbors are uphill, trading deterministic",
            "     per-step optimality for dramatic evaluation savings.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and concise model answers."""
    return [
        {
            "question": "Why use Stochastic Hill Climbing over Steepest Ascent?",
            "answer": (
                "When the neighborhood size is very large or infinite (continuous "
                "domains), evaluating every neighbor before taking a single step is "
                "slow. First-choice stochastic hill climbing moves as soon as it "
                "finds any uphill neighbor, reducing evaluations per move."
            ),
        },
        {
            "question": "How does search space dimensionality affect Hill Climbing?",
            "answer": (
                "In d dimensions, an orthogonal neighborhood has 2d candidates and a "
                "full Moore/grid neighborhood has 3^d - 1 candidates. Steepest Ascent "
                "scales exponentially or linearly per step with d, whereas Stochastic "
                "Hill Climbing still samples one random vector per proposal."
            ),
        },
        {
            "question": "Why are max_fails and max_iterations both important?",
            "answer": (
                "Because continuous sampling never exhausts a finite neighbor list, "
                "max_fails detects convergence near a peak (consecutive rejections) "
                "and max_iterations caps total runtime at O(Iterations)."
            ),
        },
        {
            "question": "Why can Stochastic Hill Climbing find 2.03 instead of 7.97 on f(x)=x*sin(x)?",
            "answer": (
                "f(x) = x*sin(x) is multimodal on [0, 10] with a smaller local peak "
                "near x = 2.03 (f ≈ 1.82) and a higher peak near x = 7.98 (f ≈ 7.92). "
                "Because hill climbing is greedy and local, the basin of the starting "
                "point determines which peak it climbs."
            ),
        },
    ]
