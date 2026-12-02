"""Random-Restart Hill Climbing for 1D Optimization (Question 41).

This module solves the local-maxima trap of standard Hill Climbing on a highly
erratic, multimodal 1D landscape over the bounded domain ``[0, 10]``:

    f(x) = 0.9 * cos(4 * (x - 5.15))
         + 0.5 * cos(7 * (x - 5.15))
         + 0.5 * exp(-0.15 * (x - 5.15)^2)

Over ``[0, 10]``, this function exhibits 11 distinct peaks (10 local maxima
ranging from ~0.22 to ~1.50 and a unique global maximum at ``x = 5.15`` with
``f(x) = 1.9``). Because standard Hill Climbing only accepts uphill moves
within its immediate neighborhood, any single run gets trapped on whichever
local peak owns its starting basin.

Random-Restart Hill Climbing wraps basic Hill Climbing inside an outer loop of
``N`` independent runs from uniform random starting states in ``[0, 10]``,
tracking and returning the global best state discovered across all restarts.

Complexity:
    Time Complexity: ``O(N * Climb_Steps)`` where ``N`` is the number of
    restarts and ``Climb_Steps`` is bounded by ``max_steps`` per climb.
    Space Complexity: ``O(1)`` for state tracking (``O(N * Climb_Steps)`` if
    full per-restart histories are retained for plotting/inspection).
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
DEFAULT_RESTARTS: int = 50
DEFAULT_STEP_SIZE: float = 0.01
DEFAULT_MAX_STEPS: int = 5_000
DEFAULT_RANDOM_SEED: int = 42
TRUE_GLOBAL_MAX_X: float = 5.15
TRUE_GLOBAL_MAX_FX: float = 1.9
SAMPLE_OUTPUT: str = "Global max found at x = 5.15, f(x) = 1.9"


class TerminationReason(str, Enum):
    """Reason why a single Hill Climbing run terminated."""

    LOCAL_MAXIMUM_REACHED = "local_maximum_reached"
    MAX_STEPS_REACHED = "max_steps_reached"


@dataclass(frozen=True)
class ClimbResult:
    """Immutable outcome of a single bounded 1D Hill Climbing run.

    Attributes:
        restart_index: 1-based restart identifier.
        start_x: Initial coordinate in ``bounds``.
        start_fx: Objective value at ``start_x``.
        best_x: Final local maximum coordinate reached.
        best_fx: Final objective value at ``best_x``.
        steps: Number of uphill moves taken.
        function_evaluations: Total objective function calls made in this run.
        termination_reason: Why the local climb stopped.
        history: Ordered ``(x, f(x))`` trajectory starting from ``start_x``.
        elapsed_seconds: Wall-clock duration in seconds.
    """

    restart_index: int
    start_x: float
    start_fx: float
    best_x: float
    best_fx: float
    steps: int
    function_evaluations: int
    termination_reason: TerminationReason
    history: List[Tuple[float, float]]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this climb."""
        return {
            "restart_index": self.restart_index,
            "start_x": self.start_x,
            "start_fx": self.start_fx,
            "best_x": self.best_x,
            "best_fx": self.best_fx,
            "steps": self.steps,
            "function_evaluations": self.function_evaluations,
            "termination_reason": self.termination_reason.value,
            "elapsed_seconds": self.elapsed_seconds,
            "history": [[x, fx] for x, fx in self.history],
        }


@dataclass(frozen=True)
class GlobalBestUpdate:
    """Record of an iteration where Random-Restart improved the global best."""

    restart_index: int
    start_x: float
    peak_x: float
    peak_fx: float

    def to_dict(self) -> Dict[str, float | int]:
        """Return a JSON-serializable dictionary representation of this update."""
        return {
            "restart_index": self.restart_index,
            "start_x": self.start_x,
            "peak_x": self.peak_x,
            "peak_fx": self.peak_fx,
        }


@dataclass(frozen=True)
class RandomRestartResult:
    """Complete summary across all ``N`` restarts of Random-Restart Hill Climbing.

    Attributes:
        num_restarts: Number of independent climbs executed (``N``).
        bounds: Inclusive search domain ``(low, high)``.
        step_size: Fixed step size used by basic hill climbing.
        max_steps: Safety cap on uphill steps per climb.
        global_best_x: Coordinate of the overall maximum found.
        global_best_fx: Objective value of the overall maximum found.
        best_restart_index: 1-based index of the restart that achieved the best peak.
        best_climb: Full ``ClimbResult`` for the winning restart.
        restarts: Ordered list of all ``N`` individual ``ClimbResult`` runs.
        distinct_peaks: Deduplicated ``(x, f(x))`` peaks found across restarts,
            sorted descending by ``f(x)``.
        global_best_progression: History of improvements to the global best state.
        total_steps: Sum of uphill moves across all restarts.
        total_evaluations: Sum of objective evaluations across all restarts.
        elapsed_seconds: Total wall-clock duration in seconds.
    """

    num_restarts: int
    bounds: Bounds
    step_size: float
    max_steps: int
    global_best_x: float
    global_best_fx: float
    best_restart_index: int
    best_climb: ClimbResult
    restarts: List[ClimbResult]
    distinct_peaks: List[Tuple[float, float]]
    global_best_progression: List[GlobalBestUpdate]
    total_steps: int
    total_evaluations: int
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "num_restarts": self.num_restarts,
            "bounds": [self.bounds[0], self.bounds[1]],
            "step_size": self.step_size,
            "max_steps": self.max_steps,
            "global_best_x": self.global_best_x,
            "global_best_fx": self.global_best_fx,
            "best_restart_index": self.best_restart_index,
            "formatted_output": format_sample_output(self),
            "total_steps": self.total_steps,
            "total_evaluations": self.total_evaluations,
            "elapsed_seconds": self.elapsed_seconds,
            "distinct_peaks": [[px, pfx] for px, pfx in self.distinct_peaks],
            "global_best_progression": [
                update.to_dict() for update in self.global_best_progression
            ],
            "restarts": [climb.to_dict() for climb in self.restarts],
        }


def _validate_finite_float(value: float, name: str) -> float:
    """Validate that ``value`` is a real, finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return numeric


def _validate_positive_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite float strictly greater than zero."""
    numeric = _validate_finite_float(value, name)
    if numeric <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return numeric


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_bounds(bounds: Sequence[float]) -> Bounds:
    """Validate a 2-element inclusive domain ``(low, high)`` with ``low < high``."""
    if len(bounds) != 2:
        raise ValueError(f"bounds must have length 2, got {bounds!r}")
    low = _validate_finite_float(bounds[0], "bounds[0]")
    high = _validate_finite_float(bounds[1], "bounds[1]")
    if low >= high:
        raise ValueError(f"bounds must satisfy low < high, got {bounds!r}")
    return (low, high)


def objective_function(x: float) -> float:
    """Evaluate the erratic multimodal 1D objective function on ``[0, 10]``.

    Formula:
        f(x) = 0.9 * cos(4 * (x - 5.15))
             + 0.5 * cos(7 * (x - 5.15))
             + 0.5 * exp(-0.15 * (x - 5.15)^2)

    This landscape has 11 peaks across ``[0, 10]``, creating strong local-maxima
    traps while preserving a single global maximum at ``x = 5.15, f(x) = 1.9``.
    """
    val = _validate_finite_float(x, "x")
    offset = val - TRUE_GLOBAL_MAX_X
    return (
        0.9 * math.cos(4.0 * offset)
        + 0.5 * math.cos(7.0 * offset)
        + 0.5 * math.exp(-0.15 * offset * offset)
    )


def _generate_bounded_neighbors(x: float, step_size: float, bounds: Bounds) -> List[float]:
    """Generate immediate left/right neighbors clamped to ``bounds``."""
    low, high = bounds
    neighbors: List[float] = []
    if x > low:
        neighbors.append(max(low, x - step_size))
    if x < high:
        neighbors.append(min(high, x + step_size))
    return neighbors


def basic_hill_climbing(
    start_x: float,
    step_size: float = DEFAULT_STEP_SIZE,
    bounds: Bounds = DEFAULT_BOUNDS,
    max_steps: int = DEFAULT_MAX_STEPS,
    objective_fn: ObjectiveFunction = objective_function,
    restart_index: int = 1,
) -> ClimbResult:
    """Run bounded 1D Hill Climbing from ``start_x`` until reaching a local maximum.

    At each iteration, this function evaluates the immediate bounded neighbors
    ``x - step_size`` and ``x + step_size`` and moves to the highest-scoring
    neighbor only if it strictly improves ``f(x)``.

    Args:
        start_x: Initial point within ``bounds``.
        step_size: Positive displacement for neighbor generation.
        bounds: Inclusive ``(low, high)`` domain bounds.
        max_steps: Hard upper limit on accepted uphill steps.
        objective_fn: Callable objective function ``f(x) -> float``.
        restart_index: 1-based identifier of the restart owning this climb.

    Returns:
        ``ClimbResult`` detailing the start point, peak found, and trajectory.
    """
    validated_bounds = _validate_bounds(bounds)
    validated_step = _validate_positive_float(step_size, "step_size")
    validated_max_steps = _validate_positive_int(max_steps, "max_steps")
    validated_restart_idx = _validate_positive_int(restart_index, "restart_index")
    current_x = _validate_finite_float(start_x, "start_x")

    low, high = validated_bounds
    if not (low <= current_x <= high):
        raise ValueError(
            f"start_x={current_x} must lie within bounds [{low}, {high}]"
        )

    start_time = time.perf_counter()
    current_fx = float(objective_fn(current_x))
    evaluations = 1
    history: List[Tuple[float, float]] = [(current_x, current_fx)]
    steps = 0
    termination = TerminationReason.LOCAL_MAXIMUM_REACHED

    while steps < validated_max_steps:
        neighbors = _generate_bounded_neighbors(current_x, validated_step, validated_bounds)
        if not neighbors:
            break

        best_neighbor_x = current_x
        best_neighbor_fx = current_fx
        for candidate_x in neighbors:
            candidate_fx = float(objective_fn(candidate_x))
            evaluations += 1
            if candidate_fx > best_neighbor_fx:
                best_neighbor_x = candidate_x
                best_neighbor_fx = candidate_fx

        if best_neighbor_fx > current_fx:
            current_x = best_neighbor_x
            current_fx = best_neighbor_fx
            steps += 1
            history.append((current_x, current_fx))
        else:
            termination = TerminationReason.LOCAL_MAXIMUM_REACHED
            break
    else:
        termination = TerminationReason.MAX_STEPS_REACHED

    elapsed = time.perf_counter() - start_time
    return ClimbResult(
        restart_index=validated_restart_idx,
        start_x=history[0][0],
        start_fx=history[0][1],
        best_x=current_x,
        best_fx=current_fx,
        steps=steps,
        function_evaluations=evaluations,
        termination_reason=termination,
        history=history,
        elapsed_seconds=elapsed,
    )


def _deduplicate_peaks(
    restarts: Sequence[ClimbResult],
    tolerance: float,
) -> List[Tuple[float, float]]:
    """Collapse nearby local maxima into distinct ``(x, f(x))`` peaks."""
    distinct: List[Tuple[float, float]] = []
    for climb in sorted(restarts, key=lambda item: item.best_fx, reverse=True):
        if all(abs(climb.best_x - peak_x) > tolerance for peak_x, _ in distinct):
            distinct.append((climb.best_x, climb.best_fx))
    return distinct


def random_restart_hill_climbing(
    num_restarts: int = DEFAULT_RESTARTS,
    step_size: float = DEFAULT_STEP_SIZE,
    bounds: Bounds = DEFAULT_BOUNDS,
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
    start_points: Optional[Sequence[float]] = None,
) -> RandomRestartResult:
    """Execute Random-Restart Hill Climbing for ``num_restarts`` trials.

    Runs ``basic_hill_climbing`` ``N`` times from independent uniform random
    starting points within ``bounds`` (or explicit ``start_points``), tracks
    the global maximum across every restart, and returns the overall best state.

    Args:
        num_restarts: Number of restarts ``N`` (positive integer).
        step_size: Fixed step size passed to ``basic_hill_climbing``.
        bounds: Bounded search domain ``[low, high]`` (default ``[0, 10]``).
        max_steps: Maximum uphill steps permitted per restart.
        seed: Optional random seed for reproducible starting points.
        objective_fn: Objective function ``f(x) -> float`` to maximize.
        start_points: Optional explicit sequence of ``N`` starting points.

    Returns:
        ``RandomRestartResult`` containing the global optimum and all climb runs.
    """
    validated_restarts = _validate_positive_int(num_restarts, "num_restarts")
    validated_bounds = _validate_bounds(bounds)
    validated_step = _validate_positive_float(step_size, "step_size")
    validated_max_steps = _validate_positive_int(max_steps, "max_steps")

    low, high = validated_bounds
    if start_points is not None:
        if len(start_points) != validated_restarts:
            raise ValueError(
                f"start_points length ({len(start_points)}) must match num_restarts ({validated_restarts})"
            )
        resolved_starts = [_validate_finite_float(pt, "start_point") for pt in start_points]
        for pt in resolved_starts:
            if not (low <= pt <= high):
                raise ValueError(f"start_point={pt} must lie within bounds [{low}, {high}]")
    else:
        rng = random.Random(seed)
        resolved_starts = [rng.uniform(low, high) for _ in range(validated_restarts)]

    start_time = time.perf_counter()
    restarts: List[ClimbResult] = []
    global_best_climb: Optional[ClimbResult] = None
    progression: List[GlobalBestUpdate] = []

    for idx, sx in enumerate(resolved_starts, start=1):
        climb = basic_hill_climbing(
            start_x=sx,
            step_size=validated_step,
            bounds=validated_bounds,
            max_steps=validated_max_steps,
            objective_fn=objective_fn,
            restart_index=idx,
        )
        restarts.append(climb)

        if global_best_climb is None or climb.best_fx > global_best_climb.best_fx:
            global_best_climb = climb
            progression.append(
                GlobalBestUpdate(
                    restart_index=idx,
                    start_x=climb.start_x,
                    peak_x=climb.best_x,
                    peak_fx=climb.best_fx,
                )
            )

    assert global_best_climb is not None
    elapsed = time.perf_counter() - start_time
    distinct_peaks = _deduplicate_peaks(restarts, tolerance=max(validated_step * 2.0, 1e-3))

    return RandomRestartResult(
        num_restarts=validated_restarts,
        bounds=validated_bounds,
        step_size=validated_step,
        max_steps=validated_max_steps,
        global_best_x=global_best_climb.best_x,
        global_best_fx=global_best_climb.best_fx,
        best_restart_index=global_best_climb.restart_index,
        best_climb=global_best_climb,
        restarts=restarts,
        distinct_peaks=distinct_peaks,
        global_best_progression=progression,
        total_steps=sum(c.steps for c in restarts),
        total_evaluations=sum(c.function_evaluations for c in restarts),
        elapsed_seconds=elapsed,
    )


def analyze_restart_convergence(
    restart_counts: Sequence[int] = (1, 5, 10, 25, 50),
    trials_per_count: int = 10,
    step_size: float = DEFAULT_STEP_SIZE,
    bounds: Bounds = DEFAULT_BOUNDS,
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: int = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
    global_target_x: float = TRUE_GLOBAL_MAX_X,
    target_tolerance: float = 0.05,
) -> List[Dict[str, object]]:
    """Measure global-optimum success rate and cost across restart budgets ``N``.

    Helps illustrate the viva topic *Cost of Random Restarts* and
    *Probabilistic Completeness* as ``N`` scales in ``O(N * Climb_Steps)``.
    """
    validated_trials = _validate_positive_int(trials_per_count, "trials_per_count")
    rows: List[Dict[str, object]] = []
    for n in restart_counts:
        validated_n = _validate_positive_int(n, "restart_count")
        trial_results = [
            random_restart_hill_climbing(
                num_restarts=validated_n,
                step_size=step_size,
                bounds=bounds,
                max_steps=max_steps,
                seed=seed + trial_idx * 101 + validated_n,
                objective_fn=objective_fn,
            )
            for trial_idx in range(validated_trials)
        ]
        successes = sum(
            1 for r in trial_results if abs(r.global_best_x - global_target_x) <= target_tolerance
        )
        rows.append(
            {
                "restarts": validated_n,
                "trials": validated_trials,
                "success_rate_pct": 100.0 * successes / validated_trials,
                "avg_best_fx": sum(r.global_best_fx for r in trial_results) / validated_trials,
                "avg_evaluations": sum(r.total_evaluations for r in trial_results) / validated_trials,
                "avg_steps": sum(r.total_steps for r in trial_results) / validated_trials,
                "avg_elapsed_ms": (
                    sum(r.elapsed_seconds for r in trial_results) / validated_trials
                ) * 1000.0,
            }
        )
    return rows


def format_sample_output(result: RandomRestartResult) -> str:
    """Format the overall result in the exact syllabus sample format."""
    return f"Global max found at x = {result.global_best_x:.2f}, f(x) = {result.global_best_fx:.1f}"


def format_restart_summary(result: RandomRestartResult, max_rows: int = 20) -> str:
    """Format a readable execution summary and per-restart table."""
    lines = [
        "======================================================================",
        "RANDOM-RESTART HILL CLIMBING (1D MULTIMODAL OPTIMIZATION)",
        "======================================================================",
        f"Domain Bounds        : [{result.bounds[0]:.2f}, {result.bounds[1]:.2f}]",
        f"Restarts (N)         : {result.num_restarts}",
        f"Step Size            : {result.step_size}",
        f"Global Max Found     : x = {result.global_best_x:.6f}, f(x) = {result.global_best_fx:.6f}",
        f"Sample Format        : {format_sample_output(result)}",
        f"Winning Restart      : #{result.best_restart_index} (started at x = {result.best_climb.start_x:.4f})",
        f"Distinct Peaks Found : {len(result.distinct_peaks)}",
        f"Total Climb Steps    : {result.total_steps}",
        f"Total Evaluations    : {result.total_evaluations}",
        f"Elapsed Time         : {result.elapsed_seconds * 1000:.3f} ms",
        "----------------------------------------------------------------------",
        "Global Best Progression:",
    ]
    for update in result.global_best_progression:
        lines.append(
            f"  Restart #{update.restart_index:<3} (start={update.start_x:>6.3f}) -> "
            f"x = {update.peak_x:>7.4f}, f(x) = {update.peak_fx:>7.4f}"
        )

    lines.extend(
        [
            "----------------------------------------------------------------------",
            f"Restart Outcomes (showing up to {max_rows} of {result.num_restarts}):",
            f"{'Run':>4}  {'Start x':>9}  {'Start f(x)':>10}  {'Peak x':>9}  {'Peak f(x)':>10}  {'Steps':>6}  {'Global?':>7}",
        ]
    )

    climbs_to_show = result.restarts
    omitted = 0
    if len(result.restarts) > max_rows:
        head = max_rows // 2
        tail = max_rows - head
        climbs_to_show = list(result.restarts[:head]) + list(result.restarts[-tail:])
        omitted = len(result.restarts) - max_rows

    for idx, climb in enumerate(climbs_to_show):
        if omitted and idx == max_rows // 2:
            lines.append(f"  ... ({omitted} intermediate restarts omitted) ...")
        is_best = "*" if climb.restart_index == result.best_restart_index else ""
        lines.append(
            f"{climb.restart_index:>4}  {climb.start_x:>9.4f}  {climb.start_fx:>10.4f}  "
            f"{climb.best_x:>9.4f}  {climb.best_fx:>10.4f}  {climb.steps:>6}  {is_best:>7}"
        )

    lines.append("======================================================================")
    return "\n".join(lines)


def format_convergence_table(rows: Sequence[Dict[str, object]]) -> str:
    """Format restart-budget convergence analysis as an ASCII table."""
    lines = [
        "======================================================================",
        "RANDOM-RESTART CONVERGENCE & COST ANALYSIS",
        "======================================================================",
        f"{'Restarts (N)':>12} {'Global Hit %':>13} {'Avg Best f(x)':>14} {'Avg Evals':>11} {'Avg Steps':>11} {'Avg ms':>9}",
        "-" * 70,
    ]
    for row in rows:
        lines.append(
            f"{int(row['restarts']):>12} "
            f"{float(row['success_rate_pct']):>12.1f}% "
            f"{float(row['avg_best_fx']):>14.4f} "
            f"{float(row['avg_evaluations']):>11.1f} "
            f"{float(row['avg_steps']):>11.1f} "
            f"{float(row['avg_elapsed_ms']):>9.3f}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_ascii_landscape_plot(
    result: RandomRestartResult,
    objective_fn: ObjectiveFunction = objective_function,
    width: int = 68,
    height: int = 16,
) -> str:
    """Render an ASCII landscape of ``f(x)`` showing starts, local peaks, and global max."""
    low, high = result.bounds
    xs = [low + (high - low) * i / (width - 1) for i in range(width)]
    ys = [float(objective_fn(x)) for x in xs]
    all_ys = ys + [c.start_fx for c in result.restarts] + [c.best_fx for c in result.restarts]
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
    for climb in result.restarts:
        grid[to_row(climb.start_fx)][to_col(climb.start_x)] = "s"
    for climb in result.restarts:
        grid[to_row(climb.best_fx)][to_col(climb.best_x)] = "p"
    grid[to_row(result.global_best_fx)][to_col(result.global_best_x)] = "G"

    lines = [
        f"ASCII Landscape on [{low:.1f}, {high:.1f}] (s=Start, p=Local Peak, G=Global Max):",
        f"{y_max:>7.2f} |" + "".join(grid[0]),
    ]
    for row in grid[1:-1]:
        lines.append("        |" + "".join(row))
    lines.append(f"{y_min:>7.2f} |" + "".join(grid[-1]))
    lines.append("        +" + "-" * width)
    lines.append(f"        {low:<8.2f}{' ' * (width - 16)}{high:>8.2f}")
    return "\n".join(lines)


def plot_random_restart_hill_climbing(
    result: RandomRestartResult,
    objective_fn: ObjectiveFunction = objective_function,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot ``f(x)`` and mark all starting points, final peaks, and the global maximum.

    Satisfies the Question 41 optional challenge using ``matplotlib``.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    low, high = result.bounds
    x_grid = np.linspace(low, high, 800)
    y_grid = [float(objective_fn(float(val))) for val in x_grid]

    start_xs = [c.start_x for c in result.restarts]
    start_ys = [c.start_fx for c in result.restarts]
    end_xs = [c.best_x for c in result.restarts]
    end_ys = [c.best_fx for c in result.restarts]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x_grid, y_grid, color="steelblue", linewidth=2.0, label="Objective f(x)")

    # Light connectors showing how each random start climbs to its local peak.
    for climb in result.restarts:
        ax.plot(
            [climb.start_x, climb.best_x],
            [climb.start_fx, climb.best_fx],
            color="gray",
            alpha=0.25,
            linewidth=0.8,
            linestyle="--",
        )

    ax.scatter(
        start_xs,
        start_ys,
        color="darkorange",
        alpha=0.75,
        s=40,
        zorder=4,
        label=f"Starting points ({result.num_restarts})",
    )
    ax.scatter(
        end_xs,
        end_ys,
        color="crimson",
        marker="^",
        alpha=0.85,
        s=65,
        zorder=5,
        label="Final local maxima",
    )
    ax.scatter(
        [result.global_best_x],
        [result.global_best_fx],
        color="darkgreen",
        marker="*",
        s=220,
        zorder=6,
        label=(
            f"Global max ({result.global_best_x:.2f}, {result.global_best_fx:.2f})"
        ),
    )

    ax.set_title(
        f"Random-Restart Hill Climbing on [{low:.0f}, {high:.0f}] (N = {result.num_restarts} Restarts)"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")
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
    """Return structured theoretical foundations for Question 41."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: RANDOM-RESTART HILL CLIMBING",
            "======================================================================",
            "1. Why Standard Hill Climbing Fails on Erratic Landscapes:",
            "   Standard Hill Climbing is purely greedy and memoryless: it moves",
            "   only uphill within its immediate neighborhood. On multimodal",
            "   functions with many local maxima, its outcome is completely",
            "   determined by the basin of attraction of its initial state.",
            "",
            "2. Random-Restart Strategy ('If at first you don't succeed...'):",
            "   Run basic Hill Climbing N independent times from uniformly sampled",
            "   starting states across the bounded domain [0, 10], tracking the",
            "   highest peak discovered globally across all restarts.",
            "",
            "3. Completeness & Expected Cost:",
            "   - If each restart has probability p > 0 of landing in the global",
            "     optimum's basin of attraction, the failure probability after N",
            "     restarts is (1 - p)^N -> 0 as N -> infinity (probabilistically",
            "     complete; expected restarts to succeed is 1/p).",
            "   - Time Complexity: O(N * Climb_Steps); Space Complexity: O(1)",
            "     for state tracking (storing only current climb + global best).",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 41."""
    return [
        {
            "question": "Is Random-Restart Hill Climbing complete?",
            "answer": (
                "It is probabilistically (or asymptotically) complete over finite "
                "or measurable basins of attraction. In a finite state space, each "
                "restart has probability p > 0 of starting at or reaching a global "
                "maximum, so the probability of missing the global maximum after N "
                "independent restarts is (1 - p)^N, which approaches 0 as N -> infinity "
                "(completeness with probability 1). For a fixed finite N, however, it "
                "is not guaranteed to succeed 100% of the time."
            ),
        },
        {
            "question": "What is the computational cost of random restarts?",
            "answer": (
                "If each basic Hill Climbing run takes O(Climb_Steps) evaluations "
                "and we run N restarts, total time complexity is O(N * Climb_Steps). "
                "If the global basin covers fraction p of the domain, the expected "
                "number of restarts before hitting the global maximum is 1/p, giving "
                "an expected cost of O((1/p) * Climb_Steps). When p is very small "
                "(e.g., narrow needle-in-a-haystack peaks), random restarts become "
                "expensive, motivating Simulated Annealing or Evolutionary Algorithms."
            ),
        },
        {
            "question": "What is the difference between local optima and global optima?",
            "answer": (
                "A local maximum x_local satisfies f(x_local) >= f(x) only within a "
                "small local neighborhood |x - x_local| <= epsilon. A global maximum "
                "x_global satisfies f(x_global) >= f(x) across the entire valid "
                "domain [0, 10]. Standard Hill Climbing stops at local maxima because "
                "every immediate step goes downhill; random restarts escape local "
                "maxima by jumping to fresh basins across the global domain."
            ),
        },
        {
            "question": "Why does Random-Restart only need O(1) memory if history isn't saved?",
            "answer": (
                "Unlike BFS or A* which store a frontier and visited set, Random-Restart "
                "Hill Climbing only needs to retain the current state during a climb "
                "and a single (global_best_x, global_best_fx) tuple across restarts."
            ),
        },
    ]
