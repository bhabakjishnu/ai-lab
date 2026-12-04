"""Simulated Annealing for 1D Optimization (Question 43).

This module implements the Simulated Annealing (SA) local search algorithm to
maximize a complex, multimodal 1D objective function over ``[0, 10]``:

    f(x) = 0.9 * cos(4 * (x - 5.15))
         + 0.5 * cos(7 * (x - 5.15))
         + 0.5 * exp(-0.15 * (x - 5.15)^2)

Across ``[0, 10]``, this landscape contains 11 peaks (10 local maxima and a
unique global maximum at ``x = 5.15`` with ``f(x) = 1.9``). Unlike greedy Hill
Climbing, Simulated Annealing can escape local maxima by probabilistically
accepting worse (downhill) states according to the Metropolis criterion:

    P(accept) = 1                   if delta_E >= 0
    P(accept) = exp(delta_E / T)    if delta_E < 0

where ``delta_E = f(x_next) - f(x_current)`` and temperature ``T`` decreases
toward zero according to a cooling schedule (e.g., geometric ``T <- T * alpha``).

Complexity:
    Time Complexity: ``O(Iterations)`` where each iteration generates one
    neighbor, evaluates ``f(x)`` in ``O(1)``, and updates ``T``.
    Space Complexity: ``O(Iterations)`` when retaining the full trajectory for
    plotting/inspection (or ``O(1)`` for state-only tracking).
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
DEFAULT_INITIAL_TEMP: float = 1000.0
DEFAULT_ALPHA: float = 0.99
DEFAULT_MIN_TEMP: float = 1e-6
DEFAULT_MAX_ITERATIONS: int = 3_000
DEFAULT_STEP_SIZE: float = 1.0
DEFAULT_RANDOM_SEED: int = 42
TRUE_GLOBAL_MAX_X: float = 5.15
TRUE_GLOBAL_MAX_FX: float = 1.9
SAMPLE_OUTPUT: str = "Optimal value x=5.15 found."


class CoolingSchedule(str, Enum):
    """Supported temperature-decay schedules for Simulated Annealing."""

    GEOMETRIC = "geometric"
    LINEAR = "linear"
    LOGARITHMIC = "logarithmic"


class TerminationReason(str, Enum):
    """Reason why the Simulated Annealing loop terminated."""

    TEMPERATURE_COOLED = "temperature_cooled"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"


@dataclass(frozen=True)
class AnnealingStep:
    """Immutable record of a single Simulated Annealing iteration.

    Attributes:
        iteration: 1-based iteration counter.
        temperature: Temperature ``T`` active during this step.
        current_x: Current state before evaluating the candidate.
        current_fx: Objective value at ``current_x``.
        candidate_x: Proposed neighbor state.
        candidate_fx: Objective value at ``candidate_x``.
        delta_e: Energy/objective change ``candidate_fx - current_fx``.
        acceptance_probability: Metropolis probability in ``[0.0, 1.0]``.
        accepted: Whether the candidate state was accepted.
        is_worse_move: Whether ``delta_e < 0``.
        best_x: Best coordinate observed through this iteration.
        best_fx: Best objective value observed through this iteration.
    """

    iteration: int
    temperature: float
    current_x: float
    current_fx: float
    candidate_x: float
    candidate_fx: float
    delta_e: float
    acceptance_probability: float
    accepted: bool
    is_worse_move: bool
    best_x: float
    best_fx: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this step."""
        return {
            "iteration": self.iteration,
            "temperature": self.temperature,
            "current_x": self.current_x,
            "current_fx": self.current_fx,
            "candidate_x": self.candidate_x,
            "candidate_fx": self.candidate_fx,
            "delta_e": self.delta_e,
            "acceptance_probability": self.acceptance_probability,
            "accepted": self.accepted,
            "is_worse_move": self.is_worse_move,
            "best_x": self.best_x,
            "best_fx": self.best_fx,
        }


@dataclass(frozen=True)
class SimulatedAnnealingResult:
    """Complete outcome and telemetry of a 1D Simulated Annealing run.

    Attributes:
        initial_temp: Starting temperature ``T_0``.
        final_temp: Temperature ``T`` when the loop terminated.
        alpha: Cooling rate / schedule parameter.
        min_temp: Stopping threshold near zero.
        max_iterations: Configured maximum iteration cap.
        iterations_run: Actual number of iterations executed.
        cooling_schedule: Cooling schedule applied.
        bounds: Inclusive search domain ``(low, high)``.
        start_x: Initial coordinate sampled or provided.
        start_fx: Objective value at ``start_x``.
        final_x: Current coordinate when cooling stopped.
        final_fx: Objective value at ``final_x``.
        best_x: Global best coordinate discovered during the run.
        best_fx: Global best objective value discovered during the run.
        accepted_moves: Total number of accepted transitions.
        worse_moves_considered: Number of proposed downhill moves (``delta_e < 0``).
        worse_moves_accepted: Number of downhill moves accepted probabilistically.
        rejected_moves: Number of rejected downhill moves.
        termination_reason: Why the annealing loop terminated.
        history: Per-iteration ``AnnealingStep`` trace.
        elapsed_seconds: Wall-clock duration in seconds.
    """

    initial_temp: float
    final_temp: float
    alpha: float
    min_temp: float
    max_iterations: int
    iterations_run: int
    cooling_schedule: CoolingSchedule
    bounds: Bounds
    start_x: float
    start_fx: float
    final_x: float
    final_fx: float
    best_x: float
    best_fx: float
    accepted_moves: int
    worse_moves_considered: int
    worse_moves_accepted: int
    rejected_moves: int
    termination_reason: TerminationReason
    history: List[AnnealingStep]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "initial_temp": self.initial_temp,
            "final_temp": self.final_temp,
            "alpha": self.alpha,
            "min_temp": self.min_temp,
            "max_iterations": self.max_iterations,
            "iterations_run": self.iterations_run,
            "cooling_schedule": self.cooling_schedule.value,
            "bounds": [self.bounds[0], self.bounds[1]],
            "start_x": self.start_x,
            "start_fx": self.start_fx,
            "final_x": self.final_x,
            "final_fx": self.final_fx,
            "best_x": self.best_x,
            "best_fx": self.best_fx,
            "formatted_output": format_sample_output(self),
            "accepted_moves": self.accepted_moves,
            "worse_moves_considered": self.worse_moves_considered,
            "worse_moves_accepted": self.worse_moves_accepted,
            "rejected_moves": self.rejected_moves,
            "termination_reason": self.termination_reason.value,
            "elapsed_seconds": self.elapsed_seconds,
            "history": [step.to_dict() for step in self.history],
        }


def _validate_finite_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite real float (rejecting booleans)."""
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


def _validate_non_negative_float(value: float, name: str) -> float:
    """Validate that ``value`` is a finite float greater than or equal to zero."""
    numeric = _validate_finite_float(value, name)
    if numeric < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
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
    """Evaluate the multimodal 1D objective function on ``[0, 10]``.

    Formula:
        f(x) = 0.9 * cos(4 * (x - 5.15))
             + 0.5 * cos(7 * (x - 5.15))
             + 0.5 * exp(-0.15 * (x - 5.15)^2)

    This complex 1D landscape contains 11 peaks across ``[0, 10]`` with a
    unique global maximum at ``x = 5.15`` where ``f(x) = 1.9``, creating
    multiple local-optima traps for greedy local search.
    """
    val = _validate_finite_float(x, "x")
    offset = val - TRUE_GLOBAL_MAX_X
    return (
        0.9 * math.cos(4.0 * offset)
        + 0.5 * math.cos(7.0 * offset)
        + 0.5 * math.exp(-0.15 * offset * offset)
    )


def calculate_acceptance_probability(delta_e: float, temperature: float) -> float:
    """Compute the Metropolis acceptance probability ``P = exp(delta_E / T)``.

    For maximization, ``delta_e = f(candidate) - f(current)``:
        - If ``delta_e >= 0`` (improving or equal move), return ``1.0``.
        - If ``delta_e < 0`` (worse move) and ``temperature > 0``, return
          ``exp(delta_e / temperature)``, safely clamping extreme negative
          exponents to ``0.0`` to avoid underflow issues.
        - If ``temperature <= 0`` on a worse move, return ``0.0``.
    """
    de = _validate_finite_float(delta_e, "delta_e")
    temp = _validate_non_negative_float(temperature, "temperature")
    if de >= 0.0:
        return 1.0
    if temp == 0.0:
        return 0.0
    exponent = de / temp
    if exponent < -745.0:
        return 0.0
    return math.exp(exponent)


def cool_temperature(
    temperature: float,
    alpha: float,
    iteration: int,
    initial_temp: float,
    schedule: CoolingSchedule = CoolingSchedule.GEOMETRIC,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> float:
    """Compute the next temperature according to the selected cooling schedule.

    Schedules:
        - ``GEOMETRIC``: ``T_next = T * alpha`` (requires ``0 < alpha < 1``)
        - ``LINEAR``: ``T_next = max(0, T_0 * (1 - (iteration + 1) / max_iterations))``
        - ``LOGARITHMIC``: ``T_next = T_0 / (1 + alpha * ln(1 + iteration + 1))``
    """
    current_t = _validate_non_negative_float(temperature, "temperature")
    init_t = _validate_positive_float(initial_temp, "initial_temp")
    rate = _validate_positive_float(alpha, "alpha")
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError(f"iteration must be a non-negative integer, got {iteration!r}")
    max_iters = _validate_positive_int(max_iterations, "max_iterations")

    if schedule == CoolingSchedule.GEOMETRIC:
        if rate >= 1.0:
            raise ValueError(
                f"alpha must lie in (0, 1) for geometric cooling, got {alpha!r}"
            )
        return current_t * rate
    if schedule == CoolingSchedule.LINEAR:
        remaining_fraction = 1.0 - ((iteration + 1) / max_iters)
        return max(0.0, init_t * remaining_fraction)
    if schedule == CoolingSchedule.LOGARITHMIC:
        return init_t / (1.0 + rate * math.log1p(iteration + 1))
    raise ValueError(f"Unsupported cooling schedule: {schedule!r}")


def generate_neighbor(
    x: float,
    temperature: float,
    bounds: Bounds,
    rng: random.Random,
    step_size: float = DEFAULT_STEP_SIZE,
    adaptive_step: bool = True,
) -> float:
    """Propose a Gaussian neighbor clamped within ``bounds``.

    When ``adaptive_step`` is True, the proposal standard deviation scales down
    with temperature (broad domain exploration at high ``T``, fine local peak
    refinement as ``T -> 0``). When False, a fixed standard deviation
    ``step_size`` is used at every temperature.
    """
    low, high = bounds
    if adaptive_step:
        # Broad exploration while hot; tighten smoothly below T=0.5 for exact peak refinement.
        scale = max(0.005, min(1.8, step_size * ((max(temperature, 1e-12) / 0.5) ** 0.25)))
    else:
        scale = step_size
    candidate = x + rng.gauss(0.0, scale)
    return max(low, min(high, candidate))


def simulated_annealing_1d(
    initial_temp: float = DEFAULT_INITIAL_TEMP,
    alpha: float = DEFAULT_ALPHA,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    min_temp: float = DEFAULT_MIN_TEMP,
    bounds: Bounds = DEFAULT_BOUNDS,
    start_x: Optional[float] = None,
    step_size: float = DEFAULT_STEP_SIZE,
    adaptive_step: bool = True,
    cooling_schedule: CoolingSchedule = CoolingSchedule.GEOMETRIC,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    objective_fn: ObjectiveFunction = objective_function,
) -> SimulatedAnnealingResult:
    """Maximize a 1D objective function using Simulated Annealing.

    Starting from an initial state ``x`` (uniformly sampled in ``bounds`` if not
    specified) and initial temperature ``initial_temp``, the loop iterates
    until ``temperature <= min_temp`` or ``max_iterations`` is reached:
      1. Propose neighbor ``candidate_x`` within ``bounds``.
      2. Compute ``delta_e = f(candidate_x) - f(current_x)``.
      3. Accept immediately if ``delta_e >= 0``, or with probability
         ``P = exp(delta_e / T)`` if ``delta_e < 0``.
      4. Track the global best state ``(best_x, best_fx)`` discovered.
      5. Cool ``T`` according to ``cooling_schedule``.

    Args:
        initial_temp: Starting temperature ``T`` (positive float).
        alpha: Cooling rate (in ``(0, 1)`` for geometric cooling).
        max_iterations: Maximum number of annealing steps.
        min_temp: Near-zero temperature stopping threshold.
        bounds: Inclusive 1D domain ``(low, high)``.
        start_x: Optional starting coordinate within ``bounds``.
        step_size: Proposal step scale (positive float).
        adaptive_step: Whether to tighten step scale as ``T`` cools.
        cooling_schedule: Temperature decay schedule.
        seed: Optional random seed for reproducibility.
        objective_fn: Objective function ``f(x) -> float`` to maximize.

    Returns:
        ``SimulatedAnnealingResult`` with final/best states and full telemetry.
    """
    t0 = _validate_positive_float(initial_temp, "initial_temp")
    rate = _validate_positive_float(alpha, "alpha")
    if cooling_schedule == CoolingSchedule.GEOMETRIC and rate >= 1.0:
        raise ValueError(
            f"alpha must lie in (0, 1) for geometric cooling, got {alpha!r}"
        )
    max_iters = _validate_positive_int(max_iterations, "max_iterations")
    t_min = _validate_non_negative_float(min_temp, "min_temp")
    validated_bounds = _validate_bounds(bounds)
    validated_step = _validate_positive_float(step_size, "step_size")

    low, high = validated_bounds
    rng = random.Random(seed)

    if start_x is None:
        current_x = rng.uniform(low, high)
    else:
        current_x = _validate_finite_float(start_x, "start_x")
        if not (low <= current_x <= high):
            raise ValueError(
                f"start_x={current_x} must lie within bounds [{low}, {high}]"
            )

    start_time = time.perf_counter()
    initial_x = current_x
    current_fx = float(objective_fn(current_x))
    initial_fx = current_fx

    best_x = current_x
    best_fx = current_fx
    temperature = t0
    iteration = 0

    accepted_moves = 0
    worse_moves_considered = 0
    worse_moves_accepted = 0
    rejected_moves = 0
    history: List[AnnealingStep] = []

    while iteration < max_iters and temperature > t_min:
        candidate_x = generate_neighbor(
            x=current_x,
            temperature=temperature,
            bounds=validated_bounds,
            rng=rng,
            step_size=validated_step,
            adaptive_step=adaptive_step,
        )
        candidate_fx = float(objective_fn(candidate_x))
        delta_e = candidate_fx - current_fx
        is_worse = delta_e < 0.0
        prob = calculate_acceptance_probability(delta_e, temperature)

        if not is_worse:
            accepted = True
        else:
            worse_moves_considered += 1
            accepted = rng.random() < prob
            if accepted:
                worse_moves_accepted += 1

        prev_x = current_x
        prev_fx = current_fx
        if accepted:
            current_x = candidate_x
            current_fx = candidate_fx
            accepted_moves += 1
            if current_fx > best_fx:
                best_x = current_x
                best_fx = current_fx
        else:
            rejected_moves += 1

        iteration += 1
        history.append(
            AnnealingStep(
                iteration=iteration,
                temperature=temperature,
                current_x=prev_x,
                current_fx=prev_fx,
                candidate_x=candidate_x,
                candidate_fx=candidate_fx,
                delta_e=delta_e,
                acceptance_probability=prob,
                accepted=accepted,
                is_worse_move=is_worse,
                best_x=best_x,
                best_fx=best_fx,
            )
        )

        temperature = cool_temperature(
            temperature=temperature,
            alpha=rate,
            iteration=iteration - 1,
            initial_temp=t0,
            schedule=cooling_schedule,
            max_iterations=max_iters,
        )

    termination = (
        TerminationReason.TEMPERATURE_COOLED
        if temperature <= t_min
        else TerminationReason.MAX_ITERATIONS_REACHED
    )
    elapsed = time.perf_counter() - start_time

    return SimulatedAnnealingResult(
        initial_temp=t0,
        final_temp=temperature,
        alpha=rate,
        min_temp=t_min,
        max_iterations=max_iters,
        iterations_run=iteration,
        cooling_schedule=cooling_schedule,
        bounds=validated_bounds,
        start_x=initial_x,
        start_fx=initial_fx,
        final_x=current_x,
        final_fx=current_fx,
        best_x=best_x,
        best_fx=best_fx,
        accepted_moves=accepted_moves,
        worse_moves_considered=worse_moves_considered,
        worse_moves_accepted=worse_moves_accepted,
        rejected_moves=rejected_moves,
        termination_reason=termination,
        history=history,
        elapsed_seconds=elapsed,
    )


def compare_cooling_schedules(
    initial_temp: float = DEFAULT_INITIAL_TEMP,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    min_temp: float = DEFAULT_MIN_TEMP,
    trials: int = 10,
    seed: int = DEFAULT_RANDOM_SEED,
    target_x: float = TRUE_GLOBAL_MAX_X,
    target_tolerance: float = 0.05,
) -> List[Dict[str, object]]:
    """Benchmark Geometric, Linear, and Logarithmic cooling schedules.

    Illustrates the Viva topic *Cooling schedules* by measuring global-optimum
    hit rate, average best ``f(x)``, worse-move acceptance rate, and iterations
    across multiple independent trials.
    """
    validated_trials = _validate_positive_int(trials, "trials")
    configs: List[Tuple[str, CoolingSchedule, float]] = [
        ("Geometric (alpha=0.99)", CoolingSchedule.GEOMETRIC, 0.99),
        ("Geometric (alpha=0.95)", CoolingSchedule.GEOMETRIC, 0.95),
        ("Linear", CoolingSchedule.LINEAR, 0.99),
        ("Logarithmic (beta=5.0)", CoolingSchedule.LOGARITHMIC, 5.0),
    ]

    rows: List[Dict[str, object]] = []
    for label, schedule, rate in configs:
        runs = [
            simulated_annealing_1d(
                initial_temp=initial_temp,
                alpha=rate,
                max_iterations=max_iterations,
                min_temp=min_temp,
                cooling_schedule=schedule,
                seed=seed + trial_idx * 37,
            )
            for trial_idx in range(validated_trials)
        ]
        hits = sum(1 for r in runs if abs(r.best_x - target_x) <= target_tolerance)
        avg_worse_rate = (
            sum(
                (r.worse_moves_accepted / r.worse_moves_considered) * 100.0
                if r.worse_moves_considered > 0
                else 0.0
                for r in runs
            )
            / validated_trials
        )
        rows.append(
            {
                "schedule": label,
                "cooling_schedule": schedule.value,
                "alpha": rate,
                "trials": validated_trials,
                "global_hit_pct": 100.0 * hits / validated_trials,
                "avg_best_fx": sum(r.best_fx for r in runs) / validated_trials,
                "avg_final_fx": sum(r.final_fx for r in runs) / validated_trials,
                "avg_worse_accept_pct": avg_worse_rate,
                "avg_iterations": sum(r.iterations_run for r in runs) / validated_trials,
            }
        )
    return rows


def format_sample_output(result: SimulatedAnnealingResult) -> str:
    """Format the optimized result in the exact syllabus sample format."""
    return f"Optimal value x={result.best_x:.2f} found."


def format_annealing_summary(
    result: SimulatedAnnealingResult, max_rows: int = 20
) -> str:
    """Format a readable execution summary and sampled iteration trace."""
    worse_pct = (
        100.0 * result.worse_moves_accepted / result.worse_moves_considered
        if result.worse_moves_considered > 0
        else 0.0
    )
    lines = [
        "======================================================================",
        "SIMULATED ANNEALING (1D MULTIMODAL OPTIMIZATION)",
        "======================================================================",
        f"Domain Bounds          : [{result.bounds[0]:.2f}, {result.bounds[1]:.2f}]",
        f"Cooling Schedule       : {result.cooling_schedule.value} (alpha={result.alpha})",
        f"Initial Temperature T  : {result.initial_temp:.4f}",
        f"Final Temperature T    : {result.final_temp:.6e}",
        f"Iterations Executed    : {result.iterations_run} / {result.max_iterations}",
        f"Termination Reason     : {result.termination_reason.value}",
        f"Start State            : x = {result.start_x:.6f}, f(x) = {result.start_fx:.6f}",
        f"Final State            : x = {result.final_x:.6f}, f(x) = {result.final_fx:.6f}",
        f"Best Optimized State   : x = {result.best_x:.6f}, f(x) = {result.best_fx:.6f}",
        f"Sample Format          : {format_sample_output(result)}",
        f"Accepted Moves         : {result.accepted_moves} / {result.iterations_run}",
        f"Worse Moves Accepted   : {result.worse_moves_accepted} / {result.worse_moves_considered} ({worse_pct:.1f}%)",
        f"Elapsed Time           : {result.elapsed_seconds * 1000:.3f} ms",
        "----------------------------------------------------------------------",
        f"Annealing Trace (showing up to {max_rows} sampled iterations):",
        f"{'Iter':>6}  {'Temp T':>11}  {'x':>8}  {'f(x)':>8}  {'delta_E':>9}  {'P(acc)':>7}  {'Action':>12}",
    ]

    steps = result.history
    if len(steps) <= max_rows:
        sampled = steps
    else:
        indices = sorted(
            {
                0,
                len(steps) - 1,
                *(round(i * (len(steps) - 1) / (max_rows - 1)) for i in range(max_rows)),
            }
        )
        sampled = [steps[idx] for idx in indices]

    for step in sampled:
        if not step.is_worse_move:
            action = "UPHILL"
        elif step.accepted:
            action = "WORSE_ACCEPT"
        else:
            action = "REJECT"
        lines.append(
            f"{step.iteration:>6}  {step.temperature:>11.4e}  {step.candidate_x:>8.4f}  "
            f"{step.candidate_fx:>8.4f}  {step.delta_e:>+9.4f}  "
            f"{step.acceptance_probability:>7.4f}  {action:>12}"
        )

    lines.append("======================================================================")
    return "\n".join(lines)


def format_schedule_comparison_table(rows: Sequence[Dict[str, object]]) -> str:
    """Format cooling schedule comparison rows as an ASCII table."""
    lines = [
        "======================================================================",
        "COOLING SCHEDULE COMPARISON",
        "======================================================================",
        f"{'Schedule':<24} {'Hit %':>7} {'Avg Best':>10} {'Avg Final':>10} {'Worse %':>9} {'Avg Iters':>10}",
        "-" * 70,
    ]
    for row in rows:
        lines.append(
            f"{str(row['schedule']):<24} "
            f"{float(row['global_hit_pct']):>6.1f}% "
            f"{float(row['avg_best_fx']):>10.4f} "
            f"{float(row['avg_final_fx']):>10.4f} "
            f"{float(row['avg_worse_accept_pct']):>8.1f}% "
            f"{float(row['avg_iterations']):>10.1f}"
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def format_ascii_cooling_plot(
    result: SimulatedAnnealingResult,
    objective_fn: ObjectiveFunction = objective_function,
    width: int = 68,
    height: int = 14,
) -> str:
    """Render an ASCII landscape of ``f(x)`` showing start, final, and best states."""
    low, high = result.bounds
    xs = [low + (high - low) * i / (width - 1) for i in range(width)]
    ys = [float(objective_fn(x)) for x in xs]
    all_ys = ys + [result.start_fx, result.final_fx, result.best_fx]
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
    grid[to_row(result.start_fx)][to_col(result.start_x)] = "S"
    grid[to_row(result.final_fx)][to_col(result.final_x)] = "F"
    grid[to_row(result.best_fx)][to_col(result.best_x)] = "B"

    lines = [
        f"ASCII Landscape on [{low:.1f}, {high:.1f}] (S=Start, F=Final, B=Best Optimum):",
        f"{y_max:>7.2f} |" + "".join(grid[0]),
    ]
    for row in grid[1:-1]:
        lines.append("        |" + "".join(row))
    lines.append(f"{y_min:>7.2f} |" + "".join(grid[-1]))
    lines.append("        +" + "-" * width)
    lines.append(f"        {low:<8.2f}{' ' * (width - 16)}{high:>8.2f}")
    return "\n".join(lines)


def plot_simulated_annealing(
    result: SimulatedAnnealingResult,
    objective_fn: ObjectiveFunction = objective_function,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot Temperature vs Objective Value over iterations and the 1D landscape.

    Satisfies the Question 43 optional challenge using ``matplotlib``:
      - Top subplot: Dual-axis chart showing Temperature ``T`` (cooling curve)
        alongside current ``f(x)`` and best-so-far ``f(x_best)`` over iterations.
      - Bottom subplot: Objective landscape ``f(x)`` highlighting the starting
        point, accepted downhill escapes, final state, and global optimum.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    iterations = [step.iteration for step in result.history]
    temps = [step.temperature for step in result.history]
    current_fxs = [step.current_fx for step in result.history]
    best_fxs = [step.best_fx for step in result.history]

    fig, (ax_temp, ax_land) = plt.subplots(2, 1, figsize=(10.5, 8.0))

    # Subplot 1: Temperature vs Objective Value over iterations
    line_fx = ax_temp.plot(
        iterations,
        current_fxs,
        color="steelblue",
        alpha=0.55,
        linewidth=1.0,
        label="Current f(x)",
    )
    line_best = ax_temp.plot(
        iterations,
        best_fxs,
        color="darkgreen",
        linewidth=2.0,
        label=f"Best-so-far f(x) (max={result.best_fx:.2f})",
    )
    ax_temp.set_title(
        f"Simulated Annealing: Temperature vs. Objective Value "
        f"(T0={result.initial_temp:g}, alpha={result.alpha}, schedule={result.cooling_schedule.value})"
    )
    ax_temp.set_xlabel("Iteration")
    ax_temp.set_ylabel("Objective Value f(x)", color="steelblue")
    ax_temp.tick_params(axis="y", labelcolor="steelblue")
    ax_temp.grid(True, linestyle="--", alpha=0.35)

    ax_t_axis = ax_temp.twinx()
    line_temp = ax_t_axis.plot(
        iterations,
        temps,
        color="darkorange",
        linewidth=1.8,
        linestyle="--",
        label="Temperature T",
    )
    ax_t_axis.set_ylabel("Temperature T", color="darkorange")
    ax_t_axis.tick_params(axis="y", labelcolor="darkorange")

    lines = line_fx + line_best + line_temp
    labels = [ln.get_label() for ln in lines]
    ax_temp.legend(lines, labels, loc="center right")

    # Subplot 2: 1D Objective Landscape and Optimization Outcome
    low, high = result.bounds
    x_grid = np.linspace(low, high, 800)
    y_grid = [float(objective_fn(float(val))) for val in x_grid]

    worse_xs = [
        s.candidate_x for s in result.history if s.is_worse_move and s.accepted
    ]
    worse_ys = [
        s.candidate_fx for s in result.history if s.is_worse_move and s.accepted
    ]

    ax_land.plot(x_grid, y_grid, color="steelblue", linewidth=2.0, label="Objective f(x)")
    if worse_xs:
        ax_land.scatter(
            worse_xs,
            worse_ys,
            color="darkorange",
            alpha=0.35,
            s=18,
            zorder=3,
            label=f"Accepted worse moves ({len(worse_xs)})",
        )
    ax_land.scatter(
        [result.start_x],
        [result.start_fx],
        color="purple",
        marker="o",
        s=90,
        zorder=4,
        label=f"Start ({result.start_x:.2f}, {result.start_fx:.2f})",
    )
    ax_land.scatter(
        [result.best_x],
        [result.best_fx],
        color="darkgreen",
        marker="*",
        s=220,
        zorder=5,
        label=f"Best Found ({result.best_x:.2f}, {result.best_fx:.2f})",
    )
    ax_land.set_title(f"1D Objective Landscape on [{low:.0f}, {high:.0f}]")
    ax_land.set_xlabel("x")
    ax_land.set_ylabel("f(x)")
    ax_land.grid(True, linestyle="--", alpha=0.35)
    ax_land.legend(loc="best")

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
    """Return structured theoretical foundations for Question 43."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: SIMULATED ANNEALING (1D OPTIMIZATION)",
            "======================================================================",
            "1. Escaping Local Optima via Probabilistic Downhill Moves:",
            "   Greedy Hill Climbing only accepts moves with delta_E > 0, trapping",
            "   it on the nearest local peak. Simulated Annealing allows downhill",
            "   moves (delta_E < 0) with Metropolis probability P = exp(delta_E / T),",
            "   enabling the search to cross valleys between local optima.",
            "",
            "2. Role of Temperature (T) & Cooling Schedule:",
            "   - High T (Exploration): exp(delta_E / T) -> 1, so the search walks",
            "     broadly across basins like a random walk.",
            "   - Low T (Exploitation): exp(delta_E / T) -> 0, so worse moves are",
            "     rejected and the search converges greedily to a high peak.",
            "   - Geometric cooling (T <- T * alpha, e.g. alpha=0.99) cools",
            "     exponentially in O(Iterations) time with O(1) state memory.",
            "",
            "3. Metallurgy Analogy:",
            "   Inspired by physical annealing of metals (Kirkpatrick et al., 1983):",
            "   heating a solid melts crystal defects (high atomic mobility), and",
            "   slow controlled cooling allows atoms to settle into a minimum-energy",
            "   crystalline lattice rather than a brittle quenched local minimum.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 43."""
    return [
        {
            "question": "What is the meaning of Temperature (T) in AI?",
            "answer": (
                "In Simulated Annealing, Temperature T is a control parameter that "
                "governs the exploration-exploitation trade-off. When T is high, "
                "the acceptance probability P = exp(delta_E / T) is close to 1 even "
                "for large negative delta_E, encouraging global exploration across "
                "valleys and local optima. As T approaches 0, P approaches 0 for "
                "worse moves, transitioning the algorithm into pure greedy Hill "
                "Climbing for local refinement."
            ),
        },
        {
            "question": "What are cooling schedules and why do they matter?",
            "answer": (
                "A cooling schedule defines how T decreases over iterations: "
                "Geometric (T = T * alpha, common with alpha in [0.90, 0.999]), "
                "Linear (T = T0 - k * delta_T), or Logarithmic (T = T0 / (1 + beta * ln(1 + k))). "
                "Cooling too fast ('quenching') traps the search in a local optimum; "
                "cooling slowly gives enough time in intermediate temperatures to "
                "escape local peaks and converge toward the global optimum."
            ),
        },
        {
            "question": "What is the connection between Simulated Annealing and metallurgy?",
            "answer": (
                "In metallurgy, annealing heats metal to a high temperature so atoms "
                "can move freely and break out of stressed, defective configurations, "
                "then cools it slowly so atoms settle into a minimum-energy crystal "
                "lattice. Simulated Annealing (Kirkpatrick et al., 1983) models "
                "objective values as negative energy and uses the Boltzmann/Metropolis "
                "acceptance probability exp(delta_E / T) to mimic thermal fluctuations."
            ),
        },
        {
            "question": "What is the time and space complexity of Simulated Annealing?",
            "answer": (
                "Each iteration proposes one neighbor, evaluates the objective once, "
                "and updates T in O(1) time, giving O(Iterations) total time complexity. "
                "State tracking alone requires only O(1) space (current state and best "
                "state), or O(Iterations) if the full trajectory is logged for plotting."
            ),
        },
    ]
