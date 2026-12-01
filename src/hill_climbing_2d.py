"""Steepest-descent hill climbing for the 2D sphere function (Question 39)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Tuple


Point2D = Tuple[float, float]
DEFAULT_STEP_SIZE = 0.5
DEFAULT_RANDOM_BOUNDS: Point2D = (-10.0, 10.0)
DEFAULT_RANDOM_SEED = 42
SAMPLE_START: Point2D = (10.0, -10.0)
SAMPLE_OUTPUT = "Minimum found at (0.0, 0.0), f(x,y) = 0.0"


def sphere_function(x: float, y: float) -> float:
    """Return the sphere objective ``f(x, y) = x² + y²``."""
    return x**2 + y**2


def generate_neighbors(point: Point2D, step_size: float) -> List[Point2D]:
    """Return the four orthogonal neighbors at the given positive step size."""
    _validate_point(point)
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be a finite positive number")

    x, y = point
    return [
        (x, y + step_size),
        (x, y - step_size),
        (x - step_size, y),
        (x + step_size, y),
    ]


@dataclass(frozen=True)
class HillClimbing2DResult:
    """Final state and visited path for a 2D steepest-descent run."""

    start: Point2D
    point: Point2D
    value: float
    step_size: float
    iterations: int
    function_evaluations: int
    history: List[Point2D]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable representation of this result."""
        return {
            "start": list(self.start),
            "point": list(self.point),
            "value": self.value,
            "step_size": self.step_size,
            "iterations": self.iterations,
            "function_evaluations": self.function_evaluations,
            "history": [list(point) for point in self.history],
        }


def steepest_descent_hill_climbing(
    start: Optional[Point2D] = None,
    step_size: float = DEFAULT_STEP_SIZE,
    bounds: Point2D = DEFAULT_RANDOM_BOUNDS,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
) -> HillClimbing2DResult:
    """Minimize the sphere function by repeatedly choosing the best neighbor.

    If ``start`` is omitted, sample both coordinates uniformly from ``bounds``.
    All four orthogonal neighbors are evaluated on each iteration, and only a
    strict improvement is accepted.
    """
    _validate_bounds(bounds)
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be a finite positive number")

    if start is None:
        rng = random.Random(seed)
        start = (rng.uniform(bounds[0], bounds[1]), rng.uniform(bounds[0], bounds[1]))
    _validate_point(start)

    current = start
    current_value = sphere_function(*current)
    history = [current]
    function_evaluations = 1
    iterations = 0

    while True:
        neighbors = generate_neighbors(current, step_size)
        neighbor_values = [sphere_function(*neighbor) for neighbor in neighbors]
        function_evaluations += len(neighbors)
        best_index = min(range(len(neighbors)), key=neighbor_values.__getitem__)
        best_neighbor = neighbors[best_index]
        best_value = neighbor_values[best_index]

        if best_value >= current_value:
            break

        current = best_neighbor
        current_value = best_value
        history.append(current)
        iterations += 1

    return HillClimbing2DResult(
        start=start,
        point=current,
        value=current_value,
        step_size=step_size,
        iterations=iterations,
        function_evaluations=function_evaluations,
        history=history,
    )


def format_result(result: HillClimbing2DResult) -> str:
    """Format the final coordinates and objective value for console output."""
    x, y = result.point
    return (
        f"Minimum found at ({_format_number(x)}, {_format_number(y)}), "
        f"f(x,y) = {_format_number(result.value)}"
    )


def _format_number(value: float) -> str:
    formatted = f"{value:.10g}"
    return formatted if "." in formatted or "e" in formatted else f"{formatted}.0"


def _validate_point(point: Point2D) -> None:
    if len(point) != 2 or not all(math.isfinite(coordinate) for coordinate in point):
        raise ValueError("point must contain exactly two finite coordinates")


def _validate_bounds(bounds: Point2D) -> None:
    _validate_point(bounds)
    if bounds[0] >= bounds[1]:
        raise ValueError("bounds must be an increasing (minimum, maximum) pair")
