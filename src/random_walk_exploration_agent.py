"""Random Walk Exploration Agent in an Unknown Grid (Question 49).

Syllabus Area: Online Search and Unknown Environments
Difficulty: Beginner
Practical Type: Simulation
Core AI Concept: Blind Exploration, State Discovery

Problem Statement:
    Simulate a basic Random Walk agent in a 5x5 unknown grid. The agent starts
    at (2, 2) and takes random valid moves (Up, Down, Left, Right). It must
    keep a log of newly discovered coordinates. The program terminates when all
    25 coordinates have been visited.

Theoretical Foundations:
------------------------
1. Blind Exploration in Unknown Environments:
   - In an unknown environment, the agent has no global map, no goal coordinate,
     and no transition model beforehand. It perceives only its current state and
     locally admissible (in-bounds) actions.
   - A Pure Random Walk agent performs zero planning and keeps no navigation
     bias: at each step it picks uniformly at random among valid cardinal moves
     (Up, Down, Left, Right) without avoiding previously visited cells.

2. State Discovery & Coupon-Collector Slowdown:
   - Early in the walk, almost every move lands on an unvisited cell, so the
     discovered set grows rapidly.
   - Once most cells are discovered, the remaining few unvisited cells act like
     rare coupons: the agent wanders across already-visited coordinates for
     many steps before hitting the final unvisited cell.
   - On an N-cell connected graph (N = rows * cols), the expected cover time
     of a simple random walk is bounded by O(N^2 log N) in general graph bounds
     (and Theta(N (log N)^2) on 2D grids), making blind random walk highly
     inefficient compared to systematic online traversal (e.g., Online DFS).

3. Optional Challenge (Memory-Guided Preference):
   - Giving the agent a visited set for decision-making (not just passive
     logging) allows it to prefer unvisited adjacent cells whenever any exist,
     falling back to a random valid move only when surrounded by visited cells.
   - This simple 1-step memory dramatically cuts redundant revisits and total
     exploration steps while still needing no global path planner.

Complexity:
    Time Complexity: Highly variable; expected cover time ~ O(N^2 log N) for
    N = rows * cols cells (worst-case unbounded without a step cap, though
    almost surely finite on connected finite grids).
    Space Complexity: O(N) for the discovered coordinate set and visit counts,
    plus O(Steps) when retaining the full step-by-step trajectory log.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import statistics
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


Coordinate = Tuple[int, int]


class ExplorationStrategy(str, Enum):
    """Supported exploration policies for the grid agent."""

    PURE_RANDOM_WALK = "pure_random"
    MEMORY_GUIDED = "memory_guided"


class MoveDirection(str, Enum):
    """Cardinal movement actions on a 2D grid."""

    UP = "Up"
    DOWN = "Down"
    LEFT = "Left"
    RIGHT = "Right"


DIRECTION_DELTAS: Tuple[Tuple[MoveDirection, Coordinate], ...] = (
    (MoveDirection.UP, (-1, 0)),
    (MoveDirection.DOWN, (1, 0)),
    (MoveDirection.LEFT, (0, -1)),
    (MoveDirection.RIGHT, (0, 1)),
)

DEFAULT_GRID_SIZE: int = 5
DEFAULT_START_POS: Coordinate = (2, 2)
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_NUM_TRIALS: int = 100
DEFAULT_STRATEGY: ExplorationStrategy = ExplorationStrategy.PURE_RANDOM_WALK
DEFAULT_MAX_STEPS_MULTIPLIER: int = 200


@dataclass(frozen=True)
class MoveOption:
    """Candidate valid cardinal move from the agent's current position.

    Attributes:
        direction: Cardinal move label (Up, Down, Left, Right).
        coordinate: Resulting in-bounds ``(row, col)`` coordinate.
    """

    direction: MoveDirection
    coordinate: Coordinate


@dataclass(frozen=True)
class StepRecord:
    """Immutable telemetry record for one agent step.

    Attributes:
        step: 1-based step counter.
        direction: Cardinal action taken.
        from_pos: Coordinate before the move.
        to_pos: Coordinate after the move.
        newly_discovered: True if ``to_pos`` was not previously in ``discovered``.
        discovered_count: Cumulative number of unique cells discovered after step.
        total_cells: Total cells in the grid.
        valid_move_count: Number of valid cardinal moves available at ``from_pos``.
        used_memory_preference: True if memory-guided policy chose an unvisited neighbor.
    """

    step: int
    direction: str
    from_pos: Coordinate
    to_pos: Coordinate
    newly_discovered: bool
    discovered_count: int
    total_cells: int
    valid_move_count: int
    used_memory_preference: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize step telemetry to a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "direction": self.direction,
            "from_pos": list(self.from_pos),
            "to_pos": list(self.to_pos),
            "newly_discovered": self.newly_discovered,
            "discovered_count": self.discovered_count,
            "total_cells": self.total_cells,
            "valid_move_count": self.valid_move_count,
            "used_memory_preference": self.used_memory_preference,
        }


@dataclass(frozen=True)
class DiscoveryLogEntry:
    """Record of when each unique coordinate was first discovered.

    Attributes:
        discovery_order: 1-based discovery rank (1 for starting cell).
        coordinate: Newly discovered ``(row, col)`` coordinate.
        discovered_at_step: Step index when discovered (0 for starting cell).
        direction: Move direction that led to discovery (``None`` for start).
    """

    discovery_order: int
    coordinate: Coordinate
    discovered_at_step: int
    direction: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize discovery log entry to a JSON-compatible dictionary."""
        return {
            "discovery_order": self.discovery_order,
            "coordinate": list(self.coordinate),
            "discovered_at_step": self.discovered_at_step,
            "direction": self.direction,
        }


@dataclass(frozen=True)
class RandomWalkResult:
    """Complete outcome and telemetry of a grid exploration simulation.

    Attributes:
        rows: Number of grid rows.
        cols: Number of grid columns.
        total_cells: Total grid coordinates (``rows * cols``).
        start_pos: Starting ``(row, col)`` coordinate.
        final_pos: Ending ``(row, col)`` coordinate.
        strategy: Exploration strategy used.
        total_steps: Total random moves executed.
        unique_visited: Number of unique coordinates discovered.
        fully_explored: True when ``unique_visited == total_cells``.
        stopped_by_limit: True if halted by ``max_steps`` before full coverage.
        revisits: Number of steps landing on an already-discovered cell.
        coverage_ratio: Fraction of grid cells discovered in ``[0.0, 1.0]``.
        exploration_efficiency: Newly discovered cells per step (``(unique_visited - 1) / total_steps``).
        seed: Random seed used for the run, if specified.
        discovered_set: Immutable set of discovered coordinates.
        discovery_log: Ordered log of newly discovered coordinates.
        trajectory: Sequence of visited coordinates starting at ``start_pos``.
        steps: Detailed per-step execution trace.
        visit_counts: Mapping from each coordinate to total visit count.
    """

    rows: int
    cols: int
    total_cells: int
    start_pos: Coordinate
    final_pos: Coordinate
    strategy: ExplorationStrategy
    total_steps: int
    unique_visited: int
    fully_explored: bool
    stopped_by_limit: bool
    revisits: int
    coverage_ratio: float
    exploration_efficiency: float
    seed: Optional[int]
    discovered_set: FrozenSet[Coordinate]
    discovery_log: Tuple[DiscoveryLogEntry, ...]
    trajectory: Tuple[Coordinate, ...]
    steps: Tuple[StepRecord, ...]
    visit_counts: Dict[Coordinate, int]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the simulation result to a JSON-compatible dictionary."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "total_cells": self.total_cells,
            "start_pos": list(self.start_pos),
            "final_pos": list(self.final_pos),
            "strategy": self.strategy.value,
            "total_steps": self.total_steps,
            "unique_visited": self.unique_visited,
            "fully_explored": self.fully_explored,
            "stopped_by_limit": self.stopped_by_limit,
            "revisits": self.revisits,
            "coverage_ratio": round(self.coverage_ratio, 6),
            "exploration_efficiency": round(self.exploration_efficiency, 6),
            "seed": self.seed,
            "discovery_log": [entry.to_dict() for entry in self.discovery_log],
            "steps": [record.to_dict() for record in self.steps],
        }


@dataclass(frozen=True)
class StrategyTrialStats:
    """Aggregated Monte Carlo statistics for one exploration strategy."""

    strategy: ExplorationStrategy
    num_trials: int
    success_count: int
    success_rate: float
    mean_steps: float
    std_steps: float
    median_steps: float
    min_steps: int
    max_steps: int
    mean_revisits: float
    mean_efficiency: float
    step_counts: Tuple[int, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize strategy trial statistics to a JSON-compatible dictionary."""
        return {
            "strategy": self.strategy.value,
            "num_trials": self.num_trials,
            "success_count": self.success_count,
            "success_rate": round(self.success_rate, 4),
            "mean_steps": round(self.mean_steps, 4),
            "std_steps": round(self.std_steps, 4),
            "median_steps": round(self.median_steps, 4),
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "mean_revisits": round(self.mean_revisits, 4),
            "mean_efficiency": round(self.mean_efficiency, 6),
            "step_counts": list(self.step_counts),
        }


@dataclass(frozen=True)
class ComparisonResult:
    """Paired multi-trial comparison: Pure Random Walk vs Memory-Guided Walk."""

    rows: int
    cols: int
    total_cells: int
    start_pos: Coordinate
    num_trials: int
    seed: int
    optimal_lower_bound_steps: int
    pure_stats: StrategyTrialStats
    memory_stats: StrategyTrialStats
    speedup_factor: float
    step_reduction_percent: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize comparison result to a JSON-compatible dictionary."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "total_cells": self.total_cells,
            "start_pos": list(self.start_pos),
            "num_trials": self.num_trials,
            "seed": self.seed,
            "optimal_lower_bound_steps": self.optimal_lower_bound_steps,
            "pure_random": self.pure_stats.to_dict(),
            "memory_guided": self.memory_stats.to_dict(),
            "speedup_factor": round(self.speedup_factor, 4),
            "step_reduction_percent": round(self.step_reduction_percent, 4),
        }


@dataclass(frozen=True)
class GridScalingEntry:
    """Empirical cover-time summary for a single square grid dimension."""

    grid_size: int
    total_cells: int
    n_log_n_reference: float
    n2_log_n_reference: float
    pure_mean_steps: float
    memory_mean_steps: float
    speedup_factor: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize scaling entry to a JSON-compatible dictionary."""
        return {
            "grid_size": self.grid_size,
            "total_cells": self.total_cells,
            "n_log_n_reference": round(self.n_log_n_reference, 4),
            "n2_log_n_reference": round(self.n2_log_n_reference, 4),
            "pure_mean_steps": round(self.pure_mean_steps, 4),
            "memory_mean_steps": round(self.memory_mean_steps, 4),
            "speedup_factor": round(self.speedup_factor, 4),
        }


def resolve_grid_dimensions(
    grid_size: int = DEFAULT_GRID_SIZE,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
) -> Tuple[int, int]:
    """Validate and resolve grid dimensions ``(rows, cols)``.

    Args:
        grid_size: Square grid edge length when ``rows``/``cols`` are omitted.
        rows: Optional explicit row count.
        cols: Optional explicit column count.

    Returns:
        Validated ``(rows, cols)`` tuple.

    Raises:
        ValueError: If resolved dimensions are not positive integers.
    """
    resolved_rows = grid_size if rows is None else rows
    resolved_cols = grid_size if cols is None else cols
    if resolved_rows <= 0 or resolved_cols <= 0:
        raise ValueError(
            f"Grid dimensions must be positive integers; got ({resolved_rows}, {resolved_cols})."
        )
    return resolved_rows, resolved_cols


def resolve_start_position(
    rows: int,
    cols: int,
    start_pos: Optional[Coordinate] = None,
) -> Coordinate:
    """Validate or default the starting coordinate inside ``rows x cols``.

    Defaults to the center cell ``(rows // 2, cols // 2)``, which is ``(2, 2)``
    on a ``5x5`` grid.

    Args:
        rows: Number of grid rows.
        cols: Number of grid columns.
        start_pos: Optional explicit ``(row, col)`` coordinate.

    Returns:
        Validated in-bounds starting coordinate.

    Raises:
        ValueError: If ``start_pos`` is outside ``[0, rows) x [0, cols)``.
    """
    resolved = (rows // 2, cols // 2) if start_pos is None else (int(start_pos[0]), int(start_pos[1]))
    if not is_within_bounds(resolved, rows, cols):
        raise ValueError(
            f"Start position {resolved} is out of bounds for {rows}x{cols} grid."
        )
    return resolved


def is_within_bounds(pos: Coordinate, rows: int, cols: int) -> bool:
    """Return True if ``pos = (row, col)`` lies inside ``[0, rows) x [0, cols)``."""
    r, c = pos
    return 0 <= r < rows and 0 <= c < cols


def get_valid_moves(pos: Coordinate, rows: int, cols: int) -> List[MoveOption]:
    """Dynamically generate valid cardinal moves (Up, Down, Left, Right) from ``pos``.

    Performs explicit boundary checking against ``rows`` and ``cols`` so the
    agent never attempts an out-of-bounds move.

    Args:
        pos: Current ``(row, col)`` coordinate of the agent.
        rows: Number of grid rows.
        cols: Number of grid columns.

    Returns:
        List of valid ``MoveOption`` objects in ``(Up, Down, Left, Right)`` order.

    Raises:
        ValueError: If ``rows <= 0``, ``cols <= 0``, or ``pos`` is out of bounds.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Grid dimensions must be positive; got ({rows}, {cols}).")
    if not is_within_bounds(pos, rows, cols):
        raise ValueError(f"Position {pos} is out of bounds for {rows}x{cols} grid.")

    r, c = pos
    valid: List[MoveOption] = []
    for direction, (dr, dc) in DIRECTION_DELTAS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            valid.append(MoveOption(direction=direction, coordinate=(nr, nc)))
    return valid


def select_next_move(
    pos: Coordinate,
    rows: int,
    cols: int,
    discovered: FrozenSet[Coordinate] | set[Coordinate],
    strategy: ExplorationStrategy,
    rng: random.Random,
) -> Tuple[MoveOption, int, bool]:
    """Select the next valid move according to the exploration strategy.

    Args:
        pos: Agent's current coordinate.
        rows: Number of grid rows.
        cols: Number of grid columns.
        discovered: Set of already-discovered coordinates.
        strategy: Pure random walk or memory-guided preference.
        rng: Random number generator instance.

    Returns:
        Tuple ``(chosen_move, valid_move_count, used_memory_preference)``.

    Raises:
        RuntimeError: If no valid move exists (e.g., on a ``1x1`` grid).
    """
    valid_moves = get_valid_moves(pos, rows, cols)
    if not valid_moves:
        raise RuntimeError(f"No valid moves available from {pos} in {rows}x{cols} grid.")

    if strategy == ExplorationStrategy.MEMORY_GUIDED:
        unvisited = [move for move in valid_moves if move.coordinate not in discovered]
        if unvisited:
            return rng.choice(unvisited), len(valid_moves), True

    return rng.choice(valid_moves), len(valid_moves), False


def run_random_walk_exploration(
    grid_size: int = DEFAULT_GRID_SIZE,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    start_pos: Optional[Coordinate] = None,
    strategy: ExplorationStrategy = DEFAULT_STRATEGY,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    max_steps: Optional[int] = None,
    record_steps: bool = True,
) -> RandomWalkResult:
    """Simulate a Random Walk agent exploring an unknown 2D grid until full coverage.

    The agent tracks its current coordinate, generates valid cardinal moves
    dynamically at each step, logs newly discovered coordinates in a Python
    ``set``, and terminates once ``len(discovered) == rows * cols`` (or when
    ``max_steps`` is reached).

    Args:
        grid_size: Edge length for a square grid (default ``5`` -> ``5x5``).
        rows: Optional explicit row count overriding ``grid_size``.
        cols: Optional explicit column count overriding ``grid_size``.
        start_pos: Starting coordinate (default center ``(rows // 2, cols // 2)``).
        strategy: ``PURE_RANDOM_WALK`` (blind) or ``MEMORY_GUIDED`` (prefers
            unvisited adjacent cells).
        seed: Optional RNG seed for reproducible simulations.
        max_steps: Optional safety step cap. Defaults to
            ``max(10_000, total_cells * total_cells * DEFAULT_MAX_STEPS_MULTIPLIER)``.
        record_steps: Whether to retain full per-step telemetry (True by default).

    Returns:
        ``RandomWalkResult`` containing total steps, discovery log, and metrics.

    Raises:
        ValueError: If grid dimensions, start coordinate, or ``max_steps`` are invalid.
    """
    resolved_rows, resolved_cols = resolve_grid_dimensions(grid_size, rows=rows, cols=cols)
    resolved_start = resolve_start_position(resolved_rows, resolved_cols, start_pos=start_pos)
    total_cells = resolved_rows * resolved_cols

    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"max_steps must be positive when specified; got {max_steps}.")

    step_cap = (
        max_steps
        if max_steps is not None
        else max(10_000, total_cells * total_cells * DEFAULT_MAX_STEPS_MULTIPLIER)
    )
    rng = random.Random(seed)

    current_pos: Coordinate = resolved_start
    discovered: set[Coordinate] = {current_pos}
    visit_counts: Dict[Coordinate, int] = {current_pos: 1}
    discovery_log: List[DiscoveryLogEntry] = [
        DiscoveryLogEntry(
            discovery_order=1,
            coordinate=current_pos,
            discovered_at_step=0,
            direction=None,
        )
    ]
    trajectory: List[Coordinate] = [current_pos]
    step_records: List[StepRecord] = []

    steps_taken = 0
    revisits = 0

    while len(discovered) < total_cells and steps_taken < step_cap:
        chosen_move, valid_count, used_memory = select_next_move(
            pos=current_pos,
            rows=resolved_rows,
            cols=resolved_cols,
            discovered=discovered,
            strategy=strategy,
            rng=rng,
        )
        next_pos = chosen_move.coordinate
        steps_taken += 1

        is_new = next_pos not in discovered
        if is_new:
            discovered.add(next_pos)
            discovery_log.append(
                DiscoveryLogEntry(
                    discovery_order=len(discovered),
                    coordinate=next_pos,
                    discovered_at_step=steps_taken,
                    direction=chosen_move.direction.value,
                )
            )
        else:
            revisits += 1

        visit_counts[next_pos] = visit_counts.get(next_pos, 0) + 1
        if record_steps:
            trajectory.append(next_pos)
            step_records.append(
                StepRecord(
                    step=steps_taken,
                    direction=chosen_move.direction.value,
                    from_pos=current_pos,
                    to_pos=next_pos,
                    newly_discovered=is_new,
                    discovered_count=len(discovered),
                    total_cells=total_cells,
                    valid_move_count=valid_count,
                    used_memory_preference=used_memory,
                )
            )

        current_pos = next_pos

    unique_visited = len(discovered)
    fully_explored = unique_visited == total_cells
    stopped_by_limit = not fully_explored and steps_taken >= step_cap
    coverage_ratio = unique_visited / total_cells
    exploration_efficiency = (unique_visited - 1) / steps_taken if steps_taken > 0 else 1.0

    return RandomWalkResult(
        rows=resolved_rows,
        cols=resolved_cols,
        total_cells=total_cells,
        start_pos=resolved_start,
        final_pos=current_pos,
        strategy=strategy,
        total_steps=steps_taken,
        unique_visited=unique_visited,
        fully_explored=fully_explored,
        stopped_by_limit=stopped_by_limit,
        revisits=revisits,
        coverage_ratio=coverage_ratio,
        exploration_efficiency=exploration_efficiency,
        seed=seed,
        discovered_set=frozenset(discovered),
        discovery_log=tuple(discovery_log),
        trajectory=tuple(trajectory),
        steps=tuple(step_records),
        visit_counts=visit_counts,
    )


def _aggregate_trial_stats(
    strategy: ExplorationStrategy,
    results: Sequence[RandomWalkResult],
) -> StrategyTrialStats:
    """Aggregate summary statistics across multiple independent exploration trials."""
    if not results:
        raise ValueError("Cannot aggregate statistics over an empty list of results.")

    step_counts = tuple(res.total_steps for res in results)
    revisit_counts = [res.revisits for res in results]
    efficiencies = [res.exploration_efficiency for res in results]
    success_count = sum(1 for res in results if res.fully_explored)
    n = len(results)

    return StrategyTrialStats(
        strategy=strategy,
        num_trials=n,
        success_count=success_count,
        success_rate=100.0 * success_count / n,
        mean_steps=statistics.fmean(step_counts),
        std_steps=statistics.stdev(step_counts) if n > 1 else 0.0,
        median_steps=float(statistics.median(step_counts)),
        min_steps=min(step_counts),
        max_steps=max(step_counts),
        mean_revisits=statistics.fmean(revisit_counts),
        mean_efficiency=statistics.fmean(efficiencies),
        step_counts=step_counts,
    )


def compare_exploration_strategies(
    grid_size: int = DEFAULT_GRID_SIZE,
    *,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    start_pos: Optional[Coordinate] = None,
    num_trials: int = DEFAULT_NUM_TRIALS,
    seed: int = DEFAULT_RANDOM_SEED,
    max_steps: Optional[int] = None,
) -> ComparisonResult:
    """Compare Pure Random Walk against Memory-Guided Random Walk over ``num_trials``.

    Uses deterministic paired per-trial seeds derived from ``seed`` so both
    strategies are benchmarked cleanly and reproducibly.

    Args:
        grid_size: Edge length for square grids (default 5).
        rows: Optional explicit row count.
        cols: Optional explicit column count.
        start_pos: Optional starting coordinate (default center).
        num_trials: Number of independent trials per strategy (default 100).
        seed: Master seed for deriving per-trial seeds.
        max_steps: Optional step limit per trial.

    Returns:
        ``ComparisonResult`` with paired statistics and speedup factor.

    Raises:
        ValueError: If ``num_trials <= 0`` or grid/start parameters are invalid.
    """
    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive; got {num_trials}.")

    resolved_rows, resolved_cols = resolve_grid_dimensions(grid_size, rows=rows, cols=cols)
    resolved_start = resolve_start_position(resolved_rows, resolved_cols, start_pos=start_pos)
    total_cells = resolved_rows * resolved_cols

    master_rng = random.Random(seed)
    pure_results: List[RandomWalkResult] = []
    memory_results: List[RandomWalkResult] = []

    for _ in range(num_trials):
        trial_seed = master_rng.randrange(0, 2**31 - 1)
        pure_results.append(
            run_random_walk_exploration(
                rows=resolved_rows,
                cols=resolved_cols,
                start_pos=resolved_start,
                strategy=ExplorationStrategy.PURE_RANDOM_WALK,
                seed=trial_seed,
                max_steps=max_steps,
                record_steps=False,
            )
        )
        memory_results.append(
            run_random_walk_exploration(
                rows=resolved_rows,
                cols=resolved_cols,
                start_pos=resolved_start,
                strategy=ExplorationStrategy.MEMORY_GUIDED,
                seed=trial_seed,
                max_steps=max_steps,
                record_steps=False,
            )
        )

    pure_stats = _aggregate_trial_stats(ExplorationStrategy.PURE_RANDOM_WALK, pure_results)
    memory_stats = _aggregate_trial_stats(ExplorationStrategy.MEMORY_GUIDED, memory_results)

    speedup = (
        pure_stats.mean_steps / memory_stats.mean_steps
        if memory_stats.mean_steps > 0
        else 1.0
    )
    reduction_pct = (
        100.0 * (pure_stats.mean_steps - memory_stats.mean_steps) / pure_stats.mean_steps
        if pure_stats.mean_steps > 0
        else 0.0
    )

    return ComparisonResult(
        rows=resolved_rows,
        cols=resolved_cols,
        total_cells=total_cells,
        start_pos=resolved_start,
        num_trials=num_trials,
        seed=seed,
        optimal_lower_bound_steps=max(0, total_cells - 1),
        pure_stats=pure_stats,
        memory_stats=memory_stats,
        speedup_factor=speedup,
        step_reduction_percent=reduction_pct,
    )


def run_grid_scaling_study(
    grid_sizes: Sequence[int] = (3, 4, 5, 6, 7),
    *,
    num_trials: int = 30,
    seed: int = DEFAULT_RANDOM_SEED,
) -> List[GridScalingEntry]:
    """Measure empirical cover time growth across increasing grid dimensions.

    Args:
        grid_sizes: Sequence of square grid edge lengths to evaluate.
        num_trials: Number of Monte Carlo trials per grid size.
        seed: Master random seed.

    Returns:
        List of ``GridScalingEntry`` measurements ordered by ``grid_sizes``.
    """
    if not grid_sizes:
        raise ValueError("grid_sizes must not be empty.")
    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive; got {num_trials}.")

    entries: List[GridScalingEntry] = []
    for offset, size in enumerate(grid_sizes):
        comp = compare_exploration_strategies(
            grid_size=size,
            num_trials=num_trials,
            seed=seed + offset * 1009,
        )
        n = comp.total_cells
        log_n = math.log(n) if n > 1 else 0.0
        entries.append(
            GridScalingEntry(
                grid_size=size,
                total_cells=n,
                n_log_n_reference=n * log_n,
                n2_log_n_reference=(n * n) * log_n,
                pure_mean_steps=comp.pure_stats.mean_steps,
                memory_mean_steps=comp.memory_stats.mean_steps,
                speedup_factor=comp.speedup_factor,
            )
        )
    return entries


# ============================================================================
# Formatting & ASCII Visualization Helpers
# ============================================================================


def format_sample_output(result: RandomWalkResult) -> str:
    """Format the concise sample output line matching Question 49 specification."""
    if result.fully_explored:
        return f"Grid fully explored in {result.total_steps} steps."
    return (
        f"Grid partially explored ({result.unique_visited}/{result.total_cells} cells) "
        f"in {result.total_steps} steps."
    )


def format_ascii_grid(result: RandomWalkResult, mode: str = "visits") -> str:
    """Render an ASCII grid showing visit counts or discovery order per coordinate.

    Args:
        result: Completed ``RandomWalkResult``.
        mode: ``"visits"`` for visit frequency per cell, or ``"discovery"`` for
            1-based discovery order.

    Returns:
        Formatted multiline ASCII grid string.
    """
    if mode not in ("visits", "discovery"):
        raise ValueError(f"mode must be 'visits' or 'discovery'; got {mode!r}.")

    discovery_order_map: Dict[Coordinate, int] = {
        entry.coordinate: entry.discovery_order for entry in result.discovery_log
    }
    width = max(3, len(str(max(result.total_cells, max(result.visit_counts.values(), default=1)))))

    lines: List[str] = []
    border = "+" + "+".join("-" * (width + 2) for _ in range(result.cols)) + "+"
    lines.append(border)
    for r in range(result.rows):
        row_cells: List[str] = []
        for c in range(result.cols):
            coord = (r, c)
            if mode == "visits":
                val = result.visit_counts.get(coord, 0)
                token = str(val) if val > 0 else "."
            else:
                order = discovery_order_map.get(coord)
                token = str(order) if order is not None else "."
            if coord == result.start_pos:
                token = f"*{token}"
            row_cells.append(f" {token:>{width}} ")
        lines.append("|" + "|".join(row_cells) + "|")
        lines.append(border)
    return "\n".join(lines)


def format_exploration_summary(result: RandomWalkResult) -> str:
    """Format a rich human-readable report for a single exploration run."""
    strategy_label = (
        "Pure Random Walk (Blind Exploration)"
        if result.strategy == ExplorationStrategy.PURE_RANDOM_WALK
        else "Memory-Guided Random Walk (Prefer Unvisited Neighbors)"
    )
    status_label = "FULLY EXPLORED" if result.fully_explored else "STOPPED (MAX STEPS)"
    lines = [
        "=" * 74,
        "QUESTION 49: RANDOM WALK EXPLORATION AGENT",
        "=" * 74,
        f"Grid Size            : {result.rows}x{result.cols} ({result.total_cells} coordinates)",
        f"Start Position       : {result.start_pos}",
        f"Final Position       : {result.final_pos}",
        f"Strategy             : {strategy_label}",
        f"Random Seed          : {result.seed}",
        f"Termination Status   : {status_label}",
        f"Total Steps Taken    : {result.total_steps}",
        f"Unique Discovered    : {result.unique_visited} / {result.total_cells} ({result.coverage_ratio * 100:.1f}%)",
        f"Redundant Revisits   : {result.revisits}",
        f"Exploration Eff.     : {result.exploration_efficiency * 100:.2f}% (new cells / step)",
        f"Sample Output        : {format_sample_output(result)}",
        "",
        "VISIT COUNT HEATMAP (* marks start position):",
        format_ascii_grid(result, mode="visits"),
        "",
        "DISCOVERY ORDER MAP (* marks start position, 1 = first cell):",
        format_ascii_grid(result, mode="discovery"),
        "=" * 74,
    ]
    return "\n".join(lines)


def format_discovery_log(result: RandomWalkResult, max_rows: Optional[int] = None) -> str:
    """Format the ordered log of newly discovered coordinates."""
    entries = result.discovery_log
    if max_rows is not None and max_rows > 0:
        entries = entries[:max_rows]

    lines = [
        "DISCOVERY LOG (NEWLY DISCOVERED COORDINATES)",
        "-" * 60,
        f"{'Order':>5}  {'Coordinate':<12}  {'Step':>6}  {'Move Direction'}",
        "-" * 60,
    ]
    for entry in entries:
        direction = entry.direction if entry.direction is not None else "START"
        lines.append(
            f"{entry.discovery_order:5d}  {str(entry.coordinate):<12}  {entry.discovered_at_step:6d}  {direction}"
        )
    if max_rows is not None and len(result.discovery_log) > max_rows:
        lines.append(f"... ({len(result.discovery_log) - max_rows} additional discoveries omitted)")
    return "\n".join(lines)


def format_step_trace(result: RandomWalkResult, max_rows: int = 30) -> str:
    """Format a step-by-step execution trace table."""
    if not result.steps:
        return "No step trace available (0 steps taken or step recording disabled)."

    shown = result.steps[:max_rows] if max_rows > 0 else result.steps
    lines = [
        "STEP-BY-STEP RANDOM WALK TRACE",
        "-" * 78,
        f"{'Step':>4}  {'Action':<6}  {'From':<8}  {'To':<8}  {'Valid':>5}  {'Status':<11}  {'Discovered'}",
        "-" * 78,
    ]
    for rec in shown:
        status = "NEW" if rec.newly_discovered else "REVISIT"
        if rec.used_memory_preference:
            status = f"{status} (MEM)"
        lines.append(
            f"{rec.step:4d}  {rec.direction:<6}  {str(rec.from_pos):<8}  {str(rec.to_pos):<8}  "
            f"{rec.valid_move_count:5d}  {status:<11}  {rec.discovered_count}/{rec.total_cells}"
        )
    if max_rows > 0 and len(result.steps) > max_rows:
        lines.append(f"... ({len(result.steps) - max_rows} additional steps omitted)")
    return "\n".join(lines)


def format_comparison_summary(comparison: ComparisonResult) -> str:
    """Format a comparative summary of Pure Random Walk vs Memory-Guided Walk."""
    p = comparison.pure_stats
    m = comparison.memory_stats
    lines = [
        "=" * 78,
        f"RANDOM WALK EXPLORATION COMPARISON ({comparison.num_trials} PAIRED TRIALS)",
        "=" * 78,
        f"Grid: {comparison.rows}x{comparison.cols} ({comparison.total_cells} cells) | "
        f"Start: {comparison.start_pos} | Optimal Lower Bound: {comparison.optimal_lower_bound_steps} steps",
        "-" * 78,
        f"{'Strategy':<28} {'Mean':>8} {'Std':>8} {'Median':>8} {'Min':>6} {'Max':>6} {'Revisits':>9}",
        "-" * 78,
        (
            f"{'Pure Random Walk':<28} {p.mean_steps:8.2f} {p.std_steps:8.2f} "
            f"{p.median_steps:8.1f} {p.min_steps:6d} {p.max_steps:6d} {p.mean_revisits:9.2f}"
        ),
        (
            f"{'Memory-Guided (Challenge)':<28} {m.mean_steps:8.2f} {m.std_steps:8.2f} "
            f"{m.median_steps:8.1f} {m.min_steps:6d} {m.max_steps:6d} {m.mean_revisits:9.2f}"
        ),
        "-" * 78,
        (
            f"Memory-Guided Speedup: {comparison.speedup_factor:.2f}x faster "
            f"({comparison.step_reduction_percent:.1f}% fewer steps on average)"
        ),
        "=" * 78,
    ]
    return "\n".join(lines)


def format_scaling_table(entries: Sequence[GridScalingEntry]) -> str:
    """Format the multi-grid cover-time scaling table."""
    lines = [
        "GRID SCALING STUDY (COVER TIME vs N = GRID_SIZE^2)",
        "-" * 76,
        f"{'Grid':<7} {'Cells(N)':>8} {'Pure Mean':>11} {'Mem Mean':>10} {'Speedup':>9} {'N^2 log N':>12}",
        "-" * 76,
    ]
    for entry in entries:
        lines.append(
            f"{entry.grid_size}x{entry.grid_size:<5} {entry.total_cells:8d} "
            f"{entry.pure_mean_steps:11.2f} {entry.memory_mean_steps:10.2f} "
            f"{entry.speedup_factor:8.2f}x {entry.n2_log_n_reference:12.1f}"
        )
    return "\n".join(lines)


# ============================================================================
# Matplotlib Visualization
# ============================================================================


def plot_exploration_results(
    result: RandomWalkResult,
    comparison: Optional[ComparisonResult] = None,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Generate a 4-panel Matplotlib diagnostic visualization for Question 49.

    Panels:
        1. Grid visit-frequency heatmap with start and end positions annotated.
        2. Discovery progress curve (unique discovered cells vs step number).
        3. Discovery-order spatial heatmap showing exploration sequence.
        4. Pure vs Memory-Guided step distribution (if ``comparison`` supplied)
           or per-step discovery vs revisit breakdown.

    Args:
        result: Completed ``RandomWalkResult`` to visualize.
        comparison: Optional ``ComparisonResult`` for Panel 4 boxplot.
        save_path: Optional image path to save the figure.
        show: Whether to invoke ``plt.show()``.

    Returns:
        Saved ``Path`` when ``save_path`` is provided, otherwise ``None``.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import numpy as np

    visit_matrix = np.zeros((result.rows, result.cols), dtype=int)
    for (r, c), count in result.visit_counts.items():
        visit_matrix[r, c] = count

    discovery_matrix = np.full((result.rows, result.cols), np.nan)
    for entry in result.discovery_log:
        r, c = entry.coordinate
        discovery_matrix[r, c] = entry.discovery_order

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    strategy_name = (
        "Pure Random Walk"
        if result.strategy == ExplorationStrategy.PURE_RANDOM_WALK
        else "Memory-Guided Random Walk"
    )
    fig.suptitle(
        f"Question 49: {strategy_name} on {result.rows}x{result.cols} Grid "
        f"({result.total_steps} steps)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Visit Count Heatmap
    ax_visits = axes[0, 0]
    im1 = ax_visits.imshow(visit_matrix, cmap="YlOrRd", aspect="equal")
    fig.colorbar(im1, ax=ax_visits, fraction=0.046, pad=0.04, label="Visits")
    for r in range(result.rows):
        for c in range(result.cols):
            val = int(visit_matrix[r, c])
            tag = f"{val}\n(S)" if (r, c) == result.start_pos else str(val)
            color = "white" if val > visit_matrix.max() * 0.55 else "black"
            ax_visits.text(c, r, tag, ha="center", va="center", color=color, fontsize=9)
    ax_visits.set_title("Cell Visit-Count Heatmap (S = Start)")
    ax_visits.set_xlabel("Column")
    ax_visits.set_ylabel("Row")
    ax_visits.set_xticks(range(result.cols))
    ax_visits.set_yticks(range(result.rows))

    # Panel 2: Discovery Progress Curve
    ax_prog = axes[0, 1]
    if result.steps:
        step_x = [0] + [rec.step for rec in result.steps]
        disc_y = [1] + [rec.discovered_count for rec in result.steps]
    else:
        step_x = [0]
        disc_y = [result.unique_visited]
    ax_prog.plot(step_x, disc_y, color="steelblue", linewidth=2.0, label="Discovered Cells")
    ax_prog.axhline(
        result.total_cells,
        color="seagreen",
        linestyle="--",
        linewidth=1.2,
        label=f"Full Grid ({result.total_cells} cells)",
    )
    ax_prog.set_title("State Discovery Over Time (Coupon-Collector Plateau)")
    ax_prog.set_xlabel("Step Number")
    ax_prog.set_ylabel("Unique Coordinates Discovered")
    ax_prog.set_ylim(0, result.total_cells + 1.5)
    ax_prog.grid(True, linestyle="--", alpha=0.4)
    ax_prog.legend(loc="lower right", fontsize=8)

    # Panel 3: Discovery Order Heatmap
    ax_order = axes[1, 0]
    im2 = ax_order.imshow(discovery_matrix, cmap="viridis", aspect="equal")
    fig.colorbar(im2, ax=ax_order, fraction=0.046, pad=0.04, label="Discovery Order")
    for r in range(result.rows):
        for c in range(result.cols):
            val = discovery_matrix[r, c]
            if not np.isnan(val):
                order_int = int(val)
                color = "white" if order_int < result.total_cells * 0.5 else "black"
                ax_order.text(c, r, f"#{order_int}", ha="center", va="center", color=color, fontsize=9)
    ax_order.set_title("Spatial Discovery Sequence (#1 = Start)")
    ax_order.set_xlabel("Column")
    ax_order.set_ylabel("Row")
    ax_order.set_xticks(range(result.cols))
    ax_order.set_yticks(range(result.rows))

    # Panel 4: Strategy Comparison or Step Breakdown
    ax_comp = axes[1, 1]
    if comparison is not None:
        bp = ax_comp.boxplot(
            [list(comparison.pure_stats.step_counts), list(comparison.memory_stats.step_counts)],
            tick_labels=["Pure Random Walk", "Memory-Guided"],
            patch_artist=True,
        )
        bp["boxes"][0].set_facecolor("salmon")
        bp["boxes"][1].set_facecolor("mediumseagreen")
        ax_comp.axhline(
            comparison.optimal_lower_bound_steps,
            color="navy",
            linestyle="--",
            linewidth=1.1,
            label=f"Theoretical Min ({comparison.optimal_lower_bound_steps} steps)",
        )
        ax_comp.set_title(
            f"Cover Time Comparison ({comparison.num_trials} Trials | "
            f"{comparison.speedup_factor:.2f}x Speedup)"
        )
        ax_comp.set_ylabel("Total Steps to Explore Grid")
        ax_comp.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax_comp.legend(loc="upper right", fontsize=8)
    else:
        new_steps = result.unique_visited - 1
        categories = ["New Discoveries", "Redundant Revisits"]
        counts = [new_steps, result.revisits]
        bars = ax_comp.bar(categories, counts, color=["mediumseagreen", "salmon"], width=0.5)
        for bar, cnt in zip(bars, counts):
            ax_comp.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(counts, default=1) * 0.02,
                str(cnt),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax_comp.set_title("Step Breakdown: Discovery vs Redundant Revisits")
        ax_comp.set_ylabel("Number of Steps")
        ax_comp.grid(True, axis="y", linestyle="--", alpha=0.4)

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
# Theoretical Foundations & University Viva Voce Reference
# ============================================================================


def get_theoretical_foundations() -> str:
    """Return structured theoretical foundations for Question 49."""
    return "\n".join(
        [
            "==========================================================================",
            "THEORETICAL FOUNDATIONS: RANDOM WALK EXPLORATION IN UNKNOWN ENVIRONMENTS",
            "==========================================================================",
            "1. Online Search & Unknown Environments:",
            "   In an unknown environment, the agent does not possess the full state-",
            "   space graph in advance. It only discovers states and boundary limits",
            "   incrementally by executing actions and observing new coordinates.",
            "",
            "2. Blind Exploration (Pure Random Walk):",
            "   At each coordinate (r, c), the agent dynamically checks which cardinal",
            "   moves (Up, Down, Left, Right) remain within [0, rows) x [0, cols) and",
            "   samples one uniformly at random. Newly reached coordinates are added",
            "   to a Python set `discovered`, terminating when len(discovered) == N.",
            "",
            "3. Why Pure Random Walk is Inefficient (Cover Time & Coupon Collector):",
            "   Even on a tiny 5x5 grid (N = 25 cells, optimal Hamiltonian path = 24",
            "   steps), a pure random walk typically takes ~150-250+ steps because it",
            "   revisits interior cells repeatedly and spends most of its time hunting",
            "   for the last 2-3 unvisited corner/edge cells (O(N^2 log N) expectation).",
            "",
            "4. Memory-Guided Random Walk (Optional Challenge):",
            "   By checking whether adjacent valid moves are outside `discovered`,",
            "   the agent prefers unvisited neighbors and uses random selection only",
            "   to break ties or escape local dead-ends where all neighbors are known.",
            "==========================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 49."""
    return [
        {
            "question": "Why is a pure random walk inefficient for exploring a grid?",
            "answer": (
                "A pure random walk is memoryless: it does not avoid coordinates it has "
                "already visited. While the first ~70% of cells are found quickly, "
                "discovering the last few isolated corner or edge cells suffers from a "
                "coupon-collector slowdown where the agent repeatedly wanders over "
                "previously visited interior squares. On a 5x5 grid, the optimal lower "
                "bound is 24 steps, yet a pure random walk commonly needs 150-250+ steps "
                "(expected cover-time scaling up to O(N^2 log N) on general graphs)."
            ),
        },
        {
            "question": "What defines an 'unknown environment' in online search?",
            "answer": (
                "In an unknown environment, the agent has no global map of states, "
                "obstacles, or goal locations before acting. It must physically move "
                "through the environment to discover states, test boundary constraints "
                "dynamically, and build an internal representation (such as a discovered "
                "set or visited map) from direct experience."
            ),
        },
        {
            "question": "Why do we store discovered coordinates in a Python `set`?",
            "answer": (
                "A Python `set` automatically deduplicates coordinates and provides "
                "O(1) average-time membership checks (`coord not in discovered`) and "
                "insertions (`discovered.add(coord)`). It also makes the termination "
                "condition trivial and exact: `while len(discovered) < rows * cols`."
            ),
        },
        {
            "question": "How does adding 1-step memory (the Optional Challenge) change behavior?",
            "answer": (
                "Instead of treating `discovered` solely as a passive termination log, "
                "the agent checks `discovered` before choosing a move and prioritizes "
                "unvisited adjacent coordinates. It only falls back to random moves over "
                "already-visited cells when trapped in a pocket whose immediate neighbors "
                "have all been explored, slashing redundant revisits and cover time."
            ),
        },
        {
            "question": "Why must valid moves be generated dynamically instead of hardcoding all 4 directions?",
            "answer": (
                "At corners (e.g., (0, 0)) only 2 moves are in bounds, and along edges "
                "only 3 moves are in bounds. Generating moves dynamically with boundary "
                "checks guarantees the agent never steps outside [0, rows) x [0, cols) "
                "and prevents wasted wall-bump actions."
            ),
        },
    ]
