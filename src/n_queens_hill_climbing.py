"""N-Queens Solver using Steepest-Ascent Hill Climbing (Question 42).

This module implements discrete Local Search for the N-Queens problem
(defaulting to the classic 8-Queens problem) using Steepest-Ascent (greedy
min-conflict) Hill Climbing, along with Random-Restart Hill Climbing to
escape local minima and guarantee finding a 0-attack solution.

State Representation:
    A 1D list of ``N`` integers ``board[row] = col`` where ``0 <= col < N``.
    Encoding one queen per row reduces the state space from
    ``C(N^2, N)`` (approx. 4.4 billion for N=8) down to ``N^N``
    (16,777,216 for N=8) and eliminates row conflicts by construction.

Heuristic / Objective Function:
    ``h(board)`` counts the total number of pairs of queens attacking each
    other along columns or diagonals. Minimizing ``h(board)`` to ``0`` yields
    a valid N-Queens solution.

Complexity:
    * Heuristic evaluation: ``O(N^2)`` time, ``O(1)`` auxiliary space.
    * Neighbor generation: ``N * (N - 1) = O(N^2)`` neighbors per step
      (56 neighbors for ``N = 8``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import random
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple


DEFAULT_BOARD_SIZE: int = 8
DEFAULT_RANDOM_SEED: int = 42
DEFAULT_MAX_STEPS: int = 1_000
DEFAULT_MAX_RESTARTS: int = 100
SAMPLE_INITIAL_BOARD: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)

TieBreakingStrategy = Literal["first", "random"]


class TerminationReason(str, Enum):
    """Reason why a single Steepest-Ascent Hill Climbing run terminated."""

    SOLVED = "solved"
    LOCAL_MINIMUM_REACHED = "local_minimum_reached"
    MAX_STEPS_REACHED = "max_steps_reached"


@dataclass(frozen=True)
class QueenMove:
    """Single-queen column transition between consecutive Hill Climbing steps."""

    row: int
    from_col: int
    to_col: int

    def to_dict(self) -> Dict[str, int]:
        """Return a JSON-serializable dictionary representation of the move."""
        return {
            "row": self.row,
            "from_col": self.from_col,
            "to_col": self.to_col,
        }


@dataclass(frozen=True)
class ClimbStepRecord:
    """Snapshot of a single state along a Hill Climbing trajectory."""

    step: int
    board: Tuple[int, ...]
    attacks: int
    move: Optional[QueenMove]
    neighbors_evaluated: int
    best_neighbor_attacks: Optional[int]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this step."""
        return {
            "step": self.step,
            "board": list(self.board),
            "attacks": self.attacks,
            "move": self.move.to_dict() if self.move is not None else None,
            "neighbors_evaluated": self.neighbors_evaluated,
            "best_neighbor_attacks": self.best_neighbor_attacks,
        }


@dataclass(frozen=True)
class NQueensHillClimbingResult:
    """Outcome of a single Steepest-Ascent Hill Climbing run for N-Queens."""

    board_size: int
    initial_board: Tuple[int, ...]
    initial_attacks: int
    final_board: Tuple[int, ...]
    final_attacks: int
    solved: bool
    is_local_minimum: bool
    steps: int
    neighbors_evaluated: int
    termination_reason: TerminationReason
    tie_breaking: TieBreakingStrategy
    history: List[ClimbStepRecord]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "board_size": self.board_size,
            "initial_board": list(self.initial_board),
            "initial_attacks": self.initial_attacks,
            "final_board": list(self.final_board),
            "final_attacks": self.final_attacks,
            "solved": self.solved,
            "is_local_minimum": self.is_local_minimum,
            "steps": self.steps,
            "neighbors_evaluated": self.neighbors_evaluated,
            "termination_reason": self.termination_reason.value,
            "tie_breaking": self.tie_breaking,
            "elapsed_seconds": self.elapsed_seconds,
            "formatted_output": format_n_queens_outcome(self),
            "history": [record.to_dict() for record in self.history],
        }


@dataclass(frozen=True)
class RandomRestartNQueensResult:
    """Outcome of Random-Restart Steepest-Ascent Hill Climbing for N-Queens."""

    board_size: int
    max_restarts: int
    restarts_used: int
    solved: bool
    best_board: Tuple[int, ...]
    best_attacks: int
    total_steps: int
    total_neighbors_evaluated: int
    winning_restart: Optional[int]
    runs: List[NQueensHillClimbingResult]
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "board_size": self.board_size,
            "max_restarts": self.max_restarts,
            "restarts_used": self.restarts_used,
            "solved": self.solved,
            "best_board": list(self.best_board),
            "best_attacks": self.best_attacks,
            "total_steps": self.total_steps,
            "total_neighbors_evaluated": self.total_neighbors_evaluated,
            "winning_restart": self.winning_restart,
            "elapsed_seconds": self.elapsed_seconds,
            "formatted_output": format_random_restart_outcome(self),
            "runs": [run.to_dict() for run in self.runs],
        }


def validate_board(board: Sequence[int]) -> List[int]:
    """Validate and copy a 1D N-Queens board representation.

    Each index ``r`` represents a row and ``board[r]`` is the 0-based column
    position of the queen in row ``r``.
    """
    if isinstance(board, (str, bytes)) or not isinstance(board, Sequence):
        raise ValueError("board must be a sequence of integers.")
    n = len(board)
    if n < 1:
        raise ValueError("board must contain at least 1 row.")

    validated: List[int] = []
    for row, col in enumerate(board):
        if isinstance(col, bool) or not isinstance(col, int):
            raise ValueError(
                f"Invalid column at row {row}: expected int, got {type(col).__name__}."
            )
        if col < 0 or col >= n:
            raise ValueError(
                f"Column {col} at row {row} is out of bounds [0, {n - 1}]."
            )
        validated.append(col)
    return validated


def parse_board_string(raw: str) -> List[int]:
    """Parse a board string like ``'[0,1,2,3,4,5,6,7]'`` or ``'0 1 2 3 4 5 6 7'``."""
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("Board string cannot be empty.")

    tokens = [tok for tok in cleaned.replace(",", " ").split() if tok]
    try:
        values = [int(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(f"Board values must be integers: {raw!r}") from exc
    return validate_board(values)


def generate_random_board(
    board_size: int = DEFAULT_BOARD_SIZE,
    rng: Optional[random.Random] = None,
    seed: Optional[int] = None,
) -> List[int]:
    """Generate a random N-Queens initial configuration with one queen per row."""
    if isinstance(board_size, bool) or not isinstance(board_size, int) or board_size < 1:
        raise ValueError("board_size must be a positive integer.")
    generator = rng if rng is not None else random.Random(seed)
    return [generator.randrange(board_size) for _ in range(board_size)]


def count_attacking_pairs(board: Sequence[int]) -> int:
    """Count the number of pairs of attacking queens on the board.

    Because the 1D state ``board[row] = col`` places exactly one queen per row,
    two queens ``(i, board[i])`` and ``(j, board[j])`` (with ``i < j``) attack
    each other if and only if:
      * Same column: ``board[i] == board[j]``
      * Same diagonal: ``abs(board[i] - board[j]) == abs(i - j)``

    Time Complexity: ``O(N^2)`` via nested pair loops.
    Space Complexity: ``O(1)`` auxiliary memory.
    """
    validated = validate_board(board)
    n = len(validated)
    attacks = 0
    for i in range(n):
        col_i = validated[i]
        for j in range(i + 1, n):
            col_j = validated[j]
            if col_i == col_j or abs(col_i - col_j) == (j - i):
                attacks += 1
    return attacks


def find_attacking_pairs(board: Sequence[int]) -> List[Tuple[int, int]]:
    """Return the list of ``(row_i, row_j)`` pairs whose queens attack each other."""
    validated = validate_board(board)
    n = len(validated)
    pairs: List[Tuple[int, int]] = []
    for i in range(n):
        col_i = validated[i]
        for j in range(i + 1, n):
            col_j = validated[j]
            if col_i == col_j or abs(col_i - col_j) == (j - i):
                pairs.append((i, j))
    return pairs


def generate_neighbors(board: Sequence[int]) -> List[Tuple[List[int], QueenMove]]:
    """Generate all ``N * (N - 1)`` single-queen column-move neighbors.

    For each row ``r`` and each column ``c != board[r]``, produces a neighbor
    board where only queen ``r`` moves to column ``c``, paired with its
    ``QueenMove``.

    Time & Space Complexity: ``O(N^2)`` neighbors of size ``N``.
    """
    validated = validate_board(board)
    n = len(validated)
    neighbors: List[Tuple[List[int], QueenMove]] = []
    for row in range(n):
        current_col = validated[row]
        for col in range(n):
            if col == current_col:
                continue
            candidate = list(validated)
            candidate[row] = col
            neighbors.append((candidate, QueenMove(row=row, from_col=current_col, to_col=col)))
    return neighbors


def format_board_compact(board: Sequence[int]) -> str:
    """Format a board as a compact list string without spaces (e.g. ``[2,5,3,1,7,4,6,0]``)."""
    return "[" + ",".join(str(col) for col in board) + "]"


def format_n_queens_outcome(result: NQueensHillClimbingResult) -> str:
    """Format the concise output line summarizing solution or local minimum."""
    board_str = format_board_compact(result.final_board)
    if result.solved:
        return f"Solution found with 0 attacks. Board: {board_str}"
    unit = "attack" if result.final_attacks == 1 else "attacks"
    if result.is_local_minimum:
        return f"Stuck in local minimum with {result.final_attacks} {unit}. Board: {board_str}"
    return (
        f"Stopped at max steps with {result.final_attacks} {unit}. Board: {board_str}"
    )


def format_random_restart_outcome(result: RandomRestartNQueensResult) -> str:
    """Format the concise output line for Random-Restart N-Queens."""
    board_str = format_board_compact(result.best_board)
    if result.solved:
        return (
            f"Solution found in {result.restarts_used} restart"
            f"{'s' if result.restarts_used != 1 else ''} with 0 attacks. "
            f"Board: {board_str}"
        )
    unit = "attack" if result.best_attacks == 1 else "attacks"
    return (
        f"No 0-attack solution after {result.restarts_used} restarts "
        f"(best {result.best_attacks} {unit}). Board: {board_str}"
    )


def steepest_ascent_n_queens(
    initial_board: Optional[Sequence[int]] = None,
    board_size: int = DEFAULT_BOARD_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    tie_breaking: TieBreakingStrategy = "first",
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> NQueensHillClimbingResult:
    """Solve N-Queens using Steepest-Ascent (min-conflict) Hill Climbing.

    At each step, generates all ``N * (N - 1)`` neighbors obtained by moving a
    single queen within her row and selects the neighbor with the strictly
    lowest number of attacking pairs. Stops when ``attacks == 0`` or when no
    neighbor strictly improves upon the current board (local minimum).

    Args:
        initial_board: Optional starting configuration. When ``None``, a
            random board of size ``board_size`` is generated.
        board_size: Board dimension ``N`` used when ``initial_board`` is None.
        max_steps: Safety limit on accepted hill-climbing transitions.
        tie_breaking: ``"first"`` (deterministic row-major order) or ``"random"``
            (uniformly sample among tied minimum-attack neighbors).
        seed: Optional random seed used when ``rng`` is None.
        rng: Optional ``random.Random`` instance for reproducibility.

    Returns:
        ``NQueensHillClimbingResult`` containing the final board, attack count,
        local-minimum flag, and full step history.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")
    if tie_breaking not in ("first", "random"):
        raise ValueError("tie_breaking must be 'first' or 'random'.")

    generator = rng if rng is not None else random.Random(seed)
    start_board = (
        validate_board(initial_board)
        if initial_board is not None
        else generate_random_board(board_size=board_size, rng=generator)
    )
    n = len(start_board)

    t0 = time.perf_counter()
    current_board = list(start_board)
    current_attacks = count_attacking_pairs(current_board)
    initial_attacks = current_attacks

    history: List[ClimbStepRecord] = []
    total_neighbors_evaluated = 0
    steps = 0
    last_move: Optional[QueenMove] = None
    termination = TerminationReason.LOCAL_MINIMUM_REACHED

    if current_attacks == 0:
        history.append(
            ClimbStepRecord(
                step=0,
                board=tuple(current_board),
                attacks=0,
                move=None,
                neighbors_evaluated=0,
                best_neighbor_attacks=None,
            )
        )
        termination = TerminationReason.SOLVED
    else:
        while True:
            neighbors = generate_neighbors(current_board)
            total_neighbors_evaluated += len(neighbors)

            best_attacks: Optional[int] = None
            best_candidates: List[Tuple[List[int], QueenMove]] = []
            for neighbor_board, move in neighbors:
                score = count_attacking_pairs(neighbor_board)
                if best_attacks is None or score < best_attacks:
                    best_attacks = score
                    best_candidates = [(neighbor_board, move)]
                elif score == best_attacks:
                    best_candidates.append((neighbor_board, move))

            history.append(
                ClimbStepRecord(
                    step=steps,
                    board=tuple(current_board),
                    attacks=current_attacks,
                    move=last_move,
                    neighbors_evaluated=len(neighbors),
                    best_neighbor_attacks=best_attacks,
                )
            )

            # Stop if no neighbor strictly reduces the attacking pairs (local minimum).
            if best_attacks is None or best_attacks >= current_attacks:
                termination = TerminationReason.LOCAL_MINIMUM_REACHED
                break

            if steps >= max_steps:
                termination = TerminationReason.MAX_STEPS_REACHED
                break

            if tie_breaking == "random":
                chosen_board, chosen_move = generator.choice(best_candidates)
            else:
                chosen_board, chosen_move = best_candidates[0]

            current_board = chosen_board
            current_attacks = best_attacks
            last_move = chosen_move
            steps += 1

            if current_attacks == 0:
                history.append(
                    ClimbStepRecord(
                        step=steps,
                        board=tuple(current_board),
                        attacks=0,
                        move=last_move,
                        neighbors_evaluated=0,
                        best_neighbor_attacks=None,
                    )
                )
                termination = TerminationReason.SOLVED
                break

    elapsed = time.perf_counter() - t0
    return NQueensHillClimbingResult(
        board_size=n,
        initial_board=tuple(start_board),
        initial_attacks=initial_attacks,
        final_board=tuple(current_board),
        final_attacks=current_attacks,
        solved=current_attacks == 0,
        is_local_minimum=termination == TerminationReason.LOCAL_MINIMUM_REACHED,
        steps=steps,
        neighbors_evaluated=total_neighbors_evaluated,
        termination_reason=termination,
        tie_breaking=tie_breaking,
        history=history,
        elapsed_seconds=elapsed,
    )


def random_restart_n_queens(
    board_size: int = DEFAULT_BOARD_SIZE,
    max_restarts: int = DEFAULT_MAX_RESTARTS,
    max_steps_per_restart: int = DEFAULT_MAX_STEPS,
    tie_breaking: TieBreakingStrategy = "random",
    initial_board: Optional[Sequence[int]] = None,
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    rng: Optional[random.Random] = None,
) -> RandomRestartNQueensResult:
    """Solve N-Queens via Random-Restart Steepest-Ascent Hill Climbing.

    Optional Challenge implementation: repeatedly runs Steepest-Ascent Hill
    Climbing from fresh random initial boards until a 0-attack configuration is
    discovered or ``max_restarts`` is exhausted.

    Note:
        For ``board_size`` in ``{2, 3}``, no N-Queens solution exists, so the
        loop runs ``max_restarts`` times and returns the lowest-conflict board.
    """
    if isinstance(board_size, bool) or not isinstance(board_size, int) or board_size < 1:
        raise ValueError("board_size must be a positive integer.")
    if isinstance(max_restarts, bool) or not isinstance(max_restarts, int) or max_restarts < 1:
        raise ValueError("max_restarts must be a positive integer.")

    generator = rng if rng is not None else random.Random(seed)
    validated_first = validate_board(initial_board) if initial_board is not None else None
    effective_n = len(validated_first) if validated_first is not None else board_size

    t0 = time.perf_counter()
    runs: List[NQueensHillClimbingResult] = []
    best_board: Optional[Tuple[int, ...]] = None
    best_attacks: Optional[int] = None
    winning_restart: Optional[int] = None

    for restart_idx in range(1, max_restarts + 1):
        start = validated_first if (restart_idx == 1 and validated_first is not None) else None
        run = steepest_ascent_n_queens(
            initial_board=start,
            board_size=effective_n,
            max_steps=max_steps_per_restart,
            tie_breaking=tie_breaking,
            rng=generator,
        )
        runs.append(run)

        if best_attacks is None or run.final_attacks < best_attacks:
            best_attacks = run.final_attacks
            best_board = run.final_board

        if run.solved:
            winning_restart = restart_idx
            break

    elapsed = time.perf_counter() - t0
    assert best_board is not None and best_attacks is not None

    return RandomRestartNQueensResult(
        board_size=effective_n,
        max_restarts=max_restarts,
        restarts_used=len(runs),
        solved=best_attacks == 0,
        best_board=best_board,
        best_attacks=best_attacks,
        total_steps=sum(r.steps for r in runs),
        total_neighbors_evaluated=sum(r.neighbors_evaluated for r in runs),
        winning_restart=winning_restart,
        runs=runs,
        elapsed_seconds=elapsed,
    )


def analyze_local_minima_rate(
    board_size: int = DEFAULT_BOARD_SIZE,
    trials: int = 100,
    tie_breaking: TieBreakingStrategy = "first",
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, object]:
    """Measure how often single-run Steepest-Ascent gets stuck vs solves N-Queens."""
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer.")

    rng = random.Random(seed)
    solved_count = 0
    stuck_count = 0
    attack_histogram: Dict[int, int] = {}
    total_steps = 0

    for _ in range(trials):
        run = steepest_ascent_n_queens(
            board_size=board_size,
            tie_breaking=tie_breaking,
            rng=rng,
        )
        total_steps += run.steps
        attack_histogram[run.final_attacks] = attack_histogram.get(run.final_attacks, 0) + 1
        if run.solved:
            solved_count += 1
        elif run.is_local_minimum:
            stuck_count += 1

    return {
        "board_size": board_size,
        "trials": trials,
        "tie_breaking": tie_breaking,
        "solved_count": solved_count,
        "stuck_count": stuck_count,
        "solve_rate_pct": round(100.0 * solved_count / trials, 2),
        "stuck_rate_pct": round(100.0 * stuck_count / trials, 2),
        "avg_steps": round(total_steps / trials, 2),
        "attack_histogram": dict(sorted(attack_histogram.items())),
    }


def render_ascii_board(board: Sequence[int]) -> str:
    """Render an N x N chessboard in ASCII showing queens (``Q``) and attacking pairs."""
    validated = validate_board(board)
    n = len(validated)
    conflicts = find_attacking_pairs(validated)
    attacked_rows = {r for pair in conflicts for r in pair}

    col_header = "    " + " ".join(str(c) for c in range(n))
    border = "  +" + "-" * (2 * n + 1) + "+"
    lines = [col_header, border]
    for row in range(n):
        cells = []
        for col in range(n):
            if validated[row] == col:
                cells.append("*" if row in attacked_rows else "Q")
            else:
                cells.append(".")
        lines.append(f"{row} | " + " ".join(cells) + " |")
    lines.append(border)
    if conflicts:
        pair_labels = ", ".join(f"R{i}-R{j}" for i, j in conflicts)
        lines.append(f"Legend: Q = safe queen, * = conflicting queen ({pair_labels})")
    else:
        lines.append("Legend: Q = safe queen (0 attacking pairs)")
    return "\n".join(lines)


def format_climb_trace(result: NQueensHillClimbingResult) -> str:
    """Format a complete human-readable report and step-by-step Hill Climbing trace."""
    lines = [
        "======================================================================",
        f"STEEPEST-ASCENT HILL CLIMBING: {result.board_size}-QUEENS",
        "======================================================================",
        f"Initial Board        : {format_board_compact(result.initial_board)} "
        f"(attacks = {result.initial_attacks})",
        f"Final Board          : {format_board_compact(result.final_board)} "
        f"(attacks = {result.final_attacks})",
        f"Outcome              : {format_n_queens_outcome(result)}",
        f"Termination Reason   : {result.termination_reason.value}",
        f"Tie-Breaking         : {result.tie_breaking}",
        f"Steps Taken          : {result.steps}",
        f"Neighbors Evaluated  : {result.neighbors_evaluated}",
        f"Elapsed Time         : {result.elapsed_seconds * 1000:.3f} ms",
        "----------------------------------------------------------------------",
        "Step-by-Step Trajectory:",
        f"{'Step':>4}  {'Attacks':>7}  {'Move':<16}  Board",
    ]
    for record in result.history:
        move_str = (
            f"R{record.move.row}: C{record.move.from_col}->C{record.move.to_col}"
            if record.move is not None
            else "(start)"
        )
        lines.append(
            f"{record.step:>4}  {record.attacks:>7}  {move_str:<16}  "
            f"{format_board_compact(record.board)}"
        )
    lines.extend(
        [
            "----------------------------------------------------------------------",
            "Final Board Visualization:",
            render_ascii_board(result.final_board),
            "======================================================================",
        ]
    )
    return "\n".join(lines)


def format_random_restart_summary(result: RandomRestartNQueensResult) -> str:
    """Format a detailed summary for Random-Restart N-Queens Hill Climbing."""
    lines = [
        "======================================================================",
        f"RANDOM-RESTART HILL CLIMBING: {result.board_size}-QUEENS",
        "======================================================================",
        f"Outcome              : {format_random_restart_outcome(result)}",
        f"Restarts Used        : {result.restarts_used} / {result.max_restarts}",
        f"Best Board           : {format_board_compact(result.best_board)}",
        f"Final Attacks        : {result.best_attacks}",
        f"Total Steps          : {result.total_steps}",
        f"Neighbors Evaluated  : {result.total_neighbors_evaluated}",
        f"Elapsed Time         : {result.elapsed_seconds * 1000:.3f} ms",
        "----------------------------------------------------------------------",
        f"{'Run':>4}  {'Start Attacks':>13}  {'End Attacks':>11}  {'Steps':>6}  Status",
    ]
    for idx, run in enumerate(result.runs, start=1):
        status = "SOLVED" if run.solved else "LOCAL MIN"
        lines.append(
            f"{idx:>4}  {run.initial_attacks:>13}  {run.final_attacks:>11}  "
            f"{run.steps:>6}  {status}"
        )
    lines.extend(
        [
            "----------------------------------------------------------------------",
            "Best Board Visualization:",
            render_ascii_board(result.best_board),
            "======================================================================",
        ]
    )
    return "\n".join(lines)


def format_local_minima_analysis(stats: Dict[str, object]) -> str:
    """Format empirical local-minima trap statistics as a readable report."""
    histogram = stats["attack_histogram"]
    assert isinstance(histogram, dict)
    lines = [
        "======================================================================",
        f"EMPIRICAL LOCAL MINIMA ANALYSIS ({stats['board_size']}-QUEENS, {stats['trials']} TRIALS)",
        "======================================================================",
        f"Tie-Breaking Strategy : {stats['tie_breaking']}",
        f"Solved (0 attacks)    : {stats['solved_count']} ({stats['solve_rate_pct']}%)",
        f"Stuck in Local Min    : {stats['stuck_count']} ({stats['stuck_rate_pct']}%)",
        f"Average Steps / Trial : {stats['avg_steps']}",
        "----------------------------------------------------------------------",
        "Final Attack Count Distribution:",
    ]
    for attacks, count in histogram.items():
        pct = 100.0 * count / int(stats["trials"])
        bar = "#" * max(1, round(pct / 2))
        lines.append(f"  {attacks} attacks : {count:>4} ({pct:>5.1f}%) {bar}")
    lines.append("======================================================================")
    return "\n".join(lines)


def plot_n_queens_board(
    result: NQueensHillClimbingResult,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Render an 8x8 chessboard and attack-convergence plot using ``matplotlib``."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    n = result.board_size
    board = result.final_board
    conflicts = find_attacking_pairs(board)
    attacked_rows = {r for pair in conflicts for r in pair}

    fig, (ax_board, ax_curve) = plt.subplots(1, 2, figsize=(11.5, 5.2))

    # Left panel: Checkerboard with queens and conflict lines
    checker = np.fromfunction(lambda r, c: (r + c) % 2, (n, n), dtype=int)
    ax_board.imshow(checker, cmap="YlOrBr", alpha=0.35, vmin=0, vmax=2)

    for row_i, row_j in conflicts:
        ax_board.plot(
            [board[row_i], board[row_j]],
            [row_i, row_j],
            color="crimson",
            linewidth=2.0,
            linestyle="--",
            alpha=0.85,
            zorder=3,
        )

    for row, col in enumerate(board):
        color = "crimson" if row in attacked_rows else "darkgreen"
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
    ax_board.set_xlabel("Column")
    ax_board.set_ylabel("Row")
    status_label = "Solved (0 attacks)" if result.solved else f"Local Minimum ({result.final_attacks} attacks)"
    ax_board.set_title(f"{n}-Queens Final Board: {status_label}")

    # Right panel: Attack count over hill climbing steps
    steps = [rec.step for rec in result.history]
    attacks_trace = [rec.attacks for rec in result.history]
    ax_curve.plot(steps, attacks_trace, marker="o", color="steelblue", linewidth=2.0)
    ax_curve.set_title("Attacking Pairs per Steepest-Ascent Step")
    ax_curve.set_xlabel("Step")
    ax_curve.set_ylabel("Attacking Queen Pairs h(s)")
    ax_curve.set_ylim(bottom=-0.5)
    ax_curve.grid(True, linestyle="--", alpha=0.4)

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
    """Return structured theoretical foundations for Question 42."""
    return "\n".join(
        [
            "======================================================================",
            "THEORETICAL FOUNDATIONS: N-QUEENS USING HILL CLIMBING",
            "======================================================================",
            "1. State-Space Representation (1D Array Encoding):",
            "   Representing an N x N board as an array `board[r] = c` of length N",
            "   restricts each row to exactly one queen. This eliminates row",
            "   conflicts by design and shrinks the search space from C(64, 8)",
            "   (~4.43 billion) to 8^8 (16,777,216) states for 8-Queens.",
            "",
            "2. Heuristic Function h(s):",
            "   Counts pairs of queens (i, j) with i < j that share a column",
            "   (board[i] == board[j]) or diagonal (|board[i]-board[j]| == |i-j|).",
            "   Global minimum is h(s) = 0 (no attacking pairs).",
            "",
            "3. Steepest-Ascent (Min-Conflict) Neighbor Generation:",
            "   Moving any single queen to any of the other (N - 1) columns in her",
            "   row yields N * (N - 1) = O(N^2) neighbors per step (56 for N = 8).",
            "   Steepest-Ascent evaluates all neighbors and picks the lowest h(s).",
            "",
            "4. Why N-Queens Gets Stuck Easily & Random-Restart Escape:",
            "   Only 92 of 16,777,216 states are global minima (h = 0). Most random",
            "   initial states lie in basins of attraction ending in 1- or 2-attack",
            "   local minima (~86% failure rate for strict steepest-ascent on 8-Queens).",
            "   Random-Restart Hill Climbing solves this by restarting from new",
            "   random boards, achieving expected ~7 restarts to solve 8-Queens.",
            "======================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 42."""
    return [
        {
            "question": "Why does Steepest-Ascent Hill Climbing get stuck so easily in 8-Queens?",
            "answer": (
                "Because strict Hill Climbing only accepts moves that strictly "
                "reduce attacking pairs (h_next < h_current). In 8-Queens, out of "
                "8^8 = 16,777,216 states, only 92 have h = 0, while vast numbers "
                "of states are 1- or 2-attack local minima where every single-queen "
                "column move either increases attacks or leaves them unchanged "
                "(plateaus/shoulders). Roughly 86% of random starts get trapped."
            ),
        },
        {
            "question": "Why use a 1D array of 8 integers instead of an 8x8 2D matrix?",
            "answer": (
                "A 1D array board[row] = col implicitly enforces one queen per row, "
                "completely eliminating horizontal row conflicts from the heuristic "
                "and reducing the state space from C(64, 8) = 4,426,165,368 states "
                "down to 8^8 = 16,777,216 states. It also keeps neighbor generation "
                "simple and O(N^2) per step (56 neighbors instead of thousands)."
            ),
        },
        {
            "question": "What is the time complexity per step of Steepest-Ascent Hill Climbing?",
            "answer": (
                "Generating all single-queen column moves produces N * (N - 1) = O(N^2) "
                "neighbors per step (56 for N = 8). Computing the pairwise heuristic "
                "from scratch takes O(N^2) per neighbor (or O(1) with incremental "
                "row/diagonal conflict counters)."
            ),
        },
        {
            "question": "How does Random-Restart Hill Climbing guarantee solving N-Queens?",
            "answer": (
                "Each independent restart has probability p > 0 (about 14% for N = 8 "
                "without sideways moves) of starting in the basin of a 0-attack "
                "solution. After R independent restarts, the probability of failing "
                "drops to (1 - p)^R -> 0 exponentially, making it probabilistically "
                "complete and requiring on average 1/p ≈ 7 restarts."
            ),
        },
    ]

