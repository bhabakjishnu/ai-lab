"""Online Depth-First Search (Online DFS) Agent in Unknown Environments (Question 50).

Syllabus Area: Online Search and Unknown Environments
Difficulty: Intermediate
Practical Type: Implementation
Core AI Concept: Online Search, Physical Backtracking

Problem Statement:
    Implement an Online Depth-First Search agent. In an unknown graph
    environment, the agent physically moves from node to node. It maintains
    an internal map of untried actions and backtracks only when it hits a
    dead end.

Task Requirements:
    1. Simulate physical movement (function updates agent location).
    2. Maintain ``untried`` dictionary for each visited node.
    3. Maintain ``unbacktracked`` stack.
    4. Find a path to a designated goal node.

Theoretical Foundations:
------------------------
1. Online Search vs Offline Search:
   - Offline search (e.g., standard BFS/DFS/A*) receives the complete graph
     before taking any action, computes a full plan in memory, and then
     executes it.
   - Online search interleaves computation and physical action in an unknown
     environment. The agent perceives only its current state and locally
     available actions, cannot teleport to arbitrary nodes on a frontier,
     and discovers topology incrementally by moving edge-by-edge.

2. Physical Backtracking & Internal State Persistence:
   - Because physical agents cannot jump back to a previous branch point
     in O(1) memory-pop time, backtracking requires physically traversing
     reverse edges back to the predecessor node.
   - ``untried[s]`` tracks unexplored neighbors/actions from each visited
     node ``s``.
   - ``unbacktracked`` (stack of predecessor states along the active DFS
     chain, or per-state ``unbacktracked[s]`` in Russell & Norvig's
     ``ONLINE-DFS-AGENT``) supplies the exact physical return node when
     ``untried[current]`` becomes empty at a dead end.

3. Competitive Ratio & Safely Explorable Environments:
   - The competitive ratio compares the number of physical moves made by the
     online agent against the optimal offline shortest-path cost
     ``d*(start, goal)`` achievable with full prior knowledge.
   - Online DFS is guaranteed to reach any reachable goal only in **safely
     explorable** environments (such as undirected graphs or reversible
     action spaces where every action has an inverse, allowing physical
     backtracking out of dead ends). In directed graphs with irreversible
     one-way edges (traps), Online DFS can get permanently stranded.

Complexity:
    Time Complexity: O(V + E) physical moves in visited-aware graph traversal
    (at most 2*(|V| - 1) physical moves across the DFS spanning tree, plus
    O(V + E) total neighbor inspections; up to 2*|E| moves in strict opaque
    AIMA edge exploration).
    Space Complexity: O(V + E) for ``untried``, ``visited``, and the
    ``unbacktracked`` stack.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple


Coordinate = Tuple[int, int]


class OnlineDFSMode(str, Enum):
    """Execution modes for the Online DFS agent."""

    VISITED_AWARE = "visited_aware"
    AIMA_OPAQUE = "aima_opaque"


class MoveDirection(str, Enum):
    """Cardinal movement actions for the 2D Maze Optional Challenge."""

    UP = "Up"
    DOWN = "Down"
    LEFT = "Left"
    RIGHT = "Right"


MAZE_DIRECTION_DELTAS: Tuple[Tuple[MoveDirection, Coordinate], ...] = (
    (MoveDirection.UP, (-1, 0)),
    (MoveDirection.DOWN, (1, 0)),
    (MoveDirection.LEFT, (0, -1)),
    (MoveDirection.RIGHT, (0, 1)),
)


class TeleportationError(ValueError):
    """Raised when an agent attempts a non-adjacent (teleportation) move."""


class EnvironmentTrapError(RuntimeError):
    """Raised when a physical backtrack edge is irreversible (non-safely-explorable)."""


DEFAULT_START_NODE: str = "A"
DEFAULT_GOAL_NODE: str = "E"

DEFAULT_SAMPLE_GRAPH: Dict[str, Tuple[str, ...]] = {
    "A": ("B", "C"),
    "B": ("A", "D", "C"),
    "C": ("A", "B", "E"),
    "D": ("B",),
    "E": ("C",),
}

BENCHMARK_GRAPHS: Dict[str, Dict[str, Any]] = {
    "sample": {
        "title": "Sample 5-Node Graph (Q50 Default)",
        "start": "A",
        "goal": "E",
        "directed": False,
        "edges": [
            ("A", "B"),
            ("A", "C"),
            ("B", "D"),
            ("B", "C"),
            ("C", "E"),
        ],
    },
    "deep-dead-end": {
        "title": "Deep Dead-End Tree (Backtracking Stress)",
        "start": "A",
        "goal": "G",
        "directed": False,
        "edges": [
            ("A", "B"),
            ("A", "F"),
            ("B", "C"),
            ("C", "D"),
            ("D", "E"),
            ("F", "G"),
        ],
    },
    "cyclic-diamond": {
        "title": "Cyclic Multi-Path Graph",
        "start": "S",
        "goal": "T",
        "directed": False,
        "edges": [
            ("S", "A"),
            ("S", "B"),
            ("A", "C"),
            ("A", "D"),
            ("B", "D"),
            ("C", "E"),
            ("D", "F"),
            ("F", "T"),
        ],
    },
    "trapped-directed": {
        "title": "Non-Safely-Explorable Directed Trap",
        "start": "A",
        "goal": "D",
        "directed": True,
        "edges": [
            ("A", "B"),
            ("A", "C"),
            ("C", "D"),
        ],
    },
}

SAMPLE_MAZE_ASCII: Tuple[str, ...] = (
    "S.#..",
    ".##..",
    "..#.#",
    "#....",
    ".###G",
)

BRANCHING_MAZE_ASCII: Tuple[str, ...] = (
    "S..#...",
    ".#.#.#.",
    ".#...#.",
    ".###.#.",
    "...#..G",
)


# ============================================================================
# Hidden Environments (Agent Cannot Access Global Structure)
# ============================================================================


class HiddenGraphEnvironment:
    """Unknown graph environment exposing only local perception and physical moves.

    The underlying adjacency map is kept private in ``_adjacency`` so the agent
    must discover neighbors incrementally by physically moving from node to
    node. Any move between non-adjacent nodes raises ``TeleportationError``.
    """

    def __init__(
        self,
        adjacency: Mapping[str, Sequence[str]],
        *,
        directed: bool = False,
    ) -> None:
        if not adjacency:
            raise ValueError("Graph adjacency mapping cannot be empty.")

        normalized: Dict[str, List[str]] = {}
        for raw_node, raw_neighbors in adjacency.items():
            node = str(raw_node).strip()
            if not node:
                raise ValueError("Node names must be non-empty strings.")
            bucket = normalized.setdefault(node, [])
            for raw_nbr in raw_neighbors:
                nbr = str(raw_nbr).strip()
                if not nbr:
                    raise ValueError(f"Invalid empty neighbor in adjacency of {node!r}.")
                if nbr not in bucket:
                    bucket.append(nbr)
                normalized.setdefault(nbr, [])
                if not directed and node not in normalized[nbr]:
                    normalized[nbr].append(node)

        self._directed = directed
        self._adjacency: Dict[str, Tuple[str, ...]] = {
            node: tuple(neighbors) for node, neighbors in normalized.items()
        }
        self._physical_moves: int = 0

    @classmethod
    def from_edges(
        cls,
        edges: Sequence[Tuple[str, str]],
        *,
        nodes: Optional[Sequence[str]] = None,
        directed: bool = False,
    ) -> "HiddenGraphEnvironment":
        """Build a hidden graph environment from an edge list."""
        adj: Dict[str, List[str]] = {}
        if nodes:
            for node in nodes:
                adj[str(node).strip()] = []
        for u_raw, v_raw in edges:
            u = str(u_raw).strip()
            v = str(v_raw).strip()
            adj.setdefault(u, [])
            adj.setdefault(v, [])
            if v not in adj[u]:
                adj[u].append(v)
            if not directed and u not in adj[v]:
                adj[v].append(u)
        return cls(adj, directed=directed)

    @property
    def directed(self) -> bool:
        """Whether edges are directed."""
        return self._directed

    @property
    def physical_moves(self) -> int:
        """Total physical edge traversals executed inside this environment."""
        return self._physical_moves

    def has_node(self, node: str) -> bool:
        """Return True if ``node`` exists in the hidden graph."""
        return node in self._adjacency

    def perceive_neighbors(self, location: str) -> Tuple[str, ...]:
        """Return only the locally adjacent nodes visible from ``location``."""
        if location not in self._adjacency:
            raise ValueError(f"Unknown node {location!r} in environment.")
        return self._adjacency[location]

    def can_move(self, current_location: str, target_node: str) -> bool:
        """Return True if a direct physical edge exists from ``current_location`` to ``target_node``."""
        if current_location not in self._adjacency:
            return False
        return target_node in self._adjacency[current_location]

    def execute_move(self, current_location: str, target_node: str) -> str:
        """Physically move from ``current_location`` to adjacent ``target_node``.

        Raises:
            TeleportationError: If ``target_node`` is not adjacent to ``current_location``.
        """
        if not self.can_move(current_location, target_node):
            raise TeleportationError(
                f"Cannot teleport from {current_location!r} to {target_node!r}: "
                f"no direct edge exists."
            )
        self._physical_moves += 1
        return target_node

    def snapshot_hidden_topology(self) -> Dict[str, Tuple[str, ...]]:
        """Return a read-only topology copy strictly for post-run analysis/plotting."""
        return {node: tuple(nbrs) for node, nbrs in self._adjacency.items()}


class HiddenMazeEnvironment:
    """Unknown 2D grid maze exposing only local open cardinal neighbors."""

    def __init__(
        self,
        grid: Sequence[Sequence[int]],
        start: Coordinate,
        goal: Coordinate,
    ) -> None:
        if not grid or not grid[0]:
            raise ValueError("Maze grid cannot be empty.")
        cols = len(grid[0])
        if any(len(row) != cols for row in grid):
            raise ValueError("All maze rows must have equal length.")

        self._rows = len(grid)
        self._cols = cols
        self._grid: Tuple[Tuple[int, ...], ...] = tuple(tuple(int(c) for c in row) for row in grid)
        self._start = start
        self._goal = goal
        self._physical_moves = 0

        for label, coord in (("start", start), ("goal", goal)):
            if not self._in_bounds(coord):
                raise ValueError(f"Maze {label} coordinate {coord} is out of bounds.")
            if self._grid[coord[0]][coord[1]] == 1:
                raise ValueError(f"Maze {label} coordinate {coord} cannot sit on a wall.")

    @property
    def rows(self) -> int:
        """Number of rows in the maze."""
        return self._rows

    @property
    def cols(self) -> int:
        """Number of columns in the maze."""
        return self._cols

    @property
    def start(self) -> Coordinate:
        """Start coordinate ``(row, col)``."""
        return self._start

    @property
    def goal(self) -> Coordinate:
        """Goal coordinate ``(row, col)``."""
        return self._goal

    @property
    def physical_moves(self) -> int:
        """Total 1-step physical moves executed in the maze."""
        return self._physical_moves

    def _in_bounds(self, coord: Coordinate) -> bool:
        r, c = coord
        return 0 <= r < self._rows and 0 <= c < self._cols

    def perceive_open_moves(self, pos: Coordinate) -> Tuple[Tuple[MoveDirection, Coordinate], ...]:
        """Return locally open cardinal moves from ``pos`` without revealing the full maze."""
        if not self._in_bounds(pos):
            raise ValueError(f"Coordinate {pos} is out of maze bounds.")
        r, c = pos
        options: List[Tuple[MoveDirection, Coordinate]] = []
        for direction, (dr, dc) in MAZE_DIRECTION_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self._rows and 0 <= nc < self._cols and self._grid[nr][nc] == 0:
                options.append((direction, (nr, nc)))
        return tuple(options)

    def execute_move(self, current_pos: Coordinate, target_pos: Coordinate) -> Coordinate:
        """Execute a single 1-step orthogonal physical move in the maze."""
        manhattan = abs(current_pos[0] - target_pos[0]) + abs(current_pos[1] - target_pos[1])
        if manhattan != 1:
            raise TeleportationError(
                f"Cannot teleport from {current_pos} to {target_pos}: "
                f"Manhattan distance must be 1 (got {manhattan})."
            )
        if not self._in_bounds(target_pos) or self._grid[target_pos[0]][target_pos[1]] == 1:
            raise TeleportationError(
                f"Target coordinate {target_pos} is blocked or out of bounds."
            )
        self._physical_moves += 1
        return target_pos

    def snapshot_grid(self) -> Tuple[Tuple[int, ...], ...]:
        """Return a read-only copy of the maze grid for post-run visualization."""
        return self._grid


# ============================================================================
# Data Classes for Simulation Telemetry
# ============================================================================


@dataclass(frozen=True)
class OnlineDFSMoveRecord:
    """Telemetry record for one physical move executed by the Online DFS agent.

    Attributes:
        step: 1-based physical move counter.
        from_node: Origin node before the move.
        to_node: Destination node after the move.
        is_backtrack: True if this physical move was a backtrack return step.
        action_reason: Short description (``forward``, ``backtrack``, ``aima_probe``).
        newly_discovered: True if ``to_node`` was visited for the first time.
        visited_count: Cumulative number of unique visited nodes after the move.
        stack_depth: Depth of the ``unbacktracked`` stack after the move.
        unbacktracked_snapshot: Copy of the ``unbacktracked`` stack after the move.
    """

    step: int
    from_node: str
    to_node: str
    is_backtrack: bool
    action_reason: str
    newly_discovered: bool
    visited_count: int
    stack_depth: int
    unbacktracked_snapshot: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize move record into a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "from_node": self.from_node,
            "to_node": self.to_node,
            "is_backtrack": self.is_backtrack,
            "action_reason": self.action_reason,
            "newly_discovered": self.newly_discovered,
            "visited_count": self.visited_count,
            "stack_depth": self.stack_depth,
            "unbacktracked_snapshot": list(self.unbacktracked_snapshot),
        }


@dataclass(frozen=True)
class OnlineDFSResult:
    """Complete outcome and metrics from an Online DFS graph run."""

    start: str
    goal: Optional[str]
    mode: OnlineDFSMode
    found: bool
    trapped: bool
    final_location: str
    total_physical_moves: int
    forward_moves: int
    backtrack_moves: int
    dead_ends_hit: int
    unique_visited: int
    visited_order: Tuple[str, ...]
    move_sequence: Tuple[OnlineDFSMoveRecord, ...]
    active_path: Tuple[str, ...]
    discovered_edges: Tuple[Tuple[str, str], ...]
    untried_remaining: Dict[str, Tuple[str, ...]]
    unbacktracked_remaining: Tuple[str, ...]
    offline_optimal_path: Optional[Tuple[str, ...]]
    offline_optimal_steps: Optional[int]
    competitive_ratio: Optional[float]
    error_message: Optional[str] = None

    def format_moves_line(self) -> str:
        """Render the canonical Q50 ``Moves: A -> B -> ...`` output string."""
        if not self.move_sequence:
            return f"Moves: {self.start}"
        parts = [self.start]
        for rec in self.move_sequence:
            label = f"{rec.to_node} (backtrack)" if rec.is_backtrack else rec.to_node
            parts.append(label)
        return "Moves: " + " -> ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize simulation result into a JSON-compatible dictionary."""
        return {
            "start": self.start,
            "goal": self.goal,
            "mode": self.mode.value,
            "found": self.found,
            "trapped": self.trapped,
            "final_location": self.final_location,
            "total_physical_moves": self.total_physical_moves,
            "forward_moves": self.forward_moves,
            "backtrack_moves": self.backtrack_moves,
            "dead_ends_hit": self.dead_ends_hit,
            "unique_visited": self.unique_visited,
            "visited_order": list(self.visited_order),
            "moves_line": self.format_moves_line(),
            "active_path": list(self.active_path),
            "discovered_edges": [list(edge) for edge in self.discovered_edges],
            "untried_remaining": {k: list(v) for k, v in self.untried_remaining.items()},
            "unbacktracked_remaining": list(self.unbacktracked_remaining),
            "offline_optimal_path": (
                list(self.offline_optimal_path) if self.offline_optimal_path is not None else None
            ),
            "offline_optimal_steps": self.offline_optimal_steps,
            "competitive_ratio": (
                round(self.competitive_ratio, 4) if self.competitive_ratio is not None else None
            ),
            "error_message": self.error_message,
            "move_sequence": [rec.to_dict() for rec in self.move_sequence],
        }


@dataclass(frozen=True)
class OnlineDFSMazeMoveRecord:
    """Telemetry record for one 1-step physical move inside a 2D maze."""

    step: int
    direction: str
    from_pos: Coordinate
    to_pos: Coordinate
    is_backtrack: bool
    newly_discovered: bool
    visited_count: int
    stack_depth: int

    def to_dict(self) -> Dict[str, Any]:
        """Serialize maze move record to JSON-compatible dict."""
        return {
            "step": self.step,
            "direction": self.direction,
            "from_pos": list(self.from_pos),
            "to_pos": list(self.to_pos),
            "is_backtrack": self.is_backtrack,
            "newly_discovered": self.newly_discovered,
            "visited_count": self.visited_count,
            "stack_depth": self.stack_depth,
        }


@dataclass(frozen=True)
class OnlineDFSMazeResult:
    """Complete outcome of the Optional Challenge Online DFS 2D Maze solver."""

    rows: int
    cols: int
    start: Coordinate
    goal: Coordinate
    found: bool
    total_physical_moves: int
    forward_moves: int
    backtrack_moves: int
    dead_ends_hit: int
    unique_visited: int
    visited_cells: FrozenSet[Coordinate]
    backtracked_cells: FrozenSet[Coordinate]
    final_path: Tuple[Coordinate, ...]
    move_sequence: Tuple[OnlineDFSMazeMoveRecord, ...]
    offline_optimal_steps: Optional[int]
    competitive_ratio: Optional[float]
    grid_snapshot: Tuple[Tuple[int, ...], ...]

    def format_moves_line(self) -> str:
        """Render move sequence for the 2D maze run."""
        if not self.move_sequence:
            return f"Moves: {self.start}"
        parts = [str(self.start)]
        for rec in self.move_sequence:
            tag = f"{rec.to_pos} ({rec.direction}, backtrack)" if rec.is_backtrack else f"{rec.to_pos} ({rec.direction})"
            parts.append(tag)
        return "Moves: " + " -> ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize maze result to JSON-compatible dict."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "start": list(self.start),
            "goal": list(self.goal),
            "found": self.found,
            "total_physical_moves": self.total_physical_moves,
            "forward_moves": self.forward_moves,
            "backtrack_moves": self.backtrack_moves,
            "dead_ends_hit": self.dead_ends_hit,
            "unique_visited": self.unique_visited,
            "final_path": [list(c) for c in self.final_path],
            "offline_optimal_steps": self.offline_optimal_steps,
            "competitive_ratio": (
                round(self.competitive_ratio, 4) if self.competitive_ratio is not None else None
            ),
            "move_sequence": [rec.to_dict() for rec in self.move_sequence],
        }


@dataclass(frozen=True)
class OnlineDFSBenchmarkEntry:
    """Comparison entry across benchmark topologies."""

    name: str
    title: str
    start: str
    goal: str
    directed: bool
    found: bool
    trapped: bool
    online_moves: int
    forward_moves: int
    backtrack_moves: int
    dead_ends_hit: int
    offline_optimal_steps: Optional[int]
    competitive_ratio: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize benchmark entry to JSON-compatible dict."""
        return {
            "name": self.name,
            "title": self.title,
            "start": self.start,
            "goal": self.goal,
            "directed": self.directed,
            "found": self.found,
            "trapped": self.trapped,
            "online_moves": self.online_moves,
            "forward_moves": self.forward_moves,
            "backtrack_moves": self.backtrack_moves,
            "dead_ends_hit": self.dead_ends_hit,
            "offline_optimal_steps": self.offline_optimal_steps,
            "competitive_ratio": (
                round(self.competitive_ratio, 4) if self.competitive_ratio is not None else None
            ),
        }


# ============================================================================
# Core Online DFS Agent Implementation
# ============================================================================


class OnlineDFSAgent:
    """Physical Online Depth-First Search agent for unknown graph environments.

    The agent has no global map at initialization. It relies exclusively on
    ``env.perceive_neighbors(self.location)`` and ``env.execute_move(...)``,
    updating its physical ``location``, ``untried`` dictionary, and
    ``unbacktracked`` stack as it traverses the graph.
    """

    def __init__(
        self,
        environment: HiddenGraphEnvironment,
        start: str,
        *,
        mode: OnlineDFSMode = OnlineDFSMode.VISITED_AWARE,
    ) -> None:
        if not environment.has_node(start):
            raise ValueError(f"Start node {start!r} does not exist in environment.")

        self.environment = environment
        self.start = start
        self.mode = mode

        # Agent internal state persisted across physical steps
        self.location: str = start
        self.visited: set[str] = {start}
        self.visited_order: List[str] = [start]
        self.untried: Dict[str, List[str]] = {}
        self.unbacktracked: List[str] = []
        # AIMA-style per-node unbacktracked stacks and learned transition model
        self.unbacktracked_map: Dict[str, List[str]] = {}
        self.result_table: Dict[Tuple[str, str], str] = {}
        self.discovered_edges: List[Tuple[str, str]] = []
        self.move_history: List[OnlineDFSMoveRecord] = []
        self.dead_ends_hit: int = 0

        self._discover_node(start)

    def _discover_node(self, node: str) -> None:
        """Populate ``untried[node]`` from local perception when ``node`` is first visited."""
        if node not in self.untried:
            neighbors = [nbr for nbr in self.environment.perceive_neighbors(node) if nbr != node]
            self.untried[node] = neighbors
            self.unbacktracked_map.setdefault(node, [])

    def move_to(
        self,
        target_node: str,
        *,
        is_backtrack: bool = False,
        action_reason: str = "forward",
    ) -> str:
        """Simulate physical movement by verifying adjacency and updating ``self.location``.

        Args:
            target_node: Adjacent destination node to move to.
            is_backtrack: Whether this physical move is backtracking out of a dead end.
            action_reason: Label describing why the step was taken.

        Returns:
            Updated agent location after the physical move.

        Raises:
            TeleportationError: If ``target_node`` is not adjacent to ``self.location``.
        """
        origin = self.location
        new_location = self.environment.execute_move(origin, target_node)
        self.location = new_location

        edge = (origin, new_location)
        if edge not in self.discovered_edges:
            self.discovered_edges.append(edge)

        newly_discovered = new_location not in self.visited
        if newly_discovered:
            self.visited.add(new_location)
            self.visited_order.append(new_location)
            self._discover_node(new_location)

        stack_snapshot = tuple(self.unbacktracked)
        self.move_history.append(
            OnlineDFSMoveRecord(
                step=len(self.move_history) + 1,
                from_node=origin,
                to_node=new_location,
                is_backtrack=is_backtrack,
                action_reason=action_reason,
                newly_discovered=newly_discovered,
                visited_count=len(self.visited),
                stack_depth=len(self.unbacktracked),
                unbacktracked_snapshot=stack_snapshot,
            )
        )
        return self.location

    def _pop_next_unvisited_action(self, node: str) -> Optional[str]:
        """Pop the next untried neighbor of ``node`` that has not yet been visited."""
        queue = self.untried[node]
        while queue:
            candidate = queue.pop(0)
            if candidate not in self.visited:
                return candidate
        return None

    def _step_visited_aware(self) -> bool:
        """Execute one Online DFS step in visited-aware O(V + E) mode.

        Returns:
            True if a physical move was made, False if search exhausted all reachable nodes.
        """
        next_node = self._pop_next_unvisited_action(self.location)
        if next_node is not None:
            self.unbacktracked.append(self.location)
            self.move_to(next_node, is_backtrack=False, action_reason="forward")
            return True

        # Dead end: untried[location] has no unvisited neighbors left
        self.dead_ends_hit += 1
        if not self.unbacktracked:
            return False

        backtrack_target = self.unbacktracked.pop()
        if not self.environment.can_move(self.location, backtrack_target):
            raise EnvironmentTrapError(
                f"Dead end at {self.location!r}: cannot physically backtrack to "
                f"{backtrack_target!r} (non-safely-explorable environment)."
            )
        self.move_to(backtrack_target, is_backtrack=True, action_reason="backtrack")
        return True

    def _step_aima_opaque(self, prev_state: Optional[str]) -> Tuple[bool, Optional[str]]:
        """Execute one step following Russell & Norvig's ``ONLINE-DFS-AGENT``.

        Returns:
            Tuple ``(moved, new_prev_state)``.
        """
        current = self.location
        if prev_state is not None:
            self.result_table[(prev_state, current)] = current
            if prev_state not in self.unbacktracked_map[current]:
                self.unbacktracked_map[current].append(prev_state)

        # Prefer unvisited/untried actions, skipping immediate bounce back if alternatives exist
        untried_list = self.untried[current]
        if untried_list:
            # Skip immediate return to prev_state if other untried actions remain or if we can backtrack
            chosen = untried_list.pop(0)
            if chosen == prev_state and untried_list:
                # Re-queue prev_state only if needed, or skip immediate 2-step bounce
                chosen_alt = untried_list.pop(0)
                untried_list.append(chosen)
                chosen = chosen_alt

            if chosen == prev_state and not untried_list and self.unbacktracked_map[current]:
                # Immediate dead end: treat returning to predecessor as physical backtrack
                self.dead_ends_hit += 1
                back_target = self.unbacktracked_map[current].pop()
                if self.unbacktracked and self.unbacktracked[-1] == back_target:
                    self.unbacktracked.pop()
                if not self.environment.can_move(current, back_target):
                    raise EnvironmentTrapError(
                        f"Dead end at {current!r}: cannot physically backtrack to {back_target!r}."
                    )
                self.move_to(back_target, is_backtrack=True, action_reason="backtrack")
                return True, None

            self.unbacktracked.append(current)
            self.move_to(chosen, is_backtrack=False, action_reason="aima_probe")
            return True, current

        # Dead end: untried[current] is empty -> backtrack via unbacktracked_map
        self.dead_ends_hit += 1
        if not self.unbacktracked_map[current]:
            return False, None

        back_target = self.unbacktracked_map[current].pop()
        if self.unbacktracked and self.unbacktracked[-1] == back_target:
            self.unbacktracked.pop()
        if not self.environment.can_move(current, back_target):
            raise EnvironmentTrapError(
                f"Dead end at {current!r}: cannot physically backtrack to {back_target!r}."
            )
        self.move_to(back_target, is_backtrack=True, action_reason="backtrack")
        return True, None

    def search(self, goal: Optional[str] = DEFAULT_GOAL_NODE) -> OnlineDFSResult:
        """Run Online DFS from ``self.start`` until ``goal`` is reached or graph exhausted.

        Args:
            goal: Target goal node label, or ``None`` to explore the entire reachable graph.

        Returns:
            ``OnlineDFSResult`` containing physical move trace, stacks, and metrics.
        """
        trapped = False
        error_msg: Optional[str] = None
        found = False
        prev_state: Optional[str] = None

        max_guard = max(20, len(self.environment.snapshot_hidden_topology()) ** 2 * 4)

        while len(self.move_history) < max_guard:
            if goal is not None and self.location == goal:
                found = True
                break

            try:
                if self.mode == OnlineDFSMode.VISITED_AWARE:
                    moved = self._step_visited_aware()
                else:
                    moved, prev_state = self._step_aima_opaque(prev_state)
            except EnvironmentTrapError as exc:
                trapped = True
                error_msg = str(exc)
                break

            if not moved:
                break

        if goal is None and not trapped:
            found = True
        elif goal is not None and self.location == goal:
            found = True

        forward_moves = sum(1 for m in self.move_history if not m.is_backtrack)
        backtrack_moves = sum(1 for m in self.move_history if m.is_backtrack)
        active_path = tuple(self.unbacktracked + [self.location])

        offline_path: Optional[Tuple[str, ...]] = None
        offline_steps: Optional[int] = None
        competitive_ratio: Optional[float] = None
        if goal is not None and found:
            offline_path = compute_offline_shortest_path(
                self.environment.snapshot_hidden_topology(),
                self.start,
                goal,
            )
            if offline_path is not None:
                offline_steps = len(offline_path) - 1
                if offline_steps == 0:
                    competitive_ratio = 1.0 if not self.move_history else float(len(self.move_history))
                else:
                    competitive_ratio = len(self.move_history) / offline_steps
        elif goal is not None:
            offline_path = compute_offline_shortest_path(
                self.environment.snapshot_hidden_topology(),
                self.start,
                goal,
            )
            if offline_path is not None:
                offline_steps = len(offline_path) - 1

        return OnlineDFSResult(
            start=self.start,
            goal=goal,
            mode=self.mode,
            found=found,
            trapped=trapped,
            final_location=self.location,
            total_physical_moves=len(self.move_history),
            forward_moves=forward_moves,
            backtrack_moves=backtrack_moves,
            dead_ends_hit=self.dead_ends_hit,
            unique_visited=len(self.visited),
            visited_order=tuple(self.visited_order),
            move_sequence=tuple(self.move_history),
            active_path=active_path,
            discovered_edges=tuple(self.discovered_edges),
            untried_remaining={k: tuple(v) for k, v in self.untried.items()},
            unbacktracked_remaining=tuple(self.unbacktracked),
            offline_optimal_path=offline_path,
            offline_optimal_steps=offline_steps,
            competitive_ratio=competitive_ratio,
            error_message=error_msg,
        )


# ============================================================================
# Public Graph Runners & Offline Comparison Helpers
# ============================================================================


def compute_offline_shortest_path(
    adjacency: Mapping[str, Sequence[str]],
    start: str,
    goal: str,
) -> Optional[Tuple[str, ...]]:
    """Compute optimal offline shortest path between ``start`` and ``goal`` via BFS."""
    if start not in adjacency or goal not in adjacency:
        return None
    if start == goal:
        return (start,)

    queue: deque[Tuple[str, List[str]]] = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        for nbr in adjacency.get(node, ()):
            if nbr in visited:
                continue
            new_path = path + [nbr]
            if nbr == goal:
                return tuple(new_path)
            visited.add(nbr)
            queue.append((nbr, new_path))
    return None


def parse_edge_list_string(raw: str) -> List[Tuple[str, str]]:
    """Parse edge specification like ``'A-B,A-C,B-D,B-C,C-E'`` into edge pairs."""
    edges: List[Tuple[str, str]] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        if "->" in cleaned:
            parts = [p.strip() for p in cleaned.split("->")]
        elif "-" in cleaned:
            parts = [p.strip() for p in cleaned.split("-")]
        else:
            raise ValueError(
                f"Edge {cleaned!r} must use 'U-V' or 'U->V' format (e.g., 'A-B,B-D')."
            )
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Malformed edge token {cleaned!r}.")
        edges.append((parts[0], parts[1]))
    if not edges:
        raise ValueError("Edge list string produced zero valid edges.")
    return edges


def run_online_dfs(
    adjacency: Optional[Mapping[str, Sequence[str]]] = None,
    *,
    edges: Optional[Sequence[Tuple[str, str]]] = None,
    start: str = DEFAULT_START_NODE,
    goal: Optional[str] = DEFAULT_GOAL_NODE,
    directed: bool = False,
    mode: OnlineDFSMode = OnlineDFSMode.VISITED_AWARE,
) -> OnlineDFSResult:
    """Run the Online DFS agent on a hidden graph environment.

    Args:
        adjacency: Optional adjacency mapping defining the hidden graph.
        edges: Optional edge sequence if ``adjacency`` is not provided.
        start: Starting node label (default ``'A'``).
        goal: Target goal node label (default ``'E'``), or ``None`` for full traversal.
        directed: Whether edges are directed (default False = undirected/safely explorable).
        mode: ``VISITED_AWARE`` (default) or ``AIMA_OPAQUE``.

    Returns:
        ``OnlineDFSResult`` with full physical move sequence and telemetry.
    """
    if edges is not None:
        env = HiddenGraphEnvironment.from_edges(edges, directed=directed)
    else:
        source_adj = DEFAULT_SAMPLE_GRAPH if adjacency is None else adjacency
        env = HiddenGraphEnvironment(source_adj, directed=directed)

    agent = OnlineDFSAgent(env, start=start, mode=mode)
    return agent.search(goal=goal)


def compare_online_vs_offline(
    mode: OnlineDFSMode = OnlineDFSMode.VISITED_AWARE,
) -> List[OnlineDFSBenchmarkEntry]:
    """Evaluate Online DFS across all built-in benchmark graphs and compute competitive ratios."""
    entries: List[OnlineDFSBenchmarkEntry] = []
    for name, spec in BENCHMARK_GRAPHS.items():
        result = run_online_dfs(
            edges=spec["edges"],
            start=spec["start"],
            goal=spec["goal"],
            directed=spec["directed"],
            mode=mode,
        )
        entries.append(
            OnlineDFSBenchmarkEntry(
                name=name,
                title=spec["title"],
                start=spec["start"],
                goal=spec["goal"],
                directed=spec["directed"],
                found=result.found,
                trapped=result.trapped,
                online_moves=result.total_physical_moves,
                forward_moves=result.forward_moves,
                backtrack_moves=result.backtrack_moves,
                dead_ends_hit=result.dead_ends_hit,
                offline_optimal_steps=result.offline_optimal_steps,
                competitive_ratio=result.competitive_ratio,
            )
        )
    return entries


# ============================================================================
# Optional Challenge: Online DFS for a 2D Maze
# ============================================================================


def parse_maze_ascii(lines: Sequence[str]) -> Tuple[Tuple[Tuple[int, ...], ...], Coordinate, Coordinate]:
    """Parse an ASCII maze (``S`` start, ``G`` goal, ``#`` wall, ``.`` open) into grid & coords."""
    cleaned = [line.strip() for line in lines if line.strip()]
    if not cleaned:
        raise ValueError("Maze ASCII lines cannot be empty.")
    width = len(cleaned[0])
    if any(len(row) != width for row in cleaned):
        raise ValueError("All maze ASCII rows must have identical width.")

    grid: List[Tuple[int, ...]] = []
    start: Optional[Coordinate] = None
    goal: Optional[Coordinate] = None

    for r, row in enumerate(cleaned):
        row_vals: List[int] = []
        for c, ch in enumerate(row):
            if ch == "#":
                row_vals.append(1)
            elif ch in (".", " "):
                row_vals.append(0)
            elif ch == "S":
                start = (r, c)
                row_vals.append(0)
            elif ch == "G":
                goal = (r, c)
                row_vals.append(0)
            else:
                raise ValueError(f"Unsupported maze character {ch!r} at ({r}, {c}).")
        grid.append(tuple(row_vals))

    if start is None or goal is None:
        raise ValueError("Maze ASCII must contain both 'S' (start) and 'G' (goal).")
    return tuple(grid), start, goal


def _compute_maze_shortest_steps(
    grid: Tuple[Tuple[int, ...], ...],
    start: Coordinate,
    goal: Coordinate,
) -> Optional[int]:
    """Offline BFS shortest step count on the 2D maze for competitive ratio baseline."""
    if start == goal:
        return 0
    rows, cols = len(grid), len(grid[0])
    queue: deque[Tuple[Coordinate, int]] = deque([(start, 0)])
    visited = {start}
    while queue:
        (r, c), dist = queue.popleft()
        for _, (dr, dc) in MAZE_DIRECTION_DELTAS:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0 and nxt not in visited:
                if nxt == goal:
                    return dist + 1
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def run_online_dfs_maze(
    maze_lines: Sequence[str] = SAMPLE_MAZE_ASCII,
) -> OnlineDFSMazeResult:
    """Solve an unknown 2D maze using Online DFS with physical backtracking.

    Args:
        maze_lines: Sequence of equal-width ASCII strings containing ``S``, ``G``, ``#``, ``.``.

    Returns:
        ``OnlineDFSMazeResult`` with physical move log, backtracked cells, and final path.
    """
    grid, start, goal = parse_maze_ascii(maze_lines)
    env = HiddenMazeEnvironment(grid, start, goal)

    location: Coordinate = start
    visited: set[Coordinate] = {start}
    untried: Dict[Coordinate, List[Tuple[MoveDirection, Coordinate]]] = {
        start: list(env.perceive_open_moves(start))
    }
    unbacktracked: List[Coordinate] = []
    backtracked_cells: set[Coordinate] = set()
    move_history: List[OnlineDFSMazeMoveRecord] = []
    dead_ends_hit = 0
    found = False

    while True:
        if location == goal:
            found = True
            break

        next_move: Optional[Tuple[MoveDirection, Coordinate]] = None
        while untried[location]:
            candidate_dir, candidate_pos = untried[location].pop(0)
            if candidate_pos not in visited:
                next_move = (candidate_dir, candidate_pos)
                break

        if next_move is not None:
            direction, target_pos = next_move
            unbacktracked.append(location)
            origin = location
            location = env.execute_move(origin, target_pos)
            visited.add(location)
            untried.setdefault(location, list(env.perceive_open_moves(location)))
            move_history.append(
                OnlineDFSMazeMoveRecord(
                    step=len(move_history) + 1,
                    direction=direction.value,
                    from_pos=origin,
                    to_pos=location,
                    is_backtrack=False,
                    newly_discovered=True,
                    visited_count=len(visited),
                    stack_depth=len(unbacktracked),
                )
            )
            continue

        dead_ends_hit += 1
        backtracked_cells.add(location)
        if not unbacktracked:
            break

        back_pos = unbacktracked.pop()
        origin = location
        dr = back_pos[0] - origin[0]
        dc = back_pos[1] - origin[1]
        back_dir = next(
            d.value for d, delta in MAZE_DIRECTION_DELTAS if delta == (dr, dc)
        )
        location = env.execute_move(origin, back_pos)
        move_history.append(
            OnlineDFSMazeMoveRecord(
                step=len(move_history) + 1,
                direction=back_dir,
                from_pos=origin,
                to_pos=location,
                is_backtrack=True,
                newly_discovered=False,
                visited_count=len(visited),
                stack_depth=len(unbacktracked),
            )
        )

    final_path = tuple(unbacktracked + [location]) if found else ()
    forward_moves = sum(1 for m in move_history if not m.is_backtrack)
    backtrack_moves = sum(1 for m in move_history if m.is_backtrack)
    offline_steps = _compute_maze_shortest_steps(grid, start, goal)
    competitive_ratio: Optional[float] = None
    if found and offline_steps is not None:
        competitive_ratio = 1.0 if offline_steps == 0 else len(move_history) / offline_steps

    return OnlineDFSMazeResult(
        rows=env.rows,
        cols=env.cols,
        start=start,
        goal=goal,
        found=found,
        total_physical_moves=len(move_history),
        forward_moves=forward_moves,
        backtrack_moves=backtrack_moves,
        dead_ends_hit=dead_ends_hit,
        unique_visited=len(visited),
        visited_cells=frozenset(visited),
        backtracked_cells=frozenset(backtracked_cells),
        final_path=final_path,
        move_sequence=tuple(move_history),
        offline_optimal_steps=offline_steps,
        competitive_ratio=competitive_ratio,
        grid_snapshot=grid,
    )


# ============================================================================
# Formatting Helpers
# ============================================================================


def format_sample_output(result: OnlineDFSResult) -> str:
    """Return the concise sample output line matching Question 50 specification."""
    return result.format_moves_line()


def format_simulation_summary(result: OnlineDFSResult) -> str:
    """Format a comprehensive summary report for an Online DFS graph run."""
    lines = [
        "=" * 74,
        "QUESTION 50: ONLINE DEPTH-FIRST SEARCH (ONLINE DFS) AGENT",
        "=" * 74,
        f"Mode                   : {result.mode.value}",
        f"Start Node             : {result.start}",
        f"Goal Node              : {result.goal if result.goal is not None else 'Full Graph Exploration'}",
        f"Outcome                : {'Goal Reached' if result.found else ('Trapped (Irreversible Edge)' if result.trapped else 'Goal Unreachable')}",
        f"Final Agent Location   : {result.final_location}",
        f"Total Physical Moves   : {result.total_physical_moves}",
        f"  Forward Moves        : {result.forward_moves}",
        f"  Backtrack Moves      : {result.backtrack_moves}",
        f"Dead Ends Encountered  : {result.dead_ends_hit}",
        f"Unique Nodes Visited   : {result.unique_visited} ({' -> '.join(result.visited_order)})",
        f"Active Path Stack      : {' -> '.join(result.active_path)}",
    ]
    if result.offline_optimal_steps is not None:
        opt_str = " -> ".join(result.offline_optimal_path or ())
        lines.append(
            f"Offline Optimal (BFS)  : {result.offline_optimal_steps} steps ({opt_str})"
        )
    if result.competitive_ratio is not None:
        lines.append(f"Competitive Ratio      : {result.competitive_ratio:.3f}x")
    if result.error_message:
        lines.append(f"Trap Diagnostic        : {result.error_message}")
    lines.append("-" * 74)
    lines.append(result.format_moves_line())
    lines.append("=" * 74)
    return "\n".join(lines)


def format_move_trace(result: OnlineDFSResult) -> str:
    """Format a step-by-step physical movement and stack-state trace table."""
    lines = [
        "STEP-BY-STEP PHYSICAL MOVEMENT & STACK TRACE",
        "-" * 74,
        f"{'Step':>4}  {'Move':<14}  {'Type':<10}  {'New?':<5}  {'Visited':>7}  {'Unbacktracked Stack'}",
        "-" * 74,
    ]
    for rec in result.move_history if hasattr(result, "move_history") else result.move_sequence:
        move_str = f"{rec.from_node} -> {rec.to_node}"
        kind = "backtrack" if rec.is_backtrack else rec.action_reason
        new_flag = "Yes" if rec.newly_discovered else "No"
        stack_str = "[" + ", ".join(rec.unbacktracked_snapshot) + "]"
        lines.append(
            f"{rec.step:>4}  {move_str:<14}  {kind:<10}  {new_flag:<5}  {rec.visited_count:>7}  {stack_str}"
        )
    if not result.move_sequence:
        lines.append("(Agent started at goal; 0 physical moves required.)")
    lines.append("-" * 74)
    return "\n".join(lines)


def format_benchmark_table(entries: Sequence[OnlineDFSBenchmarkEntry]) -> str:
    """Format multi-topology Online DFS vs Offline BFS competitive ratio table."""
    lines = [
        "ONLINE DFS BENCHMARK & COMPETITIVE RATIO COMPARISON",
        "=" * 84,
        f"{'Scenario':<20} {'S->G':<6} {'Found':<6} {'Online':>6} {'Back':>6} {'Offline':>7} {'Ratio':>8}",
        "-" * 84,
    ]
    for entry in entries:
        status = "TRAP" if entry.trapped else ("Yes" if entry.found else "No")
        off_str = str(entry.offline_optimal_steps) if entry.offline_optimal_steps is not None else "N/A"
        ratio_str = f"{entry.competitive_ratio:.2f}x" if entry.competitive_ratio is not None else "N/A"
        lines.append(
            f"{entry.name:<20} {entry.start}->{entry.goal:<3} {status:<6} "
            f"{entry.online_moves:>6} {entry.backtrack_moves:>6} {off_str:>7} {ratio_str:>8}"
        )
    lines.append("=" * 84)
    return "\n".join(lines)


def format_maze_ascii(result: OnlineDFSMazeResult) -> str:
    """Render ASCII visualization of the 2D maze exploration & final path."""
    path_set = set(result.final_path)
    lines = [
        "OPTIONAL CHALLENGE: ONLINE DFS 2D MAZE SOLVER",
        "-" * 54,
        "Legend: S=Start, G=Goal, #=Wall, *=Final Path, x=Backtracked Dead-End, .=Visited",
        "",
    ]
    for r in range(result.rows):
        row_chars: List[str] = []
        for c in range(result.cols):
            coord = (r, c)
            if coord == result.start:
                row_chars.append("S")
            elif coord == result.goal:
                row_chars.append("G")
            elif result.grid_snapshot[r][c] == 1:
                row_chars.append("#")
            elif coord in path_set:
                row_chars.append("*")
            elif coord in result.backtracked_cells:
                row_chars.append("x")
            elif coord in result.visited_cells:
                row_chars.append(".")
            else:
                row_chars.append(" ")
        lines.append(" ".join(row_chars))

    lines.extend(
        [
            "",
            f"Found Goal           : {result.found}",
            f"Total Physical Moves : {result.total_physical_moves} "
            f"(Forward: {result.forward_moves}, Backtrack: {result.backtrack_moves})",
            f"Dead Ends Hit        : {result.dead_ends_hit}",
            f"Offline Optimal      : {result.offline_optimal_steps} steps",
            f"Competitive Ratio    : {result.competitive_ratio:.3f}x"
            if result.competitive_ratio is not None
            else "Competitive Ratio    : N/A",
            result.format_moves_line(),
            "-" * 54,
        ]
    )
    return "\n".join(lines)


# ============================================================================
# Matplotlib Visualization (Optional; Lazy Import)
# ============================================================================


def plot_online_dfs_results(
    result: OnlineDFSResult,
    environment: Optional[HiddenGraphEnvironment] = None,
    benchmarks: Optional[Sequence[OnlineDFSBenchmarkEntry]] = None,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Generate a 4-panel Matplotlib diagnostic visualization for Question 50.

    Panels:
        1. Discovered graph topology with forward (solid) and backtrack (dashed red) moves.
        2. Stack depth & unique nodes visited over physical move number.
        3. Physical move breakdown (Forward vs Backtrack vs Offline Optimal).
        4. Competitive ratio across benchmark graphs (if supplied) or edge discovery metrics.
    """
    import math
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if environment is not None:
        topology = environment.snapshot_hidden_topology()
    else:
        topology = {}
        for u, v in result.discovered_edges:
            topology.setdefault(u, ())
            topology.setdefault(v, ())
            if v not in topology[u]:
                topology[u] = topology[u] + (v,)
        topology.setdefault(result.start, ())

    nodes = sorted(topology.keys())
    n_nodes = max(len(nodes), 1)
    coords: Dict[str, Tuple[float, float]] = {}
    for idx, node in enumerate(nodes):
        angle = 2.0 * math.pi * idx / n_nodes + math.pi / 2.0
        coords[node] = (math.cos(angle), math.sin(angle))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        f"Question 50: Online DFS Agent ({result.start} -> {result.goal or 'All'} | "
        f"{result.total_physical_moves} physical moves)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Topology & Physical Moves
    ax_graph = axes[0, 0]
    drawn_undirected: set[Tuple[str, str]] = set()
    for u, nbrs in topology.items():
        for v in nbrs:
            key = (min(u, v), max(u, v))
            if key not in drawn_undirected and u in coords and v in coords:
                drawn_undirected.add(key)
                ax_graph.plot(
                    [coords[u][0], coords[v][0]],
                    [coords[u][1], coords[v][1]],
                    color="#cbd5e1",
                    linewidth=1.5,
                    zorder=1,
                )

    for rec in result.move_sequence:
        if rec.from_node in coords and rec.to_node in coords:
            x1, y1 = coords[rec.from_node]
            x2, y2 = coords[rec.to_node]
            color = "#dc2626" if rec.is_backtrack else "#2563eb"
            style = "--" if rec.is_backtrack else "-"
            rad = 0.16 if rec.is_backtrack else 0.08
            ax_graph.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    linestyle=style,
                    linewidth=2.0,
                    shrinkA=14,
                    shrinkB=14,
                    connectionstyle=f"arc3,rad={rad}",
                ),
                zorder=2,
            )

    for node, (x, y) in coords.items():
        if node == result.start:
            face = "#16a34a"
        elif node == result.goal:
            face = "#f59e0b"
        elif node in result.visited_order:
            face = "#3b82f6"
        else:
            face = "#94a3b8"
        ax_graph.scatter([x], [y], s=520, color=face, edgecolors="black", linewidths=1.2, zorder=3)
        ax_graph.text(x, y, node, ha="center", va="center", color="white", fontweight="bold", zorder=4)

    ax_graph.set_title("Physical Traversal (Blue=Forward, Red Dashed=Backtrack)")
    ax_graph.set_xlim(-1.35, 1.35)
    ax_graph.set_ylim(-1.35, 1.35)
    ax_graph.axis("off")

    # Panel 2: Stack Depth & Discovery Curve
    ax_stack = axes[0, 1]
    steps_x = [0] + [rec.step for rec in result.move_sequence]
    stack_y = [0] + [rec.stack_depth for rec in result.move_sequence]
    visited_y = [1] + [rec.visited_count for rec in result.move_sequence]
    ax_stack.step(steps_x, stack_y, where="post", color="#7c3aed", linewidth=2.0, label="Unbacktracked Stack Depth")
    ax_stack.plot(steps_x, visited_y, marker="o", color="#059669", linewidth=2.0, label="Unique Nodes Visited")
    ax_stack.set_title("Internal State Persistence Over Physical Moves")
    ax_stack.set_xlabel("Physical Move Step")
    ax_stack.set_ylabel("Count / Stack Depth")
    ax_stack.grid(True, linestyle="--", alpha=0.4)
    ax_stack.legend(loc="upper left", fontsize=8.5)

    # Panel 3: Online vs Offline Move Breakdown
    ax_bar = axes[1, 0]
    labels = ["Forward Moves", "Backtrack Moves", "Total Online"]
    values = [result.forward_moves, result.backtrack_moves, result.total_physical_moves]
    colors = ["#2563eb", "#dc2626", "#0f766e"]
    if result.offline_optimal_steps is not None:
        labels.append("Offline Optimal (BFS)")
        values.append(result.offline_optimal_steps)
        colors.append("#f59e0b")
    bars = ax_bar.bar(labels, values, color=colors, width=0.55)
    for bar, val in zip(bars, values):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.12,
            str(val),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax_bar.set_title("Physical Move Breakdown vs Offline Shortest Path")
    ax_bar.set_ylabel("Moves")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 4: Competitive Ratio Across Benchmarks
    ax_comp = axes[1, 1]
    bench_list = list(benchmarks) if benchmarks is not None else compare_online_vs_offline(mode=result.mode)
    valid_bench = [b for b in bench_list if b.competitive_ratio is not None]
    if valid_bench:
        names = [b.name for b in valid_bench]
        ratios = [b.competitive_ratio for b in valid_bench]
        comp_colors = ["#0284c7" if b.found else "#ef4444" for b in valid_bench]
        b_bars = ax_comp.bar(names, ratios, color=comp_colors, width=0.5)
        ax_comp.axhline(1.0, color="#16a34a", linestyle="--", linewidth=1.2, label="Ideal Offline Ratio (1.0x)")
        for bar, r_val in zip(b_bars, ratios):
            ax_comp.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.05,
                f"{r_val:.2f}x",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax_comp.set_title("Competitive Ratio Across Graph Topologies")
        ax_comp.set_ylabel("Online / Offline Step Ratio")
        ax_comp.legend(loc="upper right", fontsize=8.5)
        ax_comp.grid(True, axis="y", linestyle="--", alpha=0.4)
    else:
        ax_comp.text(0.5, 0.5, "No benchmark ratios available", ha="center", va="center")
        ax_comp.axis("off")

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
    """Return structured theoretical foundations for Question 50."""
    return "\n".join(
        [
            "==========================================================================",
            "THEORETICAL FOUNDATIONS: ONLINE DFS IN UNKNOWN ENVIRONMENTS",
            "==========================================================================",
            "1. Online Search vs Offline Search:",
            "   - Offline search assumes a complete map in memory before acting.",
            "   - Online search interleaves sensing, planning, and physical motion.",
            "     The agent cannot teleport to nodes on a search frontier.",
            "",
            "2. Core Data Structures:",
            "   - `untried[s]`: Maps each visited node `s` to neighbors not yet explored.",
            "   - `unbacktracked`: LIFO stack storing ancestor nodes along the active",
            "     DFS branch so dead ends trigger physical return moves.",
            "",
            "3. Complexity & Competitive Ratio:",
            "   - In visited-aware graph Online DFS, each tree edge is traversed at",
            "     most twice (forward + backtrack), yielding <= 2(|V| - 1) moves and",
            "     O(V + E) total work.",
            "   - Competitive ratio = (Online physical moves) / (Offline optimal cost).",
            "",
            "4. Safely Explorable Environments:",
            "   - Online DFS guarantees finding a reachable goal only when every",
            "     move is reversible (or every state lies on a return path). Irreversible",
            "     directed dead-ends can permanently trap an online agent.",
            "==========================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 50."""
    return [
        {
            "question": "What is the key difference between Online DFS and Offline DFS?",
            "answer": (
                "Offline DFS receives the full graph in advance and jumps freely between "
                "open frontier nodes in memory using a stack. Online DFS operates in an "
                "unknown environment where the agent physically occupies one node at a time, "
                "discovers edges only upon arrival, cannot teleport, and must physically "
                "traverse edges backward using an `unbacktracked` stack when hitting a dead end."
            ),
        },
        {
            "question": "What is the competitive ratio in online search?",
            "answer": (
                "The competitive ratio is the ratio of the cost (number of physical moves) "
                "incurred by an online agent to the optimal offline shortest-path cost "
                "between start and goal. Because Online DFS may commit to deep dead-end "
                "branches before discovering the goal branch, its worst-case competitive "
                "ratio can be O(|V|) on graphs where offline BFS finds a short direct path."
            ),
        },
        {
            "question": "What is a safely explorable environment, and why does Online DFS need one?",
            "answer": (
                "An environment is safely explorable if a goal state is reachable from every "
                "state the agent can reach (or equivalently, in undirected / reversible "
                "environments, every action can be undone). In directed graphs with "
                "one-way dead-end edges, an online agent can step into a trap with no "
                "physical path back to unexplored branches."
            ),
        },
        {
            "question": "What roles do the `untried` dictionary and `unbacktracked` stack play?",
            "answer": (
                "`untried[node]` persists the remaining unexplored neighbors discovered at "
                "each visited node so the agent never repeats already-tried branches upon "
                "returning. `unbacktracked` acts as a LIFO stack recording the physical "
                "return path back through ancestor nodes whenever `untried[current]` "
                "is exhausted at a dead end."
            ),
        },
        {
            "question": "How does Online DFS achieve O(V + E) physical move complexity?",
            "answer": (
                "Each vertex is entered for the first time via at most one forward move "
                "(|V| - 1 forward moves) and backtracked over at most once via the "
                "`unbacktracked` stack (|V| - 1 backtrack moves), while inspecting each "
                "adjacency list at most once across the run for O(V + E) total complexity "
                "(and at most 2|E| moves even in strict opaque-action AIMA exploration)."
            ),
        },
    ]
