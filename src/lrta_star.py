"""Learning Real-Time A* (LRTA*) Base Algorithm (Question 51).

Syllabus Area: Online Search and Unknown Environments
Difficulty: Advanced
Practical Type: Algorithm Design
Core AI Concept: LRTA*, Heuristic Learning

Problem Statement:
    Implement the core update step of LRTA*. An agent sits at state S. It
    looks at neighbors S', uses heuristic H(S'), calculates
    ``Cost(S, S') + H(S')``, and updates its own ``H(S)`` to the minimum of
    these values before moving.

Task Requirements:
    1. Define a simple graph with initial ``H(n)`` values.
    2. Implement the LRTA* state update rule.
    3. Move the agent to the best neighbor.
    4. Show the updated ``H`` table after reaching the goal.

Theoretical Foundations:
------------------------
1. Online Heuristic Learning (Korf 1990; Russell & Norvig AIMA):
   - Unlike offline A*, which maintains a global open priority queue and never
     modifies its heuristic function, LRTA* is an **online real-time agent**
     that makes each physical move using only local 1-step lookahead in
     ``O(N)`` time (where ``N`` is the number of neighbors of current state ``S``).
   - At current state ``S``, the agent evaluates every neighbor ``S'`` via:
     ``f(S') = Cost(S, S') + H(S')``
   - Before physically moving to ``S'_best = argmin_{S'} f(S')``, it updates:
     ``H[S] <- min_{S'} (Cost(S, S') + H[S'])``
   - Mutating the ``H`` dictionary in-place persists learned cost-to-goal
     estimates across steps and across repeated problem trials.

2. Why LRTA* Does Not Get Stuck in Infinite Loops:
   - In a memoryless greedy search (or hill climbing), an agent entering a
     heuristic depression (local minimum) oscillates forever between two states.
   - In LRTA*, whenever edge costs are strictly positive (``Cost(S, S') > 0``)
     and the goal is reachable from every visited state, any cycle revisits a
     state ``S`` whose updated ``H[S]`` strictly rises by at least the minimum
     edge cost along the cycle ("filling the depression" like water filling a
     valley) until ``H`` inside the pocket exceeds the cost of escaping over
     the rim toward the goal.
   - Because admissible initial estimates satisfy ``H(S) <= h*(S)`` and the
     min-backup operator preserves admissibility (``H_new(S) <= h*(S)``), the
     monotonically rising values are bounded above by finite ``h*(S)`` and must
     eventually reach the goal.

3. Multi-Trial Convergence (Optional Challenge):
   - Retaining the learned ``H`` table across multiple runs from ``Start`` to
     ``Goal`` turns early exploration detours into permanent heuristic knowledge.
   - Over successive trials, ``H(S)`` converges toward the true shortest-path
     distance ``h*(S)`` along visited routes, eliminating suboptimal detours
     until the agent follows an optimal path with zero further ``H`` updates.

Complexity:
    Time Complexity: ``O(N)`` per step where ``N = deg(S)`` is the number of
    neighbors of state ``S`` (with ``O(1)`` dictionary lookup and mutation).
    Space Complexity: ``O(|V|)`` for the learned ``H`` table.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import heapq
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Coordinate = Tuple[int, int]
WeightedEdgeList = Tuple[Tuple[Any, float], ...]
AdjacencyMap = Dict[Any, WeightedEdgeList]


class TieBreakStrategy(str, Enum):
    """Deterministic tie-breaking strategies when neighbors share minimum f(S')."""

    NEIGHBOR_ORDER = "neighbor_order"
    LEXICOGRAPHIC = "lexicographic"


DEFAULT_START_NODE: str = "A"
DEFAULT_GOAL_NODE: str = "G"

DEFAULT_SIMPLE_GRAPH: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "A": (("B", 1.0), ("C", 1.0)),
    "B": (("A", 1.0), ("D", 1.0)),
    "C": (("A", 1.0), ("E", 1.0)),
    "D": (("B", 1.0),),
    "E": (("C", 1.0), ("G", 1.0)),
    "G": (("E", 1.0),),
}

DEFAULT_INITIAL_H: Dict[str, float] = {
    "A": 1.0,
    "B": 1.0,
    "C": 2.0,
    "D": 1.0,
    "E": 1.0,
    "G": 0.0,
}

SAMPLE_GRID_ASCII: str = "\n".join(
    [
        ". . . . .",
        ". # # . .",
        "S . # . G",
        ". # # . .",
        ". . . . .",
    ]
)

GRID_CARDINAL_DELTAS: Tuple[Tuple[str, Coordinate], ...] = (
    ("Up", (-1, 0)),
    ("Right", (0, 1)),
    ("Down", (1, 0)),
    ("Left", (0, -1)),
)

BENCHMARK_GRAPHS: Dict[str, Dict[str, Any]] = {
    "simple": {
        "title": "Simple 6-Node Graph with Dead-End Detour (Q51 Default)",
        "start": "A",
        "goal": "G",
        "directed": False,
        "edges": [
            ("A", "B", 1.0),
            ("A", "C", 1.0),
            ("B", "D", 1.0),
            ("C", "E", 1.0),
            ("E", "G", 1.0),
        ],
        "initial_h": dict(DEFAULT_INITIAL_H),
    },
    "local-minimum": {
        "title": "Weighted Depression Trap (Multi-Trial Convergence)",
        "start": "S",
        "goal": "G",
        "directed": False,
        "edges": [
            ("S", "A", 1.0),
            ("A", "B", 1.0),
            ("S", "C", 2.0),
            ("C", "G", 2.0),
        ],
        "initial_h": {
            "S": 1.0,
            "A": 1.0,
            "B": 1.0,
            "C": 1.0,
            "G": 0.0,
        },
    },
    "diamond-trap": {
        "title": "Asymmetric Diamond with Misleading Heuristic",
        "start": "S",
        "goal": "G",
        "directed": False,
        "edges": [
            ("S", "A", 1.0),
            ("S", "B", 1.0),
            ("A", "D", 4.0),
            ("D", "G", 1.0),
            ("B", "C", 1.0),
            ("C", "G", 1.0),
        ],
        "initial_h": {
            "S": 1.0,
            "A": 1.0,
            "B": 2.0,
            "C": 1.0,
            "D": 1.0,
            "G": 0.0,
        },
    },
}


# ============================================================================
# Result & Telemetry Dataclasses
# ============================================================================


@dataclass(frozen=True)
class NeighborEvaluation:
    """One-step lookahead evaluation for a single neighbor ``S'``."""

    neighbor: Any
    edge_cost: float
    neighbor_h: float
    total_cost: float


@dataclass(frozen=True)
class LRTAStarStepRecord:
    """Detailed telemetry captured for a single LRTA* update-and-move step."""

    step: int
    state: Any
    next_state: Any
    step_cost: float
    h_before: float
    h_after: float
    h_updated: bool
    evaluations: Tuple[NeighborEvaluation, ...]

    @property
    def h_delta(self) -> float:
        """Return change in ``H[state]`` during this step."""
        return self.h_after - self.h_before


@dataclass(frozen=True)
class LRTAStarResult:
    """Complete execution result for a single LRTA* graph or grid search."""

    start: Any
    goal: Any
    reached_goal: bool
    termination_reason: str
    path: Tuple[Any, ...]
    total_cost: float
    steps: int
    h_updates_count: int
    unique_states_updated: int
    initial_h: Dict[Any, float]
    final_h: Dict[Any, float]
    step_records: Tuple[LRTAStarStepRecord, ...]
    offline_optimal_cost: Optional[float] = None
    offline_optimal_path: Optional[Tuple[Any, ...]] = None
    competitive_ratio: Optional[float] = None

    @property
    def strictly_updated(self) -> bool:
        """Return True when at least one state's heuristic changed from initial H."""
        return self.unique_states_updated > 0

    def format_path_line(self) -> str:
        """Return formatted path string."""
        return "Path: " + " -> ".join(format_state_label(node) for node in self.path)

    def format_h_table_dict(self) -> str:
        """Return clean deterministic string representation of the final H table."""
        items = ", ".join(
            f"{format_state_label(k)}: {format_number(v)}"
            for k, v in sorted(self.final_h.items(), key=lambda kv: state_sort_key(kv[0]))
        )
        return "{" + items + "}"

    def format_sample_output(self) -> str:
        """Return concise sample output matching Question 51 specification."""
        status = "Reached Goal." if self.reached_goal else f"Did Not Reach Goal ({self.termination_reason})."
        return f"{self.format_path_line()}\n{status} Updated H table: {self.format_h_table_dict()}"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to a JSON-compatible dictionary."""
        return {
            "start": format_state_label(self.start),
            "goal": format_state_label(self.goal),
            "reached_goal": self.reached_goal,
            "termination_reason": self.termination_reason,
            "path": [format_state_label(n) for n in self.path],
            "steps": self.steps,
            "total_cost": self.total_cost,
            "h_updates_count": self.h_updates_count,
            "unique_states_updated": self.unique_states_updated,
            "strictly_updated": self.strictly_updated,
            "initial_h": {format_state_label(k): v for k, v in self.initial_h.items()},
            "final_h": {format_state_label(k): v for k, v in self.final_h.items()},
            "offline_optimal_cost": self.offline_optimal_cost,
            "offline_optimal_path": (
                [format_state_label(n) for n in self.offline_optimal_path]
                if self.offline_optimal_path is not None
                else None
            ),
            "competitive_ratio": self.competitive_ratio,
            "sample_output": self.format_sample_output(),
        }


@dataclass(frozen=True)
class LRTAStarTrialRecord:
    """Telemetry for one trial in the Multi-Trial LRTA* convergence challenge."""

    trial: int
    reached_goal: bool
    path: Tuple[Any, ...]
    steps: int
    total_cost: float
    h_updates_count: int
    optimal_cost: Optional[float]
    is_optimal: bool
    h_table: Dict[Any, float]


@dataclass(frozen=True)
class LRTAStarMultiTrialResult:
    """Aggregated telemetry across repeated LRTA* runs with shared H learning."""

    start: Any
    goal: Any
    num_trials: int
    trials: Tuple[LRTAStarTrialRecord, ...]
    initial_h: Dict[Any, float]
    final_h: Dict[Any, float]
    converged_trial: Optional[int]
    optimal_cost: Optional[float]
    optimal_path: Optional[Tuple[Any, ...]]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize multi-trial convergence telemetry to a JSON-compatible dictionary."""
        return {
            "start": format_state_label(self.start),
            "goal": format_state_label(self.goal),
            "num_trials": self.num_trials,
            "converged_trial": self.converged_trial,
            "optimal_cost": self.optimal_cost,
            "optimal_path": (
                [format_state_label(n) for n in self.optimal_path]
                if self.optimal_path is not None
                else None
            ),
            "initial_h": {format_state_label(k): v for k, v in self.initial_h.items()},
            "final_h": {format_state_label(k): v for k, v in self.final_h.items()},
            "trials": [
                {
                    "trial": tr.trial,
                    "reached_goal": tr.reached_goal,
                    "path": [format_state_label(n) for n in tr.path],
                    "steps": tr.steps,
                    "total_cost": tr.total_cost,
                    "h_updates_count": tr.h_updates_count,
                    "is_optimal": tr.is_optimal,
                }
                for tr in self.trials
            ],
        }


@dataclass(frozen=True)
class LRTAStarGridResult:
    """Execution result for LRTA* on a 2D obstacle grid world."""

    rows: int
    cols: int
    obstacles: frozenset[Coordinate]
    search_result: LRTAStarResult
    multi_trial_result: Optional[LRTAStarMultiTrialResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize grid simulation result to a JSON-compatible dictionary."""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "obstacles": [list(obs) for obs in sorted(self.obstacles)],
            "search_result": self.search_result.to_dict(),
            "multi_trial_result": (
                self.multi_trial_result.to_dict()
                if self.multi_trial_result is not None
                else None
            ),
        }


# ============================================================================
# Helper & Parsing Utilities
# ============================================================================


def format_number(value: float) -> str:
    """Format integer-valued floats concisely while preserving decimals when needed."""
    if math.isinf(value):
        return "inf"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def format_state_label(state: Any) -> str:
    """Format a graph node or coordinate tuple cleanly for reports."""
    if isinstance(state, tuple):
        return "(" + ", ".join(str(x) for x in state) + ")"
    return str(state)


def state_sort_key(state: Any) -> Tuple[int, str]:
    """Produce a stable sort key across heterogeneous hashable state types."""
    if isinstance(state, tuple):
        return (0, ",".join(f"{x:06d}" if isinstance(x, int) else str(x) for x in state))
    return (1, str(state))


def normalize_weighted_graph(
    graph: Optional[Mapping[Any, Any]] = None,
    *,
    edges: Optional[Sequence[Tuple[Any, ...]]] = None,
    directed: bool = False,
    require_positive_costs: bool = True,
) -> AdjacencyMap:
    """Normalize adjacency mappings or edge lists into ``{node: ((nbr, cost), ...)}``.

    Supports:
        - Unweighted adjacency lists: ``{"A": ["B", "C"]}`` (default cost 1.0)
        - Weighted adjacency lists: ``{"A": [("B", 2.0), ("C", 1.0)]}``
        - Weighted adjacency dicts: ``{"A": {"B": 2.0, "C": 1.0}}``
        - Edge list tuples: ``[("A", "B"), ("A", "C", 2.0)]``
    """
    if graph is not None and edges is not None:
        raise ValueError("Provide either 'graph' or 'edges', not both.")
    if graph is None and edges is None:
        raise ValueError("Either 'graph' or 'edges' must be provided.")

    adj_lists: Dict[Any, List[Tuple[Any, float]]] = {}

    def _add_directed_edge(u: Any, v: Any, raw_cost: float) -> None:
        cost = float(raw_cost)
        if math.isnan(cost) or math.isinf(cost):
            raise ValueError(f"Edge ({u}, {v}) has non-finite cost: {raw_cost}")
        if require_positive_costs and cost <= 0.0:
            raise ValueError(
                f"LRTA* requires strictly positive edge costs for loop-free termination; "
                f"got cost={cost} on edge ({u}, {v})."
            )
        if not require_positive_costs and cost < 0.0:
            raise ValueError(f"Edge ({u}, {v}) cannot have negative cost: {cost}")
        adj_lists.setdefault(u, [])
        adj_lists.setdefault(v, [])
        # Replace if duplicate edge specified, otherwise append preserving order
        for idx, (existing_v, _) in enumerate(adj_lists[u]):
            if existing_v == v:
                adj_lists[u][idx] = (v, cost)
                return
        adj_lists[u].append((v, cost))

    if edges is not None:
        if len(edges) == 0:
            raise ValueError("Edge list cannot be empty.")
        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                cost = 1.0
            elif len(edge) == 3:
                u, v, cost = edge
            else:
                raise ValueError(f"Invalid edge tuple {edge!r}; expected (u, v) or (u, v, cost).")
            _add_directed_edge(u, v, cost)
            if not directed and u != v:
                _add_directed_edge(v, u, cost)
    else:
        assert graph is not None
        if len(graph) == 0:
            raise ValueError("Graph adjacency mapping cannot be empty.")
        for u, raw_neighbors in graph.items():
            adj_lists.setdefault(u, [])
            if isinstance(raw_neighbors, Mapping):
                items: Iterable[Any] = raw_neighbors.items()
            else:
                items = raw_neighbors
            for item in items:
                is_weighted_pair = (
                    isinstance(raw_neighbors, Mapping)
                    or (
                        isinstance(item, tuple)
                        and len(item) == 2
                        and isinstance(item[1], (int, float))
                        and not isinstance(item[1], bool)
                        and (isinstance(item[0], tuple) or not isinstance(u, tuple))
                    )
                )
                if is_weighted_pair:
                    v, cost = item[0], float(item[1])
                else:
                    v, cost = item, 1.0
                _add_directed_edge(u, v, cost)
                if not directed and u != v and v not in graph:
                    adj_lists.setdefault(v, [])

    return {node: tuple(nbrs) for node, nbrs in adj_lists.items()}


def parse_edge_list_string(spec: str) -> List[Tuple[str, str, float]]:
    """Parse comma-separated edge string like ``'A-B,A-C:2,B-D:1.5'``."""
    edges: List[Tuple[str, str, float]] = []
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        cost = 1.0
        if ":" in token:
            edge_part, cost_part = token.split(":", 1)
            cost = float(cost_part.strip())
        else:
            edge_part = token
        if "-" not in edge_part:
            raise ValueError(f"Invalid edge token '{token}'. Expected format 'U-V' or 'U-V:cost'.")
        u, v = [part.strip() for part in edge_part.split("-", 1)]
        if not u or not v:
            raise ValueError(f"Invalid empty endpoint in edge token '{token}'.")
        edges.append((u, v, cost))
    if not edges:
        raise ValueError("No valid edges parsed from input string.")
    return edges


def parse_initial_h_string(spec: str) -> Dict[str, float]:
    """Parse comma-separated heuristic values like ``'A:1,B:1,C:2,G:0'``."""
    h_table: Dict[str, float] = {}
    for raw_token in spec.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Invalid heuristic token '{token}'. Expected format 'Node:Value'.")
        node_part, val_part = token.split(":", 1)
        node = node_part.strip()
        if not node:
            raise ValueError(f"Empty node label in heuristic token '{token}'.")
        value = float(val_part.strip())
        if value < 0.0 or math.isnan(value):
            raise ValueError(f"Heuristic value for '{node}' must be non-negative; got {value}.")
        h_table[node] = value
    if not h_table:
        raise ValueError("No valid heuristic entries parsed from input string.")
    return h_table


def compute_offline_dijkstra_path(
    graph: AdjacencyMap,
    start: Any,
    goal: Any,
) -> Tuple[Optional[float], Optional[Tuple[Any, ...]]]:
    """Compute optimal offline shortest path & cost using Dijkstra's algorithm."""
    if start not in graph or goal not in graph:
        return None, None
    if start == goal:
        return 0.0, (start,)

    distances: Dict[Any, float] = {start: 0.0}
    parents: Dict[Any, Any] = {}
    heap: List[Tuple[float, Tuple[int, str], Any]] = [(0.0, state_sort_key(start), start)]

    while heap:
        dist, _, current = heapq.heappop(heap)
        if dist > distances.get(current, math.inf):
            continue
        if current == goal:
            path: List[Any] = [goal]
            cur = goal
            while cur != start:
                cur = parents[cur]
                path.append(cur)
            path.reverse()
            return dist, tuple(path)

        for neighbor, edge_cost in graph.get(current, ()):
            candidate = dist + edge_cost
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                parents[neighbor] = current
                heapq.heappush(heap, (candidate, state_sort_key(neighbor), neighbor))

    return None, None


# ============================================================================
# Core LRTA* Algorithm (O(N) Per-Step Update & Movement)
# ============================================================================


def lrta_star_step(
    neighbors: Sequence[Tuple[Any, float]],
    current_state: Any,
    h_table: Dict[Any, float],
    *,
    default_h: float = 0.0,
    heuristic_fn: Optional[Callable[[Any], float]] = None,
    tie_break: TieBreakStrategy = TieBreakStrategy.NEIGHBOR_ORDER,
) -> Tuple[Optional[Any], float, float, float, Tuple[NeighborEvaluation, ...]]:
    """Execute one LRTA* lookahead, in-place ``H[S]`` update, and neighbor selection.

    Runs in ``O(N)`` time where ``N = len(neighbors)``:
        1. For each neighbor ``S'``, evaluates ``Cost(S, S') + H[S']``.
        2. Finds ``min_cost = min(Cost(S, S') + H[S'])``.
        3. Mutates ``h_table[current_state] = min_cost`` in-place before moving.
        4. Returns ``(best_neighbor, step_cost, h_before, h_after, evaluations)``.
    """
    if current_state not in h_table:
        h_table[current_state] = (
            float(heuristic_fn(current_state)) if heuristic_fn is not None else float(default_h)
        )
    h_before = float(h_table[current_state])

    if not neighbors:
        h_table[current_state] = math.inf
        return None, 0.0, h_before, math.inf, ()

    evaluations: List[NeighborEvaluation] = []
    best_neighbor: Optional[Any] = None
    best_edge_cost = 0.0
    min_total_cost = math.inf

    for neighbor, edge_cost in neighbors:
        if neighbor not in h_table:
            h_table[neighbor] = (
                float(heuristic_fn(neighbor)) if heuristic_fn is not None else float(default_h)
            )
        neighbor_h = float(h_table[neighbor])
        total_cost = float(edge_cost) + neighbor_h
        evaluations.append(
            NeighborEvaluation(
                neighbor=neighbor,
                edge_cost=float(edge_cost),
                neighbor_h=neighbor_h,
                total_cost=total_cost,
            )
        )

        is_better = total_cost < min_total_cost - 1e-12
        if not is_better and abs(total_cost - min_total_cost) <= 1e-12:
            if tie_break == TieBreakStrategy.LEXICOGRAPHIC and best_neighbor is not None:
                is_better = state_sort_key(neighbor) < state_sort_key(best_neighbor)

        if is_better:
            min_total_cost = total_cost
            best_neighbor = neighbor
            best_edge_cost = float(edge_cost)

    # Core LRTA* mutation rule: update H(S) to min_{S'} (Cost(S, S') + H(S')) before moving.
    h_table[current_state] = min_total_cost
    return best_neighbor, best_edge_cost, h_before, min_total_cost, tuple(evaluations)


class LRTAStarAgent:
    """Stateful Learning Real-Time A* (LRTA*) agent with persistent ``H`` table.

    Because the learned heuristic dictionary ``h_table`` persists inside the
    agent across trials, repeated runs from ``start`` to ``goal`` progressively
    eliminate heuristic depressions until the optimal path is reached.
    """

    def __init__(
        self,
        neighbors_fn: Callable[[Any], Sequence[Tuple[Any, float]]],
        initial_h: Optional[Mapping[Any, float]] = None,
        *,
        default_h: float = 0.0,
        heuristic_fn: Optional[Callable[[Any], float]] = None,
        tie_break: TieBreakStrategy = TieBreakStrategy.NEIGHBOR_ORDER,
    ) -> None:
        self.neighbors_fn = neighbors_fn
        self.default_h = float(default_h)
        self.heuristic_fn = heuristic_fn
        self.tie_break = tie_break
        self.h_table: Dict[Any, float] = (
            {k: float(v) for k, v in initial_h.items()} if initial_h is not None else {}
        )
        self.current_state: Optional[Any] = None
        self._step_counter: int = 0

    def _ensure_state_h(self, state: Any) -> float:
        if state not in self.h_table:
            self.h_table[state] = (
                float(self.heuristic_fn(state)) if self.heuristic_fn is not None else self.default_h
            )
        return self.h_table[state]

    def step(self) -> LRTAStarStepRecord:
        """Perform one LRTA* update-and-move cycle from ``self.current_state``."""
        if self.current_state is None:
            raise RuntimeError("Agent has no active state. Set current_state or call run() first.")

        self._step_counter += 1
        state = self.current_state
        neighbors = self.neighbors_fn(state)
        best_neighbor, step_cost, h_before, h_after, evals = lrta_star_step(
            neighbors,
            state,
            self.h_table,
            default_h=self.default_h,
            heuristic_fn=self.heuristic_fn,
            tie_break=self.tie_break,
        )
        h_updated = abs(h_after - h_before) > 1e-12
        next_state = state if best_neighbor is None else best_neighbor
        self.current_state = next_state
        return LRTAStarStepRecord(
            step=self._step_counter,
            state=state,
            next_state=next_state,
            step_cost=step_cost,
            h_before=h_before,
            h_after=h_after,
            h_updated=h_updated,
            evaluations=evals,
        )

    def run(
        self,
        start: Any,
        goal: Any,
        *,
        max_steps: int = 1000,
        graph_for_offline_check: Optional[AdjacencyMap] = None,
    ) -> LRTAStarResult:
        """Execute a single LRTA* trial from ``start`` to ``goal``."""
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative.")

        self._ensure_state_h(start)
        self._ensure_state_h(goal)
        initial_snapshot = dict(self.h_table)
        self.current_state = start
        self._step_counter = 0

        path: List[Any] = [start]
        step_records: List[LRTAStarStepRecord] = []
        total_cost = 0.0
        h_updates_count = 0
        termination_reason = "goal_reached" if start == goal else "max_steps_exceeded"

        for _ in range(max_steps):
            if self.current_state == goal:
                termination_reason = "goal_reached"
                break

            record = self.step()
            step_records.append(record)
            if record.h_updated:
                h_updates_count += 1

            if not record.evaluations:
                termination_reason = "dead_end"
                break

            path.append(record.next_state)
            total_cost += record.step_cost

            if self.current_state == goal:
                termination_reason = "goal_reached"
                break

        reached_goal = self.current_state == goal
        if reached_goal:
            termination_reason = "goal_reached"

        final_snapshot = dict(self.h_table)
        # Ensure initial_snapshot includes any states lazily discovered during the run
        # using their pre-mutation initial estimate when available.
        for state_key in final_snapshot:
            if state_key not in initial_snapshot:
                initial_snapshot[state_key] = (
                    float(self.heuristic_fn(state_key))
                    if self.heuristic_fn is not None
                    else self.default_h
                )

        unique_updated = sum(
            1
            for k, v in final_snapshot.items()
            if abs(v - initial_snapshot.get(k, self.default_h)) > 1e-12
        )

        opt_cost: Optional[float] = None
        opt_path: Optional[Tuple[Any, ...]] = None
        comp_ratio: Optional[float] = None
        if graph_for_offline_check is not None:
            opt_cost, opt_path = compute_offline_dijkstra_path(graph_for_offline_check, start, goal)
            if reached_goal and opt_cost is not None:
                comp_ratio = 1.0 if opt_cost == 0.0 else total_cost / opt_cost

        return LRTAStarResult(
            start=start,
            goal=goal,
            reached_goal=reached_goal,
            termination_reason=termination_reason,
            path=tuple(path),
            total_cost=total_cost,
            steps=len(path) - 1,
            h_updates_count=h_updates_count,
            unique_states_updated=unique_updated,
            initial_h=initial_snapshot,
            final_h=final_snapshot,
            step_records=tuple(step_records),
            offline_optimal_cost=opt_cost,
            offline_optimal_path=opt_path,
            competitive_ratio=comp_ratio,
        )


def run_lrta_star(
    graph: Optional[Mapping[Any, Any]] = None,
    *,
    edges: Optional[Sequence[Tuple[Any, ...]]] = None,
    start: Any = DEFAULT_START_NODE,
    goal: Any = DEFAULT_GOAL_NODE,
    initial_h: Optional[Mapping[Any, float]] = None,
    directed: bool = False,
    default_h: float = 0.0,
    max_steps: int = 1000,
    tie_break: TieBreakStrategy = TieBreakStrategy.NEIGHBOR_ORDER,
) -> LRTAStarResult:
    """Run a single LRTA* episode on a graph with initial heuristic table ``H``."""
    if graph is None and edges is None:
        graph = DEFAULT_SIMPLE_GRAPH
        if initial_h is None:
            initial_h = DEFAULT_INITIAL_H

    adj = normalize_weighted_graph(graph=graph, edges=edges, directed=directed)
    if start not in adj:
        raise ValueError(f"Start node {start!r} does not exist in graph.")
    if goal not in adj:
        raise ValueError(f"Goal node {goal!r} does not exist in graph.")

    seeded_h: Dict[Any, float] = {node: float(default_h) for node in adj}
    if initial_h is not None:
        for node, val in initial_h.items():
            if float(val) < 0.0 or math.isnan(float(val)):
                raise ValueError(f"Initial heuristic for {node!r} must be non-negative; got {val}.")
            seeded_h[node] = float(val)
    seeded_h.setdefault(goal, 0.0)

    agent = LRTAStarAgent(
        neighbors_fn=lambda state: adj.get(state, ()),
        initial_h=seeded_h,
        default_h=default_h,
        tie_break=tie_break,
    )
    return agent.run(start=start, goal=goal, max_steps=max_steps, graph_for_offline_check=adj)


def run_lrta_star_trials(
    graph: Optional[Mapping[Any, Any]] = None,
    *,
    edges: Optional[Sequence[Tuple[Any, ...]]] = None,
    start: Any = DEFAULT_START_NODE,
    goal: Any = DEFAULT_GOAL_NODE,
    initial_h: Optional[Mapping[Any, float]] = None,
    num_trials: int = 4,
    directed: bool = False,
    default_h: float = 0.0,
    max_steps: int = 1000,
    tie_break: TieBreakStrategy = TieBreakStrategy.NEIGHBOR_ORDER,
) -> LRTAStarMultiTrialResult:
    """Optional Challenge: run LRTA* for ``num_trials`` episodes sharing ``H``."""
    if num_trials < 1:
        raise ValueError("num_trials must be at least 1.")

    if graph is None and edges is None:
        graph = DEFAULT_SIMPLE_GRAPH
        if initial_h is None:
            initial_h = DEFAULT_INITIAL_H

    adj = normalize_weighted_graph(graph=graph, edges=edges, directed=directed)
    if start not in adj:
        raise ValueError(f"Start node {start!r} does not exist in graph.")
    if goal not in adj:
        raise ValueError(f"Goal node {goal!r} does not exist in graph.")

    seeded_h: Dict[Any, float] = {node: float(default_h) for node in adj}
    if initial_h is not None:
        for node, val in initial_h.items():
            seeded_h[node] = float(val)
    seeded_h.setdefault(goal, 0.0)
    initial_snapshot = dict(seeded_h)

    opt_cost, opt_path = compute_offline_dijkstra_path(adj, start, goal)
    agent = LRTAStarAgent(
        neighbors_fn=lambda state: adj.get(state, ()),
        initial_h=seeded_h,
        default_h=default_h,
        tie_break=tie_break,
    )

    trial_records: List[LRTAStarTrialRecord] = []
    converged_trial: Optional[int] = None

    for trial_idx in range(1, num_trials + 1):
        res = agent.run(start=start, goal=goal, max_steps=max_steps, graph_for_offline_check=adj)
        is_opt = bool(
            res.reached_goal
            and opt_cost is not None
            and abs(res.total_cost - opt_cost) <= 1e-12
        )
        if converged_trial is None and res.reached_goal and res.h_updates_count == 0 and is_opt:
            converged_trial = trial_idx
        trial_records.append(
            LRTAStarTrialRecord(
                trial=trial_idx,
                reached_goal=res.reached_goal,
                path=res.path,
                steps=res.steps,
                total_cost=res.total_cost,
                h_updates_count=res.h_updates_count,
                optimal_cost=opt_cost,
                is_optimal=is_opt,
                h_table=dict(res.final_h),
            )
        )

    return LRTAStarMultiTrialResult(
        start=start,
        goal=goal,
        num_trials=num_trials,
        trials=tuple(trial_records),
        initial_h=initial_snapshot,
        final_h=dict(agent.h_table),
        converged_trial=converged_trial,
        optimal_cost=opt_cost,
        optimal_path=opt_path,
    )


# ============================================================================
# Grid World with Obstacles (Sample Input & Multi-Trial Grid Challenge)
# ============================================================================


def manhattan_distance(a: Coordinate, b: Coordinate) -> float:
    """Compute Manhattan distance ``|r1 - r2| + |c1 - c2|`` between grid cells."""
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


class GridWorld:
    """2D Grid World environment with obstacles for LRTA* navigation."""

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Coordinate,
        goal: Coordinate,
        obstacles: Iterable[Coordinate] = (),
    ) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError("Grid dimensions must be positive.")
        self.rows = rows
        self.cols = cols
        self.obstacles = frozenset(obstacles)
        for coord in (start, goal):
            if not self.in_bounds(coord):
                raise ValueError(f"Coordinate {coord} out of bounds for {rows}x{cols} grid.")
            if coord in self.obstacles:
                raise ValueError(f"Coordinate {coord} cannot be placed on an obstacle.")
        self.start = start
        self.goal = goal

    def in_bounds(self, coord: Coordinate) -> bool:
        """Return True when ``coord`` lies within grid boundaries."""
        r, c = coord
        return 0 <= r < self.rows and 0 <= c < self.cols

    def neighbors(self, coord: Coordinate) -> Tuple[Tuple[Coordinate, float], ...]:
        """Return 4-connected navigable neighbors with unit step cost 1.0."""
        r, c = coord
        valid: List[Tuple[Coordinate, float]] = []
        for _, (dr, dc) in GRID_CARDINAL_DELTAS:
            nxt = (r + dr, c + dc)
            if self.in_bounds(nxt) and nxt not in self.obstacles:
                valid.append((nxt, 1.0))
        return tuple(valid)

    def to_adjacency(self) -> AdjacencyMap:
        """Materialize full grid adjacency graph for offline Dijkstra comparison."""
        adj: Dict[Coordinate, WeightedEdgeList] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                coord = (r, c)
                if coord not in self.obstacles:
                    adj[coord] = self.neighbors(coord)
        return adj

    def initial_manhattan_h(self) -> Dict[Coordinate, float]:
        """Build initial admissible Manhattan distance ``H`` table for all open cells."""
        return {
            (r, c): manhattan_distance((r, c), self.goal)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.obstacles
        }


def parse_grid_ascii(ascii_grid: str = SAMPLE_GRID_ASCII) -> GridWorld:
    """Parse whitespace-separated or compact ASCII grid (S=Start, G=Goal, #=Wall, .=Open)."""
    raw_lines = [line.strip() for line in ascii_grid.strip().splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError("Grid ASCII specification cannot be empty.")

    parsed_rows: List[List[str]] = []
    for line in raw_lines:
        tokens = line.split() if " " in line else list(line)
        parsed_rows.append(tokens)

    cols = len(parsed_rows[0])
    if any(len(row) != cols for row in parsed_rows):
        raise ValueError("All grid rows must have equal width.")

    start: Optional[Coordinate] = None
    goal: Optional[Coordinate] = None
    obstacles: List[Coordinate] = []

    for r, row in enumerate(parsed_rows):
        for c, ch in enumerate(row):
            if ch == "S":
                start = (r, c)
            elif ch == "G":
                goal = (r, c)
            elif ch in ("#", "X", "1"):
                obstacles.append((r, c))
            elif ch in (".", "0", "_"):
                pass
            else:
                raise ValueError(f"Unsupported grid character {ch!r} at ({r}, {c}).")

    if start is None or goal is None:
        raise ValueError("Grid ASCII must contain both 'S' (start) and 'G' (goal).")

    return GridWorld(rows=len(parsed_rows), cols=cols, start=start, goal=goal, obstacles=obstacles)


def run_lrta_star_grid(
    ascii_grid: str = SAMPLE_GRID_ASCII,
    *,
    num_trials: int = 1,
    max_steps: int = 1000,
    tie_break: TieBreakStrategy = TieBreakStrategy.NEIGHBOR_ORDER,
) -> LRTAStarGridResult:
    """Run LRTA* on a 2D obstacle grid world for 1 or multiple trials."""
    if num_trials < 1:
        raise ValueError("num_trials must be at least 1.")

    grid = parse_grid_ascii(ascii_grid)
    adj = grid.to_adjacency()
    initial_h = grid.initial_manhattan_h()

    if num_trials == 1:
        res = run_lrta_star(
            graph=adj,
            start=grid.start,
            goal=grid.goal,
            initial_h=initial_h,
            max_steps=max_steps,
            tie_break=tie_break,
        )
        return LRTAStarGridResult(
            rows=grid.rows,
            cols=grid.cols,
            obstacles=grid.obstacles,
            search_result=res,
            multi_trial_result=None,
        )

    multi = run_lrta_star_trials(
        graph=adj,
        start=grid.start,
        goal=grid.goal,
        initial_h=initial_h,
        num_trials=num_trials,
        max_steps=max_steps,
        tie_break=tie_break,
    )
    # Also capture Trial 1 as primary single-run detail or latest run?
    # Run an explicit single-episode replay on initial H? No, keep the final trial
    # state summary cleanly constructed from Trial 1 or last trial.
    last_trial = multi.trials[-1]
    single_equivalent = run_lrta_star(
        graph=adj,
        start=grid.start,
        goal=grid.goal,
        initial_h=multi.trials[-2].h_table if len(multi.trials) >= 2 else initial_h,
        max_steps=max_steps,
        tie_break=tie_break,
    )
    # Preserve original initial_h in search_result for comparison clarity
    single_summary = LRTAStarResult(
        start=grid.start,
        goal=grid.goal,
        reached_goal=last_trial.reached_goal,
        termination_reason="goal_reached" if last_trial.reached_goal else "max_steps_exceeded",
        path=last_trial.path,
        total_cost=last_trial.total_cost,
        steps=last_trial.steps,
        h_updates_count=last_trial.h_updates_count,
        unique_states_updated=sum(
            1 for k, v in multi.final_h.items() if abs(v - initial_h.get(k, 0.0)) > 1e-12
        ),
        initial_h=initial_h,
        final_h=multi.final_h,
        step_records=single_equivalent.step_records,
        offline_optimal_cost=multi.optimal_cost,
        offline_optimal_path=multi.optimal_path,
        competitive_ratio=(
            1.0
            if multi.optimal_cost == 0.0
            else (last_trial.total_cost / multi.optimal_cost if multi.optimal_cost else None)
        ),
    )
    return LRTAStarGridResult(
        rows=grid.rows,
        cols=grid.cols,
        obstacles=grid.obstacles,
        search_result=single_summary,
        multi_trial_result=multi,
    )


# ============================================================================
# Formatting Helpers
# ============================================================================


def format_sample_output(result: LRTAStarResult) -> str:
    """Return concise sample output string matching Question 51."""
    return result.format_sample_output()


def format_simulation_summary(result: LRTAStarResult) -> str:
    """Format a complete summary report for an LRTA* execution."""
    lines = [
        "=" * 76,
        "QUESTION 51: LEARNING REAL-TIME A* (LRTA*) BASE ALGORITHM",
        "=" * 76,
        f"Start State            : {format_state_label(result.start)}",
        f"Goal State             : {format_state_label(result.goal)}",
        f"Outcome                : {'Goal Reached' if result.reached_goal else result.termination_reason}",
        f"Steps Taken            : {result.steps}",
        f"Total Path Cost        : {format_number(result.total_cost)}",
        f"H(S) Mutations         : {result.h_updates_count} steps ({result.unique_states_updated} unique states updated)",
        f"Strictly Updated H?    : {'Yes' if result.strictly_updated else 'No'}",
    ]
    if result.offline_optimal_cost is not None:
        opt_path_str = " -> ".join(format_state_label(n) for n in (result.offline_optimal_path or ()))
        lines.append(
            f"Offline Optimal (h*)   : {format_number(result.offline_optimal_cost)} ({opt_path_str})"
        )
    if result.competitive_ratio is not None:
        lines.append(f"Competitive Ratio      : {result.competitive_ratio:.3f}x")
    lines.extend(
        [
            "-" * 76,
            result.format_path_line(),
            f"Updated H Table        : {result.format_h_table_dict()}",
            "=" * 76,
        ]
    )
    return "\n".join(lines)


def format_step_trace(result: LRTAStarResult) -> str:
    """Format a step-by-step lookahead, ``H(S)`` update, and movement table."""
    lines = [
        "STEP-BY-STEP LRTA* LOOKAHEAD & H(S) MUTATION TRACE",
        "-" * 88,
        f"{'Step':>4}  {'State':<8}  {'H(S) Before->After':<20}  {'Move To':<8}  Neighbor Lookahead: Cost(S,S')+H(S')",
        "-" * 88,
    ]
    for rec in result.step_records:
        h_change = f"{format_number(rec.h_before)} -> {format_number(rec.h_after)}"
        if rec.h_updated:
            h_change += " *"
        eval_str = ", ".join(
            f"{format_state_label(ev.neighbor)}:{format_number(ev.edge_cost)}+{format_number(ev.neighbor_h)}={format_number(ev.total_cost)}"
            for ev in rec.evaluations
        )
        lines.append(
            f"{rec.step:>4}  {format_state_label(rec.state):<8}  {h_change:<20}  "
            f"{format_state_label(rec.next_state):<8}  {eval_str}"
        )
    if not result.step_records:
        lines.append("(Agent started at goal; 0 steps and 0 heuristic updates required.)")
    lines.append("-" * 88)
    lines.append("* indicates H[S] strictly changed during that step.")
    return "\n".join(lines)


def format_h_table_comparison(
    initial_h: Mapping[Any, float],
    final_h: Mapping[Any, float],
) -> str:
    """Render side-by-side table of initial vs learned ``H(s)`` values."""
    all_keys = sorted(set(initial_h.keys()) | set(final_h.keys()), key=state_sort_key)
    lines = [
        "HEURISTIC TABLE LEARNING SUMMARY (Initial H -> Updated H)",
        "-" * 56,
        f"{'State':<12}  {'Initial H':>10}  {'Updated H':>10}  {'Delta':>10}",
        "-" * 56,
    ]
    for key in all_keys:
        init_v = initial_h.get(key, 0.0)
        final_v = final_h.get(key, 0.0)
        delta = final_v - init_v
        delta_str = f"+{format_number(delta)}" if delta > 1e-12 else format_number(delta)
        lines.append(
            f"{format_state_label(key):<12}  {format_number(init_v):>10}  "
            f"{format_number(final_v):>10}  {delta_str:>10}"
        )
    lines.append("-" * 56)
    return "\n".join(lines)


def format_multi_trial_table(multi_result: LRTAStarMultiTrialResult) -> str:
    """Format multi-trial convergence report for the Optional Challenge."""
    lines = [
        "OPTIONAL CHALLENGE: MULTI-TRIAL LRTA* PATH CONVERGENCE",
        "=" * 84,
        f"{'Trial':>5}  {'Reached':<7}  {'Steps':>5}  {'Cost':>7}  {'H-Updates':>9}  {'Optimal?':<8}  {'Path'}",
        "-" * 84,
    ]
    for tr in multi_result.trials:
        path_str = " -> ".join(format_state_label(n) for n in tr.path)
        lines.append(
            f"{tr.trial:>5}  {'Yes' if tr.reached_goal else 'No':<7}  {tr.steps:>5}  "
            f"{format_number(tr.total_cost):>7}  {tr.h_updates_count:>9}  "
            f"{'Yes' if tr.is_optimal else 'No':<8}  {path_str}"
        )
    lines.append("-" * 84)
    conv_msg = (
        f"Converged with 0 further H updates on Trial {multi_result.converged_trial}."
        if multi_result.converged_trial is not None
        else "H still adapting; increase --trials to observe full zero-update convergence."
    )
    lines.append(conv_msg)
    if multi_result.optimal_cost is not None:
        opt_str = " -> ".join(format_state_label(n) for n in (multi_result.optimal_path or ()))
        lines.append(f"Offline Optimal Path   : {format_number(multi_result.optimal_cost)} ({opt_str})")
    lines.append("=" * 84)
    return "\n".join(lines)


def format_grid_ascii(grid_result: LRTAStarGridResult) -> str:
    """Render 2D obstacle grid with agent path and learned ``H`` values."""
    res = grid_result.search_result
    path_set = set(res.path)
    lines = [
        "SAMPLE GRID WORLD WITH OBSTACLES (LRTA*)",
        "-" * 60,
        "Legend: S=Start, G=Goal, #=Obstacle, *=Path, .=Open",
        "",
    ]
    for r in range(grid_result.rows):
        row_tokens: List[str] = []
        for c in range(grid_result.cols):
            coord = (r, c)
            if coord == res.start:
                row_tokens.append("S")
            elif coord == res.goal:
                row_tokens.append("G")
            elif coord in grid_result.obstacles:
                row_tokens.append("#")
            elif coord in path_set:
                row_tokens.append("*")
            else:
                row_tokens.append(".")
        lines.append(" ".join(row_tokens))

    lines.append("")
    lines.append("Learned H(r, c) Grid Values:")
    for r in range(grid_result.rows):
        h_tokens: List[str] = []
        for c in range(grid_result.cols):
            coord = (r, c)
            if coord in grid_result.obstacles:
                h_tokens.append("  # ")
            else:
                val = res.final_h.get(coord, 0.0)
                h_tokens.append(f"{format_number(val):>4}")
        lines.append(" ".join(h_tokens))

    lines.extend(["", res.format_sample_output(), "-" * 60])
    return "\n".join(lines)


# ============================================================================
# Matplotlib Visualization (Lazy Optional Import)
# ============================================================================


def plot_lrta_star_results(
    result: LRTAStarResult,
    *,
    graph: Optional[AdjacencyMap] = None,
    multi_trial: Optional[LRTAStarMultiTrialResult] = None,
    grid_result: Optional[LRTAStarGridResult] = None,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Generate a 4-panel Matplotlib diagnostic visualization for Question 51.

    Panels:
        1. Graph topology (or 2D grid obstacle map with learned H heatmap & path).
        2. Initial H(s) vs Final Learned H(s) bar comparison.
        3. Step-by-step H(S) value transitions during the episode.
        4. Multi-trial path cost & H-update convergence curve.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        f"Question 51: Learning Real-Time A* (LRTA*) "
        f"({format_state_label(result.start)} -> {format_state_label(result.goal)})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Environment (Grid Heatmap or Graph Topology)
    ax_env = axes[0, 0]
    if grid_result is not None:
        matrix = [
            [
                float("nan")
                if (r, c) in grid_result.obstacles
                else result.final_h.get((r, c), 0.0)
                for c in range(grid_result.cols)
            ]
            for r in range(grid_result.rows)
        ]
        im = ax_env.imshow(matrix, cmap="YlGnBu", origin="upper")
        fig.colorbar(im, ax=ax_env, fraction=0.046, pad=0.04, label="Learned H(r, c)")
        for r in range(grid_result.rows):
            for c in range(grid_result.cols):
                if (r, c) in grid_result.obstacles:
                    ax_env.add_patch(
                        plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#1e293b")
                    )
                    ax_env.text(c, r, "#", ha="center", va="center", color="white", fontweight="bold")
                else:
                    ax_env.text(
                        c,
                        r,
                        format_number(result.final_h.get((r, c), 0.0)),
                        ha="center",
                        va="center",
                        color="black",
                        fontsize=9,
                    )
        if len(result.path) > 1:
            xs = [coord[1] for coord in result.path]
            ys = [coord[0] for coord in result.path]
            ax_env.plot(xs, ys, color="#dc2626", linewidth=2.5, marker="o", markersize=5, label="Path")
        ax_env.set_title("Grid World Learned H(r,c) Heatmap & Path")
        ax_env.set_xticks(range(grid_result.cols))
        ax_env.set_yticks(range(grid_result.rows))
    else:
        nodes = sorted(result.final_h.keys(), key=state_sort_key)
        n_nodes = max(len(nodes), 1)
        coords: Dict[Any, Tuple[float, float]] = {
            node: (
                math.cos(2.0 * math.pi * idx / n_nodes + math.pi / 2.0),
                math.sin(2.0 * math.pi * idx / n_nodes + math.pi / 2.0),
            )
            for idx, node in enumerate(nodes)
        }
        adj = graph if graph is not None else DEFAULT_SIMPLE_GRAPH
        drawn: set[Tuple[str, str]] = set()
        for u, nbrs in adj.items():
            for v, cost in nbrs:
                k1, k2 = format_state_label(u), format_state_label(v)
                key = (min(k1, k2), max(k1, k2))
                if key not in drawn and u in coords and v in coords:
                    drawn.add(key)
                    x1, y1 = coords[u]
                    x2, y2 = coords[v]
                    ax_env.plot([x1, x2], [y1, y2], color="#cbd5e1", linewidth=1.8, zorder=1)
                    ax_env.text(
                        (x1 + x2) / 2.0,
                        (y1 + y2) / 2.0,
                        format_number(cost),
                        fontsize=8,
                        color="#475569",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
                    )
        for idx in range(len(result.path) - 1):
            u, v = result.path[idx], result.path[idx + 1]
            if u in coords and v in coords:
                ax_env.annotate(
                    "",
                    xy=coords[v],
                    xytext=coords[u],
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="#2563eb",
                        linewidth=2.0,
                        shrinkA=15,
                        shrinkB=15,
                        connectionstyle="arc3,rad=0.12",
                    ),
                    zorder=2,
                )
        for node, (x, y) in coords.items():
            face = "#16a34a" if node == result.start else ("#f59e0b" if node == result.goal else "#3b82f6")
            ax_env.scatter([x], [y], s=560, color=face, edgecolors="black", linewidths=1.2, zorder=3)
            label = f"{format_state_label(node)}\nH={format_number(result.final_h[node])}"
            ax_env.text(x, y, label, ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=4)
        ax_env.set_title("State Graph & Learned H(n) Trajectory")
        ax_env.set_xlim(-1.35, 1.35)
        ax_env.set_ylim(-1.35, 1.35)
        ax_env.axis("off")

    # Panel 2: Initial vs Learned H(s)
    ax_h = axes[0, 1]
    keys = sorted(result.final_h.keys(), key=state_sort_key)
    if len(keys) > 15:
        keys = [k for k in keys if abs(result.final_h[k] - result.initial_h.get(k, 0.0)) > 1e-12][:15]
        if not keys:
            keys = sorted(result.final_h.keys(), key=state_sort_key)[:15]
    x_pos = list(range(len(keys)))
    init_vals = [result.initial_h.get(k, 0.0) for k in keys]
    final_vals = [result.final_h.get(k, 0.0) for k in keys]
    width = 0.38
    ax_h.bar([x - width / 2 for x in x_pos], init_vals, width=width, color="#94a3b8", label="Initial H")
    ax_h.bar([x + width / 2 for x in x_pos], final_vals, width=width, color="#2563eb", label="Updated H")
    ax_h.set_xticks(x_pos)
    ax_h.set_xticklabels([format_state_label(k) for k in keys], rotation=30, ha="right", fontsize=8)
    ax_h.set_title("Online Heuristic Learning: Initial vs Final H(S)")
    ax_h.set_ylabel("Heuristic Estimate H(S)")
    ax_h.legend(fontsize=8.5)
    ax_h.grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 3: Step-by-Step H Mutations
    ax_step = axes[1, 0]
    if result.step_records:
        steps_x = [rec.step for rec in result.step_records]
        h_bef = [rec.h_before for rec in result.step_records]
        h_aft = [rec.h_after for rec in result.step_records]
        ax_step.plot(steps_x, h_bef, marker="o", linestyle="--", color="#64748b", label="H(S) Before")
        ax_step.plot(steps_x, h_aft, marker="s", linestyle="-", color="#dc2626", label="H(S) After Update")
        ax_step.set_title("Per-Step LRTA* Min-Lookahead Updates")
        ax_step.set_xlabel("Step")
        ax_step.set_ylabel("H(S)")
        ax_step.legend(fontsize=8.5)
        ax_step.grid(True, linestyle="--", alpha=0.4)
    else:
        ax_step.text(0.5, 0.5, "0 steps (Start == Goal)", ha="center", va="center")
        ax_step.axis("off")

    # Panel 4: Multi-Trial Convergence
    ax_conv = axes[1, 1]
    if multi_trial is not None and len(multi_trial.trials) > 0:
        t_nums = [t.trial for t in multi_trial.trials]
        t_costs = [t.total_cost for t in multi_trial.trials]
        t_updates = [t.h_updates_count for t in multi_trial.trials]
        ax_conv.plot(t_nums, t_costs, marker="o", color="#0f766e", linewidth=2.0, label="Trial Path Cost")
        ax_conv.plot(t_nums, t_updates, marker="^", linestyle="--", color="#d97706", linewidth=1.8, label="H Updates in Trial")
        if multi_trial.optimal_cost is not None:
            ax_conv.axhline(
                multi_trial.optimal_cost,
                color="#16a34a",
                linestyle=":",
                linewidth=1.5,
                label=f"Optimal Cost ({format_number(multi_trial.optimal_cost)})",
            )
        ax_conv.set_title("Multi-Trial Convergence as H Approaches h*")
        ax_conv.set_xlabel("Trial Number")
        ax_conv.set_ylabel("Cost / Update Count")
        ax_conv.set_xticks(t_nums)
        ax_conv.legend(fontsize=8.5)
        ax_conv.grid(True, linestyle="--", alpha=0.4)
    else:
        ax_conv.text(0.5, 0.5, "Run with --trials > 1 for convergence curve", ha="center", va="center")
        ax_conv.axis("off")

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
    """Return structured theoretical foundations for Question 51."""
    return "\n".join(
        [
            "==========================================================================",
            "THEORETICAL FOUNDATIONS: LEARNING REAL-TIME A* (LRTA*)",
            "==========================================================================",
            "1. Core LRTA* State Update Rule:",
            "   - Agent sits at state S and inspects all immediate neighbors S'.",
            "   - For each neighbor S', compute f(S') = Cost(S, S') + H[S'].",
            "   - Mutate H[S] in-place BEFORE moving: H[S] <- min_{S'} f(S').",
            "   - Physically move to best neighbor S'_best = argmin_{S'} f(S').",
            "",
            "2. Why LRTA* Never Gets Stuck in Infinite Loops:",
            "   - In a finite, safely explorable environment with strictly positive",
            "     edge costs (Cost(S, S') > 0), revisiting any cycle inside a local",
            "     minimum raises the lowest H value on the cycle ('filling the",
            "     depression') until H exceeds the escape path cost.",
            "   - When initial H is admissible (H(S) <= h*(S)), the min-backup",
            "     preserves admissibility, so H is bounded above by finite h*(S).",
            "",
            "3. Online Learning & Multi-Trial Convergence:",
            "   - Persisting the mutated H dictionary across episodes lets Trial 2+",
            "     avoid depressions discovered in Trial 1 and converge to h*.",
            "   - Complexity per step: O(N) where N is degree(S), with O(1) dict ops.",
            "==========================================================================",
        ]
    )


def get_viva_qa_reference() -> List[Dict[str, str]]:
    """Return university viva voce questions and model answers for Question 51."""
    return [
        {
            "question": "Why does LRTA* not get stuck in infinite loops like Greedy Best-First Search or Hill Climbing?",
            "answer": (
                "Memoryless greedy search evaluates static H(S') and oscillates forever inside "
                "local minima (depressions). LRTA* updates H(S) = min_{S'} (Cost(S, S') + H(S')) "
                "before moving. With positive edge costs and a finite safely explorable space, "
                "revisiting a trap strictly increases H values inside the depression ('filling "
                "the valley') until the cost inside exceeds the escape rim over to the goal."
            ),
        },
        {
            "question": "How does LRTA* learn heuristics online, and does it preserve admissibility?",
            "answer": (
                "LRTA* updates H(S) incrementally via 1-step Bellman lookahead during physical "
                "execution rather than precomputing distances offline. If initial H(n) <= h*(n) "
                "for all states, then by induction H_new(S) = min_{S'} (Cost(S, S') + H(S')) <= "
                "min_{S'} (Cost(S, S') + h*(S')) = h*(S), so admissibility is strictly preserved."
            ),
        },
        {
            "question": "What happens when LRTA* is executed multiple times on the same graph with a shared H table?",
            "answer": (
                "In early trials, the agent may explore dead ends or obstacle pockets while raising "
                "H values at depression states. Subsequent trials immediately read the elevated H "
                "values, bypass the traps, and converge to the optimal shortest path with zero "
                "further heuristic updates."
            ),
        },
        {
            "question": "What is the per-step time complexity of LRTA*?",
            "answer": (
                "O(N) per step, where N is the number of neighbors (branching factor) of the "
                "current state S, because the agent performs a single pass over adjacent neighbors "
                "with O(1) dictionary lookups and an O(1) in-place dictionary mutation H[S] = min_f."
            ),
        },
        {
            "question": "Under what condition could LRTA* still fail to reach the goal?",
            "answer": (
                "If the goal is unreachable from the start state (disconnected component), if the "
                "graph has irreversible one-way traps (not safely explorable), or if edge costs "
                "are zero/negative so H updates fail to strictly lift cycles out of depressions."
            ),
        },
    ]
