"""Unit tests for Missionaries and Cannibals using A* (Question 37).

Validates:
    1. Syllabus Sample Output exact match: "Optimal solution found in 11 trips."
    2. State-space representation, conservation of mass, and safety rules.
    3. The 5 canonical boat moves and valid transition generation.
    4. Custom heuristic design:
       - Relaxed Capacity: h(n) = (M_left + C_left) / 2
       - Ceiling Capacity: h(n) = ceil((M_left + C_left) / 2)
       - Relaxed Ferry Problem (Return-Aware)
       - Zero Heuristic (BFS / UCS equivalence)
    5. Mathematical proof verification of admissibility and consistency across all states.
    6. A* search discovering the optimal 11-trip solution path.
    7. Standard BFS baseline search and node expansion comparison.
    8. Edge cases (start at goal, custom initial states, unreachable goals).
    9. State-space structural analysis (32 total, 20 safe, 16 reachable).
    10. Theoretical foundations analysis and Viva Voce reference guide.
"""

from __future__ import annotations

import json
import unittest

from src.missionaries_cannibals_astar import (
    CANONICAL_MOVES,
    DEFAULT_BOAT_CAPACITY,
    DEFAULT_TOTAL_CANNIBALS,
    DEFAULT_TOTAL_MISSIONARIES,
    GOAL_STATE,
    INITIAL_STATE,
    SAMPLE_OUTPUT,
    AStarNode,
    BoatMove,
    BoatPosition,
    HeuristicType,
    MCState,
    MissionariesCannibalsResult,
    TransitionStep,
    a_star_search,
    breadth_first_search,
    compare_astar_and_bfs,
    compute_true_optimal_costs_to_goal,
    format_comparison_table,
    format_river_crossing_diagram,
    format_state_space_analysis,
    format_step_by_step_solution,
    get_theoretical_foundations,
    get_valid_transitions,
    get_viva_qa_reference,
    heuristic_relaxed_capacity,
    heuristic_relaxed_ceiling,
    heuristic_relaxed_ferry,
    heuristic_zero,
    is_valid_state,
    resolve_heuristic,
    verify_heuristic_admissibility_and_consistency,
)


class TestMissionariesCannibalsAStar(unittest.TestCase):
    """Test suite for Question 37: Missionaries & Cannibals using A* Search."""

    def test_syllabus_sample_exact_output(self) -> None:
        """Verify the exact syllabus sample output string."""
        self.assertEqual(SAMPLE_OUTPUT, "Optimal solution found in 11 trips.")

        result = a_star_search(INITIAL_STATE, GOAL_STATE)
        self.assertTrue(result.success)
        self.assertEqual(result.total_trips, 11)
        self.assertEqual(result.total_cost, 11)

    def test_initial_and_goal_state_properties(self) -> None:
        """Verify structural properties of INITIAL_STATE and GOAL_STATE."""
        # Initial State: (3, 3, 'Left')
        self.assertEqual(INITIAL_STATE.m_left, 3)
        self.assertEqual(INITIAL_STATE.c_left, 3)
        self.assertEqual(INITIAL_STATE.boat, BoatPosition.LEFT)
        self.assertEqual(INITIAL_STATE.m_right, 0)
        self.assertEqual(INITIAL_STATE.c_right, 0)
        self.assertEqual(INITIAL_STATE.total_left, 6)
        self.assertEqual(INITIAL_STATE.total_right, 0)
        self.assertTrue(INITIAL_STATE.is_safe)
        self.assertFalse(INITIAL_STATE.is_goal)
        self.assertEqual(INITIAL_STATE.to_tuple(), (3, 3, "Left"))

        # Goal State: (0, 0, 'Right')
        self.assertEqual(GOAL_STATE.m_left, 0)
        self.assertEqual(GOAL_STATE.c_left, 0)
        self.assertEqual(GOAL_STATE.boat, BoatPosition.RIGHT)
        self.assertEqual(GOAL_STATE.m_right, 3)
        self.assertEqual(GOAL_STATE.c_right, 3)
        self.assertEqual(GOAL_STATE.total_left, 0)
        self.assertEqual(GOAL_STATE.total_right, 6)
        self.assertTrue(GOAL_STATE.is_safe)
        self.assertTrue(GOAL_STATE.is_goal)
        self.assertEqual(GOAL_STATE.to_tuple(), (0, 0, "Right"))

    def test_state_hashing_and_equality(self) -> None:
        """Verify MCState object hashing, equality, and set inclusion."""
        s1 = MCState(3, 3, BoatPosition.LEFT)
        s2 = MCState(3, 3, "Left")
        s3 = MCState(3, 2, BoatPosition.LEFT)

        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertEqual(hash(s1), hash(s2))

        state_set = {s1}
        self.assertIn(s2, state_set)
        self.assertNotIn(s3, state_set)

    def test_state_ascii_and_dict_serialization(self) -> None:
        """Verify ASCII rendering and dictionary serialization."""
        rendered = INITIAL_STATE.render_ascii()
        self.assertIn("[MMM CCC]", rendered)
        self.assertIn("\\_B_/", rendered)

        d = INITIAL_STATE.to_dict()
        self.assertEqual(d["m_left"], 3)
        self.assertEqual(d["c_left"], 3)
        self.assertEqual(d["boat"], "Left")
        self.assertTrue(d["is_safe"])
        self.assertFalse(d["is_goal"])

    def test_safety_constraint_validation(self) -> None:
        """Verify is_valid_state correctly identifies safe and unsafe states."""
        # Safe states
        safe_pairs = [
            (3, 3), (3, 2), (3, 1), (3, 0),
            (2, 2),
            (1, 1),
            (0, 3), (0, 2), (0, 1), (0, 0),
        ]
        for m, c in safe_pairs:
            self.assertTrue(is_valid_state(m, c), f"State ({m}, {c}) should be safe.")

        # Unsafe states (Cannibals outnumber missionaries on Left)
        unsafe_left = [(1, 2), (1, 3), (2, 3)]
        for m, c in unsafe_left:
            self.assertFalse(is_valid_state(m, c), f"State ({m}, {c}) should be unsafe (Left).")

        # Unsafe states (Cannibals outnumber missionaries on Right: m_r = 3-m, c_r = 3-c)
        unsafe_right = [(2, 1), (2, 0)]  # (2, 1) -> Right has (1, 2); (2, 0) -> Right has (1, 3)
        for m, c in unsafe_right:
            self.assertFalse(is_valid_state(m, c), f"State ({m}, {c}) should be unsafe (Right).")

        # Out-of-bounds states
        out_of_bounds = [(-1, 0), (4, 3), (2, -1), (1, 4)]
        for m, c in out_of_bounds:
            self.assertFalse(is_valid_state(m, c), f"State ({m}, {c}) should be out of bounds.")

    def test_canonical_moves_definition(self) -> None:
        """Verify the 5 canonical boat moves defined by syllabus."""
        self.assertEqual(len(CANONICAL_MOVES), 5)
        labels = {move.label for move in CANONICAL_MOVES}
        self.assertEqual(labels, {"1M", "2M", "1C", "2C", "1M1C"})

        for move in CANONICAL_MOVES:
            self.assertIn(move.total_passengers, (1, 2))
            self.assertTrue(1 <= move.m + move.c <= DEFAULT_BOAT_CAPACITY)

    def test_valid_transitions_generation(self) -> None:
        """Verify get_valid_transitions generates only legal and safe successor states."""
        start_transitions = get_valid_transitions(INITIAL_STATE)
        # From (3, 3, Left):
        # 2C cross right -> (3, 1, Right) [Safe]
        # 1M1C cross right -> (2, 2, Right) [Safe]
        # 1C cross right -> (3, 2, Right) [Safe]
        # 2M cross right -> (1, 3, Right) [Unsafe on left!]
        # 1M cross right -> (2, 3, Right) [Unsafe on left!]
        result_states = {s.to_tuple() for _, s in start_transitions}
        self.assertIn((3, 1, "Right"), result_states)
        self.assertIn((2, 2, "Right"), result_states)
        self.assertIn((3, 2, "Right"), result_states)
        self.assertNotIn((1, 3, "Right"), result_states)
        self.assertNotIn((2, 3, "Right"), result_states)

        for _, next_s in start_transitions:
            self.assertEqual(next_s.boat, BoatPosition.RIGHT)
            self.assertTrue(next_s.is_safe)

    def test_custom_heuristic_values_and_goal(self) -> None:
        """Verify heuristic calculations at start and goal states."""
        # Goal state must evaluate to 0 for all heuristics
        self.assertEqual(heuristic_relaxed_capacity(GOAL_STATE), 0.0)
        self.assertEqual(heuristic_relaxed_ceiling(GOAL_STATE), 0.0)
        self.assertEqual(heuristic_relaxed_ferry(GOAL_STATE), 0.0)
        self.assertEqual(heuristic_zero(GOAL_STATE), 0.0)

        # Initial state heuristic values
        self.assertEqual(heuristic_relaxed_capacity(INITIAL_STATE), 3.0)  # (3+3)/2 = 3.0
        self.assertEqual(heuristic_relaxed_ceiling(INITIAL_STATE), 3.0)   # ceil((3+3)/2) = 3.0
        self.assertEqual(heuristic_relaxed_ferry(INITIAL_STATE), 9.0)     # 2*6 - 3 = 9.0

    def test_mathematical_admissibility_and_consistency(self) -> None:
        """Prove mathematically and empirically that heuristics never overestimate trips."""
        heuristics_to_test = [
            HeuristicType.RELAXED_CAPACITY,
            HeuristicType.CEILING_CAPACITY,
            HeuristicType.RELAXED_FERRY,
            HeuristicType.ZERO,
        ]

        for h_type in heuristics_to_test:
            report = verify_heuristic_admissibility_and_consistency(h_type)
            self.assertTrue(
                report.is_globally_admissible,
                f"Heuristic {h_type} violated admissibility: {report.violations}",
            )
            self.assertTrue(
                report.is_globally_consistent,
                f"Heuristic {h_type} violated consistency: {report.violations}",
            )
            self.assertEqual(report.total_states_checked, 16)
            self.assertEqual(len(report.violations), 0)

    def test_astar_search_optimal_path(self) -> None:
        """Verify A* search finds the optimal 11-trip solution path."""
        result = a_star_search(INITIAL_STATE, GOAL_STATE, HeuristicType.RELAXED_CAPACITY)

        self.assertTrue(result.success)
        self.assertEqual(result.total_trips, 11)
        self.assertEqual(result.total_cost, 11)
        self.assertEqual(len(result.path), 12)  # 1 initial + 11 transitions
        self.assertEqual(len(result.transitions), 11)

        self.assertEqual(result.path[0], INITIAL_STATE)
        self.assertEqual(result.path[-1], GOAL_STATE)

        # Verify every transition along the path is strictly valid and safe
        for step in result.transitions:
            self.assertTrue(step.from_state.is_safe)
            self.assertTrue(step.to_state.is_safe)
            self.assertNotEqual(step.from_state.boat, step.to_state.boat)
            self.assertIn(step.move, CANONICAL_MOVES)

    def test_astar_search_with_all_heuristics(self) -> None:
        """Verify A* search achieves the optimal 11 trips across all supported heuristics."""
        for h_type in [
            HeuristicType.RELAXED_CAPACITY,
            HeuristicType.CEILING_CAPACITY,
            HeuristicType.RELAXED_FERRY,
            HeuristicType.ZERO,
        ]:
            res = a_star_search(INITIAL_STATE, GOAL_STATE, heuristic=h_type)
            self.assertTrue(res.success)
            self.assertEqual(res.total_trips, 11)
            self.assertEqual(res.total_cost, 11)

    def test_bfs_search_baseline(self) -> None:
        """Verify standard Breadth-First Search finds the optimal 11-trip solution."""
        bfs_res = breadth_first_search(INITIAL_STATE, GOAL_STATE)

        self.assertTrue(bfs_res.success)
        self.assertEqual(bfs_res.total_trips, 11)
        self.assertEqual(bfs_res.total_cost, 11)
        self.assertEqual(len(bfs_res.path), 12)
        self.assertEqual(bfs_res.nodes_expanded, 15)

    def test_compare_astar_and_bfs_expansions(self) -> None:
        """Verify node expansion comparison between A* and standard BFS."""
        comparison = compare_astar_and_bfs(INITIAL_STATE, GOAL_STATE)

        bfs_res = comparison["BFS (Uninformed)"]
        astar_res = comparison["A* (Relaxed Capacity: (M+C)/2)"]
        astar_ferry = comparison["A* (Relaxed Ferry: Return-Aware)"]

        # All discover optimal 11 trips
        self.assertEqual(bfs_res.total_trips, 11)
        self.assertEqual(astar_res.total_trips, 11)
        self.assertEqual(astar_ferry.total_trips, 11)

        # A* expands fewer or equal nodes compared to BFS
        self.assertLessEqual(astar_res.nodes_expanded, bfs_res.nodes_expanded)
        self.assertLessEqual(astar_ferry.nodes_expanded, astar_res.nodes_expanded)
        self.assertEqual(astar_ferry.nodes_expanded, 13)
        self.assertEqual(bfs_res.nodes_expanded, 15)

    def test_start_already_at_goal_edge_case(self) -> None:
        """Verify behavior when initial state is already the goal state."""
        res = a_star_search(GOAL_STATE, GOAL_STATE)
        self.assertTrue(res.success)
        self.assertEqual(res.total_trips, 0)
        self.assertEqual(res.total_cost, 0)
        self.assertEqual(len(res.path), 1)
        self.assertEqual(len(res.transitions), 0)

    def test_unreachable_goal_edge_case(self) -> None:
        """Verify behavior when goal is impossible or disconnected."""
        # Unsafe state as goal: 1M, 2C on Left
        impossible_goal = MCState(1, 2, BoatPosition.RIGHT)
        res = a_star_search(INITIAL_STATE, impossible_goal)
        self.assertFalse(res.success)
        self.assertEqual(res.total_trips, 0)

    def test_priority_queue_node_ordering(self) -> None:
        """Verify AStarNode comparison and tie-breaking logic."""
        n1 = AStarNode(state=INITIAL_STATE, g_cost=2, h_cost=3.0, f_cost=5.0, tie_breaker=1)
        n2 = AStarNode(state=INITIAL_STATE, g_cost=1, h_cost=5.0, f_cost=6.0, tie_breaker=2)
        n3 = AStarNode(state=INITIAL_STATE, g_cost=3, h_cost=2.0, f_cost=5.0, tie_breaker=3)

        # n1 vs n2: n1 has smaller f_cost
        self.assertLess(n1, n2)

        # n1 vs n3: identical f_cost (5.0), but n3 has higher g_cost (3 > 2), so n3 < n1
        self.assertLess(n3, n1)

    def test_state_space_structural_analysis(self) -> None:
        """Verify exact counts of combinatorial, safe, and reachable states."""
        true_costs = compute_true_optimal_costs_to_goal()
        self.assertEqual(len(true_costs), 16)

        text = format_state_space_analysis()
        self.assertIn("32 states", text)
        self.assertIn("20 states are safe", text)
        self.assertIn("16 safe states are reachable", text)
        self.assertIn("11 trips", text)

    def test_theoretical_foundations_and_viva_reference(self) -> None:
        """Verify existence and completeness of Viva Voce guide and theoretical foundations."""
        theory = get_theoretical_foundations()
        self.assertIn("Relaxed Problem", theory)
        self.assertIn("Admissibility", theory)
        self.assertIn("Consistency", theory)
        self.assertIn("Triangle Inequality", theory)

        qa_list = get_viva_qa_reference()
        self.assertGreaterEqual(len(qa_list), 5)
        for qa in qa_list:
            self.assertIn("question", qa)
            self.assertIn("answer", qa)
            self.assertGreater(len(qa["answer"]), 20)

    def test_formatting_utilities(self) -> None:
        """Verify human-readable formatters execute without error."""
        res = a_star_search()
        step_trace = format_step_by_step_solution(res)
        self.assertIn("Optimal solution found", step_trace)
        self.assertIn("Step 1:", step_trace)
        self.assertIn("Step 11:", step_trace)

        diagram = format_river_crossing_diagram(res)
        self.assertIn("RIVER-CROSSING VISUAL PROGRESSION", diagram)
        self.assertIn("Start :", diagram)
        self.assertIn("Trip 11", diagram)

        comp = compare_astar_and_bfs()
        table = format_comparison_table(comp)
        self.assertIn("BFS (Uninformed)", table)
        self.assertIn("Relaxed Capacity", table)

    def test_json_serialization(self) -> None:
        """Verify JSON serialization produces valid schema."""
        res = a_star_search()
        data = res.to_dict()
        json_str = json.dumps(data)
        loaded = json.loads(json_str)

        self.assertTrue(loaded["success"])
        self.assertEqual(loaded["total_trips"], 11)
        self.assertEqual(len(loaded["path"]), 12)
        self.assertEqual(len(loaded["transitions"]), 11)


if __name__ == "__main__":
    unittest.main()
