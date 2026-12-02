import itertools
import random
import networkx as nx
from typing import Dict, List, Tuple, Any

# ---------- Phase 4: Synthesis & Cost Functions ----------

def evaluate_visibility_risk(pos: int, rule_config: dict, vis_graph: dict) -> float:
    """Penalizes moving into the line-of-sight of stationary sensors."""
    stat_positions = rule_config["environment"]["blue_static_sensor_positions"]
    # If the node has no visibility data, assume safe (or use a default)
    visible_from_pos = vis_graph.get(pos, frozenset())
    
    risk = 0.0
    for s_pos in stat_positions:
        if s_pos in visible_from_pos:
            risk += 1.0  # High static penalty for being in the occlusion shadow
    return risk

def subgame_stage_cost(att_positions: List[int], def_positions: List[int], flags: List[int], lookup: Dict[int, Dict[int, float]], rule_config: dict, vis_graph: dict, w_goal: float = 1.0, w_risk: float = 5.0, epsilon: float = 1e-3) -> float:
    """J_total = w1 * J_local_evasion + w2 * J_global_objective"""
    total_cost = 0.0
    for pos in att_positions:
        # J_global_objective: Move toward the nearest known/candidate flag
        dist_to_flag = min((lookup[pos][f] for f in flags)) if flags else 0.0
        
        # J_local_evasion: Evade known defenders in this subgame
        evasion_penalty = sum(1.0 / (lookup[pos][d] + epsilon) for d in def_positions) if def_positions else 0.0
        
        # V1.3 Occlusion Penalty
        visibility_risk = evaluate_visibility_risk(pos, rule_config, vis_graph)
        
        total_cost += (w_goal * dist_to_flag) + (w_risk * evasion_penalty) + visibility_risk
        
    return total_cost

# ---------- Phase 3: The 2v2 Minimax Solver ----------

def minimax_2v2(att_positions: List[int], def_positions: List[int], flags: List[int], graph: nx.Graph, lookup: Dict[int, Dict[int, float]], rule_config: dict, vis_graph: dict, depth: int, is_attacker_turn: bool, beta: float = 1.0) -> float:
    """Strictly solves a subgame of max 2 attackers vs max 2 defenders."""
    if depth == 0:
        return subgame_stage_cost(att_positions, def_positions, flags, lookup, rule_config, vis_graph)

    if is_attacker_turn:
        best_value = float('inf')
        attacker_options = [list(graph.neighbors(a_pos)) + [a_pos] for a_pos in att_positions]

        for next_attackers_tuple in itertools.product(*attacker_options):
            next_attackers = list(next_attackers_tuple)
            stage = subgame_stage_cost(next_attackers, def_positions, flags, lookup, rule_config, vis_graph)
            future = minimax_2v2(next_attackers, def_positions, flags, graph, lookup, rule_config, vis_graph, depth, False, beta)
            total = stage + beta * future
            if total < best_value:
                best_value = total
        return best_value

    else:
        worst_value = float('-inf')
        defender_options = [list(graph.neighbors(d_pos)) + [d_pos] for d_pos in def_positions]

        if not defender_options:
            return minimax_2v2(att_positions, [], flags, graph, lookup, rule_config, vis_graph, depth - 1, True, beta)

        for next_defs_tuple in itertools.product(*defender_options):
            next_defs = list(next_defs_tuple)
            value = minimax_2v2(att_positions, next_defs, flags, graph, lookup, rule_config, vis_graph, depth - 1, True, beta)
            if value > worst_value:
                worst_value = value
        return worst_value

# ---------- Phase 1 & 2: Assignment Logic ----------

def form_intra_team_pairs(agents: List[Tuple[str, int]], lookup: Dict[int, Dict[int, float]]) -> List[List[Tuple[str, int]]]:
    """Phase 1: Minimum weight matching to form disjoint 2-agent teams."""
    if len(agents) < 2:
        return [agents]
    
    G_intra = nx.Graph()
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            dist = lookup[agents[i][1]][agents[j][1]]
            G_intra.add_edge(agents[i], agents[j], weight=-dist) # Negative for max_weight_matching
            
    matching = nx.max_weight_matching(G_intra, maxcardinality=True)
    pairs = [list(pair) for pair in matching]
    
    # Handle odd agent out
    matched_agents = {agent for pair in matching for agent in pair}
    unmatched = [a for a in agents if a not in matched_agents]
    if unmatched:
        pairs.append([unmatched[0]])
        
    return pairs

def match_inter_team_subgames(att_pairs: List[List[Tuple[str, int]]], def_positions: List[int], lookup: Dict[int, Dict[int, float]]) -> Dict[int, List[int]]:
    """Phase 2: Greedy bipartite matching between Attacker Pairs and Defender Pairs."""
    subgames = {i: [] for i in range(len(att_pairs))} # att_pair_index -> list of def_positions
    if not def_positions:
        return subgames
        
    unassigned_defs = def_positions.copy()
    
    # Group defenders heuristically based on proximity to attacker pairs
    for i, a_pair in enumerate(att_pairs):
        if not unassigned_defs: break
        
        a_centroid = a_pair[0][1] # Just use the first agent's pos as reference
        # Sort defenders by distance to this attacker pair
        unassigned_defs.sort(key=lambda d: lookup[a_centroid][d])
        
        # Assign up to 2 closest defenders to this subgame
        subgames[i].append(unassigned_defs.pop(0))
        if unassigned_defs:
            subgames[i].append(unassigned_defs.pop(0))
            
    return subgames

# ---------- Main Strategy ----------

def strategy(state: dict) -> str:
    agent_ctrl = state["agent_controller"]
    current_pos: int = state["curr_pos"]
    current_time: int = state["time"]
    team: str = agent_ctrl.team
    enemy_team: str = agent_ctrl.enemy_team
    rule_config = state["rule_config"]

    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state.get("sensor", {})
    vis_graph = agent_ctrl.sensor_data(state, "egocentric_flag").get("table", {}) if "egocentric_flag" in sensors else {}

    # Extract flags (Phase 4 Global Objective Setup)
    raw_candidates = agent_ctrl.sensor_data(state, "candidate_flag").get("candidate_flags", []) if "candidate_flag" in sensors else []
    detected_flags = agent_ctrl.sensor_data(state, "egocentric_flag").get("detected_flags", []) if "egocentric_flag" in sensors else []
    
    shared_candidates = agent_ctrl.get_team("candidate_flags", set())
    if raw_candidates: shared_candidates.update(raw_candidates)
    if detected_flags: shared_candidates = set(detected_flags) # Swarm phase trigger
    agent_ctrl.set_team("candidate_flags", shared_candidates)
    flags_for_planning = list(shared_candidates)

    # Agent Map Initialization
    agent_map = agent_ctrl.map
    if agent_map.graph is None and "global_map" in sensors:
        global_map_payload = agent_ctrl.sensor_data(state, "global_map")
        global_map_sensor = global_map_payload["graph"]
        agent_map.attach_networkx_graph(
            {node_id: global_map_sensor.nodes[node_id] for node_id in global_map_sensor.nodes()},
            {idx: {"source": u, "target": v, **data} for idx, (u, v, data) in enumerate(global_map_sensor.edges(data=True))},
            apsp_lookup=global_map_payload.get("apsp")
        )

    agent_map.update_time(current_time)
    agent_map.update_agent_position(team, agent_ctrl.name, current_pos, current_time)

    agent_sensor = agent_ctrl.sensor_data(state, "agent") if "agent" in sensors else {}
    if "enemies" in agent_sensor:
        agent_map.update_team_agents(enemy_team, agent_sensor["enemies"], current_time)
    if "teammates" in agent_sensor:
        agent_map.update_team_agents(team, agent_sensor["teammates"], current_time)

    if not agent_map.apsp_lookup:
        agent_map.apsp_lookup = dict(nx.all_pairs_shortest_path_length(agent_map.graph))
    lookup = agent_map.apsp_lookup

    # ===== JOINT PLANNING (Delegated to First Agent per Tick) =====
    last_plan_time = agent_ctrl.get_team("last_plan_time", -1)
    
    if last_plan_time < current_time:
        teammates_data = agent_map.get_team_agents(team)
        teammates_data.sort(key=lambda x: x[0])
        att_agents = [(data[0], data[1]) for data in teammates_data] # (name, pos)
        
        known_defenders = agent_map.get_team_agents(enemy_team)
        def_positions = list({pos for _, pos, _ in known_defenders})

        # --- Phase 1 & 2 Execution ---
        att_pairs = form_intra_team_pairs(att_agents, lookup)
        subgame_matches = match_inter_team_subgames(att_pairs, def_positions, lookup)
        
        joint_plan_dict = {}

        # --- Phase 3 & 4 Execution ---
        for i, a_pair in enumerate(att_pairs):
            a_names = [a[0] for a in a_pair]
            a_positions = [a[1] for a in a_pair]
            d_positions = subgame_matches.get(i, [])
            
            best_subgame_action = a_positions
            
            if flags_for_planning and agent_map.graph is not None:
                best_score = float('inf')
                attacker_options = [list(agent_map.graph.neighbors(a)) + [a] for a in a_positions]

                for next_attackers_tuple in itertools.product(*attacker_options):
                    next_attackers = list(next_attackers_tuple)
                    stage_cost = subgame_stage_cost(next_attackers, d_positions, flags_for_planning, lookup, rule_config, vis_graph)
                    future_cost = minimax_2v2(next_attackers, d_positions, flags_for_planning, agent_map.graph, lookup, rule_config, vis_graph, depth=1, is_attacker_turn=False, beta=0.9)
                    
                    total = stage_cost + 0.9 * future_cost
                    if total < best_score:
                        best_score = total
                        best_subgame_action = next_attackers

            # Map optimized actions back to the specific agents in this 2v2 subgame
            for name, target_pos in zip(a_names, best_subgame_action):
                joint_plan_dict[name] = target_pos

        agent_ctrl.set_team("joint_actions", joint_plan_dict)
        agent_ctrl.set_team("last_plan_time", current_time)

    # ===== RETRIEVE AND EXECUTE =====
    current_plan = agent_ctrl.get_team("joint_actions", {})
    target = current_plan.get(agent_ctrl.name, current_pos)
    
    # Fallback to random walk if completely blind
    if target == current_pos and not flags_for_planning and agent_map.graph is not None:
        neighbors = list(agent_map.graph.neighbors(current_pos))
        if neighbors: target = random.choice(neighbors)

    state["action"] = target
    return "executing 2v2 minmax" if target != current_pos else "holding"

def map_strategy(agent_config):
    return {name: strategy for name in agent_config.keys()}