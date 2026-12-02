def strategy(state: dict) -> str:
    from typing import Dict, List, Tuple, Any
    import networkx as nx
    import numpy as np

    # ===== AGENT CONTROLLER =====
    # DO NOT directly call agent_ctrl methods unless you understand the library
    agent_ctrl = state["agent_controller"]  # Wrapper containing agent state and methods
    current_pos: int = state["curr_pos"]    # Current node ID where agent is located
    current_time: int = state["time"]       # Current game timestep
    team: str = agent_ctrl.team             # Team identifier ('red' or 'blue')
    red_payoff: float = state["payoff"]["red"]   # Red team accumulated score
    blue_payoff: float = state["payoff"]["blue"]  # Blue team accumulated score

    # Agent parameters
    speed: float = agent_ctrl.speed                    # Movement speed (max nodes per turn)
    tagging_radius: float = agent_ctrl.tagging_radius  # Distance to tag attackers

    # ===== RULE CONFIG =====
    rule_config = state["rule_config"]  # Read-only view of red_global, blue_global, environment
    # Opponent (red/attacker) parameters
    opp_capture_radius: float = rule_config["red_global"]["capture_radius"]  # flag capture range
    opp_sensing_radius: float = rule_config["red_global"]["sensing_radius"]  # red vision radius
    # Environment (stationary sensor network)
    stationary_radius: float = rule_config["environment"]["blue_stationary_sensor_radius"]
    stationary_positions: list = rule_config["environment"]["blue_static_sensor_positions"]

    # ===== INDIVIDUAL CACHE =====
    cache = agent_ctrl.cache  # Per-agent storage, not shared with teammates

    example_val = cache.get("example_key", None)    # get a value (returns default if missing)
    cache.set("example_key", example_val)            # set a value
    cache.update(example_a=0, example_b=1)           # set multiple values at once

    # ===== TEAM CACHE (SHARED) =====
    example_shared = agent_ctrl.get_team("example_key", 0)   # get a shared team value
    agent_ctrl.set_team("example_key", current_time)          # set a shared team value
    agent_ctrl.update_team(example_a=0, example_b="val")      # set multiple shared values at once

    # ===== SENSORS =====
    # All sensor data is read here once; variables are reused in map updates and decision logic below.
    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state["sensor"]  # All sensor data

    real_flags: List[int] = agent_ctrl.sensor_data(state, "flag")["real_flags"] if "flag" in sensors else []  # True flag locations
    fake_flags: List[int] = agent_ctrl.sensor_data(state, "flag")["fake_flags"] if "flag" in sensors else []  # Fake flag locations

    teammates_sensor: Dict[str, int] = agent_ctrl.sensor_data(state, "custom_team") if "custom_team" in sensors else {}  # Teammates only {name: node_id}

    nearby_enemies: Dict[str, int]   = agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"]   if "egocentric_agent" in sensors else {}  # Enemy agents within sensing radius
    nearby_teammates: Dict[str, int] = agent_ctrl.sensor_data(state, "egocentric_agent")["teammates"] if "egocentric_agent" in sensors else {}  # Teammates within sensing radius

    # Stationary sensors (towers) — pre-consolidated by game engine and pre-filtered by team
    # {"enemies": {name: node_id}, "teammates": {name: node_id}, "detections": [per-tower entries], "region": nodes covered by all towers combined, "table": full blue_tower_r450 visibility table}
    # Each per-tower entry: {"carrier": tower node_id, "region": nodes that tower covers, "enemies": {name: node_id}, "teammates": {name: node_id}, ...}
    stationary: Dict[str, Any] = agent_ctrl.sensor_data(state, "stationary") or {"enemies": {}, "teammates": {}, "detections": []}
    stationary_enemies: Dict[str, int] = stationary["enemies"]      # {name: node_id} of attackers seen by any stationary sensor
    stationary_detections: List[Dict[str, Any]] = stationary["detections"]  # raw per-tower entries

    # ----- Sensor coverage -----
    # A ranged sensor reports what it can cover as well as what it found, so there is
    # no separate "..._region" sensor: ask the sensor itself. Both calls return None
    # when the sensor is absent or has no range, hence the `or frozenset()`.
    agent_coverage = agent_ctrl.coverage(state, "egocentric_agent") or frozenset()  # Nodes where this agent would spot an attacker right now (line of sight, 250)
    tower_coverage = agent_ctrl.coverage(state, "stationary") or frozenset()        # Nodes watched by all towers combined (line of sight, 450 each)
    agent_coverage_from_first_flag = (agent_ctrl.coverage_from(state, "egocentric_agent", real_flags[0]) or frozenset()) if real_flags else frozenset()  # What this agent WOULD cover standing on another node — any node works
    unwatched_flags: List[int] = [f for f in real_flags if f not in tower_coverage]  # Real flags no tower can see

    # ===== AGENT MAP (SHARED) =====
    agent_map = agent_ctrl.map  # Team-shared map with positions and graph
    global_map_payload: Dict[str, Any] = agent_ctrl.sensor_data(state, "global_map")
    global_map_sensor: nx.Graph = global_map_payload["graph"]  # Full graph topology from sensor
    global_map_apsp = global_map_payload.get("apsp")

    # The graph is static — attach it once on the first turn and reuse every turn after.
    # agent_map is shared across teammates, so only the first agent to run pays this cost.
    if agent_map.graph is None:
        nodes_data: Dict[int, Dict[str, Any]] = {node_id: global_map_sensor.nodes[node_id] for node_id in global_map_sensor.nodes()}
        edges_data: Dict[int, Dict[str, Any]] = {}
        for idx, (u, v, data) in enumerate(global_map_sensor.edges(data=True)):
            edges_data[idx] = {"source": u, "target": v, **data}
        agent_map.attach_networkx_graph(
            nodes_data,
            edges_data,
            apsp_lookup=global_map_apsp if isinstance(global_map_apsp, dict) else None,
        )
    agent_map.update_time(current_time)  # Sync map time with game time for age tracking

    # Update own position in map (call this every turn to track your position)
    agent_map.update_agent_position(team, agent_ctrl.name, current_pos, current_time)

    # Update teammate positions from custom_team sensor
    agent_map.update_team_agents(team, teammates_sensor, current_time)

    # Update enemy positions from the egocentric_agent sensor and from the towers
    agent_map.update_team_agents(agent_ctrl.enemy_team, nearby_enemies, current_time)
    agent_map.update_team_agents(agent_ctrl.enemy_team, stationary_enemies, current_time)

    # How to get all positions of a team from agent map
    teammates_data: List[Tuple[str, int, int]] = agent_map.get_team_agents(team)            # [(name, pos, age)] of teammates


    target: int = current_pos  # Default action is to stay at current position
    dist = agent_map.shortest_path_length

    # Attackers come from the shared map, so a sighting by any teammate or tower counts; sightings
    # older than 3 ticks are dropped (the attacker has moved on, or was tagged out).
    attackers = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age == 0]
    one_attackers = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age == 1]
    two_attackers = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age == 2]


    u_graph : nx.Graph = agent_ctrl.get_team('undirected_graph', None)
    if u_graph is None:
        u_graph = agent_map.graph.to_undirected()
        agent_ctrl.set_team('undirected_graph', u_graph)
    
    # a modified adjacency matrix used for score propegation 
    adj_mask : np.ndarray = agent_ctrl.get_team('adj_mask', None)
    adj_matrix : np.ndarray = agent_ctrl.get_team('adj_matrix', None)
    if adj_mask is None:
        adj_matrix = nx.to_numpy_array(u_graph)
        adj_mask = np.where(adj_matrix==1, 0.0, np.inf)
        agent_ctrl.set_team('adj_mask', adj_mask)
        agent_ctrl.set_team('adj_matrix', adj_matrix)
    
    degree_vector : np.ndarray = agent_ctrl.get_team('degrees', None)
    if degree_vector is None:
        degrees = [(1 / nx.degree(u_graph, n)) for n in u_graph.nodes]
        degree_vector = np.array(degrees)
        degree_vector = np.c_[degree_vector]
        agent_ctrl.set_team('degrees', degree_vector)
        
    THREAT_WEIGHT = 1
    GUARD_WEIGHT = 2
    EPSILON = 1e-2
    SCORE_PROPAGATION_HORIZON = 10
    GROUPING_WEIGHT = 10
    BACKTRACKING_PENALTY = 10

    previous_node : int = cache.get("previous", None)
    current_enemy_scores = []
    guarding_scores = []
    grouping_scores = []
    
    teammate_neighbours = set()
    for teammate_loc in teammates_sensor.values():
        neighbourhood = set(u_graph.neighbors(teammate_loc))
        teammate_neighbours.union(neighbourhood)

    for node in u_graph.nodes:
        if attackers:
            closest_attacker = min(attackers, key=lambda x: min(dist(x,f) for f in real_flags))
            current_enemy_scores.append(dist(closest_attacker, node))
        else:
            current_enemy_scores.append(0)
            
        guarding_score = sum(1 / (dist(node,f)+EPSILON) for f in real_flags)
        guarding_scores.append(guarding_score)
        grouping_scores.append(1 if node in teammate_neighbours else 0)

    current_enemy_scores = np.array(current_enemy_scores)
    guarding_scores = np.array(guarding_scores)
    grouping_scores = np.array(grouping_scores)

    one_enemy_scores = np.zeros((u_graph.number_of_nodes(), 1))
    two_enemy_scores = np.zeros((u_graph.number_of_nodes(), 1))

    if len(one_attackers):
        for location in one_attackers:
            one_enemy_scores[location] = min(dist(location, f) for f in real_flags)
        one_enemy_scores = adj_matrix @ (degree_vector * one_enemy_scores)

    if len(two_attackers):
        for location in two_attackers:
            two_enemy_scores[location] = min(dist(location, f) for f in real_flags)
        for _ in range(2):
            two_enemy_scores = adj_matrix @ (degree_vector * two_enemy_scores)

    past_enemy_scores = (one_enemy_scores + two_enemy_scores).T[0]

    enemy_vec = current_enemy_scores + past_enemy_scores
    weight_vec = (THREAT_WEIGHT * enemy_vec) + (GUARD_WEIGHT * guarding_score) + (GROUPING_WEIGHT * grouping_scores)

    for _ in range(SCORE_PROPAGATION_HORIZON):
        pool = np.min(adj_mask + weight_vec.reshape(1, -1), axis=1)
        weight_vec += pool
    if previous_node is not None:
        weight_vec[previous_node] += BACKTRACKING_PENALTY
    neighbour_scores = [(n, float(weight_vec[n])) for n in nx.neighbors(u_graph, current_pos)]
    best_neighbour = min(neighbour_scores, key=lambda x : x[1])

    target , score = best_neighbour

    cache.set("previous", current_pos)

    # ===== OUTPUT =====
    state["action"] = target  # Required: set action for this turn
    return "moving" if target != current_pos else "holding position"  # Keep this a constant: an f-string is built on every call even when logging is off and will slow down mass eval


def map_strategy(agent_config):
    """
    Maps each agent to the defender strategy.

    Parameters:
        agent_config (dict): Configuration dictionary for all agents.

    Returns:
        dict: A dictionary mapping agent names to the defender strategy.
    """
    strategies = {}
    for name in agent_config.keys():
        strategies[name] = strategy
    return strategies
