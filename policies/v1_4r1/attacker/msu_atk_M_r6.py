def strategy(state: dict) -> str:
    from typing import Dict, List, Tuple, Any
    import networkx as nx
    import numpy as np
    import networkx as nx

    # ===== AGENT CONTROLLER =====
    # DO NOT directly call agent_ctrl methods unless you understand the library
    agent_ctrl = state["agent_controller"]  # Wrapper containing agent state and methods
    current_pos: int = state["curr_pos"]    # Current node ID where agent is located
    current_time: int = state["time"]       # Current game timestep
    team: str = agent_ctrl.team             # Team identifier ('red' or 'blue')
    red_payoff: float = state["payoff"]["red"]   # Red team accumulated score
    blue_payoff: float = state["payoff"]["blue"]  # Blue team accumulated score

    # Agent parameters
    speed: float = agent_ctrl.speed                  # Movement speed (max nodes per turn)
    capture_radius: float = agent_ctrl.capture_radius  # Distance to capture flags

    # ===== RULE CONFIG =====
    rule_config = state["rule_config"]  # Read-only view of red_global, blue_global, environment
    # Opponent (blue/defender) parameters
    opp_tagging_radius: float = rule_config["blue_global"]["tagging_radius"]  # tagging interaction range
    opp_sensing_radius: float = rule_config["blue_global"]["sensing_radius"]  # blue vision radius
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

    candidates: List[int] = agent_ctrl.sensor_data(state, "candidate_flag")["candidate_flags"] if "candidate_flag" in sensors else []  # Possible flag locations

    # Defender visibility depends on the rule version. Up to v1.3 red carried the
    # whole-map "agent" sensor and saw every defender every tick; from v1.4 red
    # only sees defenders that are in line of sight, through "egocentric_agent"
    # (exactly how blue has always sensed red). Teammates stay whole-map either
    # way -- via "agent" before, via "custom_team" now. Reading both keeps this
    # example working under either rule file.
    if "agent" in sensors:  # v1.3 and earlier: omniscient
        enemies: Dict[str, int]   = agent_ctrl.sensor_data(state, "agent")["enemies"]    # Enemy agents in game {name: node_id}
        teammates: Dict[str, int] = agent_ctrl.sensor_data(state, "agent")["teammates"]  # Teammate agents in game {name: node_id}
    else:                   # v1.4+: occlusion-limited enemies, whole-map teammates
        enemies    = agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"] if "egocentric_agent" in sensors else {}  # Defenders currently in line of sight {name: node_id}
        teammates  = agent_ctrl.sensor_data(state, "custom_team") if "custom_team" in sensors else {}                       # Teammate agents in game {name: node_id}

    detected_flags: List[int] = agent_ctrl.sensor_data(state, "egocentric_flag")["detected_flags"] if "egocentric_flag" in sensors else []  # Real flags within range; flags visible to agent
    flag_count: int           = agent_ctrl.sensor_data(state, "egocentric_flag").get("flag_count", len(detected_flags)) if "egocentric_flag" in sensors else 0   # Number of detected flags (region-sensor payloads don't carry this key; derive it)

    # ----- Sensor coverage -----
    # A ranged sensor reports what it can cover as well as what it found, so there is
    # no separate "..._region" sensor: ask the sensor itself. Both calls return None
    # when the sensor is absent or has no range (e.g. v1.3, where red has no
    # "egocentric_agent"), hence the `or frozenset()`.
    agent_coverage = agent_ctrl.coverage(state, "egocentric_agent") or frozenset()  # Nodes where this agent would spot a defender right now (line of sight, 400)
    flag_coverage  = agent_ctrl.coverage(state, "egocentric_flag")  or frozenset()  # Nodes where this agent would detect a real flag right now (line of sight, 400)
    flag_coverage_from_first_candidate = (agent_ctrl.coverage_from(state, "egocentric_flag", candidates[0]) or frozenset()) if candidates else frozenset()  # What the flag sensor WOULD cover standing on another node — any node works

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

    # Update enemy positions from sensor data (if you have visibility)
    agent_map.update_team_agents(agent_ctrl.enemy_team, enemies, current_time)
    # You can update your teammates similarly from the `teammates` dict resolved above

    # How to get all positions of a team from agent map
    teammates_data: List[Tuple[str, int, int]] = agent_map.get_team_agents(team)            # [(name, pos, age)] of teammates

    # store data
    dist = agent_map.shortest_path_length
    real_known: set = agent_ctrl.get_team("real_flags") or set()
    checked: set    = agent_ctrl.get_team("checked_candidates") or set()
    
    real_known.update(detected_flags)
    checked.update(c for c in candidates if c in flag_coverage)
    agent_ctrl.update_team(real_flags=real_known, checked_candidates=checked)
    unchecked = set(candidates).difference(checked)

    u_graph : nx.Graph = agent_ctrl.get_team('undirected_graph', None)
    if u_graph is None:
        u_graph = agent_map.graph.to_undirected()
        agent_ctrl.set_team('undirected_graph', u_graph)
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
    previous_node : int = cache.get("previous", None)

    # params
    EPSILON = 1e-2 # division by zero protection
    GOAL_WEIGHT = 2 # weigh associated with moving twoards a flag and exploration
    RISK_WEIGHT = 4 # weight associated with avoiding tagging
    GROUPING_WEIGHT = 1
    SCORE_PROPAGATION_HORIZON = 10
    BACKTRACKING_PENALTY = 0.5

    # state info 
    target: int = current_pos
    # Sightings older than 3 ticks are dropped (the defender has moved on, or was tagged out).
    defenders = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age ==0]
    one_def = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age == 1]
    two_def = [pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team) if age == 2]
    graph_nodes = list(u_graph.nodes)
    reach = opp_tagging_radius + rule_config["blue_global"]["speed"] 
    # ===== DECISION LOGIC =====
    # Search the candidate flags as a team, capture the real ones, and keep out of defenders' reach.
    target: int = current_pos  # Default action is to stay at current position
    teammate_neighbours = set()
    for teammate_loc in teammates.values():
        neighbourhood = set(u_graph.neighbors(teammate_loc))
        teammate_neighbours.union(neighbourhood)
    
    candidate_scores = [] # score for investigating an unconfirmed candidate
    target_scores = [] # score for targeting a possbile target
    risk_scores = [] # score for risk of node ie closeness to defense
    grouping_scores = []
    one_def_scores, two_def_scores = [], []

    for node in graph_nodes:
        if len(unchecked):
            min_cand_distance = min(dist(node,f) for f in unchecked)
        else:
            min_cand_distance = 0

        if len(real_known):
            min_target_distance = min(dist(node,f) for f in real_known)
        else:
            min_target_distance = 0
        risk = sum(1 / (dist(node,d)+EPSILON) for d in defenders)

        if len(one_def):
            one_def_score = sum(1 / (dist(node,d)+EPSILON) for d in one_def)
        else:
            one_def_score = 0

        if len(two_def):
            two_def_score = sum(1 / (dist(node,d)+EPSILON) for d in two_def)
        else:
            two_def_score = 0

        grouping_scores.append(1 if node in teammate_neighbours else 0)
        candidate_scores.append(min_cand_distance)
        target_scores.append(min_target_distance)
        risk_scores.append(risk)
        one_def_scores.append(one_def_score)
        two_def_scores.append(two_def_score)


    candidate_scores = np.array(candidate_scores)
    target_scores = np.array(target_scores)
    risk_scores = np.array(risk_scores)
    grouping_scores = np.array(grouping_scores)

    one_def_scores = np.array(one_def_scores)
    two_def_scores = np.array(two_def_scores)

    if np.sum(one_def_scores) != 0:
        one_def_scores = adj_matrix @ (degree_vector * one_def_scores)  

    if np.sum(two_def_scores) != 0:
        for _ in range(2):
            two_def_scores = adj_matrix @ (degree_vector * two_def_scores)

    risk_scores = risk_scores + (one_def_scores + two_def_scores).T[0]

    cand_frac = len(unchecked) / len(candidates)
    target_frac = len(real_known) / len(candidates)

    goal_weight_vector = GOAL_WEIGHT * ((cand_frac * candidate_scores) + (target_frac * target_scores))
    risk_weight_vector = RISK_WEIGHT * risk_scores
    grouping_weight_vector = GROUPING_WEIGHT * grouping_scores

    weighted_scores = goal_weight_vector + risk_weight_vector + grouping_weight_vector

    for _ in range(SCORE_PROPAGATION_HORIZON):
        pool = np.min(adj_mask + weighted_scores.reshape(1,-1), axis=1)
        weighted_scores += pool
    
    if previous_node is not None:
        weighted_scores[previous_node] += BACKTRACKING_PENALTY

    neighbour_scores = [(n, float(weighted_scores[n])) for n in nx.neighbors(u_graph, current_pos)]
    best_neighbour = min(neighbour_scores, key=lambda x : x[1])
    target , score = best_neighbour
    cache.set("previous", current_pos)

    # ===== OUTPUT =====
    state["action"] = target  # Required: set action for this turn
    return "moving" if target != current_pos else "holding position"  # Keep this a constant: an f-string is built on every call even when logging is off and will slow down mass eval


def map_strategy(agent_config):
    """
    Maps each agent to the attacker strategy.

    Parameters:
        agent_config (dict): Configuration dictionary for all agents.

    Returns:
        dict: A dictionary mapping agent names to the attacker strategy.
    """
    strategies = {}
    for name in agent_config.keys():
        strategies[name] = strategy
    return strategies
