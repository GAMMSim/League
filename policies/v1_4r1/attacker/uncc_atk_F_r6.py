def strategy(state: dict) -> str:
    from typing import Dict, List, Tuple, Any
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

    # # Update own position in map (call this every turn to track your position)
    # agent_map.update_agent_position(team, agent_ctrl.name, current_pos, current_time)

    # # Update enemy positions from sensor data (if you have visibility)
    # agent_map.update_team_agents(agent_ctrl.enemy_team, enemies, current_time)
    # # You can update your teammates similarly from the `teammates` dict resolved above

    # ===== UPDATE AGENT POSITIONS =====

    # Update current attacker position
    agent_map.update_agent_position(
        team, agent_ctrl.name, current_pos, current_time
    )

    # Update all visible teammates
    agent_map.update_team_agents(
        team, teammates, current_time
    )

    # Update observed defenders
    agent_map.update_team_agents(
        agent_ctrl.enemy_team, enemies, current_time
    )

    # How to get all positions of a team from agent map
    teammates_data: List[Tuple[str, int, int]] = agent_map.get_team_agents(team)            # [(name, pos, age)] of teammates


    # ===== ATTACKER FLAG KNOWLEDGE UPDATE =====

    # Retrieve previously stored team knowledge
    real_flags = set(agent_ctrl.get_team("real_flags", set()))
    fake_flags = set(agent_ctrl.get_team("fake_flags", set()))

    # Current observations
    candidate_set = set(candidates)
    detected_set = set(detected_flags)
    visible_set = set(flag_coverage)

    # Update real flag locations
    real_flags.update(detected_set & candidate_set)

    # Update fake flag locations
    new_fake_flags = (candidate_set & visible_set) - detected_set
    fake_flags.update(new_fake_flags)

    # Prevent overlap between real and fake sets
    fake_flags.difference_update(real_flags)

    # Store only real and fake flags in the team cache
    agent_ctrl.update_team(
        real_flags=real_flags,
        fake_flags=fake_flags
    )

    # Dynamically determine unknown flag locations
    unknown_flags = candidate_set - real_flags - fake_flags

    # Eligible flags for future planning
    eligible_flags = real_flags | unknown_flags


    # ===== PRECOMPUTE FLAG OBSERVATION AND CAPTURE NODES =====
    flag_observation_nodes = agent_ctrl.get_team("flag_observation_nodes", None)
    flag_capture_nodes = agent_ctrl.get_team("flag_capture_nodes", None)

    if flag_observation_nodes is None or flag_capture_nodes is None:

        flag_observation_nodes = {f: set() for f in candidates}
        flag_capture_nodes = {f: set() for f in candidates}

        # Compute LoS coverage once per graph node
        for node in global_map_sensor.nodes():

            visible_nodes = agent_ctrl.coverage_from(
                state, "egocentric_flag", node
            ) or frozenset()

            for flag_node in candidates:

                if flag_node in visible_nodes:

                    # LoS-based observation node
                    flag_observation_nodes[flag_node].add(node)

                    # LoS-based capture node
                    if agent_map.shortest_path_length(node, flag_node) <= capture_radius:
                        flag_capture_nodes[flag_node].add(node)

        # Store in shared attacker team cache
        agent_ctrl.update_team(
            flag_observation_nodes=flag_observation_nodes,
            flag_capture_nodes=flag_capture_nodes
        )


    # ===== ATTACKER TO FLAG ASSIGNMENT =====

    # Get all attacker positions from custom_team
    attacker_positions = dict(teammates)
    attacker_positions[agent_ctrl.name] = current_pos

    # Get eligible flags (real and unknown)
    eligible_flags = real_flags | unknown_flags

    # Shortest-path hop distance
    dist = agent_map.shortest_path_length

    # Assign attackers to eligible flags
    attacker_assignments = assign_attackers_to_flags(
        attacker_positions,
        eligible_flags,
        dist
    )

    # Store assignments in team cache
    agent_ctrl.set_team(
        "attacker_flag_assignments",
        attacker_assignments
    )

    # Get current attacker's assigned flag
    target_flag = attacker_assignments.get(
        agent_ctrl.name, None
    )


    # ===== SELECT NEAREST TARGET NODE =====

    # Get assigned flag for current attacker
    target_flag = attacker_assignments.get(agent_ctrl.name, None)

    target_node = None
    target_distance = float("inf")

    if target_flag is not None:

        # Real flag: select capture nodes
        if target_flag in real_flags:
            target_nodes = flag_capture_nodes.get(target_flag, set())

        # Unknown flag: select observation nodes
        elif target_flag in unknown_flags:
            target_nodes = flag_observation_nodes.get(target_flag, set())

        else:
            target_nodes = set()

        # Select node with minimum hop distance
        for node in target_nodes:

            hop_distance = dist(current_pos, node)

            if hop_distance < target_distance:
                target_distance = hop_distance
                target_node = node


    # ===== STORE ATTACKER TARGET NODE =====

    attacker_target_nodes = agent_ctrl.get_team(
        "attacker_target_nodes", {}
    )

    attacker_target_nodes[agent_ctrl.name] = target_node

    agent_ctrl.set_team(
        "attacker_target_nodes",
        attacker_target_nodes
    )


    # ===== DECISION LOGIC =====

    target = current_pos
    goal = target_node

    dist = agent_map.shortest_path_length

    # ===== DEFENDER OBSERVATIONS =====

    defenders = [
        pos
        for _, pos, age in agent_map.get_team_agents(
            agent_ctrl.enemy_team
        )
        if age <= 3
    ]

    reach = (
        opp_tagging_radius
        + rule_config["blue_global"]["speed"]
    )

    # ===== RECENT MOVEMENT HISTORY =====

    recent_nodes = list(cache.get("recent_nodes", []))

    # ===== ONE-HOP MOVEMENT =====

    if goal is not None and agent_map.graph is not None:

        options = list(agent_map.graph.neighbors(current_pos))

        # Safe neighboring nodes
        safe = [
            node for node in options
            if all(
                dist(node, defender) > reach
                for defender in defenders
            )
        ]

        current_distance = dist(current_pos, goal)

        # ===== CASE 1: PROGRESS TOWARD GOAL =====

        progressing = [
            node for node in safe
            if dist(node, goal) < current_distance
        ]

        if progressing:

            target = max(
                progressing,
                key=lambda node: (
                    agent_map.graph.degree(node),
                    -node
                )
            )

        # ===== CASE 2: DETOUR =====

        elif safe:

            # Prefer nodes not recently visited
            unvisited = [
                node for node in safe
                if node not in recent_nodes
            ]

            candidates = unvisited if unvisited else safe

            # Prefer higher-degree nodes, then closer nodes
            target = max(
                candidates,
                key=lambda node: (
                    agent_map.graph.degree(node),
                    -dist(node, goal),
                    -node
                )
            )

        # ===== CASE 3: NO SAFE NEIGHBOR =====

        else:
            target = current_pos


    # ===== UPDATE MOVEMENT HISTORY =====

    recent_nodes.append(current_pos)

    # Keep only the last 5 positions
    recent_nodes = recent_nodes[-5:]

    cache.set("recent_nodes", recent_nodes)


    # ===== VALIDATE ONE-HOP MOVEMENT =====

    if target != current_pos:

        if not agent_map.graph.has_edge(current_pos, target):

            print(
                f"Invalid movement: {current_pos} -> {target}"
            )

            target = current_pos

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





# ===== ATTACKER TO FLAG ASSIGNMENT =====
def assign_attackers_to_flags(attacker_positions, eligible_flags, dist):

    assignments = {}

    attackers = sorted(attacker_positions)
    flags = sorted(eligible_flags)

    if not attackers or not flags:
        return assignments

    # Build attacker-flag distance pairs
    distance_pairs = []

    for attacker in attackers:
        attacker_node = attacker_positions[attacker]

        for flag in flags:
            hop_distance = dist(attacker_node, flag)

            distance_pairs.append(
                (hop_distance, attacker, flag)
            )

    # Sort by nearest hop distance
    distance_pairs.sort()

    assigned_attackers = set()
    assigned_flags = set()

    # First: assign distinct flags
    for hop_distance, attacker, flag in distance_pairs:

        if attacker in assigned_attackers:
            continue

        if flag in assigned_flags:
            continue

        assignments[attacker] = flag

        assigned_attackers.add(attacker)
        assigned_flags.add(flag)

        if len(assigned_attackers) == min(len(attackers), len(flags)):
            break

    # Second: assign remaining attackers
    # Multiple attackers can now target the same flag
    for attacker in attackers:

        if attacker in assigned_attackers:
            continue

        attacker_node = attacker_positions[attacker]

        nearest_flag = min(
            flags,
            key=lambda f: (dist(attacker_node, f), f)
        )

        assignments[attacker] = nearest_flag

    return assignments