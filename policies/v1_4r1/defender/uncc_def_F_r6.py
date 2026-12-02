def strategy(state: dict) -> str:
    from typing import Dict, List, Tuple, Any
    import networkx as nx

    # ===== CONFIGURABLE POLICY PARAMETERS =====
    MAX_BOUNDARY_NODES = 5
    MAX_BOUNDARY_HOPS = 2
    MAX_PURSUIT_TICKS = 30
    PURSUIT_COOLDOWN_TICKS = 0
    DEBUG = False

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




    # ===== ALL FLAG CAPTURE, SENSING AND BOUNDARY REGIONS =====

    # Combine real and fake flags
    all_flags = list(set(real_flags) | set(fake_flags))

    # Retrieve previously computed data from team cache
    enemy_C_f_dictionary = agent_ctrl.get_team("enemy_flag_capture_regions", None)
    enemy_S_f_dictionary = agent_ctrl.get_team("enemy_flag_sensing_regions", None)
    enemy_B_f_sense_dictionary = agent_ctrl.get_team("enemy_flag_sensing_inner_boundaries", None)

    # Compute the enemy sensing region only if data has not been cached
    if all_flags and (
        enemy_C_f_dictionary is None
        or enemy_S_f_dictionary is None
        or enemy_B_f_sense_dictionary is None
        or set(enemy_C_f_dictionary.keys()) != set(all_flags)
        or set(enemy_S_f_dictionary.keys()) != set(all_flags)
        or set(enemy_B_f_sense_dictionary.keys()) != set(all_flags)
    ):

        enemy_C_f_dictionary = {}
        enemy_S_f_dictionary = {}
        enemy_B_f_sense_dictionary = {}

        for flag_node in all_flags:

            # 1. Capture region (k-hop distance)
            C_f = _k_hop_neighbors(
                global_map_sensor,
                flag_node,
                int(opp_capture_radius)
            )

            # 2. Sensing region (Euclidean distance)
            S_f = _get_nodes_in_range(
                [flag_node],
                opp_sensing_radius,
                global_map_sensor
            )

            # 3. Inner sensing boundary
            B_f_sense = _get_node_at_boundary(
                S_f,
                global_map_sensor
            )

            # Store results flag-wise
            enemy_C_f_dictionary[flag_node] = C_f
            enemy_S_f_dictionary[flag_node] = S_f
            enemy_B_f_sense_dictionary[flag_node] = B_f_sense

        # Store all three dictionaries in shared team cache
        agent_ctrl.update_team(
            enemy_flag_capture_regions=enemy_C_f_dictionary,
            enemy_flag_sensing_regions=enemy_S_f_dictionary,
            enemy_flag_sensing_inner_boundaries=enemy_B_f_sense_dictionary
        )


    # ===== INITIAL DEFENDER FLAG ASSIGNMENT =====

    # Get all teammate positions
    defender_positions = dict(teammates_sensor)

    # Include current defender
    defender_positions[agent_ctrl.name] = current_pos

    # Retrieve existing assignment
    defender_flag_assignment = agent_ctrl.get_team(
        "defender_flag_assignment", None
    )

    # Track the defender and flag roster used for assignment
    assignment_signature = (
        tuple(sorted(defender_positions)),
        tuple(sorted(real_flags)),
        tuple(sorted(fake_flags))
    )

    cached_signature = agent_ctrl.get_team(
        "defender_assignment_signature", None
    )

    # Compute only when assignment is missing or roster changes
    if (
        defender_flag_assignment is None
        or cached_signature != assignment_signature
    ):

        defender_flag_assignment = _assign_defenders_to_flags(
            defender_positions,
            real_flags,
            fake_flags,
            global_map_sensor
        )

        # Store in shared team cache
        agent_ctrl.update_team(
            defender_flag_assignment=defender_flag_assignment,
            defender_assignment_signature=assignment_signature
        )

    # Get current defender's assigned flag
    my_flag = defender_flag_assignment.get(agent_ctrl.name, None)


    # ===== ATTACKER DETECTION AND TEAM PURSUIT ASSIGNMENT =====
    # Include fresh sightings recorded by teammates earlier this game tick.
    attacker_positions = {
        name: pos for name, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team)
        if age == 0
    }
    attacker_positions.update(nearby_enemies)
    attacker_positions.update(stationary_enemies)
    pursuit_assignments = _assign_defenders_to_attackers(
        defender_positions, attacker_positions, global_map_sensor
    )
    agent_ctrl.set_team('defender_pursuit_assignments', pursuit_assignments)
    assigned_attacker = pursuit_assignments.get(agent_ctrl.name)


    # ===== PURSUIT OVERRIDES PATROL =====
    target = current_pos
    previous_mode = cache.get('defender_mode', 'patrol')
    pursuit_target = cache.get('pursuit_target', None)
    pursuit_start = cache.get('pursuit_start', None)
    cooldown_until = cache.get('pursuit_cooldown_until', -1)
    pursuing = False

    if (assigned_attacker is not None
            and assigned_attacker in attacker_positions
            and current_time >= cooldown_until
            and speed >= 1):
        attacker_pos = attacker_positions[assigned_attacker]
        if pursuit_target != assigned_attacker or pursuit_start is None:
            pursuit_target = assigned_attacker
            pursuit_start = current_time
        elapsed = current_time - pursuit_start
        if elapsed < MAX_PURSUIT_TICKS:
            try:
                path = nx.shortest_path(global_map_sensor, current_pos, attacker_pos)
                # Never jump to the attacker: one adjacent node at most.
                target = path[1] if len(path) > 1 else current_pos
                pursuing = True
                cache.set('pursuit_target', pursuit_target)
                cache.set('pursuit_start', pursuit_start)
                cache.set('defender_mode', 'pursuit')
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                pursuing = False
        else:
            cache.set('pursuit_cooldown_until', current_time + PURSUIT_COOLDOWN_TICKS) 

    # ===== FALLBACK / DEFAULT PATROLLING =====
    if not pursuing:
        cache.set('defender_mode', 'patrol')
        cache.set('pursuit_target', None)
        cache.set('pursuit_start', None)
        if my_flag is not None:
            capture_nodes = enemy_C_f_dictionary.get(my_flag, set())
            boundary_nodes = enemy_B_f_sense_dictionary.get(my_flag, [])
            patrol_route = cache.get('patrol_route', None)
            patrol_index = cache.get('patrol_index', 0)
            patrol_flag = cache.get('patrol_flag', None)
            if (not patrol_route or patrol_flag != my_flag
                    or previous_mode == 'pursuit'
                    or patrol_index >= len(patrol_route)
                    or current_pos != patrol_route[patrol_index]):
                selected_boundary = _select_sensing_boundary_nodes(
                    global_map_sensor, capture_nodes, boundary_nodes,
                    max_boundary_nodes=MAX_BOUNDARY_NODES,
                    max_hops=MAX_BOUNDARY_HOPS
                )
                patrol_route = _generate_flag_patrol(
                    global_map_sensor, current_pos, capture_nodes, selected_boundary
                )
                patrol_index = 0
                cache.set('patrol_route', patrol_route)
                cache.set('patrol_index', patrol_index)
                cache.set('patrol_flag', my_flag)
            if patrol_route and len(patrol_route) > 1 and speed >= 1:
                cycle_length = len(patrol_route)
                if patrol_route[-1] == patrol_route[0]:
                    cycle_length -= 1
                if cycle_length > 1:
                    next_index = (patrol_index + 1) % cycle_length
                    candidate = patrol_route[next_index]
                    if global_map_sensor.has_edge(current_pos, candidate):
                        target = candidate
                        cache.set('patrol_index', next_index)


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



#####################################################################
#####################################################################
#####################################################################
#                       Helper Functions...
#####################################################################
#####################################################################
#####################################################################

# Function to get nodes within the Euclidean radius...
def _get_nodes_in_range(flag_node, radius, global_map):
    import numpy as np
    coords = {}

    for n, attrs in global_map.nodes(data=True):
        x = attrs.get("x")
        y = attrs.get("y")

        if x is not None and y is not None:
            coords[n] = (float(x), float(y))

    inrange_node = set()

    for src in flag_node:
        if src not in coords:
            continue

        x0, y0 = coords[src]

        for n, (x, y) in coords.items():
            if np.sqrt((x - x0)**2 + (y - y0)**2) <= radius:
                inrange_node.add(n)

    return inrange_node


# Function to get the k-hop neighbor nodes...
def _k_hop_neighbors(G, start, k):
    from collections import deque
    """
    Returns all nodes within <= k hops of start.
    Includes the starting node (0-hop).
    """
    if k < 0:
        return set()

    if start not in G:
        return set()

    visited = {start}
    q = deque([(start, 0)])

    while q:
        u, d = q.popleft()

        if d == k:
            continue

        for v in G.neighbors(u):
            if v not in visited:
                visited.add(v)
                q.append((v, d + 1))

    return visited


# Function to get the inner boundary nodes of a sensing region...
def _get_node_at_boundary(vsense, global_map):
    vsense_boundary = []

    for node in vsense:
        for neighbour in global_map.neighbors(node):
            if neighbour not in vsense:
                vsense_boundary.append(node)
                break

    return vsense_boundary


# Function to assign defenders to candidate flags
# by minimizing total graph-hop distance...
def _assign_defenders_to_flags(
    defender_positions,
    real_flags,
    fake_flags,
    global_map
):
    """
    Returns:
        {defender_name: assigned_flag_node}

    Assignment rules:
    1. More flags than defenders: only real flags.
    2. Equal flags and defenders: one per candidate flag.
    3. Fewer flags than defenders: cover all flags,
       then assign extra defenders to real flags.
    """

    import networkx as nx

    defenders = sorted(defender_positions)
    real_flags = sorted(set(real_flags))
    fake_flags = sorted(set(fake_flags) - set(real_flags))
    all_flags = real_flags + fake_flags

    n_defenders = len(defenders)
    n_flags = len(all_flags)

    if n_defenders == 0 or n_flags == 0:
        return {}

    # ===== BUILD FLAG ASSIGNMENT SLOTS =====

    if n_flags > n_defenders:
        # Only assign defenders to real flags
        if not real_flags:
            return {}

        flag_slots = list(real_flags)

        # Add real-flag slots if needed
        while len(flag_slots) < n_defenders:
            flag_slots.append(
                real_flags[
                    (len(flag_slots) - len(real_flags))
                    % len(real_flags)
                ]
            )

    elif n_flags == n_defenders:
        # Exactly one slot per candidate flag
        flag_slots = list(all_flags)

    else:
        # First cover every candidate flag
        flag_slots = list(all_flags)

        # Extra defenders go to real flags
        extra_flags = real_flags if real_flags else all_flags

        while len(flag_slots) < n_defenders:
            flag_slots.append(
                extra_flags[
                    (len(flag_slots) - n_flags)
                    % len(extra_flags)
                ]
            )

    # ===== COMPUTE HOP DISTANCES =====

    distance_lookup = {}

    for name in defenders:
        position = defender_positions[name]

        distance_lookup[name] = nx.single_source_shortest_path_length(
            global_map,
            position
        )

    # ===== MINIMUM COST FLOW GRAPH =====

    flow_graph = nx.DiGraph()

    source = ("source",)
    sink = ("sink",)

    flow_graph.add_node(source, demand=-n_defenders)
    flow_graph.add_node(sink, demand=n_defenders)

    # Each defender must receive one assignment
    for name in defenders:
        defender_key = ("defender", name)

        flow_graph.add_edge(
            source,
            defender_key,
            capacity=1,
            weight=0
        )

    # Each assignment slot can be used once
    for idx, flag_node in enumerate(flag_slots):
        slot_key = ("slot", idx)

        flow_graph.add_edge(
            slot_key,
            sink,
            capacity=1,
            weight=0
        )

        for name in defenders:
            distance = distance_lookup[name].get(flag_node)

            if distance is None:
                continue

            flow_graph.add_edge(
                ("defender", name),
                slot_key,
                capacity=1,
                weight=distance
            )

    # ===== SOLVE OPTIMAL ASSIGNMENT =====

    try:
        flow = nx.min_cost_flow(flow_graph)
    except nx.NetworkXUnfeasible:
        return {}

    assignments = {}

    for name in defenders:
        defender_key = ("defender", name)

        for idx, flag_node in enumerate(flag_slots):
            slot_key = ("slot", idx)

            if flow[defender_key].get(slot_key, 0) == 1:
                assignments[name] = flag_node
                break

    return assignments


# Function to get the sensing boundary nodes...
def _select_sensing_boundary_nodes(
    global_map,
    capture_nodes,
    boundary_nodes,
    max_boundary_nodes=10,
    max_hops=5
):
    import networkx as nx
    """
    Select a subset of sensing-boundary nodes that:
    1. Are reachable from the capture region.
    2. Are within max_hops of the capture region.
    3. Are relatively spread out.
    """

    capture_nodes = set(capture_nodes) & set(global_map)
    boundary_nodes = set(boundary_nodes) & set(global_map)

    if not capture_nodes or not boundary_nodes:
        return []

    if max_boundary_nodes <= 0:
        return []

    distances = nx.multi_source_dijkstra_path_length(
        global_map,
        capture_nodes,
        weight=None
    )

    candidates = {
        node for node in boundary_nodes
        if distances.get(node, float("inf")) <= max_hops
    }

    if not candidates:
        return []

    # Start with the closest boundary node
    first = min(candidates, key=lambda n: (distances[n], n))

    selected = [first]
    candidates.remove(first)

    # Select additional spread-out boundary points
    while candidates and len(selected) < max_boundary_nodes:

        # Distance to nearest already selected point
        spread = nx.multi_source_dijkstra_path_length(
            global_map,
            selected,
            weight=None
        )

        next_node = max(
            candidates,
            key=lambda n: (
                spread.get(n, float("inf")),
                -distances[n]
            )
        )

        selected.append(next_node)
        candidates.remove(next_node)

    return selected


# Function to get the patrolling path for the agent...
def _generate_flag_patrol(
    global_map,
    start_node,
    capture_nodes,
    boundary_nodes
):
    """
    Generate a cyclic patrol route visiting all reachable
    capture nodes and selected boundary nodes.

    Consecutive route nodes are connected by graph edges.
    """
    import networkx as nx

    if start_node not in global_map:
        return []

    patrol_targets = (
        set(capture_nodes) | set(boundary_nodes)
    ) & set(global_map)

    route = [start_node]
    current_node = start_node

    # Only keep targets reachable from the start
    reachable_nodes = nx.single_source_shortest_path_length(
        global_map,
        start_node
    )

    patrol_targets.intersection_update(reachable_nodes)

    patrol_targets.discard(start_node)

    while patrol_targets:

        distances = nx.single_source_shortest_path_length(
            global_map,
            current_node
        )

        reachable_targets = [
            node for node in patrol_targets
            if node in distances
        ]

        if not reachable_targets:
            break

        next_target = min(
            reachable_targets,
            key=lambda n: (distances[n], n)
        )

        path = nx.shortest_path(
            global_map,
            current_node,
            next_target
        )

        route.extend(path[1:])

        # Remove targets already crossed
        patrol_targets.difference_update(path)

        current_node = next_target

    # Close the patrol cycle
    if current_node != start_node:
        try:
            return_path = nx.shortest_path(
                global_map,
                current_node,
                start_node
            )

            route.extend(return_path[1:])

        except nx.NetworkXNoPath:
            # Return empty if a complete cycle is impossible
            return []

    return route



# Function to assign nearest defenders to observed attackers...
def _assign_defenders_to_attackers(
    defender_positions,
    attacker_positions,
    global_map
):
    """
    Returns:
        {defender_name: attacker_name}

    Each defender chases at most one attacker.
    Each attacker is assigned at most one defender.
    """
    import networkx as nx

    if not defender_positions or not attacker_positions:
        return {}

    pairs = []

    for defender_name, defender_node in defender_positions.items():

        if defender_node not in global_map:
            continue

        distances = nx.single_source_shortest_path_length(
            global_map,
            defender_node
        )

        for attacker_name, attacker_node in attacker_positions.items():

            if attacker_node in distances:
                pairs.append((
                    distances[attacker_node],
                    defender_name,
                    attacker_name
                ))

    # Closest defender-attacker pairs first
    pairs.sort()

    assignments = {}
    assigned_attackers = set()

    for distance, defender_name, attacker_name in pairs:

        if defender_name in assignments:
            continue

        if attacker_name in assigned_attackers:
            continue

        assignments[defender_name] = attacker_name
        assigned_attackers.add(attacker_name)

    return assignments