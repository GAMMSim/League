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

    egocentric_agent_visibility_graph: Dict[int, Any] = agent_ctrl.sensor_data(state, "egocentric_agent").get("table", {}) if "egocentric_agent" in sensors else {}  # SAME sensor as above, extra key: FULL node -> visible-nodes table for blue_agent_r250 (line-of-sight), static for the whole game
    visible_from_here = egocentric_agent_visibility_graph.get(current_pos, frozenset())  # Visible nodes from curr_pos specifically — look up any node the same way

    # Stationary sensors — pre-consolidated by game engine and pre-filtered by team
    # {"enemies": {name: node_id}, "teammates": {name: node_id}, "detections": [per-sensor entries], "table": full blue_tower_r450 visibility table}
    # Each per-sensor entry: {"fixed_position": int, "detected_agents": {name: {node_id, distance}}, "agent_count": int, "covered_nodes": [...]}
    stationary: Dict[str, Any] = agent_ctrl.sensor_data(state, "stationary") or {"enemies": {}, "teammates": {}, "detections": []}
    stationary_visibility_graph: Dict[int, Any] = stationary.get("table", {})  # A second, DIFFERENT visibility graph (blue_tower_r450) — same "stationary" sensor read below, name matches the sensor it came from
    stationary_enemies: Dict[str, int] = stationary["enemies"]      # {name: node_id} of attackers seen by any stationary sensor
    stationary_detections: List[Dict[str, Any]] = stationary["detections"]  # raw per-sensor entries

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

    # Update enemy positions from egocentric_agent sensor
    agent_map.update_team_agents(agent_ctrl.enemy_team, nearby_enemies, current_time)

    # How to get all positions of a team from agent map
    teammates_data: List[Tuple[str, int, int]] = agent_map.get_team_agents(team)            # [(name, pos, age)] of teammates



    # Getting the team member locations...
    team_locations = [position for _, position, _ in teammates_data]
    # Getting the candidate flag locations...
    candidate_locations = real_flags + fake_flags

    ####################################################################################
    ####################################################################################
    ####################################################################################
    ###############           Getting the Graph Data Preprocessed        ###############
    ####################################################################################
    ####################################################################################
    ####################################################################################

    # Getting Mobile egocentric defender visibility nodes observation set...
    O_mobile = get_combined_visibility(team_locations,egocentric_agent_visibility_graph)

    # Getting Stationary Sensor Graph team cache...
    O_stat_c = agent_ctrl.get_team("candidate_visibility_node_sets",None)
    
    if O_stat_c is None:
        candidate_visibility_sets = get_combined_visibility(stationary_positions,stationary_visibility_graph,)
        agent_ctrl.set_team("candidate_visibility_node_sets",candidate_visibility_sets)
        O_stat_c = candidate_visibility_sets
       

    # Getting the stationary sensor zones...
    stationary_sensing_zones = agent_ctrl.get_team("stationary_sensing_zones",None)
    if stationary_sensing_zones is None:
        stationary_sensing_zones = get_stationary_sensor_zones(candidate_locations,stationary_visibility_graph)
        agent_ctrl.set_team("stationary_sensing_zones",stationary_sensing_zones)


    # Getting the zone coverage nodes and frontier nodes...
    O_stat_z_dictionary = agent_ctrl.get_team("stationary_sensing_zones_node_observation_lookup",None)
    X_stat_z_dictionary = agent_ctrl.get_team("stationary_sensing_zones_frontier_lookup",None)
    if O_stat_z_dictionary is None:
        zone_coverages = {}
        zone_frontiers = {}
        # Getting the zonewise converage and frontier data in form of dictionary...
        for zone_id, zone in enumerate(stationary_sensing_zones):
            coverage = get_combined_zone_observation_set(zone,stationary_visibility_graph)
            frontier = get_outer_frontier(global_map_sensor,coverage)
            zone_coverages[zone_id] = coverage
            zone_frontiers[zone_id] = frontier
        agent_ctrl.set_team("stationary_sensing_zones_node_observation_lookup",zone_coverages)
        agent_ctrl.set_team("stationary_sensing_zones_frontier_lookup",zone_frontiers)
        O_stat_z_dictionary = zone_coverages
        X_stat_z_dictionary = zone_frontiers


    # Getting the dictionary for the capture regions flagwise...
    c_f_dictionary = agent_ctrl.get_team("flag_capture_node_set_flagwise",None)

    if c_f_dictionary is None:
        c_f_dictionary = {}
        for flag_node in real_flags:
            c_f = get_nodes_within_hops(global_map_apsp,flag_node,opp_capture_radius)
            c_f_dictionary[flag_node] = c_f
        agent_ctrl.set_team("flag_capture_node_set_flagwise",c_f_dictionary)


    # Getting the dictionary for the capture regions entry points flagwise...
    B_f_cap_dictionary = agent_ctrl.get_team("flag_capture_boundary_node_set_flagwise",None)

    if B_f_cap_dictionary is None:
        B_f_dictionary = {}
        for flag_node in real_flags:
            c_f = c_f_dictionary[flag_node]
            B_cap_f = get_inner_boundary(global_map_sensor,c_f)
            B_f_dictionary[flag_node] = B_cap_f
        agent_ctrl.set_team("flag_capture_boundary_node_set_flagwise",B_f_dictionary)
        B_f_cap_dictionary = B_f_dictionary


    # Getting the dictionary for the flag sensing regions flagwise...
    S_f_dictionary = agent_ctrl.get_team("flag_sensing_node_set_flagwise",None)

    if S_f_dictionary is None:
        S_f_dictionary = {}
        for flag_node in real_flags:
            s_f = get_nodes_within_euclidean_radius(global_map_sensor,flag_node,opp_sensing_radius)
            S_f_dictionary[flag_node] = s_f
        agent_ctrl.set_team("flag_sensing_node_set_flagwise",S_f_dictionary)


    # Getting the dictionary for the flag sensing regions entry points flagwise...
    B_f_sense_entry_dictionary = agent_ctrl.get_team("flag_sense_boundary_entry_node_set_flagwise",None)

    if B_f_sense_entry_dictionary is None:
        B_f_sense_dictionary = {}
        for flag_node in real_flags:
            s_f = S_f_dictionary[flag_node]
            B_f_s = get_inner_boundary(global_map_sensor,s_f)
            B_f_sense_dictionary[flag_node] = B_f_s
        agent_ctrl.set_team("flag_sense_boundary_entry_node_set_flagwise",B_f_sense_dictionary)
        B_f_sense_entry_dictionary = B_f_sense_dictionary
    
    
    # Getting the graph bottlenecks data articulation points and bridge edges...
    # FIX: this used to read key "graph_articulation_data" but write
    # "graph_articulation_points" -- a mismatch that means this cache
    # check always misses, so get_structural_bottlenecks() (a to_undirected() +
    # articulation_points + bridges pass over the whole graph) was being redone
    # on every single strategy() call for every defender, even though the graph
    # is static for the whole game. Reading both cache keys consistently, and
    # requiring both to be present to skip recomputation, keeps this a one-time
    # cost per game like the graph_regions cache right below it already is.
    graph_articulation_points = agent_ctrl.get_team("graph_articulation_points",None)
    graph_bridge_edges = agent_ctrl.get_team("graph_bridge_edges",None)
    if graph_articulation_points is None or graph_bridge_edges is None:
       graph_articulation_points, graph_bridge_edges = get_structural_bottlenecks(global_map_sensor)
       agent_ctrl.set_team("graph_articulation_points",graph_articulation_points)
       agent_ctrl.set_team("graph_bridge_edges",graph_bridge_edges)
    

    # Getting the graph regions separated by articualtion pointn and bridges...
    graph_regions = agent_ctrl.get_team("graph_regions",None)
    if graph_regions is None:
       graph_regions = get_graph_regions(global_map_sensor,graph_articulation_points,graph_bridge_edges)
       agent_ctrl.set_team("graph_regions",graph_regions)
    

    ##########################################################################
    ##########################################################################
    #                     Full Visibility-Aware Strategy
    ##########################################################################
    ##########################################################################

    # Getting the set of flag known attacker...
    F_A_known = agent_ctrl.get_team("Flag_known_Attacker",None)
    if F_A_known is None:
        F_A_known = set()
        agent_ctrl.set_team("Flag_known_Attacker",F_A_known)

    # Getting the set of flag hidden from attacker...
    F_A_hidden = agent_ctrl.get_team("Flag_hidden_Attacker",None)
    if F_A_hidden is None:
        F_A_hidden = set()
        agent_ctrl.set_team("Flag_hidden_Attacker",F_A_hidden)

    # Getting the attacker observation data from team cache...
    attacker_data = agent_ctrl.get_team("Active_Attacker_Data",{})
    # Updating the attacker observation data...
    attacker_data = update_attacker_observations(attacker_data=attacker_data,nearby_enemies=nearby_enemies,stationary_enemies=stationary_enemies,current_time=current_time,unobserved_timeout=5)
    
    # Getting the known real flag locations to the attacker agents...
    F_A_known = update_attacker_known_flags(attacker_data=attacker_data,real_flags=real_flags,flag_sensing_regions=S_f_dictionary,attacker_known_flags=F_A_known)

    # Getting the hidden real flag location to the attacker agents...
    F_A_hidden = set(real_flags) - set(F_A_known)

    # Updating the known and hidden flag data in team cache...
    agent_ctrl.update_team(Flag_known_Attacker=F_A_known,Flag_hidden_Attacker=F_A_hidden)



    # Updating the belieaf state of the active attackers...
    defender_positions = {current_pos}
    defender_positions.update(teammates_sensor.values())
    attacker_data = update_attacker_beliefs(attacker_data=attacker_data,current_time=current_time,graph=global_map_sensor,defender_positions=defender_positions,mobile_visibility_table=egocentric_agent_visibility_graph,
                                            stationary_sensor_positions=stationary_positions,stationary_visibility_table=stationary_visibility_graph)

    # Updating the attacker data
    agent_ctrl.update_team(Active_Attacker_Data=attacker_data)


    # Dictionary required by the assignment routine:
    #
    # {
    #     defender_name: current_node
    # }
    defender_location_dictionary = dict(teammates_sensor)
    defender_location_dictionary[state["name"]] = current_pos


    # ============================================================
    # Initial defender allocation when attackers know no real flag.
    # ============================================================
    if not F_A_known:

        # --------------------------------------------------------
        # Determine attacker approach nodes.
        # --------------------------------------------------------

        approach_nodes = get_approach_nodes(
            attacker_data=attacker_data,
            graph=global_map_sensor,
            defender_positions=defender_positions,
            mobile_visibility_table=egocentric_agent_visibility_graph,
            stationary_sensor_positions=stationary_positions,
            stationary_visibility_table=stationary_visibility_graph,
        )

        # --------------------------------------------------------
        # Convert global articulation points and bridges into
        # flag-specific bottlenecks.
        # --------------------------------------------------------

        # PERF: persist the reduced-graph cache and the has_path memo at
        # team level so both survive across ticks/calls within this game,
        # not just within one call to get_flagwise_bottlenecks.
        _reduced_graph_cache = agent_ctrl.get_team("flagwise_reduced_graph_cache", None)
        if _reduced_graph_cache is None:
            _reduced_graph_cache = {}
            agent_ctrl.set_team("flagwise_reduced_graph_cache", _reduced_graph_cache)

        _has_path_cache = agent_ctrl.get_team("flagwise_haspath_cache", None)
        if _has_path_cache is None:
            _has_path_cache = {}
            agent_ctrl.set_team("flagwise_haspath_cache", _has_path_cache)

        flagwise_bottlenecks = get_flagwise_bottlenecks(
            graph=global_map_sensor,
            real_flags=real_flags,
            flag_sensing_regions=S_f_dictionary,
            graph_articulation_points=graph_articulation_points,
            graph_bridge_edges=graph_bridge_edges,
            approach_nodes=approach_nodes,
            reduced_graph_cache=_reduced_graph_cache,
            apsp=global_map_apsp,
            has_path_cache=_has_path_cache,
        )

        # --------------------------------------------------------
        # Assign defenders:
        #
        # 1. flagwise bottleneck
        # 2. sensing-entry boundary
        # 3. node between sensing and capture regions
        # 4. capture boundary
        # 5. secondary targets
        # --------------------------------------------------------

        sensing_capture_dictionary = {}
        for flag_node in real_flags:
            sensing_capture_dictionary[flag_node] = (set(S_f_dictionary.get(flag_node, set())) - set(c_f_dictionary.get(flag_node, set())))

        reserve_nodes = set(real_flags)

        defender_assignments = initial_defender_allocation(
            defender_positions=defender_location_dictionary,
            real_flags=real_flags,
            fake_candidates=fake_flags,
            feasible_bottlenecks=flagwise_bottlenecks,
            flag_entry_boundaries=B_f_sense_entry_dictionary,
            sensing_capture_nodes=sensing_capture_dictionary,
            capture_boundaries=B_f_cap_dictionary,
            sensor_zone_exits=X_stat_z_dictionary,
            reserve_nodes=reserve_nodes,
            belief_search_nodes=approach_nodes,
            apsp=global_map_apsp,
        )

        agent_ctrl.update_team(Initial_Defender_Assignments=defender_assignments)

    
    defender_assignments = agent_ctrl.get_team("Initial_Defender_Assignments",{})


    # ============================================================
    #  Getting the immediate tag tasks generated.
    # ============================================================
    immediate_tag_tasks = generate_immediate_mobile_tag_tasks(attacker_data=attacker_data,defender_positions=defender_location_dictionary,
    mobile_visibility_table=egocentric_agent_visibility_graph,graph=global_map_sensor,tagging_radius=tagging_radius,apsp=global_map_apsp)

    agent_ctrl.update_team(Immediate_Mobile_Tag_Tasks=immediate_tag_tasks)


    # ============================================================
    #  Getting the attacker agent threats classified.
    # ============================================================
    threats = classify_attacker_threats(attacker_data=attacker_data,F_A_known=F_A_known,F_A_hidden=F_A_hidden,capture_regions=c_f_dictionary,
    flag_sensing_regions=S_f_dictionary,fake_candidates=fake_flags,fake_alarm_radius=2,graph=global_map_sensor,apsp=global_map_apsp)

   
    # ============================================================
    #  Getting the attacker threats marked/tagged.
    # ============================================================

    # Precomputing the tag neigbhourhood and defender locations...
    tag_neighborhoods = precompute_tag_neighborhoods(boundary_dictionaries=[agent_ctrl.get_team("flag_capture_boundary_node_set_flagwise")],apsp=global_map_apsp,tagging_radius=tagging_radius)
    defender_location_dictionary = dict(teammates_sensor)
    defender_location_dictionary[state["name"]] = current_pos

    # Marking the capture prevention feasibility...
    threats = mark_capture_prevention_feasibility(threats=threats,attacker_data=attacker_data,defender_positions=defender_location_dictionary,
    capture_boundaries=B_f_cap_dictionary,tag_neighborhoods=tag_neighborhoods,apsp=global_map_apsp)
    # Marking the critical capture prevention feasibility...
    threats = mark_critical_last_feasible_threats(threats)
    # Marking the threat specific bottlenecks...
    # PERF: team-persisted path_cache, see the
    # memoization note inside add_threat_specific_bottlenecks.
    _threat_path_cache = agent_ctrl.get_team("threat_bottleneck_path_cache", None)
    if _threat_path_cache is None:
        _threat_path_cache = {}
        agent_ctrl.set_team("threat_bottleneck_path_cache", _threat_path_cache)
    threats = add_threat_specific_bottlenecks(threats=threats,attacker_data=attacker_data,defender_positions=defender_location_dictionary,
    capture_regions=c_f_dictionary,graph=global_map_sensor,apsp=global_map_apsp,path_cache=_threat_path_cache)

    agent_ctrl.update_team(Defender_Threats=threats)

    # ============================================================
    #  Getting the multi-attacker analysis to the known flag.
    # ============================================================
    known_flag_multi_attacker_analysis = (
    analyze_multiple_attackers_at_known_flags(threats=threats,attacker_data=attacker_data,
        defender_positions=defender_location_dictionary,known_real_flags=F_A_known,
        capture_regions=c_f_dictionary,capture_boundaries=B_f_cap_dictionary,
        apsp=global_map_apsp,simultaneous_window=1,))

    agent_ctrl.update_team(Known_Flag_Multi_Attacker_Analysis=known_flag_multi_attacker_analysis)


    # ============================================================
    # Generate the defender candidate tasks.
    # ============================================================
    candidate_tasks = generate_defender_candidate_tasks(
    threats=threats,immediate_tag_tasks=immediate_tag_tasks,
    known_flag_multi_attacker_analysis=(known_flag_multi_attacker_analysis),
    hidden_real_flags=F_A_hidden,
    capture_entry_dictionary=B_f_cap_dictionary,
    flag_sensing_entry_dictionary=(B_f_sense_entry_dictionary))

    agent_ctrl.update_team(Defender_Candidate_Tasks=candidate_tasks)
    
    # ============================================================
    # Release the defender safely.
    # ============================================================

    # First try to get the latest global assignment.
    current_defender_assignments = agent_ctrl.get_team(
        "Defender_Global_Assignment",
        None,
    )

    # If no useful global assignment exists yet,
    # fall back to the initial defender assignments.
    if not current_defender_assignments:
        current_defender_assignments = agent_ctrl.get_team(
            "Initial_Defender_Assignments",
            {},
        )

    safe_to_release = evaluate_safe_to_release(current_defender_assignments=current_defender_assignments,defender_positions=defender_location_dictionary,
    threats=threats,candidate_tasks=candidate_tasks,hidden_real_flags=F_A_hidden,apsp=global_map_apsp)

    agent_ctrl.update_team(Defender_Safe_To_Release=safe_to_release)

    # ============================================================
    # Getting the feasible pair for defender and task.
    # ============================================================

    feasible_pairs = build_feasible_defender_task_pairs(candidate_tasks=candidate_tasks,defender_positions=defender_location_dictionary,
    current_defender_assignments=current_defender_assignments,safe_to_release=safe_to_release,apsp=global_map_apsp)

    agent_ctrl.update_team(Defender_Feasible_Task_Pairs=feasible_pairs)

    # ============================================================
    # Getting the global assignment lexicogrpahically.
    # ============================================================

    global_assignment, assignment_details = (solve_global_lexicographic_assignment(candidate_tasks=candidate_tasks,feasible_pairs=feasible_pairs,defender_positions=defender_location_dictionary,
    current_defender_assignments=current_defender_assignments))

    agent_ctrl.update_team(Defender_Global_Assignment=global_assignment,Defender_Global_Assignment_Details=assignment_details)


    # ============================================================
    #  Getting the defender next traget node assignment.
    # ============================================================
    # my_assignment = defender_assignments.get(agent_ctrl.name,{})
    my_assignment = global_assignment.get(agent_ctrl.name,{})

    if my_assignment is None:
        target_node = current_pos
        role = "Unassigned"
    else:
        target_node = my_assignment["target"]
        role = my_assignment["role"]
        assigned_task_id = my_assignment.get("task_id")

    next_node = get_next_step_to_target(
        graph=global_map_sensor,
        current_pos=current_pos,
        target_node=target_node,
        apsp=global_map_apsp,
    )

    # Getting the next node to move...
    target = next_node

    # ===== OUTPUT =====
    state["action"] = target  # Required: set action for this turn
    return f"chasing attacker → node {target}" if target != current_pos else "holding position"  # avoid f-strings here if possible — string construction runs every call even when logging is off and will slow down mass eval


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




##########################################################################################
##########################################################################################
# Helper function for the defender strategy...
##########################################################################################
##########################################################################################

# Fucntion to get the visibility dictionary of given nodes locations...
def get_visibility_sets_dictionary(locations, visibility_table):
    """
    Return the visibility set for each supplied node location.

    Output:
        {
            location: frozenset(visible_nodes)
        }
    """
    return {location: frozenset(visibility_table.get(location, frozenset())) for location in locations
    }

# Function to get the combined visibility at given...
def get_combined_visibility(locations,visibility_table): 
    """
    Return the union of visibility sets for all supplied locations.
    """
    combined = set()

    for location in locations:
        combined.update(visibility_table.get(location,frozenset(),))

    return frozenset(combined)


# Function to get the list of the sets creating the static sensor zones...
def get_stationary_sensor_zones(candidate_locations,stationary_visibility_sets):
    import networkx as nx
    """
    Group candidate stationary sensors into connected zones.

    Two sensors are connected when their visibility sets overlap.
    """
    overlap_graph = nx.Graph()

    candidates = list(candidate_locations)
    overlap_graph.add_nodes_from(candidates)

    for i, c1 in enumerate(candidates):
        visible_c1 = set(
            stationary_visibility_sets.get(c1, frozenset())
        )

        for c2 in candidates[i + 1:]:
            visible_c2 = set(
                stationary_visibility_sets.get(c2, frozenset())
            )

            if visible_c1 & visible_c2:
                overlap_graph.add_edge(c1, c2)

    return [frozenset(component) for component in nx.connected_components(overlap_graph)]


# Function to get the union of visbility nodes for zone locations...
def get_combined_zone_observation_set(node_locations,lookup_table):
    """
    Combine the lookup sets for all given node locations.

    Example:
        node_locations = {10, 20}
        lookup_table[10] = {1, 2, 3}
        lookup_table[20] = {3, 4, 5}

    Returns:
        frozenset({1, 2, 3, 4, 5})
    """
    combined_nodes = set()

    for node in node_locations:
        combined_nodes.update(
            lookup_table.get(node, frozenset())
        )

    return frozenset(combined_nodes)

# Function to get the frontier node for zone locations...
def get_outer_frontier(G, zone_nodes):
    """
    Return nodes outside zone_nodes that are adjacent
    to at least one node inside zone_nodes.

    For a directed graph, both predecessors and successors
    are treated as neighbors.
    """
    zone_nodes = set(zone_nodes)
    frontier = set()

    for node in zone_nodes:
        if node not in G:
            continue

        if G.is_directed():
            neighbors = (
                set(G.predecessors(node))
                | set(G.successors(node))
            )
        else:
            neighbors = G.neighbors(node)

        for neighbor in neighbors:
            if neighbor not in zone_nodes:
                frontier.add(neighbor)

    return frozenset(frontier)

# Function to get the nodes set that are with nhop distance from the give source...
def get_nodes_within_hops(apsp, source, max_hops):
    """
    Return all nodes within the given graph/hop-distance radius
    from the source node.
    """
    return frozenset(
        node
        for node, distance in apsp.get(source, {}).items()
        if distance <= max_hops
    )


# Function to get the set of visible nodes within the nhop distance from the given source...
def get_visible_nodes_within_radius(source,visibility_table,apsp,radius):
    """
    Return nodes that are both visible from source
    and within the specified graph-distance radius.
    """
    visible_nodes = visibility_table.get(
        source,
        frozenset(),
    )

    return frozenset(
        node
        for node in visible_nodes
        if apsp.get(source, {}).get(
            node,
            float("inf"),
        ) <= radius
    )

# Function to get the nodes with the sensing euclidean distnace no visiblity here...
def get_nodes_within_euclidean_radius(G, source, radius):
    import math
    source_x = G.nodes[source]["x"]
    source_y = G.nodes[source]["y"]

    nodes_in_radius = set()

    for node in G.nodes:
        node_x = G.nodes[node]["x"]
        node_y = G.nodes[node]["y"]

        distance = math.hypot(
            node_x - source_x,
            node_y - source_y,
        )

        if distance <= radius:
            nodes_in_radius.add(node)

    return frozenset(nodes_in_radius)

# Function to get the inner boundary nodes for given region/zone...
def get_inner_boundary(G, region):
    """
    Return nodes inside the region that have at least
    one adjacent node outside the region.

    For directed graphs, both predecessors and successors
    are treated as neighbors.
    """
    region = set(region)
    boundary = set()

    for node in region:
        if node not in G:
            continue

        if G.is_directed():
            neighbors = (
                set(G.predecessors(node))
                | set(G.successors(node))
            )
        else:
            neighbors = G.neighbors(node)

        if any(
            neighbor not in region
            for neighbor in neighbors
        ):
            boundary.add(node)

    return frozenset(boundary)


# Function to get the structural bottlenecks...
def get_structural_bottlenecks(G):
    import networkx as nx
    H = G.to_undirected() if G.is_directed() else G

    articulation_points = frozenset(
        nx.articulation_points(H)
    )

    bridge_edges = frozenset(
        tuple(sorted(edge))
        for edge in nx.bridges(H)
    )

    return articulation_points, bridge_edges


# Function to get graph regions separated by bridge edge...
def get_graph_regions(G, articulation_points, bridge_edges):
    import networkx as nx
    H = G.to_undirected() if G.is_directed() else G.copy()
    H = H.copy()

    H.remove_nodes_from(articulation_points)
    H.remove_edges_from(bridge_edges)

    return [
        frozenset(component)
        for component in nx.connected_components(H)
    ]


# Function to get the vertex cut from an attacker to a flag capture region...
def get_minimum_cut_to_region(G,source,target_region):
    from networkx.algorithms.connectivity import minimum_st_node_cut
    import networkx as nx

    target_region = set(target_region)

    if source in target_region:
        return frozenset()

    H = G.copy()
    temporary_target = "__temporary_target__"

    while temporary_target in H:
        temporary_target += "_"

    H.add_node(temporary_target)

    for node in target_region:
        if node not in H:
            continue

        if H.is_directed():
            H.add_edge(node, temporary_target)
        else:
            H.add_edge(node, temporary_target)

    try:
        cut_nodes = minimum_st_node_cut(
            H,
            source,
            temporary_target,
        )
    except nx.NetworkXError:
        return frozenset()

    cut_nodes.discard(temporary_target)

    return frozenset(cut_nodes)


# Getting the flagwise bottlenecks data...
def get_flagwise_bottlenecks(graph,real_flags,flag_sensing_regions,graph_articulation_points,graph_bridge_edges,approach_nodes,reduced_graph_cache=None,apsp=None,has_path_cache=None):
    import networkx as nx
    """
    Find global bottlenecks that control approaches to each real flag.

    Returns
    -------
    {
        flag_node: set_of_bottleneck_guard_nodes
    }

    PERF: three caching optimizations, all speed-only -- none changes
    what this function returns for a given set of inputs:

    1. `reduced_graph_cache` (dict, persisted across calls by the caller):
       every "graph with articulation point X removed" / "graph with
       bridge edge (u,v) removed" is built via graph.copy() at most ONCE
       and reused on every later call within the same game, instead of
       being rebuilt from scratch (a full graph copy!) every single call.
       This is safe because `graph`, `graph_articulation_points`, and
       `graph_bridge_edges` are all static for the whole game -- the same
       bottleneck_node/edge always produces the same reduced graph.
    2. `has_path_cache` (dict, persisted across calls by the caller):
       nx.has_path(reduced_graph, approach_node, flag_node) is a pure
       function of that triple -- the reduced_graph for a given
       bottleneck_node/edge never changes within a game, and flag_node is
       from the static real_flags set, so the only thing that varies is
       approach_node. Even though the *set* of approach_nodes is
       recomputed fresh every tick from live agent positions (unchanged
       here), individual node values recur across ticks constantly, so
       the vast majority of these queries are exact repeats of an
       already-answered question. Keyed by the same ("node", ...) /
       ("edge", ...) tuple already used for reduced_graph_cache, plus
       (approach_node, flag_node) -- measured 98.6% cache-hit rate on a
       real game (807,876 calls collapsed to 11,301 unique queries).
    3. `apsp` (optional precomputed all-pairs distance table): if given,
       used only for the one distance comparison on the *unmodified* full
       graph (choosing the closer of two bridge endpoints) -- a plain
       lookup instead of a fresh nx.shortest_path_length call for the
       exact same (source, target) pair on the exact same graph.
    """

    flagwise_bottlenecks = {}

    articulation_points = set(graph_articulation_points)
    approach_nodes = set(approach_nodes)

    if reduced_graph_cache is None:
        reduced_graph_cache = {}
    if has_path_cache is None:
        has_path_cache = {}

    def _reduced_graph_node_removed(bottleneck_node):
        key = ("node", bottleneck_node)
        cached = reduced_graph_cache.get(key)
        if cached is None:
            cached = graph.copy()
            cached.remove_node(bottleneck_node)
            reduced_graph_cache[key] = cached
        return cached

    def _reduced_graph_edge_removed(node_u, node_v):
        key = ("edge", node_u, node_v)
        cached = reduced_graph_cache.get(key)
        if cached is None:
            cached = graph.copy()
            if cached.has_edge(node_u, node_v):
                cached.remove_edge(node_u, node_v)
            elif cached.has_edge(node_v, node_u):
                cached.remove_edge(node_v, node_u)
            reduced_graph_cache[key] = cached
        return cached

    def _has_path_cached(reduced_graph_key, reduced_graph, approach_node, flag_node):
        cache_key = (reduced_graph_key, approach_node, flag_node)
        cached = has_path_cache.get(cache_key)
        if cached is None:
            cached = nx.has_path(reduced_graph, approach_node, flag_node)
            has_path_cache[cache_key] = cached
        return cached

    for flag_node in real_flags:

        sensing_region = set(
            flag_sensing_regions.get(flag_node, set())
        )

        # Bottlenecks should preferably lie outside the flag
        # sensing region.
        outside_approaches = approach_nodes - sensing_region

        relevant_nodes = set()

        # ----------------------------------------------------
        # Check articulation points.
        # ----------------------------------------------------
        for bottleneck_node in articulation_points:

            if bottleneck_node in sensing_region:
                continue

            if bottleneck_node == flag_node:
                continue

            reduced_graph = _reduced_graph_node_removed(bottleneck_node)
            reduced_graph_key = ("node", bottleneck_node)

            controls_flag = False

            for approach_node in outside_approaches:

                if approach_node not in reduced_graph:
                    continue

                if flag_node not in reduced_graph:
                    continue

                if not _has_path_cached(
                    reduced_graph_key,
                    reduced_graph,
                    approach_node,
                    flag_node,
                ):
                    controls_flag = True
                    break

            if controls_flag:
                relevant_nodes.add(bottleneck_node)

        # ----------------------------------------------------
        # Check bridge edges.
        # Convert each useful bridge into one guard node.
        # ----------------------------------------------------
        for node_u, node_v in graph_bridge_edges:

            # Existence check moved before the (now cached) reduced-graph
            # lookup -- checking on `graph` directly is equivalent to the
            # original's check on a freshly-made, not-yet-modified copy.
            if not (graph.has_edge(node_u, node_v) or graph.has_edge(node_v, node_u)):
                continue

            reduced_graph = _reduced_graph_edge_removed(node_u, node_v)
            reduced_graph_key = ("edge", node_u, node_v)

            controls_flag = False

            for approach_node in outside_approaches:

                if approach_node not in reduced_graph:
                    continue

                if flag_node not in reduced_graph:
                    continue

                if not _has_path_cached(
                    reduced_graph_key,
                    reduced_graph,
                    approach_node,
                    flag_node,
                ):
                    controls_flag = True
                    break

            if not controls_flag:
                continue

            # Select the bridge endpoint outside the sensing
            # region that is closer to the flag.
            outside_endpoints = [
                node
                for node in (node_u, node_v)
                if node not in sensing_region
            ]

            if outside_endpoints:
                if apsp is not None:
                    guard_node = min(
                        outside_endpoints,
                        key=lambda node: apsp.get(node, {}).get(flag_node, float("inf")),
                    )
                else:
                    guard_node = min(
                        outside_endpoints,
                        key=lambda node: nx.shortest_path_length(
                            graph,
                            source=node,
                            target=flag_node,
                        ),
                    )

                relevant_nodes.add(guard_node)

        flagwise_bottlenecks[flag_node] = relevant_nodes

    return flagwise_bottlenecks


def update_attacker_observations(
    attacker_data,
    nearby_enemies,
    stationary_enemies,
    current_time,
    unobserved_timeout,
):
    """
    Update attacker observations.

    An attacker:
    - becomes active whenever sensed again;
    - becomes inactive after remaining unobserved for
      unobserved_timeout timesteps.

    Observation statuses:
        "Both"
        "MobileOnly"
        "StationaryOnly"
        "Unobserved"
    """

    if attacker_data is None:
        attacker_data = {}

    mobile_ids = set(nearby_enemies)
    stationary_ids = set(stationary_enemies)
    observed_ids = mobile_ids | stationary_ids

    # ---------------------------------------------------------
    # Mark previously known attackers as unobserved unless they
    # were already observed during this timestep.
    # ---------------------------------------------------------
    for attacker_name, record in attacker_data.items():

        if record.get("last_seen_time") == current_time:
            continue

        record["observation_status"] = "Unobserved"
        record["observed_by_mobile"] = False
        record["observed_by_stationary"] = False

    # ---------------------------------------------------------
    # Add or update attackers observed during this timestep.
    # ---------------------------------------------------------
    for attacker_name in observed_ids:

        seen_by_mobile = attacker_name in mobile_ids
        seen_by_stationary = attacker_name in stationary_ids

        if seen_by_mobile:
            attacker_position = nearby_enemies[attacker_name]
        else:
            attacker_position = stationary_enemies[attacker_name]

        previous_record = attacker_data.get(attacker_name, {})

        # Preserve observations contributed by another defender
        # during the same timestep.
        if previous_record.get("last_seen_time") == current_time:

            seen_by_mobile = (
                seen_by_mobile
                or previous_record.get(
                    "observed_by_mobile",
                    False,
                )
            )

            seen_by_stationary = (
                seen_by_stationary
                or previous_record.get(
                    "observed_by_stationary",
                    False,
                )
            )

        if seen_by_mobile and seen_by_stationary:
            observation_status = "Both"

        elif seen_by_mobile:
            observation_status = "MobileOnly"

        else:
            observation_status = "StationaryOnly"

        if attacker_name not in attacker_data:

            attacker_data[attacker_name] = {
                "position": attacker_position,
                "last_seen_time": current_time,
                "observation_status": observation_status,
                "Pi": {attacker_position},
                "active": True,
                "removal_reason": None,
                "removal_time": None,
                "observed_by_mobile": seen_by_mobile,
                "observed_by_stationary": seen_by_stationary,
                "belief_update_time": None,
            }

        else:
            record = attacker_data[attacker_name]

            record["position"] = attacker_position
            record["last_seen_time"] = current_time
            record["observation_status"] = observation_status

            # Reactivate the attacker if it is sensed again.
            record["active"] = True
            record["removal_reason"] = None
            record["removal_time"] = None

            record["observed_by_mobile"] = seen_by_mobile
            record["observed_by_stationary"] = seen_by_stationary

            # Exact current observation.
            record["Pi"] = {attacker_position}

    # ---------------------------------------------------------
    # Deactivate attackers that have remained unobserved for T
    # timesteps.
    # ---------------------------------------------------------
    for attacker_name, record in attacker_data.items():

        # Currently observed attackers remain active.
        if record.get("observation_status") != "Unobserved":
            continue

        last_seen_time = record.get("last_seen_time")

        if last_seen_time is None:
            continue

        unobserved_duration = (
            current_time - last_seen_time
        )

        if unobserved_duration >= unobserved_timeout:

            record["active"] = False
            record["removal_reason"] = "unobserved_timeout"
            record["removal_time"] = current_time

    return attacker_data

# Function to update the known flag set by the 
def update_attacker_known_flags(attacker_data,real_flags,flag_sensing_regions,attacker_known_flags):
    """
    Update the set of real flags known by attackers.

    flag_sensing_regions format:
        {
            flag_node: set_of_nodes_from_which_flag_is_detectable
        }

    Returns:
        Updated attacker_known_flags set.
    """

    if attacker_known_flags is None:
        attacker_known_flags = set()
    else:
        attacker_known_flags = set(attacker_known_flags)

    for attacker_name, record in attacker_data.items():

        if record.get("observation_status") == "Unobserved":
            continue

        attacker_position = record.get("position")

        if attacker_position is None:
            continue

        for flag_node in real_flags:

            sensing_region = flag_sensing_regions.get(
                flag_node,
                set(),
            )

            if attacker_position in sensing_region:
                attacker_known_flags.add(flag_node)

    return attacker_known_flags


# Function to update the belifs of the attacker agents...
def update_attacker_beliefs(attacker_data,current_time,graph,defender_positions,mobile_visibility_table,stationary_sensor_positions,stationary_visibility_table):
    # import networkx as nx
    """
    Update each active attacker's belief set Pi(t).

    Parameters
    ----------
    attacker_data:
        Dictionary keyed by attacker ID.

        Each attacker record should contain:
            "position"
            "observation_status"
            "Pi"
            "active"
            "belief_update_time"

    current_time:
        Current timestep t.

    graph:
        Full NetworkX graph.

    defender_positions:
        Current node positions of all defenders.

    mobile_visibility_table:
        Mobile-sensor visibility lookup:

        {
            defender_node: set_of_visible_nodes
        }

    stationary_sensor_positions:
        Candidate/stationary sensor nodes c in V_cand.

    stationary_visibility_table:
        Stationary-sensor visibility lookup:

        {
            sensor_node: set_of_visible_nodes
        }

    Returns
    -------
    attacker_data: Updated attacker dictionary.
    """

    if attacker_data is None:
        return {}

    defender_positions = set(defender_positions)
    stationary_sensor_positions = set(
        stationary_sensor_positions
    )

    # O_obs^D(t): all nodes currently visible to defenders
    # or stationary sensors.
    observed_region = set()

    for defender_position in defender_positions:
        visible_nodes = mobile_visibility_table.get(
            defender_position,
            frozenset(),
        )

        observed_region.update(visible_nodes)

    for sensor_position in stationary_sensor_positions:
        visible_nodes = stationary_visibility_table.get(
            sensor_position,
            frozenset(),
        )

        observed_region.update(visible_nodes)

    for attacker_name, record in attacker_data.items():

        # Update only active attackers.
        if not record.get("active", False):
            continue

        # Prevent multiple updates in the same timestep.
        if record.get("belief_update_time") == current_time:
            continue

        observation_status = record.get(
            "observation_status",
            "Unobserved",
        )

        # Currently observed attacker:
        # Pi_i(t) = {current exact position}.
        if observation_status != "Unobserved":

            attacker_position = record.get("position")

            if attacker_position is not None:
                record["Pi"] = {attacker_position}

            record["belief_update_time"] = current_time
            continue

        # Currently unobserved attacker:
        # Read cached Pi_i(t-1).
        previous_belief = set(
            record.get("Pi", set())
        )

        # Fallback to the last exact position only when Pi is empty.
        if not previous_belief:

            previous_position = record.get("position")

            if previous_position is not None:
                previous_belief = {previous_position}

        # Predicted belief:
        # union of N(v) and {v} for all v in Pi_i(t-1).
        expanded_belief = set()

        for possible_node in previous_belief:

            if possible_node not in graph:
                continue

            expanded_belief.add(possible_node)

            expanded_belief.update(
                graph.neighbors(possible_node)
            )

        # Remove nodes that are currently observable.
        corrected_belief = (expanded_belief- observed_region)

        # If observation pruning removes every possible node,
        # use the unpruned prediction as the fallback.
        if corrected_belief:
            record["Pi"] = corrected_belief
            record["belief_consistency_issue"] = False
        else:
            record["Pi"] = expanded_belief
            record["belief_consistency_issue"] = True

        record["belief_update_time"] = current_time

    return attacker_data


# Function to get the approach nodes for the attacker at given flags...
def get_approach_nodes(attacker_data,graph,defender_positions,mobile_visibility_table,stationary_sensor_positions,stationary_visibility_table):
    """
    Return possible attacker approach nodes.

    If at least one active attacker has a nonempty belief set,
    use the union of active attackers' Pi sets.

    Otherwise, use all graph nodes that are not currently covered
    by mobile defenders or stationary sensors.
    """

    approach_nodes = set()

    # ---------------------------------------------------------
    # First choice: belief sets of active known attackers.
    # ---------------------------------------------------------
    for record in attacker_data.values():

        if record.get("active") is not True:
            continue

        approach_nodes.update(
            record.get("Pi", set())
        )

    if approach_nodes:
        return approach_nodes

    # ---------------------------------------------------------
    # Fallback: no active attacker belief is available.
    # Use all nodes outside current sensor coverage.
    # ---------------------------------------------------------
    observed_region = set()

    # Mobile defender sensing coverage.
    for defender_position in defender_positions:

        visible_nodes = mobile_visibility_table.get(
            defender_position,
            frozenset(),
        )

        observed_region.update(visible_nodes)

    # Stationary sensor coverage.
    for sensor_position in stationary_sensor_positions:

        visible_nodes = stationary_visibility_table.get(
            sensor_position,
            frozenset(),
        )

        observed_region.update(visible_nodes)

    approach_nodes = (
        set(graph.nodes)
        - observed_region
    )

    return approach_nodes


# Function to get the initial defender location when no flag is observed...
def initial_defender_allocation(defender_positions,real_flags,fake_candidates,feasible_bottlenecks,flag_entry_boundaries,
    sensing_capture_nodes,capture_boundaries,sensor_zone_exits,reserve_nodes,belief_search_nodes,apsp):
    """
    Assign defenders when attackers know no real flags.

    Expected defender_positions format:
        {
            defender_name: current_node
        }

    Expected flagwise dictionaries:
        {
            flag_node: set_of_candidate_nodes
        }

    Returns:
        {
            defender_name: {
                "target": target_node,
                "role": role_name,
                "protected_flag": flag_node_or_None,
                "distance": hop_distance
            }
        }
    """

    assignments = {}
    unassigned_defenders = set(defender_positions)
    used_targets = set()

    # ---------------------------------------------------------
    # First protect real flags.
    # ---------------------------------------------------------
    for flag_node in real_flags:

        if not unassigned_defenders:
            break

        target_node = None
        role_name = None

        # Priority 1: bottleneck before the sensing region.
        candidates = (
            set(feasible_bottlenecks.get(flag_node, set()))
            - used_targets
        )

        if candidates:
            target_node = min(
                candidates,
                key=lambda node: min(
                    apsp[defender_positions[defender_name]][node]
                    for defender_name in unassigned_defenders
                ),
            )
            role_name = "BottleneckGuard"

        # Priority 2: sensing-entry boundary.
        if target_node is None:
            candidates = (
                set(flag_entry_boundaries.get(flag_node, set()))
                - used_targets
            )

            if candidates:
                target_node = min(
                    candidates,
                    key=lambda node: min(
                        apsp[defender_positions[defender_name]][node]
                        for defender_name in unassigned_defenders
                    ),
                )
                role_name = "FlagSensingEntryGuard"

        # Priority 3: between sensing and capture regions.
        if target_node is None:
            candidates = (
                set(sensing_capture_nodes.get(flag_node, set()))
                - used_targets
            )

            if candidates:
                target_node = min(
                    candidates,
                    key=lambda node: min(
                        apsp[defender_positions[defender_name]][node]
                        for defender_name in unassigned_defenders
                    ),
                )
                role_name = "SensingCaptureGuard"

        # Priority 4: capture boundary.
        if target_node is None:
            candidates = (
                set(capture_boundaries.get(flag_node, set()))
                - used_targets
            )

            if candidates:
                target_node = min(
                    candidates,
                    key=lambda node: min(
                        apsp[defender_positions[defender_name]][node]
                        for defender_name in unassigned_defenders
                    ),
                )
                role_name = "CaptureBoundaryGuard"

        # No valid protection location for this flag.
        if target_node is None:
            continue

        # Assign the nearest currently unassigned defender.
        best_defender = min(
            unassigned_defenders,
            key=lambda defender_name: apsp[
                defender_positions[defender_name]
            ][target_node],
        )

        distance = apsp[
            defender_positions[best_defender]
        ][target_node]

        assignments[best_defender] = {
            "target": target_node,
            "role": role_name,
            "protected_flag": flag_node,
            "distance": distance,
        }

        unassigned_defenders.remove(best_defender)
        used_targets.add(target_node)

    # ---------------------------------------------------------
    # Assign remaining defenders to secondary locations.
    # ---------------------------------------------------------
    secondary_groups = [
        ("FakeCandidateGuard", fake_candidates),
        ("SensorZoneExitGuard", sensor_zone_exits),
        ("Reserve", reserve_nodes),
        ("BeliefSearch", belief_search_nodes),
    ]

    for role_name, target_nodes in secondary_groups:

        available_targets = (
            set(target_nodes)
            - used_targets
        )

        while unassigned_defenders and available_targets:

            best_defender = None
            best_target = None
            best_distance = float("inf")

            for defender_name in unassigned_defenders:

                defender_node = defender_positions[
                    defender_name
                ]

                for target_node in available_targets:

                    try:
                        distance = apsp[
                            defender_node
                        ][target_node]
                    except (KeyError, TypeError):
                        continue

                    if distance < best_distance:
                        best_distance = distance
                        best_defender = defender_name
                        best_target = target_node

            # No reachable defender-target pair remains.
            if best_defender is None:
                break

            assignments[best_defender] = {
                "target": best_target,
                "role": role_name,
                "protected_flag": None,
                "distance": best_distance,
            }

            unassigned_defenders.remove(best_defender)
            available_targets.remove(best_target)
            used_targets.add(best_target)

    # ---------------------------------------------------------
    # Any still-unassigned defender stays at its current node.
    # ---------------------------------------------------------
    for defender_name in unassigned_defenders:

        current_node = defender_positions[
            defender_name
        ]

        assignments[defender_name] = {
            "target": current_node,
            "role": "Reserve",
            "protected_flag": None,
            "distance": 0,
        }

    return assignments


#########################################################################
#             Routine to get immidate mobile tage tasks...
#########################################################################

# Function to generate the immediate mobile tag tasks based on defender reachibility...
def generate_immediate_mobile_tag_tasks(attacker_data,defender_positions,
    mobile_visibility_table,graph,tagging_radius,apsp):
    """
    Generate immediate mobile-tag tasks.

    For each mobile-visible active attacker:

    1. Compute the attacker's possible next nodes:
           R_next = N(attacker_position) union {attacker_position}

    2. Find defenders that currently see that attacker:
           D_vis

    3. For every defender's possible next move u, compute:
           T_ji(u) = {
               x in R_next :
               distance(u, x) <= tagging_radius
           }

    4. Remove dominated defender moves.

    5. Create:
           GuaranteedTag
       when one move covers every possible attacker next node.

       Otherwise, store:
           NondominatedTagMoves

    Parameters
    ----------
    attacker_data:
        Attacker observation and belief dictionary.

    defender_positions:
        Dictionary:
            {
                defender_name: current_node
            }

    mobile_visibility_table:
        Dictionary:
            {
                defender_node: set_of_nodes_visible_from_that_node
            }

    graph:
        NetworkX graph.

    tagging_radius:
        Tagging radius in hops.

    apsp:
        All-pairs shortest-path dictionary.

    Returns
    -------
    tag_tasks:
        List of tag-task dictionaries.
    """

    tag_tasks = []

    for attacker_name, record in attacker_data.items():

        # Only active attackers are considered.
        if record.get("active") is not True:
            continue

        # This section is only for attackers visible through
        # at least one mobile defender sensor.
        if record.get("observation_status") not in {
            "MobileOnly",
            "Both",
        }:
            continue

        attacker_position = record.get("position")

        if attacker_position is None:
            continue

        if attacker_position not in graph:
            continue

        # -----------------------------------------------------
        # Line 85:
        # R_next_i(t) = N(v_ai(t)) union {v_ai(t)}
        # -----------------------------------------------------
        attacker_next_nodes = set(
            graph.neighbors(attacker_position)
        )
        attacker_next_nodes.add(attacker_position)

        # -----------------------------------------------------
        # Find D_vis_i(t):
        # defenders whose mobile sensing region contains the
        # attacker's current node.
        # -----------------------------------------------------
        visible_defenders = {}

        for defender_name, defender_position in (
            defender_positions.items()
        ):

            visible_nodes = mobile_visibility_table.get(
                defender_position,
                frozenset(),
            )

            if attacker_position in visible_nodes:
                visible_defenders[
                    defender_name
                ] = defender_position

        # -----------------------------------------------------
        # Lines 86-96:
        # Evaluate each mobile-visible defender.
        # -----------------------------------------------------
        for defender_name, defender_position in (
            visible_defenders.items()
        ):

            if defender_position not in graph:
                continue

            # Defender can move to one neighbor or stay.
            defender_moves = set(
                graph.neighbors(defender_position)
            )
            defender_moves.add(defender_position)

            move_coverage = {}

            # -------------------------------------------------
            # Line 88:
            # T_ji(u,t) = attacker next nodes taggable from u.
            # -------------------------------------------------
            for move_node in defender_moves:

                covered_attacker_nodes = set()

                for attacker_next_node in attacker_next_nodes:

                    distance = apsp.get(
                        move_node,
                        {},
                    ).get(
                        attacker_next_node,
                        float("inf"),
                    )

                    if distance <= tagging_radius:
                        covered_attacker_nodes.add(
                            attacker_next_node
                        )

                # Moves covering no possible attacker node are
                # not useful.
                if covered_attacker_nodes:
                    move_coverage[move_node] = (
                        covered_attacker_nodes
                    )

            if not move_coverage:
                continue

            # -------------------------------------------------
            # Line 90:
            # Remove dominated tag moves.
            #
            # Move u1 is dominated when another move u2 covers
            # every node covered by u1 and at least one more.
            # -------------------------------------------------
            nondominated_moves = {}

            for move_node, covered_nodes in (
                move_coverage.items()
            ):

                dominated = False

                for other_node, other_covered_nodes in (
                    move_coverage.items()
                ):

                    if other_node == move_node:
                        continue

                    if (
                        covered_nodes
                        < other_covered_nodes
                    ):
                        dominated = True
                        break

                if not dominated:
                    nondominated_moves[
                        move_node
                    ] = covered_nodes

            # -------------------------------------------------
            # Lines 91-92:
            # Guaranteed tag if a move covers all possible
            # attacker next nodes.
            # -------------------------------------------------
            guaranteed_moves = []

            for move_node, covered_nodes in (
                nondominated_moves.items()
            ):

                if covered_nodes == attacker_next_nodes:
                    guaranteed_moves.append(move_node)

            if guaranteed_moves:

                # Deterministic choice when several guaranteed
                # moves exist. Prefer staying, otherwise the
                # smallest node ID.
                if defender_position in guaranteed_moves:
                    selected_move = defender_position
                else:
                    selected_move = min(guaranteed_moves)

                tag_tasks.append({
                    "type": "GuaranteedTag",
                    "defender": defender_name,
                    "attacker": attacker_name,
                    "target": selected_move,
                    "attacker_position": attacker_position,
                    "attacker_next_nodes": set(
                        attacker_next_nodes
                    ),
                    "covered_nodes": set(
                        attacker_next_nodes
                    ),
                })

            # -------------------------------------------------
            # Lines 93-94:
            # No guaranteed tag. Store all nondominated moves.
            # -------------------------------------------------
            else:
                tag_tasks.append({
                    "type": "NondominatedTagMoves",
                    "defender": defender_name,
                    "attacker": attacker_name,
                    "attacker_position": attacker_position,
                    "attacker_next_nodes": set(
                        attacker_next_nodes
                    ),
                    "moves": {
                        move_node: set(covered_nodes)
                        for move_node, covered_nodes
                        in nondominated_moves.items()
                    },
                })

    return tag_tasks


#########################################################################
#             Routine for classifying threat detection....
#########################################################################

# Function to get the graph distance between the soursce and target nodes...
def get_graph_distance(source,target,graph,apsp=None):
    import networkx as nx
    """
    Return shortest-path distance between two nodes.
    Return infinity when no path exists.
    """

    if source == target:
        return 0

    if apsp is not None:
        try:
            return apsp[source][target]
        except (KeyError, TypeError):
            pass

    try:
        return nx.shortest_path_length(
            graph,
            source=source,
            target=target,
        )
    except (
        nx.NetworkXNoPath,
        nx.NodeNotFound,
    ):
        return float("inf")
    

# Function to get the beleif set path to target region...
def belief_has_path_to_region(belief_nodes,target_region,graph,apsp=None):
    """
    Return True when at least one node in Pi has a feasible
    graph path to at least one node in the target region.
    """

    if not belief_nodes or not target_region:
        return False

    for belief_node in belief_nodes:

        for target_node in target_region:

            distance = get_graph_distance(
                source=belief_node,
                target=target_node,
                graph=graph,
                apsp=apsp,
            )

            if distance < float("inf"):
                return True

    return False


# Function to get the threat classfication list to defender teeam based in the active attacker candidate flags...
def classify_attacker_threats(attacker_data,F_A_known,F_A_hidden,capture_regions,flag_sensing_regions,fake_candidates,fake_alarm_radius,graph,apsp=None):
    """
    Classify threats generated by active attackers.

    Threat types:
        KnownRealThreat
        HiddenRealDiscoveryThreat
        HiddenRealCaptureThreat
        FakeCandidateAlarm

    Parameters
    ----------
    attacker_data:
        {
            attacker_name: {
                "position": node,
                "observation_status": status,
                "Pi": set_of_possible_nodes,
                "active": bool
            }
        }

    F_A_known:
        Real flags already known to attackers.

    F_A_hidden:
        Real flags still hidden from attackers.

    capture_regions:
        {
            flag_node: set_of_nodes_in_capture_region
        }

    flag_sensing_regions:
        {
            flag_node: set_of_nodes_in_flag_sensing_region
        }

    fake_candidates:
        Iterable of fake flag nodes.

    fake_alarm_radius:
        Maximum hop distance for "observed near fake candidate".

    graph:
        NetworkX graph.

    apsp:
        Optional all-pairs shortest-path dictionary.

    Returns
    -------
    threats:
        List of threat dictionaries.
    """

    threats = []

    F_A_known = set(F_A_known)
    F_A_hidden = set(F_A_hidden)
    fake_candidates = set(fake_candidates)

    for attacker_name, record in attacker_data.items():

        # Ignore inactive attackers.
        if record.get("active") is not True:
            continue

        belief_nodes = set(record.get("Pi", set()))

        # If Pi is unavailable but the attacker is currently observed,
        # use its exact observed position.
        if not belief_nodes:
            attacker_position = record.get("position")

            if attacker_position is not None:
                belief_nodes = {attacker_position}

        if not belief_nodes:
            continue

        # =====================================================
        # Known real-flag threats.
        # =====================================================

        for flag_node in F_A_known:

            capture_region = set(
                capture_regions.get(flag_node, set())
            )

            if belief_has_path_to_region(
                belief_nodes=belief_nodes,
                target_region=capture_region,
                graph=graph,
                apsp=apsp,
            ):
                threats.append({
                    "type": "KnownRealThreat",
                    "attacker": attacker_name,
                    "flag": flag_node,
                    "source_nodes": set(belief_nodes),
                    "target_region": set(capture_region),
                })

        # =====================================================
        # Hidden real-flag threats.
        # =====================================================

        for flag_node in F_A_hidden:

            sensing_region = set(
                flag_sensing_regions.get(flag_node, set())
            )

            capture_region = set(
                capture_regions.get(flag_node, set())
            )

            if belief_has_path_to_region(
                belief_nodes=belief_nodes,
                target_region=sensing_region,
                graph=graph,
                apsp=apsp,
            ):
                threats.append({
                    "type": "HiddenRealDiscoveryThreat",
                    "attacker": attacker_name,
                    "flag": flag_node,
                    "source_nodes": set(belief_nodes),
                    "target_region": set(sensing_region),
                })

            if belief_has_path_to_region(
                belief_nodes=belief_nodes,
                target_region=capture_region,
                graph=graph,
                apsp=apsp,
            ):
                threats.append({
                    "type": "HiddenRealCaptureThreat",
                    "attacker": attacker_name,
                    "flag": flag_node,
                    "source_nodes": set(belief_nodes),
                    "target_region": set(capture_region),
                })

        # =====================================================
        # Fake candidate alarms.
        # Only create these when the attacker is currently
        # observed, because line 60 says "is observed near c".
        # =====================================================

        if record.get("observation_status") != "Unobserved":

            attacker_position = record.get("position")

            if attacker_position is not None:

                for fake_node in fake_candidates:

                    distance = get_graph_distance(
                        source=attacker_position,
                        target=fake_node,
                        graph=graph,
                        apsp=apsp,
                    )

                    if distance <= fake_alarm_radius:
                        threats.append({
                            "type": "FakeCandidateAlarm",
                            "attacker": attacker_name,
                            "candidate": fake_node,
                            "attacker_position": attacker_position,
                            "distance": distance,
                        })

    return threats



######################################################################
# Routine to annotate the threats with different tags/marks...
######################################################################

def precompute_tag_neighborhoods(boundary_dictionaries,apsp,tagging_radius):
    if boundary_dictionaries is None:
        return {}

    all_boundary_nodes = set()

    for boundary_dictionary in boundary_dictionaries:

        if boundary_dictionary is None:
            continue

        for boundary_nodes in boundary_dictionary.values():
            all_boundary_nodes.update(boundary_nodes)

    tag_neighborhoods = {}

    for boundary_node in all_boundary_nodes:

        tag_neighborhoods[boundary_node] = {
            node
            for node in apsp
            if apsp.get(node, {}).get(
                boundary_node,
                float("inf"),
            ) <= tagging_radius
        }

    return tag_neighborhoods


# Function to get capture prevention feasibility mark/tag...
def mark_capture_prevention_feasibility(threats,attacker_data,defender_positions,capture_boundaries,tag_neighborhoods,apsp):
    """
    Add capture-prevention feasibility information to real-flag
    capture threats.

    Processes:
        "KnownRealThreat"
        "HiddenRealCaptureThreat"
    """

    capture_threat_types = {
        "KnownRealThreat",
        "HiddenRealCaptureThreat",
    }

    for threat in threats:

        if threat.get("type") not in capture_threat_types:
            continue

        attacker_name = threat.get("attacker")
        flag_node = threat.get("flag")

        attacker_record = attacker_data.get(
            attacker_name,
            {},
        )

        if attacker_record.get("active") is not True:
            continue

        belief_nodes = set(
            attacker_record.get("Pi", set())
        )

        if not belief_nodes:
            continue

        boundary_nodes = set(
            capture_boundaries.get(
                flag_node,
                set(),
            )
        )

        boundary_results = {}

        delta_best = float("-inf")
        best_defender = None
        best_boundary = None
        best_tag_node = None

        feasible_defenders = set()

        for boundary_node in boundary_nodes:

            # tau_A_i(f, y, t)
            attacker_arrival = min(
                (
                    apsp.get(source_node, {}).get(
                        boundary_node,
                        float("inf"),
                    )
                    for source_node in belief_nodes
                ),
                default=float("inf"),
            )

            if attacker_arrival == float("inf"):
                continue

            tagging_nodes = set(
                tag_neighborhoods.get(
                    boundary_node,
                    set(),
                )
            )

            defender_results = {}

            for defender_name, defender_node in (
                defender_positions.items()
            ):

                defender_arrival = float("inf")
                selected_tag_node = None

                for tag_node in tagging_nodes:

                    distance = apsp.get(
                        defender_node,
                        {},
                    ).get(
                        tag_node,
                        float("inf"),
                    )

                    if distance < defender_arrival:
                        defender_arrival = distance
                        selected_tag_node = tag_node

                if defender_arrival == float("inf"):
                    continue

                margin = (
                    attacker_arrival
                    - defender_arrival
                )

                feasible = margin >= 0

                defender_results[defender_name] = {
                    "arrival": defender_arrival,
                    "margin": margin,
                    "tag_node": selected_tag_node,
                    "feasible": feasible,
                }

                if feasible:
                    feasible_defenders.add(
                        defender_name
                    )

                if margin > delta_best:
                    delta_best = margin
                    best_defender = defender_name
                    best_boundary = boundary_node
                    best_tag_node = selected_tag_node

            boundary_results[boundary_node] = {
                "attacker_arrival": attacker_arrival,
                "defenders": defender_results,
            }

        if delta_best == float("-inf"):
            delta_best = None

        threat["capture_prevention"] = {
            "boundary_results": boundary_results,
            "delta_best": delta_best,
            "best_defender": best_defender,
            "best_boundary": best_boundary,
            "best_tag_node": best_tag_node,
            "feasible_defenders": feasible_defenders,
            "feasible": bool(feasible_defenders),
        }

    return threats


# Function to get critical last capture prevention feasibility mark/tag...
def mark_critical_last_feasible_threats(threats):
    """
    Mark real-flag threats that are feasible now but become
    infeasible after waiting one timestep.

    Processes:
        "KnownRealThreat"
        "HiddenRealCaptureThreat"

    Assumption for waiting:
        - attacker advances one hop;
        - defenders do not move toward the threat this timestep.
    """

    real_flag_threat_types = {
        "KnownRealThreat",
        "HiddenRealCaptureThreat",
    }

    for threat in threats:

        if threat.get("type") not in real_flag_threat_types:
            continue

        capture_data = threat.get("capture_prevention")

        if not capture_data:
            continue

        boundary_results = capture_data.get(
            "boundary_results",
            {},
        )

        delta_best = capture_data.get("delta_best")

        delta_wait_best = float("-inf")
        wait_best_defender = None
        wait_best_boundary = None
        wait_best_tag_node = None

        # Predict the best margin after waiting one timestep.
        for boundary_node, boundary_data in boundary_results.items():

            attacker_arrival = boundary_data.get(
                "attacker_arrival",
                float("inf"),
            )

            if attacker_arrival == float("inf"):
                continue

            # Attacker may move one hop closer during the wait.
            attacker_arrival_after_wait = max(
                0,
                attacker_arrival - 1,
            )

            for defender_name, defender_data in (
                boundary_data.get("defenders", {}).items()
            ):

                defender_arrival = defender_data.get(
                    "arrival",
                    float("inf"),
                )

                if defender_arrival == float("inf"):
                    continue

                delta_wait = (
                    attacker_arrival_after_wait
                    - defender_arrival
                )

                if delta_wait > delta_wait_best:
                    delta_wait_best = delta_wait
                    wait_best_defender = defender_name
                    wait_best_boundary = boundary_node
                    wait_best_tag_node = defender_data.get(
                        "tag_node"
                    )

        if delta_wait_best == float("-inf"):
            delta_wait_best = None

        critical = (
            delta_best is not None
            and delta_wait_best is not None
            and delta_best >= 0
            and delta_wait_best < 0
        )

        threat["critical_last_feasible"] = {
            "is_critical": critical,
            "delta_best_now": delta_best,
            "delta_best_after_wait": delta_wait_best,
            "best_defender_after_wait": wait_best_defender,
            "best_boundary_after_wait": wait_best_boundary,
            "best_tag_node_after_wait": wait_best_tag_node,
        }

    return threats

# Function to get speceific bottelneack threats to real flags...
def add_threat_specific_bottlenecks(threats,attacker_data,defender_positions,capture_regions,graph,apsp,path_cache=None):
    import networkx as nx
    """
    Add threat-specific bottleneck information to real-flag threats.

    Processes:
        "KnownRealThreat"
        "HiddenRealCaptureThreat"

    defender_positions format:
        {
            defender_name: current_node
        }

    capture_regions format:
        {
            flag_node: set_of_capture_region_nodes
        }
    """

    if path_cache is None:
        path_cache = {}

    real_flag_threat_types = {
        "KnownRealThreat",
        "HiddenRealCaptureThreat",
    }

    for threat in threats:

        if threat.get("type") not in real_flag_threat_types:
            continue

        attacker_name = threat.get("attacker")
        flag_node = threat.get("flag")

        attacker_record = attacker_data.get(
            attacker_name,
            {},
        )

        if attacker_record.get("active") is not True:
            continue

        belief_nodes = set(
            attacker_record.get("Pi", set())
        )

        capture_region = set(
            capture_regions.get(flag_node, set())
        )

        belief_nodes = {
            node
            for node in belief_nodes
            if node in graph
        }

        capture_region = {
            node
            for node in capture_region
            if node in graph
        }

        if not belief_nodes or not capture_region:
            threat["threat_bottlenecks"] = {
                "route_subgraph_nodes": set(),
                "route_subgraph_edges": set(),
                "candidate_bottlenecks": set(),
                "retained_bottlenecks": {},
            }
            continue

        # -----------------------------------------------------
        # Lines 99:
        # Construct a feasible-route subgraph from Pi_i(t)
        # to the capture region C_f.
        #
        # Here, "feasible routes" are represented by the union
        # of shortest paths from every belief node to its nearest
        # reachable capture-region node.
        # -----------------------------------------------------

        route_nodes = set()
        route_edges = set()

        for belief_node in belief_nodes:

            nearest_capture_distance = float("inf")
            nearest_capture_nodes = []

            for capture_node in capture_region:

                distance = apsp.get(
                    belief_node,
                    {},
                ).get(
                    capture_node,
                    float("inf"),
                )

                if distance < nearest_capture_distance:
                    nearest_capture_distance = distance
                    nearest_capture_nodes = [capture_node]

                elif distance == nearest_capture_distance:
                    nearest_capture_nodes.append(capture_node)

            if nearest_capture_distance == float("inf"):
                continue

            for capture_node in nearest_capture_nodes:

                # PERF: memoize by (source, target).
                # `graph` never changes during a game, so shortest_path for
                # the same pair always returns the same path -- caching
                # this (including the "no path exists" case) across ticks
                # avoids redundant BFS work for belief/capture nodes seen
                # before, without changing which path is returned.
                _path_key = (belief_node, capture_node)
                if _path_key in path_cache:
                    path = path_cache[_path_key]
                else:
                    try:
                        path = nx.shortest_path(
                            graph,
                            source=belief_node,
                            target=capture_node,
                        )
                    except (
                        nx.NetworkXNoPath,
                        nx.NodeNotFound,
                    ):
                        path = None
                    path_cache[_path_key] = path

                if path is None:
                    continue

                route_nodes.update(path)

                for index in range(len(path) - 1):
                    route_edges.add(
                        (path[index], path[index + 1])
                    )

        if not route_nodes:
            threat["threat_bottlenecks"] = {
                "route_subgraph_nodes": set(),
                "route_subgraph_edges": set(),
                "candidate_bottlenecks": set(),
                "retained_bottlenecks": {},
            }
            continue

        # PERF: route_subgraph/bottleneck_graph are
        # only ever read from below (a single nx.articulation_points()
        # call), never mutated -- confirmed by tracing every reference to
        # both names in this file. articulation_points() only needs graph
        # *topology*, so a lightweight view (as_view=True / no .copy())
        # gives the exact same node set as a full deep-copied graph, at a
        # fraction of the cost (no per-edge/node attribute dict copying).
        # Verified empirically: same articulation_points() output on a
        # real map graph, copy vs. view, before applying this here.
        route_subgraph = graph.subgraph(route_nodes)

        # Articulation-point routines require an undirected graph.
        if route_subgraph.is_directed():
            bottleneck_graph = route_subgraph.to_undirected(as_view=True)
        else:
            bottleneck_graph = route_subgraph

        # -----------------------------------------------------
        # Lines 100-101:
        # Candidate bottlenecks are articulation points in the
        # threat-specific route subgraph.
        # -----------------------------------------------------

        candidate_bottlenecks = set(
            nx.articulation_points(
                bottleneck_graph
            )
        )

        # Do not use the attacker's possible source nodes or
        # capture-region nodes themselves as bottlenecks.
        candidate_bottlenecks -= belief_nodes
        candidate_bottlenecks -= capture_region

        retained_bottlenecks = {}

        # -----------------------------------------------------
        # Lines 102-108:
        # Compare attacker and defender arrival times.
        # -----------------------------------------------------

        for bottleneck_node in candidate_bottlenecks:

            attacker_arrival = min(
                (
                    apsp.get(
                        belief_node,
                        {},
                    ).get(
                        bottleneck_node,
                        float("inf"),
                    )
                    for belief_node in belief_nodes
                ),
                default=float("inf"),
            )

            if attacker_arrival == float("inf"):
                continue

            defender_results = {}
            feasible_defenders = set()

            for defender_name, defender_node in (
                defender_positions.items()
            ):

                defender_arrival = apsp.get(
                    defender_node,
                    {},
                ).get(
                    bottleneck_node,
                    float("inf"),
                )

                if defender_arrival == float("inf"):
                    continue

                margin = (
                    attacker_arrival
                    - defender_arrival
                )

                feasible = margin >= 0

                defender_results[defender_name] = {
                    "arrival": defender_arrival,
                    "margin": margin,
                    "feasible": feasible,
                }

                if feasible:
                    feasible_defenders.add(
                        defender_name
                    )

            # Retain b only if at least one defender can arrive
            # no later than the attacker.
            if not feasible_defenders:
                continue

            best_defender = max(
                feasible_defenders,
                key=lambda defender_name: (
                    defender_results[
                        defender_name
                    ]["margin"],
                    -defender_results[
                        defender_name
                    ]["arrival"],
                ),
            )

            retained_bottlenecks[bottleneck_node] = {
                "attacker_arrival": attacker_arrival,
                "defenders": defender_results,
                "feasible_defenders": feasible_defenders,
                "best_defender": best_defender,
                "best_margin": defender_results[
                    best_defender
                ]["margin"],

                # One defender blocking this bottleneck can tag
                # at most one attacker before being removed.
                "tag_capacity": 1,
            }

        threat["threat_bottlenecks"] = {
            "route_subgraph_nodes": route_nodes,
            "route_subgraph_edges": route_edges,
            "candidate_bottlenecks": candidate_bottlenecks,
            "retained_bottlenecks": retained_bottlenecks,
            "has_feasible_bottleneck": bool(
                retained_bottlenecks
            ),
        }

    return threats




#################################################################################
#        Routine to analysize the multiple attacker at same known flag...
#################################################################################

# Fucntion to analysize multiple attacker at known flag....
def analyze_multiple_attackers_at_known_flags(threats,attacker_data,defender_positions,known_real_flags,capture_regions,
    capture_boundaries,apsp,simultaneous_window=1):
    """
    Analyze multiple attackers threatening each known real flag.

    Returns:
        {
            flag_node: {
                "threatening_attackers": set(),
                "attacker_arrivals": {},
                "arrival_groups": [],
                "candidate_defenders": set(),
                "minimum_defenders": int or None,
                "preventable": bool,
            }
        }

    This is a conservative first version:
    - groups attackers by similar capture-entry arrival times;
    - assumes one defender has one tag capacity;
    - estimates the minimum number of defenders required from
      the maximum simultaneous attacker group.
    """

    known_real_flags = set(known_real_flags)

    result = {}

    # ---------------------------------------------------------
    # Lines 110-111:
    # Collect attackers threatening each known real flag.
    # ---------------------------------------------------------
    for flag_node in known_real_flags:

        threatening_attackers = set()

        for threat in threats:

            if threat.get("type") != "KnownRealThreat":
                continue

            if threat.get("flag") != flag_node:
                continue

            attacker_name = threat.get("attacker")

            if attacker_data.get(
                attacker_name,
                {},
            ).get("active") is True:
                threatening_attackers.add(attacker_name)

        result[flag_node] = {
            "threatening_attackers": threatening_attackers,
            "attacker_arrivals": {},
            "arrival_groups": [],
            "candidate_defenders": set(),
            "minimum_defenders": 0,
            "preventable": True,
        }

        if not threatening_attackers:
            continue

        boundary_nodes = set(
            capture_boundaries.get(flag_node, set())
        )

        if not boundary_nodes:
            boundary_nodes = set(
                capture_regions.get(flag_node, set())
            )

        # -----------------------------------------------------
        # Line 112:
        # Compute earliest attacker arrival to capture entry.
        # -----------------------------------------------------
        attacker_arrivals = {}

        for attacker_name in threatening_attackers:

            belief_nodes = set(
                attacker_data[
                    attacker_name
                ].get("Pi", set())
            )

            best_arrival = float("inf")
            best_boundary = None

            for belief_node in belief_nodes:
                for boundary_node in boundary_nodes:

                    distance = apsp.get(
                        belief_node,
                        {},
                    ).get(
                        boundary_node,
                        float("inf"),
                    )

                    if distance < best_arrival:
                        best_arrival = distance
                        best_boundary = boundary_node

            if best_arrival < float("inf"):
                attacker_arrivals[attacker_name] = {
                    "arrival": best_arrival,
                    "boundary": best_boundary,
                }

        result[flag_node][
            "attacker_arrivals"
        ] = attacker_arrivals

        # -----------------------------------------------------
        # Line 113:
        # Group attackers arriving within simultaneous_window.
        # -----------------------------------------------------
        ordered_attackers = sorted(
            attacker_arrivals,
            key=lambda attacker_name: (
                attacker_arrivals[
                    attacker_name
                ]["arrival"],
                str(attacker_name),
            ),
        )

        arrival_groups = []

        for attacker_name in ordered_attackers:

            arrival = attacker_arrivals[
                attacker_name
            ]["arrival"]

            if not arrival_groups:
                arrival_groups.append({
                    "reference_arrival": arrival,
                    "attackers": [attacker_name],
                })
                continue

            current_group = arrival_groups[-1]

            if (
                arrival
                - current_group["reference_arrival"]
                <= simultaneous_window
            ):
                current_group[
                    "attackers"
                ].append(attacker_name)
            else:
                arrival_groups.append({
                    "reference_arrival": arrival,
                    "attackers": [attacker_name],
                })

        result[flag_node][
            "arrival_groups"
        ] = arrival_groups

        # -----------------------------------------------------
        # Find defenders feasible for at least one threat to
        # this flag using previous capture-prevention results.
        # -----------------------------------------------------
        candidate_defenders = set()

        for threat in threats:

            if threat.get("type") != "KnownRealThreat":
                continue

            if threat.get("flag") != flag_node:
                continue

            capture_data = threat.get(
                "capture_prevention",
                {},
            )

            candidate_defenders.update(
                capture_data.get(
                    "feasible_defenders",
                    set(),
                )
            )

        result[flag_node][
            "candidate_defenders"
        ] = candidate_defenders

        # -----------------------------------------------------
        # Lines 114-120:
        # Conservative first approximation.
        #
        # Each defender has one tag capacity. Therefore, the
        # largest simultaneous attacker group determines the
        # minimum defender count.
        # -----------------------------------------------------
        maximum_simultaneous_attackers = max(
            (
                len(group["attackers"])
                for group in arrival_groups
            ),
            default=0,
        )

        minimum_defenders = (
            maximum_simultaneous_attackers
        )

        result[flag_node][
            "minimum_defenders"
        ] = minimum_defenders

        result[flag_node]["preventable"] = (
            len(candidate_defenders)
            >= minimum_defenders
        )

    return result



##############################################################################
#            Routine to generate the defender candidate tasks...
##############################################################################
def generate_defender_candidate_tasks(threats,immediate_tag_tasks,known_flag_multi_attacker_analysis,hidden_real_flags,
    capture_entry_dictionary,flag_sensing_entry_dictionary=None,fake_candidate_tasks=None,search_tasks=None,reserve_tasks=None):
    """
    Convert completed defender analyses into candidate task records.

    This function generates tasks only.
    It does not perform the final defender assignment.

    Discovery-prevention tasks contain:
        "target": None
        "candidate_targets": set_of_sensing_entry_nodes

    The final target and eligible defenders are determined later
    when feasible defender-task pairs are constructed.
    """

    candidate_tasks = []
    task_id = 0

    hidden_real_flags = set(hidden_real_flags)

    if flag_sensing_entry_dictionary is None:
        flag_sensing_entry_dictionary = {}

    if fake_candidate_tasks is None:
        fake_candidate_tasks = []

    if search_tasks is None:
        search_tasks = []

    if reserve_tasks is None:
        reserve_tasks = []

    # =========================================================
    # Priority 1:
    # Critical last-feasible capture-prevention tasks
    # =========================================================

    for threat in threats:

        critical_data = threat.get(
            "critical_last_feasible",
            {},
        )

        if not critical_data.get(
            "is_critical",
            False,
        ):
            continue

        capture_data = threat.get(
            "capture_prevention",
            {},
        )

        target = capture_data.get(
            "best_tag_node"
        )

        if target is None:
            target = capture_data.get(
                "best_boundary"
            )

        feasible_defenders = set(
            capture_data.get(
                "feasible_defenders",
                set(),
            )
        )

        if target is None:
            continue

        if not feasible_defenders:
            continue

        candidate_tasks.append({
            "task_id": task_id,
            "type": "CriticalLastFeasible",
            "priority_rank": 1,
            "attacker": threat.get("attacker"),
            "flag": threat.get("flag"),
            "target": target,
            "eligible_defenders": feasible_defenders,
            "required_defenders": 1,
            "critical": True,
            "threat_type": threat.get("type"),
            "best_boundary": capture_data.get(
                "best_boundary"
            ),
            "attacker_defender_margin": (
                capture_data.get("delta_best")
            ),
            "source": "critical_threat_analysis",
        })

        task_id += 1

    # =========================================================
    # Priority 2:
    # Guaranteed immediate mobile-tag tasks
    # =========================================================

    for immediate_task in immediate_tag_tasks:

        if (
            immediate_task.get("type")
            != "GuaranteedTag"
        ):
            continue

        defender_name = immediate_task.get(
            "defender"
        )

        target = immediate_task.get(
            "target"
        )

        if defender_name is None:
            continue

        if target is None:
            continue

        candidate_tasks.append({
            "task_id": task_id,
            "type": "TagVisible",
            "priority_rank": 2,
            "attacker": immediate_task.get(
                "attacker"
            ),
            "flag": None,
            "target": target,
            "eligible_defenders": {
                defender_name
            },
            "required_defenders": 1,
            "critical": False,
            "attacker_position": (
                immediate_task.get(
                    "attacker_position"
                )
            ),
            "attacker_next_nodes": set(
                immediate_task.get(
                    "attacker_next_nodes",
                    set(),
                )
            ),
            "covered_nodes": set(
                immediate_task.get(
                    "covered_nodes",
                    set(),
                )
            ),
            "source": "immediate_mobile_tag",
        })

        task_id += 1

    # =========================================================
    # Priority 3:
    # Known-real multi-attacker protection
    # =========================================================

    for flag_node, flag_analysis in (
        known_flag_multi_attacker_analysis.items()
    ):

        threatening_attackers = set(
            flag_analysis.get(
                "threatening_attackers",
                set(),
            )
        )

        if not threatening_attackers:
            continue

        eligible_defenders = set(
            flag_analysis.get(
                "candidate_defenders",
                set(),
            )
        )

        minimum_defenders = flag_analysis.get(
            "minimum_defenders",
            1,
        )

        if minimum_defenders is None:
            minimum_defenders = 1

        candidate_tasks.append({
            "task_id": task_id,
            "type": "ProtectKnownReal",
            "priority_rank": 3,
            "attacker": None,
            "attackers": threatening_attackers,
            "flag": flag_node,
            "target": flag_node,
            "eligible_defenders": eligible_defenders,
            "required_defenders": minimum_defenders,
            "critical": not flag_analysis.get(
                "preventable",
                True,
            ),
            "attacker_arrivals": (
                flag_analysis.get(
                    "attacker_arrivals",
                    {},
                )
            ),
            "arrival_groups": (
                flag_analysis.get(
                    "arrival_groups",
                    [],
                )
            ),
            "source": (
                "multi_attacker_known_flag_analysis"
            ),
        })

        task_id += 1

    # =========================================================
    # Priorities 3 and 4:
    # Threat-specific bottleneck tasks
    #
    # KnownRealThreat         -> priority 3
    # HiddenRealCaptureThreat -> priority 4
    # =========================================================

    for threat in threats:

        threat_type = threat.get("type")

        if threat_type not in {
            "KnownRealThreat",
            "HiddenRealCaptureThreat",
        }:
            continue

        attacker_name = threat.get(
            "attacker"
        )

        flag_node = threat.get(
            "flag"
        )

        if (
            threat_type
            == "HiddenRealCaptureThreat"
            and flag_node not in hidden_real_flags
        ):
            continue

        bottleneck_data = threat.get(
            "threat_bottlenecks",
            {},
        )

        retained_bottlenecks = (
            bottleneck_data.get(
                "retained_bottlenecks",
                {},
            )
        )

        if threat_type == "KnownRealThreat":
            task_type = "BlockThreatCut"
            priority_rank = 3
            source = (
                "known_real_threat_bottleneck"
            )

        else:
            task_type = "ProtectHiddenReal"
            priority_rank = 4
            source = (
                "hidden_real_threat_bottleneck"
            )

        for bottleneck_node, bottleneck_result in (
            retained_bottlenecks.items()
        ):

            feasible_defenders = set(
                bottleneck_result.get(
                    "feasible_defenders",
                    set(),
                )
            )

            if not feasible_defenders:
                continue

            candidate_tasks.append({
                "task_id": task_id,
                "type": task_type,
                "subtype": "BlockThreatCut",
                "priority_rank": priority_rank,
                "attacker": attacker_name,
                "flag": flag_node,
                "target": bottleneck_node,
                "eligible_defenders": (
                    feasible_defenders
                ),
                "required_defenders": 1,
                "tag_capacity": (
                    bottleneck_result.get(
                        "tag_capacity",
                        1,
                    )
                ),
                "critical": False,
                "attacker_arrival": (
                    bottleneck_result.get(
                        "attacker_arrival"
                    )
                ),
                "best_defender": (
                    bottleneck_result.get(
                        "best_defender"
                    )
                ),
                "best_margin": (
                    bottleneck_result.get(
                        "best_margin"
                    )
                ),
                "source": source,
            })

            task_id += 1

    # =========================================================
    # Priority 3:
    # Known-real capture-entry tasks
    # =========================================================

    for threat in threats:

        if (
            threat.get("type")
            != "KnownRealThreat"
        ):
            continue

        attacker_name = threat.get(
            "attacker"
        )

        flag_node = threat.get(
            "flag"
        )

        capture_data = threat.get(
            "capture_prevention",
            {},
        )

        feasible_defenders = set(
            capture_data.get(
                "feasible_defenders",
                set(),
            )
        )

        if not feasible_defenders:
            continue

        capture_entry_nodes = set(
            capture_entry_dictionary.get(
                flag_node,
                set(),
            )
        )

        for capture_entry_node in (
            capture_entry_nodes
        ):

            candidate_tasks.append({
                "task_id": task_id,
                "type": "GuardCaptureEntry",
                "priority_rank": 3,
                "attacker": attacker_name,
                "flag": flag_node,
                "target": capture_entry_node,
                "eligible_defenders": (
                    feasible_defenders
                ),
                "required_defenders": 1,
                "critical": False,
                "source": (
                    "known_real_capture_entry"
                ),
            })

            task_id += 1

    # =========================================================
    # Priority 4:
    # Hidden-real capture-prevention tasks
    # =========================================================

    for threat in threats:

        if (
            threat.get("type")
            != "HiddenRealCaptureThreat"
        ):
            continue

        flag_node = threat.get(
            "flag"
        )

        if flag_node not in hidden_real_flags:
            continue

        capture_data = threat.get(
            "capture_prevention",
            {},
        )

        target = capture_data.get(
            "best_tag_node"
        )

        if target is None:
            target = capture_data.get(
                "best_boundary"
            )

        feasible_defenders = set(
            capture_data.get(
                "feasible_defenders",
                set(),
            )
        )

        if target is None:
            continue

        if not feasible_defenders:
            continue

        candidate_tasks.append({
            "task_id": task_id,
            "type": "ProtectHiddenReal",
            "subtype": "CapturePrevention",
            "priority_rank": 4,
            "attacker": threat.get(
                "attacker"
            ),
            "flag": flag_node,
            "target": target,
            "eligible_defenders": (
                feasible_defenders
            ),
            "required_defenders": 1,
            "critical": threat.get(
                "critical_last_feasible",
                {},
            ).get(
                "is_critical",
                False,
            ),
            "best_boundary": (
                capture_data.get(
                    "best_boundary"
                )
            ),
            "attacker_defender_margin": (
                capture_data.get(
                    "delta_best"
                )
            ),
            "source": (
                "hidden_real_capture_threat"
            ),
        })

        task_id += 1

    # =========================================================
    # Priority 4:
    # Hidden-real discovery-prevention tasks
    #
    # One task is generated per attacker-flag threat.
    # All sensing-entry nodes are alternative targets.
    # =========================================================

    for threat in threats:

        if (
            threat.get("type")
            != "HiddenRealDiscoveryThreat"
        ):
            continue

        flag_node = threat.get(
            "flag"
        )

        if flag_node not in hidden_real_flags:
            continue

        sensing_entry_nodes = set(
            flag_sensing_entry_dictionary.get(
                flag_node,
                set(),
            )
        )

        if not sensing_entry_nodes:
            continue

        candidate_tasks.append({
            "task_id": task_id,
            "type": "ProtectHiddenReal",
            "subtype": "DiscoveryPrevention",
            "priority_rank": 4,
            "attacker": threat.get(
                "attacker"
            ),
            "flag": flag_node,

            # No final interception target is selected yet.
            "target": None,

            # Alternative sensing-entry interception nodes.
            "candidate_targets": (
                sensing_entry_nodes
            ),

            # Computed later by the feasible-pair function.
            "eligible_defenders": set(),

            "required_defenders": 1,
            "critical": False,

            "source_nodes": set(
                threat.get(
                    "source_nodes",
                    set(),
                )
            ),

            "target_region": set(
                threat.get(
                    "target_region",
                    set(),
                )
            ),

            "source": (
                "hidden_real_discovery_threat"
            ),
        })

        task_id += 1

    # =========================================================
    # Priority 5:
    # Fake-candidate interception tasks
    # =========================================================

    for fake_task in fake_candidate_tasks:

        task = dict(fake_task)

        target = task.get("target")

        if target is None:
            continue

        task.update({
            "task_id": task_id,
            "type": "InterceptSensorExit",
            "priority_rank": 5,
            "critical": False,
            "source": "fake_candidate_alarm",
        })

        candidate_tasks.append(task)
        task_id += 1

    # =========================================================
    # Priority 6:
    # Search-belief tasks
    # =========================================================

    for search_task in search_tasks:

        task = dict(search_task)

        target = task.get("target")

        if target is None:
            continue

        task.update({
            "task_id": task_id,
            "type": "SearchBelief",
            "priority_rank": 6,
            "critical": False,
            "source": "belief_search",
        })

        candidate_tasks.append(task)
        task_id += 1

    # =========================================================
    # Priority 7:
    # Reserve tasks
    # =========================================================

    for reserve_task in reserve_tasks:

        task = dict(reserve_task)

        target = task.get("target")

        if target is None:
            continue

        task.update({
            "task_id": task_id,
            "type": "Reserve",
            "priority_rank": 7,
            "critical": False,
            "source": "reserve_positioning",
        })

        candidate_tasks.append(task)
        task_id += 1

    return candidate_tasks


######################################################################
# Routine for the safe realse of the defender agents...
######################################################################

def evaluate_safe_to_release(
    current_defender_assignments,
    defender_positions,
    threats,
    candidate_tasks,
    hidden_real_flags,
    apsp,
):
    """
    Check whether defenders currently protecting hidden real flags
    can safely leave their present assignments.

    Returns
    -------
    {
        defender_name: {
            "hidden_flag": flag,
            "safe": bool,
            "all_threats_preventable": bool,
            "replacement_defenders": set(),
            "threat_results": list,
            "reason": str,
        }
    }
    """

    hidden_real_flags = set(hidden_real_flags)
    safe_to_release = {}

    hidden_protection_roles = {
        "ProtectHiddenReal",
        "GuardHiddenReal",
        "HiddenRealDefense",
        "BottleneckGuard",
    }

    replacement_roles = {
        None,
        "Free",
        "Reserve",
        "Unassigned",
        "Idle",
        "Available",
        "FakeOnly",
        "FakeCandidate",
        "InterceptSensorExit",
        "FakeCandidateDefense",
    }

    for defender_name, assignment in current_defender_assignments.items():

        if not isinstance(assignment, dict):
            continue

        protected_flag = assignment.get("protected_flag")

        if protected_flag is None:
            protected_flag = assignment.get("flag")

        assignment_role = assignment.get("role")

        if assignment_role is None:
            assignment_role = assignment.get("type")

        # Only test defenders currently protecting hidden real flags.
        if protected_flag not in hidden_real_flags:
            continue

        if assignment_role not in hidden_protection_roles:
            continue

        # Temporarily remove this defender.
        remaining_defenders = {
            name: position
            for name, position in defender_positions.items()
            if name != defender_name
        }

        replacement_pool = {}

        for other_name, other_position in remaining_defenders.items():

            other_assignment = current_defender_assignments.get(
                other_name,
                {},
            )

            if not isinstance(other_assignment, dict):
                other_assignment = {}

            other_role = other_assignment.get("role")

            if other_role is None:
                other_role = other_assignment.get("type")

            other_flag = other_assignment.get("protected_flag")

            if other_flag is None:
                other_flag = other_assignment.get("flag")

            # Defender already assigned to the same hidden flag.
            protects_same_flag = (
                other_flag == protected_flag
                and other_role in hidden_protection_roles
            )

            # Free, reserve, fake-only, or otherwise available defender.
            generally_available = (
                other_role in replacement_roles
            )

            if protects_same_flag or generally_available:
                replacement_pool[other_name] = other_position

        relevant_threats = []

        for threat in threats:

            if threat.get("flag") != protected_flag:
                continue

            if threat.get("type") not in {
                "HiddenRealDiscoveryThreat",
                "HiddenRealCaptureThreat",
            }:
                continue

            relevant_threats.append(threat)

        # No current threat toward the flag.
        if not relevant_threats:

            safe_to_release[defender_name] = {
                "hidden_flag": protected_flag,
                "safe": True,
                "all_threats_preventable": True,
                "replacement_defenders": set(),
                "threat_results": [],
                "reason": "no_active_hidden_real_threats",
            }

            continue

        threat_results = []
        replacement_defenders = set()
        all_threats_preventable = True

        for threat in relevant_threats:

            attacker_name = threat.get("attacker")
            threat_type = threat.get("type")

            source_nodes = set(
                threat.get(
                    "source_nodes",
                    set(),
                )
            )

            matching_tasks = []

            for task in candidate_tasks:

                if task.get("type") != "ProtectHiddenReal":
                    continue

                if task.get("flag") != protected_flag:
                    continue

                task_attacker = task.get("attacker")

                if (
                    task_attacker is not None
                    and task_attacker != attacker_name
                ):
                    continue

                subtype = task.get("subtype")

                if (
                    threat_type == "HiddenRealDiscoveryThreat"
                    and subtype != "DiscoveryPrevention"
                ):
                    continue

                if (
                    threat_type == "HiddenRealCaptureThreat"
                    and subtype not in {
                        "CapturePrevention",
                        "BlockThreatCut",
                    }
                ):
                    continue

                matching_tasks.append(task)

            best_replacement = None
            best_target = None
            best_defender_arrival = float("inf")
            best_attacker_arrival = float("inf")
            best_margin = float("-inf")

            for task in matching_tasks:

                candidate_targets = set(
                    task.get(
                        "candidate_targets",
                        set(),
                    )
                )

                fixed_target = task.get("target")

                if fixed_target is not None:
                    candidate_targets.add(fixed_target)

                task_eligible_defenders = set(
                    task.get(
                        "eligible_defenders",
                        set(),
                    )
                )

                for target_node in candidate_targets:

                    # Use stored attacker arrival when available.
                    attacker_arrival = task.get(
                        "attacker_arrival"
                    )

                    # Otherwise compute attacker arrival from belief/source nodes.
                    if attacker_arrival is None:

                        attacker_arrival = min(
                            (
                                apsp.get(
                                    source_node,
                                    {},
                                ).get(
                                    target_node,
                                    float("inf"),
                                )
                                for source_node in source_nodes
                            ),
                            default=float("inf"),
                        )

                    if attacker_arrival == float("inf"):
                        continue

                    for other_name, other_position in replacement_pool.items():

                        # Empty set means eligibility has not yet been
                        # restricted, such as DiscoveryPrevention tasks.
                        if (
                            task_eligible_defenders
                            and other_name not in task_eligible_defenders
                        ):
                            continue

                        defender_arrival = apsp.get(
                            other_position,
                            {},
                        ).get(
                            target_node,
                            float("inf"),
                        )

                        if defender_arrival == float("inf"):
                            continue

                        margin = (
                            attacker_arrival
                            - defender_arrival
                        )

                        if margin < 0:
                            continue

                        better = False

                        if margin > best_margin:
                            better = True

                        elif margin == best_margin:

                            if defender_arrival < best_defender_arrival:
                                better = True

                            elif defender_arrival == best_defender_arrival:

                                current_key = (
                                    str(other_name),
                                    target_node,
                                )

                                best_key = (
                                    str(best_replacement),
                                    best_target,
                                )

                                if (
                                    best_replacement is None
                                    or current_key < best_key
                                ):
                                    better = True

                        if better:

                            best_replacement = other_name
                            best_target = target_node
                            best_defender_arrival = defender_arrival
                            best_attacker_arrival = attacker_arrival
                            best_margin = margin

            threat_preventable = (
                best_replacement is not None
            )

            if not threat_preventable:
                all_threats_preventable = False
            else:
                replacement_defenders.add(
                    best_replacement
                )

            threat_results.append({
                "attacker": attacker_name,
                "flag": protected_flag,
                "threat_type": threat_type,
                "preventable": threat_preventable,
                "replacement": best_replacement,
                "replacement_target": best_target,
                "attacker_arrival": (
                    None
                    if best_attacker_arrival == float("inf")
                    else best_attacker_arrival
                ),
                "replacement_arrival": (
                    None
                    if best_defender_arrival == float("inf")
                    else best_defender_arrival
                ),
                "margin": (
                    None
                    if best_margin == float("-inf")
                    else best_margin
                ),
            })

        if all_threats_preventable:
            reason = (
                "all_hidden_real_threats_remain_preventable"
            )

        elif not replacement_pool:
            reason = (
                "no_available_replacement_defender"
            )

        else:
            reason = (
                "at_least_one_hidden_real_threat_uncovered"
            )

        safe_to_release[defender_name] = {
            "hidden_flag": protected_flag,
            "safe": all_threats_preventable,
            "all_threats_preventable": (
                all_threats_preventable
            ),
            "replacement_defenders": (
                replacement_defenders
            ),
            "threat_results": threat_results,
            "reason": reason,
        }

    return safe_to_release


######################################################################
# Routine for building feasible defender task pair...
######################################################################

def build_feasible_defender_task_pairs(
    candidate_tasks,
    defender_positions,
    current_defender_assignments,
    safe_to_release,
    apsp,
):
    """
    Build all feasible defender-task pairs.

    Returns
    -------
    {
        (defender_name, task_id): {
            "defender": defender_name,
            "task_id": task_id,
            "task_type": str,
            "task_subtype": str or None,
            "attacker": attacker_name,
            "flag": flag_node,
            "target": target_node,
            "travel": defender_travel,
            "deadline": attacker_deadline,
            "margin": deadline - travel,
            "priority_rank": int,
            "required_defenders": int,
            "critical": bool,
            "donor_class": str,
            "donor_rank": int,
            "continuing_current_commitment": bool,
        }
    }
    """

    feasible_pairs = {}

    hidden_roles = {
        "ProtectHiddenReal",
        "GuardHiddenReal",
        "HiddenRealDefense",
        "BottleneckGuard",
    }

    known_real_roles = {
        "ProtectKnownReal",
        "GuardKnownReal",
        "KnownRealDefense",
        "KnownFlagGuard",
        "GuardCaptureEntry",
    }

    reserve_roles = {
        None,
        "Free",
        "Reserve",
        "Unassigned",
        "Idle",
        "Available",
    }

    fake_roles = {
        "FakeOnly",
        "FakeCandidate",
        "InterceptSensorExit",
        "FakeCandidateDefense",
    }

    for defender_name, defender_position in defender_positions.items():

        assignment = current_defender_assignments.get(
            defender_name
        )

        # Missing assignment means the defender is free.
        if assignment is None:

            assignment = {
                "role": "Free",
                "flag": None,
                "target": None,
            }

        # Support a simple assignment value such as:
        # {"blue_0": 24}
        elif not isinstance(assignment, dict):

            assignment = {
                "role": "ProtectHiddenReal",
                "flag": assignment,
                "target": assignment,
            }

        current_role = assignment.get("role")

        if current_role is None:
            current_role = assignment.get("type")

        if current_role is None:
            current_role = "Free"

        current_flag = assignment.get(
            "protected_flag"
        )

        if current_flag is None:
            current_flag = assignment.get("flag")

        # Determine whether this defender can be reassigned.
        if current_role in reserve_roles:

            donor_class = "free_reserve"
            donor_rank = 0
            may_reassign = True

        elif current_role in fake_roles:

            donor_class = "fake_only"
            donor_rank = 1
            may_reassign = True

        elif current_role in hidden_roles:

            release_record = safe_to_release.get(
                defender_name,
                {},
            )

            may_reassign = release_record.get(
                "safe",
                False,
            )

            if may_reassign:
                donor_class = "safe_hidden_real"
                donor_rank = 2
            else:
                donor_class = "committed_hidden_real"
                donor_rank = 3

        elif current_role in known_real_roles:

            donor_class = "committed_known_real"
            donor_rank = 4
            may_reassign = False

        else:

            donor_class = "committed_other"
            donor_rank = 5
            may_reassign = False

        for task in candidate_tasks:

            task_id = task.get("task_id")

            if task_id is None:
                continue

            task_type = task.get("type")
            task_subtype = task.get("subtype")
            task_flag = task.get("flag")
            task_attacker = task.get("attacker")

            # A defender that cannot be donated may still continue
            # protecting its currently assigned flag.
            continuing_same_hidden_flag = (
                current_role in hidden_roles
                and task_type == "ProtectHiddenReal"
                and task_flag == current_flag
            )

            continuing_same_known_flag = (
                current_role in known_real_roles
                and task_type in {
                    "ProtectKnownReal",
                    "GuardCaptureEntry",
                }
                and task_flag == current_flag
            )

            continuing_current_commitment = (
                continuing_same_hidden_flag
                or continuing_same_known_flag
            )

            if (
                not may_reassign
                and not continuing_current_commitment
            ):
                continue

            eligible_defenders = set(
                task.get(
                    "eligible_defenders",
                    set(),
                )
            )

            # Nonempty eligibility set is restrictive.
            if (
                eligible_defenders
                and defender_name not in eligible_defenders
            ):
                continue

            candidate_targets = set(
                task.get(
                    "candidate_targets",
                    set(),
                )
            )

            fixed_target = task.get("target")

            if fixed_target is not None:
                candidate_targets.add(fixed_target)

            if not candidate_targets:
                continue

            source_nodes = set(
                task.get(
                    "source_nodes",
                    set(),
                )
            )

            best_target = None
            best_travel = float("inf")
            best_deadline = None
            best_margin = None

            for target_node in candidate_targets:

                defender_travel = apsp.get(
                    defender_position,
                    {},
                ).get(
                    target_node,
                    float("inf"),
                )

                if defender_travel == float("inf"):
                    continue

                deadline = None
                margin = None
                feasible = True

                # ---------------------------------------------
                # Discovery prevention
                # ---------------------------------------------
                if task_subtype == "DiscoveryPrevention":

                    attacker_arrival = min(
                        (
                            apsp.get(
                                source_node,
                                {},
                            ).get(
                                target_node,
                                float("inf"),
                            )
                            for source_node in source_nodes
                        ),
                        default=float("inf"),
                    )

                    if attacker_arrival == float("inf"):
                        continue

                    deadline = attacker_arrival
                    margin = (
                        attacker_arrival
                        - defender_travel
                    )

                    feasible = margin >= 0

                # ---------------------------------------------
                # Threat-specific bottleneck
                # ---------------------------------------------
                elif task_subtype == "BlockThreatCut":

                    attacker_arrival = task.get(
                        "attacker_arrival"
                    )

                    if attacker_arrival is None:
                        feasible = False

                    else:
                        deadline = attacker_arrival
                        margin = (
                            attacker_arrival
                            - defender_travel
                        )

                        feasible = margin >= 0

                # ---------------------------------------------
                # Immediate guaranteed mobile tag
                # ---------------------------------------------
                elif task_type in {
                    "TagVisible",
                    "GuaranteedTag",
                }:

                    deadline = 1
                    margin = 1 - defender_travel
                    feasible = defender_travel <= 1

                # ---------------------------------------------
                # Hidden capture prevention
                #
                # Eligibility was already computed by the
                # capture-prevention routine.
                # ---------------------------------------------
                elif (
                    task_type == "ProtectHiddenReal"
                    and task_subtype == "CapturePrevention"
                ):

                    if not eligible_defenders:
                        feasible = False
                    else:
                        feasible = (
                            defender_name
                            in eligible_defenders
                        )

                    recorded_margin = task.get(
                        "attacker_defender_margin"
                    )

                    if recorded_margin is not None:
                        margin = recorded_margin

                # ---------------------------------------------
                # Critical last-feasible task
                # ---------------------------------------------
                elif (
                    task_type == "CriticalLastFeasible"
                    or task.get("critical", False)
                ):

                    if eligible_defenders:
                        feasible = (
                            defender_name
                            in eligible_defenders
                        )

                    recorded_margin = task.get(
                        "attacker_defender_margin"
                    )

                    if recorded_margin is not None:
                        margin = recorded_margin

                # ---------------------------------------------
                # Known real aggregate or capture-entry task
                # ---------------------------------------------
                elif task_type in {
                    "ProtectKnownReal",
                    "GuardCaptureEntry",
                }:

                    if eligible_defenders:
                        feasible = (
                            defender_name
                            in eligible_defenders
                        )
                    else:
                        feasible = True

                # Other task types only require reachability.
                else:
                    feasible = True

                if not feasible:
                    continue

                better = False

                if best_target is None:
                    better = True

                elif (
                    margin is not None
                    and best_margin is not None
                    and margin > best_margin
                ):
                    better = True

                elif (
                    margin is not None
                    and best_margin is None
                ):
                    better = True

                elif (
                    margin == best_margin
                    and defender_travel < best_travel
                ):
                    better = True

                elif (
                    margin == best_margin
                    and defender_travel == best_travel
                    and target_node < best_target
                ):
                    better = True

                if better:

                    best_target = target_node
                    best_travel = defender_travel
                    best_deadline = deadline
                    best_margin = margin

            if best_target is None:
                continue

            feasible_pairs[
                (defender_name, task_id)
            ] = {
                "defender": defender_name,
                "task_id": task_id,
                "task_type": task_type,
                "task_subtype": task_subtype,
                "attacker": task_attacker,
                "flag": task_flag,
                "target": best_target,
                "travel": best_travel,
                "deadline": best_deadline,
                "margin": best_margin,
                "priority_rank": task.get(
                    "priority_rank",
                    999,
                ),
                "required_defenders": task.get(
                    "required_defenders",
                    1,
                ),
                "critical": task.get(
                    "critical",
                    False,
                ),
                "donor_class": donor_class,
                "donor_rank": donor_rank,
                "continuing_current_commitment": (
                    continuing_current_commitment
                ),
            }

    return feasible_pairs





######################################################################
# Routine for getting the lexicogrpahical assignment of defenders...
######################################################################

def solve_global_lexicographic_assignment(candidate_tasks,feasible_pairs,defender_positions,current_defender_assignments=None):
    """
    Select a globally consistent defender-task assignment.

    Parameters
    ----------
    candidate_tasks:
        Output from generate_defender_candidate_tasks().

    feasible_pairs:
        Output from build_feasible_defender_task_pairs().

        Expected format:

        {
            (defender_name, task_id): {
                "defender": defender_name,
                "task_id": task_id,
                "task_type": ...,
                "task_subtype": ...,
                "attacker": ...,
                "flag": ...,
                "target": ...,
                "travel": ...,
                "deadline": ...,
                "margin": ...,
                "priority_rank": ...,
                "required_defenders": 1,
                "critical": False,
                "donor_class": ...,
                "donor_rank": ...,
            }
        }

    defender_positions:
        {
            "blue_0": node,
            "blue_1": node,
            ...
        }

    current_defender_assignments:
        Optional current assignment dictionary. Used only to construct
        fallback assignments for defenders receiving no new task.

    Returns
    -------
    global_assignment:
        {
            defender_name: {
                "role": ...,
                "type": ...,
                "subtype": ...,
                "task_id": ...,
                "covered_task_ids": set(...),
                "covered_flags": set(...),
                "attacker": ...,
                "flag": ...,
                "target": ...,
                "travel": ...,
                "deadline": ...,
                "margin": ...,
                "priority_rank": ...,
                "donor_class": ...,
                "source": ...,
            }
        }

    assignment_details:
        Information about the selected global solution.
    """

    if current_defender_assignments is None:
        current_defender_assignments = {}

    task_by_id = {}

    for task in candidate_tasks:
        task_id = task.get("task_id")

        if task_id is not None:
            task_by_id[task_id] = task

    # ---------------------------------------------------------
    # Determine all priority levels.
    #
    # Lower priority_rank means more important.
    # ---------------------------------------------------------

    priority_levels = sorted({
        task.get("priority_rank", 999)
        for task in candidate_tasks
    })

    # ---------------------------------------------------------
    # Build physical action options for every defender.
    #
    # Multiple tasks can be covered by one physical action when
    # they have the same:
    #
    #     target
    #     attacker
    #     task type
    #     task subtype
    #
    # Example:
    #     flag 24 and flag 25 both protected at node 14.
    # ---------------------------------------------------------

    defender_options = {
        defender_name: []
        for defender_name in defender_positions
    }

    for defender_name in defender_positions:

        defender_pairs = []

        for pair_key, pair in feasible_pairs.items():

            if pair.get("defender") != defender_name:
                continue

            task_id = pair.get("task_id")

            if task_id not in task_by_id:
                continue

            defender_pairs.append(pair)

        used_action_keys = set()

        for base_pair in defender_pairs:

            base_task_id = base_pair["task_id"]
            base_task = task_by_id[base_task_id]

            action_key = (
                base_pair.get("target"),
                base_pair.get("attacker"),
                base_pair.get("task_type"),
                base_pair.get("task_subtype"),
            )

            if action_key in used_action_keys:
                continue

            used_action_keys.add(action_key)

            covered_task_ids = set()
            covered_flags = set()

            priority_counts = {
                priority: 0
                for priority in priority_levels
            }

            critical_count = 0

            action_margin = None
            action_deadline = None
            action_travel = base_pair.get(
                "travel",
                float("inf"),
            )

            matching_pairs = []

            for other_pair in defender_pairs:

                other_action_key = (
                    other_pair.get("target"),
                    other_pair.get("attacker"),
                    other_pair.get("task_type"),
                    other_pair.get("task_subtype"),
                )

                if other_action_key != action_key:
                    continue

                other_task_id = other_pair["task_id"]
                other_task = task_by_id[other_task_id]

                # One physical action can only cover a task when
                # one defender is sufficient for that task.
                if other_task.get(
                    "required_defenders",
                    1,
                ) > 1:
                    continue

                covered_task_ids.add(other_task_id)

                task_flag = other_task.get("flag")

                if task_flag is not None:
                    covered_flags.add(task_flag)

                task_priority = other_task.get(
                    "priority_rank",
                    999,
                )

                priority_counts[task_priority] = (
                    priority_counts.get(
                        task_priority,
                        0,
                    )
                    + 1
                )

                if other_task.get("critical", False):
                    critical_count += 1

                pair_margin = other_pair.get("margin")

                if pair_margin is not None:

                    if action_margin is None:
                        action_margin = pair_margin
                    else:
                        # The action must satisfy its most
                        # restrictive covered task.
                        action_margin = min(
                            action_margin,
                            pair_margin,
                        )

                pair_deadline = other_pair.get(
                    "deadline"
                )

                if pair_deadline is not None:

                    if action_deadline is None:
                        action_deadline = pair_deadline
                    else:
                        action_deadline = min(
                            action_deadline,
                            pair_deadline,
                        )

                action_travel = min(
                    action_travel,
                    other_pair.get(
                        "travel",
                        float("inf"),
                    ),
                )

                matching_pairs.append(other_pair)

            if not covered_task_ids:
                continue

            primary_task_id = min(
                covered_task_ids,
                key=lambda task_id: (
                    task_by_id[task_id].get(
                        "priority_rank",
                        999,
                    ),
                    -int(
                        task_by_id[task_id].get(
                            "critical",
                            False,
                        )
                    ),
                    task_id,
                ),
            )

            primary_task = task_by_id[
                primary_task_id
            ]

            primary_pair = feasible_pairs.get(
                (defender_name, primary_task_id)
            )

            if primary_pair is None:
                primary_pair = base_pair

            defender_options[defender_name].append({
                "defender": defender_name,
                "task_id": primary_task_id,
                "covered_task_ids": covered_task_ids,
                "covered_flags": covered_flags,
                "task_type": primary_task.get("type"),
                "task_subtype": primary_task.get(
                    "subtype"
                ),
                "attacker": primary_task.get(
                    "attacker"
                ),
                "flag": primary_task.get("flag"),
                "target": base_pair.get("target"),
                "travel": action_travel,
                "deadline": action_deadline,
                "margin": action_margin,
                "priority_rank": primary_task.get(
                    "priority_rank",
                    999,
                ),
                "priority_counts": priority_counts,
                "critical_count": critical_count,
                "donor_class": primary_pair.get(
                    "donor_class"
                ),
                "donor_rank": primary_pair.get(
                    "donor_rank",
                    999,
                ),
                "continuing_current_commitment": (
                    primary_pair.get(
                        "continuing_current_commitment",
                        False,
                    )
                ),
                "source": primary_task.get("source"),
            })

        # None means this defender receives no new task.
        defender_options[defender_name].append(None)

    defenders = sorted(defender_positions)

    best_selection = None
    best_score = None

    # =========================================================
    # Compare two complete assignments lexicographically.
    #
    # Higher score is better.
    # =========================================================

    def evaluate_selection(selection):

        covered_task_ids = set()
        assigned_defenders = set()

        priority_coverage = {
            priority: 0
            for priority in priority_levels
        }

        critical_coverage = 0
        total_margin = 0
        total_travel = 0
        total_donor_rank = 0
        continuing_count = 0

        valid = True

        for defender_name, action in selection.items():

            if action is None:
                continue

            assigned_defenders.add(defender_name)

            new_task_ids = (
                action["covered_task_ids"]
                - covered_task_ids
            )

            # If this action adds no task coverage, assigning
            # the defender is unnecessary.
            if not new_task_ids:
                valid = False
                break

            for task_id in new_task_ids:

                task = task_by_id[task_id]
                priority = task.get(
                    "priority_rank",
                    999,
                )

                priority_coverage[priority] = (
                    priority_coverage.get(
                        priority,
                        0,
                    )
                    + 1
                )

                if task.get("critical", False):
                    critical_coverage += 1

            covered_task_ids.update(new_task_ids)

            margin = action.get("margin")

            if margin is not None:
                total_margin += margin

            travel = action.get("travel")

            if (
                travel is not None
                and travel != float("inf")
            ):
                total_travel += travel

            total_donor_rank += action.get(
                "donor_rank",
                999,
            )

            if action.get(
                "continuing_current_commitment",
                False,
            ):
                continuing_count += 1

        if not valid:
            return None

        # Lexicographic order:
        #
        # 1. cover critical tasks
        # 2. maximize priority-1 coverage
        # 3. maximize priority-2 coverage
        # 4. continue for all priority levels
        # 5. maximize total number of covered tasks
        # 6. maximize timing margin
        # 7. minimize travel
        # 8. minimize donor rank
        # 9. prefer continuing existing assignments
        # 10. use fewer defenders when coverage is equal
        score = [
            critical_coverage
        ]

        for priority in priority_levels:
            score.append(
                priority_coverage.get(
                    priority,
                    0,
                )
            )

        score.extend([
            len(covered_task_ids),
            total_margin,
            -total_travel,
            -total_donor_rank,
            continuing_count,
            -len(assigned_defenders),
        ])

        return tuple(score)

    # =========================================================
    # Exhaustive recursive search.
    #
    # This is suitable for small defender teams such as 3-5
    # defenders.
    # =========================================================

    def search(defender_index, selection):

        nonlocal best_selection
        nonlocal best_score

        if defender_index == len(defenders):

            score = evaluate_selection(selection)

            if score is None:
                return

            if (
                best_score is None
                or score > best_score
            ):
                best_score = score
                best_selection = dict(selection)

            return

        defender_name = defenders[
            defender_index
        ]

        for action in defender_options[
            defender_name
        ]:

            selection[defender_name] = action

            search(
                defender_index + 1,
                selection,
            )

        selection.pop(defender_name, None)

    search(0, {})

    if best_selection is None:
        best_selection = {
            defender_name: None
            for defender_name in defenders
        }

    # =========================================================
    # Construct the final global assignment dictionary.
    # =========================================================

    global_assignment = {}
    globally_covered_tasks = set()

    for defender_name in defenders:

        action = best_selection.get(
            defender_name
        )

        if action is None:

            old_assignment = (
                current_defender_assignments.get(
                    defender_name,
                    {},
                )
            )

            if not isinstance(old_assignment, dict):
                old_assignment = {}

            old_role = old_assignment.get("role")

            if old_role is None:
                old_role = old_assignment.get(
                    "type",
                    "Reserve",
                )

            old_flag = old_assignment.get(
                "protected_flag"
            )

            if old_flag is None:
                old_flag = old_assignment.get(
                    "flag"
                )

            global_assignment[
                defender_name
            ] = {
                "role": old_role,
                "type": old_role,
                "subtype": old_assignment.get(
                    "subtype"
                ),
                "task_id": None,
                "covered_task_ids": set(),
                "covered_flags": (
                    {old_flag}
                    if old_flag is not None
                    else set()
                ),
                "attacker": old_assignment.get(
                    "attacker"
                ),
                "flag": old_flag,
                "protected_flag": old_flag,
                "target": old_assignment.get(
                    "target",
                    defender_positions.get(
                        defender_name
                    ),
                ),
                "travel": None,
                "deadline": None,
                "margin": None,
                "priority_rank": None,
                "donor_class": None,
                "source": "previous_assignment_fallback",
            }

            continue

        globally_covered_tasks.update(
            action["covered_task_ids"]
        )

        global_assignment[
            defender_name
        ] = {
            "role": action["task_type"],
            "type": action["task_type"],
            "subtype": action["task_subtype"],
            "task_id": action["task_id"],
            "covered_task_ids": set(
                action["covered_task_ids"]
            ),
            "covered_flags": set(
                action["covered_flags"]
            ),
            "attacker": action["attacker"],
            "flag": action["flag"],
            "protected_flag": action["flag"],
            "target": action["target"],
            "travel": action["travel"],
            "deadline": action["deadline"],
            "margin": action["margin"],
            "priority_rank": action[
                "priority_rank"
            ],
            "donor_class": action[
                "donor_class"
            ],
            "source": action["source"],
        }

    assignment_details = {
        "score": best_score,
        "covered_task_ids": (
            globally_covered_tasks
        ),
        "uncovered_task_ids": (
            set(task_by_id)
            - globally_covered_tasks
        ),
        "number_assigned": sum(
            1
            for action in best_selection.values()
            if action is not None
        ),
    }

    return global_assignment, assignment_details

######################################################################
# Routine for safe traversal to targets...
######################################################################

# Function to get the next safe step towards assigned target....
def get_next_step_to_target(graph,current_pos,target_node,apsp=None):
    import networkx as nx
    """
    Return one legal next node toward the assigned target.
    Stay in place if no valid path is available.
    """

    if target_node is None:
        return current_pos

    if current_pos == target_node:
        return current_pos

    candidates = set(graph.neighbors(current_pos))
    candidates.add(current_pos)

    best_node = current_pos
    best_distance = float("inf")

    for candidate in candidates:

        if isinstance(apsp, dict):
            try:
                distance = apsp[candidate][target_node]
            except (KeyError, TypeError):
                continue
        else:
            try:
                distance = nx.shortest_path_length(
                    graph,
                    source=candidate,
                    target=target_node,
                )
            except (
                nx.NetworkXNoPath,
                nx.NodeNotFound,
            ):
                continue

        if distance < best_distance:
            best_distance = distance
            best_node = candidate

    return best_node
