def strategy(state: dict) -> str:
    import math
    import random
    import networkx as nx
    from typing import Dict, List, Tuple, Any

    # ===== AGENT CONTROLLER =====
    agent_ctrl = state["agent_controller"]
    current_pos: int = state["curr_pos"]
    current_time: int = state["time"]
    team: str = agent_ctrl.team
    enemy_team: str = agent_ctrl.enemy_team

    # Parameters
    speed: float = agent_ctrl.speed
    tau_max: int = 2
    w_chase: float = 10.0
    w_anchor: float = 1000.0
    w_repel: float = 1.0

    # ===== RULE CONFIG & SENSORS =====
    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state.get("sensor", {})
    real_flags: List[int] = agent_ctrl.sensor_data(state, "flag")["real_flags"] if "flag" in sensors else []
    
    nearby_enemies = agent_ctrl.sensor_data(state, "egocentric_agent").get("enemies", {}) if "egocentric_agent" in sensors else {}
    teammates_sensor = agent_ctrl.sensor_data(state, "custom_team") if "custom_team" in sensors else {}
    
    stationary = agent_ctrl.sensor_data(state, "stationary") or {"enemies": {}}
    stationary_enemies = stationary.get("enemies", {})

    # ===== AGENT MAP INIT =====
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
    agent_map.update_team_agents(team, teammates_sensor, current_time)
    
    combined_enemies = {**nearby_enemies, **stationary_enemies}
    agent_map.update_team_agents(enemy_team, combined_enemies, current_time)

    if not agent_map.apsp_lookup:
        agent_map.apsp_lookup = dict(nx.all_pairs_shortest_path_length(agent_map.graph))
    lookup = agent_map.apsp_lookup

    # ===== PHASE 1: SUPER-MOAT CLUSTERING (Computed once per team) =====
    super_moats: List[Dict[str, Any]] = agent_ctrl.get_team("super_moats", None)
    if super_moats is None:
        super_moats = []
        if real_flags:
            # Cluster flags that are <= 4 hops apart
            flag_graph = nx.Graph()
            flag_graph.add_nodes_from(real_flags)
            for i in range(len(real_flags)):
                for j in range(i + 1, len(real_flags)):
                    f1, f2 = real_flags[i], real_flags[j]
                    if lookup[f1][f2] <= 4:
                        flag_graph.add_edge(f1, f2)
            
            clusters = list(nx.connected_components(flag_graph))
            
            for cluster in clusters:
                moat_nodes = set()
                for f in cluster:
                    for n, dist in lookup[f].items():
                        if 0 < dist <= 2:
                            moat_nodes.add(n)
                super_moats.append({"flags": list(cluster), "nodes": moat_nodes})
                
        agent_ctrl.set_team("super_moats", super_moats)

    # Agent Assignment: Find which super-moat this agent is assigned to (closest one)
    my_moat_idx = agent_ctrl.cache.get("moat_idx", None)
    if my_moat_idx is None and super_moats:
        # Assign to the moat with the minimum distance to the agent's current spawn position
        my_moat_idx = min(range(len(super_moats)), key=lambda i: min(lookup[current_pos][n] for n in super_moats[i]["nodes"]))
        agent_ctrl.cache.set("moat_idx", my_moat_idx)
    
    my_moat = super_moats[my_moat_idx] if my_moat_idx is not None else {"flags": [], "nodes": set()}
    my_moat_nodes = my_moat["nodes"]
    my_moat_flags = my_moat["flags"]

    teammates_data = agent_map.get_team_agents(team)
    teammate_positions = [pos for name, pos, _ in teammates_data if name != agent_ctrl.name]

    known_attackers = agent_map.get_team_agents(enemy_team)
    fresh_attackers = [a for a in known_attackers if (current_time - a[2]) <= tau_max]

    target_action = current_pos
    valid_moves = list(agent_map.graph.neighbors(current_pos)) + [current_pos] if agent_map.graph is not None else [current_pos]

    # ===== PHASE 3: REACTIVE CHASE & DYNAMIC ANCHOR (State B) =====
    if fresh_attackers and my_moat_flags:
        _, lkp_pos, _ = min(fresh_attackers, key=lambda a: lookup[current_pos][a[1]])
        
        best_u = float('inf')
        for j in valid_moves:
            dist_to_lkp = lookup[j][lkp_pos]
            # Dynamic Anchor: Calculate distance to the CLOSEST flag in the super-moat from node j
            dist_to_closest_flag = min(lookup[j][f] for f in my_moat_flags)
            
            anchor_penalty = max(0, dist_to_closest_flag - 2) ** 2
            u_cost = (w_chase * dist_to_lkp) + (w_anchor * anchor_penalty)
            
            if u_cost < best_u:
                best_u = u_cost
                target_action = j
                
        state["action"] = target_action
        return "chasing (dynamically anchored)" if target_action != current_pos else "holding anchor"

    # ===== PHASE 2: JOINT STOCHASTIC PATROL (State A) =====
    else:
        moat_moves = [j for j in valid_moves if j in my_moat_nodes]
        
        if not moat_moves:
            target_action = min(valid_moves, key=lambda j: min(lookup[j][m] for m in my_moat_nodes)) if my_moat_nodes else current_pos
            state["action"] = target_action
            return "returning to super-moat"

        c_costs = []
        for j in moat_moves:
            # Gas Model: Agents naturally push each other apart across the super-moat
            congestion = sum(1.0 / (lookup[j][t_pos] + 1e-3) for t_pos in teammate_positions)
            c_costs.append(w_repel * congestion)
            
        min_c = min(c_costs) if c_costs else 0
        exp_weights = [math.exp(-(c - min_c)) for c in c_costs]
        total_weight = sum(exp_weights)
        probs = [w / total_weight for w in exp_weights]
        
        r = random.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                target_action = moat_moves[i]
                break

        state["action"] = target_action
        return "patrolling super-moat"
    
def map_strategy(agent_config):
    return {name: strategy for name in agent_config.keys()}
