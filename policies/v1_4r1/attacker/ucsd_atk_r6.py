def strategy(state: dict) -> str:
    agent_ctrl = state["agent_controller"]
    pos = state["curr_pos"]
    
    # Always required: set action (stay by default)
    state["action"] = int(pos)
    
    egocentric = agent_ctrl.sensor_data(state, "egocentric_agent")
    egoflags = agent_ctrl.sensor_data(state, "egocentric_flag")
    candidate_flags = agent_ctrl.sensor_data(state, "candidate_flag")
    global_map = agent_ctrl.sensor_data(state, "global_map")
    
    # Early return if no egocentric data (should not happen)
    if egocentric is None or egoflags is None or candidate_flags is None or global_map is None:
        return "stay"
    
    detected_flags = egoflags["detected_flags"]  # already a list
    enemies = egocentric["enemies"]
    candidate_nodes = candidate_flags["candidate_flags"]
    apsp = global_map["apsp"]
    
    # MovementPolicy: if any detected flag, move toward nearest detected flag (capture priority).
    # Else if enemies sighted, move away from nearest enemy (avoid tagging).
    # Else explore nearest candidate.
    
    # 1. Flag capture priority (only if we have detected flags)
    if detected_flags:
        closest_detected = min(detected_flags, key=lambda f: apsp[pos][f])
        if apsp[pos][closest_detected] > 0:  # not on flag
            neighbors = list(global_map["graph"].neighbors(pos))
            if neighbors:
                best_neighbor = min(neighbors, key=lambda n: apsp[n][closest_detected])
                if best_neighbor != pos:
                    state["action"] = int(best_neighbor)
        # On/adjacent to flag: stay (attempt capture) - no need to move toward flag
    # 2. Avoid tagging when enemies are sighted (only move away from nearest enemy)
    elif enemies:
        # Find nearest enemy node (use the enemy positions from egocentric["enemies"])
        # egocentric["enemies"] maps AgentName -> node_id, so get node ids
        enemy_nodes = list(egocentric["enemies"].values())
        if enemy_nodes:
            nearest_enemy_node = min(enemy_nodes, key=lambda n: apsp[pos][n])
            # Move away: pick neighbor with max distance to nearest enemy
            neighbors = list(global_map["graph"].neighbors(pos))
            if neighbors:
                # Choose neighbor that maximizes distance to nearest_enemy_node
                best_away = max(neighbors, key=lambda n: apsp[n][nearest_enemy_node])
                if best_away != pos:
                    state["action"] = int(best_away)
    # 3. Else explore nearest candidate flag
    else:
        if candidate_nodes:
            # Remove current position if it's a candidate (we're already there)
            candidate_nodes = [f for f in candidate_nodes if f != pos]
            if candidate_nodes:
                closest_candidate = min(candidate_nodes, key=lambda f: apsp[pos][f])
                neighbors = list(global_map["graph"].neighbors(pos))
                if neighbors:
                    best_neighbor = min(neighbors, key=lambda n: apsp[n][closest_candidate])
                    if best_neighbor != pos:
                        state["action"] = int(best_neighbor)
    
    # Return label reflecting policy (simple and consistent)
    if detected_flags and apsp[pos][min(detected_flags, key=lambda f: apsp[pos][f])] <= 1:
        return "capture"
    elif enemies:
        # Only return "stay" if we actually stayed (i.e., no safe away move found)
        # Otherwise return "away" for tagging avoidance
        # Check if we moved this turn
        if state["action"] != pos:
            return "away"  # moved away from enemy
        else:
            return "stay"
    else:
        if state["action"] != pos:  # moved this turn
            return "explore"
        else:
            return "stay"

# SPEC updated to reflect simplified policy
SPEC = {
    "objective": "Capture discovered real flags",
    "score_terms": {
        "detect": 1.0,
        "move": 1.5,
        "avoid_tag": 0.2,  # small weight for tag avoidance when enemies sighted
    },
    "modes": ["detect_first"]  # only detect-first mode now
}

def map_strategy(agent_config):
    strategy_dict = {}
    for name in agent_config:
        if name.startswith('red_'):
            strategy_dict[name] = strategy
    return strategy_dict
