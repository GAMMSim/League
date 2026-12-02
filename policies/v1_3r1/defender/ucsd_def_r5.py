import random
SPEC = {
    "objective": "Maximize defensive efficiency by prioritizing threat response and maintaining strategic positioning to counter attacker patterns, especially in critical proximity scenarios.",
    "score_terms": {
        "threat_response": 0.6,
        "retreat_efficiency": 0.2,
        "path_control": 0.1,
        "enemy_proximity": -0.05,  # Reduce penalty to allow closer positioning for interception
        "high_traffic_intercept": 0.6,  # Prioritize high-traffic intercepts
        "flank_efficiency": 0.05,  # Reduce weight for flanking behavior
        "intercept_energy": -0.05,  # Penalize intercepts if agent is low on energy
        "intercept_cooperation": 0.05,  # Reward intercepts when multiple agents are nearby
    },
    "modes": ["retreat", "intercept", "path_control", "high_traffic_intercept", "flank", "coverage"],
}
def strategy(state: dict) -> str:
    agent_ctrl = state["agent_controller"]
    pos = state["curr_pos"]
    sensors = state["sensor"]
    gm = agent_ctrl.sensor_data(state, "global_map") or {}
    graph = gm.get("graph")
    apsp = gm.get("apsp")
    if graph is None:
        state["action"] = pos
        return "no map"
    neighbors = list(set(graph.neighbors(pos)))
    if not neighbors:
        state["action"] = pos
        return "stuck"
    # Precompute distances to flags and enemies
    flags = agent_ctrl.sensor_data(state, "flag")["real_flags"] \
        if "flag" in sensors else []
    rule_config = state["rule_config"]
    near = agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"] \
        if "egocentric_agent" in sensors else {}
    seen_enemies = near
    # Set default radii if not provided
    capture_radius = rule_config.get("capture_radius", 2)
    tagging_radius = rule_config.get("tagging_radius", 1)
    def dist(a, b):
        if apsp is not None:
            try:
                return apsp[a][b]
            except (KeyError, TypeError):
                pass
        seen, frontier = {a}, [a]
        for depth in range(1, 25):
            nxt = []
            for u in frontier:
                for v in graph.neighbors(u):
                    if v == b:
                        return depth
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        return 10 ** 6
    from scipy.sparse.csgraph import shortest_path
    from collections import defaultdict
    import networkx as nx
    flags = agent_ctrl.sensor_data(state, "flag")["real_flags"] \
        if "flag" in sensors else []
    rule_config = state["rule_config"]
    near = agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"] \
        if "egocentric_agent" in sensors else {}
    seen_enemies = near
    # Check if capture_radius and tagging_radius are available in rule_config
    if "capture_radius" not in rule_config:
        rule_config["capture_radius"] = 2  # default value based on problem description
    if "tagging_radius" not in rule_config:
        rule_config["tagging_radius"] = 1  # default value based on problem description
    # Get the capture and tagging radii
    capture_radius = rule_config["capture_radius"]
    tagging_radius = rule_config["tagging_radius"]
    # Add additional checks for proximity-based actions
    if "tagging_radius" in rule_config and "capture_radius" in rule_config:
        if tagging_radius < 1:
            tagging_radius = 1
        if capture_radius < 2:
            capture_radius = 2
    # Use a weighted score to choose the best action
    scores = {
        "retreat": 0.0,
        "random": 0.0,
        "path_control": 0.0,
        "intercept": 0.0,
        "flank": 0.0,
        "high_traffic_intercept": 0.0
    }
    # Option 1: Intercept closest enemy
    closest_to_flag = None
    if seen_enemies:
        try:
            closest_to_flag = min(seen_enemies.values(), key=lambda e: min(dist(e, f) for f in flags))
        except ValueError:
            # No enemies to intercept, default to random move
            scores["random"] = 1.0
        else:
            # Calculate the distance from the current position to the enemy
            current_to_enemy_dist = dist(pos, closest_to_flag)
            # If the enemy is within 1 hop of the current position, prioritize intercepting
            if current_to_enemy_dist <= 1:
                scores["intercept"] = 0.7
            # If the enemy is within 3 hops of the current position, prioritize flanking
            elif current_to_enemy_dist <= 3:
                scores["flank"] = 0.6
            # Penalize being too close to enemies (enemy_proximity)
            scores["enemy_proximity"] = -0.05 * current_to_enemy_dist
            # Boost score for intercept if enemy is within tagging radius
            if current_to_enemy_dist <= tagging_radius:
                scores["intercept"] += 0.25
            # Boost score for intercept if enemy is within capture radius
            if current_to_enemy_dist <= capture_radius:
                scores["intercept"] += 0.25
            # Boost score for high-traffic intercept if enemy is within tagging radius
            if current_to_enemy_dist <= tagging_radius:
                scores["high_traffic_intercept"] += 0.3
            # Boost score for high-traffic intercept if enemy is within capture radius
            if current_to_enemy_dist <= capture_radius:
                scores["high_traffic_intercept"] += 0.3
            # Add bonus for intercepting enemies near high-traffic zones
            if seen_enemies and flags:
                for e in seen_enemies.values():
                    for f in flags:
                        if dist(e, f) <= 2:
                            scores["intercept"] += 0.15
                            break
            # Boost score for high-traffic intercepts
            if seen_enemies and flags:
                for e in seen_enemies.values():
                    for f in flags:
                        if dist(e, f) <= 2:
                            scores["high_traffic_intercept"] += 0.2
                            break
            # Penalize intercepts if agent is low on energy
            if hasattr(agent_ctrl, "cache") and agent_ctrl.cache.get("energy", 1.0) < 0.5:
                scores["high_traffic_intercept"] -= 0.2
    # Option 2: Retreat
    best_retreat_node = None
    try:
        nearest_enemy = min(seen_enemies.values(), key=lambda e: dist(pos, e))
    except ValueError:
        # No enemies to retreat from, skip this option
        scores["retreat"] = 0
    else:
        enemy_distance = dist(pos, nearest_enemy)
        # Retreat to the node that maximizes distance to the nearest enemy while staying within 2 hops of a flag
        if neighbors:
            # Filter neighbors to those within 2 hops of a flag
            valid_neighbors = []
            for n in neighbors:
                for f in flags:
                    if dist(n, f) <= 2:
                        valid_neighbors.append(n)
                        break
            if valid_neighbors:
                best_retreat_node = max(valid_neighbors, key=lambda n: dist(n, nearest_enemy))
                scores["retreat"] = 0.6
        # Penalize proximity to enemies
        scores["enemy_proximity"] = -0.05 * enemy_distance
        # Boost retreat score if enemy is within tagging radius
        if enemy_distance <= tagging_radius:
            scores["retreat"] += 0.2
        # Boost retreat score if enemy is within capture radius
        if enemy_distance <= capture_radius:
            scores["retreat"] += 0.2
        # Penalize retreat if agent is low on energy
        if hasattr(agent_ctrl, "cache") and agent_ctrl.cache.get("energy", 1.0) < 0.5:
            scores["retreat"] -= 0.2
    # Option 3: Path control
    best_path_control_node = None
    max_score = -1
    for n in neighbors:
        # Distance to nearest flag
        try:
            flag_distance = min(dist(n, f) for f in flags)
        except ValueError:
            flag_distance = 10 ** 6
        # Distance to nearest enemy
        try:
            enemy_distance = min(dist(n, e) for e in seen_enemies.values())
        except ValueError:
            enemy_distance = 10 ** 6
        # Score: closer to flag, farther from enemy
        score = flag_distance - enemy_distance
        if score > max_score:
            max_score = score
            best_path_control_node = n
    if best_path_control_node is not None:
        # Move to the best path control node
        scores["path_control"] = 0.3
        state["action"] = int(best_path_control_node)
        return "path_control"
    # Penalize random move if agent is low on energy
    if hasattr(agent_ctrl, "cache") and agent_ctrl.cache.get("energy", 1.0) < 0.5:
        scores["random"] -= 0.2
    # Choose the action with the highest score
    best_mode = max(scores, key=scores.get)
    # If no clear mode, default to random
    if best_mode == "random":
        scores["random"] = 1.0
    # Option 2: Retreat
    if best_retreat_node is not None:
        # Move to the best retreat node
        state["action"] = int(best_retreat_node)
        return "retreat"
    elif best_mode == "intercept":
        # Move to the closest enemy
        state["action"] = int(closest_to_flag)
        return "intercept"
    elif best_mode == "high_traffic_intercept":
        # Move to the closest enemy
        state["action"] = int(nearest_enemy)
        return "high_traffic_intercept"
    elif best_mode == "path_control":
        # Move to the best path control node
        state["action"] = int(best_path_control_node)
        return "path_control"
    elif best_mode == "flank":
        # Move to the closest enemy for flanking
        state["action"] = int(closest_to_flag)
        return "flank"
    else:
        # Default to a random move if no clear option is chosen
        state["action"] = int(random.choice(neighbors))
        return "random"
    # Penalize random move if agent is low on energy
    if hasattr(agent_ctrl, "cache") and agent_ctrl.cache.get("energy", 1.0) < 0.5:
        scores["random"] -= 0.2
def map_strategy(agent_config):
    return {name: strategy for name in agent_config}