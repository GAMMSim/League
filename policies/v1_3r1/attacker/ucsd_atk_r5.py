import random
import heapq
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import defaultdict, deque
import networkx as nx

SPEC = {
    "objective": "Split team into decoy and flanking roles: one agent draws defenders while others flank through low-coverage areas to maximize flag capture and minimize defender coordination",
    "score_terms": {
        "flag_capture": 25.0,              # Prioritize capturing flags
        "team_coordination": 15.0,         # Spread out to cover more area and avoid clustering
        "mobility": 10.0,                  # Balance movement to avoid predictability
        "decoy_efficiency": 35.0,          # Prioritize decoy strategy to draw defenders
        "flanking_efficiency": 25.0,       # Prioritize flanking through low-coverage areas
        "defender_reveal": 15.0            # Maximize information gain about defender positions
    },
    "modes": ["capture"]
}

def strategy(state: dict) -> str:
    agent_ctrl = state["agent_controller"]
    pos = state["curr_pos"]
    sensors = state["sensor"]
    rule_config = state["rule_config"]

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

    # Read flags and enemies
    detected_flags = agent_ctrl.sensor_data(state, "egocentric_flag")["detected_flags"] if "egocentric_flag" in sensors else []
    candidate_flags = agent_ctrl.sensor_data(state, "candidate_flag")["candidate_flags"] if "candidate_flag" in sensors else []
    
    # Check for "agent" sensor before accessing enemy_positions and team_positions
    if "agent" in sensors:
        enemy_positions = agent_ctrl.sensor_data(state, "agent")["enemies"]
        team_positions = agent_ctrl.sensor_data(state, "agent")["teammates"]
    else:
        enemy_positions = {}
        team_positions = {}
    
    tower = agent_ctrl.sensor_data(state, "stationary") or {}
    seen_enemies = dict(tower.get("enemies", {}))
    seen_enemies.update(enemy_positions)
    
    # Update defender positions cache
    agent_ctrl.set_team("defender_positions", {**seen_enemies, **enemy_positions})

    # Team coordination: flag claims, threat tracking, and patrol assignment
    posts = agent_ctrl.get_team("posts", {})
    claims = agent_ctrl.get_team("claims", {})
    threat_cache = agent_ctrl.get_team("threat_cache", {})
    my_post = posts.get(agent_ctrl.name)
    my_claim = claims.get(agent_ctrl.name)
    taken_posts = {v for k, v in posts.items() if k != agent_ctrl.name}
    taken_claims = {v for k, v in claims.items() if k != agent_ctrl.name}
    # Add a new cache for defender positions
    defender_positions = agent_ctrl.get_team("defender_positions", {})

    # Get all agents (including self)
    all_agents = [name for name in posts if name != agent_ctrl.name] + [agent_ctrl.name]
    all_agents = list(set(all_agents))
    agent_positions = {name: posts.get(name, pos) for name in all_agents}

    # Build danger map: nodes with high enemy proximity
    danger_map = defaultdict(int)
    for name, enemy_pos in seen_enemies.items():
        for node in graph.nodes:
            if dist(enemy_pos, node) <= rule_config.get("tagging_radius", 1) + 1:
                danger_map[node] += 1
    
    # If no enemy positions are known, skip danger map for now
    if not seen_enemies:
        danger_map = defaultdict(int)
        # Assume all flags are equally vulnerable until we get more info
        for flag in candidate_flags:
            danger_map[flag] = 0.5

    # Check if any teammates have died or flags have been confirmed and re-solve flag assignment
    if (agent_ctrl.get_team("last_team_size", len(all_agents)) != len(all_agents) or 
        agent_ctrl.get_team("confirmed_flags", set()) != set(candidate_flags)):
        agent_ctrl.set_team("last_team_size", len(all_agents))
        # Re-solve flag assignment
        confirmed_flags = agent_ctrl.get_team("confirmed_flags", set())
        # Only re-solve if we have any candidate flags
        if candidate_flags:
            # Calculate distances and defender coverage for all agents and flags
            flag_distances = []
            for agent in all_agents:
                row = []
                for flag in candidate_flags:
                    # Calculate distance to flag
                    distance = dist(agent_positions[agent], flag)
                    # Add a penalty for high-coverage flags (more defenders nearby)
                    defenders_in_range = sum(1 for name, pos in seen_enemies.items() if dist(pos, flag) <= rule_config.get("tagging_radius", 1))
                    # Add bonus for confirmed flags and flags with low defender coverage
                    if flag in confirmed_flags:
                        row.append(distance + 0.1 * defenders_in_range - 1.0)
                    elif sum(1 for name, pos in seen_enemies.items() if dist(pos, flag) <= rule_config.get("tagging_radius", 1)) < 2:
                        row.append(distance + 0.1 * defenders_in_range - 0.5)
                    else:
                        row.append(distance + 0.1 * defenders_in_range)
                flag_distances.append(row)
            # Use linear_sum_assignment to assign agents to flags for capture strategy
            # We want to minimize total distance and ensure even distribution
            cost_matrix = flag_distances
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            new_assignments = [None] * len(all_agents)
            for r, c in zip(row_ind, col_ind):
                new_assignments[r] = candidate_flags[c]
            for i, flag in enumerate(new_assignments):
                if flag is None:
                    new_assignments[i] = min(candidate_flags, key=lambda f: dist(agent_positions[all_agents[i]], f))
            # Update confirmed flags based on detected flags
            agent_ctrl.set_team("confirmed_flags", set(detected_flags))
            # If no flags are confirmed, we need to prioritize probing to reveal defender positions
            if not confirmed_flags and candidate_flags:
                # Pick the flag with the lowest defender coverage to probe
                target_flag = min(candidate_flags, key=lambda f: sum(1 for name, pos in seen_enemies.items() if dist(pos, f) <= rule_config.get("tagging_radius", 1)))
                # Assign all agents to this flag to probe it
                agent_ctrl.set_team("assignments", [target_flag] * len(all_agents))
                # Set the team's confirmed_flags to include this flag
                agent_ctrl.set_team("confirmed_flags", set([target_flag]))
    # Build flag assignment matrix for capture strategy
    # Assign each agent to a flag based on proximity, defender coverage, and synchronization
    flag_distances = []
    for agent in all_agents:
        row = []
        for flag in candidate_flags:
            # Calculate distance to flag
            distance = dist(agent_positions[agent], flag)
            # Add a penalty for high-coverage flags (more defenders nearby)
            defenders_in_range = sum(1 for name, pos in seen_enemies.items() if dist(pos, flag) <= rule_config.get("tagging_radius", 1))
            # Add a bonus for flags that are already detected
            if flag in detected_flags:
                row.append(distance + 0.1 * defenders_in_range - 1.0)
            elif sum(1 for name, pos in seen_enemies.items() if dist(pos, flag) <= rule_config.get("tagging_radius", 1)) < 2:
                row.append(distance + 0.1 * defenders_in_range - 0.5)
            else:
                row.append(distance + 0.1 * defenders_in_range)
        flag_distances.append(row)
    # Use linear_sum_assignment to assign agents to flags for capture strategy
    # We want to minimize total distance and ensure even distribution
    cost_matrix = flag_distances
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    new_assignments = [None] * len(all_agents)
    for r, c in zip(row_ind, col_ind):
        new_assignments[r] = candidate_flags[c]
    for i, flag in enumerate(new_assignments):
        if flag is None:
            new_assignments[i] = min(candidate_flags, key=lambda f: dist(agent_positions[all_agents[i]], f))
    # Update team cache with new assignments
    agent_ctrl.set_team("assignments", new_assignments)
    # Track the best assignment for this agent
    target = new_assignments[all_agents.index(agent_ctrl.name)]

    # Route around danger: maintain a danger map from seen enemies and tower positions in rule_config, and path through low-danger nodes even when longer
    def find_low_danger_path(start, end):
        # Use Dijkstra's algorithm to find the path with the lowest danger-weighted distance
        # Combine danger level with distance to the target
        danger_weights = {node: danger_map.get(node, 0) for node in graph.nodes}
        
        # Create a priority queue for Dijkstra's algorithm
        # Priority is a combination of danger and distance to the target
        pq = [(danger_weights[start] + dist(start, end), start, [start])]
        visited = set()
        
        while pq:
            priority, current, path = heapq.heappop(pq)
            if current == end:
                return path
            if current in visited:
                continue
            visited.add(current)
            for neighbor in graph.neighbors(current):
                if neighbor not in visited:
                    new_danger = danger_weights[neighbor]
                    new_distance = dist(neighbor, end)
                    new_priority = new_danger + new_distance
                    heapq.heappush(pq, (new_priority, neighbor, path + [neighbor]))
        return None  # No path found

    path = find_low_danger_path(pos, target)
    if path:
        next_step = path[1] if len(path) > 1 else pos  # Move one step along the path or stay in place
    else:
        # Fallback to shortest path if no low-danger path is found
        next_step = min(neighbors + [pos], key=lambda v: dist(v, target))

    # Update the team cache with the current position
    agent_ctrl.set_team("posts", {agent_ctrl.name: next_step})
    
    # Update team cache with decoy and flanking roles
    # (decoy_agent is now determined by the synchronized capture logic)
    agent_ctrl.set_team("decoy", None)
    agent_ctrl.set_team("flanking_agents", [])

    state["action"] = next_step
    return "capturing flag"


def map_strategy(agent_config):
    return {name: strategy for name in agent_config}
