# ucsd_def_v2_r6 -- UCSD defender, second submission for round 6 (from ucsd_defender_r2_py.py, unchanged).
import random


def strategy(state: dict) -> str:
    # BLUE seed: defend flags. apsp routing, presence-first rule.
    # Follow explicit SPEC: Presence-first > Flag-guard > Intercept.

    SPEC = {
        "objective": "Defend real flags while avoiding tags",
        "score_terms": {
            "defend_flags": 1.0,
            "intercept": 0.0,  # disable intercept to prioritize presence rule
        },
        "modes": ["presence_first"]
    }

    agent_ctrl = state["agent_controller"]
    pos = state["curr_pos"]
    # Only use provided apsp distances; no custom BFS
    gm = agent_ctrl.sensor_data(state, "global_map")
    graph = gm.get("graph")
    apsp = gm.get("apsp")
    if apsp is None:
        state["action"] = pos
        return "no apsp"
    neighbors = list(set(graph.neighbors(pos)))
    if not neighbors:
        state["action"] = pos
        return "stuck"

    def dist(a, b):
        # Use apsp lookup; fallback to 10**6 if missing
        try:
            return apsp[a][b]
        except (KeyError, TypeError):
            return 10 ** 6

    flag_data = agent_ctrl.sensor_data(state, "flag")
    flags = flag_data.get("real_flags", [])
    egocentric = agent_ctrl.sensor_data(state, "egocentric_agent")
    near = egocentric.get("enemies", {}) if egocentric else {}
    tower = agent_ctrl.sensor_data(state, "stationary")
    tower_enemies = tower.get("enemies", {}) if tower else {}
    seen_enemies = {**tower_enemies, **near}

    # Only intercept if no real flag is under immediate threat (within 1 hop of an enemy)
    immediate_threat = False
    for node_id, _ in seen_enemies.items():
        # Check if any enemy agent is within 1 hop of the agent's current position
        if dist(node_id, pos) <= 1:
            immediate_threat = True
            break
    
    # Update team_cache for flag_threat and immediate_threat per playbook
    flag_threat = False
    if flags and seen_enemies:
        for node_id, _ in seen_enemies.items():
            # Check if any real flag is within 2 hops of an enemy agent
            for f in flags:
                if dist(node_id, f) <= 2:
                    flag_threat = True
                    break
            if flag_threat:
                break
    
    agent_ctrl.set_team("flag_threat", flag_threat)
    agent_ctrl.set_team("immediate_threat", immediate_threat)
    
    # Recompute fallback_target if real flags exist
    if flags:
        fallback_target = min(flags, key=lambda f: dist(pos, f))
        agent_ctrl.set_team("fallback_target", fallback_target)
    
    # Update team_cache for flag_threat and immediate_threat per playbook (only once)
    # (redundant block removed)

    if seen_enemies and flags and not immediate_threat:
        # Intercept the intruder closest to any flag
        try:
            threat = min(seen_enemies.values(),
                         key=lambda e: min(dist(e, f) for f in flags))
            step = min(neighbors + [pos], key=lambda v: dist(v, int(threat)))
            state["action"] = int(step)
            return "intercepting"
        except (ValueError, KeyError):
            pass

    # Follow playbook logic: Presence-first > Flag-guard > Intercept
    # Check team_cache for flag_threat and immediate_threat
    flag_threat = agent_ctrl.get_team("flag_threat", False)
    immediate_threat = agent_ctrl.get_team("immediate_threat", False)
    fallback_target = agent_ctrl.get_team("fallback_target", None)
    
    # Presence-first: if immediate_threat is True, stay in place
    if immediate_threat:
        state["action"] = pos
        return "presence_threat"
    
    # Check near_flag_danger: any real flag within 1 hop of current position
    near_flag_danger = False
    if flags:
        for f in flags:
            if dist(pos, f) <= 1:
                near_flag_danger = True
                break
    
    # Flag-guard: if near_flag_danger is True (flag within 1 hop), stay to guard
    if near_flag_danger and flags:
        state["action"] = pos
        return "guarding"
    
    # Otherwise, follow fallback_target movement
    if flags and fallback_target is not None:
        # Use AgentMap's shortest_path_step method (correct API)
        mp = agent_ctrl.map
        if hasattr(mp, "graph") and mp.graph is not None:
            next_node = mp.shortest_path_step(pos, fallback_target)
            state["action"] = int(next_node)
            return "moving_to_flag"
        else:
            # Fallback: stay if no graph attached
            state["action"] = pos
            return "presence"
    else:
        # No flags or no fallback, stay
        state["action"] = pos
        return "presence"
    
    # Only assign posts after flag defense; don't use posts logic when flags exist

    # Remove redundant intercept/guarding logic; playbook handles all cases
    # Presence-first and flag-guard are already handled above
    # No need for extra guarding_threat or holding logic
    pass  # Let the playbook logic above decide action


def map_strategy(agent_config):
    return {name: strategy for name in agent_config}