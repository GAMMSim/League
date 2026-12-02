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
        for f in flags:
            if dist(node_id, f) <= 1:
                immediate_threat = True
                break
        if immediate_threat:
            break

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

    # Flag-defense rule (highest priority): if real flags exist, move toward nearest real flag
    if flags:
        # Find nearest real flag by apsp
        try:
            nearest_flag = min(flags, key=lambda f: dist(pos, f))
        except (ValueError, KeyError):
            nearest_flag = pos  # fallback
        
        # If already at flag or adjacent, stay (guarding)
        if dist(pos, nearest_flag) <= 1:
            state["action"] = pos
            return "guarding"
        
        # Move one hop toward nearest flag (simple greedy step)
        best_step = None
        best_dist = dist(pos, nearest_flag)
        for v in neighbors + [pos]:
            d = dist(v, nearest_flag)
            if d < best_dist:
                best_dist = d
                best_step = v
        state["action"] = int(best_step)
        return "moving_to_flag"
    
    # Only assign posts after flag defense; don't use posts logic when flags exist

    # Only use intercept logic when NO real flags are under immediate threat
    # Immediate threat: any enemy within 1 hop of any real flag
    # Reuse immediate_threat check already computed above
    if flags and immediate_threat:
        # Stay to avoid moving into danger; guard current position
        state["action"] = pos
        return "guarding_threat"
    # Otherwise use flag-defense (already handled above), skip intercept when threat exists
    # No need to repeat threat check
    
    # Fallback: stay to avoid wandering and reduce tag risk
    state["action"] = pos
    return "holding"


def map_strategy(agent_config):
    return {name: strategy for name in agent_config}