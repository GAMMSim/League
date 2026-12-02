"""
attacker for rule v1.4 (red sees defenders only by line of sight).

example_atk.py's structure plus the exploration from gatech_atk_league_sub_july_22.py:
check candidates from vantage points (nodes whose flag sensor covers them) along paths
that never enter a defender's reach, and retreat when cornered.

Changes from simple_v2:
  - A known real flag that can be reached safely is captured before exploring further
    (v2 finished checking every candidate first, giving the defenders time to set up).
  - Attack at break-even (n >= 1.5 * guards) instead of only when strictly ahead.

Only one tunable, SIGHTING_MEMORY (the same 3 ticks example_atk uses). Everything else
comes from the rules: tagging radius, speed, capture radius and the payoff.
"""
from collections import deque

SIGHTING_MEMORY = 3  # sightings older than this many ticks are dropped (as in example_atk)

# Payoff (zero_sum_reward): +1 per capture, -0.5 per attacker tagged; the flag stays after
# a capture, and a tag removes the defender too. n attackers against g guards make about
# n - g captures and lose about g attackers: worth it when (n - g) - 0.5 * g > 0.
ASSAULT_RATIO = 1.5


# ---------------------------------------------------------------------------
# Exploration helpers (from gatech_atk_league_sub_july_22.py, adapted to v1.4)
# ---------------------------------------------------------------------------

def _build_flag_vantage_nodes(nodes, candidates, sees_flag) -> dict:
    """flag -> {nodes whose flag sensor covers it}; sees_flag(v) is coverage_from at v."""
    vantage = {c: {c} for c in candidates}
    for v in nodes:
        for c in sees_flag(v) or ():
            if c in vantage:
                vantage[c].add(v)
    return vantage


def _danger_nodes(rows, threats, tag_radius, speed) -> set:
    """
    Nodes a defender could tag us on next tick. A threat is (node, age): a defender seen
    `age` ticks ago may have moved speed * age since, and moves again before tagging
    (moves are simultaneous), so its reach is tag_radius + speed * (1 + age).
    rows[a][b] is the hop distance a -> b.
    """
    danger = set()
    for pos, age in threats:
        reach = tag_radius + speed * (1 + age)
        danger.update(n for n, d in rows[pos].items() if d <= reach)
    return danger


def _bfs_shortest_safe_path(nbrs, start, goals, danger):
    """
    BFS from start to the nearest node in `goals`, never stepping into a danger node.
    A goal that is itself in danger does not count as reached.
    Returns (goal_reached, path) or (None, None) if no safe path exists.
    """
    goal_set = set(goals)
    if start in goal_set and start not in danger:
        return start, [start]
    visited = {start}
    queue = deque([[start]])
    while queue:
        path = queue.popleft()
        for nbr in nbrs[path[-1]]:
            if nbr in visited or nbr in danger:
                continue
            visited.add(nbr)
            new_path = path + [nbr]
            if nbr in goal_set:
                return nbr, new_path
            queue.append(new_path)
    return None, None


def _threat_arrival(rows, threats, speed) -> dict:
    """theirs[n] = min over threats of dist(p, n) - speed * age: how soon any threat can be on n."""
    theirs = {}
    for p, age in threats:
        lead = speed * age
        for n, d in rows[p].items():
            t = d - lead
            if t < theirs.get(n, float("inf")):
                theirs[n] = t
    return theirs


def _escape_room(option, rows, theirs, tag_radius) -> int:
    """Nodes this attacker, standing on `option`, reaches before any threat could tag it there."""
    inf = float("inf")
    return sum(1 for n, mine in rows[option].items() if mine + tag_radius < theirs.get(n, inf))


def _safe_exploration_step(nodes, nbrs, dist, rows, current_pos, goal_nodes, danger, threats, tag_radius, speed):
    """
    1. A fully danger-free path to some goal exists -- take its first step.
    2. No complete safe path, but we are not threatened right now -- take the safe
       neighbour closest to the goal instead of freezing.
    3. Cornered -- move to the neighbour farthest from the nearest threat; break ties by
       escape room so we do not flee into a dead end.
    """
    goal, path = _bfs_shortest_safe_path(nbrs, current_pos, goal_nodes, danger)
    if goal is not None:
        return path[1] if len(path) > 1 else current_pos

    safe_neighbors = [n for n in nbrs[current_pos] if n not in danger]
    if current_pos not in danger and safe_neighbors and goal_nodes:
        return min(safe_neighbors, key=lambda n: (min(dist(n, g) for g in goal_nodes), n))

    if not threats:
        return current_pos

    options = [current_pos] + list(nbrs[current_pos])
    theirs = _threat_arrival(rows, threats, speed)  # the same for every option: compute once
    return max(options, key=lambda n: (
        n not in danger,
        min(dist(n, p) for p, _ in threats),
        _escape_room(n, rows, theirs, tag_radius),
        -n,
    ))


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------

def strategy(state: dict) -> str:
    from typing import Dict, List, Tuple, Any
    import networkx as nx

    # ===== AGENT CONTROLLER =====
    agent_ctrl = state["agent_controller"]  # Wrapper containing agent state and methods
    current_pos: int = state["curr_pos"]    # Current node ID where agent is located
    current_time: int = state["time"]       # Current game timestep
    team: str = agent_ctrl.team             # Team identifier ('red' or 'blue')

    # Agent parameters
    capture_radius: float = agent_ctrl.capture_radius  # Distance to capture flags

    # ===== RULE CONFIG =====
    rule_config = state["rule_config"]  # Read-only view of red_global, blue_global, environment
    opp_tagging_radius: float = rule_config["blue_global"]["tagging_radius"]  # tagging interaction range
    opp_speed = rule_config["blue_global"]["speed"]                          # hops a defender moves per tick

    # ===== SENSORS =====
    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state["sensor"]  # All sensor data

    candidates: List[int] = agent_ctrl.sensor_data(state, "candidate_flag")["candidate_flags"] if "candidate_flag" in sensors else []  # Possible flag locations

    if "agent" in sensors:  # v1.3 and earlier: omniscient
        enemies: Dict[str, int]   = agent_ctrl.sensor_data(state, "agent")["enemies"]
        teammates: Dict[str, int] = agent_ctrl.sensor_data(state, "agent")["teammates"]
    else:                   # v1.4+: occlusion-limited enemies, whole-map teammates
        enemies    = agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"] if "egocentric_agent" in sensors else {}  # Defenders currently in line of sight {name: node_id}
        teammates  = agent_ctrl.sensor_data(state, "custom_team") if "custom_team" in sensors else {}                       # Teammate agents in game {name: node_id}

    detected_flags: List[int] = agent_ctrl.sensor_data(state, "egocentric_flag")["detected_flags"] if "egocentric_flag" in sensors else []  # Real flags within range

    flag_coverage = agent_ctrl.coverage(state, "egocentric_flag") or frozenset()  # Nodes where this agent would detect a real flag right now

    # ===== AGENT MAP (SHARED) =====
    agent_map = agent_ctrl.map  # Team-shared map with positions and graph
    global_map_payload: Dict[str, Any] = agent_ctrl.sensor_data(state, "global_map")
    global_map_sensor: nx.Graph = global_map_payload["graph"]  # Full graph topology from sensor
    global_map_apsp = global_map_payload.get("apsp")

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
    agent_map.update_time(current_time)
    agent_map.update_agent_position(team, agent_ctrl.name, current_pos, current_time)
    agent_map.update_team_agents(agent_ctrl.enemy_team, enemies, current_time)

    # ===== ONCE PER GAME (team cache): node list, neighbours, vantage points =====
    nodes: List[int] = agent_ctrl.get_team("nodes")
    nbrs: Dict[int, List[int]] = agent_ctrl.get_team("nbrs")
    vantage: Dict[int, set] = agent_ctrl.get_team("vantage")
    if vantage is None:
        nodes = sorted(global_map_sensor.nodes())
        nbrs = {n: sorted(m for m in agent_map.graph.neighbors(n) if m != n) for n in nodes}
        vantage = _build_flag_vantage_nodes(
            nodes, candidates, lambda v: agent_ctrl.coverage_from(state, "egocentric_flag", v))
        agent_ctrl.update_team(nodes=nodes, nbrs=nbrs, vantage=vantage)

    # Distance rows, rows[a][b] = hops a -> b (the graph is directed, so a -> b may differ from
    # b -> a). Copied once per game from global_map's APSP (as example_atk reads it), or built
    # from agent_map.shortest_path_length if there is none. Reading a row directly is much
    # cheaper than calling shortest_path_length for every pair.
    rows: Dict[int, Dict[int, int]] = agent_ctrl.get_team("rows")
    if rows is None:
        INF = float("inf")
        if hasattr(global_map_apsp, "get"):
            rows = {a: {**dict(global_map_apsp.get(a, {})), a: 0} for a in nodes}
        else:
            rows = {a: {b: d for b in nodes if (d := agent_map.shortest_path_length(a, b)) < INF} for a in nodes}
        agent_ctrl.set_team("rows", rows)

    def dist(a, b):
        d = rows[a].get(b)
        return float("inf") if d is None else d

    # ===== FLAG KNOWLEDGE (as in example_atk) =====
    real_known: set = agent_ctrl.get_team("real_flags") or set()         # Real flags any teammate has seen
    checked: set    = agent_ctrl.get_team("checked_candidates") or set()  # Candidates any teammate has settled
    real_known.update(detected_flags)
    checked.update(detected_flags)
    checked.update(c for c in candidates if c in flag_coverage)
    agent_ctrl.update_team(real_flags=real_known, checked_candidates=checked)

    # ===== THREATS: recent sightings =====
    # Sightings from the shared map, so one teammate's sighting warns the whole team.
    # (No death spots: under both_kill the defender that tags is removed as well.)
    alive = set(teammates) | {agent_ctrl.name}
    threats: List[Tuple[int, int]] = [(pos, age) for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team)
                                      if age <= SIGHTING_MEMORY]
    danger = _danger_nodes(rows, threats, opp_tagging_radius, opp_speed)

    # ===== GOAL =====
    claims: Dict[str, Any] = agent_ctrl.get_team("claims") or {}  # {agent name: its current target}
    claimed = {node for name, node in claims.items() if name != agent_ctrl.name and name in alive}
    unchecked = [c for c in candidates if c not in checked]
    goal_nodes: set = set()
    claim = None
    status = "exploring"

    # 1. Capture a known real flag if some capture node can be reached without entering
    #    danger -- before exploring further, while the defenders may not have set up yet.
    # Capture zone of each real flag (nodes within capture_radius of it), built once per flag.
    zones: Dict[int, frozenset] = agent_ctrl.get_team("zones") or {}
    for f in real_known:
        if f not in zones:
            zones[f] = frozenset(n for n in nodes if dist(n, f) <= capture_radius)
    agent_ctrl.set_team("zones", zones)

    reached = None
    if real_known:
        capture_nodes = set().union(*(zones[f] for f in real_known))
        reached, _ = _bfs_shortest_safe_path(nbrs, current_pos, capture_nodes, danger)

    if reached is not None:
        claim = min(real_known, key=lambda f: (dist(reached, f), f))
        goal_nodes = capture_nodes
        status = "capturing"

    elif unchecked:
        # 2. Check a candidate nobody else is heading for, from its nearest safe vantage point.
        targets = [c for c in unchecked if c not in claimed] or unchecked  # Double up rather than idle
        claim = min(targets, key=lambda c: (min(dist(current_pos, v) for v in vantage.get(c, {c})), c))
        goal_nodes = set(vantage.get(claim, {claim}))

    elif real_known:
        # 3. All guarded: wait just outside danger at the nearest real flag, and go in
        #    together once enough attackers are waiting there to make it pay.
        claim = min(real_known, key=lambda f: (dist(current_pos, f), f))
        zone = zones[claim]
        # Attackers and guards move together, so a guard stops a capture only if it ends the
        # assault tick within tag range of the zone: it must start within capture + tag hops.
        guard_range = capture_radius + opp_tagging_radius
        guards = sum(1 for pos, age in threats if age <= 1 and dist(pos, claim) <= guard_range)
        guards = max(guards, 1)  # something is blocking the zone even if nobody saw it

        waiting: Dict[str, Tuple[int, int]] = agent_ctrl.get_team("waiting") or {}  # {attacker: (flag, tick)}
        outside = [n for n in nodes if n not in danger]
        ring_dist = min((dist(n, claim) for n in outside), default=None)
        if ring_dist is not None and current_pos not in danger and dist(current_pos, claim) <= ring_dist + 1:
            waiting[agent_ctrl.name] = (claim, current_time)
        else:
            waiting.pop(agent_ctrl.name, None)
        agent_ctrl.set_team("waiting", waiting)
        n_waiting = sum(1 for name, (f, t) in waiting.items()
                        if f == claim and name in alive and t >= current_time - 1)

        # Break-even counts: (n - g) - 0.5 * g >= 0, so go at n >= 1.5 * g, not only when ahead.
        if agent_ctrl.name in waiting and n_waiting >= ASSAULT_RATIO * guards:
            # Assault: straight at the capture zone, ignoring danger.
            target = min([current_pos] + nbrs[current_pos],
                         key=lambda n: (min(dist(n, z) for z in zone), n))
            claims[agent_ctrl.name] = claim
            agent_ctrl.set_team("claims", claims)
            state["action"] = target
            return "assault"
        goal_nodes = {n for n in outside if dist(n, claim) == ring_dist} if ring_dist is not None else set()
        status = "waiting"

    claims[agent_ctrl.name] = claim
    agent_ctrl.set_team("claims", claims)

    # ===== MOVE =====
    target = _safe_exploration_step(nodes, nbrs, dist, rows, current_pos, goal_nodes, danger, threats,
                                    opp_tagging_radius, opp_speed)

    # ===== OUTPUT =====
    state["action"] = target  # Required: set action for this turn
    return status  # Keep this a constant: an f-string is built on every call even when logging is off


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
