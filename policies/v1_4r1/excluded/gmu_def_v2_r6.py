# gmu_def_v2_r6 — gmu_def_v1_r6 with the lowest-priority key summing only weak
# spots: advantage clipped at 0 before summing, so a target node the defenders
# already win (advantage > 0) adds nothing; the key is patrol_weak_scores.
# Meant to stop v1 rewarding piling onto safe nodes. Against example_atk over
# the 30 example configs: mean blue payoff -0.190 vs base -0.140, again every
# difference one fewer tag, so v1's losses are not explained by that pile-up.
#
# gmu_def_v1_r6 — gmu_def_base_r6 plus one lowest-priority Phase 2 key,
# patrol_sum_scores: the advantage index summed over every target node instead
# of taking the worst one. Every key above scores a joint move by its single
# worst pair or node, so a defender not responsible for that worst spot could
# go anywhere at equal score, and base broke those ties by enumeration order
# (the defender's last-listed neighbour). The sum sees every defender's
# position. Being last, it only chooses among moves that tie on all seven base
# keys. Against example_atk over the 30 example configs: mean blue payoff
# -0.210 vs base -0.140, every difference one fewer tag.
#
# gmu_def_base_r6 — gmu_def_r5 ported to rule v1.4 / the v6.08 API (tower
# coverage via agent_ctrl.coverage, teammates via sensor_data), with attacker
# detection widened to every sensor the team has. r5 acted only on attackers
# the towers saw; defenders' own egocentric_agent sightings were written to the
# shared map and never read back. This reads them, so Phase 2 also reacts to
# attackers a defender spots outside tower coverage. The protected region is
# unchanged: Phase 1 still builds boundaries from tower coverage alone.
#
# gmu_def_aggp2_r5 — round 4, attempt 1.
# Built on gmu_def_deploy075_r5 (round 3 winner, this round's baseline:
# DEPLOY_WEIGHT=0.75, HIGH_RISK_RADIUS_OFFSET=0, advantage-index patrol),
# adding one new lever: AGGRESSIVE_MARGIN_THRESHOLD — the gate that decides
# when Phase 2 promotes tag_scores above the regular-boundary tiers
# ("aggressive mode"). The baseline hardcodes this as a literal `>= 0` (only
# go aggressive once attacker-pair coverage margin is non-negative).
#
# Round 3's Attempt 4 (`gmu_def_aggm1_r5.py`, AGGRESSIVE_MARGIN_THRESHOLD=-1,
# a LOOSENING that lets Phase 2 go aggressive slightly before full attacker
# coverage is guaranteed) was REJECTED at the multi-attacker gate: clean vs
# gmu_atk_r5 (0/30 known-config regressions, 0/36 fresh-config changes at
# all) but a genuine +2.5 catastrophic blowup vs gatech_atk_r5 on a
# R5B5F3-5 config. Round 3's own inner sweep on that same threshold (see
# docs/gmu_r5_defender_round3_progress.md Attempt 4) also tried the OPPOSITE,
# more conservative direction (+1, +2 — require MORE margin before going
# aggressive) purely as a screening data point, never materialized into a
# real file: +1 had zero effect, +2 was a smaller but real win (-0.0750 on
# the 12-config fast screen). This file tests that untried, safer-looking
# direction as a real variant on top of the current (deploy075) baseline —
# re-swept fresh here since deploy075 changes DEPLOY_WEIGHT from that
# earlier sweep's DEPLOY_WEIGHT=0 (round 4 12-config fast screen: +1 tied
# baseline exactly, +2 and +3 tied at -0.0750; +2 chosen as the milder of
# the two, same reasoning round 3 applied when picking -1 over -2 for the
# opposite/rejected direction). See
# docs/gmu_r5_defender_round4_progress.md Attempt 1 for full results
# including the multi-attacker gate.
AGGRESSIVE_MARGIN_THRESHOLD = 2

# Deployment weight k: only used in Phase 1 (static position selection).
# Coverage condition: DEPLOY_WEIGHT * dist(s, p) + dist(p, t) <= dist(b, t)
# Set to 0.0 for pure static coverage (no deployment penalty). Unchanged
# from deploy075 (round 3 winner) — this file only adds the margin lever
# above.
DEPLOY_WEIGHT = 0.75

# Phase 1 position search mode: "greedy" or "exhaustive"
# "exhaustive" runs brute-force up to MAX_EXHAUSTIVE_SECONDS then uses best found.
SEARCH_MODE = "greedy"
# SEARCH_MODE = "exhaustive"
MAX_EXHAUSTIVE_SECONDS = 500

# High-risk boundary radius = opp_capture_radius + this offset. hrfix used a
# hardcoded +1. Item #4/#5 assignment-polish sweep (round 2) found
# HIGH_RISK_RADIUS_OFFSET=0 (DEPLOY_WEIGHT left at 0) was among the best
# fast-screen performers (avg red_payoff 0.9250 -> 0.7083) and, unlike
# HIGH_RISK_RADIUS_OFFSET=2 (also a fast-screen top performer) or
# DEPLOY_WEIGHT=1.0, did NOT reproduce the catastrophic capture found on a
# fresh R5B5F3-5 config (see docs/gmu_r5_defender_round2_progress.md
# Attempt 6) — shrinking the strict high-risk zone appears to let Phase 1's
# greedy set cover satisfy more of the remaining (regular + high-risk)
# pairs overall, rather than getting stuck failing the widened strict set.
HIGH_RISK_RADIUS_OFFSET = 0

# Oldest attacker sighting (in ticks) that still counts as visible. Phase 2
# runs once per tick, in whichever defender moves first; teammates that move
# after it have not reported this tick yet, so their newest sightings are one
# tick old. 0 would drop every teammate's sighting; 1 keeps them at the cost
# of a position up to one step stale (attacker speed is 1).
ATTACKER_SIGHTING_MAX_AGE = 1


def _beats_high_risk(reach, threshold) -> bool:
    """High-risk boundary/target pairs normally require a strict beat
    (reach < threshold) since the boundary is close enough to the flag that
    a tie isn't safe. But when threshold == 0 the boundary node coincides
    with (or is already at) the target node — no placement can achieve a
    negative distance, so the pair is unconditionally unsatisfiable under a
    strict rule. Treat reach == 0 (already there) as covered in that one
    degenerate case; everywhere threshold > 0 the strict rule is unchanged.
    """
    if threshold == 0:
        return reach <= 0
    return reach < threshold


def strategy(state):
    from typing import Dict, List, Tuple, Any
    import networkx as nx
    from lib.core.console import info, debug

    # ===== AGENT CONTROLLER =====
    agent_ctrl = state["agent_controller"]
    current_pos: int = state["curr_pos"]
    current_time: int = state["time"]
    team: str = agent_ctrl.team
    red_payoff: float = state["payoff"]["red"]
    blue_payoff: float = state["payoff"]["blue"]

    speed: float = agent_ctrl.speed
    tagging_radius: float = agent_ctrl.tagging_radius

    rule_config = state["rule_config"]
    opp_capture_radius: float = rule_config["red_global"]["capture_radius"]

    cache = agent_ctrl.cache

    # ===== AGENT MAP =====
    agent_map = agent_ctrl.map
    global_map_payload: Dict[str, Any] = agent_ctrl.sensor_data(state, "global_map")
    global_map_sensor: nx.Graph = global_map_payload["graph"]
    global_map_apsp = global_map_payload.get("apsp")

    if agent_map.graph is None:
        nodes_data: Dict[int, Dict[str, Any]] = {
            node_id: global_map_sensor.nodes[node_id]
            for node_id in global_map_sensor.nodes()
        }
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

    if "custom_team" in state["sensor"]:
        for teammate_name, teammate_pos in agent_ctrl.sensor_data(state, "custom_team").items():
            agent_map.update_agent_position(team, teammate_name, teammate_pos, current_time)

    if "egocentric_agent" in state["sensor"]:
        _enemy = agent_ctrl.enemy_team
        for agent_name, node_id in agent_ctrl.sensor_data(state, "egocentric_agent")["enemies"].items():
            agent_map.update_agent_position(_enemy, agent_name, node_id, current_time)

    # ===== SENSORS =====
    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state["sensor"]

    real_flags: List[int] = agent_ctrl.sensor_data(state, "flag")["real_flags"] if "flag" in sensors else []

    # ===== DECISION LOGIC =====
    target: int = current_pos

    # ----- Build sensor region -----
    stationary: Dict[str, Any] = agent_ctrl.sensor_data(state, "stationary") or {"enemies": {}, "teammates": {}, "detections": []}
    sensor_region = set(agent_ctrl.coverage(state, "stationary") or ())  # Nodes watched by all towers combined

    # ----- Dynamic defender count -----
    teammates_sensor: Dict[str, int] = agent_ctrl.sensor_data(state, "custom_team") if "custom_team" in sensors else {}
    n_defenders = 1 + len(teammates_sensor)

    defender_starts: Dict[str, int] = {agent_ctrl.name: current_pos}
    defender_starts.update(teammates_sensor)

    if n_defenders != agent_ctrl.get_team("n_defenders_cached", -1):
        if not agent_ctrl.get_team("phase2_active", False):
            # Before Phase 2: redo Phase 1 precomputation with new defender count.
            agent_ctrl.set_team("positions_computed", False)
        # In Phase 2: do nothing — defender_starts is rebuilt from sensors every turn,
        # so the computation naturally adapts to any change in active defenders.

    # ----- Detect visible attackers from every sensor -----
    # Towers and this agent's egocentric sensor report now; teammates' egocentric
    # sightings arrive through the shared map (see ATTACKER_SIGHTING_MAX_AGE).
    # Writing tower sightings to the map too keeps one merged record, where the
    # latest sighting of each attacker wins.
    _enemy = agent_ctrl.enemy_team
    for agent_name, node_id in stationary["enemies"].items():
        agent_map.update_agent_position(_enemy, agent_name, node_id, current_time)
    visible_attackers: Dict[str, int] = {
        agent_name: node_id
        for agent_name, node_id, age in agent_map.get_team_agents(_enemy)
        if age <= ATTACKER_SIGHTING_MAX_AGE
    }

    # =========================================================
    # PHASE 1: ONE-TIME PRECOMPUTATION
    # Finds optimal static positions for all defenders.
    # Caches distance tables for reuse in Phase 2.
    # Only the first agent to run this block does the work;
    # subsequent agents read from team_cache.
    # =========================================================
    if not agent_ctrl.get_team("positions_computed", False):
        if "flag" in sensors and agent_map.graph is not None and sensor_region:
            graph = agent_map.graph

            info(f"[{agent_ctrl.name}] ===== PHASE 1 PRECOMPUTATION START =====")
            debug(f"[{agent_ctrl.name}] Defenders: {n_defenders}, DEPLOY_WEIGHT: {DEPLOY_WEIGHT}")
            debug(f"[{agent_ctrl.name}] Defender starts: { {k: v for k, v in sorted(defender_starts.items())} }")
            debug(f"[{agent_ctrl.name}] Sensor region: {len(sensor_region)} nodes")

            # Step 2: Boundary nodes — sensor region nodes with a neighbor outside
            boundary_nodes = [
                n for n in sensor_region
                if any(nb not in sensor_region for nb in graph.neighbors(n))
            ]
            debug(f"[{agent_ctrl.name}] Boundary nodes ({len(boundary_nodes)}): {sorted(boundary_nodes)}")

            # Step 3: Target nodes — within attacker capture radius of any flag
            target_nodes = [
                n for n in graph.nodes()
                if any(
                    agent_map.shortest_path_length(n, f) <= opp_capture_radius
                    for f in real_flags
                )
            ]
            debug(f"[{agent_ctrl.name}] Real flags: {real_flags}")
            debug(f"[{agent_ctrl.name}] Target nodes ({len(target_nodes)}): {sorted(target_nodes)}")

            # High-risk boundaries: within opp_capture_radius + offset of any flag.
            # These require strict (<) coverage so that when an attacker actually
            # appears here, the rule flip from <= to < doesn't drop coverage.
            HIGH_RISK_RADIUS = opp_capture_radius + HIGH_RISK_RADIUS_OFFSET
            high_risk_boundary = {
                b for b in boundary_nodes
                if any(
                    agent_map.shortest_path_length(b, f) <= HIGH_RISK_RADIUS
                    for f in real_flags
                )
            }
            debug(f"[{agent_ctrl.name}] High-risk boundaries ({len(high_risk_boundary)}): "
                  f"{sorted(high_risk_boundary)}")

            # ----- Advantage-index-guided patrol precomputation (see
            # gmu_def_advpatrol_r5.py for full rationale) -----
            ext_nodes = {
                nb for b in boundary_nodes for nb in graph.neighbors(b)
                if nb not in sensor_region
            }
            debug(f"[{agent_ctrl.name}] Exterior ring nodes ({len(ext_nodes)}): {sorted(ext_nodes)}")
            closest_ext_dist = {
                t: (min(agent_map.shortest_path_length(e, t) for e in ext_nodes)
                    if ext_nodes else float("inf"))
                for t in target_nodes
            }

            if boundary_nodes and target_nodes:
                total_pairs = len(boundary_nodes) * len(target_nodes)
                debug(f"[{agent_ctrl.name}] Total (b, t) pairs: {total_pairs}")

                # Step 4: Distance tables
                # b_threat_boundary: dist from each boundary node to each target node
                b_threat_boundary = {
                    b: {t: agent_map.shortest_path_length(b, t) for t in target_nodes}
                    for b in boundary_nodes
                }
                # p_reach_all: dist from EVERY graph node to each target node
                # (stored for Phase 2 — candidates may be outside sensor_region)
                p_reach_all = {
                    p: {t: agent_map.shortest_path_length(p, t) for t in target_nodes}
                    for p in graph.nodes()
                }
                # Deployment distance (Phase 1 only, multiplied by DEPLOY_WEIGHT)
                s_positions = list(defender_starts.values())
                min_deploy_dist = {
                    p: min(agent_map.shortest_path_length(s, p) for s in s_positions)
                    for p in sensor_region
                }
                debug(f"[{agent_ctrl.name}] Distance tables computed.")

                # Step 5: Deployment-aware coverage sets (sensor_region only)
                # High-risk boundaries demand strict beating; regular boundaries
                # allow a tie. Matches the Phase 2 cov_matrix rule so static
                # placement doesn't get immediately re-deployed.
                sensor_list = list(sensor_region)
                covers_boundary = {
                    p: {
                        (b, t)
                        for b in boundary_nodes
                        for t in target_nodes
                        if (
                            _beats_high_risk(
                                DEPLOY_WEIGHT * min_deploy_dist[p] + p_reach_all[p][t],
                                b_threat_boundary[b][t],
                            )
                            if b in high_risk_boundary else
                            DEPLOY_WEIGHT * min_deploy_dist[p] + p_reach_all[p][t]
                            <= b_threat_boundary[b][t]
                        )
                    }
                    for p in sensor_region
                }
                best_single = max(sensor_region, key=lambda p: len(covers_boundary[p]))
                debug(f"[{agent_ctrl.name}] Best single position: node {best_single} "
                      f"covers {len(covers_boundary[best_single])}/{total_pairs} pairs")

                # Step 6: Greedy max-min coverage
                all_pairs = {(b, t) for b in boundary_nodes for t in target_nodes}
                coverage_count = {pair: 0 for pair in all_pairs}
                chosen = []

                debug(f"[{agent_ctrl.name}] --- Greedy max-min ({n_defenders} defenders) ---")
                for round_i in range(n_defenders):
                    min_cov = min(coverage_count.values())
                    bottleneck = {pair for pair, cnt in coverage_count.items() if cnt == min_cov}

                    effective_bottleneck = bottleneck
                    if not any(covers_boundary[p] & effective_bottleneck for p in sensor_list):
                        for tier in sorted(set(coverage_count.values())):
                            candidate = {pair for pair, cnt in coverage_count.items() if cnt == tier}
                            if any(covers_boundary[p] & candidate for p in sensor_list):
                                effective_bottleneck = candidate
                                debug(f"[{agent_ctrl.name}]   Round {round_i + 1}: "
                                      f"bottleneck tier {min_cov} uncoverable, falling back to tier {tier}")
                                break

                    best_p = max(sensor_list, key=lambda p: len(covers_boundary[p] & effective_bottleneck))
                    newly_covered = len(covers_boundary[best_p] & effective_bottleneck)
                    chosen.append(best_p)

                    for pair in covers_boundary[best_p]:
                        coverage_count[pair] += 1

                    new_min = min(coverage_count.values())
                    debug(f"[{agent_ctrl.name}]   Round {round_i + 1}: chose node {best_p}, "
                          f"covered {newly_covered}/{len(effective_bottleneck)}, "
                          f"min coverage: {min_cov} -> {new_min}")

                final_min = min(coverage_count.values())
                final_max = max(coverage_count.values())
                uncovered = sum(1 for c in coverage_count.values() if c == 0)
                debug(f"[{agent_ctrl.name}] Greedy — min: {final_min}, max: {final_max}, "
                      f"uncovered: {uncovered}/{len(all_pairs)}")
                debug(f"[{agent_ctrl.name}] Greedy chosen: {chosen}")

                # ---- Optional exhaustive position search ----
                if SEARCH_MODE == "exhaustive":
                    import itertools
                    import math
                    import time
                    import numpy as np

                    pair_list = list(all_pairs)
                    pair_idx = {pair: i for i, pair in enumerate(pair_list)}
                    n_pairs = len(pair_list)
                    n_positions = len(sensor_list)

                    cover_matrix = np.zeros((n_positions, n_pairs), dtype=np.int8)
                    for i, p in enumerate(sensor_list):
                        for pair in covers_boundary[p]:
                            cover_matrix[i, pair_idx[pair]] = 1

                    total_combos = math.comb(n_positions, n_defenders)
                    debug(f"\n[{agent_ctrl.name}] === EXHAUSTIVE POSITION SEARCH ===")
                    debug(f"[{agent_ctrl.name}] {n_positions} positions, {n_defenders} defenders, "
                          f"{total_combos:,} combos, budget {MAX_EXHAUSTIVE_SECONDS}s")

                    best_min_ex, best_combo_ex = -1, None
                    start_ex = time.time()
                    timed_out = False
                    REPORT_EVERY = max(1, total_combos // 100)

                    for count, idx_combo in enumerate(
                        itertools.combinations(range(n_positions), n_defenders)
                    ):
                        cov = cover_matrix[list(idx_combo), :].sum(axis=0).min()
                        if cov > best_min_ex:
                            best_min_ex, best_combo_ex = cov, idx_combo
                        if count > 0 and count % REPORT_EVERY == 0:
                            elapsed = time.time() - start_ex
                            eta = (total_combos - count) / (count / elapsed)
                            debug(f"[{agent_ctrl.name}]   {count:,}/{total_combos:,} "
                                  f"({100 * count / total_combos:.1f}%) | "
                                  f"best: {best_min_ex} | {elapsed:.1f}s | ETA: {eta:.0f}s")
                        if time.time() - start_ex > MAX_EXHAUSTIVE_SECONDS:
                            timed_out = True
                            break

                    elapsed_ex = time.time() - start_ex
                    status = f"TIMED OUT ({elapsed_ex:.1f}s)" if timed_out else f"done ({elapsed_ex:.2f}s)"
                    debug(f"[{agent_ctrl.name}] {status} — optimal: {best_min_ex}, "
                          f"positions: {[sensor_list[i] for i in best_combo_ex]}")
                    if not timed_out:
                        debug(f"[{agent_ctrl.name}] Greedy gap: {best_min_ex - final_min} "
                              f"({'optimal' if best_min_ex == final_min else 'suboptimal'})")
                    chosen = [sensor_list[i] for i in best_combo_ex]
                    debug(f"[{agent_ctrl.name}] === END EXHAUSTIVE ===\n")
                else:
                    debug(f"[{agent_ctrl.name}] (SEARCH_MODE='exhaustive' for brute-force comparison)")

                # Step 7: Exhaustive assignment — n! permutations, min total travel
                import itertools as _it
                import math as _m

                sorted_defenders = sorted(defender_starts.keys())
                n_assign = len(sorted_defenders)
                debug(f"[{agent_ctrl.name}] --- Exhaustive assignment "
                      f"({n_assign}! = {_m.factorial(n_assign)} perms) ---")

                best_cost, best_perm = float("inf"), None
                for perm in _it.permutations(range(len(chosen))):
                    cost = sum(
                        agent_map.shortest_path_length(
                            defender_starts[sorted_defenders[i]], chosen[perm[i]]
                        )
                        for i in range(n_assign)
                    )
                    if cost < best_cost:
                        best_cost, best_perm = cost, perm

                static_assignment = {
                    sorted_defenders[i]: chosen[best_perm[i]]
                    for i in range(n_assign)
                }
                debug(f"[{agent_ctrl.name}] Best assignment (total dist={best_cost}):")
                for name in sorted_defenders:
                    d = agent_map.shortest_path_length(
                        defender_starts[name], static_assignment[name]
                    )
                    debug(f"[{agent_ctrl.name}]   {name} -> node {static_assignment[name]} (dist={d})")

                info(f"[{agent_ctrl.name}] ===== PHASE 1 PRECOMPUTATION END =====")

                # Cache everything needed for Phase 2
                agent_ctrl.set_team("static_assignment", static_assignment)
                agent_ctrl.set_team("boundary_nodes", boundary_nodes)
                agent_ctrl.set_team("target_nodes", target_nodes)
                agent_ctrl.set_team("b_threat_boundary", b_threat_boundary)
                agent_ctrl.set_team("p_reach_all", p_reach_all)
                agent_ctrl.set_team("high_risk_boundary", high_risk_boundary)
                agent_ctrl.set_team("closest_ext_dist", closest_ext_dist)
                agent_ctrl.set_team("n_defenders_cached", n_defenders)
                agent_ctrl.set_team("positions_computed", True)

    # =========================================================
    # PHASE TRANSITION CHECK
    # Switch to Phase 2 permanently when all defenders have
    # reached their static positions OR any attacker appears.
    # =========================================================
    static_assignment: Dict[str, int] = agent_ctrl.get_team("static_assignment", {})
    all_deployed = bool(static_assignment) and all(
        defender_starts.get(name) == static_assignment.get(name)
        for name in defender_starts
    )
    if not agent_ctrl.get_team("phase2_active", False) and (all_deployed or bool(visible_attackers)):
        agent_ctrl.set_team("phase2_active", True)
        reason = "all deployed" if all_deployed else "attacker detected"
        info(f"[{agent_ctrl.name}] *** PHASE 2 ACTIVE ({reason}) at t={current_time} ***")

    # =========================================================
    # PHASE 2: STEPWISE EXHAUSTIVE SEARCH (every turn)
    # Enumerates all combinations of 1-step moves for all
    # defenders and picks the joint move that maximises
    # min-coverage over all threat pairs.
    # Priority: real attacker (b,t) pairs > boundary (b,t) pairs.
    # Multiple attackers at the same node require coverage >= count.
    # Only the first agent per turn runs the computation;
    # all others read the cached result.
    #
    # Aggressive tagging extension (vs gmu_def_r3):
    # When atk_margin >= AGGRESSIVE_MARGIN_THRESHOLD (all attacker threat
    # pairs covered, with a margin >= this round's threshold instead of the
    # original hardcoded 0), tag_scores (negative min defender-to-attacker
    # distance) is promoted above bnd_margins so defenders opportunistically
    # close in on visible attackers without sacrificing flag coverage.
    # =========================================================
    if agent_ctrl.get_team("phase2_active", False) and agent_ctrl.get_team("positions_computed", False):

        if agent_ctrl.get_team("dynamic_time") != current_time:
            import itertools as _it
            import numpy as np

            graph = agent_map.graph
            boundary_nodes: List[int] = agent_ctrl.get_team("boundary_nodes", [])
            target_nodes: List[int] = agent_ctrl.get_team("target_nodes", [])
            b_threat_boundary: Dict[int, Dict[int, int]] = agent_ctrl.get_team("b_threat_boundary", {})
            p_reach_all: Dict[int, Dict[int, int]] = agent_ctrl.get_team("p_reach_all", {})
            high_risk_boundary: set = agent_ctrl.get_team("high_risk_boundary", set())
            closest_ext_dist: Dict[int, float] = agent_ctrl.get_team("closest_ext_dist", {})

            # Build threat map: attacker positions (stacked) + boundary nodes
            threat: Dict[int, int] = {}
            attacker_positions = set()
            for atk_pos in visible_attackers.values():
                threat[atk_pos] = threat.get(atk_pos, 0) + 1
                attacker_positions.add(atk_pos)
            for b in boundary_nodes:
                if b not in threat:
                    threat[b] = 1

            # Extend distance table for attacker positions not already in b_threat_boundary
            threat_dist: Dict[int, Dict[int, int]] = dict(b_threat_boundary)
            for atk_pos in attacker_positions:
                if atk_pos not in threat_dist:
                    threat_dist[atk_pos] = {
                        t: agent_map.shortest_path_length(atk_pos, t)
                        for t in target_nodes
                    }

            # All threat pairs and their required coverage
            all_threat_pairs = [(b, t) for b in threat for t in target_nodes]
            n_pairs = len(all_threat_pairs)
            pair_to_idx = {pair: j for j, pair in enumerate(all_threat_pairs)}
            required_arr = np.array([threat[b] for b, t in all_threat_pairs], dtype=np.int16)

            # Indices of attacker-specific pairs (for priority scoring)
            atk_pair_indices = [
                pair_to_idx[(b, t)]
                for b in attacker_positions
                for t in target_nodes
                if (b, t) in pair_to_idx
            ]

            # Candidates for each defender: current position + 1-hop neighbors
            sorted_defenders = sorted(defender_starts.keys())
            candidates_per_defender: List[List[int]] = []
            all_candidate_nodes: set = set()
            for name in sorted_defenders:
                pos = defender_starts[name]
                candidates = [pos] + list(graph.neighbors(pos))
                candidates_per_defender.append(candidates)
                all_candidate_nodes.update(candidates)

            # Coverage matrix for all candidate nodes
            # C[i, j] = 1 if unique_cands[i] covers threat pair j
            unique_cands = sorted(all_candidate_nodes)
            cand_idx_map = {p: i for i, p in enumerate(unique_cands)}
            n_cands = len(unique_cands)

            cov_matrix = np.zeros((n_cands, n_pairs), dtype=np.int8)
            for p in unique_cands:
                ci = cand_idx_map[p]
                p_reach_p = p_reach_all.get(p)
                if p_reach_p is None:
                    # Node not in precomputed table — compute on the fly
                    p_reach_p = {
                        t: agent_map.shortest_path_length(p, t) for t in target_nodes
                    }
                for j, (b, t) in enumerate(all_threat_pairs):
                    if b in attacker_positions:
                        # Strict: defender must beat the attacker by ≥1 step
                        # because the attacker can also move next turn.
                        if p_reach_p.get(t, float("inf")) < threat_dist[b][t]:
                            cov_matrix[ci, j] = 1
                    elif b in high_risk_boundary:
                        # Strict: near-flag boundary needs a 1-step buffer so
                        # coverage survives an attacker appearing here (the rule
                        # flips from <= to < the moment the attacker materialises).
                        # Degenerate case (threshold==0, b coincides with t):
                        # see _beats_high_risk.
                        if _beats_high_risk(p_reach_p.get(t, float("inf")), threat_dist[b][t]):
                            cov_matrix[ci, j] = 1
                    else:
                        # Non-strict: a tie (advantage = 0) is acceptable for
                        # far hypothetical boundary attackers.
                        if p_reach_p.get(t, float("inf")) <= threat_dist[b][t]:
                            cov_matrix[ci, j] = 1

            # Exhaustive Cartesian product over 1-step moves (vectorised)
            cand_idx_lists = [
                [cand_idx_map[p] for p in candidates_per_defender[k]]
                for k in range(len(sorted_defenders))
            ]

            all_combos = np.array(list(_it.product(*cand_idx_lists)), dtype=np.int32)
            # all_combos shape: (n_combos, n_defenders)

            # Sum coverage rows for each combo
            cov_all = np.zeros((len(all_combos), n_pairs), dtype=np.int16)
            for k in range(len(sorted_defenders)):
                cov_all += cov_matrix[all_combos[:, k], :]

            # Margin = coverage count - required
            margins_all = cov_all - required_arr[np.newaxis, :]

            # Eight-tier lexicographic score (all maximised). Priority high → low:
            #   1. atk_margins            — min margin over visible-attacker pairs (strict <)
            #   2. atk_sum_margins        — sum of margins over visible-attacker pairs
            #   3. high_risk_bnd_margins  — min margin over near-flag boundaries (strict <).
            #                               Sits above the conservative/aggressive swap so
            #                               aggressive tag-chasing can never sacrifice it.
            #   4. bnd_margins_regular    — min margin over far boundaries (non-strict <=)
            #   5. bnd_covered_count      — # far-boundary pairs with margin >= 0
            #   6. tag_scores             — proximity to visible attackers
            #   7. patrol_scores          — advantage index, worst target node
            #   8. patrol_weak_scores     — advantage index, summed over weak target nodes only
            #                               (advantage <= 0); safe nodes add nothing
            # Aggressive mode swaps tag_scores above bnd_margins_regular and bnd_covered_count,
            # but the high-risk tier (3) stays put.
            if atk_pair_indices:
                atk_margins = margins_all[:, atk_pair_indices].min(axis=1)
                atk_sum_margins = margins_all[:, atk_pair_indices].sum(axis=1)
            else:
                atk_margins = np.zeros(len(all_combos), dtype=np.int16)
                atk_sum_margins = np.zeros(len(all_combos), dtype=np.int16)

            # Split boundary pairs into high-risk (near flag, strict) and regular (far, loose).
            atk_pair_set = set(atk_pair_indices)
            high_risk_indices = [
                j for j, pair in enumerate(all_threat_pairs)
                if pair[0] in high_risk_boundary and j not in atk_pair_set
            ]
            regular_bnd_indices = [
                j for j, pair in enumerate(all_threat_pairs)
                if pair[0] not in high_risk_boundary and j not in atk_pair_set
            ]
            if high_risk_indices:
                high_risk_bnd_margins = margins_all[:, high_risk_indices].min(axis=1)
            else:
                high_risk_bnd_margins = np.zeros(len(all_combos), dtype=np.int16)
            if regular_bnd_indices:
                bnd_margins_regular = margins_all[:, regular_bnd_indices].min(axis=1)
                bnd_covered_count = (margins_all[:, regular_bnd_indices] >= 0).sum(axis=1)
            else:
                bnd_margins_regular = np.zeros(len(all_combos), dtype=np.int16)
                bnd_covered_count = np.zeros(len(all_combos), dtype=np.int16)

            # ---- Tag score: negative min defender-to-attacker distance (maximised) ----
            # tag_score_arr[i] = -min_{a in attacker_positions} dist(unique_cands[i], a)
            # Higher = defender is closer to an attacker.
            # When no attackers are visible, all zeros (no tiebreaking effect).
            if attacker_positions:
                atk_pos_list = list(attacker_positions)
                tag_score_arr = np.array(
                    [
                        -min(agent_map.shortest_path_length(p, a) for a in atk_pos_list)
                        for p in unique_cands
                    ],
                    dtype=np.float64,
                )
            else:
                tag_score_arr = np.zeros(n_cands, dtype=np.float64)

            # Per-combo tag score = max over defenders (best single defender proximity)
            tag_scores = np.max(
                np.stack(
                    [tag_score_arr[all_combos[:, k]] for k in range(len(sorted_defenders))],
                    axis=1,
                ),
                axis=1,
            )

            # ---- Patrol score: advantage-index-guided, lowest-priority tiebreak
            # (see gmu_def_advpatrol_r5.py for full rationale) ----
            if closest_ext_dist and target_nodes:
                ext_dist_arr = np.array(
                    [closest_ext_dist.get(t, float("inf")) for t in target_nodes],
                    dtype=np.float64,
                )
                reach_arr = np.array(
                    [
                        [p_reach_all.get(p, {}).get(t, float("inf")) for t in target_nodes]
                        for p in unique_cands
                    ],
                    dtype=np.float64,
                )
                min_reach_per_combo = np.min(
                    np.stack(
                        [reach_arr[all_combos[:, k], :] for k in range(len(sorted_defenders))],
                        axis=0,
                    ),
                    axis=0,
                )
                advantage = ext_dist_arr[np.newaxis, :] - min_reach_per_combo
                patrol_scores = advantage.min(axis=1)
                # Unreachable entries (inf, or nan from inf - inf) would swamp the
                # sum and nan sorts as the maximum in lexsort; they are the same
                # for every combo, so counting them as 0 changes no ranking.
                # Only weak spots count: clipping at 0 means a node the defenders
                # already win earns nothing, so the key cannot reward stacking up
                # on safe nodes.
                patrol_weak_scores = np.minimum(np.where(np.isfinite(advantage), advantage, 0.0), 0.0).sum(axis=1)
            else:
                patrol_scores = np.zeros(len(all_combos), dtype=np.float64)
                patrol_weak_scores = np.zeros(len(all_combos), dtype=np.float64)

            # Conservative 8-key sort: regular-boundary slack outranks tagging;
            # patrol (worst node, then total weakness) is the last-resort tiebreak under
            # everything, including tag_scores.
            best_idx_conservative = int(np.lexsort((
                patrol_weak_scores,
                patrol_scores,
                tag_scores,
                bnd_covered_count,
                bnd_margins_regular,
                high_risk_bnd_margins,
                atk_sum_margins,
                atk_margins,
            ))[-1])

            # Aggressive mode: when attacker coverage is in hand (with margin >=
            # AGGRESSIVE_MARGIN_THRESHOLD, this file's new lever, default 2 —
            # i.e. require a buffer of 2 beyond bare coverage before chasing
            # tags, more conservative than the baseline's hardcoded 0), promote
            # tagging above the regular boundary tiers. high_risk_bnd_margins
            # stays put so near-flag coverage is never sacrificed for tag
            # proximity. Patrol stays the lowest-priority tiebreak in both modes.
            if atk_pair_indices and atk_margins[best_idx_conservative] >= AGGRESSIVE_MARGIN_THRESHOLD:
                best_idx = int(np.lexsort((
                    patrol_weak_scores,
                    patrol_scores,
                    bnd_covered_count,
                    bnd_margins_regular,
                    tag_scores,
                    high_risk_bnd_margins,
                    atk_sum_margins,
                    atk_margins,
                ))[-1])
                _tagging_mode = "aggressive"
            else:
                best_idx = best_idx_conservative
                _tagging_mode = "conservative" if attacker_positions else "none"

            best_combo_indices = tuple(int(x) for x in all_combos[best_idx])

            dynamic_assignment = {
                sorted_defenders[k]: unique_cands[best_combo_indices[k]]
                for k in range(len(sorted_defenders))
            }

            best_margins = margins_all[best_idx]
            atk_covered = sum(1 for j in atk_pair_indices if best_margins[j] >= 0)
            hr_covered = sum(1 for j in high_risk_indices if best_margins[j] >= 0)
            bnd_covered = sum(1 for j in regular_bnd_indices if best_margins[j] >= 0)
            debug(f"[{agent_ctrl.name}] Phase2 t={current_time} | "
                  f"{len(all_combos)} combos | "
                  f"atk_worst={int(atk_margins[best_idx])} "
                  f"atk_total={int(atk_sum_margins[best_idx])} "
                  f"hr_worst={int(high_risk_bnd_margins[best_idx])} "
                  f"bnd_worst={int(bnd_margins_regular[best_idx])} "
                  f"bnd_covered_score={int(bnd_covered_count[best_idx])} "
                  f"tag_score={float(tag_scores[best_idx]):.1f} "
                  f"mode={_tagging_mode} | "
                  f"ATK:{atk_covered}/{len(atk_pair_indices)} "
                  f"HR:{hr_covered}/{len(high_risk_indices)} "
                  f"BND:{bnd_covered}/{len(regular_bnd_indices)} | "
                  f"attackers={dict(sorted(visible_attackers.items()))}")

            agent_ctrl.set_team("dynamic_assignment", dynamic_assignment)
            agent_ctrl.set_team("dynamic_time", current_time)

        # Move to the assigned next position (already 1 step away by construction)
        dynamic_assignment: Dict[str, int] = agent_ctrl.get_team("dynamic_assignment", {})
        assigned_pos = dynamic_assignment.get(agent_ctrl.name)
        if assigned_pos is not None:
            target = assigned_pos

    # =========================================================
    # PHASE 1 MOVEMENT: navigate toward static assigned position
    # =========================================================
    elif agent_ctrl.get_team("positions_computed", False):
        assigned_pos = static_assignment.get(agent_ctrl.name)
        if assigned_pos is not None and current_pos != assigned_pos:
            target = agent_map.shortest_path_step(current_pos, assigned_pos, speed)

    # ===== OUTPUT =====
    state["action"] = target

    return "moving" if target != current_pos else "holding position"  # Keep this a constant: an f-string is built on every call even when logging is off


def map_strategy(agent_config):
    strategies = {}
    for name in agent_config.keys():
        strategies[name] = strategy
    return strategies
