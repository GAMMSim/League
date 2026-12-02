from lib.core.visibility_cache import get_visibility_models
from typing import Any, Dict

import networkx as nx
import weakref


# ==========================================================
# Visibility model names from config/rules/v1.3.yml
# ==========================================================

FLAG_VISIBILITY_MODEL = "red_flag_r400"
MOBILE_DEFENDER_VISIBILITY_MODEL = "blue_agent_r250"
STATIONARY_VISIBILITY_MODEL = "blue_tower_r450"

# ==========================================================
# Attacker modes
# ==========================================================

MODE_EXPLORE_APPROACH = "EXPLORE_APPROACH"
MODE_EXIT_STATIONARY_UNION = "EXIT_STATIONARY_UNION"
MODE_ATTACK_KNOWN_REAL = "ATTACK_KNOWN_REAL"
MODE_SAFE_PRESSURE = "SafePressure"
MODE_EXPLORE_REPOSITION = "EXPLORE_REPOSITION"

# ==========================================================
# ExploreToSense abandonment thresholds
# ==========================================================

MAX_EXPLORE_STAGNANT_STEPS = 5

# ==========================================================
# Flag-observation normalization helpers
# ==========================================================

def normalize_node_set(value) -> set[int]:
    """
    Convert common sensor payload formats into a set of node IDs.

    Supported examples:
        [24, 25]
        {24, 25}
        {"24": True, "25": True}
        {24: "real", 25: "fake"}
        None
    """

    if value is None:
        return set()

    if isinstance(value, dict):
        nodes = set()

        for key, item in value.items():
            # A dictionary may directly map node -> information.
            try:
                nodes.add(int(key))
                continue
            except (TypeError, ValueError):
                pass

            # It may instead contain nested observation objects.
            if isinstance(item, dict):
                for node_key in (
                    "node",
                    "node_id",
                    "position",
                    "flag_node",
                ):
                    if node_key in item:
                        try:
                            nodes.add(int(item[node_key]))
                        except (TypeError, ValueError):
                            pass
                        break

        return nodes

    if isinstance(value, (list, tuple, set, frozenset)):
        nodes = set()

        for item in value:
            if isinstance(item, dict):
                for node_key in (
                    "node",
                    "node_id",
                    "position",
                    "flag_node",
                ):
                    if node_key in item:
                        try:
                            nodes.add(int(item[node_key]))
                        except (TypeError, ValueError):
                            pass
                        break
            else:
                try:
                    nodes.add(int(item))
                except (TypeError, ValueError):
                    pass

        return nodes

    try:
        return {int(value)}
    except (TypeError, ValueError):
        return set()

# ==========================================================
# Update shared flag knowledge
# ==========================================================

def update_flag_team_memory(
    state: dict,
    agent_ctrl,
) -> dict:
    """
    Read the current flag-sensor result and update attacker
    team memory.

    Simulator payload format:

        flag_payload["region"]
            Nodes currently visible to the attacker's flag
            sensor.

        flag_payload["detected_flags"]
            Real candidate flags currently detected.

    Therefore, for every candidate currently inside region:

        candidate in detected_flags
            -> real

        candidate not in detected_flags
            -> fake

    Classification is immediate. There is no waiting state.
    """

    # ------------------------------------------------------
    # Existing team knowledge
    # ------------------------------------------------------

    known_real_flags = normalize_node_set(
        agent_ctrl.get_team(
            "known_real_flags",
            set(),
        )
    )

    known_fake_flags = normalize_node_set(
        agent_ctrl.get_team(
            "known_fake_flags",
            set(),
        )
    )

    # ------------------------------------------------------
    # Read complete candidate set
    # ------------------------------------------------------

    sensors = state.get("sensor", {})

    candidate_flags: set[int] = set()

    if "candidate_flag" in sensors:
        candidate_payload = agent_ctrl.sensor_data(
            state,
            "candidate_flag",
        )

        if isinstance(candidate_payload, dict):
            candidate_flags = normalize_node_set(
                candidate_payload.get(
                    "candidate_flags",
                    [],
                )
            )

    # ------------------------------------------------------
    # Read current flag-sensor payload
    # ------------------------------------------------------

    flag_payload = agent_ctrl.sensor_data(
        state,
        "egocentric_flag",
    )

    if not isinstance(flag_payload, dict):
        raise TypeError(
            "egocentric_flag sensor did not return "
            "a dictionary"
        )

    visible_region = normalize_node_set(
        flag_payload.get(
            "region",
            set(),
        )
    )

    detected_real_flags = normalize_node_set(
        flag_payload.get(
            "detected_flags",
            [],
        )
    )
    # Remove flags no longer present in the simulator's
    # current candidate set, such as a captured real flag.
    # Prune memory only when the candidate sensor returned a
    # nonempty authoritative candidate set.
    if candidate_flags:
        known_real_flags.intersection_update(
            candidate_flags
        )

        known_fake_flags.intersection_update(
            candidate_flags
        )
    # Only candidate positions are classifiable.
    currently_checked = (
        candidate_flags
        & visible_region
    )

    newly_real = (
        currently_checked
        & detected_real_flags
    )

    newly_fake = (
        currently_checked
        - detected_real_flags
    )

    # ------------------------------------------------------
    # Merge into team memory
    # ------------------------------------------------------

    known_real_flags.update(
        newly_real
    )

    known_fake_flags.update(
        newly_fake
    )

    # The sets must remain disjoint.
    known_fake_flags.difference_update(
        known_real_flags
    )

    checked_flags = (
        known_real_flags
        | known_fake_flags
    )

    agent_ctrl.set_team(
        "known_real_flags",
        known_real_flags,
    )

    agent_ctrl.set_team(
        "known_fake_flags",
        known_fake_flags,
    )

    agent_ctrl.set_team(
        "checked_flags",
        checked_flags,
    )

    return {
        "known_real_flags": known_real_flags,
        "known_fake_flags": known_fake_flags,
        "checked_flags": checked_flags,

        "newly_real_flags": newly_real,
        "newly_fake_flags": newly_fake,

        "currently_checked_flags": (
            currently_checked
        ),

        "flag_sensor_payload": flag_payload,
    }
# ==========================================================
# ExploreToSense candidate reservation
# ==========================================================

def update_candidate_reservations(
    agent_ctrl,
    agent_name: str,
    unchecked_flags: set[int],
    current_time: int,
    teammates: dict,
) -> dict:
    """
    Clean and normalize the shared ExploreToSense reservation
    table.

    A reservation is retained only while:
        - its candidate remains unchecked;
        - its assigned attacker remains active;
        - its stored data is valid.
    """

    raw_reservations = agent_ctrl.get_team(
        "candidate_reservations",
        {},
    )

    if not isinstance(
        raw_reservations,
        dict,
    ):
        raw_reservations = {}

    active_teammates = {
        str(name)
        for name in teammates.keys()
    }
    active_teammates.add(
        str(agent_name)
    )

    normalized_unchecked = {
        int(node)
        for node in unchecked_flags
    }

    cleaned_reservations = {}

    for (
        candidate,
        reservation,
    ) in raw_reservations.items():

        try:
            candidate_node = int(
                candidate
            )
        except (TypeError, ValueError):
            continue

        # A classified candidate cannot remain reserved.
        if (
            candidate_node
            not in normalized_unchecked
        ):
            continue

        if not isinstance(
            reservation,
            dict,
        ):
            continue

        reserved_agent = str(
            reservation.get(
                "agent",
                "",
            )
        )

        if not reserved_agent:
            continue

        # Remove reservations owned by eliminated or otherwise
        # inactive teammates.
        if (
            reserved_agent
            not in active_teammates
        ):
            continue

        try:
            reservation_time = int(
                reservation.get(
                    "time",
                    current_time,
                )
            )
        except (TypeError, ValueError):
            reservation_time = int(
                current_time
            )

        cleaned_reservations[
            candidate_node
        ] = {
            "agent": reserved_agent,
            "time": reservation_time,
        }

    agent_ctrl.set_team(
        "candidate_reservations",
        cleaned_reservations,
    )

    return cleaned_reservations

def get_owned_candidate_reservation(
    reservations: dict,
    agent_name: str,
):
    """
    Return the candidate currently reserved by this attacker.
    Returns None if the attacker owns no reservation.
    """

    agent_name = str(agent_name)

    for candidate, reservation in reservations.items():
        if (
            isinstance(reservation, dict)
            and str(reservation.get("agent")) == agent_name
        ):
            return int(candidate)

    return None

# ==========================================================
# Select a currently feasible exploration candidate
# ==========================================================

def select_feasible_explore_candidate(
    graph: nx.Graph,
    apsp,
    agent_ctrl,
    agent_name: str,
    current_node: int,
    unchecked_flags: set[int],
    current_time: int,
    teammates: dict,
    defender_positions: dict,
    candidate_flags,
    tagging_radius: int,
    flag_sensing_cache: dict,
    stationary_region_cache: dict,
    mobile_visibility,
    stationary_visibility,
) -> dict | None:
    """
    Evaluate every currently available unchecked candidate
    using the current attacker and defender positions.

    Reserve only a candidate that has a currently safe and
    viable path to its flag-sensing boundary.

    Feasibility is not stored permanently. The returned path
    must still be revalidated at the next timestep.
    """

    agent_name = str(agent_name)
    current_node = int(current_node)

    normalized_unchecked = {
        int(node)
        for node in unchecked_flags
    }

    if not normalized_unchecked:
        return None

    reservations = update_candidate_reservations(
        agent_ctrl=agent_ctrl,
        agent_name=agent_name,
        unchecked_flags=normalized_unchecked,
        current_time=current_time,
        teammates=teammates,
    )

    # Candidates reserved by other attackers cannot be used.
    reserved_by_others = {
        int(candidate_node)
        for candidate_node, reservation
        in reservations.items()
        if str(
            reservation.get(
                "agent",
                "",
            )
        )
        != agent_name
    }

    available_candidates = sorted(
        normalized_unchecked
        - reserved_by_others
    )

    if not available_candidates:
        return None

    feasible_options = []

    for candidate_node in available_candidates:
        candidate_node = int(
            candidate_node
        )

        sensing_plan = (
            find_best_dynamic_prefix_sensing_plan(
                graph=graph,
                apsp=apsp,
                attacker_node=current_node,
                defender_positions=(
                    defender_positions
                ),
                candidate_node=(
                    candidate_node
                ),
                candidate_flags=(
                    candidate_flags
                ),
                tagging_radius=(
                    tagging_radius
                ),
                flag_sensing_cache=(
                    flag_sensing_cache
                ),
                stationary_region_cache=(
                    stationary_region_cache
                ),
                mobile_visibility=(
                    mobile_visibility
                ),
                stationary_visibility=(
                    stationary_visibility
                ),
                max_paths_per_sensing_node=5,
                max_extra_hops=2,
                recent_approach_nodes=[],
                preferred_next_node=None,
                discouraged_next_nodes=[],
            )
        )

        if sensing_plan is None:
            continue

        feasible_options.append(
            {
                "candidate": candidate_node,
                "sensing_plan": sensing_plan,
            }
        )

    if not feasible_options:
        return None

    # Every remaining option is already safe and viable.
    #
    # Prefer:
    #   1. no immediate revisit;
    #   2. shorter sensing-boundary path;
    #   3. larger checked-prefix margin;
    #   4. more safe continuations;
    #   5. less stationary exposure;
    #   6. deterministic candidate ID.
    feasible_options.sort(
        key=lambda option: (
            # Avoid immediate route reversal.
            int(
                not option[
                    "sensing_plan"
                ][
                    "immediate_revisit"
                ]
            ),

            # Prefer the shorter feasible route to a sensing
            # boundary.
            -option[
                "sensing_plan"
            ][
                "arrival_time"
            ],

            # Prefer less stationary-sensor exposure.
            int(
                not option[
                    "sensing_plan"
                ][
                    "inside_stationary_visibility"
                ]
            ),

            -len(
                option[
                    "sensing_plan"
                ][
                    "detecting_stationary_sensors"
                ]
            ),

            # Among similarly goal-directed feasible plans,
            # prefer stronger safety and viability.
            option[
                "sensing_plan"
            ][
                "minimum_prefix_margin"
            ],

            option[
                "sensing_plan"
            ][
                "safe_successor_count"
            ],

            option[
                "sensing_plan"
            ][
                "best_continuation_margin"
            ],

            -option["candidate"],
        ),
        reverse=True,
    )

    selected = feasible_options[0]

    selected_candidate = int(
        selected["candidate"]
    )

    # Preserve reservations belonging to teammates.
    # Remove any previous reservation owned by this attacker.
    updated_reservations = {
        int(candidate_node): reservation
        for candidate_node, reservation
        in reservations.items()
        if str(
            reservation.get(
                "agent",
                "",
            )
        )
        != agent_name
    }

    updated_reservations[
        selected_candidate
    ] = {
        "agent": agent_name,
        "time": int(current_time),
    }

    agent_ctrl.set_team(
        "candidate_reservations",
        updated_reservations,
    )

    return {
        "candidate": selected_candidate,
        "sensing_plan": selected[
            "sensing_plan"
        ],
        "reservations": (
            updated_reservations
        ),
    }

# ==========================================================
# Release one candidate reservation
# ==========================================================

def release_candidate_reservation(
    agent_ctrl,
    candidate_node: int,
    agent_name: str,
) -> None:
    """
    Remove this attacker's reservation for candidate_node.
    """

    candidate_node = int(candidate_node)
    agent_name = str(agent_name)

    reservations = agent_ctrl.get_team(
        "candidate_reservations",
        {},
    )

    if not isinstance(reservations, dict):
        return

    reservation = reservations.get(
        candidate_node
    )

    # Team dictionaries may sometimes retain string keys.
    key = candidate_node

    if reservation is None:
        reservation = reservations.get(
            str(candidate_node)
        )
        key = str(candidate_node)

    if (
        isinstance(reservation, dict)
        and str(reservation.get("agent", ""))
        == agent_name
    ):
        reservations.pop(key, None)

        agent_ctrl.set_team(
            "candidate_reservations",
            reservations,
        )

# ==========================================================
# Team-wide safe-pressure mission memory
# ==========================================================

TEAM_PRESSURE_KEY = "team_pressure_mission"


def get_team_pressure_mission(
    agent_ctrl,
    active_teammates=None,
    current_time: int | None = None,
    maximum_age: int | None = None,
) -> dict | None:
    """
    Return the currently active team pressure mission.

    Invalid, expired, or ownerless records are automatically
    removed.
    """

    record = agent_ctrl.get_team(
        TEAM_PRESSURE_KEY,
        None,
    )

    if not isinstance(record, dict):
        return None

    if not bool(record.get("active", False)):
        return None

    pressure_agent = str(
        record.get(
            "pressure_agent",
            "",
        )
    )

    if not pressure_agent:
        agent_ctrl.set_team(
            TEAM_PRESSURE_KEY,
            None,
        )
        return None

    # Remove pressure records whose owner is no longer active.
    if active_teammates is not None:
        if isinstance(active_teammates, dict):
            active_names = {
                str(name)
                for name in active_teammates.keys()
            }
        else:
            active_names = {
                str(name)
                for name in active_teammates
            }

        active_names.add(
            str(agent_ctrl.name)
        )

        if pressure_agent not in active_names:
            agent_ctrl.set_team(
                TEAM_PRESSURE_KEY,
                None,
            )
            return None

    # Remove stale pressure records.
    if (
        current_time is not None
        and maximum_age is not None
    ):
        try:
            start_time = int(
                record.get(
                    "start_time",
                    current_time,
                )
            )
        except (TypeError, ValueError):
            start_time = int(current_time)

        if (
            int(current_time) - start_time
            > int(maximum_age)
        ):
            agent_ctrl.set_team(
                TEAM_PRESSURE_KEY,
                None,
            )
            return None

    try:
        normalized = {
            "active": True,

            "pressure_agent": (
                pressure_agent
            ),

            "pressure_flag": int(
                record["pressure_flag"]
            ),

            "pressure_node": int(
                record["pressure_node"]
            ),

            "pressure_endpoint": int(
                record[
                    "pressure_endpoint"
                ]
            ),

            "start_time": int(
                record["start_time"]
            ),
        }
    except (
        KeyError,
        TypeError,
        ValueError,
    ):
        agent_ctrl.set_team(
            TEAM_PRESSURE_KEY,
            None,
        )
        return None

    return normalized


def set_team_pressure_mission(
    agent_ctrl,
    pressure_agent: str,
    pressure_flag: int,
    pressure_node: int,
    pressure_endpoint: int,
    start_time: int,
) -> None:
    """
    Publish one attacker's safe-pressure mission to the
    attacker team.
    """

    agent_ctrl.set_team(
        TEAM_PRESSURE_KEY,
        {
            "active": True,

            "pressure_agent": str(
                pressure_agent
            ),

            "pressure_flag": int(
                pressure_flag
            ),

            "pressure_node": int(
                pressure_node
            ),

            "pressure_endpoint": int(
                pressure_endpoint
            ),

            "start_time": int(
                start_time
            ),
        },
    )


def clear_team_pressure_mission(
    agent_ctrl,
    agent_name: str | None = None,
) -> None:
    """
    Clear the team pressure record.

    When agent_name is provided, clear it only when that
    attacker owns the current pressure mission.
    """

    record = agent_ctrl.get_team(
        TEAM_PRESSURE_KEY,
        None,
    )

    if not isinstance(record, dict):
        return

    if agent_name is not None:
        pressure_agent = str(
            record.get(
                "pressure_agent",
                "",
            )
        )

        if pressure_agent != str(
            agent_name
        ):
            return

    agent_ctrl.set_team(
        TEAM_PRESSURE_KEY,
        None,
    )

# ==========================================================
# Known-real attack assignment memory
# ==========================================================

def update_known_real_assignments(
    agent_ctrl,
    agent_name: str,
    known_real_flags: set[int],
    teammates: dict,
    current_time: int,
) -> dict:
    """
    Clean the shared known-real assignment table.

    Multiple attackers may target the same real flag, but the
    table records their selected capture nodes so attackers can
    prefer different approaches.

    Format:

        {
            attacker_name: {
                "flag": flag_node,
                "capture_node": capture_node,
                "time": assignment_time,
            }
        }
    """

    agent_name = str(agent_name)

    active_attackers = {
        str(name)
        for name in teammates.keys()
    }
    active_attackers.add(agent_name)

    normalized_real_flags = {
        int(node)
        for node in known_real_flags
    }

    raw_assignments = agent_ctrl.get_team(
        "known_real_assignments",
        {},
    )

    if not isinstance(raw_assignments, dict):
        raw_assignments = {}

    cleaned_assignments = {}

    for assigned_agent, assignment in (
        raw_assignments.items()
    ):
        assigned_agent = str(
            assigned_agent
        )

        if assigned_agent not in active_attackers:
            continue

        if not isinstance(assignment, dict):
            continue

        try:
            flag_node = int(
                assignment["flag"]
            )

            capture_node = int(
                assignment["capture_node"]
            )

            assignment_time = int(
                assignment.get(
                    "time",
                    current_time,
                )
            )
        except (
            KeyError,
            TypeError,
            ValueError,
        ):
            continue

        # Remove assignments to flags that are no longer
        # currently known as active real flags.
        if flag_node not in normalized_real_flags:
            continue

        cleaned_assignments[
            assigned_agent
        ] = {
            "flag": flag_node,
            "capture_node": capture_node,
            "time": assignment_time,
        }

    agent_ctrl.set_team(
        "known_real_assignments",
        cleaned_assignments,
    )

    return cleaned_assignments


def set_known_real_assignment(
    agent_ctrl,
    agent_name: str,
    flag_node: int,
    capture_node: int,
    current_time: int,
) -> dict:
    """
    Store one attacker's selected real flag and capture node.
    """

    agent_name = str(agent_name)

    assignments = agent_ctrl.get_team(
        "known_real_assignments",
        {},
    )

    if not isinstance(assignments, dict):
        assignments = {}

    assignments[agent_name] = {
        "flag": int(flag_node),
        "capture_node": int(capture_node),
        "time": int(current_time),
    }

    agent_ctrl.set_team(
        "known_real_assignments",
        assignments,
    )

    return assignments


def release_known_real_assignment(
    agent_ctrl,
    agent_name: str,
) -> None:
    """
    Remove this attacker's known-real assignment.
    """

    agent_name = str(agent_name)

    assignments = agent_ctrl.get_team(
        "known_real_assignments",
        {},
    )

    if not isinstance(assignments, dict):
        return

    assignments.pop(
        agent_name,
        None,
    )

    agent_ctrl.set_team(
        "known_real_assignments",
        assignments,
    )

# ==========================================================
# Build static candidate visibility caches
# ==========================================================

def build_static_visibility_cache(
    graph: nx.Graph,
    candidate_flags,
    flag_visibility,
    stationary_visibility,
) -> dict:
    """
    Precompute static visibility information for every
    candidate flag.

    These values do not change during the game because:
        - the graph is static;
        - candidate positions are static;
        - LOS visibility tables are static.

    Returned structure:

        {
            "flag_sensing_nodes": {
                candidate: set of nodes from which the
                           candidate can be sensed
            },

            "stationary_regions": {
                candidate: set of nodes visible to the
                           stationary sensor at that candidate
            }
        }
    """

    normalized_candidates = {
        int(candidate)
        for candidate in candidate_flags
    }

    graph_nodes = {
        int(node)
        for node in graph.nodes()
    }

    flag_sensing_nodes = {}
    stationary_regions = {}

    for candidate in sorted(normalized_candidates):

        # --------------------------------------------------
        # Nodes from which this flag candidate can be sensed
        # --------------------------------------------------

        sensing_nodes = {
            source_node
            for source_node in graph_nodes
            if can_see(
                flag_visibility,
                source_node,
                candidate,
            )
        }

        flag_sensing_nodes[candidate] = sensing_nodes

        # --------------------------------------------------
        # Nodes detected by the stationary sensor mounted at
        # this candidate
        # --------------------------------------------------

        visible_nodes = stationary_visibility.get(
            candidate,
            frozenset(),
        )

        stationary_region = {
            int(node)
            for node in visible_nodes
            if int(node) in graph
        }

        # Visibility of the node to itself should be included.
        if candidate in graph:
            stationary_region.add(candidate)

        stationary_regions[candidate] = (
            stationary_region
        )

    return {
        "flag_sensing_nodes": flag_sensing_nodes,
        "stationary_regions": stationary_regions,
    }

# ==========================================================
# Flag sensing nodes for one candidate
# ==========================================================

def get_flag_sensing_nodes(
    candidate_node: int,
    flag_sensing_cache: dict,
) -> set[int]:
    """
    Return the precomputed nodes from which candidate_node can
    be sensed.

    The lookup is static and is built once at initialization.
    build_static_visibility_cache() already stores this as a
    normalized set[int], so no caller needs a fresh copy on
    every call; verified no caller mutates the returned set.
    """

    candidate_node = int(candidate_node)

    return flag_sensing_cache.get(
        candidate_node,
        set(),
    )


# ==========================================================
# Flag-sensing boundary nodes for one candidate
# ==========================================================

def get_flag_sensing_boundary_nodes(
    graph: nx.Graph,
    candidate_node: int,
    flag_sensing_cache: dict,
) -> set[int]:
    """
    Return the boundary of the flag-sensing region for one
    candidate.

    A sensing node s is on the boundary when:

        s belongs to the candidate's flag-sensing region,

    and at least one graph neighbor of s lies outside that
    sensing region.

    ExploreToSense should target these boundary nodes rather
    than unnecessarily moving deeper into the sensing region.
    """

    sensing_region = get_flag_sensing_nodes(
        candidate_node=candidate_node,
        flag_sensing_cache=flag_sensing_cache,
    )

    if not sensing_region:
        return set()

    boundary_nodes = {
        int(node)
        for node in sensing_region
        if (
            int(node) in graph
            and any(
                int(neighbor)
                not in sensing_region
                for neighbor
                in graph.neighbors(int(node))
            )
        )
    }

    # Defensive fallback:
    # in an unusual graph, every sensing node might have only
    # sensing-region neighbors. In that case, retain the full
    # sensing region so exploration does not become impossible.
    if not boundary_nodes:
        return {
            int(node)
            for node in sensing_region
            if int(node) in graph
        }

    return boundary_nodes

def get_unchecked_sensing_targets(
    graph: nx.Graph,
    unchecked_flags,
    flag_sensing_cache: dict,
) -> set[int]:
    """
    Return the union of flag-sensing boundary nodes for all
    currently unchecked candidates.
    """

    targets: set[int] = set()

    for candidate_node in unchecked_flags:
        targets.update(
            get_flag_sensing_boundary_nodes(
                graph=graph,
                candidate_node=int(
                    candidate_node
                ),
                flag_sensing_cache=(
                    flag_sensing_cache
                ),
            )
        )

    return {
        int(node)
        for node in targets
        if int(node) in graph
    }

# ==========================================================
# Stationary sensors detecting one node
# ==========================================================

def stationary_sensors_detecting_node(
    candidate_flags,
    attacker_node: int,
    stationary_visibility,
) -> set[int]:
    """
    Return all candidate-mounted stationary sensors that can
    currently detect an attacker at attacker_node.

    A stationary sensor is located at every candidate node.

    The visibility table has the form:

        sensor_node -> visible nodes

    Therefore, candidate c detects attacker node v when:

        v in stationary_visibility[c]
    """

    attacker_node = int(attacker_node)

    detecting_sensors = set()

    for candidate in candidate_flags:
        candidate_node = int(candidate)

        if can_see(
            stationary_visibility,
            candidate_node,
            attacker_node,
        ):
            detecting_sensors.add(candidate_node)

    return detecting_sensors


# ==========================================================
# Stationary visibility region of one candidate
# ==========================================================

def stationary_region_for_candidate(
    candidate_node: int,
    stationary_region_cache: dict,
) -> set[int]:
    """
    Return the precomputed visibility region of the stationary
    sensor mounted at candidate_node.

    build_static_visibility_cache() already stores this as a
    normalized set[int], so no caller needs a fresh copy on
    every call; verified no caller mutates the returned set.
    """

    candidate_node = int(candidate_node)

    return stationary_region_cache.get(
        candidate_node,
        set(),
    )


# ==========================================================
# Union of overlapping active stationary regions
# ==========================================================

def build_active_stationary_union(
    candidate_flags,
    attacker_node: int,
    stationary_visibility,
    stationary_region_cache: dict,
) -> dict:
    """
    Build the union of all stationary-sensor regions that can
    detect attacker_node.

    This handles overlapping sensor regions.

    If sensors at candidates 24 and 25 can both detect the
    attacker, the attacker must eventually leave:

        S_stat(24) union S_stat(25)

    Exiting only S_stat(24) would not be sufficient.
    """

    detecting_sensors = (
        stationary_sensors_detecting_node(
            candidate_flags=candidate_flags,
            attacker_node=attacker_node,
            stationary_visibility=stationary_visibility,
        )
    )

    union_region = set()
    individual_regions = {}

    for sensor_node in sorted(detecting_sensors):
        region = stationary_region_for_candidate(
            candidate_node=sensor_node,
            stationary_region_cache=(
                stationary_region_cache
    ),
)

        individual_regions[int(sensor_node)] = region
        union_region.update(region)

    return {
        "attacker_node": int(attacker_node),
        "detecting_sensors": detecting_sensors,
        "individual_regions": individual_regions,
        "union_region": union_region,
        "inside_stationary_visibility": bool(
            detecting_sensors
        ),
    }


def classify_current_stationary_exposure(
    shared: dict,
) -> dict:
    """
    Classify stationary sensors currently detecting the
    attacker as known-real, known-fake, or unchecked.
    """

    exposure = build_active_stationary_union(
        candidate_flags=shared[
            "candidate_flags"
        ],
        attacker_node=shared[
            "current_pos"
        ],
        stationary_visibility=shared[
            "stationary_visibility"
        ],
        stationary_region_cache=shared[
            "stationary_region_cache"
        ],
    )

    detecting = {
        int(node)
        for node in exposure[
            "detecting_sensors"
        ]
    }

    known_real = {
        int(node)
        for node in shared[
            "known_real_flags"
        ]
    }

    known_fake = {
        int(node)
        for node in shared[
            "known_fake_flags"
        ]
    }

    return {
        **exposure,
        "real_sensors": detecting & known_real,
        "fake_sensors": detecting & known_fake,
        "unchecked_sensors": (
            detecting
            - known_real
            - known_fake
        ),
    }

# ==========================================================
# Exit nodes outside an active stationary-region union
# ==========================================================

def get_stationary_union_exit_nodes(
    graph: nx.Graph,
    stationary_union: set[int],
) -> set[int]:
    """
    Return nodes immediately outside the active stationary
    visibility union.

    A node z is a valid exit node when:

        z is not in the active union,

    and there exists some node x inside the union such that:

        z is adjacent to x.

    Therefore, the final exit movement is:

        x -> z

    where x is still inside the union and z is outside it.
    """

    union_nodes = {
        int(node)
        for node in stationary_union
        if int(node) in graph
    }

    exit_nodes: set[int] = set()

    for inside_node in union_nodes:
        for neighbor in graph.neighbors(inside_node):
            neighbor = int(neighbor)

            if neighbor not in union_nodes:
                exit_nodes.add(neighbor)

    return exit_nodes

# ==========================================================
# Candidate nodes for safe pressure
# ==========================================================

def build_pressure_node_candidates(
    graph: nx.Graph,
    apsp,
    current_node: int,
    known_real_flags,
    teammate_positions,
    candidate_flags,
    capture_radius: int,
    stationary_region_cache: dict,
    minimum_flag_distance: int | None = None,
    maximum_flag_distance: int | None = None,
) -> list[dict]:
    """
    Construct candidate pressure nodes near known real flags.

    This helper does not certify safety yet. It only produces
    geometrically meaningful candidate nodes for the later
    safe-pressure planner.

    Initial conservative rule:
      - pressure nodes remain outside stationary sensing;
      - pressure nodes remain outside immediate capture range;
      - teammates do not duplicate the same pressure node.
    """

    current_node = int(current_node)
    capture_radius = int(capture_radius)

    if minimum_flag_distance is None:
        minimum_flag_distance = (
            capture_radius + 1
        )

    if maximum_flag_distance is None:
        maximum_flag_distance = (
            capture_radius + 4
        )

    minimum_flag_distance = max(
        capture_radius + 1,
        int(minimum_flag_distance),
    )

    maximum_flag_distance = max(
        minimum_flag_distance,
        int(maximum_flag_distance),
    )

    normalized_teammates = {
        int(node)
        for node in (
            teammate_positions
            or []
        )
        if node is not None
        and int(node) in graph
    }

    # For the first pressure implementation, remain outside
    # every stationary sensing region.
    stationary_forbidden_nodes: set[int] = set()

    for candidate_node in (
        candidate_flags
        or []
    ):
        stationary_forbidden_nodes.update(
            stationary_region_for_candidate(
                candidate_node=int(
                    candidate_node
                ),
                stationary_region_cache=(
                    stationary_region_cache
                ),
            )
        )

    pressure_candidates = []

    for raw_flag in (
        known_real_flags
        or []
    ):
        try:
            flag_node = int(raw_flag)
        except (TypeError, ValueError):
            continue

        if flag_node not in graph:
            continue

        for raw_node in graph.nodes:
            node = int(raw_node)

            if node == current_node:
                continue

            if node in normalized_teammates:
                continue

            if node in stationary_forbidden_nodes:
                continue

            try:
                flag_distance = int(
                    apsp[node][flag_node]
                )
            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                try:
                    flag_distance = int(
                        nx.shortest_path_length(
                            graph,
                            source=node,
                            target=flag_node,
                        )
                    )
                except (
                    nx.NetworkXNoPath,
                    nx.NodeNotFound,
                ):
                    continue

            if not (
                minimum_flag_distance
                <= flag_distance
                <= maximum_flag_distance
            ):
                continue

            try:
                approach_distance = int(
                    apsp[current_node][node]
                )
            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                try:
                    approach_distance = int(
                        nx.shortest_path_length(
                            graph,
                            source=current_node,
                            target=node,
                        )
                    )
                except (
                    nx.NetworkXNoPath,
                    nx.NodeNotFound,
                ):
                    continue

            pressure_candidates.append(
                {
                    "pressure_flag": (
                        flag_node
                    ),
                    "pressure_node": node,
                    "flag_distance": (
                        flag_distance
                    ),
                    "approach_distance": (
                        approach_distance
                    ),
                }
            )

    pressure_candidates.sort(
        key=lambda item: (
            # Credible pressure: closer to capture range.
            item["flag_distance"],

            # Then prefer less travel.
            item["approach_distance"],

            item["pressure_flag"],
            item["pressure_node"],
        )
    )

    return pressure_candidates

# ==========================================================
# Active stationary union at one detected node
# ==========================================================

def build_active_stationary_union_at_node(
    graph: nx.Graph,
    detected_node: int,
    candidate_flags,
    stationary_region_cache: dict,
) -> set[int]:
    """
    Build only the stationary-sensing union that is active at
    detected_node.

    All regions containing detected_node are included. This
    handles overlapping sensors without including unrelated
    stationary regions elsewhere on the map.
    """

    detected_node = int(detected_node)

    active_union: set[int] = set()

    for raw_candidate in (
        candidate_flags or []
    ):
        try:
            candidate = int(
                raw_candidate
            )
        except (TypeError, ValueError):
            continue

        region = (
            stationary_region_for_candidate(
                candidate_node=candidate,
                stationary_region_cache=(
                    stationary_region_cache
                ),
            )
        )

        # region is already a normalized set[int] of nodes
        # confirmed present in graph (see
        # build_static_visibility_cache); re-filtering it here
        # on every call was redundant.
        if detected_node in region:
            active_union.update(
                region
            )

    return active_union

# ==========================================================
# Normalize complete stationary visibility union
# ==========================================================

def build_complete_stationary_union(
    graph: nx.Graph,
    stationary_region_cache,
) -> set[int]:
    """
    Return every graph node covered by at least one stationary
    sensing region.
    """

    stationary_union: set[int] = set()

    if not isinstance(
        stationary_region_cache,
        dict,
    ):
        return stationary_union

    for region in (
        stationary_region_cache.values()
    ):
        if isinstance(
            region,
            dict,
        ):
            region_nodes = (
                region.get("nodes")
                or region.get("region")
                or region.get(
                    "stationary_region"
                )
                or []
            )
        else:
            region_nodes = region

        if not isinstance(
            region_nodes,
            (
                list,
                tuple,
                set,
                frozenset,
            ),
        ):
            continue

        for raw_node in region_nodes:
            try:
                node = int(raw_node)
            except (TypeError, ValueError):
                continue

            if node in graph:
                stationary_union.add(node)

    return stationary_union


# ==========================================================
# Find a complete pressure escape
# ==========================================================

def find_pressure_exit_path(
    graph: nx.Graph,
    apsp,
    start_node: int,
    stationary_union: set[int],
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    attacker_time_offset: int,
    maximum_exit_targets: int = 30,
    max_paths_per_target: int = 4,
    max_extra_hops: int = 2,
) -> dict | None:
    """
    Find a complete no-tag escape for a pressure attacker.

    A valid terminal exit node must:

      1. lie outside the active stationary-sensor union;
      2. be invisible to every mobile defender at its current
         position;
      3. be reachable through a path whose defender-arrival
         margin is greater than one at every future node.

    The path may leave stationary sensing before reaching the
    final mobile-hidden exit node.
    """

    start_node = int(start_node)

    if start_node not in graph:
        return None

    normalized_union = {
        int(node)
        for node in stationary_union
        if int(node) in graph
    }

    normalized_defenders = {
        str(name): int(node)
        for name, node
        in defender_positions.items()
        if node is not None
        and int(node) in graph
    }

    def outside_mobile_visibility(
        node: int,
    ) -> bool:
        node = int(node)

        return all(
            not can_see(
                mobile_visibility,
                defender_node,
                node,
            )
            for defender_node
            in normalized_defenders.values()
        )

    # A valid terminal point must be outside both sensing
    # systems.
    exit_targets = {
        int(node)
        for node in graph.nodes
        if (
            int(node)
            not in normalized_union
            and outside_mobile_visibility(
                int(node)
            )
        )
    }

    if not exit_targets:
        return None

    ranked_targets = []

    for exit_target in exit_targets:
        distance = hop_distance(
            graph=graph,
            source=start_node,
            target=exit_target,
            apsp=apsp,
        )

        if distance == float("inf"):
            continue

        ranked_targets.append(
            (
                float(distance),
                int(exit_target),
            )
        )

    ranked_targets.sort()

    feasible_exits = []

    for _, exit_target in ranked_targets[
        :maximum_exit_targets
    ]:
        candidate_paths = bounded_alternative_paths(
            graph=graph,
            source=start_node,
            target=exit_target,
            max_paths=max_paths_per_target,
            max_extra_hops=max_extra_hops,
        )

        for exit_path in candidate_paths:
            if not exit_path:
                continue

            normalized_path = [
                int(node)
                for node in exit_path
            ]

            # Defensive terminal validation.
            if (
                normalized_path[-1]
                in normalized_union
            ):
                continue

            if not outside_mobile_visibility(
                normalized_path[-1]
            ):
                continue

            exit_result = evaluate_path_safety(
                graph=graph,
                path=normalized_path,
                defender_positions=(
                    normalized_defenders
                ),
                tagging_radius=tagging_radius,
                mobile_visibility=(
                    mobile_visibility
                ),
                apsp=apsp,
                attacker_time_offset=int(
                    attacker_time_offset
                ),
            )

            if not exit_result["safe"]:
                continue

            minimum_margin = float(
                exit_result.get(
                    "minimum_margin",
                    float("-inf"),
                )
            )

            # This duplicates the global invariant
            # defensively: a pressure escape must retain more
            # than one timestep of defender-arrival advantage.
            if minimum_margin <= 1.0:
                continue

            feasible_exits.append(
                {
                    "exit_node": int(
                        exit_target
                    ),

                    "exit_path": (
                        normalized_path
                    ),

                    "minimum_margin": (
                        minimum_margin
                    ),

                    "already_outside_union": (
                        start_node
                        not in normalized_union
                    ),

                    "outside_stationary": True,
                    "outside_mobile_visibility": True,

                    "path_safety": (
                        exit_result
                    ),
                }
            )

    if not feasible_exits:
        return None

    feasible_exits.sort(
        key=lambda result: (
            # The pressure owner is selected primarily by how
            # safely it can escape.
            result["minimum_margin"],

            # Then prefer a shorter escape.
            -len(
                result["exit_path"]
            ),

            -result["exit_node"],
        ),
        reverse=True,
    )

    return feasible_exits[0]

# ==========================================================
# Find a staged safe-pressure segment
# ==========================================================

def find_safe_pressure_segment_plan(
    graph: nx.Graph,
    apsp,
    current_node: int,
    pressure_candidates,
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    candidate_flags,
    flag_sensing_cache,
    stationary_region_cache: dict,
    teammate_positions=None,
    maximum_pressure_candidates: int = 40,
    preferred_exit_margin: float = 2.0,
) -> dict | None:
    """
    Find a staged pressure mission.

    The attacker may approach a known real flag, enter
    stationary visibility, and move through only a short
    certified detected segment.

    Before entering, the planner must certify an exit from the
    endpoint of that segment to a node outside stationary
    sensing.

    The attacker replans every timestep. It does not commit to
    a complete deep pressure route.
    """

    current_node = int(current_node)
    
    

    if not isinstance(
        pressure_candidates,
        (list, tuple),
    ):
        return None

    complete_stationary_union = (
        build_complete_stationary_union(
            graph=graph,
            stationary_region_cache=(
                stationary_region_cache
            ),
        )
    )

    teammate_nodes = set()

    for raw_node in (
        teammate_positions
        or []
    ):
        try:
            node = int(raw_node)
        except (TypeError, ValueError):
            continue

        if node in graph:
            teammate_nodes.add(node)

    feasible_plans = []
    

    for candidate in pressure_candidates[
        :maximum_pressure_candidates
    ]:
        
        try:
            pressure_flag = int(
                candidate["pressure_flag"]
            )
            pressure_flag_sensing_region = (
            get_flag_sensing_nodes(
                candidate_node=pressure_flag,
                flag_sensing_cache=(
                    flag_sensing_cache
                ),
            )
        )
            nominal_pressure_node = int(
                candidate["pressure_node"]
            )
        except (
            KeyError,
            TypeError,
            ValueError,
        ):
           
            continue

        if nominal_pressure_node not in graph:
            
            continue
        if nominal_pressure_node in teammate_nodes:
            
            continue

        try:
            full_approach_path = [
                int(node)
                for node in nx.shortest_path(
                    graph,
                    source=current_node,
                    target=nominal_pressure_node,
                )
            ]
        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound,
        ):
            
            continue

        if len(full_approach_path) < 2:
           
            continue

        # --------------------------------------------------
        # Locate the first node where stationary sensors can
        # detect the attacker.
        # --------------------------------------------------

        detected_indices = [
            index
            for index, node
            in enumerate(full_approach_path)
            if int(node) in complete_stationary_union
        ]

        if not detected_indices:
           
            continue

        first_detected_index = int(
            detected_indices[0]
        )
        first_detected_node = int(
            full_approach_path[
                first_detected_index
            ]
        )
        # Pressure may only begin while the attacker is
        # outside stationary sensing. If the current node is
        # already detected, this attacker must execute an exit
        # rather than start a new pressure mission.
        if first_detected_index == 0:
            
            continue

        active_stationary_union = (
            build_active_stationary_union_at_node(
                graph=graph,
                detected_node=(
                    first_detected_node
                ),
                candidate_flags=(
                    candidate_flags
                ),
                stationary_region_cache=(
                    stationary_region_cache
                ),
            )
        )

        if not active_stationary_union:
           
            continue

        # Include at most pressure_horizon moves beginning at
        # the first stationary-visible node.
        segment_endpoint_index = (first_detected_index)

        staged_approach_path = (
            full_approach_path[
                :segment_endpoint_index + 1
            ]
        )
        if len(staged_approach_path) < 2:
            
            continue
        # Pressure may enter stationary visibility, but it may
        # not move into the real flag's sensing region unless a
        # capture plan is already feasible.
        enters_flag_sensing_region = any(
            int(node)
            in pressure_flag_sensing_region
            for node in staged_approach_path[1:]
        )

        if enters_flag_sensing_region:
            
            continue

        segment_endpoint = int(
            staged_approach_path[-1]
        )
        

        # The complete current-to-segment route must be safe.
        approach_result = evaluate_path_safety(
            graph=graph,
            path=staged_approach_path,
            defender_positions=(
                defender_positions
            ),
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            apsp=apsp,
            attacker_time_offset=0,
        )

        if not approach_result["safe"]:
            
            continue

        approach_moves = max(
            0,
            len(staged_approach_path) - 1,
        )

        # --------------------------------------------------
        # Certify an exit from the pressure-segment endpoint.
        # --------------------------------------------------

        exit_plan = find_pressure_exit_path(
            graph=graph,
            apsp=apsp,
            start_node=segment_endpoint,
            stationary_union=(
                active_stationary_union
            ),
            defender_positions=(
                defender_positions
            ),
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            attacker_time_offset=(
                approach_moves
            ),
        )

        if exit_plan is None:
            
            continue

        exit_path = list(
            exit_plan["exit_path"]
        )

        combined_path = (
            list(staged_approach_path)
            + list(exit_path[1:])
        )

        combined_result = evaluate_path_safety(
            graph=graph,
            path=combined_path,
            defender_positions=(
                defender_positions
            ),
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            apsp=apsp,
            attacker_time_offset=0,
        )

        if not combined_result["safe"]:
           
            continue

        approach_margin = float(
            approach_result.get(
                "minimum_margin",
                float("-inf"),
            )
        )

        exit_margin = float(
            exit_plan.get(
                "minimum_margin",
                float("-inf"),
            )
        )

        combined_margin = float(
            combined_result.get(
                "minimum_margin",
                float("-inf"),
            )
        )

        mission_margin = min(
            approach_margin,
            exit_margin,
            combined_margin,
        )
        minimum_pressure_buffer = 2.0

        if (
            mission_margin
            < minimum_pressure_buffer
        ):
            
            continue
        
        feasible_plans.append(
            {
                "pressure_flag": (
                    pressure_flag
                ),

                "pressure_node": (
                    nominal_pressure_node
                ),

                "first_detected_node": (
                    first_detected_node
                ),

                "active_stationary_union": set(
                    active_stationary_union
                ),
                "first_detected_index": (
                    first_detected_index
                ),

                "pressure_segment_endpoint": (
                    segment_endpoint
                ),

                "approach_path": list(
                    staged_approach_path
                ),

                "exit_node": int(
                    exit_plan["exit_node"]
                ),

                "exit_path": list(
                    exit_path
                ),

                "combined_path": list(
                    combined_path
                ),

                "next_node": int(
                    staged_approach_path[1]
                ),

                "approach_moves": int(
                    approach_moves
                ),

                "detected_segment_moves": int(
                    segment_endpoint_index
                    - first_detected_index
                ),

                "approach_margin": (
                    approach_margin
                ),

                "exit_margin": (
                    exit_margin
                ),

                "combined_margin": (
                    combined_margin
                ),

                "mission_margin": (
                    mission_margin
                ),

                "preferred_exit_margin_met": (
                    exit_margin
                    >= preferred_exit_margin
                ),

                "flag_distance": int(
                    candidate.get(
                        "flag_distance",
                        10**9,
                    )
                ),
            }
        )

    if not feasible_plans:
        return None

    feasible_plans.sort(
        key=lambda plan: (
            int(
                plan[
                    "preferred_exit_margin_met"
                ]
            ),

            # First select the strongest guaranteed escape.
            plan["exit_margin"],

            # Then the weakest point of the complete mission.
            plan["mission_margin"],

            plan["approach_margin"],

            -plan["flag_distance"],
            -plan[
                "detected_segment_moves"
            ],
            -len(
                plan["combined_path"]
            ),
            -plan[
                "pressure_segment_endpoint"
            ],
        ),
        reverse=True,
    )
    return feasible_plans[0]

# ==========================================================
# Validate a committed ExploreToSense path
# ==========================================================

def evaluate_committed_explore_path(
    graph: nx.Graph,
    apsp,
    current_node: int,
    planned_path,
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
) -> dict | None:
    """
    Validate and continue the previously selected exploration
    path.

    The stored path is followed while:

        1. the attacker is still on that path;
        2. the remaining dynamic prefix is safe;
        3. the prefix remains viable.

    A new sensing path is computed only when this helper
    returns None.
    """

    current_node = int(current_node)

    if not isinstance(
        planned_path,
        (list, tuple),
    ):
        return None

    normalized_path = []

    for node in planned_path:
        try:
            node = int(node)
        except (TypeError, ValueError):
            return None

        if node not in graph:
            return None

        normalized_path.append(node)

    if not normalized_path:
        return None

    # A simple path should contain the current node once, but
    # use the latest occurrence defensively.
    current_indices = [
        index
        for index, node
        in enumerate(normalized_path)
        if node == current_node
    ]

    if not current_indices:
        return None

    current_path_index = current_indices[-1]

    remaining_path = normalized_path[
        current_path_index:
    ]

    # The stored path has already ended.
    if len(remaining_path) < 2:
        return None

    prefix_result = (
        evaluate_dynamic_safe_prefix(
            graph=graph,
            full_path=remaining_path,
            defender_positions=(
                defender_positions
            ),
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            apsp=apsp,
            attacker_time_offset=0,
        )
    )

    if not prefix_result["safe"]:
        return None

    viability_result = (
        evaluate_prefix_viability(
            graph=graph,
            prefix=prefix_result[
                "prefix"
            ],
            defender_positions=(
                defender_positions
            ),
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            apsp=apsp,
            attacker_time_offset=0,
        )
    )

    prefix_reaches_sensing_node = (
        int(prefix_result["prefix"][-1])
        == int(remaining_path[-1])
    )

    # No continuation is required when the checked prefix
    # already reaches the sensing node.
    if (
        not prefix_reaches_sensing_node
        and not viability_result["viable"]
    ):
        return None

    return {
        "full_path": normalized_path,
        "remaining_path": remaining_path,
        "current_path_index": int(
            current_path_index
        ),
        "next_node": int(
            prefix_result["next_node"]
        ),
        "prefix_result": prefix_result,
        "viability_result": viability_result,
        "prefix_reaches_sensing_node": (
            prefix_reaches_sensing_node
        ),
    }

# ==========================================================
# Select a dynamically safe sensing plan
# ==========================================================

def find_best_dynamic_prefix_sensing_plan(
    graph: nx.Graph,
    apsp,
    attacker_node: int,
    defender_positions: dict,
    candidate_node: int,
    candidate_flags,
    tagging_radius: int,
    flag_sensing_cache: dict,
    stationary_region_cache: dict,
    mobile_visibility,
    stationary_visibility,
    max_paths_per_sensing_node: int = 5,
    max_extra_hops: int = 2,
    recent_approach_nodes=None,
    preferred_next_node: int | None = None,
    discouraged_next_nodes=None,
) -> dict | None:
    """
    Select the best sensing node for one reserved candidate.

    A sensing node s is valid when the candidate can be sensed
    from s using the flag-visibility table. That table already
    includes both sensing range and LOS.

    For each valid sensing node:

        1. Compute a shortest-hop path from the attacker to s.
        2. Evaluate a dynamic prefix of that path.
        3. Reject the path if the prefix is unsafe.
        4. Check viability at the terminal node of the prefix.
        5. Determine which stationary sensors can observe s.
        6. Build the union of all overlapping stationary
           regions active at s.
        7. Rank the remaining sensing plans.

    This function does not yet compute the exit path from the
    stationary-region union. It only records the union needed
    by the next implementation step.
    """

    attacker_node = int(attacker_node)
    candidate_node = int(candidate_node)
    tagging_radius = int(tagging_radius)

    normalized_recent_approach_nodes = {
        int(node)
        for node in (
            recent_approach_nodes
            or []
        )
        if int(node) in graph
    }
    if preferred_next_node is not None:
        try:
            preferred_next_node = int(
                preferred_next_node
            )
        except (TypeError, ValueError):
            preferred_next_node = None
    normalized_discouraged_next_nodes = {
        int(node)
        for node in (
            discouraged_next_nodes
            or []
        )
        if int(node) in graph
    }
    normalized_candidates = {
        int(node)
        for node in candidate_flags
    }

    # normalized_candidates and stationary_region_cache are
    # fixed for the rest of this call, so
    # build_active_stationary_union_at_node(detected_node=...)
    # is a pure function of detected_node here. Paths to
    # different sensing nodes frequently revisit the same
    # early nodes (they all start at attacker_node), so this
    # call-local memo avoids recomputing the same node's union
    # repeatedly within this one function call. Never persisted
    # beyond this call, so it cannot go stale across ticks.
    active_stationary_union_memo: dict[int, set[int]] = {}

    # ------------------------------------------------------
    # Find all nodes from which the selected candidate can
    # be sensed.
    # ------------------------------------------------------

    sensing_nodes = (
        get_flag_sensing_boundary_nodes(
            graph=graph,
            candidate_node=candidate_node,
            flag_sensing_cache=(
                flag_sensing_cache
            ),
        )
    )
    if not sensing_nodes:
        return None

    best_plan = None
    
    for sensing_node in sorted(sensing_nodes):
       
        sensing_node = int(sensing_node)

        candidate_paths = bounded_alternative_paths(
            graph=graph,
            source=attacker_node,
            target=sensing_node,
            max_paths=max_paths_per_sensing_node,
            max_extra_hops=max_extra_hops,
        )
        
        if not candidate_paths:
            continue

        for path_index, path in enumerate(candidate_paths):
            # ----------------------------------------------
            # Dynamic approach-prefix safety
            # ----------------------------------------------
            next_path_node = (
                int(path[1])
                if len(path) > 1
                else int(path[0])
            )
            next_node_discouraged = (
                next_path_node
                in normalized_discouraged_next_nodes
            )
            continues_previous_path = (
                preferred_next_node is not None
                and next_path_node
                == preferred_next_node
            )
            # Ignore the current node itself when measuring
            # repeated-path exposure.
            future_path_nodes = [
                int(node)
                for node in path[1:]
            ]

            repeated_future_nodes = [
                node
                for node in future_path_nodes
                if node
                in normalized_recent_approach_nodes
            ]

            immediate_revisit = (
                next_path_node
                in normalized_recent_approach_nodes
            )

            repeated_node_count = len(
                repeated_future_nodes
            )
                        # ----------------------------------------------
            # Sensing-specific certification horizon
            #
            # The checked prefix must extend through the first
            # stationary-visible node and one movement beyond
            # it when possible. This prevents accepting a safe
            # local prefix that ends immediately before the
            # dangerous sensing corridor.
            # ----------------------------------------------

            first_stationary_visible_index = None

            for (
                candidate_path_index,
                candidate_path_node,
            ) in enumerate(path):

                candidate_path_node = int(
                    candidate_path_node
                )

                if (
                    candidate_path_node
                    not in active_stationary_union_memo
                ):
                    active_stationary_union_memo[
                        candidate_path_node
                    ] = build_active_stationary_union_at_node(
                        graph=graph,
                        detected_node=candidate_path_node,
                        candidate_flags=(
                            normalized_candidates
                        ),
                        stationary_region_cache=(
                            stationary_region_cache
                        ),
                    )

                active_union_at_path_node = (
                    active_stationary_union_memo[
                        candidate_path_node
                    ]
                )

                if active_union_at_path_node:
                    first_stationary_visible_index = int(
                        candidate_path_index
                    )
                    break

            if (
                first_stationary_visible_index
                is None
            ):
                sensing_minimum_horizon = 0
            else:
                sensing_minimum_horizon = min(
                    len(path) - 1,
                    first_stationary_visible_index + 1,
                )

            prefix_result = (
                evaluate_dynamic_safe_prefix(
                    graph=graph,
                    full_path=path,
                    defender_positions=(
                        defender_positions
                    ),
                    tagging_radius=tagging_radius,
                    mobile_visibility=(
                        mobile_visibility
                    ),
                    apsp=apsp,
                    attacker_time_offset=0,
                    minimum_horizon=(
                        sensing_minimum_horizon
                    ),
                )
            )
            if not prefix_result["safe"]:
                continue
            
            viability_result = (
                evaluate_prefix_viability(
                    graph=graph,
                    prefix=prefix_result[
                        "prefix"
                    ],
                    defender_positions=(
                        defender_positions
                    ),
                    tagging_radius=tagging_radius,
                    mobile_visibility=(
                        mobile_visibility
                    ),
                    apsp=apsp,
                    attacker_time_offset=0,
                )
            )
 
            already_at_sensing_node = ( attacker_node== sensing_node )

            prefix_reaches_sensing_node = ( int( prefix_result["prefix"][-1] )== sensing_node )
            
            # If the checked prefix already reaches the sensing node,
            # classification occurs immediately there. Therefore, no
            # additional safe continuation is required.
            if ( not prefix_reaches_sensing_node and not viability_result[ "viable" ] ):
                continue   
                 
            arrival_time = float(len(path) - 1 )

            # ----------------------------------------------
            # Stationary-sensor exposure
            # ----------------------------------------------

            stationary_exposure = (
                build_active_stationary_union(
                    candidate_flags=(
                        normalized_candidates
                    ),
                    attacker_node=sensing_node,
                    stationary_visibility=(
                        stationary_visibility
                    ),
                    stationary_region_cache=(
                        stationary_region_cache
                    ),
                )
            )
            # ----------------------------------------------
            # ExploreToSense only plans the approach to the
            # flag-sensing node.
            #
            # Do not require a future exit plan before the
            # candidate has been classified.
            # ----------------------------------------------

            detecting_sensors = set(
                stationary_exposure[
                    "detecting_sensors"
                ]
            )

            active_stationary_union = set(
                stationary_exposure[
                    "union_region"
                ]
            )

            inside_stationary_visibility = bool(
                stationary_exposure[
                    "inside_stationary_visibility"
                ]
            )
            # ----------------------------------------------
            # Build sensing plan
            # ----------------------------------------------

            plan = {
                "candidate_node": (
                    candidate_node
                ),
                "sensing_node": sensing_node,

                "path": path,
                "path_index": int(
                    path_index
                ),
                "continues_previous_path": (
                    continues_previous_path
                ),
                "path_hops": int(
                    len(path) - 1
                ),
                "candidate_path_count": len(
                    candidate_paths
                ),

                "next_node": prefix_result[
                    "next_node"
                ],

                "arrival_time": (
                    arrival_time
                ),
                "horizon": prefix_result[
                    "horizon"
                ],
                "prefix": prefix_result[
                    "prefix"
                ],
                "prefix_moves": prefix_result[
                    "prefix_moves"
                ],

                "minimum_prefix_margin": float(
                    prefix_result[
                        "minimum_margin"
                    ]
                ),

                "prefix_safety": (
                    prefix_result
                ),
                "viability": (
                    viability_result
                ),

                "safe_successors": list(
                    viability_result[
                        "safe_successors"
                    ]
                ),

                "safe_successor_count": int(
                    viability_result[
                        "safe_successor_count"
                    ]
                ),

                "best_continuation_node": (
                    viability_result[
                        "best_successor"
                    ]
                ),

                "best_continuation_margin": (
                    float(
                        viability_result[
                            "best_successor_margin"
                        ]
                    )
                ),

                "stay_safe_after_prefix": (
                    bool(
                        viability_result[
                            "stay_safe"
                        ]
                    )
                ),
                "prefix_reaches_sensing_node": (
                    prefix_reaches_sensing_node
                ),
                "already_at_sensing_node": (
                    already_at_sensing_node
                ),

                "stationary_exposure": (
                    stationary_exposure
                ),

                "inside_stationary_visibility": (
                    inside_stationary_visibility
                ),

                "detecting_stationary_sensors": (
                    detecting_sensors
                ),

                "active_stationary_union": (
                    active_stationary_union
                ),

                "stationary_union_size": len(
                    active_stationary_union
                ),

                "sensing_nodes": (
                    sensing_nodes
                ),               
                "immediate_revisit": (
                    immediate_revisit
                ),

                "repeated_node_count": (
                    repeated_node_count
                ),

                "repeated_future_nodes": (
                    repeated_future_nodes
                ),
                "next_node_discouraged": (
                    next_node_discouraged
                ),
            }

            if best_plan is None:
                best_plan = plan
                continue

            # ----------------------------------------------
            # Compare sensing plans
            #
            # Priority:
            # 1. safe-prefix margin;
            # 2. number of safe continuations;
            # 3. continuation margin;
            # 4. hidden sensing;
            # 5. fewer detecting towers;
            # 6. smaller stationary union;
            # 7. shorter complete mission;
            # 8. earlier path index;
            # 9. deterministic sensing-node ID.
            # ----------------------------------------------

            plan_key = (
                # Every plan reaching this comparison is
                # already prefix-safe and viable.

                int(
                    not plan[
                        "next_node_discouraged"
                    ]
                ),

                int(
                    not plan[
                        "immediate_revisit"
                    ]
                ),

                -plan[
                    "repeated_node_count"
                ],

                int(
                    plan[
                        "continues_previous_path"
                    ]
                ),

                # Make actual progress toward sensing.
                -plan[
                    "arrival_time"
                ],

                # Prefer reduced stationary exposure.
                int(
                    not plan[
                        "inside_stationary_visibility"
                    ]
                ),

                -len(
                    plan[
                        "detecting_stationary_sensors"
                    ]
                ),

                -plan[
                    "stationary_union_size"
                ],

                # Then maximize safety quality.
                plan[
                    "minimum_prefix_margin"
                ],

                plan[
                    "safe_successor_count"
                ],

                plan[
                    "best_continuation_margin"
                ],

                -plan["path_index"],
                -plan["sensing_node"],
            )
                
            best_key = (
                int(
                    not best_plan[
                        "next_node_discouraged"
                    ]
                ),

                int(
                    not best_plan[
                        "immediate_revisit"
                    ]
                ),

                -best_plan[
                    "repeated_node_count"
                ],

                int(
                    best_plan[
                        "continues_previous_path"
                    ]
                ),

                -best_plan[
                    "arrival_time"
                ],

                int(
                    not best_plan[
                        "inside_stationary_visibility"
                    ]
                ),

                -len(
                    best_plan[
                        "detecting_stationary_sensors"
                    ]
                ),

                -best_plan[
                    "stationary_union_size"
                ],

                best_plan[
                    "minimum_prefix_margin"
                ],

                best_plan[
                    "safe_successor_count"
                ],

                best_plan[
                    "best_continuation_margin"
                ],

                -best_plan["path_index"],
                -best_plan["sensing_node"],
            )

            if plan_key > best_key:
                best_plan = plan

    
    return best_plan

def find_first_unsafe_sensing_node(
    graph: nx.Graph,
    apsp,
    attacker_node: int,
    defender_positions: dict,
    candidate_node: int,
    tagging_radius: int,
    flag_sensing_cache: dict,
    mobile_visibility,
) -> int | None:
    sensing_nodes = get_flag_sensing_boundary_nodes(
        graph=graph,
        candidate_node=candidate_node,
        flag_sensing_cache=flag_sensing_cache,
    )

    for sensing_node in sorted(sensing_nodes):
        paths = bounded_alternative_paths(
            graph=graph,
            source=int(attacker_node),
            target=int(sensing_node),
            max_paths=5,
            max_extra_hops=2,
        )

        for path in paths:
            result = evaluate_dynamic_safe_prefix(
                graph=graph,
                full_path=path,
                defender_positions=defender_positions,
                tagging_radius=tagging_radius,
                mobile_visibility=mobile_visibility,
                apsp=apsp,
                attacker_time_offset=0,
            )

            if not result["safe"]:
                unsafe_node = result.get(
                    "unsafe_node"
                )

                return (
                    int(unsafe_node)
                    if unsafe_node is not None
                    else None
                )

    return None

def new_attacker_mission(
    mode=None,
) -> dict:
    return {
        "mode": mode,

        "candidate": None,
        "sensing_node": None,
        "planned_path": [],

        "real_flag": None,
        "capture_node": None,
        "capture_path": [],
        "certified_prefix": [],
        "reposition_target": None,
        "reposition_path": [],
        "pressure_flag": None,
        "pressure_node": None,
        "pressure_segment_endpoint": None,
        "pressure_approach_path": [],
        "pressure_escape_path": [],
        "pressure_start_time": None,

        "exit_node": None,
        "exit_path": [],
        "stationary_union": set(),

    }

# ==========================================================
# Per-attacker mission memory
# ==========================================================

def get_attacker_mission(cache) -> dict:
    mission = cache.get(
        "attacker_mission",
        None,
    )

    if not isinstance(mission, dict):
        return new_attacker_mission()

    defaults = new_attacker_mission()

    defaults.update(
        mission
    )

    return defaults

def set_attacker_mission(
    cache,
    mission: dict,
) -> None:
    """
    Store this attacker's current mission.
    """

    cache.set(
        "attacker_mission",
        mission,
    )


def clear_attacker_mission(cache) -> None:
    cache.set(
        "attacker_mission",
        new_attacker_mission(),
    )

# ==========================================================
# Clear safe-pressure mission fields
# ==========================================================

def clear_pressure_mission_fields(
    mission: dict,
) -> dict:
    """
    Clear only the safe-pressure part of an attacker mission.

    Other mission fields remain unchanged.
    """

    mission["pressure_flag"] = None
    mission["pressure_node"] = None

    mission["pressure_approach_path"] = []
    mission[
        "pressure_segment_endpoint"
    ] = None
    mission["pressure_escape_path"] = []

    mission["pressure_start_time"] = None
    return mission

# ==========================================================
# Recent fallback-movement history
# ==========================================================

def get_reposition_history(
    cache: dict,
) -> list:
    history = cache.get(
        "reposition_history",
        [],
    )

    if not isinstance(
        history,
        list,
    ):
        return []

    return [
        int(node)
        for node in history
    ]


def update_reposition_history(
    cache: dict,
    node: int,
) -> None:
    history = cache.get(
        "reposition_history",
        [],
    )

    if not isinstance(
        history,
        list,
    ):
        history = []

    node = int(node)

    # Move an existing occurrence to the end.
    history = [
        int(existing)
        for existing in history
        if int(existing) != node
    ]

    history.append(node)

    # Preserve enough history to prevent short loops.
    cache[
        "reposition_history"
    ] = history[-8:]

def clear_reposition_history(
    cache,
) -> None:
    """
    Clear fallback history after a normal plan becomes
    feasible.
    """

    cache.set(
        "reposition_history",
        [],
    )

# ==========================================================
# Explore-approach movement history
# ==========================================================

def get_explore_approach_history(
    cache,
) -> list[int]:
    """
    Return recently visited nodes during normal
    ExploreToSense approach movement.
    """

    raw_history = cache.get(
        "explore_approach_history",
        [],
    )

    if not isinstance(
        raw_history,
        (list, tuple),
    ):
        return []

    history = []

    for node in raw_history:
        try:
            history.append(int(node))
        except (TypeError, ValueError):
            continue

    return history


def update_explore_approach_history(
    cache,
    current_node: int,
    max_length: int = 8,
) -> None:
    """
    Store the current ExploreToSense node and keep only a
    bounded recent history.
    """

    current_node = int(current_node)
    max_length = max(
        1,
        int(max_length),
    )

    history = get_explore_approach_history(
        cache
    )

    history.append(current_node)

    cache.set(
        "explore_approach_history",
        history[-max_length:],
    )


def clear_explore_approach_history(
    cache,
) -> None:
    """
    Clear normal exploration-route history.
    """

    cache.set(
        "explore_approach_history",
        [],
    )

# ==========================================================
# ExploreToSense progress and stagnation memory
# ==========================================================

def get_explore_progress_memory(
    cache,
) -> dict:
    """
    Return persistent progress information for the current
    ExploreToSense mission.
    """

    raw_memory = cache.get(
        "explore_progress_memory",
        {},
    )

    if not isinstance(raw_memory, dict):
        return {
                "candidate": None,
                "sensing_node": None,
                "best_distance": float("inf"),
                "steps_without_progress": 0,
               
                "discouraged_next_nodes": [],
        }

    candidate = raw_memory.get(
        "candidate"
    )

    try:
        candidate = (
            int(candidate)
            if candidate is not None
            else None
        )
    except (TypeError, ValueError):
        candidate = None
    
    sensing_node = raw_memory.get(
        "sensing_node"
    )

    try:
        sensing_node = (
            int(sensing_node)
            if sensing_node is not None
            else None
        )
    except (TypeError, ValueError):
        sensing_node = None
    
    try:
        best_distance = float(
            raw_memory.get(
                "best_distance",
                float("inf"),
            )
        )
    except (TypeError, ValueError):
        best_distance = float("inf")

    try:
        steps_without_progress = int(
            raw_memory.get(
                "steps_without_progress",
                0,
            )
        )
    except (TypeError, ValueError):
        steps_without_progress = 0
   
       
    discouraged_next_nodes = []

    for node in raw_memory.get(
        "discouraged_next_nodes",
        [],
    ):
        try:
            discouraged_next_nodes.append(
                int(node)
            )
        except (TypeError, ValueError):
            continue

    return {
        "candidate": candidate,
        "sensing_node": sensing_node,
        "best_distance": best_distance,
        "steps_without_progress": max(0,steps_without_progress),
        "discouraged_next_nodes": (discouraged_next_nodes),
        
    }


def set_explore_progress_memory(
    cache,
    progress_memory: dict,
) -> None:
    """
    Save ExploreToSense progress memory.
    """

    cache.set(
        "explore_progress_memory",
        {
            "candidate": (
                int(progress_memory["candidate"])
                if progress_memory.get("candidate")
                is not None
                else None
            ),
            "sensing_node": (
                int(progress_memory["sensing_node"])
                if progress_memory.get("sensing_node")
                is not None
                else None
            ),
            "best_distance": float(
                progress_memory.get(
                    "best_distance",
                    float("inf"),
                )
            ),
            "steps_without_progress": int(
                progress_memory.get(
                    "steps_without_progress",
                    0,
                )
            ),
            
            "discouraged_next_nodes": [
                int(node)
                for node in progress_memory.get(
                    "discouraged_next_nodes",
                    [],
                )
            ],
        },
    )


def clear_explore_progress_memory(
    cache,
) -> None:
    """
    Clear stagnation data after the candidate changes or the
    exploration mission finishes.
    """
    cache.set(
        "explore_progress_memory",
        {
            "candidate": None,
            "sensing_node": None,
            "best_distance": float("inf"),
            "steps_without_progress": 0,
            "discouraged_next_nodes": [],
            
        },
    )    

# ==========================================================
# Helper 1: initialize_shared_map
# ==========================================================

def initialize_shared_map(state: dict) -> dict:
    """
    Read the current simulator state and return the information
    needed by the attacker strategy in one dictionary.

    Version 1 reads only:
        - current position and time
        - graph and APSP
        - defenders
        - teammates
        - candidate flags
        - individual cache
        - team cache access through agent_ctrl
        - rule configuration
    """

    # ------------------------------------------------------
    # Basic controller and current state
    # ------------------------------------------------------

    agent_ctrl = state["agent_controller"]
    current_pos = int(state["curr_pos"])
    current_time = int(state["time"])
    rule_config = state["rule_config"]
    capture_radius = int(
    rule_config["red_global"]["capture_radius"]

    )

    tagging_radius = int(
        rule_config["blue_global"]["tagging_radius"]
    )
    # All available sensor entries.
    sensors = state.get("sensor", {})

    # ------------------------------------------------------
    # Read candidate flags
    # ------------------------------------------------------

    if "candidate_flag" in sensors:
        candidate_payload = agent_ctrl.sensor_data(
            state,
            "candidate_flag",
        )

        candidate_flags = list(
            candidate_payload.get("candidate_flags", [])
        )
    else:
        candidate_flags = []

    # ------------------------------------------------------
    # Read defender and teammate positions
    # ------------------------------------------------------

    if "agent" in sensors:
        agent_payload = agent_ctrl.sensor_data(
            state,
            "agent",
        )

        defenders = dict(
            agent_payload.get("enemies", {})
        )

        teammates = dict(
            agent_payload.get("teammates", {})
        )
    else:
        defenders = {}
        teammates = {}

    # Include this attacker in the teammate dictionary.
    teammates.setdefault(
        str(agent_ctrl.name),
        current_pos,
    )

    # ------------------------------------------------------
    # Read full graph and APSP lookup
    # ------------------------------------------------------

    global_map_payload = agent_ctrl.sensor_data(
        state,
        "global_map",
    )

    graph = global_map_payload["graph"]
    apsp = global_map_payload.get("apsp")
    if not isinstance(graph, nx.Graph):
        raise TypeError(
            "global_map sensor did not return a NetworkX graph"
        )

    # ------------------------------------------------------
    # Attach graph to the shared AgentMap once
    # ------------------------------------------------------

    agent_map = agent_ctrl.map

    if agent_map.graph is None:

        nodes_data: Dict[int, Dict[str, Any]] = {
            int(node_id): dict(graph.nodes[node_id])
            for node_id in graph.nodes()
        }

        edges_data: Dict[int, Dict[str, Any]] = {}

        for edge_index, (source, target, edge_data) in enumerate(
            graph.edges(data=True)
        ):
            edges_data[edge_index] = {
                "source": int(source),
                "target": int(target),
                **dict(edge_data),
            }

        agent_map.attach_networkx_graph(
            nodes_data,
            edges_data,
            apsp_lookup=apsp if isinstance(apsp, dict) else None,
        )

    # Update shared map time and current positions.
    agent_map.update_time(current_time)

    agent_map.update_agent_position(
        agent_ctrl.team,
        agent_ctrl.name,
        current_pos,
        current_time,
    )

    agent_map.update_team_agents(
        agent_ctrl.team,
        teammates,
        current_time,
    )

    agent_map.update_team_agents(
        agent_ctrl.enemy_team,
        defenders,
        current_time,
    )

    # ------------------------------------------------------
    # Persistent memory
    # ------------------------------------------------------

    individual_cache = agent_ctrl.cache

    # Team memory is accessed through:
    # agent_ctrl.get_team(...)
    # agent_ctrl.set_team(...)
    #
       # ------------------------------------------------------
    # Update team knowledge from current flag observations
    # ------------------------------------------------------

    flag_memory = update_flag_team_memory(
        state=state,
        agent_ctrl=agent_ctrl,
    )

    known_real_flags = flag_memory[
        "known_real_flags"
    ]

    known_fake_flags = flag_memory[
        "known_fake_flags"
    ]

    checked_flags = flag_memory[
        "checked_flags"
    ]

    candidate_flag_set = {
        int(node)
        for node in candidate_flags
    }

    unchecked_flags = (
        candidate_flag_set
        - checked_flags
    )

    candidate_reservations = (
        update_candidate_reservations(
            agent_ctrl=agent_ctrl,
            agent_name=str(agent_ctrl.name),
            unchecked_flags=unchecked_flags,
            current_time=current_time,
            teammates=teammates,
        )
    )

    # ------------------------------------------------------
    # Load fixed visibility tables
    # ------------------------------------------------------

    environment_config = rule_config.get("environment", {})

    visibility_specs = environment_config.get(
        "visibility_models",
        {},
    )

    if not visibility_specs:
        raise ValueError(
            "No visibility models were found in "
            "rule_config['environment']['visibility_models']."
        )

    visibility_models = get_visibility_models(
        graph=graph,
        model_specs=visibility_specs,
        base_dir=None,
        vis_dir="graphs/visibility",
    )

    required_visibility_models = (
        FLAG_VISIBILITY_MODEL,
        MOBILE_DEFENDER_VISIBILITY_MODEL,
        STATIONARY_VISIBILITY_MODEL,
    )

    for model_name in required_visibility_models:
        if model_name not in visibility_models:
            available = sorted(visibility_models.keys())

            raise KeyError(
                "Required visibility model "
                + repr(model_name)
                + " is missing. Available models: "
                + repr(available)
            )

    flag_visibility = visibility_models[
        FLAG_VISIBILITY_MODEL
    ]

    mobile_defender_visibility = visibility_models[
        MOBILE_DEFENDER_VISIBILITY_MODEL
    ]

    stationary_visibility = visibility_models[
        STATIONARY_VISIBILITY_MODEL
    ]
    # ------------------------------------------------------
    # Build static visibility caches only once
    # ------------------------------------------------------

    static_visibility_cache = agent_ctrl.get_team(
        "static_visibility_cache",
        None,
    )

    cache_is_valid = (
        isinstance(static_visibility_cache, dict)
        and "flag_sensing_nodes"
        in static_visibility_cache
        and "stationary_regions"
        in static_visibility_cache
    )

    if not cache_is_valid:
        static_visibility_cache = (
            build_static_visibility_cache(
                graph=graph,
                candidate_flags=candidate_flags,
                flag_visibility=flag_visibility,
                stationary_visibility=(
                    stationary_visibility
                ),
            )
        )

        agent_ctrl.set_team(
            "static_visibility_cache",
            static_visibility_cache,
        )
    flag_sensing_cache = (
    static_visibility_cache[
            "flag_sensing_nodes"
        ]
    )

    stationary_region_cache = (
        static_visibility_cache[
            "stationary_regions"
        ]
    )
    # ------------------------------------------------------
    # Return normalized shared state
    # ------------------------------------------------------

    return {
        "agent_ctrl": agent_ctrl,
        "agent_name": str(agent_ctrl.name),

        "time": current_time,
        "current_pos": current_pos,

        "graph": graph,
        "apsp": apsp,
        "agent_map": agent_map,

        "defenders": defenders,
        "teammates": teammates,

        "candidate_flags": candidate_flags,
        "known_real_flags": known_real_flags,
        "known_fake_flags": known_fake_flags,
        "checked_flags": checked_flags,
        "unchecked_flags": unchecked_flags,
        "candidate_reservations": (
            candidate_reservations
        ),

        "newly_real_flags": flag_memory[
            "newly_real_flags"
        ],
        "newly_fake_flags": flag_memory[
            "newly_fake_flags"
        ],
        "flag_sensor_payload": flag_memory[
            "flag_sensor_payload"
        ],
        "cache": individual_cache,
        "rule_config": rule_config,

                # Fixed visibility tables
        "visibility_models": visibility_models,

        "flag_visibility": flag_visibility,

        "mobile_defender_visibility": (
            mobile_defender_visibility
        ),

        "stationary_visibility": stationary_visibility,
        "static_visibility_cache": (
            static_visibility_cache
        ),

        "flag_sensing_cache": (
            flag_sensing_cache
        ),

        "stationary_region_cache": (
            stationary_region_cache
        ),
        "capture_radius": capture_radius,
        "tagging_radius": tagging_radius,
    }

# ==========================================================
# Helper 2: fixed LOS query
# ==========================================================

def can_see(
    visibility_table: Dict[int, frozenset],
    source_node: int,
    target_node: int,
) -> bool:
    """
    Return True when target_node is visible from source_node
    according to one fixed visibility table.

    Visibility is static. Agent positions change, but the
    node-to-node visibility relation does not.
    """

    source_node = int(source_node)
    target_node = int(target_node)

    if source_node == target_node:
        return True

    visible_nodes = visibility_table.get(
        source_node,
        frozenset(),
    )

    return target_node in visible_nodes

# ==========================================================
# Helper 3A: hop distance
# ==========================================================

def hop_distance(
    graph: nx.Graph,
    source: int,
    target: int,
    apsp=None,
) -> float:
    """
    Minimum number of graph edges between two nodes.

    Use for:
        - movement time
        - attacker/defender arrival time
        - tag radius
        - capture radius
        - path safety
    """

    source = int(source)
    target = int(target)

    if source == target:
        return 0.0

    if apsp is not None:
        try:
            source_entry = apsp[source]

            if isinstance(source_entry, dict):
                value = source_entry.get(target)

                if isinstance(value, (int, float)):
                    return float(value)

            value = apsp.get((source, target))

            if isinstance(value, (int, float)):
                return float(value)

        except (KeyError, TypeError, AttributeError):
            pass

    try:
        return float(
            nx.shortest_path_length(
                graph,
                source=source,
                target=target,
            )
        )

    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return float("inf")

# ==========================================================
# Performance cache
#
# bounded_alternative_paths() converts the static game graph
# to a simple (non-multi) graph on every call so it can call
# shortest_simple_paths(). The game graph is the same object
# for the whole game (see initialize_shared_map's
# "attach graph to AgentMap once" comment), so this conversion
# is cached per graph object instead of rebuilt from scratch
# on every one of the hundreds of thousands of calls this
# function receives in a game. A WeakKeyDictionary is used
# (keyed on graph object identity) so cache entries cannot be
# reused across unrelated graph objects (e.g. across separate
# games in the same process) and are dropped automatically
# once a graph is garbage-collected.
# ==========================================================

_SIMPLE_PATH_GRAPH_CACHE: "weakref.WeakKeyDictionary" = (
    weakref.WeakKeyDictionary()
)

# bounded_alternative_paths() computes paths using only graph
# topology (source, target, max_paths, max_extra_hops) -- never
# defender positions, time, or any other in-game state. Since
# graph is static for the whole game, the full result for a
# given (source, target, max_paths, max_extra_hops) is the same
# every time it is asked for. Measured on a real 5v5 game: of
# ~367k calls, only ~1.2% were for a distinct key (80x average
# repetition), because callers repeatedly re-plan from the same
# attacker node to the same candidate nodes across ticks. Cached
# per graph object, keyed additionally on the call arguments.
# Verified all 5 call sites only read the returned paths (via
# indexing/slicing/comprehension) and never mutate them in
# place, so it is safe to return the cached list directly.
_BOUNDED_PATHS_RESULT_CACHE: "weakref.WeakKeyDictionary" = (
    weakref.WeakKeyDictionary()
)

def bounded_alternative_paths(
    graph: nx.Graph,
    source: int,
    target: int,
    max_paths: int = 6,
    max_extra_hops: int = 2,
) -> list[list[int]]:
    """
    Return a bounded collection of short simple node paths.

    Cached per (graph, source, target, max_paths,
    max_extra_hops); see _BOUNDED_PATHS_RESULT_CACHE above.
    Pure speed optimization -- delegates to
    _bounded_alternative_paths_uncached() for the actual
    computation on a cache miss.
    """

    source = int(source)
    target = int(target)

    max_paths = max(
        1,
        int(max_paths),
    )

    max_extra_hops = max(
        0,
        int(max_extra_hops),
    )

    per_graph_cache = (
        _BOUNDED_PATHS_RESULT_CACHE.get(graph)
    )

    if per_graph_cache is None:
        per_graph_cache = {}
        _BOUNDED_PATHS_RESULT_CACHE[graph] = (
            per_graph_cache
        )

    cache_key = (
        source,
        target,
        max_paths,
        max_extra_hops,
    )

    if cache_key not in per_graph_cache:
        per_graph_cache[cache_key] = (
            _bounded_alternative_paths_uncached(
                graph=graph,
                source=source,
                target=target,
                max_paths=max_paths,
                max_extra_hops=max_extra_hops,
            )
        )

    return per_graph_cache[cache_key]

def _bounded_alternative_paths_uncached(
    graph: nx.Graph,
    source: int,
    target: int,
    max_paths: int = 6,
    max_extra_hops: int = 2,
) -> list[list[int]]:
    """
    Return a bounded collection of short simple node paths.

    Supports Graph, DiGraph, MultiGraph, and MultiDiGraph.
    Parallel edges are irrelevant for node-level movement, so
    multigraphs are converted to simple graphs before calling
    shortest_simple_paths(). The simple-graph conversion is
    cached per static graph object (see _SIMPLE_PATH_GRAPH_CACHE
    above); this is a pure speed optimization and does not
    change the returned paths.

    Only called on a cache miss from bounded_alternative_paths().
    """

    source = int(source)
    target = int(target)

    max_paths = max(
        1,
        int(max_paths),
    )

    max_extra_hops = max(
        0,
        int(max_extra_hops),
    )

    if (
        source not in graph
        or target not in graph
    ):
        return []

    if source == target:
        return [[source]]

    # ------------------------------------------------------
    # shortest_simple_paths does not support MultiGraph or
    # MultiDiGraph. Convert parallel-edge graphs to an
    # equivalent simple node graph.
    # ------------------------------------------------------

    if graph.is_multigraph():
        path_graph = _SIMPLE_PATH_GRAPH_CACHE.get(graph)

        if path_graph is None:
            if graph.is_directed():
                path_graph = nx.DiGraph()
            else:
                path_graph = nx.Graph()

            path_graph.add_nodes_from(
                graph.nodes(data=True)
            )

            path_graph.add_edges_from(
                (
                    int(source_node),
                    int(target_node),
                )
                for source_node, target_node
                in graph.edges()
            )

            _SIMPLE_PATH_GRAPH_CACHE[graph] = path_graph
    else:
        path_graph = graph

    try:
        shortest_hops = int(
            nx.shortest_path_length(
                path_graph,
                source=source,
                target=target,
            )
        )
    except (
        nx.NetworkXNoPath,
        nx.NodeNotFound,
    ):
        return []

    maximum_hops = (
        shortest_hops
        + max_extra_hops
    )

    candidate_paths: list[list[int]] = []

    try:
        path_generator = (
            nx.shortest_simple_paths(
                path_graph,
                source=source,
                target=target,
            )
        )

        for raw_path in path_generator:
            path = [
                int(node)
                for node in raw_path
            ]

            path_hops = (
                len(path) - 1
            )

            if path_hops > maximum_hops:
                break

            candidate_paths.append(
                path
            )

            if (
                len(candidate_paths)
                >= max_paths
            ):
                break

    except (
        nx.NetworkXNoPath,
        nx.NodeNotFound,
        nx.NetworkXNotImplemented,
    ):
        candidate_paths = []

    # ------------------------------------------------------
    # Defensive fallback:
    # even if alternative-path generation is unsupported,
    # retain at least one ordinary shortest path.
    # ------------------------------------------------------

    if not candidate_paths:
        try:
            shortest_path = nx.shortest_path(
                path_graph,
                source=source,
                target=target,
            )

            candidate_paths = [
                [
                    int(node)
                    for node
                    in shortest_path
                ]
            ]

        except (
            nx.NetworkXNoPath,
            nx.NodeNotFound,
        ):
            return []

    return candidate_paths

# ==========================================================
# Helper 5: nodes within a hop radius
# ==========================================================

def nodes_within_hops(
    graph: nx.Graph,
    center: int,
    radius: int,
) -> set[int]:
    """
    Return all graph nodes whose minimum hop distance from
    center is at most radius.

    The center node is included because its distance is zero.

    Use this helper for:
        - capture regions
        - tag-distance regions
        - finite-horizon neighborhoods
        - local viability calculations
    """

    center = int(center)
    radius = int(radius)

    if center not in graph:
        return set()

    if radius < 0:
        return set()

    distances = nx.single_source_shortest_path_length(
        graph,
        source=center,
        cutoff=radius,
    )

    return {
        int(node)
        for node in distances.keys()
    }

# ==========================================================
# Visibility-valid entry boundary of a capture region
# ==========================================================

def get_capture_boundary_nodes(
    graph: nx.Graph,
    flag_node: int,
    capture_radius: int,
    flag_visibility,
) -> set[int]:
    """
    Return valid capture-entry boundary nodes.

    Capture requires both:
        d_G(node, flag_node) <= capture_radius
        and visibility from node to flag_node.
    """

    flag_node = int(flag_node)
    capture_radius = int(capture_radius)

    distance_region = nodes_within_hops(
        graph=graph,
        center=flag_node,
        radius=capture_radius,
    )

    valid_capture_region = {
        int(node)
        for node in distance_region
        if can_see(
            flag_visibility,
            int(node),
            flag_node,
        )
    }

    if not valid_capture_region:
        return set()

    capture_boundary = {
        int(node)
        for node in valid_capture_region
        if any(
            int(neighbor)
            not in valid_capture_region
            for neighbor in graph.neighbors(
                int(node)
            )
        )
    }

    if capture_boundary:
        return capture_boundary

    return valid_capture_region

# ==========================================================
# Helper 7: LOS-valid tag positions for a target node
# ==========================================================

# graph, tagging_radius, and mobile_visibility are all static
# for the whole game, so visible_tag_positions() is a pure
# function of target_node alone within one game. It is called
# once per earliest_defender_tag_time() call (7.7M times in a
# 5v5 profile), and the same target_node recurs constantly
# across candidate paths/ticks, so the result is cached per
# graph object (keyed additionally on tagging_radius and the
# mobile_visibility table identity, as cheap insurance against
# either ever varying within a game). Verified the one caller
# (earliest_defender_tag_time) only iterates the returned set,
# never mutates it.
_TAG_POSITIONS_CACHE: "weakref.WeakKeyDictionary" = (
    weakref.WeakKeyDictionary()
)

def visible_tag_positions(
    graph: nx.Graph,
    target_node: int,
    tagging_radius: int,
    mobile_visibility,
) -> set[int]:
    """
    Return defender positions from which an attacker located
    at target_node can be tagged.

    A defender position x is valid only when:

        1. d_G(x, target_node) <= tagging_radius
        2. target_node is visible from x

    This implements the new rule:

        tagging range AND line of sight.

    Result is cached per (graph, tagging_radius,
    mobile_visibility, target_node); see _TAG_POSITIONS_CACHE
    above. Pure speed optimization; does not change the result.
    """

    target_node = int(target_node)
    tagging_radius = int(tagging_radius)

    per_graph_cache = _TAG_POSITIONS_CACHE.get(graph)
    if per_graph_cache is None:
        per_graph_cache = {}
        _TAG_POSITIONS_CACHE[graph] = per_graph_cache

    cache_key = (
        target_node,
        tagging_radius,
        id(mobile_visibility),
    )

    if cache_key not in per_graph_cache:
        nearby_positions = nodes_within_hops(
            graph=graph,
            center=target_node,
            radius=tagging_radius,
        )

        per_graph_cache[cache_key] = {
            int(defender_position)
            for defender_position in nearby_positions
            if can_see(
                mobile_visibility,
                defender_position,
                target_node,
            )
        }

    return per_graph_cache[cache_key]

# ==========================================================
# Helper 8: earliest defender arrival to a valid tag position
# ==========================================================

# earliest_defender_tag_time() depends only on graph (static),
# defender_positions (fixed for the whole tick -- all defenders
# move once per tick, before any strategy call runs), target_node,
# tagging_radius (static), mobile_visibility (static), and apsp
# (static). So within one tick, and often across many ticks
# where defenders occupy a recurring set of positions, the same
# query recurs heavily. Measured on a real 1v1 game: of ~1.01M
# calls, only 155 were for a distinct key (~6,530x average
# repetition). Cached per graph object, keyed on a hashable
# snapshot of defender_positions plus the other arguments. The
# return value is a plain tuple, so it is immutable by
# construction -- no caller can corrupt a cached entry.
_TAG_TIME_CACHE: "weakref.WeakKeyDictionary" = (
    weakref.WeakKeyDictionary()
)

def earliest_defender_tag_time(
    graph: nx.Graph,
    defender_positions: dict,
    target_node: int,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
) -> tuple[float, str | None, int | None]:
    """
    Compute the earliest time at which any defender can reach
    a position from which target_node can be tagged.

    Returns:
        (
            earliest_time,
            defender_name,
            tag_position,
        )

    If no defender can reach a valid LOS tag position, returns:

        (float("inf"), None, None)

    Cached per (graph, defender_positions snapshot, target_node,
    tagging_radius, mobile_visibility, apsp); see
    _TAG_TIME_CACHE above. Pure speed optimization -- delegates
    to _earliest_defender_tag_time_uncached() for the actual
    computation on a cache miss.
    """

    per_graph_cache = _TAG_TIME_CACHE.get(graph)

    if per_graph_cache is None:
        per_graph_cache = {}
        _TAG_TIME_CACHE[graph] = per_graph_cache

    positions_key = frozenset(
        (str(name), int(position))
        for name, position in defender_positions.items()
    )

    cache_key = (
        positions_key,
        int(target_node),
        int(tagging_radius),
        id(mobile_visibility),
        id(apsp),
    )

    if cache_key not in per_graph_cache:
        per_graph_cache[cache_key] = (
            _earliest_defender_tag_time_uncached(
                graph=graph,
                defender_positions=defender_positions,
                target_node=target_node,
                tagging_radius=tagging_radius,
                mobile_visibility=mobile_visibility,
                apsp=apsp,
            )
        )

    return per_graph_cache[cache_key]

def _earliest_defender_tag_time_uncached(
    graph: nx.Graph,
    defender_positions: dict,
    target_node: int,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
) -> tuple[float, str | None, int | None]:
    """
    Only called on a cache miss from earliest_defender_tag_time().
    """

    tag_positions = visible_tag_positions(
        graph=graph,
        target_node=target_node,
        tagging_radius=tagging_radius,
        mobile_visibility=mobile_visibility,
    )

    if not tag_positions:
        return float("inf"), None, None

    best_time = float("inf")
    best_defender = None
    best_tag_position = None

    for defender_name, defender_node in defender_positions.items():
        defender_node = int(defender_node)

        for tag_position in tag_positions:
            arrival_time = hop_distance(
                graph=graph,
                source=defender_node,
                target=tag_position,
                apsp=apsp,
            )

            if arrival_time < best_time:
                best_time = arrival_time
                best_defender = str(defender_name)
                best_tag_position = int(tag_position)

    return (
        best_time,
        best_defender,
        best_tag_position,
    )

# ==========================================================
# Helper 10: LOS-aware path-safety evaluation
# ==========================================================

def evaluate_path_safety(
    graph: nx.Graph,
    path: list[int],
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
    attacker_time_offset: int = 0,
) -> dict:
    """
    Evaluate the future nodes of an attacker movement path.

    For path[k]:

        attacker_time =
            attacker_time_offset + k

        defender_time =
            earliest time any defender can reach an LOS-valid
            tagging position for path[k].

    Safety requires:

        defender_time > attacker_time

    Equality is unsafe because tagging has priority.

    For a movement path, path[0] is the already occupied
    current node and is not used to reject the movement.

    For a one-node path, the node is evaluated at
    attacker_time_offset. Waiting should normally be checked
    through evaluate_node_safety_at_time(..., time=1).
    """

    if not path:
        return {
            "safe": False,
            "minimum_margin": float(
                "-inf"
            ),
            "unsafe_index": None,
            "unsafe_node": None,
            "attacker_time": None,
            "defender_time": None,
            "threatening_defender": None,
            "defender_tag_node": None,
            "node_results": [],
        }

    normalized_path = [
        int(node)
        for node in path
    ]

    attacker_time_offset = max(
        0,
        int(attacker_time_offset),
    )

    minimum_margin = float("inf")
    node_results = []
    first_unsafe_result = None

    nodes_to_check = list(
        enumerate(
            normalized_path
        )
    )

    # For an actual movement path, path[0] is the current
    # position. The first selected future position is path[1]
    # and is reached after one move.
    if len(normalized_path) > 1:
        nodes_to_check = (
            nodes_to_check[1:]
        )

    for (
        path_index,
        attacker_node,
    ) in nodes_to_check:

        attacker_time = float(
            attacker_time_offset
            + path_index
        )

        (
            defender_time,
            defender_name,
            defender_tag_node,
        ) = earliest_defender_tag_time(
            graph=graph,
            defender_positions=(
                defender_positions
            ),
            target_node=attacker_node,
            tagging_radius=tagging_radius,
            mobile_visibility=(
                mobile_visibility
            ),
            apsp=apsp,
        )

        defender_time = float(
            defender_time
        )

        margin = (
            defender_time
            - attacker_time
        )

        # Simultaneous arrival is unsafe.
        node_safe = margin > 1.0

        result = {
            "path_index": int(
                path_index
            ),
            "node": int(
                attacker_node
            ),
            "attacker_time": float(
                attacker_time
            ),
            "defender_time": (
                defender_time
            ),
            "margin": float(
                margin
            ),
            "safe": bool(
                node_safe
            ),
            "threatening_defender": (
                defender_name
            ),
            "defender_tag_node": (
                defender_tag_node
            ),
        }

        node_results.append(
            result
        )

        if margin < minimum_margin:
            minimum_margin = margin

        if (
            not node_safe
            and first_unsafe_result
            is None
        ):
            first_unsafe_result = (
                result
            )

    if first_unsafe_result is None:
        return {
            "safe": True,
            "minimum_margin": float(
                minimum_margin
            ),
            "unsafe_index": None,
            "unsafe_node": None,
            "attacker_time": None,
            "defender_time": None,
            "threatening_defender": None,
            "defender_tag_node": None,
            "node_results": node_results,
        }

    return {
        "safe": False,
        "minimum_margin": float(
            minimum_margin
        ),
        "unsafe_index": (
            first_unsafe_result[
                "path_index"
            ]
        ),
        "unsafe_node": (
            first_unsafe_result[
                "node"
            ]
        ),
        "attacker_time": (
            first_unsafe_result[
                "attacker_time"
            ]
        ),
        "defender_time": (
            first_unsafe_result[
                "defender_time"
            ]
        ),
        "threatening_defender": (
            first_unsafe_result[
                "threatening_defender"
            ]
        ),
        "defender_tag_node": (
            first_unsafe_result[
                "defender_tag_node"
            ]
        ),
        "node_results": node_results,
    }

# ==========================================================
# Helper 11: dynamic safe-prefix horizon
# ==========================================================

def compute_dynamic_horizon(
    path: list[int],
) -> int:
    """
    Return the number of future moves to inspect.

    The horizon is half of the remaining path length,
    rounded upward.

    For short paths, inspect the complete remaining path so
    the final target step is also checked.
    """

    if not path:
        return 0

    remaining_moves = max(
        0,
        len(path) - 1,
    )

    if remaining_moves == 0:
        return 0

    # Near the target, check the complete remaining route.
    if remaining_moves <= 4:
        return remaining_moves

    # Otherwise, check half of the remaining route,
    # rounded upward.
    return (remaining_moves + 1) // 2



# ==========================================================
# Helper 12: extract the dynamic path prefix
# ==========================================================

def get_path_prefix(
    path: list[int],
    horizon: int,
) -> list[int]:
    """
    Return the current node plus at most `horizon` future
    path nodes.

    Example:
        path = [10, 11, 12, 13, 14, 15]
        horizon = 3

        prefix = [10, 11, 12, 13]

    The prefix contains four nodes but represents three moves.
    """

    if not path:
        return []

    horizon = max(
        0,
        int(horizon),
    )

    return [
        int(node)
        for node in path[: horizon + 1]
    ]


# ==========================================================
# Helper 13: evaluate the dynamic safe prefix
# ==========================================================

def evaluate_dynamic_safe_prefix(
    graph: nx.Graph,
    full_path: list[int],
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
    attacker_time_offset: int = 0,
    minimum_horizon: int = 0,
) -> dict:
    """
    Evaluate the first half of the remaining planned path.

    The prefix length is computed dynamically from full_path.
    At the next game step, the strategy must recompute the
    path, horizon, and safety using updated defender positions.
    """

    horizon = compute_dynamic_horizon(
        path=full_path,
    )

    remaining_moves = max(
        0,
        len(full_path) - 1,
    )

    horizon = min(
        remaining_moves,
        max(
            int(horizon),
            max(
                0,
                int(minimum_horizon),
            ),
        ),
    )
    prefix = get_path_prefix(
        path=full_path,
        horizon=horizon,
    )

    if not prefix:
        return {
            "safe": False,
            "horizon": 0,
            "prefix": [],
            "prefix_moves": 0,
            "next_node": None,
            "minimum_margin": float("-inf"),
            "unsafe_index": None,
            "unsafe_node": None,
            "attacker_time": None,
            "defender_time": None,
            "threatening_defender": None,
            "defender_tag_node": None,
            "node_results": [],
        }

    safety_result = evaluate_path_safety(
        graph=graph,
        path=prefix,
        defender_positions=defender_positions,
        tagging_radius=tagging_radius,
        mobile_visibility=mobile_visibility,
        apsp=apsp,
        attacker_time_offset=(
            attacker_time_offset
        ),
    )

    next_node = (
        int(prefix[1])
        if len(prefix) > 1
        else int(prefix[0])
    )

    return {
        **safety_result,
        "horizon": horizon,
        "prefix": prefix,
        "attacker_time_offset": int(
            attacker_time_offset
        ),
        "prefix_moves": len(prefix) - 1,
        "next_node": next_node,
    }

# ==========================================================
# Helper 14: safety of one node at a future arrival time
# ==========================================================

def evaluate_node_safety_at_time(
    graph: nx.Graph,
    node: int,
    attacker_arrival_time: int,
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
) -> dict:
    """
    Evaluate whether the attacker can occupy `node` at the
    specified future arrival time without being taggable.

    Tagging requires both:
        1. defender within tagging_radius hops;
        2. defender has LOS to the attacker node.

    Safety requires more than one timestep of defender-arrival
    advantage:

    defender_tag_time - attacker_arrival_time > 1
    """

    node = int(node)
    attacker_arrival_time = int(attacker_arrival_time)

    (
        defender_time,
        defender_name,
        defender_tag_node,
    ) = earliest_defender_tag_time(
        graph=graph,
        defender_positions=defender_positions,
        target_node=node,
        tagging_radius=tagging_radius,
        mobile_visibility=mobile_visibility,
        apsp=apsp,
    )

    margin = (
        float(defender_time)
        - float(attacker_arrival_time)
    )

    return {
        "node": node,
        "attacker_arrival_time": attacker_arrival_time,
        "defender_time": float(defender_time),
        "margin": float(margin),
        "safe": margin > 1.0,
        "threatening_defender": defender_name,
        "defender_tag_node": defender_tag_node,
    }

# ==========================================================
# Select safest immediate repositioning action
# ==========================================================

def select_safest_reposition_action(
    graph: nx.Graph,
    current_node: int,
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    target_nodes=None,
    recent_nodes=None,
    forbidden_nodes=None,
    prefer_progress: bool = False,
    apsp=None,
    allow_emergency_stay: bool = True,
) -> dict:
    """
    Select the safest legal action for the next timestep.

    Normal actions are adjacent movements.

    Staying is considered only as an emergency when no adjacent
    movement is tag-safe and the current node remains tag-safe
    for the next timestep.

    Ranking priority:
        1. Prefer actions safe at the next timestep.
        2. Prefer larger defender-arrival margin.
        3. Prefer moving instead of staying when equally safe.
        4. Prefer a node closer to one of the target nodes.
        5. Use node ID as a deterministic tie-breaker.

    This is a fallback action only. It does not replace the
    normal known-real, exploration, or exit planners.
    """

    current_node = int(current_node)

    normalized_recent_nodes = {
        int(node)
        for node in (recent_nodes or [])
        if int(node) in graph
    }

    normalized_targets = {
        int(node)
        for node in (target_nodes or [])
        if int(node) in graph
    }
    normalized_forbidden_nodes = {
        int(node)
        for node in (
            forbidden_nodes
            or set()
        )
        if int(node) in graph
    }

    # The attacker already occupies the current node.
    normalized_forbidden_nodes.discard(
        current_node
    )
    if normalized_targets:
        current_target_distance = min(
            hop_distance(
                graph=graph,
                source=current_node,
                target=target_node,
                apsp=apsp,
            )
            for target_node in normalized_targets
        )
    else:
        current_target_distance = float("inf")
    
    legal_nodes = {
        int(node)
        for node in graph.neighbors(
            current_node
        )
        if int(node)
        not in normalized_forbidden_nodes
    }

    action_results = []

    for action_node in sorted(legal_nodes):
        safety_result = evaluate_node_safety_at_time(
            graph=graph,
            node=action_node,
            attacker_arrival_time=1,
            defender_positions=defender_positions,
            tagging_radius=tagging_radius,
            mobile_visibility=mobile_visibility,
            apsp=apsp,
        )

        if normalized_targets:
            target_distance = min(
                hop_distance(
                    graph=graph,
                    source=action_node,
                    target=target_node,
                    apsp=apsp,
                )
                for target_node in normalized_targets
            )
        else:
            target_distance = float("inf")

        action_results.append(
            {
                "node": action_node,
                "safe": bool(
                    safety_result["safe"]
                ),
                "margin": float(
                    safety_result["margin"]
                ),
                "target_distance": float(
                    target_distance
                ),
                "is_move": (
                    action_node != current_node
                ),
                "recently_visited": (
                    action_node in normalized_recent_nodes
                ),
                "safety_result": safety_result,
            }
        )

    
    safe_actions = [
        result
        for result in action_results
        if result["safe"]
    ]

    # ------------------------------------------------------
    # Normal fallback:
    # at least one safe legal action exists.
    # ------------------------------------------------------

    if safe_actions:
        if prefer_progress:
            # First consider only actions that strictly reduce
            # distance to a sensing boundary or other target.
            progress_actions = [
                result
                for result in safe_actions
                if (
                    result["target_distance"]
                    < current_target_distance
                )
            ]

            if progress_actions:
                progress_actions.sort(
                    key=lambda result: (
                        # First avoid repeating a failed fallback corridor.
                        int(
                            not result[
                                "recently_visited"
                            ]
                        ),

                        # Then maximize safety.
                        result["margin"],

                        # Then prefer target progress.
                        -result[
                            "target_distance"
                        ],

                        -result["node"],
                    ),
                    reverse=True,
                )

                selected = dict(
                    progress_actions[0]
                )

                selected[
                    "survival_mode"
                ] = False

                selected[
                    "all_actions_unsafe"
                ] = False

                selected[
                    "safe_action_count"
                ] = len(safe_actions)

                selected[
                    "decision_reason"
                ] = (
                    "SAFE_STRICT_PROGRESS_ACTION"
                )

                return selected

            # Staying is unsafe. Select a safe lateral action,
            # but strongly avoid recently visited nodes.
            safe_actions.sort(
                key=lambda result: (
                    int(
                        not result[
                            "recently_visited"
                        ]
                    ),
                    result["margin"],
                    -result[
                        "target_distance"
                    ],
                    -result["node"],
                ),
                reverse=True,
            )
        selected = dict(
            safe_actions[0]
        )

        selected[
            "survival_mode"
        ] = False

        selected[
            "all_actions_unsafe"
        ] = False

        selected[
            "safe_action_count"
        ] = len(safe_actions)

        selected[
            "decision_reason"
        ] = (
            "SAFE_PROGRESS_ACTION"
            if prefer_progress
            else "SAFE_SURVIVAL_ACTION"
        )

        return selected


    # ------------------------------------------------------
    # Emergency stay
    #
    # Staying is permitted only when:
    #   1. no adjacent moving action is tag-safe; and
    #   2. remaining at the current node is tag-safe for the
    #      next timestep.
    # ------------------------------------------------------

    stay_result = evaluate_node_safety_at_time(
        graph=graph,
        node=current_node,
        attacker_arrival_time=1,
        defender_positions=defender_positions,
        tagging_radius=tagging_radius,
        mobile_visibility=mobile_visibility,
        apsp=apsp,
    )

    if (
        allow_emergency_stay
        and stay_result["safe"]
    ):
        return {
            "node": current_node,
            "safe": True,
            "margin": float(
                stay_result["margin"]
            ),
            "target_distance": float(
                current_target_distance
            ),
            "is_move": False,
            "recently_visited": (
                current_node
                in normalized_recent_nodes
            ),
            "safety_result": stay_result,

            # No moving action was safe.
            "survival_mode": True,
            "all_actions_unsafe": True,
            "safe_action_count": 0,

            "decision_reason": (
                "SAFE_EMERGENCY_STAY"
            ),
        }
    # Every neighboring action violates the no-tag rule.
    # Do not silently execute a knowingly unsafe action.
    
    
    # ------------------------------------------------------
    # Unavoidable-danger movement
    #
    # No adjacent movement is certified safe, and staying is
    # also unsafe. Choose the adjacent action with the greatest
    # margin. This does not guarantee survival, but it avoids
    # freezing and preserves a chance that the defender does not
    # execute the worst-case response.
    # ------------------------------------------------------

    if action_results:
        action_results.sort(
            key=lambda result: (
                float(result["margin"]),
                int(
                    not result[
                        "recently_visited"
                    ]
                ),
                -float(
                    result["target_distance"]
                ),
                -int(result["node"]),
            ),
            reverse=True,
        )

        selected = dict(
            action_results[0]
        )

        selected["survival_mode"] = True
        selected["all_actions_unsafe"] = True
        selected["safe_action_count"] = 0

        selected["decision_reason"] = (
            "LEAST_UNSAFE_FORCED_MOVEMENT"
        )

        return selected
    # ------------------------------------------------------
# No permitted neighboring movement exists.
#
# Return a controlled stay rather than returning None.
# This may occur at a graph dead end or when every adjacent
# node is excluded by a hard forbidden-node constraint.
# ------------------------------------------------------

    return {
        "node": current_node,
        "safe": bool(
            stay_result["safe"]
        ),
        "margin": float(
            stay_result["margin"]
        ),
        "target_distance": float(
            current_target_distance
        ),
        "is_move": False,
        "recently_visited": (
            current_node
            in normalized_recent_nodes
        ),
        "safety_result": stay_result,
        "survival_mode": True,
        "all_actions_unsafe": True,
        "safe_action_count": 0,
        "decision_reason": (
            "GRAPH_DEAD_END_STAY"
        ),
}

# ==========================================================
# Helper 15: viability after the safe prefix
# ==========================================================

def evaluate_prefix_viability(
    graph: nx.Graph,
    prefix: list[int],
    defender_positions: dict,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
    attacker_time_offset: int = 0,
) -> dict:
    """
    Check whether the terminal node of a safe prefix has at
    least one safe moving action for the following timestep.

    Suppose the prefix contains H moves. The attacker reaches
    its terminal node at time H. Each neighboring continuation
    node would be reached at time H + 1.

    Staying is evaluated separately, but does not by itself
    prove that the attacker has a safe continuation route.
    """

    if not prefix:
        return {
            "viable": False,
            "terminal_node": None,
            "terminal_time": None,
            "continuation_time": None,
            "safe_successors": [],
            "safe_successor_count": 0,
            "best_successor": None,
            "best_successor_margin": float("-inf"),
            "stay_safe": False,
            "stay_result": None,
            "successor_results": [],
        }

    terminal_node = int(prefix[-1])
    attacker_time_offset = max(
        0,
        int(attacker_time_offset),
    )

    terminal_time = (
        attacker_time_offset
        + len(prefix)
        - 1
    )

    continuation_time = (
        terminal_time
        + 1
    )

    successor_results = []

    for successor in graph.neighbors(terminal_node):
        successor = int(successor)

        result = evaluate_node_safety_at_time(
            graph=graph,
            node=successor,
            attacker_arrival_time=continuation_time,
            defender_positions=defender_positions,
            tagging_radius=tagging_radius,
            mobile_visibility=mobile_visibility,
            apsp=apsp,
        )

        successor_results.append(result)

    safe_successor_results = [
        result
        for result in successor_results
        if result["safe"]
    ]

    safe_successor_results.sort(
        key=lambda result: (
            result["margin"],
            -result["node"],
        ),
        reverse=True,
    )

    safe_successors = [
        result["node"]
        for result in safe_successor_results
    ]

    if safe_successor_results:
        best_successor = safe_successor_results[0]["node"]
        best_successor_margin = safe_successor_results[0][
            "margin"
        ]
    else:
        best_successor = None
        best_successor_margin = float("-inf")

    # Staying is legal, but it is kept separate from moving
    # viability so a dead-end is not declared viable merely
    # because the attacker can wait for one timestep.
   

    return {
        "viable": len(safe_successors) >= 1,
        "terminal_node": terminal_node,
        "terminal_time": terminal_time,
        "continuation_time": continuation_time,

        "safe_successors": safe_successors,
        "safe_successor_count": len(safe_successors),

        "best_successor": best_successor,
        "best_successor_margin": float(
            best_successor_margin
        ),

        "stay_safe": False,
        "stay_result": None,
        "successor_results": successor_results,
    }


# ==========================================================
# Helper 14: best dynamic-prefix-safe capture plan
# ==========================================================

def find_best_dynamic_prefix_capture_plan(
    graph: nx.Graph,
    attacker_node: int,
    defender_positions: dict,
    flag_node: int,
    capture_radius: int,
    flag_visibility,
    tagging_radius: int,
    mobile_visibility,
    apsp=None,
    max_paths_per_capture_node: int = 6,
    max_extra_hops: int = 2,
    discouraged_capture_nodes=None,
) -> dict | None:
    """
    Search every capture-boundary node and select a plan whose
    first half is currently safe.

    The entire route is not certified using one frozen defender
    snapshot. The selected route must be recomputed at every
    timestep.
    """

    attacker_node = int(attacker_node)
    flag_node = int(flag_node)
    capture_radius = int(capture_radius)
    tagging_radius = int(tagging_radius)   
    discouraged_capture_nodes = {
        int(node)
        for node in (
            discouraged_capture_nodes
            or set()
        )
    }
    capture_boundary = (
        get_capture_boundary_nodes(
            graph=graph,
            flag_node=flag_node,
            capture_radius=capture_radius,
            flag_visibility=flag_visibility,
        )
    )
    if not capture_boundary:
        return None

    best_plan = None

    for capture_node in sorted(capture_boundary):
        capture_node = int(capture_node)
            # Defensive verification: a capture target must be
        # both within capture radius and able to see the flag.
        # A planned capture node must satisfy both capture
        # distance and flag visibility.
        capture_distance = hop_distance(
            graph=graph,
            source=capture_node,
            target=flag_node,
            apsp=apsp,
        )

        if capture_distance > capture_radius:
            continue

        if not can_see(
            flag_visibility,
            capture_node,
            flag_node,
        ):
            continue

        
        candidate_paths = bounded_alternative_paths(
            graph=graph,
            source=attacker_node,
            target=capture_node,
            max_paths=max_paths_per_capture_node,
            max_extra_hops=max_extra_hops,
        )

        if not candidate_paths:
            continue

        # Evaluate several short alternative routes to the
        # same capture node.
        for path_index, path in enumerate(candidate_paths):

                       # --------------------------------------------------
            # Full capture-route safety
            #
            # Capture is a terminal mission. Reject a route when
            # any currently predictable future capture-path node
            # is unsafe. The route is recomputed again at the next
            # timestep using updated defender positions.
            # --------------------------------------------------
            # Retain the dynamic prefix for short-horizon
            # viability and diagnostics.
            full_path_result = evaluate_path_safety(
                graph=graph,
                path=path,
                defender_positions=(
                    defender_positions
                ),
                tagging_radius=tagging_radius,
                mobile_visibility=(
                    mobile_visibility
                ),
                apsp=apsp,
                attacker_time_offset=0,
            )

            if not full_path_result["safe"]:
                continue
            prefix_result = evaluate_dynamic_safe_prefix(
                graph=graph,
                full_path=path,
                defender_positions=defender_positions,
                tagging_radius=tagging_radius,
                mobile_visibility=mobile_visibility,
                apsp=apsp,
                attacker_time_offset=0,
            )

            if not prefix_result["safe"]:
                continue

            viability_result = evaluate_prefix_viability(
                graph=graph,
                prefix=prefix_result["prefix"],
                defender_positions=defender_positions,
                tagging_radius=tagging_radius,
                mobile_visibility=mobile_visibility,
                apsp=apsp,
            )

            # Capture occurs immediately when the checked
            # prefix reaches the capture node. No safe action
            # after capture is required.
            prefix_reaches_capture = (
                int(
                    prefix_result[
                        "prefix"
                    ][-1]
                )
                == capture_node
            )

            if (
                not prefix_reaches_capture
                and not viability_result["viable"]
            ):
                continue

            attacker_time_to_target = float(
                len(path) - 1
            )

            (
                defender_time_to_target,
                defender_name,
                defender_tag_node,
            ) = earliest_defender_tag_time(
                graph=graph,
                defender_positions=defender_positions,
                target_node=capture_node,
                tagging_radius=tagging_radius,
                mobile_visibility=mobile_visibility,
                apsp=apsp,
            )

            final_advantage = (
                defender_time_to_target
                - attacker_time_to_target
            )
            # Capture is feasible only when the attacker arrives at
            # least two timesteps before the earliest defender can reach
            # an LOS-valid tagging position for the capture node.
            if final_advantage <= 1.0:
                continue

            plan = {
                "flag_node": flag_node,
                "capture_node": capture_node,
                
                "capture_node_discouraged": (
                    capture_node
                    in discouraged_capture_nodes
                ),
                "path": path,
                "path_index": int(path_index),
                "path_hops": int(
                    len(path) - 1
                ),
                "candidate_path_count": len(
                    candidate_paths
                ),

                "next_node": prefix_result[
                    "next_node"
                ],

                "horizon": prefix_result[
                    "horizon"
                ],
                "prefix": prefix_result[
                    "prefix"
                ],
                "prefix_moves": prefix_result[
                    "prefix_moves"
                ],

                "minimum_prefix_margin": float(
                    prefix_result[
                        "minimum_margin"
                    ]
                ),
                "minimum_full_path_margin": float(
                    full_path_result[
                        "minimum_margin"
                    ]
                ),

                "attacker_time_to_target": (
                    attacker_time_to_target
                ),

                "defender_time_to_target": float(
                    defender_time_to_target
                ),

                "defender_name": defender_name,
                "defender_tag_node": (
                    defender_tag_node
                ),

                "final_advantage": float(
                    final_advantage
                ),

                "prefix_safety": prefix_result,
                
                "viability": viability_result,

                "safe_successors": (
                    viability_result[
                        "safe_successors"
                    ]
                ),

                "safe_successor_count": (
                    viability_result[
                        "safe_successor_count"
                    ]
                ),

                "best_continuation_node": (
                    viability_result[
                        "best_successor"
                    ]
                ),

                "best_continuation_margin": (
                    viability_result[
                        "best_successor_margin"
                    ]
                ),

                "stay_safe_after_prefix": (
                    viability_result[
                        "stay_safe"
                    ]
                ),

                "prefix_reaches_capture": (
                    prefix_reaches_capture
                ),
            }

            if best_plan is None:
                best_plan = plan
                continue

            # Ranking priority:
            #
            # 1. Higher checked-prefix safety margin.
            # 2. More safe continuation actions.
            # 3. Stronger best continuation margin.
            # 4. Shorter complete route.
            # 5. Better final capture advantage.
            # 6. Prefer an earlier alternative-path index.
            # 7. Deterministic capture-node tie-break.
            plan_key = (
                int(
                    not plan[
                        "capture_node_discouraged"
                    ]
                ),

                # First maximize complete-route safety.
                plan[
                    "minimum_full_path_margin"
                ],

                # Then maximize final capture advantage.
                plan[
                    "final_advantage"
                ],

                # Among equally safe plans, capture sooner.
                -plan[
                    "attacker_time_to_target"
                ],

                -plan["path_index"],
                -plan["capture_node"],
            )

            best_key = (
                int(
                    not best_plan[
                        "capture_node_discouraged"
                    ]
                ),

                best_plan[
                    "minimum_full_path_margin"
                ],

                best_plan[
                    "final_advantage"
                ],

                -best_plan[
                    "attacker_time_to_target"
                ],

                -best_plan["path_index"],
                -best_plan["capture_node"],
            )
            if plan_key > best_key:
                best_plan = plan

    return best_plan

# ==========================================================
# Compute team-wide known-real capture feasibility
# ==========================================================

def compute_team_capture_plans(
    graph: nx.Graph,
    apsp,
    attacker_positions: dict,
    defender_positions: dict,
    known_real_flags,
    capture_radius: int,
    flag_visibility,
    tagging_radius: int,
    mobile_visibility,
) -> dict[str, dict | None]:
    """
    Compute the best currently feasible known-real capture
    plan for every active attacker.

    Every attacker executes this same deterministic function,
    so all attackers obtain the same team-level feasibility
    snapshot for the current timestep.
    """

    normalized_flags = sorted(
        int(flag)
        for flag in known_real_flags
        if int(flag) in graph
    )

    plans: dict[str, dict | None] = {}

    for attacker_name, raw_position in sorted(
        attacker_positions.items()
    ):
        try:
            attacker_node = int(
                raw_position
            )
        except (TypeError, ValueError):
            plans[str(attacker_name)] = None
            continue

        if attacker_node not in graph:
            plans[str(attacker_name)] = None
            continue

        attacker_plans = []

        for flag_node in normalized_flags:
            plan = (
                find_best_dynamic_prefix_capture_plan(
                    graph=graph,
                    attacker_node=attacker_node,
                    defender_positions=(
                        defender_positions
                    ),
                    flag_node=flag_node,
                    capture_radius=capture_radius,
                    flag_visibility=(
                        flag_visibility
                    ),
                    tagging_radius=tagging_radius,
                    mobile_visibility=(
                        mobile_visibility
                    ),
                    apsp=apsp,

                    # Team feasibility should not depend on
                    # individual stale assignments.
                    discouraged_capture_nodes=set(),

                    max_paths_per_capture_node=6,
                    max_extra_hops=2,
                )
            )

            if plan is not None:
                attacker_plans.append(
                    plan
                )

        if not attacker_plans:
            plans[str(attacker_name)] = None
            continue

        attacker_plans.sort(
            key=lambda plan: (
                # First maximize complete no-tag safety.
                float(
                    plan.get(
                        "minimum_full_path_margin",
                        float("-inf"),
                    )
                ),

                # Then maximize terminal capture advantage.
                float(
                    plan.get(
                        "final_advantage",
                        float("-inf"),
                    )
                ),

                # Among equally safe plans, capture sooner.
                -float(
                    plan.get(
                        "attacker_time_to_target",
                        float("inf"),
                    )
                ),

                -int(
                    plan.get(
                        "flag_node",
                        10**9,
                    )
                ),

                -int(
                    plan.get(
                        "capture_node",
                        10**9,
                    )
                ),
            ),
            reverse=True,
        )
        plans[str(attacker_name)] = (
            attacker_plans[0]
        )

    return plans

# ==========================================================
# Select one team pressure owner
# ==========================================================

def compute_team_pressure_selection(
    graph: nx.Graph,
    apsp,
    attacker_positions: dict,
    defender_positions: dict,
    known_real_flags,
    candidate_flags,
    capture_radius: int,
    tagging_radius: int,
    mobile_visibility,
    flag_sensing_cache: dict,
    stationary_region_cache: dict,
) -> dict | None:
    """
    Compute pressure feasibility for every active attacker and
    select exactly one pressure owner.

    This function must be called only when no attacker has a
    feasible known-real capture plan.
    """

    normalized_positions = {
        str(name): int(position)
        for name, position
        in attacker_positions.items()
        if position is not None
        and int(position) in graph
    }

    team_pressure_options = []

    for attacker_name, current_node in sorted(
        normalized_positions.items()
    ):
        current_stationary_union = (
            build_active_stationary_union_at_node(
                graph=graph,
                detected_node=current_node,
                candidate_flags=(
                    candidate_flags
                ),
                stationary_region_cache=(
                    stationary_region_cache
                ),
            )
        )

        # An exposed attacker is not eligible to start a new
        # pressure mission. It must exit first.
        if current_stationary_union:
            continue
        teammate_positions = [
            int(position)
            for teammate_name, position
            in normalized_positions.items()
            if teammate_name != attacker_name
        ]

        pressure_candidates = (
            build_pressure_node_candidates(
                graph=graph,
                apsp=apsp,
                current_node=current_node,
                known_real_flags=(
                    known_real_flags
                ),
                teammate_positions=(
                    teammate_positions
                ),
                candidate_flags=(
                    candidate_flags
                ),
                capture_radius=capture_radius,
                stationary_region_cache=(
                    stationary_region_cache
                ),
            )
        )

        pressure_plan = (
            find_safe_pressure_segment_plan(
                graph=graph,
                apsp=apsp,
                current_node=current_node,

                pressure_candidates=(
                    pressure_candidates
                ),

                defender_positions=(
                    defender_positions
                ),

                tagging_radius=tagging_radius,

                mobile_visibility=(
                    mobile_visibility
                ),

                candidate_flags=(
                    candidate_flags
                ),
                flag_sensing_cache=(
                    flag_sensing_cache
                ),
                stationary_region_cache=(
                    stationary_region_cache
                ),

                teammate_positions=(
                    teammate_positions
                ),

               
                preferred_exit_margin=2.0,
            )
        )

        if pressure_plan is None:
            continue

        team_pressure_options.append(
            {
                "pressure_agent": (
                    attacker_name
                ),
                "plan": pressure_plan,
            }
        )

    if not team_pressure_options:
        return None

    team_pressure_options.sort(
    key=lambda option: (
        # Primary criterion:
        # which attacker has the strongest guaranteed escape.
        float(
            option["plan"].get(
                "exit_margin",
                float("-inf"),
            )
        ),

        # Then compare the weakest point over approach and
        # escape.
        float(
            option["plan"].get(
                "mission_margin",
                float("-inf"),
            )
        ),

        # Prefer shorter escape paths.
        -len(
            option["plan"].get(
                "exit_path",
                [],
            )
        ),

        # Prefer less stationary exposure.
        -int(
            option["plan"].get(
                "detected_segment_moves",
                10**9,
            )
        ),

        # Then prefer shorter total missions.
        -len(
            option["plan"].get(
                "combined_path",
                [],
            )
        ),

        option[
            "pressure_agent"
        ],
    ),
    reverse=True,
)

    return team_pressure_options[0]

# ==========================================================
# Hidden strategic repositioning
# ==========================================================

def execute_hidden_reposition(
    state: dict,
    shared: dict,
    reason: str,
) -> str:
    """
    Reposition while currently hidden.

    This is not emergency retreat.

    The attacker moves safely toward locations that may improve
    future capture, pressure, or exploration feasibility.
    """

    graph = shared["graph"]

    current_node = int(
        shared["current_pos"]
    )

    # Hard exclusions: do not deliberately enter stationary
    # sensing merely for fallback repositioning.
    stationary_forbidden_nodes = (
        build_complete_stationary_union(
            graph=graph,
            stationary_region_cache=shared[
                "stationary_region_cache"
            ],
        )
    )

    # The current node is already occupied.
    stationary_forbidden_nodes.discard(
        current_node
    )

    # When real flags are known, preserve strategic proximity
    # to them. Otherwise use unchecked sensing boundaries.
    if shared["known_real_flags"]:
        target_nodes = {
            int(node)
            for node in shared[
                "known_real_flags"
            ]
            if int(node) in graph
        }
    else:
        target_nodes = (
            get_unchecked_sensing_targets(
                graph=graph,
                unchecked_flags=shared[
                    "unchecked_flags"
                ],
                flag_sensing_cache=shared[
                    "flag_sensing_cache"
                ],
            )
        )
    
    reposition = (
        select_safest_reposition_action(
            graph=graph,
            current_node=current_node,
            defender_positions=shared[
                "defenders"
            ],
            tagging_radius=shared[
                "tagging_radius"
            ],
            mobile_visibility=shared[
                "mobile_defender_visibility"
            ],
            target_nodes=target_nodes,
            recent_nodes=get_reposition_history(
                shared["cache"]
            ),
            forbidden_nodes=(
                stationary_forbidden_nodes
            ),
            prefer_progress=bool(
                target_nodes
            ),
            apsp=shared["apsp"],
            allow_emergency_stay=True,
        )
    )

    next_node = int(
        reposition["node"]
    )

    legal_neighbors = {
        int(node)
        for node in graph.neighbors(
            current_node
        )
    }
    controlled_stay = (
        next_node == current_node
        and reposition.get(
            "decision_reason"
        )
        in {
            "SAFE_EMERGENCY_STAY",
            "GRAPH_DEAD_END_STAY",
        }
    )

    if (
        not controlled_stay
        and next_node not in legal_neighbors
    ):
        next_node = current_node

    update_reposition_history(
        shared["cache"],
        current_node,
    )

    state["action"] = next_node

    return "HIDDEN_REPOSITION"

# ==========================================================
# Explore unchecked candidates or reposition
# ==========================================================

def execute_explore_or_reposition(
    state: dict,
    shared: dict,
    reason: str,
) -> str:
    """
    Final productive fallback.

    Priority:
        1. Explore an unchecked candidate.
        2. If exploration is infeasible, ExploreToSense
           performs its own safe repositioning.
        3. If no unchecked candidate remains, perform hidden
           strategic repositioning.

    This function is called only when the attacker is outside
    immediate stationary/mobile exposure.
    """

    # ------------------------------------------------------
    # Unchecked candidates remain.
    #
    # execute_explore_to_sense() already implements:
    #
    #     feasible sensing -> ExploreToSense
    #     infeasible sensing -> explore reposition
    # ------------------------------------------------------

    if shared["unchecked_flags"]:
        return execute_explore_to_sense(
            state=state,
            shared=shared,
        )

    # ------------------------------------------------------
    # No unchecked candidate remains.
    # Perform strategic hidden repositioning.
    # ------------------------------------------------------

    mission = get_attacker_mission(
        shared["cache"]
    )

    mission["mode"] = None
    mission["candidate"] = None
    mission["sensing_node"] = None
    mission["planned_path"] = []

    set_attacker_mission(
        shared["cache"],
        mission,
    )

    return execute_hidden_reposition(
        state=state,
        shared=shared,
        reason=reason,
    )

# ==========================================================
# Execute AttackKnownReal mode
# ==========================================================

def execute_attack_known_real(
    state: dict,
    shared: dict,
) -> str:
    """
    Compute and execute one step toward a known real flag.

    The route, dynamic horizon, safety, and viability are
    recomputed every timestep using current defender
    positions.

    Several attackers may attack the same known real flag.
    """

    graph = shared["graph"]
    apsp = shared["apsp"]

    current_node = int(
        shared["current_pos"]
    )

    defenders = shared["defenders"]
    
    attacker_positions = {
        str(name): int(position)
        for name, position
        in shared["teammates"].items()
        if position is not None
        and int(position) in graph
    }

    # Ensure this attacker is represented using the current
    # authoritative simulator position.
    attacker_positions[
        str(shared["agent_name"])
    ] = current_node
    # A changed defender configuration may make the previously
    # blocked approach feasible again.
    
    known_real_flags = sorted(
        int(flag_node)
        for flag_node in shared[
            "known_real_flags"
        ]
    )
    agent_ctrl = shared[
        "agent_ctrl"
    ]
    team_capture_plans = (
        compute_team_capture_plans(
            graph=graph,
            apsp=apsp,

            attacker_positions=(
                attacker_positions
            ),

            defender_positions=(
                defenders
            ),

            known_real_flags=(
                known_real_flags
            ),

            capture_radius=shared[
                "capture_radius"
            ],

            flag_visibility=shared[
                "flag_visibility"
            ],

            tagging_radius=shared[
                "tagging_radius"
            ],

            mobile_visibility=shared[
                "mobile_defender_visibility"
            ],
        )
    )

    capture_capable_agents = {
        str(attacker_name)
        for attacker_name, plan
        in team_capture_plans.items()
        if plan is not None
    }

    team_has_capture_plan = bool(
        capture_capable_agents
    )

    this_attacker_has_capture_plan = (
        str(shared["agent_name"])
        in capture_capable_agents
    )

    mission = (
        get_attacker_mission(
            shared["cache"]
        )
    )

    if not isinstance(
        mission,
        dict,
    ):
        mission = new_attacker_mission()

    team_pressure = (
        get_team_pressure_mission(
            agent_ctrl=agent_ctrl,
            active_teammates=shared[
                "teammates"
            ],
            current_time=shared[
                "time"
            ],
        )
    )

   

    own_team_pressure = (
        team_pressure is not None
        and str(
            team_pressure.get(
                "pressure_agent"
            )
        )
        == str(
            shared["agent_name"]
        )
    )
    
    update_known_real_assignments(
            agent_ctrl=shared[
                "agent_ctrl"
            ],
            agent_name=shared[
                "agent_name"
            ],
            known_real_flags=set(
                known_real_flags
            ),
            teammates=shared[
                "teammates"
            ],
            current_time=shared[
                "time"
            ],
        )
    
    
    # No known real flag remains.
    if not known_real_flags:
        
        release_known_real_assignment(
            agent_ctrl=shared[
                "agent_ctrl"
            ],
            agent_name=shared[
                "agent_name"
            ],
        )

        return execute_explore_to_sense(
            state=state,
            shared=shared,
        )
    
    feasible_plans = []

    team_selected_local_plan = (
        team_capture_plans.get(
            str(shared["agent_name"])
        )
    )

    if team_selected_local_plan is not None:
        feasible_plans.append(
            team_selected_local_plan
        )
            
    # ======================================================
    # No direct capture plan exists
    # ======================================================

    if not feasible_plans:
                # --------------------------------------------------
        # At least one teammate can capture now.
        #
        # This attacker has no local capture plan, so it must
        # explore rather than disturb the defender formation
        # with pressure.
        # --------------------------------------------------

        if (
            team_has_capture_plan
            and not this_attacker_has_capture_plan
        ):
            # If this attacker owns the active pressure
            # mission, it must preserve and execute its safe
            # escape while a teammate exploits the opened
            # capture path.
            if (
                own_team_pressure
                and mission.get("mode")
                == MODE_SAFE_PRESSURE
            ):
                return execute_safe_pressure(
                    state=state,
                    shared=shared,
                    mission=mission,
                    current_node=current_node,
                )

            # Non-pressure teammates that cannot capture may
            # continue unchecked exploration or reposition.
            release_known_real_assignment(
                agent_ctrl=agent_ctrl,
                agent_name=shared[
                    "agent_name"
                ],
            )

            return execute_explore_or_reposition(
                state=state,
                shared=shared,
                reason=(
                    "TEAMMATE CAPTURE ACTIVE"
                ),
            )
         # ==================================================
        # Nobody on the team has a capture plan.
        # ==================================================

        # A valid active pressure owner continues its mission.
        if (
            not team_has_capture_plan
            and mission.get("mode")
            == MODE_SAFE_PRESSURE
        ):
            owns_pressure_slot = (
                team_pressure is not None
                and str(
                    team_pressure.get(
                        "pressure_agent"
                    )
                )
                == str(
                    shared["agent_name"]
                )
            )

            if owns_pressure_slot:
                return execute_safe_pressure(
                    state=state,
                    shared=shared,
                    mission=mission,
                    current_node=current_node,
                )

            mission = (
                clear_pressure_mission_fields(
                    mission
                )
            )
            mission["mode"] = None

            set_attacker_mission(
                shared["cache"],
                mission,
            )

        # --------------------------------------------------
        # Compute one pressure owner for the whole team.
        # This runs only when no attacker has a capture plan.
        # --------------------------------------------------

        team_pressure_selection = (
            compute_team_pressure_selection(
                graph=graph,
                apsp=apsp,

                attacker_positions=(
                    attacker_positions
                ),

                defender_positions=(
                    defenders
                ),

                known_real_flags=(
                    known_real_flags
                ),

                candidate_flags=shared[
                    "candidate_flags"
                ],

                capture_radius=shared[
                    "capture_radius"
                ],

                tagging_radius=shared[
                    "tagging_radius"
                ],

                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                    flag_sensing_cache=shared[
                        "flag_sensing_cache"
                ],
                stationary_region_cache=shared[
                    "stationary_region_cache"
                ],
            )
        )

        # --------------------------------------------------
        # No team pressure plan exists:
        # explore, then reposition.
        # --------------------------------------------------

        if team_pressure_selection is None:
            clear_team_pressure_mission(
                agent_ctrl=agent_ctrl
            )

            return execute_explore_or_reposition(
                state=state,
                shared=shared,
                reason=(
                    "NO TEAM CAPTURE OR PRESSURE"
                ),
            )

        selected_pressure_agent = str(
            team_pressure_selection[
                "pressure_agent"
            ]
        )

        selected_pressure_plan = (
            team_pressure_selection[
                "plan"
            ]
        )

        # --------------------------------------------------
        # This attacker is not the selected pressure owner.
        # It explores unchecked candidates, otherwise
        # repositions.
        # --------------------------------------------------

        if (
            selected_pressure_agent
            != str(shared["agent_name"])
        ):
            return execute_explore_or_reposition(
                state=state,
                shared=shared,
                reason=(
                    "TEAM PRESSURE SUPPORT"
                ),
            )

        # --------------------------------------------------
        # This attacker is the selected pressure owner.
        # --------------------------------------------------

        safe_pressure_plan = (
            selected_pressure_plan
        )

        pressure_mission = (
            new_attacker_mission(
                mode=MODE_SAFE_PRESSURE
            )
        )

        pressure_mission.update(
            {
                "pressure_flag": int(
                    safe_pressure_plan[
                        "pressure_flag"
                    ]
                ),

                "pressure_node": int(
                    safe_pressure_plan[
                        "pressure_node"
                    ]
                ),

                "pressure_segment_endpoint": int(
                    safe_pressure_plan[
                        "pressure_segment_endpoint"
                    ]
                ),

                "pressure_approach_path": list(
                    safe_pressure_plan[
                        "approach_path"
                    ]
                ),

                "pressure_escape_path": list(
                    safe_pressure_plan[
                        "exit_path"
                    ]
                ),

                "pressure_start_time": int(
                    shared["time"]
                ),

                "stationary_union": set(
                    safe_pressure_plan[
                        "active_stationary_union"
                    ]
                ),
            }
        )

        set_attacker_mission(
            shared["cache"],
            pressure_mission,
        )

        set_team_pressure_mission(
            agent_ctrl=agent_ctrl,

            pressure_agent=shared[
                "agent_name"
            ],

            pressure_flag=(
                safe_pressure_plan[
                    "pressure_flag"
                ]
            ),

            pressure_node=(
                safe_pressure_plan[
                    "pressure_node"
                ]
            ),

            pressure_endpoint=(
                safe_pressure_plan[
                    "pressure_segment_endpoint"
                ]
            ),

            start_time=shared[
                "time"
            ],
        )

        next_node = int(
            safe_pressure_plan[
                "next_node"
            ]
        )
        pressure_flag_sensing_region = (
            get_flag_sensing_nodes(
                candidate_node=int(
                    safe_pressure_plan[
                        "pressure_flag"
                    ]
                ),
                flag_sensing_cache=shared[
                    "flag_sensing_cache"
                ],
            )
        )

        if (
            next_node
            in pressure_flag_sensing_region
        ):
            clear_attacker_mission(
                shared["cache"]
            )

            clear_team_pressure_mission(
                agent_ctrl=agent_ctrl,
                agent_name=shared[
                    "agent_name"
                ],
            )

            return execute_explore_or_reposition(
                state=state,
                shared=shared,
                reason=(
                    "PRESSURE FLAG-SENSING "
                    "ENTRY REJECTED"
                ),
            )

        legal_actions = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }
        

        if next_node not in legal_actions:
            clear_team_pressure_mission(
                agent_ctrl=agent_ctrl,
                agent_name=shared[
                    "agent_name"
                ],
            )

            clear_attacker_mission(
                shared["cache"]
            )

            return execute_explore_or_reposition(
                state=state,
                shared=shared,
                reason=(
                    "INVALID TEAM PRESSURE MOVE"
                ),
            )
       
        state["action"] = next_node

        return "SAFE_PRESSURE"
    
    # ======================================================
    # A direct capture plan exists
    # ======================================================

    feasible_plans.sort(
        key=lambda plan: (
        # No-tag safety of the complete capture route.
            float(
                plan.get(
                    "minimum_full_path_margin",
                    float("-inf"),
                )
            ),

        # Defender arrival advantage at capture.
            float(
                plan.get(
                    "final_advantage",
                    float("-inf"),
                )
            ),

        # Among equally safe paths, capture sooner.
            -float(
                plan.get(
                    "attacker_time_to_target",
                    float("inf"),
                )
            ),

            -int(
                plan.get(
                    "flag_node",
                    10**9,
                )
            ),
        ),
    reverse=True,
    )

    selected_plan = feasible_plans[0]
    if own_team_pressure:
        clear_team_pressure_mission(
            agent_ctrl=agent_ctrl,
            agent_name=shared[
                "agent_name"
            ],
        )
    capture_mission = {
        "mode": MODE_ATTACK_KNOWN_REAL,

        "candidate": None,
        "sensing_node": None,

        "real_flag": int(
            selected_plan["flag_node"]
        ),

        "capture_node": int(
            selected_plan["capture_node"]
        ),

        "capture_path": list(
            selected_plan["path"]
        ),

        "certified_prefix": list(
            selected_plan["prefix"]
        ),

        "exit_node": None,
        "exit_path": [],
        "stationary_union": set(),

    }
        
    set_attacker_mission(
        shared["cache"],
        capture_mission,
    )
    clear_reposition_history(
        shared["cache"]
    )
    set_known_real_assignment(
        agent_ctrl=shared["agent_ctrl"],
        agent_name=shared["agent_name"],
        flag_node=selected_plan["flag_node"],
        capture_node=selected_plan[
            "capture_node"
        ],
        current_time=shared["time"],
    )
    next_node = int(
        selected_plan["next_node"]
    )
        
    legal_actions = {
        int(node)
        for node in graph.neighbors(
            current_node
        )
    }
    if (
        next_node not in legal_actions
        or next_node == current_node
    ):
        clear_attacker_mission(
            shared["cache"]
        )

        release_known_real_assignment(
            agent_ctrl=shared[
                "agent_ctrl"
            ],
            agent_name=shared[
                "agent_name"
            ],
        )

        return execute_explore_or_reposition(
            state=state,
            shared=shared,
            reason=(
                "INVALID CAPTURE MOVE"
            ),
        )
    state["action"] = next_node
    return "CAPTURE_REAL"

# ==========================================================
# Execute ExploreToSense mode
# ==========================================================

def execute_explore_to_sense(
    state: dict,
    shared: dict,
) -> str:
    """
    Reserve an unchecked candidate, select a safe sensing
    node, and execute one approach step.

    Priority:

      1. Continue a still-valid committed sensing path.
      2. Replan safely for the reserved candidate.
      3. Select another feasible unchecked candidate.
      4. If no sensing mission is currently feasible:
           - exit immediately when already exposed;
           - otherwise reposition to a safe hidden staging
             node outside known-fake stationary regions.
      5. Never deliberately stay.

    When classification occurs:

      - real:
          transfer immediately to AttackKnownReal;

      - fake:
          try another currently feasible unchecked candidate;

      - fake with no feasible follow-up while exposed:
          exit the complete active stationary union;

      - fake with no feasible follow-up while hidden:
          reposition outside known-fake stationary regions.
    """

    graph = shared["graph"]
    apsp = shared["apsp"]

    current_node = int(
        shared["current_pos"]
    )

    agent_name = str(
        shared["agent_name"]
    )

    defenders = shared["defenders"]

    cache = shared["cache"]

    unchecked_flags = {
        int(node)
        for node in shared[
            "unchecked_flags"
        ]
        if int(node) in graph
    }

    known_fake_flags = {
        int(candidate)
        for candidate in shared.get(
            "known_fake_flags",
            set(),
        )
        if int(candidate) in graph
    }

    known_real_flags = {
        int(candidate)
        for candidate in shared.get(
            "known_real_flags",
            set(),
        )
        if int(candidate) in graph
    }
    existing_mission = get_attacker_mission(
        cache
    )

    mission_candidate = existing_mission.get(
        "candidate"
    )

    classified_mission_candidate = None

    if (
        existing_mission.get("mode")
        == MODE_EXPLORE_APPROACH
        and mission_candidate is not None
    ):
        mission_candidate = int(
            mission_candidate
        )

        if (
            mission_candidate in known_real_flags
            or mission_candidate in known_fake_flags
        ):
            classified_mission_candidate = (
                mission_candidate
            )
    # ======================================================
    # Local helper:
    # obtain the stationary region of one candidate.
    # ======================================================

    def candidate_stationary_region(
        candidate: int,
    ) -> set[int]:
        candidate = int(candidate)

        region_cache = shared[
            "stationary_region_cache"
        ]

        region = set()

        # Most versions of the policy use a dictionary cache.
        if isinstance(region_cache, dict):
            cached_region = region_cache.get(
                candidate,
                set(),
            )

            if isinstance(
                cached_region,
                dict,
            ):
                for possible_key in (
                    "nodes",
                    "region",
                    "stationary_region",
                    "visible_nodes",
                ):
                    if possible_key in cached_region:
                        cached_region = (
                            cached_region[
                                possible_key
                            ]
                        )
                        break

            if isinstance(
                cached_region,
                (set, list, tuple),
            ):
                region.update(
                    int(node)
                    for node in cached_region
                    if int(node) in graph
                )

        return region

    # ======================================================
    # Local helper:
    # complete union of all known-fake stationary regions.
    # ======================================================

    def build_fake_only_stationary_nodes(
    ) -> set[int]:
 
        fake_union = set()

        for candidate in known_fake_flags:
            fake_union.update(
                candidate_stationary_region(
                    candidate
                )
            )

        unresolved_or_real_union = set()

        for candidate in (
            unchecked_flags
            | known_real_flags
        ):
            unresolved_or_real_union.update(
                candidate_stationary_region(
                    candidate
                )
            )

        return (
            fake_union
            - unresolved_or_real_union
        )

    # ======================================================
    # Local helper:
    # current mobile-defender visibility.
    # ======================================================

    def outside_mobile_visibility(
        node: int,
    ) -> bool:
        node = int(node)

        return all(
            not can_see(
                shared[
                    "mobile_defender_visibility"
                ],
                int(defender_node),
                node,
            )
            for defender_node
            in defenders.values()
            if defender_node is not None
        )

    # ======================================================
    # Local helper:
    # execute a safe reposition movement when no sensing
    # mission is currently feasible.
    # ======================================================

    def execute_explore_reposition(
        reason: str,
        preferred_targets=None,
        additional_forbidden=None,
    ) -> str:
        fake_only_stationary_nodes = (
            build_fake_only_stationary_nodes()
        )

        recent_nodes = {
            int(node)
            for node in get_reposition_history(
                cache
            )
            if int(node) in graph
        }

        existing_mission = (
            get_attacker_mission(
                cache
            )
        )
                # --------------------------------------------------
        # Continue a persistent reposition route.
        # --------------------------------------------------

        if (
            existing_mission.get("mode")
            == MODE_EXPLORE_REPOSITION
        ):
            stored_path = [
                int(node)
                for node in existing_mission.get(
                    "reposition_path",
                    [],
                )
                if int(node) in graph
            ]

            matching_indices = [
                index
                for index, node in enumerate(
                    stored_path
                )
                if node == current_node
            ]

            if matching_indices:
                current_index = (
                    matching_indices[-1]
                )

                remaining_path = stored_path[
                    current_index:
                ]

                if len(remaining_path) >= 2:
                    path_result = (
                        evaluate_path_safety(
                            graph=graph,
                            path=remaining_path,
                            defender_positions=defenders,
                            tagging_radius=shared[
                                "tagging_radius"
                            ],
                            mobile_visibility=shared[
                                "mobile_defender_visibility"
                            ],
                            apsp=apsp,
                            attacker_time_offset=0,
                        )
                    )

                    next_node = int(
                        remaining_path[1]
                    )

                    legal_neighbors = {
                        int(node)
                        for node in graph.neighbors(
                            current_node
                        )
                    }

                    if (
                        path_result["safe"]
                        and float(
                            path_result.get(
                                "minimum_margin",
                                float("-inf"),
                            )
                        )
                        > 1.0
                        and next_node in legal_neighbors
                        and next_node != current_node
                    ):
                        update_reposition_history(
                            cache,
                            current_node,
                        )

                        state["action"] = next_node

                        return "EXPLORE_REPOSITION"
        
        # Never forbid all neighbors merely because they were
        # recently visited. Known-fake stationary nodes remain
        # hard forbidden, while history is only an anti-loop
        # preference.
        
        hard_forbidden = set(
            fake_only_stationary_nodes
        )

        if additional_forbidden:
            hard_forbidden.update(
                int(node)
                for node in additional_forbidden
                if int(node) in graph
            )

        

        # Safe staging targets are outside:
        #   - known-fake stationary regions;
        #   - current mobile-defender visibility.
                # --------------------------------------------------
        # Build a small set of meaningful remote staging
        # targets instead of treating almost every hidden
        # graph node as a target.
        # --------------------------------------------------

        unchecked_sensing_nodes = set()

        for candidate in unchecked_flags:
            unchecked_sensing_nodes.update(
                int(node)
                for node
                in get_flag_sensing_boundary_nodes(
                    graph=graph,
                    candidate_node=int(
                        candidate
                    ),
                    flag_sensing_cache=shared[
                        "flag_sensing_cache"
                    ],
                )
                if int(node) in graph
            )

        immediate_area = {
            current_node
        }

        immediate_area.update(
            int(node)
            for node in graph.neighbors(
                current_node
            )
        )

        safe_staging_candidates = []

        for raw_node in graph.nodes:
            node = int(raw_node)

            if node in immediate_area:
                continue

            if node in fake_only_stationary_nodes:
                continue

            if node in recent_nodes:
                continue

            if not outside_mobile_visibility(
                node
            ):
                continue

            if not unchecked_sensing_nodes:
                continue

            distance_from_current = (
                hop_distance(
                    graph=graph,
                    source=current_node,
                    target=node,
                    apsp=apsp,
                )
            )

            # Reposition away from the local bottleneck.
            if distance_from_current < 3:
                continue

            distance_to_sensing = min(
                hop_distance(
                    graph=graph,
                    source=node,
                    target=sensing_node,
                    apsp=apsp,
                )
                for sensing_node
                in unchecked_sensing_nodes
            )

            safe_staging_candidates.append(
                {
                    "node": node,
                    "distance_to_sensing": (
                        distance_to_sensing
                    ),
                    "distance_from_current": (
                        distance_from_current
                    ),
                }
            )

        safe_staging_candidates.sort(
            key=lambda item: (
                item[
                    "distance_to_sensing"
                ],
                -item[
                    "distance_from_current"
                ],
                item["node"],
            )
        )

        safe_staging_targets = {
            int(item["node"])
            for item
            in safe_staging_candidates[:12]
        }
        if preferred_targets:
            filtered_preferred = {
                int(node)
                for node in preferred_targets
                if (
                    int(node) in graph
                    and int(node)
                    not in fake_only_stationary_nodes
                    and outside_mobile_visibility(
                        int(node)
                    )
                )
            }
        else:
            filtered_preferred = set()

        target_nodes = (
            filtered_preferred
            if filtered_preferred
            else safe_staging_targets
        )
        
        # ==================================================
        # Select one complete reposition route.
        #
        # A staging target is useful only when:
        #
        #   1. the complete path to it is currently tag-safe;
        #   2. from that staging target, at least one unchecked
        #      candidate has a feasible sensing plan.
        #
        # This prevents selecting a node merely because it is
        # geometrically close to a sensing boundary.
        # ==================================================

        selected_reposition_plan = None

        for staging_target in sorted(
            target_nodes
        ):
            staging_target = int(
                staging_target
            )

            # ----------------------------------------------
            # Verify that repositioning to this target can
            # actually improve access to an unchecked flag.
            # ----------------------------------------------

            future_sensing_candidate = None
            future_sensing_plan = None

            for candidate in sorted(
                unchecked_flags
            ):
                candidate_plan = (
                    find_best_dynamic_prefix_sensing_plan(
                        graph=graph,
                        apsp=apsp,

                        attacker_node=(
                            staging_target
                        ),

                        defender_positions=(
                            defenders
                        ),

                        candidate_node=int(
                            candidate
                        ),

                        candidate_flags=shared[
                            "candidate_flags"
                        ],

                        tagging_radius=shared[
                            "tagging_radius"
                        ],

                        flag_sensing_cache=shared[
                            "flag_sensing_cache"
                        ],

                        stationary_region_cache=shared[
                            "stationary_region_cache"
                        ],

                        mobile_visibility=shared[
                            "mobile_defender_visibility"
                        ],

                        stationary_visibility=shared[
                            "stationary_visibility"
                        ],

                        max_paths_per_sensing_node=5,
                        max_extra_hops=2,

                        recent_approach_nodes=[],
                        preferred_next_node=None,
                        discouraged_next_nodes=[],
                    )
                )

                if candidate_plan is None:
                    continue

                if (
                    future_sensing_plan is None
                    or (
                        float(
                            candidate_plan[
                                "minimum_prefix_margin"
                            ]
                        ),
                        -float(
                            candidate_plan[
                                "arrival_time"
                            ]
                        ),
                    )
                    >
                    (
                        float(
                            future_sensing_plan[
                                "minimum_prefix_margin"
                            ]
                        ),
                        -float(
                            future_sensing_plan[
                                "arrival_time"
                            ]
                        ),
                    )
                ):
                    future_sensing_candidate = int(
                        candidate
                    )

                    future_sensing_plan = (
                        candidate_plan
                    )

            # This staging target does not create a feasible
            # sensing opportunity.
            if future_sensing_plan is None:
                continue

            # ----------------------------------------------
            # Find a complete safe route from the current
            # node to this useful staging target.
            # ----------------------------------------------

            reposition_paths = (
                bounded_alternative_paths(
                    graph=graph,
                    source=current_node,
                    target=staging_target,
                    max_paths=5,
                    max_extra_hops=3,
                )
            )

            for reposition_path in reposition_paths:
                reposition_path = [
                    int(node)
                    for node in reposition_path
                ]

                if (
                    len(reposition_path) < 2
                    or reposition_path[0]
                    != current_node
                ):
                    continue

                # Do not pass through fake-only stationary
                # regions or explicitly forbidden bottlenecks.
                if any(
                    int(node) in hard_forbidden
                    for node in reposition_path[1:]
                ):
                    continue

                reposition_safety = (
                    evaluate_path_safety(
                        graph=graph,
                        path=reposition_path,

                        defender_positions=(
                            defenders
                        ),

                        tagging_radius=shared[
                            "tagging_radius"
                        ],

                        mobile_visibility=shared[
                            "mobile_defender_visibility"
                        ],

                        apsp=apsp,
                        attacker_time_offset=0,
                    )
                )

                if not reposition_safety[
                    "safe"
                ]:
                    continue

                reposition_margin = float(
                    reposition_safety.get(
                        "minimum_margin",
                        float("-inf"),
                    )
                )

                if reposition_margin <= 1.0:
                    continue

                option = {
                    "target": staging_target,
                    "path": list(
                        reposition_path
                    ),

                    "reposition_margin": (
                        reposition_margin
                    ),

                    "future_candidate": int(
                        future_sensing_candidate
                    ),

                    "future_sensing_node": int(
                        future_sensing_plan[
                            "sensing_node"
                        ]
                    ),

                    "future_sensing_margin": float(
                        future_sensing_plan[
                            "minimum_prefix_margin"
                        ]
                    ),

                    "future_sensing_distance": float(
                        future_sensing_plan[
                            "arrival_time"
                        ]
                    ),
                }

                if (
                    selected_reposition_plan
                    is None
                ):
                    selected_reposition_plan = (
                        option
                    )
                    continue

                option_key = (
                    # First ensure safe repositioning.
                    option[
                        "reposition_margin"
                    ],

                    # Then prefer a staging target that
                    # produces a stronger sensing plan.
                    option[
                        "future_sensing_margin"
                    ],

                    # Then prefer shorter sensing access.
                    -option[
                        "future_sensing_distance"
                    ],

                    # Avoid unnecessarily long repositioning.
                    -len(
                        option["path"]
                    ),

                    -option["target"],
                )

                best_key = (
                    selected_reposition_plan[
                        "reposition_margin"
                    ],

                    selected_reposition_plan[
                        "future_sensing_margin"
                    ],

                    -selected_reposition_plan[
                        "future_sensing_distance"
                    ],

                    -len(
                        selected_reposition_plan[
                            "path"
                        ]
                    ),

                    -selected_reposition_plan[
                        "target"
                    ],
                )

                if option_key > best_key:
                    selected_reposition_plan = (
                        option
                    )

        # ==================================================
        # Store and start the selected reposition mission.
        # ==================================================

        if selected_reposition_plan is not None:
            reposition_path = list(
                selected_reposition_plan[
                    "path"
                ]
            )

            next_node = int(
                reposition_path[1]
            )

            legal_neighbors = {
                int(node)
                for node in graph.neighbors(
                    current_node
                )
            }

            if (
                next_node not in legal_neighbors
                or next_node == current_node
            ):
                selected_reposition_plan = None
            else:
                reposition_mission = (
                    new_attacker_mission(
                        mode=(
                            MODE_EXPLORE_REPOSITION
                        )
                    )
                )

                reposition_mission.update(
                    {
                        "candidate": int(
                            selected_reposition_plan[
                                "future_candidate"
                            ]
                        ),

                        "sensing_node": int(
                            selected_reposition_plan[
                                "future_sensing_node"
                            ]
                        ),

                        "reposition_target": int(
                            selected_reposition_plan[
                                "target"
                            ]
                        ),

                        "reposition_path": list(
                            reposition_path
                        ),
                    }
                )

                set_attacker_mission(
                    cache,
                    reposition_mission,
                )

                update_reposition_history(
                    cache,
                    current_node,
                )

                state["action"] = next_node

                return "EXPLORE_REPOSITION"
        
        # Clear stale candidate 25 / stale exit mission before
        # selecting the next staging movement.
        
        reposition = (
            select_safest_reposition_action(
                graph=graph,
                current_node=current_node,
                defender_positions=defenders,
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                target_nodes=target_nodes,

                # Recently visited nodes are preferences, not walls.
                recent_nodes=list(
                    recent_nodes
                ),

                # Only truly unsafe regions are absolute exclusions.
                forbidden_nodes=(
                    hard_forbidden
                ),

                prefer_progress=bool(
                    target_nodes
                ),
                apsp=apsp,
                allow_emergency_stay=True,
            )
        )
        next_node = int(
            reposition["node"]
        )

        legal_neighbors = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }

        emergency_stay = (
            next_node == current_node
            and reposition.get(
                "decision_reason"
            )
            == "SAFE_EMERGENCY_STAY"
        )

        if (
            not emergency_stay
            and next_node not in legal_neighbors
        ):
            controlled_stay = (
                next_node == current_node
                and reposition.get(
                    "decision_reason"
                )
                in {
                    "SAFE_EMERGENCY_STAY",
                    "GRAPH_DEAD_END_STAY",
                }
            )

            if (
                not controlled_stay
                and next_node not in legal_neighbors
            ):
                next_node = current_node

        if next_node in fake_only_stationary_nodes:
            emergency_reposition = (
                select_safest_reposition_action(
                    graph=graph,
                    current_node=current_node,
                    defender_positions=defenders,
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                    target_nodes=target_nodes,
                    recent_nodes=list(
                        recent_nodes
                    ),
                    forbidden_nodes=set(),
                    prefer_progress=bool(
                        target_nodes
                    ),
                    apsp=apsp,
                    allow_emergency_stay=True,
                )
            )

            next_node = int(
                emergency_reposition["node"]
            )

        update_reposition_history(
            cache,
            current_node,
        )

        update_reposition_history(
            cache,
            next_node,
        )

        state["action"] = next_node

        return "EXPLORE_REPOSITION"

    # ======================================================
    # No unchecked candidate remains
    # ======================================================

    if (
        not unchecked_flags
        and classified_mission_candidate is None
    ):
        clear_explore_approach_history(
            cache
        )

        clear_explore_progress_memory(
            cache
        )

        clear_attacker_mission(
            cache
        )

        if known_real_flags:
            return execute_attack_known_real(
                state=state,
                shared=shared,
            )

        return execute_explore_reposition(
            reason="NO_UNCHECKED_CANDIDATES",
        )

    # ======================================================
    # Existing reservation and mission
    # ======================================================

    reservations = (
        update_candidate_reservations(
            agent_ctrl=shared[
                "agent_ctrl"
            ],
            agent_name=agent_name,
            unchecked_flags=unchecked_flags,
            current_time=shared["time"],
            teammates=shared["teammates"],
        )
    )

    reserved_candidate = (
        get_owned_candidate_reservation(
            reservations=reservations,
            agent_name=agent_name,
        )
    )

    existing_mission = (
        get_attacker_mission(
            cache
        )
    )

    committed_plan = None

    same_reserved_mission = (
        reserved_candidate is not None
        and existing_mission.get(
            "mode"
        )
        == MODE_EXPLORE_APPROACH
        and existing_mission.get(
            "candidate"
        )
        is not None
        and int(
            existing_mission[
                "candidate"
            ]
        )
        == int(reserved_candidate)
        and existing_mission.get(
            "sensing_node"
        )
        is not None
    )

    if same_reserved_mission:
        stored_sensing_node = int(
            existing_mission[
                "sensing_node"
            ]
        )

        if current_node != stored_sensing_node:
            committed_plan = (
                evaluate_committed_explore_path(
                    graph=graph,
                    apsp=apsp,
                    current_node=current_node,
                    planned_path=(
                        existing_mission.get(
                            "planned_path",
                            [],
                        )
                    ),
                    defender_positions=defenders,
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                )
            )

    if committed_plan is not None:
        next_node = int(
            committed_plan[
                "next_node"
            ]
        )

        legal_neighbors = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }

        if (
            next_node in legal_neighbors
            and next_node != current_node
        ):
            # Never continue a committed path through a
            # stationary region already known fake.
            fake_only_stationary_nodes = (
                build_fake_only_stationary_nodes()
            )

            if (
                next_node
                not in fake_only_stationary_nodes
            ):
                update_explore_approach_history(
                    cache,
                    current_node,
                )

                state["action"] = next_node

                return "EXPLORE_TO_SENSE"
            

            

        # The committed route is invalid, unsafe, illegal, or
        # enters a fake-only stationary region. Fall through
        # and compute a replacement sensing plan.
        committed_plan = None

    # ======================================================
    # Replan for currently reserved candidate
    # ======================================================

    replacement_plan = None

    if reserved_candidate is not None:
        replacement_plan = (
            find_best_dynamic_prefix_sensing_plan(
                graph=graph,
                apsp=apsp,
                attacker_node=current_node,
                defender_positions=defenders,
                candidate_node=int(
                    reserved_candidate
                ),
                candidate_flags=shared[
                    "candidate_flags"
                ],
                tagging_radius=shared[
                    "tagging_radius"
                ],
                flag_sensing_cache=shared[
                    "flag_sensing_cache"
                ],
                stationary_region_cache=shared[
                    "stationary_region_cache"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                stationary_visibility=shared[
                    "stationary_visibility"
                ],
                max_paths_per_sensing_node=5,
                max_extra_hops=2,
                recent_approach_nodes=(
                    get_explore_approach_history(
                        cache
                    )
                ),
                preferred_next_node=None,
                discouraged_next_nodes=(
                    get_explore_progress_memory(
                        cache
                    )[
                        "discouraged_next_nodes"
                    ]
                ),
            )
        )

    current_progress = (
        get_explore_progress_memory(
            cache
        )
    )

    abandon_reserved_candidate = False
    target_candidate = None
    sensing_plan = None

    if reserved_candidate is not None:
        abandon_reserved_candidate = (
            current_progress[
                "steps_without_progress"
            ]
            >= MAX_EXPLORE_STAGNANT_STEPS
        )

    # ------------------------------------------------------
    # The stored ExploreToSense candidate was classified
    # during the current sensor update.
    #
    # Preserve it so the real/fake branch below finishes the
    # mission that caused the current exposure.
    # ------------------------------------------------------

    if classified_mission_candidate is not None:
        target_candidate = int(
            classified_mission_candidate
        )

        sensing_plan = {
            "already_at_sensing_node": True,
        }

    # ------------------------------------------------------
    # Continue safely toward the currently reserved
    # unchecked candidate.
    # ------------------------------------------------------

    elif (
        replacement_plan is not None
        and not abandon_reserved_candidate
    ):
        target_candidate = int(
            reserved_candidate
        )

        sensing_plan = replacement_plan

    # ------------------------------------------------------
    # The reserved candidate is infeasible or stagnant.
    # Release it and search for another unchecked candidate.
    # ------------------------------------------------------

    else:
        current_exposure = (
            build_active_stationary_union(
                candidate_flags=shared[
                    "candidate_flags"
                ],
                attacker_node=current_node,
                stationary_visibility=shared[
                    "stationary_visibility"
                ],
                stationary_region_cache=shared[
                    "stationary_region_cache"
                ],
            )
        )

        inside_stationary = bool(
            current_exposure[
                "inside_stationary_visibility"
            ]
        )

        inside_mobile = any(
            can_see(
                shared[
                    "mobile_defender_visibility"
                ],
                int(defender_node),
                current_node,
            )
            for defender_node
            in defenders.values()
            if defender_node is not None
        )

        # Exposed attackers must leave exposure before
        # selecting another candidate.
        if inside_stationary or inside_mobile:
            if reserved_candidate is not None:
                release_candidate_reservation(
                    agent_ctrl=shared[
                        "agent_ctrl"
                    ],
                    candidate_node=int(
                        reserved_candidate
                    ),
                    agent_name=agent_name,
                )

            clear_explore_approach_history(
                cache
            )

            clear_explore_progress_memory(
                cache
            )

            exit_mission = (
                new_attacker_mission(
                    mode=(
                        MODE_EXIT_STATIONARY_UNION
                    )
                )
            )

            exit_mission.update(
                {
                    "candidate": (
                        int(reserved_candidate)
                        if reserved_candidate
                        is not None
                        else None
                    ),
                    "sensing_node": (
                        current_node
                    ),
                    "exit_node": None,
                    "exit_path": [],
                    "stationary_union": set(
                        current_exposure[
                            "union_region"
                        ]
                    ),
                    "exit_reason": (
                        "EXPLORE_PLAN_INFEASIBLE"
                    ),
                }
            )

            set_attacker_mission(
                cache,
                exit_mission,
            )

            return execute_exit_stationary_union(
                state=state,
                shared=shared,
                mission=exit_mission,
            )

        # Hidden: release the old candidate and try another.
        if reserved_candidate is not None:
            release_candidate_reservation(
                agent_ctrl=shared[
                    "agent_ctrl"
                ],
                candidate_node=int(
                    reserved_candidate
                ),
                agent_name=agent_name,
            )

            clear_attacker_mission(
                cache
            )

            clear_explore_approach_history(
                cache
            )

            clear_explore_progress_memory(
                cache
            )

        selection_candidates = set(
            unchecked_flags
        )

        if (
            abandon_reserved_candidate
            and reserved_candidate is not None
        ):
            selection_candidates.discard(
                int(reserved_candidate)
            )

        selection = (
            select_feasible_explore_candidate(
                graph=graph,
                apsp=apsp,
                agent_ctrl=shared[
                    "agent_ctrl"
                ],
                agent_name=agent_name,
                current_node=current_node,
                unchecked_flags=(
                    selection_candidates
                ),
                current_time=shared[
                    "time"
                ],
                teammates=shared[
                    "teammates"
                ],
                defender_positions=(
                    defenders
                ),
                candidate_flags=shared[
                    "candidate_flags"
                ],
                tagging_radius=shared[
                    "tagging_radius"
                ],
                flag_sensing_cache=shared[
                    "flag_sensing_cache"
                ],
                stationary_region_cache=shared[
                    "stationary_region_cache"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                stationary_visibility=shared[
                    "stationary_visibility"
                ],
            )
        )

        if selection is not None:
            target_candidate = int(
                selection["candidate"]
            )

            sensing_plan = selection[
                "sensing_plan"
            ]

    # ======================================================
    # No currently feasible sensing mission
    # ======================================================

    if (
        target_candidate is None
        or sensing_plan is None
    ):
        failed_sensing_frontier_nodes = {
            unsafe_node
            for candidate in sorted(unchecked_flags)
            if (
                unsafe_node := find_first_unsafe_sensing_node(
                    graph=graph,
                    apsp=apsp,
                    attacker_node=current_node,
                    defender_positions=defenders,
                    candidate_node=candidate,
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    flag_sensing_cache=shared[
                        "flag_sensing_cache"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                )
            )
            is not None
        }

        current_exposure = (
            build_active_stationary_union(
                candidate_flags=shared[
                    "candidate_flags"
                ],
                attacker_node=current_node,
                stationary_visibility=shared[
                    "stationary_visibility"
                ],
                stationary_region_cache=shared[
                    "stationary_region_cache"
                ],
            )
        )

        inside_stationary = bool(
            current_exposure[
                "inside_stationary_visibility"
            ]
        )

        inside_mobile = any(
            can_see(
                shared[
                    "mobile_defender_visibility"
                ],
                int(defender_node),
                current_node,
            )
            for defender_node
            in defenders.values()
            if defender_node is not None
        )

        if inside_stationary or inside_mobile:
            exit_mission = (
                new_attacker_mission(
                    mode=MODE_EXIT_STATIONARY_UNION
                )
            )

            exit_mission.update(
                {
                    "candidate": None,
                    "sensing_node": current_node,
                    "exit_node": None,
                    "exit_path": [],
                    "stationary_union": set(
                        current_exposure[
                            "union_region"
                        ]
                    ),
                    "exit_reason": (
                        "NO_FEASIBLE_SENSING_MISSION"
                    ),
                }
            )

            set_attacker_mission(
                cache,
                exit_mission,
            )

            return execute_exit_stationary_union(
                state=state,
                shared=shared,
                mission=exit_mission,
            )

        

        # Sensing boundary targets are only preferences.
        # Known-fake stationary nodes are removed, and the
        # reposition helper may use other hidden staging nodes
        # when these targets cannot be approached safely.
        fake_only_stationary_nodes = (
            build_fake_only_stationary_nodes()
        )

        # Nodes that appeared as the first unsafe point of the
        # rejected sensing routes should temporarily be
        # avoided during fallback repositioning.
        

        # Also avoid immediately returning through the node
        # from which the current sensing attempt failed.
        failed_approach_nodes = set(
            get_explore_approach_history(
                cache
            )
        )
        for failed_node in (
            failed_sensing_frontier_nodes
            | failed_approach_nodes
        ):
            update_reposition_history(
                cache,
                failed_node,
            )
        temporary_forbidden = set(
            fake_only_stationary_nodes
        )
        update_reposition_history(
            cache,
            current_node,
        )
        return execute_explore_reposition(
            reason=(
                "NO_CURRENTLY_FEASIBLE_SENSING_MISSION"
            ),
          

            # Do not target the same sensing boundary that was
            # just rejected. Select a hidden staging node in a
            # different direction.
            preferred_targets=None,

            additional_forbidden=(
                temporary_forbidden
            ),
        )

    # ======================================================
    # Initialize or preserve progress memory
    # ======================================================

    explore_progress = (
        get_explore_progress_memory(
            cache
        )
    )

    if (
        explore_progress["candidate"]
        != target_candidate
    ):
        explore_progress = {
            "candidate": target_candidate,
            "sensing_node": None,
            "best_distance": float("inf"),
            "steps_without_progress": 0,
            "discouraged_next_nodes": [],
        }

        set_explore_progress_memory(
            cache,
            explore_progress,
        )

    # ======================================================
    # Candidate already visible at sensing boundary
    # ======================================================

    if sensing_plan[
        "already_at_sensing_node"
    ]:
        classified_fake_flags = {
            int(node)
            for node in shared[
                "known_fake_flags"
            ]
        }

        classified_real_flags = {
            int(node)
            for node in shared[
                "known_real_flags"
            ]
        }

        # --------------------------------------------------
        # Candidate is fake
        # --------------------------------------------------

        if (
            target_candidate
            in classified_fake_flags
        ):
            release_candidate_reservation(
                agent_ctrl=shared[
                    "agent_ctrl"
                ],
                candidate_node=target_candidate,
                agent_name=agent_name,
            )

            clear_explore_approach_history(
                cache
            )

            clear_explore_progress_memory(
                cache
            )

            clear_attacker_mission(
                cache
            )

            remaining_unchecked = (
                {
                    int(node)
                    for node in shared[
                        "candidate_flags"
                    ]
                }
                - classified_fake_flags
                - classified_real_flags
            )
            current_exposure = (
                build_active_stationary_union(
                    candidate_flags=shared[
                        "candidate_flags"
                    ],
                    attacker_node=current_node,
                    stationary_visibility=shared[
                        "stationary_visibility"
                    ],
                    stationary_region_cache=shared[
                        "stationary_region_cache"
                    ],
                )
            )

            inside_stationary = bool(
                current_exposure[
                    "inside_stationary_visibility"
                ]
            )

            inside_mobile = any(
                can_see(
                    shared[
                        "mobile_defender_visibility"
                    ],
                    int(defender_node),
                    current_node,
                )
                for defender_node in defenders.values()
                if defender_node is not None
            )
            if inside_stationary or inside_mobile:
                exit_mission = new_attacker_mission(
                    mode=MODE_EXIT_STATIONARY_UNION
                )

                exit_mission.update(
                    {
                        "candidate": target_candidate,
                        "sensing_node": current_node,
                        "exit_node": None,
                        "exit_path": [],
                        "stationary_union": set(
                            current_exposure[
                                "union_region"
                            ]
                        ),
                        "exit_reason": (
                            "FAKE_DISCOVERED_EXIT_FIRST"
                        ),
                    }
                )

                set_attacker_mission(
                    cache,
                    exit_mission,
                )

                return execute_exit_stationary_union(
                    state=state,
                    shared=shared,
                    mission=exit_mission,
                )
            followup = (
                select_feasible_explore_candidate(
                    graph=graph,
                    apsp=apsp,
                    agent_ctrl=shared[
                        "agent_ctrl"
                    ],
                    agent_name=agent_name,
                    current_node=current_node,
                    unchecked_flags=(
                        remaining_unchecked
                    ),
                    current_time=shared["time"],
                    teammates=shared[
                        "teammates"
                    ],
                    defender_positions=defenders,
                    candidate_flags=shared[
                        "candidate_flags"
                    ],
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    flag_sensing_cache=shared[
                        "flag_sensing_cache"
                    ],
                    stationary_region_cache=shared[
                        "stationary_region_cache"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                    stationary_visibility=shared[
                        "stationary_visibility"
                    ],
                )
            )

            if followup is not None:
                followup_candidate = int(
                    followup["candidate"]
                )

                followup_plan = followup[
                    "sensing_plan"
                ]

                followup_sensing_node = int(
                    followup_plan[
                        "sensing_node"
                    ]
                )

                followup_mission = {
                    "mode": MODE_EXPLORE_APPROACH,
                    "candidate": (
                        followup_candidate
                    ),
                    "sensing_node": (
                        followup_sensing_node
                    ),
                    "planned_path": list(
                        followup_plan["path"]
                    ),
                    "planned_next_node": int(
                        followup_plan[
                            "next_node"
                        ]
                    ),
                    "path_index": int(
                        followup_plan[
                            "path_index"
                        ]
                    ),
                    "exit_node": None,
                    "exit_path": [],
                    "stationary_union": set(
                        followup_plan[
                            "active_stationary_union"
                        ]
                    ),            
                    "real_flag": None,
                    "capture_node": None,
                    "capture_path": [],
                }

                set_attacker_mission(
                    cache,
                    followup_mission,
                )

                set_explore_progress_memory(
                    cache,
                    {
                        "candidate": (
                            followup_candidate
                        ),
                        "sensing_node": (
                            followup_sensing_node
                        ),
                        "best_distance": (
                            hop_distance(
                                graph=graph,
                                source=current_node,
                                target=(
                                    followup_sensing_node
                                ),
                                apsp=apsp,
                            )
                        ),
                        "steps_without_progress": 0,
                        "discouraged_next_nodes": [],
                    },
                )

                clear_explore_approach_history(
                    cache
                )

                clear_reposition_history(
                    cache
                )

                if followup_plan[
                    "already_at_sensing_node"
                ]:
                    updated_shared = dict(
                        shared
                    )

                    updated_shared[
                        "unchecked_flags"
                    ] = remaining_unchecked

                    updated_shared[
                        "candidate_reservations"
                    ] = followup[
                        "reservations"
                    ]

                    return execute_explore_to_sense(
                        state=state,
                        shared=updated_shared,
                    )

                followup_next_node = int(
                    followup_plan[
                        "next_node"
                    ]
                )

                legal_neighbors = {
                    int(node)
                    for node in graph.neighbors(
                        current_node
                    )
                }

                if (
                    followup_next_node
                    not in legal_neighbors
                    or followup_next_node
                    == current_node
                ):
                    return execute_explore_reposition(
                        reason=(
                            "INVALID_POST_FAKE_MOVE"
                        ),
                        preferred_targets=(
                            remaining_unchecked
                        ),
                    )

                update_explore_approach_history(
                    cache,
                    current_node,
                )

                state["action"] = (
                    followup_next_node
                )

                return "EXPLORE_TO_SENSE"

            current_exposure = (
                build_active_stationary_union(
                    candidate_flags=shared[
                        "candidate_flags"
                    ],
                    attacker_node=current_node,
                    stationary_visibility=shared[
                        "stationary_visibility"
                    ],
                    stationary_region_cache=shared[
                        "stationary_region_cache"
                    ],
                )
            )

            if current_exposure[
                "inside_stationary_visibility"
            ]:
                exit_mission = (
                    new_attacker_mission(
                        mode=(
                            MODE_EXIT_STATIONARY_UNION
                        )
                    )
                )

                exit_mission.update(
                    {
                        "candidate": (
                            target_candidate
                        ),
                        "sensing_node": (
                            current_node
                        ),
                        "exit_node": None,
                        "exit_path": [],
                        "stationary_union": set(
                            current_exposure[
                                "union_region"
                            ]
                        ),
                        "exit_reason": (
                            "FAKE_NO_FEASIBLE_FOLLOWUP"
                        ),
                    }
                )

                set_attacker_mission(
                    cache,
                    exit_mission,
                )

                return execute_exit_stationary_union(
                    state=state,
                    shared=shared,
                    mission=exit_mission,
                )

            if not remaining_unchecked:
                if known_real_flags:
                    return execute_attack_known_real(
                        state=state,
                        shared=shared,
                    )

                return execute_explore_reposition(
                    reason=(
                        "FAKE_CLASSIFIED_"
                        "NO_UNCHECKED_REMAIN"
                    ),
                )

            return execute_explore_reposition(
                reason=(
                    "FAKE_CLASSIFIED_"
                    "NO_FEASIBLE_FOLLOWUP"
                ),
                preferred_targets=(
                    remaining_unchecked
                ),
                additional_forbidden=(
                    build_fake_only_stationary_nodes()
                ),
            )

        # --------------------------------------------------
        # Candidate is real
        # --------------------------------------------------

        if target_candidate in classified_real_flags:
            release_candidate_reservation(
                agent_ctrl=shared["agent_ctrl"],
                candidate_node=target_candidate,
                agent_name=agent_name,
            )

            clear_explore_approach_history(
                cache
            )

            clear_explore_progress_memory(
                cache
            )

            # Test capture only for the newly discovered real flag.
            capture_plan = (
                find_best_dynamic_prefix_capture_plan(
                    graph=graph,
                    attacker_node=current_node,
                    defender_positions=defenders,
                    flag_node=target_candidate,
                    capture_radius=shared[
                        "capture_radius"
                    ],
                    flag_visibility=shared[
                        "flag_visibility"
                    ],
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                    apsp=apsp,
                )
            )

            # Safe capture exists: transfer to capture controller.
            if capture_plan is not None:
                clear_attacker_mission(
                    cache
                )

                return execute_attack_known_real(
                    state=state,
                    shared=shared,
                )

            # Real flag discovered, but capture is unsafe.
            # Do not start pressure while exposed—exit instead.
            current_exposure = (
                build_active_stationary_union(
                    candidate_flags=shared[
                        "candidate_flags"
                    ],
                    attacker_node=current_node,
                    stationary_visibility=shared[
                        "stationary_visibility"
                    ],
                    stationary_region_cache=shared[
                        "stationary_region_cache"
                    ],
                )
            )

            exit_mission = (
                new_attacker_mission(
                    mode=MODE_EXIT_STATIONARY_UNION
                )
            )

            exit_mission.update(
                {
                    "candidate": target_candidate,
                    "sensing_node": current_node,
                    "exit_node": None,
                    "exit_path": [],
                    "stationary_union": set(
                        current_exposure[
                            "union_region"
                        ]
                    ),
                    "exit_reason": (
                        "REAL_DISCOVERED_CAPTURE_INFEASIBLE"
                    ),
                }
            )

            set_attacker_mission(
                cache,
                exit_mission,
            )

            return execute_exit_stationary_union(
                state=state,
                shared=shared,
                mission=exit_mission,
            )

        clear_attacker_mission(
            cache
        )

        return execute_explore_reposition(
            reason=(
                "FLAG_CLASSIFICATION_INCONSISTENT"
            ),
        )

    # ======================================================
    # Continue toward selected sensing node
    # ======================================================

    next_node = int(
        sensing_plan["next_node"]
    )

    legal_neighbors = {
        int(node)
        for node in graph.neighbors(
            current_node
        )
    }

    if (
        next_node not in legal_neighbors
        or next_node == current_node
    ):
        clear_attacker_mission(
            cache
        )

        clear_explore_approach_history(
            cache
        )

        clear_explore_progress_memory(
            cache
        )

        return execute_explore_reposition(
            reason="INVALID_EXPLORE_MOVE",
        )

   

    selected_sensing_node = int(
        sensing_plan["sensing_node"]
    )

    current_distance_to_sensing = (
        hop_distance(
            graph=graph,
            source=current_node,
            target=selected_sensing_node,
            apsp=apsp,
        )
    )

    best_distance = float(
        explore_progress[
            "best_distance"
        ]
    )

    if (
        current_distance_to_sensing
        < best_distance
    ):
        explore_progress[
            "best_distance"
        ] = current_distance_to_sensing

        explore_progress[
            "steps_without_progress"
        ] = 0

    else:
        explore_progress[
            "steps_without_progress"
        ] += 1

    if (
        explore_progress[
            "steps_without_progress"
        ]
        >= 2
    ):
        discouraged = list(
            explore_progress[
                "discouraged_next_nodes"
            ]
        )

        for loop_node in (
            current_node,
            next_node,
        ):
            if loop_node not in discouraged:
                discouraged.append(
                    int(loop_node)
                )

        explore_progress[
            "discouraged_next_nodes"
        ] = discouraged[-8:]

    sensing_node = (
        selected_sensing_node
    )

    previous_sensing_node = (
        explore_progress.get(
            "sensing_node"
        )
    )

    if previous_sensing_node is None:
        explore_progress[
            "sensing_node"
        ] = sensing_node

        explore_progress[
            "best_distance"
        ] = hop_distance(
            graph=graph,
            source=current_node,
            target=sensing_node,
            apsp=apsp,
        )

        explore_progress[
            "steps_without_progress"
        ] = 0

    set_explore_progress_memory(
        cache,
        explore_progress,
    )

    clear_reposition_history(
        cache
    )

    mission = {
        "mode": MODE_EXPLORE_APPROACH,
        "candidate": target_candidate,
        "sensing_node": sensing_node,
        "planned_path": list(
            sensing_plan["path"]
        ),
        "planned_next_node": int(
            sensing_plan["next_node"]
        ),
        "path_index": int(
            sensing_plan["path_index"]
        ),
        "exit_node": None,
        "exit_path": [],
        "stationary_union": set(
            sensing_plan[
                "active_stationary_union"
            ]
        ),
    }

    set_attacker_mission(
        cache,
        mission,
    )

    update_explore_approach_history(
        cache,
        current_node,
    )

    state["action"] = next_node
    return "EXPLORE_TO_SENSE"

def execute_exit_stationary_union(
    state: dict,
    shared: dict,
    mission: dict,
) -> str:
    """
    Execute one safe step toward a node that is not currently
    visible to any stationary defender sensor.
    """

    graph = shared["graph"]
    apsp = shared["apsp"]

    current_node = int(
        shared["current_pos"]
    )
    def execute_one_step_exit_fallback() -> str:
    
        if stationary_union:

            exit_targets = (
                get_stationary_union_exit_nodes(
                    graph=graph,
                    stationary_union=(
                        stationary_union
                    ),
                )
            )
        else:
        # Mobile-only exposure.
            exit_targets = {
                int(node)
                for node in graph.nodes
                if all(
                    not can_see(
                        shared[
                            "mobile_defender_visibility"
                        ],
                        int(defender_node),
                        int(node),
                    )
                    for defender_node
                    in shared[
                        "defenders"
                    ].values()
                    if defender_node is not None
                )
            }

        reposition = (
            select_safest_reposition_action(
                graph=graph,
                current_node=current_node,
                defender_positions=shared[
                    "defenders"
                ],
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                target_nodes=exit_targets,
                recent_nodes=get_reposition_history(
                    shared["cache"]
                ),
                prefer_progress=True,
                apsp=apsp,
                allow_emergency_stay=False,
            )
        )

        next_node = int(
            reposition["node"]
        )

        update_reposition_history(
            shared["cache"],
            current_node,
        )

        state["action"] = next_node

        return "EXIT_STATIONARY_UNION"
    # ------------------------------------------------------
    # Determine which stationary sensors detect the attacker
    # at the current node.
    # ------------------------------------------------------

    current_exposure = (
        build_active_stationary_union(
            candidate_flags=shared[
                "candidate_flags"
            ],
            attacker_node=current_node,
            stationary_visibility=shared[
                "stationary_visibility"
            ],
            stationary_region_cache=shared[
                "stationary_region_cache"
            ],
        )
    )

    # ------------------------------------------------------
    # Exit is complete as soon as no stationary sensor
    # currently detects the attacker.
    # ------------------------------------------------------

    outside_stationary = not bool(
        current_exposure[
            "inside_stationary_visibility"
        ]
    )

    outside_mobile_visibility = all(
        not can_see(
            shared[
                "mobile_defender_visibility"
            ],
            int(defender_node),
            current_node,
        )
        for defender_node
        in shared["defenders"].values()
        if defender_node is not None
    )

    if (
        outside_stationary
        and outside_mobile_visibility
    ):
        clear_attacker_mission(
            shared["cache"]
        )

        clear_reposition_history(
            shared["cache"]
        )

        if shared["known_real_flags"]:
            return execute_attack_known_real(
                state=state,
                shared=shared,
            )

        if shared["unchecked_flags"]:
            return execute_explore_to_sense(
                state=state,
                shared=shared,
            )

        return execute_hidden_reposition(
            state=state,
            shared=shared,
            reason="EXIT_COMPLETE_NO_OBJECTIVE",
        )

    # ------------------------------------------------------
    # One detecting sensor produces one individual region.
    # Several detecting sensors produce their current union.
    # ------------------------------------------------------

    stationary_union = {
        int(node)
        for node in current_exposure[
            "union_region"
        ]
    }

    mission["stationary_union"] = set(
        stationary_union
    )

    mission["detecting_sensors"] = sorted(
        int(sensor_node)
        for sensor_node in current_exposure[
            "detecting_sensors"
        ]
    )

    set_attacker_mission(
        shared["cache"],
        mission,
    )
    

    # ------------------------------------------------------
    # Continue the previously selected exit path when it
    # remains valid for the current active sensor union.
    # ------------------------------------------------------

    
    # The previously stored path is no longer valid or safe.
    # Keep the exit mission, but clear the old route so a new
    # one can be selected below.
    mission["exit_node"] = None
    mission["exit_path"] = []

    set_attacker_mission(
        shared["cache"],
        mission,
    )

    # ------------------------------------------------------
    # Recompute a safe exit from the current node
    # ------------------------------------------------------
    exit_plan = find_pressure_exit_path(
        graph=graph,
        apsp=apsp,
        start_node=current_node,
        stationary_union=stationary_union,
        defender_positions=shared[
            "defenders"
        ],
        tagging_radius=shared[
            "tagging_radius"
        ],
        mobile_visibility=shared[
            "mobile_defender_visibility"
        ],
        attacker_time_offset=0,
    )

    if exit_plan is None:
        return execute_one_step_exit_fallback()
    # A valid exit plan is available again.
    clear_reposition_history(
        shared["cache"]
    )
    exit_path = [
        int(node)
        for node in exit_plan[
            "exit_path"
        ]
    ]

    if (
        len(exit_path) < 2
        or exit_path[0] != current_node
    ):
        mission["exit_node"] = None
        mission["exit_path"] = []

        set_attacker_mission(
            shared["cache"],
            mission,
        )

        return execute_one_step_exit_fallback()
    next_node = int(
        exit_path[1]
    )

    legal_actions = {
        int(node)
        for node in graph.neighbors(
            current_node
        )
    }

    if (
        next_node not in legal_actions
        or next_node == current_node
    ):
        mission["exit_node"] = None
        mission["exit_path"] = []

        set_attacker_mission(
            shared["cache"],
            mission,
        )

        return execute_one_step_exit_fallback()

    mission["exit_node"] = int(
        exit_plan["exit_node"]
    )

    mission["exit_path"] = list(
        exit_path
    )
    set_attacker_mission(
        shared["cache"],
        mission,
    )

    state["action"] = next_node

    return "EXIT_STATIONARY_UNION"

# ==========================================================
# Execute a staged safe-pressure mission
# ==========================================================

def execute_safe_pressure(
    state: dict,
    shared: dict,
    mission: dict,
    current_node: int,
) -> str:
    """
    Execute one step of a safe team-pressure mission.

    Policy:

    1. A pressure attacker may approach only the first node
       inside stationary sensing.

    2. Pressure may never enter the target flag-sensing
       region unless the main controller has selected a
       capture plan.

    3. Before every pressure-approach move, certify the
       complete remaining approach plus escape.

    4. A valid escape must:
         - remain tag-safe with margin > 1;
         - end outside the active stationary-sensor union;
         - end outside every current mobile-defender
           visibility region.

    5. If a teammate obtains a capture plan, the pressure
       attacker stops pressure advancement and exits.

    6. Staying is never selected.
    """

    graph = shared["graph"]
    apsp = shared["apsp"]
    defenders = shared["defenders"]
    agent_ctrl = shared["agent_ctrl"]

    agent_name = str(
        shared["agent_name"]
    )

    current_node = int(
        current_node
    )

    if not isinstance(
        mission,
        dict,
    ):
        mission = get_attacker_mission(
            shared["cache"]
        )

    # ------------------------------------------------------
    # Local helper: check whether one node is currently
    # outside all mobile-defender visibility.
    # ------------------------------------------------------

    def outside_mobile_visibility(
        node: int,
    ) -> bool:
        node = int(node)

        return all(
            not can_see(
                shared[
                    "mobile_defender_visibility"
                ],
                int(defender_node),
                node,
            )
            for defender_node
            in defenders.values()
            if defender_node is not None
        )

    # ------------------------------------------------------
    # Local helper: determine the active stationary union at
    # the attacker's current node.
    # ------------------------------------------------------

    def current_stationary_exposure() -> dict:
        return build_active_stationary_union(
            candidate_flags=shared[
                "candidate_flags"
            ],
            attacker_node=current_node,
            stationary_visibility=shared[
                "stationary_visibility"
            ],
            stationary_region_cache=shared[
                "stationary_region_cache"
            ],
        )

    # ------------------------------------------------------
    # Local helper: select a moving fallback.
    #
    # It never permits current_node as the final action.
    # ------------------------------------------------------

    def execute_moving_fallback(
        reason: str,
        target_nodes=None,
        forbidden_nodes=None,
    ) -> str:
        
        reposition = (
            select_safest_reposition_action(
                graph=graph,
                current_node=current_node,
                defender_positions=defenders,
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                target_nodes=(
                    target_nodes
                    or set()
                ),
                recent_nodes=(
                    get_reposition_history(
                        shared["cache"]
                    )
                ),
                forbidden_nodes=(
                    forbidden_nodes
                    or set()
                ),
                prefer_progress=bool(
                    target_nodes
                ),
                apsp=apsp,
                allow_emergency_stay=False,
            )
        )

        next_node = int(
            reposition["node"]
        )

        legal_neighbors = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }

        # The selector must not return stay. If the old
        # selector still includes current_node, override it.
        

        if (
            next_node != current_node
            and next_node not in legal_neighbors
        ):
            # Defensive recovery from an invalid selector result.
            next_node = current_node

        state["action"] = next_node

        return "SAFE_PRESSURE"

    # ------------------------------------------------------
    # Local helper: recompute a complete pressure escape from
    # the current node and execute its first movement.
    # ------------------------------------------------------

    def recompute_and_execute_escape(
        reason: str,
    ) -> str:
        exposure = (
            current_stationary_exposure()
        )

        active_union = {
            int(node)
            for node in exposure.get(
                "union_region",
                set(),
            )
            if int(node) in graph
        }

        refreshed_exit = (
            find_pressure_exit_path(
                graph=graph,
                apsp=apsp,
                start_node=current_node,
                stationary_union=active_union,
                defender_positions=defenders,
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                attacker_time_offset=0,
            )
        )

        if refreshed_exit is None:
            # No complete certified escape currently exists.
            # Still move; never remain exposed by staying.
            exit_targets = {
                int(node)
                for node in graph.nodes
                if (
                    int(node)
                    not in active_union
                    and outside_mobile_visibility(
                        int(node)
                    )
                )
            }

            return execute_moving_fallback(
                reason=(
                    f"{reason}:NO_COMPLETE_ESCAPE"
                ),
                target_nodes=exit_targets,
            )

        refreshed_path = [
            int(node)
            for node in refreshed_exit.get(
                "exit_path",
                [],
            )
        ]

        if (
            len(refreshed_path) < 2
            or refreshed_path[0]
            != current_node
        ):
            # The current node may already be fully outside
            # both sensing systems.
            outside_stationary = not bool(
                exposure[
                    "inside_stationary_visibility"
                ]
            )

            outside_mobile = (
                outside_mobile_visibility(
                    current_node
                )
            )

            if (
                outside_stationary
                and outside_mobile
            ):
                clear_team_pressure_mission(
                    agent_ctrl=agent_ctrl,
                    agent_name=agent_name,
                )

                clear_attacker_mission(
                    shared["cache"]
                )

                # Restart the priority controller immediately.
                return execute_attack_known_real(
                    state=state,
                    shared=shared,
                )

            return execute_moving_fallback(
                reason=(
                    f"{reason}:INVALID_ESCAPE_PATH"
                ),
            )

        escape_result = (
            evaluate_path_safety(
                graph=graph,
                path=refreshed_path,
                defender_positions=defenders,
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                apsp=apsp,
                attacker_time_offset=0,
            )
        )

        exit_node = int(
            refreshed_path[-1]
        )

        valid_terminal_exit = (
            exit_node not in active_union
            and outside_mobile_visibility(
                exit_node
            )
        )

        if (
            not escape_result["safe"]
            or float(
                escape_result.get(
                    "minimum_margin",
                    float("-inf"),
                )
            )
            < 2.0
            or not valid_terminal_exit
        ):
            return execute_moving_fallback(
                reason=(
                    f"{reason}:REFRESHED_ESCAPE_UNSAFE"
                ),
                target_nodes={
                    int(node)
                    for node in graph.nodes
                    if (
                        int(node)
                        not in active_union
                        and outside_mobile_visibility(
                            int(node)
                        )
                    )
                },
            )

        next_node = int(
            refreshed_path[1]
        )

        legal_neighbors = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }

        if (
            next_node == current_node
            or next_node
            not in legal_neighbors
        ):
            return execute_moving_fallback(
                reason=(
                    f"{reason}:ILLEGAL_ESCAPE_MOVE"
                ),
            )

        mission[
            "pressure_escape_path"
        ] = list(
            refreshed_path
        )

        mission[
            "stationary_union"
        ] = set(
            active_union
        )

        set_attacker_mission(
            shared["cache"],
            mission,
        )

        clear_reposition_history(
            shared["cache"]
        )

        state["action"] = next_node

        return "SAFE_PRESSURE"

    # ------------------------------------------------------
    # Normalize stored mission paths.
    # ------------------------------------------------------

    approach_path = [
        int(node)
        for node in mission.get(
            "pressure_approach_path",
            [],
        )
        if int(node) in graph
    ]

    escape_path = [
        int(node)
        for node in mission.get(
            "pressure_escape_path",
            [],
        )
        if int(node) in graph
    ]

    pressure_flag = mission.get(
        "pressure_flag"
    )

    if pressure_flag is None:
        return recompute_and_execute_escape(
            reason="MISSING_PRESSURE_FLAG"
        )

    pressure_flag = int(
        pressure_flag
    )

    pressure_flag_sensing_region = (
        get_flag_sensing_nodes(
            candidate_node=pressure_flag,
            flag_sensing_cache=shared[
                "flag_sensing_cache"
            ],
        )
    )

    # ------------------------------------------------------
    # If any teammate can capture now, pressure has achieved
    # its purpose. The pressure owner must exit rather than
    # continue advancing.
    # ------------------------------------------------------

    attacker_positions = {
        str(name): int(position)
        for name, position
        in shared["teammates"].items()
        if (
            position is not None
            and int(position) in graph
        )
    }

    attacker_positions[
        agent_name
    ] = current_node

    team_capture_plans = (
        compute_team_capture_plans(
            graph=graph,
            apsp=apsp,
            attacker_positions=(
                attacker_positions
            ),
            defender_positions=defenders,
            known_real_flags=shared[
                "known_real_flags"
            ],
            capture_radius=shared[
                "capture_radius"
            ],
            flag_visibility=shared[
                "flag_visibility"
            ],
            tagging_radius=shared[
                "tagging_radius"
            ],
            mobile_visibility=shared[
                "mobile_defender_visibility"
            ],
        )
    )

    teammate_capture_available = any(
        str(attacker_name) != agent_name
        and plan is not None
        for attacker_name, plan
        in team_capture_plans.items()
    )

    if teammate_capture_available:
        return recompute_and_execute_escape(
            reason="TEAMMATE_CAPTURE_AVAILABLE"
        )

    # ------------------------------------------------------
    # Continue pressure approach only while:
    #
    #   - the remaining approach is completely safe;
    #   - minimum margin is at least 2;
    #   - a complete safe exit remains available;
    #   - approach + exit is completely safe;
    #   - the next pressure move does not enter flag sensing.
    # ------------------------------------------------------

    approach_matches = [
        index
        for index, node
        in enumerate(approach_path)
        if node == current_node
    ]

    if approach_matches:
        approach_index = int(
            approach_matches[-1]
        )

        remaining_approach = (
            approach_path[
                approach_index:
            ]
        )

        if len(remaining_approach) >= 2:
            approach_result = (
                evaluate_path_safety(
                    graph=graph,
                    path=remaining_approach,
                    defender_positions=defenders,
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                    apsp=apsp,
                    attacker_time_offset=0,
                )
            )

            approach_margin = float(
                approach_result.get(
                    "minimum_margin",
                    float("-inf"),
                )
            )

            if (
                approach_result["safe"]
                and approach_margin >= 2.0
            ):
                segment_endpoint = int(
                    remaining_approach[-1]
                )

                active_union = {
                    int(node)
                    for node in mission.get(
                        "stationary_union",
                        set(),
                    )
                    if int(node) in graph
                }

                if not active_union:
                    active_union = (
                        build_active_stationary_union_at_node(
                            graph=graph,
                            detected_node=segment_endpoint,
                            candidate_flags=shared[
                                "candidate_flags"
                            ],
                            stationary_region_cache=shared[
                                "stationary_region_cache"
                            ],
                        )
                    )

                refreshed_exit = (
                    find_pressure_exit_path(
                        graph=graph,
                        apsp=apsp,
                        start_node=segment_endpoint,
                        stationary_union=(
                            active_union
                        ),
                        defender_positions=defenders,
                        tagging_radius=shared[
                            "tagging_radius"
                        ],
                        mobile_visibility=shared[
                            "mobile_defender_visibility"
                        ],
                        attacker_time_offset=(
                            len(
                                remaining_approach
                            )
                            - 1
                        ),
                    )
                )

                if refreshed_exit is not None:
                    refreshed_exit_path = [
                        int(node)
                        for node in refreshed_exit.get(
                            "exit_path",
                            [],
                        )
                    ]

                    combined_path = (
                        list(
                            remaining_approach
                        )
                        + list(
                            refreshed_exit_path[1:]
                        )
                    )

                    combined_result = (
                        evaluate_path_safety(
                            graph=graph,
                            path=combined_path,
                            defender_positions=defenders,
                            tagging_radius=shared[
                                "tagging_radius"
                            ],
                            mobile_visibility=shared[
                                "mobile_defender_visibility"
                            ],
                            apsp=apsp,
                            attacker_time_offset=0,
                        )
                    )

                    exit_margin = float(
                        refreshed_exit.get(
                            "minimum_margin",
                            float("-inf"),
                        )
                    )

                    combined_margin = float(
                        combined_result.get(
                            "minimum_margin",
                            float("-inf"),
                        )
                    )

                    mission_margin = min(
                        approach_margin,
                        exit_margin,
                        combined_margin,
                    )

                    valid_exit_terminal = (
                        bool(
                            refreshed_exit_path
                        )
                        and int(
                            refreshed_exit_path[-1]
                        )
                        not in active_union
                        and outside_mobile_visibility(
                            int(
                                refreshed_exit_path[
                                    -1
                                ]
                            )
                        )
                    )

                    next_node = int(
                        remaining_approach[1]
                    )

                    legal_neighbors = {
                        int(node)
                        for node in graph.neighbors(
                            current_node
                        )
                    }

                    pressure_move_valid = (
                        combined_result["safe"]
                        and mission_margin >= 2.0
                        and valid_exit_terminal
                        and next_node
                        not in (
                            pressure_flag_sensing_region
                        )
                        and next_node
                        in legal_neighbors
                        and next_node
                        != current_node
                    )

                    if pressure_move_valid:
                        mission[
                            "pressure_escape_path"
                        ] = list(
                            refreshed_exit_path
                        )

                        mission[
                            "stationary_union"
                        ] = set(
                            active_union
                        )

                        set_attacker_mission(
                            shared["cache"],
                            mission,
                        )

                        clear_reposition_history(
                            shared["cache"]
                        )

                        state["action"] = (
                            next_node
                        )

                        return "SAFE_PRESSURE"
            # Approach is no longer safe enough, or its safe
            # escape no longer exists. Exit immediately.
            return recompute_and_execute_escape(
                reason="PRESSURE_APPROACH_ABORT"
            )

    # ------------------------------------------------------
    # Pressure endpoint reached or attacker is no longer on
    # the stored approach. Follow the stored escape.
    # ------------------------------------------------------

    escape_matches = [
        index
        for index, node
        in enumerate(escape_path)
        if node == current_node
    ]

    if escape_matches:
        escape_index = int(
            escape_matches[-1]
        )

        remaining_escape = (
            escape_path[
                escape_index:
            ]
        )

        if len(remaining_escape) >= 2:
            escape_result = (
                evaluate_path_safety(
                    graph=graph,
                    path=remaining_escape,
                    defender_positions=defenders,
                    tagging_radius=shared[
                        "tagging_radius"
                    ],
                    mobile_visibility=shared[
                        "mobile_defender_visibility"
                    ],
                    apsp=apsp,
                    attacker_time_offset=0,
                )
            )

            exit_node = int(
                remaining_escape[-1]
            )

            active_union = {
                int(node)
                for node in mission.get(
                    "stationary_union",
                    set(),
                )
                if int(node) in graph
            }

            escape_margin = float(
                escape_result.get(
                    "minimum_margin",
                    float("-inf"),
                )
            )

            valid_exit_terminal = (
                exit_node not in active_union
                and outside_mobile_visibility(
                    exit_node
                )
            )

            next_node = int(
                remaining_escape[1]
            )

            legal_neighbors = {
                int(node)
                for node in graph.neighbors(
                    current_node
                )
            }

            if (
                escape_result["safe"]
                and escape_margin >= 2.0
                and valid_exit_terminal
                and next_node
                in legal_neighbors
                and next_node
                != current_node
            ):
                state["action"] = next_node

                return "SAFE_PRESSURE"

            return recompute_and_execute_escape(
                reason="STORED_ESCAPE_INVALID"
            )

        # Stored path ended. Pressure is complete only if the
        # attacker is outside both sensing systems.
        exposure = (
            current_stationary_exposure()
        )

        outside_stationary = not bool(
            exposure[
                "inside_stationary_visibility"
            ]
        )

        outside_mobile = (
            outside_mobile_visibility(
                current_node
            )
        )

        if (
            outside_stationary
            and outside_mobile
        ):
            clear_team_pressure_mission(
                agent_ctrl=agent_ctrl,
                agent_name=agent_name,
            )

            clear_attacker_mission(
                shared["cache"]
            )

            clear_reposition_history(
                shared["cache"]
            )

            # Do not spend a timestep staying after pressure.
            # Restart the full priority controller now.
            return execute_attack_known_real(
                state=state,
                shared=shared,
            )

        return recompute_and_execute_escape(
            reason="ESCAPE_ENDED_WHILE_EXPOSED"
        )

    # ------------------------------------------------------
    # Stored escape does not contain the current node.
    # Recompute it instead of staying or using generic retreat.
    # ------------------------------------------------------

    return recompute_and_execute_escape(
        reason="CURRENT_NODE_NOT_ON_STORED_ESCAPE"
    )

def strategy(
    state: dict,
) -> str:
    """
    Main attacker controller.

    Priority while hidden:

        1. Safe known-real capture.
        2. Safe team pressure.
        3. Safe unchecked-candidate exploration.
        4. Safe repositioning outside sensing.

    While exposed, continue only the mission that justified
    exposure: safe sensing, safe pressure, safe capture, or exit.
    Exposure without a valid mission triggers immediate exit.

    Staying is never deliberately selected.
    """

    shared = initialize_shared_map(
        state
    )

    graph = shared["graph"]
    apsp = shared["apsp"]

    current_node = int(
        shared["current_pos"]
    )

    agent_name = str(
        shared["agent_name"]
    )

    defenders = shared[
        "defenders"
    ]

    mission = get_attacker_mission(
        shared["cache"]
    )

    # ======================================================
    # Current stationary-sensor exposure
    # ======================================================

    stationary_exposure = (
        classify_current_stationary_exposure(
            shared
        )
    )

    inside_stationary = bool(
        stationary_exposure[
            "inside_stationary_visibility"
        ]
    )

    real_sensors = {
        int(node)
        for node in stationary_exposure[
            "real_sensors"
        ]
    }

    fake_sensors = {
        int(node)
        for node in stationary_exposure[
            "fake_sensors"
        ]
    }

    unchecked_sensors = {
        int(node)
        for node in stationary_exposure[
            "unchecked_sensors"
        ]
    }
    active_stationary_candidates = (
        real_sensors
        | fake_sensors
        | unchecked_sensors
    )

    active_stationary_count = len(
        active_stationary_candidates
    )

    single_stationary_region = (
        active_stationary_count == 1
    )

    overlapping_stationary_union = (
        active_stationary_count > 1
    )

    # ======================================================
    # Current mobile-defender visibility
    # ======================================================

    inside_mobile_visibility = any(
        can_see(
            shared[
                "mobile_defender_visibility"
            ],
            int(defender_node),
            current_node,
        )
        for defender_node
        in defenders.values()
        if defender_node is not None
    )

    currently_exposed = (
        inside_stationary
        or inside_mobile_visibility
    )

    # ======================================================
    # Compute this attacker's current capture feasibility
    #
    # This is needed before deciding whether an exposed
    # attacker may continue toward a real flag.
    # ======================================================

    own_capture_plan = None

    if shared["known_real_flags"]:
        attacker_positions = {
            str(name): int(position)
            for name, position
            in shared[
                "teammates"
            ].items()
            if (
                position is not None
                and int(position) in graph
            )
        }

        attacker_positions[
            agent_name
        ] = current_node

        team_capture_plans = (
            compute_team_capture_plans(
                graph=graph,
                apsp=apsp,
                attacker_positions=(
                    attacker_positions
                ),
                defender_positions=(
                    defenders
                ),
                known_real_flags=shared[
                    "known_real_flags"
                ],
                capture_radius=shared[
                    "capture_radius"
                ],
                flag_visibility=shared[
                    "flag_visibility"
                ],
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
            )
        )

        own_capture_plan = (
            team_capture_plans.get(
                agent_name
            )
        )

    # ======================================================
    # EXPOSED ATTACKER
    #
    # A safe capture may continue. Otherwise, the attacker
    # must leave sensing immediately.
    # ======================================================
    if currently_exposed:

        mission_mode = mission.get("mode")

        # Continue an already certified exit.
        if mission_mode == MODE_EXIT_STATIONARY_UNION:
            return execute_exit_stationary_union(
                state=state,
                shared=shared,
                mission=mission,
            )

        # Pressure exposure is intentional.
        # Complete only the stored pressure approach/escape.
        if mission_mode == MODE_SAFE_PRESSURE:
            return execute_safe_pressure(
                state=state,
                shared=shared,
                mission=mission,
                current_node=current_node,
            )

        # Continue an existing capture only while a safe capture
        # plan still exists. Otherwise fall through to exit.
        if mission_mode == MODE_ATTACK_KNOWN_REAL:
            if own_capture_plan is not None:
                return execute_attack_known_real(
                    state=state,
                    shared=shared,
                )

        # Continue sensing an unchecked candidate.
        # ExploreToSense will classify it and handle fake/real.
        if (
            mission_mode == MODE_EXPLORE_APPROACH
            and mission.get("candidate") is not None
        ):
            mission_candidate = int(
            mission["candidate"]
            )

            if (
                mission_candidate
                in {
                    int(node)
                    for node in shared[
                        "candidate_flags"
                    ]
                }
            ):
                return execute_explore_to_sense(
                    state=state,
                    shared=shared,
                )
        if inside_stationary:
            # ------------------------------------------------
            # Case 1:
            # At least one active candidate is already known
            # real.
            #
            # Safe capture was tested above. Reaching here
            # means this attacker currently has no safe
            # capture path, so it must exit.
            # ------------------------------------------------

            if real_sensors:
                exit_reason = (
                    "REAL_SENSOR_CAPTURE_INFEASIBLE"
                )

                exit_candidate = min(
                    real_sensors
                )

            # ------------------------------------------------
            # Case 2:
            # At least one active candidate remains unchecked.
            #
            # Safe exploration was tested above. Reaching here
            # means exploration did not continue or could not
            # produce a safe movement, so exit.
            #
            # This applies both to:
            #   - one single unchecked region;
            #   - an overlapping union containing unchecked
            #     candidates.
            # ------------------------------------------------

            elif unchecked_sensors:
                if single_stationary_region:
                    exit_reason = (
                        "SINGLE_UNCHECKED_REGION_"
                        "EXPLORATION_INFEASIBLE"
                    )
                else:
                    exit_reason = (
                        "OVERLAPPING_UNION_UNCHECKED_"
                        "EXPLORATION_INFEASIBLE"
                    )

                exit_candidate = min(
                    unchecked_sensors
                )

            # ------------------------------------------------
            # Case 3:
            # Exactly one stationary region is active and its
            # candidate is known fake.
            # ------------------------------------------------

            elif (
                single_stationary_region
                and fake_sensors
            ):
                exit_reason = (
                    "SINGLE_KNOWN_FAKE_REGION"
                )

                exit_candidate = next(
                    iter(fake_sensors)
                )

            # ------------------------------------------------
            # Case 4:
            # Multiple stationary regions overlap, and every
            # currently active candidate is already known fake.
            #
            # Only now may the entire active union be treated
            # as fake for this local exposure.
            # ------------------------------------------------

            elif (
                overlapping_stationary_union
                and fake_sensors
                and not real_sensors
                and not unchecked_sensors
            ):
                exit_reason = (
                    "ALL_ACTIVE_UNION_CANDIDATES_FAKE"
                )

                exit_candidate = min(
                    fake_sensors
                )

            else:
                exit_reason = (
                    "UNCLASSIFIED_STATIONARY_EXPOSURE"
                )

                exit_candidate = None

            exit_mission = (
                new_attacker_mission(
                    mode=(
                        MODE_EXIT_STATIONARY_UNION
                    )
                )
            )

            exit_mission.update(
                {
                    "candidate": (
                        exit_candidate
                    ),

                    "sensing_node": (
                        current_node
                    ),

                    "exit_node": None,
                    "exit_path": [],

                    "stationary_union": set(
                        stationary_exposure[
                            "union_region"
                        ]
                    ),

                    "exit_reason": (
                        exit_reason
                    ),
                }
            )

            set_attacker_mission(
                shared["cache"],
                exit_mission,
            )

            return execute_exit_stationary_union(
                state=state,
                shared=shared,
                mission=exit_mission,
            )

        # --------------------------------------------------
        # Mobile-only exposure:
        # move toward a node outside every current mobile
        # defender visibility region.
        # --------------------------------------------------

        mobile_hidden_targets = {
            int(node)
            for node in graph.nodes
            if all(
                not can_see(
                    shared[
                        "mobile_defender_visibility"
                    ],
                    int(defender_node),
                    int(node),
                )
                for defender_node
                in defenders.values()
                if defender_node is not None
            )
        }
        
        reposition = (
            select_safest_reposition_action(
                graph=graph,
                current_node=current_node,
                defender_positions=defenders,
                tagging_radius=shared[
                    "tagging_radius"
                ],
                mobile_visibility=shared[
                    "mobile_defender_visibility"
                ],
                target_nodes=(
                    mobile_hidden_targets
                ),
                recent_nodes=(
                    get_reposition_history(
                        shared["cache"]
                    )
                ),
                forbidden_nodes=set(),
                prefer_progress=True,
                apsp=apsp,
                allow_emergency_stay=False,
            )
        )

        next_node = int(
            reposition["node"]
        )

        legal_neighbors = {
            int(node)
            for node in graph.neighbors(
                current_node
            )
        }

        

        if (
            next_node != current_node
            and next_node not in legal_neighbors
        ):
            next_node = current_node
            update_reposition_history(
                shared["cache"],
                current_node,
            )

        state["action"] = next_node

        return "EXIT_MOBILE_VISIBILITY"

    # ======================================================
    # HIDDEN ATTACKER
    # ======================================================

    # ------------------------------------------------------
    # Known-real controller:
    #
    #   safe capture
    #   → safe team pressure
    #   → unchecked exploration
    #   → reposition
    # --------------------------------------------------

    if shared["known_real_flags"]:
        return execute_attack_known_real(
            state=state,
            shared=shared,
        )

    # ------------------------------------------------------
    # No real flag is known.
    # Explore unchecked candidate flags.
    # --------------------------------------------------

    if shared["unchecked_flags"]:
        return execute_explore_to_sense(
            state=state,
            shared=shared,
        )

    # ------------------------------------------------------
    # Nothing remains to capture or explore.
    # Reposition safely; do not stay.
    # --------------------------------------------------

    return execute_hidden_reposition(
        state=state,
        shared=shared,
        reason=(
            "NO KNOWN REAL OR UNCHECKED CANDIDATE"
        ),
    )

def map_strategy(agent_config: dict) -> dict:
    return {
        agent_name: strategy
        for agent_name in agent_config.keys()
    }