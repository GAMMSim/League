"""
League defender strategy -- finite-horizon 1v1 primitive with the epsilon-tremble tie-break.
Defaults (top of file): HORIZON 75, EPS 0.05, GAMMA 1.0, TIMEOUT_VALUE 0.0,
k 0.5, tag radius 1, capture radius 2 -- GAMMA / TIMEOUT_VALUE are chosen so
that V at t = 0 is (up to 1.0^75 ~ 1.0) the value of the old discounted game.
The solved tables are cached in POLICY_DIR as one .npz per (graph, flags, settings).
"""
import networkx as nx
import hashlib
import os
import pickle
import numpy as np
from typing import List, Tuple, Union
import time
import itertools
from scipy.optimize import linear_sum_assignment
from scipy.optimize import linprog

#######################################################################################
################################ PRIMITIVE SETTINGS ###################################
#######################################################################################

HORIZON = 75            # game length in steps
EPS = 0.05              # per-step tremble probability (see notes: ~0.02-0.075 for H = 80)
GAMMA = 1.00           # discount inside the primitive (1.0 = undiscounted)
TIMEOUT_VALUE = 0.0     # attacker value when the horizon is reached (0 = nothing scored)
PRIM_K = 0.5            # tag penalty for the attacker in the primitive
PRIM_TAG_RADIUS = 1
PRIM_CAPTURE_RADIUS = 2

# regret-matching search (repo name "RM-warm"): expected regret + warm-started regrets
RM_REGRET_MODE = "expected"   # "sampled" = the original League update
RM_WARM_START = True
RM_WARM_START_ITERS = 10
# delayed expansion: a child is expanded on its RM_EXPAND_THRESHOLD-th visit (before that it
# returns the parent's prior for that arm, which costs no leaf calls).  Used only when the
# search has more than RM_THRESHOLD_ABOVE_AGENTS agents in total (8 = more than 4v4).
RM_EXPAND_THRESHOLD = 2
RM_THRESHOLD_ABOVE_AGENTS = 8


def _sample_from_probs(p: np.ndarray) -> int:
    """Draw one index from the probability vector `p`.

    Drop-in replacement for ``np.random.choice(len(p), p=p)``.

    It runs the *same* inverse-CDF algorithm NumPy uses internally — cumsum,
    then searchsorted against a single uniform draw — but skips the per-call
    dtype validation and probability-sum checks that dominate np.random.choice's
    cost on the short vectors we sample here. 

    Consumes exactly one uniform from the global NumPy RNG, matching
    np.random.choice, so seeded runs remain comparable.
    """
    cdf   = np.cumsum(p)
    total = cdf[-1]
    if not total > 0.0:
        # Degenerate all-zero policy row: np.random.choice would raise here.
        # Fall back to uniform rather than crash a 2000-simulation search.
        return int(np.random.randint(len(p)))
    return int(np.searchsorted(cdf, np.random.random() * total, side="right"))

#######################################################################################
################################ TREE SEARCH HELPERS ###################################
#######################################################################################

att_policy_1v1_defender = None
def_policy_1v1_defender = None
V_1v1_defender = None
H_1v1_defender = None
mamcts_defender = None
last_time_defender = None


class MCTSNode:
    def __init__(self, state, depth, parent=None, action=None):
        self.state = state  # (attacker_dict, defender_dict)
        self.depth = depth  # Remaining lookahead depth
        self.parent = parent  # Parent MCTSNode
        self.action = action  # (att_joint_action, def_joint_action)
        self.children = []  # List of MCTSNode children
        self.value = None  # Final backed-up value


class MultiAgentMCTS:
    def __init__(self, graph, flag_nodes, candidate_flag_nodes, k=1.0, tag_radius=1, capture_radius=2, gamma=0.95,
                 sp_cache=None):
        self.graph = graph
        self.candidate_flag_nodes = set(candidate_flag_nodes)
        self.flag_nodes = set(flag_nodes)
        self.k = k
        self.gamma = gamma
        self.n_nodes = len(graph.nodes)
        self.n_workers = 4
        # sp_cache[a].get(b) = hops a -> b. Pass global_map's APSP (same distances, already
        # computed by the sensor) to skip recomputing all pairs here.
        self.sp_cache = sp_cache if sp_cache is not None else dict(nx.all_pairs_shortest_path_length(graph))

        self.tag_radius = int(tag_radius)
        self.capture_radius = int(capture_radius)

        # Pre-compute and cache neighbor information
        self.neighbors_cache = {}
        self._precompute_neighbors()

    def _precompute_neighbors(self):
        """Pre-compute all neighbor relationships to avoid repeated calculations"""
        for node in self.graph.nodes:
            sorted_neighbors = sorted(list(self.graph.neighbors(node)))
            sorted_neighbors.remove(node) if node in sorted_neighbors else None
            neighbors = sorted_neighbors + [node]
            self.neighbors_cache[node] = neighbors

    def get_neighbors(self, pos):
        return self.neighbors_cache[pos]


def _t_policy(t):
    """Time index into the policy tables (clamped to the solved range)."""
    return int(min(max(t, 0), H_1v1_defender - 1))


def _t_value(t):
    """Time index into V (V[H] is the timeout value)."""
    return int(min(max(t, 0), H_1v1_defender))


def att_action_defender(jointstate, t):
    return att_policy_1v1_defender[_t_policy(t)][jointstate]


def def_action_defender(jointstate, t):
    return def_policy_1v1_defender[_t_policy(t)][jointstate]


def rollout_policy_combined_better(state, n_nodes, neighbours_cache, sp_cache, real_flags, min_actions_a=1,
                                   min_actions_d=1, n_closest_defenders=3, t=0):
    attacker_dict, defender_dict = state
    attacker_names = sorted(attacker_dict.keys())
    defender_names = sorted(defender_dict.keys())
    n_attackers = len(attacker_names)
    n_defenders = len(defender_names)

    attacker_actions = [set() for _ in range(n_attackers)]
    defender_actions = [set() for _ in range(n_defenders)]

    for i in range(n_attackers):
        atk_pos = attacker_dict[attacker_names[i]]
        atk_neighbors = neighbours_cache[atk_pos]

        if n_defenders <= n_closest_defenders:
            closest_defenders_name = defender_names
        else:
            defender_distance = {defender_name: sp_cache[atk_pos].get(defender_pos, float('inf')) for
                                 defender_name, defender_pos in defender_dict.items()}
            sorted_defenders = sorted(defender_names, key=lambda d: defender_distance[d])
            closest_defenders_name = sorted_defenders[:n_closest_defenders]

        for j, def_name in enumerate(closest_defenders_name):
            def_pos = defender_dict[def_name]
            def_neighbors = neighbours_cache[def_pos]

            joint_state = def_pos * n_nodes + atk_pos

            atk_vector = att_action_defender(joint_state, t)
            def_vector = def_action_defender(joint_state, t)

            atk_sample = atk_neighbors[_sample_from_probs(atk_vector)]
            def_sample = def_neighbors[_sample_from_probs(def_vector)]

            attacker_actions[i].add(atk_sample)
            def_idx = defender_names.index(def_name)
            defender_actions[def_idx].add(def_sample)

    # Add shortest path action for sparse agents
    for i in range(n_attackers):
        if len(attacker_actions[i]) < min_actions_a:
            pos = attacker_dict[attacker_names[i]]
            neighbors = neighbours_cache[pos]
            candidates = list(set(neighbors) - attacker_actions[i])
            min_flag = min(real_flags, key=lambda f: sp_cache[pos].get(f, float('inf')))
            best_moves = []
            min_dist = float('inf')
            for n in candidates:
                d = sp_cache[n].get(min_flag, float('inf'))
                if d < min_dist:
                    min_dist = d
                    best_moves = [n]
            if best_moves:
                attacker_actions[i].add(best_moves[0])

    for j in range(n_defenders):
        if len(defender_actions[j]) < min_actions_d:
            pos = defender_dict[defender_names[j]]
            neighbors = neighbours_cache[pos]
            candidates = list(set(neighbors) - defender_actions[j])
            if candidates:
                # Step toward nearest attacker; fall back to nearest flag if no attackers
                if attacker_dict:
                    target = min(attacker_dict.values(), key=lambda a: sp_cache[pos].get(a, float('inf')))
                else:
                    target = min(real_flags, key=lambda f: sp_cache[pos].get(f, float('inf')))
                best = min(candidates, key=lambda n: sp_cache[n].get(target, float('inf')))
                defender_actions[j].add(best)

    att_joint_actions = list(itertools.product(*[list(a) for a in attacker_actions]))
    def_joint_actions = list(itertools.product(*[list(d) for d in defender_actions]))
    return attacker_names, defender_names, att_joint_actions, def_joint_actions


def leaf_value_estimate(state, n_nodes, for_attacker: bool, gamma=1.00, t=0):
    attacker_dict, defender_dict = state
    attacker_names = sorted(attacker_dict.keys())
    defender_names = sorted(defender_dict.keys())

    atk_positions = np.array([attacker_dict[name] for name in attacker_names])  # (A,)
    def_positions = np.array([defender_dict[name] for name in defender_names])  # (D,)

    D = len(def_positions)
    # joint_state_matrix[d, a] = def_pos[d] * n_nodes + atk_pos[a]
    joint_states = def_positions[:, None] * n_nodes + atk_positions[None, :]  # shape (D, A)
    value_matrix = V_1v1_defender[_t_value(t)][joint_states]  # shape (D, A)
    if for_attacker:
        row_indices, col_indices = linear_sum_assignment(value_matrix, maximize=False)
    else:
        row_indices, col_indices = linear_sum_assignment(value_matrix, maximize=True)
    total_value = np.sum(value_matrix[row_indices, col_indices])
    return total_value / D


def leaf_value_estimate_batch(att_pos: np.ndarray, def_pos: np.ndarray,
                              n_nodes: int, t: int = 0) -> np.ndarray:
    """
    Vectorized leaf value estimate over all (attacker_action, defender_action) pairs.

    att_pos : (A, Na)  -- A joint attacker actions, Na attacker positions each
    def_pos : (D, Nd)  -- D joint defender actions, Nd defender positions each
    t       : time index of the positions (steps elapsed) -> reads V[t]
    Returns : (A, D)   -- value[a, d] = optimal 1v1-assignment value / Nd
    """
    A, Na = att_pos.shape
    D, Nd = def_pos.shape

    joint_states = (def_pos[None, :, :, None].astype(np.int64) * n_nodes
                    + att_pos[:, None, None, :].astype(np.int64))  # (A, D, Nd, Na)

    value_cube = V_1v1_defender[_t_value(t)][joint_states]  # (A, D, Nd, Na)

    values = np.zeros((A, D))
    for a in range(A):
        for d in range(D):
            mat = value_cube[a, d]  # (Nd, Na) -- row=defender, col=attacker
            r_idx, c_idx = linear_sum_assignment(mat, maximize=False)
            values[a, d] = np.sum(mat[r_idx, c_idx]) / Nd

    return values


def filter_active_agents(attacker_dict, defender_dict, real_flag_nodes, candidate_flag_nodes, sp_cache, tag_radius=1,
                         capture_radius=2):
    surviving_att, surviving_def = {}, {}
    captured_attackers = set()
    capturing_defenders = set()
    flag_reached = set()
    used_defenders = set()
    candidate_flag_reached = set()
    for a_name, a_pos in attacker_dict.items():
        captured = False
        for d_name, d_pos in defender_dict.items():
            if d_name in used_defenders:
                continue
            dist_ad = sp_cache[a_pos].get(d_pos, float('inf'))
            if dist_ad <= tag_radius:
                captured = True
                capturing_defenders.add(d_name)
                captured_attackers.add(a_name)
                used_defenders.add(d_name)
                break
        if not captured:
            reached = any(sp_cache[a_pos].get(f, float('inf')) <= capture_radius for f in real_flag_nodes)
            if reached:
                flag_reached.add(a_name)
            else:
                surviving_att[a_name] = a_pos

            for f in candidate_flag_nodes:
                if sp_cache[a_pos].get(f, float('inf')) <= capture_radius:
                    candidate_flag_reached.add(a_name)

    for d_name, d_pos in defender_dict.items():
        if d_name not in capturing_defenders:
            surviving_def[d_name] = d_pos
    return surviving_att, surviving_def, captured_attackers, capturing_defenders, flag_reached, candidate_flag_reached


#######################################################################################
############################ LP + DENSE POLICY HELPERS ################################
#######################################################################################

def linprog_solve_fast(reward_matrix: np.ndarray,
                       row_priority: np.ndarray = None,
                       col_priority: np.ndarray = None,
                       precision: int = 4,
                       rng: np.random.Generator = None) -> Tuple[float, np.ndarray, np.ndarray]:
    """Zero-sum matrix game, row maximises: saddle fast path, else LP (same as the League file)."""
    if rng is None:
        rng = np.random.default_rng()

    Q = np.nan_to_num(np.round(reward_matrix, precision))
    m, n = Q.shape

    row_mins = Q.min(axis=1)
    v_low = row_mins.max()
    col_maxs = Q.max(axis=0)
    v_high = col_maxs.min()

    if v_low >= v_high:
        tied_rows = np.nonzero(row_mins == v_low)[0]
        tied_cols = np.nonzero(col_maxs == v_high)[0]
        if row_priority is not None and len(tied_rows) > 1:
            best = row_priority[tied_rows].max()
            tied_rows = tied_rows[row_priority[tied_rows] == best]
        if col_priority is not None and len(tied_cols) > 1:
            best = col_priority[tied_cols].max()
            tied_cols = tied_cols[col_priority[tied_cols] == best]
        policy_row = np.zeros(m)
        policy_row[tied_rows] = 1.0 / len(tied_rows)
        policy_col = np.zeros(n)
        policy_col[tied_cols] = 1.0 / len(tied_cols)
        return float(v_low), policy_row, policy_col

    M = -Q
    C = np.zeros(n + 1)
    C[-1] = -1.0
    A_ub = np.hstack([-M, np.ones((m, 1))])
    b_ub = np.zeros(m)
    A_eq = np.hstack([np.ones((1, n)), np.zeros((1, 1))])
    b_eq = np.ones(1)
    bounds = [(0.0, 1.0)] * n + [(None, None)]

    res = linprog(C, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

    if res is None or not res.success:
        print("WARNING: LP failed. Returning random policies. Status:", res)
        return 0.0, rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(n))

    policy_col = np.clip(np.asarray(res.x[:-1], dtype=float), 0.0, None)
    sum_col = policy_col.sum()
    policy_col = policy_col / sum_col if sum_col > 0 and np.isfinite(sum_col) else rng.dirichlet(np.ones(n))

    if not hasattr(res, "ineqlin") or res.ineqlin is None:
        policy_row = rng.dirichlet(np.ones(m))
    else:
        policy_row = np.clip(-np.asarray(res.ineqlin.marginals, dtype=float), 0.0, None)
        sum_row = policy_row.sum()
        policy_row = policy_row / sum_row if sum_row > 0 and np.isfinite(sum_row) else rng.dirichlet(np.ones(m))

    return float(res.fun), policy_row, policy_col


class _DenseSlice:
    """One time-step's policies; supports slice[s] -> (n_actions_s,) view."""
    __slots__ = ("_data", "_n_actions")

    def __init__(self, data, n_actions):
        self._data = data              # (n_states, max_actions)
        self._n_actions = n_actions    # (n_states,)

    def __getitem__(self, s):
        return self._data[s, : self._n_actions[s]]

    def __len__(self):
        return self._data.shape[0]


class DensePolicy:
    """policy[t][s] (3-D data) or policy[s] (2-D data), backed by one dense array."""
    __slots__ = ("_data", "_n_actions")

    def __init__(self, data, n_actions):
        self._data = np.asarray(data)
        self._n_actions = np.asarray(n_actions)

    def __getitem__(self, t):
        if self._data.ndim == 3:       # (H+1, n_states, max_actions)
            return _DenseSlice(self._data[t], self._n_actions)
        else:                          # (n_states, max_actions)
            return self._data[t, : self._n_actions[t]]

    def __len__(self):
        return self._data.shape[0]


#######################################################################################
###################### FINITE-HORIZON 1v1 SOLVER (EPSILON TIE-BREAK) ##################
#######################################################################################

_TIE_Q = 1e-9     # Q is rounded to 1e-4 (as linprog_solve_fast), so value ties are exact
_TIE_S = 1e-7


def _primitive_tables(graph, flags, tag_radius, capture_radius, k):
    """Transition / reward tables of the 1v1 primitive, TADGamePrimitives encoding:
    state s = d * n + a (d defender node, a attacker node), absorbing state TS = n*n,
    actions of node v = sorted neighbours + [v].  Tagging is checked before capture."""
    n = graph.number_of_nodes()
    assert set(graph.nodes()) == set(range(n)), "graph nodes must be 0..n-1 (as TADGamePrimitives)"
    lists = []
    for v in range(n):
        nb = sorted(u for u in graph.neighbors(v) if u != v)
        lists.append(nb + [v])
    A = max(len(l) for l in lists)
    act = np.full((n, A), -1, dtype=np.int64)
    nact = np.zeros(n, dtype=np.int64)
    for v, l in enumerate(lists):
        act[v, :len(l)] = l
        nact[v] = len(l)
    dist = np.full((n, n), np.inf)
    for src, dmap in nx.all_pairs_shortest_path_length(graph):
        for dst, d in dmap.items():
            dist[src, dst] = d
    mdg = dist[:, np.asarray(sorted(int(f) for f in flags), dtype=np.int64)].min(axis=1)

    S = n * n
    TS = S
    s = np.arange(S)
    a_node = s % n
    d_node = s // n
    AP = act[a_node][:, :, None]                       # (S, A, 1) attacker next node (row)
    DP = act[d_node][:, None, :]                       # (S, 1, A) defender next node (col)
    vrow = AP[:, :, 0] >= 0                            # (S, A)
    vcol = DP[:, 0, :] >= 0                            # (S, A)
    APc = np.where(AP >= 0, AP, 0)
    DPc = np.where(DP >= 0, DP, 0)
    tagged = dist[APc, DPc] <= tag_radius              # (S, A, A)
    captured = np.broadcast_to(mdg[APc] <= capture_radius, tagged.shape)
    T = np.where(tagged | captured, TS, DPc * n + APc).astype(np.int64)
    R = np.where(tagged, -float(k), np.where(captured, 1.0, 0.0))
    n1 = np.append(nact[a_node], 1)
    n2 = np.append(nact[d_node], 1)
    return n, A, T, R, vrow, vcol, n1, n2


def solve_1v1_fh_eps(graph, flags, horizon=HORIZON, eps=EPS, gamma=GAMMA, timeout_value=TIMEOUT_VALUE,
                     tag_radius=PRIM_TAG_RADIUS, capture_radius=PRIM_CAPTURE_RADIUS, k=PRIM_K,
                     chunk=20000, verbose=True):
    """Backward induction over `horizon` steps.  Returns V (H+1, S+1), E (H+1, S+1),
    policy_1 / policy_2 (H+1, S+1, A) float32 and n1 / n2 (S+1,)."""
    tic = time.time()
    n, A, T, R, vrow, vcol, n1, n2 = _primitive_tables(graph, flags, tag_radius, capture_radius, k)
    S = n * n
    TS = S
    H = int(horizon)
    w11, w10, w00 = (1 - eps) ** 2, (1 - eps) * eps, eps ** 2

    V = np.zeros((H + 1, S + 1))
    E = np.zeros((H + 1, S + 1))
    V[H, :S] = timeout_value
    E[H, :S] = timeout_value
    pol1 = np.zeros((H + 1, S + 1, A), dtype=np.float32)
    pol2 = np.zeros((H + 1, S + 1, A), dtype=np.float32)
    pol1[H, :S] = vrow / vrow.sum(axis=1, keepdims=True)       # t = H: never used
    pol2[H, :S] = vcol / vcol.sum(axis=1, keepdims=True)
    pol1[:, TS, 0] = 1.0
    pol2[:, TS, 0] = 1.0
    n_lp = 0

    for t in range(H - 1, -1, -1):
        Vn, En = V[t + 1], E[t + 1]
        for lo_s in range(0, S, chunk):
            sl = slice(lo_s, min(S, lo_s + chunk))
            Tn, Rn, vr, vc = T[sl], R[sl], vrow[sl], vcol[sl]
            valid = vr[:, :, None] & vc[:, None, :]
            # value level (attacker = rows maximises)
            Q = np.round(Rn + gamma * Vn[Tn], 4)
            rowmin = np.where(vc[:, None, :], Q, np.inf).min(axis=2)
            rowmin[~vr] = -np.inf
            colmax = np.where(vr[:, :, None], Q, -np.inf).max(axis=1)
            colmax[~vc] = np.inf
            lo = rowmin.max(axis=1)
            hi = colmax.min(axis=1)
            pure = lo >= hi - _TIE_Q
            Rm = vr & (rowmin >= lo[:, None] - _TIE_Q)
            Cm = vc & (colmax <= hi[:, None] + _TIE_Q)
            # tremble game on the tied set
            QE = Rn + gamma * En[Tn]
            na = vr.sum(axis=1)
            nd = vc.sum(axis=1)
            QEz = np.where(valid, QE, 0.0)
            rmE = QEz.sum(axis=2) / nd[:, None]
            cmE = QEz.sum(axis=1) / na[:, None]
            allE = QEz.sum(axis=(1, 2)) / (na * nd)
            Sg = w11 * QE + w10 * (rmE[:, :, None] + cmE[:, None, :]) + w00 * allE[:, None, None]
            mr = np.where(Cm[:, None, :], Sg, np.inf).min(axis=2)
            mr[~Rm] = -np.inf
            Mc = np.where(Rm[:, :, None], Sg, -np.inf).max(axis=1)
            Mc[~Cm] = np.inf
            lo2 = mr.max(axis=1)
            hi2 = Mc.min(axis=1)
            pure2 = pure & (lo2 >= hi2 - _TIE_S)
            Rf = Rm & (mr >= lo2[:, None] - _TIE_S)
            Cf = Cm & (Mc <= hi2[:, None] + _TIE_S)

            idx = np.arange(sl.start, sl.stop)
            V[t, idx] = lo
            E[t, idx] = lo2
            p1 = Rf / np.maximum(Rf.sum(axis=1, keepdims=True), 1)
            p2 = Cf / np.maximum(Cf.sum(axis=1, keepdims=True), 1)
            pol1[t, sl] = p1
            pol2[t, sl] = p2

            # rare mixed states: LP
            for j in np.nonzero(~pure2)[0]:
                s = sl.start + j
                a1, a2 = int(na[j]), int(nd[j])
                Sj = Sg[j, :a1, :a2]
                if not pure[j]:                       # mixed value: same LP as the League solver
                    v, x, y = linprog_solve_fast(Q[j, :a1, :a2], precision=4)
                    V[t, s] = v
                    E[t, s] = x @ Sj @ y
                else:                                 # value pure, tremble game mixed
                    rr = np.nonzero(Rm[j, :a1])[0]
                    cc = np.nonzero(Cm[j, :a2])[0]
                    _, xs, ys = linprog_solve_fast(Sj[np.ix_(rr, cc)], precision=6)
                    x = np.zeros(a1)
                    y = np.zeros(a2)
                    x[rr] = xs
                    y[cc] = ys
                    E[t, s] = x @ Sj @ y
                pol1[t, s, :] = 0.0
                pol2[t, s, :] = 0.0
                pol1[t, s, :a1] = x
                pol2[t, s, :a2] = y
                n_lp += 1
        V[t, TS] = 0.0
        E[t, TS] = 0.0
        if verbose and (t % 20 == 0):
            print(f"[fh-eps 1v1] t={t:3d}  LP calls so far {n_lp}  {time.time() - tic:.1f}s", flush=True)

    # float32 slices must sum to 1 for np.random.choice: put the remainder on the largest entry
    for pol in (pol1, pol2):
        tot = pol.sum(axis=2, dtype=np.float64)
        j = pol.argmax(axis=2)
        ti, si = np.nonzero(np.abs(tot - 1.0) > 1e-7)
        pol[ti, si, j[ti, si]] += (1.0 - tot[ti, si]).astype(np.float32)
    if verbose:
        print(f"[fh-eps 1v1] solved {S + 1} states x H={H} in {time.time() - tic:.1f}s "
              f"({n_lp} LP calls, eps={eps}, gamma={gamma})", flush=True)
    return V, E, pol1, pol2, n1, n2


POLICY_DIR = "policy_files"
os.makedirs(POLICY_DIR, exist_ok=True)


def _graph_tag(graph):
    edges = sorted((min(u, v), max(u, v)) for u, v in graph.edges())
    return f"n{graph.number_of_nodes()}_" + hashlib.md5(str(edges).encode()).hexdigest()[:10]


def get_or_solve_policy_fh_eps(graph, flags, horizon=HORIZON, eps=EPS, gamma=GAMMA, timeout_value=TIMEOUT_VALUE,
                               tag_radius=PRIM_TAG_RADIUS, capture_radius=PRIM_CAPTURE_RADIUS, k=PRIM_K):
    """Load the finite-horizon epsilon 1v1 tables for this graph + flags, else solve and cache them.
    Returns (atk_policy, def_policy, V, H): policy[t][s], V[t][s]."""
    flags = sorted(int(x) for x in flags)
    fname = (f"defenders_fh_eps_{_graph_tag(graph)}_F{flags}_H{horizon}_eps{eps}_g{gamma}"
             f"_to{timeout_value}_k{k}_tag{tag_radius}_cap{capture_radius}.npz")
    fpath = os.path.join(POLICY_DIR, fname)
    if os.path.exists(fpath):
        data = np.load(fpath)
    else:
        print("Finite-horizon epsilon primitive doesn't exist for this graph+flags, solving it")
        V, E, p1, p2, n1, n2 = solve_1v1_fh_eps(graph, flags, horizon, eps, gamma, timeout_value,
                                                tag_radius, capture_radius, k)
        np.savez(fpath, V=V, E=E, policy_1=p1, policy_2=p2, n1=n1, n2=n2, H=np.array([horizon]))
        data = np.load(fpath)
    atk_policy = DensePolicy(data["policy_1"], data["n1"])
    def_policy = DensePolicy(data["policy_2"], data["n2"])
    return atk_policy, def_policy, data["V"], int(data["H"][0])


#######################################################################################
################################ REGRET MATCHING  ###################################
#######################################################################################

class RMNode:
    """
    Node for Regret-Matching simultaneous-move MCTS.
    `t` is the time index (steps elapsed) of the node's state; children are t + 1.
    """
    __slots__ = (
        "state", "depth", "parent", "t",
        "att_names", "def_names",
        "att_actions", "def_actions",
        "n_att", "n_def",
        "att_regret",
        "def_regret",
        "att_avg",
        "def_avg",
        "child_value_sum",
        "child_visit_count",
        "node_visits",
        "children",
        "is_expanded",
        "pre_visits",
    )

    def __init__(self, state, depth, parent=None, t=0):
        self.state = state
        self.depth = depth
        self.parent = parent
        self.t = t

        self.att_names = None
        self.def_names = None
        self.att_actions = None
        self.def_actions = None
        self.n_att = 0
        self.n_def = 0

        self.att_regret = None
        self.def_regret = None
        self.att_avg = None
        self.def_avg = None

        self.child_value_sum = None
        self.child_visit_count = None

        self.node_visits = 0
        self.children = {}
        self.is_expanded = False
        self.pre_visits = 0      # visits answered from the parent's prior (expand_threshold)

    def expand(self, n_nodes, neighbors_cache, sp_cache, min_actions_a, min_actions_d, closest_opponents,
               gamma_discount,
               flag_nodes, tag_radius, capture_radius, k,
               prior_weight: float = 1.0,
               use_sp_actions: bool = False,
               warm_start_regrets: bool = False,
               warm_start_iters: int = 10):
        anames, dnames, att_acts, def_acts = rollout_policy_combined_better(
            self.state, n_nodes, neighbors_cache, sp_cache, flag_nodes,
            n_closest_defenders=closest_opponents,
            min_actions_a=min_actions_a,
            min_actions_d=min_actions_d,
            t=self.t)

        self.att_names = anames
        self.def_names = dnames
        self.att_actions = att_acts
        self.def_actions = def_acts
        self.n_att = len(att_acts)
        self.n_def = len(def_acts)

        self.att_regret = np.zeros(self.n_att)
        self.def_regret = np.zeros(self.n_def)
        self.att_avg = np.zeros(self.n_att)
        self.def_avg = np.zeros(self.n_def)

        att_pos = np.array(att_acts, dtype=np.int32)   # (A, Na)
        def_pos = np.array(def_acts, dtype=np.int32)   # (D, Nd)
        flag_arr = np.array(list(flag_nodes), dtype=np.int32)
        A, Na = att_pos.shape
        D, Nd = def_pos.shape

        att_flat = att_pos.reshape(-1)
        def_flat = def_pos.reshape(-1)
        dist_ad_flat = np.array([[sp_cache[int(a)].get(int(d), np.inf) for d in def_flat] for a in att_flat],
                                dtype=float)
        dist_ad = dist_ad_flat.reshape(A, Na, D, Nd)
        captured = (dist_ad <= tag_radius).any(axis=(1, 3))  # (A, D)

        dist_af_flat = np.array([[sp_cache[int(a)].get(int(f), np.inf) for f in flag_arr] for a in att_flat],
                                dtype=float)
        dist_af = dist_af_flat.reshape(A, Na, len(flag_arr))
        at_flag = (dist_af <= capture_radius).any(axis=(1, 2))[:, None]  # (A, 1)

        # the children's positions are one step later than this node
        est_all = leaf_value_estimate_batch(att_pos, def_pos, n_nodes, t=self.t + 1)  # (A, D)

        imm = np.where(captured, float(-k), np.where(at_flag, 1.0, 0.0))  # (A, D)

        values = imm + gamma_discount * est_all
        self.child_value_sum = values * prior_weight
        self.child_visit_count = np.full((self.n_att, self.n_def), prior_weight)
        if warm_start_regrets:
            self._warm_start(values, prior_weight, warm_start_iters)
        self.is_expanded = True

    def _warm_start(self, Q: np.ndarray, prior_weight: float, iters: int):
        """Seed the regrets so the node OPENS with the prior's equilibrium instead of uniform.
        Runs `iters` iterations of regret matching on the prior matrix itself (no tree,
        no simulations) and seeds both regret vectors with the AVERAGE strategy, scaled to
        one iteration's mean |regret| (so the seed washes out as real updates arrive).
        The average-strategy tables are NOT seeded.  (Same as nvm/search/regret_matching_fh.py.)"""
        if iters < 1:
            return
        Ra = np.zeros(self.n_att)
        Rd = np.zeros(self.n_def)
        avg_a = np.zeros(self.n_att)
        avg_d = np.zeros(self.n_def)
        m = 0.0
        for i in range(iters):
            sa = self._regret_strategy(Ra)
            sd = self._regret_strategy(Rd)
            avg_a += sa
            avg_d += sd
            cf_a = Q @ sd
            cf_d = sa @ Q
            v = float(sa @ cf_a)
            ra, rd = cf_a - v, v - cf_d
            if i == 0:
                m = float(np.abs(ra).mean() + np.abs(rd).mean()) * 0.5
            Ra += ra
            Rd += rd
        avg_a /= float(iters)
        avg_d /= float(iters)
        if m <= 0.0:                           # flat prior: nothing to seed
            return
        scale = prior_weight * m
        self.att_regret = scale * avg_a
        self.def_regret = scale * avg_d

    def _regret_strategy(self, regret: np.ndarray) -> np.ndarray:
        pos = np.maximum(0.0, regret)
        R = pos.sum()
        if R > 0:
            return pos / R
        return np.ones(len(regret)) / len(regret)

    def _on_policy_mix(self, strategy: np.ndarray, gamma: float) -> np.ndarray:
        n = len(strategy)
        dist = gamma / n + (1.0 - gamma) * strategy
        return dist / dist.sum()

    def select(self, gamma: float):
        att_strat = self._regret_strategy(self.att_regret)
        def_strat = self._regret_strategy(self.def_regret)

        att_dist = self._on_policy_mix(att_strat, gamma)
        def_dist = self._on_policy_mix(def_strat, gamma)

        att_idx = _sample_from_probs(att_dist)
        def_idx = _sample_from_probs(def_dist)

        return att_idx, def_idx, att_strat, def_strat

    def child_mean(self, ai: int, di: int) -> float:
        n = self.child_visit_count[ai, di]
        if n == 0:
            return 0.0
        return self.child_value_sum[ai, di] / n

    def update(self, att_idx: int, def_idx: int, immediate: float,
               u1: float, gamma: float, att_strat: np.ndarray, def_strat: np.ndarray,
               regret_mode: str = "sampled"):
        """regret_mode "sampled": regret against the ONE sampled opponent action (original).
        "expected": regret against the opponent's current strategy, cf = Q @ y and x^T Q,
        reference x^T Q y (the CFR update: no sampling variance, no exploration bias)."""
        if regret_mode == "expected":
            Q = self.child_value_sum / np.maximum(self.child_visit_count, 1e-12)
            cf_att = immediate + gamma * (Q @ def_strat)
            cf_def = immediate + gamma * (att_strat @ Q)
            v = float(att_strat @ cf_att)
            self.att_regret += cf_att - v
            self.def_regret += v - cf_def
            self.att_avg += att_strat
            self.def_avg += def_strat
            self.node_visits += 1
            return
        for ai in range(self.n_att):
            if ai == att_idx:
                continue
            self.att_regret[ai] += immediate + gamma * self.child_mean(ai, def_idx) - u1

        for di in range(self.n_def):
            if di == def_idx:
                continue
            self.def_regret[di] += u1 - (immediate + gamma * self.child_mean(att_idx, di))

        self.att_avg += att_strat
        self.def_avg += def_strat

        self.node_visits += 1

    def record_child(self, ai: int, di: int, value: float):
        self.child_value_sum[ai, di] += value
        self.child_visit_count[ai, di] += 1

    def final_att_action(self) -> int:
        s = self.att_avg.sum()
        if s == 0:
            return int(np.argmax(self.child_value_sum.max(axis=1)))
        dist = self.att_avg / s
        self.att_avg = dist
        return _sample_from_probs(dist)

    def final_def_action(self) -> int:
        s = self.def_avg.sum()
        if s == 0:
            return int(np.argmin(self.child_value_sum.min(axis=0)))
        dist = self.def_avg / s
        self.def_avg = dist
        return _sample_from_probs(dist)


def _simulate(node: RMNode, mamcts, gamma_discount: float,
              gamma_rm: float,
              closest_opponents: int, min_actions_a: int, min_actions_d: int,
              regret_mode: str = "sampled", warm_start_regrets: bool = False,
              warm_start_iters: int = 10, expand_threshold: int = 1,
              prior_hint: float = None) -> float:
    """expand_threshold = the visit on which a node is expanded (1 = first visit, the original
    behaviour).  Before that, a visit returns `prior_hint` = the parent's child_mean for the arm
    that leads here (the leaf estimate already computed at the parent).  The root always expands."""
    attacker_dict, defender_dict = node.state
    flag_nodes = mamcts.flag_nodes
    sp_cache = mamcts.sp_cache
    n_nodes = mamcts.n_nodes
    k = mamcts.k

    surv_att, surv_def, captured, _, flags_reached, candidate_flags_reached = filter_active_agents(
        attacker_dict, defender_dict, flag_nodes, mamcts.candidate_flag_nodes, sp_cache,
        mamcts.tag_radius, mamcts.capture_radius)
    immediate = len(flags_reached) - k * len(captured) + 0.1 * len(candidate_flags_reached)

    if (not surv_att) or (not surv_def):
        return immediate

    node.state = (surv_att, surv_def)

    # delayed expansion: answer from the parent's prior until the threshold
    if (not node.is_expanded) and prior_hint is not None and node.pre_visits < expand_threshold - 1:
        node.pre_visits += 1
        return prior_hint

    if not node.is_expanded:
        node.expand(
            n_nodes, mamcts.neighbors_cache, sp_cache, min_actions_a, min_actions_d, closest_opponents,
            gamma_discount=gamma_discount,
            flag_nodes=flag_nodes,
            tag_radius=mamcts.tag_radius,
            capture_radius=mamcts.capture_radius,
            k=k,
            prior_weight=1.0,
            warm_start_regrets=warm_start_regrets,
            warm_start_iters=warm_start_iters)
        att_idx, def_idx, att_strat, def_strat = node.select(gamma_rm)
        prior_val = node.child_mean(att_idx, def_idx)
        discounted = immediate + gamma_discount * prior_val
        node.update(att_idx, def_idx, immediate, discounted,
                    gamma_discount, att_strat, def_strat, regret_mode)
        return discounted

    att_idx, def_idx, att_strat, def_strat = node.select(gamma_rm)

    if node.depth == 1:
        prior_val = node.child_mean(att_idx, def_idx)
        discounted = immediate + gamma_discount * prior_val
        node.update(att_idx, def_idx, immediate, discounted, gamma_discount, att_strat, def_strat, regret_mode)
        return discounted

    att_move = node.att_actions[att_idx]
    def_move = node.def_actions[def_idx]

    new_att = {n: p for n, p in zip(node.att_names, att_move)}
    new_def = {n: p for n, p in zip(node.def_names, def_move)}
    new_state = (new_att, new_def)

    child_key = (att_idx, def_idx)
    if child_key not in node.children:
        child = RMNode(new_state, depth=node.depth - 1, parent=node, t=node.t + 1)
        node.children[child_key] = child
    else:
        child = node.children[child_key]
        child.state = new_state

    value = _simulate(child, mamcts, gamma_discount, gamma_rm, closest_opponents, min_actions_a, min_actions_d,
                      regret_mode, warm_start_regrets, warm_start_iters, expand_threshold,
                      prior_hint=float(node.child_mean(att_idx, def_idx)))
    discounted = immediate + gamma_discount * value

    node.record_child(att_idx, def_idx, value)
    node.update(att_idx, def_idx, immediate, discounted, gamma_discount, att_strat, def_strat, regret_mode)

    return discounted


def run_regret_matching(attacker: dict, defender: dict, mamcts,
                        n_simulations: int = 200,
                        depth: int = 2,
                        gamma_rm: float = 0.2,
                        gamma_discount: float = 0.95,
                        closest_opponents: int = 3,
                        min_actions_a: int = 1,
                        min_actions_d: int = 1,
                        t_index: int = 0,
                        regret_mode: str = None,
                        warm_start_regrets: bool = None,
                        warm_start_iters: int = None,
                        expand_threshold: int = None) -> tuple:
    """
    Regret Matching simultaneous-move MCTS.  `t_index` = steps elapsed at the root
    (League: current_time - 1); the 1v1 tables are read at the matching time.
    regret_mode / warm_start_regrets / warm_start_iters default to RM_REGRET_MODE,
    RM_WARM_START, RM_WARM_START_ITERS (top of file).  expand_threshold defaults to
    RM_EXPAND_THRESHOLD when there are more than RM_THRESHOLD_ABOVE_AGENTS agents, else 1.
    Returns (best_att, best_def, root).
    """
    regret_mode = RM_REGRET_MODE if regret_mode is None else regret_mode
    warm_start_regrets = RM_WARM_START if warm_start_regrets is None else warm_start_regrets
    warm_start_iters = RM_WARM_START_ITERS if warm_start_iters is None else warm_start_iters
    if expand_threshold is None:
        expand_threshold = RM_EXPAND_THRESHOLD if len(attacker) + len(defender) > RM_THRESHOLD_ABOVE_AGENTS else 1
    root_state = (attacker.copy(), defender.copy())
    root = RMNode(root_state, depth=depth, t=t_index)
    if len(attacker) + len(defender) >= 10:
        min_actions_d = 2

    for _ in range(n_simulations):
        _simulate(root, mamcts, gamma_discount, gamma_rm, closest_opponents, min_actions_a, min_actions_d,
                  regret_mode, warm_start_regrets, warm_start_iters, expand_threshold)

    if not root.is_expanded:
        return attacker.copy(), defender.copy(), root

    att_idx = root.final_att_action()
    def_idx = root.final_def_action()

    best_att = {n: p for n, p in zip(root.att_names, root.att_actions[att_idx])}
    best_def = {n: p for n, p in zip(root.def_names, root.def_actions[def_idx])}
    return best_att, best_def, root


#######################################################################################
################################ STRATEGY FUNCTION ###################################
#######################################################################################

def strategy(state: dict) -> str:
    global att_policy_1v1_defender, def_policy_1v1_defender, V_1v1_defender, H_1v1_defender, \
        mamcts_defender
    from typing import Dict, List, Tuple, Any
    import networkx as nx
    import random

    # ============================ HELPERS ============================

    def assign_defenders_to_flags(defenders: Dict[str, int],
                                  flags: List[int],
                                  sp_cache: Dict[int, Dict[int, float]],
                                  attacker_nodes: List[int] = (),
                                  watched_nodes=frozenset()) -> Dict[str, int]:
        """Threat-aware guard assignment.

        1. Every flag gets one guard before any flag gets a second (min-total-distance
           matching). With fewer defenders than flags, the most threatened flags win.
        2. Spare defenders go one at a time to the flag where the attackers are furthest
           ahead of the guards: guard steps to tag range minus attacker steps to capture range.
        Threat ranking: nearest known attacker first, then flags no tower watches.
        Everything is sorted by name/node so every teammate computes the same plan.
        """
        if not flags or not defenders:
            return {name: None for name in defenders}

        INF = float("inf")
        BIG = 1e6  # stand-in for unreachable in the matching cost matrix
        names = sorted(defenders)
        flags = sorted(set(flags))

        def d(a, b):
            return sp_cache.get(a, {}).get(b, INF)

        def atk_eta(f):
            # steps until a known attacker could capture f (INF when none is known)
            return max(0.0, min((d(a, f) for a in attacker_nodes), default=INF) - opp_capture_radius)

        def threat_key(f):
            return (atk_eta(f), f in watched_nodes, f)

        # --- 1. one guard per flag, most threatened flags first ---
        first_flags = sorted(flags, key=threat_key)[:len(names)]
        cost = np.array([[min(d(defenders[n], f), BIG) for f in first_flags] for n in names])
        rows, cols = linear_sum_assignment(cost)
        assignment: Dict[str, int] = {names[r]: first_flags[c] for r, c in zip(rows, cols)}

        # --- 2. spare defenders reinforce the flag with the largest attacker lead ---
        spare = [n for n in names if n not in assignment]
        guards = {f: [defenders[n] for n, g in assignment.items() if g == f] for f in flags}

        def lead(f):
            guard_eta = min((max(0.0, d(g, f) - tagging_radius) for g in guards[f]), default=INF)
            return guard_eta - atk_eta(f)  # > 0: the attacker gets there first

        while spare:
            target_f = max(flags, key=lambda f: (lead(f), -len(guards[f]), f not in watched_nodes, -f))
            name = min(spare, key=lambda n: (d(defenders[n], target_f), n))
            spare.remove(name)
            assignment[name] = target_f
            guards[target_f].append(defenders[name])

        return assignment

    def step_toward_target(current_pos: int,
                           target: int,
                           neighbors: List[int],
                           sp_cache: Dict[int, Dict[int, float]]) -> int:
        if target is None or not neighbors:
            return current_pos
        best_moves, best = [], float("inf")
        for n in neighbors:
            d = sp_cache[n].get(target, float("inf"))
            if d < best:
                best = d
                best_moves = [n]
            elif d == best:
                best_moves.append(n)
        return random.choice(best_moves) if best_moves else current_pos

    def choose_chase_team(defenders: Dict[str, int],
                          attacker_nodes: List[int],
                          sp_cache: Dict[int, Dict[int, float]],
                          chase_count: int) -> set:
        if chase_count <= 0 or not attacker_nodes:
            return set()

        def dist_to_attackers(dpos: int) -> float:
            return min(sp_cache[dpos].get(a, float("inf")) for a in attacker_nodes)

        # tie-break on name so every teammate picks the same chase team
        ordered = sorted(defenders.items(), key=lambda kv: (dist_to_attackers(kv[1]), kv[0]))
        return set([name for name, _ in ordered[:min(chase_count, len(ordered))]])

    # ===== AGENT CONTROLLER =====
    agent_ctrl = state["agent_controller"]
    current_pos: int = state["curr_pos"]
    current_time: int = state["time"]
    team: str = agent_ctrl.team
    red_payoff: float = state["payoff"]["red"]
    blue_payoff: float = state["payoff"]["blue"]

    speed: float = agent_ctrl.speed
    tagging_radius: float = agent_ctrl.tagging_radius
    # print("agent ctrl items:", agent_ctrl)
    # ===== RULE CONFIG =====
    rule_config = state["rule_config"]
    #  print("rule config:", rule_config)
    opp_capture_radius: float = rule_config["red_global"]["capture_radius"]
    opp_sensing_radius: float = rule_config["red_global"]["sensing_radius"]
    stationary_radius: float = rule_config["environment"]["blue_stationary_sensor_radius"]
    stationary_positions: list = rule_config["environment"]["blue_static_sensor_positions"]

    # ===== INDIVIDUAL CACHE =====
    cache = agent_ctrl.cache
    example_val = cache.get("example_key", None)
    cache.set("example_key", example_val)
    cache.update(example_a=0, example_b=1)

    # ===== TEAM CACHE (SHARED) =====
    example_shared = agent_ctrl.get_team("example_key", 0)
    agent_ctrl.set_team("example_key", current_time)
    agent_ctrl.update_team(example_a=0, example_b="val")

    # ===== SENSORS =====
    sensors: Dict[str, Tuple[Any, Dict[str, Any]]] = state["sensor"]

    real_flags: List[int] = agent_ctrl.sensor_data(state, "flag")[
        "real_flags"] if "flag" in sensors else []
    fake_flags: List[int] = agent_ctrl.sensor_data(state, "flag")[
        "fake_flags"] if "flag" in sensors else []

    teammates_sensor: Dict[str, int] = agent_ctrl.sensor_data(state,
                                                              "custom_team") if "custom_team" in sensors else {}

    nearby_enemies: Dict[str, int] = agent_ctrl.sensor_data(state, "egocentric_agent")[
        "enemies"] if "egocentric_agent" in sensors else {}
    nearby_teammates: Dict[str, int] = agent_ctrl.sensor_data(state, "egocentric_agent")[
        "teammates"] if "egocentric_agent" in sensors else {}

    stationary: Dict[str, Any] = agent_ctrl.sensor_data(state, "stationary") or {"enemies": {}, "teammates": {},
                                                                                 "detections": []}
    stationary_enemies: Dict[str, int] = stationary["enemies"]
    stationary_detections: List[Dict[str, Any]] = stationary["detections"]

    agent_coverage = agent_ctrl.coverage(state, "egocentric_agent") or frozenset()
    tower_coverage = agent_ctrl.coverage(state, "stationary") or frozenset()
    unwatched_flags: List[int] = [f for f in real_flags if f not in tower_coverage]

    # ===== AGENT MAP (SHARED) =====
    agent_map = agent_ctrl.map
    global_map_payload: Dict[str, Any] = agent_ctrl.sensor_data(state, "global_map")
    global_map_sensor: nx.Graph = global_map_payload["graph"]
    global_map_apsp = global_map_payload.get("apsp")

    if agent_map.graph is None:
        nodes_data: Dict[int, Dict[str, Any]] = {node_id: global_map_sensor.nodes[node_id] for node_id in
                                                 global_map_sensor.nodes()}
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
    agent_map.update_team_agents(team, teammates_sensor, current_time)
    agent_map.update_team_agents(agent_ctrl.enemy_team, nearby_enemies, current_time)
    agent_map.update_team_agents(agent_ctrl.enemy_team, stationary_enemies, current_time)

    teammates_data: List[Tuple[str, int, int]] = agent_map.get_team_agents(team)

    #  ================================== INIT (t==1) ===============================================
    time_now = current_time
    current_position = current_pos

    # Built once per game by the first defender to run, and kept in the team cache (fresh every
    # game, shared by teammates) -- not in module globals, which outlive a game when several
    # games run in one process. The module globals below are only a per-call conduit for the
    # search code that reads them: every call sets them from this game's team cache.
    game_tables = agent_ctrl.get_team("fh_tables")
    if game_tables is None:
        ap, dp, value, H = get_or_solve_policy_fh_eps(nx.Graph(global_map_sensor), real_flags)
        mamcts = MultiAgentMCTS(graph=global_map_sensor, flag_nodes=real_flags,
                                candidate_flag_nodes=real_flags + fake_flags, k=0.5, tag_radius=1,
                                capture_radius=2,
                                sp_cache=global_map_apsp if hasattr(global_map_apsp, "get") else None)
        game_tables = (ap, dp, value, H, mamcts)
        agent_ctrl.set_team("fh_tables", game_tables)
    (att_policy_1v1_defender, def_policy_1v1_defender, V_1v1_defender, H_1v1_defender,
     mamcts_defender) = game_tables

    # time index into the finite-horizon tables (League clock starts at 1)
    t_index = max(0, int(current_time) - 1)

    # ======================================= grouping all the detected attackers ===================================
    agent_ctrl.set_team("enemy_detected", stationary_enemies)

    # ===== DECISION LOGIC =====
    attackers_detected_at_time_t = {**nearby_enemies, **stationary_enemies}

    # ================================ AGGREGATE DETECTIONS THIS TIMESTEP ===============================
    if agent_ctrl.get_team("atk_detected_cache_time", -1) != current_time:
        agent_ctrl.set_team("atk_detected_per_agent_at_time_t", {})
        agent_ctrl.set_team("atk_detected_cache_time", current_time)

    per_agent = agent_ctrl.get_team("atk_detected_per_agent_at_time_t", {})
    per_agent[agent_ctrl.name] = (attackers_detected_at_time_t.copy(), current_time, agent_ctrl.name)
    agent_ctrl.set_team("atk_detected_per_agent_at_time_t", per_agent)

    all_attackers_detected_now: Dict[str, int] = {}
    for atk_data, t, _ in agent_ctrl.get_team("atk_detected_per_agent_at_time_t", {}).values():
        if t == current_time:
            all_attackers_detected_now.update(atk_data)

    previous_attackers_used = agent_ctrl.get_team("attackers_used_in_last_mcts", set())
    new_attackers_detected = not set(all_attackers_detected_now.keys()).issubset(previous_attackers_used)

    defenders: Dict[str, int] = dict(teammates_sensor) if teammates_sensor else {}
    defenders.update({agent_ctrl.name: current_position})
    num_def = len(defenders)
    num_atk = len(all_attackers_detected_now)

    FEW_ATK_RATIO = 0.5
    few_attackers = (num_atk > 0) and (num_atk < FEW_ATK_RATIO * max(1, num_def))

    # 1) Enough attackers detected => full MCTS
    if num_atk > 0 and not few_attackers:
        try:
            # tick of the team's last full search (team cache, so it never carries over between games)
            last_time_defender = agent_ctrl.get_team("last_time_defender", None)
            if agent_ctrl.get_team("def_action", None) is None or last_time_defender != current_time or new_attackers_detected:
                _, def_action, _ = run_regret_matching(
                    attacker=all_attackers_detected_now,
                    defender=defenders,
                    mamcts=mamcts_defender,
                    n_simulations=2000,
                    depth=2,
                    gamma_rm=0.4,
                    gamma_discount=1.0,
                    closest_opponents=3,
                    min_actions_a=2,
                    min_actions_d=2,
                    t_index=t_index)
                agent_ctrl.set_team("def_action", def_action)
                agent_ctrl.set_team("attackers_used_in_last_mcts", set(all_attackers_detected_now.keys()))
                agent_ctrl.set_team("last_time_defender", current_time)

            state["action"] = agent_ctrl.get_team("def_action", {}).get(agent_ctrl.name, None)
            return 'goodbye'
        except Exception as e:
            print(f"MCTS failed: {e}, using coverage fallback")

    available_actions = list(agent_map.graph.neighbors(current_pos))
    sp = mamcts_defender.sp_cache

    # Threats for guarding: attackers seen now, plus any seen by a teammate or tower in the
    # last 3 ticks (the shared map keeps them), so an attacker that steps out of sight still counts.
    GUARD_MEMORY = 3
    guard_threats: List[int] = sorted(
        set(all_attackers_detected_now.values())
        | {pos for _, pos, age in agent_map.get_team_agents(agent_ctrl.enemy_team)
           if age is not None and age <= GUARD_MEMORY}
    )

    # 2) Few attackers => hybrid chase + coverage
    if few_attackers:
        atk_nodes = list(all_attackers_detected_now.values())
        chase_team = choose_chase_team(defenders, atk_nodes, sp_cache=sp, chase_count=min(num_def, 2 * num_atk))
        chase_defenders = {name: defenders[name] for name in chase_team}
        left_defenders = {name: defenders[name] for name in defenders if name not in chase_team}
        flag_assignment = assign_defenders_to_flags(left_defenders, real_flags, sp_cache=sp,
                                                    attacker_nodes=guard_threats, watched_nodes=tower_coverage)

        if agent_ctrl.name in chase_team:
            try:
                _, def_action, _ = run_regret_matching(
                    attacker=all_attackers_detected_now,
                    defender=chase_defenders,
                    mamcts=mamcts_defender,
                    n_simulations=2000,
                    depth=2,
                    gamma_rm=0.4,
                    gamma_discount=1.0,
                    closest_opponents=3,
                    min_actions_a=2,
                    min_actions_d=2,
                    t_index=t_index)
                state["action"] = def_action.get(agent_ctrl.name, None)
                return 'goodbye'
            except Exception as e:
                state["action"] = random.choice(available_actions) if available_actions else current_pos
                return 'goodbye'

        my_flag = flag_assignment.get(agent_ctrl.name, None)
        state["action"] = step_toward_target(current_pos, my_flag, available_actions, sp)
        return 'goodbye'

    # 3) No attackers detected => coverage mode
    flag_assignment = assign_defenders_to_flags(defenders, real_flags, sp_cache=sp,
                                                attacker_nodes=guard_threats, watched_nodes=tower_coverage)
    my_flag = flag_assignment.get(agent_ctrl.name, None)
    if my_flag is None:
        state["action"] = random.choice(available_actions) if available_actions else current_pos
    else:
        state["action"] = step_toward_target(current_pos, my_flag, available_actions, sp)

    return 'goodbye'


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


if __name__ == "__main__":
    import yaml
    from pathlib import Path

    LEAGUE_ROOT = Path(__file__).resolve().parent.parent.parent  # .../League/
    GRAPH_DIR = LEAGUE_ROOT / "graphs"
    CONFIG_PATH = "/Users/mukeshgollen/Documents/PycharmProjects/League_Oct6_26/League/config/example_configs/osm_a/R5B5F3-5/R5B5F3-5_run0.yml"
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    graph_name = cfg["environment"]["graph_name"]
    real_flags = cfg["flags"]["real_positions"]
    cand_flags = cfg["flags"]["candidate_positions"]
    tag_radius = cfg["agents"]["blue_global"]["tagging_radius"]
    capture_rad = cfg["agents"]["red_global"]["capture_radius"]

    atk_positions = {name: info["start_node_id"] for name, info in cfg["agents"]["red_config"].items()}
    def_positions = {name: info["start_node_id"] for name, info in cfg["agents"]["blue_config"].items()}

    with open(GRAPH_DIR / graph_name, "rb") as f:
        raw_graph = pickle.load(f)
    graph_simple = nx.Graph(raw_graph)

    mamcts_defender = MultiAgentMCTS(graph=graph_simple, flag_nodes=real_flags, candidate_flag_nodes=cand_flags,
                                     k=0.5, tag_radius=tag_radius, capture_radius=capture_rad)

    t0 = time.perf_counter()
    att_policy_1v1_defender, def_policy_1v1_defender, V_1v1_defender, H_1v1_defender = \
        get_or_solve_policy_fh_eps(graph_simple, real_flags)
    print(f"1v1 finite-horizon eps primitive ready in {time.perf_counter() - t0:.2f}s")

    print("Attacker positions:", atk_positions)
    print("Defender positions:", def_positions)
    N_RUNS = 5
    run_times = []
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        best_att, best_def, root = run_regret_matching(
            attacker=atk_positions, defender=def_positions, mamcts=mamcts_defender,
            n_simulations=2000, depth=2, gamma_rm=0.4, min_actions_a=2, min_actions_d=2, t_index=0)
        elapsed = time.perf_counter() - t0
        run_times.append(elapsed)
        print(f"  run {i + 1}: {elapsed:.3f}s | att={best_att} | def={best_def}")
    print(f"\nAvg over {N_RUNS} runs: {sum(run_times) / N_RUNS:.3f}s")
