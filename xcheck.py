"""Independent cross-check for unit-commitment-lite ground truth.

Exhaustive forward dynamic program over the joint per-unit min-up/min-down
automaton, implemented in PURE NUMPY (int64) with the standard library only.

This module deliberately imports NOTHING outside ``numpy`` + stdlib:
  * NO ortools / CP-SAT,
  * NO scipy solver,
  * NO import from the primary ``unit_commitment_lite`` module.

The zero-extra-dependency story is bounty-load-bearing, so it is a property of
this file, enforced by the dependency-audit gate in the harness (SPEC §7 gate 16)
and re-checked by ``_assert_import_hygiene`` at the bottom of the smoke test.

Entry points (SPEC §6 exact signatures):

    solve_uc_crosscheck(inst) -> int
        C*, the exhaustive-DP minimum (joint-automaton forward DP, SPEC §4).

    crosscheck_secondbest(inst) -> int | None
        The true GLOBAL runner-up cost via a top-K DP (K >= 2). None if there is
        no distinct finite cost strictly greater than C*.

    crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05) -> int
        Number of DISTINCT commitment schedules with C(U) - C* <= frac * c_disc
        (SPEC §2 gate G-A), computed from the top-K DP labels.

    crosscheck_certificate(inst, c_star) -> None
        Asserts solve_uc_crosscheck(inst) == c_star; raises AssertionError.

The DP proves optimality BY CONSTRUCTION (a Bellman minimum over the entire
finite feasible set), so its only certificate obligation is
``assert dp_min == c_star`` (SPEC §4-CERTIFICATES (c)). It does NOT replicate the
MILP-only two-build (M*-1-infeasible + anti-vacuity control) scaffold.
"""

from __future__ import annotations

from itertools import product

import numpy as np

# int64 sentinel. NOT numpy inf (int arrays have none). NOT max-int64
# (base + add would overflow to negative). 2**60 leaves >60 bits of headroom so
# that a legitimate finite cost can never collide with INF, while INF + INF and
# INF + finite both stay comfortably inside int64 (max ~9.22e18 ~= 2**63).
INF = np.int64(1) << 60


# --------------------------------------------------------------------------- #
# §3  merit fill (the single serviceability authority, reproduced here)
# --------------------------------------------------------------------------- #
def merit_fill(committed, D_t, units):
    """Closed-form merit dispatch with Pmin floors (SPEC §3).

    ``committed`` is an iterable of unit indices; ``D_t`` the integer load.
    Returns ``(mw_dict, energy_int)`` or ``None`` when the committed set cannot
    serve the hour, i.e. iff ``sum(pmin) > D_t`` OR ``sum(pmax) < D_t``.

    The empty committed set with D_t > 0 returns None (sum(pmax) == 0 < D_t).
    """
    committed = list(committed)
    pmin_sum = sum(units[i]["pmin"] for i in committed)
    pmax_sum = sum(units[i]["pmax"] for i in committed)
    if pmin_sum > D_t:          # Pmin trap
        return None
    if pmax_sum < D_t:          # capacity short
        return None
    mw = {i: units[i]["pmin"] for i in committed}
    remaining = D_t - pmin_sum  # >= 0 here
    for i in sorted(committed, key=lambda j: (units[j]["cost"], j)):
        take = min(remaining, units[i]["pmax"] - units[i]["pmin"])
        mw[i] += take
        remaining -= take
    energy = sum(units[i]["cost"] * mw[i] for i in committed)
    return mw, energy


def merit_energy_cost(committed, D_t, units):
    """Energy component of ``merit_fill`` or ``None`` when unserviceable."""
    res = merit_fill(committed, D_t, units)
    return None if res is None else res[1]


# --------------------------------------------------------------------------- #
# Per-unit automaton geometry
# --------------------------------------------------------------------------- #
def _unit_cap(u):
    """Timer saturation bound for a unit (SPEC §4-CROSS-CHECK)."""
    return max(u["min_up"], u["min_down"])


def _unit_tmin(u):
    """Smallest timer value this unit's state space needs.

    The recurrent automaton lives in ``timer in 1..cap`` (every hold or toggle
    yields timer >= 1, saturating at cap). The ONLY value below 1 that can arise
    is the seed ``timer = min(init_hours, cap)`` when ``init_hours == 0`` (fresh
    init, SPEC §4-BOUNDARY row 8). So we add the timer==0 slot ONLY for a unit
    with init_hours == 0; every other unit uses the tight 1..cap domain, which
    keeps the joint-state count at the spec's normative 2*cap per unit.
    """
    return 0 if int(u["init_hours"]) == 0 else 1


def _unit_nstates(u):
    """Number of per-unit automaton states = 2 * (cap - tmin + 1)."""
    return 2 * (_unit_cap(u) - _unit_tmin(u) + 1)


def _decode_unit_state(s, cap, tmin):
    """(status, timer) from a per-unit state index (timer in tmin..cap)."""
    span = cap - tmin + 1
    return s // span, (s % span) + tmin


def _encode_unit_state(status, timer, cap, tmin):
    return status * (cap - tmin + 1) + (timer - tmin)


def _unit_seed_state(u):
    """t=0 seed state index: (init_on, min(init_hours, cap))  — SPEC §4.

    The seed timer is capped at cap AND floored at tmin (== 0 only when
    init_hours == 0), so the seed always lands in this unit's state domain.
    """
    cap = _unit_cap(u)
    tmin = _unit_tmin(u)
    timer = min(int(u["init_hours"]), cap)
    return _encode_unit_state(int(u["init_on"]), timer, cap, tmin)


def _unit_transition(s, next_status, u):
    """Return next per-unit state index, or None if the toggle is illegal.

    * hold (next_status == status) is always legal; timer saturates at cap.
    * ON  -> OFF legal iff status == 1 and timer >= min_up.
    * OFF -> ON  legal iff status == 0 and timer >= min_down.
    A toggle resets the timer to 1 (one hour spent in the new status).
    """
    cap = _unit_cap(u)
    tmin = _unit_tmin(u)
    status, timer = _decode_unit_state(s, cap, tmin)
    if next_status == status:                       # hold
        return _encode_unit_state(status, min(timer + 1, cap), cap, tmin)
    if status == 1 and next_status == 0:            # shut down
        if timer >= u["min_up"]:
            return _encode_unit_state(0, 1, cap, tmin)
        return None
    if status == 0 and next_status == 1:            # start up
        if timer >= u["min_down"]:
            return _encode_unit_state(1, 1, cap, tmin)
        return None
    return None  # unreachable


# --------------------------------------------------------------------------- #
# Joint-automaton construction (built ONCE, time-invariant — SPEC §4/§7)
# --------------------------------------------------------------------------- #
class _Automaton:
    """Time-invariant joint automaton + merit cost table for one instance.

    Attributes
    ----------
    n_joint     : int          number of joint states (product of per-unit).
    n_actions   : int          number of ON/OFF action vectors = 2**G.
    seed_joint  : int          index of the t=0 joint seed state.
    action_committed : list[frozenset[int]]  committed set per action index.
    trans_next  : (n_joint, n_actions) int64  next joint state, or -1 if illegal.
    trans_scost : (n_joint, n_actions) int64  start cost incurred by the action
                                              from the given state (0 if illegal).
    period_cost : (T, n_actions) int64        merit energy + no_load per hour,
                                              INF where the action is unservice-
                                              able that hour.
    """

    def __init__(self, inst):
        units = inst["units"]
        G = inst["G"]
        T = inst["T"]
        assert len(units) == G, "unit count must equal G"
        assert T != G, "T != G generator invariant (SPEC §3)"
        self.units = units
        self.G = G
        self.T = T
        self.load = inst["load"]
        assert len(self.load) == T, "load length must equal T"

        # ---- per-unit geometry -------------------------------------------- #
        self.caps = [_unit_cap(u) for u in units]
        self.nstates = [_unit_nstates(u) for u in units]  # 2*(cap-tmin+1) each
        self.seed_unit = [_unit_seed_state(u) for u in units]

        # mixed-radix encoding of the joint state over per-unit state indices.
        # radix[g] is the number of states of unit g.
        self.radix = self.nstates
        self.n_joint = 1
        for n in self.radix:
            self.n_joint *= n

        # strides for mixed-radix (unit 0 most significant, arbitrary but fixed)
        self.strides = [0] * G
        acc = 1
        for g in range(G - 1, -1, -1):
            self.strides[g] = acc
            acc *= self.radix[g]

        # seed joint index
        self.seed_joint = sum(self.seed_unit[g] * self.strides[g] for g in range(G))

        # ---- actions (ON/OFF vectors) ------------------------------------- #
        self.n_actions = 1 << G
        self.action_status = []       # list of tuples length G, each 0/1
        self.action_committed = []    # frozenset of committed indices
        for a in range(self.n_actions):
            status = tuple((a >> g) & 1 for g in range(G))
            self.action_status.append(status)
            self.action_committed.append(
                frozenset(g for g in range(G) if status[g] == 1)
            )

        # ---- transition tensors (built ONCE) ------------------------------ #
        self._build_transitions()

        # ---- period cost table (built ONCE) ------------------------------- #
        self._build_period_cost()

    # ..................................................................... #
    def _decode_joint(self, j):
        """Return the per-unit state-index tuple for a joint index."""
        out = [0] * self.G
        for g in range(self.G):
            out[g] = (j // self.strides[g]) % self.radix[g]
        return out

    def _encode_joint(self, unit_states):
        return sum(unit_states[g] * self.strides[g] for g in range(self.G))

    # ..................................................................... #
    def _build_transitions(self):
        G = self.G
        nj = self.n_joint
        na = self.n_actions
        trans_next = np.full((nj, na), -1, dtype=np.int64)
        trans_scost = np.zeros((nj, na), dtype=np.int64)

        # Per-unit precomputation: for each unit, for each (state, next_status)
        # the resulting state (or -1) and the start cost incurred.
        # unit_next[g][state, next_status]  -> next state or -1
        # unit_sc[g][state, next_status]    -> start cost (only on OFF->ON)
        unit_next = []
        unit_sc = []
        for g in range(G):
            u = self.units[g]
            ns = self.nstates[g]
            nxt = np.full((ns, 2), -1, dtype=np.int64)
            sc = np.zeros((ns, 2), dtype=np.int64)
            cap = self.caps[g]
            tmin = _unit_tmin(u)
            for s in range(ns):
                status, _timer = _decode_unit_state(s, cap, tmin)
                for next_status in (0, 1):
                    r = _unit_transition(s, next_status, u)
                    if r is None:
                        continue
                    nxt[s, next_status] = r
                    if status == 0 and next_status == 1:
                        sc[s, next_status] = u["start_cost"]
            unit_next.append(nxt)
            unit_sc.append(sc)

        # Vectorized joint build (time-invariant, ONCE per instance). Decompose
        # every joint index into its per-unit state indices via mixed radix,
        # look up each unit's next-state and start-cost under each action, then
        # recompose the successor joint index. All numpy — no Python loop over
        # the n_joint x n_actions grid.
        #
        # per-unit state index for every joint state: shape (G, nj)
        j_idx = np.arange(nj, dtype=np.int64)
        unit_state_of = np.empty((G, nj), dtype=np.int64)
        for g in range(G):
            unit_state_of[g] = (j_idx // self.strides[g]) % self.radix[g]

        # action -> per-unit target status: shape (G, na)
        act_status = np.empty((G, na), dtype=np.int64)
        a_idx = np.arange(na, dtype=np.int64)
        for g in range(G):
            act_status[g] = (a_idx >> g) & 1

        for g in range(G):
            # ns_g[j, a] = next state of unit g from its state in joint j under
            #             action a's status for unit g  (-1 if illegal)
            # sc_g[j, a] = start cost of that transition
            us = unit_state_of[g][:, None]            # (nj, 1)
            asg = act_status[g][None, :]              # (1, na)
            ns_g = unit_next[g][us, asg]              # (nj, na) via broadcasting
            sc_g = unit_sc[g][us, asg]                # (nj, na)
            if g == 0:
                joint_next = np.where(ns_g < 0, -1, ns_g * self.strides[g])
                joint_legal = ns_g >= 0
                sc_accum = sc_g.copy()
            else:
                joint_legal &= ns_g >= 0
                joint_next = joint_next + ns_g * self.strides[g]
                sc_accum = sc_accum + sc_g

        trans_next = np.where(joint_legal, joint_next, -1).astype(np.int64)
        trans_scost = np.where(joint_legal, sc_accum, 0).astype(np.int64)

        self.trans_next = trans_next
        self.trans_scost = trans_scost

    # ..................................................................... #
    def _build_period_cost(self):
        T = self.T
        na = self.n_actions
        units = self.units
        cost = np.full((T, na), INF, dtype=np.int64)
        # no-load cost per action (independent of hour)
        noload = np.zeros(na, dtype=np.int64)
        for a in range(na):
            noload[a] = sum(units[i]["no_load"] for i in self.action_committed[a])
        for t in range(T):
            D_t = self.load[t]
            for a in range(na):
                energy = merit_energy_cost(self.action_committed[a], D_t, units)
                if energy is None:
                    continue  # leave INF: unserviceable hour for this action
                cost[t, a] = np.int64(energy) + noload[a]
        self.period_cost = cost
        self.noload = noload


# --------------------------------------------------------------------------- #
# §4  forward DP — top-1 minimum
# --------------------------------------------------------------------------- #
def _forward_dp_min(auto):
    """Return the exhaustive-DP minimum total cost (an int) or None if the
    instance is infeasible (no legal serviceable schedule)."""
    nj = auto.n_joint
    # dp[j] = min total cost to be in joint state j at the START of the current
    # hour, having served all earlier hours.  Only the seed is reachable at t=0.
    dp = np.full(nj, INF, dtype=np.int64)
    dp[auto.seed_joint] = 0

    trans_next = auto.trans_next      # (nj, na)  target state or -1
    trans_scost = auto.trans_scost    # (nj, na)  start cost (0 where illegal)
    na = auto.n_actions

    # Scatter-min via a fixed sort order (np.minimum.at is unbuffered and slow;
    # a precomputed segment reduction is far faster and, because the transition
    # targets are time-invariant, the sort order + segment boundaries are built
    # ONCE outside the period loop — SPEC §4 "build tensors once").
    legal_mask = trans_next >= 0                      # (nj, na)
    # route illegal transitions to sink row nj (dropped after the reduction).
    flat_target = np.where(legal_mask, trans_next, nj).reshape(-1)  # (nj*na,)
    order = np.argsort(flat_target, kind="stable")    # groups equal targets
    sorted_targets = flat_target[order]
    # first occurrence index of each distinct target, and the target it maps to.
    seg_starts = np.concatenate((
        [0], np.nonzero(np.diff(sorted_targets))[0] + 1)).astype(np.intp)
    seg_target = sorted_targets[seg_starts]           # distinct targets, ascending

    for t in range(auto.T):
        pcost = auto.period_cost[t]                   # (na,) may hold INF
        # candidate[j,a] = dp[j] + trans_scost[j,a] + pcost[a], INF-guarded so an
        # INF predecessor / unserviceable action / illegal transition never
        # leaks a finite cost.
        step = np.where(legal_mask & (pcost[None, :] < INF),
                        trans_scost + pcost[None, :], INF)
        cand = np.where((dp[:, None] >= INF) | (step >= INF),
                        INF, dp[:, None] + step).reshape(-1)
        # segment-min over the fixed sort order.
        seg_min = np.minimum.reduceat(cand[order], seg_starts)
        newdp = np.full(nj + 1, INF, dtype=np.int64)
        newdp[seg_target] = seg_min
        dp = newdp[:nj]

    best = int(dp.min())
    return None if best >= int(INF) else best


# --------------------------------------------------------------------------- #
# §4  forward DP — top-K labels (for the true global runner-up & plausibles)
# --------------------------------------------------------------------------- #
def _forward_dp_topk(auto, K):
    """Forward DP carrying the top-K smallest DISTINCT-cost labels per joint
    state.  Returns a 1-D sorted numpy int64 array of the K smallest DISTINCT
    finite total costs over ALL terminal joint states (fewer than K if the
    feasible set is small).

    A single top-1 scatter-min CANNOT recover the global runner-up (SPEC §4);
    the runner-up may live in the K-th slot of some non-optimal terminal state.
    """
    nj = auto.n_joint
    na = auto.n_actions
    # labels[j] is a sorted list of up to K distinct finite costs for state j.
    # Represent as an (nj, K) int64 array padded with INF, kept sorted ascending.
    labels = np.full((nj, K), INF, dtype=np.int64)
    labels[auto.seed_joint, 0] = 0

    trans_next = auto.trans_next
    trans_scost = auto.trans_scost

    for t in range(auto.T):
        pcost = auto.period_cost[t]
        new = np.full((nj, K), INF, dtype=np.int64)
        for a in range(na):
            nxt = trans_next[:, a]
            legal = nxt >= 0
            if not legal.any():
                continue
            pc = pcost[a]
            if pc >= INF:
                continue
            src = np.where(legal)[0]
            tgt = nxt[src]
            add = trans_scost[src, a].astype(np.int64) + np.int64(pc)  # (len(src),)
            # candidate labels for each source: labels[src] + add (broadcast),
            # guarded so INF stays INF.
            base = labels[src]                       # (len(src), K)
            cand = np.where(base >= INF, INF, base + add[:, None])  # (len(src), K)
            # merge each candidate row into the target row of `new`.
            for row_i in range(src.shape[0]):
                j = int(tgt[row_i])
                _merge_topk_distinct(new[j], cand[row_i], K)
        labels = new

    # collect the K smallest distinct finite costs across all terminal states
    flat = labels.reshape(-1)
    flat = flat[flat < INF]
    if flat.size == 0:
        return np.empty(0, dtype=np.int64)
    uniq = np.unique(flat)  # sorted ascending, distinct
    return uniq[:K]


def _merge_topk_distinct(dst_row, cand_row, K):
    """Merge candidate costs into a sorted (ascending) top-K DISTINCT row.

    ``dst_row`` is a length-K int64 array (sorted ascending, INF-padded) mutated
    in place; ``cand_row`` a length-<=K int64 array of candidate costs (may hold
    INF pads).  Keeps the K smallest DISTINCT finite values plus INF pads.
    """
    merged = np.concatenate((dst_row, cand_row))
    merged = merged[merged < INF]
    if merged.size == 0:
        return
    uniq = np.unique(merged)   # sorted ascending distinct
    take = uniq[:K]
    dst_row[: take.size] = take
    dst_row[take.size :] = INF


# --------------------------------------------------------------------------- #
# §6  public entry points
# --------------------------------------------------------------------------- #
def solve_uc_crosscheck(inst):
    """C* = exhaustive joint-automaton DP minimum total cost (int).

    Raises AssertionError if the instance admits no legal serviceable schedule
    (a well-formed §3 instance is guaranteed feasible by generator invariants,
    so infeasibility here signals a malformed instance)."""
    auto = _Automaton(inst)
    best = _forward_dp_min(auto)
    assert best is not None, "instance is infeasible: no legal serviceable schedule"
    return int(best)


def crosscheck_secondbest(inst):
    """True GLOBAL runner-up cost, or None if there is no distinct runner-up.

    Global runner-up = the smallest finite cost STRICTLY greater than C* across
    ALL top-K entries of ALL joint states (SPEC §4/§7-hygiene). K = 6 for margin.
    """
    auto = _Automaton(inst)
    costs = _forward_dp_topk(auto, K=6)
    if costs.size == 0:
        return None
    c_star = int(costs[0])
    for c in costs[1:]:
        c = int(c)
        if c > c_star:
            return c
    return None


def crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05):
    """Number of DISTINCT commitment schedules with C(U) - c_star <= frac*c_disc.

    Computed from the distinct-cost labels of a top-K DP.  NOTE: this counts
    distinct-COST schedules within the band, not distinct commitment matrices;
    with distinct integer unit costs (a §3 generator invariant) distinct total
    costs are the operative plausible-schedule discriminant used by gate G-A.
    Uses a larger K so the band is not truncated for shallow-gap instances.
    """
    threshold = c_star + int(np.floor(frac * c_disc))
    # Use a K large enough that we do not clip the plausible band. Grow K until
    # either (i) some distinct cost exceeds the threshold (so the band is fully
    # contained and the count is exact), or (ii) growing K stops yielding more
    # distinct costs (the whole feasible set has been enumerated).
    auto = _Automaton(inst)
    K = 8
    prev_size = -1
    while True:
        costs = _forward_dp_topk(auto, K=K)
        within = costs[costs <= threshold]
        if costs.size == 0:
            return 0
        if within.size < costs.size:
            # a distinct cost lies beyond the band -> the band is fully counted.
            return int(within.size)
        if costs.size == prev_size:
            # doubling K did not surface any new distinct cost: the feasible set
            # is exhausted and every distinct cost is within band -> exact count.
            return int(within.size)
        prev_size = costs.size
        K *= 2
        if K > 4096:
            # defensive cap; extremely unlikely for G<=5 instances.
            return int(within.size)


def crosscheck_certificate(inst, c_star):
    """Assert the exhaustive-DP minimum equals c_star (SPEC §4-CERTIFICATES c).

    EXACT integer equality — this env is zero-tolerance. Raises AssertionError
    on any mismatch."""
    dp_min = solve_uc_crosscheck(inst)
    assert dp_min == c_star, (
        f"DP cross-check disagreement: dp_min={dp_min} != c_star={c_star} "
        f"(delta={dp_min - c_star})"
    )
    return None


# --------------------------------------------------------------------------- #
# §4-BOUNDARY  residual arithmetic (the canonical UC off-by-one) + coverage
# --------------------------------------------------------------------------- #
def boundary_residual(init_on, init_hours, min_up, min_down):
    """The one arithmetic applied to every §4-BOUNDARY row (pinned verbatim).

    residual = max(0, (min_up if init_on==1 else min_down) - init_hours)
    The unit is forced into its INIT status for the half-open t-index set
    [0, residual); the first legal toggle hour is `residual`.
    """
    return max(0, (min_up if init_on == 1 else min_down) - init_hours)


def _first_legal_toggle_hour_via_automaton(init_on, init_hours, min_up, min_down):
    """Simulate the per-unit automaton (hold each hour) and return the first
    hour at which a toggle out of the init status is legal.

    This is the DP's OWN view of the boundary — independent of the residual
    formula — so agreement between the two is a genuine cross-check of the
    automaton timer semantics against §4-BOUNDARY.
    """
    u = {
        "min_up": min_up,
        "min_down": min_down,
        "init_on": init_on,
        "init_hours": init_hours,
    }
    cap = _unit_cap(u)
    s = _unit_seed_state(u)
    toggle_status = 1 - init_on
    for t in range(0, cap + 2):  # cap+2 hours is always enough to clear residual
        if _unit_transition(s, toggle_status, u) is not None:
            return t
        # hold this hour
        s = _unit_transition(s, init_on, u)
    return None


# The 9-row §4-BOUNDARY table encoded as data.
# (init_on, init_hours, min_up, min_down, T, expected_first_legal_toggle_hour,
#  forced_set_within_horizon)
_BOUNDARY_ROWS = [
    # init_on, init_hours, min_up, min_down, T, first_toggle, forced_set
    (1, 1, 3, 2, 4, 2, {0, 1}),   # spike min-UP residue row  (residual=2)
    (0, 1, 2, 3, 4, 2, {0, 1}),   # spike min-DOWN residue row (residual=2)
    (1, 2, 3, 3, 4, 1, {0}),      # v1 corrected flagship      (residual=1)
    (0, 2, 3, 3, 4, 1, {0}),      #                            (residual=1)
    (1, 3, 3, 2, 4, 0, set()),    # residual=0, free at hour 0
    (0, 5, 2, 3, 4, 0, set()),    # residual=0, free at hour 0
    (1, 1, 1, 1, 4, 0, set()),    # min_up==min_down==1 degenerate, residual=0
    (1, 0, 3, 3, 4, 3, {0, 1, 2}),  # fresh init, forced ON 0-2, first OFF hour 3
    (1, 1, 3, 3, 3, 2, {0, 1}),   # end-of-horizon T=3: forces {0,1}
]


def assert_boundary_table():
    """Reproduce EVERY §4-BOUNDARY row as an internal assert (SPEC §4/§6).

    For each row we check, independently:
      * the residual formula,
      * the forced t-index set within the horizon,
      * the first legal toggle hour as SIMULATED BY THE AUTOMATON.
    """
    for (init_on, init_hours, min_up, min_down, T,
         first_toggle, forced_set) in _BOUNDARY_ROWS:
        residual = boundary_residual(init_on, init_hours, min_up, min_down)

        # first legal toggle hour = residual (SPEC §4-BOUNDARY).
        assert residual == first_toggle, (
            f"residual {residual} != expected first-toggle {first_toggle} "
            f"for row {(init_on, init_hours, min_up, min_down)}"
        )

        # forced t-index set within the horizon = [0, residual) intersect [0, T).
        expected_forced = set(range(min(residual, T)))
        assert expected_forced == forced_set, (
            f"forced set {expected_forced} != table {forced_set} "
            f"for row {(init_on, init_hours, min_up, min_down, T)}"
        )

        # automaton's own first-legal-toggle hour must match the residual.
        auto_hour = _first_legal_toggle_hour_via_automaton(
            init_on, init_hours, min_up, min_down
        )
        assert auto_hour == residual, (
            f"automaton first-toggle {auto_hour} != residual {residual} "
            f"for row {(init_on, init_hours, min_up, min_down)}"
        )
    return True


# Run the boundary coverage assertions at import time so the fixture is a hard
# oracle every consumer of this module inherits (cheap: 9 tiny rows).
assert_boundary_table()


# --------------------------------------------------------------------------- #
# Diagnostics helper (used by the smoke test; not a graded entry point)
# --------------------------------------------------------------------------- #
def joint_state_count(inst):
    """Number of joint automaton states allocated for this instance."""
    return _Automaton(inst).n_joint
