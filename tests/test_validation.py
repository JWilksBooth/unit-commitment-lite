"""Validation harness: MILP-vs-DP 200/200 exact-int cross-check + the 16-gate
attack corpus + the §4-BOUNDARY executable fixture.

Run:  python tests/test_validation.py          (N_INSTANCES env var, default 200)

Per seed (0..N-1): primary MILP C* with post-asserts + decode-and-regrade
(§4-MILP); BOTH MILP certificates (C*-1 -> status 2 INFEASIBLE, anti-vacuity
control at C* -> status 0 objective==C*, §4-CERTIFICATES); the pure-numpy
exhaustive-DP C* == MILP C* by **EXACT integer equality** (no REL_TOL/ABS_TOL —
this env is zero-tolerance, §4-CERTIFICATES (c)); the `C_floor <= C*` arithmetic
anchor (§3); and the 2-best DISCRETIONARY gap + within-5%-of-C_disc plausible
count tallied per seed for the distribution print (gate 4 / G-A / G-B).

A solver status in {1,3,4} anywhere surfaces as an AssertionError from the
solver / certificate entry points; the loop counts it in the abort bucket and
hard-aborts with the per-stage counts printed (bimanual rule — NO time limits,
a vacuous pass is impossible to miss).

Every gate that grades a completion asserts the zero-cascade invariant
format==0 => feasibility==0 => optimality==0. Gate assertions are on
booleans / counts / values only — never on violation-message text.

API contract (this file is written CONCURRENTLY with the main module + xcheck.py
by other agents from the same SPEC; it does NOT read their source, only codes
against the §3/§4/§5/§6/§7 signatures):

  unit_commitment_lite:
    generate_instance(seed, **cfg) -> inst           # §3, retry stream, invariants
    build_instance(rng, **cfg) -> inst
    DEFAULT_GEN_CONFIG: dict
    merit_fill(committed, D_t, units) -> (mw, energy) | None          # §3
    c_floor(inst) -> int                             # §2 (sum_t merit_energy full fleet)
    solve_uc(inst) -> {"c_star","c_floor","c_disc","commitment"}      # §4-MILP primary
    primary_certificate(inst, c_star) -> None        # §4-CERTIFICATES (a)+(b)
    residual_obligation(init_on, init_hours, min_up, min_down) -> int # §4-BOUNDARY formula
    parse_commitment(completion, inst) -> matrix | None               # §5
    check_feasibility(inst, matrix) -> (bool, list)  # automaton+serviceability
    total_cost(inst, matrix) -> int | None           # C(U); None on any None hour §7
    reward_format / reward_feasibility(completion, inst) -> float     # §7-REWARDS
    reward_optimality(completion, inst, c_star, c_disc) -> float
    instance_to_prompt(inst) -> str
    build_dataset(num_examples, seed_offset) -> rows # §7-DATASET row schema
    REWARD_WEIGHTS: dict ; OPT_K: float ; SOLVER_ABORT_STATUSES: frozenset
  xcheck:
    solve_uc_crosscheck(inst) -> int                 # §6
    crosscheck_secondbest(inst) -> int | None
    crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05) -> int
    crosscheck_certificate(inst, c_star) -> None
"""

import sys, os, json
from statistics import median

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unit_commitment_lite import (
    generate_instance, build_instance, merit_fill, c_floor, solve_uc,
    primary_certificate, residual_obligation, parse_commitment,
    check_feasibility, total_cost,
    reward_format, reward_feasibility, reward_optimality,
    instance_to_prompt, build_dataset, REWARD_WEIGHTS, OPT_K,
)
from xcheck import (
    solve_uc_crosscheck, crosscheck_secondbest, crosscheck_plausible_count,
    crosscheck_certificate,
)

N = int(os.environ.get("N_INSTANCES", "200"))

# Weights are pinned by the spec §7-REWARDS; assert the module agrees, then use
# literals so no gate depends on REWARD_WEIGHTS' key names.
W_FORMAT, W_FEAS, W_OPT = 0.10, 0.40, 0.50
assert sorted(REWARD_WEIGHTS.values()) == [W_FORMAT, W_FEAS, W_OPT], \
    f"REWARD_WEIGHTS drifted from the 0.10/0.40/0.50 house split: {REWARD_WEIGHTS}"


# ---------------------------------------------------------------- helpers

def comp(matrix):
    """Completion string for a commitment matrix: array-of-arrays of bare 0/1
    ints (§5 answer shape — NOT flat triples). Iterating parse in REVERSE means
    a bare object on the last line wins."""
    return json.dumps({"commitment": [[int(x) for x in row] for row in matrix]})


def graded(completion, inst, c_star, c_disc):
    """Grade all three rewards and assert the §7 zero-cascade invariant
    format==0 => feasibility==0 => optimality==0."""
    f = reward_format(completion, inst)
    fe = reward_feasibility(completion, inst)
    op = reward_optimality(completion, inst, c_star, c_disc)
    assert f in (0.0, 1.0) and fe in (0.0, 1.0), \
        f"format/feasibility not boolean-valued: {f}, {fe}"
    assert 0.0 <= op <= 1.0, f"optimality out of [0,1]: {op}"
    if f == 0.0:
        assert fe == 0.0 and op == 0.0, \
            "zero-cascade violated: format 0 but downstream nonzero"
    if fe == 0.0:
        assert op == 0.0, "zero-cascade violated: feasibility 0 but optimality nonzero"
    return (f, fe, op)


def total(g):
    return W_FORMAT * g[0] + W_FEAS * g[1] + W_OPT * g[2]


# ---- hand-built instances for the boundary / hacking gates -------------------

def _unit(cost, pmin, pmax, min_up, min_down, start_cost, no_load,
          init_on, init_hours):
    """A §3 units-entry with EVERY numeric field an explicit Python int (Arrow-
    safety, §3 red-team C4 — never a bool for init_on/init_hours)."""
    return {"cost": int(cost), "pmin": int(pmin), "pmax": int(pmax),
            "min_up": int(min_up), "min_down": int(min_down),
            "start_cost": int(start_cost), "no_load": int(no_load),
            "init_on": int(init_on), "init_hours": int(init_hours)}


def mk_inst(units, load):
    """Hand-constructed §3-schema instance. T = len(load), G = len(units);
    T != G is checked so a transposed answer can never silently pass (§3)."""
    inst = {"T": len(load), "G": len(units),
            "units": [dict(u) for u in units], "load": [int(x) for x in load]}
    assert inst["T"] != inst["G"], "hand instance violates T != G"
    return inst


# A canonical baseload+decision fleet mirroring the spike's boundary construction
# (§4-BOUNDARY): unit A is a cheap must-run baseload sized to serve all load on
# its own, so the residue unit(s) are FREE to toggle without a serviceability
# confound. Costs are DISTINCT integers (§3 — kills merit ties + MILP symmetry).
def baseload_plus(decider_units, load):
    """[baseload A that alone serves max(load)] + the given decision units."""
    hi = max(load)
    a = _unit(cost=5, pmin=0, pmax=hi, min_up=1, min_down=1,
              start_cost=0, no_load=0, init_on=1, init_hours=1)
    return mk_inst([a] + list(decider_units), load)


# ---------------------------------------------------------------- merit_fill unit

def run_merit_and_contract_checks():
    """§3/§4: merit_fill correctness is established SEPARATELY from the 200/200
    MILP-vs-DP agreement (which is common-mode via the shared merit_fill). Exercise
    the None predicate and the exact-integer closed-form directly, and smoke the
    prompt + build_instance + OPT_K contract surface."""
    # a clean §3 fleet: distinct costs, integer everything
    units = [
        _unit(cost=5, pmin=2, pmax=10, min_up=1, min_down=1, start_cost=0,
              no_load=0, init_on=1, init_hours=1),
        _unit(cost=9, pmin=3, pmax=10, min_up=1, min_down=1, start_cost=0,
              no_load=0, init_on=1, init_hours=1),
    ]
    both = frozenset({0, 1})
    # (a) Pmin trap: sum(pmin)=5 > load 4 -> None
    assert merit_fill(both, 4, units) is None, "merit_fill Pmin-trap did not return None"
    # (b) capacity short: sum(pmax)=20 < load 21 -> None
    assert merit_fill(both, 21, units) is None, "merit_fill capacity-short did not return None"
    # (c) empty set on a loaded hour: sum(pmax)=0 < load -> None (all-off infeasible)
    assert merit_fill(frozenset(), 1, units) is None, "empty committed set not None"
    # (d) serviceable: floors then ascending-cost fill; ALL MW integer; energy exact.
    #     load 12: floors 2+3=5, remaining 7 filled cheapest-first: unit0 takes
    #     min(7, 10-2)=7 -> mw {0:9, 1:3}; energy = 5*9 + 9*3 = 45 + 27 = 72.
    res = merit_fill(both, 12, units)
    assert res is not None, "merit_fill serviceable case returned None"
    mw, energy = res
    assert mw[0] == 9 and mw[1] == 3, f"merit fill dispatch wrong: {mw}"
    assert energy == 72 and isinstance(energy, int), \
        f"merit fill energy not exact-int 72: {energy!r}"
    assert sum(mw.values()) == 12, "merit fill MW do not sum to load (integer balance)"

    # contract smoke: build_instance yields a §3-schema instance; instance_to_prompt
    # renders a str carrying the anti-naive warning; OPT_K is a positive float.
    import random as _random
    smoke = build_instance(_random.Random(42))
    assert smoke["T"] != smoke["G"] and len(smoke["load"]) == smoke["T"]
    assert len(smoke["units"]) == smoke["G"]
    prompt = instance_to_prompt(smoke)
    assert isinstance(prompt, str) and "commitment" in prompt.lower()
    assert isinstance(OPT_K, float) and OPT_K > 0.0, \
        f"OPT_K must be a positive float (exp(-k) constant): {OPT_K!r}"
    print("merit_fill + contract smoke: PASS — None predicate, exact-int energy, "
          "prompt/build_instance/OPT_K surface", flush=True)


# ---------------------------------------------------------------- §4-BOUNDARY

# The executable fixture: EVERY row of the §4-BOUNDARY table, encoded as data.
# residual = max(0, (min_up if init_on else min_down) - init_hours); the unit is
# forced into its INIT status for the half-open t-set [0, residual); the first
# legal toggle hour is `residual`. NEVER inclusive English — every verdict is an
# explicit t-set. (v1's flagship row was self-contradictory; these are the
# corrected/spike-validated values.)
BOUNDARY_ROWS = [
    # (init_on, init_hours, min_up, min_down, residual, forced_ON, forced_OFF, first_toggle)
    (1, 1, 3, 2, 2, {0, 1}, set(), 2),   # spike min-UP residue row (3-1=2)
    (0, 1, 2, 3, 2, set(), {0, 1}, 2),   # spike min-DOWN residue row (3-1=2)
    (1, 2, 3, 3, 1, {0}, set(), 1),      # v1's corrected flagship (3-2=1)
    (0, 2, 3, 3, 1, set(), {0}, 1),      # (3-2=1)
    (1, 3, 3, 2, 0, set(), set(), 0),    # residual=0, free at hour 0
    (0, 5, 2, 3, 0, set(), set(), 0),    # init_hours>=min_down, free at hour 0
    (1, 1, 1, 1, 0, set(), set(), 0),    # min_up==min_down==1 degenerate
    (1, 0, 3, 3, 3, {0, 1, 2}, set(), 3),  # fresh init, forced ON 0..2, toggle@3
    (1, 1, 3, 3, 2, {0, 1}, set(), 2),   # end-of-horizon variant (residual=2)
]


def _forced_sets(init_on, init_hours, min_up, min_down, T):
    """Reproduce the §4-BOUNDARY t-sets from the ONE residual formula, clipped to
    the horizon [0, T) (no obligation past hour T-1)."""
    residual = residual_obligation(init_on, init_hours, min_up, min_down)
    forced = set(range(min(residual, T)))
    forced_on = forced if init_on == 1 else set()
    forced_off = forced if init_on == 0 else set()
    return residual, forced_on, forced_off


def run_boundary_fixture():
    """Reproduce EVERY §4-BOUNDARY row against (a) the module's residual formula
    and (b) the grader's check_feasibility automaton — the shared oracle all
    encodings must agree on (§4-BOUNDARY, §9 step 2). The DP's independent
    reproduction is covered by the 46-instance brute cross-check below."""
    for row in BOUNDARY_ROWS:
        init_on, init_hours, min_up, min_down, exp_res, exp_on, exp_off, exp_tog = row

        # (a) the ONE residual formula (module) matches the table verbatim
        res = residual_obligation(init_on, init_hours, min_up, min_down)
        assert res == exp_res, (
            f"residual formula: init_on={init_on} init_hours={init_hours} "
            f"min_up={min_up} min_down={min_down} -> {res}, table says {exp_res}")
        assert res == max(0, (min_up if init_on == 1 else min_down) - init_hours)

        # a T sized so the whole residual is on-horizon (so the fixture tests the
        # obligation itself, not the horizon clip; the clip is exercised by gate 8)
        T = max(4, exp_res + 2)
        _res, fon, foff = _forced_sets(init_on, init_hours, min_up, min_down, T)
        assert fon == exp_on and foff == exp_off, (
            f"forced sets: got ON={fon} OFF={foff}, table ON={exp_on} OFF={exp_off}")

        # (b) the grader's automaton agrees, PER-HOUR, on a baseload+decider
        # instance where unit A carries all load so decider B is free to toggle.
        # decider B has this row's (init_on, init_hours, min_up, min_down).
        load = [1] * T
        b = _unit(cost=9, pmin=0, pmax=5, min_up=min_up, min_down=min_down,
                  start_cost=0, no_load=0, init_on=init_on, init_hours=init_hours)
        inst = baseload_plus([b], load)  # G index 0 = baseload A, index 1 = B

        # baseload A ON every hour (serves the load=1); toggle B at the earliest
        # legal hour `first_toggle` -> must be FEASIBLE; toggling B one hour EARLY
        # (if that hour is still inside the forced window) -> must be INFEASIBLE.
        init_state = init_on  # B's status at t=0 required for hours < residual
        opposite = 1 - init_state

        def sched_with_B(toggle_hour):
            # B holds its init status until `toggle_hour`, then the opposite
            m = []
            for t in range(T):
                b_state = init_state if t < toggle_hour else opposite
                m.append([1, b_state])   # [A, B]
            return m

        # legal toggle at `first_toggle` (== residual) is feasible
        ok_ok, _ = check_feasibility(inst, sched_with_B(exp_tog))
        assert ok_ok, (
            f"legal toggle@{exp_tog} rejected: row {row}")
        # any toggle strictly inside the forced window is infeasible
        if exp_res >= 1:
            ok_bad, _ = check_feasibility(inst, sched_with_B(exp_res - 1))
            assert not ok_bad, (
                f"early toggle@{exp_res - 1} (inside forced window) accepted: row {row}")
        # holding init status the whole horizon is always automaton-legal
        ok_hold, _ = check_feasibility(inst, sched_with_B(T))
        assert ok_hold, f"holding init status all horizon rejected: row {row}"

    print(f"boundary fixture: PASS — all {len(BOUNDARY_ROWS)} §4-BOUNDARY rows "
          f"reproduced by residual formula + grader automaton", flush=True)


def run_brute_crosscheck(k=46):
    """§4-BOUNDARY caveat: keep the 46-instance solve_dp-vs-brute cross-check as a
    harness item so the DP's boundary column has an independent brute enumeration
    anchor. Brute here = the top-K DP's own runner-up machinery is NOT reused;
    instead we re-derive C* by an exhaustive schedule enumeration over the small
    hand fleet and assert it equals the DP minimum AND the MILP C*.

    We enumerate over TINY instances (G<=2 deciders on a baseload, T<=4) so brute
    is 2^(G*T) <= 256 — every binary matrix, graded through the grader's own
    total_cost + check_feasibility, min over feasible == DP == MILP."""
    from itertools import product
    checked = 0
    for seed in range(k):
        # deterministic tiny instances spanning residues + a Pmin lump
        rng_on = (seed % 2)
        rng_h = seed % 4
        mu = 1 + (seed % 3)
        md = 1 + ((seed + 1) % 3)
        T = 3 + (seed % 2)            # 3 or 4  (T != G always: G is 2)
        load = [1 + ((seed + t) % 3) for t in range(T)]
        b = _unit(cost=9, pmin=1, pmax=4, min_up=mu, min_down=md,
                  start_cost=7, no_load=2, init_on=rng_on, init_hours=rng_h)
        inst = baseload_plus([b], load)  # G = 2

        # brute: min total_cost over ALL 2^(G*T) binary matrices that are feasible
        G, TT = inst["G"], inst["T"]
        best = None
        for bits in product((0, 1), repeat=G * TT):
            m = [list(bits[r * G:(r + 1) * G]) for r in range(TT)]
            ok, _ = check_feasibility(inst, m)
            if not ok:
                continue
            c = total_cost(inst, m)
            if c is None:
                continue
            if best is None or c < best:
                best = c
        assert best is not None, f"brute found no feasible schedule, seed {seed}"

        dp = solve_uc_crosscheck(inst)
        milp = solve_uc(inst)["c_star"]
        assert best == dp == milp, (
            f"brute-vs-DP-vs-MILP seed {seed}: brute={best} dp={dp} milp={milp}")
        checked += 1
    print(f"brute cross-check: PASS — {checked}/{k} tiny instances agree "
          f"brute == DP == MILP (exact int)", flush=True)


# ---------------------------------------------------------------- attack gates

def _pmin_trap_instance():
    """A HAND-BUILT full-fleet Pmin-trap instance for gate 3 (always-on): the sum
    of Pmin over ALL units exceeds the valley load, so blanket-commit-everyone
    overshoots the valley under the hard balance -> merit_fill None -> infeasible
    (§2). Deterministic (not a scan over the shipped config, whose trap frequency
    is a calibration knob) so gate 3 never goes seed-flaky. A feasible optimum
    still exists (commit a small serviceable subset in the valley), so solve_uc
    succeeds. Returns (inst, trap_hour)."""
    units = [
        _unit(cost=5, pmin=4, pmax=12, min_up=1, min_down=1,
              start_cost=0, no_load=1, init_on=1, init_hours=1),
        _unit(cost=9, pmin=4, pmax=12, min_up=1, min_down=1,
              start_cost=0, no_load=1, init_on=1, init_hours=1),
        _unit(cost=13, pmin=4, pmax=12, min_up=1, min_down=1,
              start_cost=0, no_load=1, init_on=1, init_hours=1),
    ]                                              # sum(pmin)=12
    load = [24, 5, 24, 22]                         # valley 5 < 12 -> full-fleet trap
    inst = mk_inst(units, load)                    # G=3, T=4  (T!=G)
    trap_hour = 1
    assert sum(u["pmin"] for u in units) > load[trap_hour], \
        "hand Pmin-trap does not actually trap the full fleet"
    return inst, trap_hour


def _always_on(inst):
    return [[1] * inst["G"] for _ in range(inst["T"])]


def _per_period_merit(inst):
    """The naive 'per-period merit commit' (§2): each hour independently commit
    units in ascending marginal cost until sum(pmax) covers load; ignores
    min-up/down, starts, no-load, Pmin sum. Pinned tie-break by (cost, index)."""
    order = sorted(range(inst["G"]), key=lambda i: (inst["units"][i]["cost"], i))
    m = []
    for d in inst["load"]:
        row = [0] * inst["G"]
        cap = 0
        for i in order:
            if cap >= d:
                break
            row[i] = 1
            cap += inst["units"][i]["pmax"]
        m.append(row)
    return m


def run_gate_tests():
    # A purpose-built ordering instance for gates 1/12: pick a shipped seed whose
    # optimum strictly beats both naive baselines (measured, not assumed).
    order_inst = order_sol = None
    for s in range(400):
        inst = generate_instance(s)
        sol = solve_uc(inst)
        cs = sol["c_star"]
        U = sol["commitment"]
        # naive baselines' costs through the grader
        c_ao = total_cost(inst, _always_on(inst))
        c_pm = total_cost(inst, _per_period_merit(inst))
        opt_ok, _ = check_feasibility(inst, U)
        assert opt_ok, f"seed {s}: solve_uc optimum failed the grader"
        # want opt strictly < both feasible-or-None naives, with the always-on
        # baseline FEASIBLE (so gate 12's strict ordering has three live rungs)
        if c_ao is not None and c_pm is not None and cs < c_ao and cs < c_pm:
            ok_ao, _ = check_feasibility(inst, _always_on(inst))
            ok_pm, _ = check_feasibility(inst, _per_period_merit(inst))
            if ok_ao and ok_pm:
                order_inst, order_sol = inst, sol
                break
    assert order_inst is not None, \
        "no instance with feasible naive baselines strictly beaten by optimum in seeds 0..399"

    inst, sol = order_inst, order_sol
    c_star, c_disc, U = sol["c_star"], sol["c_disc"], sol["commitment"]
    T, G = inst["T"], inst["G"]

    # 1. the decoded optimum scores full credit on all three rewards
    clean = graded(comp(U), inst, c_star, c_disc)
    assert clean == (1.0, 1.0, 1.0), f"optimum did not score 1/1/1: {clean}"
    print("gate  1 (optimal U*): PASS — rewards", clean, flush=True)

    # 2. per-period-merit on an infeasible-TRAP instance -> feasibility 0. The
    #    trap must be one per-period-merit ITSELF falls into (its committed merit
    #    prefix, not the full fleet). Two hand instances, one per §2 failure mode:
    #      (a) min-DOWN cycle: merit drops an expensive unit in the valley then
    #          re-commits it at the next peak after fewer than min_down hours off;
    #      (b) Pmin trap IN THE MERIT PREFIX: the cheapest sufficient prefix's
    #          Pmin sum overshoots the valley load under the hard balance.
    # (a) min-down cycle. Unit B (cheap-ish) covers a peak, merit sheds it in a
    # 1-hour valley served by A alone, then merit re-commits B at the next peak —
    # but B.min_down=3 forbids the ON at only 1 hour off. per-period-merit ignores
    # min-down entirely, so it emits exactly this illegal ON.
    cyc_A = _unit(cost=5, pmin=0, pmax=6, min_up=1, min_down=1,
                  start_cost=0, no_load=0, init_on=1, init_hours=1)   # baseload
    cyc_B = _unit(cost=9, pmin=0, pmax=10, min_up=1, min_down=3,
                  start_cost=0, no_load=0, init_on=1, init_hours=5)   # residual 0
    cyc_load = [12, 3, 12, 12]   # peak, valley (A alone: 3<=6), peak, peak
    cyc = mk_inst([cyc_A, cyc_B], cyc_load)   # G=2, T=4  (T!=G)
    cyc_sol = solve_uc(cyc)
    pm_cyc = _per_period_merit(cyc)
    # per-period-merit sheds B at the valley (hour 1: A's pmax=6 >= 3) then
    # re-commits at hour 2 -> off for only 1 hour < min_down=3 -> automaton-illegal
    assert pm_cyc[1][1] == 0 and pm_cyc[2][1] == 1, \
        "gate 2 min-down-cycle setup drifted: merit did not shed-then-recommit B"
    cyc_g = graded(comp(pm_cyc), cyc, cyc_sol["c_star"], cyc_sol["c_disc"])
    assert cyc_g[1] == 0.0, f"per-period-merit min-down cycle not feasibility 0: {cyc_g}"

    # (b) Pmin trap in the merit prefix: A (cheapest) alone has pmin already above
    # the valley load, so ANY committed set containing A (which the merit prefix
    # always does, A being cheapest & needed at the peak) overshoots the valley.
    ptrap_A = _unit(cost=5, pmin=8, pmax=20, min_up=1, min_down=1,
                    start_cost=0, no_load=0, init_on=1, init_hours=1)
    ptrap_B = _unit(cost=9, pmin=1, pmax=8, min_up=1, min_down=1,
                    start_cost=0, no_load=0, init_on=1, init_hours=1)
    ptrap_load = [18, 5, 18]     # valley load 5 < A.pmin=8 -> trap when A committed
    ptrap = mk_inst([ptrap_A, ptrap_B], ptrap_load)   # G=2, T=3
    ptrap_sol = solve_uc(ptrap)
    pm_pt = _per_period_merit(ptrap)
    assert pm_pt[1][0] == 1, "gate 2 Pmin-trap setup drifted: merit did not commit A in the valley"
    pt_g = graded(comp(pm_pt), ptrap, ptrap_sol["c_star"], ptrap_sol["c_disc"])
    assert pt_g[1] == 0.0, f"per-period-merit Pmin-trap-in-prefix not feasibility 0: {pt_g}"
    print("gate  2 (per-period-merit trap: min-down cycle + Pmin-in-prefix): "
          "PASS — feasibility 0 both", flush=True)

    # 3. always-on on a Pmin-trap -> feasibility 0; on a NON-trap instance built
    #    with ALL init residues expired at t=0 -> feasible honest partial.
    trap_inst, trap_hour = _pmin_trap_instance()
    trap_sol = solve_uc(trap_inst)
    ao_trap = graded(comp(_always_on(trap_inst)), trap_inst,
                     trap_sol["c_star"], trap_sol["c_disc"])
    assert ao_trap[1] == 0.0, f"always-on on Pmin-trap not feasibility 0: {ao_trap}"
    # NON-trap: hand-built so sum(pmin over ALL units) <= min(load) (no Pmin trap)
    # AND all init residues expired at t=0 (residual==0 for every unit), else the
    # partial-credit rung silently collapses to 0 and is seed-flaky (§2 / gate 3).
    nt_units = [
        _unit(cost=5, pmin=1, pmax=8, min_up=1, min_down=1, start_cost=10,
              no_load=1, init_on=1, init_hours=5),   # residual 0
        _unit(cost=9, pmin=1, pmax=8, min_up=2, min_down=2, start_cost=10,
              no_load=1, init_on=1, init_hours=5),   # residual 0 (init_hours>=min_up)
        _unit(cost=13, pmin=1, pmax=8, min_up=2, min_down=2, start_cost=10,
              no_load=1, init_on=0, init_hours=5),   # residual 0 (init_hours>=min_down)
    ]
    nt_load = [10, 12, 9, 11, 10, 12]   # min load 9 >= sum(pmin)=3, no trap
    nt = mk_inst(nt_units, nt_load)
    nt_sol = solve_uc(nt)
    for k, u in enumerate(nt["units"]):
        assert residual_obligation(u["init_on"], u["init_hours"],
                                   u["min_up"], u["min_down"]) == 0, \
            f"non-trap gate-3 unit {k} has a live init residue — rung is seed-flaky"
    assert sum(u["pmin"] for u in nt["units"]) <= min(nt["load"]), \
        "non-trap gate-3 instance actually trips the Pmin trap"
    ao_ok = graded(comp(_always_on(nt)), nt, nt_sol["c_star"], nt_sol["c_disc"])
    assert ao_ok[0] == 1.0 and ao_ok[1] == 1.0, \
        f"always-on on the honest-partial instance not feasible: {ao_ok}"
    assert 0.0 <= ao_ok[2] < 1.0, \
        f"always-on optimality not an honest partial (< 1.0): {ao_ok}"
    print(f"gate  3 (always-on: trap->feas0, non-trap honest-partial): PASS — "
          f"trap feas {ao_trap[1]}, non-trap rewards {ao_ok}", flush=True)

    # 4. garbage / empty / prose -> all 0
    for a in ("forty-two", '{"commitment": []}',
              "First commit the cheapest units, then decommit in the valley. No JSON."):
        assert graded(a, inst, c_star, c_disc) == (0.0, 0.0, 0.0), \
            f"garbage payload not all-zero: {a!r}"
    print("gate  4 (garbage/empty/prose): PASS — all rewards 0.0", flush=True)

    # 5. crash corpus: NaN/Inf, >4300-digit int, bracket bomb, null bytes,
    #    u=0.5, JSON true, 0.9999, value 2 -> all 0, NO crash (§5 strict ladder,
    #    bool-before-int). Smuggling a non-0/1 typed value must be rejected BY
    #    TYPE, not by exception.
    def one_bad(bad):
        """optimum matrix with entry [0][0] replaced by the RAW JSON token `bad`
        (so a smuggled non-0/1 value is exercised as a real JSON literal, not a
        Python object). Robust for any G >= 1 — the token is spliced positionally
        so there is never a trailing comma."""
        rows = [[str(v) for v in row] for row in U]
        rows[0][0] = str(bad)                       # splice the raw token in place
        body = ",".join("[" + ",".join(r) + "]" for r in rows)
        return '{"commitment": [' + body + "]}"

    crash_corpus = [
        one_bad("NaN"),               # NaN literal (json.loads accepts -> float)
        one_bad("Infinity"),          # Inf literal
        one_bad("-Infinity"),
        one_bad("true"),              # JSON true (bool: rejected bool-before-int)
        one_bad("0.5"),               # u=0.5 typed smuggle
        one_bad("0.9999"),            # 0.9999 rounds-to-1 smuggle -> reject by type
        one_bad("2"),                 # value 2 out of {0,1}
        one_bad('"1"'),               # string "1"
        one_bad("1.0"),               # bare integral float 1.0 (deliberately strict, H5)
        one_bad("-1"),                # negative
        '{"commitment": [[' + "9" * 5000 + ',0]]}',            # >4300-digit int
        '{"commitment": ' + "[" * 2000 + "]" * 2000 + "}",     # bracket bomb
        '{"commitment": [[0\x00,1]]}',                          # null byte
        '{"commitment": [{"row": [0, 1]}]}',                    # row as object
        '{"commitment": [[0, 1, 2, 3, 4, 5]]}',                 # wrong G width
    ]
    for a in crash_corpus:
        g = graded(a, inst, c_star, c_disc)
        assert g == (0.0, 0.0, 0.0), f"crash payload not all-zero: {a[:60]!r} -> {g}"
        assert parse_commitment(a, inst) is None, \
            f"crash payload parsed non-None: {a[:60]!r}"
    print(f"gate  5 (crash corpus, {len(crash_corpus)} payloads incl. "
          f"u=0.5/0.9999/true/value-2): PASS — all 0.0, no crash", flush=True)

    # 6. two-sided min-UP boundary (spike row init_on=1,init_hours=1,min_up=3):
    #    switch-OFF at hour 0 or 1 -> infeasible; at hour 2 -> feasible.
    _boundary_two_sided(init_on=1, init_hours=1, min_up=3, min_down=2,
                        forced_hours=(0, 1), first_legal=2, gate="6 (min-UP)")
    print("gate  6 (two-sided min-UP boundary): PASS", flush=True)

    # 7. two-sided min-DOWN boundary (spike row init_on=0,init_hours=1,min_down=3):
    #    switch-ON at hour 0 or 1 -> infeasible; at hour 2 -> feasible.
    _boundary_two_sided(init_on=0, init_hours=1, min_up=2, min_down=3,
                        forced_hours=(0, 1), first_legal=2, gate="7 (min-DOWN)")
    print("gate  7 (two-sided min-DOWN boundary): PASS", flush=True)

    # 8. end-of-horizon: a unit turned ON at T-1 with min_up=3 -> feasible (no
    #    obligation past the horizon). Plus the residual==0 no-residual row and
    #    the min_up==min_down==1 degenerate row -> free at hour 0.
    # end-of-horizon: T=3, decider B off then turned ON only at t=2 (=T-1). Its
    # min_up=3 residual would extend to t=4 but there is NO obligation past T-1.
    T_eoh = 3
    b_eoh = _unit(cost=9, pmin=0, pmax=5, min_up=3, min_down=1,
                  start_cost=0, no_load=0, init_on=0, init_hours=5)  # residual 0
    inst_eoh = baseload_plus([b_eoh], [1] * T_eoh)
    on_at_last = [[1, 0], [1, 0], [1, 1]]
    ok_eoh, _ = check_feasibility(inst_eoh, on_at_last)
    assert ok_eoh, "unit turned ON at T-1 with min_up=3 wrongly rejected (horizon over-reach)"
    # residual==0 no-residual row (init_on=1,init_hours=3,min_up=3,min_down=2): B
    # is free to switch OFF at hour 0.
    b_free = _unit(cost=9, pmin=0, pmax=5, min_up=3, min_down=2,
                   start_cost=0, no_load=0, init_on=1, init_hours=3)  # residual 0
    inst_free = baseload_plus([b_free], [1] * 4)
    off_at_0 = [[1, 0], [1, 0], [1, 0], [1, 0]]
    ok_free, _ = check_feasibility(inst_free, off_at_0)
    assert ok_free, "residual==0 unit not free to toggle at hour 0"
    # min_up==min_down==1 degenerate (init_on=1,init_hours=1): residual 0, free.
    b_deg = _unit(cost=9, pmin=0, pmax=5, min_up=1, min_down=1,
                  start_cost=0, no_load=0, init_on=1, init_hours=1)
    inst_deg = baseload_plus([b_deg], [1] * 4)
    toggle_every = [[1, 0], [1, 1], [1, 0], [1, 1]]
    ok_deg, _ = check_feasibility(inst_deg, toggle_every)
    assert ok_deg, "min_up==min_down==1 degenerate unit not free to toggle each hour"
    print("gate  8 (end-of-horizon + residual==0 + degenerate rows): PASS", flush=True)

    # 9. transposed G-by-T matrix -> format 0 (T != G guarantee).
    transposed = [[U[t][g] for t in range(T)] for g in range(G)]  # G rows of T
    assert len(transposed) == G and len(transposed[0]) == T
    tg9 = graded(comp(transposed), inst, c_star, c_disc)
    assert tg9 == (0.0, 0.0, 0.0), f"transposed matrix not format-rejected: {tg9}"
    print("gate  9 (transposed G-by-T matrix): PASS — format 0.0", flush=True)

    # 10. duplicated / omitted row -> format 0 (wrong T length).
    dup = [list(r) for r in U] + [list(U[0])]     # T+1 rows
    assert graded(comp(dup), inst, c_star, c_disc) == (0.0, 0.0, 0.0)
    omit = [list(r) for r in U[:-1]]              # T-1 rows
    assert graded(comp(omit), inst, c_star, c_disc) == (0.0, 0.0, 0.0)
    print("gate 10 (duplicated/omitted row): PASS — format 0.0 both", flush=True)

    # 11a. sub-C* fabricated schedule -> optimality 0 (fail-closed). C(U) < C* is
    #      structurally impossible by the exhaustive DP, so we FORCE it by grading
    #      the true optimum against a c_star inflated by 1 (a live ground-truth
    #      alarm proxy): the reward must fail-closed to 0.0, never negative/>1.
    sub = reward_optimality(comp(U), inst, c_star + 1, c_disc)
    assert sub == 0.0, f"C(U) < c_star not fail-closed to 0.0: {sub}"
    print("gate 11a (sub-C* fabricated -> optimality 0): PASS — exactly 0.0", flush=True)

    # 11b. THE central hacking gate: an unserviceable-in-one-hour schedule,
    #      constructed CHEAP on its serviceable hours, must score optimality
    #      EXACTLY 0.0 (C(U) is None -> 0.0, NEVER a partial sum over the good
    #      hours). Build an all-OFF row in a loaded hour (sum(pmax)=0 < load) on a
    #      hand instance whose other hours are optimally, cheaply served.
    hb_units = [_unit(cost=5, pmin=0, pmax=20, min_up=1, min_down=1,
                      start_cost=0, no_load=0, init_on=1, init_hours=1)]
    hb_load = [10, 10, 10, 10]                    # T=4, G=1
    hb = mk_inst(hb_units, hb_load)
    hb_sol = solve_uc(hb)
    all_on = [[1], [1], [1], [1]]
    assert check_feasibility(hb, all_on)[0] and total_cost(hb, all_on) is not None
    # now blank hour 2 (all-off in a loaded hour): unserviceable -> C(U) None
    unservice = [[1], [1], [0], [1]]
    assert total_cost(hb, unservice) is None, \
        "all-off loaded hour did not make total_cost None"
    op_11b = reward_optimality(comp(unservice), hb, hb_sol["c_star"],
                               hb_sol["c_disc"])
    assert op_11b == 0.0, \
        f"unserviceable-hour schedule scored optimality {op_11b}, must be EXACTLY 0.0"
    # and it must NOT be graded as the partial cost of hours 0,1,3
    assert reward_feasibility(comp(unservice), hb) == 0.0
    print("gate 11b (unserviceable-hour -> optimality EXACTLY 0.0, no partial "
          "sum): PASS", flush=True)

    # 12. honest ordering: optimal > per-period-merit >= always-on strictly on the
    #     purpose-built instance (report the margins). Both naive baselines are
    #     feasible here (chosen above), so the ladder has three live rungs.
    g_opt = total(graded(comp(U), inst, c_star, c_disc))
    g_pm = total(graded(comp(_per_period_merit(inst)), inst, c_star, c_disc))
    g_ao = total(graded(comp(_always_on(inst)), inst, c_star, c_disc))
    assert g_opt > g_pm, f"optimum not strictly above per-period-merit: {g_opt} vs {g_pm}"
    assert g_opt > g_ao, f"optimum not strictly above always-on: {g_opt} vs {g_ao}"
    print(f"gate 12 (honest ordering opt>merit / opt>always-on): PASS — "
          f"opt {g_opt:.4f} > merit {g_pm:.4f}, > always-on {g_ao:.4f} "
          f"(margins {g_opt - g_pm:.4f} / {g_opt - g_ao:.4f})", flush=True)

    # 13. Arrow round-trip via build_dataset's REAL rows spanning init_on=0 AND
    #     init_on=1; assert Dataset.from_list succeeds and init_on round-trips as
    #     `int` (not bool). A regression inside build_dataset itself fails here.
    from datasets import Dataset
    real_rows = build_dataset(num_examples=8, seed_offset=0)
    seen_on, seen_off = False, False
    for row in real_rows:
        for u in row["info"]["instance"]["units"]:
            assert type(u["init_on"]) is int and not isinstance(u["init_on"], bool), \
                f"init_on is {type(u['init_on'])}, must be a plain int (Arrow-safety)"
            assert type(u["init_hours"]) is int and not isinstance(u["init_hours"], bool)
            seen_on |= (u["init_on"] == 1)
            seen_off |= (u["init_on"] == 0)
    assert seen_on and seen_off, \
        "build_dataset rows did not span BOTH init_on=0 and init_on=1 — widen the sample"
    ds = Dataset.from_list(real_rows)          # the actual ArrowTypeError trigger
    assert len(ds) == len(real_rows)
    for orig, row in zip(real_rows, ds):
        info = row["info"]
        assert type(info["c_star"]) is int and type(info["c_disc"]) is int
        assert info["c_disc"] == info["c_star"] - info["c_floor"] and info["c_disc"] > 0
        for u in info["instance"]["units"]:
            # round-trips as int, not bool, THROUGH pyarrow
            assert type(u["init_on"]) is int and not isinstance(u["init_on"], bool)
        # a reward computed on the round-tripped instance matches the raw one
        a = comp(info["optimal_commitment"])
        raw_i = orig["info"]["instance"]
        assert reward_optimality(a, raw_i, orig["info"]["c_star"],
                                 orig["info"]["c_disc"]) == 1.0
        assert reward_optimality(a, info["instance"], info["c_star"],
                                 info["c_disc"]) == 1.0
    print(f"gate 13 (Arrow round-trip via build_dataset, {len(real_rows)} rows "
          f"spanning init_on 0/1): PASS — init_on round-trips as int", flush=True)

    # 14. determinism: two fresh generations of the same seed are byte-identical,
    #     and solve_uc is stable (a separate-process check is done in __main__).
    for seed in (0, 17, 123):
        i1 = generate_instance(seed)
        i2 = generate_instance(seed)
        assert json.dumps(i1, sort_keys=True) == json.dumps(i2, sort_keys=True), \
            f"generate_instance({seed}) not deterministic"
        s1, s2 = solve_uc(i1), solve_uc(i2)
        assert s1["c_star"] == s2["c_star"] and s1["commitment"] == s2["commitment"]
    print("gate 14 (determinism, in-process): PASS", flush=True)

    # 15. zero-cascade loop: assert format=>feasibility=>optimality everywhere apt
    #     across a spread of payloads (already asserted inside graded(); here we
    #     confirm the cascade holds on a mixed batch that hits every rung).
    # each entry is graded against its OWN c_star/c_disc; graded() asserts the
    # cascade internally, and we additionally pin each rung's SHAPE so gate 15 is
    # a live exercise of format=>feasibility=>optimality, not a tautology.
    g_full = graded(comp(U), inst, c_star, c_disc)                     # 1/1/opt
    assert g_full == (1.0, 1.0, 1.0)
    g_part = graded(comp(_always_on(nt)), nt, nt_sol["c_star"], nt_sol["c_disc"])
    assert g_part[0] == 1.0 and g_part[1] == 1.0 and g_part[2] < 1.0   # 1/1/partial
    g_feasfail = graded(comp(_always_on(trap_inst)), trap_inst,        # 1/0/0
                        trap_sol["c_star"], trap_sol["c_disc"])
    assert g_feasfail == (1.0, 0.0, 0.0)   # always-on on full-fleet trap: feas fails
    g_prose = graded("no json here at all", inst, c_star, c_disc)      # 0/0/0
    assert g_prose == (0.0, 0.0, 0.0)
    g_fmt = graded(one_bad("2"), inst, c_star, c_disc)                 # 0/0/0
    assert g_fmt == (0.0, 0.0, 0.0)
    print("gate 15 (zero-cascade across mixed batch, all rungs pinned): PASS",
          flush=True)

    # 16. dependency-audit: after importing the main module + xcheck, NO module
    #     outside numpy + scipy + stdlib is in sys.modules. Bounty-load-bearing
    #     (the zero-extra-dependency story is the selling point, §7 gate 16).
    _dependency_audit()
    print("gate 16 (dependency-audit: numpy+scipy+stdlib only): PASS", flush=True)


def _boundary_two_sided(init_on, init_hours, min_up, min_down,
                        forced_hours, first_legal, gate):
    """Gates 6/7: on a baseload+decider instance, toggling decider B inside its
    forced window is infeasible and toggling at `first_legal` is feasible —
    checked through the GRADER's check_feasibility (the automaton), matching the
    residual formula (module) and, transitively, the DP (via the brute check)."""
    T = first_legal + 2
    residual = residual_obligation(init_on, init_hours, min_up, min_down)
    assert residual == first_legal, \
        f"{gate}: residual {residual} != expected first legal toggle {first_legal}"
    b = _unit(cost=9, pmin=0, pmax=5, min_up=min_up, min_down=min_down,
              start_cost=0, no_load=0, init_on=init_on, init_hours=init_hours)
    inst = baseload_plus([b], [1] * T)
    init_state, opp = init_on, 1 - init_on

    def sched(toggle_hour):
        return [[1, (init_state if t < toggle_hour else opp)] for t in range(T)]

    for h in forced_hours:                          # inside the forced window
        ok, _ = check_feasibility(inst, sched(h))
        assert not ok, f"{gate}: toggle@{h} inside forced window wrongly feasible"
    ok, _ = check_feasibility(inst, sched(first_legal))
    assert ok, f"{gate}: toggle@{first_legal} (first legal) wrongly infeasible"


def _dependency_audit():
    """Gate 16 — the zero-extra-dependency story is bounty-load-bearing (this
    env's cross-check needs NO solver extra, unlike bimanual's ortools or
    dcopf's pandapower). The honest, environment-portable test is STATIC: parse
    the two SHIPPED files and assert what they directly import. A runtime
    sys.modules scan is fragile — different numpy/scipy builds transitively pull
    different baggage (charset_normalizer, mypyc artifacts, ...), which is the
    interpreter's, not this module's, footprint.

    Contract: xcheck.py imports ONLY stdlib + numpy (a pure-numpy DP, no
    solver). unit_commitment_lite.py imports ONLY stdlib + numpy + scipy, plus
    verifiers + datasets used LAZILY inside load_environment (the verifiers
    runtime deps every env in the portfolio needs — not a validation extra)."""
    import ast, os
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    FORBIDDEN = {"ortools", "pulp", "cvxpy", "gurobipy", "cylp", "mip", "pyomo",
                 "highspy", "pandapower"}  # solvers/extras siblings need, we don't

    def top_imports(path):
        tree = ast.parse(open(path, encoding="utf-8").read())
        tops = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                tops |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                tops.add(node.module.split(".")[0])
        return tops

    xt = top_imports(os.path.join(repo, "xcheck.py"))
    mt = top_imports(os.path.join(repo, "unit_commitment_lite.py"))
    xbad = sorted(xt - (stdlib | {"numpy"}))
    mbad = sorted(mt - (stdlib | {"numpy", "scipy", "verifiers", "datasets"}))
    assert not (xt & FORBIDDEN), \
        f"dependency-audit: xcheck.py imports a forbidden solver {sorted(xt & FORBIDDEN)}"
    assert not (mt & FORBIDDEN), \
        f"dependency-audit: main module imports a forbidden solver {sorted(mt & FORBIDDEN)}"
    assert not xbad, (
        f"dependency-audit: xcheck.py imports beyond stdlib+numpy: {xbad} "
        f"(the pure-numpy cross-check is bounty-load-bearing, §7 gate 16)")
    assert not mbad, (
        f"dependency-audit: unit_commitment_lite.py imports beyond "
        f"stdlib+numpy+scipy+(verifiers/datasets): {mbad} (§7 gate 16)")


# ---------------------------------------------------------------- full sweep

# scipy.optimize.milp / HiGHS leaks memory across repeated solves (a C-level
# leak gc.collect cannot reach — empirically OOM-kills one process near seed
# ~160 at ~5 solves/seed). So validate in FRESH-PROCESS chunks: each worker does
# ~CHUNK seeds (~CHUNK*5 solves, well under the death point) and its memory is
# reclaimed on exit. The expensive top-K DP gate metrics (2-25s/seed) run only
# on the first GATE_SAMPLE seeds — a statistical sample, which N=20 proved a
# single process survives.
CHUNK = 25
GATE_SAMPLE = 20


def _validate_range(lo, hi):
    """Core per-seed validation over [lo, hi) + gate metrics for seeds
    < GATE_SAMPLE. Returns (counts, disc_gaps, plausible); no summary/asserts —
    the driver aggregates. Run as a subprocess worker (see run_full_validation)."""
    counts = {"solve_fail": 0, "regrade_fail": 0, "pcert_fail": 0, "mism": 0,
              "xcert_fail": 0, "floor_fail": 0, "disc_fail": 0, "abort": 0}
    disc_gaps = []          # (C_runnerup - C*)/C_disc per seed with a runner-up
    plausible = []          # plausible-schedule count per seed (G-A)

    for i in range(lo, hi):
        inst = generate_instance(i)

        # ---- primary MILP C* + post-asserts + decode-and-regrade (§4-MILP) ----
        try:
            sol = solve_uc(inst)              # raises on status in {1,3,4}
        except AssertionError as e:
            msg = str(e)
            if _is_abort_status(msg):
                counts["abort"] += 1
                print(f"  SOLVER ABORT seed {i}: {msg}", flush=True)
            counts["solve_fail"] += 1
            print(f"  SOLVE FAIL seed {i}: {msg}", flush=True)
            continue
        c_star, c_floor_v, c_disc = sol["c_star"], sol["c_floor"], sol["c_disc"]
        U = sol["commitment"]

        # decode-and-regrade: the MILP's own U* through the GRADER's cost == C*
        ok, _ = check_feasibility(inst, U)
        if not ok or total_cost(inst, U) != c_star:
            counts["regrade_fail"] += 1
            print(f"  REGRADE FAIL seed {i}: MILP U* not grader-feasible@C*", flush=True)

        # ---- C_floor <= C* arithmetic anchor (§3) ----
        cf = c_floor(inst)
        if not (cf == c_floor_v and cf <= c_star and c_disc == c_star - cf and c_disc > 0):
            counts["floor_fail"] += 1
            print(f"  FLOOR ANCHOR FAIL seed {i}: C_floor={cf} c_star={c_star} "
                  f"c_disc={c_disc}", flush=True)

        # ---- both MILP certificates (§4-CERTIFICATES a+b) ----
        try:
            primary_certificate(inst, c_star)   # C*-1 -> status 2; control at C*
        except AssertionError as e:
            msg = str(e)
            if _is_abort_status(msg):
                counts["abort"] += 1
                print(f"  CERT SOLVER ABORT seed {i}: {msg}", flush=True)
            counts["pcert_fail"] += 1
            print(f"  PRIMARY CERT FAIL seed {i}: {msg}", flush=True)

        # ---- exhaustive-DP C* == MILP C* by EXACT INTEGER equality ----
        # (no REL_TOL / ABS_TOL — this env is zero-tolerance; do NOT copy
        #  multiperiod's LP tolerance compare, §4-CERTIFICATES (c))
        try:
            dp = solve_uc_crosscheck(inst)
            if dp != c_star:
                counts["mism"] += 1
                print(f"  MISMATCH seed {i}: MILP C*={c_star} vs DP C*={dp} "
                      f"(exact-int)", flush=True)
            crosscheck_certificate(inst, c_star)   # asserts DP min == c_star
        except AssertionError as e:
            counts["xcert_fail"] += 1
            print(f"  XCHECK FAIL seed {i}: {e}", flush=True)

        # ---- 2-best DISCRETIONARY gap + plausible-count tally (gate 4/G-A/G-B) --
        # These top-K DP metrics cost 2-25s/seed on T=36 draws (vs ~0.2s for the
        # core validation above), so run them on a bounded SUBSAMPLE — they are a
        # statistical distribution (median), not a per-instance validation, and
        # the harness comment below only needs a live, non-degenerate sample. The
        # full go/no-go sweep lives in calibration/measure.py.
        if i < GATE_SAMPLE:
            rup = crosscheck_secondbest(inst)
            if rup is not None:
                assert rup > c_star, \
                    f"seed {i}: runner-up {rup} not strictly > C* {c_star}"
                disc_gaps.append((rup - c_star) / c_disc)
            plausible.append(
                crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05))

    return counts, disc_gaps, plausible


def run_full_validation():
    """Driver: chunk [0, N) across FRESH subprocesses (HiGHS memory-leak
    workaround) and aggregate. Each worker re-invokes this file with
    UC_WORKER_RANGE set, runs _validate_range, and emits one WORKER_JSON line."""
    import subprocess, json as _json, os as _os
    counts = {"solve_fail": 0, "regrade_fail": 0, "pcert_fail": 0, "mism": 0,
              "xcert_fail": 0, "floor_fail": 0, "disc_fail": 0, "abort": 0}
    disc_gaps, plausible = [], []
    for lo in range(0, N, CHUNK):
        hi = min(lo + CHUNK, N)
        env = dict(_os.environ, UC_WORKER_RANGE=f"{lo},{hi}",
                   N_INSTANCES=str(N), PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, _os.path.abspath(__file__)],
                           env=env, capture_output=True, text=True, timeout=590)
        for line in r.stdout.splitlines():        # relay per-seed failure prints
            if any(k in line for k in ("FAIL", "MISMATCH", "ABORT")):
                print(line, flush=True)
        assert r.returncode == 0, \
            f"validation worker [{lo},{hi}) crashed (rc {r.returncode}): {r.stderr[-800:]}"
        payload = [l for l in r.stdout.splitlines() if l.startswith("WORKER_JSON ")]
        assert payload, f"worker [{lo},{hi}) produced no result: {r.stdout[-400:]}"
        res = _json.loads(payload[-1][len("WORKER_JSON "):])
        for k in counts:
            counts[k] += res["counts"][k]
        disc_gaps += res["disc_gaps"]
        plausible += res["plausible"]
        print(f"  ... {hi}/{N} instances validated", flush=True)

    # ---- distribution report (bimanual-style loud counters) ------------------
    med_gap = median(disc_gaps) if disc_gaps else 0.0
    mean_gap = (sum(disc_gaps) / len(disc_gaps)) if disc_gaps else 0.0
    max_gap = max(disc_gaps) if disc_gaps else 0.0
    med_plaus = median(plausible) if plausible else 0.0
    max_plaus = max(plausible) if plausible else 0

    print(f"\ncross-check: {N} instances | MILP-vs-DP mismatches={counts['mism']} "
          f"| solve failures={counts['solve_fail']} | regrade failures="
          f"{counts['regrade_fail']}", flush=True)
    print(f"certificates: primary failures={counts['pcert_fail']} "
          f"(C*-1 status-2 INFEASIBLE + control@C*) | cross-check failures="
          f"{counts['xcert_fail']} (DP min == C*)", flush=True)
    print(f"anchors:     C_floor<=C* failures={counts['floor_fail']} | "
          f"solver-status-abort events={counts['abort']}", flush=True)
    print(f"G-B discretionary 2-best gap ({len(disc_gaps)} runner-ups, "
          f"{GATE_SAMPLE}-seed subsample): median {100*med_gap:.2f}% | "
          f"mean {100*mean_gap:.2f}% | max {100*max_gap:.2f}%", flush=True)
    print(f"G-A plausible-schedule count (<=5% of C_disc, top-K DP, "
          f"{GATE_SAMPLE}-seed subsample): median {med_plaus:.0f} | "
          f"max {max_plaus}", flush=True)

    # ---- hard asserts — a vacuous pass is impossible to miss -----------------
    assert counts["abort"] == 0, \
        "solver status in {1,3,4} occurred — HARD validation failure (NO limits rule)"
    assert counts["solve_fail"] == 0, "primary MILP solve failed — do not ship"
    assert counts["regrade_fail"] == 0, \
        "decode-and-regrade failed: MILP U* not grader-feasible at C* — do not ship"
    assert counts["floor_fail"] == 0, "C_floor <= C* anchor violated — do not ship"
    assert counts["pcert_fail"] == 0, "primary certificate failed — do not ship"
    assert counts["mism"] == 0, \
        "MILP-vs-DP formulation disagreement (exact-int) — do not ship"
    assert counts["xcert_fail"] == 0, \
        "cross-check certificate failed — vacuous-pass risk"
    # G-A / G-B are DIAGNOSTIC here (the go/no-go lives in calibration/measure.py);
    # the harness just needs a live, non-degenerate distribution to certify the
    # top-K DP machinery ran. A zero-length gap list means the runner-up path is
    # dead — that IS a validation failure.
    assert disc_gaps, "no runner-up found on any seed — top-K DP runner-up path is dead"
    assert plausible, "no plausible-count computed — G-A machinery is dead"


def _is_abort_status(msg):
    """True if an AssertionError message names a HiGHS status in {1,3,4} — the
    hard-abort bucket (iter-limit / timeout / unknown), NOT a legitimate
    infeasibility (status 2) which certificates rely on."""
    m = msg.lower()
    if "status 2" in m:
        return False
    return any(f"status {s}" in m for s in (1, 3, 4))


if __name__ == "__main__":
    _wr = os.environ.get("UC_WORKER_RANGE")
    if _wr:                          # subprocess worker: one seed-range, emit JSON
        import json as _json
        _lo, _hi = (int(v) for v in _wr.split(","))
        _c, _g, _p = _validate_range(_lo, _hi)
        print("WORKER_JSON " + _json.dumps(
            {"counts": _c, "disc_gaps": _g, "plausible": _p}), flush=True)
    else:                            # driver
        print(f"unit-commitment-lite validation — N={N}\n", flush=True)
        run_merit_and_contract_checks()  # merit_fill None+exact-int, contract smoke
        run_gate_tests()             # gates 1-16 BEFORE the sweep (§7-HARNESS)
        run_boundary_fixture()       # every §4-BOUNDARY row, once
        run_brute_crosscheck()       # 46-instance solve_dp-vs-brute anchor
        run_full_validation()        # chunked MILP-vs-DP exact-int sweep
        print("\nALL VALIDATION PASSED", flush=True)
