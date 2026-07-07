"""Smoke test for xcheck.py (SPEC §6).

Run with system python and PYTHONIOENCODING=utf-8.

  (a) the spike's 2-unit T=4 boundary instance -> verify exact first-legal-toggle
      hours via the DP automaton and against merit-fill feasibility.
  (b) a G=4/T=12 valley-peak-valley instance with a known Pmin-trap valley:
       - verify C* against an INDEPENDENT inline brute-force enumeration
         (0 mismatches),
       - verify secondbest is a DISTINCT commitment matrix from the optimum,
       - verify the certificate raises on c_star +/- 1.

Also reports joint-state count, wall-time at T=24 and T=36, and confirms that
importing xcheck pulls in nothing outside numpy + stdlib.
"""

from __future__ import annotations

import sys
import time

import numpy as np

import xcheck
from xcheck import (
    merit_fill,
    solve_uc_crosscheck,
    crosscheck_secondbest,
    crosscheck_plausible_count,
    crosscheck_certificate,
    joint_state_count,
    boundary_residual,
    _Automaton,
    _forward_dp_min,
)


def unit(cost, pmin, pmax, min_up, min_down, start_cost, no_load,
         init_on, init_hours):
    """Build a §3-schema unit dict with all-int fields (never bool)."""
    return {
        "cost": int(cost), "pmin": int(pmin), "pmax": int(pmax),
        "min_up": int(min_up), "min_down": int(min_down),
        "start_cost": int(start_cost), "no_load": int(no_load),
        "init_on": int(init_on), "init_hours": int(init_hours),
    }


# --------------------------------------------------------------------------- #
# Independent brute-force ground truth (structurally different from the DP)
# --------------------------------------------------------------------------- #
def brute_force_min(inst, cost_cap=None):
    """Exhaustive DFS over feasible schedules using RAW (uncapped) hours-in-
    status counters and direct min-up/min-down checks — a representation
    deliberately different from the capped-timer joint-automaton DP.

    Returns (best_cost, best_matrix) or (None, None) if infeasible.
    Explores only feasible transitions; prunes on running cost >= best.
    """
    units = inst["units"]
    G = inst["G"]
    T = inst["T"]
    load = inst["load"]

    # initial per-unit (status, raw hours-in-status)
    init_status = [int(u["init_on"]) for u in units]
    init_hours = [int(u["init_hours"]) for u in units]

    best = [float("inf") if cost_cap is None else cost_cap + 1]
    best_matrix = [None]

    # precompute per-hour merit energy for each committed bitmask, cached lazily
    merit_cache = {}

    def hour_cost(committed_frozen, t):
        key = (committed_frozen, t)
        if key in merit_cache:
            return merit_cache[key]
        res = merit_fill(committed_frozen, load[t], units)
        val = None if res is None else res[1]
        merit_cache[key] = val
        return val

    def legal_next(status, hours, next_status, u):
        """Is a transition from (status,hours) to next_status legal?"""
        if next_status == status:
            return True
        if status == 1 and next_status == 0:      # shut down: need min_up met
            return hours >= u["min_up"]
        if status == 0 and next_status == 1:      # start up: need min_down met
            return hours >= u["min_down"]
        return False

    schedule = [[0] * G for _ in range(T)]

    def dfs(t, status, hours, running):
        if running >= best[0]:
            return
        if t == T:
            # completed a full feasible schedule
            if running < best[0]:
                best[0] = running
                best_matrix[0] = [row[:] for row in schedule]
            return
        # enumerate all 2**G next-status vectors; prune illegal + unserviceable
        for a in range(1 << G):
            next_status = [(a >> g) & 1 for g in range(G)]
            ok = True
            step_start = 0
            for g in range(G):
                if not legal_next(status[g], hours[g], next_status[g], units[g]):
                    ok = False
                    break
                if status[g] == 0 and next_status[g] == 1:
                    step_start += units[g]["start_cost"]
            if not ok:
                continue
            committed = frozenset(g for g in range(G) if next_status[g] == 1)
            energy = hour_cost(committed, t)
            if energy is None:
                continue  # unserviceable hour
            noload = sum(units[g]["no_load"] for g in committed)
            step = step_start + energy + noload
            # advance per-unit raw counters
            new_hours = [0] * G
            for g in range(G):
                if next_status[g] == status[g]:
                    new_hours[g] = hours[g] + 1
                else:
                    new_hours[g] = 1
            for g in range(G):
                schedule[t][g] = next_status[g]
            dfs(t + 1, next_status, new_hours, running + step)

    dfs(0, init_status, init_hours, 0)
    if best_matrix[0] is None:
        return None, None
    return int(best[0]), best_matrix[0]


def cost_of_matrix(inst, matrix):
    """Total cost C(U) of a commitment matrix, or None if any hour is
    unserviceable or the matrix violates a min-up/min-down transition."""
    units = inst["units"]
    G = inst["G"]
    T = inst["T"]
    load = inst["load"]
    prev_status = [int(u["init_on"]) for u in units]
    prev_hours = [int(u["init_hours"]) for u in units]
    total = 0
    for t in range(T):
        row = matrix[t]
        for g in range(G):
            ns = row[g]
            if ns != prev_status[g]:
                if prev_status[g] == 1 and ns == 0:
                    if prev_hours[g] < units[g]["min_up"]:
                        return None
                elif prev_status[g] == 0 and ns == 1:
                    if prev_hours[g] < units[g]["min_down"]:
                        return None
                total += units[g]["start_cost"] if ns == 1 else 0
        committed = frozenset(g for g in range(G) if row[g] == 1)
        res = merit_fill(committed, load[t], units)
        if res is None:
            return None
        total += res[1]
        total += sum(units[g]["no_load"] for g in committed)
        new_hours = [0] * G
        for g in range(G):
            new_hours[g] = prev_hours[g] + 1 if row[g] == prev_status[g] else 1
        prev_status = [row[g] for g in range(G)]
        prev_hours = new_hours
    return total


# --------------------------------------------------------------------------- #
# (a) spike 2-unit T=4 boundary instance
# --------------------------------------------------------------------------- #
def test_a_boundary_instance():
    print("=" * 70)
    print("(a) spike 2-unit T=4 boundary instance")
    print("=" * 70)

    # Unit A: must-run baseload, cheap, serves ALL load alone. Free to toggle
    #         (large init_hours, min_up=min_down=1) but staying ON is optimal.
    # Unit B: the RESIDUE unit under test. min-UP residue row:
    #         init_on=1, init_hours=1, min_up=3, min_down=2 -> residual=2,
    #         forced ON at t in {0,1}, first legal switch-OFF at hour 2.
    #
    # Load is flat and fully served by A, so committing B is pure waste; the
    # optimum keeps B ON only while forced (hours 0,1) then sheds it. That makes
    # the first-legal-OFF hour observable in the optimal schedule.
    unitA = unit(cost=10, pmin=0, pmax=100, min_up=1, min_down=1,
                 start_cost=0, no_load=0, init_on=1, init_hours=5)
    unitB = unit(cost=20, pmin=5, pmax=30, min_up=3, min_down=2,
                 start_cost=100, no_load=50, init_on=1, init_hours=1)
    inst = {"T": 4, "G": 2, "units": [unitA, unitB], "load": [40, 40, 40, 40]}

    residual = boundary_residual(1, 1, 3, 2)
    print(f"  min-UP residue row residual = {residual} (expect 2)")
    assert residual == 2

    # Directly exercise the automaton's per-unit first-legal-toggle hour.
    auto_hour = xcheck._first_legal_toggle_hour_via_automaton(1, 1, 3, 2)
    print(f"  automaton first-legal switch-OFF hour for B = {auto_hour} (expect 2)")
    assert auto_hour == 2

    # Feasibility probe by direct merit/automaton: turning B OFF at hour 0 or 1
    # is INFEASIBLE (residue); OFF at hour 2 is feasible.
    #   Build candidate schedules for B and confirm cost_of_matrix behaviour.
    def sched_B_off_at(k):
        # A on all hours; B on for hours < k, off from k.
        m = []
        for t in range(4):
            m.append([1, 1 if t < k else 0])
        return m

    off0 = cost_of_matrix(inst, sched_B_off_at(0))   # B off at hour 0
    off1 = cost_of_matrix(inst, sched_B_off_at(1))   # B off at hour 1
    off2 = cost_of_matrix(inst, sched_B_off_at(2))   # B off at hour 2
    print(f"  C(B off@0) = {off0} (expect None: off@0 infeasible)")
    print(f"  C(B off@1) = {off1} (expect None: off@1 infeasible)")
    print(f"  C(B off@2) = {off2} (expect finite: off@2 feasible)")
    assert off0 is None, "B off at hour 0 must be infeasible (residue)"
    assert off1 is None, "B off at hour 1 must be infeasible (residue)"
    assert off2 is not None, "B off at hour 2 must be feasible"

    # The DP optimum must equal the brute-force optimum, and the optimal
    # schedule must switch B OFF exactly at hour 2 (first legal hour, since
    # carrying B is pure waste here).
    c_star = solve_uc_crosscheck(inst)
    bf_cost, bf_matrix = brute_force_min(inst)
    print(f"  DP C*        = {c_star}")
    print(f"  brute-force  = {bf_cost}")
    assert c_star == bf_cost, f"DP {c_star} != brute {bf_cost}"

    # Confirm the optimal schedule sheds B at hour 2.
    b_col = [bf_matrix[t][1] for t in range(4)]
    print(f"  optimal B column = {b_col} (expect [1,1,0,0]: forced ON 0-1, off@2)")
    assert b_col == [1, 1, 0, 0], f"optimal B column {b_col} != [1,1,0,0]"

    # Also confirm the min-DOWN residue row's arithmetic (spike row 2).
    resid_md = boundary_residual(0, 1, 2, 3)
    auto_md = xcheck._first_legal_toggle_hour_via_automaton(0, 1, 2, 3)
    print(f"  min-DOWN residue row residual = {resid_md}, automaton = {auto_md} "
          f"(expect 2, 2)")
    assert resid_md == 2 and auto_md == 2

    print("  (a) PASS\n")
    return inst


# --------------------------------------------------------------------------- #
# (b) G=4/T=12 valley-peak-valley with a Pmin-trap valley
# --------------------------------------------------------------------------- #
def build_instance_b():
    """G=4, T=12 valley-peak-valley. Distinct integer costs; T != G.

    Fleet:
      U0 baseload  : cheapest, big, must effectively run; low pmin.
      U1 mid       : moderate cost, moderate pmin, min-up long enough that a
                     carry-across-the-peak decision matters.
      U2 mid2      : slightly costlier, larger pmin (drives the Pmin trap in the
                     deep valley if committed).
      U3 peaker    : expensive, small, cheap to start, for peaks.

    Load: valley - peak - valley. The peak needs several units; the deep second
    valley is shallow enough that committing U2 there would OVERSHOOT via its
    Pmin (the Pmin trap), so the optimum must decommit U2 (or never commit it)
    in the valley.
    """
    units = [
        unit(cost=8,  pmin=10, pmax=120, min_up=2, min_down=2,
             start_cost=200, no_load=40, init_on=1, init_hours=5),   # U0 baseload
        unit(cost=15, pmin=20, pmax=60,  min_up=3, min_down=2,
             start_cost=300, no_load=60, init_on=0, init_hours=5),   # U1 mid
        unit(cost=23, pmin=30, pmax=70,  min_up=2, min_down=2,
             start_cost=250, no_load=55, init_on=0, init_hours=5),   # U2 mid2 (Pmin trap driver)
        unit(cost=40, pmin=5,  pmax=40,  min_up=1, min_down=1,
             start_cost=80,  no_load=20, init_on=0, init_hours=5),   # U3 peaker
    ]
    #        t:  0   1   2    3    4    5    6    7   8   9   10  11
    # valley1 -------------  peak ----------  valley2 --------------
    load =   [ 45, 45, 55, 180, 210, 190, 120, 60, 35, 35, 40, 50]
    return {"T": 12, "G": 4, "units": units, "load": load}


def matrices_equal(m1, m2):
    if len(m1) != len(m2):
        return False
    for r1, r2 in zip(m1, m2):
        if list(r1) != list(r2):
            return False
    return True


def recover_matrix_for_cost(inst, target_cost):
    """Recover a commitment matrix achieving exactly `target_cost` via a DFS
    that mirrors brute_force_min but stops at the first schedule hitting the
    target. Used only to demonstrate the runner-up is a DISTINCT matrix."""
    units = inst["units"]
    G = inst["G"]
    T = inst["T"]
    load = inst["load"]
    init_status = [int(u["init_on"]) for u in units]
    init_hours = [int(u["init_hours"]) for u in units]
    schedule = [[0] * G for _ in range(T)]
    found = [None]

    def legal_next(status, hours, next_status, u):
        if next_status == status:
            return True
        if status == 1 and next_status == 0:
            return hours >= u["min_up"]
        if status == 0 and next_status == 1:
            return hours >= u["min_down"]
        return False

    def dfs(t, status, hours, running):
        if found[0] is not None or running > target_cost:
            return
        if t == T:
            if running == target_cost:
                found[0] = [row[:] for row in schedule]
            return
        for a in range(1 << G):
            if found[0] is not None:
                return
            next_status = [(a >> g) & 1 for g in range(G)]
            ok = True
            step_start = 0
            for g in range(G):
                if not legal_next(status[g], hours[g], next_status[g], units[g]):
                    ok = False
                    break
                if status[g] == 0 and next_status[g] == 1:
                    step_start += units[g]["start_cost"]
            if not ok:
                continue
            committed = frozenset(g for g in range(G) if next_status[g] == 1)
            res = merit_fill(committed, load[t], units)
            if res is None:
                continue
            noload = sum(units[g]["no_load"] for g in committed)
            step = step_start + res[1] + noload
            new_hours = [hours[g] + 1 if next_status[g] == status[g] else 1
                         for g in range(G)]
            for g in range(G):
                schedule[t][g] = next_status[g]
            dfs(t + 1, next_status, new_hours, running + step)

    dfs(0, init_status, init_hours, 0)
    return found[0]


def test_b_valley_peak_valley():
    print("=" * 70)
    print("(b) G=4/T=12 valley-peak-valley (Pmin-trap valley)")
    print("=" * 70)
    inst = build_instance_b()

    # Confirm the Pmin trap exists: committing {U0,U1,U2} in the deep valley
    # (load 35) overshoots via pmin sum 10+20+30 = 60 > 35 -> unserviceable.
    trap = merit_fill(frozenset({0, 1, 2}), 35, inst["units"])
    print(f"  merit_fill({{U0,U1,U2}}, load=35) = {trap} (expect None: Pmin trap)")
    assert trap is None, "expected a Pmin trap in the deep valley"
    # And {U0} alone serves the valley (pmin 10 <= 35 <= pmax 120).
    ok = merit_fill(frozenset({0}), 35, inst["units"])
    print(f"  merit_fill({{U0}}, load=35)       = {ok} (expect finite)")
    assert ok is not None

    n_joint = joint_state_count(inst)
    print(f"  joint-state count (allocated) = {n_joint}")

    c_star = solve_uc_crosscheck(inst)
    print(f"  DP C* = {c_star}")

    print("  running independent brute-force enumeration...")
    t0 = time.perf_counter()
    bf_cost, bf_matrix = brute_force_min(inst)
    t1 = time.perf_counter()
    print(f"  brute-force C* = {bf_cost}  ({(t1 - t0) * 1e3:.1f} ms)")
    assert bf_cost is not None, "brute force found no feasible schedule"
    assert c_star == bf_cost, f"MISMATCH: DP {c_star} != brute {bf_cost}"
    print("  0 mismatches (DP == brute-force)")

    # cost_of_matrix on the brute optimum must reproduce C*.
    assert cost_of_matrix(inst, bf_matrix) == c_star

    # second-best: true global runner-up, and it must be a DISTINCT matrix.
    sb = crosscheck_secondbest(inst)
    print(f"  secondbest (global runner-up) = {sb}")
    assert sb is not None, "expected a distinct runner-up"
    assert sb > c_star, f"runner-up {sb} must be strictly > C* {c_star}"

    rb_matrix = recover_matrix_for_cost(inst, sb)
    assert rb_matrix is not None, f"could not realize runner-up cost {sb}"
    assert cost_of_matrix(inst, rb_matrix) == sb
    distinct = not matrices_equal(bf_matrix, rb_matrix)
    print(f"  runner-up matrix distinct from optimum? {distinct}")
    assert distinct, "runner-up commitment matrix must DIFFER from the optimum"

    # plausible-count sanity (needs c_disc; use a synthetic positive c_disc here
    # since this smoke test does not compute C_floor — just exercise the path).
    c_disc = max(1, c_star // 20)
    pc = crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05)
    print(f"  plausible-count within 5% of c_disc(={c_disc}) = {pc} (>=1)")
    assert pc >= 1

    # certificate: passes at C*, raises at C* +/- 1.
    crosscheck_certificate(inst, c_star)  # must not raise
    for delta in (-1, +1):
        raised = False
        try:
            crosscheck_certificate(inst, c_star + delta)
        except AssertionError:
            raised = True
        print(f"  certificate raises at C*{delta:+d}? {raised}")
        assert raised, f"certificate must raise at c_star{delta:+d}"

    print("  (b) PASS\n")
    return inst


# --------------------------------------------------------------------------- #
# Timing + state-count report; import hygiene
# --------------------------------------------------------------------------- #
def build_G5_instance(T):
    """A G=5 fleet with min_up/min_down in 1..3 (SPEC §4 reference fleet) at a
    given horizon T, for wall-time reporting."""
    units = [
        unit(8,  10, 130, 2, 3, 200, 40, 1, 5),
        unit(13, 15, 90,  3, 2, 250, 55, 1, 5),
        unit(19, 25, 70,  2, 2, 220, 50, 0, 5),
        unit(27, 30, 60,  1, 3, 180, 45, 0, 5),
        unit(41, 5,  45,  1, 1, 80,  20, 0, 5),
    ]
    base = [60, 60, 90, 200, 240, 210, 130, 70, 45, 45, 70, 120]
    load = [base[t % len(base)] for t in range(T)]
    return {"T": T, "G": 5, "units": units, "load": load}


def test_timing_and_states():
    print("=" * 70)
    print("timing + joint-state count (G=5 reference fleet)")
    print("=" * 70)
    inst24 = build_G5_instance(24)
    inst36 = build_G5_instance(36)
    nj = joint_state_count(inst24)
    caps = [max(u["min_up"], u["min_down"]) for u in inst24["units"]]
    print(f"  per-unit caps = {caps}")
    print(f"  joint-state count (allocated, timer domain tmin..cap) = {nj}")

    # warm the build, then time end-to-end solve.
    solve_uc_crosscheck(inst24)
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        c24 = solve_uc_crosscheck(inst24)
    t24 = (time.perf_counter() - t0) / reps * 1e3

    solve_uc_crosscheck(inst36)
    t0 = time.perf_counter()
    for _ in range(reps):
        c36 = solve_uc_crosscheck(inst36)
    t36 = (time.perf_counter() - t0) / reps * 1e3
    print(f"  T=24 solve C*={c24}  wall {t24:.1f} ms  (mean of {reps})")
    print(f"  T=36 solve C*={c36}  wall {t36:.1f} ms  (mean of {reps})")
    print()


def test_import_hygiene():
    print("=" * 70)
    print("import hygiene (numpy + stdlib only)")
    print("=" * 70)
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    allowed_prefixes = ("numpy",)
    offenders = []
    for name, mod in list(sys.modules.items()):
        top = name.split(".")[0]
        if top in ("xcheck", "smoke_xcheck", "__main__", "builtins"):
            continue
        if top in stdlib:
            continue
        if top.startswith("_"):  # internal C accelerators (_socket, etc.) - stdlib-ish
            continue
        if top in allowed_prefixes:
            continue
        # anything else is a third-party import
        if getattr(mod, "__file__", None) and "site-packages" in str(mod.__file__):
            if top != "numpy":
                offenders.append(top)
    offenders = sorted(set(offenders))
    print(f"  third-party top-level modules (excluding numpy): {offenders}")
    # scipy is allowed by the env stack but xcheck itself must not import it.
    forbidden = {"ortools", "scipy"}
    hit = forbidden & set(offenders)
    print(f"  forbidden solver deps present from xcheck import? {sorted(hit)}")
    assert not hit, f"xcheck pulled in forbidden deps: {sorted(hit)}"
    print("  import hygiene PASS\n")


if __name__ == "__main__":
    # Confirm xcheck's transitive imports BEFORE anything else imports scipy.
    test_import_hygiene()
    test_a_boundary_instance()
    test_b_valley_peak_valley()
    test_timing_and_states()
    print("ALL SMOKE TESTS PASSED")
