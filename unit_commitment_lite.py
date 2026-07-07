"""unit-commitment-lite: day-ahead binary unit-commitment RL environment.

Fifth environment in the power-systems vertical and the DISCRETE on-off layer of
its axis decomposition (v1 merit / v2 network / v3 continuous-time ramps / v4
N-1 / **UC = the discrete commit/decommit layer**). Sibling axis split, stated as
ONE unmissable sentence for a Hub reviewer:

    multiperiod-dispatch = continuous dispatch under ramp limits (units
    pre-committed); THIS env = the binary commit/decommit decision (no ramps,
    dispatch closed-form merit fill).

Given a small fleet (G units, each with integer marginal cost, Pmin, Pmax,
min-up, min-down, start cost, no-load cost, and an initial status + hours in that
status) and an hourly integer-MW load profile over T hours, the model decides the
T-by-G binary ON/OFF schedule U that serves load at MINIMUM TOTAL COST (energy +
start + no-load). The model outputs ONLY the commitment matrix U; the grader
completes dispatch by closed-form merit fill with Pmin floors, so C(U) is an exact
integer for any SERVICEABLE commitment — no LP in the grading path, zero tolerance
surface anywhere.

Validation discipline (power-systems factory standard):
- Ground truth: scipy.optimize.milp (HiGHS) over binary u[g,t] + startup/shutdown
  s,d + dispatch p, with mip_rel_gap=0 PINNED (the 1e-4 default returns a
  within-tolerance suboptimal incumbent -> a FALSE certificate). Rajan-Takriti
  min-up/min-down facets, initial-condition residues as hard u-fixings, hard
  balance equality. Post-asserts: status 0, binary u, integral objective, and a
  decode-and-regrade of U* through the GRADER's own cost == C*.
- Certificates: cap objective <= C*-1 -> HiGHS status 2 EXACTLY (infeasible,
  proven structurally, no time/node limits); anti-vacuity control at <= C* ->
  status 0 with objective == C*.
- Cross-check (xcheck.py, INDEPENDENT, pure numpy, NO solver): an exhaustive
  joint-automaton forward DP whose Bellman minimum == C* by construction. Adds
  ZERO shipped or validation dependencies — the zero-extra-dependency story is
  load-bearing for the numpy+scipy bounty.
- C(U) is None (not a number) whenever ANY hour is unserviceable. This is the
  single most important correctness invariant. merit_fill is the ONE
  serviceability authority; the grader, the MILP objective reconstruction, and
  the DP period-cost table all call it or reproduce its EXACT boolean
  (sum(pmin) > load[t] OR sum(pmax) < load[t]). The optimality reward is 0.0 on a
  None C(U).
- Rewards hard-gated format => feasibility => optimality; optimality normalized by
  DISCRETIONARY cost C_disc = C* - C_floor (NOT total C*) — the central difficulty
  fix that rescues the 2-best gap from baseload dilution.

Shipped module imports ONLY numpy + scipy + stdlib — nothing else (bounty rule).
"""

from __future__ import annotations

import json
import math
import random
import re

__version__ = "0.1.0"

DEFAULT_NUM_EXAMPLES = 300

# Discretionary-normalization exponent for the optimality reward. The
# discretionary normalization makes the median 2-best gap ~2.15% (spike), so k is
# smaller than v1's 8-12 total-cost guess; pinned pending calibration against the
# >=0.08 separation gate. A runner-up at a ~2% discretionary gap should read
# visibly below 1.0: exp(-6 * 0.0215) ~= 0.879.
OPTIMALITY_K = 6.0


# --- Calibration knobs (swept by calibration/measure.py; see CALIBRATION.md) --
# FLOOR TIER is G=5 / T in {24, 36} multi-valley. The easy G=4/T=16 tier is
# DROPPED from the shipped mix (pure Opus-saturators dilute signal). Costs are
# DISTINCT integers per unit (kills merit ties AND the MILP symmetry solve-tail).
# min_up/min_down are drawn <= 3 so the DP per-unit cap stays small (§4 caveat).
#
# Tiers: (probability, cost_lo, cost_hi, pmin_frac_lo, pmin_frac_hi,
#         pmax_lo, pmax_hi, minup_lo, minup_hi, mindown_lo, mindown_hi,
#         startcost_frac_lo, startcost_frac_hi, noload_frac_lo, noload_frac_hi).
# Cheap-slow baseload (long dwell, high Pmin) vs expensive-fast peakers (short
# dwell, low Pmin) is the merit-stack texture; the mid-merit DECISION units are
# where the start-vs-carry breakeven and the valley-coupling lever live.
DEFAULT_GEN_CONFIG: dict = {
    "T_choices": (24, 36),
    "G": 5,
    # per-unit tier draw for the G=5 fleet (indices 0..4 assigned by role below)
    "baseload_cost": (12, 22),        # cheap, must-run-ish, high Pmin, long dwell
    "midmerit_cost": (30, 55),        # DECISION units: breakeven + coupling live here
    "peaker_cost": (70, 120),         # expensive, fast, low Pmin
    "pmax_range": (60, 200),
    "baseload_pmin_frac": (0.35, 0.55),
    "midmerit_pmin_frac": (0.20, 0.40),
    "peaker_pmin_frac": (0.00, 0.15),
    # dwell limits (<= 3 keeps the DP tractable). Mid-merit units get the LONG
    # coupling draw so carrying across a peak competes with decommit+restart.
    "baseload_dwell": (2, 3),
    "peaker_dwell": (1, 2),
    "coupling_dwell": (2, 3),         # mid-merit min_up/min_down (VALLEY-COUPLING)
    "startcost_frac": (0.8, 2.5),     # start_cost as a multiple of pmax (breakeven)
    "noload_frac": (0.05, 0.20),      # no_load as a fraction of pmax*cost-ish
    # load profile: valley-peak-valley(-peak) multi-valley, integer MW
    "n_valleys": (2, 3),
    "valley_frac": (0.25, 0.45),      # valley depth as fraction of fleet capacity
    "peak_frac": (0.72, 0.90),        # peak height as fraction of fleet capacity
    "valley_len": (2, 4),
    "peak_len": (1, 3),               # short peaks -> min_up can straddle them
    "p_init_on": 0.5,
    "init_hours_range": (0, 4),       # can exceed cap -> the DP-timer cap gotcha
    "c_disc_min": 1,                  # reject C_disc <= 0 (§7-hygiene)
}


# ==========================================================================
# §3  merit_fill  — the SINGLE serviceability authority
# ==========================================================================

def merit_fill(committed, D_t: int, units):
    """Closed-form merit-order dispatch of a committed set for one hour.

    committed = frozenset (or any iterable) of UNIT INDICES; D_t = int load.
    Returns (mw: dict[int,int], energy: int) or None if the hour is
    UNSERVICEABLE. This None predicate is the ONE serviceability authority in the
    whole env — the grader, the MILP reconstruction, and the DP period-cost table
    all reproduce the EXACT boolean below.

        UNSERVICEABLE iff  sum(pmin over committed) > D_t   (Pmin trap)
                        OR  sum(pmax over committed) < D_t   (capacity short)

    Feasible: set each committed unit to its Pmin floor, then fill the remaining
    headroom by ASCENDING (cost, index); the marginal unit absorbs the integer
    remainder so every MW is an integer -> energy is an exact int. The empty
    committed set with D_t > 0 returns None (sum(pmax)=0 < D_t), so an all-off
    loaded hour is infeasible.
    """
    committed = list(committed)
    sum_pmin = sum(units[i]["pmin"] for i in committed)
    sum_pmax = sum(units[i]["pmax"] for i in committed)
    if sum_pmin > D_t or sum_pmax < D_t:
        return None
    mw = {i: units[i]["pmin"] for i in committed}
    remaining = D_t - sum_pmin                    # >= 0 here
    for i in sorted(committed, key=lambda j: (units[j]["cost"], j)):
        take = min(remaining, units[i]["pmax"] - units[i]["pmin"])
        mw[i] += take
        remaining -= take
    energy = sum(units[i]["cost"] * mw[i] for i in committed)   # exact int
    return (mw, energy)


def merit_energy_cost(units, D_t: int) -> int:
    """C_floor's per-hour term: the UNAVOIDABLE merit energy of serving D_t from
    the FULL fleet treated as committed and FREE — dispatch every unit purely by
    ascending merit from ZERO, with NO Pmin floor, NO start, NO no-load. This is
    "the cost NO commitment choice can undercut" (§2): it is a genuine LOWER
    bound on the energy of ANY serviceable dispatch, because a real dispatch that
    respects Pmin floors on committed units can only cost the same or MORE
    (forcing an expensive high-Pmin unit to its floor strictly raises energy).

    Load-bearing vs merit_fill: merit_fill (the serviceability authority) commits
    every unit at its Pmin FLOOR first — for a chosen committed SET that is the
    correct dispatch, but for the fleet-wide floor it would force expensive
    peakers on and INFLATE energy above C*, breaking the C_floor <= C* anchor
    (§3) and the C_disc = C* - C_floor > 0 invariant (§2). The floor is the
    Pmin-free merit fill; the two roles are distinct and MUST NOT share the
    Pmin-floored path here. Guaranteed serviceable by the capacity invariant
    (sum(pmax over all) >= max load).
    """
    remaining = D_t
    energy = 0
    for i in sorted(range(len(units)), key=lambda j: (units[j]["cost"], j)):
        if remaining <= 0:
            break
        take = min(remaining, units[i]["pmax"])   # from ZERO, no Pmin floor
        energy += units[i]["cost"] * take
        remaining -= take
    assert remaining <= 0, "merit_energy_cost: full fleet cannot serve the load"
    return energy


def c_floor(inst: dict) -> int:
    """C_floor = sum_t merit_energy_cost(ALL units, load[t]) — the unavoidable
    energy floor NO commitment choice can undercut (commitment-free: no starts,
    no no-load, no Pmin floors). A clean integer constant per instance; a genuine
    lower bound on C* (asserted C_floor <= C* in the harness, §3)."""
    units = inst["units"]
    return sum(merit_energy_cost(units, D_t) for D_t in inst["load"])


# ==========================================================================
# §4-BOUNDARY  — the residual arithmetic (the canonical UC off-by-one)
# ==========================================================================

def init_residual(init_on: int, init_hours: int, min_up: int, min_down: int) -> int:
    """The ONE residual formula, applied everywhere (pin verbatim, §4-BOUNDARY):

        residual = max(0, (min_up if init_on==1 else min_down) - init_hours)

    The unit is forced into its INIT status for the half-open t-index set
    [0, residual); the first legal toggle hour is `residual`. residual==0 => free
    at hour 0. No obligation is enforced past hour T-1 even if residual would
    extend beyond it (the caller clips to the horizon)."""
    dwell = min_up if init_on == 1 else min_down
    return max(0, dwell - init_hours)


# ==========================================================================
# §4  feasibility checker  — min-up/min-down automaton + serviceability
# ==========================================================================

def check_commitment_feasibility(inst: dict, U):
    """Positive-proof feasibility gate over the T-by-G binary matrix U.

    Returns (ok: bool, violations: list[str]). FAIL-CLOSED. Two independent
    obligations:
      (1) min-up/min-down AUTOMATON legality INCLUDING initial-condition residues
          (reproduces every §4-BOUNDARY row); and
      (2) every hour SERVICEABLE via merit_fill's None predicate
          (sum(pmin) <= load[t] <= sum(pmax) over the committed set).

    Automaton semantics (identical to the MILP residue u-fixes and the DP
    legality tensors):
      - init residue: for hours [0, init_residual) the unit is forced to init_on;
        any deviation there is infeasible.
      - a switch-OFF at hour t (u[t]==0, prior status ON) is legal only if the
        unit has held ON for >= min_up hours counting the init run-length (the
        residue already guarantees this at the boundary);
      - a switch-ON at hour t (u[t]==1, prior status OFF) is legal only if the
        unit has held OFF for >= min_down hours counting the init run-length;
      - the min-up obligation of a switch-ON started at hour ts forces u==1 for
        [ts, min(ts+min_up, T)); the min-down obligation of a switch-OFF started
        at hour ts forces u==0 for [ts, min(ts+min_down, T)). NO obligation past
        hour T-1.
    We check run-lengths directly, seeding the pre-horizon run from init state.
    """
    units = inst["units"]
    T, G = inst["T"], inst["G"]
    load = inst["load"]
    viol: list[str] = []

    # ---- (1) automaton legality, per unit, seeded from init ----
    for g in range(G):
        u = units[g]
        col = [U[t][g] for t in range(T)]
        min_up, min_down = u["min_up"], u["min_down"]
        init_on, init_hours = u["init_on"], u["init_hours"]

        # init residue forcing on the half-open window [0, residual)
        residual = init_residual(init_on, init_hours, min_up, min_down)
        for t in range(min(residual, T)):
            if col[t] != init_on:
                viol.append(
                    f"unit {g} hour {t}: init residue forces status {init_on} "
                    f"(residual={residual}) but U={col[t]}")

        # walk the automaton with a run-length counter seeded from init.
        # prev_status = status BEFORE hour 0; run_len = hours already held in it
        # (capped only for arithmetic clarity — we compare against min_up/down).
        prev_status = init_on
        run_len = init_hours
        for t in range(T):
            cur = col[t]
            if cur == prev_status:
                run_len += 1
                continue
            # a transition at hour t: prev_status -> cur
            if prev_status == 1 and cur == 0:
                # switch OFF: must have held ON >= min_up
                if run_len < min_up:
                    viol.append(
                        f"unit {g} hour {t}: switch-OFF after only {run_len}h ON "
                        f"< min_up {min_up}")
            elif prev_status == 0 and cur == 1:
                # switch ON: must have held OFF >= min_down
                if run_len < min_down:
                    viol.append(
                        f"unit {g} hour {t}: switch-ON after only {run_len}h OFF "
                        f"< min_down {min_down}")
            prev_status = cur
            run_len = 1

    # ---- (2) serviceability every hour (merit_fill None predicate) ----
    for t in range(T):
        committed = frozenset(g for g in range(G) if U[t][g] == 1)
        if merit_fill(committed, load[t], units) is None:
            sp = sum(units[g]["pmin"] for g in committed)
            sx = sum(units[g]["pmax"] for g in committed)
            viol.append(
                f"hour {t}: unserviceable committed set (pmin_sum={sp}, "
                f"pmax_sum={sx}, load={load[t]})")

    return len(viol) == 0, viol


# ==========================================================================
# §7  grader total-cost C(U)  — None on ANY unserviceable hour
# ==========================================================================

def total_cost(inst: dict, U):
    """C(U) = sum_t merit_energy(committed_t, load[t])
             + sum_g start_cost*(turn-ons)  + sum_{g,t} no_load*u[g,t].

    Returns an exact int, or None if ANY hour is unserviceable (merit_fill None).
    NEVER sums only the serviceable hours, NEVER treats a None hour as 0, NEVER
    raises. A turn-on at hour t is u[g,t]==1 and (t==0 -> init_on[g]==0, else
    u[g,t-1]==0) — the init status seeds the pre-horizon column so a unit already
    ON at t=0 is NOT charged a start."""
    units = inst["units"]
    T, G = inst["T"], inst["G"]
    load = inst["load"]

    energy = 0
    for t in range(T):
        committed = frozenset(g for g in range(G) if U[t][g] == 1)
        res = merit_fill(committed, load[t], units)
        if res is None:
            return None                       # any unserviceable hour -> None
        energy += res[1]

    starts = 0
    noload = 0
    for g in range(G):
        prev = units[g]["init_on"]            # pre-horizon seed
        for t in range(T):
            cur = U[t][g]
            if cur == 1 and prev == 0:
                starts += units[g]["start_cost"]
            if cur == 1:
                noload += units[g]["no_load"]
            prev = cur
    return energy + starts + noload


# ==========================================================================
# §3  instance generator  — invariants enforced/asserted
# ==========================================================================

def _draw_units(rng: random.Random, cfg: dict) -> list[dict]:
    """G=5 fleet: 1 baseload, 2 mid-merit DECISION units (long coupling dwell),
    2 peakers. Costs are made DISTINCT integers across the whole fleet. Every
    numeric field is a Python int (never bool) for Arrow-safety."""
    pmx_lo, pmx_hi = cfg["pmax_range"]

    def unit(cost, pmin_frac_range, dwell_range, role):
        pmax = int(rng.randint(pmx_lo, pmx_hi))
        pmin = int(round(rng.uniform(*pmin_frac_range) * pmax))
        pmin = max(0, min(pmin, pmax - 1))    # keep pmin < pmax so headroom > 0
        min_up = int(rng.randint(*dwell_range))
        min_down = int(rng.randint(*dwell_range))
        start_cost = int(round(rng.uniform(*cfg["startcost_frac"]) * pmax))
        no_load = int(round(rng.uniform(*cfg["noload_frac"]) * pmax * cost / 10.0))
        no_load = max(1, no_load)
        init_on = int(rng.random() < cfg["p_init_on"])   # int, NEVER bool (Arrow)
        init_hours = int(rng.randint(*cfg["init_hours_range"]))
        return {"cost": int(cost), "pmin": pmin, "pmax": pmax,
                "min_up": min_up, "min_down": min_down,
                "start_cost": start_cost, "no_load": no_load,
                "init_on": init_on, "init_hours": init_hours, "_role": role}

    # draw distinct integer costs per tier
    base_cost = rng.randint(*cfg["baseload_cost"])
    mid_costs = _distinct_ints(rng, cfg["midmerit_cost"], 2, exclude={base_cost})
    pk_costs = _distinct_ints(rng, cfg["peaker_cost"], 2,
                              exclude={base_cost, *mid_costs})

    units = [
        unit(base_cost, cfg["baseload_pmin_frac"], cfg["baseload_dwell"], "base"),
        unit(mid_costs[0], cfg["midmerit_pmin_frac"], cfg["coupling_dwell"], "mid"),
        unit(mid_costs[1], cfg["midmerit_pmin_frac"], cfg["coupling_dwell"], "mid"),
        unit(pk_costs[0], cfg["peaker_pmin_frac"], cfg["peaker_dwell"], "peak"),
        unit(pk_costs[1], cfg["peaker_pmin_frac"], cfg["peaker_dwell"], "peak"),
    ]
    # strip the role tag from the shipped dict (diagnostic only)
    for u in units:
        u.pop("_role", None)
    return units


def _distinct_ints(rng: random.Random, rng_range, k: int, exclude=frozenset()):
    lo, hi = rng_range
    exclude = set(exclude)
    out: list[int] = []
    guard = 0
    while len(out) < k:
        v = rng.randint(lo, hi)
        if v not in exclude:
            out.append(v)
            exclude.add(v)
        guard += 1
        if guard > 10000:
            # widen deterministically if the range is too tight (should not happen)
            hi += 1
    return out


def _as_range(v) -> tuple:
    """Coerce a knob to a (lo, hi) inclusive range. The calibration sweep passes
    some tuple knobs as scalars (e.g. n_valleys=2); treat a scalar x as (x, x) so
    rng.randint(*_as_range(x)) is well defined either way. Minimal robustness for
    the concurrently-written harness contract — no new generator semantics."""
    if isinstance(v, (tuple, list)):
        return (v[0], v[1])
    return (v, v)


def _draw_load(rng: random.Random, units: list[dict], cfg: dict) -> list[int]:
    """Multi-valley integer load profile: alternating valley/peak plateaus over T
    hours. Depth controls the Pmin-trap share; count/spacing controls
    enumerability (decoupled axes, §2-D3). Capacity invariant: every hour's load
    is in [ <peak fleet floor-ish>, 0.9 * fleet capacity ] so the full fleet can
    always serve it (merit_energy_cost non-None)."""
    # T_choices may be a sequence (choice) or a scalar override (e.g. T=36).
    tchoices = cfg["T_choices"]
    T = int(rng.choice(tchoices)) if isinstance(tchoices, (tuple, list)) \
        else int(tchoices)
    cap = sum(u["pmax"] for u in units)
    valley = int(round(rng.uniform(*_as_range(cfg["valley_frac"])) * cap))
    peak = int(round(rng.uniform(*_as_range(cfg["peak_frac"])) * cap))
    peak = max(peak, valley + 1)
    n_valleys = int(rng.randint(*_as_range(cfg["n_valleys"])))

    # build phases: valley, peak, valley, peak, ... starting and ending on valley
    phases: list[tuple[int, int]] = []   # (level, length)
    for v in range(n_valleys):
        phases.append((valley, int(rng.randint(*_as_range(cfg["valley_len"])))))
        if v < n_valleys - 1 or True:
            # a peak between/after valleys except we trim to T below
            phases.append((peak, int(rng.randint(*_as_range(cfg["peak_len"])))))
    # flatten to a raw profile, then fit to exactly T by stretching the last valley
    profile: list[int] = []
    for level, length in phases:
        profile.extend([level] * length)
    if len(profile) < T:
        profile.extend([valley] * (T - len(profile)))
    profile = profile[:T]

    # clamp to the serviceable band and snap to int
    lo_band = valley
    hi_band = int(0.9 * cap)
    load = [int(min(max(x, lo_band), hi_band)) for x in profile]
    return load


def build_instance(rng: random.Random, cfg: dict | None = None, **cfg_kw) -> dict:
    """One raw draw (no acceptance check). Exposed for the calibration harness.
    cfg defaults to DEFAULT_GEN_CONFIG (merged, so partial overrides work).
    Accepts overrides either positionally as a dict (build_instance(rng, {...}))
    or as keyword args (build_instance(rng, G=5)) — the harness/calibration
    contract uses the **cfg form, so support both and merge them."""
    cfg = {**DEFAULT_GEN_CONFIG, **(cfg or {}), **cfg_kw}
    units = _draw_units(rng, cfg)
    load = _draw_load(rng, units, cfg)
    T = len(load)
    inst = {"T": int(T), "G": int(len(units)), "units": units, "load": load}
    return inst


def _valid_instance(inst: dict) -> bool:
    """Cheap pre-solver acceptance: T!=G, distinct integer costs, every hour
    serviceable by the FULL fleet (capacity invariant), and Pmin trap does not
    make the full fleet itself infeasible (it never does — full fleet is checked
    via merit_energy_cost). C_disc>0 is checked AFTER the MILP solve."""
    units = inst["units"]
    T, G = inst["T"], inst["G"]
    if T == G:
        return False
    costs = [u["cost"] for u in units]
    if len(set(costs)) != len(costs):
        return False
    # every numeric field int, never bool (Arrow)
    for u in units:
        for kk in ("cost", "pmin", "pmax", "min_up", "min_down",
                   "start_cost", "no_load", "init_on", "init_hours"):
            v = u[kk]
            if isinstance(v, bool) or not isinstance(v, int):
                return False
        if not (0 <= u["pmin"] < u["pmax"]):
            return False
        if u["init_on"] not in (0, 1):
            return False
    # full-fleet serviceability of every hour (capacity invariant)
    for D_t in inst["load"]:
        if merit_fill(frozenset(range(G)), D_t, units) is None:
            return False
    return True


def generate_instance(seed: int, max_attempts: int = 400, **cfg) -> dict:
    """Deterministic per seed. Retry stream offset by (seed+1)*1_000_003+attempt
    so a rejected draw NEVER replays another seed's instance. Acceptance:
    _valid_instance (cheap) AND C_disc = C* - C_floor > 0 (requires the MILP
    solve, done last). Returns the accepted inst with c_star/c_floor/c_disc/
    optimal_commitment cached on it under private keys for build_dataset reuse."""
    p = {**DEFAULT_GEN_CONFIG, **cfg}
    rng = random.Random(seed)
    c_disc_min = p["c_disc_min"]
    for attempt in range(max_attempts):
        inst = build_instance(rng, p)
        if _valid_instance(inst):
            sol = _try_solve_uc(inst)                  # None if residue-infeasible
            if sol is not None:
                cf = c_floor(inst)
                cstar = sol["c_star"]
                # §3 arithmetic anchor: the unavoidable-energy floor never exceeds
                # the optimum (a cost-layer bug inflating energy would break this).
                assert cf <= cstar, f"C_floor {cf} > C* {cstar} (anchor violated)"
                cdisc = cstar - cf
                if cdisc >= c_disc_min:
                    inst["_c_star"] = int(cstar)
                    inst["_c_floor"] = int(cf)
                    inst["_c_disc"] = int(cdisc)
                    inst["_optimal_commitment"] = sol["commitment"]
                    return inst
        rng = random.Random((seed + 1) * 1_000_003 + attempt)
    raise RuntimeError(f"no acceptable instance for seed {seed}")


def _strip_cache(inst: dict) -> dict:
    """Return the RAW schema dict (§3) without the private _c_*/_optimal keys."""
    return {"T": inst["T"], "G": inst["G"],
            "units": [dict(u) for u in inst["units"]],
            "load": list(inst["load"])}


# ==========================================================================
# §4-MILP  — PRIMARY ground truth (scipy.optimize.milp = HiGHS)
# ==========================================================================

def _obj_to_int(obj: float) -> int:
    """Round a HiGHS objective to its integer value, asserting it is integral
    within HiGHS floating-point noise. The objective is a sum of integer
    coefficients times integer-valued variables at the optimum, so it IS an
    integer in exact arithmetic; but HiGHS returns e.g. 175525.999999 on a ~175k
    magnitude. The tolerance is scaled to the magnitude (1e-6 relative, floor
    1e-4 absolute) — the TRUE integer guarantee is the exact-integer
    decode-and-regrade equality that every caller also asserts."""
    r = round(obj)
    tol = max(1e-4, 1e-6 * abs(obj))
    assert abs(obj - r) <= tol, f"non-integral objective {obj!r} (round {r})"
    return int(r)


def _milp_model(inst: dict):
    """Variable layout (flattened): u[g,t], s[g,t], d[g,t], p[g,t], each a
    G*T block in row-major (g outer, t inner). Returns index helpers + the
    fixed part of the model (bounds, integrality, objective, base constraints).
    Certificate rows are appended by _solve_milp."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint

    units = inst["units"]
    T, G = inst["T"], inst["G"]
    load = inst["load"]
    N = G * T
    # column offsets for the four variable families
    U0, S0, D0, P0 = 0, N, 2 * N, 3 * N
    ncol = 4 * N

    def ui(g, t): return U0 + g * T + t
    def si(g, t): return S0 + g * T + t
    def di(g, t): return D0 + g * T + t
    def pi(g, t): return P0 + g * T + t

    lb = np.zeros(ncol)
    ub = np.zeros(ncol)
    for g in range(G):
        for t in range(T):
            ub[ui(g, t)] = 1.0                     # binary u in [0,1]
            ub[si(g, t)] = np.inf                  # s,d >= 0 continuous
            ub[di(g, t)] = np.inf
            ub[pi(g, t)] = units[g]["pmax"]        # p in [0, pmax] (box binds via u)
    # integrality: only u is integer/binary; s,d,p continuous
    integrality = np.zeros(ncol)
    for g in range(G):
        for t in range(T):
            integrality[ui(g, t)] = 1

    # objective: cost*p + start_cost*s + no_load*u
    c = np.zeros(ncol)
    for g in range(G):
        for t in range(T):
            c[pi(g, t)] = units[g]["cost"]
            c[si(g, t)] = units[g]["start_cost"]
            c[ui(g, t)] = units[g]["no_load"]

    cons = []   # list[LinearConstraint]

    def row(pairs, lo, hi):
        """One LinearConstraint row from (col,coef) pairs, bounds [lo,hi]."""
        a = np.zeros(ncol)
        for col, coef in pairs:
            a[col] += coef
        cons.append(LinearConstraint(a, lo, hi))

    # 1. generation box: pmin*u <= p <= pmax*u
    for g in range(G):
        pmin, pmax = units[g]["pmin"], units[g]["pmax"]
        for t in range(T):
            # p - pmin*u >= 0
            row([(pi(g, t), 1.0), (ui(g, t), -float(pmin))], 0.0, np.inf)
            # p - pmax*u <= 0
            row([(pi(g, t), 1.0), (ui(g, t), -float(pmax))], -np.inf, 0.0)

    # 2. hard balance: sum_g p[g,t] == load[t]
    for t in range(T):
        row([(pi(g, t), 1.0) for g in range(G)], float(load[t]), float(load[t]))

    # 3. switch equation: s[g,t] - d[g,t] == u[g,t] - u[g,t-1]
    #    with pre-horizon seed u[g,-1] := init_on[g].
    for g in range(G):
        init_on = units[g]["init_on"]
        for t in range(T):
            if t == 0:
                # s - d - u == -init_on
                row([(si(g, t), 1.0), (di(g, t), -1.0), (ui(g, t), -1.0)],
                    float(-init_on), float(-init_on))
            else:
                # s - d - u + u_{t-1} == 0
                row([(si(g, t), 1.0), (di(g, t), -1.0),
                     (ui(g, t), -1.0), (ui(g, t - 1), 1.0)], 0.0, 0.0)

    # 4. Rajan-Takriti min-UP: for t in [min_up-1, T):
    #       sum_{q=t-min_up+1}^{t} s[g,q] <= u[g,t]
    for g in range(G):
        mu = units[g]["min_up"]
        for t in range(mu - 1, T):
            pairs = [(si(g, q), 1.0) for q in range(t - mu + 1, t + 1)]
            pairs.append((ui(g, t), -1.0))
            row(pairs, -np.inf, 0.0)

    # 5. Rajan-Takriti min-DOWN: for t in [min_down-1, T):
    #       sum_{q=t-min_down+1}^{t} d[g,q] <= 1 - u[g,t]
    for g in range(G):
        md = units[g]["min_down"]
        for t in range(md - 1, T):
            pairs = [(di(g, q), 1.0) for q in range(t - md + 1, t + 1)]
            pairs.append((ui(g, t), 1.0))
            row(pairs, -np.inf, 1.0)

    # 6. initial-condition residues as hard u-FIXINGS (NOT extra inequalities).
    #    init_on==1: fix u=1 for t in [0, max(0, min_up - init_hours))
    #    init_on==0: fix u=0 for t in [0, max(0, min_down - init_hours))
    #    clipped to the horizon; no obligation past T-1.
    for g in range(G):
        u = units[g]
        residual = init_residual(u["init_on"], u["init_hours"],
                                 u["min_up"], u["min_down"])
        fix_val = float(u["init_on"])
        for t in range(min(residual, T)):
            lb[ui(g, t)] = fix_val
            ub[ui(g, t)] = fix_val

    bounds = Bounds(lb, ub)
    helpers = {"ui": ui, "si": si, "di": di, "pi": pi,
               "ncol": ncol, "T": T, "G": G}
    return c, cons, bounds, integrality, helpers


def _solve_milp(inst: dict, obj_cap: int | None = None):
    """Solve the MILP with mip_rel_gap=0 (PINNED). obj_cap appends the
    certificate row  <objective> <= obj_cap  to the otherwise IDENTICAL build.
    NO time limit (bimanual rule). Returns the raw scipy result + helpers."""
    import numpy as np
    from scipy.optimize import LinearConstraint, milp

    c, cons, bounds, integrality, helpers = _milp_model(inst)
    if obj_cap is not None:
        # objective row: c . x <= obj_cap  (proves infeasibility structurally)
        cons = list(cons) + [LinearConstraint(c.copy(), -np.inf, float(obj_cap))]
    res = milp(c=c, constraints=cons, integrality=integrality, bounds=bounds,
               options={"mip_rel_gap": 0.0})   # NO time limit
    return res, helpers


def _decode_commitment(res, helpers) -> list[list[int]]:
    """Decode U* from the solved binaries (select u > 0.5), asserting each u is
    within 1e-6 of {0,1}."""
    import numpy as np
    x = np.asarray(res.x)
    T, G = helpers["T"], helpers["G"]
    ui = helpers["ui"]
    U = [[0] * G for _ in range(T)]
    for g in range(G):
        for t in range(T):
            val = float(x[ui(g, t)])
            assert min(abs(val - 0.0), abs(val - 1.0)) <= 1e-6, \
                f"non-binary u[{g},{t}] = {val}"
            U[t][g] = 1 if val > 0.5 else 0
    return U


def _try_solve_uc(inst: dict):
    """Generator-only variant: returns {"c_star","commitment"} on a status-0
    solve, or None if the residue-constrained MILP is INFEASIBLE (status 2) —
    an init-off residue can collide with a peak that needs the unit's capacity,
    which is a legitimate reject-and-redraw, NOT a validation failure. Any
    status in {1,3,4} still raises (no time limit, so those are hard bugs)."""
    res, helpers = _solve_milp(inst)
    if res.status == 2:
        return None
    assert res.status == 0, f"generator MILP status {res.status}: {res.message}"
    c_star = _obj_to_int(float(res.fun))
    U = _decode_commitment(res, helpers)
    regraded = total_cost(inst, U)
    assert regraded is not None, "decoded optimum is unserviceable in the grader"
    assert regraded == c_star, f"decode-and-regrade {regraded} != MILP C* {c_star}"
    return {"c_star": c_star, "commitment": U}


def solve_uc(inst: dict) -> dict:
    """PRIMARY ground truth. Returns {"c_star": int, "c_disc": int, "commitment": U*}.

    Post-solve discipline (abort on failure, never round through a bad solve):
    status 0; binary u; integral objective; DECODE U* and REGRADE it through the
    GRADER's own total_cost -> assert == C* (the decode-and-regrade guard against
    a cost-layer divergence). mip_rel_gap=0 is pinned inside _solve_milp."""
    res, helpers = _solve_milp(inst)
    assert res.status == 0, f"primary MILP status {res.status}: {res.message}"
    c_star = _obj_to_int(float(res.fun))
    U = _decode_commitment(res, helpers)
    # decode-and-regrade: the merit-fill grader must reproduce the MILP objective
    regraded = total_cost(inst, U)
    assert regraded is not None, "decoded optimum is unserviceable in the grader"
    assert regraded == c_star, \
        f"decode-and-regrade {regraded} != MILP C* {c_star}"
    cf = c_floor(inst)
    return {"c_star": c_star, "c_floor": cf, "c_disc": c_star - cf,
            "commitment": U}


def milp_certificate(inst: dict, c_star: int) -> None:
    """MILP-only certificates (the DP does NOT replicate these):
      (a) objective <= C*-1  -> assert res.status == 2 (INFEASIBLE) EXACTLY.
          status is 2 for infeasible; do NOT use res.success (False for BOTH
          infeasible and error). status in {1,3,4} = hard validation failure.
      (b) anti-vacuity control: objective <= C*  -> status 0, objective == C*.
    """
    res_inf, _ = _solve_milp(inst, obj_cap=c_star - 1)
    assert res_inf.status == 2, \
        f"certificate at obj<={c_star - 1}: status {res_inf.status} != 2 " \
        f"({res_inf.message})"
    res_ctl, _ = _solve_milp(inst, obj_cap=c_star)
    assert res_ctl.status == 0, \
        f"control at obj<={c_star}: status {res_ctl.status} ({res_ctl.message})"
    assert _obj_to_int(float(res_ctl.fun)) == c_star, \
        f"control objective {res_ctl.fun} != C* {c_star}"


# ==========================================================================
# §2  naive baselines (difficulty metric + gate attacks)
# ==========================================================================

def per_period_merit_commit(inst: dict) -> list[list[int]]:
    """The naive "per-period merit commit": each hour independently, commit units
    in ascending marginal cost until capacity covers load; ignores min-up/down,
    starts, no-load, and the Pmin sum. Fails by cycling, by the Pmin-valley trap,
    or by feasible-suboptimal over-starting. Fully pinned tie-breaks (cost,
    index)."""
    units = inst["units"]
    T, G = inst["T"], inst["G"]
    order = sorted(range(G), key=lambda g: (units[g]["cost"], g))
    U = [[0] * G for _ in range(T)]
    for t in range(T):
        cap = 0
        for g in order:
            if cap >= inst["load"][t]:
                break
            U[t][g] = 1
            cap += units[g]["pmax"]
    return U


def always_on(inst: dict) -> list[list[int]]:
    """Blanket-commit every unit every hour. Killed by BOTH the Pmin trap
    (sum(pmin over all) > valley load) AND init residues (a unit with a live
    init-off residue forced OFF at t=0 is set ON -> infeasible)."""
    return [[1] * inst["G"] for _ in range(inst["T"])]


# ==========================================================================
# §5  model I/O  — parser + strict validation ladder
# ==========================================================================

def parse_commitment(completion: str, inst: dict):
    """Single shared parse gate — ALL THREE reward functions call this and return
    0.0 on None (format 0 => feasibility 0 => optimality 0). Mirrors
    multiperiod-dispatch.parse_dispatch (array-of-arrays), NOT bimanual's flat
    triples. Returns the T-by-G int matrix or None.

    Extractor: the house keyed regex; square brackets survive [^{}] and there are
    no inner braces. Iterate matches in REVERSE (last-valid-match-wins). Strict
    validation ladder, exception-free, bool BEFORE int:
      - json.loads wrapped in except (ValueError, RecursionError, TypeError)
        (ValueError covers JSONDecodeError AND the >4300-digit int limit;
         RecursionError covers the bracket bomb);
      - obj is a dict; obj['commitment'] is a list of length T;
      - each row is a list of length G;
      - each entry passes isinstance(x, int) and not isinstance(x, bool) and
        x in (0,1) — this rejects 0.9999, 2, "1", True/False, NaN/Inf BY TYPE.
    """
    T, G = inst["T"], inst["G"]
    for raw in reversed(re.findall(r'\{[^{}]*"commitment"[^{}]*\}',
                                   completion, re.DOTALL)):
        try:
            obj = json.loads(raw)
        except (ValueError, RecursionError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        rows = obj.get("commitment")
        if not isinstance(rows, list) or len(rows) != T:
            continue
        ok = True
        matrix: list[list[int]] = []
        for r in rows:
            if not isinstance(r, list) or len(r) != G:
                ok = False
                break
            row_ints: list[int] = []
            for x in r:
                if isinstance(x, bool) or not isinstance(x, int) or x not in (0, 1):
                    ok = False
                    break
                row_ints.append(x)
            if not ok:
                break
            matrix.append(row_ints)
        if not ok:
            continue
        return matrix
    return None


# ==========================================================================
# §7-REWARDS  — explicit gating GRAPH  format => feasibility => optimality
# ==========================================================================

def reward_format(completion: str, inst: dict) -> float:
    """0.10 weight. parse+shape(T-by-G)+0/1-strictness all inside
    parse_commitment."""
    return 1.0 if parse_commitment(completion, inst) is not None else 0.0


def reward_feasibility(completion: str, inst: dict) -> float:
    """0.40 weight. 1.0 iff min-up/min-down automaton legality (incl. init
    residues) AND every hour serviceable; else 0.0 (fail-closed)."""
    U = parse_commitment(completion, inst)
    if U is None:
        return 0.0
    ok, _ = check_commitment_feasibility(inst, U)
    return 1.0 if ok else 0.0


def reward_optimality(completion: str, inst: dict,
                      c_star: int | None = None,
                      c_disc: int | None = None) -> float:
    """0.50 weight. The gating graph, RE-RUN internally (never trusts a cached
    flag):

        0.0 if parse is None
        0.0 if NOT feasible          (re-runs the full feasibility check)
        0.0 if C(U) is None          (any unserviceable hour)
        0.0 if C(U) < C*             (fail-closed; impossible by the exhaustive
                                      DP, so this doubles as a ground-truth alarm)
        else exp(-k * (C(U) - C*) / C_disc)     (DISCRETIONARY normalization, §2)
    """
    U = parse_commitment(completion, inst)
    if U is None:
        return 0.0
    ok, _ = check_commitment_feasibility(inst, U)
    if not ok:
        return 0.0
    cu = total_cost(inst, U)
    if cu is None:
        return 0.0
    if c_star is None:
        c_star = solve_uc(inst)["c_star"]
    if c_disc is None:
        c_disc = c_star - c_floor(inst)
    # fail-closed guards: a non-positive c_disc would divide by zero / flip sign;
    # a sub-C* cost violates the exhaustive DP -> ground-truth alarm.
    if isinstance(c_star, bool) or not isinstance(c_star, int):
        return 0.0
    if isinstance(c_disc, bool) or not isinstance(c_disc, int) or c_disc <= 0:
        return 0.0
    if cu < c_star:
        return 0.0
    return math.exp(-OPTIMALITY_K * (cu - c_star) / c_disc)


REWARD_WEIGHTS = {"reward_format": 0.10, "reward_feasibility": 0.40,
                  "reward_optimality": 0.50}


# ==========================================================================
# §5  prompt
# ==========================================================================

def instance_to_prompt(inst: dict) -> str:
    """The completion contract + full unit table + load vector + ONE worked
    §4-BOUNDARY boundary example + the exact JSON format with a literal matrix of
    BARE integers + the anti-naive warning."""
    units = inst["units"]
    T, G = inst["T"], inst["G"]
    load = inst["load"]

    header = ["unit", "cost($/MWh)", "pmin(MW)", "pmax(MW)", "min_up(h)",
              "min_down(h)", "start_cost($)", "no_load($/h)", "init_on",
              "init_hours"]
    body = []
    for g, u in enumerate(units):
        body.append([f"U{g+1}", str(u["cost"]), str(u["pmin"]), str(u["pmax"]),
                     str(u["min_up"]), str(u["min_down"]), str(u["start_cost"]),
                     str(u["no_load"]), str(u["init_on"]), str(u["init_hours"])])
    widths = [max(len(header[c]), *(len(r[c]) for r in body))
              for c in range(len(header))]

    def fmt_row(r):
        return "  " + " | ".join(r[c].ljust(widths[c]) for c in range(len(header)))
    table = "\n".join([fmt_row(header)] + [fmt_row(r) for r in body])

    loads_txt = "\n".join(f"  Hour {t}: {mw} MW" for t, mw in enumerate(load))

    # literal example matrix (all-zero placeholder of the right shape), BARE ints
    example_matrix = "[" + ", ".join(
        "[" + ", ".join("0" for _ in range(G)) + "]" for _ in range(T)) + "]"

    return f"""You are scheduling day-ahead unit commitment on a single bus over {T} hours \
for a fleet of {G} generating units. Decide, for each hour and each unit, whether \
the unit is ON (1) or OFF (0). Your committed fleet is then dispatched at least \
cost with Pmin floors, and you are graded on TOTAL cost = energy + a start_cost \
each time a unit turns ON + a no_load charge per committed unit-hour. Minimize \
total cost.

Units (all fields integer):
{table}

System load by hour (integer MW):
{loads_txt}

Rules:
1. Each unit's initial status (init_on) and how many hours it has already held \
that status (init_hours) BOTH count toward its min-up / min-down obligation at \
hour 0. A unit that is ON at hour 0 was NOT just started, so it is charged no \
start cost for being ON at hour 0.
2. min-up: once a unit turns ON it must stay ON for at least min_up consecutive \
hours. min-down: once it turns OFF it must stay OFF for at least min_down \
consecutive hours. NO obligation is enforced past the final hour {T-1} (a unit \
turned ON near the end need not complete its min-up run beyond the horizon).
3. Initial-residue arithmetic (the boundary rule): let \
residual = max(0, (min_up if init_on==1 else min_down) - init_hours). The unit is \
FORCED to hold its initial status for hours 0, 1, ..., residual-1; the first hour \
it may switch is hour `residual`. If residual == 0 the unit is free to switch at \
hour 0.
   Worked example: init_on=1, init_hours=1, min_up=3, min_down=2. \
residual = max(0, 3 - 1) = 2, so the unit is FORCED ON at hours 0 and 1; the \
first hour it may switch OFF is hour 2. Switching it OFF at hour 0 or hour 1 is \
INFEASIBLE; switching it OFF at hour 2 is feasible.
4. Balance is a HARD EQUALITY served by merit dispatch: in every hour the \
committed units' outputs must sum EXACTLY to that hour's load, each unit between \
its Pmin and Pmax. So a committed set whose Pmin sum EXCEEDS the load is \
INFEASIBLE (the minimum-generation trap), and a committed set whose Pmax sum is \
BELOW the load is INFEASIBLE (capacity short). An all-off hour with positive load \
is infeasible.

Warning: committing the cheapest sufficient set of units each hour independently \
is usually NOT optimal, and often NOT even feasible — it ignores min-up/min-down \
and can trip the minimum-generation trap in the valleys. You must reason about \
when to carry a unit at no-load through a valley versus pay to restart it.

Respond with your final answer as JSON on the last line, exactly in this format \
(one inner list per hour, {G} values per list in unit order U1..U{G}, each value \
the BARE integer 0 or 1 — NOT 0.0/1.0, NOT true/false, NOT "1"):
{{"commitment": {example_matrix}}}"""


# ==========================================================================
# verifiers entry point  (wiring per bimanual: _text shim, Rubric order)
# ==========================================================================

def build_dataset(num_examples: int = DEFAULT_NUM_EXAMPLES, seed_offset: int = 0):
    rows = []
    for i in range(num_examples):
        inst = generate_instance(seed_offset + i)
        c_star = inst["_c_star"]
        cf = inst["_c_floor"]
        cdisc = inst["_c_disc"]
        u_star = inst["_optimal_commitment"]
        raw = _strip_cache(inst)
        rows.append({
            "question": instance_to_prompt(raw),
            "answer": str(c_star),
            "info": {"instance": raw,
                     "c_star": int(c_star),
                     "c_floor": int(cf),
                     "c_disc": int(cdisc),
                     # RAW list<list<int>> — Arrow-safe, NOT json-encoded
                     "optimal_commitment": u_star},
        })
    return rows


def load_environment(num_examples: int = DEFAULT_NUM_EXAMPLES,
                     seed_offset: int = 0, **kwargs):
    """seed_offset enables disjoint train/eval datasets:
    load_environment(1000) + load_environment(200, seed_offset=1000)."""
    import verifiers as vf
    from datasets import Dataset

    dataset = Dataset.from_list(build_dataset(num_examples, seed_offset=seed_offset))

    def _text(completion):
        if isinstance(completion, str):
            return completion
        parts = []
        for m in completion:
            content = m.get("content") if isinstance(m, dict) \
                else getattr(m, "content", None)
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for pc in content:
                    t = pc.get("text") if isinstance(pc, dict) \
                        else getattr(pc, "text", None)
                    if isinstance(t, str):
                        parts.append(t)
        return " ".join(parts)

    def fmt(completion, info, **kw):
        return reward_format(_text(completion), info["instance"])

    def feas(completion, info, **kw):
        return reward_feasibility(_text(completion), info["instance"])

    def opt(completion, info, **kw):
        return reward_optimality(_text(completion), info["instance"],
                                 c_star=info["c_star"], c_disc=info["c_disc"])

    rubric = vf.Rubric(funcs=[fmt, feas, opt],
                       weights=list(REWARD_WEIGHTS.values()))
    return vf.SingleTurnEnv(dataset=dataset, rubric=rubric, **kwargs)


# ---- public-API aliases (harness/calibration contract names) ----------------
# The validation harness and calibration sweep were written against these
# spec-§7 contract names; they alias this module's internal names 1:1.
primary_certificate = milp_certificate            # C*-1 refutation + control
residual_obligation = init_residual               # init-condition dwell residue
check_feasibility = check_commitment_feasibility  # min-up/down + serviceability
OPT_K = OPTIMALITY_K                              # exp(-k) optimality decay
