"""Calibration harness — SATURATION IS THE NULL HYPOTHESIS (spec §2/§7).

Two FREE pre-baseline go/no-go gates run FIRST, before any billed Opus dollar
(both computed from the DP, $0):

  G-A  plausible-schedule count — the number of DISTINCT commitment schedules
       within 5% of DISCRETIONARY C* (C(U) - C* <= 0.05 * C_disc), via the
       top-K DP. If the MEDIAN plausible-count is < ~100, the env is ENUMERABLE:
       declare it LOUDLY.
  G-B  discretionary 2-best gap distribution — the median (C_runnerup - C*)/C_disc.
       If below the non-obvious threshold under exp(-k), a <1-2% gap masks
       saturation rather than grading it: declare it LOUDLY.

If EITHER gate trips (or the coupling lever cannot make per-valley-greedy
measurably suboptimal), measure.py prints the honest verdict LOUDLY and the
operator writes the CALIBRATION.md saturation decision record (mirroring bimanual
DR-8: ship as a Haiku-vs-Opus TIER DISCRIMINATOR on FEASIBILITY reasoning) BEFORE
any billed run. No frontier dollars get chased on knob-fiddling.

Also reports, on DECOUPLED axes (valley DEPTH -> Pmin-trap share; valley
COUNT/spacing + the COUPLING lever -> enumerability):
  - the three-way naive-failure split (infeasible / feas-subopt / naive-optimal);
  - always-on infeasibility broken out BY CAUSE (Pmin-trap vs init-min-down-
    residue vs mid-horizon min-down);
  - both separation ship-gates reporting MEAN and MEDIAN + per-class;
  - the per-mechanism decision share (gate 3 <= 50%, Pmin-trap <= 40%);
  - the coupling-lever verification (per-valley-greedy measurably suboptimal);
  - the feasibility REJECTION rate (>40-50% -> resweep, survivor bias alarm).

    python calibration/measure.py --n 200        (N_INSTANCES env var; --n for a quick pass)

Exact-int throughout (no REL_TOL). Hard aborts on solver status in {1,3,4}.
Writes sweep_results.json.

API contract (coded against the §2/§3/§4/§6/§7 signatures; main module + xcheck.py
are written CONCURRENTLY by other agents — this file does not read their source):
  unit_commitment_lite:
    generate_instance(seed, **cfg) -> inst ; build_instance(rng, **cfg) -> inst
    DEFAULT_GEN_CONFIG: dict ; MSTAR/accept band constants are internal
    merit_fill(committed, D_t, units) -> (mw, energy) | None
    c_floor(inst) -> int
    solve_uc(inst) -> {"c_star","c_floor","c_disc","commitment"}
    check_feasibility(inst, matrix) -> (bool, list)
    total_cost(inst, matrix) -> int | None
    residual_obligation(init_on, init_hours, min_up, min_down) -> int
    reward_format / reward_feasibility(completion, inst) -> float
    reward_optimality(completion, inst, c_star, c_disc) -> float
    OPT_K: float
  xcheck:
    solve_uc_crosscheck(inst) -> int
    crosscheck_secondbest(inst) -> int | None
    crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05) -> int
"""

import sys, os, json, math, argparse, random
from statistics import mean, median
# math.exp is used to ground the G-B verdict in the actual exp(-OPT_K*gap) curve.

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unit_commitment_lite import (
    generate_instance, build_instance, solve_uc,
    check_feasibility, total_cost, residual_obligation,
    reward_format, reward_feasibility, reward_optimality,
    DEFAULT_GEN_CONFIG, REWARD_WEIGHTS, OPT_K,
)
from xcheck import crosscheck_secondbest, crosscheck_plausible_count

# Weights pinned by the spec §7-REWARDS; assert then use literals.
W_FORMAT, W_FEAS, W_OPT = 0.10, 0.40, 0.50
assert sorted(REWARD_WEIGHTS.values()) == [W_FORMAT, W_FEAS, W_OPT], \
    f"REWARD_WEIGHTS drifted from the 0.10/0.40/0.50 house split: {REWARD_WEIGHTS}"

# ---- pre-baseline go/no-go thresholds (spec §2) -----------------------------
G_A_PLAUSIBLE_MIN = 100        # median plausible-count below this => ENUMERABLE
G_B_GAP_MIN = 0.02             # median discretionary 2-best gap below this =>
#                                SATURATED (a <1-2% gap masks rather than grades)
# ---- ship-gate thresholds (spec §7-SHIP GATES) ------------------------------
SEP_MEDIAN_MIN = 0.08          # median total-reward separation, both ladders
PMIN_TRAP_MAX = 0.40           # Pmin-trap share ceiling while keeping >=2 valleys
MECH_SHARE_MAX = 0.50          # no single mechanism decides >50% of non-naive-opt
REJECT_ALARM = 0.40            # rejection rate above this => resweep (survivor bias)

# Sweep knobs on DECOUPLED axes (spec §2/§7-CALIBRATION). Keys must match
# DEFAULT_GEN_CONFIG in the main module; unknown keys are remapped by unique
# substring match with a printed note, else the config is SKIPPED LOUDLY (the
# sweep NEVER silently measures the default config in place of a named one).
# DEPTH axis (Pmin-trap share): valley_depth. COUNT/spacing + COUPLING axis
# (enumerability): n_valleys, peak_spacing, and the valley-coupling lever that
# draws mid-merit deciders' min_up/min_down LONG relative to inter-valley peak
# spacing (§2 VALLEY-COUPLING).
SWEEP = [
    # ---- valley DEPTH axis (controls the Pmin-trap share) ----
    ("depth=shallow",       {"valley_depth_range": (2, 4)}),
    ("depth=mid",           {"valley_depth_range": (4, 7)}),
    ("depth=deep",          {"valley_depth_range": (7, 11)}),
    # ---- valley COUNT / spacing axis (controls enumerability) ----
    ("valleys=2",           {"n_valleys": 2}),
    ("valleys=3",           {"n_valleys": 3}),
    ("spacing=tight",       {"peak_spacing_range": (2, 3)}),
    ("spacing=wide",        {"peak_spacing_range": (5, 7)}),
    # ---- the VALLEY-COUPLING lever (the one lever that plausibly breaks the
    #      memorizable per-valley "decommit in the valley" rule) ----
    ("couple=off",          {"coupling_dwell_range": (1, 3)}),
    ("couple=on",           {"coupling_dwell_range": (4, 6)}),   # min_up > peak span
    # ---- horizon variety (DP is T-invariant, §4) ----
    ("T=36",                {"T": 36}),
    # ---- band-targeting combos ----
    ("mid+2valleys+couple",  {"valley_depth_range": (4, 7), "n_valleys": 2,
                              "coupling_dwell_range": (4, 6)}),
    ("mid+3valleys+couple",  {"valley_depth_range": (4, 7), "n_valleys": 3,
                              "coupling_dwell_range": (4, 6)}),
]


def resolve_config(cfg):
    """Map sweep knob names onto DEFAULT_GEN_CONFIG keys. Exact match first; else
    a unique bidirectional-substring match (catches _range suffixes) with a
    printed note; else None -> the config is skipped LOUDLY."""
    out = {}
    for k, v in cfg.items():
        if k in DEFAULT_GEN_CONFIG:
            out[k] = v
            continue
        cands = [dk for dk in DEFAULT_GEN_CONFIG if k in dk or dk in k]
        if len(cands) == 1:
            print(f"  NOTE: knob '{k}' remapped to DEFAULT_GEN_CONFIG key "
                  f"'{cands[0]}'", flush=True)
            out[cands[0]] = v
        else:
            print(f"  SKIP: knob '{k}' not in DEFAULT_GEN_CONFIG "
                  f"(candidates: {cands or 'none'}) — rename to match the "
                  f"generator", flush=True)
            return None
    return out


# ---------------------------------------------------------------- naive baselines

def always_on(inst):
    return [[1] * inst["G"] for _ in range(inst["T"])]


def per_period_merit(inst):
    """The naive 'per-period merit commit' (§2): each hour independently commit
    units in ascending marginal cost until sum(pmax) covers load; ignores
    min-up/down, starts, no-load, Pmin sum. Pinned tie-break (cost, index)."""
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


# ---- always-on infeasibility broken out BY CAUSE (§2 red-team H2) ------------

def always_on_infeasibility_cause(inst):
    """Classify WHY blanket-commit-every-unit-every-hour is infeasible, or None
    if it is actually feasible. Causes (checked in the order the automaton /
    balance would reject them):
      - 'init_min_down_residue': a unit with init_on=0 and a live residual is
        forced OFF at t<residual, but always-on sets it ON at t=0 (§2).
      - 'pmin_trap': sum(pmin over ALL units) > load[t] for some hour t (§2).
      - 'mid_horizon': neither of the above but the grader still rejects
        (defensive catch-all; should be empty in practice).
    """
    G = inst["G"]
    # init residue: any init_on=0 unit with residual>0 is forced OFF at t=0
    for u in inst["units"]:
        if u["init_on"] == 0:
            res = residual_obligation(u["init_on"], u["init_hours"],
                                      u["min_up"], u["min_down"])
            if res > 0:
                return "init_min_down_residue"
    # Pmin trap: committing everyone overshoots some hour's load at the floor
    allset = range(G)
    pmin_sum = sum(inst["units"][i]["pmin"] for i in allset)
    for d in inst["load"]:
        if pmin_sum > d:
            return "pmin_trap"
    # if neither structural cause fired, ask the grader directly
    ok, _ = check_feasibility(inst, always_on(inst))
    return None if ok else "mid_horizon"


# ---------------------------------------------------------------- reward-space

def total_reward(matrix, inst, c_star, c_disc):
    a = json.dumps({"commitment": [[int(x) for x in row] for row in matrix]})
    return (W_FORMAT * reward_format(a, inst)
            + W_FEAS * reward_feasibility(a, inst)
            + W_OPT * reward_optimality(a, inst, c_star, c_disc))


# ---- per-valley-greedy (the memorizable dominant rule the coupling lever must
#      break) ------------------------------------------------------------------

def _valley_hours(load):
    """Local-minimum hours: strictly lower than both neighbours (interior) or
    lower than the single neighbour (endpoints). A cheap structural proxy for the
    'valleys' the per-valley rule reasons over."""
    T = len(load)
    v = []
    for t in range(T):
        left = load[t - 1] if t > 0 else load[t] + 1
        right = load[t + 1] if t < T - 1 else load[t] + 1
        if load[t] < left and load[t] <= right:
            v.append(t)
    return v


def per_valley_greedy(inst):
    """Apply 'decommit in the valley where no_load*len > start_cost, per valley
    INDEPENDENTLY' — the closed-form dominant rule §2 warns is memorizable. Start
    from always-on, and in each valley hour drop the most-expensive committed
    units whose per-valley no_load carry exceeds their restart cost, IGNORING the
    cross-valley min-up obligation (that omission is exactly what the coupling
    lever punishes). Returns a matrix (may be automaton-infeasible — that is the
    point; graded through the grader downstream)."""
    T, G = inst["T"], inst["G"]
    m = [[1] * G for _ in range(T)]
    valleys = set(_valley_hours(inst["load"]))
    for t in valleys:
        for i in range(G):
            u = inst["units"][i]
            # crude per-hour breakeven: shedding this unit for one valley hour
            # saves no_load now but risks a restart; per-valley-greedy sheds when
            # the single-hour no_load exceeds an amortized restart share.
            if u["no_load"] > 0 and u["no_load"] >= u["start_cost"] / max(1, len(valleys)):
                m[t][i] = 0
    return m


# ---------------------------------------------------------------- rejection rate

def rejection_rate(cfg, k, seed_base=900_000):
    """Raw draws through the SAME acceptance predicate generate_instance applies
    (C_disc>0, distinct costs, T!=G, capacity/serviceability, solve succeeds).
    A rate > 40-50% signals an over-constrained regime whose survivors are
    unrepresentative (survivor bias) -> RESWEEP (§7-CALIBRATION red-team M5).
    A solver status in {1,3,4} during a probe is a HARD abort, not a reject."""
    rejects = 0
    for i in range(k):
        rng = random.Random(seed_base + i)
        try:
            inst = build_instance(rng, **cfg)
        except (ValueError, AssertionError):
            # generator's own reject path (C_disc<=0, degenerate draw, etc.)
            rejects += 1
            continue
        try:
            solve_uc(inst)
        except AssertionError as e:
            if _is_abort_status(str(e)):
                raise AssertionError(
                    f"rejection-rate probe hit solver status in {{1,3,4}} — "
                    f"HARD abort (NO limits rule): {e}")
            rejects += 1
    return rejects / k


# ---------------------------------------------------------------- per-instance

def measure_instance(inst):
    sol = solve_uc(inst)                       # raises on status {1,3,4}
    c_star, c_disc = sol["c_star"], sol["c_disc"]
    U = sol["commitment"]

    # decode-and-regrade sanity (cheap, keeps a cost-layer bug from polluting the
    # calibration silently)
    ok_opt, _ = check_feasibility(inst, U)
    assert ok_opt and total_cost(inst, U) == c_star, \
        "solve_uc optimum failed grader regrade in calibration"

    # naive baselines
    ao = always_on(inst)
    pm = per_period_merit(inst)
    ok_ao, _ = check_feasibility(inst, ao)
    ok_pm, _ = check_feasibility(inst, pm)
    c_ao = total_cost(inst, ao)        # None if any unserviceable hour
    c_pm = total_cost(inst, pm)

    # three-way naive split, keyed on the per-period-merit baseline (§2's "naive
    # per-period merit commit"): INFEASIBLE (a or b) / FEAS-SUBOPT (c) / OPTIMAL
    if not ok_pm or c_pm is None:
        naive_class = "infeasible"
        naive_premium = None
    elif c_pm == c_star:
        naive_class = "naive_optimal"
        naive_premium = 0.0
    else:
        naive_class = "feas_subopt"
        naive_premium = (c_pm - c_star) / c_disc   # premium normalized by C_disc

    # always-on: feasible? if not, WHY (broken out by cause)
    ao_cause = always_on_infeasibility_cause(inst)

    # coupling lever probe: is per-valley-greedy MEASURABLY suboptimal here?
    # (feasible-but-above-optimal, OR infeasible-by-cross-valley-obligation)
    pvg = per_valley_greedy(inst)
    ok_pvg, _ = check_feasibility(inst, pvg)
    c_pvg = total_cost(inst, pvg)
    if not ok_pvg or c_pvg is None:
        pvg_suboptimal = True          # cross-valley obligation broke it
    else:
        pvg_suboptimal = c_pvg > c_star

    # top-K DP: runner-up gap (G-B) and plausible-count (G-A)
    rup = crosscheck_secondbest(inst)
    disc_gap = ((rup - c_star) / c_disc) if rup is not None else None
    plaus = crosscheck_plausible_count(inst, c_star, c_disc, frac=0.05)

    return {
        "c_star": c_star, "c_disc": c_disc,
        "naive_class": naive_class,
        "naive_premium": naive_premium,
        "ao_feasible": ok_ao and c_ao is not None,
        "ao_cause": ao_cause,
        "sep_opt_vs_merit": (total_reward(U, inst, c_star, c_disc)
                             - total_reward(pm, inst, c_star, c_disc)),
        "sep_merit_vs_ao": (total_reward(pm, inst, c_star, c_disc)
                            - total_reward(ao, inst, c_star, c_disc)),
        "pvg_suboptimal": pvg_suboptimal,
        "disc_gap": disc_gap,
        "plausible": plaus,
    }


# ---------------------------------------------------------------- per-config

def _safe_median(xs):
    return median(xs) if xs else 0.0


def _safe_mean(xs):
    return mean(xs) if xs else 0.0


def measure_config(cfg, n):
    rows = [measure_instance(generate_instance(s, **cfg)) for s in range(n)]

    # three-way naive split
    classes = [r["naive_class"] for r in rows]
    n_infeas = classes.count("infeasible")
    n_subopt = classes.count("feas_subopt")
    n_optimal = classes.count("naive_optimal")
    subopt_prems = [r["naive_premium"] for r in rows
                    if r["naive_class"] == "feas_subopt"]

    # always-on infeasibility BY CAUSE (only over the infeasible always-on rows)
    ao_infeasible = [r for r in rows if not r["ao_feasible"]]
    cause_counts = {"pmin_trap": 0, "init_min_down_residue": 0,
                    "mid_horizon": 0}
    for r in ao_infeasible:
        c = r["ao_cause"]
        if c in cause_counts:
            cause_counts[c] += 1
    # Pmin-trap share over ALL instances (the DEPTH-axis knob target <=40%)
    pmin_trap_share = cause_counts["pmin_trap"] / n

    # separation ship-gates — MEAN and MEDIAN + per-class
    sep_om = [r["sep_opt_vs_merit"] for r in rows]
    sep_ma = [r["sep_merit_vs_ao"] for r in rows]
    # per-class breakdown of the opt-vs-merit ladder (bimodal baselines need it)
    sep_om_feas = [r["sep_opt_vs_merit"] for r in rows
                   if r["naive_class"] != "infeasible"]
    sep_om_infeas = [r["sep_opt_vs_merit"] for r in rows
                     if r["naive_class"] == "infeasible"]

    # coupling-lever verification
    pvg_subopt_share = sum(r["pvg_suboptimal"] for r in rows) / n

    # G-A / G-B distributions
    plaus = [r["plausible"] for r in rows]
    disc_gaps = [r["disc_gap"] for r in rows if r["disc_gap"] is not None]

    # rejection rate (survivor-bias alarm) — scaled to the pass size
    rej_k = max(25, min(100, n))
    rej = rejection_rate(cfg, rej_k)

    # per-mechanism decision share over the non-naive-optimal instances (§7 gate 3
    # <=50%): the three mechanisms are Pmin-trap infeasibility, init-residue
    # infeasibility, and feas-subopt (breakeven). "no single mechanism > 50%."
    non_opt = n - n_optimal
    mech_shares = {}
    if non_opt > 0:
        mech_shares = {
            "pmin_trap": cause_counts["pmin_trap"] / non_opt,
            "init_residue": cause_counts["init_min_down_residue"] / non_opt,
            "feas_subopt": n_subopt / non_opt,
        }
    max_mech_share = max(mech_shares.values()) if mech_shares else 0.0

    return {
        "n": n,
        # three-way naive split
        "naive_infeasible_rate": n_infeas / n,
        "naive_feas_subopt_rate": n_subopt / n,
        "naive_optimal_rate": n_optimal / n,
        "feas_subopt_median_premium": _safe_median(subopt_prems),
        # always-on by cause
        "ao_infeasible_rate": len(ao_infeasible) / n,
        "ao_cause_counts": cause_counts,
        "pmin_trap_share": pmin_trap_share,
        # separation
        "sep_opt_vs_merit_median": _safe_median(sep_om),
        "sep_opt_vs_merit_mean": _safe_mean(sep_om),
        "sep_merit_vs_ao_median": _safe_median(sep_ma),
        "sep_merit_vs_ao_mean": _safe_mean(sep_ma),
        "sep_opt_vs_merit_feas_median": _safe_median(sep_om_feas),
        "sep_opt_vs_merit_infeas_median": _safe_median(sep_om_infeas),
        # coupling lever
        "pvg_suboptimal_share": pvg_subopt_share,
        # mechanism share
        "max_mechanism_share": max_mech_share,
        "mechanism_shares": mech_shares,
        # G-A / G-B
        "plausible_median": _safe_median(plaus),
        "plausible_mean": _safe_mean(plaus),
        "plausible_max": max(plaus) if plaus else 0,
        "disc_gap_median": _safe_median(disc_gaps),
        "disc_gap_mean": _safe_mean(disc_gaps),
        "disc_gap_max": max(disc_gaps) if disc_gaps else 0.0,
        "runnerup_count": len(disc_gaps),
        # survivor bias
        "rejection_rate": rej,
    }


# ---------------------------------------------------------------- reporting

def fmt(label, r):
    return (f"{label:<24} | {r['naive_infeasible_rate']*100:4.0f}/"
            f"{r['naive_feas_subopt_rate']*100:4.0f}/"
            f"{r['naive_optimal_rate']*100:4.0f} | "
            f"{r['disc_gap_median']*100:6.2f}% | "
            f"{r['plausible_median']:6.0f} | "
            f"{r['sep_opt_vs_merit_median']:6.3f} | "
            f"{r['sep_merit_vs_ao_median']:6.3f} | "
            f"{r['pmin_trap_share']*100:5.0f}% | "
            f"{r['pvg_suboptimal_share']*100:5.0f}% | "
            f"{r['rejection_rate']*100:5.0f}%")


def go_no_go(label, r):
    """The two FREE pre-baseline gates + the coupling-lever go/no-go. Returns
    (passed: bool, verdict_lines: list[str])."""
    lines, passed = [], True
    # G-A plausible-schedule count
    if r["plausible_median"] < G_A_PLAUSIBLE_MIN:
        passed = False
        lines.append(
            f"  [G-A TRIPPED] {label}: median plausible-schedule count "
            f"{r['plausible_median']:.0f} < ~{G_A_PLAUSIBLE_MIN} — the env is "
            f"ENUMERABLE (a frontier model can enumerate the <=5%-of-C_disc set).")
    # G-B discretionary 2-best gap. "Visibly below 1.0 under exp(-k)" is made
    # concrete: score the runner-up at the median gap through the SHIPPED reward
    # curve exp(-OPT_K * gap) and report it.
    rup_score = math.exp(-OPT_K * r["disc_gap_median"])
    if r["disc_gap_median"] < G_B_GAP_MIN:
        passed = False
        lines.append(
            f"  [G-B TRIPPED] {label}: median discretionary 2-best gap "
            f"{r['disc_gap_median']*100:.2f}% < {G_B_GAP_MIN*100:.0f}% — the "
            f"runner-up scores exp(-{OPT_K:g}*gap) = {rup_score:.4f} (NOT "
            f"visibly below 1.0); this masks saturation rather than grading it.")
    # coupling lever
    if r["pvg_suboptimal_share"] <= 0.0:
        passed = False
        lines.append(
            f"  [COUPLING TRIPPED] {label}: per-valley-greedy is NEVER "
            f"measurably suboptimal — there is no intertemporal skill beyond the "
            f"merit-fill economic dispatch already tested.")
    return passed, lines


def ship_gate_flags(label, r):
    """Hard ship gates (§7-SHIP GATES) beyond the two pre-baseline gates."""
    out = []
    if r["sep_opt_vs_merit_median"] < SEP_MEDIAN_MIN:
        out.append(f"  FLAG {label}: opt-vs-merit separation median "
                   f"{r['sep_opt_vs_merit_median']:.3f} < {SEP_MEDIAN_MIN}")
    if r["sep_merit_vs_ao_median"] < SEP_MEDIAN_MIN:
        out.append(f"  FLAG {label}: merit-vs-always-on separation median "
                   f"{r['sep_merit_vs_ao_median']:.3f} < {SEP_MEDIAN_MIN}")
    if r["pmin_trap_share"] > PMIN_TRAP_MAX:
        out.append(f"  FLAG {label}: Pmin-trap share "
                   f"{r['pmin_trap_share']*100:.0f}% > {PMIN_TRAP_MAX*100:.0f}% "
                   f"— feasibility-dominant, decouple the DEPTH axis")
    if r["max_mechanism_share"] > MECH_SHARE_MAX:
        out.append(f"  FLAG {label}: a single mechanism decides "
                   f"{r['max_mechanism_share']*100:.0f}% of non-naive-optimal "
                   f"instances (> {MECH_SHARE_MAX*100:.0f}%) — anti-enumerability")
    if r["rejection_rate"] > REJECT_ALARM:
        out.append(f"  FLAG {label}: rejection rate {r['rejection_rate']*100:.0f}% "
                   f"> {REJECT_ALARM*100:.0f}% — survivor bias, RESWEEP not ship")
    return out


def _is_abort_status(msg):
    m = msg.lower()
    if "status 2" in m:
        return False
    return any(f"status {s}" in m for s in (1, 3, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int,
                    default=int(os.environ.get("N_INSTANCES", "200")))
    args = ap.parse_args()
    n = args.n

    print(f"unit-commitment-lite calibration — n={n} per config "
          f"(SATURATION IS THE NULL HYPOTHESIS)\n", flush=True)

    # pre-flight: resolve every sweep config before spending solver time
    runnable = [("default (shipped)", {}, {})]
    for label, cfg in SWEEP:
        resolved = resolve_config(cfg)
        if resolved is None:
            print(f"CONFIG SKIPPED: {label}", flush=True)
        else:
            runnable.append((label, cfg, resolved))
    print(f"pre-flight: {len(runnable)}/{len(SWEEP) + 1} configs runnable\n",
          flush=True)

    print("  split   = naive infeasible / feas-subopt / naive-optimal  (%)")
    print("  G-B gap = median discretionary 2-best gap (target ~2%, >=2% ships)")
    print("  G-A cnt = median plausible-schedule count (>=~100 ships; <100 = ENUMERABLE)")
    print("  sepOM   = opt-vs-merit reward separation, median (ship >= 0.08)")
    print("  sepMA   = merit-vs-always-on reward separation, median (ship >= 0.08)")
    print("  pmin    = Pmin-trap share (hold <= 40% with >= 2 valleys)")
    print("  pvg     = per-valley-greedy measurably-suboptimal share (coupling lever)")
    print("  rej     = raw-draw rejection rate (> 40-50% => survivor bias, resweep)")
    header = (f"{'config':<24} | infeas/subopt/opt | G-B gap | G-A cnt | sepOM  "
              f"| sepMA  | pmin  |  pvg  |  rej")
    print(f"\n{header}\n{'-' * len(header)}", flush=True)

    results, ship_flags, gng_lines, any_trip = {}, [], [], False
    for label, cfg, resolved in runnable:
        try:
            r = measure_config(resolved, n)
        except AssertionError as e:
            if _is_abort_status(str(e)):
                print(f"\nHARD ABORT on config '{label}': solver status in "
                      f"{{1,3,4}} — NO limits rule. {e}", flush=True)
                raise
            raise
        results[label] = {
            "config": {k: list(v) if isinstance(v, tuple) else v
                       for k, v in cfg.items()},
            "metrics": r,
        }
        print(fmt(label, r), flush=True)
        ship_flags += ship_gate_flags(label, r)
        passed, lines = go_no_go(label, r)
        gng_lines += lines
        if not passed:
            any_trip = True

    # ---- MEAN / per-class detail block (bimodal baselines need the mean) -----
    print("\n--- separation MEAN + per-class (bimodal baselines need the mean) ---",
          flush=True)
    for label in results:
        m = results[label]["metrics"]
        print(f"  {label:<24} | opt-vs-merit mean {m['sep_opt_vs_merit_mean']:+.3f} "
              f"(feas-only med {m['sep_opt_vs_merit_feas_median']:+.3f}, "
              f"infeas-only med {m['sep_opt_vs_merit_infeas_median']:+.3f}) | "
              f"merit-vs-ao mean {m['sep_merit_vs_ao_mean']:+.3f}", flush=True)

    # ---- always-on infeasibility BY CAUSE ------------------------------------
    print("\n--- always-on infeasibility BY CAUSE (Pmin-trap / init-min-down / "
          "mid-horizon) ---", flush=True)
    for label in results:
        m = results[label]["metrics"]
        c = m["ao_cause_counts"]
        print(f"  {label:<24} | ao-infeasible {m['ao_infeasible_rate']*100:4.0f}% "
              f"| pmin-trap {c['pmin_trap']:4d} | init-min-down {c['init_min_down_residue']:4d} "
              f"| mid-horizon {c['mid_horizon']:4d}", flush=True)

    # ---- ship-gate flags -----------------------------------------------------
    if ship_flags:
        print("\n--- SHIP-GATE FLAGS ---", flush=True)
        for f in ship_flags:
            print(f, flush=True)

    # ---- the two FREE pre-baseline go/no-go gates — the HEADLINE verdict ------
    print("\n" + "=" * 72, flush=True)
    print("FREE PRE-BASELINE GO/NO-GO (G-A plausible-count + G-B discretionary "
          "gap + coupling)", flush=True)
    print("=" * 72, flush=True)
    if any_trip:
        print("\n*** VERDICT: ENUMERABLE / SATURATED — DO NOT chase the frontier "
              "with knobs. ***", flush=True)
        for line in gng_lines:
            print(line, flush=True)
        print("\n  ACTION (spec §2/§7, bimanual DR-8): WRITE the CALIBRATION.md "
              "saturation decision record BEFORE any billed Opus run. Ship "
              "v0.1.0 as a Haiku-vs-Opus TIER DISCRIMINATOR whose distinct role "
              "vs the already-saturated economic-dispatch control is FEASIBILITY "
              "reasoning (min-up/down automaton + Pmin trap — a feasibility trap "
              "economic-dispatch lacks). Cap diagnostic spend at ~$6.54 "
              "(mini-probe, NOT a $45 baseline). Real headroom -> v0.2 "
              "spinning-reserve margin. NO frontier dollars on knob-fiddling.",
              flush=True)
    else:
        # measure the honest verdict even when it passes: report which config(s)
        # clear ALL gates, so the shipped mix is named, not assumed.
        cleared = []
        for label in results:
            m = results[label]["metrics"]
            passed, _ = go_no_go(label, m)
            if (passed and m["sep_opt_vs_merit_median"] >= SEP_MEDIAN_MIN
                    and m["sep_merit_vs_ao_median"] >= SEP_MEDIAN_MIN
                    and m["pmin_trap_share"] <= PMIN_TRAP_MAX
                    and m["rejection_rate"] <= REJECT_ALARM):
                cleared.append(label)
        print("\n*** VERDICT: REAL HEADROOM — both free gates + coupling lever "
              "PASS on at least one config. ***", flush=True)
        print(f"  configs clearing EVERY ship gate: "
              f"{cleared or 'NONE (tighten toward the band)'}", flush=True)
        print("  ACTION: ship the FLOOR-TIER mix (G=5/T=24 multi-valley; T=36 for "
              "horizon variety; NO easy G=4/T=16). A billed Opus baseline is "
              "gated on the maintainer's explicit go + quote (spec §7 DELIVERABLES).",
              flush=True)

    print("\nship gates: G-A plausible-count >= ~100 | G-B disc-gap median >= 2% "
          "| coupling lever produces measurably-suboptimal per-valley-greedy | "
          "sepOM & sepMA median >= 0.08 | Pmin-trap <= 40% w/ >=2 valleys | "
          "rejection <= 40-50%", flush=True)

    out = os.path.join(os.path.dirname(__file__), "sweep_results.json")
    with open(out, "w") as f:
        json.dump({"n_per_config": n,
                   "go_no_go_tripped": any_trip,
                   "thresholds": {
                       "G_A_plausible_min": G_A_PLAUSIBLE_MIN,
                       "G_B_gap_min": G_B_GAP_MIN,
                       "sep_median_min": SEP_MEDIAN_MIN,
                       "pmin_trap_max": PMIN_TRAP_MAX,
                       "mech_share_max": MECH_SHARE_MAX,
                       "reject_alarm": REJECT_ALARM,
                   },
                   "results": results}, f, indent=2)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
