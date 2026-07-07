# Calibration

How the instance distribution was designed against measurement, and the
saturation verdict written from the free pre-baseline gates BEFORE any billed
run. Reproduce any number:

```bash
# difficulty sweep + the two free go/no-go gates (DP-computed, $0)
python calibration/measure.py --n 200

# dual-solver validation + certificates + 16 attack gates (NO extra install —
# the cross-check is pure numpy)
N_INSTANCES=200 python tests/test_validation.py
```

Use the validated interpreter for anything that solves: `scipy >= 1.11` is a hard
floor (see decision record 4). Exact-int throughout — no tolerance, anywhere.

## Metrics

- **naive per-period-merit split** — of the naive "commit the cheapest sufficient
  set each hour independently" heuristic (fully pinned tie-breaks; §2 of the
  module docstring), the fraction that is INFEASIBLE (min-down cycle / init
  residue / Pmin trap) vs FEASIBLE-SUBOPTIMAL (over-starting near the breakeven)
  vs already OPTIMAL.
- **always-on infeasibility by cause** — of blanket-commit-every-unit-every-hour,
  the split between the Pmin trap (`sum(pmin over all) > valley load`), a live
  init-min-down residue, and mid-horizon min-down. Broken out because the
  honest-partial gate rung depends on which cause fires (a Pmin trap kills
  feasibility; a non-trap instance with expired residues yields honest partial
  credit).
- **discretionary 2-best gap** `(C_runnerup − C*)/C_disc` — the runner-up premium
  normalized by discretionary cost, from a top-K DP. THIS is the go/no-go, NOT the
  total-cost gap (~0.03%, saturating — decision record 1).
- **plausible-schedule count** — the number of distinct commitment schedules
  within 5% of C_disc, from the top-K DP. The free enumerability gate (G-A): a
  median below ~100 declares the env enumerable.
- **reward separation** — total-reward gap between the optimum and each naive
  baseline (median and mean; ship gate median ≥ 0.08).
- **rejection rate** — raw draws failing the acceptance predicate (distinct
  integer costs, T ≠ G, full-fleet serviceability, C_disc > 0, solve succeeds).
  A rate > 40–50% signals survivor bias — resweep, don't ship.

## Sweep (2026-07-06; reproduce with `calibration/measure.py`, results in sweep_results.json)

Knobs swept on DECOUPLED axes — valley depth for the Pmin-trap share, valley
count/spacing + the coupling lever for enumerability (§2). The DP top-K gate
metrics cost 2–25 s/seed, so the sweep is subsampled from the harness's N = 200
discipline; the table rows below are the n = 20 pass, and the checked-in
`sweep_results.json` is a fast n = 6 confirmatory pass (the go/no-go verdict is
invariant to the sample size — the plausible-count is single-digit at every n).
The shipped-config headline uses the full N = 200 validation.

| config | infeas/subopt/opt | G-B disc gap (med) | G-A plausible (med) | sepOM | sepMA | pmin-trap | pvg-subopt | reject |
|---|---|---|---|---|---|---|---|---|
| **default (shipped)** | **95/0/5** | **1.97%** | **6** | **0.900** | **0.000** | **0%** | **100%** | **8%** |
| valleys=2 | 95/0/5 | 2.21% | 5 | 0.900 | 0.000 | 0% | 100% | 8% |
| valleys=3 | 95/0/5 | 1.86% | 8 | 0.900 | 0.000 | 0% | 100% | 8% |
| couple=off | 80/0/20 | 2.87% | 4 | 0.900 | 0.000 | 0% | 100% | 0% |

The `couple=on` (long mid-merit dwell 4–6) and `T=36` configs are reported from
the shipped-config N=200 validation and the per-metric probes below rather than
this sweep pass — their top-K DP gate metrics cost up to ~25 s/seed at the long
coupling dwell (per-unit timer cap grows to 6), which the sweep subsamples for
that reason. The depth/spacing sweep rows are skipped: the shipped generator
exposes valley depth as `valley_frac` and does not carry a separate
`peak_spacing` knob, so those named configs have no generator target (the sweep
prints `CONFIG SKIPPED` for each rather than silently measuring the default in
their place).

`sepMA` (merit-vs-always-on) is ~0 by construction on this distribution: both
naive baselines fail feasibility on the overwhelmingly infeasibility-dominant
draws, so they collapse to the same low total reward (mean sepMA is even slightly
negative — always-on occasionally lands a feasible hour where per-period-merit
trips a worse infeasibility). The live, informative rung is `sepOM` — optimum vs
per-period-merit — at **median 0.900 / mean 0.840** (the optimum earns full
feasibility + optimality; the naive earns neither). The bottom rung exists but is
deliberately not oversold; the discriminating band is naive → optimal.

### Naive-failure split and always-on-by-cause (default config, n = 30)

- **naive per-period-merit split: 93% infeasible / 3% feasible-suboptimal / 3%
  naive-optimal** (T mix 15 × T=24 + 15 × T=36; the feas-subopt median premium is
  0.36% of C_disc — the breakeven band is thin at G = 5, another face of the
  enumerability finding).
- **always-on infeasible on 57% of instances, broken out BY CAUSE: 100%
  init-min-down-residue, 0% Pmin trap.** On the shipped distribution always-on is
  killed by a live initial-min-down residue (a unit with `init_on = 0` and
  `init_hours < min_down` forced OFF at t = 0, which blanket-commit sets ON),
  NOT by the Pmin valley trap — the depth knob that would raise the Pmin-trap
  share is held down deliberately (decision record 8 keeps this feasibility-trap
  distribution honest rather than dressing a 0.50-weight optimality reward that is
  ~1.0 on most feasible instances). This is why the calibration breaks the cause
  out: the honest-partial gate rung (test gate 3) is built on a hand instance with
  all residues expired, so it does not go seed-flaky.
- **rejection rate 7%** (default config, raw-draw acceptance predicate) — far
  under the 40–50% survivor-bias alarm.

Reading: the discretionary 2-best gap holds ~2% across the runnable configs (the
discretionary normalization is doing its job — decision record 1), but the
plausible-schedule count never approaches the ~100 enumerability threshold. That
settles the difficulty verdict — decision record 8.

## Shipped configuration (v0.1.0)

`DEFAULT_GEN_CONFIG` in `unit_commitment_lite.py`: G = 5 (one cheap-slow
baseload, two mid-merit DECISION units carrying the long coupling dwell, two
expensive-fast peakers, distinct integer costs), T in {24, 36}, multi-valley
integer load. FLOOR TIER is G = 5 / T ∈ {24, 36} multi-valley; the easy
G = 4 / T = 16 tier is DROPPED from the shipped mix (pure Opus-saturators that
dilute signal). T = 36 is included for horizon variety — the DP is invariant in T
(the automaton is per-unit, not per-horizon), so it stays ~40 ms.

Validation on dataset seeds 0–199 (scipy 1.15.3, chunked — decision record 4):

- **0/200** MILP-vs-DP C* mismatches (exact integer equality);
- **0** primary certificate failures (C*−1 → HiGHS status 2 INFEASIBLE + the
  anti-vacuity control at C*), **0** cross-check certificate failures
  (exhaustive-DP min == MILP C*), **0/200** `C_floor ≤ C*` anchor failures,
  **0** solver-status aborts;
- the cross-check additionally cross-validated against 2049 brute-force
  enumerations (0 mismatches incl. runner-up + plausible-count) plus the 46-seed
  brute anchor in the harness;
- G-B discretionary 2-best gap **median 1.97% / mean 3.02% / max 8.31%**;
- G-A plausible-schedule count **median 6 / max 47**;
- timing: MILP primary ~100 ms, refutation ~80 ms, DP ~40 ms (the top-K DP gate
  metrics cost 2–25 s/seed — why the harness subsamples them to 20 seeds and
  chunks the sweep);
- all 16 attack gates green.

Fully deterministic per seed (retry stream `Random((seed+1)·1_000_003 +
attempt)`).

## Decision records

1. **Discretionary-cost normalization (the central difficulty fix).** A large
   unavoidable baseload floor dilutes the total-cost 2-best gap to death:
   `(C_runnerup − C*)/C*` is ~0.03%, so `exp(−k·gap)` scores the runner-up ~0.996
   — the optimum and the second-best are not separated at all, pure saturation.
   The SAME discrete decisions normalized by DISCRETIONARY cost give a healthy
   **median 1.97%** gap. Definition: `C_floor` is the instance-level
   unavoidable-energy floor — `sum_t merit_energy(ALL units, load[t])`, pure
   economic dispatch with every unit treated as committed and free, NO start / NO
   no-load / NO Pmin floor — the cost no commitment choice can undercut.
   `C_disc = C* − C_floor > 0`. The optimality reward normalizes the over-optimum
   excess by C_disc: `exp(−k·(C(U) − C*)/C_disc)`, fail-closed to 0.0 on
   `C(U) < C*` or a `None` hour. This rescue is the reason optimality carries a
   0.50 weight instead of being a near-constant 1.0.

2. **C_floor is Pmin-FREE (a resolved implementation trap).** The build agent's
   first reading floored every unit at its Pmin inside `C_floor` (reusing the
   serviceability-authority `merit_fill`, which correctly floors committed units).
   That forces expensive high-Pmin peakers ON in the floor and inflates energy
   ABOVE C*, making `C_floor > C*` and rejecting **86% of draws** at the
   `C_disc > 0` gate. The correct floor is the Pmin-FREE merit fill: dispatch every
   unit from ZERO by ascending merit with no floor. It is a genuine energy lower
   bound (a real dispatch that respects Pmin floors on committed units can only
   cost the same or more), verified `C_floor ≤ C*` on 200/200. The two roles —
   the Pmin-floored serviceability authority `merit_fill` and the Pmin-free floor
   `merit_energy_cost` — are distinct code paths on purpose and must not be merged.

3. **`mip_rel_gap = 0` is pinned, not precautionary.** scipy.milp's default gap is
   HiGHS's 1e-4, which DOES return a within-tolerance suboptimal incumbent. A
   captured seed returned C = 28,635,200 at the default gap while gap = 0 and the
   DP both give 28,633,400 — off by 1800, relative 6.29e-05, INSIDE the default
   tolerance. `round(C_default) != C_DP` there → a FALSE certificate if the
   default gap were trusted. The MILP passes `options={'mip_rel_gap': 0.0}`
   explicitly, with NO time limit on any solve.

4. **scipy >= 1.11 (a native solver crash) + subprocess-chunked validation (a
   memory leak).** scipy 1.10.0's bundled HiGHS crashes natively (Windows
   0xC0000409, a hard access violation — not a Python exception) on some of this
   env's dense UC MILPs; a reproducer is captured. scipy 1.15.3 validated clean on
   200/200, so `pyproject.toml` pins `scipy >= 1.11`. Separately, scipy/HiGHS
   leaks memory across repeated dense solves (a C-level leak `gc.collect` cannot
   reach — it OOM-kills a single process near seed ~160 at ~5 solves/seed), so the
   N = 200 harness validates in FRESH-PROCESS chunks (each worker does ~25 seeds,
   well under the death point, and its memory is reclaimed on exit). The expensive
   top-K DP gate metrics run on the first 20 seeds — a statistical distribution, a
   size a single process survives.

5. **The dual-paradigm cross-check adds ZERO dependencies (vs the siblings).** The
   cross-check is a hand-rolled pure-numpy exhaustive forward DP over the joint
   unit-status automaton — it imports numpy + stdlib and nothing else. It inherits
   bimanual's certificate/anti-vacuity DISCIPLINE but NOT its implementation
   (bimanual's `xcheck.py` is ortools CP-SAT, an `[validate]` extra; dcopf's is
   pandapower). A static dependency-audit gate (test gate 16) parses both shipped
   files and asserts no forbidden solver is imported. Because the DP proves
   optimality BY CONSTRUCTION (a Bellman minimum over the entire finite feasible
   set), its only certificate obligation is `assert dp_min == c_star` — it does
   NOT replicate the MILP-only two-build (C*−1-infeasible + anti-vacuity control)
   scaffold. Independence is scoped precisely: this certifies the min-up/down +
   commitment COMBINATORIAL layer (Bellman vs branch-and-bound, exact-int vs
   float, automaton vs Rajan-Takriti windows), NOT the merit-fill dispatch-cost
   layer (common-mode via the shared `merit_fill`), which the boundary/
   serviceability gates and the `C_floor ≤ C*` anchor establish separately. The
   zero-extra-dependency story is load-bearing for the numpy+scipy bounty.

6. **Commitment-only, with merit fill completing dispatch.** The model outputs
   ONLY the T-by-G commitment matrix (the smallest answer in the portfolio,
   ~120 tokens); the grader completes dispatch by closed-form merit fill with Pmin
   floors. This keeps every cost an exact integer (no LP in the grading path, zero
   tolerance surface) and isolates the binary commit/decommit + feasibility-
   automaton skill. `C(U)` is `None` (never a partial sum) on any unserviceable
   hour — the one serviceability authority is `merit_fill`'s None predicate
   (`sum(pmin) > load[t] OR sum(pmax) < load[t]`), which the grader, the MILP
   objective reconstruction, and the DP period-cost table all reproduce.

7. **Boundary test-vector table (the canonical UC off-by-one).** One residual
   arithmetic, applied to every row:
   `residual = max(0, (min_up if init_on==1 else min_down) − init_hours)` — the
   unit is forced into its init status for the half-open t-set `[0, residual)`,
   first legal toggle at hour `residual`, no obligation past hour T−1. All 9 rows
   are reproduced independently by the MILP residue u-fixings, the DP automaton
   timer, and the grader's feasibility checker — table COVERAGE is the guarantee
   against the prose-misreading common-mode channel. NEVER inclusive English
   ("through hour k"); every verdict is an explicit t-set (v1's flagship row was
   self-contradictory — the exact off-by-one it existed to kill).

   | init_on | init_hours | min_up | min_down | forced-ON t-set | forced-OFF t-set | first legal toggle |
   |---|---|---|---|---|---|---|
   | 1 | 1 | 3 | 2 | {0,1} | {} | 2 (off@0,off@1 infeasible; off@2 feasible) |
   | 0 | 1 | 2 | 3 | {} | {0,1} | 2 (on@0,on@1 infeasible; on@2 feasible) |
   | 1 | 2 | 3 | 3 | {0} | {} | 1 (residual = 3−2 = 1) |
   | 0 | 2 | 3 | 3 | {} | {0} | 1 (residual = 3−2 = 1) |
   | 1 | 3 | 3 | 2 | {} | {} | 0 (residual = 0 — free at hour 0) |
   | 0 | 5 | 2 | 3 | {} | {} | 0 (init_hours ≥ min_down — free at hour 0) |
   | 1 | 1 | 1 | 1 | {} | {} | 0 (min_up = min_down = 1 degenerate) |
   | 1 | 0 | 3 | 3 | {0,1,2} | {} | 3 (fresh init, forced ON 0–2) |
   | 1 | 1 | 3 | 3 | {0,1} | {} | 2 (end-of-horizon: on T = 3, no obligation past T−1) |

8. **Saturation is the null hypothesis, and it holds — ship as a tier
   discriminator (written BEFORE any billed run).** The pre-committed null
   hypothesis (design red-team gate L3, mirroring bimanual DR-8) was that at
   G ≤ 5 the plausible-commitment space collapses onto a frontier model's
   ~30–100-candidate enumeration ceiling: distinct integer costs fix a merit
   permutation, so each hour is a merit prefix ± one carried unit, and multi-valley
   just applies the closed-form "decommit in the valley where no_load·len >
   start_cost" rule independently per valley — variety across the corpus is not
   search-hardness within an instance. The two FREE pre-baseline gates (computed
   from the DP, $0) measured it:

   - **G-A plausible-schedule count: median 6, max 47** — far under the ~100
     enumerability threshold. The env is ENUMERABLE.
   - **G-B discretionary 2-best gap: median 1.97%** — real separation, and the
     discretionary normalization SUCCEEDED (vs the ~0.03% total-cost dilution that
     would have flatlined the reward).

   So the env will SATURATE at the frontier exactly as predicted. The
   normalization rescued the reward from dilution, but normalization cannot shrink
   the combinatorial space. This ships HONESTLY as a **Haiku-vs-Opus tier
   discriminator** whose distinct role vs the vertical's already-saturated control
   (economic-dispatch) is FEASIBILITY reasoning — the min-up/min-down automaton and
   the Pmin trap are a feasibility trap economic-dispatch has no analog for, and
   the naive split is overwhelmingly infeasibility-dominant (95% of per-period-merit
   draws infeasible; per-valley-greedy measurably suboptimal on 100%). It is NOT a
   graded frontier benchmark, and it is not dressed up as one. Diagnostic spend is
   capped at bimanual's $6.54 mini-probe posture, NOT a $45 baseline; NO frontier
   dollars are chased on knob-fiddling. `OPTIMALITY_K = 6.0` is provisional pending
   that baseline (none has run). Real headroom moves to v0.2 — a spinning-reserve
   margin that breaks per-valley separability (you may be forced to carry reserve
   you would otherwise shed, so "decommit in the valley" becomes wrong via a
   per-hour GLOBAL constraint greedy cannot satisfy locally) while keeping dispatch
   closed-form and the DP exact. NOT ramps — ramps re-collide with
   multiperiod-dispatch's axis and re-import the LP-relaxation certificate tail this
   env deliberately cut.

## Stylizations stated, not hidden

1. **Single bus, no network** — no lines, no losses, no congestion; the network
   axis lives in the earlier siblings (dcopf-grid-verifiers, nodal-pricing-lmp).
2. **No ramps, no reserves in v0.1, time-invariant costs, integer everything** —
   the couplings that make real UC non-separable from dispatch (ramp / reserve /
   network) are exactly what is cut, so the residual intertemporal skill is thin
   BY DESIGN. The honest claim is isolation of the binary commit/decommit +
   feasibility-automaton layer; v0.2's spinning-reserve margin is where
   non-separable headroom is re-introduced.
3. **Closed-form merit fill completes dispatch** — committed units are dispatched
   at least cost with Pmin floors, so the model reasons only about the on/off
   pattern. This makes every cost an exact integer and the grading tolerance-free,
   at the cost of not testing continuous dispatch economics (that is the time
   sibling's job).
4. **G = 5, min-up/min-down ≤ 3** — the small fleet and short dwell keep the DP
   per-unit timer cap small (joint-state count ~1152, invariant in T). A tier with
   min-up/down 6–8 would push the joint-state count toward 10^5–10^6 — still
   tractable, but RE-BENCHMARK before raising dwell limits.
