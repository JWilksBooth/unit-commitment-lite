# Changelog

## 0.1.0 — 2026-07-06

Initial release.

- Day-ahead binary unit commitment on a single bus: given a small fleet (G=5
  units, each with integer marginal cost, Pmin, Pmax, min-up, min-down, start
  cost, no-load cost, and an initial status + hours-in-status) and an hourly
  integer-MW load profile over T in {24, 36}, choose the T-by-G ON/OFF schedule
  that serves load at minimum total cost (energy + start + no-load). Committed
  units are dispatched by closed-form merit fill with Pmin floors, so total cost
  is an exact integer for any serviceable commitment — no LP in the grading path,
  zero tolerance surface anywhere.
- Ground truth: scipy/HiGHS MILP (binary u + startup/shutdown + dispatch,
  Rajan-Takriti min-up/min-down facets, initial-condition residues as hard
  u-fixings, mip_rel_gap=0 pinned). Cross-check: an INDEPENDENT, pure-numpy
  exhaustive forward DP over the joint unit-status automaton whose Bellman
  minimum equals C* by construction — imports numpy + stdlib only, NO solver.
  0/200 MILP-vs-DP mismatches; C*-1 infeasibility + anti-vacuity certificates on
  the MILP for every dataset seed (exact integer costs — no tolerance).
- 16 regression-tested attack gates (15 functional + a static dependency-audit
  gate) with a single shared parse gate and a format => feasibility =>
  optimality zero-cascade invariant; the optimality reward is normalized by
  DISCRETIONARY cost C_disc = C* - C_floor, not total C*.
- Difficulty metrics: naive per-period-merit failure split, always-on
  infeasibility broken out by cause, and the two free pre-baseline go/no-go gates
  (plausible-schedule count + discretionary 2-best gap). Calibrated by sweep —
  see CALIBRATION.md for the shipped config and the saturation decision record.
