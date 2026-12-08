# Thesis01 v1.0.10 — Review Candidate

This package contains a research implementation for inverse weighted 1-median
optimization on cactus graphs. It is a **review candidate**, not a final
mathematically certified release.

## New in v1.0.10

1. **Exact small-cycle transform fallback.** When the fast cycle transform
   cannot reliably order cumulative coordinates, `build_block_transforms`
   retries the affected block using exact `Fraction` arithmetic on the exact
   binary-rational values of the input float64 edge lengths. The fallback is
   restricted to cycles of at most 80 vertices by default. It computes exact
   `D`, `H`, `DH`, and `Da` internally and converts the resulting coefficients
   to float64 only after checking overflow and nonzero underflow. Sparse mode
   retains sparse `D` and `DH`; the bounded fallback temporarily uses O(k^2)
   Fraction work arrays and O(k^3) arithmetic, with k <= 80 by default.

2. **Column scaling in the sparse transformed LP.** After equality row
   scaling, a positive diagonal variable scaling is applied to the sparse LP.
   The solver variables are mapped back to original units before recovery and
   diagnostics. Both original-coordinate LP arrays and the actual column-
   scaled solver arrays are retained in the LP snapshot. Dense mode remains
   without column scaling.

3. **Exact rational LP snapshot audit.** `fraction_lp_primal_dual_certificate`
   interprets finite float64 LP coefficients and solver values as exact binary
   rationals. It checks exact primal feasibility, dual signs, exact
   stationarity, and the primal-dual objective gap. The audit is attached to
   LP results when the snapshot has at most 5,000 nonzeros. A certificate
   applies only to the exact rational LP represented by that snapshot. It does
   not, by itself, prove that rounded transformed coefficients are identical
   to the original graph problem, nor does it certify the original vertex LP.

4. **Lower-memory exact cactus oracle.** Exact all-sources Dijkstra is now
   streamed one candidate at a time, reducing retained distance storage from
   O(n^2) to O(n). Runtime still uses n exact Dijkstra runs, so this is not a
   near-linear large-graph oracle. The default size guard remains explicit.

## Validation

- Unit tests: 54 passed.
- Randomized transformed-vs-direct comparison: 500 cases; maximum relative
  objective gap 7.376655e-12; 12 structured transformed failures used explicit
  direct fallback; zero final feasibility mismatches.
- Extreme transform/fallback: 200 cases; 164 default transformed successes,
  36 structured failures; explicit direct-small fallback solved 200/200.
- Exact transform fallback stress (seed 20261112): 300 extreme cycles; 97
  fast-path builds, 203 Fraction fallback builds, 300/300 integrated builds;
  maximum observed `DH.nnz/(8k)` was 0.6042.
- Small-cactus certification stress: 100 cases; 100 numerical API successes,
  86 KKT diagnostic passes (14 zero-cost shortcuts bypass LP), 62 exact
  Fraction primal-feasible recovered solutions, 38 not exactly median-feasible
  as binary rationals.
- Many-root-block benchmark: up to 1,000 root cycles, 2,001 vertices and
  6,003 LP variables; all solved in the measured environment.

These are reproducible test observations, not universal guarantees.

## Remaining limitations

- Exact dual feasibility is available only for the rationalized LP snapshot.
  HiGHS multipliers usually fail exact stationarity after binary64 rounding;
  in a 100-cycle diagnostic sample, 1 case yielded an exact LP-snapshot
  primal-dual certificate, 98 were not exactly certified, and one zero-cost
  shortcut had no LP snapshot.
- The algebraic dual pullback still targets the untransformed branch-aggregate
  LP. A complete dual map to the original vertex-weight LP is not implemented.
- No exact primal-dual certificate has yet been established for the original
  graph optimization problem in general.
- The exact Fraction primal oracle is memory-improved but still performs one
  exact Dijkstra run per candidate vertex; it is not a scalable exact oracle
  for large cactus graphs.
- The exact cycle fallback is small-cycle only (80 vertices by default) and
  uses bounded dense Fraction intermediates internally.
- Column scaling is integrated only in sparse mode. Dense mode remains a
  reference path without the new column scaling.
- Numerical KKT thresholds remain diagnostics, not exact proofs.

## Run tests

From the extracted package directory:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=. python -m pytest -q tests
```
