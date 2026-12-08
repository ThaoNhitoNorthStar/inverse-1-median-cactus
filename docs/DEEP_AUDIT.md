# Thesis01 — Deep Audit & Engineering Readiness

**Audit date:** 2026-12-08  
**Audit scope:** source artifacts actually available in the workspace; primarily the complete runnable v1.0.10 review candidate and the partial v1.1.2 recovered source snapshot.  
**Disposition:** research/review candidate only — **NOT production-certified**.

## 1. Executive disposition

The available implementation is a Python research library for inverse weighted 1-median optimization on cactus graphs. It is not a network service: no HTTP endpoints, authentication layer, database, frontend, message queue, or long-running daemon is present. Consequently, web-service controls such as CORS, API auth, request rate limiting, and docker-compose service orchestration are not applicable to the current source tree. The appropriate engineering target is a reproducible Python package/test environment.

The runnable v1.0.10 review candidate is testable and passed the checks listed in `TEST_RESULTS.md`. However, its own documentation explicitly limits what the numerical and exact-rational certificates establish. In particular, an exact certificate for the rationalized LP snapshot does not prove equivalence to the original graph optimization problem; the dual pullback to the original vertex-weight LP is incomplete; and no general exact primal-dual certificate for the original graph problem is established. These are mathematical assurance blockers, not cosmetic code-quality issues. We did not alter algorithmic mathematics to avoid silently changing the thesis model.

The selected v1.1.2 baseline remains frozen but unverified at byte level. The recovered v1.1.2 source is incomplete: only `block_cut_dp.py` and text evidence are available; required modules (`thesis01.core`, `thesis01.exact_graph_lp`), full test suite, build metadata, and original wheel/archive bytes are absent. The recovered module compiles, but cannot be imported/executed as a complete distribution. No claim of v1.1.2 release readiness is made.

## 2. Inventory and architecture map

### 2.1 Runnable v1.0.10 candidate in this audit bundle

```text
src/thesis01/__init__.py
src/thesis01/core.py
 tests/test_core.py
 tests/test_certification.py
 tests/test_dual_fraction_audit_candidate.py
 validation/benchmark_many_root_blocks.py
 validation/benchmark_sparse_scaling.py
 validation/certification_stress.py
 validation/extreme_transform_fallback.py
 validation/fraction_transform_fallback_stress.py
 validation/randomized_oracle_check.py
 validation/weighted_distance_dp_stress.py
```

The original review candidate also contains README/manifest and previous audit reports, copied under `docs/` where available. This bundle deliberately labels the source as v1.0.10 candidate rather than promoting it to v1.1.2.

### 2.2 v1.1.2 partial recovered artifacts

```text
src/thesis01/block_cut_dp.py        # recovered text export only
algorithm chapter draft             # recovered text
validation/readiness + B/C/Sparse-Farkas reports  # historical text snapshots
51-item progress ledger             # records baseline identity OPEN
```

This bundle does not contain the original v1.1.2 release ZIP or a complete installable v1.1.2 package.

### 2.3 Data flow (v1.0.10)

1. Caller supplies an undirected simple NetworkX graph, target vertex, node weights, and lower/upper bounds.
2. `validate_input` checks graph/data shape, finite real values, positive edge lengths, and bound consistency.
3. `validate_cactus` checks connected cactus structure using biconnected components.
4. Root blocks and hanging components are constructed around the target.
5. Cycle/block transforms construct dense or sparse LP coefficients; sparse path includes row/column scaling. A bounded exact-Fraction fallback is used for selected small-cycle numerical edge cases.
6. SciPy `linprog`/HiGHS solves the transformed or direct LP.
7. Recovery maps transformed variables back to vertex weights; diagnostics and `verify_solution` check feasibility/objective properties.
8. Exact-rational LP-snapshot audit interprets finite float64 snapshot values as binary rationals and checks that snapshot's primal/dual conditions, subject to its configured size guard.

The public API is a synchronous in-process Python API. No external input boundary or persistent state is present in the inspected library.

## 3. Dependencies and runtime

Declared requirements in the source candidate:
- `networkx>=3.3`
- `numpy>=2.0`
- `scipy>=1.13`
- `pytest>=8.0` (test dependency)

Observed audit runtime: Python 3.13.5. Tests executed in this environment passed. The requirements are lower bounds, not a reproducible lock: transitive versions and exact tested versions are not captured by a lockfile. This audit package adds a conservative test runner and CI workflow, but does not claim cross-platform reproducibility. A release should pin/lock the dependency graph after validating the target Python/OS matrix.

## 4. Findings and risk register

### Critical — mathematical certification boundary

- The review candidate's exact rational certificate applies to the rationalized LP snapshot, not automatically to the original graph optimization problem or the original vertex LP.
- The algebraic dual pullback to the original vertex-weight LP is incomplete according to the source README.
- Exact Fraction primal oracle is memory-improved but still performs one exact Dijkstra run per candidate vertex; it is not a scalable exact oracle for large cactus graphs.
- The small-cycle exact fallback is bounded (default 80 vertices) and uses dense Fraction intermediates internally.
- Numerical KKT tolerances are diagnostics, not exact proofs.

**Impact:** do not describe this candidate as generally mathematically certified or production-safe for high-assurance decisions.

### High — baseline and provenance

- The v1.1.2 archive SHA-256 in the historical manifest cannot be recomputed because original bytes are unavailable to the runtime.
- The progress ledger explicitly records exact frozen baseline identity as OPEN and C3 locked pending baseline/C2 verification.
- v1.1.2 recovered `block_cut_dp.py` imports missing modules, so it is not a complete executable package.
- Historical validation counts are copied reports and were not rerun on v1.1.2 in this audit.

**Impact:** no v1.1.2 release promotion, no branch merge, no claims of byte-identical recovery.

### Medium — dependency/release engineering

- Requirements are unpinned lower bounds; no lockfile/SBOM/signature is present in the historical source candidate.
- No original CI workflow, package metadata, or release automation is available in the v1.1.2 reconstruction.
- No license file was found in the inspected source candidate; distribution rights should be clarified before public redistribution.

**Impact:** reproducibility and redistribution governance are incomplete.

### Not applicable to inspected architecture

- No HTTP/API server, database, browser frontend, authentication, CORS, or background worker was found in the runnable candidate. Therefore endpoint-level auth/CORS/rate limiting and service race conditions cannot be meaningfully audited. The core algorithm is synchronous; no concurrent task system was identified.
- No secrets or `.env` configuration are required by the inspected library. Do not add placeholder production credentials.

### No confirmed finding

- The inspected test run and syntax compilation did not expose an immediate import/syntax failure in v1.0.10. This is not proof of absence of latent bugs, memory leaks, race conditions, or numerical defects.

## 5. Test and validation results

See `TEST_RESULTS.md` for exact commands and outputs. Tests were run against the v1.0.10 candidate only. The recovered v1.1.2 file received syntax compilation only. No solver/benchmark stress campaign was rerun on the reconstructed v1.1.2 source.

## 6. Production-readiness gate

The following are release blockers:

1. Recover and byte-verify the original v1.1.2 archive and all branch archives against their manifests.
2. Recover all v1.1.2 package modules, tests, packaging metadata, and original wheel.
3. Resolve the exact dual mapping/certification gap from transformed LP to original graph/vertex LP, or explicitly narrow the product's assurance claims.
4. Add an independent mathematical verification suite and adversarial tests against a trusted oracle for supported input sizes.
5. Lock dependencies and run a declared Python/OS matrix; generate SBOM and provenance attestations.
6. Clarify license and redistribution permissions.

A Dockerfile/CI workflow in this audit bundle only makes the available v1.0.10 candidate's test run reproducible. It does not convert this research code into a production service or remove mathematical blockers.

## 7. Change policy

No algorithmic equations, LP constraints, solver semantics, graph model, objective, or thesis numerical results were modified in this audit. Changes are limited to packaging/reproducibility metadata, audit documentation, and test automation around the already available candidate source.

### Test-source separation note

The four dual-fraction tests use the separately uploaded `thesis01_core_v1.0.10_candidate.py` snapshot and load it explicitly by path. The 54 core/certification tests use the review-candidate package under `src/thesis01`. They are intentionally not collapsed into one implementation because the two source snapshots differ in size/content and have distinct provenance.
