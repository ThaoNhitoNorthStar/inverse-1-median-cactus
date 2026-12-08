# Executed test results — 2026-12-08

Environment: Python 3.13.5.

| Scope | Command | Result |
|---|---|---:|
| v1.0.10 review-candidate unit/integration tests | `PYTHONPATH=src python -m pytest -q tests/test_core.py tests/test_certification.py` | 54 passed |
| standalone dual-fraction audit test against the separately uploaded `thesis01_core_v1.0.10_candidate.py` snapshot | `python -m pytest -q tests/test_dual_fraction_audit_candidate.py` | 4 passed |
| Combined audit-bundle test collection | `PYTHONPATH=src python -m pytest -q tests` | 58 passed |
| v1.0.10 source compilation | `python -m compileall -q src` | PASS |
| recovered v1.1.2 Block-Cut source compilation | `python -m compileall -q src` in the separate recovery bundle | PASS (syntax only) |
| available ZIP integrity checks | `ZipFile.testzip()` on v1.0.10 review, v1.0.10 dual-lift, v1.1.3 audit staging, and v1.1.2 reconstructed archives | PASS for all four |

Important boundaries:
- 54 tests exercise the v1.0.10 review candidate, not v1.1.2.
- The 4 dual-fraction tests load a separate uploaded source snapshot from `tests/thesis01_core_v1.0.10_candidate.py`; they do not test the `src/thesis01` package tree. Both source snapshots are kept distinct to preserve provenance.
- Syntax compilation of recovered `block_cut_dp.py` does not validate its imports, algorithm, or package integration.
- Historical counts in old validation reports were not rerun and are not included above.
- ZIP CRC success verifies archive container integrity, not source correctness or authenticity.
