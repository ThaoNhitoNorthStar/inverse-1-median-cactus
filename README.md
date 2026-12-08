# Thesis01 — Engineering Audit Bundle

This is a reproducible test/audit wrapper around the **available v1.0.10 review candidate**. It is not a production release and does not replace the frozen v1.1.2 baseline. See `docs/DEEP_AUDIT.md` before relying on any algorithmic assurance claim.

## Requirements

- Python 3.11–3.13 (tested here on 3.13.5)
- NetworkX, NumPy, SciPy, pytest

## Install and test

```bash
python -m venv .venv
. .venv/bin/activate                 # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
PYTHONPATH=src python -m pytest -q tests
```

## Run a sample API

The public API is a Python library, not an HTTP server. Import the package with `PYTHONPATH=src`; see `docs/README_v1.0.10_candidate.md` for model assumptions, limitations, and API behavior.

## Container test

```bash
docker build -t thesis01-audit .
docker run --rm thesis01-audit
```

No `docker-compose.yml` is supplied because there is no multi-service runtime, database, or daemon to orchestrate.

## CI

GitHub Actions runs the test suite on Python 3.11, 3.12, and 3.13. Dependency versions are currently lower-bounded, not locked; CI is a compatibility smoke matrix, not a bit-for-bit reproducible build.

## Contents

- `src/thesis01/`: available v1.0.10 candidate source.
- `tests/`: available unit/integration tests plus the standalone dual-fraction audit test.
- `validation/`: stress/benchmark scripts from the candidate.
- `docs/`: audit, exact test evidence, original candidate README.
- `Dockerfile`: isolated test runner.
- `.github/workflows/tests.yml`: CI smoke matrix.
- `scripts/verify_bundle.py`: source/test/manifest verification.

## Release warning

The candidate is not generally mathematically certified for the original graph problem. Its exact LP-snapshot certificate has a narrower scope. The v1.1.2 archive identity remains unverified and its recovered source is incomplete. Do not relabel this bundle as v1.1.2 or a production release.
