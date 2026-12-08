#!/usr/bin/env python3
"""Verify all files listed in MANIFEST.sha256; no network access required."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"

def main() -> int:
    if not MANIFEST.is_file():
        print("FAIL: MANIFEST.sha256 is missing", file=sys.stderr)
        return 2
    failures: list[str] = []
    checked = 0
    for raw in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            expected, rel = line.split("  ", 1)
        except ValueError:
            failures.append(f"malformed manifest line: {line!r}")
            continue
        path = (ROOT / rel).resolve()
        if ROOT.resolve() not in path.parents:
            failures.append(f"path escapes bundle: {rel}")
            continue
        if not path.is_file():
            failures.append(f"missing: {rel}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checked += 1
        if actual != expected:
            failures.append(f"hash mismatch: {rel}")
    if failures:
        print("FAIL")
        print("\\n".join(failures))
        return 1
    print(f"PASS: verified {checked} files")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
