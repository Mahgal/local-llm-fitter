#!/usr/bin/env python3
"""Stdlib test runner (no pytest needed): runs every test_* in test_fitter.py."""
import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_fitter
tests = [(n, getattr(test_fitter, n)) for n in dir(test_fitter) if n.startswith("test_")]
failed = 0
for name, fn in sorted(tests):
    try:
        fn(); print(f"PASS {name}")
    except Exception:
        failed += 1; print(f"FAIL {name}"); traceback.print_exc()
print(f"{len(tests)-failed}/{len(tests)} passed")
sys.exit(1 if failed else 0)
