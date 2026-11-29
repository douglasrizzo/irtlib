---
title: Ship the source distribution's tests whole, or not at all
kind: fix
status: ready
priority: 3
effort: XS
blocked_by: []
raised_by: [license PR on 2026-11-29]
---

# Ship the source distribution's tests whole, or not at all

## Problem

The source distribution ships irtlib's test modules but not what they need to run, so a packager
who runs the tests from it gets import errors and missing fixtures rather than a test run. The first PyPI release (`maintenance/pypi-publishing.md`) would publish that
sdist.

## Evidence

`uv build` on 2026-11-29, at the license PR's branch:

- the sdist holds `LICENSE`, `PKG-INFO`, `pyproject.toml`, `README.md`, `setup.cfg`, `src/` and the
  24 modules `tests/test_*.py`, which setuptools adds by its default `test*.py` glob;
- it leaves out `tests/__init__.py`, `tests/conftest.py`, the helpers `tests/mirt_fixtures.py` and
  `tests/strategies.py`, and `tests/parity/` (756 KB of JSON fixtures and the R scripts that write
  them);
- the wheel holds `irtlib/` and its `dist-info` only, as it should;
- `pytest -q tests` in the unpacked sdist stops at collection, with `ModuleNotFoundError: No module
  named 'tests.strategies'` and `'tests.mirt_fixtures'`, and a `FileNotFoundError` for
  `tests/parity/catr/irt.json`.

## What irtlib and catsim have now

`pyproject.toml` builds with setuptools, `package-dir = { "" = "src" }`, and has no `MANIFEST.in`.

## Proposal

Either of:

1. A `MANIFEST.in` with `graft tests` and `global-exclude __pycache__ *.py[cod]`, so the sdist
   carries the whole suite, about 1.3 MB of tracked files, and `pytest` runs from an unpacked sdist.
2. A `MANIFEST.in` with `prune tests`, so the sdist carries no tests.

Recommendation: option 1, for the packagers who test what they build.

## Tests

- In CI's build job, unpack the sdist, install it with the test dependencies, and run
  `pytest -q` from the unpacked tree, without the repository's checkout; today it stops at
  collection.
