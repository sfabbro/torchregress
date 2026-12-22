#!/usr/bin/env bash
# Full local gate (verify_full): CI test + docs + benchmark smoke.
# For pre-push use scripts/ci_test_only.sh; for fast edits use scripts/preflight_push.sh.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

"$ROOT/scripts/preflight_push.sh"
"$ROOT/scripts/ci_test_only.sh"

echo "== zensical build (CI lint-test job) =="
pixi run docs

echo "== time the heavier paths (CI lint-test job) =="
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pixi run python -m tools.benchmark_smoke

echo "OK: full local checks (verify_full)."
