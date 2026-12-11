# TASKS

Handoff log for work driven from the pixels-to-cosmo project (cosmodist,
torchsky, torchregress). Newest first.

## 2026-12-10: doubly robust self-training loss

Done:

- `semi_supervised.doubly_robust_pseudo_loss` (Zhu et al. 2023,
  arXiv:2306.00265): labelled loss plus `weight` times (pooled teacher loss
  minus labelled teacher loss), `pool="all"` (paper) or `"unlabeled"`, Hajek
  labelled means with optional `a/pi(x)` gold weights. API doc row, catalog
  entry, regenerated reports, changelog.
- Why: cosmodist's AGENTS (seb, 2026-12-10) lets teacher pseudo-labels train
  local networks only through this rectified loss, so a wrong teacher cannot
  pull the fit away from the labels (cosmodist
  `plans/2026-12-10-darkglow-nz-everywhere.md`, stage 3). Label-shift EM for
  the same plan already exists (`test_time.estimate_target_prior_em`).
- Checks: ruff check and format; semi-supervised, catalog, catalog-render,
  docs-claims, docs-snippet and API-consistency tests (51 passed). Pixi is
  not installed in the cloud session, so `pixi run ci` and typecheck did not
  run; tests ran in a scratch venv.

Next: cosmodist wires it into `p2c_darkglow.py` with fold-nested teachers.

Open questions: none.

## 2026-12-05: binned PIT calibration (0561c8e)

Done:

- `calibration.BinnedPITCalibrator`: one `PITCalibrator` per cell of a grid of
  covariate quantile bins (Mondrian-style), `levels(probs)` for per-cell
  recalibrated interval levels; `PITCalibrator.inverse(probs)`. Docs
  (`docs/methods/calibration.md`, API table), catalog entry, regenerated
  reports, changelog.
- Why: DarkGlow redshift PDFs (cosmodist p2c) are too wide for mid-width
  predictions and about right for the narrowest and widest, so one global PIT
  map over-narrows the deep fields. Binning on predicted width and redshift
  fixes that on a held-out test.
- Checks: lint, format, docs strict build and quality audit, calibration and
  catalog/docs tests (311 passed). `pixi run typecheck`: 73 diagnostics, the
  same as before this change.

Next:

- cosmodist uses it once its lock moves to a torchregress commit at or after
  0561c8e (also brings `block_bootstrap_ci`, below).

Open questions: none.

## 2026-12-01: block bootstrap (800a8ef)

Done:

- `metrics.block_bootstrap_indices` and `metrics.block_bootstrap_ci`: block
  (cluster) bootstrap, any scalar or vector statistic of row indices, paired
  comparisons on shared draws. Docs in `docs/metrics/distribution.md`
  ("Block bootstrap for dependent rows"), API table, changelog, parity
  registry (no external library reference: scipy's bootstrap is iid only).
- Checks: lint, docs (strict build and quality audit), full test suite.
  `pixi run typecheck` reports 71 diagnostics, all from before this change.

Next:

- cosmodist `p2c.anchor_eval` still has its own copy (HSC patches as blocks).
  Switch it to `block_bootstrap_ci` once cosmodist's lock and its CANFAR env
  move to a torchregress commit at or after 800a8ef.

Open questions: none.
