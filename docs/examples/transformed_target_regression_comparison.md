# Transformed-Target Regression Comparison

→ Guide: [Target transforms](../losses/transforms.md). API: [`TransformedTargetLoss`][torchregress.losses.TransformedTargetLoss].

Script: `examples/transformed_target_regression_comparison.py`

Compares shared-budget positive-target models using:

- [`WeightedMSELoss`][torchregress.losses.WeightedMSELoss]
- [`TransformedTargetLoss`][torchregress.losses.TransformedTargetLoss] with `"log"`, `"boxcox"` (`lam=0.25`) and `"sqrt"`

Reported metrics:

- `MSE`
- `MAE`
- `R2`
- `MAPE`
- `TailMAE80`
- `train_s`, `eval_s`

## Run

```bash
pixi run python examples/transformed_target_regression_comparison.py
```

## Summary Artifact

```bash
pixi run python examples/transformed_target_regression_comparison.py \
  --summary-json-path reports/example_summaries/transformed_target_regression_comparison_full.json
```
