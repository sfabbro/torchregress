# Latent API

Reference for `torchregress.latent`: a latent true label seen through noisy, biased and selected label sources, a physics-anchored forward model, and leave-one-source-out evaluation. Method, identifiability and references: [Latent-label regression](../methods/latent_label.md).

```python
import torchregress as tr

latent = tr.latent  # lazy submodule
from torchregress.latent import LatentLabelNLL, GaussianMeasurement, LogisticSelection
```

**Layouts.** Latent nodes are `values [B, Q, D]` with `log_weights [B, Q]`. Observations map source names to `[B]` or `[B, K]` tensors with `nan` where the source gave no label; `noise_std` uses the same layout. `in_parent` maps a source to a boolean `[B]` (default: every row is in its parent sample). Heads return `[B, Q]` log-densities.

## Likelihood

| Symbol | Description |
|:-------|:------------|
| `LatentLabelNLL(measurement, selection=None, *, require_anchor=True, reduction="mean")` | Negative log marginal likelihood. `forward(nodes, observations, *, noise_std=None, in_parent=None, context=None, selection_context=None, weight=None)`; `log_marginal(...)` per row; `posterior(...) -> LatentPosterior`; `posterior_guess(mean, std, observations, ...)`; `adaptive_nodes(mean, std, observations, *, noise_std=None, context=None, order=16)`. |
| `LatentPosterior` | `log_responsibility [B, Q]`, `mean [B, D]`, `std [B, D]`, `outlier_probability {source: [B]}`. |

## Nodes

| Symbol | Description |
|:-------|:------------|
| `LatentNodes(values, log_weights)` | Weighted nodes of $p(y \mid x)$; `mean()`. |
| `gaussian_nodes(mean, std, order=24)` | Tensor-product Gauss–Hermite nodes (at most 4096). |
| `mixture_nodes(logits, means, stds, order=16)` | Diagonal Gaussian mixture (MDN). |
| `grid_nodes(logits, centres)` | Binned predictive. |
| `sample_nodes(samples)` | Equal-weight reparametrised samples. |
| `focused_nodes(log_prob, predictive, focus, order=16, *, window=7.0)` | Broad and narrow rules glued by a partition of unity. |
| `gaussian_log_prob(mean, std)` | Log-density callable for `focused_nodes`. |

## Measurement heads

| Symbol | Description |
|:-------|:------------|
| `MeasurementHead` | Base class: `log_prob(observed, latent, *, mask, noise_std=None, context=None)`, `is_anchored`. |
| `GaussianMeasurement(dim, *, observed_dims=None, learn_bias=True, learn_slope=False, learn_scatter=True, scatter_init=0.1, bias_net=None)` | Offset, slope and extra scatter; `scatter`. |
| `StudentTMeasurement(dim, *, df=4.0, learn_df=False, **kwargs)` | Student-$t$ errors. |
| `OutlierMixtureMeasurement(base, *, rate=0.02, learn_rate=True, rate_net=None, low=None, high=None, outlier_loc=0.0, outlier_scale=10.0)` | Catastrophic failures; `components(...)`. |
| `ForwardModelMeasurement(forward_model, *, scatter_init=0.0, learn_scatter=False, out_dim=None)` | High-dimensional observation through a forward model. |

## Selection heads

| Symbol | Description |
|:-------|:------------|
| `SelectionHead` | Base class: `logit(latent, context)`, `log_probs(latent, context)`. |
| `ConstantSelection(rate=0.1, learn=True)` | MCAR. |
| `LogisticSelection(latent_dim, context_dim=0, *, depends_on_latent=True, hidden=None, init_rate=0.5)` | MAR (`depends_on_latent=False`) or MNAR. |
| `KnownSelection(logit_fn)` | Externally known selection function. |

## Physics

| Symbol | Description |
|:-------|:------------|
| `OrthogonalResidualForward(physics, residual, *, jacobian_fn=None, ridge=1e-8, detach_jacobian=False)` | `forward(theta, context=None, *, noise_std=None)`, `components(...) -> ForwardComponents`, `parallel_fraction(theta, discrepancy, context=None, *, noise_std=None)`. |
| `ForwardComponents` | `prediction`, `physics`, `residual`, `residual_parallel`, `jacobian`. |
| `jacobian_rows(physics, theta, context=None)` | Row-wise Jacobian `[N, P, D]` by forward-mode autodiff. |

## Evaluation

| Symbol | Description |
|:-------|:------------|
| `source_holdout_scores(pred_mean, pred_std, observed, noise_std=None, *, outlier_z=5.0)` | `bias`, `nmad`, `outlier_fraction`, `nll`, `coverage_68`, `coverage_95`, `z_std`, `n`. |
| `leave_one_source_out(sources, fit, score)` | Refit without each source and score on it. |
| `LeaveOneSourceOutResult` | `per_source`, `mean`, `table()`. |
