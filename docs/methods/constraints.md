# Output Constraints & Regularisation

> ← [Post-Hoc Calibration](calibration.md) | [Causal Inference](causal.md) →

An output constraint maps a raw network output onto the set the prediction must lie in, so every forward pass satisfies it by construction. Penalties only encourage a property; a constraint guarantees it.

torch already names the sets and the maps onto them: `torch.distributions.constraints` names the set and `transform_to(constraint)` returns a differentiable map from the real line onto it. torchregress adds only what torch lacks: sorting, which is not a bijection, and Euclidean projections.

## One head, several constraints

A head that predicts several quantities splits its raw output and maps each part.

```python
import torch
from torch import nn
from torch.distributions import constraints, transform_to
from torch.distributions.transforms import SoftplusTransform


class Head(nn.Module):
    """A mass (positive), a fraction (in [0, 1]) and three weights (on the simplex)."""

    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, 1 + 1 + 3)
        self.positive = SoftplusTransform()
        self.fraction = transform_to(constraints.interval(0.0, 1.0))
        self.simplex = transform_to(constraints.simplex)

    def forward(self, x: torch.Tensor):
        mass, frac, weights = self.linear(x).split([1, 1, 3], dim=-1)
        return self.positive(mass), self.fraction(frac), self.simplex(weights)


mass, frac, weights = Head(8)(torch.randn(16, 8))
assert (mass >= 0).all() and ((frac > 0) & (frac < 1)).all()
assert torch.allclose(weights.sum(-1), torch.ones(16))
```

| Set | `torch.distributions` | Map |
|:----|:----------------------|:----|
| $\hat y \ge 0$ | `SoftplusTransform()`, or `transform_to(constraints.positive)` | $\log(1 + e^{x})$, or $e^{x}$ |
| $a \le \hat y \le b$ | `transform_to(constraints.interval(a, b))` | $a + (b - a)\,\sigma(x)$ |
| $\sum_i \hat y_i = 1,\ \hat y_i \ge 0$ | `transform_to(constraints.simplex)` | softmax |
| lower-triangular, positive diagonal | `transform_to(constraints.lower_cholesky)` | a Cholesky factor |

Prefer softplus to the exponential for positivity: the exponential overflows for large raw outputs. Softplus approaches zero only asymptotically, so an exact zero needs a separate zero model.

## Ordered outputs

[NonCrossingSort][torchregress.constraints.NonCrossingSort] sorts outputs along an axis, so a set of predicted quantiles never crosses (Gasthaus et al. 2019). Sorting is differentiable almost everywhere; its gradient jumps where two outputs tie.

```python
from torchregress.constraints import NonCrossingSort

quantile_model = nn.Sequential(nn.Linear(8, 5), NonCrossingSort())   # 5 ordered quantiles
q = quantile_model(torch.randn(16, 8))
assert (q[:, 1:] >= q[:, :-1]).all()
```

Combine it with `QuantileCrossoverLoss` to also penalise crossing in the raw outputs; see [Quantile & Expectile losses](../losses/quantile_expectile.md).

## Spectral normalisation

`torch.nn.utils.parametrizations.spectral_norm` bounds a layer's Lipschitz constant (Miyato et al. 2018). Apply it to each linear layer:

```python
model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 1))
for layer in model:
    if isinstance(layer, nn.Linear):
        nn.utils.parametrizations.spectral_norm(layer)
assert model(torch.randn(4, 8)).shape == (4, 1)
```

It smooths the model far from the training data, which can help out-of-distribution scores. It is an inductive bias, not an OOD detector.

## Projections

When a constraint must hold after training, or on outputs you do not produce, project onto the set: [project_simplex][torchregress.constraints.project_simplex], [project_simplex_euclidean][torchregress.constraints.project_simplex_euclidean], [project_monotone_cdf][torchregress.constraints.project_monotone_cdf] and the small quadratic-program solver [active_set_qp][torchregress.constraints.active_set_qp].

## Limitations

1. Constraints act on outputs only. Monotonicity in an input feature needs a monotone architecture.
2. A constrained model can still be wrong inside the set: constraints give validity, not accuracy.

## References

| # | Reference |
|:-:|:----------|
| 1 | Miyato et al. ["Spectral Normalization for Generative Adversarial Networks."](https://arxiv.org/abs/1802.05957) *ICLR*, 2018. |
| 2 | Gasthaus et al. ["Probabilistic Forecasting with Spline Quantile Function RNNs."](https://proceedings.mlr.press/v89/gasthaus19a.html) *AISTATS*, 2019. |
