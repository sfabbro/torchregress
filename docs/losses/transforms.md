# Transform Losses

> ← [Uncertain Ground Truth](uncertain_ground_truth.md) | [SLS](sls.md) →

Transform losses apply a target-space mapping before scoring prediction error. They are useful when regression noise is multiplicative, the target is strongly skewed, or variance grows with magnitude.

!!! tip "API reference"
    [`TransformedTargetLoss`][torchregress.losses.TransformedTargetLoss] takes the transform by name (`"log"`, `"sqrt"`, `"boxcox"`, `"yeojohnson"`, `"identity"`) or as a `TargetTransform` object.

Core utilities:

- `torchregress.utils.LogTransform`
- `torchregress.utils.BoxCoxTransform`
- `torchregress.utils.SqrtTransform`
- `torchregress.utils.YeoJohnsonTransform`
- `torchregress.utils.make_target_transform`

## Objective

For a transform $T(\cdot)$ and a pointwise base loss $\ell(\cdot, \cdot)$:

$$
\mathcal{L}(\hat{y}, y) = \ell(T(\hat{y}), T(y)).
$$

This is a pragmatic choice when the transformed target is closer to homoscedastic and closer to the geometry the downstream error metric actually cares about.

## Which Transform

| Call | Target support | Good default for |
|:-----|:---------------|:-----------------|
| `TransformedTargetLoss("log", eps=1e-6)` | $y \ge 0$ | multiplicative noise, strong right skew, relative-error style objectives |
| `TransformedTargetLoss("boxcox", lam=0.25)` | $y \ge 0$ | positive targets when log is too aggressive or too weak |
| `TransformedTargetLoss("sqrt")` | $y \ge 0$ | count-like targets or moderate variance growth |
| `TransformedTargetLoss("yeojohnson", lam=0.5)` | signed | signed skewed targets where Box-Cox/log are invalid |

!!! tip
    Use the simplest transform that matches the target support and residual structure. Start with `"log"` for positive multiplicative noise and `"yeojohnson"` for signed skewed targets.

## API

```python
from torchregress.losses import TransformedTargetLoss

loss_fn = TransformedTargetLoss("log", base_loss="mse")  # base_loss: "mse", "mae" or "huber"
```

It follows the standard loss contract:

```python
loss = loss_fn(y_pred, target, mask=mask, weights=weights)
```

and maps transformed predictions back to the target scale:

```python
restored = loss_fn.inverse(y_transformed)
```

## Examples

### Positive multiplicative-noise target

```python
import torch
from torchregress.losses import TransformedTargetLoss

y_pred = torch.tensor([[0.8], [1.4], [3.2]])
y_true = torch.tensor([[0.7], [1.7], [2.8]])

loss_fn = TransformedTargetLoss("log")
loss = loss_fn(y_pred, y_true)
```

### Signed skewed target

```python
import torch
from torchregress.losses import TransformedTargetLoss

y_pred = torch.tensor([[-1.0], [0.3], [2.1]])
y_true = torch.tensor([[-0.8], [0.5], [1.7]])

loss_fn = TransformedTargetLoss("yeojohnson", lam=0.5)
loss = loss_fn(y_pred, y_true)
```

### Huber in Box-Cox space

```python
from torchregress.losses import TransformedTargetLoss

loss_fn = TransformedTargetLoss("boxcox", lam=0.25, base_loss="huber")
```

## Comparison Example

See [Transformed-Target Regression Comparison](https://github.com/astroai/torchregress/blob/main/examples/transformed_target_regression_comparison.py) for a shared-budget benchmark on skewed positive targets with `MSE` and the log, Box-Cox and square-root transforms.

## Limitations

1. **Positive-support requirement**: the log, Box-Cox and square-root transforms require strictly positive predictions and targets. Use a `Softplus` output head. Zero or negative values produce **NaN** losses.
2. **Transform parameter sensitivity**: Box-Cox with $\lambda \gg 0$ produces $y^\lambda$ which amplifies extreme values. The Yeo-Johnson shape changes sharply with $\lambda$, potentially amplifying small errors into large loss gradients.
3. **Optimisation geometry changes**: Transform losses warp the optimisation landscape, not the model family. A model trained in log space may produce biased predictions when back-transformed via exponentiation (Jensen's inequality: $\mathbb{E}[\exp(\hat{y}_{\log})] \neq \exp(\mathbb{E}[\hat{y}_{\log}])$). Apply bias correction when point predictions matter.
4. **No built-in calibration**: Transform losses change the training objective but do not guarantee calibrated uncertainty. Always validate calibration and apply post-hoc correction (temperature scaling, isotonic regression) if needed.

## Caveats

!!! warning
    The log, Box-Cox and square-root transforms require positive-support predictions and targets. Use a positive output head such as `Softplus` when training directly in the original target space. Zero or negative values produce **NaN** losses.

!!! warning "Transform parameter sensitivity"
    - **Box-Cox**: The lambda parameter $\lambda$ controls the shape of the transformation. If $\lambda$ is far from 0, the transform is close to a power transform ($y^\lambda$), which can produce extreme values for large targets. If $\lambda \approx 0$, the transform approximates $\log(y)$.
    - **Yeo-Johnson**: The transformation shape changes sharply with $\lambda$, which can affect the effective loss geometry (e.g., near-zero $\lambda$ gives near-log behavior, large $\lambda$ gives near-power behavior). The transform is always monotonic, but the steepness of the transformation for extreme $\lambda$ values can amplify small prediction errors into large loss gradients, causing optimization instability.

!!! info
    Transform losses change the optimization geometry, not the model family. You still need calibration, OOD checks, and hard-problem evaluation just as you would for plain `WeightedMSELoss`.

## Next steps

- [Gaussian losses](gaussian.md) — parametric alternatives when transforms aren't needed
- [Poisson & Tweedie](poisson_tweedie.md) — count/positive models with built-in mean-variance structure
- [Transform comparison](https://github.com/astroai/torchregress/blob/main/examples/transformed_target_regression_comparison.py) — benchmark on skewed targets
- [Robust losses](robust.md) — handle outliers without transforming the target

---

## References

| # | Reference |
|:-:|:----------|
| 1 | G.E.P. Box, D.R. Cox. ["An Analysis of Transformations."](https://www.jstor.org/stable/2984418) *JRSS B*, **1964**. |
| 2 | I.K. Yeo, R.A. Johnson. ["A New Family of Power Transformations to Improve Normality or Symmetry."](https://www.jstor.org/stable/2673623) *Biometrika*, **2000**. |
