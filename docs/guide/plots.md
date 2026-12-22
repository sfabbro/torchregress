# Plots

Six functions draw a predictive distribution against the observed values. They need
matplotlib: `pip install "torchregress[viz]"`. Saving, styling and titles stay with matplotlib.
API: [`torchregress.viz`](../api/viz.md).

| Function | What it shows |
|:--|:--|
| [`plot_intervals`][torchregress.viz.plot_intervals] | Prediction intervals with the observed values, misses in red |
| [`plot_pit`][torchregress.viz.plot_pit] | Histogram of the PIT values: flat when calibrated |
| [`plot_calibration`][torchregress.viz.plot_calibration] | Share of targets below each predicted quantile: on the diagonal when calibrated |
| [`plot_uncertainty`][torchregress.viz.plot_uncertainty] | Error against predicted spread, in bins of the spread |
| [`plot_corner`][torchregress.viz.plot_corner] | One joint prediction, target by target and pair by pair |
| [`plot_joint_diagnostics`][torchregress.viz.plot_joint_diagnostics] | Every calibration check of a joint prediction in one figure |

## One target

The four one-panel plots take `(prediction, y_true)`, like the metrics, draw on `ax` and return it.
Here a prediction with half the true spread is checked against the true one.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal

from torchregress.viz import plot_calibration, plot_intervals, plot_pit, plot_uncertainty

torch.manual_seed(0)
x = 10 * torch.rand(400)
sd = 0.2 + 0.1 * x  # the noise grows with x
y = torch.sin(x) + sd * torch.randn(400)
exact = Normal(torch.sin(x), sd)
narrow = Normal(torch.sin(x), 0.5 * sd)

fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
plot_intervals(narrow, y, x=x, alpha=0.1, ax=axes[0, 0])
plot_pit(narrow, y, ax=axes[0, 1])
plot_calibration(exact, y, label="Exact", ax=axes[1, 0])
plot_calibration(narrow, y, label="Half the spread", color="C2", ax=axes[1, 0])
plot_uncertainty(exact, y, label="Exact", ax=axes[1, 1])
plot_uncertainty(narrow, y, label="Half the spread", color="C2", ax=axes[1, 1])
```

![The four one-panel plots for a prediction with half the true spread](../assets/images/plots/one-target.png)

- **Intervals:** the 90% intervals cover far less than 90%.
- **PIT:** a U shape means too narrow, a hump too wide, a slope biased. The band holds 95% of the
  bars of a calibrated prediction.
- **Calibration:** the curve crosses the diagonal from above to below: the low quantiles are too
  high and the high ones too low.
- **Uncertainty:** the spread ranks the rows correctly, but the errors are twice as large as
  predicted. A flat curve would mean that the spread does not say which rows are hard.

Anything with an interval can be drawn: `plot_intervals((lower, upper), y)` takes the bounds
themselves. For a risk-coverage curve, plot the arrays of
[`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve].

## Corner plots

[`plot_corner`][torchregress.viz.plot_corner] shows one row of a joint prediction: the marginal of
each target on the diagonal, the pairs below. It takes any distribution over a vector of targets, or
plain draws `[S, d]` from a sampler.

```python
from torchregress.joint import GaussianJoint, JointConformal, MahalanobisScore
from torchregress.viz import plot_corner

cov = torch.tensor([[1.0, 0.8, -0.3], [0.8, 1.5, -0.5], [-0.3, -0.5, 0.6]])
mean = torch.randn(600, 3)
y3 = mean + torch.randn(600, 3) @ torch.linalg.cholesky(cov).T
cal, test = (GaussianJoint.from_covariance(m, cov) for m in mean.split(300))
region = JointConformal(MahalanobisScore(), alpha=0.1).fit(cal, y3[:300]).region(test)

fig, axes = plot_corner(
    test,
    row=0,
    truth=y3[300],
    region=region,
    others={"Prior": 2 * torch.randn(10_000, 3)},
    names=["$y_1$", "$y_2$ [m]", "$y_3$"],
)
```

![Corner plot of a correlated prediction with its true value, a conformal region and a prior](../assets/images/plots/corner.png)

**Levels.** Each pair is smoothed with a Gaussian kernel density estimate $\hat p$. The contour of
mass $m$ is the level

$$
t_m = \sup\Big\{t : \frac1S \sum_{s=1}^S \mathbf 1\big[\hat p(y_s) \ge t\big] \ge m\Big\},
$$

so it encloses a fraction $m$ of the draws $y_1, \dots, y_S$: smoothing changes the shape of a
contour, not the mass inside it. The default is `levels=(0.68, 0.95)`.

!!! note "1σ and 2σ contours"
    The $k\sigma$ ellipse of a two-dimensional Gaussian encloses $1 - e^{-k^2/2}$ of the mass:
    39.3% and 86.5% for $k = 1, 2$, not 68% and 95%. For contours in that convention, the default
    of `corner`, pass `levels=(0.393, 0.865)`. The legend states the levels.

!!! warning "A conformal region is not a density contour"
    `region=` outlines a [`JointRegion`][torchregress.joint.JointRegion] of the same row with a
    dash-dot line. Its level is a calibrated coverage $P(Y \in R(X)) \ge 1 - \alpha$ over new
    rows. The contours are the model's own probabilities for this row. They agree only when the
    model is right.

## Diagnostics of a joint prediction

[`plot_joint_diagnostics`][torchregress.viz.plot_joint_diagnostics] runs the checks of
[`torchregress.joint`](../api/joint.md) on held-out rows. Red marks a departure at the 5% level.

```python
from torchregress.viz import plot_joint_diagnostics

features = torch.randn(300, 2)
fig, axes = plot_joint_diagnostics(test, y3[300:], x=features, region=region)
```

![Diagnostics of a calibrated joint prediction](../assets/images/plots/joint-diagnostics.png)

| Panel | Computed by |
|:------|:------------|
| Joint coverage: highest-density and TARP curves | [`hpd_calibration`][torchregress.joint.hpd_calibration], [`tarp_level`][torchregress.metrics.tarp_level] |
| Predicted and observed correlation | [`dependence_error`][torchregress.joint.dependence_error] |
| Pre-rank histograms and per-target PIT | [`prerank_histograms`][torchregress.joint.prerank_histograms] |
| Region coverage and size | [`JointRegion`][torchregress.joint.JointRegion] |
| Conditional coverage (with `x`) | [`worst_slab_coverage`][torchregress.joint.worst_slab_coverage], [`conditional_coverage_gap`][torchregress.joint.conditional_coverage_gap] |

The guide reads [a good and a broken model side by side](../guide/joint-regression.md#34-checking-calibration).

!!! info "What these checks cannot show"
    They test calibration on average over rows, or over slabs of $x$. None certifies it at one $x$.
