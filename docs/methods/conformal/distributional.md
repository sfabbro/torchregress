# Distributional Conformal Prediction

> ← [Predictors](predictors.md) | [Conformal Overview](index.md) →

These methods leverage **full predictive distributions** — CDF, density, or class-probability models — to produce tighter, more adaptive prediction intervals than point-prediction methods.

!!! success "Best of both worlds"
    Parametric models (GaussianNLL, MDN, normalizing flows) provide **shape information** about the predictive distribution.  Distributional conformal adds a **finite-sample coverage guarantee** on top — no matter how wrong the parametric assumptions are.

!!! info "Mondrian groups and too few rows"
    All three predictors take `groups=` in `fit` and in the call; each row uses its **own group's** threshold. With too few calibration rows for the requested $\alpha$ the threshold is $+\infty$ and every set would be unbounded: `fit` raises and names the number of rows needed, and a call raises for a group unseen in calibration. Rows whose set is unbounded at the call (a test weight too large) get infinite bounds and a warning.

---

## DistributionalConformal

Conformal prediction via the **Probability Integral Transform** (PIT).

!!! abstract "Summary"
    **Score:**  $\;s_i = \bigl\lvert 2\,F(y_i \mid x_i) - 1\bigr\rvert$
    **Interval:**  $\;\bigl[F^{-1}(\alpha_{\mathrm{lo}} \mid x),\; F^{-1}(\alpha_{\mathrm{hi}} \mid x)\bigr]$
    **Requires:**  A predictive distribution with a `cdf` (quantiles come from its `icdf`, or by bisection on the CDF)

### Mathematical Details

If the predictive CDF $F(y \mid x)$ is correctly specified, the PIT value $U = F(Y \mid X)$ is uniformly distributed on $[0, 1]$.  The PIT nonconformity score measures **how far** $U$ is from uniform:

$$s = \bigl\lvert 2 U - 1\bigr\rvert \;\in\; [0, 1]$$

After computing the conformal quantile $\hat{q}$, the adjusted quantile levels are:

$$\alpha_{\mathrm{lo}} = \frac{1 - \hat{q}}{2}, \qquad \alpha_{\mathrm{hi}} = \frac{1 + \hat{q}}{2}$$

and the prediction interval is $\bigl[F^{-1}(\alpha_{\mathrm{lo}} \mid x),\; F^{-1}(\alpha_{\mathrm{hi}} \mid x)\bigr]$.

### Usage

```python
from torchregress.conformal import DistributionalConformal
from torchregress.distributions import interval

dcp = DistributionalConformal(alpha=0.1).fit(model(x_cal), y_cal)
out = dcp(model(x_test))       # the predictives, mapped onto the conformal sets
lower, upper = interval(out)   # [F^-1(alpha_lo), F^-1(alpha_hi)] of each row
```

`model(x)` returns a `torch.distributions.Distribution` with one row per batch element and a `cdf`: a `Normal` from a Gaussian head, a `MixtureSameFamily` from a mixture density network (its quantiles come by bisection on the CDF), or a flow that implements `cdf`. The call returns each input mapped so that its central $1 - \alpha$ interval is the interval above ([what a call returns](index.md#what-a-call-returns)).

!!! tip "When to use"
    When your model produces **full distributions** (CDF/ICDF).  DistributionalConformal gives **tighter intervals** than SplitConformal because it respects the shape of the predictive distribution — wider where the model predicts high variance, narrower where it's confident.

---

## CTI

**Conformal Thresholded Intervals** — produces the **smallest possible** prediction sets by using negative log-density as the nonconformity score.

!!! abstract "Summary"
    **Score:**  $\;s_i = -\log p(y_i \mid x_i)$
    **Interval:**  Density level set $\;\{y : -\log p(y\mid x) \leq \hat{q}\}$
    **Requires:**  A predictive distribution with `log_prob`

### Mathematical Details

The prediction set at density threshold $e^{-t}$ is:

$$C_t(x) = \bigl\{y : -\log p(y \mid x) \leq t\bigr\}$$

By the **Neyman–Pearson lemma**, density level sets are the **smallest** prediction sets for a given coverage level.  CTI conformally calibrates the threshold $t = \hat{q}$ to ensure finite-sample coverage:

$$P\bigl(Y_{n+1} \in C_{\hat{q}}(X_{n+1})\bigr) \;\geq\; 1 - \alpha$$

!!! success "Advantages over CQR"
    - Produces **asymmetric** intervals that follow the density shape
    - Naturally handles **multimodal** distributions (disjoint prediction sets)
    - **Optimal** in the sense of shortest total interval length

### Usage

```python
from torchregress.conformal import CTI
from torchregress.distributions import contains, interval

cti = CTI(alpha=0.1).fit(model(x_cal), y_cal)  # any distribution with log_prob
out = cti(model(x_test))       # the same distributions, carrying their level sets
inside = contains(out, y_test) # membership in each level set
lower, upper = interval(out)   # the smallest interval holding each set
```

The call returns its input unchanged, carrying the calibrated sets. For a multimodal predictive a level set is a union of intervals: `contains` tests the union, while `interval` returns its hull, which also holds the gaps between the modes. For a vector target (an `Independent` or multivariate distribution with batch shape `[n]`) the set is a joint level set: `contains` works and `interval` raises; [`JointConformal`][torchregress.joint.JointConformal] gives boxes and volumes.

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `grid_size` | `int` | 500 | Points of the grid, over each row's $[10^{-6}, 1 - 10^{-6}]$ quantile range, on which `interval` brackets the ends of a set before bisecting them. |

!!! tip "When to use"
    When you have a **density model** (normalizing flow, MDN, KDE) and want the **tightest possible intervals**.  Especially powerful for **multimodal** target distributions.

!!! warning "Cost"
    `contains` needs only `log_prob`, in any dimension. `interval` needs a scalar target and evaluates `log_prob` at `grid_size` points per row, then bisects; for long test sets keep `grid_size` modest.

!!! quote "Reference"
    Luo & Zhou. ["Conformal Thresholded Intervals for Efficient Regression."](https://arxiv.org/abs/2407.14495) *AAAI*, **2025**.

---

## R2CConformal

**Regression-to-Classification Conformal Prediction.**  Discretises the target space into bins, treats regression as softmax classification, and applies the **Adaptive Prediction Sets** (APS) algorithm.

!!! abstract "Summary"
    **Score:**  Cumulative probability of bins ranked above the true bin
    **Interval:**  Union of high-probability bins
    **Requires:**  Probabilities over target bins (a `Histogram`)

### Usage

```python
import torch
from torchregress.conformal import R2CConformal
from torchregress.distributions import Histogram, contains, interval

bin_edges = torch.linspace(-5.0, 5.0, 101)  # 100 bins
r2c = R2CConformal(alpha=0.1).fit(Histogram(bin_edges, model(x_cal)), y_cal)
out = r2c(Histogram(bin_edges, model(x_test)))  # the histograms, carrying their sets of bins
inside = contains(out, y_test)  # is the bin of each target in its row's set?
lower, upper = interval(out)    # from the first to the last bin of each set
```

`model(x)` returns bin probabilities `[n, 100]`; `R2CConformal(alpha=0.1, bin_edges=bin_edges)` also takes them as a tensor and returns a `Histogram`. The set of a row is its most probable bins, taken in order until the calibrated mass is reached. Targets beyond the edges count in the end bins for calibration and are outside every set, so choose edges that span the targets.

!!! tip "When to use"
    When your target distribution is **highly multimodal** or skewed and you want conformal sets that can be **disjoint** (multiple disconnected intervals covering separate modes).

!!! quote "Reference"
    Cabi et al. ["Conformal Prediction via Regression-as-Classification."](https://arxiv.org/abs/2404.08168) *ICLR*, **2024**.

---

## Method Summary

| Method | Model Output | Handles Multimodal? | Interval Optimality |
|:-------|:------------|:-------------------:|:-------------------:|
| `DistributionalConformal` | CDF | No (single contiguous interval) | Near-optimal |
| `CTI` | Log-density | ✅ Disjoint level sets | ✅ **Optimal** (Neyman–Pearson) |
| `R2CConformal` | Bin probabilities | ✅ Disjoint bin unions | Near-optimal |
