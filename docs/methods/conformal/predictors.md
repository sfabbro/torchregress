# Conformal Predictors

> ← [Conformal Overview](index.md) | [Distributional Conformal](distributional.md) →

Reference for all point-prediction and quantile-based conformal predictors.
For distributional methods (CDF/density-based), see [Distributional Conformal](distributional.md).

---

## Base Class — `ConformalPredictor`

All predictors share one post-hoc protocol: `fit` calibrates on held-out rows and
returns the predictor, and calling it on new predictions returns their calibrated
predictive distribution. Its central $1-\alpha$ interval is the conformal set:
`interval(cp(pred))` returns it (the level defaults to the calibrated one) and
`contains(cp(pred), y)` tests whether targets fall in it.

```python
class ConformalPredictor:
    def __init__(self, alpha=0.1, normalize_fn=None): ...
    def fit(self, pred, y, *, rows=None, groups=None, weights=None, x=None, cv=None) -> Self: ...
    def __call__(self, pred, *, groups=None, x=None, test_weights=None) -> Distribution: ...
```

A prediction is a distribution whose first batch axis indexes the rows, or a tensor of
point predictions. A distribution keeps its family where it can (location-scale
families are shifted and scaled so that their central interval is the conformal set);
a tensor stands for the point plus the law of the calibration residuals, with a
random sign.

| Parameter | Type | Description |
|:----------|:-----|:------------|
| `alpha` | `float` | Miscoverage rate. $\alpha = 0.1$ → 90 % coverage target. Must be in $(0, 1)$. |
| `normalize_fn` | `callable` | Optional. $(\hat{y}, x) \mapsto d(x)$ returning a per-sample difficulty scalar.  Nonconformity scores are divided by $d(x)$ for adaptive intervals. |
| `rows` | `Tensor` | `fit` only: integer ids of the calibration rows, compared with the ids that upstream post-hoc objects were fitted with. |
| `groups` | `Tensor` | Integer group labels for Mondrian conditional calibration; pass the test rows' groups to the call. |
| `weights` | `Tensor` | `fit` only: importance weights for covariate-shift-robust quantiles (Tibshirani et al., 2019). Only relative weights matter. |
| `cv` | `int` or `Tensor` | `fit` only: cross-fit (CV+) post-hoc steps upstream of `pred` that were fitted on the same rows (see [Sharing rows with a recalibrator](index.md#sharing-rows-with-a-recalibrator-cv)). |
| `test_weights` | `Tensor` | Call only: per-test-point weights $w(X_{n+1})$ on the same scale as `weights` (default: the mean calibration weight). Gives one weighted threshold per test point. |

To leave out calibration rows (missing targets, say), index them: `cp.fit(pred[keep], y[keep])`.

!!! info "Too few calibration rows"
    The threshold is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score (per Mondrian group). If that rank exceeds $n$ — or, with `weights`, if the weighted calibration mass cannot reach $1-\alpha$ — the threshold is $+\infty$ and every set would be unbounded, so `fit` raises and names the rows needed (and the groups that have too few). When only some rows of a call have an unbounded set (a test weight too large), the call warns, gives those rows infinite bounds in `interval` and `contains`, leaves their distributions as given, and calibrates the rest of the batch as usual. Mondrian group ids may be any integers (including negative ones); unseen ids raise `ValueError`.

---

## SplitConformal

The simplest and most widely used conformal predictor.

!!! abstract "Summary"
    **Score:**  $\;s_i = \lvert y_i - \hat{y}_i \rvert$
    **Interval:**  $\;\hat{y} \pm \hat{q}$  (constant width unless normalised)
    **Requires:**  Point predictions only

```python
from torchregress.conformal import SplitConformal
from torchregress.distributions import interval

cp = SplitConformal(alpha=0.1).fit(y_pred_cal, y_cal)
lower, upper = interval(cp(y_pred_test))
```

→ See [SplitConformal API](../../api/losses-distributional.md).

!!! tip "When to use"
    Use as a **baseline**.  If residuals are roughly homoscedastic, SplitConformal works well.
    For heteroscedastic data, switch to CQR or add `normalize_fn`.

!!! warning "Constant-width limitation"
    `SplitConformal` produces intervals of **constant width** ($\pm \hat{q}$) for all test points (unless `normalize_fn` is provided). For heteroscedastic data where noise varies strongly with $x$, this is inefficient: intervals are unnecessarily wide in low-noise regions and risk under-coverage in high-noise regions. Use `CQR` or `MonteCarloConformal` for adaptive-width intervals.

---

## CQR

**Conformalized Quantile Regression** — the go-to method for heteroscedastic data.

!!! abstract "Summary"
    **Score:**  $\;s_i = \max\!\bigl(\hat{q}_{\mathrm{lo}}^{(i)} - y_i,\; y_i - \hat{q}_{\mathrm{hi}}^{(i)}\bigr)$
    **Interval:**  $\;[\hat{q}_{\mathrm{lo}} - \hat{q},\; \hat{q}_{\mathrm{hi}} + \hat{q}]$
    **Requires:**  Model that predicts $[\hat{q}_{\mathrm{lo}},\, \hat{q}_{\mathrm{hi}}]$

```python
from torchregress.conformal import CQR
from torchregress.distributions import interval

# y_pred_cal: Tensor of shape (n, 2) = [q_lo, q_hi] per row
cqr = CQR(alpha=0.1).fit(y_pred_cal, y_cal)
lower, upper = interval(cqr(y_pred_test))
```

→ See [CQR API](../../api/losses-distributional.md).

!!! tip "When to use"
    Whenever you have a **quantile regression** model (e.g., `MultiQuantileLoss` with quantiles $[\alpha/2, 1-\alpha/2]$).  CQR inherits the model's adaptive width and adds the coverage guarantee.

!!! warning "Base model quality matters"
    CQR adds a conformal correction to a quantile regression model, but it cannot fix a fundamentally broken quantile model. If the base quantile predictions are extremely poor (e.g., the 90% quantile is consistently below the median), the conformal correction $\hat{q}$ grows very large, producing intervals that are technically valid but uselessly wide. Always validate the base quantile model's calibration before applying CQR.

!!! quote "Reference"
    Y. Romano, E. Patterson, E. Candès. "Conformalized Quantile Regression." *NeurIPS*, **2019**.

---

## UACQR

**Uncertainty-aware CQR** — same CQR score and interval construction as [CQR][torchregress.conformal.CQR], but nonconformity scores are divided by the predicted quantile band width \((\hat{q}_{\mathrm{hi}} - \hat{q}_{\mathrm{lo}})\) (clamped), so calibration respects the model’s own uncertainty scale. Implemented as a thin subclass; training uses the same pinball loss as CQR via [`ConformalLoss(method="uacqr")`][torchregress.losses.ConformalLoss].

```python
from torchregress.conformal import UACQR
from torchregress.distributions import interval

u = UACQR(alpha=0.1, min_width=1e-6, aggregation="mean").fit(y_pred_cal, y_cal)
lower, upper = interval(u(y_pred_test))  # the width comes from y_pred alone
```

---

## DensityConformal

Density-adaptive split conformal — widens intervals where the **target distribution is sparse**.

!!! abstract "Summary"
    **Score:**  $\;s_i = |y_i - \hat{y}_i| / \sqrt{\hat f(\hat{y}_i)}$, with $\hat f$ a Gaussian KDE of the calibration targets evaluated at the **prediction**
    **Interval:**  $\;\hat{y} \pm \hat{q}\,\sqrt{\hat f(\hat{y})}$ — the same density function of $\hat y$ at calibration and prediction time, so test and calibration scores are comparable
    **Requires:**  Point predictions (density estimated internally, or pass `density=` from an independent reference for the exact split-conformal guarantee)

```python
from torchregress.conformal import DensityConformal
from torchregress.distributions import interval

dcp = DensityConformal(alpha=0.1).fit(y_pred_cal, y_cal)
lower, upper = interval(dcp(y_pred_test))
```

!!! tip "When to use"
    When the target distribution has **long tails** or extreme class imbalance (e.g., few samples at high magnitudes, rare ages).

!!! warning "Extrapolation beyond calibration range"
    `DensityConformal` estimates target density from the calibration set $y_{\text{cal}}$. If test targets fall outside the range of calibration targets, the density estimate extrapolates poorly, and the resulting intervals may be unreliable. Ensure the calibration set spans the full range of expected test targets.

---

## PrevalenceAdjustedCP

Group-prevalence-aware conformal prediction.  Adjusts thresholds to account for **varying group sizes** so that rare groups still receive adequate coverage.

!!! abstract "Summary"
    **Score:**  Group-adjusted residuals
    **Requires:**  Group labels for both calibration and test data

```python
from torchregress.conformal import PrevalenceAdjustedCP
from torchregress.distributions import interval

pacp = PrevalenceAdjustedCP(alpha=0.1).fit(y_pred_cal, y_cal, groups=group_labels_cal)
lower, upper = interval(pacp(y_pred_test, groups=group_labels_test))
```

!!! tip "When to use"
    When you have **natural grouping** (instrument, source type, demographic) and want coverage guarantees per group, even for rare subpopulations.

---

## MonteCarloConformal

Conformal prediction using **stochastic forward passes** (MC-Dropout, ensemble, variational inference) with uncertainty-normalised scores.

!!! abstract "Summary"
    **Score:**  $\;s_i = \lvert y_i - \hat{y}_i \rvert \,/\, \hat{\sigma}_i$
    **Interval:**  $\;\hat{y} \pm \hat{q}\cdot\hat{\sigma}$
    **Requires:**  Model providing predictive mean + std from multiple forward passes

```python
import torch
from torchregress.conformal import MonteCarloConformal
from torchregress.distributions import interval

# draws [S, n, ...]: stochastic predictions, the draw axis first (or any distribution)
n_mc, n_cal = 20, y_cal.shape[0]
mc_cal = y_pred_cal.unsqueeze(0) + 0.4 * torch.randn(n_mc, n_cal, *y_cal.shape[1:])
mccp = MonteCarloConformal(alpha=0.1).fit(mc_cal, y_cal)

mc_test = y_pred_test.unsqueeze(0) + 0.4 * torch.randn(n_mc, *y_pred_test.shape)
lower, upper = interval(mccp(mc_test))  # the call returns the draws, rescaled per row
```

!!! tip "When to use"
    When your model already provides **stochastic predictions** (dropout active at test time, ensemble, SWAG samples).  The normalised scores automatically adapt interval width to the predicted uncertainty.

---

## MultiTargetConformal

Per-dimension conformal calibration for **multi-output** regression. Each output dimension receives its own conformal quantile threshold.

!!! abstract "Summary"
    **Score:**  Per-dimension absolute residuals: $s_{i, d} = |y_{i, d} - \hat{y}_{i, d}|$
    **Interval:**  Independent $[\hat{y}_{i, d} - \hat{q}_d,\, \hat{y}_{i, d} + \hat{q}_d]$ per dimension $d \in \{1, \dots, D\}$
    **Requires:**  Vector predictions of shape $(n, D)$

```python
from torchregress.conformal import MultiTargetConformal
from torchregress.distributions import interval

# For coordinate-wise 90% coverage
mtcp = MultiTargetConformal(alpha=0.1).fit(y_pred_cal, y_cal)  # shapes: (n_cal, D)
lower, upper = interval(mtcp(y_pred_test))  # each shape: (n_test, D)
```

!!! warning "Joint Coverage & Bonferroni Correction"
    `MultiTargetConformal` performs **coordinate-wise** calibration. If you calibrate with $\alpha$, the interval for each individual dimension $d$ will cover the true target $y_d$ with probability at least $1 - \alpha$.

    However, the probability that the **entire** target vector is covered simultaneously (joint coverage) is not guaranteed to be $1 - \alpha$. In the worst case, the joint coverage can drop to $1 - D\alpha$.

    To guarantee a joint coverage of at least $1 - \alpha$ across all $D$ dimensions, you should apply the **Bonferroni correction** by initializing the predictor with:

    $$\alpha_{\text{adjusted}} = \frac{\alpha}{D}$$

    ```python
    D = y_cal.shape[-1]
    joint_alpha = 0.1
    # Calibrate each dimension at (1 - 0.1/D) to guarantee 90% joint coverage
    mtcp = MultiTargetConformal(alpha=joint_alpha / D)
    ```

!!! tip "When to use"
    Use for multi-output regression where you want independent coverage guarantees per dimension or need a simple joint bounding box via Bonferroni correction. If target dimensions are highly correlated, Bonferroni-corrected intervals can be overly conservative; in such cases, projecting residuals into a joint space (e.g. Mahalanobis distance) is preferred.

---

## LocalConformal

**Locally Valid and Discriminative Conformal Prediction (LVD)** — constructs prediction intervals that are valid locally in the feature space by using a kernel-weighted conformal quantile.

!!! abstract "Summary"
    **Score:**  $\;s_i = \lvert y_i - \hat{y}_i \rvert$
    **Interval:**  $\;\hat{y} \pm q(x)$ (width varies locally based on kernel similarity)
    **Requires:**  Point predictions and representation/feature space embeddings ($x$)

```python
from torchregress.conformal import LocalConformal
from torchregress.distributions import interval

# alpha = 0.1 and the default Gaussian kernel with bandwidth = 0.5;
# x_cal: representation/embedding features of the calibration rows
cp = LocalConformal(alpha=0.1, bandwidth=0.5).fit(y_pred_cal, y_cal, x=x_cal)

# Intervals of the test rows, from their representations x_test
lower, upper = interval(cp(y_pred_test, x=x_test))
```

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `K_obj` | `Any` | `None` | Optional custom kernel object implementing `K(x1, x2)` and `Ki(xi, Xs)`. |
| `bandwidth` | `float` | `1.0` | Bandwidth $h$ of the default Gaussian kernel: $K(x_1, x_2) = \exp(-\|x_1 - x_2\|^2 / (2 h^2))$. |

!!! tip "When to use"
    Whenever you want **locally valid** coverage guarantees rather than standard marginal ones, meaning the coverage target is met even within localized neighborhoods in feature space. This is highly effective for deep learning models when using representation embeddings (e.g., from the penultimate layer).

!!! quote "Reference"
    Z. Lin, S. Trivedi, J. Sun. "Locally Valid and Discriminative Prediction Intervals for Deep Learning Models." *NeurIPS*, **2021**.

---

## LocalConformalMAD

Difficulty-normalized variant of `LocalConformal` where residuals are scaled by a predicted mean absolute deviation (MAD) or local uncertainty scale, providing discriminative heteroscedastic local coverage.

!!! abstract "Summary"
    **Score:**  $\;s_i = \lvert y_i - \hat{y}_i \rvert \,/\, (\epsilon + \hat{\sigma}_i)$
    **Interval:**  $\;\hat{y} \pm q(x) \cdot (\epsilon + \hat{\sigma})$
    **Requires:**  Point predictions, features ($x$), and uncertainty/MAD estimates ($\hat{\sigma}$)

```python
from torchregress.conformal import LocalConformalMAD
from torchregress.distributions import interval

# x_cal: features, mad_cal: predicted residual/MAD scales (by default the standard
# deviation of a distribution y_pred_cal)
cp = LocalConformalMAD(alpha=0.1, bandwidth=0.5, eps=1e-5)
cp.fit(y_pred_cal, y_cal, x=x_cal, mad=mad_cal)

# Intervals of the test rows, from their features and predicted MAD scales
lower, upper = interval(cp(y_pred_test, x=x_test, mad=mad_test))
```

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `eps` | `float` | `1e-5` | Small epsilon clamped for division stability. |

!!! tip "When to use"
    When you have a secondary model predicting local residual/error scales (MAD) and want local coverage that combines both local density weighting and heteroscedastic scaling.

---

## CVPlus

**CV+** conformal prediction is for cross-validation ensembles. Leave-one-out (jackknife+) is the same predictor with `K = n`. Instead of holding out a single calibration dataset, it reuses the out-of-fold predictions from a $K$-fold training procedure.

!!! abstract "Summary"
    **Score:** $\;s_i = \lvert y_i - \hat{y}_{-f(i)}(x_i) \rvert$ (out-of-fold absolute residual)
    **Interval:** $\;\left[ \hat{q}^{-}_{n,\alpha}\{\hat{y}_{-f(i)}(x) - s_i\}, \; \hat{q}^{+}_{n,\alpha}\{\hat{y}_{-f(i)}(x) + s_i\} \right]$, where $\hat{q}^{-}$ is the $\lfloor \alpha(n+1) \rfloor$-th smallest value and $\hat{q}^{+}$ the $\lceil (1-\alpha)(n+1) \rceil$-th smallest value (Barber et al. 2021, eq. 6)
    **Requires:** Out-of-fold predictions on calibration data, and all member models for test prediction.

```python
from torchregress.conformal import CVPlus
from torchregress.distributions import interval

# oof: out-of-fold predictions [n] (row i predicted by the model that did not train on it)
# folds: [n] integers, the model (0, ..., K-1) that held row i out
cp = CVPlus(alpha=0.1).fit(oof, y, folds=folds)

# the K models' predictions of the new rows, where model k held out fold k:
lower, upper = interval(cp([model(x_new) for model in models]))  # a list of K
lower, upper = interval(cp(stacked, dim=0))  # or one [K, m] prediction and its model axis
```

| Parameter | Type | Default | Description |
|:----------|:-----|:--------|:------------|
| `alpha` | `float` | `0.1` | Miscoverage rate. |
| `normalize_fn` | `Callable` | `None` | Divides the residuals by a difficulty estimate, as in `SplitConformal`. |

A call returns the members pooled (the equal-weight mixture of distributions, or the mean of point predictions with the law of the out-of-fold residuals), mapped so that its central $1-\alpha$ interval is the CV+ interval.

!!! info "Too few rows"
    If $\lceil (1-\alpha)(n+1) \rceil > n$ the upper endpoint would be $+\infty$ (e.g. $n=8$, $\alpha=0.1$), so `fit` raises and names the number of rows needed. The guarantee is $\ge 1-2\alpha$ minus a small term for $K$ folds (Barber et al. 2021, Thm 4).

!!! tip "When to use"
    Use when you are training a **$K$-fold ensemble** or a **leave-one-out ensemble**. This allows you to perform conformal prediction without splitting off a separate calibration set, which is highly sample-efficient for small datasets.

!!! quote "Reference"
    | # | Reference |
    |:-:|:----------|
    | 1 | Barber et al. ["Predictive inference with the jackknife+."](https://arxiv.org/abs/1905.02928) *The Annals of Statistics*, 2021. |

---

## EnsembleBatchCP

**Ensemble Batch Conformal Prediction (EnbPI)** (also known as Bootstrap+) uses out-of-bag (OOB) predictions from bootstrap ensembles (e.g., bagging, Random Forests) to obtain conformal intervals around the ensemble mean prediction.

!!! abstract "Summary"
    **Score:** $\;s_i = \lvert y_i - \hat{y}_{\text{OOB}}(x_i) \rvert$ (out-of-bag residual)
    **Interval:** $\;\hat{y}_{\text{mean}} \pm \hat{q}$
    **Requires:** Out-of-bag ensemble predictions for training points, and the ensemble mean prediction for test points.

```python
from torchregress.conformal import EnsembleBatchCP
from torchregress.distributions import interval

# y_pred_oob: out-of-bag ensemble predictions of the calibration rows
cp = EnsembleBatchCP(alpha=0.1).fit(y_pred_oob, y_cal)

# y_pred_mean: ensemble mean prediction of the test rows
lower, upper = interval(cp(y_pred_mean))
```

!!! tip "When to use"
    Use when wrapping a **bagged ensemble** or **Random Forest** where out-of-bag predictions are readily available. It avoids training separate cross-validation models and provides homoscedastic conformal intervals.

!!! quote "Reference"
    | # | Reference |
    |:-:|:----------|
    | 1 | Xu & Xie. ["Conformal prediction interval for dynamic time-series."](https://arxiv.org/abs/2010.09107) *ICML*, 2021. |

---

## ConformalLoss

`ConformalLoss` is the training loss of a split, CQR or UACQR model (squared error, or
the pinball loss at $\alpha/2$ and $1-\alpha/2$) with the matching predictor attached:
train with it, then fit `loss_fn.predictor` on held-out rows.

```python
from torchregress.distributions import interval
from torchregress.losses import ConformalLoss

loss_fn = ConformalLoss(method="cqr", alpha=0.1)
# ... train a [lower, upper] head with loss_fn(pred, y) ...
cp = loss_fn.predictor.fit(pred_cal, y_cal)
lower, upper = interval(cp(pred_test))
```

→ For distributional conformal methods, see [Distributional Conformal](distributional.md).
