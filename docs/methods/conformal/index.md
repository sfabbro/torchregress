# Conformal Prediction

Conformal Prediction (CP) is a modern framework for uncertainty quantification that provides **mathematically guaranteed** prediction intervals for any regression model.

!!! abstract "The CP Guarantee"

    For a chosen miscoverage level $\alpha \in (0, 1)$, a conformal predictor constructs an interval $\hat{C}(x)$ such that:

    $$\boxed{\,P\!\bigl(Y_{n+1} \in \hat{C}(X_{n+1})\bigr) \;\geq\; 1 - \alpha\,}$$

    This guarantee holds for **any** model, **any** distribution, and **any** sample size $n$, provided the data is **exchangeable**.

---

## Why Use Conformal Prediction?

Traditional uncertainty estimates (e.g., from Gaussian NLL) are often **miscalibrated**. They rely on strong parametric assumptions (like normality) that rarely hold in practice. Conformal prediction fixes this post-hoc.

### Key Advantages

- **Distribution-Free**: No assumptions about the shape of the noise or the model's error distribution.
- **Model-Agnostic**: Works with any neural network, tree-based model, or ensemble.
- **Finite-Sample Validity**: The coverage guarantee is exact, even for small calibration sets.
- **No Retraining**: Apply CP to your existing pre-trained models.

---

## Core Workflow

1. **Train** the model on a training set $\mathcal{D}_{\text{train}}$ as usual.
2. **Fit** the conformal predictor on a held-out calibration set $\mathcal{D}_{\text{cal}}$. It computes non-conformity scores $s_i$, which measure how unusual each observation is relative to its prediction.
3. **Call** it on test predictions. It returns a distribution whose central $1 - \alpha$ interval is the conformal set $\hat{C}(x)$.

```python
from torchregress.conformal import SplitConformal
from torchregress.distributions import contains, interval

cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal)  # 90% coverage
dist = cp(pred_test)                                  # a torch Distribution
lower, upper = interval(dist)                         # the conformal set
coverage = contains(dist, y_test).float().mean()      # about 0.9 on held-out rows
```

Level-set predictors (`CTI`, `R2CConformal`, `MultivariateScoreConformal`, [`JointConformal`][torchregress.joint.JointConformal]) return the input distribution carrying its set, which can be a union of intervals, a set of bins or an ellipsoid: `contains` tests membership in the set, and `interval` gives the smallest interval or box that holds it.

Predictions are torch distributions with one row per batch element, or tensors of point predictions. A fit raises when its calibration rows already fitted an object upstream (a recalibrator, say), because reusing them voids the guarantee.

### Sharing rows with a recalibrator: `cv=`

With `cv=K`, `SplitConformal`, `CQR`, `DistributionalConformal` and `MonteCarloConformal` cross-fit the upstream steps instead (CV+), so a recalibrator and the conformal predictor can use the same rows:

```python
from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import MonteCarloConformal

vts = VarianceTemperatureScaler().fit(pred_cal, y_cal)
cp = MonteCarloConformal(alpha=0.1).fit(vts(pred_cal), y_cal, cv=5)
dist = cp(vts(pred_test))
```

The fit reads the chain of fitted steps that produced its input and refits each step $K$ times, once without each fold. Each row is scored by the copies that did not see it, and a call takes the CV+ bounds ([C5](../../math/conformal.md#eq-cvplus)) over the predictions of the $K$ copies. `cv=` also takes fold labels, one integer per row (spatial blocks, say).

- A step fitted on all these rows, alone or with other rows, is refit. A step fitted on none of them stays as it is. A step fitted on only some of them raises, because no refit without a fold exists.
- A call checks that its input went through the same fitted steps.
- `cv=` does not combine with `groups=` or `weights=`.

For $K$ folds of equal size the guarantee is $1 - 2\alpha$ minus a small term (Theorem 4 of \[5\], extended to nested sets such as CQR's by \[9\]), and coverage is usually close to $1 - \alpha$. With a temperature fitted on the same 300 rows, $K = 5$ and $\alpha = 0.1$, coverage over 100 seeds was 0.9008 to 0.9015 for the four classes, with the same mean coverage and width as fitting the temperature and the conformal predictor on separate halves, which leaves the temperature half the rows. [`CVPlus`][torchregress.conformal.CVPlus] cross-fits the model itself instead.

---

## Method Selection Matrix

| Method | Best For | Adaptive Width? | API Reference |
|:-------|:---------|:---------------:|:--------------|
| **`SplitConformal`** | Baseline, homoscedastic noise | ❌ | [SplitConformal][torchregress.conformal.SplitConformal] |
| **`CQR`** \[2\] | Heteroscedasticity, skewed noise | ✅ | [CQR][torchregress.conformal.CQR] |
| **`UACQR`** | Same as CQR + width-normalized scores | ✅ | [UACQR][torchregress.conformal.UACQR] |
| **`DensityConformal`** | Imbalanced or long-tail data | ✅ | [DensityConformal][torchregress.conformal.DensityConformal] |
| **`MonteCarloConformal`** | Ensembles, Bayesian models | ✅ | [MonteCarloConformal][torchregress.conformal.MonteCarloConformal] |
| **`LocalConformal`** | Local feature-space coverage (LVD) | ✅ | [LocalConformal][torchregress.conformal.LocalConformal] |
| **`LocalConformalMAD`** | Local feature-space + MAD scaling | ✅ | [LocalConformalMAD][torchregress.conformal.LocalConformalMAD] |
| **`CVPlus`** \[5\] | Cross-validation ensembles | ❌ | [CVPlus][torchregress.conformal.CVPlus] |
| **`EnsembleBatchCP`** \[6\] | Bootstrap / bagging ensembles (EnbPI) | ❌ | [EnsembleBatchCP][torchregress.conformal.EnsembleBatchCP] |
| **`CTI`** \[3\] | Multimodal, complex distributions | ✅ | [CTI][torchregress.conformal.CTI] |

---

## Mathematical Deep Dive

### Non-Conformity Scores

The heart of CP is the **non-conformity score** $s(x, y)$, which quantifies how poorly a model prediction $\hat{y}$ fits a true value $y$. Common scores include:

- **Absolute Residual**: $s_i = |y_i - \hat{y}_i|$ (used in `SplitConformal`)
- **Quantile Score**: $s_i = \max(\hat{q}_{\text{lo}} - y_i, y_i - \hat{q}_{\text{hi}})$ (used in `CQR`)

### The Conformal Quantile

Given $n$ calibration scores $\{s_1, \dots, s_n\}$, we compute the $(1-\alpha)(1+1/n)$ quantile:

$$\hat{q} = \text{Quantile}\left(\{s_i\}_{i=1}^n, \frac{\lceil (n+1)(1-\alpha) \rceil}{n}\right)$$

The prediction interval is then:

$$\hat{C}(x) = \{ y : s(x, y) \leq \hat{q} \}$$

Equivalently, $\hat{q}$ is the $k$-th smallest score with $k = \lceil (n+1)(1-\alpha) \rceil$.

### What a call returns

Let $[\ell, u]$ be the conformal set of a row and $F$ its input predictive, with central interval $[a, b] = [F^{-1}(\alpha/2),\, F^{-1}(1 - \alpha/2)]$. The call returns $F$ pushed through the increasing affine map that sends $[a, b]$ onto $[\ell, u]$:

$$T(z) = \ell + \frac{u - \ell}{b - a}\,(z - a), \qquad G(y) = F\bigl(T^{-1}(y)\bigr).$$

So $G^{-1}(\alpha/2) = \ell$ and $G^{-1}(1 - \alpha/2) = u$: the central $1 - \alpha$ interval of $G$ is the conformal set and carries its guarantee. At other levels $G$ carries none. `interval(G)` uses the calibrated $\alpha$ by default. Location-scale families stay in their family: $\mathcal{N}(\mu, \sigma)$ becomes $\mathcal{N}(T(\mu), k\sigma)$ with $k = (u - \ell)/(b - a)$. Vector targets are mapped component by component.

A tensor of point predictions $\hat{y}$ stands for $\hat{y}$ plus the calibration residuals $r_i = y_i - \hat{y}_i$ with a random sign:

$$F(y) = R\bigl(\Phi((y - \hat{y})/s)\bigr),$$

where $s$ is the root-mean-square residual and $R$ the empirical CDF of the $2n$ values $\Phi(\pm |r_i|/s)$ (at most 512 knots, one table per target component). It has a density and finite moments, and for `SplitConformal` its central interval is already close to $\hat{y} \pm \hat{q}$. CQR quantile pairs stand for a two-knot `QuantileDistribution`, and Monte Carlo draws for their `Empirical` distribution.

A level-set predictor returns $G = F$ itself, carrying its set $\hat{C}(x) = \{y : s(x, y) \le \hat{q}\}$, which no increasing map of $F$ can express. `contains(G, y)` is $\mathbb{1}[s(x, y) \le \hat{q}]$ and `interval(G)` the smallest interval, or box for vector targets, that holds $\hat{C}(x)$: a search on a grid then bisection for `CTI` (scalar targets), the first and last bins of the set for `R2CConformal`, and $\mu_j \pm \sqrt{r\,\Sigma_{jj}}$, with $r$ the squared Mahalanobis radius, for the ellipsoids of `MultivariateScoreConformal` and of `JointConformal` with `MahalanobisScore`.

!!! info "Too few calibration points"
    When $k = \lceil (n+1)(1-\alpha) \rceil > n$ (i.e. $\alpha < 1/(n+1)$; per group with Mondrian groups, so a group of $n \le 8$ points at $\alpha = 0.1$), no finite score carries the guarantee and the set is the whole real line. Clamping to the largest score would cover only $n/(n+1) < 1-\alpha$. `fit` raises instead and names the number of rows needed, and a call raises when a group was unseen in calibration. When a row's test weight leaves too little calibration mass, its set is the whole line: the call warns and gives that row infinite bounds. `SemiConformalCalibrator` still returns $\hat{q} = +\infty$, so its intervals are infinite.

### Marginal vs. Conditional Coverage

Standard CP guarantees **marginal coverage** on average over all possible test points:

$$P\bigl(Y_{n+1} \in \hat{C}(X_{n+1})\bigr) \geq 1 - \alpha$$

To achieve **conditional coverage** (validity within local regions of the feature space, i.e., $P(Y \in \hat{C}(x) \mid X=x) \geq 1-\alpha$), **torchregress** supports:

1. **Mondrian Conformal Prediction**: Calibrate independently for discrete subgroups or categories.
2. **Normalized/Adaptive Scores**: Divide residuals by a difficulty estimate $\hat{\sigma}(x)$ (e.g., in `UACQR` or `MonteCarloConformal`), adapting interval width locally.
3. **Locally Valid Conformal Prediction**: Apply kernel-weighted local density estimators in the embedding space (e.g., in `LocalConformal`).

### The Exchangeability Assumption & OOD Limits

The mathematical guarantees of conformal prediction rely fundamentally on **exchangeability**.

!!! info "Mathematical Definition of Exchangeability"
    A sequence of random variables $Z_1, \dots, Z_{N}$ (where $Z_i = (X_i, Y_i)$) is exchangeable if their joint probability distribution is invariant under any permutation $\sigma$ of the indices:

    $$P(Z_1, Z_2, \dots, Z_N) = P(Z_{\sigma(1)}, Z_{\sigma(2)}, \dots, Z_{\sigma(N)})$$

    This is a weaker assumption than the independent and identically distributed (i.i.d.) assumption, as it allows for certain forms of global correlation (e.g., drawing without replacement) but excludes temporal ordering or systematic drifts.

#### Out-of-Distribution (OOD) Failures
If test samples violate exchangeability (e.g., due to concept drift, temporal autocorrelation, or shifted covariates), the empirical quantiles calculated on $\mathcal{D}_{\text{cal}}$ will not reflect the test distribution. This leads to **under-coverage** (actual coverage drops below $1 - \alpha$).

#### Mitigating Covariate Shift
When the feature distribution shifts ($P_{\text{test}}(X) \neq P_{\text{cal}}(X)$) but the label distribution condition holds ($P_{\text{test}}(Y \mid X) = P_{\text{cal}}(Y \mid X)$), **torchregress** allows passing importance weights $w(x) = \frac{p_{\text{test}}(x)}{p_{\text{cal}}(x)}$.
Instead of a uniform quantile, the threshold $\hat{q}$ is computed by solving the weighted quantile equation:

$$\sum_{i=1}^n \tilde{p}_i \mathbb{I}(s_i \leq s) \geq 1 - \alpha$$

where the normalized weights are:

$$\tilde{p}_i = \frac{w(X_i)}{\sum_{j=1}^n w(X_j) + w(X_{n+1})}, \quad \tilde{p}_{n+1} = \frac{w(X_{n+1})}{\sum_{j=1}^n w(X_j) + w(X_{n+1})}$$

and the test-point mass $\tilde{p}_{n+1}$ sits at $s = +\infty$ (Tibshirani et al., 2019): if $\sum_{i} \tilde{p}_i \mathbb{I}(s_i \leq s)$ never reaches $1-\alpha$, then $\hat{q} = +\infty$ and the call raises. Only relative weights matter (the procedure is invariant to rescaling $w$). By default the test point receives the **mean calibration weight**; pass the test points' own density ratios with `cp(pred_test, test_weights=w_test)` (same scale as the calibration `weights`) to get the per-point thresholds of Tibshirani et al., which is what the covariate-shift guarantee requires:

```python
cp = SplitConformal(alpha=0.1).fit(pred_cal, y_cal, weights=w_cal)  # w(x) = p_test(x) / p_cal(x)
lower, upper = interval(cp(pred_test, test_weights=w_test))
```

#### When $p(y \mid x)$ drifts
Weights of $x$ cannot see a change in $P(Y \mid X)$, so no method that uses only unlabelled target inputs can certify coverage under conditional drift. [Drift-budgeted conformal](drift.md) certifies coverage under a declared amount of such drift (a KL, $\chi^2$ or TV ball, an odds tilt, or a Lévy–Prokhorov ball), alone or on top of the weights, and reports the largest drift each prediction can withstand.

### Coordinate-wise vs. Joint Multi-Target Conformal

For multi-output regression ($\mathbf{Y} \in \mathbb{R}^D$), calibrating each coordinate independently at level $1-\alpha$ (coordinate-wise conformal prediction) does not guarantee joint coverage of the vector.

* **Coordinate-wise Coverage**: Guarantees $P(Y_{d, n+1} \in \hat{C}_d(X_{n+1})) \geq 1 - \alpha$ for each dimension $d$ individually.
* **Joint Coverage (Bonferroni Bound)**: To guarantee that the entire true vector $\mathbf{Y}_{n+1}$ falls inside the hyperrectangle $\prod_{d=1}^D \hat{C}_d(X_{n+1})$ with probability at least $1 - \alpha$, we must apply the Bonferroni correction, calibrating each individual dimension at level $1 - \alpha / D$:

    $$P\bigl(\mathbf{Y}_{n+1} \in \prod_{d=1}^D \hat{C}_d(X_{n+1})\bigr) \geq 1 - \sum_{d=1}^D \frac{\alpha}{D} = 1 - \alpha$$

* **Joint Conformal Regions (Mahalanobis / Ellipsoidal)**: Rather than coordinate-wise hyperrectangles (which grow excessively wide under Bonferroni correction for large $D$), joint approaches map vector errors into a single scalar non-conformity score (e.g., Mahalanobis distance $s_i^2 = (\mathbf{y}_i - \hat{\mathbf{y}}_i)^\top \mathbf{\Sigma}^{-1} (\mathbf{y}_i - \hat{\mathbf{y}}_i)$). This yields an ellipsoidal joint confidence region that is significantly tighter when dimensions are highly correlated. (Note: `MultiTargetConformal` in **torchregress** performs coordinate-wise calibration; if joint coverage is needed, adjust the input `alpha` using the Bonferroni correction $\alpha/D$). `MultivariateScoreConformal` gives the ellipsoidal region from raw tensors; `torchregress.joint.JointConformal` gives joint regions (ellipsoid, box with a joint guarantee, density and HPD sets) for any joint predictive, with missing and nuisance targets (→ See [Joint Multi-Target Regression](../../guide/joint-regression.md)).


---

## Best Practices

!!! tip "Calibration Set Size"

    While CP works for any $n$, a larger calibration set (e.g., $n > 500$) results in **more stable** and **tighter** intervals. If your calibration set is too small, $\hat{q}$ will be conservative (too large).

!!! warning "Data Leakage"

    The calibration set **must not** be used during model training. If the model has already "seen" the calibration data, its residuals will be artificially small, leading to under-coverage at test time.

---

## References

| # | Reference |
|:-:|:----------|
| 1 | Vovk et al. *Algorithmic Learning in a Random World*. Springer, 2005. |
| 2 | Romano et al. ["Conformalized Quantile Regression."](https://arxiv.org/abs/1905.03222) *NeurIPS*, 2019. |
| 3 | Luo & Zhou. ["Conformal Thresholded Intervals for Efficient Regression."](https://arxiv.org/abs/2407.14495) *AAAI*, 2025. |
| 4 | Angelopoulos & Bates. ["A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification."](https://arxiv.org/abs/2107.07511) *Technical Report*, 2021. |
| 5 | Barber et al. ["Predictive inference with the jackknife+."](https://arxiv.org/abs/1905.02928) *The Annals of Statistics*, 2021. |
| 6 | Xu & Xie. ["Conformal prediction interval for dynamic time-series."](https://arxiv.org/abs/2010.09107) *ICML*, 2021. |
| 7 | Lei et al. ["Distribution-Free Predictive Inference for Regression."](https://arxiv.org/abs/1604.04173) *JASA*, 113(523):1094–1111, 2018. |
| 8 | Prinster et al. ["Conformal Validity Guarantees Exist for Any Data Distribution (and How to Find Them)."](https://arxiv.org/abs/2405.06627) *ICML*, 2024. |
| 9 | Gupta, Kuchibhotla & Ramdas. ["Nested conformal prediction and quantile out-of-bag ensemble methods."](https://arxiv.org/abs/1910.10562) *Pattern Recognition*, 127:108496, 2022. |

---

## Next steps

Continue with conformal prediction:

- [Predictors and Scores](predictors.md) — per-class API reference with parameter tables for SplitConformal, CQR, UACQR, and all variants
- [Distributional Conformal](distributional.md) — CDF/density-based methods (CTI, DistributionalConformal)
- [Drift-Budgeted Conformal](drift.md) — coverage under a declared drift of $p(y \mid x)$, with breakdown budgets and label checks
- [Test-Time Shift-Aware Conformal](../test-time/ot-shift-conformal.md) — maintain coverage when the test distribution shifts
- [Conformal Regression Example](../../examples/split-conformal.md) — runnable comparison of all conformal predictors
