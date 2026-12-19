# Ensemble Methods & Uncertainty Quantification

Ensemble methods are the most robust and widely used techniques for estimating **epistemic uncertainty** (model ignorance) in deep learning. By training multiple models and measuring where they **disagree**, ensembles provide well-calibrated uncertainty estimates without the heavy computational burden of traditional Bayesian methods.

---

## Why Ensembles?

In deep learning, a single model's point prediction $\hat{y}$ is often **overconfident**. Ensembles fix this by averaging predictions and providing a measure of "disagreement" between members.

### Key Benefits

- **Epistemic Uncertainty**: Captures uncertainty due to limited data (disagreement between members).
- **Aleatoric Uncertainty**: When using heteroscedastic members, captures data noise (mean of member variances).
- **Better Generalisation**: Averaging multiple models reduces the variance of the final prediction.
- **OOD Detection**: High disagreement (epistemic variance) is a strong signal for Out-of-Distribution inputs.

---

## Uncertainty Decomposition

When ensemble members predict both a mean $\mu(x; \mathbf{w}_m)$ and a variance $\sigma^2(x; \mathbf{w}_m)$, the total predictive uncertainty can be decomposed into two distinct components using the **Law of Total Variance** \[1\].

### Mathematical Derivation

Let $\mathbf{w}$ represent the model weights, distributed according to the posterior distribution $p(\mathbf{w} \mid \mathcal{D})$ given the training dataset $\mathcal{D}$. The total predictive variance of the target $Y$ for a new input $x$ is:

$$\text{Var}(Y \mid x, \mathcal{D}) = \mathbb{E}_{\mathbf{w} \mid \mathcal{D}}\left[\text{Var}(Y \mid x, \mathbf{w})\right] + \text{Var}_{\mathbf{w} \mid \mathcal{D}}\left(\mathbb{E}[Y \mid x, \mathbf{w}]\right)$$

Replacing the expectations with empirical averages over $M$ ensemble members (or posterior samples) $\mathbf{w}_1, \dots, \mathbf{w}_M$, we obtain:

$$\boxed{\; \sigma_{\text{total}}^2(x) \;=\; \underbrace{\frac{1}{M}\sum_{m=1}^{M}\sigma^2(x; \mathbf{w}_m)}_{\text{Aleatoric (Expected Data Noise)}} \;+\; \underbrace{\frac{1}{M}\sum_{m=1}^{M}\bigl(\mu(x; \mathbf{w}_m) - \bar\mu(x)\bigr)^2}_{\text{Epistemic (Model Disagreement)}} \;}$$

where $\bar\mu(x) = \frac{1}{M}\sum_{m=1}^{M} \mu(x; \mathbf{w}_m)$ is the ensemble mean prediction.

Compute the split in code with [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition] or the richer `ensemble_variance_decomposition` helper.

* **Aleatoric Uncertainty**: Represents irreducible data noise (e.g., measurement error, stochastic physics). Because it is a property of the data-generating process, it **does not** shrink as the training dataset size $N \to \infty$.
* **Epistemic Uncertainty**: Represents model parameters/structure ignorance. It **shrinks** to zero in regions covered by training data as $N \to \infty$, but remains high in out-of-distribution (OOD) or data-sparse regions.

### Bayesian Sampling & Variational Limitations

While SWAG and BNNs offer a principled Bayesian approach to approximate $p(\mathbf{w} \mid \mathcal{D})$, they carry significant practical and theoretical limitations:

#### 1. Stochastic Weight Averaging Gaussian (SWAG) Limits
* **Local Mode Bias**: SWAG fits a Gaussian distribution $\mathcal{N}(\boldsymbol\theta_{\text{SWA}}, \mathbf{\Sigma}_{\text{SWAG}})$ over the SGD weight trajectory. Since neural network loss landscapes are highly non-convex with many symmetric basins, SWAG only models a single local mode. It cannot capture disjoint global modes (unlike `MultiSWAG`, which runs multiple independent SWAG chains).
* **Trajectory Dependency**: The quality of the covariance matrix $\mathbf{\Sigma}_{\text{SWAG}}$ depends heavily on the SGD learning rate schedule during the collection phase. A learning rate that is too small fails to explore the local basin boundary, underestimating epistemic uncertainty.

#### 2. Variational BNN (VI) Limits
* **Mean-Field Approximation**: Standard variational inference assumes a fully factorized posterior (e.g., diagonal covariance where weight variables are independent). This ignores strong weight correlations, causing BNNs to systematically **underestimate** epistemic uncertainty and output overconfident predictions.
* **Prior/KL Sensitivity**: Optimizing the Evidence Lower Bound (ELBO):

    $$\mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{q_\theta(\mathbf{w})}[\log p(\mathcal{D} \mid \mathbf{w})] - \beta \cdot \text{D}_{\text{KL}}(q_\theta(\mathbf{w}) \parallel p(\mathbf{w}))$$

  is highly sensitive to the scaling factor $\beta$ and the choice of prior $p(\mathbf{w})$. Poor choices lead to the "cold posterior" effect or over-regularization, where the variational posterior collapses back to the prior.

#### 3. Inference Latency (Curse of Monte Carlo)
To obtain predictive mean and variance, both SWAG and BNNs must draw $S$ samples of weights $\mathbf{w}^{(s)}$ at test time, requiring $S$ sequential forward passes:

$$\bar\mu(x) \approx \frac{1}{S}\sum_{s=1}^S f(x; \mathbf{w}^{(s)})$$

This increases computational latency and memory consumption linearly with $S$ ($\mathcal{O}(S)$), which can be prohibitive for real-time applications. `BatchEnsemble` or deep ensembles with small size $M \approx 5$ are often preferred in production.

---

## Method Selection Matrix

| Method | Epistemic? | Aleatoric? | API Reference | Best For |
|:-------|:----------:|:----------:|:--------------|:---------|
| **`BaseEnsembleModel`** | ✅ | ❌ | [BaseEnsembleModel][torchregress.ensemble.BaseEnsembleModel] | High-accuracy baseline |
| **`HeteroscedasticEnsembleModel`** | ✅ | ✅ | [HeteroscedasticEnsembleModel][torchregress.ensemble.HeteroscedasticEnsembleModel] | Full uncertainty |
| **`BatchEnsemble`** | ✅ | ✅ | [HeteroscedasticBatchEnsembleModel][torchregress.ensemble.HeteroscedasticBatchEnsembleModel] | Production (fast) |
| **Building blocks** | — | — | [BatchEnsembleLinear][torchregress.ensemble.BatchEnsembleLinear], [BatchEnsembleMLPBackbone][torchregress.ensemble.BatchEnsembleMLPBackbone] | Rank-1 layers / shared MLP backbone |
| **`BinnedPDFEnsemble`** | ✅ | ⚠️ | [BinnedPDFEnsembleModel][torchregress.ensemble.BinnedPDFEnsembleModel] | Ordered-bin / non-Gaussian PDFs |
| **`RandomPartitionEnsemble`** | ✅ | ⚠️ | [RandomPartitionEnsembleModel][torchregress.ensemble.RandomPartitionEnsembleModel] | Members on different bin edges; CDF-averaged PDF |
| **`MDNEnsemble`** | ✅ | ✅ | [MDNEnsembleModel][torchregress.ensemble.MDNEnsembleModel] | Multimodal predictive densities |
| **`DensityEnsemble`** | ✅ | ✅ | [DensityEnsemble][torchregress.ensemble.DensityEnsemble] | Mixtures of conditional flows; entropy decomposition |
| **`SWAG`** \[2\] | ✅ | ❌ | [SWAG][torchregress.ensemble.SWAG] | Large-scale Bayesian |
| **`MCDropout`** \[3\] | ✅ | ❌ | [MCDropoutWrapper][torchregress.ensemble.MCDropoutWrapper] | Affordable uncertainty baseline |

---

## Quick Start: Training a Deep Ensemble

**torchregress** makes it easy to train and evaluate ensembles with minimal boilerplate.

```python
import torch
import torch.nn as nn
from torchregress.ensemble import HeteroscedasticEnsembleModel
from torchregress.losses import GaussianNLLLoss

# 1. Define your base model (predicts [mean, log_var])
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 2))
    def forward(self, x): return self.net(x)

# 2. Wrap it in an ensemble
ensemble = HeteroscedasticEnsembleModel(base_model=MyModel, ensemble_size=5)

# 3. Train all members via the shared ensemble API
ensemble.fit(
    train_loader=dataloader,
    criterion=GaussianNLLLoss(),
    epochs=100,
)

# 4. Predict with uncertainty decomposition
result = ensemble.predict(x_test)
# result contains: 'mean', 'aleatoric_variance', 'epistemic_variance'
```

→ Loss API: [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss]. Ensemble API: [`HeteroscedasticEnsembleModel`][torchregress.ensemble.HeteroscedasticEnsembleModel]. Decomposition metric: [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition].

---

## Out-of-Distribution (OOD) Detection

Ensembles excel at detecting when a test point is far from the training data. In such cases, different members will extrapolate differently, leading to high **epistemic variance**.

!!! tip "OOD Strategy"

    Use `epistemic_variance` as a score for OOD detection. If it exceeds a threshold (calibrated on a validation set), consider the prediction "unreliable" or "selective".

→ See [Selective Prediction Examples](../../examples/selective-prediction.md) for a practical guide.

---

## Advanced: Learned Softmax Weighting

Instead of simple averaging, **torchregress** provides [`SoftmaxModelCombiner`][torchregress.ensemble.SoftmaxModelCombiner] — a learnable softmax weighting over a **list of trained member models**:

```python
from torchregress.ensemble import SoftmaxModelCombiner

combiner = SoftmaxModelCombiner(list(ensemble.models))
mean_pred = combiner(x_test)
mean_pred, variance = combiner.predict_with_uncertainty(x_test)
```

Train the softmax weights with your usual regression loss on a validation set (the combiner is an `nn.Module`).

---

## Pooling member distributions: stacking weights

When every member returns a predictive distribution, the ensemble is their linear pool
$p(y \mid x) = \sum_k w_k\, p_k(y \mid x)$, built by
[`mixture`][torchregress.distributions.mixture]. Equal weights are the deep-ensemble
default; [`stacking_weights`][torchregress.ensemble.stacking_weights] fits them on
held-out rows by minimising a proper score $S$ of the pool \[5\]:

$$
\hat w = \arg\min_{w \in \Delta_K} \frac1n \sum_{i=1}^n S\Bigl(\sum_{k=1}^K w_k P_{k i},\; y_i\Bigr).
$$

With the log score this is the EM of `DensityEnsemble.fit_weights`. The CRPS of a pool
is a quadratic in $w$ \[6\],

$$
\mathrm{CRPS}\Bigl(\sum_k w_k P_k,\, y\Bigr) = \sum_k w_k\, \mathbb E\,|X_k - y| - \tfrac12 \sum_{k,l} w_k w_l\, \mathbb E\,|X_k - X_l'|,
$$

convex on the simplex, so the weights are an exact QP: closed forms for Normal members,
draws for the others.

```python
import copy

import torch
from torch import nn
from torch.distributions import Normal
from torch.func import functional_call, stack_module_state, vmap

from torchregress.distributions import mixture
from torchregress.ensemble import stacking_weights
from torchregress.metrics import crps, nll

torch.manual_seed(0)
x = torch.rand(900, 1) * 6 - 3
y = torch.sin(x[:, 0]) + 0.3 * torch.randn(900)
train, val, test = slice(0, 300), slice(300, 600), slice(600, 900)


class Head(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, width), nn.Tanh(), nn.Linear(width, 2))

    def forward(self, x: torch.Tensor) -> Normal:
        loc, log_scale = self.net(x).unbind(-1)
        return Normal(loc, log_scale.exp())


members = [Head(width=32) for _ in range(4)]
for member in members:  # each member on its own bootstrap of the training rows
    rows = torch.randint(0, 300, (300,))
    opt = torch.optim.Adam(member.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        member(x[train][rows]).log_prob(y[train][rows]).mean().neg().backward()
        opt.step()

# vmap returns one Normal with batch [members, rows]
params, buffers = stack_module_state(members)
skeleton = copy.deepcopy(members[0]).to("meta")
predict = vmap(lambda p, b, x: functional_call(skeleton, (p, b), (x,)), in_dims=(0, 0, None))

w = stacking_weights(predict(params, buffers, x[val]), y[val], dim=0)  # score="crps" also
pooled = mixture(predict(params, buffers, x[test]), logits=w.log(), dim=0)
print(w, nll(pooled, y[test]), crps(pooled, y[test]))
```

| Score | Needs | Rewards | Use when |
|:------|:------|:--------|:---------|
| `"log"` (default) | `log_prob` | density at the observed $y$; punishes a member that misses a tail | members are densities and tails matter |
| `"crps"` | `sample` (Normal members in closed form) | closeness in units of $y$; robust to outliers | members only sample, or the held-out rows have outliers |

!!! warning "Check the pool, not only the members"

    Pooling calibrated members gives an over-dispersed pool \[7\]. Check the PIT or
    coverage of the pooled distribution on held-out rows, and recalibrate it if needed.

---

## References

| # | Reference |
|:-:|:----------|
| 1 | Lakshminarayanan et al. ["Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles."](https://arxiv.org/abs/1612.01474) *NeurIPS*, 2017. |
| 2 | Maddox et al. ["A Simple Baseline for Bayesian Deep Learning."](https://arxiv.org/abs/1902.02476) *NeurIPS*, 2019. |
| 3 | Gal & Ghahramani. ["Dropout as a Bayesian Approximation."](https://arxiv.org/abs/1506.02142) *ICML*, 2016. |
| 4 | Wen et al. ["BatchEnsemble: An Alternative Approach to Efficient Ensemble."](https://arxiv.org/abs/2002.06715) *ICLR*, 2020. |
| 5 | Yao, Vehtari, Simpson & Gelman. ["Using Stacking to Average Bayesian Predictive Distributions."](https://doi.org/10.1214/17-BA1091) *Bayesian Analysis* 13, 2018. |
| 6 | Gneiting & Raftery. ["Strictly Proper Scoring Rules, Prediction, and Estimation."](https://doi.org/10.1198/016214506000001437) *JASA* 102, 2007. |
| 7 | Gneiting & Ranjan. ["Combining Predictive Distributions."](https://doi.org/10.1214/13-EJS823) *Electronic Journal of Statistics* 7, 2013. |

---

## Next steps

Continue with the ensemble journey:

- [Ensemble Methods Detail](methods.md) — per-class API reference and parameter tables for every ensemble variant
- [Joint Multi-Target Regression](../../guide/joint-regression.md) — `ConditionalModelJoint(DensityEnsemble, x)` gives a `DensityEnsemble` joint regions, recalibration and diagnostics; `JointRegressor` stacks heads with the same weight EM as `DensityEnsemble.fit_weights`
- [Calibration Metrics](../../metrics/calibration.md) — validate that your epistemic uncertainty estimates are honest
- [Uncertainty Decomposition](../../guide/uncertainty-decomposition.md) — contracts and taxonomy for aleatoric vs. epistemic
- [Ensemble Tutorial](../../examples/deep-ensemble.md) — runnable comparison of BaseEnsembleModel, BNN, SWAG, and BatchEnsemble
