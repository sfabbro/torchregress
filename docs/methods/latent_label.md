# Latent-Label Regression with Measurement and Selection Heads

[`torchregress.latent`](../api/latent.md) trains a predictive $p(y \mid x)$ when the true label $y$ is never seen directly. Each **label source** (a survey, an annotator, a lab assay, a pipeline) reports $y$ through its own **measurement process** (noise, bias, scale, catastrophic failures) and chooses *which* objects to label through its own **selection process**, which may depend on $y$ itself. Objects of the parent sample that no source labelled still enter the likelihood. A cheap differentiable physics model can act as one more source, with a learned residual kept orthogonal to its Jacobian so that its parameters keep their meaning. Evaluation holds out one source at a time.

Nothing here is specific to a domain: the same structure appears in redshifts and stellar labels (spectroscopic and photometric surveys), in climate (station, satellite and reanalysis products), in chemistry (assays with different protocols and detection limits) and in medical imaging (several readers, referral bias).

!!! warning "Research-track API"
    Added for 0.4. The tests establish exactness of the likelihood against closed forms, the gauge and selection identities, and recovery on a synthetic problem with known truth. There is no real-data benchmark in this repository yet.

---

## The likelihood

For row $i$, sources $s = 1..S$ with measurement heads $p_s(\tilde y \mid y)$ and selection heads $\pi_s(x, y)$, $r_{is} = 1$ when source $s$ labelled the row and $\mathcal P_i$ the sources whose parent sample contains it,

$$
\log L_i = \log \int p_\phi(y \mid x_i)
  \prod_{s \in \mathcal P_i} \pi_s(x_i, y)^{r_{is}} \{1 - \pi_s(x_i, y)\}^{1 - r_{is}}
  \prod_{s:\, r_{is} = 1} p_s(\tilde y_{is} \mid y, x_i)\, dy .
$$

This is the selection-model factorisation of Heckman (1979) and Little & Rubin (2019), with a neural predictive and per-source heads. The training objective is $-\sum_i w_i \log L_i$.

* **Unlabelled rows** are ordinary rows with every observation missing; they contribute $\log \int p_\phi(y \mid x)\{1 - \pi_s(x, y)\}\,dy$. Because they sit in the same batches as labelled rows, each is seen once per pass over the parent sample. (This avoids a known issue of loader-based teacher–student schemes, where unlabelled exposure is tied to the length of the labelled loader.)
* **EM without an E step.** The integral is a weighted sum over nodes, so its gradient is exact for those nodes; by Fisher's identity it equals the posterior-weighted gradient that (stochastic) EM would use (Dempster et al. 1977). [`LatentLabelNLL.posterior`](../api/latent.md) returns those weights, the denoised label (posterior mean and standard deviation) and per-source outlier probabilities.

### Measurement heads

| Head | Model of what source $s$ reports | Typical use |
|:--|:--|:--|
| `GaussianMeasurement` | $\tilde y = a_s y + b_s(+b_s(c)) + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma_i^2 + \tau_s^2)$ | Reported errors $\sigma_i$, unknown offset $b_s$, slope $a_s$, extra scatter $\tau_s$ |
| `StudentTMeasurement` | Same location and scale, Student-$t$ errors | Heavy-tailed but informative errors |
| `OutlierMixtureMeasurement` | $(1-\eta_s)\,p_\text{base} + \eta_s\,p_\text{out}(\tilde y)$, $\eta_s$ optionally a function of context | Catastrophic failures (wrong redshift, failed fit) |
| `ForwardModelMeasurement` | $x_\text{obs} \sim \mathcal N(m(y, c), \sigma^2 + \tau^2)$ | A spectrum or image seen through a forward model |

### Selection heads

| Head | $\pi_s$ | Missingness |
|:--|:--|:--|
| `ConstantSelection` | constant | MCAR |
| `LogisticSelection(depends_on_latent=False)` | $\sigma(g(c))$ | MAR given the selection context $c$: ignorable for $p(y\mid x)$ (Rubin 1976) |
| `LogisticSelection` | $\sigma(\alpha + \beta^\top y + g(c))$ | MNAR, identified by the logistic form and the parent sample |
| `KnownSelection` | given function of $(y, c)$ | MNAR with an anchored (externally known) completeness |

---

## What is and is not identified

!!! danger "Read before trusting a fit"
    * **Gauge.** If every source has a free bias or slope, the likelihood is exactly invariant to $y \to y + c$ with $b_s \to b_s - c$ for all $s$ (tested). At least one source must be an **anchor** (no free bias or slope); `LatentLabelNLL` refuses otherwise unless `require_anchor=False`. Holding the anchor out in leave-one-source-out evaluation moves the latent scale onto another source, and the held-out anchor then shows that source's bias.
    * **$y$-dependent selection** is not identified non-parametrically from one source (Little & Rubin 2019, ch. 15; Xie et al. 2026 need extra conditional-independence assumptions). It is identified here by one of: a parametric (logistic-in-$y$) selection head, a known selection function, or a second source with ignorable selection that overlaps it. A flexible `LogisticSelection(hidden=...)` with $y$ as input and no such anchor is a modelling choice, not an estimate.
    * **Outlier rates** trade off against the predictive's tails; they are identified by the outlier density being broad and by repeated labels of the same object from several sources.
    * **Physics residual parallel to the Jacobian** is a label offset in disguise (next section).

---

## Physics-anchored residual

[`OrthogonalResidualForward`](../api/latent.md) wraps any differentiable cheap model $g(\theta, c)$ (an emulator, a simplified simulator) with a learned residual $r_\psi$:

$$
m(\theta, c) = g(\theta, c) + (I - P_\theta)\, r_\psi(\theta, c),
\qquad P_\theta = J(J^\top W J)^{-1} J^\top W,
\qquad J = \frac{\partial g}{\partial \theta},
$$

with $W = \operatorname{diag}(\sigma^{-2})$, the Fisher metric of the observation noise (or the identity). Then $J^\top W (I - P_\theta) r = 0$ for every $r$: the residual does not change the first-order score of $\theta$, so a local maximum-likelihood fit of $\theta$ is unchanged to first order and $\theta$ keeps the meaning it has in $g$. The Jacobian comes from $D$ forward-mode products (`torch.func.jvp`), so any torch-differentiable simulator plugs in.

!!! warning "The projection is a gauge choice, not a discovery"
    A true discrepancy $\delta$ splits into $P\delta + (I-P)\delta$. Only the orthogonal part is learnable from the observations. The parallel part satisfies $g(\theta) + J\kappa \approx g(\theta + \kappa)$, so it is attributed to $\theta$ and biases the inferred labels by $\kappa$ (a test shows the bias is exactly $\kappa$ for a linear model). That bias is a **label-space offset**: model it as a biased measurement head calibrated against an anchored source (benchmarks, calibrators, expensive simulations). `parallel_fraction` on anchor rows reports how much of the real missing physics is degenerate with $\theta$.

The projection is local (first order in $\theta$) and per row. Wrapped in `ForwardModelMeasurement`, the forward model becomes a source of the latent-label likelihood; do not combine it with a predictive computed from the same observation, which would count that information twice.

---

## Quadrature

The predictive is passed as weighted nodes ([`LatentNodes`](../api/latent.md)): Gauss–Hermite for Gaussian heads, per-component rules for mixtures (`mixture_nodes`), bins for binned heads (`grid_nodes`, exact for the discretised model) and reparametrised samples for flows (`sample_nodes`).

!!! tip "Use `adaptive_nodes` when a source is much more precise than the predictive"
    Prior-centred nodes miss a measurement factor narrower than their spacing (error of 0.1 nats or more once $\sigma/s < 10^{-2}$ at order 12). `LatentLabelNLL.adaptive_nodes` adds a narrow rule centred on a Gaussian guess of the posterior and splits the integral between the two rules with a flat-topped partition of unity (`focused_nodes`), in the spirit of adaptive Gauss–Hermite quadrature (Liu & Pierce 1994). The Gaussian part is then exact to about $10^{-8}$ for $\sigma/s$ from 1 down to $10^{-5}$; broad factors (outlier components, selection terms) carry a relative error of order $7\,\sigma_\text{post}/s$.

---

## Example

The synthetic problem in [`examples/latent_label_selection.py`](https://github.com/astroai/torchregress/blob/main/examples/latent_label_selection.py) has an anchor source `spec` (precise, 5 % catastrophic failures, preferentially labels low-$y$ objects) and a source `phot` (random 60 %, bias $+0.4$, extra scatter $0.15$). On 4,000 objects (100 epochs, one seed), the RMSE of the predictive mean against the true $\mathbb E[y \mid x]$ over the parent sample was 0.19 for a Gaussian NLL on `spec` labels, 0.23 on pooled labels and 0.027 for the latent-label fit, which recovered the `phot` bias (0.39) and scatter (0.146), the outlier rate (0.048) and the sign of the selection slope ($-2.1$ for a true $-2.5$; $-2.4$ after 150 epochs).

```python
import math

import torch
from torch import nn

from torchregress.latent import (
    ConstantSelection,
    GaussianMeasurement,
    LatentLabelNLL,
    LogisticSelection,
    OutlierMixtureMeasurement,
)

torch.manual_seed(0)
n = 2000
x = torch.rand(n, 1) * 4 - 2
y = torch.sin(1.5 * x[:, 0]) + 0.5 * x[:, 0] + 0.25 * torch.randn(n)
spec = torch.where(torch.rand(n) < torch.sigmoid(1 - 2.5 * y), y + 0.05 * torch.randn(n), torch.tensor(math.nan))
phot = torch.where(torch.rand(n) < 0.6, y + 0.4 + 0.33 * torch.randn(n), torch.tensor(math.nan))
obs = {"spec": spec, "phot": phot}
sig = {"spec": torch.full((n,), 0.05), "phot": torch.full((n,), 0.3)}

loss_fn = LatentLabelNLL(
    measurement={
        "spec": OutlierMixtureMeasurement(GaussianMeasurement(1, learn_bias=False), low=-4.0, high=4.0),
        "phot": GaussianMeasurement(1),  # free bias and scatter
    },
    selection={"spec": LogisticSelection(1), "phot": ConstantSelection(0.5)},
)
net = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 2))
opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=3e-3)
for epoch in range(5):
    for idx in torch.randperm(n).split(256):
        out = net(x[idx])
        mean, std = out[:, 0], nn.functional.softplus(out[:, 1]) + 1e-3
        batch_obs = {k: v[idx] for k, v in obs.items()}
        batch_sig = {k: v[idx] for k, v in sig.items()}
        nodes = loss_fn.adaptive_nodes(mean, std, batch_obs, noise_std=batch_sig, order=12)
        loss = loss_fn(nodes, batch_obs, noise_std=batch_sig)
        opt.zero_grad()
        loss.backward()
        opt.step()
print(float(loss_fn.measurement["phot"].bias.detach()[0]))
```

---

## When to use which

| Situation | Use |
|:--|:--|
| One source, Gaussian label noise, no selection | [`NoiseAwareDensityLoss`](../losses/advanced.md) or a plain NLL |
| Several sources measuring one Gaussian latent vector, linearised observation maps, known covariances | [`MarginalizedMultiSourceGaussianNLLLoss`](../losses/multisource.md) |
| Same, with outlier blocks | `RobustMultiSourceGaussianNLLLoss` ([Multi-source Gaussian](../losses/multisource.md)) |
| Labels from several sources with unknown biases, scatter, failures, and **selection that may depend on $y$**, plus unlabelled objects | `LatentLabelNLL` (this page) |
| Labels are precise, features are noisy, a decoder $y \to x$ is learnable | [Forward generative inversion](algorithms/forward_inversion.md) |
| A cheap physics model exists and its parameters must keep their meaning | `OrthogonalResidualForward`, alone or via `ForwardModelMeasurement` |
| Unlabelled data used only for consistency or pseudo-labels | [Semi-supervised regression](semi_supervised.md) |

```mermaid
flowchart TD
    A[Labels from more than one source?] -->|no| B[Selection depends on y?]
    A -->|yes| C[Is one source an anchor?]
    B -->|no| D[NoiseAwareDensityLoss or NLL]
    B -->|yes| E[LatentLabelNLL with a known or logistic selection head]
    C -->|no| F[Fix a reference source or add anchors: the latent scale is otherwise unidentified]
    C -->|yes| G[LatentLabelNLL; evaluate with leave_one_source_out]
```

---

## Prior work (2023–2026) and what is new here

Read depth: **A** = method and identifiability sections read; **B** = abstract and method summary; **C** = abstract only.

* **Selection models and MNAR.** The likelihood is the classical selection model (Heckman 1979; Little & Rubin 2019). Deep MNAR models identify the missingness mechanism under extra assumptions (no self-censoring given latents, Xie et al. 2026, **A**), and semi-supervised learning with informative labels was framed as MNAR by Sportisse et al. (2023, **C**). These treat one source; none combines per-source measurement heads, catastrophic failures and per-source selection around one latent label.
* **Orthogonal discrepancies.** Keeping a learned discrepancy orthogonal to a physics model is established: orthogonal Gaussian processes (Plumlee 2017), weight-space orthogonal GPs orthogonal to the parameter gradient at the best fit (Kuppa et al. 2026, **B**), orthogonal discrepancy kernels for linear-in-parameter dictionaries (Manna et al. 2026, **B**), orthogonal-by-construction neural augmentation of linear-in-parameter models (Györök et al. 2025, **A**), per-segment sensitivity-orthogonal residuals for vehicle state estimation (Ji et al. 2026, **B**), and gradient-free decompositions (Li & Xiong 2026, **B**). Amortised calibration with neural processes regularises the discrepancy without orthogonality (APIC, Venkataramanan et al. 2026, **B**).
* **Multi-source labels in practice.** Photometric-redshift work combines spectroscopic and photometric labels by pooled training and transfer (Soriano et al. 2026, **B**) without a selection or measurement model.

**What is new here** (research novelty, to be tested on real data): (1) one marginal likelihood that combines per-source measurement heads (bias, scale, scatter, catastrophic failure) with per-source, possibly $y$-dependent, selection heads, trained amortised over objects with unlabelled parent rows; (2) an orthogonal residual that is per object (each row has its own $\theta$), in the noise (Fisher) metric, for any differentiable nonlinear simulator, and amortised by a neural network rather than a GP over one calibration parameter; (3) the reduction of the Jacobian-parallel discrepancy to a label-space source bias, so the same anchors identify both. **Library currency** (implementing published ideas): selection-model likelihood, Gauss–Hermite and adaptive quadrature, orthogonal projection of a discrepancy.

---

## References

| # | Reference | Used for |
|:-:|:----------|:---------|
| 1 | Heckman, J. J. (1979). Sample selection bias as a specification error. *Econometrica*, 47(1), 153–161. | Selection model |
| 2 | Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592. | Ignorability (MAR) |
| 3 | Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data* (3rd ed.). Wiley. | MNAR selection models and their identification |
| 4 | Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *JRSS B*, 39(1), 1–38. | EM and the Fisher identity |
| 5 | Dawid, A. P., & Skene, A. M. (1979). Maximum likelihood estimation of observer error-rates using the EM algorithm. *Applied Statistics*, 28(1), 20–28. | Per-source measurement models around a latent truth |
| 6 | Liu, Q., & Pierce, D. A. (1994). A note on Gauss–Hermite quadrature. *Biometrika*, 81(3), 624–629. | Adaptive quadrature |
| 7 | Kennedy, M. C., & O'Hagan, A. (2001). Bayesian calibration of computer models. *JRSS B*, 63(3), 425–464. | Model discrepancy |
| 8 | Plumlee, M. (2017). Bayesian calibration with nonidentifiable discrepancy. *JASA*, 112(519), 1101–1113. | Orthogonal discrepancy |
| 9 | Györök, B. M., Schoukens, M., Péni, T., & Tóth, R. (2025). Orthogonal-by-construction augmentation of physics-based input-output models. arXiv:2511.01321. | Orthogonal neural augmentation |
| 10 | Kuppa, M., Sargsyan, K., Panesi, M., & Najm, H. N. (2026). Model error embedding with orthogonal Gaussian processes. arXiv:2602.17923. | Gradient-orthogonal discrepancy |
| 11 | Manna, S., Rogers, T. J., & Bull, L. (2026). Orthogonal discrepancy kernels for learning with partial physics. arXiv:2606.21199. | Orthogonal kernels |
| 12 | Ji, K., Won, D., & Han, K. (2026). Sensitivity-orthogonal residual learning for adaptive sideslip and cornering stiffness estimation. arXiv:2610.27586. | Per-segment sensitivity-orthogonal residuals |
| 13 | Li, J., & Xiong, S. (2026). Bayesian calibration of computer experiments and extrapolation. arXiv:2611.29567. | Discrepancy decompositions |
| 14 | Venkataramanan, A., Vemuri, S. K., & Denzler, J. (2026). APIC: Amortized physics-informed calibration using neural processes. arXiv:2606.03355. | Amortised calibration |
| 15 | Xie, H., Xue, F., & Wang, X. (2026). Identifiable deep latent variable models for MNAR data. arXiv:2603.24771. | MNAR identification |
| 16 | Sportisse, A., Schmutz, H., Humbert, O., Bouveyron, C., & Mattei, P.-A. (2023). Are labels informative in semi-supervised learning? Estimating and leveraging the missing-data mechanism. *ICML*. | Labels as MNAR |
| 17 | Soriano, J., et al. (2026). Improving generalization and uncertainty quantification of photometric redshift models. arXiv:2601.17222. | Multi-source labels without a selection model |
