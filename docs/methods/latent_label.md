# Latent-Label Regression with Measurement and Selection Heads

[`torchregress.experimental.latent`][torchregress.experimental.latent] trains a predictive $p(y \mid x)$ when the true label $y$ is never seen directly. Each **label source** (a survey, an annotator, a lab assay, a pipeline) reports $y$ through its own **measurement process** (noise, bias, scale, catastrophic failures) and chooses *which* objects to label through its own **selection process**, which may depend on $y$ itself. Objects of the parent sample that no source labelled still enter the likelihood. A cheap differentiable physics model can act as one more source, with a learned residual kept orthogonal to its Jacobian so that its parameters keep their meaning. Evaluation holds out one source at a time.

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
* **EM without an E step.** The integral is a weighted sum over nodes, so its gradient is exact for those nodes; by Fisher's identity it equals the posterior-weighted gradient that (stochastic) EM would use (Dempster et al. 1977). [`LatentLabelNLL.posterior`](../api/experimental.md) returns those weights, the denoised label (posterior mean and standard deviation) and per-source outlier probabilities.

### Measurement heads

| Head | Model of what source $s$ reports | Typical use |
|:--|:--|:--|
| `GaussianMeasurement` | $\tilde y = a_s y + b_s(+b_s(c)) + \varepsilon$, $\varepsilon \sim \mathcal N(0, \sigma_i^2 + \tau_s^2)$ | Reported errors $\sigma_i$, unknown offset $b_s$, slope $a_s$, extra scatter $\tau_s$ |
| `StudentTMeasurement` | Same location and scale, Student-$t$ errors | Heavy-tailed but informative errors |
| `OutlierMixtureMeasurement` | $(1-\eta_s)\,p_\text{base} + \eta_s\,p_\text{out}(\tilde y)$, $\eta_s$ optionally a function of context | Catastrophic failures (wrong redshift, failed fit) |
| `ForwardModelMeasurement` | $x_\text{obs} \sim \mathcal N(m(y, c), \sigma^2 + \tau^2)$ | A spectrum or image seen through a forward model |
| `ReportedMeasurement` | the source reports a distribution (PDF, samples, quantiles, mixture) for $y$; see below | Photometric-redshift PDFs, MCMC chains, ensemble or quantile forecasts |

### Selection heads

| Head | $\pi_s$ | Missingness |
|:--|:--|:--|
| `ConstantSelection` | constant | MCAR |
| `LogisticSelection(depends_on_latent=False)` | $\sigma(g(c))$ | MAR given the selection context $c$: ignorable for $p(y\mid x)$ (Rubin 1976) |
| `LogisticSelection` | $\sigma(\alpha + \beta^\top y + g(c))$ | MNAR, identified by the logistic form and the parent sample |
| `KnownSelection` | given function of $(y, c)$ | MNAR with an anchored (externally known) completeness |

---

## Noisy and distributional labels

A **noisy label** is a point value with an error: give it as an observation tensor with `noise_std` (Gaussian or Student-$t$ head), with an outlier mixture for catastrophic failures. Masked entries may hold `nan` in both the label and its error. Errors at observed entries must be finite and positive (checked).

A **distributional label** is a source that reports a whole distribution for $y$: a PDF on a grid, posterior samples, a few quantiles or a mixture. Every format becomes a Gaussian mixture `ReportedDistribution` (weights, means, standard deviations per row):

| Constructor | Input | Conversion |
|:--|:--|:--|
| `report_from_gaussian` | mean, std | one component |
| `report_from_mixture` | weights, means, stds | as given |
| `report_from_grid` | bin centres, density | one component per bin, width $0.7\times$ bin (ripple $10^{-4}$); empty bins pruned |
| `report_from_samples` | samples (`nan` padded) | Gaussian kernels (Silverman bandwidth); more than 128 samples are pooled into equal-count blocks that keep each block's mean and variance |
| `report_from_quantiles` | levels, values | uniform mass between quantiles, moment matched |

A reported posterior is not a likelihood: it is the source's likelihood times the **interim prior** the source used. Multiplying reported PDFs, or stacking them, counts that prior again (Hogg, Myers & Bovy 2010; Malz 2021; Malz & Hogg 2022). `ReportedMeasurement` therefore uses

$$
p_s(\text{report} \mid y) \propto \frac{q_s(a_s y + b_s)}{\pi_s^\text{int}(a_s y + b_s)} \;\text{convolved with}\; \mathcal N(0, \tau_s^2),
$$

with the division exact per component when the interim prior is Gaussian (`interim_prior=(mean, std)`, `divide_gaussian_prior`; a component must be narrower than the prior) and by subtraction of a log-density when it is a callable. The report then carries its own width, the bias $b_s$, slope $a_s$ and extra width $\tau_s$ are learned exactly as for point labels, and a report that is **too narrow** shows up as $\tau_s > 0$. A report with an aliased secondary peak keeps it: the likelihood is the whole mixture, so a mode that the anchor contradicts is down-weighted per row.

!!! note "Two different meanings of \"distributional label\""
    Here the *label* is uncertain (a distribution about one true value). When the true response of an object is itself a distribution (a size distribution, a spectrum of ages), the target is distribution-valued; that is distributional regression of a different kind (for example Wasserstein or Kantorovich regression, Kim & Zhu 2026) and is not handled here.

---

## Distribution measurements

Two kinds, for two purposes:

**Proper scores of a source's labels** (`label_scores`): the predictive pushed through a source's head, scored on that source's labels; use it on a held-out source. It returns per-row log score (exact, the marginal likelihood of the label or report), PIT, CRPS (closed form for Gaussian mixtures, Grimit et al. 2006) and the standardised residual $z$. With a Gaussian predictive and a head that is affine in $y$, PIT, CRPS and $z$ use the exact Gaussian predicted label $\mathcal N(a m + b, a^2 s^2 + \tau^2 + \sigma^2)$; otherwise a 64-node rule on the predictive.

!!! warning "For reported distributions, trust the log score"
    A report is not a number, so PIT, CRPS and $z$ score the report's mean against a Gaussian with the report's moment-matched width. Two moments are right under a correct model, the shape need not be: in the example below, aliased (bimodal) reports give a PIT Kolmogorov–Smirnov statistic of about 0.1 even in sample. Compare models on the exact log score; use $z$ only as a check of the width.

**Descriptive distances between two distributions per row** (`distribution_distances`, both arguments `ReportedDistribution`): Wasserstein-1 and -2 (through the quantile functions), Hellinger, KL both ways, energy distance (closed form for Gaussian mixtures), and differences in mean, standard deviation, skewness and excess kurtosis. Use them against a known truth (simulations) or to compare two sources' reports for the same objects; they are not proper scores of a label.

Moments: `mixture_moments` (mean, variance, skewness, excess kurtosis of a mixture), `node_moments` (of the predictive or the posterior from its nodes) and `stacked_moments` (moments of the stacked distribution $n(y) = \frac1N\sum_i p_i(y)$ over rows, for nodes or reports). A stacked population built from reported posteriors inherits their interim prior; stack the model's posterior (`LatentLabelNLL.posterior(...).nodes`) or the predictive instead.

---

## What is and is not identified

!!! danger "Read before trusting a fit"
    * **Gauge.** If every source has a free bias or slope, the likelihood is exactly invariant to $y \to y + c$ with $b_s \to b_s - c$ for all $s$ (tested). At least one source must be an **anchor** (no free bias or slope); `LatentLabelNLL` refuses otherwise unless `require_anchor=False`. Holding the anchor out in leave-one-source-out evaluation moves the latent scale onto another source, and the held-out anchor then shows that source's bias.
    * **$y$-dependent selection** is not identified non-parametrically from one source (Little & Rubin 2019, ch. 15; Xie et al. 2026 need extra conditional-independence assumptions). It is identified here by one of: a parametric (logistic-in-$y$) selection head, a known selection function, or a second source with ignorable selection that overlaps it. A flexible `LogisticSelection(hidden=...)` with $y$ as input and no such anchor is a modelling choice, not an estimate.
    * **Outlier rates** trade off against the predictive's tails; they are identified by the outlier density being broad and by repeated labels of the same object from several sources.
    * **Physics residual parallel to the Jacobian** is a label offset in disguise (next section).

---

## Physics-anchored residual

[`OrthogonalResidualForward`](../api/experimental.md) wraps any differentiable cheap model $g(\theta, c)$ (an emulator, a simplified simulator) with a learned residual $r_\psi$:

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

The predictive is passed as weighted nodes ([`LatentNodes`](../api/experimental.md)): Gauss–Hermite for Gaussian heads, per-component rules for mixtures (`mixture_nodes`), bins for binned heads (`grid_nodes`, exact for the discretised model) and reparametrised samples for flows (`sample_nodes`).

!!! tip "Use `adaptive_nodes` when a source is much more precise than the predictive"
    Prior-centred nodes miss a measurement factor narrower than their spacing (error of 0.1 nats or more once $\sigma/s < 10^{-2}$ at order 12). `LatentLabelNLL.adaptive_nodes` adds narrow rules centred on Gaussian guesses of the posterior (**foci**) and splits the integral between the rules with a flat-topped partition of unity (`focused_nodes`), in the spirit of adaptive Gauss–Hermite quadrature (Liu & Pierce 1994). Three refinements make it exact in the hard cases:

    * **Failure patterns.** With outlier-mixture sources the integrand is a sum over which sources failed; each pattern ($2^S$, up to `max_branch_sources=4`) gets its own foci (the guess that combines only the sources that did not fail), so two precise labels that disagree are integrated exactly. Patterns where an unlabelled source "failed" are skipped.
    * **Stick-breaking partition.** Foci are ordered narrowest first and each takes the share $w_k \prod_{j<k}(1-w_j)$ of its flat-topped window, so overlapping foci never double count.
    * **Report pieces.** A reported distribution is a sum over its components, so its integral splits exactly into pieces: the `report_components` heaviest modes (default 2, found by cutting the mixture at density minima) and one piece for the rest. Each combination of pieces gets one focus centred on it. Without the split, a focus centred on one peak claimed a second peak inside its window that its nodes could not reach; aliased grid PDFs then lost 0.1 to 0.4 nats per row at order 12 and the fitted extra width of that source came out 60 % too large. A report with more modes than `report_components + 1` keeps several in the last piece.

    Measured errors (order 12): about $10^{-8}$ nats for Gaussian sources with $\sigma/s$ from 1 to $10^{-5}$, for two disagreeing precise outlier-prone sources, for narrow bimodal and trimodal mixture reports, and $4\times10^{-9}$ for aliased grid PDFs against a fine-grid integral.

---

## Example

The synthetic problem in [`examples/latent_label_selection.py`](https://github.com/astroai/torchregress/blob/main/examples/latent_label_selection.py) has an anchor source `spec` (precise, 5 % catastrophic failures, preferentially labels low-$y$ objects) and a source `phot` (random 60 %, bias $+0.4$, extra scatter $0.15$). On 4,000 objects (100 epochs, one seed), the RMSE of the predictive mean against the true $\mathbb E[y \mid x]$ over the parent sample was 0.19 for a Gaussian NLL on `spec` labels, 0.23 on pooled labels and 0.027 for the latent-label fit, which recovered the `phot` bias (0.39) and scatter (0.146), the outlier rate (0.049) and the sign of the selection slope ($-2.1$ for a true $-2.5$; $-2.4$ after 150 epochs).

```python
import math

import torch
from torch import nn

from torchregress.experimental.latent import (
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

### Noisy and distributional labels

[`examples/latent_label_distributional.py`](https://github.com/astroai/torchregress/blob/main/examples/latent_label_distributional.py) has 3,000 objects with $y \mid x \sim \mathcal N(\sin 1.5x + 0.5x,\ 0.25^2)$ and three sources: `spec` (anchor, $\sigma = 0.01$, 3 % failures, about 15 % of objects chosen by $\operatorname{logit}\pi = -1.5 - 1.5y$); `pdf` (grid PDFs for 70 %, aliased with probability 0.2 at $+1.0$, bias $+0.2$, true noise 0.15 but claimed 0.10, interim prior $\mathcal N(0.3, 1.2^2)$ multiplied in); `mcmc` (64 posterior samples for 40 %, noise 0.3, flat prior). Same Gaussian MLP, 40 epochs, seed 0, scored against the true conditional:

| Fit | RMSE of mean | $W_1$ | Hellinger | KL(true‖pred) | log score of true $y$ | std ratio |
|:--|--:|--:|--:|--:|--:|--:|
| Gaussian NLL on `spec` | 0.112 | 0.224 | 0.334 | 0.348 | 0.378 | 2.15 |
| Pooled report means, widths in quadrature | 0.049 | 0.113 | 0.221 | 0.239 | 0.255 | 1.58 |
| Latent, interim prior ignored | 0.045 | 0.043 | 0.067 | 0.019 | 0.036 | 1.07 |
| **Latent** | **0.041** | **0.038** | **0.063** | **0.017** | **0.036** | 1.08 |
| Latent without `pdf` | 0.080 | 0.078 | 0.122 | 0.061 | 0.072 | 1.11 |

The latent fit recovers the `pdf` bias (0.201 for 0.200), its missing width (0.109 for 0.110) and the `spec` failure rate (0.030 for 0.030); the posterior mean of each object's label is within 0.154 (RMS) of the truth, against 0.25 for the predictive alone. The naive fits are too wide because failures and aliases inflate the scatter they see. In this setting, ignoring the interim prior costs little, because the prior is broad (1.2 against a likelihood width of 0.1); it matters when the prior is comparable to the likelihood. Over seeds 0 to 2 the latent RMSE was 0.041 to 0.053 against 0.049 to 0.120 for the pooled fit, and KL 0.015 to 0.024 against 0.16 to 0.24; the `pdf` bias came out 0.198 to 0.206 and its missing width 0.101 to 0.109. Not perfect: the PIT Kolmogorov–Smirnov statistic of the true $y$ is 0.047 to 0.072 (0.025 is the 5 % level for 3,000 objects), mostly from an offset of the population mean of 0.03 to 0.04 in either direction. That is the precision of a latent scale anchored by about 450 labels chosen by $y$ with a selection slope fitted at the same time; more anchor labels or a known selection function shrink it. Held out, `pdf` reports score 0.626 nats against 0.597 in sample (calibrated bias 0.198).

---

## When to use which

| Situation | Use |
|:--|:--|
| One source, Gaussian label noise, no selection | [`convolve`](../losses/noise_aware_density.md) the predictive with the label noise, or a plain NLL |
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
    B -->|no| D[convolve with the label noise, or NLL]
    B -->|yes| E[LatentLabelNLL with a known or logistic selection head]
    C -->|no| F[Fix a reference source or add anchors: the latent scale is otherwise unidentified]
    C -->|yes| G[LatentLabelNLL; evaluate with leave_one_source_out]
```

---

## Prior work (2023–2026) and what is new here

Read depth: **A** = method and identifiability sections read; **B** = abstract and method summary; **C** = abstract only.

* **Selection models and MNAR.** The likelihood is the classical selection model (Heckman 1979; Little & Rubin 2019). Deep MNAR models identify the missingness mechanism under extra assumptions (no self-censoring given latents, Xie et al. 2026, **A**), and semi-supervised learning with informative labels was framed as MNAR by Sportisse et al. (2023, **C**). These treat one source; none combines per-source measurement heads, catastrophic failures and per-source selection around one latent label.
* **Orthogonal discrepancies.** Keeping a learned discrepancy orthogonal to a physics model is established: orthogonal Gaussian processes (Plumlee 2017), weight-space orthogonal GPs orthogonal to the parameter gradient at the best fit (Kuppa et al. 2026, **B**), orthogonal discrepancy kernels for linear-in-parameter dictionaries (Manna et al. 2026, **B**), orthogonal-by-construction neural augmentation of linear-in-parameter models (Györök et al. 2025, **A**), per-segment sensitivity-orthogonal residuals for vehicle state estimation (Ji et al. 2026, **B**), and gradient-free decompositions (Li & Xiong 2026, **B**). Amortised calibration with neural processes regularises the discrepancy without orthogonality (APIC, Venkataramanan et al. 2026, **B**).
* **Distributional labels.** Using reported posteriors as data requires dividing out the interim prior, established for hierarchical inference from catalogue posteriors (Hogg, Myers & Bovy 2010) and for redshift distributions from photometric-redshift PDFs, where stacking the PDFs is shown to be inconsistent (Malz 2021; Malz & Hogg 2022, **A**). Label uncertainty as a distribution over the label also appears in implicit posterior models for weak labels (Rolf et al. 2022, **C**). Kantorovich regression (Kim & Zhu 2026, **C**) concerns distribution-valued *responses*, a different problem. None of these combines reported distributions with per-source bias, extra width, failures and selection in one amortised likelihood.
* **Multi-source labels in practice.** Photometric-redshift work combines spectroscopic and photometric labels by pooled training and transfer (Soriano et al. 2026, **B**) without a selection or measurement model.

**What is new here** (research novelty, to be tested on real data): (1) one marginal likelihood that combines per-source measurement heads (bias, scale, scatter, catastrophic failure) with per-source, possibly $y$-dependent, selection heads, trained amortised over objects with unlabelled parent rows; (2) an orthogonal residual that is per object (each row has its own $\theta$), in the noise (Fisher) metric, for any differentiable nonlinear simulator, and amortised by a neural network rather than a GP over one calibration parameter; (3) the reduction of the Jacobian-parallel discrepancy to a label-space source bias, so the same anchors identify both; (4) reported distributions (grid PDFs, samples, quantiles, mixtures) as one more measurement head, with the interim prior divided out exactly per component and the report's own bias and missing width learned against the anchor. **Library currency** (implementing published ideas): selection-model likelihood, Gauss–Hermite and adaptive quadrature, orthogonal projection of a discrepancy, interim-prior division, closed-form mixture CRPS and distances.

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
| 18 | Hogg, D. W., Myers, A. D., & Bovy, J. (2010). Inferring the eccentricity distribution. *ApJ*, 725(2), 2166–2175. | Dividing out interim priors |
| 19 | Malz, A. I. (2021). How not to obtain the redshift distribution from probabilistic redshift estimates. *Phys. Rev. D*, 103, 083502. arXiv:2101.04675. | Why stacked reported posteriors are biased |
| 20 | Malz, A. I., & Hogg, D. W. (2022). How to obtain the redshift distribution from probabilistic redshift estimates. *ApJ*, 928, 127. arXiv:2007.12178. | Interim priors of reported PDFs |
| 21 | Rolf, E., Malkin, N., Graikos, A., Jojic, A., Robinson, C., & Jojic, N. (2022). Resolving label uncertainty with implicit posterior models. *UAI*. | Distributions over labels |
| 22 | Kim, K., & Zhu, C. (2026). Kantorovich regression analysis of random distributions with mixed predictors. arXiv:2603.08511. | Distribution-valued responses (not covered) |
| 23 | Grimit, E. P., Gneiting, T., Berrocal, V. J., & Johnson, N. A. (2006). The continuous ranked probability score for circular variables and its application to mesoscale forecast ensemble verification. *QJRMS*, 132, 2925–2942. | Closed-form CRPS of Gaussian mixtures |
| 24 | Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378. | Proper scores |
