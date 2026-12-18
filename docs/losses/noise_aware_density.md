# Noise-Aware Conditional Densities and Binned CDF Heads

> ← [Noisy Labels](noisy_labels.md) | [Normalizing Flows](nflows.md) →

Standard density losses fit the observed label directly:

$$
\mathcal{L}_{\text{clean}} = -\log p_\theta(\tilde y \mid x).
$$

When $\tilde y$ is a noisy measurement of a latent target $y$, that objective
fits the **convolution** of the physical conditional density with the
measurement-error distribution, not the physical density itself.  At faint
magnitudes, high redshift, or with catalogue cross-matches, this can make a
correct density head look over-confident or biased.  The same distinction
matters for sparse labels: no density model can recover unsupported target
regions without a measurement model, a sampling model, or transferable
representation structure.

## Measurement model

Let $\tilde y$ be the recorded label, $y$ the true target, and $\sigma$ the
reported measurement standard deviation.  Assume

$$
\tilde y \mid y \sim \mathcal{N}(y, \sigma^2).
$$

The noise-aware likelihood is the marginal

$$
p_\theta(\tilde y \mid x, \sigma)
= \int p_\theta(y \mid x)\,\mathcal{N}(\tilde y; y, \sigma^2)\,dy,
\qquad
\mathcal{L}_{\text{noise}} = -\log p_\theta(\tilde y \mid x, \sigma).
$$

`convolve(pred, noise)` is this marginal for any predictive `pred`, so the
network still outputs $p_\theta(y \mid x)$ and only the score changes. For a
Gaussian mixture (an MDN head) the convolution is exact: every component
covariance gains $\sigma^2$. For a flow or any other density of one target the
integral uses Gauss–Hermite quadrature,

$$
p(\tilde y \mid x,\sigma)
\approx \frac{1}{\sqrt{\pi}}\sum_{k=1}^{K} w_k\,
p_\theta\!\left(\tilde y + \sqrt{2}\sigma t_k \mid x\right),
$$

where $(t_k, w_k)$ are the Hermite nodes and weights (`n_points=32` by
default).  Other cases, such as a flow over several targets, average over
noise draws (`convolve(pred, noise, n_samples=...)`).  A grossly wrong label
(not merely a noisy measurement) is a mixture with a wide component,

$$
p(\tilde y \mid x) = (1-\epsilon)p_{\text{clean}}(\tilde y \mid x)
+ \epsilon\,p_{\text{bad}}(\tilde y),
$$

with $p_{\text{bad}}$ a wide Student-t density.  Keep $\epsilon$ small unless
the contaminating process is known.

!!! warning "Identifiability"
    Without reliable $\sigma$ metadata, repeated measurements, or structural
    assumptions, the clean conditional density and the label-noise distribution
    are not separately identifiable.  `convolve` uses the supplied $\sigma$; it
    does not estimate it from the residuals.

```python
import torch
from torch.distributions import Independent, Normal, StudentT

from torchregress.distributions import convolve, mixture
from torchregress.losses import NormalizingFlowLoss, create_flow_model
from torchregress.metrics import nll

flow = create_flow_model(n_features=1, context_dim=64, flow_type="nsf",
                         n_transforms=3, hidden_features=[64, 64], bound=8.0)
head = NormalizingFlowLoss(flow=flow)

context = torch.randn(32, 64)            # the network output for a batch
y_observed = torch.randn(32, 1)          # recorded labels
sigma = torch.full((32, 1), 0.1)         # their measurement errors

clean = head.distribution(context)       # p(y | x): what the network learns
noise = Independent(Normal(torch.zeros_like(sigma), sigma), 1)
loss = nll(convolve(clean, noise), y_observed)

# 1% grossly wrong labels: mix in a wide Student-t
bad = Independent(StudentT(3.0, torch.zeros_like(y_observed), 2.0), 1)
contaminated = mixture([convolve(clean, noise), bad], logits=torch.tensor([0.99, 0.01]).log())
loss = nll(contaminated, y_observed)
```

For an MDN the same call is exact and returns another mixture:

```python
from torchregress.losses import MixtureDensityLoss

mdn = MixtureDensityLoss(n_components=5, n_features=1)
mdn_output = torch.randn(32, mdn.expected_output_size)
loss = nll(convolve(mdn.distribution(mdn_output), noise), y_observed)
```

Rows without a label go through `nll(..., mask=row_mask)`; give their missing
errors any positive placeholder.  A zero $\sigma$ is the clean limit: build that
`Normal` with `validate_args=False`.

## Binned histogram / ordinal CDF head

`BinnedDensityLoss` is the corresponding smoothed categorical head.  The model
outputs $K$ logits over fixed bin edges.  A hard label is a one-hot target; with
$\sigma$ the target is replaced by its Gaussian bin masses

$$
q_i^{(k)} = \Phi\!\left(\frac{e_{k+1}-\tilde y_i}{\sigma_i}\right)
- \Phi\!\left(\frac{e_k-\tilde y_i}{\sigma_i}\right),
$$

and the loss is the cross-entropy $-\sum_k q_i^{(k)}\log \mathrm{softmax}(z_i)_k$.
The Gaussian bin masses are normalized over the finite bin range. This is
soft-target cross-entropy, **not** the measurement marginal likelihood above:
putting the label kernel inside an expected log score differs from taking the
log of the convolved density. It does not establish latent-density recovery.
The CDF interpolates linearly within each bin, matching uniform intra-bin
sampling. Bin probabilities stay on the target device and preserve floating
point precision at bin boundaries; floating-point tensor edges retain their
supplied precision, and samples follow the logits' dtype and device.
Nonfinite targets must be explicitly masked through the loss; they are not
silently assigned to an edge bin. This is a deliberately strong
baseline for **low-label, scalar** problems: it has no Jacobian, no mode
collapse, and is much cheaper than a flow.  It is not a replacement for a flow
on genuinely multi-dimensional or highly structured targets.

```python
from torchregress.losses import BinnedDensityLoss

head = BinnedDensityLoss(bin_edges=torch.linspace(-3, 3, 33))
logits = torch.randn(32, head.n_bins)    # the network output: one logit per bin
loss = head(logits, y_observed, sigma=sigma)
cdf = head.cdf(logits, torch.zeros(32))  # one query per row
```

## Joint multi-target binned CDF

`BinnedDensityLoss` is scalar-only.  `JointBinnedDensityLoss` extends the same
idea to a **joint** histogram over $D$ low-dimensional targets: with per-target
edges $e_{d,k}$ and joint logits $z_i$ of size $\prod_d K_d$,

$$
q_i(\mathbf k)=\prod_{d=1}^{D}
\left[\Phi\!\left(\frac{e_{d,k_d+1}-\tilde y_{i,d}}{\sigma_{i,d}}\right)
-\Phi\!\left(\frac{e_{d,k_d}-\tilde y_{i,d}}{\sigma_{i,d}}\right)\right],
\qquad
\mathcal L=-\sum_i\sum_{\mathbf k}q_i(\mathbf k)\log\mathrm{softmax}(z_i)_{\mathbf k}.
$$

The density is uniform within each joint cell, so the reported log density is
$\log\mathrm{softmax}(z_i)_{\mathbf k}-\sum_d\log(e_{d,k_d+1}-e_{d,k_d})$.
This is a genuine joint histogram, not a product of independent scalar heads.
The cost is $\prod_d K_d$, so the class is intentionally limited to low
dimensions and rejects outputs above `max_joint_bins` (default 4096).

```python
from torchregress.losses import JointBinnedDensityLoss

head = JointBinnedDensityLoss(
    [torch.linspace(-3, 3, 25), torch.linspace(-3, 3, 25)],
    max_joint_bins=4096,
)
joint_logits = torch.randn(32, head.joint_bins)      # [B, 24 * 24]
y_pairs = torch.randn(32, 2)
loss = head(joint_logits, y_pairs, sigma=0.1)
logp = head.log_prob(joint_logits, y_pairs)          # [B] log density
cdf = head.cdf(joint_logits, y_pairs)                # [B] joint CDF
```

!!! warning
    The joint histogram grows exponentially with target dimension.  For $D>3$
    use a flow, a conditional-binned decomposition, or a copula; do not raise
    `max_joint_bins` without checking memory and data support.  As with the
    scalar binned head, the Gaussian soft target is not a deconvolved
    measurement likelihood.

## Choosing an objective

| Problem | Recommended |
|:--|:--|
| Noisy labels, known $\sigma$ | `nll(convolve(head.distribution(out), noise), y)` on an NSF or MDN head |
| Scalar target, very few labels | `BinnedDensityLoss`, or `convolve` on a small MDN |
| Multimodal, multi-target | NSF flow / MDN; `convolve` if $\sigma$ is known |
| Gross label contamination | `mixture` with a wide Student-t component, or a robust task loss |
| Population density for inference | Do **not** apply target-density reweighting; use sampling-selection corrections instead |
| Tail-balanced prediction | Use LDS / tempered weighting and report the changed calibration separately |

## Calibration and reporting

Report NLL, CRPS, PIT, interval coverage, and rare-target slices separately.
Noise-aware training changes the likelihood scale: NLL on noisy labels is not
directly comparable to NLL against clean labels.  Evaluate both on a clean,
representative held-out set when one exists, and state the measurement model
used to construct the labels.
