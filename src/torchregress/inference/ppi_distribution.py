r"""Prediction-powered inference for population distributions of a scalar label.

The estimand is a vector of population functionals :math:`\theta = \mathbb E_T[h(Y)]`
over a *target* population :math:`T` with analysis weights, for a feature map
:math:`h` (histogram masses, CDF values, spline coefficients, a mean, any
kernel integral; see :mod:`torchregress.utils.bases`).  A model gives each target row
a predictive distribution :math:`q(y \mid x)`; :math:`m(x) = \mathbb E_q[h(Y) \mid x]`
is the per-row prediction: ``mass @ h(grid)`` for predictive masses ``[N, G]`` on a grid, or
the average of ``h`` over draws.  A small *gold* sample has true labels.  The estimating
equation is :math:`\psi(\theta; y) = h(y) - \theta`, solved
with :class:`~torchregress.inference.EstimatingEquationPPI`:

.. math::

    \hat\theta = \Lambda\,\bar m_T + \overline{\,b\,[h(Y) - \Lambda m(X)]\,}_{\mathcal G},

with Hájek weights :math:`b` on the gold rows, block resampling and a diagonal
:math:`\Lambda` (``lam="auto_diag"``: coordinate-wise PPI++).

The gold weights :math:`b` carry the sampling design:

* **Probability sample of the target** (a labelled subsample drawn with known
  inclusion probabilities :math:`\pi_i`): :math:`b_i = a_i / \pi_i`.  This is the
  generalised-regression (GREG / model-assisted) estimator of survey sampling
  (Särndal, Swensson & Wretman 1992), with the prediction as auxiliary variable.
* **Covariate shift** (gold drawn from a different population, :math:`p_G(y \mid x) =
  p_T(y \mid x)`): :math:`b_i = a_i\,r(x_i)` with :math:`r = p_T / p_G`, giving the
  augmented inverse-probability-weighted (doubly robust) estimator: it is consistent
  if either :math:`r` or the prediction is correct (Robins, Rotnitzky & Zhao 1994).
  :func:`cross_fit_density_ratio` estimates :math:`r` out of fold.

For a partition-of-unity basis (histogram, linear hats) the features sum to one, so
the last coordinate is implied by the others and is dropped from the free
parameters; its estimate and covariance are restored in
:class:`DistributionEstimate`.  :meth:`DistributionEstimate.constrained` projects the
estimate onto the simplex or onto monotone CDFs as a point summary; the confidence
region comes from :meth:`DistributionPPI.region`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Union

import torch
from torch import Tensor

from ..test_time.density_ratio import DensityRatio
from .ppi_ee import EstimatingEquationPPI, Lam, PPIEstimate, PPIRegion
from .projections import project_monotone_cdf, project_simplex

_DTYPE = torch.float64


class _FeatureMap(Protocol):
    def evaluate(self, y: Tensor) -> Tensor: ...


Features = Union[_FeatureMap, Callable[[Tensor], Tensor]]


def _apply(features: Features, y: Tensor) -> Tensor:
    fn = features.evaluate if hasattr(features, "evaluate") else features
    out = fn(y)  # type: ignore[operator]
    out = torch.as_tensor(out)
    if out.dim() == y.dim():
        out = out.unsqueeze(-1)
    return out.to(_DTYPE)


# ---------------------------------------------------------------------------
# Density ratio
# ---------------------------------------------------------------------------


def cross_fit_density_ratio(
    x_gold: Tensor,
    x_target: Tensor,
    gold_folds: Tensor,
    target_folds: Tensor,
    *,
    target_weights: Tensor | None = None,
    gold_weights: Tensor | None = None,
    l2: float = 0.0,
) -> Tensor:
    r"""Out-of-fold density ratio :math:`r(x) = p_T(x) / p_G(x)` ``[n]`` at the gold rows.

    Each fold gets the ratio of a :class:`~torchregress.test_time.DensityRatio` fitted on the
    gold and target rows of the other folds: a logistic regression, so :math:`\log r` is linear
    in the features you pass. Use folds that share the block labels of the PPI step
    (:func:`block_folds`). Samples that a plane separates raise an error unless ``l2 > 0``.

    Examples:
        >>> import torch
        >>> from torchregress.inference import block_folds, cross_fit_density_ratio
        >>> _ = torch.manual_seed(0)
        >>> x_gold, x_tgt = torch.randn(200, 1), torch.randn(400, 1) + 0.5
        >>> r = cross_fit_density_ratio(
        ...     x_gold, x_tgt, block_folds(torch.arange(200), 2), block_folds(torch.arange(400), 2)
        ... )
        >>> r.shape, bool((r > 0).all())
        (torch.Size([200]), True)
    """
    xg = torch.as_tensor(x_gold, dtype=_DTYPE)
    xt = torch.as_tensor(x_target, dtype=_DTYPE, device=xg.device)
    fg, wg = _per_row(gold_folds, gold_weights, xg, "gold")
    ft, wt = _per_row(target_folds, target_weights, xt, "target")
    ratio = xg.new_empty(len(xg))
    for fold in torch.unique(fg):
        test, train_t = fg == fold, ft != fold
        model = DensityRatio(l2).fit(
            xg[~test], xt[train_t], source_weights=wg[~test], target_weights=wt[train_t]
        )
        ratio[test] = model(xg[test])
    return ratio


def _per_row(folds: Tensor, weights: Tensor | None, x: Tensor, name: str) -> tuple[Tensor, Tensor]:
    """Fold labels and weights, one per row of ``x``."""
    f = torch.as_tensor(folds, device=x.device).reshape(-1)
    w = torch.ones(len(x), dtype=_DTYPE, device=x.device)
    if weights is not None:
        w = torch.as_tensor(weights, dtype=_DTYPE, device=x.device).reshape(-1)
    if len(f) != len(x) or len(w) != len(x):
        raise ValueError(f"{name} needs one fold label and one weight per row")
    return f, w


# ---------------------------------------------------------------------------
# Distribution PPI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistributionEstimate:
    """PPI estimate of ``E_T[h(Y)]``.

    Attributes:
        theta: Estimate ``[Q]`` (with the implied last coordinate for sum-to-one bases).
        cov: Sandwich covariance ``[Q, Q]`` (singular along ``sum`` for sum-to-one bases).
        se: ``sqrt(diag(cov))``.
        variance_ratio: ``Var(PPI) / Var(gold only)`` per coordinate ``[Q]``.
        sum_to_one: Whether the last coordinate was implied.
        gold_support: Gold rows with a non-zero true feature, per coordinate ``[Q]``.
            Where it is small (an empty bin) the gold term carries no information
            and ``se`` can be near zero: the variance is then not trustworthy.
        ppi: The underlying :class:`PPIEstimate` over the free coordinates.

    Examples:
        >>> import torch
        >>> from torchregress.inference import DistributionPPI
        >>> from torchregress.utils import HistogramBasis
        >>> _ = torch.manual_seed(0)
        >>> y = torch.rand(300)
        >>> pred_lab = (y + 0.05 * torch.randn(300)).clamp(0, 1)
        >>> pred_unl = torch.rand(3000)
        >>> basis = HistogramBasis(torch.linspace(0, 1, 5))
        >>> ppi = DistributionPPI(basis, y, basis.evaluate(pred_lab), basis.evaluate(pred_unl))
        >>> est = ppi.fit()
        >>> type(est).__name__, est.sum_to_one
        ('DistributionEstimate', True)
    """

    theta: Tensor
    cov: Tensor
    se: Tensor
    variance_ratio: Tensor
    sum_to_one: bool
    gold_support: Tensor
    ppi: PPIEstimate

    def constrained(
        self,
        kind: Literal["simplex", "monotone"] = "simplex",
        *,
        metric: Literal["mahalanobis", "euclidean"] = "mahalanobis",
    ) -> Tensor:
        """Project ``theta`` onto the simplex (masses) or monotone CDFs, as a point summary.

        ``"mahalanobis"`` uses the (pseudo-)inverse of ``cov``, the generalised
        least-squares projection; it raises if ``cov`` is degenerate inside the
        feasible directions (for example an empty bin), where ``"euclidean"`` still works.
        """
        metric_m: Tensor | None = None
        if metric == "mahalanobis":
            q = self.theta.numel()
            if kind == "simplex" and self.sum_to_one:
                basis = _sum_zero_basis(q, self.cov.device)
                inner = basis.T @ self.cov @ basis
                evals = torch.linalg.eigvalsh(inner)
                if float(evals.min()) <= 1e-12 * float(evals.max().clamp_min(1e-300)):
                    raise ValueError(
                        "covariance is degenerate on the simplex; use metric='euclidean'"
                    )
                metric_m = basis @ torch.linalg.inv(inner) @ basis.T
            else:
                evals = torch.linalg.eigvalsh(self.cov)
                if float(evals.min()) <= 1e-12 * float(evals.max().clamp_min(1e-300)):
                    raise ValueError("covariance is singular; use metric='euclidean'")
                metric_m = torch.linalg.inv(self.cov)
        elif metric != "euclidean":
            raise ValueError("metric must be 'mahalanobis' or 'euclidean'")
        if kind == "simplex":
            return project_simplex(self.theta, metric_m)
        if kind == "monotone":
            return project_monotone_cdf(self.theta, metric_m)
        raise ValueError("kind must be 'simplex' or 'monotone'")


def _sum_zero_basis(q: int, device: torch.device) -> Tensor:
    """Orthonormal basis ``[Q, Q-1]`` of ``{v : sum(v) = 0}``."""
    a = torch.eye(q, q - 1, dtype=_DTYPE, device=device)
    a[-1, :] = -1.0
    return torch.linalg.qr(a).Q


class DistributionPPI:
    """Prediction-powered estimate of ``E_T[h(Y)]`` with block resampling (see module docs).

    Args:
        features: Feature map ``h`` (a basis from :mod:`torchregress.utils.bases`, or a
            callable ``y -> [..., Q]``), or ``None`` when ``labels`` already are
            features ``[n, Q]``.
        labels: Gold labels ``[n]`` (or features ``[n, Q]`` with ``features=None``).
        labeled_pred: Out-of-fold ``E_q[h(Y) | x]`` at the gold rows ``[n, Q]``.
        unlabeled_pred: ``E_q[h(Y) | x]`` at the target rows ``[N, Q]``.
        labeled_weights: Gold weights ``b`` (``a / pi`` for a probability sample,
            ``a * r(x)`` under covariate shift).
        unlabeled_weights: Target analysis weights ``a`` ``[N]``.
        labeled_blocks, unlabeled_blocks: Shared integer block labels.
        lam: As in :class:`EstimatingEquationPPI`; default ``"auto_diag"``.
        sum_to_one: Drop the implied last coordinate.  Default: the feature map's
            ``partition_of_unity`` attribute (``False`` for a plain callable).  When
            set, every feature row (true and predicted) must sum to one within
            ``atol``, so labels outside the basis support fail.
        atol: Tolerance of that check.

    Examples:
        >>> import torch
        >>> from torchregress.inference import DistributionPPI
        >>> from torchregress.utils import HistogramBasis
        >>> _ = torch.manual_seed(0)
        >>> y = torch.rand(300)
        >>> pred_lab = (y + 0.05 * torch.randn(300)).clamp(0, 1)
        >>> pred_unl = torch.rand(3000)
        >>> basis = HistogramBasis(torch.linspace(0, 1, 5))
        >>> ppi = DistributionPPI(basis, y, basis.evaluate(pred_lab), basis.evaluate(pred_unl))
        >>> est = ppi.fit()
        >>> est.theta.shape, round(float(est.theta.sum()), 4)
        (torch.Size([4]), 1.0)
    """

    def __init__(
        self,
        features: Features | None,
        labels: Tensor,
        labeled_pred: Tensor,
        unlabeled_pred: Tensor,
        *,
        labeled_weights: Tensor | None = None,
        unlabeled_weights: Tensor | None = None,
        labeled_blocks: Tensor | None = None,
        unlabeled_blocks: Tensor | None = None,
        lam: Lam | Literal["auto", "auto_diag"] = "auto_diag",
        sum_to_one: bool | None = None,
        atol: float = 1e-6,
    ) -> None:
        labels = torch.as_tensor(labels)
        h_gold = labels.to(_DTYPE) if features is None else _apply(features, labels.reshape(-1))
        if h_gold.dim() == 1:
            h_gold = h_gold.unsqueeze(-1)
        pred_g = torch.as_tensor(labeled_pred, dtype=_DTYPE, device=h_gold.device)
        pred_u = torch.as_tensor(unlabeled_pred, dtype=_DTYPE, device=h_gold.device)
        if pred_g.dim() == 1:
            pred_g = pred_g.unsqueeze(-1)
        if pred_u.dim() == 1:
            pred_u = pred_u.unsqueeze(-1)
        q = h_gold.shape[1]
        if pred_g.shape != h_gold.shape or pred_u.dim() != 2 or pred_u.shape[1] != q:
            raise ValueError(
                f"labeled_pred must be {tuple(h_gold.shape)} and unlabeled_pred [N, {q}]"
            )
        if sum_to_one is None:
            sum_to_one = bool(getattr(features, "partition_of_unity", False))
        if sum_to_one:
            if q < 2:
                raise ValueError("sum_to_one needs at least 2 features")
            for name, t in (
                ("labels", h_gold),
                ("labeled_pred", pred_g),
                ("unlabeled_pred", pred_u),
            ):
                dev = float((t.sum(1) - 1.0).abs().max())
                if dev > atol:
                    raise ValueError(
                        f"{name} features do not sum to one (max deviation {dev:.3g}); "
                        "labels or predictions fall outside the basis support"
                    )
        self.q = q
        self.sum_to_one = bool(sum_to_one)
        self.p = q - 1 if self.sum_to_one else q
        p = self.p

        def score(theta: Tensor, batch: Tensor) -> Tensor:
            return batch[:, :p] - theta

        if isinstance(lam, Tensor) and self.sum_to_one and lam.numel() == q:
            lam = lam[:p]
        self.ee = EstimatingEquationPPI(
            score,
            h_gold,
            pred_g,
            pred_u,
            labeled_weights=labeled_weights,
            unlabeled_weights=unlabeled_weights,
            labeled_blocks=labeled_blocks,
            unlabeled_blocks=unlabeled_blocks,
            lam=lam,
        )
        b = self.ee.b
        self._support = (h_gold != 0).sum(0)
        self._theta0 = (b[:, None] * h_gold[:, :p]).sum(0) / b.sum()

    def _embed(self, theta: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
        if not self.sum_to_one:
            return theta, cov
        jac = torch.cat(
            [
                torch.eye(self.p, dtype=_DTYPE, device=theta.device),
                -torch.ones(1, self.p, dtype=_DTYPE, device=theta.device),
            ]
        )
        return torch.cat([theta, (1.0 - theta.sum()).reshape(1)]), jac @ cov @ jac.T

    def fit(self, *, method: Literal["solve", "one_step"] = "solve") -> DistributionEstimate:
        """Solve the (linear) estimating equation; see :meth:`EstimatingEquationPPI.fit`."""
        est = self.ee.fit(self._theta0, method=method)
        theta, cov = self._embed(est.theta, est.cov)
        _, cov_gold = self._embed(est.theta, est.cov_gold)
        gold = torch.diagonal(cov_gold)
        ratio = torch.diagonal(cov) / torch.where(gold > 0, gold, torch.ones_like(gold))
        return DistributionEstimate(
            theta=theta,
            cov=cov,
            se=torch.sqrt(torch.diagonal(cov).clamp_min(0)),
            variance_ratio=ratio,
            sum_to_one=self.sum_to_one,
            gold_support=self._support,
            ppi=est,
        )

    def region(
        self,
        estimate: DistributionEstimate,
        grid: Tensor,
        *,
        interest: Sequence[int],
        alpha: float = 0.05,
        critical: Literal["chi2", "block_bootstrap"] = "block_bootstrap",
        n_boot: int = 999,
        seed: int = 0,
    ) -> PPIRegion:
        """Score-test region over ``grid`` for the ``interest`` coordinates (others profiled).

        For a sum-to-one basis the implied last coordinate cannot be an interest
        coordinate; reorder the basis if it is the one of interest.
        """
        interest_t = tuple(int(i) for i in interest)
        if any(i < 0 or i >= self.p for i in interest_t):
            raise ValueError(f"interest coordinates must be in [0, {self.p})")
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        return self.ee.region(
            estimate.ppi,
            grid,
            interest=interest_t,
            alpha=alpha,
            critical=critical,
            n_boot=n_boot,
            seed=seed,
        )


__all__ = [
    "DistributionEstimate",
    "DistributionPPI",
    "cross_fit_density_ratio",
]
