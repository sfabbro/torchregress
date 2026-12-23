"""Label shift: inputs that share a label look alike in both samples, and only the labels are
distributed differently."""

from __future__ import annotations

import math
import warnings
from typing import Any, Optional, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical, Distribution

from .._predictions import continuous, scalar_base
from .._rows import mark, not_fitted
from ..distributions import mixture, truncate
from ..utils.numerics import seeded, to_f64

__all__ = ["LabelShift"]

_EM_STEPS, _EM_TOLERANCE = 2000, 1e-7


class LabelShift:
    r"""Correction of predictions for a shift of the labels.

    Under label shift the inputs of a given label have the same law in the source and in the
    target sample, :math:`p_s(x \mid y) = p_t(x \mid y)`, and only the law of the labels moves.
    With :math:`r(y) = p_t(y) / p_s(y)`, a prediction :math:`p_s(y \mid x)` learned on the source
    then becomes

    .. math::
        p_t(y \mid x) \propto p_s(y \mid x)\, r(y).

    ``fit(source, target)`` estimates :math:`r` from the predictions for rows of the two samples;
    it needs no labels. Calling the object corrects the predictions for target rows, and
    ``weights(y)`` returns :math:`r(y)`, with which labelled source rows stand for the target:
    ``SplitConformal().fit(pred, y, weights=shift.weights(y))``.

    The estimate maximizes the likelihood of the target rows (Saerens et al. 2002),

    .. math::
        \sum_i \log \int p_s(y \mid x_i)\, r(y)\, dy \quad \text{subject to} \quad
        \int p_s(y)\, r(y)\, dy = 1,

    where :math:`p_s(y)` is the mean prediction for the source rows. It is only valid for
    calibrated predictions (Garg et al. 2020), so recalibrate them first. With the mean prediction,
    rather than label frequencies, no shift is found where there is none (Alexandari et al. 2020).

    Classes (a :class:`~torch.distributions.Categorical`) have one free ratio each. For a
    continuous target, where neighbouring labels are hard to tell apart, :math:`\log r` is a
    smooth function: the penalty :math:`\tfrac{1}{2} \lVert \log r \rVert^2` in the norm of a
    Gaussian kernel, i.e. a Gaussian-process prior with unit variance, is subtracted. The ratio
    is evaluated on ``n_bins`` bins, so a corrected density has small steps at their edges.

    Args:
        n_bins: Number of bins of a continuous target.
        length_scale: Distance over which the log ratio of a continuous target changes, in
            standard deviations of the target. Lower it when the shift moves labels in or out
            of a narrow range and there are thousands of rows.

    Attributes:
        source_prior_: Mean source prediction of each class or bin, shape ``[K]``.
        target_prior_: Estimated probability in the target sample, shape ``[K]``.
        edges_: The ``K - 1`` inner bin edges, or ``None`` for classes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.test_time import LabelShift
        >>> _ = torch.manual_seed(0)
        >>> def sample(n, mean):  # y ~ N(mean, 1), and x = y + noise in both samples
        ...     y = mean + torch.randn(n)
        ...     return y + torch.randn(n), y
        >>> model = lambda x: Normal(0.5 * x, 0.5**0.5)  # p(y | x) for mean 0
        >>> (x_s, y_s), (x_t, y_t) = sample(1000, 0.0), sample(1000, 1.0)
        >>> shift = LabelShift().fit(model(x_s), model(x_t))
        >>> before, after = model(x_t), shift(model(x_t))
        >>> before.log_prob(y_t).mean(), after.log_prob(y_t).mean()
        (tensor(-1.2516), tensor(-1.0514))

    References:
        Saerens, Latinne & Decaestecker (2002). Adjusting the outputs of a classifier to new a
        priori probabilities: a simple procedure. *Neural Computation* 14, 21-41.
        https://doi.org/10.1162/089976602753284446

        Alexandari, Kundaje & Shrikumar (2020). Maximum Likelihood with Bias-Corrected
        Calibration is Hard-To-Beat at Label Shift Adaptation. *ICML*.
        https://arxiv.org/abs/1901.06852

        Garg, Wu, Balakrishnan & Lipton (2020). A Unified View of Label Shift Estimation.
        *NeurIPS*. https://arxiv.org/abs/2003.07554
    """

    def __init__(self, *, n_bins: int = 50, length_scale: float = 2.0) -> None:
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 3:
            raise ValueError(f"n_bins must be an integer of at least 3, got {n_bins!r}")
        if not length_scale > 0:
            raise ValueError(f"length_scale must be positive, got {length_scale}")
        self.n_bins = n_bins
        self.length_scale = float(length_scale)
        self.edges_: Optional[Tensor] = None
        self.source_prior_: Optional[Tensor] = None
        self.target_prior_: Optional[Tensor] = None
        self._log_ratio: Optional[Tensor] = None

    def fit(self, source: Distribution, target: Distribution) -> LabelShift:
        """Estimate the ratio from the predictions for source and for target rows, made by the
        same model, which was trained on neither of them."""
        self.edges_ = None
        kernel = torch.empty(0)
        if not _is_classes(source):
            continuous(source, "LabelShift.fit")
            continuous(target, "LabelShift.fit")
            labels = []
            for pred in (source, target):
                with seeded(0):
                    labels.append(to_f64(pred.sample().reshape(-1)))  # one draw per row
            self.edges_, kernel = self._bins(torch.cat(labels))
        log_source = to_f64(self._log_mass(source, "LabelShift.fit"))
        log_target = to_f64(self._log_mass(target, "LabelShift.fit"))
        k = log_source.shape[-1]
        if log_target.shape[-1] != k:
            raise ValueError(f"source has {k} classes, target {log_target.shape[-1]}")
        log_source, log_target = log_source.reshape(-1, k), log_target.reshape(-1, k)
        log_prior = log_source.logsumexp(0) - math.log(len(log_source))
        if self.edges_ is None:
            self._log_ratio = _free_ratio(log_target, log_prior)
        else:
            self._log_ratio = _smooth_ratio(log_target, log_prior, kernel)
        self.source_prior_ = log_prior.exp()
        self.target_prior_ = (log_prior + self._log_ratio).exp()
        return self

    def weights(self, y: Tensor) -> Tensor:
        """The ratio ``p_t(y) / p_s(y)`` at labels ``y``, in their shape."""
        ratio = self._fitted().exp()
        y = torch.as_tensor(y, device=ratio.device)
        if self.edges_ is None:
            return ratio[y.long()].to(torch.get_default_dtype())
        ratio = ratio.to(y.dtype if y.is_floating_point() else torch.get_default_dtype())
        return ratio[torch.bucketize(y.to(self.edges_), self.edges_)]

    def __call__(self, pred: Distribution) -> Distribution:
        """The corrected predictions: a ``Categorical``, or a mixture of the pieces of ``pred``
        in each bin."""
        log_ratio = self._fitted()
        log_mass = self._log_mass(pred, "LabelShift")
        logits = log_mass + log_ratio.to(log_mass)
        if self.edges_ is None:
            return mark(Categorical(logits=logits, validate_args=False), pred, self)
        return mark(mixture(self._pieces(pred), logits), pred, self)

    def _fitted(self) -> Tensor:
        if self._log_ratio is None:
            raise not_fitted(self, "fit(source, target)")
        return self._log_ratio

    def _bins(self, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Inner edges with equal shares of ``labels``, and the kernel between the bins."""
        levels = torch.linspace(0, 1, self.n_bins + 1, dtype=labels.dtype, device=labels.device)
        edges = torch.quantile(labels, levels[1:-1]).unique()
        if len(edges) < 2:
            raise ValueError("LabelShift.fit: the predictions put all labels at one value")
        width = edges.diff()
        centers = torch.cat(
            [edges[:1] - width[0] / 2, edges[:-1] + width / 2, edges[-1:] + width[-1] / 2]
        )
        distance = (centers.unsqueeze(1) - centers) / (self.length_scale * labels.std())
        return edges, (-0.5 * distance.square()).exp()

    def _pieces(self, pred: Distribution) -> list[Any]:
        """``pred`` restricted to each bin."""
        assert self.edges_ is not None
        bounds = F.pad(F.pad(self.edges_, (1, 0), value=-math.inf), (0, 1), value=math.inf)
        return [truncate(pred, low, high) for low, high in zip(bounds[:-1], bounds[1:])]

    def _log_mass(self, pred: Distribution, who: str) -> Tensor:
        """Log probabilities ``[*batch, K]`` of the classes or bins."""
        if _is_classes(pred) != (self.edges_ is None):
            kind = "classes" if self.edges_ is None else "a continuous target"
            raise TypeError(f"{who} was fitted on {kind}, got a {type(pred).__name__}")
        if self.edges_ is None:
            return cast(Tensor, cast(Categorical, pred).logits)
        continuous(pred, who)
        if scalar_base(pred).event_shape or pred.event_shape:
            raise ValueError(
                f"{who} corrects one target per prediction, got event shape "
                f"{tuple(pred.event_shape)}; take a marginal first"
            )
        return torch.stack([piece.log_mass for piece in self._pieces(pred)], -1)


def _is_classes(pred: Distribution) -> bool:
    return isinstance(pred, Categorical)


def _free_ratio(log_mass: Tensor, log_prior: Tensor) -> Tensor:
    """The maximum-likelihood log ratio ``[K]`` from log masses ``[n, K]``, by EM."""
    ratio = (log_mass - torch.where(log_prior.isinf(), math.inf, log_prior)).exp()
    prior = q = log_prior.exp()
    for _ in range(_EM_STEPS):
        joint = ratio * q
        new = (joint / joint.sum(1, keepdim=True)).mean(0)
        converged = float((new - q).abs().max()) <= _EM_TOLERANCE
        q = new
        if converged:
            break
    else:
        warnings.warn(
            f"LabelShift: EM had not converged after {_EM_STEPS} steps, because the predictions "
            "hardly tell the classes apart",
            stacklevel=3,
        )
    return torch.where(prior > 0, q / prior, 0.0).log()


def _smooth_ratio(log_mass: Tensor, log_prior: Tensor, kernel: Tensor) -> Tensor:
    """The log ratio ``[K]`` of largest likelihood minus half its squared norm, by Newton's
    method on its coefficients in the eigenvectors of ``kernel``."""
    values, vectors = torch.linalg.eigh(kernel)
    keep = values > 1e-8 * values[-1]
    basis = vectors[:, keep] * values[keep].sqrt()  # kernel = basis basis^T
    identity = torch.eye(basis.shape[1], dtype=basis.dtype, device=basis.device)
    n = len(log_mass)

    def evaluate(coef: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        f = basis @ coef
        rows, total = (log_mass + f).logsumexp(1), (log_prior + f).logsumexp(0)
        loss = n * total - rows.sum() + 0.5 * coef.square().sum()
        posterior = (log_mass + f - rows.unsqueeze(1)).exp()  # [n, K], and the prior [K]
        return loss, f - total, posterior, (log_prior + f - total).exp()

    coef = basis.new_zeros(basis.shape[1])
    loss, log_ratio, posterior, q = evaluate(coef)
    for _ in range(200):
        means, mean = posterior @ basis, q @ basis
        gradient = n * mean - means.sum(0) + coef
        spread = means - means.mean(0)
        information = spread.T @ spread + identity  # positive definite, right at the truth
        between = means.T @ means - n * torch.outer(mean, mean)
        within = (basis * (n * q - posterior.sum(0)).unsqueeze(1)).T @ basis
        hessian = within + between + identity
        root, failed = torch.linalg.cholesky_ex(hessian)
        if int(failed):
            root = torch.linalg.cholesky(information)
        step = torch.cholesky_solve(gradient.unsqueeze(1), root).squeeze(1)
        slope, size = float(gradient @ step), 1.0
        while True:  # halve the step until the loss decreases enough
            new = evaluate(coef - size * step)
            if float(new[0]) <= float(loss) - 1e-4 * size * slope or size < 1e-10:
                break
            size *= 0.5
        gain = float(loss - new[0])
        coef = coef - size * step
        loss, log_ratio, posterior, q = new
        if gain <= 1e-9 * n:
            break
    return log_ratio
