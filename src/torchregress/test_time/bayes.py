"""Bayesian linear regression on fixed features, in one batch or online."""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
from torch import Tensor
from torch.distributions import Normal, StudentT

from .._rows import not_fitted
from ..utils.numerics import to_f64

__all__ = ["BayesianLinearHead"]


class BayesianLinearHead:
    r"""Bayesian linear regression on fixed features, with an exact posterior.

    A last layer for a frozen network, or a correction of its predictions that follows a stream
    of labels. For features :math:`\phi(x)` of dimension :math:`d`,

    .. math::
        y = a + \beta^\top \phi(x) + \varepsilon, \qquad
        \varepsilon \sim \mathcal N(0, \sigma^2), \qquad
        \beta \mid \sigma \sim \mathcal N(0, \tfrac{\sigma^2}{\tau} I),

    with flat priors on :math:`a` and :math:`\log \sigma`. With rows weighted by :math:`w_i`,
    :math:`\Lambda = \tau I + \sum_i w_i (\phi_i - \bar\phi)(\phi_i - \bar\phi)^\top` and
    :math:`m = \Lambda^{-1} \sum_i w_i (\phi_i - \bar\phi)(y_i - \bar y)`, the prediction is a
    Student-t with :math:`\nu = \sum_i w_i - 1` degrees of freedom:

    .. math::
        y \mid x \sim t_\nu\Bigl(\bar y + m^\top (\phi - \bar\phi),\; s^2 \bigl[1
        + \tfrac{1}{\sum_i w_i} + (\phi - \bar\phi)^\top \Lambda^{-1} (\phi - \bar\phi)\bigr]\Bigr),
        \qquad \nu s^2 = \sum_i w_i (y_i - \bar y)^2 - m^\top \Lambda m .

    ``fit`` starts from no data and ``update`` adds rows. They give the same posterior however
    the rows are split between calls. With ``forgetting`` :math:`\lambda < 1` a row counts
    :math:`\lambda^k` after :math:`k` more rows, so the head follows a drift over the last
    :math:`1 / (1 - \lambda)` rows or so.

    Args:
        prior_precision: :math:`\tau`. Default: the value that maximizes the marginal likelihood
            of the rows seen so far.
        noise_std: :math:`\sigma`, if it is known; the prediction is then a Normal.
        forgetting: :math:`\lambda`, in ``(0, 1]``.

    Example:
        >>> import torch
        >>> from torchregress.test_time import BayesianLinearHead
        >>> _ = torch.manual_seed(0)
        >>> phi = torch.randn(50, 3)
        >>> y = 1.0 + phi @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(50)
        >>> head = BayesianLinearHead().fit(phi, y)
        >>> dist = head.distribution(torch.zeros(1, 3))
        >>> dist.mean, dist.stddev  # the truth is 1 and 0.1
        (tensor([1.0104]), tensor([0.1114]))

        Recalibrate a model online, as the labels arrive:

        >>> online = BayesianLinearHead(forgetting=0.99)
        >>> for step in range(10):
        ...     x = torch.randn(20)
        ...     prediction, label = x, 2.0 * x + 1.0 + 0.1 * torch.randn(20)
        ...     if step:
        ...         corrected = online.distribution(prediction[:, None])
        ...     _ = online.update(prediction[:, None], label)
        >>> (corrected.mean - label).square().mean().sqrt()
        tensor(0.0823)

    References:
        Bishop (2006). *Pattern Recognition and Machine Learning*, sections 3.3 and 3.5.

        Harrison, Willes & Snoek (2024). Variational Bayesian Last Layers. *ICLR*.
        https://arxiv.org/abs/2404.11599
    """

    def __init__(
        self,
        *,
        prior_precision: Optional[float] = None,
        noise_std: Optional[float] = None,
        forgetting: float = 1.0,
    ) -> None:
        if prior_precision is not None and not prior_precision > 0:
            raise ValueError(f"prior_precision must be positive, got {prior_precision}")
        if noise_std is not None and not noise_std > 0:
            raise ValueError(f"noise_std must be positive, got {noise_std}")
        if not 0.0 < forgetting <= 1.0:
            raise ValueError(f"forgetting must be in (0, 1], got {forgetting}")
        self.prior_precision = prior_precision
        self.noise_std = noise_std
        self.forgetting = float(forgetting)
        # Weighted second moments of (1, features, targets), about an origin near the first rows.
        self._moments: Optional[Tensor] = None
        self._origin: Optional[Tensor] = None
        self._n_features = 0
        self._target_shape = torch.Size()
        self._posterior: Optional[dict[str, Tensor]] = None

    def fit(
        self, features: Tensor, y: Tensor, *, weights: Optional[Tensor] = None
    ) -> BayesianLinearHead:
        """The posterior from rows ``features [n, d]`` and ``y [n]`` or ``[n, D]``, for which
        the ``D`` targets have their own coefficients and noise. ``weights`` multiply the log
        likelihood of each row."""
        self._moments = None
        return self.update(features, y, weights=weights)

    def update(
        self, features: Tensor, y: Tensor, *, weights: Optional[Tensor] = None
    ) -> BayesianLinearHead:
        """Add rows to those seen so far, after forgetting some of these."""
        phi, target = _rows(features), torch.as_tensor(y).detach()
        n = len(phi)
        if target.dim() not in (1, 2) or len(target) != n:
            raise ValueError(f"y must be [{n}] or [{n}, D], got {list(target.shape)}")
        z = torch.cat([phi, to_f64(target).to(phi).reshape(n, -1)], 1)
        if self._moments is None or self._origin is None:
            self._n_features, self._target_shape = phi.shape[1], target.shape[1:]
            self._origin = z.mean(0)
            self._moments = z.new_zeros(z.shape[1] + 1, z.shape[1] + 1)
        elif phi.shape[1] != self._n_features or target.shape[1:] != self._target_shape:
            raise ValueError(
                f"features and y have shapes {list(phi.shape)} and {list(target.shape)}, the "
                f"rows seen so far {[None, self._n_features]} and {[None, *self._target_shape]}"
            )
        w = self.forgetting ** torch.arange(n - 1, -1, -1, dtype=z.dtype, device=z.device)
        if weights is not None:
            given = to_f64(torch.as_tensor(weights)).to(z).reshape(-1)
            if len(given) != n or bool((given < 0).any()):
                raise ValueError(f"weights must hold {n} non-negative values")
            w = w * given
        z = torch.cat([z.new_ones(n, 1), z - self._origin], 1)
        self._moments = self._moments * self.forgetting**n + (z * w.unsqueeze(1)).T @ z
        self._posterior = None
        return self

    def distribution(
        self, features: Tensor, *, include_noise: bool = True
    ) -> Union[Normal, StudentT]:
        """The prediction for rows ``features [n, d]``, with the batch shape of ``y``. Without
        ``include_noise`` it is the posterior of the mean :math:`a + \\beta^\\top \\phi(x)`."""
        post = self._solve()
        phi = _rows(features)
        if phi.shape[1] != self._n_features:
            raise ValueError(f"expected {self._n_features} features, got {phi.shape[1]}")
        centred = phi.to(post["center"]) - post["center"]
        root = centred @ post["root"]  # Lambda^-1 = root root^T
        leverage = 1.0 / post["count"] + root.square().sum(1, keepdim=True)
        mean = post["mean"] + root @ post["coefficients"]
        scale = post["noise"] * (leverage + float(include_noise)).sqrt()
        x = torch.as_tensor(features)
        ref = torch.empty(
            0,
            dtype=x.dtype if x.is_floating_point() else torch.get_default_dtype(),
            device=x.device,
        )
        shape = (len(phi), *self._target_shape)
        mean, scale = mean.to(ref).reshape(shape), scale.to(ref).reshape(shape)
        if self.noise_std is not None:
            return Normal(mean, scale)
        return StudentT(post["df"].to(ref).expand(shape), mean, scale)

    def _solve(self) -> dict[str, Tensor]:
        if self._moments is None or self._origin is None:
            raise not_fitted(self, "fit(features, y)")
        if self._posterior is not None:
            return self._posterior
        d = self._n_features
        count = self._moments[0, 0]
        if self.noise_std is None and not float(count) > 1.0:
            raise RuntimeError(
                f"BayesianLinearHead needs a total weight above 1 to estimate the noise, got "
                f"{float(count):.3g}; add rows, or pass noise_std="
            )
        center = self._moments[0, 1:] / count
        scatter = self._moments[1:, 1:] - count * torch.outer(center, center)
        eigenvalues, vectors = torch.linalg.eigh(scatter[:d, :d])
        eigenvalues = eigenvalues.clamp_min(0.0)
        projected = vectors.T @ scatter[:d, d:]  # [d, D]
        total = scatter.diagonal()[d:]  # [D]
        df = count - 1.0
        tau = self.prior_precision or self._evidence_precision(eigenvalues, projected, total, df)
        shrunk = (eigenvalues + tau).rsqrt()
        coefficients = shrunk.unsqueeze(1) * projected  # in the basis root = V (L + tau)^-1/2
        if self.noise_std is None:
            residual = total - coefficients.square().sum(0)
            floor = torch.finfo(total.dtype).eps * total + torch.finfo(total.dtype).tiny
            noise = (torch.maximum(residual, floor) / df).sqrt()
        else:
            noise = torch.full_like(total, self.noise_std)
        self._posterior = {
            "count": count,
            "df": df,
            "center": self._origin[:d] + center[:d],
            "mean": self._origin[d:] + center[d:],
            "root": vectors * shrunk,
            "coefficients": coefficients,
            "noise": noise,
        }
        return self._posterior

    def _evidence_precision(
        self, eigenvalues: Tensor, projected: Tensor, total: Tensor, df: Tensor
    ) -> float:
        """The prior precision with the largest marginal likelihood, on three nested log grids."""
        scale = float(eigenvalues.mean())
        if not scale > 0:
            return 1.0  # constant features: the prior has no effect
        center, width = math.log(scale), math.log(1e8)
        for _ in range(3):
            log_tau = torch.linspace(center - width, center + width, 201).to(eigenvalues)
            shrunk = eigenvalues + log_tau.exp().unsqueeze(1)  # [grid, d]
            log_det = (log_tau.unsqueeze(1) - shrunk.log()).sum(1)
            fitted = (projected.square().T.unsqueeze(1) / shrunk).sum(-1)  # [D, grid]
            residual = (total.unsqueeze(1) - fitted).clamp_min(1e-12 * float(total.max()) + 1e-300)
            if self.noise_std is None:
                log_fit = -0.5 * df * residual.log()
            else:
                log_fit = -0.5 * residual / self.noise_std**2
            evidence = 0.5 * len(total) * log_det + log_fit.sum(0)
            center, width = float(log_tau[int(evidence.argmax())]), width / 50
        return math.exp(center)


def _rows(features: Tensor) -> Tensor:
    phi = to_f64(torch.as_tensor(features).detach())
    if phi.dim() != 2 or not len(phi):
        raise ValueError(f"features must be [n, d] with at least one row, got {list(phi.shape)}")
    return phi
