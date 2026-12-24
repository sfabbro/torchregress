"""Flexible-shape predictive families missing from :mod:`torch.distributions`.

Each class is a :class:`torch.distributions.Distribution` with constrained parameters. A
network head builds one through :class:`~torchregress.losses.DistributionNLLLoss`, which
trains it, and every metric and post-hoc method takes it.

References:
- Azzalini (1985), Scand. J. Statist. 12, 171-178 (skew-normal).
- Azzalini & Capitanio (2003), JRSS-B 65, 367-389 (skew-t).
- Johnson (1949), Biometrika 36, 149-176 (Johnson SU).
- Jones & Pewsey (2009), Biometrika 96, 761-780 (sinh-arcsinh).
- Coles (2001), An Introduction to Statistical Modeling of Extreme Values (GEV).
- Kotz, Kozubowski & Podgorski (2001), The Laplace Distribution and
  Generalizations (asymmetric Laplace; ``kappa`` here is the inverse of theirs).
- Lambert (1992), Technometrics 34, 1-14 (zero-inflated Poisson).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution, constraints
from torch.distributions.utils import broadcast_all
from torch.types import _size

from ..utils.numerics import normal_cdf, normal_icdf, normal_log_cdf
from ._special import (
    _lgamma_ratio,
    _log1mexp,
    _nodes_at_once,
    _student_t_log_cdf_vec,
    _t_log_density,
)

__all__ = [
    "AsymmetricLaplace",
    "GEV",
    "JohnsonSU",
    "SinhArcsinh",
    "SkewNormal",
    "SkewT",
    "ZeroInflatedPoisson",
]

_SQRT2 = math.sqrt(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_EULER_GAMMA = 0.5772156649015329
_GUMBEL_XI_THRESHOLD = 1e-6

_Param = Union[Tensor, float]


@lru_cache
def _gauss_legendre(m: int) -> tuple[list[float], list[float]]:
    """Nodes and weights on ``[0, 1]``."""
    x, w = np.polynomial.legendre.leggauss(m)
    return (0.5 * x + 0.5).tolist(), (0.5 * w).tolist()


class _Family(Distribution):
    """Shared plumbing: broadcast parameters, batch shape, ``expand``."""

    has_rsample = True

    def __init__(self, *params: _Param, validate_args: Optional[bool] = None) -> None:
        values = broadcast_all(*params)
        for name, value in zip(self.arg_constraints, values, strict=True):
            setattr(self, name, value)
        super().__init__(batch_shape=values[0].shape, validate_args=validate_args)

    def expand(self, batch_shape: _size, _instance: Optional[Distribution] = None) -> "_Family":
        new = self._get_checked_instance(type(self), _instance)
        batch_shape = torch.Size(batch_shape)
        for name in self.arg_constraints:
            setattr(new, name, getattr(self, name).expand(batch_shape))
        Distribution.__init__(new, batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    def _uniform(self, sample_shape: torch.Size) -> Tensor:
        ref = getattr(self, next(iter(self.arg_constraints)))
        shape = self._extended_shape(sample_shape)
        tiny = torch.finfo(ref.dtype).tiny
        return torch.rand(shape, dtype=ref.dtype, device=ref.device).clamp(tiny, 1.0 - 1e-7)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self.icdf(self._uniform(torch.Size(sample_shape)))


class _Skewed(_Family):
    r"""A Normal or Student-t made skew by ``alpha``: one coordinate of a round distribution in
    the plane, given that the point lies in a half-plane.

    In polar coordinates, with :math:`\sinh t` the tangent of the angle and :math:`S` the
    survival function of the radius,

    .. math::

        F(z) = \frac1\pi \int_{\operatorname{arsinh}\alpha}^{\infty}
        \frac{S(|z| \cosh t)}{\cosh t}\,\mathrm d t \quad (z \le 0),
        \qquad F(z; \alpha) = 1 - F(-z; -\alpha).

    Nothing cancels, and the integrand is as smooth for a large ``alpha`` or a small ``z`` as for
    any other, so the logarithm of a tail keeps its digits however small the tail is.
    """

    loc: Tensor
    scale: Tensor
    alpha: Tensor

    def _log_drop(self, more: Tensor, r2: Tensor) -> Tensor:
        """``log S`` at the squared radius ``r2 + more``, less that at ``r2``."""
        raise NotImplementedError

    def _reach(self, z2: Tensor, start2: Tensor, drop: float) -> Tensor:
        """By how much ``cosh(t)^2`` exceeds ``start2`` where the integrand is ``exp(-drop)`` of
        its first value, or less."""
        raise NotImplementedError

    def _log_below(self, z: Tensor, alpha: Tensor) -> Tensor:
        """``log F(z)`` for a standardized ``z <= 0``, by Gauss-Legendre rules."""
        m, drop = (64, 36.0) if z.dtype == torch.float64 else (24, 18.0)
        x, w = (torch.as_tensor(v, dtype=z.dtype, device=z.device) for v in _gauss_legendre(m))
        x, w = (v.reshape((-1,) + (1,) * (z.dim() + 1)) for v in (x, w))
        # sinh and cosh of the lower limit; from a negative one, 0 to the end and 0 to its modulus
        sinh0 = torch.where(alpha > 0, alpha, 0.0)
        cosh0 = (1.0 + sinh0.square()).sqrt()
        tiny = (torch.finfo(z.dtype).eps / cosh0).detach()
        z = torch.where(z > -tiny, z - z.detach() - tiny, z)  # with the slope that 0 has
        z2 = z.square()
        r2 = z2 * cosh0.square()
        with torch.no_grad():
            more = self._reach(z2, cosh0.square(), drop)
            ends = (sinh0.square() + more).sqrt() * cosh0 + (cosh0.square() + more).sqrt() * sinh0
            end = torch.asinh(more / ends)
        back = torch.minimum(torch.asinh(torch.where(alpha > 0, 0.0, -alpha)), end)
        length, total = torch.stack([end, back]), torch.zeros_like(z)
        size = _nodes_at_once(length)
        for nodes, weights in zip(x.split(size), w.split(size), strict=True):
            grown = torch.expm1(nodes * length)
            back = 1.0 / (1.0 + grown)
            sinh, cosh = 0.5 * grown * (1.0 + back), 0.5 * (1.0 + grown + back)
            more = sinh * ((1.0 + 2.0 * sinh0.square()) * sinh + 2.0 * sinh0 * cosh0 * cosh)
            ratio = self._log_drop(z2 * more, r2).exp() / (cosh0 * cosh + sinh0 * sinh)
            total = total + (weights * length * ratio).sum((0, 1))
        return self._log_drop(r2, torch.zeros_like(r2)) + (total / math.pi).log()

    def _log_tail(self, value: Tensor, upper: bool) -> Tensor:
        z, alpha = torch.broadcast_tensors((value - self.loc) / self.scale, self.alpha)
        z, alpha = (-z, -alpha) if upper else (z, alpha)
        flip, far = z > 0, z.isinf()
        z = torch.where(far, -1.0, torch.where(flip, -z, z))
        out = self._log_below(z, torch.where(flip, -alpha, alpha))
        out = torch.where(far, -math.inf, out)
        return torch.where(flip, _log1mexp(out), out)

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()


class SkewNormal(_Skewed):
    r"""Azzalini skew-normal: :math:`f(y) = \tfrac{2}{\omega}\phi(z)\Phi(\alpha z)`.

    ``z = (y - loc) / scale``; ``alpha = 0`` is the normal distribution.

    Example:
        >>> import torch
        >>> from torchregress.distributions import SkewNormal
        >>> d = SkewNormal(torch.zeros(3), torch.ones(3), torch.tensor([0.0, 2.0, -2.0]))
        >>> d.log_prob(torch.zeros(3))
        tensor([-0.9189, -0.9189, -0.9189])
    """

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "alpha": constraints.real,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, alpha: _Param, validate_args: Optional[bool] = None
    ) -> None:
        super().__init__(loc, scale, alpha, validate_args=validate_args)

    @property
    def _delta(self) -> Tensor:
        return self.alpha / torch.sqrt(1.0 + self.alpha * self.alpha)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * self._delta * math.sqrt(2.0 / math.pi)

    @property
    def variance(self) -> Tensor:
        return self.scale.square() * (1.0 - 2.0 * self._delta.square() / math.pi)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        z = (value - self.loc) / self.scale
        return (
            math.log(2.0)
            - _HALF_LOG_2PI
            - torch.log(self.scale)
            - 0.5 * z * z
            + normal_log_cdf(self.alpha * z)
        )

    def _log_drop(self, more: Tensor, r2: Tensor) -> Tensor:
        return -0.5 * more

    def _reach(self, z2: Tensor, start2: Tensor, drop: float) -> Tensor:
        return 2.0 * drop / z2

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u0 = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        u1 = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        delta = self._delta
        z = delta * u0.abs() + torch.sqrt(1.0 - delta.square()) * u1
        return self.loc + self.scale * z


class SkewT(_Skewed):
    r"""Azzalini-Capitanio skew-t with ``df`` degrees of freedom.

    .. math::

        f(y) = \tfrac{2}{\omega} t_\nu(z)\,T_{\nu+1}\!\big(\alpha z\sqrt{(\nu+1)/(\nu+z^2)}\big)

    Examples:
        >>> import torch
        >>> from torchregress.distributions import SkewT
        >>> d = SkewT(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     alpha=torch.tensor(3.0),
        ...     df=torch.tensor(5.0),
        ... )
        >>> _ = torch.manual_seed(0)
        >>> bool(d.rsample((2000,)).mean() > 0)  # positive alpha skews to the right
        True
    """

    df: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "alpha": constraints.real,
        "df": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        alpha: _Param,
        df: _Param,
        validate_args: Optional[bool] = None,
    ) -> None:
        super().__init__(loc, scale, alpha, df, validate_args=validate_args)

    @property
    def _standard_mean(self) -> Tensor:
        x = 0.5 * (self.df.clamp_min(1.0 + 1e-6) - 1.0)
        delta = self.alpha / torch.sqrt(1.0 + self.alpha.square())
        ratio = _lgamma_ratio(x, 0.5)  # of Gamma(df / 2) to Gamma(x)
        return delta * ((2.0 * x + 1.0) / (math.pi * x)).sqrt() * torch.exp(-ratio)

    @property
    def mean(self) -> Tensor:
        """NaN for ``df <= 1``, where it does not exist."""
        return torch.where(self.df > 1.0, self.loc + self.scale * self._standard_mean, math.nan)

    @property
    def variance(self) -> Tensor:
        """NaN for ``df <= 2``, where it is not finite."""
        square = self.df / (self.df - 2.0).clamp_min(1e-6) - self._standard_mean.square()
        return torch.where(self.df > 2.0, self.scale.square() * square, math.nan)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        nu = self.df
        z = (value - self.loc) / self.scale
        log_t_pdf = _t_log_density(z.square(), self.scale.log(), nu, torch.ones_like(nu))
        w = self.alpha * z * torch.sqrt((nu + 1.0) / (nu + z * z))
        return math.log(2.0) + log_t_pdf + _student_t_log_cdf_vec(w, nu + 1.0)

    def _log_drop(self, more: Tensor, r2: Tensor) -> Tensor:
        return -0.5 * self.df * torch.log1p(more / (self.df + r2))

    def _reach(self, z2: Tensor, start2: Tensor, drop: float) -> Tensor:
        return (self.df / z2 + start2) * torch.expm1(2.0 * drop / (self.df + 1.0))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        sn = SkewNormal(torch.zeros_like(self.loc), torch.ones_like(self.scale), self.alpha)
        z = sn.rsample(torch.Size(sample_shape))
        gamma = torch.distributions.Gamma(self.df / 2.0, self.df / 2.0)
        w = gamma.rsample(torch.Size(sample_shape)).expand(shape)
        return self.loc + self.scale * z / torch.sqrt(w)


class _NormalMap(_Family):
    """An increasing map of a standard normal, given by the map and its inverse."""

    def _to_normal(self, value: Tensor) -> Tensor:
        raise NotImplementedError

    def _from_normal(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def cdf(self, value: Tensor) -> Tensor:
        return normal_cdf(self._to_normal(value))

    def icdf(self, value: Tensor) -> Tensor:
        return self._from_normal(normal_icdf(value))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        ref = getattr(self, next(iter(self.arg_constraints)))
        shape = self._extended_shape(torch.Size(sample_shape))
        return self._from_normal(torch.randn(shape, dtype=ref.dtype, device=ref.device))


class JohnsonSU(_NormalMap):
    r"""Johnson SU: :math:`\gamma + \delta\,\mathrm{asinh}((y-\xi)/\lambda) \sim N(0, 1)`.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import JohnsonSU
        >>> d = JohnsonSU(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     gamma=torch.tensor(0.5),
        ...     delta=torch.tensor(2.0),
        ... )
        >>> round(float(d.cdf(d.icdf(torch.tensor(0.25)))), 4)
        0.25
    """

    loc: Tensor
    scale: Tensor
    gamma: Tensor
    delta: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "gamma": constraints.real,
        "delta": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        gamma: _Param,
        delta: _Param,
        validate_args: Optional[bool] = None,
    ) -> None:
        super().__init__(loc, scale, gamma, delta, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        return self.loc - self.scale * torch.exp(0.5 / self.delta.square()) * torch.sinh(
            self.gamma / self.delta
        )

    @property
    def variance(self) -> Tensor:
        w = torch.exp(1.0 / self.delta.square())
        return (
            0.5
            * self.scale.square()
            * (w - 1.0)
            * (w * torch.cosh(2.0 * self.gamma / self.delta) + 1.0)
        )

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        u = (value - self.loc) / self.scale
        z = self._to_normal(value)
        return -(
            _HALF_LOG_2PI
            - torch.log(self.delta)
            + torch.log(self.scale)
            + 0.5 * torch.log1p(u * u)
            + 0.5 * z * z
        )

    def _to_normal(self, value: Tensor) -> Tensor:
        return self.gamma + self.delta * torch.asinh((value - self.loc) / self.scale)

    def _from_normal(self, z: Tensor) -> Tensor:
        return self.loc + self.scale * torch.sinh((z - self.gamma) / self.delta)


class SinhArcsinh(_NormalMap):
    r"""Jones-Pewsey sinh-arcsinh distribution.

    :math:`y = \mu + \sigma\sinh(\delta\,\mathrm{asinh}(Z) + \epsilon)`.

    ``Z`` is standard normal; ``skewness = 0, tailweight = 1`` is the normal.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import SinhArcsinh
        >>> d = SinhArcsinh(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     skewness=torch.tensor(0.0),
        ...     tailweight=torch.tensor(1.0),
        ... )
        >>> y = torch.tensor([-1.0, 0.5])
        >>> torch.allclose(
        ...     d.log_prob(y), Normal(0.0, 1.0).log_prob(y)
        ... )  # the normal special case
        True
    """

    loc: Tensor
    scale: Tensor
    skewness: Tensor
    tailweight: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "skewness": constraints.real,
        "tailweight": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        skewness: _Param,
        tailweight: _Param,
        validate_args: Optional[bool] = None,
    ) -> None:
        super().__init__(loc, scale, skewness, tailweight, validate_args=validate_args)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        z, s = (value - self.loc) / self.scale, self._to_normal(value)
        return -(
            _HALF_LOG_2PI
            + torch.log(self.scale)
            + torch.log(self.tailweight)
            + 0.5 * torch.log1p(z * z)
            - 0.5 * torch.log1p(s * s)
            + 0.5 * s * s
        )

    def _to_normal(self, value: Tensor) -> Tensor:
        z = (value - self.loc) / self.scale
        return torch.sinh((torch.asinh(z) - self.skewness) / self.tailweight)

    def _from_normal(self, z: Tensor) -> Tensor:
        return self.loc + self.scale * torch.sinh(self.tailweight * torch.asinh(z) + self.skewness)


class GEV(_Family):
    r"""Generalized extreme value (Coles), Gumbel limit for :math:`|\xi| < 10^{-6}`.

    :math:`F(y) = \exp(-t^{-1/\xi})`, :math:`t = 1 + \xi (y - \mu)/\sigma`; values outside
    the support ``t > 0`` have zero density (``log_prob`` is ``-inf``).

    Examples:
        >>> import torch
        >>> from torchregress.distributions import GEV
        >>> d = GEV(loc=torch.tensor(0.0), scale=torch.tensor(1.0), shape=torch.tensor(0.1))
        >>> round(float(d.cdf(d.icdf(torch.tensor(0.9)))), 4)
        0.9
    """

    loc: Tensor
    scale: Tensor
    shape: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "shape": constraints.real,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, shape: _Param, validate_args: Optional[bool] = None
    ) -> None:
        super().__init__(loc, scale, shape, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        xi = self.shape
        gumbel = xi.abs() < _GUMBEL_XI_THRESHOLD
        xi_safe = torch.where(gumbel, torch.full_like(xi, 0.5), xi)
        gev = self.loc + self.scale * (torch.exp(torch.lgamma(1.0 - xi_safe)) - 1.0) / xi_safe
        gev = torch.where(xi < 1.0, gev, torch.full_like(gev, float("inf")))
        return torch.where(gumbel, self.loc + self.scale * _EULER_GAMMA, gev)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        sigma, xi = self.scale, self.shape
        z = (value - self.loc) / sigma
        use_gumbel = xi.abs() < _GUMBEL_XI_THRESHOLD
        # torch.where does not short-circuit and its backward multiplies the
        # unused branch's local derivative by 0 (0 * inf = NaN), so each branch
        # only sees inputs it is valid for.
        z_gumbel = torch.where(use_gumbel, z, torch.zeros_like(z))
        gumbel = torch.log(sigma) + z_gumbel + torch.exp(-z_gumbel)
        xz = xi * z
        supported = xz > -1.0
        use_gev = (~use_gumbel) & supported
        xi_safe = torch.where(use_gev, xi, torch.full_like(xi, _GUMBEL_XI_THRESHOLD))
        xz_safe = torch.where(use_gev, xz, torch.zeros_like(xz))
        # log t = log1p(xi z): forming t = 1 + xi z first loses the low bits of
        # xi z, an error 1/xi amplifies just above the Gumbel threshold.
        log_t = torch.log1p(xz_safe)
        gev_raw = torch.log(sigma) + (1.0 + 1.0 / xi_safe) * log_t + torch.exp(-log_t / xi_safe)
        gev = torch.where(supported, gev_raw, torch.full_like(gev_raw, float("inf")))
        return -torch.where(use_gumbel, gumbel, gev)

    def cdf(self, value: Tensor) -> Tensor:
        xi = self.shape
        z = (value - self.loc) / self.scale
        use_gumbel = xi.abs() < _GUMBEL_XI_THRESHOLD
        gumbel = torch.exp(-torch.exp(-torch.where(use_gumbel, z, torch.zeros_like(z))))
        xi_safe = torch.where(use_gumbel, torch.full_like(xi, 1.0), xi)
        xz = xi_safe * z
        supported = xz > -1.0
        log_t = torch.log1p(torch.where(supported, xz, torch.zeros_like(xz)))
        gev = torch.exp(-torch.exp(-log_t / xi_safe))
        outside = torch.where(xi_safe > 0, torch.zeros_like(gev), torch.ones_like(gev))
        gev = torch.where(supported, gev, outside)
        return torch.where(use_gumbel, gumbel, gev)

    def icdf(self, value: Tensor) -> Tensor:
        xi = self.shape
        use_gumbel = xi.abs() < _GUMBEL_XI_THRESHOLD
        neg_log_p = -torch.log(value)
        gumbel = self.loc - self.scale * torch.log(neg_log_p)
        xi_safe = torch.where(use_gumbel, torch.full_like(xi, 1.0), xi)
        gev = self.loc + self.scale * torch.expm1(-xi_safe * torch.log(neg_log_p)) / xi_safe
        return torch.where(use_gumbel, gumbel, gev)


class AsymmetricLaplace(_Family):
    r"""Asymmetric Laplace with location, scale and asymmetry ``kappa > 0``.

    .. math::

        f(y) = \frac{\sqrt2\kappa}{\sigma(1+\kappa^2)}\exp\!\Big(
            -\frac{\sqrt2}{\sigma\kappa}(y-\mu)^+ - \frac{\sqrt2\kappa}{\sigma}(\mu-y)^+\Big)

    ``loc`` is its quantile at level ``1 / (1 + kappa**2)``, and ``kappa > 1`` skews it to the
    right: ``kappa`` is the inverse of the one in ``scipy.stats.laplace_asymmetric``.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import AsymmetricLaplace
        >>> d = AsymmetricLaplace(torch.tensor(0.0), torch.tensor(1.0), kappa=torch.tensor(2.0))
        >>> round(float(d.cdf(torch.tensor(0.0))), 2)  # loc is the 1 / (1 + kappa**2) quantile
        0.2
    """

    loc: Tensor
    scale: Tensor
    kappa: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "kappa": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, kappa: _Param, validate_args: Optional[bool] = None
    ) -> None:
        super().__init__(loc, scale, kappa, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * (self.kappa - 1.0 / self.kappa) / _SQRT2

    @property
    def variance(self) -> Tensor:
        k2 = self.kappa.square()
        return self.scale.square() * (1.0 + k2.square()) / (2.0 * k2)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        kappa, sigma = self.kappa, self.scale
        u = value - self.loc
        rate = torch.where(u >= 0.0, 1.0 / kappa, kappa) * (_SQRT2 / sigma)
        log_norm = (
            math.log(_SQRT2) + torch.log(kappa) - torch.log(sigma) - torch.log1p(kappa * kappa)
        )
        return log_norm - rate * torch.abs(u)

    def cdf(self, value: Tensor) -> Tensor:
        # P(Y < loc) = 1 / (1 + kappa^2); rates sqrt2 kappa / sigma below the location
        # and sqrt2 / (sigma kappa) above it.
        kappa, sigma = self.kappa, self.scale
        k2 = kappa.square()
        u = value - self.loc
        below = torch.exp(_SQRT2 * kappa / sigma * u.clamp(max=0.0)) / (1.0 + k2)
        above = 1.0 - k2 / (1.0 + k2) * torch.exp(-_SQRT2 / (sigma * kappa) * u.clamp(min=0.0))
        return torch.where(u < 0.0, below, above)

    def icdf(self, value: Tensor) -> Tensor:
        kappa, sigma = self.kappa, self.scale
        k2 = kappa.square()
        p0 = 1.0 / (1.0 + k2)
        low = self.loc + sigma / (_SQRT2 * kappa) * torch.log(value * (1.0 + k2))
        high = self.loc - sigma * kappa / _SQRT2 * torch.log((1.0 - value) * (1.0 + k2) / k2)
        return torch.where(value < p0, low, high)


class ZeroInflatedPoisson(_Family):
    r"""Zero-inflated Poisson: an extra zero with probability ``sigmoid(gate_logits)``.

    .. math::
        \Pr(y) = \pi\, \mathbf 1\{y = 0\} + (1 - \pi)\, \frac{\lambda^y e^{-\lambda}}{y!},
        \qquad \pi = \operatorname{sigmoid}(\text{gate\_logits})

    Examples:
        >>> import torch
        >>> from torchregress.distributions import ZeroInflatedPoisson
        >>> d = ZeroInflatedPoisson(rate=torch.tensor(3.0), gate_logits=torch.tensor(0.0))
        >>> round(
        ...     float(d.log_prob(torch.tensor(0.0)).exp()), 3
        ... )  # 0.5 structural + 0.5 * exp(-3)
        0.525
    """

    rate: Tensor
    gate_logits: Tensor

    arg_constraints = {"rate": constraints.nonnegative, "gate_logits": constraints.real}
    support = constraints.nonnegative_integer
    has_rsample = False

    def __init__(
        self, rate: _Param, gate_logits: _Param, validate_args: Optional[bool] = None
    ) -> None:
        super().__init__(rate, gate_logits, validate_args=validate_args)

    @property
    def gate(self) -> Tensor:
        return torch.sigmoid(self.gate_logits)

    @property
    def mean(self) -> Tensor:
        return (1.0 - self.gate) * self.rate

    @property
    def variance(self) -> Tensor:
        return (1.0 - self.gate) * self.rate * (1.0 + self.gate * self.rate)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        log_pi = F.logsigmoid(self.gate_logits)
        log_1m_pi = F.logsigmoid(-self.gate_logits)
        rate = self.rate
        log_rate = torch.log(rate)
        zero = torch.logaddexp(log_pi, log_1m_pi - rate)
        value_safe = torch.where(value > 0, value, torch.ones_like(value))
        log_rate_safe = torch.where(value > 0, log_rate, torch.zeros_like(log_rate))
        nonzero = log_1m_pi - rate + value * log_rate_safe - torch.lgamma(value_safe + 1.0)
        return torch.where(value == 0, zero, nonzero)

    def cdf(self, value: Tensor) -> Tensor:
        k = value.floor()
        below = torch.special.gammaincc(k.clamp_min(0.0) + 1.0, self.rate)
        return torch.where(k < 0, 0.0, self.gate + (1.0 - self.gate) * below)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        with torch.no_grad():
            counts = torch.poisson(self.rate.expand(shape))
            keep = torch.rand(shape, dtype=self.rate.dtype, device=self.rate.device) >= self.gate
            return counts * keep

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        raise NotImplementedError("ZeroInflatedPoisson is discrete and has no rsample")
