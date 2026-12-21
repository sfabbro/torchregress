r"""Five operators on predictive distributions.

:func:`mixture`, :func:`convolve`, :func:`censor`, :func:`truncate` and
:func:`marginal` each take and return a :class:`torch.distributions.Distribution`.
Where a closed form exists the result is an ordinary torch family; otherwise it
is a small wrapper (:class:`Mixture`, :class:`Convolved`, :class:`Censored`,
:class:`Truncated`) that every loss, metric and the CRPS registry accepts.

Training with known label noise and upper limits then reads::

    nll(censor(convolve(model(x), Normal(0.0, sigma)), low=limit), y)

where ``y = limit`` on rows that only have an upper limit and ``limit = -inf``
elsewhere. With Gaussian families this is the extreme-deconvolution likelihood
(Bovy, Hogg & Roweis 2011): the network learns the noise-free distribution.

References:
- Bovy, Hogg & Roweis (2011), Ann. Appl. Stat. 5, 1657-1677 (extreme deconvolution).
- Jordan, Krueger & Lerch (2019), J. Stat. Softw. 90(12) (censored and truncated
  CRPS, as in ``scoringRules``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Optional, Union, cast

import numpy as np
import torch
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import (
    Categorical,
    Distribution,
    Independent,
    Laplace,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    StudentT,
    constraints,
)

from ._special import _icdf_by_bisection, _log1mexp, _student_t_log_cdf_vec
from .crps import register_crps
from .empirical import Empirical
from .pytree import _map_params, _reference_tensor, _register
from .student_t_mixture import StudentTMixture

__all__ = [
    "Censored",
    "Convolved",
    "Mixture",
    "Truncated",
    "censor",
    "convolve",
    "marginal",
    "mixture",
    "truncate",
]

_Bound = Union[Tensor, float, None]
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


_ref = _reference_tensor


def _event_axis(d: Distribution) -> int:
    """Axis of a component stack inside ``[*batch, K, *event]`` values."""
    return -1 - len(d.event_shape)


# ---------------------------------------------------------------------------
# mixture
# ---------------------------------------------------------------------------

_Mixer = Callable[[list[Distribution], Optional[Tensor]], Distribution]
# Mixtures of types defined elsewhere (joint predictives, per-target marginals),
# registered by their modules.
_MIXTURES: dict[type, _Mixer] = {}


def _register_mixture(cls: type) -> Callable[[_Mixer], _Mixer]:
    """Mix a list of ``cls`` instances (subclasses included) with the decorated function."""

    def decorator(fn: _Mixer) -> _Mixer:
        _MIXTURES[cls] = fn
        return fn

    return decorator


def mixture(
    components: Union[Distribution, Sequence[Distribution]],
    logits: Optional[Tensor] = None,
    *,
    dim: Optional[int] = None,
) -> Distribution:
    """Mixture of predictive distributions.

    Args:
        components: Distributions with the same event shape (batch shapes
            broadcast), or one distribution whose batch axis ``dim`` indexes the
            components, such as the output of a ``vmap`` ensemble.
        logits: Mixture weights as logits, shape ``[K]`` or ``[*batch, K]``.
            Default: equal weights.
        dim: The component axis when ``components`` is one distribution.

    Returns:
        A :class:`~torch.distributions.MixtureSameFamily` when every component has
        the same family and parameter layout, otherwise a ``Mixture``. A list of
        :class:`~torchregress.joint.JointPredictive` gives their joint mixture (a
        stacked ensemble, ``joint.predictive.MixtureJoint``), and a list of
        :class:`~torchregress.joint.GaussianMarginals` the per-target Gaussian
        mixtures ``joint.marginals.MixtureMarginals``, with logits ``[K]`` or
        ``[n, d, K]``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal, StudentT
        >>> from torchregress.distributions import mixture
        >>> members = Normal(torch.randn(5, 3), torch.ones(5, 3))  # 5 members, 3 rows
        >>> mixture(members, dim=0).batch_shape
        torch.Size([3])
        >>> type(mixture([Normal(0.0, 1.0), StudentT(3.0)])).__name__
        'Mixture'
    """
    if isinstance(components, Distribution):
        if any(isinstance(components, cls) for cls in _MIXTURES):
            raise ValueError(f"pass a list of {type(components).__name__} components")
        if dim is None:
            raise ValueError("pass dim= to mix along a batch axis of one distribution")
        nb = len(components.batch_shape)
        if not -nb <= dim < nb:
            raise ValueError(
                f"dim={dim} is not a batch axis of batch shape {components.batch_shape}"
            )
        axis = dim % nb
        return _same_family(_map_params(lambda t: t.movedim(axis, nb - 1), components), logits)
    if dim is not None:
        raise ValueError("dim= is for one distribution with a component axis")
    comps = list(components)
    if not comps:
        raise ValueError("mixture needs at least one component")
    for cls, mix in _MIXTURES.items():
        if all(isinstance(c, cls) for c in comps):
            return mix(comps, logits)
    event = comps[0].event_shape
    if any(c.event_shape != event for c in comps):
        raise ValueError("mixture components need the same event shape")
    batch = torch.broadcast_shapes(*(c.batch_shape for c in comps))
    comps = [c if c.batch_shape == batch else c.expand(batch) for c in comps]
    first = _pytree.tree_structure(comps[0])
    if type(comps[0]) in _pytree.SUPPORTED_NODES and all(
        _pytree.tree_structure(c) == first for c in comps[1:]
    ):
        try:
            stacked = _map_params(lambda *t: torch.stack(t, dim=len(batch)), *comps)
        except RuntimeError:  # same layout, different parameter sizes
            pass
        else:
            return _same_family(stacked, logits)
    return Mixture(comps, logits)


def _mixture_reference(components: Sequence[Distribution], logits: Optional[Tensor]) -> Tensor:
    """A tensor with the mixture's dtype and device: from a component, else the logits,
    else one draw (a flow from another library declares neither its dtype nor a mean)."""
    for c in components:
        try:
            return _ref(c)
        except NotImplementedError:
            continue
    if isinstance(logits, Tensor) and logits.is_floating_point():
        return logits
    with torch.no_grad():
        return components[0].sample()


def _weights(logits: Optional[Tensor], batch: tuple[int, ...], k: int, ref: Tensor) -> Tensor:
    if logits is None:
        return torch.zeros(batch + (k,), dtype=ref.dtype, device=ref.device)
    logits = torch.as_tensor(logits, dtype=ref.dtype, device=ref.device)
    if logits.dim() == 0 or logits.shape[-1] != k:
        raise ValueError(f"logits needs {k} entries on its last axis, got {tuple(logits.shape)}")
    shape = torch.broadcast_shapes(batch, logits.shape[:-1])
    return logits.expand(shape + (k,))


def _same_family(components: Distribution, logits: Optional[Tensor]) -> MixtureSameFamily:
    batch, k = components.batch_shape[:-1], components.batch_shape[-1]
    weights = _weights(logits, batch, k, _ref(components))
    if weights.shape[:-1] != batch:
        components = components.expand(weights.shape[:-1] + (k,))
    mix = Categorical(logits=weights, validate_args=False)
    return MixtureSameFamily(mix, components, validate_args=False)


class Mixture(Distribution):
    """Finite mixture of distributions of different families.

    Built by :func:`mixture` when the components cannot be stacked into one
    :class:`~torch.distributions.MixtureSameFamily`. ``icdf`` is by bisection.

    Args:
        components: Distributions with equal batch and event shapes.
        logits: Mixture weights as logits, ``[K]`` or ``[*batch, K]``.
    """

    arg_constraints: dict = {}

    def __init__(
        self,
        components: Sequence[Distribution],
        logits: Optional[Tensor] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        self.components = list(components)
        if not self.components:
            raise ValueError("Mixture needs at least one component")
        batch, event = self.components[0].batch_shape, self.components[0].event_shape
        if any(c.batch_shape != batch or c.event_shape != event for c in self.components):
            raise ValueError("Mixture components need equal batch and event shapes")
        k = len(self.components)
        weights = _weights(logits, batch, k, _mixture_reference(self.components, logits))
        if weights.shape[:-1] != batch:
            raise ValueError("logits must broadcast to the components' batch shape")
        self.logits = weights - weights.logsumexp(-1, keepdim=True)
        super().__init__(batch, event, validate_args=False)

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return False

    @property
    def support(self) -> constraints.Constraint:  # type: ignore[override]
        """The components' support when all of them are discrete, else the real line."""
        supports = [c.support for c in self.components]
        if all(s is not None and s.is_discrete for s in supports):
            return supports[0]
        return constraints.real

    @property
    def probs(self) -> Tensor:
        return self.logits.exp()

    def _stack(self, values: Sequence[Tensor]) -> Tensor:
        return torch.stack(list(values), dim=_event_axis(self))

    def _weighted(self, values: Tensor) -> Tensor:
        w = self.probs.reshape(self.probs.shape + (1,) * len(self.event_shape))
        return (w * values).sum(_event_axis(self))

    @property
    def mean(self) -> Tensor:
        return self._weighted(self._stack([c.mean for c in self.components]))

    @property
    def variance(self) -> Tensor:
        means = self._stack([c.mean for c in self.components])
        second = self._stack([c.variance + c.mean.square() for c in self.components])
        return self._weighted(second) - self._weighted(means).square()

    def log_prob(self, value: Tensor) -> Tensor:
        lp = torch.stack([c.log_prob(value) for c in self.components], dim=-1)
        return torch.logsumexp(self.logits + lp, dim=-1)

    def cdf(self, value: Tensor) -> Tensor:
        if self.event_shape:
            raise NotImplementedError("cdf is defined for a scalar event only")
        cdfs = torch.stack([_cdf(c, value) for c in self.components], -1)
        return (self.probs * cdfs).sum(-1)

    def icdf(self, value: Tensor) -> Tensor:
        ref = self.logits
        q = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
        return _icdf_by_bisection(self, q.expand(torch.broadcast_shapes(q.shape, self.batch_shape)))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        sample_shape = torch.Size(sample_shape)
        with torch.no_grad():
            idx = Categorical(logits=self.logits, validate_args=False).sample(sample_shape)
            draws = self._stack([c.sample(sample_shape) for c in self.components])
            idx = idx.reshape(idx.shape + (1,) * (len(self.event_shape) + 1))
            idx = idx.expand(idx.shape[: -len(self.event_shape) - 1] + (1,) + self.event_shape)
            return draws.gather(_event_axis(self), idx).squeeze(_event_axis(self))


# ---------------------------------------------------------------------------
# convolve
# ---------------------------------------------------------------------------

_Conv = Callable[[Any, Any], Optional[Distribution]]
_CONVOLUTIONS: dict[tuple[type, type], _Conv] = {}


def _register_convolution(type_d: type, type_e: type) -> Callable[[_Conv], _Conv]:
    def decorator(fn: _Conv) -> _Conv:
        _CONVOLUTIONS[(type_d, type_e)] = fn
        _CONVOLUTIONS.setdefault((type_e, type_d), lambda d, e: fn(e, d))
        return fn

    return decorator


def _closed_convolution(d: Distribution, e: Distribution) -> Optional[Distribution]:
    fn = _CONVOLUTIONS.get((type(d), type(e)))
    return None if fn is None else fn(d, e)


def _diag_normal(d: Distribution) -> Optional[Normal]:
    """The Normal base of ``Independent(Normal, 1)``."""
    if type(d) is Independent and d.reinterpreted_batch_ndims == 1:
        base = d.base_dist
        if type(base) is Normal:
            return base
    return None


@_register_convolution(Normal, Normal)
def _conv_normal(d: Normal, e: Normal) -> Normal:
    scale = torch.sqrt(d.scale.square() + e.scale.square())
    return Normal(d.loc + e.loc, scale, validate_args=False)


@_register_convolution(MultivariateNormal, MultivariateNormal)
def _conv_mvn(d: MultivariateNormal, e: MultivariateNormal) -> MultivariateNormal:
    cov = cast(Tensor, d.covariance_matrix) + cast(Tensor, e.covariance_matrix)
    return MultivariateNormal(d.loc + e.loc, covariance_matrix=cov, validate_args=False)


@_register_convolution(MultivariateNormal, Independent)
def _conv_mvn_diag(d: MultivariateNormal, e: Independent) -> Optional[Distribution]:
    base = _diag_normal(e)
    if base is None:
        return None
    var = base.scale.square()
    cov = cast(Tensor, d.covariance_matrix) + torch.diag_embed(var).to(
        device=var.device, dtype=var.dtype
    )
    return MultivariateNormal(d.loc + base.loc, covariance_matrix=cov, validate_args=False)


@_register_convolution(LowRankMultivariateNormal, Independent)
def _conv_lowrank_diag(d: LowRankMultivariateNormal, e: Independent) -> Optional[Distribution]:
    base = _diag_normal(e)
    if base is None:
        return None
    return LowRankMultivariateNormal(
        d.loc + base.loc, d.cov_factor, d.cov_diag + base.scale.square(), validate_args=False
    )


@_register_convolution(Independent, Independent)
def _conv_independent(d: Independent, e: Independent) -> Optional[Distribution]:
    if d.reinterpreted_batch_ndims != e.reinterpreted_batch_ndims:
        return None
    inner = _closed_convolution(d.base_dist, e.base_dist)
    if inner is None:
        return None
    return Independent(inner, d.reinterpreted_batch_ndims, validate_args=False)


def _conv_mixture(d: MixtureSameFamily, e: Distribution) -> Optional[Distribution]:
    """Mixture + noise: every component convolved with the same noise."""
    nb = len(e.batch_shape)
    noise = _map_params(lambda t: t.unsqueeze(nb), e)  # a component axis of size 1
    comp = _closed_convolution(d.component_distribution, noise)
    if comp is None:
        return None
    return MixtureSameFamily(d.mixture_distribution, comp, validate_args=False)


for _noise_type in (Normal, MultivariateNormal, Independent):
    _CONVOLUTIONS[(MixtureSameFamily, _noise_type)] = _conv_mixture


def _conv_t_mixture(d: StudentTMixture, e: Distribution) -> Optional[Distribution]:
    """A Gaussian-component :class:`StudentTMixture` (an MDN head) + Gaussian noise.

    Every component's scale matrix gains the noise covariance; Student-t
    components have no closed form and return ``None``.
    """
    # The family depends on the values of df: under torch.compile take the general path.
    if torch.compiler.is_compiling() or not bool(torch.isinf(d.df).all()):
        return None
    diag = _diag_normal(e)
    if diag is not None:
        loc = d.loc + diag.loc.unsqueeze(-2)  # the noise is the same for every component
        var = diag.scale.square().unsqueeze(-2)
        if d._form == "diag":
            scale = torch.sqrt(d._factor.square() + var)
            return StudentTMixture(d.log_weights, loc, scale_diag=scale, validate_args=False)
        noise_cov = torch.diag_embed(var).to(device=var.device, dtype=var.dtype)
    elif type(e) is MultivariateNormal:
        loc = d.loc + e.loc.unsqueeze(-2)
        noise_cov = cast(Tensor, e.covariance_matrix).unsqueeze(-3)
    else:
        return None
    tril = d.scale_tril
    cov = tril @ tril.transpose(-1, -2) + noise_cov
    return StudentTMixture(
        d.log_weights, loc, scale_tril=torch.linalg.cholesky(cov), validate_args=False
    )


for _noise_type in (MultivariateNormal, Independent):
    _CONVOLUTIONS[(StudentTMixture, _noise_type)] = _conv_t_mixture
    _CONVOLUTIONS[(_noise_type, StudentTMixture)] = lambda d, e: _conv_t_mixture(e, d)


_GH_NODES: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gauss_hermite(n: int, like: Tensor) -> tuple[Tensor, Tensor]:
    """Nodes and log weights of ``n``-point Gauss-Hermite quadrature for
    ``E[g(Z)]``, ``Z ~ N(0, 1)``."""
    if n not in _GH_NODES:
        x, w = np.polynomial.hermite.hermgauss(n)
        _GH_NODES[n] = (math.sqrt(2.0) * x, np.log(w) - 0.5 * math.log(math.pi))
    x, logw = _GH_NODES[n]
    return (
        torch.as_tensor(x, dtype=like.dtype, device=like.device),
        torch.as_tensor(logw, dtype=like.dtype, device=like.device),
    )


def convolve(
    dist: Distribution,
    noise: Distribution,
    *,
    n_points: int = 32,
    n_samples: Optional[int] = None,
) -> Distribution:
    """Distribution of ``y = f + e`` for independent ``f ~ dist`` and ``e ~ noise``.

    With ``noise`` the known measurement error of each label, training on the
    result fits ``dist`` to the noise-free target.

    Exact (an ordinary torch family) for Normal + Normal, multivariate Normal +
    multivariate Normal or diagonal Normal, low-rank multivariate Normal +
    diagonal Normal, a Gaussian mixture + Gaussian noise, and ``Independent`` of
    these. Otherwise a :class:`Convolved`: with a scalar event and Normal noise its
    density and CDF use ``n_points``-point Gauss-Hermite quadrature over the noise,
    accurate while the density of ``dist`` changes little within the noise width;
    for any other pair, ``n_samples`` noise draws estimate them.

    Args:
        dist: Predictive distribution of the noise-free target.
        noise: Noise distribution; its batch shape broadcasts against ``dist``'s.
        n_points: Quadrature nodes for the scalar Gaussian-noise case.
        n_samples: Monte Carlo draws, needed when neither a closed form nor
            quadrature applies.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import convolve
        >>> convolve(Normal(0.0, 3.0), Normal(0.0, 4.0)).scale
        tensor(5.)
    """
    if dist.event_shape != noise.event_shape:
        raise ValueError(
            f"dist and noise need the same event shape, got {dist.event_shape} and "
            f"{noise.event_shape}"
        )
    exact = _closed_convolution(dist, noise)
    if exact is not None:
        return exact
    return Convolved(dist, noise, n_points=n_points, n_samples=n_samples)


class Convolved(Distribution):
    """``f + e`` for independent ``f ~ base`` and ``e ~ noise``, without a closed form.

    Built by :func:`convolve`. Scalar events with Normal noise use Gauss-Hermite
    quadrature over the noise; other cases average over ``n_samples`` noise draws.
    """

    arg_constraints: dict = {}
    support = constraints.real

    def __init__(
        self,
        base: Distribution,
        noise: Distribution,
        n_points: int = 32,
        n_samples: Optional[int] = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        batch = torch.broadcast_shapes(base.batch_shape, noise.batch_shape)
        self.base = base if base.batch_shape == batch else base.expand(batch)
        self.noise = noise if noise.batch_shape == batch else noise.expand(batch)
        self.n_points = int(n_points)
        self.n_samples = None if n_samples is None else int(n_samples)
        if not self._quadrature and self.n_samples is None:
            raise ValueError(
                f"no closed form for {type(base).__name__} + {type(noise).__name__}; pass "
                "n_samples= to estimate the density from that many noise draws"
            )
        super().__init__(batch, base.event_shape, validate_args=False)

    @property
    def _quadrature(self) -> bool:
        """Gaussian noise on one coordinate: a scalar event, or an event of one element
        (a flow over a single target) with ``Independent(Normal)`` noise."""
        if type(self.noise) is Normal:
            return not self.base.event_shape
        return self.base.event_shape.numel() == 1 and _diag_normal(self.noise) is not None

    def _noise_normal(self) -> Normal:
        noise = self.noise if type(self.noise) is Normal else _diag_normal(self.noise)
        assert noise is not None
        return noise

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return bool(self.base.has_rsample and self.noise.has_rsample)

    @property
    def mean(self) -> Tensor:
        return self.base.mean + self.noise.mean

    @property
    def variance(self) -> Tensor:
        return self.base.variance + self.noise.variance

    def _shifts(self) -> tuple[Tensor, Tensor]:
        """Noise values ``[J, *batch]`` and their log weights ``[J, 1, ...]``."""
        if self._quadrature:
            noise = self._noise_normal()
            x, logw = _gauss_hermite(self.n_points, noise.loc)
            x = x.reshape((-1,) + (1,) * noise.loc.dim())
            e = noise.loc + noise.scale * x
            return e, logw.reshape(x.shape)
        assert self.n_samples is not None
        e = self.noise.sample(torch.Size([self.n_samples]))
        logw = torch.full((self.n_samples,), -math.log(self.n_samples), dtype=e.dtype)
        return e, logw.to(e.device).reshape((-1,) + (1,) * (e.dim() - 1))

    def _shifted(self, value: Tensor) -> tuple[Tensor, Tensor]:
        e, logw = self._shifts()
        value = torch.as_tensor(value, dtype=e.dtype, device=e.device)
        extra = value.dim() - len(self.batch_shape) - len(self.event_shape)
        if extra > 0:  # sample axes of value go after the node axis
            e = e.reshape(e.shape[:1] + (1,) * extra + e.shape[1:])
            logw = logw.reshape(logw.shape[:1] + (1,) * extra + logw.shape[1:])
        return value.unsqueeze(0) - e, logw

    def log_prob(self, value: Tensor) -> Tensor:
        shifted, logw = self._shifted(value)
        lp = self.base.log_prob(shifted)
        logw = logw.reshape(logw.shape[: lp.dim()]) if logw.dim() > lp.dim() else logw
        return torch.logsumexp(lp + logw, dim=0)

    def cdf(self, value: Tensor) -> Tensor:
        if self.event_shape:
            raise NotImplementedError("cdf is defined for a scalar event only")
        shifted, logw = self._shifted(value)
        return (_cdf(self.base, shifted) * logw.exp()).sum(0)

    def icdf(self, value: Tensor) -> Tensor:
        ref = _ref(self.base)
        q = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
        return _icdf_by_bisection(self, q.expand(torch.broadcast_shapes(q.shape, self.batch_shape)))

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self.base.rsample(sample_shape) + self.noise.rsample(sample_shape)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.base.sample(sample_shape) + self.noise.sample(sample_shape)


# ---------------------------------------------------------------------------
# censor and truncate
# ---------------------------------------------------------------------------


def _log_cdf_standard(d: Distribution, z: Tensor) -> Tensor:
    """``log F`` at standardized ``z`` for Normal, Student-t and Laplace."""
    if type(d) is Normal:
        return torch.special.log_ndtr(z)
    if type(d) is StudentT:
        df, zb = torch.broadcast_tensors(d.df, z)
        return _student_t_log_cdf_vec(zb, df).to(z.dtype)
    neg, pos = z.clamp(max=0.0), z.clamp(min=0.0)  # Laplace
    return torch.where(z < 0, neg - math.log(2.0), torch.log1p(-0.5 * torch.exp(-pos)))


_SYMMETRIC = (Normal, StudentT, Laplace)


def _log_cdf(d: Distribution, x: Tensor) -> Tensor:
    """``log F(x)``, accurate in the lower tail for Normal, Student-t and Laplace."""
    if type(d) in _SYMMETRIC:
        return _log_cdf_standard(d, (x - d.loc) / d.scale)
    c = d.cdf(x)
    return torch.log(c.clamp_min(torch.finfo(c.dtype).tiny))


def _log_sf(d: Distribution, x: Tensor) -> Tensor:
    """``log(1 - F(x))``, accurate in the upper tail for Normal, Student-t and Laplace."""
    if type(d) in _SYMMETRIC:
        return _log_cdf_standard(d, (d.loc - x) / d.scale)
    c = d.cdf(x)
    return torch.log((1.0 - c).clamp_min(torch.finfo(c.dtype).tiny))


def _cdf(d: Distribution, x: Tensor) -> Tensor:
    """``d.cdf(x)``, also for torch's ``StudentT``, which has none, and for mixtures of
    univariate components without one."""
    if type(d) is StudentT:
        return _log_cdf(d, x).exp()
    if isinstance(d, MixtureSameFamily) and not d.event_shape:
        each = _cdf(d.component_distribution, x.unsqueeze(-1))
        return (each * cast(Tensor, d.mixture_distribution.probs)).sum(-1)
    return d.cdf(x)


def _bound(value: _Bound, ref: Tensor) -> Optional[Tensor]:
    if value is None:
        return None
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


class _Bounded(Distribution):
    """Shared plumbing: a univariate base and optional per-row bounds."""

    arg_constraints: dict = {}
    support = constraints.real

    def __init__(self, base: Distribution, low: _Bound, high: _Bound) -> None:
        if base.event_shape:
            raise ValueError(
                f"{type(self).__name__} needs a scalar event; for vector targets apply it to "
                "the base of an Independent distribution"
            )
        if low is None and high is None:
            raise ValueError("give low=, high= or both")
        ref = _ref(base)
        lo, hi = _bound(low, ref), _bound(high, ref)
        shapes = [base.batch_shape] + [b.shape for b in (lo, hi) if b is not None]
        batch = torch.broadcast_shapes(*shapes)
        self.base = base if base.batch_shape == batch else base.expand(batch)
        self.low = None if lo is None else lo.expand(batch)
        self.high = None if hi is None else hi.expand(batch)
        super().__init__(batch, validate_args=False)

    def _value(self, value: Tensor) -> Tensor:
        ref = self.low if self.low is not None else self.high
        assert ref is not None
        return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)

    def _clamp(self, x: Tensor) -> Tensor:
        if self.low is not None:
            x = torch.maximum(x, self.low)
        if self.high is not None:
            x = torch.minimum(x, self.high)
        return x

    def _bracket(self, side: int) -> Tensor:
        """A finite bisection end: the bound, or 10 base standard deviations out."""
        bound = self.low if side < 0 else self.high
        with torch.no_grad():
            # torch.compile cannot branch on the bound's values: it takes the general case
            if (
                bound is not None
                and not torch.compiler.is_compiling()
                and bool(torch.isfinite(bound).all())
            ):
                return bound
            mean, std = self.base.mean, self.base.stddev
            far = mean + side * 10.0 * std
            return far if bound is None else torch.where(torch.isfinite(bound), bound, far)


def censor(dist: Distribution, low: _Bound = None, high: _Bound = None) -> Distribution:
    """``dist`` with values below ``low`` reported at ``low`` and above ``high`` at ``high``.

    The bounds carry point masses ``F(low)`` and ``1 - F(high)``: an upper limit
    (only ``y <= limit`` is known) is a row with ``low=limit`` and ``y = limit``,
    a saturated value one with ``high=level`` and ``y = level``. Bounds are per
    row (they broadcast against the batch shape); ``-inf``/``inf`` means none.
    ``log_prob`` is the censored log-likelihood: the log density between the
    bounds and the log mass at them. ``Independent`` distributions are censored
    component by component.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import censor
        >>> d = censor(Normal(torch.zeros(2), torch.ones(2)), low=torch.tensor([0.0, -torch.inf]))
        >>> d.log_prob(torch.tensor([0.0, 0.0]))  # log 0.5, then the log density at 0
        tensor([-0.6931, -0.9189])
    """
    if type(dist) is Independent:
        inner = censor(dist.base_dist, low, high)
        return Independent(inner, dist.reinterpreted_batch_ndims, validate_args=False)
    return Censored(dist, low, high)


class Censored(_Bounded):
    """A univariate ``base`` censored to ``[low, high]`` (built by :func:`censor`)."""

    def __init__(
        self,
        base: Distribution,
        low: _Bound = None,
        high: _Bound = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        super().__init__(base, low, high)

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return bool(self.base.has_rsample)

    def log_prob(self, value: Tensor) -> Tensor:
        value = self._value(value)
        lp = self.base.log_prob(self._clamp(value))
        if self.low is not None:
            at = value <= self.low
            lp = torch.where(at, _log_cdf(self.base, torch.where(at, self.low, value)), lp)
        if self.high is not None:
            at = value >= self.high
            lp = torch.where(at, _log_sf(self.base, torch.where(at, self.high, value)), lp)
        return lp

    def cdf(self, value: Tensor) -> Tensor:
        value = self._value(value)
        c = _cdf(self.base, self._clamp(value))
        if self.low is not None:
            c = torch.where(value < self.low, torch.zeros_like(c), c)
        if self.high is not None:
            c = torch.where(value >= self.high, torch.ones_like(c), c)
        return c

    def icdf(self, value: Tensor) -> Tensor:
        q = self._value(value)
        try:
            x = self.base.icdf(q)
        except NotImplementedError:
            # The base quantile, clamped: the point masses at the bounds have no
            # density, so bisecting the censored CDF would give them a wrong gradient.
            x = _icdf_by_bisection(
                self.base,
                q.expand(torch.broadcast_shapes(q.shape, self.batch_shape)),
                lo=self._bracket(-1),
                hi=self._bracket(1),
                cdf=lambda v: _cdf(self.base, v),
            )
        return self._clamp(x)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self._clamp(self.base.rsample(sample_shape))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self._clamp(self.base.sample(sample_shape))


def truncate(dist: Distribution, low: _Bound = None, high: _Bound = None) -> Distribution:
    """``dist`` restricted to ``[low, high]`` and renormalised.

    Use it when rows outside the bounds were never observed (selection in the
    likelihood). Bounds are per row; ``-inf``/``inf`` means none. Sampling needs
    ``icdf`` (bisection on ``cdf`` otherwise, without gradients). ``Independent``
    distributions are truncated component by component.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import truncate
        >>> d = truncate(Normal(0.0, 1.0), low=0.0)  # half-normal
        >>> d.log_prob(torch.tensor(0.5)), d.mean
        (tensor(-0.3508), tensor(0.7979))
    """
    if type(dist) is Independent:
        inner = truncate(dist.base_dist, low, high)
        return Independent(inner, dist.reinterpreted_batch_ndims, validate_args=False)
    return Truncated(dist, low, high)


def _log_interval_mass(d: Distribution, low: Optional[Tensor], high: Optional[Tensor]) -> Tensor:
    """``log(F(high) - F(low))``, from whichever tail keeps the precision.

    Infinite bounds are swapped for finite stand-ins before any log-CDF is
    evaluated, so no gradient passes through ``log F(-inf)``.
    """
    ref = low if low is not None else high
    assert ref is not None
    lo = torch.full_like(ref, -math.inf) if low is None else low
    hi = torch.full_like(ref, math.inf) if high is None else high
    lo_inf, hi_inf = torch.isinf(lo), torch.isinf(hi)
    lo_s = torch.where(lo_inf, torch.where(hi_inf, torch.zeros_like(hi), hi - 1.0), lo)
    hi_s = torch.where(hi_inf, lo_s + 1.0, hi)
    la, lb = _log_cdf(d, lo_s), _log_cdf(d, hi_s)
    sa, sb = _log_sf(d, lo_s), _log_sf(d, hi_s)
    cap = -torch.finfo(la.dtype).eps
    lower = lb + _log1mexp((la - lb).clamp(max=cap))
    upper = sa + _log1mexp((sb - sa).clamp(max=cap))
    both = torch.where(lb < sa, lower, upper)
    out = torch.where(lo_inf, lb, torch.where(hi_inf, sa, both))
    return torch.where(lo_inf & hi_inf, torch.zeros_like(out), out)


class Truncated(_Bounded):
    """A univariate ``base`` truncated to ``[low, high]`` (built by :func:`truncate`)."""

    def __init__(
        self,
        base: Distribution,
        low: _Bound = None,
        high: _Bound = None,
        validate_args: Optional[bool] = None,
    ) -> None:
        super().__init__(base, low, high)

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return True

    @property
    def log_mass(self) -> Tensor:
        """``log(F(high) - F(low))`` of the base."""
        return _log_interval_mass(self.base, self.low, self.high)

    def _inside(self, value: Tensor) -> Tensor:
        inside = torch.ones_like(value, dtype=torch.bool)
        if self.low is not None:
            inside = inside & (value >= self.low)
        if self.high is not None:
            inside = inside & (value <= self.high)
        return inside

    def log_prob(self, value: Tensor) -> Tensor:
        value = self._value(value)
        lp = self.base.log_prob(self._clamp(value)) - self.log_mass
        return torch.where(self._inside(value), lp, torch.full_like(lp, -math.inf))

    def _cdf_low(self) -> Tensor:
        if self.low is None:
            ref = self.high
            assert ref is not None
            return torch.zeros(self.batch_shape, dtype=ref.dtype, device=ref.device)
        inf = torch.isinf(self.low)
        finite = torch.where(inf, self._bracket(-1), self.low)
        return torch.where(inf, torch.zeros_like(self.low), _cdf(self.base, finite))

    def cdf(self, value: Tensor) -> Tensor:
        value = self._value(value)
        c = (_cdf(self.base, self._clamp(value)) - self._cdf_low()) / self.log_mass.exp()
        return self._clamp_unit(c, value)

    def _clamp_unit(self, c: Tensor, value: Tensor) -> Tensor:
        c = c.clamp(0.0, 1.0)
        if self.low is not None:
            c = torch.where(value < self.low, torch.zeros_like(c), c)
        if self.high is not None:
            c = torch.where(value > self.high, torch.ones_like(c), c)
        return c

    def icdf(self, value: Tensor) -> Tensor:
        q = self._value(value)
        try:
            x = self.base.icdf(self._cdf_low() + q * self.log_mass.exp())
        except NotImplementedError:
            shape = torch.broadcast_shapes(q.shape, self.batch_shape)
            x = _icdf_by_bisection(self, q.expand(shape), lo=self._bracket(-1), hi=self._bracket(1))
        return self._clamp(x)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        ref = self.low if self.low is not None else self.high
        assert ref is not None
        u = torch.rand(shape, dtype=ref.dtype, device=ref.device)
        return self.icdf(u)

    @property
    def mean(self) -> Tensor:
        if type(self.base) is not Normal:
            raise NotImplementedError("Truncated.mean is closed-form for a Normal base only")
        a, b, z = self._standard_bounds()
        pa, pb = _phi_or_zero(a), _phi_or_zero(b)
        return self.base.loc + self.base.scale * (pa - pb) / z

    @property
    def variance(self) -> Tensor:
        if type(self.base) is not Normal:
            raise NotImplementedError("Truncated.variance is closed-form for a Normal base only")
        a, b, z = self._standard_bounds()
        pa, pb = _phi_or_zero(a), _phi_or_zero(b)
        ta, tb = _t_phi_or_zero(a), _t_phi_or_zero(b)
        ratio = (pa - pb) / z
        return self.base.scale.square() * (1.0 + (ta - tb) / z - ratio.square())

    def _standard_bounds(self) -> tuple[Tensor, Tensor, Tensor]:
        loc, scale = self.base.loc, self.base.scale
        a = torch.full_like(loc, -math.inf) if self.low is None else (self.low - loc) / scale
        b = torch.full_like(loc, math.inf) if self.high is None else (self.high - loc) / scale
        return a, b, self.log_mass.exp()


def _phi_or_zero(z: Tensor) -> Tensor:
    finite = torch.where(torch.isinf(z), torch.zeros_like(z), z)
    return torch.where(
        torch.isinf(z), torch.zeros_like(z), torch.exp(-0.5 * finite.square()) * _INV_SQRT_2PI
    )


def _t_phi_or_zero(z: Tensor) -> Tensor:
    """``z * phi(z)``, zero at infinite ``z``."""
    finite = torch.where(torch.isinf(z), torch.zeros_like(z), z)
    return finite * _phi_or_zero(z)


def _ndtr_k(t: Tensor) -> Tensor:
    r"""``K(t) = \int_{-\infty}^t \Phi(s)^2 ds = t\Phi^2 + 2\Phi\phi - \Phi(\sqrt2 t)/\sqrt\pi``,
    with ``K(-inf) = 0`` (``t = +inf`` is never needed)."""
    finite = torch.where(torch.isinf(t), torch.zeros_like(t), t)
    cdf = torch.special.ndtr(finite)
    pdf = torch.exp(-0.5 * finite.square()) * _INV_SQRT_2PI
    k = (
        finite * cdf.square()
        + 2.0 * cdf * pdf
        - torch.special.ndtr(math.sqrt(2.0) * finite) * _INV_SQRT_PI
    )
    return torch.where(torch.isinf(t), torch.zeros_like(k), k)


def _ndtr_g(t: Tensor) -> Tensor:
    r"""``G(t) = \int_{-\infty}^t \Phi(s) ds = t\Phi(t) + \phi(t)``, ``G(-inf) = 0``."""
    finite = torch.where(torch.isinf(t), torch.zeros_like(t), t)
    g = finite * torch.special.ndtr(finite) + torch.exp(-0.5 * finite.square()) * _INV_SQRT_2PI
    return torch.where(torch.isinf(t), torch.zeros_like(g), g)


def _standardized(d: _Bounded, y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Standardized target, bounds and the target clamped into them."""
    loc, scale = d.base.loc, d.base.scale
    z = (y - loc) / scale
    a = torch.full_like(z, -math.inf) if d.low is None else ((d.low - loc) / scale).expand_as(z)
    b = torch.full_like(z, math.inf) if d.high is None else ((d.high - loc) / scale).expand_as(z)
    return z, a, b, torch.maximum(torch.minimum(z, b), a)


@register_crps(Censored)
def _crps_censored(d: Distribution, y: Tensor) -> Optional[Tensor]:
    r"""Censored Normal: :math:`\int_a^b (\Phi(t) - 1\{t \ge z\})^2 dt + |z - z_c|`."""
    if type(d.base) is not Normal:
        return None
    z, a, b, zc = _standardized(d, y)
    std = _ndtr_k(zc) - _ndtr_k(a) + _ndtr_k(-zc) - _ndtr_k(-b) + (z - zc).abs()
    return d.base.scale * std


def _quad_tail(lo: Tensor, hi: Tensor, c: Tensor) -> Tensor:
    r""":math:`\int_{lo}^{hi} (\Phi(t) - c)^2 dt`, with ``c = Phi(lo)`` (zero at ``lo = -inf``)."""
    width = torch.where(torch.isinf(lo), torch.zeros_like(hi), hi - lo)
    return _ndtr_k(hi) - _ndtr_k(lo) - 2.0 * c * (_ndtr_g(hi) - _ndtr_g(lo)) + c.square() * width


@register_crps(Truncated)
def _crps_truncated(d: Distribution, y: Tensor) -> Optional[Tensor]:
    """Truncated Normal (scoringRules ``crps_tnorm``), from the two one-sided integrals."""
    if type(d.base) is not Normal:
        return None
    z, a, b, zc = _standardized(d, y)
    ca = torch.where(torch.isinf(a), torch.zeros_like(a), torch.special.ndtr(a))
    sb = torch.where(torch.isinf(b), torch.zeros_like(b), torch.special.ndtr(-b))
    mass = d.log_mass.exp()
    inner = _quad_tail(a, zc, ca) + _quad_tail(-b, -zc, sb)
    return d.base.scale * (inner / mass.square() + (z - zc).abs())


# ---------------------------------------------------------------------------
# marginal
# ---------------------------------------------------------------------------

_Marg = Callable[[Any, list[int], bool], Distribution]
_MARGINALS: dict[type, _Marg] = {}
# Rules matched with isinstance when the exact type has none: a base class whose
# subclasses share one rule (JointPredictive, registered by torchregress.joint).
_MARGINAL_BASES: dict[type, _Marg] = {}


def _register_marginal(cls: type, *, subclasses: bool = False) -> Callable[[_Marg], _Marg]:
    def decorator(fn: _Marg) -> _Marg:
        (_MARGINAL_BASES if subclasses else _MARGINALS)[cls] = fn
        return fn

    return decorator


def marginal(dist: Distribution, dims: Union[int, Sequence[int]]) -> Distribution:
    """Marginal distribution of the event components ``dims``.

    An integer drops the event axis (a univariate result); a sequence keeps it.
    Exact for multivariate Normals (full and low-rank), ``Independent``
    distributions, mixtures of these, :class:`StudentTMixture`, draws
    (:class:`Empirical`) and the results of :func:`convolve` and :func:`mixture`.
    A :class:`~torchregress.joint.JointPredictive` takes a sequence and returns
    its own ``marginal(dims)`` (exact where it has ``exact_marginals``).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.distributions import marginal
        >>> d = MultivariateNormal(torch.zeros(3), torch.diag(torch.tensor([1.0, 4.0, 9.0])))
        >>> marginal(d, 2).scale, marginal(d, [0, 2]).event_shape
        (tensor(3.), torch.Size([2]))
    """
    if not dist.event_shape:
        raise ValueError(f"{type(dist).__name__} has no event axis to marginalize")
    if len(dist.event_shape) != 1:
        raise NotImplementedError("marginal supports one event axis")
    squeeze = isinstance(dims, int)
    idx = [int(dims)] if isinstance(dims, int) else [int(i) for i in dims]
    size = dist.event_shape[0]
    if not idx or any(not -size <= i < size for i in idx):
        raise ValueError(f"dims {dims} out of range for event size {size}")
    idx = [i % size for i in idx]
    fn = _MARGINALS.get(type(dist))
    if fn is None:
        fn = next((f for base, f in _MARGINAL_BASES.items() if isinstance(dist, base)), None)
    if fn is None:
        raise NotImplementedError(f"no marginal for {type(dist).__name__}")
    return fn(dist, idx, squeeze)


def _sub_cov(cov: Tensor, idx: list[int]) -> Tensor:
    i = torch.as_tensor(idx, device=cov.device)
    return cov.index_select(-1, i).index_select(-2, i)


def _gaussian(loc: Tensor, cov: Tensor, squeeze: bool) -> Distribution:
    if squeeze:
        return Normal(loc[..., 0], cov[..., 0, 0].sqrt(), validate_args=False)
    return MultivariateNormal(loc, covariance_matrix=cov, validate_args=False)


@_register_marginal(MultivariateNormal)
def _marginal_mvn(d: MultivariateNormal, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.loc.device)
    return _gaussian(
        d.loc.index_select(-1, i), _sub_cov(cast(Tensor, d.covariance_matrix), idx), squeeze
    )


@_register_marginal(LowRankMultivariateNormal)
def _marginal_lowrank(d: LowRankMultivariateNormal, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.loc.device)
    loc, w, diag = (
        d.loc.index_select(-1, i),
        d.cov_factor.index_select(-2, i),
        d.cov_diag.index_select(-1, i),
    )
    if squeeze:
        return Normal(
            loc[..., 0], (diag[..., 0] + w[..., 0, :].square().sum(-1)).sqrt(), validate_args=False
        )
    return LowRankMultivariateNormal(loc, w, diag, validate_args=False)


@_register_marginal(Independent)
def _marginal_independent(d: Independent, idx: list[int], squeeze: bool) -> Distribution:
    if d.reinterpreted_batch_ndims != 1:
        raise NotImplementedError("marginal of Independent needs reinterpreted_batch_ndims=1")
    base = d.base_dist
    axis = len(base.batch_shape) - 1  # the event axis, a batch axis of the base
    if squeeze:
        return _map_params(lambda t: t.select(axis, idx[0]), base)
    i = torch.as_tensor(idx, device=_ref(base).device)
    return Independent(_map_params(lambda t: t.index_select(axis, i), base), 1, validate_args=False)


@_register_marginal(MixtureSameFamily)
def _marginal_mixture_same_family(
    d: MixtureSameFamily, idx: list[int], squeeze: bool
) -> Distribution:
    comp = marginal(d.component_distribution, idx[0] if squeeze else idx)
    return MixtureSameFamily(d.mixture_distribution, comp, validate_args=False)


@_register_marginal(Mixture)
def _marginal_mixture(d: Mixture, idx: list[int], squeeze: bool) -> Distribution:
    dims: Union[int, list[int]] = idx[0] if squeeze else idx
    return Mixture([marginal(c, dims) for c in d.components], d.logits)


@_register_marginal(Convolved)
def _marginal_convolved(d: Convolved, idx: list[int], squeeze: bool) -> Distribution:
    dims: Union[int, list[int]] = idx[0] if squeeze else idx
    return convolve(
        marginal(d.base, dims), marginal(d.noise, dims), n_points=d.n_points, n_samples=d.n_samples
    )


@_register_marginal(Empirical)
def _marginal_empirical(d: Empirical, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.samples.device)
    draws = d.samples.index_select(-1, i)
    if squeeze:
        return Empirical(draws[..., 0], validate_args=False)
    return Empirical(draws, event_dims=1, validate_args=False)


def _t_components(df: Tensor, loc: Tensor, scale: Tensor) -> Distribution:
    """Student-t components, or Normal ones when every ``df`` is infinite."""
    if bool(torch.isinf(torch.as_tensor(df)).all()):
        return Normal(loc, scale, validate_args=False)
    return StudentT(df, loc, scale, validate_args=False)


@_register_marginal(StudentTMixture)
def _marginal_student_t_mixture(d: StudentTMixture, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.loc.device)
    loc = d.loc.index_select(-1, i)
    if d._form == "diag":
        scale = d._factor.index_select(-1, i)
        if squeeze:
            comps = _t_components(d.df, loc[..., 0], scale[..., 0])
            return MixtureSameFamily(
                Categorical(logits=d.log_weights, validate_args=False), comps, validate_args=False
            )
        return StudentTMixture(d.log_weights, loc, scale_diag=scale, df=d.df, validate_args=False)
    factor = d._factor
    if d._form == "scale_tril":
        cov = factor @ factor.transpose(-1, -2)
    else:
        cov = torch.cholesky_inverse(factor)
    sub = _sub_cov(cov, idx)
    if squeeze:
        comps = _t_components(d.df, loc[..., 0], sub[..., 0, 0].sqrt())
        return MixtureSameFamily(
            Categorical(logits=d.log_weights, validate_args=False), comps, validate_args=False
        )
    tril = torch.linalg.cholesky(sub)
    return StudentTMixture(d.log_weights, loc, scale_tril=tril, df=d.df, validate_args=False)


# ---------------------------------------------------------------------------
# pytree registration of the wrappers
# ---------------------------------------------------------------------------


def _register_wrappers() -> None:
    def mixture_parts(d: Mixture) -> tuple[Sequence[str], list[Any], Any]:
        names = ("logits", *(f"components[{i}]" for i in range(len(d.components))))
        return names, [d.logits, *d.components], None

    _register(Mixture, mixture_parts, lambda c, ctx: Mixture(c[1:], c[0], validate_args=False))

    _register(
        Convolved,
        lambda d: (("base", "noise"), [d.base, d.noise], (d.n_points, d.n_samples)),
        lambda c, ctx: Convolved(c[0], c[1], ctx[0], ctx[1], validate_args=False),
    )

    for cls in (Censored, Truncated):

        def parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
            names = ("base", *(n for n in ("low", "high") if getattr(d, n) is not None))
            return names, [getattr(d, n) for n in names], names[1:]

        def build(children: list[Any], names: Any, cls: type = cls) -> Any:
            bounds = dict(zip(names, children[1:], strict=True))
            return cls(children[0], bounds.get("low"), bounds.get("high"))

        _register(cls, parts, build)


_register_wrappers()
