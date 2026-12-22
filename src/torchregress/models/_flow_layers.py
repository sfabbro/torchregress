"""Flow layers of zuko, made stable to sample and faster to invert (private).

Parameters, masks and state-dict keys are zuko's. The changes:

- the inverse of an autoregressive layer evaluates each hidden unit and each spline once
  (:class:`_GroupedAutoregressiveTransform`);
- the affine flows bound the log-scale of a layer and what its conditioner sees, so a
  far-tail draw does not blow up through the layers (:class:`StableMAF`,
  :class:`StableRealNVP`);
- the spline domain of the neural spline flow is a parameter (:class:`SplineFlow`);
- the Bernstein polynomial flow is exactly the identity outside its domain
  (:class:`BernsteinFlow`).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Optional, cast

import torch
from torch import Tensor, nn
from zuko.distributions import DiagNormal  # type: ignore[import-untyped]
from zuko.flows import (  # type: ignore[import-untyped]
    BPF,
    MAF,
    Flow,
    GeneralCouplingTransform,
    MaskedAutoregressiveTransform,
    RealNVP,
    UnconditionalDistribution,
)
from zuko.nn import MaskedLinear  # type: ignore[import-untyped]
from zuko.transforms import (  # type: ignore[import-untyped]
    AutoregressiveTransform,
    BoundedBernsteinTransform,
    MonotonicAffineTransform,
    MonotonicRQSTransform,
    MonotonicTransform,
)
from zuko.utils import broadcast, unpack  # type: ignore[import-untyped]

# Affine layers: soft bound on the log-scale (zuko's default allows a 1000x stretch per
# layer), and half-width beyond which their conditioners see clipped inputs.
_LOG_SCALE_BOUND = 3.0
_CONDITIONER_BOUND = 10.0


def soft_clip(x: Tensor, bound: float) -> Tensor:
    """``x / sqrt(1 + (x / bound)^2)``: the identity near 0, within ``(-bound, bound)``."""
    return x * torch.rsqrt(1.0 + (x / bound).square())


def standard_normal(features: int) -> Any:
    """A standard normal base whose parameters are buffers."""
    return UnconditionalDistribution(
        DiagNormal, loc=torch.zeros(features), scale=torch.ones(features), buffer=True
    )


# ---------------------------------------------------------------------------
# Autoregressive layers with a grouped inverse
# ---------------------------------------------------------------------------

# Activations applied unit by unit, so a subset of a layer can be evaluated alone.
_ELEMENTWISE = (
    nn.ReLU,
    nn.ELU,
    nn.SiLU,
    nn.GELU,
    nn.Tanh,
    nn.LeakyReLU,
    nn.Softplus,
    nn.Sigmoid,
)


def _conditioner_plan(layer: Any, device: torch.device) -> Optional[dict[str, Any]]:
    """Evaluation order of the units of a MADE conditioner, ``None`` if it is not a plain one.

    The rank of a unit is the number of sweeps after which all the coordinates it depends on
    are known: 0 for a unit that sees the context only, ``1 + max(order of its inputs)``
    otherwise. The plan is kept on the layer and rebuilt when the device, the order or a mask
    changes (``load_state_dict`` can replace them). It is built outside inference mode, so
    that a later differentiable inverse can use its index tensors.
    """
    modules = list(layer.hyper)
    masks = [m.mask for m in modules if isinstance(m, MaskedLinear)]
    cached = getattr(layer, "_grouped_plan", None)
    if (
        cached is not None
        and cached["device"] == device
        and (layer.order is None) == (cached["order"] is None)
        and (layer.order is None or torch.equal(layer.order, cached["order"]))
        and len(masks) == len(cached["masks"])
        and all(torch.equal(a, b) for a, b in zip(masks, cached["masks"], strict=True))
    ):
        return cast(Optional[dict[str, Any]], cached["plan"])
    with torch.inference_mode(False):
        plan = _build_plan(layer, modules, device)
        layer._grouped_plan = {
            "device": device,
            "order": None if layer.order is None else layer.order.clone(),
            "masks": [mask.clone() for mask in masks],
            "plan": plan,
        }
    return plan


def _build_plan(layer: Any, modules: list[Any], device: torch.device) -> Optional[dict[str, Any]]:
    plain = (
        layer.order is not None
        and len(modules) % 2 == 1
        and all(isinstance(m, MaskedLinear) for m in modules[0::2])
        and all(isinstance(m, _ELEMENTWISE) for m in modules[1::2])
    )
    if not plain:
        return None
    order = layer.order.to(device)
    features, total = int(order.numel()), int(layer.total)
    linears, activations = modules[0::2], modules[1::2]
    rank = torch.zeros(linears[0].mask.shape[1], dtype=torch.long, device=device)
    rank[:features] = order + 1
    units = []
    for linear in linears:
        rank = (linear.mask.to(device) * rank).amax(dim=-1)  # [units of this layer]
        units.append([(rank == k).nonzero().squeeze(-1) for k in range(layer.passes)])
    if not bool((rank.reshape(features, total) <= order.unsqueeze(-1)).all()):
        return None
    offsets = torch.arange(total, device=device)
    groups = [(order == k).nonzero().squeeze(-1) for k in range(layer.passes)]
    return {
        "linears": linears,
        "activations": activations,
        "hidden_units": units[:-1],
        "groups": groups,
        "rows": [(g.unsqueeze(-1) * total + offsets).reshape(-1) for g in groups],
    }


class _GroupedAutoregressiveTransform(AutoregressiveTransform):  # type: ignore[misc]
    r"""Autoregressive transform whose inverse evaluates every unit and spline once.

    zuko inverts :math:`y_i = f(x_i \mid x_{<i})` with one sweep per target, and every sweep
    runs the whole conditioner and inverts the transform of every coordinate, although sweep
    ``k`` only fixes the coordinates of order ``k``. For a plain MADE conditioner, this
    inverse evaluates a hidden unit in the sweep where its inputs become known and keeps it,
    and the output layer and the univariate transform for the coordinates of order ``k``
    only. The map is the same, because the masks make the parameters of order ``k``
    independent of everything not known yet. Any other conditioner uses zuko's inverse.
    """

    def __init__(self, layer: Any, c: Optional[Tensor]) -> None:
        super().__init__(partial(layer.meta, c), layer.passes)
        self._layer = layer
        self._context = c

    def _inverse(self, y: Tensor) -> Tensor:
        layer, c = self._layer, self._context
        plan = _conditioner_plan(layer, y.device)
        if plan is None:
            return cast(Tensor, super()._inverse(y))
        linears, activations = plan["linears"], plan["activations"]
        last = linears[-1]
        last_weight = last.mask * last.weight
        weights = [linear.mask * linear.weight for linear in linears[:-1]]
        if c is not None:  # zuko broadcasts the context against ``y``; so does this inverse
            batch = torch.broadcast_shapes(y.shape[:-1], c.shape[:-1])
            y = y.expand(*batch, y.shape[-1])
        x = torch.zeros_like(y)
        hidden: list[Optional[Tensor]] = [None] * len(weights)
        for k in range(layer.passes):
            group = plan["groups"][k]
            below = layer._conditioner_input(x)
            if c is not None:
                below = torch.cat(broadcast(below, c, ignore=1), dim=-1)
            for index, weight in enumerate(weights):
                units = plan["hidden_units"][index][k]
                state = hidden[index]
                if state is None:
                    state = below.new_zeros(*below.shape[:-1], weight.shape[0])
                if units.numel() > 0:
                    value = nn.functional.linear(below, weight[units], linears[index].bias[units])
                    state = state.index_copy(-1, units, activations[index](value))
                hidden[index] = below = state
            if group.numel() == 0:  # units of this rank are evaluated all the same
                continue
            rows = plan["rows"][k]
            phi = nn.functional.linear(below, last_weight[rows], last.bias[rows])
            phi = unpack(phi.unflatten(-1, (-1, int(layer.total))), layer.shapes)
            solved = layer.univariate(*phi)._inverse(y[..., group])
            x = x.index_copy(-1, group, solved)
        return x


class _GroupedInverseAutoregressiveTransform(MaskedAutoregressiveTransform):  # type: ignore[misc]
    """zuko's MADE layer with the inverse of :class:`_GroupedAutoregressiveTransform`."""

    def _conditioner_input(self, x: Tensor) -> Tensor:
        """What the conditioner sees of the autoregressive inputs (``meta`` must agree)."""
        return x

    def forward(self, c: Optional[Tensor] = None) -> Any:
        return _GroupedAutoregressiveTransform(self, c)


def use_grouped_inverse(flow: nn.Module) -> None:
    """Give every plain zuko MADE layer of ``flow`` the grouped inverse, in place."""
    for layer in getattr(getattr(flow, "transform", None), "transforms", ()):
        if type(layer) is MaskedAutoregressiveTransform:
            layer.__class__ = _GroupedInverseAutoregressiveTransform


# ---------------------------------------------------------------------------
# Affine flows
# ---------------------------------------------------------------------------


class _SoftClippedAutoregressiveTransform(_GroupedInverseAutoregressiveTransform):
    """MADE layer whose conditioner sees ``soft_clip(x_<i)`` instead of ``x_<i``.

    It is still an exact autoregressive bijection. Without the clip, sampling is unstable: a
    far-tail draw makes the ReLU conditioner extrapolate to a large shift and a small scale,
    the next coordinate is larger still, and the error compounds over coordinates and layers
    (samples of 1e11 and beyond from a flow with a sound test likelihood).
    """

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def _conditioner_input(self, x: Tensor) -> Tensor:
        return soft_clip(x, self.conditioner_bound)

    def meta(self, c: Optional[Tensor], x: Tensor) -> Any:
        return super().meta(c, self._conditioner_input(x))


class _SoftClippedCouplingTransform(GeneralCouplingTransform):  # type: ignore[misc]
    """Coupling layer whose conditioner sees soft-clipped inputs, for the same reason."""

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def meta(self, c: Optional[Tensor], x: Tensor) -> Any:
        return super().meta(c, soft_clip(x, self.conditioner_bound))


def _affine(slope: float, kwargs: dict[str, Any]) -> Any:
    if "univariate" in kwargs:
        return kwargs.pop("univariate")
    if not 0.0 < float(slope) < 1.0:
        raise ValueError("slope must lie in (0, 1)")
    return partial(MonotonicAffineTransform, slope=float(slope))


class StableMAF(MAF):  # type: ignore[misc]
    """Masked autoregressive flow with a bounded log-scale (``-log(slope)``) per layer and a
    clipped conditioner input."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randperm: bool = False,
        slope: float = math.exp(-_LOG_SCALE_BOUND),
        conditioner_bound: float = _CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine(slope, kwargs)
        orders = [torch.arange(features), torch.flipud(torch.arange(features))]
        # With one feature zuko builds a context-only layer, which has nothing to clip.
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer: Any = (
            _SoftClippedAutoregressiveTransform if features > 1 else MaskedAutoregressiveTransform
        )
        layers = [
            layer(
                features=features,
                context=context,
                order=torch.randperm(features) if randperm else orders[i % 2],
                univariate=univariate,
                **clip,
                **kwargs,
            )
            for i in range(transforms)
        ]
        Flow.__init__(self, layers, standard_normal(features))


class StableRealNVP(RealNVP):  # type: ignore[misc]
    """Affine coupling flow with the bounds of :class:`StableMAF`."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randmask: bool = False,
        slope: float = math.exp(-_LOG_SCALE_BOUND),
        conditioner_bound: float = _CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine(slope, kwargs)
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer: Any = _SoftClippedCouplingTransform if features > 1 else GeneralCouplingTransform
        order = torch.randperm if randmask else torch.arange
        layers = [
            layer(
                features=features,
                context=context,
                mask=order(features) % 2 == i % 2,
                univariate=univariate,
                **clip,
                **kwargs,
            )
            for i in range(transforms)
        ]
        Flow.__init__(self, layers, standard_normal(features))


# ---------------------------------------------------------------------------
# Spline and polynomial flows
# ---------------------------------------------------------------------------


class SplineFlow(MAF):  # type: ignore[misc]
    """Neural spline flow on ``[-bound, bound]``, the identity outside (zuko fixes 5)."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        bins: int = 8,
        slope: float = 1e-3,
        bound: float = 5.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            features=features,
            context=context,
            univariate=partial(MonotonicRQSTransform, slope=slope, bound=bound),
            shapes=[(bins,), (bins,), (bins - 1,)],
            **kwargs,
        )
        self.tail_bound = float(bound)


class _IdentityTailBernsteinTransform(BoundedBernsteinTransform):  # type: ignore[misc]
    """Bounded Bernstein polynomial with continuous, exact identity tails.

    zuko's transform anchors at the true endpoints, but its extrapolation subtracts the
    tolerance of the inverse solver, which shifts the tails and makes jumps.
    """

    def f(self, x: Tensor) -> Tensor:
        unit = (x + self.bound) / (2 * self.bound)
        interior = (unit > 0) & (unit < 1)
        # The branch that is not used still needs an interior value: its gradient must be finite.
        weight = torch.where(interior, unit, torch.full_like(unit, 0.5)).unsqueeze(-1)
        # de Casteljau evaluation avoids the cancellation of a Beta density near the endpoints.
        polynomial = self.theta
        for _ in range(self.order):
            polynomial = torch.lerp(polynomial[..., :-1], polynomial[..., 1:], weight)
        return cast(Tensor, torch.where(interior, polynomial.squeeze(-1), x))

    def _inverse(self, y: Tensor) -> Tensor:
        outside = (y <= -self.bound) | (y >= self.bound)
        return cast(Tensor, torch.where(outside, y, MonotonicTransform._inverse(self, y)))


class BernsteinFlow(BPF):  # type: ignore[misc]
    """Bernstein polynomial flow with exact identity tails."""

    def __init__(self, features: int, context: int = 0, degree: int = 16, **kwargs: Any) -> None:
        if degree < 1:
            raise ValueError("degree must be at least 1")
        MAF.__init__(
            self,
            features=features,
            context=context,
            univariate=_IdentityTailBernsteinTransform,
            shapes=[(degree + 1,)],
            **kwargs,
        )
