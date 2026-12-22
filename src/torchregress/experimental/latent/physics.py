r"""A cheap differentiable forward model plus a learned residual kept orthogonal to its Jacobian.

.. math::

    m(\theta, c) = g(\theta, c) + (I - P_\theta)\, r_\phi(\theta, c), \qquad
    P_\theta = J (J^\top W J)^{-1} J^\top W, \quad J = \partial g / \partial\theta ,

with ``W = diag(1 / noise_std**2)`` (the Fisher metric of the observation
noise) or the identity. Then ``J^T W (I - P) r = 0`` for every ``r``: the
residual cannot change the first-order score of ``theta`` at the current
``theta``, so ``theta`` keeps the meaning it has in the cheap model ``g``
(its local maximum-likelihood fit is unchanged to first order).

Identifiability
---------------
Projecting out the Jacobian span is a *choice of gauge*, not a discovery. A
true discrepancy ``delta`` splits into ``P delta`` and ``(I - P) delta``.
The orthogonal part is learnable from the observations. The parallel part is
locally indistinguishable from a shift of ``theta``
(``g(theta) + J c ~= g(theta + c)``), so these data alone attribute it to
``theta``: the inferred labels are biased by ``c``. That bias is a
label-space offset; it is identified only by anchors with known ``theta``
(benchmarks, calibrators, expensive simulations), which is exactly a biased
measurement head of :class:`~torchregress.experimental.latent.LatentLabelNLL` calibrated
against an anchored source. :meth:`OrthogonalResidualForward.parallel_fraction`
reports how much of a raw residual would have been degenerate with ``theta``.

The projection is local (first order in ``theta``) and per row: rows must be
independent, i.e. output row ``n`` depends on input row ``n`` only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

__all__ = ["OrthogonalResidualForward", "ForwardComponents", "jacobian_rows"]

PhysicsFn = Callable[[Tensor, Tensor | None], Tensor]


def jacobian_rows(physics: PhysicsFn, theta: Tensor, context: Tensor | None = None) -> Tensor:
    """Row-wise Jacobian ``[N, P, D]`` of ``physics(theta [N, D], context) -> [N, P]``.

    Uses ``D`` forward-mode products (:func:`torch.func.jvp`), so the cost is
    ``D`` forward passes and the result stays differentiable in ``theta``.
    """

    def f(t: Tensor) -> Tensor:
        return physics(t, context)

    cols = []
    for d in range(theta.shape[-1]):
        tangent = torch.zeros_like(theta)
        tangent[:, d] = 1.0
        cols.append(torch.func.jvp(f, (theta,), (tangent,))[1])
    return torch.stack(cols, dim=-1)


@dataclass(frozen=True)
class ForwardComponents:
    """``prediction = physics + residual``; ``residual_parallel`` is what was projected out."""

    prediction: Tensor
    physics: Tensor
    residual: Tensor
    residual_parallel: Tensor
    jacobian: Tensor


class OrthogonalResidualForward(nn.Module):
    r"""Physics-anchored forward model: a cheap model plus a learned residual.

    .. math::

        m(\theta) = g(\theta) + (I - P_\theta)\, r(\theta), \qquad
        P_\theta = J (J^\top W J)^{-1} J^\top W, \qquad J = \frac{\partial g}{\partial \theta},

    with :math:`W` the inverse noise variances. The residual cannot imitate a change of
    :math:`\theta`, so it leaves the fit of :math:`\theta` unchanged to first order. The part of a
    real discrepancy that does look like a change of :math:`\theta` still biases it.

    Args:
        physics: Cheap differentiable model ``(theta [N, D], context [N, F] | None) -> [N, P]``
            (any simulator or emulator written in torch). It may hold parameters.
        residual: Learned discrepancy ``(theta, context) -> [N, P]``.
        jacobian_fn: Optional ``(theta, context) -> [N, P, D]``; defaults to
            :func:`jacobian_rows` (forward-mode autodiff).
        ridge: Relative Tikhonov term on ``J^T W J`` for nearly degenerate
            parameters; the residual leaks into the Jacobian span at this relative level.
        detach_jacobian: Treat ``P_theta`` as constant in backprop (cheaper; exact
            when only the residual network is trained).

    Calling the module returns the prediction, so it can be passed as the
    ``forward_model`` of :class:`~torchregress.experimental.latent.ForwardModelMeasurement`.
    """

    def __init__(
        self,
        physics: PhysicsFn,
        residual: nn.Module | Callable[[Tensor, Tensor | None], Tensor],
        *,
        jacobian_fn: Callable[[Tensor, Tensor | None], Tensor] | None = None,
        ridge: float = 1e-8,
        detach_jacobian: bool = False,
    ) -> None:
        super().__init__()
        self.physics = physics
        self.residual = residual
        self.jacobian_fn = jacobian_fn
        self.ridge = ridge
        self.detach_jacobian = detach_jacobian

    def _jacobian(self, theta: Tensor, context: Tensor | None) -> Tensor:
        if self.jacobian_fn is not None:
            return self.jacobian_fn(theta, context)
        return jacobian_rows(self.physics, theta, context)

    def _project(self, jac: Tensor, resid: Tensor, noise_std: Tensor | None) -> Tensor:
        if self.detach_jacobian:
            jac = jac.detach()
        if noise_std is not None:
            s = noise_std.expand_as(resid)
            jac_w, resid_w = jac / s.unsqueeze(-1), resid / s
        else:
            s, jac_w, resid_w = None, jac, resid
        gram = jac_w.transpose(-1, -2) @ jac_w  # [N, D, D]
        d = gram.shape[-1]
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
        eye = torch.eye(d, dtype=gram.dtype, device=gram.device)
        gram = gram + (self.ridge * scale)[:, None, None] * eye
        coef = torch.linalg.solve(gram, (jac_w.transpose(-1, -2) @ resid_w.unsqueeze(-1)))
        par_w = (jac_w @ coef).squeeze(-1)
        return par_w if s is None else par_w * s

    def components(
        self, theta: Tensor, context: Tensor | None = None, *, noise_std: Tensor | None = None
    ) -> ForwardComponents:
        """Physics, projected residual, the projected-out part and the Jacobian."""
        base = self.physics(theta, context)
        raw = self.residual(theta, context)
        jac = self._jacobian(theta, context)
        par = self._project(jac, raw, noise_std)
        return ForwardComponents(base + raw - par, base, raw - par, par, jac)

    def forward(
        self, theta: Tensor, context: Tensor | None = None, *, noise_std: Tensor | None = None
    ) -> Tensor:
        return self.components(theta, context, noise_std=noise_std).prediction

    @torch.no_grad()
    def parallel_fraction(
        self,
        theta: Tensor,
        discrepancy: Tensor,
        context: Tensor | None = None,
        *,
        noise_std: Tensor | None = None,
    ) -> Tensor:
        """Per-row fraction ``|P d|^2 / |d|^2`` (in the ``W`` metric) of a discrepancy ``d [N, P]``.

        Apply it to ``observed - physics(theta_true)`` on anchor rows to measure
        how much of the real missing physics is degenerate with ``theta``.
        """
        jac = self._jacobian(theta, context)
        par = self._project(jac, discrepancy, noise_std)
        s = 1.0 if noise_std is None else noise_std
        num = (par / s).square().sum(-1)
        den = (discrepancy / s).square().sum(-1).clamp_min(1e-30)
        return num / den
