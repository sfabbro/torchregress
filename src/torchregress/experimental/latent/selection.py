r"""Selection heads: the probability that a row of a parent sample gets a label from a source.

Source ``s`` labels a row with probability ``pi_s(x, y)``. A row of the parent
sample of ``s`` that was *not* labelled contributes ``1 - pi_s(x, y)``; a row
that was labelled contributes ``pi_s(x, y)``. Both factors sit inside the
integral over the latent ``y``:

.. math::

    p(r_s, \tilde y_s \mid x) = \int p(y \mid x)\,
        \prod_s \pi_s(x, y)^{r_s} \{1 - \pi_s(x, y)\}^{1 - r_s}
        \prod_{s: r_s = 1} p_s(\tilde y_s \mid y)\, dy .

When ``pi_s`` does not depend on ``y`` (missing at random given ``x``) the
selection factor leaves the integral and is ignorable for ``p(y | x)``
(Rubin 1976). When it does depend on ``y`` (missing not at random, for
example a magnitude limit that correlates with redshift), it is identified
only by its parametric form, by a known (anchored) selection function, or by
an unselected source that overlaps it; see the identifiability notes in the
docs.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["SelectionHead", "ConstantSelection", "LogisticSelection", "KnownSelection"]


class SelectionHead(nn.Module):
    """Base class: :meth:`logit` returns ``[B, Q]`` selection logits."""

    depends_on_latent: bool = True

    def logit(self, latent: Tensor, context: Tensor | None) -> Tensor:
        raise NotImplementedError

    def log_probs(self, latent: Tensor, context: Tensor | None) -> tuple[Tensor, Tensor]:
        """Return ``(log pi, log(1 - pi))``, each ``[B, Q]``."""
        z = self.logit(latent, context)
        return F.logsigmoid(z), F.logsigmoid(-z)


class ConstantSelection(SelectionHead):
    """Missing completely at random: one learned labelling rate."""

    depends_on_latent = False

    def __init__(self, rate: float = 0.1, learn: bool = True) -> None:
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(math.log(rate / (1 - rate))), requires_grad=learn)

    def logit(self, latent, context):
        return self.raw.to(latent).expand(latent.shape[:2])


class LogisticSelection(SelectionHead):
    r"""``logit pi = c + a^T y + net(context)`` (linear in ``y``), or an MLP of ``[y, context]``.

    Args:
        latent_dim: ``D``.
        context_dim: Width of the selection context (``0`` for none).
        depends_on_latent: ``False`` gives a missing-at-random head (no ``y`` term).
        hidden: Width of an MLP over ``[y, context]``; ``None`` keeps the head
            linear in ``y`` and ``context``. A linear-in-``y`` logistic is the
            classical identified selection model; a flexible ``y`` dependence is
            not identified from one source without anchors.
    """

    def __init__(
        self,
        latent_dim: int,
        context_dim: int = 0,
        *,
        depends_on_latent: bool = True,
        hidden: int | None = None,
        init_rate: float = 0.5,
    ) -> None:
        super().__init__()
        self.depends_on_latent = depends_on_latent
        in_dim = (latent_dim if depends_on_latent else 0) + context_dim
        if in_dim == 0:
            raise ValueError(
                "LogisticSelection needs a latent or a context input; use ConstantSelection"
            )
        self.context_dim = context_dim
        last = nn.Linear(in_dim if hidden is None else hidden, 1)
        if hidden is None:
            nn.init.zeros_(last.weight)
            self.net: nn.Module = last
        else:
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), last)
        nn.init.constant_(last.bias, math.log(init_rate / (1 - init_rate)))

    def logit(self, latent, context):
        b, q, _ = latent.shape
        parts = []
        if self.depends_on_latent:
            parts.append(latent)
        if self.context_dim:
            if context is None:
                raise ValueError(
                    "LogisticSelection was built with context_dim > 0 but got no context"
                )
            parts.append(context.unsqueeze(1).expand(b, q, -1).to(latent))
        return self.net(torch.cat(parts, dim=-1)).squeeze(-1)


class KnownSelection(SelectionHead):
    """A fixed, externally known selection function ``(latent [B,Q,D], context) -> logit [B,Q]``.

    This is the anchored case (for example, a survey completeness model), which
    identifies a ``y``-dependent selection without extra assumptions.
    """

    def __init__(self, logit_fn: Callable[[Tensor, Tensor | None], Tensor]) -> None:
        super().__init__()
        self.logit_fn = logit_fn

    def logit(self, latent, context):
        return self.logit_fn(latent, context)
