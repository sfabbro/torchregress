r"""Effect of one input on an outcome, adjusted for the others.

The outcome :math:`y` depends on an input of interest :math:`t` and on confounders :math:`z` that
also drive :math:`t`. Regressing :math:`y` on :math:`t` alone mixes the two effects; a flexible
regression of :math:`y` on both shrinks the one of interest. Both functions here learn how
:math:`y` and :math:`t` depend on :math:`z` with any regressor, and combine the two in a score
that is *orthogonal*: an error of either regression changes the estimate only through the product
of the two errors. The regressions are fitted out of fold, so that no row is predicted by a model
that has seen it (double machine learning, Chernozhukov et al. 2018).

* :func:`partially_linear_effect`: a continuous :math:`t` with a constant effect.
* :func:`doubly_robust_scores`: a :math:`t` with a few values (treated or not), and an effect that
  may change with :math:`z`.

The regressors are scikit-learn style objects: ``fit(z, y)`` and ``predict(z)`` on NumPy arrays.
Neither function can adjust for a confounder that is not in ``z``.
"""

from __future__ import annotations

import copy
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Normal

from ..conformal._crossfit import fold_ids
from ..metrics._common import as_float
from ..utils.numerics import to_f64
from ..utils.validation import to_tensor


class _Cubic:
    """Least squares on the powers 1 to 3 of every column."""

    def _design(self, z: np.ndarray) -> np.ndarray:
        s = (z - self._mean) / self._scale
        return np.concatenate([np.ones((len(s), 1)), s, s**2, s**3], axis=1)

    def fit(self, z: np.ndarray, y: np.ndarray) -> None:
        spread = z.std(0)
        self._mean, self._scale = z.mean(0), np.where(spread > 0, spread, 1.0)
        self._coef = np.linalg.lstsq(self._design(z), y, rcond=1e-10)[0]

    def predict(self, z: np.ndarray) -> np.ndarray:
        return self._design(z) @ self._coef


def _rows(y: Tensor, t: Tensor, z: Tensor) -> tuple[Tensor, Tensor, np.ndarray]:
    """Outcome ``[n]`` in float64, input of interest ``[n]``, and the confounders as an array."""
    y, t, z = (to_tensor(v).detach() for v in (y, t, z))
    z = z.unsqueeze(-1) if z.dim() == 1 else z
    y, t = (v.squeeze(-1) if v.dim() == 2 and v.shape[1] == 1 else v for v in (y, t))
    if y.dim() != 1 or t.shape != y.shape or z.dim() != 2 or len(z) != len(y):
        raise ValueError(
            f"y and t need shape [n] and z [n] or [n, K], got {tuple(y.shape)}, "
            f"{tuple(t.shape)} and {tuple(z.shape)}"
        )
    if not all(bool(v.isfinite().all()) for v in (y, t, z)):
        raise ValueError("y, t and z must be finite")
    y = to_f64(y)
    return y, t.to(y.device), to_f64(z).cpu().numpy()


def _out_of_fold(
    model: Any,
    z: np.ndarray,
    target: Tensor,
    folds: np.ndarray,
    *,
    train: Optional[np.ndarray] = None,
    method: str = "predict",
) -> Tensor:
    """``model.<method>(z)`` ``[n, C]``, each fold by a copy fitted on the other folds (on the
    rows in ``train`` only)."""
    values = target.cpu().numpy()
    parts, rows = [], []
    for fold in range(int(folds.max()) + 1):
        inside = folds == fold
        used = ~inside if train is None else ~inside & train
        fitted = copy.deepcopy(model)
        fitted.fit(z[used], values[used])
        out = np.asarray(getattr(fitted, method)(z[inside]), dtype=np.float64)
        parts.append(out.reshape(int(inside.sum()), -1))
        rows.append(np.flatnonzero(inside))
    order = np.argsort(np.concatenate(rows))
    return torch.from_numpy(np.concatenate(parts)[order]).to(target.device)


def partially_linear_effect(
    y: Tensor,
    t: Tensor,
    z: Tensor,
    *,
    model: Any = None,
    folds: Union[int, Tensor] = 5,
) -> Normal:
    r"""Effect :math:`\theta` of ``t`` in :math:`y = \theta\, t + g(z) + \varepsilon`.

    With the out-of-fold residuals :math:`u = y - \hat{\mathbb E}[y \mid z]` and :math:`v = t -
    \hat{\mathbb E}[t \mid z]`,

    .. math::

        \hat\theta = \frac{\sum_i v_i u_i}{\sum_i v_i^2}, \qquad
        \widehat{\operatorname{Var}}(\hat\theta) =
        \frac{\sum_i v_i^2 (u_i - \hat\theta v_i)^2}{\bigl(\sum_i v_i^2\bigr)^2}.

    Args:
        y: Outcomes ``[n]``.
        t: Input of interest ``[n]``.
        z: Confounders ``[n]`` or ``[n, K]``.
        model: Regressor for :math:`\mathbb E[y \mid z]` and :math:`\mathbb E[t \mid z]`, for
            example ``RandomForestRegressor()``; copied for every fit. The default is least
            squares on the powers 1 to 3 of each confounder, without interactions.
        folds: Number of folds, or one fold label per row to keep dependent rows together.

    Returns:
        ``Normal(estimate, standard error)``. The error of the two regressions is not in it, so
        it is too small for few rows: with two confounders and the default model, 90% intervals
        covered 87 to 89% of the time with 300 rows, and 79 to 86% with 100.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.inference import partially_linear_effect
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(500)
        >>> t = z**2 + 0.5 * torch.randn(500)
        >>> y = 1.5 * t + 2.0 * z**2 + 0.1 * torch.randn(500)
        >>> torch.cov(torch.stack([t, y]))[0, 1] / t.var()  # the slope that ignores z
        tensor(3.2953)
        >>> effect = partially_linear_effect(y, t, z)
        >>> effect.mean, interval(effect, alpha=0.05)
        (tensor(1.5080), (tensor(1.4912), tensor(1.5249)))

    References:
        Robinson (1988), "Root-N-Consistent Semiparametric Regression", Econometrica 56, 931-954,
        doi:10.2307/1912705.

        Chernozhukov et al. (2018), "Double/debiased machine learning for treatment and
        structural parameters", The Econometrics Journal 21, C1-C68, doi:10.1111/ectj.12097.
    """
    like = as_float(y)
    y, t, confounders = _rows(y, t, z)
    t = to_f64(t)
    # One split for both regressions: with two, the product of their errors does not vanish.
    fold = fold_ids(folds, len(y), "partially_linear_effect").numpy()
    model = _Cubic() if model is None else model
    u, v = (w - _out_of_fold(model, confounders, w, fold).squeeze(-1) for w in (y, t))
    total = v.square().sum()
    if not total > 1e-8 * (t - t.mean()).square().sum():
        raise ValueError("t is a function of z, so its effect cannot be told apart")
    theta = (v * u).sum() / total
    scale = (v * (u - theta * v)).square().sum().sqrt() / total
    return Normal(theta.to(like), scale.to(like).clamp_min(torch.finfo(like.dtype).tiny))


def doubly_robust_scores(
    y: Tensor,
    t: Tensor,
    z: Tensor,
    *,
    outcome_model: Any,
    propensity_model: Any,
    folds: Union[int, Tensor] = 5,
    min_propensity: float = 0.01,
) -> dict[str, Tensor]:
    r"""One value per row and treatment whose mean is the outcome under that treatment.

    With the out-of-fold regressions :math:`\hat\mu_k(z)` of the outcome on the rows that got
    treatment :math:`k`, and the probability :math:`\hat e_k(z)` of getting it,

    .. math::

        s_{ik} = \hat\mu_k(z_i)
            + \frac{\mathbb 1\{t_i = k\}}{\hat e_k(z_i)}\, \bigl(y_i - \hat\mu_k(z_i)\bigr),
        \qquad \mathbb E[s_{ik} \mid z_i] = \mathbb E[Y(k) \mid z_i],

    which holds if either regression is right. Averages of these scores answer the usual
    questions, with the standard error of a mean:

    * average effect: the mean of ``s[:, 1] - s[:, 0]``;
    * effect as a function of ``z``: any regressor fitted to ``s[:, 1] - s[:, 0]`` on ``z``;
    * value of a rule that gives treatment ``k(z)``: the mean of ``s[i, k(z_i)]``.

    Args:
        y: Outcomes ``[n]``.
        t: Treatment of each row ``[n]``, with ``K`` distinct values.
        z: Confounders ``[n]`` or ``[n, K]``.
        outcome_model: Regressor with ``fit`` and ``predict``; copied for every fit.
        propensity_model: Classifier with ``fit`` and ``predict_proba``.
        folds: Number of folds, or one fold label per row to keep dependent rows together.
        min_propensity: Smaller probabilities are raised to this value, which bounds the
            weights. Rows near it have no comparable row under the other treatment: leave
            them out of the averages if there are many.

    Returns:
        A dict of ``"scores"`` and ``"propensity"``, both ``[n, K]``, with the treatments in
        sorted order.

    Example:
        >>> import torch
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from torchregress.inference import doubly_robust_scores
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(400, 2)
        >>> t = torch.bernoulli(torch.sigmoid(z[:, 0]))
        >>> y = 2.0 * t + z.sum(-1) + 0.1 * torch.randn(400)
        >>> y[t == 1].mean() - y[t == 0].mean()  # confounded: the truth is 2
        tensor(2.6869)
        >>> out = doubly_robust_scores(
        ...     y, t, z, outcome_model=LinearRegression(), propensity_model=LogisticRegression()
        ... )
        >>> effect = out["scores"][:, 1] - out["scores"][:, 0]
        >>> effect.mean(), effect.std() / 400**0.5  # the average effect and its error
        (tensor(2.0182), tensor(0.0115))

    References:
        Robins, Rotnitzky & Zhao (1994), "Estimation of Regression Coefficients When Some
        Regressors Are Not Always Observed", JASA 89, 846-866,
        doi:10.1080/01621459.1994.10476818.

        Chernozhukov et al. (2018), "Double/debiased machine learning for treatment and
        structural parameters", The Econometrics Journal 21, C1-C68, doi:10.1111/ectj.12097.

        Kennedy (2023), "Towards optimal doubly robust estimation of heterogeneous causal
        effects", Electronic Journal of Statistics 17, 3008-3049, doi:10.1214/23-EJS2157.
    """
    if not 0.0 < min_propensity < 0.5:
        raise ValueError(f"min_propensity must be in (0, 0.5), got {min_propensity}")
    like = as_float(y)
    y, t, confounders = _rows(y, t, z)
    values, arm = torch.unique(t, return_inverse=True)
    k, n = len(values), len(y)
    if not 2 <= k <= n // 4:
        raise ValueError(f"t needs a few distinct values, got {k} in {n} rows")
    fold = fold_ids(folds, n, "doubly_robust_scores")
    if isinstance(folds, int):  # deal the rows of every treatment to the folds in turn
        shuffled = fold.argsort(stable=True)
        order = shuffled[arm.cpu()[shuffled].argsort(stable=True)]
        fold[order] = torch.arange(n) % folds
    split = fold.numpy()
    got = (arm.unsqueeze(-1) == torch.arange(k, device=arm.device)).cpu().numpy()
    for i in range(k):
        if len(np.unique(split[got[:, i]])) < 2:
            raise ValueError(f"treatment {values[i]} needs rows in two folds or more")

    propensity = _out_of_fold(propensity_model, confounders, arm, split, method="predict_proba")
    mu = torch.cat(
        [_out_of_fold(outcome_model, confounders, y, split, train=got[:, i]) for i in range(k)],
        dim=1,
    )
    weight = torch.from_numpy(got).to(y) / propensity.clamp_min(min_propensity)
    scores = mu + weight * (y.unsqueeze(-1) - mu)
    return {"scores": scores.to(like), "propensity": propensity.to(like)}


__all__ = ["doubly_robust_scores", "partially_linear_effect"]
