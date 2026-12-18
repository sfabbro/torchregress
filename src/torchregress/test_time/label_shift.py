"""Test-time label-shift correction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf
from typing import Any, Optional, Union, cast

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Categorical, Distribution

from torchregress._rows import _FIT, RowLog, mark, records_fit, row_keys
from torchregress.distributions import Histogram
from torchregress.utils.validation import _values_checked

from .selection import LocalConsistencyConfig, local_consistency_weights, select_high_confidence


def _normalize_rows(probabilities: np.ndarray, eps: float) -> np.ndarray:
    probs = np.clip(np.asarray(probabilities, dtype=float), eps, None)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), eps, None)


def _subsample_probabilities(
    probabilities: np.ndarray,
    sample_weights: np.ndarray | None,
    sample_size: int | None,
    *,
    random_state: int | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if sample_size is None or sample_size <= 0 or probabilities.shape[0] <= int(sample_size):
        return probabilities, sample_weights
    rng = np.random.default_rng(random_state)
    idx = rng.choice(probabilities.shape[0], size=int(sample_size), replace=False)
    idx = np.sort(idx.astype(np.int64, copy=False))
    if sample_weights is None:
        return probabilities[idx], None
    return probabilities[idx], np.asarray(sample_weights, dtype=float).reshape(-1)[idx]


@dataclass(frozen=True)
class LabelShiftEMConfig:
    """
    Configuration options for EM-based target prior estimation.

    Parameters
    ----------
    max_iter : int
        Maximum EM iterations.
    tol : float
        Convergence tolerance for prior differences.
    eps : float
        Small constant for numerical stability. Classes (bins) whose source
        prior is at most ``eps`` are excluded from EM and get target prior 0.
    loglik_tol : float, optional
        If set, EM also stops (``converged=True``) once the mean target
        log-likelihood ``mean_i log sum_k p_ik q_k / pi_k`` improves by less
        than ``loglik_tol`` nats per row in one iteration. Useful for many
        overlapping classes (fine regression bins), where the prior iterate
        drifts too slowly for the ``tol`` criterion while the fit has stopped
        improving. ``None`` (default) keeps the ``tol`` criterion only.

    Examples
    --------
    >>> from torchregress.test_time import LabelShiftEMConfig
    >>> LabelShiftEMConfig(max_iter=50).max_iter
    50
    """

    max_iter: int = 100
    tol: float = 1.0e-6
    eps: float = 1.0e-8
    loglik_tol: float | None = None

    def __post_init__(self) -> None:
        if self.loglik_tol is not None and not self.loglik_tol > 0.0:
            raise ValueError(f"loglik_tol must be positive when set, got {self.loglik_tol}")


@dataclass(frozen=True)
class LabelShiftEstimate:
    """
    Results container for EM label shift estimation.

    Parameters
    ----------
    source_prior : np.ndarray
        Estimated or provided source label prior distribution.
    target_prior : np.ndarray
        Estimated target label prior distribution.
    iterations : int
        Number of EM iterations executed.
    converged : bool
        Whether the estimation converged within tolerance.

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import estimate_target_prior_em
    >>> p = np.tile([0.7, 0.3], (100, 1))
    >>> est = estimate_target_prior_em(p, source_prior=np.array([0.5, 0.5]))
    >>> type(est).__name__, est.converged
    ('LabelShiftEstimate', True)
    """

    source_prior: np.ndarray
    target_prior: np.ndarray
    iterations: int
    converged: bool


def apply_label_shift_correction(
    probabilities: np.ndarray,
    *,
    source_prior: np.ndarray,
    target_prior: np.ndarray,
    eps: float = 1.0e-8,
) -> np.ndarray:
    """Apply posterior correction under label shift using prior ratios.

    Examples:
        >>> import numpy as np
        >>> from torchregress.test_time import apply_label_shift_correction
        >>> p = np.array([[0.5, 0.5]])
        >>> apply_label_shift_correction(
        ...     p, source_prior=np.array([0.5, 0.5]), target_prior=np.array([0.8, 0.2])
        ... )
        array([[0.8, 0.2]])
    """
    probs = _normalize_rows(probabilities, eps)
    src = np.clip(np.asarray(source_prior, dtype=float), eps, None)
    tgt = np.clip(np.asarray(target_prior, dtype=float), eps, None)
    if probs.shape[1] != src.shape[0] or src.shape != tgt.shape:
        raise ValueError("prior shapes must match probability columns")
    corrected = probs * (tgt / src)[None, :]
    return corrected / np.clip(corrected.sum(axis=1, keepdims=True), eps, None)


def estimate_target_prior_em(
    probabilities: np.ndarray,
    *,
    source_prior: np.ndarray,
    sample_weights: np.ndarray | None = None,
    sample_size: int | None = None,
    random_state: int | None = 0,
    config: LabelShiftEMConfig | None = None,
) -> LabelShiftEstimate:
    """
    Estimate the target label prior from unlabeled predictions by EM
    (Saerens, Latinne & Decaestecker 2002).

    Each iteration reweights the source posteriors by ``q / pi`` (target over
    source prior), renormalises them per row and sets ``q`` to their mean.

    Parameters
    ----------
    probabilities : np.ndarray
        Target predicted probabilities ``[n, k]`` (rows are renormalised).
    source_prior : np.ndarray
        Source prior ``[k]``. Classes with source prior ``<= config.eps``
        are excluded (target prior 0): under label shift the target support
        lies inside the source support, and their ratio ``q / pi`` is
        otherwise unbounded.
    sample_weights : np.ndarray, optional
        Row weights for the M-step average (and the log-likelihood).
    sample_size : int, optional
        Subsample this many rows (without replacement) first.
    random_state : int, optional
        Seed for the subsample.
    config : LabelShiftEMConfig, optional
        Iteration limits and tolerances.

    Returns
    -------
    LabelShiftEstimate
        Source prior (clipped at ``eps``, normalised), target prior,
        iterations and convergence flag.

    Notes
    -----
    **Calibrated posteriors are required.** EM is the maximum-likelihood
    estimate of ``q`` only when ``probabilities`` are calibrated *source
    posteriors* ``p_s(y = k | x)`` whose source marginal is ``source_prior``
    (``E_s[p_s(y = k | x)] = pi_k``), and label shift holds at the level of
    the classes or bins (``p(x | y = k)`` shared by source and target).
    Binned Gaussians qualify only if ``N(mean, std)`` is a calibrated
    predictive ``p_s(y | x)``; for a prediction that is a noisy copy of the
    label with ``std`` the residual spread they are the likelihood
    ``p(pred | y)`` (no shrinkage toward the prior). With such miscalibrated
    probabilities EM converges to a biased fixed point. Calibrate first, or
    pass the mean source posterior as ``source_prior``;
    :func:`estimate_target_prior_bbse` needs only a confusion matrix and stays
    consistent without calibration. On many overlapping bins the maximum
    likelihood prior is an ill-posed deconvolution: iterating to the ``tol``
    criterion fits sampling noise, so prefer ``loglik_tol`` there.

    References
    ----------
    .. [1] Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the
       outputs of a classifier to new a priori probabilities: a simple
       procedure. *Neural Computation*, 14(1), 21-41.

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import estimate_target_prior_em
    >>> rng = np.random.default_rng(0)
    >>> p_tgt = rng.dirichlet([4.0, 1.0], size=400)
    >>> est = estimate_target_prior_em(p_tgt, source_prior=np.array([0.5, 0.5]))
    >>> bool(est.target_prior[0] > 0.5), est.converged
    (True, True)
    """
    if source_prior is None:
        raise ValueError("source_prior must be explicitly provided for EM label-shift correction.")
    cfg = config or LabelShiftEMConfig()
    probs = _normalize_rows(probabilities, cfg.eps)
    probs, weights = _subsample_probabilities(
        probs,
        sample_weights,
        sample_size,
        random_state=random_state,
    )
    n_classes = probs.shape[1]
    src_raw = np.asarray(source_prior, dtype=float)
    if src_raw.shape != (n_classes,):
        raise ValueError("source_prior must have shape [n_classes]")
    src = np.clip(src_raw, cfg.eps, None)
    src = src / src.sum()

    # EM runs on the classes with source mass only.
    mass = np.clip(src_raw, 0.0, None)
    active = mass > cfg.eps * max(float(mass.sum()), cfg.eps)
    if active.all() or not active.any():
        active = np.ones(n_classes, dtype=bool)
        probs_a, src_a = probs, src
    else:
        probs_a = _normalize_rows(probs[:, active], cfg.eps)
        src_a = src[active] / src[active].sum()

    def _expand(prior_a: np.ndarray) -> np.ndarray:
        if active.all():
            return prior_a
        full = np.zeros(n_classes, dtype=float)
        full[active] = prior_a
        return full

    tgt = src_a.copy()
    prev_loglik: float | None = None
    for step in range(1, cfg.max_iter + 1):
        if cfg.loglik_tol is not None:
            evidence = (probs_a * (np.clip(tgt, cfg.eps, None) / src_a)[None, :]).sum(axis=1)
            log_ev = np.log(np.clip(evidence, cfg.eps, None))
            loglik = float(np.average(log_ev, weights=weights))
            if prev_loglik is not None and loglik - prev_loglik < cfg.loglik_tol:
                return LabelShiftEstimate(src, _expand(tgt), step - 1, True)
            prev_loglik = loglik
        corrected = apply_label_shift_correction(
            probs_a, source_prior=src_a, target_prior=tgt, eps=cfg.eps
        )
        new_tgt = (
            np.average(corrected, axis=0, weights=weights)
            if weights is not None
            else corrected.mean(axis=0)
        )
        new_tgt = np.clip(new_tgt, cfg.eps, None)
        new_tgt = new_tgt / new_tgt.sum()
        if np.max(np.abs(new_tgt - tgt)) < cfg.tol:
            return LabelShiftEstimate(src, _expand(new_tgt), step, True)
        tgt = new_tgt
    return LabelShiftEstimate(src, _expand(tgt), cfg.max_iter, False)


class PosteriorLabelShiftAdapter:
    r"""Label-shift correction of class or bin probabilities.

    Under label shift the law of the inputs given the label is shared and only the
    label marginal moves, from the source prior :math:`\pi` to a target prior :math:`q`;
    the target posterior is then :math:`p_t(k \mid x) \propto p_s(k \mid x)\,q_k/\pi_k`
    (Saerens, Latinne & Decaestecker 2002). The adapter takes predictions over ``K``
    classes or bins: a :class:`~torch.distributions.Categorical`, or a
    :class:`~torchregress.distributions.Histogram` whose rows share their edges.

    ``fit(dist, y)`` sets the source prior to the label frequencies of labelled source
    rows: class indices, or values counted in the histogram's bins (the end bins take
    values beyond the edges). ``source_prior=`` sets it directly instead.
    ``update(dist, x=None, y=None)`` estimates the target prior from a target batch: by
    EM on its predictions (:func:`estimate_target_prior_em`, which needs calibrated
    source posteriors), or as the frequencies of its labels ``y`` when they are given.
    Each update replaces the previous estimate; classes without source mass keep a
    target prior of zero. Calling the adapter returns the predictions reweighted by
    :math:`q / \pi` and renormalised per row, as a distribution of the same type. Until
    an update the target prior is the source prior and the call changes nothing.

    The labelled rows of ``fit`` and ``update`` are recorded for the calibration-row
    guard, so that a conformal step downstream refuses to reuse them; ``cv=`` on that
    step cannot refit an adapter that has been updated after its fit.

    Args:
        source_prior: The source prior over the ``K`` classes or bins, instead of
            ``fit``.
        sample_size: Run EM on at most this many rows of a batch (a random subsample).
        random_state: Seed of that subsample.
        config: EM iteration limits and tolerances.

    References
    ----------
    .. [1] Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs
       of a classifier to new a priori probabilities: a simple procedure. *Neural
       Computation*, 14(1), 21-41.
    .. [2] Lipton, Z. C., Wang, Y. X., & Smola, A. J. (2018). Detecting and Correcting
       for Label Shift with Black Box Predictors. In *ICML 2018*.
       https://arxiv.org/abs/1802.03916

    Examples
    --------
    >>> import torch
    >>> from torch.distributions import Categorical, Dirichlet
    >>> from torchregress.test_time import PosteriorLabelShiftAdapter
    >>> _ = torch.manual_seed(0)
    >>> target = Categorical(probs=Dirichlet(torch.tensor([4.0, 1.0])).sample((400,)))
    >>> adapter = PosteriorLabelShiftAdapter(source_prior=torch.tensor([0.5, 0.5]))
    >>> out = adapter.update(target)(target)  # a Categorical
    >>> bool(adapter.target_prior[0] > 0.5), out.probs.shape
    (True, torch.Size([400, 2]))
    """

    def __init__(
        self,
        *,
        source_prior: Optional[Union[Tensor, np.ndarray]] = None,
        sample_size: int | None = None,
        random_state: int | None = 0,
        config: LabelShiftEMConfig | None = None,
    ) -> None:
        self.sample_size = sample_size
        self.random_state = random_state
        self.config = config or LabelShiftEMConfig()
        self.source_prior: Optional[Tensor] = (
            None if source_prior is None else _prior(source_prior, "source_prior")
        )
        self.target_prior: Optional[Tensor] = None
        self.last_estimate: LabelShiftEstimate | None = None
        self._kind: Optional[type] = None
        self._edges: Optional[Tensor] = None
        self._log = RowLog()

    @property
    def _rows(self) -> tuple[Optional[Tensor], Optional[Tensor]]:
        return self._log.rows

    def _probs(self, dist: Distribution, who: str) -> Tensor:
        """The class or bin probabilities ``[..., K]`` of ``dist``."""
        kind = Histogram if isinstance(dist, Histogram) else type(dist)
        if kind not in (Categorical, Histogram):
            raise TypeError(
                f"{who} reweights the classes of a Categorical or the bins of a Histogram, "
                f"got {type(dist).__name__}"
            )
        if self._kind is not None and kind is not self._kind:
            raise TypeError(f"{who} was fitted on a {self._kind.__name__}, got a {kind.__name__}")
        probs: Tensor = cast(Any, dist).probs  # a Categorical or a Histogram
        k = probs.shape[-1]
        if self.source_prior is not None and k != self.source_prior.numel():
            raise ValueError(
                f"{who}: these predictions have {k} classes or bins, the source prior "
                f"{self.source_prior.numel()}"
            )
        if kind is Histogram and _values_checked():
            edges = cast(Histogram, dist).edges.reshape(-1, k + 1)
            ref = edges[0] if self._edges is None else self._edges.to(edges)
            if not torch.allclose(edges, ref.expand_as(edges)):
                raise ValueError(
                    f"{who} needs histograms with the same edges for every row, and the "
                    "edges it was fitted on"
                )
        return probs

    def _counts(
        self, dist: Distribution, probs: Tensor, y: Any, weights: Any, who: str
    ) -> tuple[Tensor, Tensor]:
        """Label frequencies over the ``K`` classes or bins of ``dist`` (probabilities
        ``probs``), and the labels as given."""
        k = probs.shape[-1]
        labels = torch.as_tensor(y, device=probs.device)
        if labels.shape != dist.batch_shape:
            raise ValueError(
                f"{who}: y has shape {tuple(labels.shape)}, the predictions' batch "
                f"{tuple(dist.batch_shape)} (one label per row)"
            )
        if isinstance(dist, Histogram):
            inner = dist.edges.reshape(-1, k + 1)[0, 1:-1].contiguous()
            index = torch.searchsorted(inner, labels.to(inner.dtype).reshape(-1), right=True)
        else:
            if labels.is_floating_point() and not bool((labels == labels.round()).all()):
                raise ValueError(f"{who}: class labels must be integers")
            index = labels.reshape(-1).to(torch.long)
            if index.numel() and (int(index.min()) < 0 or int(index.max()) >= k):
                raise ValueError(f"{who}: class labels must be in [0, {k})")
        w = None
        if weights is not None:
            w = torch.as_tensor(weights, dtype=torch.float64, device=index.device).reshape(-1)
            if w.numel() != index.numel():
                raise ValueError(f"{who}: weights has {w.numel()} entries for {index.numel()} rows")
        counts = torch.bincount(index, weights=w, minlength=k).to(torch.float64).cpu()
        if not counts.sum() > 0:
            raise ValueError(f"{who} needs at least one labelled row with positive weight")
        return counts, labels

    @records_fit
    def fit(
        self, dist: Distribution, y: Any, *, rows: Optional[Tensor] = None
    ) -> PosteriorLabelShiftAdapter:
        """The source prior: label frequencies of labelled source rows ``(dist, y)``,
        with ``y`` one class index (Categorical) or value (Histogram) per row. ``rows``
        are optional integer row ids."""
        who = "PosteriorLabelShiftAdapter.fit"
        self.source_prior = None
        self._kind = self._edges = None
        probs = self._probs(dist, who)
        k = probs.shape[-1]
        counts, labels = self._counts(dist, probs, y, None, who)
        self.source_prior = counts / counts.sum()
        self._kind = Histogram if isinstance(dist, Histogram) else Categorical
        if isinstance(dist, Histogram):
            self._edges = dist.edges.reshape(-1, k + 1)[0].detach().clone()
        self.target_prior, self.last_estimate = None, None
        self._log = RowLog()
        self._log.add(*row_keys(dist, labels, rows))
        return self

    def _fitted(self, who: str) -> Tensor:
        if self.source_prior is None:
            raise RuntimeError(
                f"{who} must be fitted before use: call fit(dist, y) on labelled source "
                "rows, or pass source_prior="
            )
        return self.source_prior

    def update(
        self,
        dist: Distribution,
        x: Optional[Tensor] = None,
        y: Any = None,
        *,
        weights: Any = None,
        rows: Optional[Tensor] = None,
    ) -> PosteriorLabelShiftAdapter:
        """Estimate the target prior from a target batch: by EM on the predictions
        ``dist`` (``weights``, one per row, weight the EM average), or as the (weighted)
        frequencies of labels ``y``. ``x`` is not used."""
        del x
        who = "PosteriorLabelShiftAdapter.update"
        source = self._fitted(who)
        probs = self._probs(dist, who)
        k = probs.shape[-1]
        if y is None:
            p = probs.detach().reshape(-1, k).to(torch.float64).cpu().numpy()
            w = None
            if weights is not None:
                w = np.asarray(torch.as_tensor(weights).detach().cpu(), dtype=float).reshape(-1)
            estimate = estimate_target_prior_em(
                p,
                source_prior=source.numpy(),
                sample_weights=w,
                sample_size=self.sample_size,
                random_state=self.random_state,
                config=self.config,
            )
            self.last_estimate = estimate
            target = torch.as_tensor(estimate.target_prior, dtype=torch.float64)
        else:
            counts, labels = self._counts(dist, probs, y, weights, who)
            counts = torch.where(source > self.config.eps, counts, torch.zeros_like(counts))
            if not counts.sum() > 0:
                raise ValueError(f"{who}: every label falls in a class without source mass")
            target = counts / counts.sum()
            self._log.add(*row_keys(dist, labels, rows))
        self.target_prior = target
        try:  # its state no longer follows from its fit alone
            setattr(self, _FIT, None)
        except AttributeError:
            pass
        return self

    def __call__(self, dist: Distribution) -> Distribution:
        """``dist`` reweighted by ``target_prior / source_prior``, renormalised per row:
        a Categorical, or a Histogram on the same edges."""
        who = "PosteriorLabelShiftAdapter"
        source = self._fitted(who)
        probs = self._probs(dist, who)
        if self.target_prior is not None:
            eps = self.config.eps
            ratio = self.target_prior.to(probs).clamp_min(eps) / source.to(probs).clamp_min(eps)
            probs = probs.clamp_min(eps)
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(eps) * ratio
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(eps)
        if isinstance(dist, Histogram):
            out: Distribution = Histogram(dist.edges, probs, validate_args=False)
        else:
            out = Categorical(probs=probs, validate_args=False)
        return mark(out, dist, self)


def _prior(value: Any, name: str) -> Tensor:
    prior = torch.as_tensor(np.asarray(value, dtype=float) if not torch.is_tensor(value) else value)
    prior = prior.detach().to(torch.float64).cpu().reshape(-1)
    if prior.numel() == 0 or not bool(torch.isfinite(prior).all()) or bool((prior < 0).any()):
        raise ValueError(f"{name} must be a non-empty vector of non-negative finite values")
    if not prior.sum() > 0:
        raise ValueError(f"{name} needs positive mass")
    return prior / prior.sum()


def gaussian_bin_edges_from_targets(targets: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Compute bin edges for continuous target discretization.

    Parameters
    ----------
    targets : np.ndarray
        Array of continuous target values.
    n_bins : int
        Desired number of bins.

    Returns
    -------
    np.ndarray
        Sorted array of unique bin edges.

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import gaussian_bin_edges_from_targets
    >>> gaussian_bin_edges_from_targets(np.arange(100.0), n_bins=4)
    array([ 0.  , 24.75, 49.5 , 74.25, 99.  ])
    """
    values = np.asarray(targets, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("targets must be non-empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("targets must contain only finite values")
    quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    edges = np.quantile(values, quantiles)
    edges = np.unique(edges)
    if edges.size < 3:
        lo = float(np.min(values))
        hi = float(np.max(values))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, max(2, int(n_bins)) + 1, dtype=float)
    return edges.astype(np.float64, copy=False)


def gaussian_bin_probabilities(
    mean: np.ndarray,
    std: np.ndarray,
    bin_edges: np.ndarray,
    *,
    eps: float = 1.0e-8,
) -> np.ndarray:
    """
    Calculate probability mass in each bin for Gaussian predictions.

    Parameters
    ----------
    mean : np.ndarray
        Array of predicted Gaussian means.
    std : np.ndarray
        Array of predicted Gaussian standard deviations.
    bin_edges : np.ndarray
        Sorted array of bin edges.
    eps : float
        Small positive constant for numerical stability.

    Returns
    -------
    np.ndarray
        Bin probabilities of shape [batch, n_bins].

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import gaussian_bin_probabilities
    >>> p = gaussian_bin_probabilities(np.zeros(2), np.ones(2), np.array([-np.inf, 0.0, np.inf]))
    >>> p.round(3)
    array([[0.5, 0.5],
           [0.5, 0.5]])
    """
    mu = np.asarray(mean, dtype=np.float64).reshape(-1, 1)
    sigma = np.clip(np.asarray(std, dtype=np.float64).reshape(-1, 1), eps, None)
    z = (bin_edges[None, :] - mu) / sigma
    cdf = 0.5 * (1.0 + np.vectorize(erf, otypes=[np.float64])(z / np.sqrt(2.0)))
    probs = np.diff(cdf, axis=1)
    probs = np.clip(probs, eps, None)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), eps, None)


def gaussian_moments_from_binned_probabilities(
    probabilities: np.ndarray,
    bin_edges: np.ndarray,
    *,
    eps: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct Gaussian mean and standard deviation from discrete bin probabilities.

    Parameters
    ----------
    probabilities : np.ndarray
        Bin probabilities of shape [batch, n_bins].
    bin_edges : np.ndarray
        Sorted array of bin edges.
    eps : float
        Small positive constant for numerical stability.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Reconstructed mean and standard deviation, in the promoted dtype of
        ``probabilities`` and ``bin_edges`` (float64 for float64 edges; never
        down-cast to float32, which loses sub-0.03 resolution at offsets ~3e5).

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import gaussian_moments_from_binned_probabilities
    >>> edges = np.array([-1.0, 0.0, 1.0])
    >>> mean, std = gaussian_moments_from_binned_probabilities(np.array([[0.5, 0.5]]), edges)
    >>> mean.round(3)
    array([0.])
    """
    probs = _normalize_rows(probabilities, eps)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mean = probs @ centers
    second = probs @ (centers**2)
    var = np.clip(second - mean**2, eps, None)
    return mean, np.sqrt(var)


@dataclass(frozen=True)
class GaussianLabelShiftConfig:
    """
    Configuration options for continuous Gaussian label shift correction.

    Parameters
    ----------
    n_bins : int
        Number of bins for discretization.
    estimation_rows : Optional[int]
        Number of rows to subsample for prior estimation.
    top_fraction : Optional[float]
        Fraction of high-confidence predictions to select.
    reference_size : Optional[int]
        Reference sample size for local consistency calculation.
    seed : Optional[int]
        Random seed for reproducibility.
    eps : float
        Small positive constant.

    Examples
    --------
    >>> from torchregress.test_time import GaussianLabelShiftConfig
    >>> GaussianLabelShiftConfig(n_bins=16).n_bins
    16
    """

    n_bins: int = 32
    estimation_rows: int | None = None
    top_fraction: float | None = 0.5
    reference_size: int | None = 2048
    seed: int | None = 0
    eps: float = 1.0e-8


def correct_gaussian_predictions_for_label_shift(
    *,
    mean: np.ndarray,
    std: np.ndarray,
    source_targets: np.ndarray,
    features: np.ndarray | None = None,
    config: GaussianLabelShiftConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """
    Correct continuous Gaussian predictions for test-time label shift.

    Discretizes the continuous targets into quantiles, runs EM target-prior
    estimation on binned probabilities, and maps corrected probabilities
    back to Gaussian mean and standard deviation.

    Parameters
    ----------
    mean : np.ndarray
        Predicted Gaussian means.
    std : np.ndarray
        Predicted Gaussian standard deviations.
    source_targets : np.ndarray
        Target labels from the source domain.
    features : Optional[np.ndarray]
        Input features for consistency weighting.
    config : Optional[GaussianLabelShiftConfig]
        Configuration options.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict[str, object]]
        Corrected mean, corrected standard deviation, and metadata dictionary.

    Examples
    --------
    >>> import numpy as np
    >>> from torchregress.test_time import correct_gaussian_predictions_for_label_shift
    >>> rng = np.random.default_rng(0)
    >>> y_src = rng.normal(size=500)
    >>> mean, std = rng.normal(1.0, 0.5, size=200), np.full(200, 1.0)
    >>> new_mean, new_std, info = correct_gaussian_predictions_for_label_shift(
    ...     mean=mean, std=std, source_targets=y_src
    ... )
    >>> new_mean.shape, new_std.shape
    ((200,), (200,))
    """
    cfg = config or GaussianLabelShiftConfig()
    bin_edges = gaussian_bin_edges_from_targets(source_targets, cfg.n_bins)
    src_t = np.asarray(source_targets, dtype=np.float64)
    source_prior = np.histogram(src_t, bins=bin_edges)[0].astype(np.float64)
    source_prior = np.clip(source_prior, cfg.eps, None)
    source_prior = source_prior / source_prior.sum()
    probs = gaussian_bin_probabilities(mean, std, bin_edges, eps=cfg.eps)
    weights = None
    if features is not None and len(features) == len(probs):
        weights = local_consistency_weights(
            features,
            probs,
            config=LocalConsistencyConfig(
                k=min(5, max(1, len(probs) - 1)),
                reference_size=cfg.reference_size,
                random_state=cfg.seed,
            ),
        )
    mask = (
        select_high_confidence(
            probs,
            top_fraction=cfg.top_fraction,
            min_count=min(max(16, probs.shape[1] * 2), probs.shape[0]),
        )
        if cfg.top_fraction is not None
        else np.ones(probs.shape[0], dtype=bool)
    )
    estimate = estimate_target_prior_em(
        probs[mask],
        source_prior=source_prior,
        sample_weights=weights[mask] if weights is not None else None,
        sample_size=cfg.estimation_rows,
        random_state=cfg.seed,
        config=LabelShiftEMConfig(eps=cfg.eps),
    )
    corrected = apply_label_shift_correction(
        probs, source_prior=source_prior, target_prior=estimate.target_prior, eps=cfg.eps
    )
    corrected_mean, corrected_std = gaussian_moments_from_binned_probabilities(
        corrected, bin_edges, eps=cfg.eps
    )
    # Return in the dtype of the supplied predictions (float64 stays float64).
    out_dtype = np.result_type(np.asarray(mean).dtype, np.asarray(std).dtype)
    if np.issubdtype(out_dtype, np.floating):
        corrected_mean = corrected_mean.astype(out_dtype, copy=False)
        corrected_std = corrected_std.astype(out_dtype, copy=False)
    metadata: dict[str, object] = {
        "target_prior": estimate.target_prior.tolist(),
        "source_prior": estimate.source_prior.tolist(),
        "estimate_converged": bool(estimate.converged),
        "estimate_iterations": int(estimate.iterations),
        "selected_rows": int(mask.sum()),
    }
    return corrected_mean, corrected_std, metadata


def estimate_target_prior_bbse(
    probabilities_source: np.ndarray,
    labels_source: np.ndarray,
    probabilities_target: np.ndarray,
    *,
    cond_threshold: float = 1e8,
) -> np.ndarray:
    """
    Estimate target priors under label shift with BBSE (Black-Box Shift
    Estimation, Lipton, Wang & Smola 2018): invert the source confusion matrix
    against the target mean predicted-label distribution.

    Args:
        probabilities_source: Source predicted probabilities [n_source, k].
        labels_source: True source labels [n_source] (integers in [0, k)).
        probabilities_target: Target predicted probabilities [n_target, k].
        cond_threshold: Raise if the confusion-matrix condition number
            (2-norm) exceeds this value.

    Returns:
        Estimated target prior ``w`` [k], the solution of ``C^T w = mu`` where
        ``C[i, j] = P(pred=j | y=i)`` and ``mu`` is the target distribution of
        predicted labels. Entries may be negative or exceed 1 — BBSE is an
        unbiased but unconstrained moment estimate.

    Examples:
        >>> import numpy as np
        >>> from torchregress.test_time import estimate_target_prior_bbse
        >>> rng = np.random.default_rng(0)
        >>> y_src = rng.integers(0, 2, 500)
        >>> p_src = np.where(y_src[:, None] == np.arange(2), 0.8, 0.2)
        >>> p_tgt = np.tile([0.8, 0.2], (500, 1))
        >>> estimate_target_prior_bbse(p_src, y_src, p_tgt).round(2)
        array([1., 0.])
    """
    probs_src = _normalize_rows(probabilities_source, eps=1e-12)
    probs_tgt = _normalize_rows(probabilities_target, eps=1e-12)
    labels = np.asarray(labels_source).astype(int).ravel()
    n_classes = probs_src.shape[1]
    if probs_tgt.shape[1] != n_classes:
        raise ValueError(
            f"source probabilities have {n_classes} classes but target has {probs_tgt.shape[1]}"
        )
    if labels.size != probs_src.shape[0]:
        raise ValueError("labels_source must align row-wise with probabilities_source")
    if labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError(f"labels_source values must be integers in [0, {n_classes})")

    counts = np.zeros((n_classes, n_classes), dtype=np.float64)
    for true_cls, pred_cls in zip(labels, probs_src.argmax(axis=1), strict=True):
        counts[true_cls, pred_cls] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    confusion = counts / np.clip(row_sums, 1e-12, None)

    mu_counts = np.bincount(probs_tgt.argmax(axis=1), minlength=n_classes).astype(np.float64)
    mu = mu_counts / max(mu_counts.sum(), 1.0)

    confusion_t = torch.from_numpy(confusion.T)  # solve C^T w = mu
    cond = torch.linalg.cond(confusion_t)
    if not bool(torch.isfinite(cond)) or float(cond) > float(cond_threshold):
        raise ValueError(f"confusion matrix ill-conditioned (cond={float(cond):.2e})")

    weights = torch.linalg.solve(confusion_t, torch.from_numpy(mu))
    return weights.numpy().astype(np.float64)


__all__ = [
    "GaussianLabelShiftConfig",
    "LabelShiftEMConfig",
    "LabelShiftEstimate",
    "PosteriorLabelShiftAdapter",
    "apply_label_shift_correction",
    "correct_gaussian_predictions_for_label_shift",
    "estimate_target_prior_em",
    "estimate_target_prior_bbse",
    "gaussian_bin_edges_from_targets",
    "gaussian_bin_probabilities",
    "gaussian_moments_from_binned_probabilities",
]
