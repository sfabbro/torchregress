"""
Tensor operations for regression tasks.

This module provides functions for common tensor operations used in
regression, including tensor conversion and masked reductions.
"""

import math
from typing import Optional

import torch

# Gaussian consistency constant for the median absolute deviation: 1 / Phi^{-1}(3/4),
# so that ``_MAD_TO_SIGMA * MAD`` estimates the standard deviation of a normal sample.
_MAD_TO_SIGMA = 1.482602218505602


def _median(values: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False) -> torch.Tensor:
    """Median that averages the two middle values for even counts.

    ``torch.median`` returns the *lower* median, which differs from
    ``numpy.median`` / ``scipy`` / ``sklearn`` for even sample sizes.

    Parameters
    ----------
    values : Tensor
        Input values.
    dim : int, optional
        Reduction dimension; ``None`` reduces over all elements.
    keepdim : bool
        Keep the reduced dimension (size 1); ignored when ``dim`` is ``None``.

    Returns
    -------
    Tensor
        The median (NaN for an empty reduction).
    """
    if values.ndim == 0:
        return values.clone()
    if dim is None:
        values = values.reshape(-1)
        dim = 0
        keepdim = False
    n = values.shape[dim]
    if n == 0:
        shape = list(values.shape)
        if keepdim:
            shape[dim] = 1
        else:
            del shape[dim]
        return torch.full(shape, float("nan"), device=values.device, dtype=values.dtype)
    ordered = torch.sort(values, dim=dim).values
    lower = ordered.narrow(dim, (n - 1) // 2, 1)
    upper = ordered.narrow(dim, n // 2, 1)
    mid = 0.5 * (lower + upper)
    return mid if keepdim else mid.squeeze(dim)


def float_dtype(*tensors: object) -> torch.dtype:
    """Floating dtype that boolean/integer intermediates should adopt.

    Returns the promoted dtype of all floating-point tensors among ``tensors``
    (so float64 inputs keep float64), falling back to
    :func:`torch.get_default_dtype` when none is floating.  Never hard-codes
    float32.
    """
    dtype: Optional[torch.dtype] = None
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            dtype = t.dtype if dtype is None else torch.promote_types(dtype, t.dtype)
    return dtype if dtype is not None else torch.get_default_dtype()


def apply_mask(tensor: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """
    Apply a mask to a tensor.

    Args:
        tensor: Input tensor of any shape
        mask: Boolean mask with compatible shape for broadcasting

    Returns:
        Original tensor if mask is None, otherwise a copy with masked values set to 0

    Examples:
        >>> x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> mask = torch.tensor([True, False, True, False])
        >>> apply_mask(x, mask)
        tensor([1., 0., 3., 0.])
    """
    if mask is None:
        return tensor

    return torch.where(mask, tensor, torch.zeros_like(tensor))


def prepare_cross_covariance(
    cov_xy: torch.Tensor,
    n_dims_x: int,
    n_dims_y: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Prepare cross-covariance matrix for correlated input-output noise.
    """
    if cov_xy is None:
        return torch.zeros((n_dims_y, n_dims_x), device=device, dtype=dtype)

    if isinstance(cov_xy, torch.Tensor):
        cov_xy = cov_xy.to(device=device, dtype=dtype)
        if cov_xy.shape == (n_dims_y, n_dims_x):
            return cov_xy
        raise ValueError(
            f"Cross-covariance shape {cov_xy.shape} doesn't match required shape "
            f"({n_dims_y}, {n_dims_x})."
        )

    raise TypeError(f"Cross-covariance must be a tensor, got {type(cov_xy).__name__}")


def prepare_model_input_for_gradients(x: torch.Tensor) -> torch.Tensor:
    """
    Prepare model input for gradient calculation.
    """
    if x.requires_grad:
        return x
    return x.clone().requires_grad_(True)


def compute_model_gradients(
    y_pred: torch.Tensor,
    x: torch.Tensor,
    n_features_y: int,
    create_graph: Optional[bool] = None,
) -> torch.Tensor:
    """
    Compute gradients of model predictions with respect to inputs (Jacobian per sample).

    When autograd is enabled the Jacobian is built with ``create_graph=True`` so
    that quantities derived from it (e.g. the propagated EIV variance
    ``J Sigma_x J^T``) stay differentiable w.r.t. the model parameters; under
    ``torch.no_grad()`` / inference the graph is not built.

    Parameters
    ----------
    y_pred : torch.Tensor
        Model outputs ``[batch, n_features_y]`` computed from ``x``.
    x : torch.Tensor
        Model inputs ``[batch, n_features_x]`` with ``requires_grad=True``.
    n_features_y : int
        Number of output features.
    create_graph : bool, optional
        Build a differentiable Jacobian.  Defaults to
        ``torch.is_grad_enabled()``; callers that compute the Jacobian inside
        ``torch.enable_grad()`` pass the OUTER grad mode so evaluation under
        ``torch.no_grad()`` does not build a double-backward graph.

    Returns
    -------
    torch.Tensor
        Per-sample Jacobian ``[batch, n_features_y, n_features_x]``.
    """
    batch_size = x.shape[0]
    if create_graph is None:
        create_graph = torch.is_grad_enabled()
    n_features_x = x.shape[1]

    if n_features_y == 1:
        grads = torch.autograd.grad(
            outputs=y_pred,
            inputs=x,
            grad_outputs=torch.ones_like(y_pred),
            create_graph=create_graph,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grads.view(batch_size, 1, n_features_x)
    else:
        # Multi-output case: need Jacobian per sample
        # We compute this efficiently using batched gradients over the output dimension
        grad_outputs = (
            torch.eye(n_features_y, device=x.device, dtype=x.dtype)
            .unsqueeze(1)
            .expand(-1, batch_size, -1)
        )
        grads = torch.autograd.grad(
            outputs=y_pred,
            inputs=x,
            grad_outputs=grad_outputs,
            create_graph=create_graph,
            retain_graph=True,
            only_inputs=True,
            is_grads_batched=True,
        )[0]
        return grads.transpose(0, 1)


def calculate_gaussian_nll(
    residuals: torch.Tensor, var: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """
    Calculate Gaussian negative log-likelihood.
    """
    if residuals.numel() == 0:
        return torch.zeros(0, device=residuals.device, dtype=residuals.dtype)

    device = residuals.device
    dtype = residuals.dtype

    elementwise_diagonal = var.shape == residuals.shape or var.dim() == residuals.dim() - 1
    full_covariance = var.dim() == residuals.dim() + 1

    if elementwise_diagonal:
        # Diagonal covariance case.  A per-sample variance (dim == residuals.dim() - 1,
        # leading axis = batch) is broadcast over the trailing feature axis.
        if var.shape != residuals.shape and var.dim() >= 1 and var.shape[0] == residuals.shape[0]:
            var = var.unsqueeze(-1)
        nll = 0.5 * (torch.log(var + eps) + (residuals**2) / (var + eps))
        nll = torch.sum(nll, dim=1)
        nll = nll + 0.5 * residuals.shape[1] * math.log(2 * math.pi)
    elif full_covariance:
        # Full covariance case [batch, Dy, Dy]
        # Add jitter for stability
        Dy = residuals.shape[1]
        jitter = torch.eye(Dy, device=device, dtype=dtype) * eps
        var_stable = var + jitter

        mvn = torch.distributions.MultivariateNormal(
            torch.zeros_like(residuals), covariance_matrix=var_stable
        )
        nll = -mvn.log_prob(residuals)
    else:
        raise AssertionError(
            "calculate_gaussian_nll supports var with the same shape as residuals "
            f"{tuple(residuals.shape)} (elementwise), a broadcastable per-sample diagonal "
            f"with dim == residuals.dim() - 1, or a full covariance [batch, D, D]; "
            f"got {tuple(var.shape)}"
        )

    return nll


def calculate_propagated_variance(
    grad: torch.Tensor,
    sigma_x: torch.Tensor,
    sigma_y: Optional[torch.Tensor] = None,
    sigma_xy: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Calculate propagated variance from input to output.
    """
    propagated_var = grad @ sigma_x @ grad.transpose(-1, -2)

    if sigma_y is not None:
        propagated_var += sigma_y

    if sigma_xy is not None:
        propagated_var -= grad @ sigma_xy.transpose(-1, -2) + sigma_xy @ grad.transpose(-1, -2)

    return propagated_var
