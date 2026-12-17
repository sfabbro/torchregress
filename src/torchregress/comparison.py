"""Shared helpers for reproducible comparison examples and summary artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch

from torchregress.utils.pytorch_compat import set_all_seeds

__all__ = [
    "compute_point_metrics",
    "print_comparison_summary",
    "print_fairness_notes",
    "set_comparison_seed",
    "timed_call",
    "write_comparison_summary_json",
]


def set_comparison_seed(seed: int) -> None:
    """Set Python/NumPy/PyTorch RNGs for reproducible comparisons.

    Examples:
        >>> import torch
        >>> from torchregress.comparison import set_comparison_seed
        >>> set_comparison_seed(0)
        >>> a = torch.rand(1)
        >>> set_comparison_seed(0)
        >>> bool(torch.equal(a, torch.rand(1)))
        True
    """
    set_all_seeds(seed)


def timed_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, float]:
    """Run ``fn`` and return ``(result, elapsed_seconds)``.

    Examples:
        >>> from torchregress.comparison import timed_call
        >>> result, seconds = timed_call(sum, [1, 2, 3])
        >>> result, seconds >= 0
        (6, True)
    """
    start = perf_counter()
    result = fn(*args, **kwargs)
    elapsed = perf_counter() - start
    return result, elapsed


def compute_point_metrics(y_pred: torch.Tensor, y_true: torch.Tensor) -> dict[str, float]:
    """Compute common point-prediction regression metrics.

    Parameters
    ----------
    y_pred : Tensor
        Point predictions, shape ``[N]``, ``[N, 1]`` or ``[N, D]``.
    y_true : Tensor
        Targets with the same number of elements as ``y_pred``.  A ``[N, 1]`` /
        ``[N]`` shape mismatch is reconciled by reshaping ``y_pred`` to
        ``y_true.shape`` (it is never broadcast to ``[N, N]``).

    Returns
    -------
    dict[str, float]
        ``MSE`` and ``MAE`` averaged over all elements, and ``R2`` computed per
        output (around that output's own target mean) and uniformly averaged over
        outputs, as in ``sklearn.metrics.r2_score``.  ``R2`` is NaN when any output
        has zero target variance.

    Examples
    --------
    >>> import torch
    >>> from torchregress.comparison import compute_point_metrics
    >>> m = compute_point_metrics(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 4.0]))
    >>> sorted(m)
    ['MAE', 'MSE', 'R2']
    """
    y_pred_t = y_pred.detach()
    y_true_t = y_true.detach().to(y_pred_t.device)
    if y_pred_t.numel() == y_true_t.numel() and y_pred_t.shape != y_true_t.shape:
        y_pred_t = y_pred_t.reshape(y_true_t.shape)

    mse = torch.mean((y_pred_t - y_true_t) ** 2).item()
    mae = torch.mean(torch.abs(y_pred_t - y_true_t)).item()

    yt2 = y_true_t.reshape(-1, 1) if y_true_t.ndim <= 1 else y_true_t.reshape(y_true_t.shape[0], -1)
    yp2 = y_pred_t.reshape(yt2.shape)
    ss_res = torch.sum((yt2 - yp2) ** 2, dim=0)
    ss_tot = torch.sum((yt2 - yt2.mean(dim=0)) ** 2, dim=0)
    r2 = (1.0 - ss_res / ss_tot).mean().item() if bool((ss_tot > 0).all()) else float("nan")

    return {"MSE": mse, "MAE": mae, "R2": r2}


def print_fairness_notes(
    *,
    title: str,
    seed_policy: str,
    train_budget: str,
    metric_policy: str,
) -> None:
    """Print a compact comparability statement for example outputs.

    Examples:
        >>> from torchregress.comparison import print_fairness_notes
        >>> print_fairness_notes(
        ...     title="demo",
        ...     seed_policy="seed 0",
        ...     train_budget="100 steps",
        ...     metric_policy="test MSE",
        ... )
        <BLANKLINE>
        [demo | comparison fairness]
          seeds:   seed 0
          budget:  100 steps
          metrics: test MSE
    """
    print(f"\n[{title} | comparison fairness]")
    print(f"  seeds:   {seed_policy}")
    print(f"  budget:  {train_budget}")
    print(f"  metrics: {metric_policy}")


def print_comparison_summary(
    title: str,
    rows: list[dict[str, Any]],
    metric_order: list[str] | None = None,
) -> None:
    """Print an aligned summary table for comparison examples.

    Examples:
        >>> from torchregress.comparison import print_comparison_summary
        >>> rows = [{"Method": "a", "MSE": 1.0}, {"Method": "b", "MSE": 0.5}]
        >>> print_comparison_summary("demo", rows)  # doctest: +NORMALIZE_WHITESPACE
        <BLANKLINE>
        demo
        Method | MSE
        -------+-------
        a      | 1.0000
        b      | 0.5000
    """
    if not rows:
        print(f"\n{title}\n(no rows)")
        return

    metric_order = metric_order or ["MSE", "MAE", "R2", "CRPS", "ECE", "train_s", "eval_s"]
    present_metrics = [m for m in metric_order if any(m in row for row in rows)]
    headers = ["Method", *present_metrics]
    include_notes = any(row.get("Notes") for row in rows)
    if include_notes:
        headers.append("Notes")

    table_rows: list[list[str]] = []
    for row in rows:
        vals = [str(row.get("Method", ""))]
        for key in present_metrics:
            value = row.get(key)
            if value is None:
                vals.append("-")
            elif isinstance(value, float):
                vals.append(f"{value:.4f}")
            else:
                vals.append(str(value))
        if include_notes:
            vals.append(str(row.get("Notes", "")))
        table_rows.append(vals)

    widths = [len(h) for h in headers]
    for r in table_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def _fmt(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    print(f"\n{title}")
    print(_fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for r in table_rows:
        print(_fmt(r))


def write_comparison_summary_json(
    path: str | Path,
    *,
    example: str,
    task: str,
    config: Any,
    rows: list[dict[str, Any]],
    notes: list[str] | None = None,
) -> Path:
    """Write a machine-readable summary artifact for comparison examples.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from torchregress.comparison import write_comparison_summary_json
        >>> out = Path(tempfile.mkdtemp()) / "summary.json"
        >>> path = write_comparison_summary_json(
        ...     out, example="demo", task="toy", config={}, rows=[]
        ... )
        >>> path.exists()
        True
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config_payload: Any
    if is_dataclass(config) and not isinstance(config, type):
        config_payload = asdict(config)
    elif hasattr(config, "__dict__"):
        config_payload = dict(vars(config))
    else:
        config_payload = config

    payload = {
        "artifact": "comparison_example_summary",
        "version": 1,
        "example": example,
        "task": task,
        "config": config_payload,
        "rows": rows,
        "notes": notes or [],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
