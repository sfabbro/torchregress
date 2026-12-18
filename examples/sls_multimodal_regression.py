"""Shared-budget comparison for multimodal regression: SLS vs. CQR vs. CTI."""

import argparse
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import Categorical, Distribution, MixtureSameFamily, Normal
from torch.utils.data import DataLoader, TensorDataset

from torchregress.comparison import (
    print_comparison_summary,
    print_fairness_notes,
    set_comparison_seed,
    timed_call,
    write_comparison_summary_json,
)
from torchregress.conformal import CQR, CTI, SLSConformal
from torchregress.distributions import contains
from torchregress.losses import SLSLoss


@dataclass(frozen=True)
class MultimodalComparisonConfig:
    seed: int = 260227
    n_train: int = 800
    n_cal: int = 400
    n_test: int = 400
    n_features: int = 1
    hidden: int = 32
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-2
    tau: float = 0.8  # 80% target coverage


class _MLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _simulate(cfg: MultimodalComparisonConfig) -> dict[str, Tensor]:
    set_comparison_seed(cfg.seed)
    n = cfg.n_train + cfg.n_cal + cfg.n_test
    x = torch.rand(n, cfg.n_features) * 2.0 - 1.0  # U([-1, 1])

    # Conditional bimodal distribution
    # If x < 0: unimodal around -1.0
    # If x >= 0: bimodal around -1.0 and 1.0
    y = torch.empty(n, 1)
    for i in range(n):
        xi = x[i, 0].item()
        noise = torch.randn(1) * 0.15
        if xi < 0:
            y[i, 0] = -1.0 + noise
        else:
            if torch.rand(1).item() < 0.5:
                y[i, 0] = -1.0 + noise
            else:
                y[i, 0] = 1.0 + noise

    split_train = cfg.n_train
    split_cal = cfg.n_train + cfg.n_cal

    return {
        "x_train": x[:split_train],
        "x_cal": x[split_train:split_cal],
        "x_test": x[split_cal:],
        "y_train": y[:split_train],
        "y_cal": y[split_train:split_cal],
        "y_test": y[split_cal:],
    }


def _train_cqr(data: dict[str, Tensor], cfg: MultimodalComparisonConfig) -> tuple[nn.Module, CQR]:
    # CQR model outputs lower/upper quantiles (2 outputs)
    model = _MLP(cfg.n_features, cfg.hidden, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    ds = TensorDataset(data["x_train"], data["y_train"])
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    # Levels: alpha/2 and 1 - alpha/2
    alpha = 1.0 - cfg.tau
    q_lo = alpha / 2.0
    q_hi = 1.0 - alpha / 2.0

    for _ in range(cfg.epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)

            # Pinball loss for quantiles
            diff = yb - preds
            loss_lo = torch.max(q_lo * diff[:, 0], (q_lo - 1.0) * diff[:, 0])
            loss_hi = torch.max(q_hi * diff[:, 1], (q_hi - 1.0) * diff[:, 1])
            loss = (loss_lo + loss_hi).mean()

            loss.backward()
            optimizer.step()

    # Conformalize
    model.eval()
    with torch.no_grad():
        cqr = CQR(alpha=alpha).fit(model(data["x_cal"]), data["y_cal"])
    return model, cqr


def _mixture(out: Tensor) -> Distribution:
    """The two-component Gaussian mixture of an MDN output ``[n, 5]`` (mean, log
    variance, mean, log variance, logit of the first weight)."""
    means = out[:, [0, 2]]
    scales = out[:, [1, 3]].exp().clamp(min=1e-4).sqrt()
    first = torch.sigmoid(out[:, 4])
    weights = torch.stack([first, 1.0 - first], dim=-1)
    return MixtureSameFamily(Categorical(probs=weights), Normal(means, scales))


def _train_cti(data: dict[str, Tensor], cfg: MultimodalComparisonConfig) -> tuple[nn.Module, CTI]:
    # CTI baseline: fit an MDN/GMM (predict mean1, log_var1, mean2, log_var2, logits)
    # 5 outputs total for a 2-component mixture
    model = _MLP(cfg.n_features, cfg.hidden, 5)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    ds = TensorDataset(data["x_train"], data["y_train"])
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    for _ in range(cfg.epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = -_mixture(model(xb)).log_prob(yb.squeeze(-1)).mean()  # MDN NLL
            loss.backward()
            optimizer.step()

    # Conformalize: CTI thresholds the mixture density of the held-out rows
    model.eval()
    with torch.no_grad():
        cti = CTI(alpha=1.0 - cfg.tau).fit(_mixture(model(data["x_cal"])), data["y_cal"])
    return model, cti


def _train_sls(
    data: dict[str, Tensor], cfg: MultimodalComparisonConfig
) -> tuple[SLSLoss, SLSConformal]:
    # SLS: train direct frontier and quantiles using SLSLoss
    # The context prediction model extracts features from X (identity here since X is 1D)
    # The loss function contains the SLS networks
    sls_loss = SLSLoss(
        d=1,
        context_dim=cfg.n_features,
        K=2,  # Union of K=2 components to handle modality
        mode="full",
        hidden_dim=cfg.hidden,
        tau=cfg.tau,
        warmup_steps=100,
        reduction="mean",
    )

    # We optimize the loss function parameters directly (which contains self.frontier and self.quantile_net)
    optimizer = torch.optim.Adam(sls_loss.parameters(), lr=cfg.lr)

    ds = TensorDataset(data["x_train"], data["y_train"])
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    for _ in range(cfg.epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = sls_loss(xb, yb)
            loss.backward()
            optimizer.step()

    # Conformalize
    alpha = 1.0 - cfg.tau
    sls_conformal = SLSConformal(sls_loss, alpha=alpha).fit(data["x_cal"], data["y_cal"])
    return sls_loss, sls_conformal


def _coverage_and_length(
    inside: Callable[[Tensor], Tensor],
    y_test: Tensor,
    y_min: float = -3.0,
    y_max: float = 3.0,
    grid_size: int = 601,
) -> tuple[float, float]:
    """Coverage of the prediction sets, and their mean length measured on a grid of
    target values (the sets of CTI and SLS may be unions of intervals).

    ``inside`` maps targets ``[*S, n]`` to membership ``[*S, n]``.
    """
    n = y_test.shape[0]
    grid = torch.linspace(y_min, y_max, grid_size).unsqueeze(-1).expand(grid_size, n)
    length = inside(grid).float().mean(0) * (y_max - y_min)
    coverage = inside(y_test.reshape(n)).float().mean().item()
    return coverage, length.mean().item()


def run_comparison(cfg: MultimodalComparisonConfig) -> list[dict[str, object]]:
    data = _simulate(cfg)

    # 1. Train CQR; a call returns the calibrated predictions of the test rows
    (model_cqr, cqr), train_cqr_s = timed_call(_train_cqr, data, cfg)
    with torch.no_grad():
        sets_cqr, eval_cqr_s = timed_call(lambda: cqr(model_cqr(data["x_test"])))
    cov_cqr, width_cqr = _coverage_and_length(
        lambda y: contains(sets_cqr, y.unsqueeze(-1)).squeeze(-1), data["y_test"]
    )

    # 2. Train CTI: the test rows' mixtures, carrying their density level sets
    (model_cti, cti), train_cti_s = timed_call(_train_cti, data, cfg)
    with torch.no_grad():
        sets_cti, eval_cti_s = timed_call(lambda: cti(_mixture(model_cti(data["x_test"]))))
    cov_cti, width_cti = _coverage_and_length(lambda y: contains(sets_cti, y), data["y_test"])

    # 3. Train SLS: a call on features returns the rows' regions
    (sls_loss, sls_conformal), train_sls_s = timed_call(_train_sls, data, cfg)
    region_sls, eval_sls_s = timed_call(sls_conformal, data["x_test"])
    cov_sls, width_sls = _coverage_and_length(
        lambda y: region_sls.contains(y.unsqueeze(-1)), data["y_test"]
    )

    return [
        {
            "Method": "CQR (Baseline)",
            "Coverage": cov_cqr,
            "AvgWidth": width_cqr,
            "train_s": train_cqr_s,
            "eval_s": eval_cqr_s,
            "Notes": "Equal-tailed quantiles, ignores bimodal gaps",
        },
        {
            "Method": "CTI (Plug-in)",
            "Coverage": cov_cti,
            "AvgWidth": width_cti,
            "train_s": train_cti_s,
            "eval_s": eval_cti_s,
            "Notes": "Density GMM estimation + thresholding",
        },
        {
            "Method": "SLS (Direct)",
            "Coverage": cov_sls,
            "AvgWidth": width_sls,
            "train_s": train_sls_s,
            "eval_s": eval_sls_s,
            "Notes": "Direct volume minimization on Union of 2 flows",
        },
    ]


def main(
    cfg: MultimodalComparisonConfig | None = None, summary_json_path: str | None = None
) -> None:
    cfg = cfg or MultimodalComparisonConfig()
    rows = run_comparison(cfg)

    print_fairness_notes(
        title="Multimodal SLS Regression Comparison",
        seed_policy="fixed seed and shared bimodal split",
        train_budget="comparable epochs and model capacities",
        metric_policy="test set coverage, average prediction set length, runtime",
    )

    print_comparison_summary(
        "Multimodal method summary",
        rows,
        metric_order=["Coverage", "AvgWidth", "train_s", "eval_s"],
    )

    if summary_json_path is not None:
        out = write_comparison_summary_json(
            summary_json_path,
            example="examples/sls_multimodal_regression.py",
            task="Multimodal conditional interval prediction",
            config=cfg,
            rows=rows,
            notes=[
                "SLS uses UnionFrontier with K=2 components.",
                "CTI uses a 2-component MDN as the plug-in density model.",
                "CQR is equal-tailed and must cover the unimodal-to-bimodal gap.",
            ],
        )
        print(f"\nWrote summary JSON: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SLS multimodal regression example")
    parser.add_argument("--summary-json-path", type=str, default=None)
    args = parser.parse_args()
    main(summary_json_path=args.summary_json_path)
