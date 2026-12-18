"""
Comparison: post-hoc calibration and conformal wrappers on a Gaussian MLP.

Canonical task: a heteroscedastic synthetic regression problem with a fixed seed
and one shared train / calibration / test split. Every method starts from the
same Gaussian MLP (a plain PyTorch loop with ``GaussianNLLLoss`` on standardised
data, wrapped so that it outputs ``[mean, log_variance]`` in target units) and
reaches a 90% prediction interval in a different way:

* **Gaussian MLP (uncalibrated)** - ``mean +- z_0.95 * std`` straight from the head.
* **CalibratedRegressor(vts)** - ``torchregress.estimators.CalibratedRegressor``
  fits one variance temperature ``T`` on the calibration rows:
  ``N(mu, T sigma^2)``.
* **CalibratedRegressor(isotonic+vts)** - isotonic mean map on half of the
  calibration rows, variance temperature on the other half.
* **ConformalRegressor(split)** - ``torchregress.estimators.ConformalRegressor``
  with absolute-residual split conformal on the Gaussian head's mean (no
  predictive density, so no NLL).
* **Deep ensemble + CalibratedRegressor** - ``n_members`` Gaussian MLPs (seeds
  ``seed, seed + 1, ...``) combined as an equal-weight mixture, a variance
  temperature and normalized split-conformal widths
  (``CalibratedRegressor(..., conformal=True)``) on the shared calibration rows.

Run::

    python examples/calibrated_regressor_comparison.py \\
        --summary-json-path reports/calibrated_regressor_comparison_latest.json

Notes / caveats
---------------
* The single-model rows share one trained MLP; their ``train_s`` is the
  calibration cost only and the base training time is printed separately.
* The ensemble row trains ``n_members`` models on the same training rows, so its
  training cost is about ``n_members`` times the single model's, and calibrates
  on the same calibration rows as the other rows.
* The temperature and the conformal threshold of the ensemble row are fitted
  on the same rows, so its coverage guarantee is approximate. Split conformal on
  a fixed calibration set guarantees marginal coverage only; Gaussian rows have
  no finite-sample guarantee at all.
* Coverage is measured on ``n_test`` rows (binomial standard error about 0.009 at
  1000 rows); differences of one or two points between rows are within noise.
* ``NLL`` is the Gaussian negative log-likelihood in target units (lower is
  better); ``IntervalScore`` is the proper scoring rule for central intervals.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from torchregress.comparison import (
    print_comparison_summary,
    print_fairness_notes,
    set_comparison_seed,
    timed_call,
    write_comparison_summary_json,
)
from torchregress.estimators import CalibratedRegressor, ConformalRegressor
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import interval_score


@dataclass(frozen=True)
class CalibratedComparisonConfig:
    seed: int = 20261014
    n_train: int = 1500
    n_cal: int = 500
    n_test: int = 1000
    n_features: int = 6
    hidden: tuple[int, ...] = (64, 64)
    epochs: int = 60
    batch_size: int = 128
    lr: float = 2e-3
    n_members: int = 3
    alpha: float = 0.1


def _simulate(cfg: CalibratedComparisonConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_train + cfg.n_cal + cfg.n_test
    X = rng.uniform(-2.0, 2.0, size=(n, cfg.n_features)).astype(np.float32)
    mean = np.sin(1.5 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] + 0.3 * X[:, 3] ** 2
    noise_std = 0.1 + 0.4 * np.abs(X[:, 0]) + 0.2 * (X[:, 4] > 1.0)
    y = (mean + noise_std * rng.standard_normal(n)).astype(np.float32)
    s, c = cfg.n_train, cfg.n_train + cfg.n_cal
    return {
        "X_train": X[:s],
        "y_train": y[:s],
        "X_cal": X[s:c],
        "y_cal": y[s:c],
        "X_test": X[c:],
        "y_test": y[c:],
    }


class GaussianMLP(nn.Module):
    """``[mean, log_variance]`` in target units from a net trained on standardised data."""

    def __init__(
        self,
        net: nn.Module,
        x_mean: torch.Tensor,
        x_std: torch.Tensor,
        y_mean: float,
        y_std: float,
    ) -> None:
        super().__init__()
        self.net = net
        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_std", x_std)
        self.y_mean, self.y_std = y_mean, y_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net((x - self.x_mean) / self.x_std)
        mean = out[:, :1] * self.y_std + self.y_mean
        log_var = out[:, 1:2] + 2.0 * math.log(self.y_std)
        return torch.cat([mean, log_var], dim=1)


def train_gaussian_mlp(
    X: np.ndarray, y: np.ndarray, cfg: CalibratedComparisonConfig, seed: int
) -> GaussianMLP:
    """Mini-batch AdamW on standardised features and target, ``GaussianNLLLoss`` head."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    x_mean, x_std = Xt.mean(0), Xt.std(0).clamp_min(1e-8)
    y_mean, y_std = float(yt.mean()), float(yt.std())
    Xs, ys = (Xt - x_mean) / x_std, (yt - y_mean) / y_std
    layers: list[nn.Module] = []
    width = Xt.shape[1]
    for h in cfg.hidden:
        layers += [nn.Linear(width, h), nn.SiLU()]
        width = h
    net = nn.Sequential(*layers, nn.Linear(width, 2))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    loss_fn = GaussianNLLLoss()
    gen = torch.Generator().manual_seed(seed)
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(Xs), generator=gen).split(cfg.batch_size):
            opt.zero_grad()
            loss_fn(net(Xs[idx]), ys[idx]).backward()
            opt.step()
    return GaussianMLP(net, x_mean, x_std, y_mean, y_std).eval()


class GaussianMixture:
    """Equal-weight mixture of Gaussian members: ``predict_dist(X) -> (mean, std)``.

    The total variance is the mean of the member variances (aleatoric) plus the
    variance of the member means (epistemic).
    """

    def __init__(self, members: list[GaussianMLP]) -> None:
        self.members = members

    def predict_dist(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        with torch.no_grad():
            out = torch.stack([m(Xt) for m in self.members]).double().numpy()
        means, variances = out[..., 0], np.exp(out[..., 1])
        return means.mean(0), np.sqrt(variances.mean(0) + means.var(0))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_dist(X)[0]


def _z(alpha: float) -> float:
    return float(torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(1.0 - alpha / 2.0)))


def _metrics(
    y: np.ndarray,
    mean: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    std: np.ndarray | None,
    *,
    alpha: float,
) -> dict[str, float | None]:
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    nll = None
    if std is not None:
        var = np.asarray(std, dtype=np.float64) ** 2
        nll = float(np.mean(0.5 * (math.log(2 * math.pi) + np.log(var) + (y - mean) ** 2 / var)))
    return {
        "RMSE": float(np.sqrt(np.mean((np.asarray(mean) - y) ** 2))),
        "Coverage": float(np.mean((y >= lo) & (y <= hi))),
        "Width": float(np.mean(hi - lo)),
        "IntervalScore": float(interval_score((lo, hi), y, alpha=alpha)),
        "NLL": nll,
    }


def _row(
    name: str,
    metrics: dict[str, float | None],
    train_s: float,
    eval_s: float,
    notes: str,
    *,
    alpha: float,
) -> dict[str, object]:
    return {
        "Method": name,
        "TargetCoverage": 1.0 - alpha,
        **metrics,
        "train_s": train_s,
        "eval_s": eval_s,
        "Notes": notes,
    }


def main(
    cfg: CalibratedComparisonConfig | None = None,
    summary_json_path: str | None = None,
) -> list[dict[str, object]]:
    cfg = cfg or CalibratedComparisonConfig()
    set_comparison_seed(cfg.seed)
    d = _simulate(cfg)
    y_test = d["y_test"].astype(np.float64)
    alpha = cfg.alpha
    rows: list[dict[str, object]] = []

    # Shared base model: Gaussian MLP on the training rows only.
    base, base_train_s = timed_call(train_gaussian_mlp, d["X_train"], d["y_train"], cfg, cfg.seed)
    print(f"Base Gaussian MLP: {base_train_s:.1f} s")

    # 1. Uncalibrated Gaussian head.
    def _raw_predict() -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            out = base(torch.as_tensor(d["X_test"])).numpy().astype(np.float64)
        return out[:, 0], np.exp(0.5 * out[:, 1])

    (mean, std), eval_s = timed_call(_raw_predict)
    z = _z(alpha)
    rows.append(
        _row(
            "Gaussian MLP (uncalibrated)",
            _metrics(y_test, mean, mean - z * std, mean + z * std, std, alpha=alpha),
            0.0,
            eval_s,
            "GaussianNLLLoss MLP; mean +- z * std",
            alpha=alpha,
        )
    )

    # 2-3. CalibratedRegressor on the shared calibration split.
    for method in ("vts", "isotonic+vts"):
        cal, cal_s = timed_call(
            CalibratedRegressor(base, method, alpha=alpha).fit,
            d["X_cal"],
            d["y_cal"],
            seed=cfg.seed,
        )

        def _cal_predict(cal: CalibratedRegressor = cal) -> tuple[np.ndarray, ...]:
            m, s = cal.predict_dist(d["X_test"])
            lo, hi = cal.predict_interval(d["X_test"])
            return m, s, lo, hi

        (m, s, lo, hi), eval_s = timed_call(_cal_predict)
        rows.append(
            _row(
                f"CalibratedRegressor({method})",
                _metrics(y_test, m, lo, hi, s, alpha=alpha),
                cal_s,
                eval_s,
                f"temperature T = {cal.temperature_:.3f} on {cal.n_calibration_} rows",
                alpha=alpha,
            )
        )

    # 4. Split conformal on the Gaussian head's mean.
    conf, conf_s = timed_call(
        ConformalRegressor(base, method="split", alpha=alpha, prefit=True).fit,
        d["X_cal"],
        d["y_cal"],
    )

    def _conf_predict() -> tuple[np.ndarray, ...]:
        lo, hi = conf.predict_interval(d["X_test"])
        return conf.predict(d["X_test"]), lo, hi

    (m, lo, hi), eval_s = timed_call(_conf_predict)
    rows.append(
        _row(
            "ConformalRegressor(split)",
            _metrics(y_test, m, lo, hi, None, alpha=alpha),
            conf_s,
            eval_s,
            "absolute-residual split conformal; constant width, no density",
            alpha=alpha,
        )
    )

    # 5. Deep ensemble: mixture moments, then VTS and conformal widths on the same
    # calibration rows as the other rows.
    def _train_ensemble() -> GaussianMixture:
        return GaussianMixture(
            [
                train_gaussian_mlp(d["X_train"], d["y_train"], cfg, cfg.seed + m)
                for m in range(cfg.n_members)
            ]
        )

    mixture, ens_train_s = timed_call(_train_ensemble)
    ens, ens_cal_s = timed_call(
        CalibratedRegressor(mixture, "vts", alpha=alpha, conformal=True).fit,
        d["X_cal"],
        d["y_cal"],
    )
    ens_s = ens_train_s + ens_cal_s

    def _ens_predict() -> tuple[np.ndarray, ...]:
        m, s = ens.predict_dist(d["X_test"])
        lo, hi = ens.predict_interval(d["X_test"])
        return m, s, lo, hi

    (m, s, lo, hi), eval_s = timed_call(_ens_predict)
    rows.append(
        _row(
            f"Deep ensemble + CalibratedRegressor(M={cfg.n_members})",
            _metrics(y_test, m, lo, hi, s, alpha=alpha),
            ens_s,
            eval_s,
            f"mixture moments, T = {ens.temperature_:.3f}, normalized conformal widths",
            alpha=alpha,
        )
    )

    print_fairness_notes(
        title="Calibrated regressor comparison",
        seed_policy=f"fixed seed {cfg.seed}; shared train/calibration/test split",
        train_budget=(
            f"MLP hidden={cfg.hidden}, {cfg.epochs} epochs, batch {cfg.batch_size}, "
            f"lr {cfg.lr}; single-model rows share one fit "
            f"({base_train_s:.1f} s); the ensemble trains {cfg.n_members} members"
        ),
        metric_policy=(
            "RMSE, coverage vs target 0.9, mean width, interval score, Gaussian NLL "
            "(where a density exists), calibration/eval runtime"
        ),
    )
    print_comparison_summary(
        "Calibration / conformal wrappers on a Gaussian MLP",
        rows,
        metric_order=[
            "TargetCoverage",
            "RMSE",
            "Coverage",
            "Width",
            "IntervalScore",
            "NLL",
            "train_s",
            "eval_s",
        ],
    )

    if summary_json_path is not None:
        out = write_comparison_summary_json(
            summary_json_path,
            example="examples/calibrated_regressor_comparison.py",
            task="Post-hoc calibration and conformal wrappers on a Gaussian MLP",
            config=cfg,
            rows=rows,
            notes=[
                f"alpha = {alpha}",
                f"Base MLP training time (shared by the single-model rows): "
                f"{base_train_s:.2f} s; their train_s is the calibration cost only.",
                "The ensemble row's train_s includes training its members; it calibrates "
                "on the same rows as the other rows.",
                "ConformalRegressor(split) has no predictive density, so NLL is null.",
                "torchregress.estimators is experimental and may change in 0.4.",
            ],
        )
        print(f"\nWrote summary JSON: {out}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CalibratedRegressor / ConformalRegressor / deep ensemble comparison"
    )
    parser.add_argument("--epochs", type=int, default=CalibratedComparisonConfig.epochs)
    parser.add_argument("--seed", type=int, default=CalibratedComparisonConfig.seed)
    parser.add_argument("--n-members", type=int, default=CalibratedComparisonConfig.n_members)
    parser.add_argument("--summary-json-path", type=str, default=None)
    args = parser.parse_args()
    main(
        CalibratedComparisonConfig(seed=args.seed, epochs=args.epochs, n_members=args.n_members),
        summary_json_path=args.summary_json_path,
    )
