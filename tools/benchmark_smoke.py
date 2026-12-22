"""Time the library's heavier paths and fail when one is far slower than it was.

    python -m tools.benchmark_smoke            # print the times, exit 1 above a limit
    python -m tools.benchmark_smoke --write    # set each limit to 6x the time measured here

The limits in ``tools/benchmark_limits.json`` are loose on purpose: they catch a path that lost
its vectorisation, not a slow runner.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.distributions import MultivariateNormal, Normal

import torchregress.conformal as conformal
import torchregress.losses as losses
import torchregress.metrics as metrics
from torchregress.causal import dr_ate
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    censor,
    convolve,
    interval,
    mixture,
)
from torchregress.inference import ppi_mean_ci, ppi_ols_ci, ppi_quantile_ci

LIMITS = Path(__file__).with_name("benchmark_limits.json")
N, D, K, S = 1024, 4, 5, 128  # rows, targets, components or levels, draws


class Ridge:
    """A small ridge regression with ``fit`` and ``predict``."""

    def fit(self, x: Any, y: Any) -> Ridge:
        x = torch.as_tensor(x, dtype=torch.float32)
        gram = x.T @ x + 1e-3 * torch.eye(x.shape[1])
        self.w = torch.linalg.solve(gram, x.T @ torch.as_tensor(y, dtype=torch.float32))
        return self

    def predict(self, x: Any) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32) @ self.w


def cases() -> dict[str, Callable[[], Any]]:
    """Name -> a call on inputs that are already built."""
    y, yd, x = torch.randn(N), torch.randn(N, D), torch.randn(N, 8)
    mean, scale = torch.randn(N), torch.rand(N) + 0.5
    a = torch.randn(N, D, D)
    cov = a @ a.mT + torch.eye(D)
    normal = Normal(mean, scale)
    members = Normal(torch.randn(K, N), torch.rand(K, N) + 0.5)
    draws, joint_draws = Empirical(torch.randn(S, N)), Empirical(torch.randn(S, N, D), event_dims=1)
    levels = torch.linspace(0.05, 0.95, 19)
    quantiles = QuantileDistribution(levels, normal.icdf(levels[:, None]).T)
    half = N // 2
    first, last = Normal(mean[:half], scale[:half]), Normal(mean[half:], scale[half:])
    treated = torch.rand(N) < 0.5

    losses_ = {
        "gaussian": (losses.GaussianNLLLoss(), torch.randn(N, 2), y[:, None]),
        "gaussian_full": (losses.MultivariateGaussianLoss(), (yd.flip(0), cov), yd),
        "gaussian_low_rank": (
            losses.LowRankGaussianLoss(),
            (yd.flip(0), a[..., :2], torch.rand(N, D) + 0.1),
            yd,
        ),
        "ordinal": (losses.CumulativeLinkLoss(), torch.randn(N, K - 1), torch.randint(K, (N,))),
        "eiv": (
            losses.FunctionalEIVLoss(
                nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1)),
                sigma_x=0.1,
                sigma_y=0.2,
                monte_carlo=False,
            ),
            x[:64],
            y[:64, None],
        ),
    }
    for kind in ("diagonal", "full"):
        mdn = losses.MixtureDensityLoss(n_components=K, n_features=D, covariance_type=kind)
        losses_[f"mdn_{kind}"] = (mdn, torch.randn(N, mdn.expected_output_size), yd)
    flow = losses.create_flow_loss(
        n_features=D, context_dim=8, flow_type="nsf", n_transforms=2, hidden_features=[32, 32]
    )
    losses_["flow"] = (flow, x, yd)

    return {
        **{f"loss_{k}": (lambda f=f, a=a, b=b: f(a, b)) for k, (f, a, b) in losses_.items()},
        "nll_censored": lambda: metrics.nll(censor(normal, high=1.0), y.clamp(max=1.0)),
        "nll_convolved": lambda: metrics.nll(convolve(normal, Normal(0.0, 0.3)), y),
        "crps_draws": lambda: metrics.crps(draws, y),
        "crps_quantiles": lambda: metrics.crps(quantiles, y),
        "energy_score": lambda: metrics.energy_score(joint_draws, yd),
        "hpd_level": lambda: metrics.hpd_level(MultivariateNormal(yd.flip(0), cov), yd),
        "report": lambda: metrics.report(normal, y),
        "mixture_interval": lambda: interval(mixture(members, dim=0), 0.1),
        "split_conformal": lambda: interval(
            conformal.SplitConformal(0.1).fit(mean[:half], y[:half])(mean[half:])
        ),
        "level_set_conformal": lambda: interval(conformal.CTI(0.1).fit(first, y[:half])(last)),
        "ppi_mean": lambda: ppi_mean_ci(y[:200], mean[:200], mean[200:]),
        "ppi_quantile": lambda: ppi_quantile_ci(y[:200], mean[:200], mean[200:], q=0.9),
        "ppi_ols": lambda: ppi_ols_ci(x[:200], y[:200], x[200:], mean[:200], mean[200:]),
        "doubly_robust": lambda: dr_ate(
            x, treated.float(), y, outcome_model=Ridge, propensity_model=Ridge, folds=2
        ),
    }


def run(repeats: int = 5) -> dict[str, float]:
    """Median milliseconds per case, after one untimed call."""
    torch.manual_seed(0)
    out = {}
    for name, call in cases().items():
        call()
        times = []
        for _ in range(repeats):
            start = perf_counter()
            call()
            times.append(1e3 * (perf_counter() - start))
        out[name] = median(times)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="store new limits")
    args = parser.parse_args(argv)
    times = run()
    if args.write:
        limits = {name: float(f"{max(5.0, 6 * ms):.2g}") for name, ms in times.items()}
        LIMITS.write_text(json.dumps(limits, indent=2) + "\n")
    limits = json.loads(LIMITS.read_text())
    slow = [name for name, ms in times.items() if ms > limits.get(name, 0.0)]
    for name, ms in times.items():
        flag = "  TOO SLOW" if name in slow else ""
        print(f"{name:24s}{ms:10.2f} ms   limit {limits.get(name, 0.0):8.1f}{flag}")
    return int(bool(slow))


if __name__ == "__main__":
    raise SystemExit(main())
