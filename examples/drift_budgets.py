"""Conformal intervals under a drift of p(y | x), with a declared budget.

Weighted conformal prediction corrects a change in p(x); nothing computed from unlabelled inputs
can see a change in p(y | x). This example shows what plain and weighted split conformal do
under such a drift, what a declared drift budget
(``torchregress.experimental.drift.DriftRobustConformal``) restores, what it costs in width,
and how to check a budget with a few target labels::

    python examples/drift_budgets.py                       # three synthetic drifts
    python examples/drift_budgets.py --dataset diabetes    # sklearn Diabetes, by sex

Synthetic drifts (y = x + noise, least-squares model, mean over 50 seeds):

- ``location``: the target's residual mean moves by 0.6 sd (KL 0.18 nats).
- ``tail selection``: the target over-represents the source's 10% residual tail by odds of 5.
- ``covariate + location``: p(x) moves (oracle weights) and p(y | x) moves too.

Diabetes: ``sex`` is dropped from the features and used as the environment. The model is fitted
and calibrated on one sex and applied to the other, so any dependence of y on sex at fixed
features is conditional drift. The budget is backtested on age groups of the calibration rows,
then checked with 30 labelled target rows.
"""

import argparse

import torch
from sklearn.datasets import load_diabetes

from torchregress.experimental.drift import (
    DriftBudget,
    DriftRobustConformal,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from torchregress.metrics import coverage, interval_width

F64 = torch.float64


def fit_linear(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    design = torch.cat([torch.ones(len(x), 1, dtype=x.dtype), x], dim=1)
    return torch.linalg.lstsq(design, y.reshape(-1, 1)).solution.reshape(-1)


def predict(coef: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return coef[0] + x @ coef[1:]


def tail_tilted_noise(n: int, tilt: float, gen: torch.Generator) -> torch.Tensor:
    """N(0, 1) noise whose 10% tail |z| > 1.645 is up-weighted by ``tilt``."""
    p_tail = 0.1 * tilt / (0.1 * tilt + 0.9)
    tail = torch.rand(n, generator=gen, dtype=F64) < p_tail
    u = torch.rand(n, generator=gen, dtype=F64)
    # The inverse CDF of |Z| restricted to the tail or the body, then a random sign.
    lo = torch.where(tail, 0.95, 0.5).to(F64)
    hi = torch.where(tail, 1.0, 0.95).to(F64)
    size = torch.special.ndtri(lo + u * (hi - lo)).clamp_max(40.0)
    return torch.where(torch.rand(n, generator=gen) < 0.5, -size, size)


def synthetic(
    alpha: float = 0.1,
    n_train: int = 500,
    n_cal: int = 1000,
    n_test: int = 2000,
    seeds: int = 50,
    shift: float = 0.6,
    tilt: float = 5.0,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Coverage and median width by drift and method, averaged over the seeds."""
    kl = DriftBudget.kl(shift**2 / 2)
    drifts = {
        "location": {
            "split": DriftBudget.none(),
            "KL budget": kl,
            "Levy-Prokhorov budget": DriftBudget.levy_prokhorov(local=shift, mass=0.0),
        },
        "tail selection": {
            "split": DriftBudget.none(),
            "odds budget": DriftBudget.odds_tilt(tilt),
            "KL budget 0.1": DriftBudget.kl(0.1),
        },
        "covariate + location": {"weighted": DriftBudget.none(), "weighted + KL budget": kl},
    }
    out = {}
    for drift, budgets in drifts.items():
        runs = {name: [] for name in budgets}
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(1000 * seed)
            x = torch.randn(n_train + n_cal, 1, generator=gen, dtype=F64)
            y = x[:, 0] + torch.randn(len(x), generator=gen, dtype=F64)
            coef = fit_linear(x[:n_train], y[:n_train])
            x_cal = x[n_train:]
            residuals = (y[n_train:] - predict(coef, x_cal)).abs()
            x_test = torch.randn(n_test, 1, generator=gen, dtype=F64)
            w_cal = w_test = None
            if drift == "covariate + location":  # x moves by one: exact density-ratio weights
                x_test = x_test + 1.0
                w_cal, w_test = torch.exp(x_cal[:, 0] - 0.5), torch.exp(x_test[:, 0] - 0.5)
            if drift == "tail selection":
                noise = tail_tilted_noise(n_test, tilt, gen)
            else:
                noise = torch.randn(n_test, generator=gen, dtype=F64) + shift
            y_test = x_test[:, 0] + noise
            for name, budget in budgets.items():
                cp = DriftRobustConformal(alpha, budget).fit(residuals, w_cal, weights_known=True)
                bounds = cp.interval(predict(coef, x_test), test_weights=w_test)
                width = interval_width(bounds, reduction="none").median()  # some are infinite
                runs[name].append((float(coverage(bounds, y_test)), float(width)))
        for name, values in runs.items():
            out[drift, name] = tuple(torch.tensor(values, dtype=F64).mean(0).tolist())
    return out


def diabetes(alpha: float = 0.1, n_check: int = 30) -> dict[tuple[str, str], tuple[float, ...]]:
    """Fit and calibrate on one sex, predict the other: coverage, width and the check's p-value."""
    data = load_diabetes()
    x, y = torch.tensor(data.data, dtype=F64), torch.tensor(data.target, dtype=F64)
    sex, features = x[:, 1], torch.cat([x[:, :1], x[:, 2:]], dim=1)
    gen = torch.Generator().manual_seed(0)
    out = {}
    for source in sex.unique():
        rows, target = (sex == source).nonzero()[:, 0], (sex != source).nonzero()[:, 0]
        rows = rows[torch.randperm(len(rows), generator=gen)]
        train, cal = rows[: len(rows) // 2], rows[len(rows) // 2 :]
        coef = fit_linear(features[train], y[train])
        residuals = (y[cal] - predict(coef, features[cal])).abs()
        age = features[cal, 0]
        tertile = torch.bucketize(age, torch.quantile(age, torch.tensor([1 / 3, 2 / 3], dtype=F64)))
        backtest = worst_subgroup_budget(residuals, tertile, "kl", alpha, min_group_size=15)
        check = target[torch.randperm(len(target), generator=gen)][:n_check]
        for name, budget in (("split", DriftBudget.none()), ("backtested KL", backtest.budget)):
            cp = DriftRobustConformal(alpha, budget).fit(residuals)
            lower, upper = cp.interval(predict(coef, features[target]))
            lo, hi = cp.interval(predict(coef, features[check]))
            checked = check_budget((y[check] >= lo) & (y[check] <= hi), alpha)
            out[f"sex {int(source > 0)} -> {int(source <= 0)}", name] = (
                float(coverage((lower, upper), y[target])),
                float(interval_width((lower, upper))),
                checked.p_value,
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("synthetic", "diabetes"), default="synthetic")
    real = parser.parse_args().dataset == "diabetes"
    columns = ("coverage", "width", "p(check)")[: 3 if real else 2]
    print(f"{'drift':24s}{'method':24s}" + "".join(f"{c:>12s}" for c in columns))
    for (drift, method), row in (diabetes() if real else synthetic()).items():
        print(f"{drift:24s}{method:24s}" + "".join(f"{v:12.3f}" for v in row))
    if real:
        print(f"labels needed to detect a miss rate of 0.2: {labels_needed(0.1, 0.2)}")
