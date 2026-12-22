"""Joint multi-target regression: which head, and what does dependence buy?

Fits ``torchregress.joint.JointRegressor`` with each of its heads on one synthetic problem
whose true conditional density is known, and scores them on the same test rows next to two
references:

- the oracle (the true conditional density), and
- "independent targets": the Gaussian head's means and variances with the correlations
  dropped, which is what reporting per-target predictions amounts to.

The data: three targets and four features. Given ``x`` the targets follow a two-component
Gaussian mixture (a bimodal region that moves the three targets together) with a noise scale
that grows with ``|x0|`` and a correlation between targets 0 and 1 that changes sign with
``x3``. A single Gaussian cannot represent the two modes; independent targets cannot represent
the correlation.

Printed per row:

- ``nll``: test negative log density, and ``gap``, its distance to the oracle's. The energy head
  has no density.
- ``energy``, ``variogram``: proper scores from 200 draws.
- ``region``: coverage of the 90% conformal region for the whole vector, and ``volume``, its
  median log volume (smaller is better at equal coverage).
- ``box``: how often every target falls inside its own 90% interval. It is below 0.90 by
  construction: per-target intervals are not a joint region.
- ``seconds``: time to fit.

One problem and one seed: an illustration, not a benchmark.
"""

import argparse
from time import perf_counter

import torch
from torch.distributions import Categorical, Distribution, MixtureSameFamily, MultivariateNormal

from torchregress.distributions import Empirical
from torchregress.joint import GaussianJoint, JointRegressor
from torchregress.metrics import energy_score, variogram_score

HEADS = ("gaussian", "mixture", "flow", "sklar", "energy", "auto")
COLUMNS = ("nll", "gap", "energy", "variogram", "region", "volume", "box", "seconds")


def true_conditional(x: torch.Tensor) -> MixtureSameFamily:
    """The data-generating conditional density of ``y`` given ``x [n, 4]``."""
    n = x.shape[0]
    centre = torch.stack([torch.sin(x[:, 0]), 0.5 * x[:, 1] * x[:, 0], 0.5 * x[:, 2]], dim=1)
    shift = torch.tensor([0.8, -0.8, 0.4])
    means = torch.stack([centre + shift, centre - shift], dim=1)  # [n, 2, 3]
    scale = torch.tensor([0.3, 0.4, 0.3]) * (1.0 + 0.5 * x[:, :1].abs())
    rho = 0.8 * torch.tanh(x[:, 3])
    corr = torch.eye(3).repeat(n, 1, 1)
    corr[:, 0, 1] = corr[:, 1, 0] = rho
    corr[:, 1, 2] = corr[:, 2, 1] = 0.3
    cov = corr * scale.unsqueeze(-1) * scale.unsqueeze(-2)
    weight = torch.sigmoid(2.0 * x[:, 2])
    components = MultivariateNormal(means, covariance_matrix=cov.unsqueeze(1).expand(n, 2, 3, 3))
    return MixtureSameFamily(
        Categorical(probs=torch.stack([weight, 1.0 - weight], dim=1)), components
    )


def make_data(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` rows of features ``[n, 4]`` and targets ``[n, 3]``."""
    x = torch.randn(n, 4, generator=torch.Generator().manual_seed(seed))
    with torch.random.fork_rng():
        torch.manual_seed(seed + 1)
        y = true_conditional(x).sample()
    return x, y


def scores(
    pred: Distribution, y: torch.Tensor, seed: int, density: bool = True
) -> dict[str, float]:
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        draws = Empirical(pred.sample((200,)).cpu(), event_dims=1)
    lower, upper = torch.quantile(draws.samples, torch.tensor([0.05, 0.95]), dim=0)
    row = {
        "energy": float(energy_score(draws, y)),
        "variogram": float(variogram_score(draws, y)),
        "box": float(((y >= lower) & (y <= upper)).all(dim=1).float().mean()),
    }
    if density:
        row["nll"] = float(-pred.log_prob(y).mean())
    return row


def main(
    n_train: int = 4000,
    n_test: int = 1000,
    heads: tuple[str, ...] = HEADS,
    max_epochs: int = 200,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    x, y = make_data(n_train, seed)
    x_test, y_test = make_data(n_test, seed + 1000)
    table = {"oracle": scores(true_conditional(x_test), y_test, seed)}
    for head in heads:
        start = perf_counter()
        model = JointRegressor(head, max_epochs=max_epochs, patience=20, seed=seed, device="cpu")
        model.fit(x, y)
        seconds = perf_counter() - start
        pred = model.predict(x_test)
        if head == "gaussian":
            variances = pred.covariance_matrix.diagonal(dim1=-2, dim2=-1)
            alone = GaussianJoint.from_covariance(pred.mean, torch.diag_embed(variances))
            table["independent targets"] = scores(alone, y_test, seed)
        row = scores(pred, y_test, seed, density=pred.has_density)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            region = model.region(x_test, alpha=0.1)
            row["region"] = float(region.contains(y_test).float().mean())
            log_volume = region.log_volume()[0]
        row["volume"] = float(log_volume[log_volume.isfinite()].median())
        table[head] = row | {"seconds": seconds}
    for row in table.values():
        if "nll" in row:
            row["gap"] = row["nll"] - table["oracle"]["nll"]
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-train", type=int, default=4000)
    print(f"{'':20s}" + "".join(f"{c:>11s}" for c in COLUMNS))
    for name, row in main(parser.parse_args().n_train).items():
        cells = (f"{row[c]:11.3f}" if c in row else f"{'-':>11s}" for c in COLUMNS)
        print(f"{name:20s}" + "".join(cells))
