"""Latent-label regression with a selected anchor source and a biased survey source.

Synthetic ground truth (all known):

* parent sample of ``n`` objects, ``x ~ U(-2, 2)``, true label
  ``y = sin(1.5 x) + 0.5 x + 0.25 eps``;
* source ``spec`` (the anchor): unbiased, ``sigma = 0.05``, 5 % catastrophic
  failures, and labels preferentially *low-y* objects (missing not at random,
  ``logit pi = 1 - 2.5 y``);
* source ``phot``: labels a random 60 % of objects (missing at random), with a
  bias of ``+0.4``, ``sigma = 0.3`` and extra scatter ``0.15``.

Three fits of the same Gaussian MLP predictive ``p(y | x)`` are compared on
the true ``E[y | x]`` over the whole parent sample:

1. ``naive_spec``: Gaussian NLL on the ``spec`` labels only;
2. ``naive_pooled``: Gaussian NLL on all labels pooled;
3. ``latent``: :class:`~torchregress.experimental.latent.LatentLabelNLL` with both
   measurement heads, an outlier mixture on ``spec`` and a selection head
   on ``spec``, unlabelled rows included.

The latent fit also reports the recovered ``phot`` bias and scatter, the
selection slope, and how well posterior outlier probabilities flag the
injected failures. A leave-one-source-out pass refits without each source.
Run: ``pixi run python examples/latent_label_selection.py``.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from torchregress.experimental.latent import (
    ConstantSelection,
    GaussianMeasurement,
    LatentLabelNLL,
    LogisticSelection,
    OutlierMixtureMeasurement,
    leave_one_source_out,
    source_holdout_scores,
)

TRUE = {"phot_bias": 0.4, "phot_scatter": 0.15, "spec_slope": -2.5, "spec_outlier_rate": 0.05}


def true_mean(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(1.5 * x) + 0.5 * x


def simulate(n: int = 4000, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 4 - 2
    y = true_mean(x[:, 0]) + 0.25 * torch.randn(n, generator=g)
    # spec: MNAR selection on y, precise, with catastrophic failures
    sel_spec = torch.rand(n, generator=g) < torch.sigmoid(1.0 - 2.5 * y)
    spec = y + 0.05 * torch.randn(n, generator=g)
    fail = torch.rand(n, generator=g) < TRUE["spec_outlier_rate"]
    spec = torch.where(fail, torch.rand(n, generator=g) * 8 - 4, spec)
    spec = torch.where(sel_spec, spec, torch.full_like(spec, math.nan))
    # phot: MAR selection, biased, noisy
    sel_phot = torch.rand(n, generator=g) < 0.6
    phot = (
        y + TRUE["phot_bias"] + math.hypot(0.3, TRUE["phot_scatter"]) * torch.randn(n, generator=g)
    )
    phot = torch.where(sel_phot, phot, torch.full_like(phot, math.nan))
    return {
        "x": x,
        "y": y,
        "spec": spec,
        "phot": phot,
        "spec_sigma": torch.full((n,), 0.05),
        "phot_sigma": torch.full((n,), 0.3),
        "spec_failed": fail & sel_spec,
    }


class GaussianMLP(nn.Module):
    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[:, 0], nn.functional.softplus(out[:, 1]) + 1e-3


def _train(params, step, epochs: int, n: int, batch: int, seed: int) -> None:
    opt = torch.optim.Adam(params, lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=g).split(batch):
            opt.zero_grad()
            loss = step(idx)
            if loss is not None:
                loss.backward()
                opt.step()


def fit_naive(data, sources: list[str], epochs: int, seed: int = 0) -> GaussianMLP:
    torch.manual_seed(seed)
    model = GaussianMLP()
    x = data["x"]
    targets = torch.cat([data[s] for s in sources])
    xs = x.repeat(len(sources), 1)
    keep = torch.isfinite(targets)
    xs, targets = xs[keep], targets[keep]

    def step(idx):
        mean, std = model(xs[idx])
        return nn.functional.gaussian_nll_loss(mean, targets[idx], std.square())

    _train(model.parameters(), step, epochs, len(targets), 256, seed)
    return model


def build_latent(sources: list[str]) -> LatentLabelNLL:
    heads, sel = {}, {}
    if "spec" in sources:
        heads["spec"] = OutlierMixtureMeasurement(
            GaussianMeasurement(1, learn_bias=False, learn_scatter=True, scatter_init=0.01),
            rate=0.02,
            low=-4.0,
            high=4.0,
        )
        sel["spec"] = LogisticSelection(1, depends_on_latent=True)
    if "phot" in sources:
        anchored = "spec" not in sources  # phot becomes the anchor when spec is held out
        heads["phot"] = GaussianMeasurement(1, learn_bias=not anchored, scatter_init=0.1)
        sel["phot"] = ConstantSelection(0.5)
    return LatentLabelNLL(heads, sel)


def fit_latent(
    data, sources: list[str], epochs: int, seed: int = 0
) -> tuple[GaussianMLP, LatentLabelNLL]:
    torch.manual_seed(seed)
    model, loss_fn = GaussianMLP(), build_latent(sources)
    x = data["x"]

    def step(idx):
        mean, std = model(x[idx])
        obs = {s: data[s][idx] for s in sources}
        sig = {s: data[f"{s}_sigma"][idx] for s in sources}
        nodes = loss_fn.adaptive_nodes(mean, std, obs, noise_std=sig, order=12)
        return loss_fn(nodes, obs, noise_std=sig)

    _train([*model.parameters(), *loss_fn.parameters()], step, epochs, len(x), 256, seed)
    return model, loss_fn


def mean_rmse(model: GaussianMLP, data) -> float:
    with torch.no_grad():
        mean, _ = model(data["x"])
    return float((mean - true_mean(data["x"][:, 0])).square().mean().sqrt())


def _auc(score: torch.Tensor, label: torch.Tensor) -> float:
    order = score.argsort()
    ranks = torch.empty_like(score).index_copy_(
        0, order, torch.arange(1, len(score) + 1, dtype=score.dtype)
    )
    pos = label.sum().item()
    neg = len(label) - pos
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main(
    n: int = 4000, epochs: int = 100, seed: int = 0, run_loso: bool = True
) -> dict[str, float]:
    data = simulate(n, seed)
    out: dict[str, float] = {}
    out["rmse_naive_spec"] = mean_rmse(fit_naive(data, ["spec"], epochs, seed), data)
    out["rmse_naive_pooled"] = mean_rmse(fit_naive(data, ["spec", "phot"], epochs, seed), data)
    model, loss_fn = fit_latent(data, ["spec", "phot"], epochs, seed)
    out["rmse_latent"] = mean_rmse(model, data)
    phot = loss_fn.measurement["phot"]
    out["phot_bias"] = float(phot.bias.detach()[0])
    out["phot_scatter"] = float(phot.scatter.detach()[0])
    out["spec_slope"] = float(loss_fn.selection["spec"].net.weight.detach()[0, 0])
    out["spec_outlier_rate"] = float(torch.sigmoid(loss_fn.measurement["spec"].rate_logit.detach()))
    with torch.no_grad():
        mean, std = model(data["x"])
        obs = {"spec": data["spec"], "phot": data["phot"]}
        sig = {"spec": data["spec_sigma"], "phot": data["phot_sigma"]}
        post = loss_fn.posterior(
            loss_fn.adaptive_nodes(mean, std, obs, noise_std=sig, order=12), obs, noise_std=sig
        )
    labelled = torch.isfinite(data["spec"])
    out["outlier_auc"] = _auc(
        post.outlier_probability["spec"][labelled], data["spec_failed"][labelled]
    )

    if run_loso:

        def fit(held_out: str):
            return fit_latent(data, [s for s in ("spec", "phot") if s != held_out], epochs, seed)[0]

        def score(m: GaussianMLP, held_out: str):
            with torch.no_grad():
                mu, sd = m(data["x"])
            return source_holdout_scores(mu, sd, data[held_out], data[f"{held_out}_sigma"])

        loso = leave_one_source_out(["spec", "phot"], fit, score)
        for name, scores in loso.per_source.items():
            out[f"loso_{name}_bias"] = scores["bias"]
            out[f"loso_{name}_coverage_68"] = scores["coverage_68"]
    return out


if __name__ == "__main__":
    for key, value in main().items():
        truth = TRUE.get(key)
        print(f"{key:28s} {value: .4f}" + (f"   (true {truth})" if truth is not None else ""))
