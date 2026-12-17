"""Noisy and distributional labels around one latent label, scored with distribution measurements.

Synthetic ground truth (all known): parent sample of ``n`` objects with
``x ~ U(-2, 2)`` and a true conditional ``y | x ~ N(f(x), 0.25**2)``,
``f(x) = sin(1.5 x) + 0.5 x``. Three sources:

* ``spec`` (anchor): point labels with ``sigma = 0.01``, 3 % catastrophic
  failures, labels about 15 % of objects, preferring low ``y`` (missing not
  at random, ``logit pi = -1.5 - 1.5 y``);
* ``pdf``: a PDF on a 300-bin grid for a random 70 %, from an aliased
  measurement (with probability 0.2 the object looks ``1.0`` higher), a bias
  of ``+0.2`` and a noise of ``0.15``, but reported with a claimed noise of
  ``0.10`` (too narrow) and multiplied by an interim prior ``N(0.3, 1.2**2)``;
* ``mcmc``: 64 posterior samples for a random 40 %, from a correct, unbiased
  measurement with noise ``0.3`` under a flat prior.

Fits of the same Gaussian MLP predictive:

1. ``naive_spec``: Gaussian NLL on ``spec`` labels;
2. ``naive_pooled``: Gaussian NLL on ``spec`` labels plus report means with
   report standard deviations added in quadrature (common practice);
3. ``latent_no_prior``: latent-label model that ignores the interim prior;
4. ``latent``: latent-label model with the interim prior divided out.

Measured against the truth: RMSE of the predictive mean against ``f(x)``,
predictive-to-true-conditional distances (Wasserstein-1, Hellinger, KL), PIT
uniformity, CRPS and log score of the true ``y``, moments of the stacked
predictive against the population, and the recovered source nuisances.
Leave-one-source-out: refit on ``spec`` and ``mcmc`` only
(``latent_without_pdf``), calibrate a fresh ``pdf`` head's bias and extra
width on half of the ``pdf`` reports against that frozen predictive, and
score the other half with :func:`label_scores`; the same procedure on the
full fit's predictive gives the in-sample reference.
Run: ``pixi run python examples/latent_label_distributional.py``.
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
    ReportedMeasurement,
    distribution_distances,
    label_scores,
    report_from_gaussian,
    report_from_grid,
    report_from_samples,
    stacked_moments,
)
from torchregress.metrics import crps, kolmogorov_smirnov_uniform_statistic

GRID = torch.linspace(-4.0, 5.0, 300)
PRIOR = (0.3, 1.2)
SIGMA_Y = 0.25
# the grid report adds (0.7 * bin width)**2 to the claimed 0.10**2; the rest of 0.15**2 is missing
_GRID_VAR = (0.7 * float(GRID[1] - GRID[0])) ** 2
TRUE = {
    "pdf_bias": 0.2,
    "pdf_extra_scatter": math.sqrt(0.15**2 - 0.10**2 - _GRID_VAR),
    "spec_outlier_rate": 0.03,
}


def true_mean(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(1.5 * x) + 0.5 * x


def simulate(n: int = 3000, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 4 - 2
    y = true_mean(x[:, 0]) + SIGMA_Y * torch.randn(n, generator=g)
    nan = torch.tensor(math.nan)
    # spec: precise, MNAR, failures
    sel = torch.rand(n, generator=g) < torch.sigmoid(-1.5 - 1.5 * y)
    spec = y + 0.01 * torch.randn(n, generator=g)
    fail = torch.rand(n, generator=g) < TRUE["spec_outlier_rate"]
    spec = torch.where(fail, torch.rand(n, generator=g) * 8 - 4, spec)
    spec = torch.where(sel, spec, nan)
    # pdf: aliased, biased, too narrow, interim prior baked in, on a grid
    alias = torch.rand(n, generator=g) < 0.2
    obs = y + TRUE["pdf_bias"] + torch.where(alias, 1.0, 0.0) + 0.15 * torch.randn(n, generator=g)
    yy = GRID[None, :]
    claimed = 0.10
    like = 0.8 * torch.exp(-0.5 * ((obs[:, None] - yy) / claimed) ** 2) + 0.2 * torch.exp(
        -0.5 * ((obs[:, None] - yy - 1.0) / claimed) ** 2
    )
    post = like * torch.exp(-0.5 * ((yy - PRIOR[0]) / PRIOR[1]) ** 2)
    has_pdf = torch.rand(n, generator=g) < 0.7
    pdf = report_from_grid(GRID, post, observed=has_pdf)
    # mcmc: correct posterior samples under a flat prior
    has_mc = torch.rand(n, generator=g) < 0.4
    obs2 = y + 0.3 * torch.randn(n, generator=g)
    samples = obs2[:, None] + 0.3 * torch.randn(n, 64, generator=g)
    samples = torch.where(has_mc[:, None], samples, nan)
    mcmc = report_from_samples(samples)
    return {
        "x": x,
        "y": y,
        "spec": spec,
        "spec_sigma": torch.full((n,), 0.01),
        "pdf": pdf,
        "mcmc": mcmc,
        "spec_failed": fail & sel,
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


def _train(params, step, epochs: int, n: int, seed: int, batch: int = 256) -> None:
    opt = torch.optim.Adam(params, lr=3e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=g).split(batch):
            loss = step(idx)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()


def fit_naive(data, use_reports: bool, epochs: int, seed: int) -> GaussianMLP:
    torch.manual_seed(seed)
    model = GaussianMLP()
    xs, ts, vs = [data["x"]], [data["spec"]], [data["spec_sigma"].square()]
    if use_reports:
        for name in ("pdf", "mcmc"):
            rep = data[name]
            xs.append(data["x"])
            ts.append(rep.mean_value()[:, 0])
            vs.append(rep.variance())
    x, t, v = torch.cat(xs), torch.cat(ts), torch.cat(vs)
    keep = torch.isfinite(t)
    x, t, v = x[keep], t[keep], v[keep]

    def step(idx):
        mean, std = model(x[idx])
        var = std.square() + v[idx]
        return (0.5 * (t[idx] - mean).square() / var + 0.5 * var.log()).mean()

    _train(model.parameters(), step, epochs, len(t), seed)
    return model


def build_latent(sources: list[str], use_prior: bool = True) -> LatentLabelNLL:
    heads, sel = {}, {}
    if "spec" in sources:
        heads["spec"] = OutlierMixtureMeasurement(
            GaussianMeasurement(1, learn_bias=False, learn_scatter=False, scatter_init=0.0),
            rate=0.02,
            low=-4.0,
            high=4.0,
        )
        sel["spec"] = LogisticSelection(1)
    if "pdf" in sources:
        heads["pdf"] = ReportedMeasurement(
            interim_prior=PRIOR if use_prior else None, scatter_init=0.05
        )
        sel["pdf"] = ConstantSelection(0.5)
    if "mcmc" in sources:
        # anchor when spec is held out; otherwise free bias as well
        heads["mcmc"] = ReportedMeasurement(learn_bias="spec" in sources, scatter_init=0.02)
        sel["mcmc"] = ConstantSelection(0.5)
    return LatentLabelNLL(heads, sel)


def batch_obs(data, sources, idx):
    obs, sig = {}, {}
    for s in sources:
        obs[s] = data[s][idx]
        if s == "spec":
            sig[s] = data["spec_sigma"][idx]
    return obs, sig


def fit_latent(data, sources: list[str], epochs: int, seed: int, use_prior: bool = True):
    torch.manual_seed(seed)
    model, loss_fn = GaussianMLP(), build_latent(sources, use_prior)

    def step(idx):
        mean, std = model(data["x"][idx])
        obs, sig = batch_obs(data, sources, idx)
        nodes = loss_fn.adaptive_nodes(mean, std, obs, noise_std=sig, order=12)
        return loss_fn(nodes, obs, noise_std=sig)

    _train([*model.parameters(), *loss_fn.parameters()], step, epochs, len(data["y"]), seed)
    return model, loss_fn


def truth_scores(model: GaussianMLP, data) -> dict[str, float]:
    """Compare the predictive with the true conditional and the true labels."""
    with torch.no_grad():
        mean, std = model(data["x"])
    x, y = data["x"][:, 0], data["y"]
    f = true_mean(x)
    pred = report_from_gaussian(mean.double(), std.double())
    truth = report_from_gaussian(f.double(), torch.full_like(f, SIGMA_Y).double())
    dist = distribution_distances(pred, truth)
    pit = torch.special.ndtr((y - mean) / std)
    pop = stacked_moments(pred)
    true_pop = {
        "mean": y.mean(),
        "variance": y.var(),
        "skewness": ((y - y.mean()) ** 3).mean() / y.var() ** 1.5,
    }
    var = std.square()
    return {
        "rmse_mean": float((mean - f).square().mean().sqrt()),
        "std_ratio": float((std / SIGMA_Y).median()),
        "w1_to_truth": float(dist["wasserstein1"].mean()),
        "hellinger_to_truth": float(dist["hellinger"].mean()),
        "kl_truth_to_pred": float(dist["kl_qp"].mean()),
        "pit_ks": float(kolmogorov_smirnov_uniform_statistic(pit)),
        "crps_true_y": float(crps(torch.distributions.Normal(mean, std), y)),
        "logscore_true_y": float(
            (0.5 * (y - mean).square() / var + 0.5 * torch.log(2 * math.pi * var)).mean()
        ),
        "pop_mean_err": float(pop["mean"] - true_pop["mean"]),
        "pop_var_err": float(pop["variance"] - true_pop["variance"]),
        "pop_skew_err": float(pop["skewness"] - true_pop["skewness"]),
    }


def main(
    n: int = 3000, epochs: int = 40, seed: int = 0, run_loso: bool = True
) -> dict[str, dict[str, float]]:
    data = simulate(n, seed)
    out: dict[str, dict[str, float]] = {}
    out["naive_spec"] = truth_scores(fit_naive(data, False, epochs, seed), data)
    out["naive_pooled"] = truth_scores(fit_naive(data, True, epochs, seed), data)
    m0, _ = fit_latent(data, ["spec", "pdf", "mcmc"], epochs, seed, use_prior=False)
    out["latent_no_prior"] = truth_scores(m0, data)
    model, loss_fn = fit_latent(data, ["spec", "pdf", "mcmc"], epochs, seed)
    res = truth_scores(model, data)
    pdf_head = loss_fn.measurement["pdf"]
    res["pdf_bias"] = float(pdf_head.bias.detach()[0])
    res["pdf_extra_scatter"] = float(pdf_head.scatter.detach()[0])
    res["spec_outlier_rate"] = float(torch.sigmoid(loss_fn.measurement["spec"].rate_logit.detach()))
    with torch.no_grad():
        mean, std = model(data["x"])
        obs, sig = batch_obs(data, ["spec", "pdf", "mcmc"], slice(None))
        post = loss_fn.posterior(
            loss_fn.adaptive_nodes(mean, std, obs, noise_std=sig, order=12), obs, noise_std=sig
        )
    res["posterior_rmse_true_y"] = float((post.mean[:, 0] - data["y"]).square().mean().sqrt())
    out["latent"] = res
    if run_loso:
        held_model, _ = fit_latent(data, ["spec", "mcmc"], epochs, seed)
        out["latent_without_pdf"] = truth_scores(held_model, data)
        out["pdf_scores_held_out"] = pdf_report_scores(held_model, data)
        out["pdf_scores_in_sample"] = pdf_report_scores(model, data)
    return out


def pdf_report_scores(model: GaussianMLP, data) -> dict[str, float]:
    """Calibrate a ``pdf`` head on half of the reports against a frozen predictive; score the rest.

    PIT and CRPS of a report use its moment-matched Gaussian width; for these
    aliased (bimodal) reports they are not uniform or minimal even under the
    true model. The log score is exact.
    """
    with torch.no_grad():
        mu, sd = model(data["x"])
    n = len(mu)
    calib, test = torch.arange(0, n, 2), torch.arange(1, n, 2)
    head = ReportedMeasurement(interim_prior=PRIOR, scatter_init=0.05)
    loss = LatentLabelNLL(
        {"pdf": head}, require_anchor=False
    )  # predictive frozen: no gauge freedom
    obs = {"pdf": data["pdf"][calib]}
    nodes = loss.adaptive_nodes(mu[calib], sd[calib], obs, order=12)
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    for _ in range(200):
        opt.zero_grad()
        loss(nodes, obs).backward()
        opt.step()
    scores = label_scores(head, data["pdf"][test], mean=mu[test], std=sd[test])
    ok = torch.isfinite(scores["log_score"])
    return {
        "calibrated_bias": float(head.bias.detach()[0]),
        "calibrated_extra_scatter": float(head.scatter.detach()[0]),
        "log_score": float(scores["log_score"][ok].mean()),
        "pit_ks": float(kolmogorov_smirnov_uniform_statistic(scores["pit"][ok])),
        "crps": float(scores["crps"][ok].mean()),
        "z_std": float(scores["z"][ok].std()),
    }


if __name__ == "__main__":
    results = main()
    keys = list(results["latent"].keys())
    fits = [k for k in results if not k.startswith("pdf_scores")]
    print(f"{'':24s}" + "".join(f"{k:>17s}" for k in fits))
    for key in keys:
        row = [results[f].get(key, float("nan")) for f in fits]
        truth = TRUE.get(key)
        print(
            f"{key:24s}"
            + "".join(f"{v:17.4f}" for v in row)
            + (f"   (true {truth:.4f})" if truth else "")
        )
    for key in ("pdf_scores_held_out", "pdf_scores_in_sample"):
        if key in results:
            print(f"{key}:", {k: round(v, 4) for k, v in results[key].items()})
