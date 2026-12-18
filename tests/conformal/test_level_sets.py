"""Level-set conformal predictors as post-hoc objects: ``cp.fit(pred, y)``, then ``cp(pred)``.

A call returns the input distribution carrying its calibrated set: ``contains(out, y)``
is membership in the set and ``interval(out)`` its smallest enclosing interval, or box.
These tests check each set against its definition, coverage on held-out rows, the
inputs each predictor takes, and the refusal of reused rows.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    Categorical,
    Dirichlet,
    Gamma,
    Independent,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)

import torchregress.metrics as M
from torchregress.conformal import (
    CTI,
    MultivariateScoreConformal,
    R2CConformal,
    SLSConformal,
    SplitConformal,
)
from torchregress.distributions import Histogram, contains, interval
from torchregress.joint import (
    DensityScore,
    GaussianJoint,
    JointConformal,
    MahalanobisScore,
    MaxResidualScore,
    SLSRegion,
)
from torchregress.losses import SLSLoss

ALPHA = 0.1
F64 = torch.float64


def _problem(n: int, seed: int) -> tuple[Tensor, Normal]:
    """Heteroscedastic targets and a predictive that is too narrow."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, generator=g, dtype=F64) * 3
    sigma = 0.2 + 0.5 * x
    y = x + sigma * torch.randn(n, generator=g, dtype=F64)
    return y, Normal(x, 0.8 * sigma)


def _take(dist: Normal, rows: slice) -> Normal:
    return Normal(dist.loc[rows], dist.scale[rows])


def _bimodal(n: int) -> MixtureSameFamily:
    loc = torch.tensor([-2.0, 2.0], dtype=F64).expand(n, 2)
    return MixtureSameFamily(Categorical(torch.ones(n, 2, dtype=F64)), Normal(loc, 0.5))


# --------------------------------------------------------------------------- CTI


def test_cti_sets_are_density_level_sets():
    y, dist = _problem(3000, 0)
    cal, test = slice(0, 1000), slice(1000, None)
    cp = CTI(alpha=ALPHA).fit(_take(dist, cal), y[cal])
    out = cp(_take(dist, test))
    # the input distribution, unchanged, carrying its set; the input is left alone
    assert type(out) is Normal and out.loc.equal(dist.loc[test])
    assert getattr(dist, "_torchregress_set", None) is None
    t = float(cp.q_hat)
    assert contains(out, y[test]).equal(-out.log_prob(y[test]) <= t)
    # for a Gaussian the level set is mu +- s sqrt(2 (t - log(s sqrt(2 pi))))
    s, mu = out.scale, out.loc
    half = s * torch.sqrt(2 * (t - torch.log(s * math.sqrt(2 * math.pi))))
    lower, upper = interval(out)
    torch.testing.assert_close(lower, mu - half, rtol=0, atol=1e-9)
    torch.testing.assert_close(upper, mu + half, rtol=0, atol=1e-9)
    # several values per row lead with a sample axis
    assert contains(out, torch.stack([mu, mu + 2 * half])).tolist() == [
        [True] * 2000,
        [False] * 2000,
    ]


def test_cti_coverage_on_held_out_rows():
    covered = []
    for seed in range(5):
        y, dist = _problem(5000, seed + 10)
        cp = CTI(alpha=ALPHA).fit(_take(dist, slice(0, 1000)), y[:1000])
        covered.append(contains(cp(_take(dist, slice(1000, None))), y[1000:]).double().mean())
    coverage = float(torch.stack(covered).mean())
    assert 1 - ALPHA - 0.02 <= coverage <= 1 - ALPHA + 1 / 1001 + 0.02


def test_cti_weighted_sets_that_hold_every_value():
    y, dist = _problem(1500, 3)
    weights = torch.linspace(0.5, 1.5, 1000, dtype=F64)
    cp = CTI(alpha=ALPHA).fit(_take(dist, slice(0, 1000)), y[:1000], weights=weights)
    heavy = torch.ones(500, dtype=F64)
    heavy[:2] = 1e6  # no calibration mass left: those sets hold every value
    with pytest.warns(UserWarning, match="2 of 500 prediction sets are unbounded"):
        out = cp(_take(dist, slice(1000, None)), test_weights=heavy)
    lower, upper = interval(out)
    assert lower[:2].eq(-math.inf).all() and upper[:2].eq(math.inf).all()
    assert torch.isfinite(lower[2:]).all() and torch.isfinite(upper[2:]).all()
    far = torch.full((500,), 1e6, dtype=F64)
    assert contains(out, far).tolist() == [True, True] + [False] * 498


def test_cti_excludes_the_gap_between_modes():
    g = torch.Generator().manual_seed(1)
    side = torch.randint(0, 2, (1300,), generator=g).to(F64) * 4 - 2
    y = side + 0.5 * torch.randn(1300, generator=g, dtype=F64)
    out = CTI(alpha=ALPHA).fit(_bimodal(1000), y[:1000])(_bimodal(300))
    assert not contains(out, torch.zeros(300, dtype=F64)).any()
    assert contains(out, torch.full((300,), 2.0, dtype=F64)).all()
    assert contains(out, torch.full((300,), -2.0, dtype=F64)).all()
    # the interval is the hull of both modes, and both of its ends are tight
    lower, upper = interval(out)
    assert (lower < -2.5).all() and (upper > 2.5).all()
    assert contains(out, lower + 1e-6).all() and not contains(out, lower - 1e-6).any()
    assert contains(out, upper - 1e-6).all() and not contains(out, upper + 1e-6).any()
    coverage = float(contains(out, y[1000:]).double().mean())
    assert 0.84 <= coverage <= 0.96


def test_cti_scores_values_outside_the_support():
    torch.manual_seed(2)
    rate = 0.5 + torch.rand(1500, dtype=F64)
    y = Gamma(torch.full_like(rate, 2.0), rate).sample()

    def rows(sl: slice) -> Gamma:
        return Gamma(torch.full_like(rate[sl], 2.0), rate[sl])

    out = CTI(alpha=ALPHA).fit(rows(slice(0, 1000)), y[:1000])(rows(slice(1000, None)))
    assert not contains(out, torch.full((500,), -1.0, dtype=F64)).any()
    assert contains(out, 1.0 / rate[1000:]).all()  # the mode
    lower, upper = interval(out)
    assert (lower > 0).all() and (upper > 1.0 / rate[1000:]).all()


def test_cti_takes_distributions_with_one_row_axis():
    y, dist = _problem(600, 3)
    with pytest.raises(TypeError, match="CTI takes distributions"):
        CTI(alpha=ALPHA).fit(dist.mean, y)
    g = torch.Generator().manual_seed(3)
    mean = torch.randn(600, 2, generator=g, dtype=F64)
    y2 = mean + torch.randn(600, 2, generator=g, dtype=F64)
    with pytest.raises(TypeError, match="Independent"):
        CTI(alpha=ALPHA).fit(Normal(mean, 1.0), y2)
    # a joint level set over the event: membership per row, no interval
    out = CTI(alpha=ALPHA).fit(Independent(Normal(mean[:400], 1.0), 1), y2[:400])(
        Independent(Normal(mean[400:], 1.0), 1)
    )
    assert contains(out, y2[400:]).shape == (200,)
    with pytest.raises(TypeError, match="has no interval"):
        interval(out)


class _NoCdf(torch.distributions.Distribution):
    """A density over one-element events with no mean, CDF or quantiles, as a
    normalizing flow presents itself: log_prob and sample only."""

    arg_constraints: dict = {}

    def __init__(self, loc: Tensor, scale: Tensor) -> None:
        self.inner = Normal(loc.unsqueeze(-1), scale.unsqueeze(-1))
        super().__init__(loc.shape, torch.Size([1]), validate_args=False)

    def log_prob(self, value: Tensor) -> Tensor:
        return self.inner.log_prob(value).squeeze(-1)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self.inner.sample(sample_shape)


def _normal_level_set(dist: Normal, threshold: Tensor) -> tuple[Tensor, Tensor]:
    """{y : -log N(y | m, s) <= t} = m -+ s sqrt(2 (t - log(s sqrt(2 pi))))."""
    half = dist.scale * (2 * (threshold - torch.log(dist.scale * math.sqrt(2 * math.pi)))).sqrt()
    return dist.loc - half, dist.loc + half


def test_cti_on_densities_without_a_cdf_matches_the_closed_form(monkeypatch):
    import torchregress.conformal._outputs as outputs

    y, dist = _problem(1000, 5)
    cal, test = slice(0, 800), slice(800, None)
    cp = CTI(alpha=ALPHA).fit(_NoCdf(dist.loc[cal], dist.scale[cal]), y[cal].unsqueeze(-1))
    ref = CTI(alpha=ALPHA).fit(_take(dist, cal), y[cal])
    assert torch.equal(cp.q_hat, ref.q_hat)  # the same scores
    out = cp(_NoCdf(dist.loc[test], dist.scale[test]))
    lower, upper = interval(out)
    assert lower.shape == (200, 1)
    want_lo, want_hi = _normal_level_set(_take(dist, test), cp.q_hat)
    torch.testing.assert_close(lower.squeeze(-1), want_lo, atol=1e-6, rtol=0)
    torch.testing.assert_close(upper.squeeze(-1), want_hi, atol=1e-6, rtol=0)
    inside = contains(out, y[test].unsqueeze(-1))
    assert torch.equal(inside, (want_lo <= y[test]) & (y[test] <= want_hi))
    # bounded memory: the grid is scored in slices of rows x candidates
    monkeypatch.setattr(outputs, "_PAIRS", 7 * 200)
    sliced = interval(cp(_NoCdf(dist.loc[test], dist.scale[test])))
    assert torch.equal(sliced[0], lower) and torch.equal(sliced[1], upper)


def test_cti_on_a_flow_head_with_groups():
    from torchregress.losses import ContrastiveFlowLoss, NormalizingFlowLoss, create_flow_model

    torch.manual_seed(0)
    ctx = torch.randn(900, 1)
    y = ctx + 0.5 * torch.randn(900, 1)
    head = NormalizingFlowLoss(
        flow=create_flow_model(n_features=1, context_dim=1, flow_type="nsf", n_transforms=2)
    )
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        (-head.log_prob(ctx[:400], y[:400]).mean()).backward()
        opt.step()
    groups = (ctx[:, 0] > 0).long()
    cal, test = slice(400, 700), slice(700, None)
    with torch.no_grad():
        cp = CTI(alpha=ALPHA).fit(head.distribution(ctx[cal]), y[cal], groups=groups[cal])
        out = cp(head.distribution(ctx[test]), groups=groups[test])
        lower, upper = interval(out)
        inside = contains(out, y[test])
    assert lower.shape == upper.shape == (200, 1)
    assert bool((lower < upper).all())
    assert 0.8 < float(inside.double().mean()) < 0.98
    assert bool((inside <= ((lower <= y[test]) & (y[test] <= upper)).squeeze(-1)).all())
    with pytest.raises(ValueError, match="groups must be provided"):
        cp(head.distribution(ctx[test]))
    # a contrastive flow's positive density is a distribution like any other
    contrastive = ContrastiveFlowLoss(
        flow=create_flow_model(n_features=1, context_dim=1, flow_type="nsf", n_transforms=2)
    )
    with torch.no_grad():
        cp2 = CTI(alpha=ALPHA).fit(contrastive.distribution(ctx[cal]), y[cal])
        assert interval(cp2(contrastive.distribution(ctx[test])))[0].shape == (200, 1)


def test_cti_empty_sets_collapse_to_the_mode():
    # calibrated on sharp predictives, a row whose whole density stays below the
    # level has an empty set, and its interval is the grid point of highest density
    y, dist = _problem(600, 7)
    cp = CTI(alpha=ALPHA, grid_size=401).fit(_take(dist, slice(0, 500)), y[:500])
    wide = Normal(torch.tensor([0.0, 3.0], dtype=F64), torch.tensor([1e3, 1e3], dtype=F64))
    out = cp(wide)
    assert not bool(contains(out, wide.mean).any())
    lower, upper = interval(out)
    assert torch.equal(lower, upper)
    assert bool(((lower - wide.mean).abs() < 2e3 * 2 * 4.8 / 400).all())  # one grid step


def test_cti_refuses_reused_rows_and_too_few_rows():
    y, dist = _problem(1200, 4)
    cal = slice(0, 1000)
    first = SplitConformal(alpha=ALPHA).fit(_take(dist, cal), y[cal])
    with pytest.raises(ValueError, match="1000 of 1000 calibration rows were already used"):
        CTI(alpha=ALPHA).fit(first(_take(dist, cal)), y[cal])
    with pytest.raises(ValueError, match="too few for alpha=0.01.*at least 99 rows"):
        CTI(alpha=0.01).fit(_take(dist, slice(0, 40)), y[:40])
    with pytest.raises(RuntimeError, match="CTI must be fitted before use"):
        CTI(alpha=ALPHA)(dist)


# --------------------------------------------------------------------------- R2C


def _histogram_problem(n: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    edges = torch.linspace(-4.0, 4.0, 33, dtype=F64)
    mu = torch.randn(n, generator=g, dtype=F64)
    y = (mu + 0.9 * torch.randn(n, generator=g, dtype=F64)).clamp(-3.99, 3.99)
    probs = Normal(mu.unsqueeze(-1), 0.6).cdf(edges).diff(dim=-1)
    return edges, probs / probs.sum(-1, keepdim=True), y


def test_r2c_sets_are_the_most_probable_bins():
    edges, probs, y = _histogram_problem(3000, 0)
    cp = R2CConformal(alpha=ALPHA, bin_edges=edges).fit(probs[:1000], y[:1000])
    out = cp(probs[1000:])
    assert isinstance(out, Histogram) and out.batch_shape == (2000,)
    mids = 0.5 * (edges[1:] + edges[:-1])
    inside = contains(out, mids.unsqueeze(-1).expand(-1, 2000))  # [K, n], one row per bin
    p = probs[1000:].T
    smallest_kept = torch.where(inside, p, math.inf).amin(0)
    assert (smallest_kept >= torch.where(inside, -math.inf, p).amax(0)).all()
    # the fewest such bins whose mass reaches the calibrated threshold
    mass, q = torch.where(inside, p, 0.0).sum(0), float(cp.q_hat)
    assert (mass >= q - 1e-12).all() and (mass - smallest_kept < q + 1e-12).all()
    # the interval runs from the first to the last bin of the set
    lower, upper = interval(out)
    assert contains(out, lower + 1e-9).all() and not contains(out, lower - 1e-9).any()
    assert contains(out, upper - 1e-9).all() and not contains(out, upper + 1e-9).any()
    # targets beyond the edges are outside every set
    assert not contains(out, torch.full((2000,), 4.5, dtype=F64)).any()


def test_r2c_takes_histograms_and_covers():
    covered = []
    for seed in range(5):
        edges, probs, y = _histogram_problem(5000, seed + 20)
        cp = R2CConformal(alpha=ALPHA).fit(Histogram(edges, probs[:1000]), y[:1000])
        out = cp(Histogram(edges, probs[1000:]))
        same = R2CConformal(alpha=ALPHA, bin_edges=edges).fit(probs[:1000], y[:1000])
        assert contains(out, y[1000:]).equal(contains(same(probs[1000:]), y[1000:]))
        covered.append(contains(out, y[1000:]).double().mean())
    # the bins make the sets conservative
    assert float(torch.stack(covered).mean()) >= 1 - ALPHA - 0.02


def test_r2c_errors():
    edges, probs, y = _histogram_problem(400, 1)
    with pytest.raises(TypeError, match="takes a Histogram"):
        R2CConformal(alpha=ALPHA).fit(Normal(y, 1.0), y)
    with pytest.raises(ValueError, match="needs bin_edges"):
        R2CConformal(alpha=ALPHA).fit(probs, y)
    cp = R2CConformal(alpha=ALPHA).fit(Histogram(edges, probs[:300]), y[:300])
    with pytest.raises(ValueError, match="fitted on other bins"):
        cp(Histogram(edges * 2, probs[300:]))


# ------------------------------------------------------------- multivariate ellipsoids


def _gaussian_rows(n: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(n, 2, generator=g, dtype=F64)
    mu = y + 0.3 * torch.randn(n, 2, generator=g, dtype=F64)
    cov = torch.tensor([[0.09, 0.03], [0.03, 0.09]], dtype=F64)
    return y, mu, cov


def test_ellipsoids_are_mahalanobis_balls_with_tight_boxes():
    y, mu, cov = _gaussian_rows(3000, 3)
    cal, test = slice(0, 1000), slice(1000, None)
    cp = MultivariateScoreConformal(alpha=ALPHA).fit(MultivariateNormal(mu[cal], cov), y[cal])
    out = cp(MultivariateNormal(mu[test], cov))
    assert type(out) is MultivariateNormal
    r = float(cp.threshold_)
    diff = y[test] - mu[test]
    distance = (diff @ torch.linalg.inv(cov) * diff).sum(-1)
    assert contains(out, y[test]).equal(distance <= r)
    assert 0.87 <= float(contains(out, y[test]).double().mean()) <= 0.93
    lower, upper = interval(out)
    torch.testing.assert_close(upper - mu[test], (r * cov.diagonal()).sqrt().expand(2000, 2))
    torch.testing.assert_close(mu[test] - lower, (r * cov.diagonal()).sqrt().expand(2000, 2))
    for j in range(2):  # the point of each ellipse furthest along axis j touches the box
        reach = cov[:, j] * math.sqrt(r / float(cov[j, j]))
        torch.testing.assert_close((mu[test] + reach)[:, j], upper[:, j])
        assert contains(out, mu[test] + 0.999 * reach).all()
        assert not contains(out, mu[test] + 1.001 * reach).any()


def test_ellipsoids_of_independent_targets_with_the_nll_score():
    y, mu, _ = _gaussian_rows(3000, 4)
    sd = torch.tensor([0.3, 0.5], dtype=F64)

    def rows(sl: slice) -> Independent:
        return Independent(Normal(mu[sl], sd.expand_as(mu[sl])), 1)

    cp = MultivariateScoreConformal(alpha=ALPHA, score_fn="nll").fit(rows(slice(0, 1000)), y[:1000])
    out = cp(rows(slice(1000, None)))
    inside = contains(out, y[1000:])
    nll = -out.log_prob(y[1000:])
    r = float(cp.threshold_)
    assert ((nll - r).abs()[inside != (nll <= r)] < 1e-9).all()
    lower, upper = interval(out)
    assert ((y[1000:] >= lower) & (y[1000:] <= upper)).all(-1)[inside].all()


def test_weighted_ellipsoids_and_reused_rows():
    y, mu, cov = _gaussian_rows(3000, 5)
    cal, test = slice(0, 1000), slice(1000, None)
    weights = torch.linspace(0.5, 1.5, 1000, dtype=F64)
    cp = MultivariateScoreConformal(alpha=ALPHA).fit(
        MultivariateNormal(mu[cal], cov), y[cal], weights=weights
    )
    ones = torch.ones(2000, dtype=F64)
    out = cp(MultivariateNormal(mu[test], cov), test_weights=ones)
    assert 0.86 <= float(contains(out, y[test]).double().mean()) <= 0.94
    heavy = ones.clone()
    heavy[0] = 1e6
    with pytest.warns(UserWarning, match="1 of 2000 prediction sets are unbounded"):
        wide = cp(MultivariateNormal(mu[test], cov), test_weights=heavy)
    lower, upper = interval(wide)
    assert lower[0].eq(-math.inf).all() and upper[0].eq(math.inf).all()
    assert torch.isfinite(upper[1:]).all()
    assert bool(contains(wide, torch.full((2000, 2), 1e100, dtype=F64))[0])
    first = MultivariateScoreConformal(alpha=ALPHA).fit(MultivariateNormal(mu[cal], cov), y[cal])
    with pytest.raises(ValueError, match="already used"):
        MultivariateScoreConformal(alpha=ALPHA).fit(first(MultivariateNormal(mu[cal], cov)), y[cal])
    with pytest.raises(TypeError, match="needs a covariance"):
        MultivariateScoreConformal(alpha=ALPHA).fit(
            Dirichlet(torch.ones(1000, 2, dtype=F64)), y[cal]
        )


# --------------------------------------------------------------------------- joint


def _joint(n: int, seed: int) -> tuple[GaussianJoint, Tensor]:
    torch.manual_seed(seed)
    cov = torch.tensor([[1.0, 0.6], [0.6, 1.0]], dtype=F64)
    pred = GaussianJoint.from_covariance(torch.randn(n, 2, dtype=F64), cov.expand(n, 2, 2))
    return pred, pred.sample()


@pytest.mark.parametrize("score", [MahalanobisScore(), MaxResidualScore(), DensityScore()])
def test_joint_calls_carry_their_regions(score):
    pred, y = _joint(3000, 0)
    cal, test = torch.arange(1000), torch.arange(1000, 3000)
    cp = JointConformal(score, alpha=ALPHA).fit(pred.select(cal), y[cal])
    out = cp(pred.select(test))
    region = cp.region(pred.select(test))
    assert type(out) is GaussianJoint and getattr(pred, "_torchregress_set", None) is None
    assert contains(out, y[test]).equal(region.contains(y[test]))
    assert 0.87 <= float(contains(out, y[test]).double().mean()) <= 0.94
    if isinstance(score, DensityScore):
        with pytest.raises(TypeError, match="no closed form"):
            interval(out)
    else:
        lower, upper = interval(out)
        box_lower, box_upper = region.bounding_box()
        assert lower.equal(box_lower) and upper.equal(box_upper)


def test_joint_levels_groups_and_errors():
    pred, y = _joint(3000, 1)
    cal, test = torch.arange(1000), torch.arange(1000, 3000)
    out = JointConformal(MahalanobisScore(), alpha=[0.5, 0.1]).fit(pred.select(cal), y[cal])(
        pred.select(test)
    )
    with pytest.raises(ValueError, match="several levels"):
        contains(out, y[test])
    assert 0.46 <= float(contains(out, y[test], alpha=0.5).double().mean()) <= 0.54
    assert interval(out, alpha=0.5)[0].shape == (2000, 2)
    groups = (pred.mean[:, 0] > 0).long()
    cp = JointConformal(MahalanobisScore(), alpha=ALPHA).fit(
        pred.select(cal), y[cal], groups=groups[cal]
    )
    assert 0.86 <= float(
        contains(cp(pred.select(test), groups=groups[test]), y[test]).double().mean()
    )
    with pytest.raises(ValueError, match="prediction sets are unbounded"):
        cp(pred.select(test), groups=torch.full((2000,), 7))
    with pytest.raises(ValueError, match="too few for alpha=0.01.*at least 99 rows"):
        JointConformal(MahalanobisScore(), alpha=0.01).fit(pred.select(cal[:50]), y[:50])
    first = JointConformal(MahalanobisScore(), alpha=ALPHA).fit(pred.select(cal), y[cal])
    with pytest.raises(ValueError, match="1000 of 1000 calibration rows were already used"):
        JointConformal(MahalanobisScore(), alpha=ALPHA).fit(first(pred.select(cal)), y[cal])


# --------------------------------------------------------------------------- SLS


def test_sls_calls_return_the_region():
    torch.manual_seed(0)
    sls = SLSLoss(d=2, context_dim=8, hidden_dim=16)
    x, y = torch.randn(700, 8), torch.randn(700, 2)
    cp = SLSConformal(sls, alpha=ALPHA).fit(x[:300], y[:300])
    region = cp(x[300:])
    assert isinstance(region, SLSRegion)
    # the set {y : G(x, y) <= r q_tau(x)}
    inside = cp._frontier_values(x[300:], y[300:]) <= cp._frontier_level(x[300:])
    assert region.contains(y[300:]).equal(inside)
    with pytest.raises(ValueError, match="features"):
        SLSConformal(sls, alpha=ALPHA).fit(x[:300], y[:300, :1])
    with pytest.raises(ValueError, match="too few for alpha=0.01"):
        SLSConformal(sls, alpha=0.01).fit(x[:50], y[:50])


# ----------------------------------------------------------------- contains in general


def test_contains_on_interval_outputs_is_the_conformal_set():
    y, dist = _problem(1500, 6)
    out = SplitConformal(alpha=ALPHA).fit(_take(dist, slice(0, 1000)), y[:1000])(
        _take(dist, slice(1000, None))
    )
    lower, upper = interval(out)
    assert contains(out, y[1000:]).equal((y[1000:] >= lower) & (y[1000:] <= upper))
    lower, upper = interval(out, alpha=0.5)  # another level: the calibrated distribution's
    assert contains(out, y[1000:], alpha=0.5).equal((y[1000:] >= lower) & (y[1000:] <= upper))


def test_interval_metrics_score_the_calibrated_sets():
    g = torch.Generator().manual_seed(8)
    side = torch.randint(0, 2, (3000,), generator=g).to(F64) * 4 - 2
    y = side + 0.5 * torch.randn(3000, generator=g, dtype=F64)
    out = CTI(alpha=0.2).fit(_bimodal(1000), y[:1000])(_bimodal(2000))
    inside = contains(out, y[1000:]).double()
    torch.testing.assert_close(M.coverage(out, y[1000:]), inside.mean())
    lower, upper = interval(out)  # the hull, which also holds the gap between the modes
    assert float(M.coverage((lower, upper), y[1000:])) > float(inside.mean())
    # alpha defaults to the calibrated level, 0.2 here
    torch.testing.assert_close(
        M.interval_score(out, y[1000:]), M.interval_score((lower, upper), y[1000:], alpha=0.2)
    )
    torch.testing.assert_close(M.interval_width(out), (upper - lower).mean())
    metric = M.Coverage()
    metric.update(out, y[1000:])
    assert float(metric.compute()) == pytest.approx(float(inside.mean()))
