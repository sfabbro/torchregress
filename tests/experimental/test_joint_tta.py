"""Unit tests for the joint distributional TTA prototype (ICLR MTTA)."""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Independent, Normal

from torchregress.distributions import contains
from torchregress.experimental.joint_tta import (
    JointDistributionalTTA,
    JointTTAResult,
    gaussian_outputs,
)
from torchregress.test_time.shift_weights import (
    DomainClassifierRatioEstimator,
    OTScoreWeightEstimator,
    estimate_label_shift_weights,
)


class _DiagGaussianMLP(torch.nn.Module):
    """[n, d_in] -> ([n, 2d] = concat(mean, log_var)) diagonal-Gaussian head."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 64) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
        )
        self.head = torch.nn.Linear(hidden, 2 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def _train_source_model(
    seed: int, n: int = 400
) -> tuple[_DiagGaussianMLP, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    model = _DiagGaussianMLP(3, 2).eval()
    xs = torch.randn(n, 3)

    def f(x: torch.Tensor) -> torch.Tensor:
        return (x[:, :1] * 1.5 + 0.5 * x[:, 1:2].sin()).expand(x.shape[0], 2).contiguous()

    ys = f(xs)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(300):
        opt.zero_grad()
        mu = model(xs)[:, :2]
        loss = (mu - ys).pow(2).mean()
        loss.backward()
        opt.step()
    return model, xs, ys


def test_gaussian_outputs_contract() -> None:
    model = _DiagGaussianMLP(3, 2).eval()
    x = torch.randn(7, 3)
    mu, var = gaussian_outputs(model, x)
    assert mu.shape == (7, 2) and var.shape == (7, 2)
    assert bool((var > 0).all())
    with pytest.raises(ValueError):
        gaussian_outputs(
            lambda t: torch.zeros(
                4,
            ),
            x,
        )


def test_shift_weight_estimators_sanity() -> None:
    torch.manual_seed(0)
    xs = torch.randn(400, 3)
    xt = torch.randn(600, 3) + 2.0
    est = DomainClassifierRatioEstimator(hidden=(32,), epochs=100).fit(xs, xt)
    w_far = float(est.weights(torch.tensor([[3.0, 3.0, 3.0]])))
    w_home = float(est.weights(torch.zeros(1, 3)))
    assert w_far > 5.0 * w_home
    assert bool((est.weights_for(xs) > 0).all())

    ot = OTScoreWeightEstimator(n_steps=50).fit(xs, xt)
    simplex = ot.weights(xs)
    assert simplex.shape == (400,)
    assert abs(float(simplex.sum()) - 1.0) < 1e-5

    n = 2000
    cls_s = torch.bernoulli(torch.full((n,), 0.9)).long()  # mostly class 0
    src_onehot = torch.nn.functional.one_hot(cls_s, 2).double().numpy()
    cls_t = torch.bernoulli(torch.full((n,), 0.1)).long()  # mostly class 1
    tgt_onehot = torch.nn.functional.one_hot(cls_t, 2).double().numpy()
    w, lse = estimate_label_shift_weights(src_onehot, tgt_onehot)
    assert abs(float(lse.target_prior[0]) - 0.9) < 0.05
    assert w.shape == (n,) and bool((w > 0).all())


def test_adapt_and_calibrate_all_estimator_paths_run() -> None:
    model, xs, ys = _train_source_model(0)
    xt = torch.randn(500, 3) + 0.8
    for we in ("domain_clf", "ot", "label_shift_em"):
        tta = JointDistributionalTTA(
            alpha=0.1,
            weight_estimator=we,
            pseudo_label_rounds=1,
            augment_fn=lambda x: x + 0.1 * torch.randn_like(x),
        )
        res = tta.adapt_and_calibrate(model, xs[:320], ys[:320], xt)
        assert isinstance(res, JointTTAResult)
        r = float(res.conformal.threshold_)
        assert r > 0.0
        assert "coverage_bounds" not in res.diagnostics
        assert 0.0 < res.diagnostics["weight_ess"] <= 320.0
        iv = tta.predict_intervals(res, torch.randn(50, 3) + 0.8)
        assert set(iv) == {"mean", "lower", "upper", "radius"}
        assert bool((iv["upper"] >= iv["lower"]).all())


def test_synthetic_covariate_shift_improves_coverage() -> None:
    """Rotated + scaled covariate shift on synthetic d=2.

    Vanilla split CP must under-cover by more than 0.05 under the shift, and
    the joint-TTA weighted region must cover more than vanilla split CP does.
    """
    alpha = 0.1

    def make_split(seed: int):
        g = torch.Generator().manual_seed(seed)
        xs = torch.randn(900, 3, generator=g)
        theta = math.pi / 3.0
        rot = torch.tensor(
            [
                [3.0 * math.cos(theta), -math.sin(theta), 0.0],
                [3.0 * math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        xt = torch.randn(700, 3, generator=g) @ rot.T

        def f(x: torch.Tensor) -> torch.Tensor:
            return (x[:, :1].sin() + 0.5 * x[:, 1:2]).expand(x.shape[0], 2).contiguous()

        def noise(x: torch.Tensor) -> torch.Tensor:
            return (0.05 + 0.35 * x[:, :1].abs()) * torch.randn(x.shape[0], 2, generator=g)

        ys = f(xs) + noise(xs)
        yt_clean = f(xt) + noise(xt)
        return xs, ys, xt, yt_clean

    vanilla_covs = []
    joint_covs = []
    for seed in range(3):
        model, xs, ys = _train_source_model(seed)
        xs, ys, xt, yt = make_split(seed + 100)
        Xc, yc = xs[:640], ys[:640]

        # --- vanilla unweighted split CP on absolute residuals ---
        with torch.no_grad():
            res_cal = model(Xc)[:, :2]
            scores = (yc - res_cal).norm(dim=-1) ** 2  # chi2-like joint score
        from torchregress.conformal.predictors import finite_sample_quantile

        q_vanilla = float(finite_sample_quantile(scores, alpha))
        with torch.no_grad():
            s_new = ((yt - model(xt)[:, :2]).norm(dim=-1)) ** 2
        vanilla_covs.append(float((s_new <= q_vanilla).float().mean()))

        # --- joint TTA (weights-only ablation keeps the model fixed) ---
        tta = JointDistributionalTTA(
            alpha=alpha,
            weight_estimator="domain_clf",
            align_features=False,
            pseudo_label_rounds=0,
        )
        result = tta.adapt_and_calibrate(model, Xc, yc, xt)
        covered = []
        for j in range(0, yt.shape[0], 8):  # contains() in chunks keeps memory flat
            xb, yb = xt[j : j + 8], yt[j : j + 8]
            with torch.no_grad():
                out = result.adapted_model(xb)
                mu_b, var_b = out[:, :2], out[:, 2:].exp().clamp_min(1e-6)
            region = result.conformal(Independent(Normal(mu_b, var_b.sqrt()), 1))
            covered.append(contains(region, yb))
        joint_covs.append(float(torch.cat(covered).float().mean()))

    mean_vanilla = sum(vanilla_covs) / len(vanilla_covs)
    mean_joint = sum(joint_covs) / len(joint_covs)
    assert mean_vanilla < alpha + 1.0 - 0.05, vanilla_covs  # under-covers by >5pts
    assert mean_joint > mean_vanilla, (joint_covs, vanilla_covs)


def test_pseudo_label_round_zero_is_baseline() -> None:
    model, xs, ys = _train_source_model(1)
    params_before = [p.clone() for p in model.head.parameters()]
    tta = JointDistributionalTTA(pseudo_label_rounds=0)
    res = tta.adapt_and_calibrate(model, xs[:320], ys[:320], torch.randn(200, 3))
    for before, after in zip(params_before, model.head.parameters()):
        assert torch.equal(before, after)
    assert "pseudo_label_yield" not in res.diagnostics


class _ConstantGaussian(torch.nn.Module):
    def __init__(self, variance=1.0):
        super().__init__()
        self.head = torch.nn.ParameterDict(
            {
                "mean": torch.nn.Parameter(torch.zeros(2, dtype=torch.float64)),
                "log_var": torch.nn.Parameter(
                    torch.full((2,), math.log(variance), dtype=torch.float64)
                ),
            }
        )

    def forward(self, x):
        return self.head["mean"].expand(len(x), -1), self.head["log_var"].exp().expand(len(x), -1)


def test_frozen_self_gaussian_kl_is_stationary_without_variance_collapse():
    model = _ConstantGaussian(0.7).eval()
    x = torch.zeros(8, 3, dtype=torch.float64)
    teacher_mean, teacher_var = model(x)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    diagnostic = {}
    JointDistributionalTTA()._finetune_head(
        model, x, teacher_mean, teacher_var, list(model.parameters()), diagnostic
    )
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, initial[name])
    assert diagnostic["identical_unperturbed_teacher_has_zero_gradient"]


@pytest.mark.parametrize("initial_variance, direction", [(0.25, 1), (4.0, -1)])
def test_teacher_gaussian_uncertainty_sets_variance_target(initial_variance, direction):
    model = _ConstantGaussian(initial_variance).eval()
    x = torch.zeros(8, 3, dtype=torch.float64)
    frozen_mean = torch.zeros(8, 2, dtype=torch.float64)
    frozen_variance = torch.ones(8, 2, dtype=torch.float64)
    before = model.head["log_var"].detach().clone()
    JointDistributionalTTA()._finetune_head(
        model, x, frozen_mean, frozen_variance, list(model.parameters()), {}
    )
    assert ((model.head["log_var"] - before) * direction > 0).all()


def test_pseudo_label_rounds_need_a_second_view():
    with pytest.raises(ValueError, match="augment_fn"):
        JointDistributionalTTA(pseudo_label_rounds=1)
    with pytest.raises(ValueError):
        JointDistributionalTTA(pseudo_label_rounds=-1)
    assert JointDistributionalTTA().pseudo_label_rounds == 0


def test_augmented_round_moves_the_head():
    model, xs, ys = _train_source_model(2)
    before = [p.detach().clone() for p in model.head.parameters()]
    tta = JointDistributionalTTA(
        pseudo_label_rounds=1,
        pseudo_label_quantile=1.0,
        align_features=False,
        augment_fn=lambda x: x + 0.3 * torch.randn_like(x),
    )
    res = tta.adapt_and_calibrate(model, xs[:320], ys[:320], torch.randn(200, 3) + 0.5)
    assert res.diagnostics["head_finetune_steps"] > 0
    assert any(not torch.equal(b, a) for b, a in zip(before, model.head.parameters()))


class _WithFeatures(_DiagGaussianMLP):
    @property
    def feature_extractor(self):
        return self.body


def test_alignment_and_weights_ignore_calibration_labels():
    """Permuting y_cal must leave the weights unchanged (labels used only for scores)."""
    torch.manual_seed(3)
    model = _WithFeatures(3, 2).eval()
    xs = torch.randn(300, 3)
    ys = torch.randn(300, 2)
    xt = torch.randn(200, 3) + 0.7
    ess = []
    for y in (ys, ys[torch.randperm(300)]):
        torch.manual_seed(11)
        tta = JointDistributionalTTA(weight_estimator="domain_clf", align_features=True)
        res = tta.adapt_and_calibrate(model, xs, y, xt)
        assert res.diagnostics["feature_alignment"] == "ssa"
        assert res.diagnostics["feature_alignment_labels"].startswith("none")
        ess.append(res.diagnostics["weight_ess"])
    assert ess[0] == ess[1]


def test_alignment_uses_a_separate_labelled_split():
    torch.manual_seed(4)
    model = _WithFeatures(3, 2).eval()
    xs, ys = torch.randn(300, 3), torch.randn(300, 2)
    xa, ya = torch.randn(200, 3), torch.randn(200, 2)
    tta = JointDistributionalTTA(align_features=True)
    res = tta.adapt_and_calibrate(
        model, xs, ys, torch.randn(200, 3), X_align_src=xa, y_align_src=ya
    )
    assert res.diagnostics["feature_alignment_labels"] == "y_align_src"
    with pytest.raises(ValueError, match="X_align_src"):
        tta.adapt_and_calibrate(model, xs, ys, torch.randn(200, 3), y_align_src=ya)
    with pytest.raises(ValueError, match="rows"):
        tta.adapt_and_calibrate(
            model, xs, ys, torch.randn(200, 3), X_align_src=xa, y_align_src=ya[:-1]
        )
    off = JointDistributionalTTA(align_features=False).adapt_and_calibrate(
        model, xs, ys, torch.randn(200, 3), X_align_src=xa
    )
    assert off.diagnostics["feature_alignment_inputs"].startswith("ignored")


def test_alignment_split_does_not_turn_train_calibration_differences_into_shift():
    """Target drawn like calibration: weights stay near uniform with a narrower align split."""
    torch.manual_seed(6)
    model = _WithFeatures(3, 2).eval()
    xs, ys = torch.randn(400, 3), torch.randn(400, 2)
    xt = torch.randn(400, 3)
    xa = 0.4 * torch.randn(400, 3)  # training-like rows with a much smaller spread
    torch.manual_seed(12)
    res = JointDistributionalTTA(align_features=True).adapt_and_calibrate(
        model, xs, ys, xt, X_align_src=xa
    )
    assert res.diagnostics["weight_ess"] > 0.4 * 400  # 8.6 before the fix
