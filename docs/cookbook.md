---
icon: lucide/chef-hat
---

# Cookbook

Common regression tasks, each as the shortest torchregress recipe, next to
the scikit-learn, MAPIE or torchmetrics code that does the same job. Run the
blocks top to bottom in one session: each one uses what the earlier ones made.
The docs test suite does exactly that (`tests/test_docs_recipes.py`); the
blocks for other libraries run where those packages are installed and are
compiled everywhere else.

Moving code over? [Coming from scikit-learn](getting-started/coming-from-sklearn.md),
[MAPIE](getting-started/coming-from-mapie.md) and
[torchmetrics](getting-started/coming-from-torchmetrics.md) list what changes
besides the calls.

## Sample data

3,000 rows, 5 inputs, noise that grows with the first input. Train,
calibration and test splits.

```python
import numpy as np
import torch

rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 5)).astype("float32")
noise = 0.2 + 0.4 * np.abs(X[:, 0])
y = (np.sin(2 * X[:, 0]) + X[:, 1] + noise * rng.standard_normal(3000)).astype("float32")

X_train, y_train = X[:2000], y[:2000]
X_cal, y_cal = X[2000:2500], y[2000:2500]
X_test, y_test = X[2500:], y[2500:]
yt = torch.from_numpy(y_test).unsqueeze(-1)  # [n, 1] tensor for the metrics
```

## Fit a point model

=== "torchregress"

    ```python
    from torchregress.losses import WeightedMSELoss

    def fit(loss_fn, out_dim, y=y_train, seed=0):
        """Small MLP, full-batch Adam; returns a NumPy-in, tensor-out predictor."""
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(5, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, out_dim),
        )
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        x, t = torch.from_numpy(X_train), torch.from_numpy(y).unsqueeze(-1)
        for _ in range(500):
            opt.zero_grad()
            loss_fn(net(x), t).backward()
            opt.step()
        return lambda X_new: net(torch.from_numpy(X_new)).detach()

    point = fit(WeightedMSELoss(), 1)
    y_hat = point(X_test)                         # [n, 1]
    ```

=== "scikit-learn"

    ```python
    from sklearn.neural_network import MLPRegressor

    sk_point = MLPRegressor(hidden_layer_sizes=(256, 256), max_iter=300, random_state=0)
    sk_point.fit(X_train, y_train)
    sk_y_hat = sk_point.predict(X_test)
    ```

`fit` is an ordinary PyTorch loop: the inputs and the target here are already
on a unit scale, so it needs no scaling. Any torchregress loss works: the
model's output width must match what the loss expects. For a tuned recipe
(scaling, early stopping, schedules), use your own trainer; torchregress ships
the losses, not the loop.

## Predict a mean and a spread

=== "torchregress"

    ```python
    from torchregress.losses import GaussianNLLLoss

    gauss = fit(GaussianNLLLoss(), 2)
    out = gauss(X_test)                           # [n, 2] = [mean, log_var]
    mean, std = out[:, :1], out[:, 1:].exp().sqrt()
    ```

=== "scikit-learn"

    ```python
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    gp = GaussianProcessRegressor(RBF() + WhiteKernel(), random_state=0)
    gp.fit(X_train[:500], y_train[:500])          # exact GPs scale as n^3
    gp_mean, gp_std = gp.predict(X_test, return_std=True)
    ```

The Gaussian head learns the noise as a function of the inputs
([L2](math/likelihood.md#eq-gaussian-nll)); a GP with a white-noise kernel
assumes it is constant.

## Predict quantiles

=== "torchregress"

    ```python
    from torchregress.losses import MultiQuantileLoss

    levels = [0.05, 0.5, 0.95]
    quant = fit(MultiQuantileLoss(levels), 3)
    q = quant(X_test).sort(dim=-1).values         # [n, 3]; sorting removes crossings
    q_lo, q_med, q_hi = q[:, :1], q[:, 1:2], q[:, 2:]
    ```

=== "scikit-learn"

    ```python
    from sklearn.ensemble import HistGradientBoostingRegressor

    sk_q = {
        a: HistGradientBoostingRegressor(loss="quantile", quantile=a, random_state=0).fit(X_train, y_train)
        for a in (0.05, 0.5, 0.95)
    }
    sk_lo, sk_hi = sk_q[0.05].predict(X_test), sk_q[0.95].predict(X_test)
    ```

One network predicts all levels at once ([Q1](math/quantiles.md#eq-pinball));
scikit-learn fits one model per level.

## Intervals with guaranteed coverage

=== "torchregress"

    ```python
    from torchregress.conformal import SplitConformal

    cp = SplitConformal(alpha=0.1)
    cp.calibrate(point(X_cal), torch.from_numpy(y_cal).unsqueeze(-1))
    lo, hi = cp.predict_interval(y_hat)
    ```

=== "MAPIE"

    ```python
    from mapie.regression import SplitConformalRegressor

    mapie = SplitConformalRegressor(sk_point, confidence_level=0.9, prefit=True)
    mapie.conformalize(X_cal, y_cal.astype("float64"))  # MAPIE checks scores in float64
    _, mapie_pis = mapie.predict_interval(X_test)  # [n, 2, 1]
    ```

torchregress works on predictions, so the model can be anything; MAPIE wraps
a scikit-learn estimator. Both use the finite-sample quantile
([C1](math/conformal.md#eq-conformal-quantile)).

## Adaptive intervals: conformalized quantile regression

=== "torchregress"

    ```python
    from torchregress.conformal import CQR

    q_cal = quant(X_cal).sort(dim=-1).values
    cqr = CQR(alpha=0.1)
    cqr.calibrate(q_cal[:, [0, 2]], torch.from_numpy(y_cal).unsqueeze(-1))
    cqr_lo, cqr_hi = cqr.predict_interval(torch.cat([q_lo, q_hi], dim=-1))
    ```

=== "MAPIE"

    ```python
    from mapie.regression import ConformalizedQuantileRegressor

    mapie_cqr = ConformalizedQuantileRegressor(
        [sk_q[0.05], sk_q[0.95], sk_q[0.5]], confidence_level=0.9, prefit=True
    )
    mapie_cqr.conformalize(X_cal, y_cal.astype("float64"))
    _, cqr_pis = mapie_cqr.predict_interval(X_test)
    ```

CQR keeps the quantile band's shape, wide where the noise is large, and shifts
it by one calibrated amount ([C3](math/conformal.md#eq-cqr)).

## Coverage within groups

=== "torchregress"

    ```python
    groups_cal = torch.from_numpy((X_cal[:, 0] > 0).astype("int64"))
    groups_test = torch.from_numpy((X_test[:, 0] > 0).astype("int64"))

    mondrian = SplitConformal(alpha=0.1)
    mondrian.calibrate(point(X_cal), torch.from_numpy(y_cal).unsqueeze(-1), groups=groups_cal)
    m_lo, m_hi = mondrian.predict_interval(y_hat, groups=groups_test)
    ```

Each group gets its own threshold, so coverage holds within each group, not
only on average ([Mondrian](math/conformal.md#group-wise-coverage)).

## Robust to outliers

=== "torchregress"

    ```python
    from torchregress.losses import WeightedHuberLoss

    y_dirty = y_train.copy()
    y_dirty[:100] += 15.0                         # 5% gross outliers
    robust = fit(WeightedHuberLoss(delta=1.0), 1, y=y_dirty)
    ```

=== "scikit-learn"

    ```python
    from sklearn.linear_model import HuberRegressor

    sk_robust = HuberRegressor(epsilon=1.35).fit(X_train, y_dirty)
    ```

Same loss, but on a network instead of a linear model
([robust estimation](math/robust.md)).

## A deep ensemble

=== "torchregress"

    ```python
    members = torch.stack([fit(GaussianNLLLoss(), 2, seed=s)(X_test) for s in range(3)])  # [M, n, 2]
    mu_m, var_m = members[..., :1], members[..., 1:].exp()
    aleatoric, epistemic = var_m.mean(0), mu_m.var(0, unbiased=False)
    ```

The spread of the member means is the epistemic part, the mean of their
variances the aleatoric part ([U2](math/uncertainty.md#eq-ensemble-decomposition)).

## Score the predictions

=== "torchregress"

    ```python
    from torch.distributions import Normal
    from torchregress.metrics import coverage, crps, interval_score, rmse

    print("RMSE      ", float(rmse(y_hat, yt)))
    print("CRPS      ", float(crps(Normal(mean, std), yt)))
    print("coverage  ", float(coverage((lo, hi), yt)))
    print("int. score", float(interval_score((cqr_lo, cqr_hi), yt, alpha=0.1)))
    ```

=== "torchmetrics"

    ```python
    from torchmetrics.regression import MeanSquaredError

    tm_rmse = MeanSquaredError(squared=False)(y_hat, yt)
    ```

=== "scikit-learn"

    ```python
    from sklearn.metrics import mean_pinball_loss, root_mean_squared_error

    sk_rmse = root_mean_squared_error(y_test, y_hat.numpy().ravel())   # truth first
    sk_pinball = mean_pinball_loss(y_test, q_hi.numpy().ravel(), alpha=0.95)
    ```

torchregress metrics take the prediction first and the truth second, like
torch losses and torchmetrics; scikit-learn takes the truth first. A
probabilistic metric takes a `torch.distributions` object as the prediction, and
an interval metric takes a `(lower, upper)` pair. The CRPS
([S5](math/scores.md#eq-crps-gaussian)) scores the whole predictive
distribution in the units of \(y\).

## Several targets with a covariance

=== "torchregress"

    ```python
    from torchregress.losses import LowRankGaussianLoss, low_rank_output_dim, split_low_rank_gaussian_output

    D, rank = 2, 1
    Y2 = torch.from_numpy(np.stack([y_train, y_train + 0.3 * rng.standard_normal(2000).astype("float32")], 1))
    Xt = torch.from_numpy(X_train)
    torch.manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.SiLU(), torch.nn.Linear(64, low_rank_output_dim(D, rank)))
    lowrank = LowRankGaussianLoss()
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        mu2, factor, raw_diag = split_low_rank_gaussian_output(head(Xt), D, rank)
        loss = lowrank((mu2, factor, torch.nn.functional.softplus(raw_diag)), Y2)
        loss.backward()
        opt.step()
    ```

One head predicts two means, two diagonal variances and a rank-1 factor, so
the targets' correlation is learned ([L6](math/likelihood.md#eq-lowrank)). For
joint intervals and calibration checks, see the
[joint guide](guide/joint-regression.md).
