---
icon: lucide/rocket
---

# Quick start

Train a network that predicts a mean and a spread, turn it into 90%
intervals, and check how often they cover new points. The blocks run top to
bottom as one script (the docs tests do exactly that).

## 1. Data

The diabetes data set ships with scikit-learn: 442 patients, 10 inputs, one
target. Split it into training, calibration and test rows.

```python
import torch
from sklearn.datasets import load_diabetes

torch.manual_seed(0)
X, y = load_diabetes(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
X = (X - X.mean(0)) / X.std(0)
y = (y - y.mean()) / y.std()

idx = torch.randperm(len(X))
train, cal, test = idx[:250], idx[250:350], idx[350:]
```

## 2. Train a Gaussian head

The network outputs two numbers per row, a mean and a log-variance.
[`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss] is the Gaussian
negative log-likelihood ([definition](../math/likelihood.md#eq-gaussian-nll)), so the
spread is learned from the data, not set by hand.

```python
from torchregress.losses import GaussianNLLLoss

net = torch.nn.Sequential(
    torch.nn.Linear(10, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),                      # [mean, log_var]
)
loss_fn = GaussianNLLLoss()
opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)

for _ in range(300):
    opt.zero_grad()
    loss = loss_fn(net(X[train]), y[train])
    loss.backward()
    opt.step()

with torch.no_grad():
    out = net(X)
mean, sigma = out[:, :1], out[:, 1:].exp().sqrt()
```

## 3. Intervals from the model, then from conformal

A Gaussian 90% interval is the mean plus or minus 1.645 standard deviations.
It covers 90% of new points only if the model's spread is right.
[`SplitConformal`][torchregress.conformal.SplitConformal] instead sets the
width from the calibration rows, so its coverage holds whatever the model
([guarantee](../math/conformal.md#eq-conformal-coverage)). Dividing the residuals by
`sigma` keeps the intervals wide where the model is unsure.

```python
from torchregress.conformal import SplitConformal
from torchregress.distributions import interval

gauss_lo, gauss_hi = mean - 1.645 * sigma, mean + 1.645 * sigma

cp = SplitConformal(alpha=0.1, normalize_fn=lambda pred, s: s)
cp.fit(mean[cal], y[cal], x=sigma[cal])
conf_lo, conf_hi = interval(cp(mean[test], x=sigma[test]))
```

## 4. Check coverage and width

```python
from torchregress.metrics import coverage, interval_score, interval_width

def report(name, lo, hi):
    covered = coverage((lo, hi), y[test])
    width = interval_width((lo, hi))
    score = interval_score((lo, hi), y[test], alpha=0.1)
    print(f"{name:10s} coverage {covered:.2f}  width {width:.2f}  interval score {score:.2f}")

report("Gaussian", gauss_lo[test], gauss_hi[test])
report("Conformal", conf_lo, conf_hi)
```

Coverage close to 0.90 is the target; with 92 test rows, anything from about
0.84 to 0.96 is within noise. On this run the Gaussian intervals cover about
two thirds of the test rows: a network trained on 250 rows is overconfident.
The conformal intervals are wider and reach the target. The interval score
([definition](../math/scores.md#eq-interval-score)) rewards narrow intervals and
penalises misses, so lower is better.

## Next

- [Choose a method](choose.md): which loss or method fits your problem.
- [Cookbook](../cookbook.md): the same steps for quantiles, ensembles, robust
  fits and several targets.
- [Core concepts](concepts.md): aleatoric and epistemic uncertainty, proper
  scores, calibration.
