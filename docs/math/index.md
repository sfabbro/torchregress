---
icon: lucide/sigma
---

# Math

The definitions behind every loss, score and method, in one notation. Each
page gives the setup, the definition, the property that justifies it, the
conditions it needs and the paper it comes from. Equations carry numbers such
as (S3); the API entries and the unit tests that check a formula cite the same
number.

| Page | What it covers |
|:--|:--|
| [Likelihood losses](likelihood.md) | Negative log-likelihoods: Gaussian (diagonal, full, low-rank), Student-t, mixtures, flows, counts |
| [Scoring rules](scores.md) | Proper scores: log score, CRPS and its closed forms (also censored and truncated Gaussians), energy, variogram, Dawid-Sebastiani, interval score, PIT |
| [Quantiles and expectiles](quantiles.md) | Pinball and expectile losses, what they estimate |
| [Robust estimation](robust.md) | M-estimators, influence functions, IRLS |
| [Uncertainty](uncertainty.md) | Aleatoric and epistemic uncertainty, ensembles, Laplace, evidential |
| [Conformal prediction](conformal.md) | Exchangeability, the split conformal quantile, CQR, Mondrian, weighted conformal, jackknife+ |
| [Special targets](special.md) | Censored, ordinal, imbalanced and truncated targets, errors in the inputs and in the targets |

## Notation

| Symbol | Meaning |
|:--|:--|
| \(x \in \R^p\) | inputs (features) of one row |
| \(y \in \R^d\) | target of one row; \(d = 1\) unless stated |
| \((x_i, y_i)_{i=1}^n\) | training, calibration or test rows |
| \(F(\cdot \given x)\), \(f(\cdot \given x)\) | predictive CDF and density for the row with inputs \(x\) |
| \(\mu, \sigma^2\) | predictive mean and variance; \(\Sigma\) the covariance when \(d > 1\) |
| \(z = (y - \mu)/\sigma\) | standardised residual |
| \(r = y - \yhat\) | residual of a point prediction \(\yhat\) |
| \(q_\tau = F^{-1}(\tau)\) | predictive \(\tau\)-quantile, \(\tau \in (0, 1)\) |
| \(\alpha\) | miscoverage: a \(1 - \alpha\) interval should contain \(y\) with probability \(1 - \alpha\) |
| \(\Phi, \varphi\) | standard normal CDF and density |
| \(\1\{A\}\) | 1 if \(A\) holds, else 0 |
| \(S(F, y)\) | a scoring rule: the penalty for forecasting \(F\) when \(y\) happens; lower is better |
| \(m_i \in \{0, 1\}\), \(w_i \ge 0\) | mask (1 = observed) and weight of a row or entry |
| \(M\) | number of ensemble members; \(S\) number of samples |
| \(\theta\) | network parameters |

## Masks, weights and reductions

Every loss returns its per-element value \(\ell_i\) and reduces it the same
way. With mask \(m_i\) and weights \(w_i\) (both default to 1):

<a id="eq-reduction"></a>

$$
\text{mean} = \frac{\sum_i m_i\, w_i\, \ell_i}{\sum_i m_i\, w_i},
\qquad
\text{sum} = \sum_i m_i\, w_i\, \ell_i,
\qquad
\text{none} = (m_i\, w_i\, \ell_i)_i .
\tag{N1}
$$

A masked entry contributes exactly zero, even when \(\ell_i\) is not finite.
Masks and weights broadcast over the target dimension; for a loss with one
value per row and a \([n, d]\) mask, a row counts only when all its entries are
observed.

## Shapes

| Object | Shape |
|:--|:--|
| inputs | `[n, p]` |
| targets | `[n]` or `[n, d]` |
| packed Gaussian head | `[n, 2d]`: means then log-variances along the last dimension |
| quantile head | `[n, Q, d]` for \(Q\) levels |
| draws (`sample((S,))` of any distribution, joint predictives included) | `[S, n, d]`, draws first |
| interval bounds | two tensors shaped like the target |

## Conventions

- Logarithms are natural.
- Variances are predicted on the log scale and floored at `min_variance`
  before use.
- A score is negatively oriented: the smaller, the better.
- "Proper" means: if the truth is \(G\), forecasting \(G\) minimises the
  expected score. "Strictly proper" means only \(G\) does
  ([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437)).
