"""Regression tests for audit batch 5 (PRD-*, UTL-*) of the 0.3.0 release prep.

Each test reproduces one audit finding and pins the fixed behaviour. References come from
closed forms or :mod:`scipy`.  PRD-001 and PRD-002 found in the 0.3 quantile-to-grid helper now pin
:class:`~torchregress.distributions.QuantileDistribution`, which replaced it in 0.7.
"""

from __future__ import annotations

import importlib
import math
import pathlib
import re

import numpy as np
import pytest
import torch
from scipy import special, stats

from torchregress.distributions import QuantileDistribution
from torchregress.utils import (
    BoxCoxTransform,
    BSplineDensityBasis,
    YeoJohnsonTransform,
)
from torchregress.utils.distributions import normal_cdf
from torchregress.utils.gaussian_output import (
    parse_heteroscedastic_output,
    split_mean_log_variance,
)
from torchregress.utils.ordinal import labels_to_levels
from torchregress.utils.tensor_ops import calculate_gaussian_nll
from torchregress.utils.validation import (
    validate_positive,
    validate_quantile,
    validate_range,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------- PRD-001
# PRD-001: the quantile-to-density conversion did not preserve the CDF at the quantile
# knots. QuantileDistribution (which replaced it) puts each level exactly on its knot.


def test_PRD_001_cdf_preserved_at_knots_asymmetric_levels():
    levels = torch.tensor([0.05, 0.5, 0.75], dtype=torch.float64)
    q = torch.tensor([[stats.norm.ppf(float(t)) for t in levels]], dtype=torch.float64)
    d = QuantileDistribution(levels, q)
    torch.testing.assert_close(d.cdf(q[0]), levels.expand(1, 3)[0], atol=1e-12, rtol=0)


def test_PRD_001_tail_mass_beyond_outer_knots():
    # tau_0 and 1 - tau_K sit beyond the outer quantiles (no truncation).
    levels = torch.tensor([0.05, 0.5, 0.75], dtype=torch.float64)
    q = torch.tensor([[stats.norm.ppf(float(t)) for t in levels]], dtype=torch.float64)
    d = QuantileDistribution(levels, q)
    assert float(d.cdf(q[0, :1])) == pytest.approx(0.05, abs=1e-12)
    assert float(d.cdf(q[0, -1:])) == pytest.approx(0.75, abs=1e-12)
    assert float(d.cdf(torch.tensor([50.0], dtype=torch.float64))) == 1.0
    assert float(d.cdf(torch.tensor([-50.0], dtype=torch.float64))) == 0.0
    assert "truncated" not in (QuantileDistribution.__doc__ or "")


def test_PRD_001_density_matches_piecewise_uniform_value():
    # Linear-interpolated quantile function -> density (tau_{k+1}-tau_k)/(q_{k+1}-q_k).
    levels = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
    q = torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64)
    d = QuantileDistribution(levels, q)
    x = torch.linspace(0.1, 1.9, 19, dtype=torch.float64)[:, None]
    torch.testing.assert_close(d.log_prob(x).exp(), torch.full_like(x, 0.4))


# ---------------------------------------------------------------------- PRD-002
# PRD-002: crossing quantiles were repaired with cummax instead of the monotone
# rearrangement. QuantileDistribution sorts them, which is the rearrangement.


def test_PRD_002_crossing_quantiles_equal_sorted_quantiles():
    levels = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=torch.float64)
    crossed = torch.tensor([[0.0, 1.0, 3.0, 2.0, 4.0]], dtype=torch.float64)
    rearranged = torch.sort(crossed, dim=1).values
    x = torch.linspace(-1.0, 5.0, 61, dtype=torch.float64)[:, None]
    d1, d2 = QuantileDistribution(levels, crossed), QuantileDistribution(levels, rearranged)
    torch.testing.assert_close(d1.cdf(x), d2.cdf(x))
    torch.testing.assert_close(d1.log_prob(x), d2.log_prob(x))


# ---------------------------------------------------------------------- UTL-001
# UTL-001: masked_mean / masked_sum / masked_reduction propagate NaN from masked-out entries.


def _masked_data():
    x = torch.tensor([1.0, float("nan"), 3.0, float("inf")], dtype=torch.float64)
    m = torch.tensor([True, False, True, False])
    return x, m


# ---------------------------------------------------------------------- UTL-002
# UTL-002: labels_to_levels hard-codes float32 (ignore float64 inputs /


def test_UTL_002_labels_to_levels_follows_default_dtype():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        lv = labels_to_levels(torch.tensor([0, 2, 1]), 3)
    finally:
        torch.set_default_dtype(old)
    assert lv.dtype == torch.float64


# ---------------------------------------------------------------------- UTL-003
# UTL-003: calculate_gaussian_nll accepts var with dim == residuals.dim() - 1


def _ref(r, v):
    r = r.numpy()
    v = v.numpy()
    return np.array(
        [-stats.norm.logpdf(r[i], 0.0, math.sqrt(v[i])).sum() for i in range(r.shape[0])]
    )


def test_UTL_003_per_sample_variance_B_ne_D():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(5, 2, generator=g, dtype=torch.float64)
    v = torch.rand(5, generator=g, dtype=torch.float64) + 0.5
    out = calculate_gaussian_nll(r, v, eps=0.0)
    np.testing.assert_allclose(out.numpy(), _ref(r, v), rtol=1e-10)


def test_UTL_003_per_sample_variance_B_eq_D_silently_wrong():
    r = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], dtype=torch.float64)
    v = torch.tensor([1.0, 4.0, 9.0], dtype=torch.float64)
    out = calculate_gaussian_nll(r, v, eps=0.0)
    np.testing.assert_allclose(out.numpy(), _ref(r, v), rtol=1e-10)


# ---------------------------------------------------------------------- UTL-004
# UTL-004: parse_heteroscedastic_output splits any ndim >= 2 tensor along dim 1


def test_UTL_004_3d_output_split_on_last_dim():
    y = torch.arange(4 * 2 * 6, dtype=torch.float64).reshape(4, 2, 6)
    mean, log_var = parse_heteroscedastic_output(y)
    ref_mean, ref_lv = split_mean_log_variance(y)
    assert mean.shape == (4, 2, 3)
    torch.testing.assert_close(mean, ref_mean)
    torch.testing.assert_close(log_var, ref_lv)


# ---------------------------------------------------------------------- UTL-005
# UTL-005: BoxCoxTransform / YeoJohnsonTransform use (x**lam - 1) / lam and


X_POS = np.array([0.05, 0.5, 2.0, 5.0, 50.0])


def test_UTL_005_boxcox_forward_float32_small_lambda():
    lam = 1e-6
    out = BoxCoxTransform(lam=lam, eps=0.0)(torch.tensor(X_POS, dtype=torch.float32))
    np.testing.assert_allclose(out.numpy(), special.boxcox(X_POS, lam), rtol=1e-4)


def test_UTL_005_boxcox_inverse_float32_small_lambda():
    lam = 1e-6
    y = special.boxcox(X_POS, lam)
    out = BoxCoxTransform(lam=lam, eps=0.0).inverse(torch.tensor(y, dtype=torch.float32))
    np.testing.assert_allclose(out.numpy(), X_POS, rtol=1e-4)


def test_UTL_005_yeojohnson_forward_float32_small_lambda():
    lam = 1e-6
    x = np.concatenate([X_POS, -X_POS])
    out = YeoJohnsonTransform(lam=lam)(torch.tensor(x, dtype=torch.float32))
    np.testing.assert_allclose(out.numpy(), stats.yeojohnson(x, lmbda=lam), rtol=1e-4)


# ---------------------------------------------------------------------- UTL-006
# UTL-006: normal_cdf = 0.5 * (1 + erf(z / sqrt 2)) loses all relative precision in


def test_UTL_006_normal_cdf_lower_tail_float64():
    z = np.array([-6.0, -8.0, -10.0, -20.0, -30.0])
    out = normal_cdf(torch.tensor(z, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(out, stats.norm.cdf(z), rtol=1e-10)


def test_UTL_006_normal_cdf_lower_tail_float32():
    z = np.array([-4.0, -5.0, -6.0, -8.0])
    out = normal_cdf(torch.tensor(z, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(out, stats.norm.cdf(z), rtol=1e-4)


# ---------------------------------------------------------------------- UTL-007
# UTL-007: validate_quantile / validate_positive / validate_range accept NaN


@pytest.mark.parametrize(
    "call",
    [
        lambda: validate_quantile(math.nan),
        lambda: validate_quantile(torch.tensor([0.1, math.nan, 0.9])),
        lambda: validate_positive(math.nan, "scale"),
        lambda: validate_positive(torch.tensor([1.0, math.nan]), "scale"),
        lambda: validate_range(math.nan, 0.0, 1.0, "alpha"),
        lambda: validate_range(torch.tensor([0.5, math.nan]), 0.0, 1.0, "alpha"),
    ],
)
def test_UTL_007_validators_reject_nan(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------- UTL-008
# UTL-008: BSplineDensityBasis.bin_integrals always returns the *cached* float64 CPU


def test_UTL_008_bin_integrals_follow_edges_dtype():
    basis = BSplineDensityBasis.from_uniform(0.0, 3.0, n_intervals=6)
    edges = torch.linspace(0.0, 3.0, 7, dtype=torch.float32)
    coeffs = torch.softmax(torch.randn(4, basis.n_basis), dim=-1)  # float32, as from a head
    T = basis.bin_integrals(edges)
    assert T.dtype == edges.dtype
    masses = coeffs @ T.T  # documented usage (docs/losses/density_basis.md)
    torch.testing.assert_close(masses.sum(-1), torch.ones(4), rtol=1e-5, atol=1e-5)


def test_UTL_008_bin_integrals_cache_not_aliased():
    basis = BSplineDensityBasis.from_uniform(0.0, 3.0, n_intervals=6)
    edges = [0.0, 1.0, 2.0, 3.0]
    T = basis.bin_integrals(edges)
    T.mul_(2.0)  # caller-side in-place op, e.g. scaling to counts
    T2 = basis.bin_integrals(edges)
    torch.testing.assert_close(T2.sum(0), torch.ones(basis.n_basis, dtype=T2.dtype))


# ---------------------------------------------------------------------- UTL-009
# UTL-009: public names missing from docs/api/ and documented names that do not exist.
# docs/api is generated by scripts/gen_api_pages.py from each package's ``__all__``; these
# helpers live outside ``__all__`` and are listed by hand on utils.md.


DOCS = REPO_ROOT / "docs" / "api"
TEXT = "\n".join(p.read_text() for p in DOCS.glob("*.md"))
TARGETS = re.findall(r"^::: (torchregress[\w.]*)", TEXT, re.M)

PUBLIC = {
    "torchregress.utils.tensor_ops": ["float_dtype"],
}


def test_UTL_009_public_names_documented():
    undocumented = [
        f"{mod}.{n}"
        for mod, names in PUBLIC.items()
        for n in names
        if hasattr(importlib.import_module(mod), n) and f"{mod}.{n}" not in TARGETS
    ]
    assert undocumented == [], undocumented


def _resolves(path: str) -> bool:
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            if not hasattr(obj, attr):
                return False
            obj = getattr(obj, attr)
        return True
    return False


def test_UTL_009_no_phantom_symbols_in_api_pages():
    assert TARGETS
    phantoms = sorted(t for t in TARGETS if not _resolves(t))
    assert phantoms == [], phantoms


# ---------------------------------------------------------------------- extra coverage


def test_UTL_008_bin_integrals_explicit_dtype_and_device_for_sequences():
    basis = BSplineDensityBasis.from_uniform(0.0, 3.0, n_intervals=6)
    assert basis.bin_integrals([0.0, 1.5, 3.0]).dtype == torch.float64
    T32 = basis.bin_integrals([0.0, 1.5, 3.0], dtype=torch.float32, device="cpu")
    assert T32.dtype == torch.float32 and T32.device.type == "cpu"
    torch.testing.assert_close(T32.sum(0), torch.ones(basis.n_basis), rtol=1e-6, atol=1e-6)
