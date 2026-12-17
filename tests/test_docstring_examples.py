"""Docstring examples of the stable front-door modules run as written."""

from __future__ import annotations

import doctest
import importlib

import pytest

# Packages whose every export carries a runnable example. ``losses`` and ``metrics``
# join once their 0.6 signatures land.
FULLY_EXAMPLED = (
    "algorithms",
    "calibration",
    "causal",
    "comparison",
    "conformal",
    "constraints",
    "distributions",
    "ensemble",
    "estimators",
    "inference",
    "joint",
    "losses",
    "metrics",
    "models",
    "prediction",
    "test_time",
    "utils",
    "viz",
)


def _exports(package: str) -> list[tuple[str, object]]:
    import inspect

    mod = importlib.import_module(f"torchregress.{package}")
    return [
        (name, inspect.unwrap(getattr(mod, name)))
        for name in mod.__all__
        if not inspect.ismodule(getattr(mod, name))
    ]


_LISTED = (
    "torchregress.conformal",
    "torchregress.conformal.predictors",
    "torchregress.calibration.posthoc",
    # Multi-target (joint) regression.
    "torchregress.joint.adapters",
    "torchregress.joint.calibration",
    "torchregress.joint.dependence",
    "torchregress.joint.diagnostics",
    "torchregress.joint.estimator",
    "torchregress.joint.marginals",
    "torchregress.joint.predictive",
    "torchregress.joint.regions",
    "torchregress.losses.gaussian",
    "torchregress.losses.known_covariance",
    "torchregress.losses.mdn",
    "torchregress.losses.noise_aware_density",
    "torchregress.losses.sls",
    "torchregress.utils.gaussian_output",
    "torchregress.metrics.distribution",
    "torchregress.metrics.multivariate",
    "torchregress.metrics.ood",
    "torchregress.models.copula_spline",
    "torchregress.viz.joint",
    "torchregress.viz.results",
    # Constraints, causal, prediction, comparison, utils, calibration.
    "torchregress.constraints.heads",
    "torchregress.constraints.projections",
    "torchregress.causal.dr",
    "torchregress.causal.diagnostics",
    "torchregress.prediction",
    "torchregress.comparison",
    "torchregress.utils.bases",
    "torchregress.utils.augment",
    "torchregress.utils.ordinal",
    "torchregress.utils.propensity",
    "torchregress.utils.pytorch_compat",
    "torchregress.utils.semisupervised",
    "torchregress.utils.transform",
    "torchregress.calibration.semicp",
    "torchregress.calibration.metrics",
    "torchregress.calibration.shift",
    # Inference.
    "torchregress.inference.ppi",
    "torchregress.inference.orthogonal",
    "torchregress.inference.ppi_distribution",
    "torchregress.inference.ppi_ee",
    "torchregress.inference.ratio",
    "torchregress.inference.marginal_ratio",
    "torchregress.inference.wifi",
    "torchregress.inference.likelihood",
    "torchregress.inference.neyman",
    "torchregress.inference.waldo",
    # Algorithms.
    "torchregress.algorithms.irls_fit",
    "torchregress.algorithms.irls",
    "torchregress.algorithms.irls_batched",
    "torchregress.algorithms.normal_equations",
    "torchregress.algorithms.rc",
    "torchregress.algorithms.simex",
    "torchregress.algorithms.latentnn",
    "torchregress.algorithms.error_aware",
    "torchregress.algorithms.covariance_pseudo_labels",
    "torchregress.algorithms.tictac",
    "torchregress.algorithms.heteroscedastic_laplace",
    "torchregress.algorithms.adaptive_prior_vi",
    "torchregress.algorithms.forward_inversion",
    # Ensembles and models.
    "torchregress.ensemble.base",
    "torchregress.ensemble.layers",
    "torchregress.ensemble.models",
    "torchregress.ensemble.packed",
    "torchregress.ensemble.combiners",
    "torchregress.ensemble.laplace",
    "torchregress.ensemble.snapshot",
    "torchregress.ensemble.mc_dropout",
    "torchregress.models.ft_transformer",
    "torchregress.models.flow_matching",
    "torchregress.models.mcd",
    "torchregress.models.normalizing_flow_map",
    "torchregress.models.tabular_mlp",
    "torchregress.models.training",
    # Visualisation.
    "torchregress.viz.diagnostic",
    "torchregress.viz.monitoring",
    "torchregress.viz.utils",
    "torchregress.calibration.multisource",
    # Test-time adaptation.
    "torchregress.test_time.base",
    "torchregress.test_time.bayes",
    "torchregress.test_time.benchmark",
    "torchregress.test_time.cosa",
    "torchregress.test_time.dynamic",
    "torchregress.test_time.label_shift",
    "torchregress.test_time.ot_conformal",
    "torchregress.test_time.ot_conformal_predictive",
    "torchregress.test_time.selection",
    "torchregress.test_time.shift_weights",
    "torchregress.test_time.subspace",
)
# Plus every module that defines an export of a fully exampled package.
MODULES = tuple(
    sorted(set(_LISTED) | {obj.__module__ for pkg in FULLY_EXAMPLED for _, obj in _exports(pkg)})
)


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0, f"{name} has no docstring examples"
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"


@pytest.mark.parametrize("package", FULLY_EXAMPLED)
def test_every_export_has_a_tested_example(package: str) -> None:
    import inspect

    missing, untested = [], []
    for name, obj in _exports(package):
        if ">>>" not in (inspect.getdoc(obj) or ""):
            missing.append(name)
        elif getattr(obj, "__module__", None) not in MODULES:
            untested.append(f"{name} ({obj.__module__})")
    assert missing == [], f"exports without a docstring example: {missing}"
    assert untested == [], f"examples whose module is not in MODULES: {untested}"
