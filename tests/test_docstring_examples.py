"""Docstring examples of the stable front-door modules run as written."""

from __future__ import annotations

import doctest
import importlib

import pytest

MODULES = (
    "torchregress.conformal",
    "torchregress.conformal.predictors",
    "torchregress.calibration.posthoc",
)


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0, f"{name} has no docstring examples"
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"
