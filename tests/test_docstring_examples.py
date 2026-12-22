"""Every docstring example runs, and every export has one."""

from __future__ import annotations

import doctest
import importlib
import inspect
import pkgutil

import pytest

import torchregress

MODULES = sorted(m.name for m in pkgutil.walk_packages(torchregress.__path__, "torchregress."))
PACKAGES = [p for p in torchregress._SUBPACKAGES if p != "experimental"]


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    result = doctest.testmod(importlib.import_module(name), optionflags=doctest.ELLIPSIS)
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"


@pytest.mark.parametrize("package", PACKAGES)
def test_every_export_has_an_example(package: str) -> None:
    module = importlib.import_module(f"torchregress.{package}")
    exports = {name: getattr(module, name) for name in module.__all__}
    missing = [
        name
        for name, obj in exports.items()
        if not inspect.ismodule(obj) and ">>>" not in (inspect.getdoc(obj) or "")
    ]
    assert missing == [], f"exports without a docstring example: {missing}"
