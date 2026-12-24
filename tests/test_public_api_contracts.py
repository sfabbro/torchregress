"""The package root loads its names on first use, and the public API is the one written down."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import torchregress as tr


def test_import_loads_no_subpackage() -> None:
    code = (
        "import sys, torchregress; print([m for m in sys.modules if m.startswith('torchregress.')])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_every_exported_name_resolves() -> None:
    for package in tr._SUBPACKAGES:
        module = getattr(tr, package)
        assert module is importlib.import_module(f"torchregress.{package}")
        assert len(set(module.__all__)) == len(module.__all__), package
        for name in module.__all__:
            assert hasattr(module, name), f"{package}.{name}"


def test_top_level_names_resolve_to_their_subpackage() -> None:
    for name, package in tr._TOP_LEVEL.items():
        assert getattr(tr, name) is getattr(getattr(tr, package), name), name


def test_the_public_api_is_the_snapshot() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "public_api.py"
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert not done.stdout, (
        "names, arguments or defaults have changed. If that is meant, run "
        "`pixi run python scripts/public_api.py --write` and add a line to CHANGELOG.md\n"
        + done.stdout
    )
