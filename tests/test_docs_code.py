"""The code of the README and of the docs pages runs as written, top to bottom."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest
from tools import render_figures as figures

matplotlib.use("Agg", force=True)

PAGES = (
    "index",
    "cookbook",
    "getting-started/quickstart",
    "guide/compose",
    "guide/multi-target-regression",
    "losses/noise_aware_density",
    "methods/constraints",
    "metrics/index",
    "metrics/point",
    "metrics/interval",
    "metrics/distribution",
    "metrics/calibration",
    "metrics/uncertainty",
    *figures.PAGES,
)


@pytest.mark.parametrize("name", ["../README", *PAGES])
def test_page_runs(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    page = (figures.DOCS / f"{name}.md").resolve()
    assert figures.blocks(page), f"{name} has no python blocks"
    monkeypatch.chdir(tmp_path)  # a block that writes a file writes it here
    try:
        for path, _ in figures.run(page):
            assert path.is_file(), f"run tools/render_figures.py {name}"
    finally:
        plt.close("all")


def test_gallery_lists_every_example() -> None:
    folder = figures.DOCS / "examples"
    assert sorted(figures.GALLERY) == sorted(
        p.stem for p in folder.glob("*.md") if p.stem != "index"
    )
    index = (folder / "index.md").read_text()
    assert all(f"]({slug}.md)" in index for slug in figures.GALLERY), "run tools/render_figures.py"
