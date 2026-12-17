"""Run every example-gallery page and check the gallery index is current."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "render_gallery", ROOT / "tools" / "render_gallery.py"
)
assert _spec is not None and _spec.loader is not None
gallery = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gallery)


def test_order_lists_every_page() -> None:
    pages = sorted(p.stem for p in gallery.PAGES.glob("*.md") if p.stem != "index")
    assert sorted(gallery.ORDER) == pages


def test_every_page_has_a_figure_and_a_card() -> None:
    index = (gallery.PAGES / "index.md").read_text()
    for slug in gallery.ORDER:
        assert (gallery.FIGURES / f"{slug}.png").is_file(), f"run tools/render_gallery.py {slug}"
        assert f"]({slug}.md)" in index, "run tools/render_gallery.py to refresh the index"


@pytest.mark.parametrize("slug", gallery.ORDER)
def test_gallery_page_runs(slug: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    try:
        gallery.run_page(gallery.page_path(slug))
    finally:
        plt.close("all")
