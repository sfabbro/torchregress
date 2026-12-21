"""Docs pages whose code runs top to bottom, including tabbed blocks.

The torchregress block of each tab group runs; blocks for other libraries run
when their package is importable and are only compiled otherwise. This covers
the home page, the Quick start, the Cookbook (``docs/cookbook.md``) and the
composition recipes (``docs/guide/compose.md``).
"""

from __future__ import annotations

import importlib.util
import re
import textwrap
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg", force=True)

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ("index.md", "getting-started/quickstart.md", "cookbook.md", "guide/compose.md")
# A tab label maps to the package its blocks need; unlisted labels need nothing extra.
TAB_PACKAGES = {
    "scikit-learn": "sklearn",
    "MAPIE": "mapie",
    "torchmetrics": "torchmetrics",
    "FITS": "torchfits",
    "Parquet": "pyarrow",
}
_BLOCK = re.compile(
    r"^(?P<indent>[ ]*)```python\n(?P<code>.*?)^(?P=indent)```", re.DOTALL | re.MULTILINE
)
_TAB = re.compile(r'^===\s+"(?P<label>[^"]+)"', re.MULTILINE)


def blocks(text: str) -> list[tuple[str | None, str]]:
    """(tab label or None, code) for every python block, in page order."""
    tabs = [(m.start(), m.group("label")) for m in _TAB.finditer(text)]
    out = []
    for m in _BLOCK.finditer(text):
        label = None
        if m.group("indent"):
            before = [lab for pos, lab in tabs if pos < m.start()]
            label = before[-1] if before else None
        code = textwrap.dedent(m.group("code")) if m.group("indent") else m.group("code")
        out.append((label, code))
    return out


@pytest.mark.parametrize("page", PAGES)
def test_docs_recipes_run(page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    found = blocks((DOCS / page).read_text())
    assert found, f"{page} has no python blocks"
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "__docs_recipe__"}
    try:
        for index, (label, code) in enumerate(found):
            compiled = compile(code, f"{page}:block{index}[{label or 'plain'}]", "exec")
            package = TAB_PACKAGES.get(label or "")
            if package and importlib.util.find_spec(package) is None:
                continue  # compiled above; the package is not installed here
            exec(compiled, namespace)
    finally:
        plt.close("all")
