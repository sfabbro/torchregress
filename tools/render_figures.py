"""Run the code of the docs pages and save the figures that they show.

The ``python`` blocks of a page run from top to bottom in one namespace. A block followed by an
image, before the next block, must leave that image's matplotlib figure in ``fig``::

    pixi run python tools/render_figures.py                    # every page with figures
    pixi run python tools/render_figures.py examples/split-conformal methods/visualization

The figures and the gallery index (``docs/examples/index.md``) are committed: rerun after
changing a plot or the code of a page. ``tests/test_docs_code.py`` runs the same blocks.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import textwrap
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"

GALLERY = [
    "gaussian-head",
    "split-conformal",
    "conformalized-quantiles",
    "pit-diagnostics",
    "recalibration",
    "deep-ensemble",
    "compare-models",
    "robust-losses",
    "mixture-density",
    "censored-targets",
    "joint-targets",
    "covariate-shift",
    "selective-prediction",
    "prediction-powered-mean",
    "causal-effect",
]
PAGES = [*(f"examples/{s}" for s in GALLERY), "methods/visualization", "guide/joint-regression"]

# The package that the blocks of a tab need; other tabs need nothing extra.
TAB_PACKAGES = {
    "scikit-learn": "sklearn",
    "MAPIE": "mapie",
    "torchmetrics": "torchmetrics",
    "FITS": "torchfits",
    "Parquet": "pyarrow",
}

STYLE = {
    "figure.dpi": 100,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(
        color=["#0f9d8f", "#14345c", "#e07a2e", "#7c5cbf", "#c2410c"]
    ),
    "svg.hashsalt": "torchregress",
}

INDEX_HEAD = """---
icon: lucide/images
---

# Examples

Fifteen short examples, each on real data where the method allows: the problem in
one sentence, the code, the figure it draws and what to look at. Every block runs
as it is in a few seconds on a laptop CPU (the docs tests run them all). Open
one, copy the code, change the data.

<!-- generated below: tools/render_figures.py -->
"""

_ITEM = re.compile(
    r'^=== +"(?P<tab>[^"]+)"'
    r"|^(?P<indent> *)```python\n(?P<code>.*?)^(?P=indent)```"
    r"|^!\[[^\]]*\]\((?P<image>[^)]+)\)",
    re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True)
class Block:
    """A ``python`` block of a page."""

    code: str
    tab: Optional[str] = None  # label of the tab that holds it
    figure: Optional[Path] = None  # the image that it draws


def blocks(page: Path) -> list[Block]:
    """The ``python`` blocks of a page, in order."""
    out: list[Block] = []
    tab = None
    for m in _ITEM.finditer(page.read_text()):
        if m["tab"]:
            tab = m["tab"]
        elif m["code"] is not None:
            out.append(Block(textwrap.dedent(m["code"]), tab if m["indent"] else None))
        elif out and out[-1].figure is None:
            out[-1] = replace(out[-1], figure=(page.parent / m["image"]).resolve())
    return out


def run(page: Path) -> Iterator[tuple[Path, plt.Figure]]:
    """Run a page's blocks; yield the path and the figure of each image that they draw."""
    namespace: dict[str, object] = {"__name__": "__docs__"}
    with plt.rc_context(STYLE):
        for i, block in enumerate(blocks(page)):
            code = compile(block.code, f"{page.name}:block{i}", "exec")
            package = TAB_PACKAGES.get(block.tab or "")
            if package and importlib.util.find_spec(package) is None:
                continue
            before = namespace.get("fig")
            exec(code, namespace)
            if block.figure is not None:
                fig = namespace.get("fig")
                if not isinstance(fig, plt.Figure) or fig is before:
                    raise ValueError(f"{page.name}: block {i} must leave a new figure in `fig`")
                yield block.figure, fig


def write_index() -> None:
    """Write ``docs/examples/index.md``, a grid of thumbnails in the order of ``GALLERY``."""
    cards = []
    for slug in GALLERY:
        text = (DOCS / "examples" / f"{slug}.md").read_text()
        icon = re.search(r"^icon: (\S+)$", text, flags=re.M)
        title = re.search(r"^# (.+)$", text, flags=re.M)
        if icon is None or title is None:
            raise ValueError(f"{slug}.md needs an icon in the front matter and a # title")
        problem = " ".join(text[title.end() :].strip().split("\n\n", 1)[0].split())
        cards.append(
            f"-   [![{title[1]}](../assets/gallery/{slug}.png)]({slug}.md)\n\n"
            f"    :{icon[1].replace('/', '-')}: **[{title[1]}]({slug}.md)**\n\n"
            f"    {problem}\n"
        )
    body = '<div class="grid cards tr-gallery" markdown>\n\n' + "\n".join(cards) + "\n</div>\n"
    (DOCS / "examples" / "index.md").write_text(INDEX_HEAD + "\n" + body)


def main(pages: list[str]) -> None:
    for name in pages or PAGES:
        start = time.perf_counter()
        for path, fig in run(DOCS / f"{name}.md"):
            path.parent.mkdir(parents=True, exist_ok=True)
            # Fixed metadata keeps the bytes reproducible.
            fig.savefig(path, dpi=110, bbox_inches="tight", metadata={"Software": None})
            print(f"  {path.relative_to(DOCS)}")
        plt.close("all")
        print(f"{name}: {time.perf_counter() - start:.1f} s")
    write_index()


if __name__ == "__main__":
    main(sys.argv[1:])
