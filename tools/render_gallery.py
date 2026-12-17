"""Render the example gallery: run each example page, save its figure, write the index.

Every page in ``docs/examples/`` (other than ``index.md``) holds one ``python``
block that builds a matplotlib figure named ``fig``. This script runs each block
with the docs plot style, saves the figure to ``docs/assets/gallery/<page>.png``
and writes ``docs/examples/index.md`` as a grid of thumbnails in the order of
``ORDER``::

    pixi run python tools/render_gallery.py            # all pages
    pixi run python tools/render_gallery.py censored-targets

The figures are committed; rerun after changing a page's code.
``tests/test_docs_gallery.py`` runs the same blocks without saving.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "docs" / "examples"
FIGURES = ROOT / "docs" / "assets" / "gallery"

ORDER = [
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

Longer scripts, including method comparisons with JSON summaries, are in the
[`examples/` folder](https://github.com/astroai/torchregress/tree/main/examples)
of the repository.

<!-- generated below: tools/render_gallery.py -->
"""


def page_path(slug: str) -> Path:
    return PAGES / f"{slug}.md"


def page_code(path: Path) -> str:
    """The page's single ``python`` block."""
    blocks = re.findall(r"^```python\n(.*?)^```", path.read_text(), flags=re.S | re.M)
    if len(blocks) != 1:
        raise ValueError(f"{path.name}: expected one python block, found {len(blocks)}")
    return blocks[0]


def page_summary(path: Path) -> tuple[str, str, str]:
    """Icon, title and the one-sentence problem statement of a page."""
    text = path.read_text()
    icon = re.search(r"^icon: (\S+)$", text, flags=re.M)
    title = re.search(r"^# (.+)$", text, flags=re.M)
    if icon is None or title is None:
        raise ValueError(f"{path.name}: needs an icon in the front matter and a # title")
    after = text[title.end() :].strip().split("\n\n", 1)[0]
    return icon.group(1), title.group(1), " ".join(after.split())


def run_page(path: Path) -> plt.Figure:
    """Execute a page's code and return its ``fig``."""
    with plt.rc_context(STYLE):
        namespace: dict[str, object] = {"__name__": "__gallery__"}
        exec(compile(page_code(path), str(path), "exec"), namespace)
        fig = namespace.get("fig")
        if not isinstance(fig, plt.Figure):
            raise ValueError(f"{path.name}: the code must leave a matplotlib figure in `fig`")
        fig.tight_layout()
    return fig


def write_index() -> None:
    cards = []
    for slug in ORDER:
        icon, title, problem = page_summary(page_path(slug))
        emoji = ":" + icon.replace("/", "-") + ":"
        cards.append(
            f"-   [![{title}](../assets/gallery/{slug}.png)]({slug}.md)\n\n"
            f"    {emoji} **[{title}]({slug}.md)**\n\n"
            f"    {problem}\n"
        )
    body = '<div class="grid cards tr-gallery" markdown>\n\n' + "\n".join(cards) + "\n</div>\n"
    (PAGES / "index.md").write_text(INDEX_HEAD + "\n" + body)


def main(slugs: list[str]) -> None:
    extra = sorted(p.stem for p in PAGES.glob("*.md") if p.stem != "index" and p.stem not in ORDER)
    if extra:
        raise SystemExit(f"pages missing from ORDER: {extra}")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for slug in slugs or ORDER:
        start = time.perf_counter()
        fig = run_page(page_path(slug))
        fig.savefig(FIGURES / f"{slug}.png", dpi=110, metadata={"Software": None})
        plt.close("all")
        print(f"{slug}: {time.perf_counter() - start:.1f} s")
    write_index()
    print("wrote docs/examples/index.md")


if __name__ == "__main__":
    main(sys.argv[1:])
