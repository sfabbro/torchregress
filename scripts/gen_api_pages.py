"""Generate the API reference pages in ``docs/api/`` from the package ``__all__`` lists.

Every public object gets one mkdocstrings entry (``::: torchregress.<pkg>.<name>``),
grouped by the module that defines it, so signatures always come from the code.
The text above the ``<!-- generated below -->`` marker in an existing page is
hand-written and kept; everything below it is rewritten.

    pixi run python scripts/gen_api_pages.py          # write pages
    pixi run python scripts/gen_api_pages.py --check  # fail if a page is stale

``tests/test_docs_api_reference.py`` runs ``--check``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "api"
MARKER = "<!-- generated below: scripts/gen_api_pages.py -->"


@dataclass
class Page:
    slug: str
    title: str
    package: str
    icon: str
    blurb: str
    # Defining modules (suffix after "torchregress.") shown on this page, in order.
    # Empty: every module the package exports from, in first-seen order.
    modules: list[str] = field(default_factory=list)


LOSS_DIST = [
    "losses.base",
    "losses.loss_registry",
    "losses.gaussian",
    "utils.gaussian_output",
    "losses.beta_nll",
    "losses.faithful_gaussian",
    "losses.student_t",
    "losses.families",
    "losses.mdn",
    "losses.student_t_mixture",
    "losses.nflows",
    "losses.cdf",
    "losses.wasserstein1d",
    "losses.evidential",
    "losses.sls",
    "losses.nre",
    "losses.contrastive",
    "losses.gaussian_wasserstein",
    "losses.known_covariance",
    "losses.linear_nuisance",
    "losses.multisource",
    "losses.multisource_robust",
    "losses.forward_quadrature",
]
LOSS_POINT = [
    "losses.robust",
    "losses.quantile",
    "losses.expectile",
    "losses.ssim",
    "losses.transforms",
    "losses.conformal_loss",
]
LOSS_TARGETS = [
    "losses.censored",
    "losses.ordinal",
    "losses.poisson",
    "losses.tweedie",
    "losses.poisson_gaussian",
]
LOSS_DATA = [
    "losses.imbalanced",
    "losses.balanced_mse",
    "losses.balanced_mse_bmc",
    "losses.rank_sim",
    "losses.prime",
    "losses.noise_aware_density",
    "losses.uncertain_gt",
    "losses.eiv",
    "losses.split_eiv",
]

PAGES = [
    Page(
        "losses-distributional",
        "Losses: distributional",
        "losses",
        "lucide/waves",
        "Negative log-likelihoods and proper scores for predictive distributions.",
        LOSS_DIST,
    ),
    Page(
        "losses-point",
        "Losses: point, robust, quantile",
        "losses",
        "lucide/crosshair",
        "Point, outlier-resistant, quantile and expectile losses.",
        LOSS_POINT,
    ),
    Page(
        "losses-targets",
        "Losses: special targets",
        "losses",
        "lucide/shapes",
        "Censored, ordinal and count targets.",
        LOSS_TARGETS,
    ),
    Page(
        "losses-data",
        "Losses: data problems",
        "losses",
        "lucide/triangle-alert",
        "Imbalanced targets, noisy or uncertain labels, input measurement error.",
        LOSS_DATA,
    ),
    Page(
        "distributions",
        "Distributions",
        "distributions",
        "lucide/chart-area",
        "Predictive distributions that losses and metrics accept (draws, quantiles, "
        "histograms, flexible-shape families), operators that compose them, their "
        "prediction intervals, and tables that store them.",
        [
            "distributions.families",
            "distributions.empirical",
            "distributions.student_t_mixture",
            "distributions.operators",
            "distributions.intervals",
            "distributions.pytree",
            "distributions.table",
            "distributions.crps",
        ],
    ),
    Page(
        "metrics",
        "Metrics",
        "metrics",
        "lucide/ruler",
        "Point, interval, distributional, calibration, ensemble and OOD scores.",
    ),
    Page(
        "conformal",
        "Conformal",
        "conformal",
        "lucide/brackets",
        "Split, CQR, Mondrian, jackknife+ and other conformal predictors.",
    ),
    Page(
        "joint",
        "Joint (several targets)",
        "joint",
        "lucide/scatter-chart",
        "Joint predictive distributions over several targets, regions and diagnostics.",
    ),
    Page(
        "ensemble",
        "Ensembles and Bayesian",
        "ensemble",
        "lucide/layers",
        "Deep ensembles, MC dropout, SWAG, Laplace, BNN, combiners and stacking weights.",
    ),
    Page(
        "calibration",
        "Calibration",
        "calibration",
        "lucide/gauge",
        "Post-hoc recalibration and shift calibration.",
    ),
    Page(
        "inference",
        "Inference",
        "inference",
        "lucide/sigma",
        "Prediction-powered inference, estimating equations, likelihood and Neyman sets.",
    ),
    Page(
        "algorithms",
        "Algorithms",
        "algorithms",
        "lucide/cog",
        "IRLS, measurement-error correction, Bayesian heads and robust optimisation.",
    ),
    Page(
        "test_time",
        "Test-time adaptation",
        "test_time",
        "lucide/radar",
        "Adapting a trained model to shifted test data.",
    ),
    Page(
        "models",
        "Models",
        "models",
        "lucide/network",
        "Tabular MLP, FT-Transformer, flows and flow matching.",
    ),
    Page(
        "estimators",
        "Estimators",
        "estimators",
        "lucide/box",
        "sklearn-style wrappers that return intervals.",
    ),
    Page(
        "constraints",
        "Constraints",
        "constraints",
        "lucide/lock",
        "Output heads and projections that respect bounds, sums and monotonicity.",
    ),
    Page(
        "causal",
        "Causal",
        "causal",
        "lucide/git-fork",
        "Doubly robust effect estimates and overlap diagnostics.",
    ),
    Page(
        "prediction",
        "Prediction containers",
        "prediction",
        "lucide/package",
        "Containers that carry predictions between losses, metrics and plots.",
    ),
    Page(
        "viz",
        "Visualisation",
        "viz",
        "lucide/chart-line",
        "Diagnostic plots: reliability, PIT, intervals, corner plots.",
    ),
    Page(
        "utils",
        "Utilities",
        "utils",
        "lucide/wrench",
        "Target transforms, bases, augmentation and propensity weights.",
    ),
    Page(
        "comparison",
        "Comparison helpers",
        "comparison",
        "lucide/scale",
        "Helpers used by the example scripts to compare methods.",
    ),
    Page(
        "experimental",
        "Experimental",
        "experimental",
        "lucide/flask-conical",
        "Research-track subpackages; their API may change in any release.",
    ),
]

# Section headings where the module docstring's first line is too long or too technical.
TITLES = {
    "losses.families": "Flexible-shape families",
    "losses.gaussian_wasserstein": "Gaussian 2-Wasserstein bound",
    "losses.multisource": "Multi-source Gaussian",
    "losses.multisource_robust": "Multi-source outlier mixtures",
    "losses.forward_quadrature": "Gaussian-latent forward likelihoods",
    "losses.known_covariance": "Known plus model covariance",
    "losses.linear_nuisance": "Linear nuisance marginalised",
    "losses.ssim": "Structural similarity (1-D)",
    "losses.noise_aware_density": "Noise-aware densities and binned CDF",
    "utils.gaussian_output": "Gaussian head outputs",
    "algorithms.covariance_pseudo_labels": "Covariance pseudo-labels",
    "algorithms.heteroscedastic_laplace": "Bayesian heteroscedastic last layer",
    "algorithms.adaptive_prior_vi": "Adaptive-prior variational inference",
    "algorithms.warmup_mc": "MSE warm-up for FunctionalEIV_MC",
    "metrics.representation": "Representation geometry",
    "test_time.ot_conformal": "Score-CDF matching conformal",
    "test_time.ot_conformal_predictive": "Weighted split conformal batches",
    "joint.adapters": "Adapters from the library's heads",
    "distributions.operators": "Operators: mixture, convolve, censor, truncate, marginal",
    "distributions.intervals": "Prediction intervals",
    "ensemble.stacking": "Stacking weights of a linear pool",
    "distributions.pytree": "Distributions as pytrees",
    "distributions.table": "Distributions as tables",
}

# Options for every entry; mkdocstrings' global options live in zensical.toml.
ENTRY_OPTIONS = "    options:\n      heading_level: 3\n"


@dataclass
class Entry:
    name: str
    module: str  # defining module, without the "torchregress." prefix
    kind: str


def _entries(package: str) -> list[Entry]:
    mod = importlib.import_module(f"torchregress.{package}")
    out: list[Entry] = []
    for name in getattr(mod, "__all__", []):
        obj = getattr(mod, name)
        if inspect.ismodule(obj):
            out.append(Entry(name, obj.__name__.removeprefix("torchregress."), "module"))
            continue
        where = getattr(obj, "__module__", None) or mod.__name__
        kind = "class" if inspect.isclass(obj) else "function" if callable(obj) else "attribute"
        out.append(Entry(name, where.removeprefix("torchregress."), kind))
    return out


def _title(module: str) -> str:
    if module in TITLES:
        return TITLES[module]
    doc = (importlib.import_module(f"torchregress.{module}").__doc__ or "").strip()
    first = doc.splitlines()[0].strip().rstrip(".").replace("**", "") if doc else ""
    if first and len(first) <= 60 and ":" not in first and "``" not in first:
        return first
    return module.rsplit(".", 1)[-1].replace("_", " ").capitalize()


def _blurb(module: str) -> str:
    doc = (importlib.import_module(f"torchregress.{module}").__doc__ or "").strip()
    return doc.split("\n\n", 1)[0].replace("\n", " ").strip() if doc else ""


def _page_body(page: Page, entries: list[Entry]) -> str:
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        groups.setdefault(e.module, []).append(e)
    order = page.modules or list(groups)
    lines = [MARKER, ""]
    for module in order:
        items = groups.get(module, [])
        if not items:
            continue
        if page.package == "experimental":
            for e in items:
                lines += [
                    f"## `{e.module}`",
                    "",
                    _blurb(e.module),
                    "",
                    f"::: torchregress.{e.module}",
                    "    options:",
                    "      heading_level: 3",
                    "      show_root_heading: false",
                    "      members: true",
                    "",
                ]
            continue
        lines += [f"## {_title(module)}", "", f"<small>`torchregress.{module}`</small>", ""]
        for e in items:
            lines += [f"::: torchregress.{page.package}.{e.name}", ENTRY_OPTIONS]
    return "\n".join(lines).rstrip() + "\n"


def _default_head(page: Page) -> str:
    return (
        f"---\nicon: {page.icon}\n---\n\n# {page.title}\n\n{page.blurb}\n\n"
        f"```python\nimport torchregress.{page.package}\n```\n\n"
    )


def _index(pages: list[Page], counts: dict[str, int]) -> str:
    head = (
        "---\nicon: lucide/book-open\n---\n\n# API reference\n\n"
        "One entry per public object: signature, what it computes, the arguments and an example. "
        "Signatures come from the code. The math behind each family is in the "
        "[Math](../math/index.md) section.\n\n"
        "```python\nimport torchregress as tr\n```\n\n"
    )
    import torchregress

    top = ", ".join(
        f"[`{name}`][torchregress.{package}.{name}]"
        for name, package in torchregress._TOP_LEVEL.items()
    )
    head += (
        "The top level holds the subpackages below and the names most workflows start "
        f"with, so `tr.fit_tabular` is `tr.models.fit_tabular`: {top}.\n\n"
    )
    cards = ['<div class="grid cards" markdown>', ""]
    for p in pages:
        icon = ":" + p.icon.replace("/", "-") + ":"
        cards += [
            f"-   {icon}{{ .lg .middle }} **[{p.title}]({p.slug}.md)**",
            "",
            "    ---",
            "",
            f"    {p.blurb} <small>{counts[p.slug]} names</small>",
            "",
        ]
    cards.append("</div>")
    return head + "\n".join(cards) + "\n"


def render() -> dict[Path, str]:
    sys.path.insert(0, str(ROOT / "src"))
    files: dict[Path, str] = {}
    counts: dict[str, int] = {}
    by_package: dict[str, list[Entry]] = {}
    claimed: dict[str, set[str]] = {}
    for p in PAGES:
        if p.modules:
            claimed.setdefault(p.package, set()).update(p.modules)
    for p in PAGES:
        entries = by_package.setdefault(p.package, _entries(p.package))
        if p.modules:
            chosen = [e for e in entries if e.module in p.modules]
        else:
            chosen = [e for e in entries if e.module not in claimed.get(p.package, set())]
        counts[p.slug] = len(chosen)
        path = API / f"{p.slug}.md"
        head = _default_head(p)
        if path.exists():
            text = path.read_text()
            if MARKER in text:
                head = text.split(MARKER, 1)[0]
        files[path] = head + _page_body(p, chosen)
    # Every exported name must land on exactly one page.
    for package, entries in by_package.items():
        mods = {e.module for e in entries}
        on_pages = set()
        for p in PAGES:
            if p.package == package:
                on_pages |= set(p.modules) if p.modules else (mods - claimed.get(package, set()))
        missing = mods - on_pages
        if missing:
            raise SystemExit(f"{package}: modules not on any API page: {sorted(missing)}")
    files[API / "index.md"] = _index(PAGES, counts)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if any page is out of date")
    args = parser.parse_args()
    files = render()
    stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}")
        return 1 if stale else 0
    API.mkdir(parents=True, exist_ok=True)
    for p in stale:
        p.write_text(files[p])
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
