"""Distributions as pytrees: flatten, rebuild, index, stack, vmap and export.

Every registered class is built with batch shape ``[N]`` and must survive a
round trip, row indexing, stacking, ``vmap`` in both directions and a JSON
round trip of its tree structure; a subset also goes through ``torch.export``.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from torch.func import functional_call, stack_module_state, vmap

from tests.distributions._cases import CASES, N
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    tree_map,
)
from torchregress.distributions.pytree import _draw

# torch says this of every first draw of a Wishart
pytestmark = pytest.mark.filterwarnings("ignore:Singular sample")


def _masked_assignment_vmaps() -> bool:
    """Whether vmap batches ``x[mask] = 0``: torch 2.14 cannot, torch 2.16 can."""

    def zero_positive(t: torch.Tensor) -> torch.Tensor:
        t = t.clone()
        t[t > 0] = 0
        return t

    try:
        vmap(zero_positive)(torch.ones(2, 3))
    except RuntimeError:
        return False
    return True


# torch's own code branches on tensor values here, which vmap forbids: the
# Wishart constructor, and log_prob of Multinomial and LKJCholesky. Geometric's
# log_prob assigns through a boolean mask, which older torch cannot batch.
_NO_VMAP_BUILD = {"Wishart"}
_NO_VMAP_LOG_PROB = {"Multinomial", "Wishart", "LKJCholesky"}
if not _masked_assignment_vmaps():
    _NO_VMAP_LOG_PROB |= {name for name in CASES if name.startswith("Geometric")}


def _score(d: D.Distribution, y: torch.Tensor) -> torch.Tensor:
    """A row-wise function of ``d`` that pins its parameters."""
    if isinstance(d, Empirical):
        return d.mean if d.event_dims else d.cdf(y)
    return d.log_prob(y)


def _sample(d: D.Distribution) -> torch.Tensor:
    torch.manual_seed(1)
    if isinstance(d, D.MixtureSameFamily):
        # torch cannot sample a mixture whose weights are shared by every row.
        comp = d.component_distribution
        return comp.sample().select(-1 - len(comp.event_shape), 0)
    return d.sample()


@pytest.fixture(params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> tuple[str, D.Distribution]:
    return request.param, CASES[request.param]()


def test_every_case_is_registered(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    assert type(d) in pytree.SUPPORTED_NODES
    leaves = pytree.tree_leaves(d)
    assert leaves and all(isinstance(t, torch.Tensor) for t in leaves)
    # The batch leads on every leaf, so a function of each leaf acts on rows.
    assert all(t.shape[: len(d.batch_shape)] == d.batch_shape for t in leaves)


def test_round_trip(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    leaves, spec = pytree.tree_flatten(d)
    back = pytree.tree_unflatten(leaves, spec)
    assert type(back) is type(d)
    assert back.batch_shape == d.batch_shape and back.event_shape == d.event_shape
    y = _sample(d)
    torch.testing.assert_close(_score(back, y), _score(d, y))


def test_spec_survives_json(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    leaves, spec = pytree.tree_flatten(d)
    loaded = pytree.treespec_loads(pytree.treespec_dumps(spec))
    assert loaded == spec
    y = _sample(d)
    torch.testing.assert_close(_score(pytree.tree_unflatten(leaves, loaded), y), _score(d, y))


def test_rows_by_index(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    sub = tree_map(lambda t: t[1:3], d)
    assert sub.batch_shape == (2,)
    y = _sample(d)
    torch.testing.assert_close(_score(sub, y[1:3]), _score(d, y)[1:3])


def test_stack_and_cast(case: tuple[str, D.Distribution]) -> None:
    _, d = case
    stacked = tree_map(lambda *t: torch.stack(t), d, d)
    assert stacked.batch_shape == (2, N)
    y = _sample(d)
    torch.testing.assert_close(_score(stacked, y), torch.stack([_score(d, y)] * 2))
    single = tree_map(lambda t: t.to(torch.float32), d)
    assert all(t.dtype == torch.float32 for t in pytree.tree_leaves(single))


def test_expand_adds_batch_axes(case: tuple[str, D.Distribution]) -> None:
    """Operators expand the parts they combine, so every class needs a working ``expand``."""
    _, d = case
    grown = d.expand((2, N))
    assert grown.batch_shape == (2, N) and grown.event_shape == d.event_shape
    y = _sample(d)
    torch.testing.assert_close(_score(grown, y), torch.stack([_score(d, y)] * 2))


@pytest.mark.filterwarnings("ignore:.*performance")  # operations that vmap takes row by row
def test_vmap_returns_distribution(case: tuple[str, D.Distribution]) -> None:
    name, d = case
    shift = torch.zeros(3, dtype=torch.float64)

    y = _sample(d)
    if name not in _NO_VMAP_BUILD:
        # Rebuilding inside vmap runs every constructor on batched leaves.
        out = vmap(lambda s: tree_map(lambda t: t + s.to(t.dtype), d))(shift)
        assert type(out) is type(d)
        assert out.batch_shape == (3, N)
        torch.testing.assert_close(_score(out, y), torch.stack([_score(d, y)] * 3))

    if name in _NO_VMAP_LOG_PROB:
        return
    stacked = tree_map(lambda *t: torch.stack(t), d, d)
    scores = vmap(lambda dd: _score(dd, y))(stacked)
    torch.testing.assert_close(scores, torch.stack([_score(d, y)] * 2))


_EXPORT_CASES = [
    "Normal",
    "MultivariateNormal",
    "MixtureSameFamily",
    "Transformed_affine_float",
    "SkewT",
    "Empirical",
    "QuantileDistribution",
    "Histogram",
    "StudentTMixture",
]


@pytest.mark.filterwarnings("ignore:No complete tensor found")  # buffers that share memory
@pytest.mark.parametrize("name", _EXPORT_CASES)
def test_export_returns_distribution(name: str, tmp_path: pytest.TempPathFactory) -> None:
    d = CASES[name]()
    leaves, spec = pytree.tree_flatten(d)

    class Head(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for i, t in enumerate(leaves):
                self.register_buffer(f"leaf{i}", t.clone())

        def forward(self, x: torch.Tensor) -> D.Distribution:
            bufs = [getattr(self, f"leaf{i}") for i in range(len(leaves))]
            moved = [b + 0.0 * x.sum() for b in bufs]
            return pytree.tree_unflatten(moved, spec)

    x = torch.zeros(2, dtype=torch.float64)
    ep = torch.export.export(Head(), (x,))
    path = tmp_path / f"{name}.pt2"  # type: ignore[operator]
    torch.export.save(ep, path)
    out = torch.export.load(path).module()(x)
    assert type(out) is type(d)
    y = _sample(d)
    torch.testing.assert_close(_score(out, y), _score(d, y))


def test_vmapped_ensemble_returns_one_distribution() -> None:
    torch.manual_seed(0)
    members = [
        torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))
        for _ in range(3)
    ]
    params, buffers = stack_module_state(members)
    base = members[0]

    def member(p: dict, b: dict, x: torch.Tensor) -> D.Normal:
        out = functional_call(base, (p, b), (x,))
        return D.Normal(out[:, 0], out[:, 1].exp(), validate_args=False)

    x = torch.randn(7, 5)
    dists = vmap(member, in_dims=(0, 0, None))(params, buffers, x)
    assert isinstance(dists, D.Normal) and dists.batch_shape == (3, 7)
    first = members[0](x)
    torch.testing.assert_close(dists.loc[0], first[:, 0])


def test_quantile_levels_per_row() -> None:
    levels = torch.tensor([[0.1, 0.5, 0.9], [0.25, 0.5, 0.75]], dtype=torch.float64)
    values = torch.tensor([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]], dtype=torch.float64)
    d = QuantileDistribution(levels, values)
    rows = [QuantileDistribution(levels[i], values[i : i + 1]) for i in range(2)]
    y = torch.tensor([0.4, -0.7], dtype=torch.float64)
    u = torch.tensor([0.3, 0.8], dtype=torch.float64)
    for i, row in enumerate(rows):
        torch.testing.assert_close(d.cdf(y)[i], row.cdf(y[i : i + 1])[0])
        torch.testing.assert_close(d.log_prob(y)[i], row.log_prob(y[i : i + 1])[0])
        torch.testing.assert_close(d.icdf(u)[i], row.icdf(u[i : i + 1])[0])
        torch.testing.assert_close(d.mean[i], row.mean[0])


def _normal(loc: torch.Tensor, factor: torch.Tensor) -> D.MultivariateNormal:
    return D.MultivariateNormal(loc, scale_tril=factor)


@pytest.mark.parametrize(
    "law",
    [
        _normal,
        lambda *p: D.Independent(_normal(*p), 1),
        lambda *p: D.TransformedDistribution(_normal(*p), D.ExpTransform()),
        lambda *p: D.MixtureSameFamily(D.Categorical(torch.ones(4, 2)), _normal(*p)),
    ],
    ids=["normal", "independent", "transformed", "mixture"],
)
def test_draws_of_normals_are_those_of_torch(law) -> None:
    """Without its copy of the factor for each draw."""
    params = torch.randn(4, 2, 3, requires_grad=True), torch.eye(3).repeat(4, 2, 1, 1)
    params[1].requires_grad_()
    d = law(*params)
    torch.manual_seed(0)
    ours = _draw(d, 5)
    torch.manual_seed(0)
    theirs = (d.rsample if d.has_rsample else d.sample)((5,))
    torch.testing.assert_close(ours, theirs)
    if d.has_rsample:
        grads = (torch.autograd.grad(x.square().sum(), params) for x in (ours, theirs))
        torch.testing.assert_close(*grads)


def test_registration_is_idempotent() -> None:
    from torchregress.distributions import pytree as tr_pytree

    tr_pytree._register_torch_families()
    tr_pytree._register_transforms()
    tr_pytree._register_torchregress()


def test_tree_map_compiles_without_graph_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Dynamo does not trace torch's argument checks, and StudentT builds its Chi2 with the
    # default setting: compiled code that builds distributions runs with the checks off.
    monkeypatch.setattr(D.Distribution, "_validate_args", False)
    x = torch.randn(16)

    def nll_of_rows(x: torch.Tensor) -> torch.Tensor:
        d = D.StudentT(5.0, x, x.exp())
        return -tree_map(lambda t: t[:8], d).log_prob(x[:8]).sum()

    compiled = torch.compile(nll_of_rows, fullgraph=True)
    torch.testing.assert_close(compiled(x), nll_of_rows(x))
