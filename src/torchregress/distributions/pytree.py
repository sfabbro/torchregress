"""Distributions as pytrees: parameters are the leaves, the class is the node.

Importing :mod:`torchregress.distributions` registers every concrete class of
:mod:`torch.distributions` (except the relaxed Gumbel-softmax ones), torch's
transforms and every torchregress distribution as a pytree node. A distribution
then behaves like a tree of tensors: :func:`torch.func.vmap` returns one,
:func:`torch.export.export` accepts one as an output, and :func:`tree_map`
indexes, moves, casts or stacks one.

Every leaf has the distribution's batch shape as its leading axes. Parameters
shared by all rows (quantile levels, histogram edges, an unbatched mixture
weight, transform constants) are expanded to that shape, which copies nothing.
A function of each leaf therefore acts on rows::

    tree_map(lambda t: t[idx], d)                 # rows idx
    tree_map(lambda t: t.to("cuda"), d)           # device or dtype
    tree_map(lambda *t: torch.stack(t), d1, d2)   # a new leading batch axis

A distribution is rebuilt from its constructor with ``validate_args=False``:
the original checked its arguments, and checks that branch on tensor values
cannot run under ``vmap`` or ``torch.export``. Code compiled with
``torch.compile`` that builds distributions should switch torch's checks off
(``Distribution.set_default_validate_args(False)``): dynamo does not trace
them, and families such as ``StudentT`` build an inner distribution with the
default setting whatever ``validate_args`` they are given.

``torch.utils._pytree`` is private, but ``torch.export`` and Hugging Face rely
on it. A class that torch (or another library) has registered already is left
alone.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections.abc import Callable, Generator, Iterable, Sequence
from typing import Any, Optional, TypeVar

import torch
import torch.distributions as D
import torch.distributions.transforms as T
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import Distribution
from torch.types import _size
from zuko.transforms import MonotonicRQSTransform  # type: ignore[import-untyped]

from ..utils.numerics import matvec, row_blocks, traced
from ._support import Transformed, _bounds
from .empirical import Empirical, Histogram, QuantileDistribution
from .families import (
    GEV,
    AsymmetricLaplace,
    JohnsonSU,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    ZeroInflatedPoisson,
)
from .student_t_mixture import StudentTMixture

__all__ = ["tree_map"]

_T = TypeVar("_T")

# parts(obj) -> (names, children, context); build(children, context) -> obj
_Parts = Callable[[Any], tuple[Sequence[str], list[Any], Any]]
_Build = Callable[[list[Any], Any], Any]


def tree_map(fn: Callable[..., Any], tree: _T, *rests: Any) -> _T:
    """Apply ``fn`` to every tensor of a distribution (or any pytree of them).

    :func:`torch.utils._pytree.tree_map`, here so that user code needs no private
    import. Leaves carry the batch shape first, so ``tree_map(lambda t: t[idx], d)``
    selects rows, ``tree_map(lambda t: t.to(device), d)`` moves ``d``, and
    ``tree_map(lambda *t: torch.stack(t), d1, d2)`` stacks two distributions of the
    same structure.

    What a prediction carries follows the map: the calibrated set of a conformal output, and
    the record of the post-hoc steps that made it (so that a conformal fit on selected rows
    still refuses rows used upstream). ``fn`` maps the
    rows of that record the same way, and integer and boolean tensors keep their
    dtype. torch's own pytree functions drop what a prediction carries.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import tree_map
        >>> d = Normal(torch.arange(4.0), torch.ones(4))
        >>> tree_map(lambda t: t[1:3], d).loc
        tensor([1., 2.])
    """
    out = _pytree.tree_map(fn, tree, *rests)
    if isinstance(tree, (Distribution, Tensor)):
        if _carries(tree) or any(_carries(r) for r in rests):
            _carry(fn, tree, out, list(rests))
        return out
    sources, spec = _pytree.tree_flatten(tree, is_leaf=_is_prediction)
    others = [spec.flatten_up_to(r) for r in rests] if rests else []
    if any(_carries(x) for x in sources) or any(_carries(x) for o in others for x in o):
        targets = spec.flatten_up_to(out)
        for i, (src, dst) in enumerate(zip(sources, targets, strict=True)):
            _carry(fn, src, dst, [o[i] for o in others])
    return out


def _map_params(fn: Callable[..., Any], tree: _T, *rests: Any) -> _T:
    """``tree_map`` that drops what the trees carry: for building new distributions out
    of parts (operators, tables). What an operator keeps, ``_carry_bounds`` adds."""
    return _pytree.tree_map(fn, tree, *rests)


# What a prediction carries (see ``tree_map``): the calibrated set of a conformal output
# (``intervals``), and the provenance of its post-hoc steps (``_rows``).
_SET, _PROVENANCE = "_torchregress_set", "_torchregress_provenance"


def _candidates(y: Any, shape: torch.Size, like: Tensor) -> Tensor:
    """``y`` as values of a prediction whose sets have ``shape``, with optional leading
    sample axes (``[n]`` and ``[n, 1]`` agree for one target per row)."""
    y = torch.as_tensor(y, device=like.device)
    if not y.is_floating_point():
        y = y.to(like.dtype)
    if tuple(y.shape[y.dim() - len(shape) :]) == tuple(shape) and y.dim() >= len(shape):
        return y
    if y.numel() == shape.numel():
        return y.reshape(shape)
    raise ValueError(
        f"y has shape {tuple(y.shape)}, but the prediction sets have shape {tuple(shape)} "
        "(y may lead with sample axes)"
    )


class BoundsSet:
    """The interval ``[lower, upper]`` of each value of a prediction, which the output of an
    interval predictor carries. The quantiles of its distribution are these bounds up to
    rounding, which matters where many targets sit on a bound (claims of zero), and an
    unbounded interval has no quantiles at all. The intervals over the last ``joint`` axes are
    one box, whose coverage counts only where it holds all of them."""

    def __init__(self, lower: Tensor, upper: Tensor, alpha: float, joint: int = 0) -> None:
        self.lower = lower
        self.upper = upper
        self.alphas = (float(alpha),)
        self.joint = joint

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        return self.lower, self.upper

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        y = _candidates(y, self.lower.shape, self.lower)
        inside = (self.lower <= y) & (y <= self.upper)
        return inside.flatten(-self.joint).all(-1) if self.joint else inside

    def map(self, fn: Callable[..., Any], *others: BoundsSet) -> BoundsSet:
        sets = (self, *others)
        _same_levels(sets)
        lower = fn(*(s.lower for s in sets))
        return BoundsSet(lower, fn(*(s.upper for s in sets)), self.alphas[0], self.joint)


def _same_levels(sets: tuple[Any, ...]) -> None:
    if any(s.alphas != sets[0].alphas for s in sets[1:]):
        raise ValueError("these predictions carry sets calibrated at different levels")


def _carry_bounds(
    src: Distribution, dst: Distribution, image: Callable[[Tensor], Tensor]
) -> Distribution:
    """``dst``, whose values an operator made one by one from those of ``src``, with the
    calibrated interval of ``src`` if it has one, its bounds mapped by ``image``, a function that
    is affine or never decreases. A bound outside the domain of a transform (the logarithm of a
    negative one) is infinite."""
    carried = getattr(src, _SET, None)
    if not isinstance(carried, BoundsSet):
        return dst

    def moved(bound: Tensor, missing: float) -> Tensor:
        if not isinstance(image, T.Transform):
            return image(bound)
        ends = [bound == end for end in _bounds(image.domain) if end is not None]  # 0 for a root
        inside = torch.stack([image.domain.check(bound), *ends]).any(0)
        return torch.where(inside, image(bound), missing)

    a, b = moved(carried.lower, -torch.inf), moved(carried.upper, torch.inf)
    ends = torch.minimum(a, b), torch.maximum(a, b)  # an affine function may exchange them
    # one axis less for the marginal of one target, and more where the function has more rows
    dst, joint = copy.copy(dst), carried.joint - max(carried.lower.dim() - ends[0].dim(), 0)
    _attach(dst, _SET, BoundsSet(*ends, carried.alphas[0], joint))
    return dst


def _is_prediction(x: Any) -> bool:
    return isinstance(x, (Distribution, Tensor))


def _carries(obj: Any) -> bool:
    attrs = getattr(obj, "__dict__", None)
    return bool(attrs) and any(name in attrs for name in (_SET, _PROVENANCE))


def _attach(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except AttributeError:  # an object that takes no attributes carries nothing
        pass


def _carry(fn: Callable[..., Any], src: Any, dst: Any, others: list[Any]) -> None:
    """Carry onto ``dst = fn(src, *others)`` what ``src`` carries."""
    if not _is_prediction(dst) or dst is src:
        return
    first, *rest = [getattr(t, _SET, None) for t in (src, *others)]
    if first is not None or any(s is not None for s in rest):
        if first is None or any(s is None for s in rest):
            raise TypeError(
                "tree_map: some of these predictions carry a calibrated set and others do "
                "not, so the set cannot follow; map the predictions before calibrating them"
            )
        if any(type(s) is not type(first) for s in rest):
            raise TypeError(
                "tree_map: these predictions carry different kinds of calibrated sets, "
                "which cannot follow one function"
            )
        try:
            mapped = first.map(fn, *rest)
        except (TypeError, ValueError, IndexError, RuntimeError) as err:
            raise TypeError(
                f"tree_map: the calibrated set this prediction carries cannot follow this "
                f"function ({err})"
            ) from err
        _attach(dst, _SET, mapped)
    if not others:
        from .._rows import carry_provenance  # imported here: _rows is outside the package

        provenance = carry_provenance(fn, src)
        if provenance is not None:
            _attach(dst, _PROVENANCE, provenance)


def _tuplify(value: Any) -> Any:
    """Lists back to tuples, so a context read from JSON equals the original."""
    if isinstance(value, list):
        return tuple(_tuplify(v) for v in value)
    return value


# Attribute of a structural stand-in: see ``_register``.
_SKELETON = "_pytree_skeleton"


def _is_built(child: Any) -> bool:
    if isinstance(child, Tensor):
        return True
    return isinstance(child, (Distribution, T.Transform)) and _SKELETON not in child.__dict__


@contextlib.contextmanager
def _validation_off() -> Generator[None]:
    previous = Distribution._validate_args  # restored as found: zuko, for one, turns it off
    Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        Distribution.set_default_validate_args(previous)


def _no_default_validation() -> contextlib.AbstractContextManager[None]:
    """Under ``vmap``, rebuild without the argument checks that torch's
    constructors run on the distributions they create inside (``StudentT``
    builds a ``Chi2``): those checks branch on tensor values, which ``vmap``
    forbids. ``torch.compile`` skips the checks, and cannot trace the switch."""
    if torch.compiler.is_compiling() or not (Distribution._validate_args and traced()):
        return contextlib.nullcontext()
    return _validation_off()


def _public_name(cls: type) -> str:
    """The import path users know (``torch.distributions.Normal``), which stays
    valid when a library moves a class between its private modules."""
    for public in (
        "torch.distributions.transforms",
        "torch.distributions",
        "torchregress.distributions",
    ):
        if cls.__module__ == public or cls.__module__.startswith(public + "."):
            if (
                public == "torch.distributions"
                and cls.__module__ == "torch.distributions.transforms"
            ):
                continue
            return f"{public}.{cls.__qualname__}"
    return f"{cls.__module__}.{cls.__qualname__}"


def _register(
    cls: type,
    parts: _Parts,
    build: _Build,
    dump: Callable[[Any], Any] = lambda context: context,
    load: Callable[[Any], Any] = _tuplify,
) -> None:
    """Register ``cls`` as a pytree node.

    ``parts(obj)`` gives the names of its children, the children and a context, from which
    ``build(children, context)`` makes the object again. ``dump`` turns the context into JSON
    values, for tables and exported programs, and ``load`` turns them back.

    torch's own pytree utilities rebuild trees from placeholder leaves (torch
    2.16's ``vmap`` unflattens ``[0] * n`` to match ``out_dims``). A tree with a
    leaf that is not a tensor is therefore rebuilt as a stand-in of ``cls`` that
    only remembers its children, and flattens back to them.
    """
    if cls in _pytree.SUPPORTED_NODES:
        return

    def split(obj: Any) -> tuple[Sequence[str], list[Any], Any]:
        stored = obj.__dict__.get(_SKELETON)
        if stored is not None:
            children, context = stored
            return tuple(str(i) for i in range(len(children))), list(children), context
        return parts(obj)

    def flatten(obj: Any) -> tuple[list[Any], Any]:
        _, children, context = split(obj)
        return children, context

    def flatten_with_keys(obj: Any) -> tuple[list[tuple[Any, Any]], Any]:
        names, children, context = split(obj)
        keyed = [(_pytree.GetAttrKey(n), c) for n, c in zip(names, children, strict=True)]
        return keyed, context

    def unflatten(children: Any, context: Any) -> Any:
        children = list(children)
        if all(_is_built(c) for c in children):
            with _no_default_validation():
                return build(children, context)
        skeleton = object.__new__(cls)
        skeleton.__dict__[_SKELETON] = (children, context)
        return skeleton

    _pytree.register_pytree_node(
        cls,
        flatten,
        unflatten,
        serialized_type_name=_public_name(cls),
        to_dumpable_context=dump,
        from_dumpable_context=load,
        flatten_with_keys_fn=flatten_with_keys,
    )


def _by_params(cls: type, names: tuple[str, ...]) -> None:
    """Leaves are the constructor's keyword arguments, read back as attributes."""

    def parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        return names, [getattr(d, n) for n in names], None

    def build(children: list[Any], context: Any) -> Any:
        return cls(**dict(zip(names, children, strict=True)), validate_args=False)

    _register(cls, parts, build)


def _kind(d: Any) -> str:
    """``"probs"`` or ``"logits"``: the parameterization ``d`` was built with."""
    param = d.__dict__.get("_param")
    if param is not None:
        return "probs" if param is d.__dict__.get("probs") else "logits"
    # Geometric keeps no ``_param``; the argument is set before any cached twin.
    return next(k for k in d.__dict__ if k in ("probs", "logits"))


def _by_probs(cls: type, extra: tuple[str, ...] = (), inner: str | None = None) -> None:
    """Families parameterized by ``probs`` or ``logits`` (plus tensor ``extra``)."""

    def parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        kind = _kind(getattr(d, inner) if inner else d)
        names = (*extra, kind)
        return names, [getattr(d, n) for n in names], kind

    def build(children: list[Any], kind: Any) -> Any:
        names = (*extra, kind)
        return cls(**dict(zip(names, children, strict=True)), validate_args=False)

    _register(cls, parts, build)


def _register_torch_families() -> None:
    params: dict[type, tuple[str, ...]] = {
        D.Beta: ("concentration1", "concentration0"),
        D.Cauchy: ("loc", "scale"),
        D.Chi2: ("df",),
        D.Dirichlet: ("concentration",),
        D.Exponential: ("rate",),
        D.FisherSnedecor: ("df1", "df2"),
        D.Gamma: ("concentration", "rate"),
        D.GeneralizedPareto: ("loc", "scale", "concentration"),
        D.Gumbel: ("loc", "scale"),
        D.HalfCauchy: ("scale",),
        D.HalfNormal: ("scale",),
        D.InverseGamma: ("concentration", "rate"),
        D.Kumaraswamy: ("concentration1", "concentration0"),
        D.Laplace: ("loc", "scale"),
        D.LogNormal: ("loc", "scale"),
        D.LogisticNormal: ("loc", "scale"),
        D.LowRankMultivariateNormal: ("loc", "cov_factor", "cov_diag"),
        D.MultivariateNormal: ("loc", "scale_tril"),
        D.Normal: ("loc", "scale"),
        D.Pareto: ("scale", "alpha"),
        D.Poisson: ("rate",),
        D.StudentT: ("df", "loc", "scale"),
        D.Uniform: ("low", "high"),
        D.VonMises: ("loc", "concentration"),
        D.Weibull: ("scale", "concentration"),
        D.Wishart: ("df", "scale_tril"),
    }
    for cls, names in params.items():
        _by_params(cls, names)

    for cls in (D.Bernoulli, D.Categorical, D.Geometric):
        _by_probs(cls)
    for cls in (D.Binomial, D.NegativeBinomial):
        _by_probs(cls, extra=("total_count",))
    for cls in (D.OneHotCategorical, D.OneHotCategoricalStraightThrough):
        _by_probs(cls, inner="_categorical")

    def multinomial_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        kind = _kind(d._categorical)
        return (kind,), [getattr(d, kind)], (kind, d.total_count)

    def multinomial_build(children: list[Any], context: Any) -> Any:
        kind, total_count = context
        return D.Multinomial(total_count, validate_args=False, **{kind: children[0]})

    _register(D.Multinomial, multinomial_parts, multinomial_build)

    def cb_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        kind = _kind(d)
        return (kind,), [getattr(d, kind)], (kind, tuple(d._lims))

    def cb_build(children: list[Any], context: Any) -> Any:
        kind, lims = context
        # validate_args=False would still run torch's check on probs (it tests ``is not
        # None``), so build with the default and switch the checks off afterwards.
        with _validation_off():
            d = D.ContinuousBernoulli(lims=tuple(lims), **{kind: children[0]})
        d._validate_args = False
        return d

    _register(D.ContinuousBernoulli, cb_parts, cb_build)

    def lkj_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        return ("concentration",), [d.concentration], d.dim

    def lkj_build(children: list[Any], dim: Any) -> Any:
        return D.LKJCholesky(dim, children[0], validate_args=False)

    _register(D.LKJCholesky, lkj_parts, lkj_build)

    def independent_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        return ("base_dist",), [d.base_dist], d.reinterpreted_batch_ndims

    def independent_build(children: list[Any], ndims: Any) -> Any:
        return D.Independent(children[0], ndims, validate_args=False)

    _register(D.Independent, independent_parts, independent_build)

    def mixture_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        mix = d.mixture_distribution
        if mix.batch_shape != d.batch_shape:  # one weight vector shared by every row
            mix = mix.expand(d.batch_shape)
        names = ("mixture_distribution", "component_distribution")
        return names, [mix, d.component_distribution], None

    def mixture_build(children: list[Any], context: Any) -> Any:
        return D.MixtureSameFamily(children[0], children[1], validate_args=False)

    _register(D.MixtureSameFamily, mixture_parts, mixture_build)

    def transformed_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        base = d.base_dist
        shape = base.batch_shape + base.event_shape
        transforms = []
        for t in d.transforms:
            t, shape = _expand_transform(t, shape)
            transforms.append(t)
        names = ("base_dist", *(f"transforms[{i}]" for i in range(len(transforms))))
        return names, [base, *transforms], None

    for cls in (D.TransformedDistribution, Transformed):

        def transformed_build(children: list[Any], context: Any, cls: Any = cls) -> Any:
            return cls(children[0], children[1:], validate_args=False)

        _register(cls, transformed_parts, transformed_build)


def _expand_param(value: Tensor | float, shape: torch.Size) -> Tensor | float:
    if isinstance(value, Tensor):
        return value.expand(shape)
    return value


def _expand_transform(t: T.Transform, shape: torch.Size) -> tuple[T.Transform, torch.Size]:
    """``t`` with its constants expanded to the shape of the values it maps (batch
    and event axes), and the shape of its output. A transform whose constants
    broadcast the values to a larger shape is kept as it is."""
    if type(t) is T.ComposeTransform:
        parts = []
        for part in t.parts:
            part, shape = _expand_transform(part, shape)
            parts.append(part)
        return T.ComposeTransform(parts, cache_size=t._cache_size), shape
    out = torch.Size(t.forward_shape(shape))
    if out != shape:
        return t, out
    if type(t) is T.AffineTransform:
        loc = _expand_param(t.loc, shape)
        scale = _expand_param(t.scale, shape)
        return T.AffineTransform(loc, scale, t.event_dim, cache_size=t._cache_size), out
    if type(t) is T.PowerTransform:
        return T.PowerTransform(t.exponent.expand(shape), cache_size=t._cache_size), out
    return t, out


def _register_transforms() -> None:
    plain = (
        T.AbsTransform,
        T.CorrCholeskyTransform,
        T.ExpTransform,
        T.LowerCholeskyTransform,
        T.PositiveDefiniteTransform,
        T.SigmoidTransform,
        T.SoftmaxTransform,
        T.SoftplusTransform,
        T.StickBreakingTransform,
        T.TanhTransform,
    )
    for cls in plain:

        def plain_build(children: list[Any], cache_size: Any, cls: type = cls) -> Any:
            return cls(cache_size=cache_size)

        _register(cls, lambda t: ((), [], t._cache_size), plain_build)

    def affine_parts(t: Any) -> tuple[Sequence[str], list[Any], Any]:
        names = tuple(n for n in ("loc", "scale") if isinstance(getattr(t, n), Tensor))
        consts = tuple(None if n in names else float(getattr(t, n)) for n in ("loc", "scale"))
        return names, [getattr(t, n) for n in names], (t.event_dim, t._cache_size, *consts)

    def affine_build(children: list[Any], context: Any) -> Any:
        event_dim, cache_size, loc, scale = context
        leaves = iter(children)
        loc = next(leaves) if loc is None else loc
        scale = next(leaves) if scale is None else scale
        return T.AffineTransform(loc, scale, event_dim, cache_size=cache_size)

    _register(T.AffineTransform, affine_parts, affine_build)

    _register(
        T.PowerTransform,
        lambda t: (("exponent",), [t.exponent], t._cache_size),
        lambda c, cache_size: T.PowerTransform(c[0], cache_size=cache_size),
    )

    def seq_names(prefix: str, n: int) -> tuple[str, ...]:
        return tuple(f"{prefix}[{i}]" for i in range(n))

    _register(
        T.ComposeTransform,
        lambda t: (seq_names("parts", len(t.parts)), list(t.parts), t._cache_size),
        lambda c, cache_size: T.ComposeTransform(c, cache_size=cache_size),
    )
    _register(
        T.IndependentTransform,
        lambda t: (
            ("base_transform",),
            [t.base_transform],
            (t.reinterpreted_batch_ndims, t._cache_size),
        ),
        lambda c, ctx: T.IndependentTransform(c[0], ctx[0], cache_size=ctx[1]),
    )
    _register(
        T.ReshapeTransform,
        lambda t: ((), [], (tuple(t.in_shape), tuple(t.out_shape), t._cache_size)),
        lambda c, ctx: T.ReshapeTransform(
            torch.Size(ctx[0]), torch.Size(ctx[1]), cache_size=ctx[2]
        ),
    )
    _register(
        T.CatTransform,
        lambda t: (
            seq_names("transforms", len(t.transforms)),
            list(t.transforms),
            (t.dim, tuple(t.lengths), t._cache_size),
        ),
        lambda c, ctx: T.CatTransform(c, ctx[0], list(ctx[1]), cache_size=ctx[2]),
    )
    _register(
        T.StackTransform,
        lambda t: (
            seq_names("transforms", len(t.transforms)),
            list(t.transforms),
            (t.dim, t._cache_size),
        ),
        lambda c, ctx: T.StackTransform(c, ctx[0], cache_size=ctx[1]),
    )
    _register(
        T.CumulativeDistributionTransform,
        lambda t: (("distribution",), [t.distribution], t._cache_size),
        lambda c, cache_size: T.CumulativeDistributionTransform(c[0], cache_size=cache_size),
    )
    _register(
        type(T.ExpTransform().inv),
        lambda t: (("inv",), [t._inv], None),
        lambda c, context: c[0].inv,
    )

    knots = ("horizontal", "vertical", "derivatives")

    def spline_build(children: list[Any], cache_size: Any) -> Any:
        t = object.__new__(MonotonicRQSTransform)  # its constructor takes unconstrained values
        T.Transform.__init__(t, cache_size=cache_size)
        for name, value in zip(knots, children, strict=True):
            setattr(t, name, value)
        return t

    _register(
        MonotonicRQSTransform,
        lambda t: (knots, [getattr(t, name) for name in knots], t._cache_size),
        spline_build,
    )


def _register_torchregress() -> None:
    for cls in (
        AsymmetricLaplace,
        GEV,
        JohnsonSU,
        SinhArcsinh,
        SkewNormal,
        SkewT,
        ZeroInflatedPoisson,
    ):
        _by_params(cls, tuple(cls.arg_constraints))

    def empirical_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        # [S, *batch, *event] -> [*batch, S, *event], so the batch leads.
        return ("samples",), [d.samples.movedim(0, len(d.batch_shape))], d.event_dims

    def empirical_build(children: list[Any], event_dims: Any) -> Any:
        return Empirical(children[0], -(event_dims + 1), event_dims, validate_args=False)

    _register(Empirical, empirical_parts, empirical_build)

    def quantile_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        levels = d.levels.expand(d.batch_shape + d.levels.shape[-1:])
        return ("levels", "values"), [levels, d.values], None

    def quantile_build(children: list[Any], context: Any) -> Any:
        return QuantileDistribution(children[0], children[1], validate_args=False)

    _register(QuantileDistribution, quantile_parts, quantile_build)

    def histogram_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        edges = d.edges.expand(d.batch_shape + d.edges.shape[-1:])
        return ("edges", "probs"), [edges, d.probs], None

    def histogram_build(children: list[Any], context: Any) -> Any:
        return Histogram(children[0], children[1], validate_args=False)

    _register(Histogram, histogram_parts, histogram_build)

    factor_kw = {
        "diag": "scale_diag",
        "scale_tril": "scale_tril",
        "precision_tril": "precision_tril",
    }

    def stm_parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
        names = ("logits", "loc", factor_kw[d._form], "df")
        return names, [d.log_weights, d.loc, d._factor, d.df], d._form

    def stm_build(children: list[Any], form: Any) -> Any:
        logits, loc, factor, df = children
        kwargs = {factor_kw[form]: factor}
        return StudentTMixture(logits, loc, df=df, validate_args=False, **kwargs)

    _register(StudentTMixture, stm_parts, stm_build)


def _widest(values: Iterable[Any]) -> Optional[Tensor]:
    """The first floating tensor of the highest precision among ``values``, if there is one."""
    found = None
    for value in values:
        if isinstance(value, Tensor) and value.is_floating_point():
            if found is None or value.dtype.itemsize > found.dtype.itemsize:
                found = value
    return found


def _reference_tensor(d: Distribution) -> Tensor:
    """A floating tensor of ``d``, for its dtype and device: the leaf of the highest
    precision (units in double precision around a network in single make a distribution in
    double), else an empty tensor of the ``dtype`` and ``device`` it declares (a
    ``JointPredictive``, whose mean may cost draws), else ``d.mean``, else that of the
    distribution it transforms (``base``, as in a normalizing flow, or ``base_dist``), else a
    draw (a distribution from another library that has none of these)."""
    leaf = _widest(_pytree.tree_leaves(d))
    if leaf is not None:
        return leaf
    try:
        dtype, device = getattr(d, "dtype"), getattr(d, "device")
    except (AttributeError, NotImplementedError):
        pass
    else:
        if isinstance(dtype, torch.dtype) and isinstance(device, torch.device):
            return torch.empty((), dtype=dtype, device=device)
    try:
        return d.mean
    except NotImplementedError:
        inner = getattr(d, "base", None)
        if not isinstance(inner, Distribution):
            inner = getattr(d, "base_dist", None)
        if isinstance(inner, Distribution):
            return _reference_tensor(inner)
        with torch.no_grad():
            return d.sample()


class _Normal(D.MultivariateNormal):
    """Draws by one product per row, where torch copies the factor of a row for each draw."""

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        eps = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        return self.loc + matvec(self.scale_tril, eps)


def _lean(d: Distribution) -> Distribution:
    """``d``, with a ``_Normal`` for a ``MultivariateNormal`` of torch in it."""
    if type(d) is D.MultivariateNormal:
        return _Normal(d.loc, scale_tril=d.scale_tril, validate_args=False)
    for name in ("base_dist", "_component_distribution"):
        inner = vars(d).get(name)
        if isinstance(inner, Distribution) and (lean := _lean(inner)) is not inner:
            d = copy.copy(d)
            setattr(d, name, lean)
    return d


def _draw_blocks(d: Distribution, n: int) -> list[slice]:
    """``n`` draws of ``d`` in blocks: a draw holds about 16 numbers for each of its own."""
    return row_blocks(n, 16 * math.prod((*d.batch_shape, *d.event_shape)))


def _draw(d: Distribution, n: int, fn: Optional[Callable[[Tensor], Any]] = None) -> Any:
    """``n`` draws ``[n, *batch, *event]`` of ``d``, with gradients where it has them, or the
    tensors that ``fn`` makes of them, in blocks."""
    d = _lean(d)
    sample = d.rsample if d.has_rsample and torch.is_grad_enabled() else d.sample
    parts = []
    for b in _draw_blocks(d, n):
        draws = sample(torch.Size((b.stop - b.start,)))
        parts.append(draws if fn is None else fn(draws))
    return parts[0] if len(parts) == 1 else _map_params(lambda *t: torch.cat(t), *parts)


_register_torch_families()
_register_transforms()
_register_torchregress()
