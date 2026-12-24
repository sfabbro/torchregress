"""The arguments of an object: in its ``repr``, and for the tools of scikit-learn (private)."""

from __future__ import annotations

import inspect
from typing import Any, Self


class Shown:
    """Base of the objects whose ``repr`` is the call that makes them."""

    def __repr__(self) -> str:
        """The class, and the arguments that differ from their defaults."""
        shown, kept = [], vars(self)
        for name, param in inspect.signature(type(self)).parameters.items():
            value = kept.get(name, kept.get(f"{name}_fn", param.default))
            if type(value) is not type(param.default) or value != param.default:
                shown.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(shown)})"


class Parameters(Shown):
    """Base of the estimators: ``clone``, ``Pipeline`` and ``cross_val_score`` of scikit-learn
    work on them.

    The constructor keeps every argument as given, under its own name, or with ``_fn`` behind it
    where a method has that name.
    """

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The arguments of the constructor; with ``deep`` also those of the estimators among
        them, as ``argument__name``."""
        kept = vars(self)
        names = inspect.signature(type(self)).parameters
        params = {name: kept[name if name in kept else f"{name}_fn"] for name in names}
        if deep:
            for name, value in list(params.items()):
                if hasattr(value, "get_params") and not isinstance(value, type):
                    params.update({f"{name}__{k}": v for k, v in value.get_params().items()})
        return params

    def set_params(self, **params: Any) -> Self:
        """Change arguments of the constructor. The estimator must then be fitted again."""
        own = self.get_params(deep=False)
        for name, value in sorted(params.items(), key=lambda item: "__" in item[0]):
            outer, _, inner = name.partition("__")
            if inner:
                own[outer].set_params(**{inner: value})
            else:
                own[name] = value
        type(self).__init__(self, **own)
        return self

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import RegressorTags, Tags, TargetTags

        targets = TargetTags(required=True, multi_output=True)
        return Tags(estimator_type="regressor", target_tags=targets, regressor_tags=RegressorTags())
