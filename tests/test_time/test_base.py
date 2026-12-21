"""
Tests for torchregress.test_time.base — flatten_adaptation_parameters.
"""

from __future__ import annotations

import torch

from torchregress.test_time.base import flatten_adaptation_parameters

# ═══════════════════════════════════════════════════════════════════════════════
# flatten_adaptation_parameters
# ═══════════════════════════════════════════════════════════════════════════════


class TestFlattenAdaptationParameters:
    """flatten_adaptation_parameters — utility for TTA parameter grouping."""

    def test_basic_flattening(self) -> None:
        """Basic flattening."""
        p1 = torch.nn.Parameter(torch.tensor(1.0))
        p2 = torch.nn.Parameter(torch.tensor(2.0))
        p3 = torch.nn.Parameter(torch.tensor(3.0))
        groups: dict[str, list[torch.nn.Parameter]] = {
            "a": [p1, p2],
            "b": [p3],
        }
        result = flatten_adaptation_parameters(groups)
        assert len(result) == 3
        assert p1 in result
        assert p2 in result
        assert p3 in result

    def test_deduplicates_shared_parameter(self) -> None:
        """A parameter appearing in multiple groups should appear only once."""
        shared = torch.nn.Parameter(torch.tensor(1.0))
        p2 = torch.nn.Parameter(torch.tensor(2.0))
        groups: dict[str, list[torch.nn.Parameter]] = {
            "a": [shared],
            "b": [shared, p2],
        }
        result = flatten_adaptation_parameters(groups)
        assert len(result) == 2
        # shared param appears once
        assert result.count(shared) == 1

    def test_empty_dict(self) -> None:
        """Empty dict."""
        result = flatten_adaptation_parameters({})
        assert result == []

    def test_single_group(self) -> None:
        """Single group."""
        p1 = torch.nn.Parameter(torch.tensor(1.0))
        p2 = torch.nn.Parameter(torch.tensor(2.0))
        result = flatten_adaptation_parameters({"only": [p1, p2]})
        assert result == [p1, p2]

    def test_preserves_parameter_identity(self) -> None:
        """Returned parameters are the same objects (not copies)."""
        p = torch.nn.Parameter(torch.tensor(42.0))
        result = flatten_adaptation_parameters({"g": [p]})
        assert result[0] is p
        # Mutating the returned parameter mutates the original
        with torch.no_grad():
            result[0].add_(1.0)
        assert float(p) == 43.0

    def test_order_is_stable(self) -> None:
        """First occurrence of each parameter determines position."""
        p1 = torch.nn.Parameter(torch.tensor(1.0))
        p2 = torch.nn.Parameter(torch.tensor(2.0))
        p3 = torch.nn.Parameter(torch.tensor(3.0))
        groups: dict[str, list[torch.nn.Parameter]] = {
            "first": [p1],
            "second": [p2, p3],
        }
        result = flatten_adaptation_parameters(groups)
        assert result[0] is p1
        assert result[1] is p2
        assert result[2] is p3

    def test_real_module_parameters(self) -> None:
        """End-to-end: flatten parameter groups from a real nn.Module."""

        class _AdaptableModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.head = torch.nn.Linear(8, 2)
                self.embed = torch.nn.Linear(8, 8)

            def adaptation_parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
                return {
                    "head": list(self.head.parameters()),
                    "embed": list(self.embed.parameters()),
                }

        model = _AdaptableModule()
        groups = model.adaptation_parameter_groups()
        flat = flatten_adaptation_parameters(groups)
        # head has 2 params (weight, bias), embed has 2 params → total 4 unique
        assert len(flat) == 4
        assert all(isinstance(p, torch.nn.Parameter) for p in flat)

    def test_iterables_other_than_lists(self) -> None:
        """Groups can be tuples or other iterables."""
        p1 = torch.nn.Parameter(torch.tensor(1.0))
        p2 = torch.nn.Parameter(torch.tensor(2.0))
        groups: dict[str, tuple[torch.nn.Parameter, ...]] = {
            "a": (p1, p2),
        }
        result = flatten_adaptation_parameters(groups)
        assert len(result) == 2

    def test_all_parameters_are_trainable(self) -> None:
        """Should work with requires_grad=True parameters (default)."""
        p = torch.nn.Parameter(torch.tensor(1.0))
        result = flatten_adaptation_parameters({"g": [p]})
        assert result[0].requires_grad


# ═══════════════════════════════════════════════════════════════════════════════
# A model that exposes its own parameter groups
# ═══════════════════════════════════════════════════════════════════════════════


class _GroupedModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 2)

    def adaptation_parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        return {"all": list(self.parameters()), "bias": [self.fc.bias]}


def test_flatten_adaptation_parameters_keeps_model_parameters_once() -> None:
    model = _GroupedModel()
    flat = flatten_adaptation_parameters(model.adaptation_parameter_groups())
    model_ids = {id(p) for p in model.parameters()}
    assert len(flat) == len(model_ids) == 2
    assert all(id(p) in model_ids for p in flat)
