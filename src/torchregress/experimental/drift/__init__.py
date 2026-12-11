"""Conformal thresholds under a declared drift of ``p(y | x)`` (research track).

- :class:`DriftRobustConformal` and :class:`DriftBudget`: split or weighted
  conformal thresholds that keep ``1 - alpha`` under every target within a
  declared budget (KL, chi-square, TV, odds tilt, Lévy–Prokhorov).
- :func:`check_budget`, :class:`BudgetMonitor`, :func:`worst_subgroup_budget`,
  :func:`labels_needed`: choose a budget and back-test it on labelled subgroups.
- :class:`EnvironmentThreshold`: one threshold calibrated across labelled
  environments for a new target environment.

With a zero budget, :class:`DriftRobustConformal` is ordinary (weighted) split
conformal; :class:`torchregress.conformal.SplitConformal` with ``weights`` is the
stable path for covariate shift alone.
"""

from .audit import (
    BudgetCheck,
    BudgetMonitor,
    SubgroupBudget,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from .budget import (
    BudgetFamily,
    DriftBudget,
    DriftRobustConformal,
    DriftStatement,
    selection_weight_box,
)
from .environment import EnvironmentThreshold, environment_threshold, ratios_from_class_probs

__all__ = [
    "BudgetCheck",
    "BudgetFamily",
    "BudgetMonitor",
    "DriftBudget",
    "DriftRobustConformal",
    "DriftStatement",
    "EnvironmentThreshold",
    "SubgroupBudget",
    "check_budget",
    "environment_threshold",
    "labels_needed",
    "ratios_from_class_probs",
    "selection_weight_box",
    "worst_subgroup_budget",
]
