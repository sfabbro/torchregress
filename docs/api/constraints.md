---
icon: lucide/lock
---

# Constraints

Output heads and projections that respect bounds, sums and monotonicity.

```python
import torchregress.constraints
```

<!-- generated below: scripts/gen_api_pages.py -->

## Constraint-aware output heads for regression models

<small>`torchregress.constraints.heads`</small>

::: torchregress.constraints.NonNegativeHead
    options:
      heading_level: 3

::: torchregress.constraints.BoundedHead
    options:
      heading_level: 3

::: torchregress.constraints.SimplexHead
    options:
      heading_level: 3

::: torchregress.constraints.NonCrossingSort
    options:
      heading_level: 3

::: torchregress.constraints.SpectralNormWrapper
    options:
      heading_level: 3

## Projections

<small>`torchregress.constraints.projections`</small>

::: torchregress.constraints.active_set_qp
    options:
      heading_level: 3

::: torchregress.constraints.project_monotone_cdf
    options:
      heading_level: 3

::: torchregress.constraints.project_simplex
    options:
      heading_level: 3

::: torchregress.constraints.project_simplex_euclidean
    options:
      heading_level: 3
