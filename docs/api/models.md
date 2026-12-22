---
icon: lucide/network
---

# Models {#torchregress.models}

::: torchregress.models
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CORALHead`][torchregress.models.CORALHead] | Cumulative logits of ``K`` ordered classes that share one slope. |
| [`FTTransformer`][torchregress.models.FTTransformer] | Feature-tokenizer Transformer for tabular regression/classification. |
| [`FeatureTokenizer`][torchregress.models.FeatureTokenizer] | Map each numeric feature to a token with its own scale and bias. |
| [`FlowMatchingMLP`][torchregress.models.FlowMatchingMLP] | MLP velocity field \(v(y, t, c)\) for `FlowMatchingLoss`. |
| [`RatioClassifier`][torchregress.models.RatioClassifier] | MLP over ``(context, x)`` pairs that returns one logit per pair. |
| [`create_flow_model`][torchregress.models.create_flow_model] | A flow over ``n_targets`` targets given a context, such as the output of a network. |
| [`recommended_tail_bound`][torchregress.models.recommended_tail_bound] | Half-width of the spline domain that covers standardized training targets ``y``. |

::: torchregress.models.CORALHead
    options:
      heading_level: 2

::: torchregress.models.FTTransformer
    options:
      heading_level: 2

::: torchregress.models.FeatureTokenizer
    options:
      heading_level: 2

::: torchregress.models.FlowMatchingMLP
    options:
      heading_level: 2

::: torchregress.models.RatioClassifier
    options:
      heading_level: 2

::: torchregress.models.create_flow_model
    options:
      heading_level: 2

::: torchregress.models.recommended_tail_bound
    options:
      heading_level: 2
