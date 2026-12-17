---
icon: lucide/radar
---

# Test-time adaptation

Adapting a trained model to shifted test data.

```python
import torchregress.test_time
```

<!-- generated below: scripts/gen_api_pages.py -->

## Interfaces and small shared structures for test-time tooling

<small>`torchregress.test_time.base`</small>

::: torchregress.test_time.AdaptationBatch
    options:
      heading_level: 3

::: torchregress.test_time.SupportsPredictiveBatch
    options:
      heading_level: 3

::: torchregress.test_time.flatten_adaptation_parameters
    options:
      heading_level: 3

## Bayes

<small>`torchregress.test_time.bayes`</small>

::: torchregress.test_time.BayesianLinearHead
    options:
      heading_level: 3

::: torchregress.test_time.RecursiveBayesianHead
    options:
      heading_level: 3

## Shift weights

<small>`torchregress.test_time.shift_weights`</small>

::: torchregress.test_time.DomainClassifierRatioEstimator
    options:
      heading_level: 3

::: torchregress.test_time.estimate_label_shift_weights
    options:
      heading_level: 3

## Benchmark

<small>`torchregress.test_time.benchmark`</small>

::: torchregress.test_time.CausalTTAHarness
    options:
      heading_level: 3

## Cosa

<small>`torchregress.test_time.cosa`</small>

::: torchregress.test_time.DelayedLabelResidualAdapter
    options:
      heading_level: 3

## Test-time label-shift correction utilities

<small>`torchregress.test_time.label_shift`</small>

::: torchregress.test_time.estimate_target_prior_bbse
    options:
      heading_level: 3

::: torchregress.test_time.GaussianLabelShiftConfig
    options:
      heading_level: 3

::: torchregress.test_time.LabelShiftEMConfig
    options:
      heading_level: 3

::: torchregress.test_time.LabelShiftEstimate
    options:
      heading_level: 3

::: torchregress.test_time.PosteriorLabelShiftAdapter
    options:
      heading_level: 3

::: torchregress.test_time.apply_label_shift_correction
    options:
      heading_level: 3

::: torchregress.test_time.correct_gaussian_predictions_for_label_shift
    options:
      heading_level: 3

::: torchregress.test_time.estimate_target_prior_em
    options:
      heading_level: 3

::: torchregress.test_time.gaussian_bin_edges_from_targets
    options:
      heading_level: 3

::: torchregress.test_time.gaussian_bin_probabilities
    options:
      heading_level: 3

::: torchregress.test_time.gaussian_moments_from_binned_probabilities
    options:
      heading_level: 3

## Subspace

<small>`torchregress.test_time.subspace`</small>

::: torchregress.test_time.FeatureStatNormalizer
    options:
      heading_level: 3

::: torchregress.test_time.WeightedSubspaceMomentAligner
    options:
      heading_level: 3

::: torchregress.test_time.SubspaceAlignmentState
    options:
      heading_level: 3

## Score-CDF matching conformal

<small>`torchregress.test_time.ot_conformal`</small>

::: torchregress.test_time.OptimalTransportCoverageGap
    options:
      heading_level: 3

::: torchregress.test_time.ScoreCDFReweighter
    options:
      heading_level: 3

::: torchregress.test_time.WeightedConformalRegressionAdapter
    options:
      heading_level: 3

::: torchregress.test_time.WeightedSplitConformalAdapter
    options:
      heading_level: 3

## Dynamic ensemble helpers for online/test-time adaptation

<small>`torchregress.test_time.dynamic`</small>

::: torchregress.test_time.ParameterEMA
    options:
      heading_level: 3

## Weighted split conformal batches

<small>`torchregress.test_time.ot_conformal_predictive`</small>

::: torchregress.test_time.weighted_split_classification_predictive_batch
    options:
      heading_level: 3

## Selection

<small>`torchregress.test_time.selection`</small>

::: torchregress.test_time.confidence_scores
    options:
      heading_level: 3

::: torchregress.test_time.entropy_scores
    options:
      heading_level: 3

::: torchregress.test_time.LocalConsistencyConfig
    options:
      heading_level: 3

::: torchregress.test_time.local_consistency_weights
    options:
      heading_level: 3

::: torchregress.test_time.pseudo_label_targets
    options:
      heading_level: 3

::: torchregress.test_time.select_high_confidence
    options:
      heading_level: 3
