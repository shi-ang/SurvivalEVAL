# CHANGELOG

## 2026-12-28: Version 0.10.3

- Allow independently predicted CIFs to sum above one for cause-specific
  metrics, AJ calibration, and CIF plots. CR-D-calibration and overall
  survival plots still require each subject's CIFs to sum to at most one.
- Fix PCHIP median survival prediction in `predict_median_st` for closely spaced
  `float32` times.
- Fix `SurvivalEvaluator.km_calibration()` so shared and equivalent per-subject
  time grids give consistent scores. On shared grids, `batch_size` limits
  how many subjects are evaluated at once (default 256).

## 2026-12-26: Version 0.10.2

- Add `pred_event_probs="proportional"` to `CompetingRisksEvaluator.cr_d_calibration()`
  to estimate eventual cause probabilities from finite-horizon CIFs. The default
  `"terminal"` uses final CIFs directly. Callers passing `None` must omit the
  argument or pass `"terminal"`. Explicit probability arrays remain supported.
- Fix `survival_to_quantile` when the first survival probability is below 1.
  Prepending the origin now preserves all time points for both linear and
  PCHIP interpolation.

## 2026-12-17: Version 0.10.1

- Include the Bonferroni-adjusted p-value for each selected cause in competing
  risks one-calibration. Take the minimum defined adjusted p-value across
  causes for the global test.

## 2026-12-16: Version 0.10.0

### Key new features

- Support fitted covariate-dependent censoring models through evaluator
  properties for IPCW Brier scores, IBS, time-dependent AUC, IPCW-D, and
  static, time-dependent, and competing-risks concordance. Concordance uses
  subject-specific pair weights. See the
  [conditional IPCW notebook](examples/Conditional_IPCW.ipynb).

### Bug fixes and behavior changes

- Average the IPCW-D mean error over the full test set instead of over the
  observed events only, matching Eq. (5) of Qi et al. (2023). MAE/MSE were
  previously inflated by a factor of `n / n_events`, and RMSE was similarly affected.
- Fix `CopulaGraphic`, dropping the final survival update for Clayton, Gumbel,
  and Frank when observed events and censorings share the last recorded time.

## 2026-10-19: Version 0.9.0

### Key new features

- Add `CompetingRisksEvaluator` for cause-specific CIF predictions, with naive/IPCW
  concordance and AUC, Brier scores and IBS, AJ-based one-calibration, Fine-Gray
  ICI, CR-D/KS calibration, marginal AJ calibration, and CIF/survival plots.
  Support cause-specific scores and explicit equal-weight aggregation.
- Add `AalenJohansenCompetingRisks` and `AalenJohansenMultiState` under
  `SurvivalEVAL.nonparametric_estimator.competing_risks` and
  `SurvivalEVAL.nonparametric_estimator.multi_state`. Support tied updates,
  transition matrices, competing-risk CIF variances, and scalar/array predictions.
  Multi-state fits use aggregated `risk_sets` and `transitions`.
- Add comprehensive single-event and competing-risk notebooks and refresh all
  eleven examples with explanations, plots, and metric interpretation.

### Bug fixes and behavior changes

- Correct single-event K-S D-calibration to fit Kaplan–Meier on CDF probabilities
  `F(t) = 1 - S(t)`, preserving right censoring and completing the step CDF with
  endpoints (0, 0) and (1, 1). Replace the uncensored KS reference p-value with
  an approximate null bootstrap using independent reverse-KM censoring.
  Add `n_resamples` and `seed` controls. Returned empirical distributions and
  plots now use CDF probabilities; inputs remain survival probabilities.
- Use left-limit censoring survival `G(t-)` consistently in IPCW metrics. Original
  events leave reverse-KM risk sets before tied censorings. Reject nonpositive or
  nonfinite censoring probabilities for observations contributing to a score.
- Correct survival ICI to use restricted cubic splines and Efron fitting. Share
  spline, partial-likelihood, baseline, and error-summary utilities with the
  Fine-Gray competing-risk implementation. Validate against R reference fixtures
  with censoring and ties. Constant risks use exact KM/AJ estimates; nonconstant
  designs require distinct knots and an identifiable fit.
- Default single-event and competing-risk one-calibration to
  `adjust_variance=True`, using Greenwood/KM or AJ variances in a grouped Wald
  test. Include events at the target time and return undefined tests when group
  variances are zero. `adjust_variance=False` selects expected-binomial scoring.
- Clamp default single-event and competing-risk evaluation times to prediction
  support. For sample-specific survival grids, use the earliest final grid time.
  Cap automatically generated competing-risk IBS grids at the CIF horizon while
  retaining the requested number of equally spaced points. Explicit unsupported
  competing-risk target times continue to raise errors.
- Support per-sample quantile levels in `QuantileRegEvaluator.km_calibration`,
  with either shared or per-sample event-time quantiles.
- Preserve IPCW defaults and fully observed evaluator shortcuts for Brier scores,
  concordance, and point errors. IPCW AUC still requires training outcomes.
- Correct Simpson integration for survival IBS and share Brier scoring,
  integration, outcome validation, and grouped calibration machinery.

### Performance and organization

- Vectorize competing-risk AJ updates over grouped event counts. Construct
  complete transition matrices on demand; keep multi-state AJ independent of
  competing-risk estimation.
- Validate prediction targets once, batch survival interpolation on shared time
  grids, and reuse the interpolation implementation for sample-specific grids,
  scalar predictions, and quantile calibration. Preserve dtypes and linear tails;
  survival at positive infinity remains zero, including for flat curves.
- Split evaluators into one module per class and standardize method ordering:
  configuration, prediction, discrimination, prediction error, calibration, other
  metrics, plotting, then private helpers.
- Add pytest CI on Python 3.10 and 3.13, plus Ruff, isort, and Black checks.
  Make interval evaluator integration data deterministic and self-contained,
  removing the test suite's dependency on an untracked local CSV.

### Migrating from 0.8.x

Root imports remain the preferred evaluator interface:

```python
from SurvivalEVAL import CompetingRisksEvaluator, SurvivalEvaluator
```

Update imports that used the former module layout:

| Previous import path | Current import path |
| --- | --- |
| `SurvivalEVAL.Evaluator` / `SurvivalEVAL.IntervalCenEvaluator` | `SurvivalEVAL` or `SurvivalEVAL.evaluators` |
| `SurvivalEVAL.Evaluations.Concordance` | `SurvivalEVAL.evaluations.discrimination` |
| `SurvivalEVAL.Evaluations.AreaUnderROCurve` | `SurvivalEVAL.evaluations.discrimination` |
| `SurvivalEVAL.Evaluations.BrierScore` / `MeanError` | `SurvivalEVAL.evaluations.prediction_error` |
| `SurvivalEVAL.Evaluations.DistributionCalibration` / `SingleTimeCalibration` | `SurvivalEVAL.evaluations.calibration` |
| `SurvivalEVAL.Evaluations.OtherMetrics` / `AreaUnderPRCurve` | `SurvivalEVAL.evaluations.others` |
| `SurvivalEVAL.Evaluations.util` | `SurvivalEVAL.evaluations.util` |
| `SurvivalEVAL.NonparametricEstimator.SingleEvent` | `SurvivalEVAL.nonparametric_estimator.single_event` |
| `SurvivalEVAL.NonparametricEstimator.SingleEvent.util` | `SurvivalEVAL.nonparametric_estimator.util` |

- Remove calls to `single_brier_score`. Use an evaluator's `brier_score`, or
  `brier_multiple_points` with one prediction column and a one-element time array.
- The unused `quantile_to_survival` and `predict_multi_probs_from_curve` utilities
  are removed. For matrices of survival predictions, use the evaluator method
  `predict_multi_probabilities_from_curve`; `predict_prob_from_curve` remains
  available for one curve at one time.
- ICI `knots` now specifies the total restricted cubic spline knot count, with a
  minimum of three. Unsupported nonconstant designs raise errors rather than
  silently reducing spline complexity.
- IPCW, ICI, and variance-adjusted one-calibration can produce different numerical
  results from 0.8.x. Recompute stored baselines when upgrading; do not compare
  old and new scores as though their estimation conventions were identical.
- Single-event K-S D-calibration statistics now include the completed upper tail,
  and p-values use 999 bootstrap samples by default. Set `seed` for reproducible
  p-values; increase `n_resamples` for finer resolution.

### Known limitations

- `MultiStateEvaluator` is exported as a scaffold and has no prediction or metric
  methods. The multi-state AJ estimator is implemented; multi-state evaluation
  metrics are not yet available. We will add them in a future release.

## 2026-10-08: Version 0.8.7

1. Handle event-probability boundaries in ICI with a finite complementary log-log transform, preserving original
   probabilities for errors. Constant predictions use Kaplan-Meier calibration; few distinct predictions use smaller
   splines. Nonconstant predictions remain subject to Cox model convergence.
2. Share binning and boundary-safe statistics for right- and interval-censored 1-calibration. Matching boundary
   probabilities contribute zero and contradictions contribute infinity. Insufficient populated bins now return
   a `NaN` p-value instead of raising an exception; detailed output handles tied probabilities without division warnings.
3. Share scalar and vector survival-probability evaluation and define survival at positive infinity as zero for
   predicted curves and nonparametric estimators, including flat tails.
4. Simplify interval D-calibration with probability-bin overlap, handling equal endpoints at zero and one.
   Construct Turnbull estimates directly when all observation intervals intersect, using their common upper endpoint.
5. Handle unbounded prediction intervals in coverage without invalid subtraction: `[inf, inf]` covers no finite event
   and reports infinite width. Linear coverage of right-censored observations uses the limiting overlap fraction as
   the upper bound grows. Interval MAE/MSE/RMSE avoid undefined subtraction while preserving infinite penalties.
6. Add regression coverage for constant and mixed curves, exact boundaries, both interpolation methods, float32 and
   float64 inputs, finite/right-censored/mixed observations, and detailed calibration output. No new dependencies.

## 2026-10-04: Version 0.8.6

1. Add `KaplanMeier(..., reverse=True)` to estimate censoring survival from original event indicators,
   removing original events from the risk set before tied censorings.
2. Use reverse KM consistently for Uno/IPCW concordance, time-dependent IPCW concordance, Brier scores
   (including IBS), and IPCW-D MAE/MSE/RMSE. Mixed event/censoring ties in training data now produce
   corrected censoring probabilities and can change metric values. Weights still use right-continuous
   `G(t)` with the existing extrapolation and zero-survival handling.
3. Add an [example notebook](examples/Reverse_Kaplan_Meier_IPCW.ipynb) explaining the old and corrected
   censoring estimates, event-first risk sets, and their effect on IPCW metrics.

## 2026-09-29: Version 0.8.5

1. Compute IPCW-T surrogate times with sorted training events and suffix sums instead of rescanning the training
   data for each censored test sample, retaining strict later-event selection and exclusion of unsupported times.
2. Aggregate right-censored D-calibration contributions by bin and cumulative tail weights instead of building
   a separate histogram for every sample.
3. Share vectorized event counting across Kaplan-Meier, Nelson-Aalen, and Copula-Graphic estimators, avoiding
   redundant sorting and Python index-building loops while preserving tied-time risk sets.
4. Use direct linear interpolation for AUPRC CDF lookups instead of constructing interpolators for each query,
   retaining the existing quadrature and boundary behavior.
5. Predict conditional interval Brier endpoints in bounded batches instead of evaluating all sample-by-sample
   combinations when only the diagonal probabilities are needed.
6. Add regression coverage for numerical equivalence, probability and interpolation boundaries, tied event times,
   read-only inputs, and bounded endpoint-prediction batches. No public API or dependency changes.

## 2026-09-28: Version 0.8.4

1. Count evaluator time-dependent concordance comparisons using sorted event-time groups and weighted rank queries
   instead of visiting each comparable pair. Counting uses `O(n)` working memory and `O(n log n + n U log(M + 1))`
   time, where `U` is the number of contributing event times and `M` is the largest event group. Counting remains
   quadratic when all event times differ.
2. Use per-group range-sum trees to preserve small concordant and risk-tie weights alongside much larger weights,
   avoiding cancellation from subtracting cumulative totals that include unrelated pairs.
3. Preserve once-per-sample curve prediction, existing interpolation, IPCW weights, strict `tau` truncation,
   tie policies, and the dense risk-matrix API. No public API or dependency changes.
4. Add regression coverage for grouped counting, floating-point tie boundaries, nonfinite risks, independent
   group weights, and small pair weights beside much larger weights.

## 2026-09-09: Version 0.8.3

1. Stream time-dependent concordance predictions one sample at a time instead of constructing dense sample-by-event
   risk matrices, reducing concordance working memory from `O(n²)` to `O(n)` plus `O(k)` temporary interpolation
   storage for a curve with `k` grid points. These bounds exclude stored input curves and IPCW training data.
   Pair counting takes `O(n log n + P)` time for `P` comparable pairs, remaining quadratic in the worst case.
2. Evaluate hazards only at contributing anchor times for each sample, avoiding unnecessary out-of-grid predictions,
   and validate target times consistently in the shared per-sample risk predictor.
3. Update compatibility with the latest dependency versions and Python 3.10+.

## 2026-08-23: Version 0.8.2

1. Replace per-anchor enumeration of right-censored concordance pairs with a coordinate-compressed Fenwick tree,
   reducing the core counting work from quadratic time to `O(n log n)` while retaining `O(n)` storage and avoiding
   repeated candidate and pair-array allocations.
2. Preserve Harrell/Naive, Uno/IPCW, and Margin concordance behavior for symmetric and anchor-only weights, strict
   `tau` truncation, same-time events and censoring, and risk ties within the configured tolerance.
3. Add randomized brute-force equivalence tests for weighted counts and tie tolerance, plus a 50,000-sample
   scalability regression test.

## 2026-08-19: Version 0.8.1

1. Replace repeated multi-time Brier inputs with broadcast views, reuse one-dimensional censoring-survival predictions,
   and accumulate the two error components sequentially with one dense floating-point workspace.
2. Vectorize masked interval-censored Brier reductions and reuse the survival-status matrix for squared errors.
3. Reduce time-dependent concordance work by selecting contributing anchors in linear time, predicting each active
   unique anchor time once, and negating survival risks in place.
4. Reuse interval-concordance contribution matrices and avoid a floating-point tie matrix.
5. Avoid copying compatible NumPy time-point arrays during validation and add peak-allocation, prediction-shape,
   randomized, and result-equivalence regression tests for the optimized paths.
6. Modernize string formatting and type annotations across evaluation modules.
7. Preserve compatible `float32` and `float64` input storage across evaluators, keep event indicators boolean, and
   avoid copying compatible read-only arrays, memory maps, pandas objects, and CPU Torch tensors unless requested,
   while supporting object-backed nullable numeric pandas inputs.

## 2026-06-17: Version 0.8.0

1. Add Antolini-style time-dependent concordance through the lower-level
   `concordance_time_dependent` function and `SurvivalEvaluator.concordance_time_dependent`.
2. Add survival-probability and hazard-rate risk modes for time-dependent concordance, including the
   Gandy-Matcham hazard-rate IPCW usage for crossing-hazards models.
3. Add IPCW weighting, strict before-`tau` anchor filtering, training-data validation, and tie handling for
   time-dependent concordance.
4. Add hazard prediction support and consistent target-time validation for evaluator probability and hazard lookups.
5. Add regression tests for time-dependent pair counting, IPCW weighting, tie policies, `tau` filtering,
   input validation, and evaluator end-to-end behavior.
6. Reconstruct the README metric reference with paper-linked tables covering the documented right-censored,
   interval-censored, helper, and estimator APIs.

## 2026-06-16: Version 0.7.0

1. Add Uno's right-censored concordance index through the `"Uno"` method, with `"IPCW"` kept as an alias.
2. Add `tau` truncation support for right-censored concordance methods, using strict before-`tau` anchor filtering.
3. Improve right-censored concordance pair accounting for Harrell/Naive, Uno/IPCW, and Margin methods, including
   tie handling and final-block IPCW edge cases.
4. Update evaluator concordance wrappers and docstrings to expose the new right-censored concordance options.
5. Add regression tests for Uno/IPCW weighting, `tau` truncation, tie policies, Margin behavior, and evaluator
   forwarding.

## 2026-06-11: Version 0.6.3

1. Fix zero-padding and prediction-input update paths so 1-D survival curves, raw replacements after padding, sample-specific time grids, and row-count mismatches are handled consistently in right- and interval-censored evaluators.
2. Make string option handling case-insensitive across evaluator methods, interpolation choices, Brier score, concordance, calibration, residual, mean-error, and nonparametric estimator settings.
3. Correct boundary handling for censored observations at target times in AUC and right-censored Brier score calculations, and for open-left/closed-right interval-censored Brier score cases.
4. Improve utility behavior for repeated infinite monotonic values, degenerate all-one survival-to-quantile curves, zero-padded probability prediction, and vectorized tail extrapolation for multiple target times.
5. Clean up evaluator prediction input APIs by adding shared `set_prediction_inputs`, refreshing dimension metadata and cached predictions on updates, and accepting list quantile levels.
6. Correct setup license metadata to GPLv3 and align documentation/comments for evaluator, interval-censored, Brier score, and utility behavior.
7. Add regression tests covering the new validation, boundary, zero-padding, quantile, utility, and metric behavior.

## 2026-06-08: Version 0.6.2

1. Improve survival-curve and time-coordinate validation, broadcasting, zero-padding, and monotonicity correction, including isotonic regression support.
2. Fix calibration edge cases for probability-one predictions, uncensored bin sizes, interval-specific limits, and arbitrary D-calibration bin counts.
3. Fix concordance, Brier score, RMST, coefficient of variation, and survival AUPRC behavior for interval-censored data and boundary cases.
4. Correct nonparametric estimator baselines and exact-event handling for Kaplan-Meier, Nelson-Aalen, Copula Graphic, Turnbull, and Fiducial estimators.
5. Improve evaluator input validation and defaults for prediction intervals, missing training data, duplicated time coordinates, and scikit-survival probability curves.
6. Clarify event-indicator terminology, API documentation, and code comments throughout the package.
7. Add regression tests for the corrected metrics, evaluators, utility functions, and nonparametric estimators.

## 2026-01-22: Version 0.6.1

1. Add a version of Concordance index for interval censoring based on comparable pairs only, just like Harrell's C for right censoring.
2. Added Fiducial estimator for interval censored data. This haven't been integrated into the Evaluator class yet.
3. Bug fixes for Distribution Calibration (for interval censoring), and coverage (for interval censoring).

## 2025-11-04: Version 0.6.0

1. Add IntervalCenEvaluator.py for interval censoring evaluation. The new features include:
   - Concordance index for interval censoring
   - Brier score (three versions) for interval censoring
   - Integrated Brier score (three versions) for interval censoring
   - Calibration metrics (1-calibration, d-calibration) for interval censoring
   - MAE/MSE/RMSE for interval censoring
   - Coverage for interval censoring
   - Inclusion rate for interval censoring
   - Newly proposed KSD-calibration for both right and interval censoring
   - Survival AUPRC for both right and interval censoring
   - CRPS (degenerated version of interval Brier score) for both right and interval censoring
2. Implement other metrics (from literature) that are currently not integrated in the Evaluator classes, including:
   - Coefficient of variation (CoV)
   - Calibration slope (for both right and interval censoring)
3. Add converter to use the mid-point imputation for interval censored data to convert to right censored data for evaluation purpose.
4. Add plot support for calibration metrics, integrated Brier score, for both right and interval censoring.
5. Remove the reference of old Turnbull estimator, implement a new class TurnbullEstimatorLifelines based on the lifelines package.
6. Update test scripts for the new features.

## 2025-09-09: Version 0.5.1

1. Fix bugs for quantile regression evaluator

## 2025-09-08: Version 0.5.0

1. Add interval censoring support for the evaluation.
2. Add log rank test for point evaluation.

## 2025-09-08: Version 0.4.8

1. Downgrade the dependencies in setup.py, requirements.txt to improve compatibility with older versions of other packages.

## 2025-08-30: Version 0.4.7

1. Update dependencies in setup.py, requirements.txt
2. Generate pyproject.toml for the package
3. Minor function rename
4. Adding more interval censoring metrics, and testing them

## 2025-08-13: Version 0.4.6

1. Add warning message for AUROC (when all positive or all negative labels).
2. Add Turnbull estimator.
3. Format the comment and docstring for the package.
4. Add d-calibration and 1-calibration for interval censoring

## 2025-07-26: Version 0.4.5

1. Bug fixed for Deviance residual
2. Bug fixed for Pchip interpolator
3. Add log-rank test

## 2025-07-12: Version 0.4.4

1. Drop the use of `numpy.trapz` and `numpy.trapzoid` in the package, use `scipy.integrate.trapzoid` instead.

## 2025-06-24: Version 0.4.3

1. Clean up the deprecated code and files.
2. Improve code efficiency for the evaluation.
3. Add residuals (Cox-Snell, modified Cox-Snell, Martingale, Deviance) for the evaluation.
4. Add NA estimator for the evaluation.
5. Add Copula Graphic estimators
6. Update readme

## 2025-06-23: Version 0.4.2

1. Add graphical calibration plot and integrated calibration index (ICI) for the evaluation.
2. Minor improvements for calculating the median survival time

## 2025-03-05: Version 0.4.1

Add copyright disclaimer for two functions in the `SurvivalEVAL/Evaluation/Concordance.py` file.

## 2025-02-24: Version 0.4.0

1. Add restricted mean survival time (RMST) for the evaluation.
2. Improve computational cost for mean survival time
3. Change the default parameter/behavior for MSE/MAE/RMSE
4. Change the warning message for the IPCW related evaluation

## 2024-09-26: Version 0.3.0

Add the truncated MAE/MSE score.
The details can be found in this [paper](https://ojs.aaai.org/index.php/AAAI-SS/article/view/27716).

## 2024-07-16: Version 0.2.7

1. Bug fix for the QuantileEvaluator.

## 2024-07-02: Version 0.2.6

1. Add the sanity check for the input survival curve.
Now the Evaluator will automatically add time zero if the survival curve does not start from time zero.

## 2024-06-20: Version 0.2.5

1. Downgrade many dependencies to improve the compatibility with the older versions of the other packages.
2. Remove the `torchvision` and `torchaudio` dependencies.

## 2024-06-13: Version 0.2.4

Fix the no module found error in the package.

## 2024-06-13: Version 0.2.3

Fix the dependency issues. Remove the `python` version and `jupyter` in the requirements.txt file.

## 2024-06-13: Version 0.2.2

Improve the readme files in the distribution package

## 2024-06-13: Version 0.2.1

Format the package to prepare for the official PyPI submission

## 2024-06-12: Version 0.2.0

1. Add the single time evaluator class
2. minor revision for AUC
3. minor changes for Brier score if the training information is not available
4. remove unnecessary dependencies, keep the main package as light as possible

## 2024-04-28

Add the non-IPCW-weighted Brier score and IBS.

## 2024-03-13

Remove the `rpy2` dependency. Now the package is pure python.
