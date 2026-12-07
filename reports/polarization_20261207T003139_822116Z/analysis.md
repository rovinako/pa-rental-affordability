# Polarization analysis: Pennsylvania rental affordability

## Definition and scope

We define polarization operationally as geographic disparity in rent burden. The main measure is the difference between the 90th and 10th percentiles of observed tract rent-burden rates. This measures dispersion, not bimodality, ideological disagreement, or change over time. Each tract has equal weight for this measure.

The outcome covers cash-rent households with a computable rent-to-income percentage. Households with no computed ratio are excluded from the denominator. This is a community-level analysis of the 2020–2024 ACS five-year period, not a forecast or an assessment of individual renters.

## Affordability gap

Across 3,385 usable tracts in 67 counties, P10 is 22.15% and P90 is 69.59%, a gap of **47.44 percentage points**. The median tract rate is 45.60%.

The equal-tract mean is 46.08%. Weighting each tract by its estimated number of eligible renter households instead gives 48.22%. These answer different questions: the average tract versus the aggregate share among eligible households in retained tracts. The latter is derived from tract estimates, not the separately published state estimate.

Restricting to 2,942 tracts with at least 100 eligible renter households gives P10 24.76%, P90 68.66%, and a gap of **43.89 points**. The 100-household threshold is exploratory and does not certify reliability; these are estimated population counts, not survey sample sizes.

![Distribution of observed burden](burden_distribution.png)

## Model reliance and observed associations

Feature importance uses the already-selected Random Forest on its original held-out counties. We shuffled one feature at a time, repeated 30 times, and measured the increase in MAE. Models and parameters were not changed. These post-evaluation results must not be used to retune on this test set.

- Median gross rent: mean test MAE increase 1.748 points; permutation SD 0.164.
- Poverty rate: mean test MAE increase 1.205 points; permutation SD 0.200.
- Median household income: mean test MAE increase 0.544 points; permutation SD 0.122.
- Bachelor's degree or higher: mean test MAE increase 0.136 points; permutation SD 0.054.
- Unemployment rate: mean test MAE increase 0.063 points; permutation SD 0.054.
- Housing vacancy rate: mean test MAE increase -0.006 points; permutation SD 0.051.
- Renter share of occupied homes: mean test MAE increase -0.069 points; permutation SD 0.065.

![Permutation importance](feature_importance.png)

Permutation importance has no positive/negative relationship direction. To describe direction separately, the following are pairwise-complete Spearman rank correlations with observed burden, across all usable tracts. They are unadjusted associations, not model effects or causal estimates:

- Median household income: rho -0.248, using 3,363 tracts.
- Median gross rent: rho 0.126, using 3,261 tracts.
- Unemployment rate: rho 0.199, using 3,384 tracts.
- Poverty rate: rho 0.299, using 3,385 tracts.
- Bachelor's degree or higher: rho -0.092, using 3,385 tracts.
- Renter share of occupied homes: rho 0.210, using 3,385 tracts.
- Housing vacancy rate: rho 0.060, using 3,385 tracts.

![Observed feature groups](feature_group_comparison.png)

## Limitations, bias, and ethical use

The selected full-sample model (random_forest) has test R² of 0.067 and MAE of 13.81 percentage points. Interpret feature rankings in light of this predictive performance. Correlated inputs can share or obscure importance. Shuffling correlated inputs can also create implausible combinations. Repetition SD describes shuffling variability only, not survey or population uncertainty.

ACS values are estimates with sampling error. Component margins of error have been preserved, but uncertainty for derived rates and quantile gaps has not been calculated. Small renter denominators can amplify unstable rates. Missing values and excluded undefined ratios may produce selection bias. County-based holdout reduces local overlap but does not remove all spatial dependence; one split may not generalize to every county.

Income, poverty, employment, and education describe broader tract populations, not necessarily the renter population. Aggregate associations cannot establish individual household relationships (the ecological fallacy). Median income and rent also contain top-coded values. Vacancy includes seasonal and other non-rental housing and is not a direct measure of homes available to renters. Five-year pooling obscures recent changes, and this single period cannot establish that disparity is growing.

Potential confounders include household composition, student populations, housing subsidies, local supply constraints, and employment markets. The analysis does not identify causal effects: changing an input in an app does not show what a policy intervention would accomplish.

Use the app for educational exploration. Do not label communities as inherently undesirable or use its predictions to screen renters, set individual rents, allocate benefits, or deny housing. Provide the data period, geographic scope, and model error with predictions. Avoid ranking small areas as definitively best or worst without uncertainty analysis.

## Reproducibility and next work

Training source: `training_20261207T002428_650958Z`. Source hashes, model hashes, and analysis settings are in `analysis_manifest.json`. Numerical outputs accompany this draft as CSVs. The team should review the interpretation before incorporating it into the final report. The web application, final report, and demo remain outstanding.

AI assisted with analysis code, chart generation, tests, and this draft. The team must document its own review and interpretation.

## Sources

- [Census ACS 2024 five-year data](https://api.census.gov/data/2024/acs/acs5.html)
- [Rent-to-income categories, B25070](https://api.census.gov/data/2024/acs/acs5/groups/B25070.html)
- [Scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)
