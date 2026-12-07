# Interpretation for the initial analysis run

This discussion accompanies `analysis.md` and the numerical outputs from `polarization_20261207T003139_822116Z`. It is a draft for the team to review, not a completed final report.

## What the affordability gap means

The 10th-percentile tract has a rent-burden rate of 22.14%, while the 90th-percentile tract has a rate of 69.59%. The 47.44-percentage-point difference shows substantial geographic variation in the estimates. It is not a claim of statistical significance: we have not propagated ACS sampling uncertainty into the quantiles. The histogram has a broad central concentration rather than two clearly separated groups, so the project's definition of polarization should remain geographic disparity.

Removing 443 tracts with fewer than 100 eligible renter households reduces the gap to 43.89 points. This indicates that small-denominator tracts contribute to the observed spread, but a large descriptive gap remains in the restricted population. It does not prove the remaining estimates are reliable or establish how much of the spread is sampling noise.

## Intuitive relationships

The bottom household-income quartile has median observed tract rent burden of 53.96%, compared with 41.13% in the top income quartile. The bottom poverty-rate quartile has a median burden of 40.29%, compared with 54.82% in the top poverty-rate quartile. Those directions are consistent with the expectation that fewer financial resources are associated with greater housing-cost pressure. These are unadjusted comparisons between communities; they do not measure what would happen if a household's income or a community's poverty rate changed.

Unemployment also has a positive unadjusted association with burden. Education has a weak negative association. Because these variables overlap with other socioeconomic characteristics, neither association should be treated as an independent causal effect.

## Surprising or less straightforward findings

Median gross rent is the most important input to the selected forest, even though its unadjusted rank correlation with burden is only 0.126. Poverty's unadjusted correlation is stronger (0.299), but its permutation importance ranks second. Correlation and model reliance measure different things: rent may help predict outcomes in combination with other inputs or through nonlinear patterns. That is a plausible interpretation, not a causal mechanism demonstrated by this analysis. Expensive places can also have higher incomes, so rent alone is not affordability.

Renter share has a positive unadjusted rank correlation with burden (0.210), yet shuffling it slightly improves the full-sample forest's test MAE on average. Its mean permutation importance is -0.069 points, close to the permutation variability. Vacancy importance is also near zero. This suggests limited incremental usefulness to this model on this holdout, not that these characteristics have no real-world importance. The restricted-sample forest gives renter share a small positive importance, which further cautions against treating the sign as a substantive conclusion.

The same three features—rent, poverty, and household income—lead the permutation ranking in both model scenarios. Their predictive relevance is more consistent here than the smaller rankings. Still, the selected model explains little held-out variation (R² approximately 0.067 in the full scenario), so conclusions should remain modest.

## What the report should conclude

The project demonstrates measurable variation in estimated rent burden and a reproducible machine learning workflow. Community rent levels and socioeconomic characteristics provide some predictive information, but the model leaves most variation unexplained. Additional renter-specific variables, explicit survey uncertainty analysis, and evaluation across additional geographic splits would be useful future work. Future modeling must preserve a fresh evaluation set rather than repeatedly tune against the test results already inspected.

The limitations, bias discussion, ethical-use restrictions, and AI disclosure in `analysis.md` should accompany these findings. AI assisted in drafting this interpretation; the team should verify and revise it in its own voice.
