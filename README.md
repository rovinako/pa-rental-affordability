# Pennsylvania’s Rental Affordability Divide

Predicting rent burden across communities — a CMPSC 445 machine learning project.

## Research question

Which community characteristics predict the percentage of renter households spending at least 30% of their income on rent and utilities across Pennsylvania census tracts?

## Planned scope

- Use one consistent release of U.S. Census American Community Survey five-year estimates.
- Calculate rent burden from table B25070, excluding households for which the rent-to-income percentage cannot be computed.
- Explore income, rent, employment, education, and housing characteristics.
- Compare multiple linear regression, decision tree regression, and random forest regression against a training-mean baseline.
- Evaluate with MAE, RMSE, and R-squared, holding out counties to assess geographic generalization.
- Analyze geographic affordability gaps and model limitations.
- Build a hosted web app that runs the trained model on a community profile.

K-means clustering is an optional extension.

## Interpretation

The project measures community-level disparities during the selected survey period. Predictions are not forecasts of future rents or assessments of individual households. Associations do not establish causation. Survey uncertainty and possible bias will be discussed in the report.

## Deliverables

- Documented source code and reproducible data preparation
- Model evaluation and polarization analysis
- Hosted prediction application
- Project report, including AI usage disclosure
- 1–2 minute demonstration video

## Status

Planning and repository setup. Data collection and model development have not started.

## AI assistance

AI has assisted with topic selection, project planning, and this initial repository documentation. The final report will document subsequent AI assistance and the team’s verification work.
