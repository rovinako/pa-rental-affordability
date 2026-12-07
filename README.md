# Pennsylvania’s Rental Affordability Divide

Predicting rent burden across communities.

**Live app:** [The Rent Divide](https://pa-rental-affordability.streamlit.app/)

Explore the dashboard and run predictions in your browser without an account or API key. See [web app instructions](WEB_APP.md) for local setup and hosting details.

## Research question

Which community characteristics predict the percentage of renter households spending at least 30% of their income on rent and utilities across Pennsylvania census tracts?

## Project scope

- Use the 2024 U.S. Census American Community Survey five-year estimates (2020–2024).
- Calculate rent burden from table B25070, excluding households for which the rent-to-income percentage cannot be computed.
- Explore income, rent, employment, education, and housing characteristics.
- Compare multiple linear regression, decision tree regression, and random forest regression against a training-mean baseline.
- Evaluate with MAE, RMSE, and R-squared, holding out counties to assess geographic generalization.
- Analyze geographic affordability gaps and model limitations.
- Build a hosted web app that runs the trained model on a community profile.

## Interpretation

The project measures community-level disparities during the selected survey period. Predictions are not forecasts of future rents or assessments of individual households. Associations do not establish causation. The report discusses survey uncertainty and possible bias.

## Deliverables

- Documented source code and reproducible data preparation
- Model evaluation and polarization analysis
- Hosted prediction application
- [Final project report (Word)](reports/Pennsylvania_Rental_Affordability_Report.docx), including AI usage disclosure
- 1–2 minute demonstration video

## Status

Data collection, preparation, model comparison, polarization analysis, and the hosted web application are complete. The dataset contains 3,385 usable Pennsylvania tracts; 61 tracts were excluded because their rent-burden denominator was zero. The shared report includes the live app link and showcase screenshot. Tedi is preparing the 1–2 minute demonstration video. The final report is included in this repository; the demonstration video will be added when complete.

## AI assistance


## Python setup

Use Python 3.13 (tested) and regular `.py` scripts. From this repository folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/collect_data.py --metadata-only
python src/collect_data.py
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell.

Request a key at https://api.census.gov/data/key_signup.html and activate it using the Census email. The collector prompts for the key without displaying it; it also supports the `CENSUS_API_KEY` environment variable. Do not put the key in source code or commit it.

## Data collection

The collector uses the **2020–2024 ACS five-year release**, not a single-year snapshot. It downloads all Pennsylvania census tracts, 21 estimates, and their 21 margins of error. Each successful run creates a separate timestamped folder under `data/raw/` containing raw JSON, CSV, official variable metadata, and a provenance manifest. Generated downloads are excluded from Git.

The preparation script calculates the target as:

`100 * (B25070_007E + B25070_008E + B25070_009E + B25070_010E) / (B25070_001E - B25070_011E)`

Exclude invalid/nonpositive denominators and treat Census special missing-value codes as missing before calculation. Do not use the target ingredients as model inputs. Preserve geography codes as strings to retain leading zeroes. The retained margins of error are saved for review; the project does not calculate uncertainty for derived percentages.

After a successful download, run:

```sh
python src/prepare_data.py
python -m unittest discover -s tests -v
```

The preparation script uses the most recent collector download, or accepts `--input data/raw/<download-folder>/tracts.csv`. It writes a new timestamped folder in `data/processed/` with:

- `tracts_clean.csv`: geography identifiers, seven candidate features, and the target.
- `data_dictionary.csv`: variable roles, units, and formulas.
- `quality.csv`: target denominator, usability flag, missing-feature count, and original component margins of error for every input tract.
- `quality_report.json`: exclusions, sentinel counts, feature missingness, source path, and limitations.

Invalid targets are excluded; missing features remain missing for later training-only imputation. The main analysis retains all usable tracts; a sensitivity analysis also uses tracts with at least 100 eligible renter households. This cutoff is not an official survey-reliability threshold. Derived-rate uncertainty remains a limitation. When loading processed files, preserve GEOID, state, county, tract, and county_fips as strings.

Tests use explicitly synthetic rows to check arithmetic and edge cases. Passing these checks does not establish the quality of real Census data. Training, evaluation, and the hosted app are complete.

### Setup assistance log

Historical setup notes below describe the early development stage. Data collection, preprocessing, training, and deployment are now complete.

AI assisted with the Python environment, initial collector, and setup documentation. Variable identifiers were checked against Census metadata. The actual data download and preprocessing remain pending.

AI also assisted with the preparation script and five synthetic-data checks. Actual tract collection and empirical data review remain pending activation of a Census API key.

### Troubleshooting API access

Run `python src/collect_data.py --check-key` to test a small Pennsylvania request before downloading tract data. Paste only the API key code from the Census email at the hidden prompt, not the activation URL. The script distinguishes Census missing-key and invalid-key pages from unrelated non-JSON responses, and never prints the key or response URL. A successful key check does not download or save tract data.

## Model training

```sh
python -m pip install -r requirements.txt
python src/train_model.py
```

The script reserves 20% of counties (seed 42) for final testing and uses five-fold county-grouped cross-validation on the remaining counties. Median imputation is fitted inside each pipeline and fold. It compares a training-mean baseline, multiple linear regression, a tuned decision tree, and a tuned random forest. Selection uses cross-validation MAE, not test performance. Scores are unweighted across tracts, with MAE/RMSE in percentage points.

Two scenarios share the same county assignment: all usable tracts, and tracts with at least 100 renter households with computable rent-to-income percentages. This exploratory threshold is not an official Census reliability rule. `common_test_sensitivity.csv` evaluates both scenarios on the same >=100-renter test tracts, separating the effect of retraining from a changed evaluation population.

Each run writes a timestamped folder under `reports/` with model comparisons, full tuning results, test predictions, split assignments, data hashes, and selected pipelines. Pipelines are trained only on the training counties and saved as `.joblib` files. The two original selected models are tracked in `reports/training_20261207T002428_650958Z/` so the app runs after cloning. Newly generated model files remain ignored by Git. Only load model files you trust. Do not retune repeatedly against the reported holdout scores. Geographic correlation across county boundaries and ACS survey uncertainty remain limitations.

AI assisted with this training implementation and its validation checks. Model selection and results should be reviewed by both team members before inclusion in the final report.

## Initial training results

Run: `reports/training_20261207T002428_650958Z/`. The county holdout contains 677 tracts across 14 counties; training contains 2,708 tracts across 53 counties.

Random Forest was selected by grouped cross-validation (MAE 12.982 percentage points). On the held-out all-usable test set, MAE was 13.806 for Random Forest, 13.451 for Linear Regression, 14.314 for Decision Tree, and 14.627 for the mean baseline. The selected forest's RMSE was 18.215 and R-squared was 0.067. Linear Regression performed slightly better on this particular test set; this does not change the selection made from cross-validation.

After excluding tracts with fewer than 100 eligible renter households, the selected forest's test MAE was 12.165, RMSE 15.709, and R-squared 0.113. This uses a different test population. On the identical 569 >=100-renter test tracts, forest MAE changed from 12.370 (trained on all usable training tracts) to 12.165 (trained only on >=100-renter training tracts). Thus most of the apparent improvement in the headline sensitivity score reflects which tracts are evaluated, with a smaller improvement from retraining.

These results indicate modest predictive performance, not a highly accurate model or causal explanation. Twelve automated checks passed, and reloaded saved pipelines reproduced the stored test predictions. Survey uncertainty, top-coded medians, and sensitivity to the county split remain limitations.

## Polarization analysis

```sh
python src/analyze_polarization.py
```

The script verifies input hashes against the training run, measures equal-tract P90–P10 affordability gaps, compares the >=100-eligible-renter sensitivity population, and measures held-out permutation importance without refitting models. It creates three labeled charts, descriptive feature comparisons, a draft analysis, and reproducibility metadata.

Initial results are in [the analysis draft](reports/polarization_20261207T003139_822116Z/analysis.md) and [interpretation notes](reports/polarization_20261207T003139_822116Z/interpretation.md). The observed P90–P10 gap is 47.44 percentage points across all usable tracts and 43.89 in the restricted sample. Rent, poverty, and household income lead the forest's importance ranking in both scenarios. These findings describe disparity and model reliance, not causation or proof of two separate clusters.

The analysis script needs the cleaned local data and matching training artifacts. To reproduce the analysis on a new machine, run collection, preparation, training, and analysis in that order. To use the dashboard, the included models and reports are sufficient; no data collection or API key is needed. See [WEB_APP.md](WEB_APP.md).
