# Pennsylvania’s Rental Affordability Divide

Predicting rent burden across communities.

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

Python setup and the initial data collector are implemented locally. The collector has not yet downloaded tract data; an activated Census API key is required. Model development has not started.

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

The target will be calculated during preprocessing as:

`100 * (B25070_007E + B25070_008E + B25070_009E + B25070_010E) / (B25070_001E - B25070_011E)`

Exclude invalid/nonpositive denominators and treat Census special missing-value codes as missing before calculation. Do not use the target ingredients as model inputs. Preserve geography codes as strings to retain leading zeroes. The retained margins of error require assessment during preprocessing; the collector does not yet calculate uncertainty for derived percentages.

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

Invalid targets are excluded; missing features remain missing for later training-only imputation. No survey-reliability threshold has yet been applied, and derived-rate uncertainty still needs assessment. Review small denominators and margins of error before modeling. When loading processed files, preserve GEOID, state, county, tract, and county_fips as strings.

Tests use explicitly synthetic rows to check arithmetic and edge cases. Passing these checks does not establish the quality of real Census data. Training and the app will be added after the actual dataset is reviewed.

### Setup assistance log

AI assisted with the Python environment, initial collector, and setup documentation. Variable identifiers were checked against Census metadata. The actual data download and preprocessing remain pending.

AI also assisted with the preparation script and five synthetic-data checks. Actual tract collection and empirical data review remain pending activation of a Census API key.

### Troubleshooting API access

Run `python src/collect_data.py --check-key` to test a small Pennsylvania request before downloading tract data. Paste only the API key code from the Census email at the hidden prompt, not the activation URL. The script distinguishes Census missing-key and invalid-key pages from unrelated non-JSON responses, and never prints the key or response URL. A successful key check does not download or save tract data.
