"""Clean a collector download without modifying its raw files.

Usage: python src/prepare_data.py --input data/raw/<download-folder>/tracts.csv
With no --input, use the most recent collector download.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import pandas as pd

try:
    from .collect_data import ESTIMATES, VARIABLES, ROOT, validate_rows
except ImportError:
    from collect_data import ESTIMATES, VARIABLES, ROOT, validate_rows


# Explicit feature list: identifiers, target ingredients and quality fields are
# deliberately excluded so a later training script cannot learn the answer.
FEATURES = ["median_household_income", "median_gross_rent", "unemployment_pct",
            "poverty_pct", "bachelors_or_higher_pct", "renter_occupied_pct",
            "vacant_housing_pct"]
TARGET = "rent_burden_pct"
DEFINITIONS = {
    "median_household_income": ("2024 dollars/year", "B19013_001E", "Median income of all households"),
    "median_gross_rent": ("dollars/month", "B25064_001E", "Median gross rent, including utilities"),
    "unemployment_pct": ("percent", "100 * B23025_005E / B23025_003E", "Unemployed share of civilian labor force"),
    "poverty_pct": ("percent", "100 * B17001_002E / B17001_001E", "Below-poverty share of people with determined poverty status"),
    "bachelors_or_higher_pct": ("percent", "100 * sum(B15003_022E..025E) / B15003_001E", "Bachelor's or higher share of adults aged 25+"),
    "renter_occupied_pct": ("percent", "100 * B25003_003E / B25003_001E", "Renter share of occupied housing units"),
    "vacant_housing_pct": ("percent", "100 * B25002_003E / B25002_001E", "Vacant share of all housing units; includes seasonal vacancies"),
    TARGET: ("percent", "100 * sum(B25070_007E..010E) / (B25070_001E - B25070_011E)", "Rent burden among cash-rent households with computable rent-to-income percentage"),
}


def percentage(numerator, denominator):
    """Undefined denominators and impossible proportions remain missing."""
    valid = denominator.gt(0) & numerator.ge(0) & numerator.le(denominator)
    return (100 * numerator / denominator.where(valid)).where(valid)


def prepare(raw):
    validate_rows([raw.columns.tolist(), *raw.values.tolist()])
    numeric = raw[VARIABLES].apply(pd.to_numeric, errors="coerce")
    # All selected quantities are nonnegative. Negative Census sentinels must
    # never become real income values, counts, or margins of error.
    numeric = numeric.mask(numeric.lt(0))
    result = raw[["NAME", "state", "county", "tract"]].copy()
    result.insert(0, "GEOID", raw.state + raw.county + raw.tract)
    result["county_fips"] = raw.state + raw.county
    result["median_household_income"] = numeric.B19013_001E
    result["median_gross_rent"] = numeric.B25064_001E
    for name, numerator, denominator in [
        ("unemployment_pct", "B23025_005E", "B23025_003E"),
        ("poverty_pct", "B17001_002E", "B17001_001E"),
        ("renter_occupied_pct", "B25003_003E", "B25003_001E"),
        ("vacant_housing_pct", "B25002_003E", "B25002_001E"),
    ]:
        result[name] = percentage(numeric[numerator], numeric[denominator])
    degree_codes = [f"B15003_{n:03}E" for n in range(22, 26)]
    result["bachelors_or_higher_pct"] = percentage(
        numeric[degree_codes].sum(axis=1, min_count=4), numeric.B15003_001E
    )
    burden_codes = [f"B25070_{n:03}E" for n in range(7, 11)]
    denominator = numeric.B25070_001E - numeric.B25070_011E
    result[TARGET] = percentage(numeric[burden_codes].sum(axis=1, min_count=4), denominator)
    valid_target = result[TARGET].notna()
    quality = result[["GEOID"]].copy()
    quality["computable_renter_households"] = denominator
    quality["target_usable"] = valid_target
    quality["missing_feature_count"] = result[FEATURES].isna().sum(axis=1)
    for code in VARIABLES:
        if code.endswith("M"):
            quality[code] = numeric[code]
    summary = {
        "input_rows": len(raw), "retained_rows": int(valid_target.sum()),
        "excluded_invalid_target": int((~valid_target).sum()),
        "negative_sentinel_counts": {c: int(pd.to_numeric(raw[c], errors="coerce").lt(0).sum()) for c in ESTIMATES},
        "missing_features_retained": {c: int(result.loc[valid_target, c].isna().sum()) for c in FEATURES},
        "features": FEATURES, "target": TARGET,
        "notes": ["Missing features retained for training-only imputation; no imputation performed here.",
                  "Margins of error preserved in quality.csv; derived-rate uncertainty has not been calculated.",
                  "No reliability threshold applied: review small denominators and margins of error before modeling."]
    }
    return result.loc[valid_target].copy(), quality, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    source = args.input
    if source is None:
        files = sorted((ROOT / "data/raw").glob("acs2024_pa_*/tracts.csv"))
        if not files:
            raise RuntimeError("No Census download found. Run src/collect_data.py with an activated API key first.")
        source = files[-1]
    # Read every raw value as text to preserve geography codes and sentinels.
    raw = pd.read_csv(source, dtype=str, keep_default_na=False)
    clean, quality, summary = prepare(raw)
    if clean.empty:
        raise RuntimeError("No usable target values remain. Review the raw data; no processed files written.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    destination = ROOT / "data/processed" / f"acs2024_pa_{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    clean.to_csv(destination / "tracts_clean.csv", index=False)
    quality.to_csv(destination / "quality.csv", index=False)
    summary["raw_source"] = str(source.resolve())
    (destination / "quality_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dictionary = [{"column": c, "role": "target" if c == TARGET else "feature",
                   "units": units, "formula_or_source": formula, "description": description}
                  for c, (units, formula, description) in DEFINITIONS.items()]
    for c in ["GEOID", "NAME", "state", "county", "tract", "county_fips"]:
        dictionary.append({"column": c, "role": "identifier", "units": "text",
                           "formula_or_source": "Census geography", "description": "Identification/grouping only; exclude from model inputs"})
    pd.DataFrame(dictionary).to_csv(destination / "data_dictionary.csv", index=False)
    print(f"Retained {len(clean):,} of {len(raw):,} tracts. Saved to {destination}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
