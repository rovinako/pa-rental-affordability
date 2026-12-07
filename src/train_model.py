"""Compare regression models using a fixed county holdout and grouped CV.

Run: python src/train_model.py
Outputs go to a new reports/training_<UTC timestamp>/ directory.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

try:
    from .prepare_data import FEATURES, TARGET, ROOT
except ImportError:
    from prepare_data import FEATURES, TARGET, ROOT

SEED = 42


def split_counties(data):
    """Select counties once, before filtering the sensitivity population."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(data, groups=data.county_fips))
    assert not set(data.iloc[train].county_fips) & set(data.iloc[test].county_fips)
    return sorted(data.iloc[train].county_fips.unique()), sorted(data.iloc[test].county_fips.unique())


def candidates():
    specs = {
        "mean_baseline": (DummyRegressor(strategy="mean"), {}),
        "linear_regression": (LinearRegression(), {}),
        "decision_tree": (DecisionTreeRegressor(random_state=SEED), {
            "model__max_depth": [3, 6, 10], "model__min_samples_leaf": [10, 30]}),
        "random_forest": (RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1), {
            "model__max_depth": [8, None], "model__min_samples_leaf": [5, 15]}),
    }
    return {name: (Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler() if name == "linear_regression" else "passthrough"),
        ("model", model),
    ]), grid) for name, (model, grid) in specs.items()}


def metrics(actual, predicted):
    return {"mae_pp": float(mean_absolute_error(actual, predicted)),
            "rmse_pp": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="A processed folder containing tracts_clean.csv and quality.csv")
    args = parser.parse_args()
    source = args.input
    if source is None:
        files = sorted((ROOT / "data/processed").glob("acs2024_pa_*/tracts_clean.csv"))
        if not files:
            parser.error("No cleaned dataset found; run prepare_data.py first.")
        source = files[-1].parent
    types = {name: str for name in ["GEOID", "state", "county", "tract", "county_fips"]}
    data = pd.read_csv(source / "tracts_clean.csv", dtype=types)
    quality = pd.read_csv(source / "quality.csv", dtype={"GEOID": str})
    data = data.merge(quality[["GEOID", "computable_renter_households"]], on="GEOID", validate="one_to_one", how="left")
    if data.GEOID.duplicated().any() or data.county_fips.isna().any():
        raise ValueError("Invalid or duplicate geography identifiers.")
    if data[TARGET].isna().any() or not data[TARGET].between(0, 100).all():
        raise ValueError("Targets must be nonmissing percentages between zero and 100.")
    if data.computable_renter_households.isna().any():
        raise ValueError("Missing denominator in quality data.")
    train_counties, test_counties = split_counties(data)
    out = ROOT / "reports" / datetime.now(timezone.utc).strftime("training_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True)
    manifest = {
        "seed": SEED, "train_counties": train_counties, "test_counties": test_counties,
        "features": FEATURES, "target": TARGET, "selection": "Lowest mean 5-fold county-grouped CV MAE; test metrics not used for selection",
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "data_hashes": {f: hashlib.sha256((source / f).read_bytes()).hexdigest() for f in ["tracts_clean.csv", "quality.csv"]},
        "input_folder": source.name,
        "notes": ["Unweighted tract-level metrics; no population weighting.",
                  "20% of counties, not necessarily 20% of tracts, reserved for testing.",
                  "Neighboring counties can still be spatially correlated.",
                  "Sensitivity threshold 100 is exploratory, not an official survey reliability cutoff.",
                  "Income/rent top-coded medians retained as supplied; derived survey uncertainty not modeled.",
                  "Predictions evaluated without clipping; out-of-range predictions counted."]}
    scores, predictions, sensitivity = [], [], []
    selected = {}
    # Apply the same county split in both scenarios, then independently tune on
    # each training population. Never filter/reselect counties based on scores.
    for scenario, threshold in [("all_usable", 0), ("at_least_100_renters", 100)]:
        subset = data[data.computable_renter_households.ge(threshold)].copy()
        train = subset[subset.county_fips.isin(train_counties)]
        test = subset[subset.county_fips.isin(test_counties)]
        if train.county_fips.nunique() < 5 or len(test) < 2:
            raise ValueError("Insufficient counties or test rows for grouped evaluation.")
        folds = list(GroupKFold(n_splits=5).split(train, groups=train.county_fips))
        for a, b in folds:
            assert not set(train.iloc[a].county_fips) & set(train.iloc[b].county_fips)
        cv_rows, fits = [], {}
        for name, (pipeline, grid) in candidates().items():
            print(f"{scenario}: tuning {name}...", flush=True)
            search = GridSearchCV(pipeline, grid, scoring="neg_mean_absolute_error", cv=folds,
                                  n_jobs=2, refit=True, error_score="raise")
            search.fit(train[FEATURES], train[TARGET])
            fits[name] = search.best_estimator_
            row = {"scenario": scenario, "model": name, "train_rows": len(train), "test_rows": len(test),
                   "cv_mae_pp": float(-search.best_score_),
                   "cv_mae_std_pp": float(search.cv_results_["std_test_score"][search.best_index_]),
                   "best_params": json.dumps(search.best_params_, sort_keys=True)}
            cv_rows.append(row)
            pd.DataFrame(search.cv_results_).to_csv(out / f"{scenario}_{name}_cv.csv", index=False)
        # Freeze selection before accessing holdout outcomes.
        winner = min(cv_rows, key=lambda row: row["cv_mae_pp"])["model"]
        selected[scenario] = winner
        joblib.dump(fits[winner], out / f"{scenario}_selected_model.joblib")
        for row in cv_rows:
            model = fits[row["model"]]
            pred = model.predict(test[FEATURES])
            row.update({"test_" + k: v for k, v in metrics(test[TARGET], pred).items()})
            row["train_mae_pp"] = float(mean_absolute_error(train[TARGET], model.predict(train[FEATURES])))
            row["outside_0_100"] = int(((pred < 0) | (pred > 100)).sum())
            row["selected_by_cv"] = row["model"] == winner
            scores.append(row)
            prediction = test[["GEOID", "county_fips", TARGET, "computable_renter_households"]].copy()
            prediction["prediction"] = pred
            prediction["scenario"], prediction["model"] = scenario, row["model"]
            predictions.append(prediction)
            # Compare predictions on identical >=100-renter test rows across
            # scenarios to distinguish a changed test population from retraining.
            common = test.computable_renter_households.ge(100)
            sensitivity.append({"scenario": scenario, "model": row["model"], "test_rows": int(common.sum()),
                                **metrics(test.loc[common, TARGET], pred[common.to_numpy()])})
    manifest["selected_models"] = selected
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    score_frame = pd.DataFrame(scores)
    score_frame.to_csv(out / "model_comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "common_test_sensitivity.csv", index=False)
    assignments = data[["GEOID", "county_fips"]].copy()
    assignments["split"] = np.where(data.county_fips.isin(test_counties), "test", "train")
    assignments.to_csv(out / "split_assignments.csv", index=False)
    print(score_frame[["scenario", "model", "cv_mae_pp", "test_mae_pp", "test_rmse_pp", "test_r2", "selected_by_cv"]].round(3).to_string(index=False))
    print(f"Saved results and training-only fitted pipelines to {out}")


if __name__ == "__main__":
    main()
