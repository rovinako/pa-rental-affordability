"""Measure geographic affordability gaps and inspect the frozen models.

No model fitting or selection occurs here. Outputs support the project report.
Run: python src/analyze_polarization.py
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    from .prepare_data import FEATURES, TARGET, ROOT
except ImportError:
    from prepare_data import FEATURES, TARGET, ROOT

LABELS = {
    "median_household_income": "Median household income",
    "median_gross_rent": "Median gross rent",
    "unemployment_pct": "Unemployment rate",
    "poverty_pct": "Poverty rate",
    "bachelors_or_higher_pct": "Bachelor's degree or higher",
    "renter_occupied_pct": "Renter share of occupied homes",
    "vacant_housing_pct": "Housing vacancy rate",
}
SOURCE = "Source: 2020–2024 ACS five-year estimates, Pennsylvania census tracts."


def gap_statistics(frame):
    """Equal-tract quantiles measure geographic dispersion, not bimodality."""
    if frame.empty or frame[TARGET].isna().any():
        raise ValueError("Gap analysis needs nonempty, nonmissing target data.")
    quantiles = frame[TARGET].quantile([.1, .25, .5, .75, .9])
    weights = frame.computable_renter_households
    if weights.isna().any() or not weights.gt(0).all():
        raise ValueError("Renter denominators must be positive and nonmissing.")
    return {
        "tracts": len(frame), "counties": frame.county_fips.nunique(),
        "p10_pct": quantiles.loc[.1], "p25_pct": quantiles.loc[.25],
        "median_pct": quantiles.loc[.5], "p75_pct": quantiles.loc[.75],
        "p90_pct": quantiles.loc[.9], "p90_minus_p10_pp": quantiles.loc[.9] - quantiles.loc[.1],
        "equal_tract_mean_pct": frame[TARGET].mean(),
        "eligible_household_weighted_rate_pct": np.average(frame[TARGET], weights=weights),
    }


def load_inputs(training):
    manifest = json.loads((training / "manifest.json").read_text())
    source = ROOT / "data/processed" / manifest["input_folder"]
    for file, expected in manifest["data_hashes"].items():
        if hashlib.sha256((source / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{file} differs from the training data. Do not mix runs.")
    types = {c: str for c in ["GEOID", "state", "county", "tract", "county_fips"]}
    data = pd.read_csv(source / "tracts_clean.csv", dtype=types)
    quality = pd.read_csv(source / "quality.csv", dtype={"GEOID": str})
    data = data.merge(quality[["GEOID", "computable_renter_households"]], on="GEOID", validate="one_to_one")
    return data, manifest


def save_figure(fig, path, caption):
    fig.text(.01, .015, caption, fontsize=8, color="#444444", va="bottom")
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, help="Existing training report folder")
    args = parser.parse_args()
    training = args.training
    if training is None:
        runs = sorted((ROOT / "reports").glob("training_*/manifest.json"))
        if not runs:
            parser.error("Run train_model.py first.")
        training = runs[-1].parent
    data, manifest = load_inputs(training)
    out = ROOT / "reports" / datetime.now(timezone.utc).strftime("polarization_%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True)
    scenarios = {"All usable tracts": data,
                 "At least 100 eligible renters": data[data.computable_renter_households.ge(100)]}
    gaps = pd.DataFrame([{ "scenario": name, **gap_statistics(frame)} for name, frame in scenarios.items()])
    gaps.to_csv(out / "affordability_gaps.csv", index=False)

    # These are descriptive associations over observed data, not causal effects
    # or directions implied by permutation importance. Use pairwise complete rows.
    associations = []
    for scenario, frame in scenarios.items():
        for feature in FEATURES:
            pairs = frame[[feature, TARGET]].dropna()
            low, high = pairs[feature].quantile([.25, .75])
            bottom, top = pairs[pairs[feature].le(low)], pairs[pairs[feature].ge(high)]
            associations.append({"scenario": scenario, "feature": feature, "n_complete": len(pairs),
                                 "spearman_rho": pairs[feature].corr(pairs[TARGET], method="spearman"),
                                 "feature_p25": low, "feature_p75": high,
                                 "low_group_n": len(bottom), "high_group_n": len(top),
                                 "low_group_median_burden_pct": bottom[TARGET].median(),
                                 "high_group_median_burden_pct": top[TARGET].median()})
    associations = pd.DataFrame(associations)
    associations.to_csv(out / "feature_associations.csv", index=False)
    data[FEATURES].corr(method="spearman").to_csv(out / "feature_correlations.csv")

    # Inspect both frozen selected models on their original holdout counties.
    # A positive value means shuffling increased prediction error. Repetition SD
    # is permutation variability, not an ACS or population confidence interval.
    importances = []
    for scenario, threshold in [("all_usable", 0), ("at_least_100_renters", 100)]:
        holdout = data[data.county_fips.isin(manifest["test_counties"]) & data.computable_renter_households.ge(threshold)]
        model_path = training / f"{scenario}_selected_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError("The saved model is missing. Reproduce the training run locally first.")
        model = joblib.load(model_path)
        importance = permutation_importance(model, holdout[FEATURES], holdout[TARGET],
                                            scoring="neg_mean_absolute_error", n_repeats=30,
                                            random_state=42, n_jobs=2)
        for i, feature in enumerate(FEATURES):
            importances.append({"scenario": scenario, "model": manifest["selected_models"][scenario],
                                "test_rows": len(holdout), "feature": feature,
                                "mae_increase_mean_pp": importance.importances_mean[i],
                                "permutation_sd_pp": importance.importances_std[i]})
    importance = pd.DataFrame(importances)
    importance.to_csv(out / "permutation_importance.csv", index=False)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    for ax, (name, frame), (_, row) in zip(axes, scenarios.items(), gaps.iterrows()):
        ax.hist(frame[TARGET], bins=np.linspace(0, 100, 21), color="#32688a", edgecolor="white")
        for label, value, style in [("P10", row.p10_pct, "--"), ("P90", row.p90_pct, ":")]:
            ax.axvline(value, color="#a54727", linestyle=style, label=f"{label}: {value:.1f}%")
        ax.set(title=f"{name}\nP90–P10 gap: {row.p90_minus_p10_pp:.1f} percentage points",
               xlabel="Rent-burdened households per tract (%)", ylabel="Number of tracts")
        ax.legend(fontsize=9)
    save_figure(fig, out / "burden_distribution.png", SOURCE + "\nEqual-tract distributions; the gap measures dispersion, not two distinct clusters.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    order = importance[importance.scenario.eq("all_usable")].sort_values("mae_increase_mean_pp").feature.tolist()
    for ax, (scenario, label) in zip(axes, [("all_usable", "All usable"),
                                          ("at_least_100_renters", "At least 100 renters")]):
        rows = importance[importance.scenario.eq(scenario)].set_index("feature").loc[order]
        ax.barh([LABELS[f] for f in order], rows.mae_increase_mean_pp, xerr=rows.permutation_sd_pp,
                color="#32688a", capsize=3)
        ax.axvline(0, color="#666666", linewidth=.8)
        ax.set(title=f"{label}: {int(rows.test_rows.iloc[0])} test tracts", xlabel="Increase in test MAE after shuffling (percentage points)")
    axes[0].set_ylabel("Community characteristic")
    fig.suptitle("Selected models: permutation feature importance", fontsize=14)
    save_figure(fig, out / "feature_importance.png", SOURCE + "\n30 permutations per feature; error bars are ±1 permutation SD, not confidence intervals. Model reliance is not causation.")

    fig, ax = plt.subplots(figsize=(9, 5.7))
    assoc = associations[associations.scenario.eq("All usable tracts")].set_index("feature").loc[order]
    ypos = np.arange(len(order))
    ax.barh(ypos - .18, assoc.low_group_median_burden_pct, height=.34, color="#32688a", label="Bottom feature quartile")
    ax.barh(ypos + .18, assoc.high_group_median_burden_pct, height=.34, color="#a54727", label="Top feature quartile")
    ax.set_yticks(ypos, [LABELS[f] for f in order])
    ax.set(xlabel="Median observed tract rent burden (%)", ylabel="Feature used to define groups")
    ax.set_title("Observed rent burden across community feature groups", pad=42)
    ax.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    save_figure(fig, out / "feature_group_comparison.png", SOURCE + "\nEqual-tract medians; bottom/top groups use each feature's 25th/75th percentiles, including ties. Missing features excluded.")

    a, b = gaps.iloc[0], gaps.iloc[1]
    primary = importance[importance.scenario.eq("all_usable")].sort_values("mae_increase_mean_pp", ascending=False)
    lines = ["# Polarization analysis: Pennsylvania rental affordability", "",
             "## Definition and scope", "",
             "We define polarization operationally as geographic disparity in rent burden. The main measure is the difference between the 90th and 10th percentiles of observed tract rent-burden rates. This measures dispersion, not bimodality, ideological disagreement, or change over time. Each tract has equal weight for this measure.", "",
             "The outcome covers cash-rent households with a computable rent-to-income percentage. Households with no computed ratio are excluded from the denominator. This is a community-level analysis of the 2020–2024 ACS five-year period, not a forecast or an assessment of individual renters.", "",
             "## Affordability gap", "",
             f"Across {int(a.tracts):,} usable tracts in {int(a.counties)} counties, P10 is {a.p10_pct:.2f}% and P90 is {a.p90_pct:.2f}%, a gap of **{a.p90_minus_p10_pp:.2f} percentage points**. The median tract rate is {a.median_pct:.2f}%.", "",
             f"The equal-tract mean is {a.equal_tract_mean_pct:.2f}%. Weighting each tract by its estimated number of eligible renter households instead gives {a.eligible_household_weighted_rate_pct:.2f}%. These answer different questions: the average tract versus the aggregate share among eligible households in retained tracts. The latter is derived from tract estimates, not the separately published state estimate.", "",
             f"Restricting to {int(b.tracts):,} tracts with at least 100 eligible renter households gives P10 {b.p10_pct:.2f}%, P90 {b.p90_pct:.2f}%, and a gap of **{b.p90_minus_p10_pp:.2f} points**. The 100-household threshold is exploratory and does not certify reliability; these are estimated population counts, not survey sample sizes.", "",
             "![Distribution of observed burden](burden_distribution.png)", "", "## Model reliance and observed associations", "",
             "Feature importance uses the already-selected Random Forest on its original held-out counties. We shuffled one feature at a time, repeated 30 times, and measured the increase in MAE. Models and parameters were not changed. These post-evaluation results must not be used to retune on this test set.", ""]
    for row in primary.itertuples():
        lines.append(f"- {LABELS[row.feature]}: mean test MAE increase {row.mae_increase_mean_pp:.3f} points; permutation SD {row.permutation_sd_pp:.3f}.")
    lines += ["", "![Permutation importance](feature_importance.png)", "",
              "Permutation importance has no positive/negative relationship direction. To describe direction separately, the following are pairwise-complete Spearman rank correlations with observed burden, across all usable tracts. They are unadjusted associations, not model effects or causal estimates:", ""]
    for row in associations[associations.scenario.eq("All usable tracts")].itertuples():
        lines.append(f"- {LABELS[row.feature]}: rho {row.spearman_rho:.3f}, using {row.n_complete:,} tracts.")
    test_scores = pd.read_csv(training / "model_comparison.csv")
    chosen = test_scores[(test_scores.scenario.eq("all_usable")) & test_scores.model.eq(manifest["selected_models"]["all_usable"])].iloc[0]
    lines += ["", "![Observed feature groups](feature_group_comparison.png)", "", "## Limitations, bias, and ethical use", "",
              f"The selected full-sample model ({manifest['selected_models']['all_usable']}) has test R² of {chosen.test_r2:.3f} and MAE of {chosen.test_mae_pp:.2f} percentage points. Interpret feature rankings in light of this predictive performance. Correlated inputs can share or obscure importance. Shuffling correlated inputs can also create implausible combinations. Repetition SD describes shuffling variability only, not survey or population uncertainty.", "",
              "ACS values are estimates with sampling error. Component margins of error have been preserved, but uncertainty for derived rates and quantile gaps has not been calculated. Small renter denominators can amplify unstable rates. Missing values and excluded undefined ratios may produce selection bias. County-based holdout reduces local overlap but does not remove all spatial dependence; one split may not generalize to every county.", "",
              "Income, poverty, employment, and education describe broader tract populations, not necessarily the renter population. Aggregate associations cannot establish individual household relationships (the ecological fallacy). Median income and rent also contain top-coded values. Vacancy includes seasonal and other non-rental housing and is not a direct measure of homes available to renters. Five-year pooling obscures recent changes, and this single period cannot establish that disparity is growing.", "",
              "Potential confounders include household composition, student populations, housing subsidies, local supply constraints, and employment markets. The analysis does not identify causal effects: changing an input in an app does not show what a policy intervention would accomplish.", "",
              "Use the app for educational exploration. Do not label communities as inherently undesirable or use its predictions to screen renters, set individual rents, allocate benefits, or deny housing. Provide the data period, geographic scope, and model error with predictions. Avoid ranking small areas as definitively best or worst without uncertainty analysis.", "",
              "## Reproducibility and next work", "",
              f"Training source: `{training.name}`. Source hashes, model hashes, and analysis settings are in `analysis_manifest.json`. Numerical outputs accompany this draft as CSVs. The team should review the interpretation before incorporating it into the final report. The web application, final report, and demo remain outstanding.", "",
              "AI assisted with analysis code, chart generation, tests, and this draft. The team must document its own review and interpretation.", "",
              "## Sources", "",
              "- [Census ACS 2024 five-year data](https://api.census.gov/data/2024/acs/acs5.html)",
              "- [Rent-to-income categories, B25070](https://api.census.gov/data/2024/acs/acs5/groups/B25070.html)",
              "- [Scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html)", ""]
    (out / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "analysis_manifest.json").write_text(json.dumps({
        "training_run": training.name, "data_hashes": manifest["data_hashes"],
        "model_hashes": {s: hashlib.sha256((training / f"{s}_selected_model.joblib").read_bytes()).hexdigest() for s in manifest["selected_models"]},
        "permutations": 30, "seed": 42, "importance_scoring": "neg_mean_absolute_error",
        "quantile_method": "pandas linear interpolation; equal tract weights",
        "sensitivity_threshold": 100, "no_model_refitting": True,
    }, indent=2), encoding="utf-8")
    print(gaps.round(3).to_string(index=False))
    print(primary.round(3).to_string(index=False))
    print(f"Saved report draft, charts, and numerical results to {out}")


if __name__ == "__main__":
    main()
