"""Estimate missing salaries for active members.

    python -m pdq.impute data/membership.csv --answer-key data/injected_errors.csv

How it works:
1. Run the checks, then train only on clean records: active members with a
   salary and no issues of any kind, so typos can't teach the model wrong
   patterns.
2. Compare three ways of estimating a salary from age and service, using
   5-fold cross-validation (train on 80%, test on the other 20%, five times).
   That shows how well each one predicts salaries it has never seen.
3. Use the best one to fill the gaps, and add a `salary_estimated` column so
   estimated values are never mistaken for real ones.
4. If the answer key is given, compare the estimates with the true salaries
   the generator removed. Only possible with synthetic data, but it confirms
   the cross-validation was a fair guide.

Sex is deliberately left out as a feature: it shouldn't determine pay, and
using it would build any existing pay gap into the estimates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate

from pdq.checks import load_membership, run_checks
from pdq.config import VALUATION_DATE

FEATURES = ["age", "service"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """The model's inputs: age and years of service at the valuation date."""
    return pd.DataFrame({
        "age": (VALUATION_DATE - df["date_of_birth"]).dt.days / 365.25,
        "service": (VALUATION_DATE - df["date_joined"]).dt.days / 365.25,
    }, index=df.index)


class AgeBandMedian(RegressorMixin, BaseEstimator):
    """Baseline: the median salary of members in the same 5-year age band.

    This is roughly what you'd do by hand in Excel. Written as a scikit-learn
    estimator so it can be tested in exactly the same way as the real models.
    """

    def __init__(self, band_width: int = 5):
        self.band_width = band_width

    def fit(self, X, y):
        bands = X["age"] // self.band_width
        self.medians_ = pd.Series(np.asarray(y), index=X.index).groupby(bands).median()
        self.overall_median_ = float(np.median(y))
        return self

    def predict(self, X):
        bands = X["age"] // self.band_width
        return bands.map(self.medians_).fillna(self.overall_median_).to_numpy()


def candidate_models() -> dict[str, BaseEstimator]:
    # Salaries are skewed (a long tail of high earners), so the regression
    # models learn log(salary) and convert back. That way they model
    # percentage differences, which is how pay actually varies.
    log_salary = {"func": np.log, "inverse_func": np.exp}
    return {
        "Age-band median (baseline)": AgeBandMedian(),
        "Linear regression": TransformedTargetRegressor(LinearRegression(), **log_salary),
        "Gradient boosting": TransformedTargetRegressor(
            HistGradientBoostingRegressor(max_depth=3, random_state=0), **log_salary
        ),
    }


def compare_models(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Cross-validated error of each candidate model on the clean records."""
    folds = KFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_validate(
            model, X, y, cv=folds,
            scoring=("neg_mean_absolute_error", "neg_mean_absolute_percentage_error"),
        )
        rows.append({
            "model": name,
            "cv_mean_abs_error": -scores["test_neg_mean_absolute_error"].mean(),
            "cv_mean_abs_pct_error": -scores["test_neg_mean_absolute_percentage_error"].mean(),
        })
    return pd.DataFrame(rows)


def split_records(df: pd.DataFrame, issues: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (rows to train on, rows whose salary needs estimating)."""
    features = add_features(df)
    usable = features.notna().all(axis=1) & (features["service"] >= 0)
    has_issue = df.index.isin(issues["file_row"] - 2)
    active = df["status"].eq("active")
    salary_known = df["pensionable_salary"].notna()
    train = active & salary_known & usable & ~has_issue
    to_estimate = active & ~salary_known & usable
    return train, to_estimate


def estimate_missing_salaries(
    df: pd.DataFrame, issues: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Return (membership with salaries filled, model comparison, model used)."""
    train, to_estimate = split_records(df, issues)
    X = add_features(df)
    y = df["pensionable_salary"]

    comparison = compare_models(X[train], y[train])
    best = comparison.loc[comparison["cv_mean_abs_error"].idxmin(), "model"]
    model = clone(candidate_models()[best]).fit(X[train], y[train])

    filled = df.copy()
    filled["salary_estimated"] = False
    filled.loc[to_estimate, "pensionable_salary"] = np.round(model.predict(X[to_estimate]))
    filled.loc[to_estimate, "salary_estimated"] = True
    return filled, comparison, best


def score_against_truth(
    df: pd.DataFrame, issues: pd.DataFrame, answer_key: pd.DataFrame
) -> pd.DataFrame:
    """Error of every candidate model against the true (removed) salaries."""
    train, to_estimate = split_records(df, issues)
    X = add_features(df)
    y = df["pensionable_salary"]
    truth_by_id = (answer_key[answer_key["error_type"] == "missing_salary"]
                   .set_index("member_id")["original_value"].astype(float))
    truth = df.loc[to_estimate, "member_id"].map(truth_by_id)

    rows = []
    for name, model in candidate_models().items():
        predicted = model.fit(X[train], y[train]).predict(X[to_estimate])
        error = np.abs(predicted - truth)
        rows.append({
            "model": name,
            "true_mean_abs_error": error.mean(),
            "true_mean_abs_pct_error": (error / truth).mean(),
        })
    return pd.DataFrame(rows)


def run_imputation(membership: Path, answer_key: Path | None, out: Path) -> pd.DataFrame:
    """Estimate missing salaries, print the model comparison, write the outputs."""
    df = load_membership(membership)
    issues = run_checks(df)
    filled, comparison, best = estimate_missing_salaries(df, issues)

    if answer_key:
        key = pd.read_csv(answer_key, dtype={"member_id": str})
        comparison = comparison.merge(score_against_truth(df, issues, key), on="model")

    n_train, n_estimated = split_records(df, issues)[0].sum(), filled["salary_estimated"].sum()
    print(f"Trained on {n_train:,} clean active records; estimated {n_estimated:,} missing salaries.\n")
    shown = comparison.copy()
    for col in shown.columns:
        if col.endswith("abs_error"):
            shown[col] = shown[col].map("£{:,.0f}".format)
        elif col.endswith("pct_error"):
            shown[col] = shown[col].map("{:.1%}".format)
    print(shown.to_string(index=False))
    print(f"\nUsed: {best} (lowest cross-validated error)")

    out.mkdir(parents=True, exist_ok=True)
    filled.to_csv(out / "membership_with_estimates.csv", index=False, date_format="%Y-%m-%d")
    comparison.to_csv(out / "salary_model_comparison.csv", index=False)
    print(f"Written: {out / 'membership_with_estimates.csv'}, {out / 'salary_model_comparison.csv'}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate missing salaries for active members.")
    parser.add_argument("membership", type=Path, help="membership CSV")
    parser.add_argument("--answer-key", type=Path, help="injected_errors.csv, to score against true salaries")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output folder (default: output)")
    args = parser.parse_args()
    run_imputation(args.membership, args.answer_key, args.out)


if __name__ == "__main__":
    main()
