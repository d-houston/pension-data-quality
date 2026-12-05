"""End-to-end tests: generate a file on disk, check it, estimate salaries."""

import numpy as np
import pandas as pd
import pytest

from pdq.checks import load_membership, run_checks
from pdq.evaluate import evaluate
from pdq.generate import build_clean_members, generate_files
from sklearn.linear_model import LinearRegression

from pdq.impute import AgeBandMedian, LogSalaryRegressor, estimate_missing_salaries


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """A 3,000-member file with injected errors, written to a temp folder."""
    folder = tmp_path_factory.mktemp("data")
    membership_path, key_path = generate_files(3000, seed=1, out=folder, verbose=False)
    df = load_membership(membership_path)
    key = pd.read_csv(key_path, dtype={"member_id": str})
    return df, key, run_checks(df)


def test_clean_generated_data_passes_every_check():
    clean = build_clean_members(3000, np.random.default_rng(1))
    issues = run_checks(clean)
    assert issues.empty, issues["check"].value_counts().to_dict()


def test_every_injected_error_is_caught_with_no_false_alarms(generated):
    _, key, issues = generated
    by_type, false_alarms = evaluate(issues, key)
    missed = by_type[by_type["detection_rate"] < 1]
    assert missed.empty, missed.to_string()
    assert false_alarms.empty


def test_same_seed_gives_identical_files(tmp_path):
    a, _ = generate_files(500, seed=3, out=tmp_path / "a", verbose=False)
    b, _ = generate_files(500, seed=3, out=tmp_path / "b", verbose=False)
    assert a.read_text() == b.read_text()


def test_age_band_median_predicts_the_median_of_each_band():
    X = pd.DataFrame({"age": [21, 23, 24, 41, 43]})
    y = [20_000, 30_000, 100_000, 50_000, 60_000]
    model = AgeBandMedian().fit(X, y)
    assert list(model.predict(pd.DataFrame({"age": [22, 42]}))) == [30_000, 55_000]


def test_bias_correction_keeps_total_salary_right():
    # Skewed salaries: the uncorrected log model understates the total,
    # the corrected one doesn't
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.uniform(20, 65, 4000)})
    y = (20_000 + 800 * X["age"]) * rng.lognormal(0, 0.3, 4000)
    train, test = X.index < 3000, X.index >= 3000

    def total_error(correct_bias):
        model = LogSalaryRegressor(LinearRegression(), correct_bias=correct_bias).fit(X[train], y[train])
        return model.predict(X[test]).sum() / y[test].sum() - 1

    assert total_error(correct_bias=False) < -0.03
    assert abs(total_error(correct_bias=True)) < 0.015


def test_missing_salaries_are_filled_marked_and_nothing_else_changes(generated):
    df, key, issues = generated
    filled, comparison, best = estimate_missing_salaries(df, issues)

    was_missing = df["status"].eq("active") & df["pensionable_salary"].isna()
    assert filled.loc[was_missing, "pensionable_salary"].gt(0).all()
    assert filled["salary_estimated"].equals(was_missing)
    pd.testing.assert_series_equal(
        filled.loc[~was_missing, "pensionable_salary"], df.loc[~was_missing, "pensionable_salary"]
    )
    assert best in set(comparison["model"])
