"""Each check is tested on small, hand-built records, so a failure points
straight at the rule that broke."""

import numpy as np
import pandas as pd
import pytest

from pdq.checks import CHECKS, DATE_COLUMNS, run_checks

T = pd.Timestamp


def member(**changes) -> dict:
    """A valid active member; pass keyword arguments to change any field."""
    record = {
        "member_id": "M000001",
        "sex": "F",
        "date_of_birth": T("1980-05-01"),
        "date_joined": T("2005-09-01"),
        "date_left": pd.NaT,
        "date_retired": pd.NaT,
        "status": "active",
        "pensionable_salary": 40_000.0,
        "annual_pension": np.nan,
    }
    record.update(changes)
    return record


VALID_DEFERRED = dict(status="deferred", date_left=T("2015-03-31"), annual_pension=4_000.0)
VALID_PENSIONER = dict(
    status="pensioner", date_of_birth=T("1955-02-01"), date_joined=T("1980-01-01"),
    date_left=T("2018-02-01"), date_retired=T("2018-02-01"),
    pensionable_salary=np.nan, annual_pension=12_000.0,
)


def to_frame(*records: dict) -> pd.DataFrame:
    df = pd.DataFrame(list(records))
    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column])
    return df


def flagged_checks(*records: dict) -> set[str]:
    return set(run_checks(to_frame(*records))["check"])


@pytest.mark.parametrize("record", [member(), member(**VALID_DEFERRED), member(**VALID_PENSIONER)],
                         ids=["active", "deferred", "pensioner"])
def test_valid_records_pass_every_check(record):
    assert flagged_checks(record) == set()


@pytest.mark.parametrize("changes, expected", [
    (dict(member_id=None), "missing_member_id"),
    (dict(date_of_birth=pd.NaT), "missing_date_of_birth"),
    (dict(date_of_birth=T("2080-05-01")), "date_of_birth_after_valuation_date"),
    (dict(date_of_birth=T("1900-01-01")), "age_over_maximum"),
    (dict(sex=None), "missing_sex"),
    (dict(sex="Male"), "invalid_sex_code"),
    (dict(status="retired"), "invalid_status"),
    (dict(date_joined=pd.NaT), "missing_date_joined"),
    (dict(date_joined=T("1990-01-01")), "joined_before_age_16"),
    (dict(date_joined=T("2027-01-01")), "joined_after_valuation_date"),
    ({**VALID_DEFERRED, "date_left": T("2000-01-01")}, "left_before_joined"),
    (dict(date_left=T("2015-01-01")), "active_with_leaving_date"),
    ({**VALID_DEFERRED, "date_left": pd.NaT}, "deferred_missing_leaving_date"),
    ({**VALID_PENSIONER, "date_retired": pd.NaT}, "pensioner_missing_retirement_date"),
    ({**VALID_PENSIONER, "date_retired": T("2005-01-01")}, "retired_before_55"),
    ({**VALID_DEFERRED, "date_of_birth": T("1955-01-01"), "date_joined": T("1980-01-01")},
     "deferred_past_retirement_age"),
    (dict(pensionable_salary=np.nan), "active_missing_salary"),
    ({**VALID_DEFERRED, "annual_pension": np.nan}, "missing_pension"),
    (dict(pensionable_salary=-100.0), "non_positive_amount"),
])
def test_each_error_is_flagged_by_the_right_check(changes, expected):
    assert expected in flagged_checks(member(**changes))


def test_identical_copies_are_duplicate_records_not_conflicting_ids():
    found = flagged_checks(member(), member())
    assert "duplicate_record" in found
    assert "duplicate_member_id" not in found


def test_same_id_with_different_details_is_a_conflicting_duplicate():
    found = flagged_checks(member(), member(date_of_birth=T("1980-06-01")))
    assert "duplicate_member_id" in found
    assert "duplicate_record" not in found


def test_salary_outliers_are_judged_against_members_of_similar_age():
    typical = [member(member_id=f"M{i:06d}", pensionable_salary=40_000.0 + i * 100) for i in range(20)]
    extra_zeros = member(member_id="M100000", pensionable_salary=4_000_000.0)
    monthly = member(member_id="M100001", pensionable_salary=3_400.0)
    issues = run_checks(to_frame(*typical, extra_zeros, monthly))
    outliers = set(issues.loc[issues["check"] == "salary_out_of_line_for_age", "member_id"])
    assert outliers == {"M100000", "M100001"}


def test_check_names_are_unique():
    names = [c.name for c in CHECKS]
    assert len(names) == len(set(names))
