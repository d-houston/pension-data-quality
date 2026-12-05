"""Data-quality checks for a pension scheme membership file.

Each check is a small function that takes the membership DataFrame and
returns a True/False Series with one value per record: True means "this
record fails the check".

Checks are registered with the @check decorator, which adds them to the
CHECKS list together with a name, a severity and a plain-English
description. Adding a new rule means writing one decorated function; nothing
else needs to change.

Severity:
    error   - the record is wrong and must be fixed before it can be used
    warning - the record might be right, but should be queried
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from pdq.config import (
    EARLIEST_RETIREMENT_AGE,
    MAX_PLAUSIBLE_AGE,
    MIN_JOIN_AGE,
    NORMAL_RETIREMENT_AGE,
    SALARY_HIGH_RATIO,
    SALARY_LOW_RATIO,
    VALID_SEX_CODES,
    VALID_STATUSES,
    VALUATION_DATE,
)

DATE_COLUMNS = ["date_of_birth", "date_joined", "date_left", "date_retired"]
ISSUE_COLUMNS = ["file_row", "member_id", "check", "severity", "description"]


@dataclass(frozen=True)
class Check:
    name: str
    severity: str
    description: str
    func: Callable[[pd.DataFrame], pd.Series]


CHECKS: list[Check] = []


def check(name: str, severity: str, description: str):
    """Decorator that registers a function as a data-quality check."""
    def register(func):
        CHECKS.append(Check(name, severity, description, func))
        return func
    return register


def load_membership(path: str | Path) -> pd.DataFrame:
    """Read the membership CSV, with text columns as text and dates as dates."""
    return pd.read_csv(
        path,
        dtype={"member_id": str, "sex": str, "status": str},
        parse_dates=DATE_COLUMNS,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _years_between(start: pd.Series, end) -> pd.Series:
    """Years from start to end (end can be a column or a single date)."""
    return (end - start).dt.days / 365.25


def _age_now(df: pd.DataFrame) -> pd.Series:
    return _years_between(df["date_of_birth"], VALUATION_DATE)


def _status(df: pd.DataFrame, status: str) -> pd.Series:
    return df["status"].eq(status)


# A note on blanks: comparing a blank date (NaT) or number (NaN) with anything
# gives False. So a record with a missing date of birth is caught by the
# "missing" check below, and not flagged a second time by every check that
# uses the date of birth.


# ---------------------------------------------------------------------------
# Identity and duplicates
# ---------------------------------------------------------------------------

@check("missing_member_id", "error", "Member ID is blank")
def _missing_member_id(df):
    return df["member_id"].isna()


@check("duplicate_record", "error", "Exact copy of another record (same member sent twice)")
def _duplicate_record(df):
    return df.duplicated(keep=False)


@check("duplicate_member_id", "error", "Member ID appears more than once with different details")
def _duplicate_member_id(df):
    repeated_id = df["member_id"].notna() & df["member_id"].duplicated(keep=False)
    return repeated_id & ~df.duplicated(keep=False)


# ---------------------------------------------------------------------------
# Personal details
# ---------------------------------------------------------------------------

@check("missing_date_of_birth", "error", "Date of birth is blank")
def _missing_dob(df):
    return df["date_of_birth"].isna()


@check("date_of_birth_after_valuation_date", "error",
       "Date of birth is after the valuation date (often a century typo, e.g. 2072 for 1972)")
def _dob_in_future(df):
    return df["date_of_birth"] > VALUATION_DATE


@check("age_over_maximum", "error", f"Member would be over {MAX_PLAUSIBLE_AGE} at the valuation date")
def _too_old(df):
    return _age_now(df) > MAX_PLAUSIBLE_AGE


@check("missing_sex", "error", "Sex is blank")
def _missing_sex(df):
    return df["sex"].isna()


@check("invalid_sex_code", "error", f"Sex code is not one of: {', '.join(sorted(VALID_SEX_CODES))}")
def _invalid_sex(df):
    return df["sex"].notna() & ~df["sex"].isin(VALID_SEX_CODES)


# ---------------------------------------------------------------------------
# Status and service dates
# ---------------------------------------------------------------------------

@check("invalid_status", "error", f"Status is not one of: {', '.join(sorted(VALID_STATUSES))}")
def _invalid_status(df):
    return ~df["status"].isin(VALID_STATUSES)


@check("missing_date_joined", "error", "Date joined the scheme is blank")
def _missing_joined(df):
    return df["date_joined"].isna()


@check("joined_before_age_16", "error", f"Joined the scheme before age {MIN_JOIN_AGE}")
def _joined_too_young(df):
    return _years_between(df["date_of_birth"], df["date_joined"]) < MIN_JOIN_AGE


@check("joined_after_valuation_date", "error", "Date joined is after the valuation date")
def _joined_in_future(df):
    return df["date_joined"] > VALUATION_DATE


@check("left_before_joined", "error", "Date left is before date joined")
def _left_before_joined(df):
    return df["date_left"] < df["date_joined"]


@check("active_with_leaving_date", "error", "Active member has a date left: are they really still active?")
def _active_has_left(df):
    return _status(df, "active") & df["date_left"].notna()


@check("deferred_missing_leaving_date", "error", "Deferred member has no date left")
def _deferred_no_left(df):
    return _status(df, "deferred") & df["date_left"].isna()


@check("pensioner_missing_retirement_date", "error", "Pensioner has no retirement date")
def _pensioner_no_retired(df):
    return _status(df, "pensioner") & df["date_retired"].isna()


@check("retired_before_55", "warning",
       f"Retired before age {EARLIEST_RETIREMENT_AGE}: possible, e.g. ill health, but worth querying")
def _retired_young(df):
    return _years_between(df["date_of_birth"], df["date_retired"]) < EARLIEST_RETIREMENT_AGE


@check("deferred_past_retirement_age", "warning",
       f"Deferred member is over {NORMAL_RETIREMENT_AGE}: should their pension be in payment?")
def _deferred_too_old(df):
    return _status(df, "deferred") & (_age_now(df) > NORMAL_RETIREMENT_AGE)


# ---------------------------------------------------------------------------
# Salaries and pensions
# ---------------------------------------------------------------------------

@check("active_missing_salary", "error", "Active member has no pensionable salary")
def _active_no_salary(df):
    return _status(df, "active") & df["pensionable_salary"].isna()


@check("salary_out_of_line_for_age", "warning",
       f"Salary is under {SALARY_LOW_RATIO:g}x or over {SALARY_HIGH_RATIO:g}x the median for "
       "active members of a similar age (typo, or a monthly figure?)")
def _salary_outlier(df):
    # Compare each salary with the median for its 5-year age band, rather than
    # using fixed limits: a fair salary at 25 and at 55 are very different.
    # The median is used because, unlike the average, a few huge typos
    # barely move it.
    active = _status(df, "active") & df["pensionable_salary"].notna()
    salary = df.loc[active, "pensionable_salary"]
    age_band = (_age_now(df)[active] // 5) * 5
    band_median = salary.groupby(age_band).transform("median")
    ratio = salary / band_median
    out_of_line = (ratio < SALARY_LOW_RATIO) | (ratio > SALARY_HIGH_RATIO)
    return out_of_line.reindex(df.index, fill_value=False)


@check("missing_pension", "error", "Deferred member or pensioner has no pension amount")
def _missing_pension(df):
    return df["status"].isin({"deferred", "pensioner"}) & df["annual_pension"].isna()


@check("non_positive_amount", "error", "Salary or pension is zero or negative")
def _non_positive(df):
    return (df["pensionable_salary"] <= 0) | (df["annual_pension"] <= 0)


# ---------------------------------------------------------------------------
# Running the checks
# ---------------------------------------------------------------------------

def run_checks(df: pd.DataFrame, checks: list[Check] = CHECKS) -> pd.DataFrame:
    """Run every check; return one row per (record, failed check)."""
    frames = []
    for c in checks:
        failed = c.func(df).astype("boolean").fillna(False).to_numpy(dtype=bool)
        if failed.any():
            frames.append(pd.DataFrame({
                "file_row": df.index[failed] + 2,  # +2: header is row 1, and pandas counts from 0
                "member_id": df.loc[failed, "member_id"].to_numpy(),
                "check": c.name,
                "severity": c.severity,
                "description": c.description,
            }))
    if not frames:
        return pd.DataFrame(columns=ISSUE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def summarise(issues: pd.DataFrame, checks: list[Check] = CHECKS) -> pd.DataFrame:
    """One row per check, including checks that flagged nothing."""
    counts = issues["check"].value_counts()
    return pd.DataFrame({
        "check": [c.name for c in checks],
        "severity": [c.severity for c in checks],
        "description": [c.description for c in checks],
        "records_flagged": [int(counts.get(c.name, 0)) for c in checks],
    })
