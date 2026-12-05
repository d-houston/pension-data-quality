"""Score the checker against the generator's answer key.

For each injected error we know which check *should* catch it. An error
counts as detected only if that check flagged that member; being flagged by
some other check by coincidence doesn't count.

A "false alarm" is a member who was flagged but had no error injected.
"""

from __future__ import annotations

import pandas as pd

# Injected error type -> the check expected to catch it
EXPECTED_CHECK = {
    "missing_date_of_birth": "missing_date_of_birth",
    "missing_sex": "missing_sex",
    "invalid_sex_code": "invalid_sex_code",
    "missing_salary": "active_missing_salary",
    "salary_typo": "salary_out_of_line_for_age",
    "joined_before_age_16": "joined_before_age_16",
    "left_before_joined": "left_before_joined",
    "date_of_birth_century_error": "date_of_birth_after_valuation_date",
    "active_with_leaving_date": "active_with_leaving_date",
    "pensioner_missing_retirement_date": "pensioner_missing_retirement_date",
    "duplicate_record": "duplicate_record",
    "duplicate_id_conflicting": "duplicate_member_id",
}


def evaluate(issues: pd.DataFrame, answer_key: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (detection rate by error type, false alarms)."""
    caught = set(zip(issues["member_id"], issues["check"]))
    key = answer_key.copy()
    key["expected_check"] = key["error_type"].map(EXPECTED_CHECK)
    key["detected"] = [
        (member, expected) in caught
        for member, expected in zip(key["member_id"], key["expected_check"])
    ]

    by_type = (
        key.groupby(["error_type", "expected_check"], as_index=False)
        .agg(injected=("member_id", "size"), detected=("detected", "sum"))
    )
    total = pd.DataFrame([{
        "error_type": "TOTAL",
        "expected_check": "",
        "injected": by_type["injected"].sum(),
        "detected": by_type["detected"].sum(),
    }])
    by_type = pd.concat([by_type, total], ignore_index=True)
    by_type["detection_rate"] = by_type["detected"] / by_type["injected"]

    false_alarms = issues[~issues["member_id"].isin(key["member_id"])]
    return by_type, false_alarms
