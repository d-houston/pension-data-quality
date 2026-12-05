"""Generate a synthetic pension scheme membership file with known data errors.

Everything here is made up. The generator works in two stages:

1. Build a *clean* membership file for a defined benefit scheme: active
   members, deferred members (left service, pension not yet in payment) and
   pensioners, with dates and amounts that are consistent with each other.
2. Deliberately *break* a small share of records in realistic ways (missing
   data, impossible dates, duplicates, typos) and keep a log of exactly what
   was broken.

That log is the "answer key": it lets us measure how many of the errors the
checker actually finds, and how close the estimated missing salaries are to
the true ones.

Run it from the project folder:
    python -m pdq.generate --members 5000 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pdq.config import VALUATION_DATE

ACCRUAL_RATE = 1 / 60  # pension = service x salary / 60, a common UK DB design

# Share of members in each status
STATUS_MIX = {"active": 0.5, "deferred": 0.3, "pensioner": 0.2}

COLUMNS = [
    "member_id",
    "sex",
    "date_of_birth",
    "date_joined",
    "date_left",
    "date_retired",
    "status",
    "pensionable_salary",
    "annual_pension",
]

# Error type -> share of records to break that way.
# Each broken record gets exactly one error, so the answer key stays simple.
ERROR_PLAN = {
    "missing_date_of_birth": 0.005,
    "missing_sex": 0.005,
    "invalid_sex_code": 0.003,
    "missing_salary": 0.03,  # larger, so the salary model has gaps to fill
    "salary_typo": 0.003,
    "joined_before_age_16": 0.003,
    "left_before_joined": 0.003,
    "date_of_birth_century_error": 0.002,
    "active_with_leaving_date": 0.003,
    "pensioner_missing_retirement_date": 0.003,
    "duplicate_record": 0.004,
    "duplicate_id_conflicting": 0.002,
}

# Some errors only make sense for one status (e.g. a missing salary is only
# a problem for an active member). Anything not listed here can hit anyone.
ELIGIBLE_STATUS = {
    "missing_salary": "active",
    "salary_typo": "active",
    "active_with_leaving_date": "active",
    "left_before_joined": "deferred",
    "pensioner_missing_retirement_date": "pensioner",
}


# ---------------------------------------------------------------------------
# Stage 1: a clean membership file
# ---------------------------------------------------------------------------

def _years(years) -> pd.TimedeltaIndex:
    """Convert an array of (fractional) years into whole-day time spans."""
    return pd.to_timedelta(np.round(np.asarray(years) * 365.25), unit="D")


def _salary(age: np.ndarray, service: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Salary rises with age (levelling off at 55) and with length of service,
    with random spread between members."""
    typical = (22_000 + 900 * (np.minimum(age, 55) - 20)) * (1 + 0.015 * service)
    return np.round(typical * rng.lognormal(mean=0, sigma=0.3, size=len(age)))


def _actives(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.uniform(20, 64.9, n)
    join_age = rng.uniform(18, age)
    dob = VALUATION_DATE - _years(age)
    return pd.DataFrame({
        "status": "active",
        "date_of_birth": dob,
        "date_joined": dob + _years(join_age),
        "date_left": pd.NaT,
        "date_retired": pd.NaT,
        "pensionable_salary": _salary(age, age - join_age, rng),
        "annual_pension": np.nan,
    })


def _deferreds(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.uniform(25, 64.9, n)
    join_age = rng.uniform(18, age - 2)
    # Left at least 2 years after joining, and before today
    leave_age = join_age + 2 + rng.uniform(0, 1, n) * (age - join_age - 2)
    salary = _salary(leave_age, leave_age - join_age, rng)
    dob = VALUATION_DATE - _years(age)
    return pd.DataFrame({
        "status": "deferred",
        "date_of_birth": dob,
        "date_joined": dob + _years(join_age),
        "date_left": dob + _years(leave_age),
        "date_retired": pd.NaT,
        "pensionable_salary": salary,  # salary at the date of leaving
        "annual_pension": np.round((leave_age - join_age) * salary * ACCRUAL_RATE, 2),
    })


def _pensioners(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = rng.uniform(55, 95, n)
    retire_age = rng.uniform(55, np.minimum(65, age))
    join_age = rng.uniform(18, retire_age - 5)
    salary = _salary(retire_age, retire_age - join_age, rng)
    dob = VALUATION_DATE - _years(age)
    retired = dob + _years(retire_age)
    return pd.DataFrame({
        "status": "pensioner",
        "date_of_birth": dob,
        "date_joined": dob + _years(join_age),
        "date_left": retired,
        "date_retired": retired,
        "pensionable_salary": np.nan,  # schemes rarely hold this for pensioners
        "annual_pension": np.round((retire_age - join_age) * salary * ACCRUAL_RATE, 2),
    })


def build_clean_members(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Build n consistent member records, shuffled, with IDs M000001 upwards."""
    counts = rng.multinomial(n, list(STATUS_MIX.values()))
    df = pd.concat(
        [_actives(counts[0], rng), _deferreds(counts[1], rng), _pensioners(counts[2], rng)],
        ignore_index=True,
    )
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    df["sex"] = rng.choice(["M", "F"], size=len(df))
    df["member_id"] = [f"M{i:06d}" for i in range(1, len(df) + 1)]
    return df[COLUMNS]


# ---------------------------------------------------------------------------
# Stage 2: break some records, and record exactly what was broken
# ---------------------------------------------------------------------------

def _break_record(df: pd.DataFrame, i: int, error_type: str, rng: np.random.Generator):
    """Apply one error to row i (in place).

    Returns (column changed, its original value, extra row to append or None).
    """
    if error_type == "missing_date_of_birth":
        column, original = "date_of_birth", df.at[i, "date_of_birth"]
        df.at[i, column] = pd.NaT
    elif error_type == "missing_sex":
        column, original = "sex", df.at[i, "sex"]
        df.at[i, column] = None
    elif error_type == "invalid_sex_code":
        column, original = "sex", df.at[i, "sex"]
        df.at[i, column] = rng.choice(["U", "X", "Male", "f"])
    elif error_type == "missing_salary":
        column, original = "pensionable_salary", df.at[i, "pensionable_salary"]
        df.at[i, column] = np.nan
    elif error_type == "salary_typo":
        # Two classic typos: extra zeros, or a monthly figure entered as annual
        column, original = "pensionable_salary", df.at[i, "pensionable_salary"]
        df.at[i, column] = round(original * rng.choice([100, 1 / 12]))
    elif error_type == "joined_before_age_16":
        column, original = "date_joined", df.at[i, "date_joined"]
        df.at[i, column] = df.at[i, "date_of_birth"] + pd.Timedelta(days=int(rng.uniform(0, 15) * 365.25))
    elif error_type == "left_before_joined":
        # Dates keyed into the wrong columns
        column, original = "date_joined", df.at[i, "date_joined"]
        df.at[i, "date_joined"], df.at[i, "date_left"] = df.at[i, "date_left"], original
    elif error_type == "date_of_birth_century_error":
        # e.g. 1972 keyed as 2072
        column, original = "date_of_birth", df.at[i, "date_of_birth"]
        df.at[i, column] = original + pd.DateOffset(years=100)
    elif error_type == "active_with_leaving_date":
        column, original = "date_left", df.at[i, "date_left"]
        service_days = (VALUATION_DATE - df.at[i, "date_joined"]).days
        df.at[i, column] = df.at[i, "date_joined"] + pd.Timedelta(days=int(rng.uniform(0.2, 0.9) * service_days))
    elif error_type == "pensioner_missing_retirement_date":
        column, original = "date_retired", df.at[i, "date_retired"]
        df.at[i, column] = pd.NaT
    elif error_type == "duplicate_record":
        # The same member sent twice, identical
        return "(whole record)", None, df.loc[i].copy()
    elif error_type == "duplicate_id_conflicting":
        # Same member ID, but the two copies disagree on date of birth
        extra = df.loc[i].copy()
        extra["date_of_birth"] = extra["date_of_birth"] + pd.Timedelta(days=int(rng.integers(1, 400)))
        return "date_of_birth", df.at[i, "date_of_birth"], extra
    else:
        raise ValueError(f"Unknown error type: {error_type}")
    return column, original, None


def inject_errors(
    clean: pd.DataFrame, rng: np.random.Generator, plan: dict[str, float] = ERROR_PLAN
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (dirty membership file, answer key of injected errors)."""
    df = clean.copy()
    untouched = pd.Series(True, index=df.index)  # one error per record at most
    log, extra_rows = [], []

    for error_type, share in plan.items():
        eligible = untouched.copy()
        if error_type in ELIGIBLE_STATUS:
            eligible &= df["status"].eq(ELIGIBLE_STATUS[error_type])
        candidates = df.index[eligible]
        k = min(max(1, round(share * len(df))), len(candidates))
        for i in rng.choice(candidates, size=k, replace=False):
            column, original, extra = _break_record(df, i, error_type, rng)
            untouched[i] = False
            if extra is not None:
                extra_rows.append(extra)
            log.append({
                "member_id": df.at[i, "member_id"],
                "error_type": error_type,
                "column": column,
                "original_value": original,
            })

    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
        df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    return df, pd.DataFrame(log)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def generate_files(members: int, seed: int, out: Path, verbose: bool = True) -> tuple[Path, Path]:
    """Write membership.csv and injected_errors.csv; return their paths."""
    rng = np.random.default_rng(seed)
    clean = build_clean_members(members, rng)
    dirty, answer_key = inject_errors(clean, rng)

    out.mkdir(parents=True, exist_ok=True)
    membership_path, key_path = out / "membership.csv", out / "injected_errors.csv"
    dirty.to_csv(membership_path, index=False, date_format="%Y-%m-%d")
    answer_key.to_csv(key_path, index=False, date_format="%Y-%m-%d")

    if verbose:
        duplicates = len(dirty) - len(clean)
        print(f"Wrote {len(dirty):,} records ({len(clean):,} members + {duplicates:,} duplicate rows) "
              f"to {membership_path}")
        print(f"Injected {len(answer_key):,} errors (answer key: {key_path}):")
        print(answer_key["error_type"].value_counts().to_string())
    return membership_path, key_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--members", type=int, default=5000, help="number of members (default 5000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed, for repeatable output")
    parser.add_argument("--out", type=Path, default=Path("data"), help="output folder (default: data)")
    args = parser.parse_args()
    generate_files(args.members, args.seed, args.out)


if __name__ == "__main__":
    main()
