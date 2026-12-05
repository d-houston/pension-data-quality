"""Settings shared by the generator and the checks.

Keeping them in one place means the rules are easy to find and change, and
the generator and the checker can never disagree about, say, the valuation
date.
"""

import pandas as pd

VALUATION_DATE = pd.Timestamp("2025-12-31")

VALID_STATUSES = {"active", "deferred", "pensioner"}
VALID_SEX_CODES = {"M", "F"}

MIN_JOIN_AGE = 16              # nobody should join the scheme younger than this
EARLIEST_RETIREMENT_AGE = 55   # earlier retirement is possible (ill health) but worth querying
NORMAL_RETIREMENT_AGE = 65
MAX_PLAUSIBLE_AGE = 110

# A salary is "out of line" if it is less than a quarter, or more than four
# times, the median salary of active members in the same 5-year age band.
SALARY_LOW_RATIO = 0.25
SALARY_HIGH_RATIO = 4.0
