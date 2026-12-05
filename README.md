# Pension data-quality checker

[![tests](https://github.com/d-houston/pension-data-quality/actions/workflows/tests.yml/badge.svg)](https://github.com/d-houston/pension-data-quality/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

Automated data-quality checks for a defined benefit pension scheme's membership
file, plus a machine learning step that estimates missing salaries.

> **All data is synthetic.** The project generates its own made-up membership
> file. No real scheme, member or employer data is used.

## The problem

Before a pension scheme can be valued, or its liabilities insured through a
buy-in or buy-out, the membership data has to be checked. Real files contain
missing dates of birth, impossible dates, duplicate members, typos in salaries
and status codes that contradict the dates. Checking this by hand in Excel is
slow and inconsistent, and gaps such as missing salaries still need a sensible
estimate.

## What it does

1. **Generates** a realistic synthetic scheme of 5,000 active, deferred and
   pensioner members. It then deliberately breaks 330 records in 12 realistic
   ways and saves an **answer key** of exactly what was broken.
2. **Checks** the file against 22 rules, each rated *error* (must fix) or
   *warning* (query with the administrator), and writes an Excel report.
3. **Estimates** missing salaries. Three methods are compared using
   cross-validation, the best one is used, and every estimate is marked as an
   estimate.
4. **Scores itself** against the answer key: how many errors were found, and
   how close the salary estimates are to the true values.

## Results

### Data-quality checks

| | |
|---|---|
| Records checked | 5,030 (5,000 members + 30 duplicate rows) |
| Injected errors detected | **330 of 330 (100%)** |
| False alarms (clean records flagged) | **0** |

The 100% is expected, because the checks were written knowing which kinds of
error the generator creates. The useful part is the *method*. An error only
counts as detected if the check designed for it fires, not if it is flagged
by coincidence. The report also shows **knock-on effects**: each of the 10
century typos in a date of birth (e.g. 2072 for 1972) also trips "joined
before age 16", and some trip "retired before 55". That's how one bad field
spreads through a real dataset.

The Excel report (`output/data_quality_report.xlsx`) has these sheets:
- **Summary:** every check, with how many records it flagged.
- **Records to query:** each flagged record with its issues listed; the sheet you'd send to an administrator.
- **Issues:** one row per failed check, for filtering.
- **Evaluation:** detection rate by error type.

**Records to query:** each flagged record with the reason, ready to send to the administrator. Row 178 shows a salary typo (£8.28m) caught by the age-band median check.

![Records to query sheet](docs/records-to-query.png)

**Summary:** every check, its severity and how many records it flagged.

![Summary sheet](docs/summary.png)

### Missing-salary estimates

150 active members have no salary. Each method was trained on the 2,202 clean
active records, using age and length of service:

Two measures are reported, because they answer different questions:

- **Per member:** how far out is a typical single estimate?
- **Total salary:** how far out is the total for all 150 members? For
  scheme-level work like a valuation or a buy-in quote, this is the one that
  matters.

| Method | Per member, £ (true) | Per member, % (true) | Total salary (true) | Total salary (cross-validated) |
|---|---|---|---|---|
| Age-band median (baseline) | £12,708 | 25.2% | −5.4% | −5.4% |
| Linear regression (log salary) | £11,727 | 24.1% | −0.7% | +0.3% |
| **Gradient boosting (log salary)** | **£11,286** | **23.7%** | **−0.9%** | **+0.3%** |

*"True" = against the real salaries the generator removed; "cross-validated" = on clean records, each predicted by a model that never saw it.*

**Gradient boosting** was picked on cross-validated £ error alone, as it would
have to be with real data, where the true values are unknown. The answer key
then confirmed it was the right choice.

**Individual estimates are rough, and can't be much better with these
inputs.** The generator gives salaries about ±30% random variation that age and
service can't explain (standing in for grade, role and so on). Even a model
that knew the generator's exact formula would be about 25% out per member. So
an estimate like this is never good enough for one member's benefits: that's a
query for the administrator. Better data sources would be last year's salary
or contributions, if the file had them.

**The total is what the estimates are for, and it needed a fix.** Models
trained on log(salary) predict the *median* salary for a given age and
service, not the average. With skewed pay, that understates the total: the
first version was **5.6% too low**. A smearing correction (Duan, 1983)
rescales the estimates and brings the total to **within 1%**. The trade-off is
slightly worse per-member error (23.7% instead of 22.3%), which is the right
way round for scheme-level work. The age-band median baseline has the same
problem: it is 5.4% low.

## How this fits real practice

In pension administration and actuarial work, the normal fix for a data
problem is to **raise a query with the administrator** and use the corrected
figure. Estimates are a temporary, documented fallback: for example, when a
valuation or buy-in quote can't wait for every query to be answered. Insurers
handle this with a "true-up" once the final data is in. The project is built
around that order of priority:

1. **Queries come first.** The main output is the "Records to query" sheet:
   the list you would send to the administrator, with the reason for each
   record.
2. **Estimates are provisional.** Missing salaries are filled only so work can
   go ahead while queries are open. Every estimate is marked in the
   `salary_estimated` column, so it can be found and replaced when the real
   figure arrives.
3. **The model can also help decide what to ask about** (planned). A salary
   far from what the model predicts for that member's age and service is worth
   querying even if it passes the fixed checks. Used this way, the model
   doesn't replace the administrator's answer; it helps prioritise the
   questions.

## How to run it

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m pdq                     # generate -> check -> estimate, all in one go
python -m pdq --members 20000 --seed 7
pytest                            # run the tests
```

Each stage can also be run on its own:

```bash
python -m pdq.generate --members 5000 --seed 42
python -m pdq.report data/membership.csv --answer-key data/injected_errors.csv
python -m pdq.impute data/membership.csv --answer-key data/injected_errors.csv
```

## Project structure

```
pdq/
├── config.py      settings: valuation date, valid codes, age limits, salary thresholds
├── generate.py    synthetic membership file and answer key
├── checks.py      the 22 data-quality rules
├── evaluate.py    scores the checks against the answer key
├── report.py      Excel report
├── impute.py      missing-salary estimation and model comparison
└── __main__.py    runs the whole pipeline
tests/             32 pytest tests, run automatically on GitHub on every push
```

## Design decisions

- **Adding a rule means writing one function.** Each rule is a short function
  registered with a `@check(name, severity, description)` decorator, and the
  runner loops over everything registered.
- **Salary outliers are compared with people of a similar age.** A salary is
  flagged if it is under ¼ or over 4× the **median** for active members in the
  same 5-year age band. Fixed limits would miss a monthly figure entered for a
  high earner, and the median isn't skewed by the typos it is looking for.
- **Blank values are flagged once.** A missing date of birth is caught by the
  "missing" check, not again by every rule that uses the date of birth.
- **The model only learns from clean records.** Anything flagged by any check
  is left out of training, so typos can't teach it wrong patterns.
- **Estimates are always marked.** The output has a `salary_estimated` column,
  so estimated figures are never mistaken for real ones.
- **The salary model is judged on the total, not just per member.** A
  consistent understatement doesn't average out the way random error does, so
  the log models include a bias correction, and both measures are reported.
- **Sex is not used to estimate salary.** It shouldn't determine pay, and using
  it would build any existing pay gap into the estimates.

## What I'd do next

- Use the salary model as an extra check: flag recorded salaries that are far
  from the model's prediction, as candidate queries for the administrator.
- Make the generator harder, with typos close to the limits, and show the
  trade-off between missed errors and false alarms as the thresholds change.
- Accept Excel input, and map an administrator's own column names to the
  standard ones.
- Add more fields (grade, location, part-time proportion) so the salary model
  has more to learn from.
- Check pension amounts against service × salary × accrual rate.
