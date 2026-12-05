"""Run the data-quality checks on a membership file and write an Excel report.

    python -m pdq.report data/membership.csv --answer-key data/injected_errors.csv

The report has these sheets:
    Summary          - every check, with how many records it flagged
    Records to query - each flagged record in full, with its issues listed
    Issues           - one row per (record, failed check), for filtering
    Evaluation       - detection rate against the answer key (if given)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font

from pdq.checks import load_membership, run_checks, summarise
from pdq.evaluate import evaluate


def records_to_query(df: pd.DataFrame, issues: pd.DataFrame) -> pd.DataFrame:
    """Each flagged record once, with its issues joined into one column."""
    by_row = issues.groupby("file_row")["check"].agg("; ".join).rename("issues")
    flagged = df.loc[by_row.index - 2].copy()
    flagged.insert(0, "file_row", by_row.index)
    flagged.insert(1, "issues", by_row.to_numpy())
    return flagged.reset_index(drop=True)


def _write_sheet(writer: pd.ExcelWriter, df: pd.DataFrame, name: str) -> None:
    """Write a sheet with a bold, frozen, filterable header and sensible widths."""
    df.to_excel(writer, sheet_name=name, index=False)
    ws = writer.sheets[name]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for column_cells in ws.columns:
        header = column_cells[0].value or ""
        longest = max(len(str(c.value)) for c in column_cells if c.value is not None)
        # +5 on the header leaves room for the filter arrow
        width = max(longest + 2, len(str(header)) + 5)
        ws.column_dimensions[column_cells[0].column_letter].width = min(width, 120)
        if header.startswith("date_"):
            for c in column_cells[1:]:
                c.number_format = "dd/mm/yyyy"
        elif header.endswith("_rate"):
            for c in column_cells[1:]:
                c.number_format = "0.0%"
        elif header in ("pensionable_salary", "annual_pension"):
            for c in column_cells[1:]:
                c.number_format = "#,##0.00"


def run_report(membership: Path, answer_key: Path | None, out: Path) -> Path:
    """Check the file, print a summary, write the Excel report; return its path."""
    df = load_membership(membership)
    issues = run_checks(df)
    summary = summarise(issues)

    flagged_rows = issues["file_row"].nunique()
    print(f"Checked {len(df):,} records: {flagged_rows:,} flagged "
          f"({flagged_rows / len(df):.1%}), {len(issues):,} issues in total.\n")
    print(summary.loc[summary["records_flagged"] > 0, ["check", "severity", "records_flagged"]]
          .to_string(index=False))

    sheets = {
        "Summary": summary,
        "Records to query": records_to_query(df, issues),
        "Issues": issues,
    }

    if answer_key:
        by_type, false_alarms = evaluate(issues, pd.read_csv(answer_key, dtype={"member_id": str}))
        sheets["Evaluation"] = by_type
        total = by_type.iloc[-1]
        print(f"\nAgainst the answer key: detected {total['detected']} of {total['injected']} "
              f"injected errors ({total['detection_rate']:.1%}); "
              f"{false_alarms['member_id'].nunique()} false alarms.")
        missed = by_type[(by_type["detection_rate"] < 1) & (by_type["error_type"] != "TOTAL")]
        if not missed.empty:
            print("Not fully detected:")
            print(missed[["error_type", "injected", "detected"]].to_string(index=False))

    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "data_quality_report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        for name, sheet in sheets.items():
            _write_sheet(writer, sheet, name)
    print(f"\nReport written to {report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run data-quality checks on a membership file.")
    parser.add_argument("membership", type=Path, help="membership CSV to check")
    parser.add_argument("--answer-key", type=Path, help="injected_errors.csv from the generator, to score the checks")
    parser.add_argument("--out", type=Path, default=Path("output"), help="output folder (default: output)")
    args = parser.parse_args()
    run_report(args.membership, args.answer_key, args.out)


if __name__ == "__main__":
    main()
