"""Run the whole pipeline in one go: generate -> check -> estimate.

    python -m pdq                      # 5,000 members, seed 42
    python -m pdq --members 20000 --seed 7
"""

import argparse
from pathlib import Path

from pdq.generate import generate_files
from pdq.impute import run_imputation
from pdq.report import run_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic membership file, check it and estimate missing salaries.")
    parser.add_argument("--members", type=int, default=5000, help="number of members (default 5000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder for generated data (default: data)")
    parser.add_argument("--out", type=Path, default=Path("output"), help="folder for results (default: output)")
    args = parser.parse_args()

    print("=== 1. Generate synthetic membership data ===")
    membership, answer_key = generate_files(args.members, args.seed, args.data)
    print("\n=== 2. Data-quality checks ===")
    run_report(membership, answer_key, args.out)
    print("\n=== 3. Estimate missing salaries ===")
    run_imputation(membership, answer_key, args.out)


if __name__ == "__main__":
    main()
