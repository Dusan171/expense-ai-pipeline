"""Compare results.csv with the expected answers in golden.csv: python evaluate.py

The pipeline never reads golden.csv. The exit code is 1 if anything differs.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLUMNS = ["category", "amount_eur", "decision"]


def read(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def main() -> int:
    results_path = ROOT / "results.csv"
    if not results_path.is_file():
        print("results.csv does not exist yet. Run python main.py first.")
        return 1
    expected, actual = read(ROOT / "golden.csv"), read(results_path)
    differences = 0
    for claim_id, row in expected.items():
        for column in COLUMNS:
            value = actual.get(claim_id, {}).get(column, "missing")
            if value != row[column]:
                differences += 1
                print(f"claim {claim_id}: {column} is {value}, expected {row[column]}")
    print(f"{len(expected)} claims compared, {differences} differences")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
