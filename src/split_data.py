"""
split_data.py
=============
Step 2 - Split the parsed molecule table into train and test sets before
featurization or EDA.

Default input:
  data/processed/parsed.csv

Default outputs:
  data/processed/parsed_train.csv
  data/processed/parsed_test.csv
  reports/data_split/split_summary.csv

Run directly:
  python src/split_data.py
  python src/split_data.py --test-size 0.2 --random-state 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
DATA_PRO = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "data_split"

DEFAULT_INPUT = DATA_PRO / "parsed.csv"
DEFAULT_TRAIN_OUT = DATA_PRO / "parsed_train.csv"
DEFAULT_TEST_OUT = DATA_PRO / "parsed_test.csv"
DEFAULT_SUMMARY_OUT = REPORT_DIR / "split_summary.csv"
DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42
DEFAULT_STRATIFY_COL = "label"
DATASET_SPLIT_COL = "dataset_split"


def _validate_split_args(df: pd.DataFrame, stratify_col: str | None) -> pd.Series | None:
    if stratify_col is None:
        return None
    if stratify_col not in df.columns:
        raise KeyError(f"Stratify column not found: {stratify_col}")

    stratify = df[stratify_col]
    counts = stratify.value_counts(dropna=False)
    if (counts < 2).any():
        rare = counts[counts < 2].index.tolist()
        raise ValueError(
            f"Cannot stratify by {stratify_col}; class(es) with fewer than 2 rows: {rare}"
        )
    return stratify


def _split_summary(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    if label_col in df.columns:
        summary = (
            df.groupby([DATASET_SPLIT_COL, label_col], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
        )
        totals = df.groupby(DATASET_SPLIT_COL, dropna=False).size().rename("split_rows")
        summary["split_rows"] = summary[DATASET_SPLIT_COL].map(totals)
        summary["fraction_within_split"] = summary["rows"] / summary["split_rows"]
        return summary

    return (
        df.groupby(DATASET_SPLIT_COL, dropna=False)
        .size()
        .rename("rows")
        .reset_index()
    )


def run(
    input_path: Path = DEFAULT_INPUT,
    train_out: Path = DEFAULT_TRAIN_OUT,
    test_out: Path = DEFAULT_TEST_OUT,
    summary_out: Path = DEFAULT_SUMMARY_OUT,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    stratify_col: str | None = DEFAULT_STRATIFY_COL,
) -> list[Path]:
    if not 0 < test_size < 1:
        raise ValueError("--test-size must be between 0 and 1")

    df = pd.read_csv(input_path)
    stratify = _validate_split_args(df, stratify_col)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
        shuffle=True,
    )

    train_df = train_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)
    train_df[DATASET_SPLIT_COL] = "train"
    test_df[DATASET_SPLIT_COL] = "test"

    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    combined = pd.concat([train_df, test_df], ignore_index=True)
    _split_summary(combined).to_csv(summary_out, index=False)

    print(f"  Input   : {len(df):,} rows from {input_path}")
    print(f"  Train   : {len(train_df):,} rows -> {train_out}")
    print(f"  Test    : {len(test_df):,} rows -> {test_out}")
    print(f"  Summary : {summary_out}")
    return [train_out, test_out, summary_out]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split parsed HIVPR data into train/test sets.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input parsed CSV.")
    parser.add_argument("--train-out", default=str(DEFAULT_TRAIN_OUT), help="Output train CSV.")
    parser.add_argument("--test-out", default=str(DEFAULT_TEST_OUT), help="Output test CSV.")
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY_OUT), help="Output split summary CSV.")
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Fraction held out for test.")
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE, help="Random seed.")
    parser.add_argument(
        "--stratify-col",
        default=DEFAULT_STRATIFY_COL,
        help="Column to stratify by. Use '' to disable stratification.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    stratify_col = args.stratify_col if args.stratify_col else None
    run(
        input_path=Path(args.input),
        train_out=Path(args.train_out),
        test_out=Path(args.test_out),
        summary_out=Path(args.summary_out),
        test_size=args.test_size,
        random_state=args.random_state,
        stratify_col=stratify_col,
    )
