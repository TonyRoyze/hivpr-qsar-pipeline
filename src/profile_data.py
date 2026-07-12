"""
profile_data.py
===============
Generate Sweetviz data profiling reports for the processed HIV data.

Default input:
  data/processed/features_50_train.csv

Default outputs:
  reports/data_profile/features_50_train_profile.html
  reports/data_profile/features_50_train_active_vs_decoy.html
  reports/data_profile/features_50_train_summary.csv

Run directly:
  python src/profile_data.py
  python src/profile_data.py --input data/processed/parsed.csv
  python src/profile_data.py --include-identifiers
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if not hasattr(np, "NaN"):
    np.NaN = np.nan

import sweetviz as sv


ROOT = Path(__file__).resolve().parent.parent
DATA_PRO = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "data_profile"

DEFAULT_INPUT = DATA_PRO / "features_50_train.csv"
DEFAULT_TARGET = "label"
DEFAULT_SPLIT = "split"
DEFAULT_DROP_COLS = ["smiles", "compound_id", "dataset_split"]
ANALYSIS_EXCLUDE_COLS = [
    "pIC50",
    "ExactMW",
    "EStateMin",
    "EStateMax",
    "PEOE_VSA_neg",
    "NumRadicalElec",
]


def _load_data(path: Path, sample: int | None = None, random_state: int = 42) -> pd.DataFrame:
    df = pd.read_csv(path)
    if sample is not None and sample > 0 and sample < len(df):
        df = df.sample(sample, random_state=random_state).reset_index(drop=True)
    return df


def _numeric_feature_config(df: pd.DataFrame, target: str | None = None) -> sv.FeatureConfig:
    force_num = [
        col
        for col in df.columns
        if col != target and pd.api.types.is_numeric_dtype(df[col])
    ]
    return sv.FeatureConfig(force_num=force_num)


def _profile_frame(
    df: pd.DataFrame,
    name: str,
    out_path: Path,
    target: str | None = DEFAULT_TARGET,
) -> None:
    target_feat = target if target in df.columns else None
    report = sv.analyze(
        (df, name),
        target_feat=target_feat,
        feat_cfg=_numeric_feature_config(df, target=target_feat),
    )
    report.show_html(str(out_path), open_browser=False)


def _profile_active_vs_decoy(
    df: pd.DataFrame,
    name: str,
    out_path: Path,
    split_col: str = DEFAULT_SPLIT,
) -> bool:
    if split_col not in df.columns:
        return False

    split_values = set(df[split_col].dropna().astype(str).str.lower())
    if not {"active", "decoy"}.issubset(split_values):
        return False

    condition = df[split_col].astype(str).str.lower() == "active"
    if not condition.any() or condition.all():
        return False

    compare_df = df.drop(columns=[col for col in [split_col, DEFAULT_TARGET] if col in df.columns])
    report = sv.compare_intra(
        compare_df,
        condition,
        ("active", "decoy"),
        feat_cfg=_numeric_feature_config(compare_df),
    )
    report.show_html(str(out_path), open_browser=False)
    return True


def _summary_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        series = df[col]
        numeric = pd.api.types.is_numeric_dtype(series)
        row = {
            "column": col,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "missing_fraction": float(series.isna().mean()),
            "unique": int(series.nunique(dropna=True)),
        }
        if numeric:
            row.update(
                {
                    "mean": series.mean(),
                    "std": series.std(),
                    "min": series.min(),
                    "median": series.median(),
                    "max": series.max(),
                }
            )
        else:
            mode = series.mode(dropna=True)
            row.update(
                {
                    "mean": None,
                    "std": None,
                    "min": None,
                    "median": None,
                    "max": None,
                    "top_value": mode.iloc[0] if not mode.empty else None,
                    "top_value_count": int((series == mode.iloc[0]).sum()) if not mode.empty else 0,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def run(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = REPORT_DIR,
    target: str | None = DEFAULT_TARGET,
    split_col: str = DEFAULT_SPLIT,
    include_identifiers: bool = False,
    sample: int | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _load_data(input_path, sample=sample)

    if not include_identifiers:
        drop_cols = [col for col in DEFAULT_DROP_COLS if col in df.columns]
        df = df.drop(columns=drop_cols)
    df = df.drop(columns=[col for col in ANALYSIS_EXCLUDE_COLS if col in df.columns])

    stem = input_path.stem
    if sample is not None and sample > 0:
        stem = f"{stem}_sample_{min(sample, len(df))}"

    profile_path = out_dir / f"{stem}_profile.html"
    compare_path = out_dir / f"{stem}_active_vs_decoy.html"
    summary_path = out_dir / f"{stem}_summary.csv"

    generated = []
    _summary_frame(df).to_csv(summary_path, index=False)
    generated.append(summary_path)

    _profile_frame(df, name=stem, out_path=profile_path, target=target)
    generated.append(profile_path)

    if _profile_active_vs_decoy(df, name=stem, out_path=compare_path, split_col=split_col):
        generated.append(compare_path)

    return generated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Sweetviz profiling reports.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="CSV file to profile.")
    parser.add_argument("--out-dir", default=str(REPORT_DIR), help="Directory for HTML reports.")
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help="Optional target column for Sweetviz associations. Use '' to disable.",
    )
    parser.add_argument(
        "--split-col",
        default=DEFAULT_SPLIT,
        help="Column used for the active-vs-decoy comparison report.",
    )
    parser.add_argument(
        "--include-identifiers",
        action="store_true",
        help="Keep high-cardinality identifier columns such as SMILES and compound_id.",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional row sample size for faster exploratory reports.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    target = args.target if args.target else None
    outputs = run(
        input_path=Path(args.input),
        out_dir=Path(args.out_dir),
        target=target,
        split_col=args.split_col,
        include_identifiers=args.include_identifiers,
        sample=args.sample,
    )
    print("Generated Sweetviz report(s):")
    for output in outputs:
        print(f"  {output}")
