"""
plot_split_distributions.py
===========================
Create strip plots and/or swarm plots for molecular descriptor variables
grouped by a split column such as active vs decoy.

Default input:
  data/processed/features_50_train.csv

Default outputs:
  plots/split_distributions_train/strip_page_01.png
  plots/split_distributions_train/swarm_page_01.png

Run directly:
  python src/plot_split_distributions.py
  python src/plot_split_distributions.py --kind both
  python src/plot_split_distributions.py --kind swarm --swarm-sample-per-split 750
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "processed" / "features_50_train.csv"
DEFAULT_OUT_DIR = ROOT / "plots" / "split_distributions_train"
DEFAULT_SPLIT_COL = "split"
DEFAULT_EXCLUDE_COLS = {
    "smiles",
    "compound_id",
    "label",
    "split",
    "dataset_split",
    "pIC50",
    "ExactMW",
    "EStateMin",
    "EStateMax",
    "PEOE_VSA_neg",
    "NumRadicalElec",
}
DEFAULT_VARIABLES_PER_PAGE = 12
DEFAULT_COL_WRAP = 4
DEFAULT_RANDOM_STATE = 42


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_data(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    return pd.read_csv(input_path)


def _split_order(df: pd.DataFrame, split_col: str) -> list[str]:
    values = df[split_col].dropna().astype(str)
    preferred = [value for value in ["active", "decoy"] if value in set(values)]
    remaining = sorted(value for value in values.unique() if value not in preferred)
    return preferred + remaining


def _numeric_variables(
    df: pd.DataFrame,
    split_col: str,
    include_cols: list[str] | None = None,
    exclude_cols: set[str] | None = None,
) -> list[str]:
    if split_col not in df.columns:
        raise KeyError(f"Split column not found: {split_col}")

    exclude = set(DEFAULT_EXCLUDE_COLS if exclude_cols is None else exclude_cols)
    exclude.add(split_col)

    if include_cols:
        include_cols = [col for col in include_cols if col not in exclude]
        missing = [col for col in include_cols if col not in df.columns]
        if missing:
            raise KeyError(f"Requested variable(s) not found: {missing}")
        non_numeric = [
            col for col in include_cols if not pd.api.types.is_numeric_dtype(df[col])
        ]
        if non_numeric:
            raise TypeError(f"Requested variable(s) are not numeric: {non_numeric}")
        return include_cols

    return [
        col
        for col in df.columns
        if col not in exclude and pd.api.types.is_numeric_dtype(df[col])
    ]


def _sample_for_swarm(
    df: pd.DataFrame,
    split_col: str,
    max_per_split: int | None,
    random_state: int,
) -> pd.DataFrame:
    if max_per_split is None or max_per_split <= 0:
        return df

    sampled_groups = []
    for _, group in df.groupby(split_col, dropna=False):
        sampled_groups.append(
            group.sample(
                n=min(len(group), max_per_split),
                random_state=random_state,
            )
        )

    return pd.concat(sampled_groups, ignore_index=True)


def _plot_page(
    page_df: pd.DataFrame,
    variables: list[str],
    split_col: str,
    split_order: list[str],
    kind: str,
    out_path: Path,
    col_wrap: int,
) -> None:
    long_df = page_df[[split_col, *variables]].melt(
        id_vars=split_col,
        value_vars=variables,
        var_name="variable",
        value_name="value",
    )
    long_df = long_df.dropna(subset=[split_col, "value"])
    long_df[split_col] = long_df[split_col].astype(str)

    common_kwargs = {
        "data": long_df,
        "x": split_col,
        "y": "value",
        "hue": split_col,
        "col": "variable",
        "col_wrap": col_wrap,
        "sharey": False,
        "order": split_order,
        "hue_order": split_order,
        "legend": False,
        "height": 3.0,
        "aspect": 1.0,
        "palette": {"active": "#1b9e77", "decoy": "#7570b3"},
    }
    if kind == "strip":
        grid = sns.catplot(
            kind="strip",
            jitter=0.25,
            alpha=0.28,
            size=1.8,
            linewidth=0,
            **common_kwargs,
        )
    elif kind == "swarm":
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*points cannot be placed.*",
                category=UserWarning,
            )
            grid = sns.catplot(
                kind="swarm",
                alpha=0.65,
                size=1.3,
                linewidth=0,
                **common_kwargs,
            )
    else:
        raise ValueError(f"Unsupported plot kind: {kind}")

    grid.set_axis_labels("", "")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="x", visible=False)

    title = f"{kind.title()} plots by {split_col}"
    grid.figure.suptitle(title, y=1.02, fontsize=14)

    with warnings.catch_warnings():
        if kind == "swarm":
            warnings.filterwarnings(
                "ignore",
                message=".*points cannot be placed.*",
                category=UserWarning,
            )
        grid.figure.tight_layout()
        grid.figure.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(grid.figure)


def generate_plots(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path = DEFAULT_OUT_DIR,
    split_col: str = DEFAULT_SPLIT_COL,
    kind: str = "both",
    variables: list[str] | None = None,
    variables_per_page: int = DEFAULT_VARIABLES_PER_PAGE,
    col_wrap: int = DEFAULT_COL_WRAP,
    swarm_sample_per_split: int | None = 250,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[Path]:
    sns.set_theme(style="whitegrid", context="notebook")

    df = _load_data(input_path)
    variable_cols = _numeric_variables(df, split_col=split_col, include_cols=variables)
    if not variable_cols:
        raise ValueError("No numeric variables found to plot.")

    out_dir.mkdir(parents=True, exist_ok=True)
    order = _split_order(df, split_col)
    kinds = ["strip", "swarm"] if kind == "both" else [kind]
    generated: list[Path] = []

    for plot_kind in kinds:
        plot_df = df
        if plot_kind == "swarm":
            plot_df = _sample_for_swarm(
                df,
                split_col=split_col,
                max_per_split=swarm_sample_per_split,
                random_state=random_state,
            )

        page_count = math.ceil(len(variable_cols) / variables_per_page)
        for page_idx in range(page_count):
            start = page_idx * variables_per_page
            stop = start + variables_per_page
            page_variables = variable_cols[start:stop]
            out_path = out_dir / f"{plot_kind}_page_{page_idx + 1:02d}.png"
            _plot_page(
                page_df=plot_df,
                variables=page_variables,
                split_col=split_col,
                split_order=order,
                kind=plot_kind,
                out_path=out_path,
                col_wrap=col_wrap,
            )
            generated.append(out_path)

    summary_path = out_dir / "plotted_variables.csv"
    pd.DataFrame({"variable": variable_cols}).to_csv(summary_path, index=False)
    generated.append(summary_path)
    return generated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot numeric variables as strip/swarm plots grouped by split."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input CSV file.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    parser.add_argument("--split-col", default=DEFAULT_SPLIT_COL, help="Grouping column.")
    parser.add_argument(
        "--kind",
        choices=["strip", "swarm", "both"],
        default="both",
        help="Plot type to generate.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=None,
        help="Optional numeric variables to plot. Defaults to all descriptor columns.",
    )
    parser.add_argument(
        "--variables-per-page",
        type=int,
        default=DEFAULT_VARIABLES_PER_PAGE,
        help="Number of variables per output image.",
    )
    parser.add_argument(
        "--col-wrap",
        type=int,
        default=DEFAULT_COL_WRAP,
        help="Facet columns per output image.",
    )
    parser.add_argument(
        "--swarm-sample-per-split",
        type=int,
        default=250,
        help=(
            "Maximum rows per split for swarm plots. Use 0 to disable sampling, "
            "but full swarms can be slow for large datasets."
        ),
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for swarm sampling.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    input_path = _resolve_path(args.input)
    out_dir = _resolve_path(args.out_dir)
    sample_limit = (
        None if args.swarm_sample_per_split == 0 else args.swarm_sample_per_split
    )
    outputs = generate_plots(
        input_path=input_path,
        out_dir=out_dir,
        split_col=args.split_col,
        kind=args.kind,
        variables=args.variables,
        variables_per_page=args.variables_per_page,
        col_wrap=args.col_wrap,
        swarm_sample_per_split=sample_limit,
        random_state=args.random_state,
    )

    print("Generated split distribution plot files:")
    for output in outputs:
        print(f"  {output}")
