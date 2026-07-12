"""
merge_cluster_heatmaps.py
=========================
Create one triangular correlation heatmap from two clusters:
upper triangle from one cluster, lower triangle from another.

Examples:
  python src/merge_cluster_heatmaps.py \
    --input reports/clustering/features_50_train_clustered.csv \
    --variables MW logP TPSA HBD HBA RotBonds MolRefractivity FractionCSP3 \
    --upper-cluster 0 \
    --lower-cluster 1 \
    --output plots/combined/set3_cluster_correlation_triangles.png

  python src/merge_cluster_heatmaps.py \
    --set set2 \
    --upper-cluster 0 \
    --lower-cluster 1 \
    --output plots/combined/set2_cluster_correlation_triangles.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "reports" / "clustering" / "features_50_train_clustered.csv"
DEFAULT_OUTPUT = ROOT / "plots" / "combined" / "merged_cluster_heatmap.png"

VARIABLE_SETS = {
    "set1": [
        "NumHeavyAtoms",
        "NumRings",
        "NumAromaticRings",
        "NumAliphRings",
        "RingFusion",
        "MaxPartialCharge",
        "MinPartialCharge",
        "MaxAbsPartCharge",
        "fr_amide",
        "fr_NH0",
        "fr_NH1",
        "fr_NH2",
        "fr_C_O",
        "fr_C_O_noCOO",
        "fr_halogen",
        "fr_ArN",
        "fr_Ar_OH",
        "fr_sulfonamide",
    ],
    "set2": [
        "BalabanJ",
        "BertzCT",
        "Chi0v",
        "Chi1v",
        "Chi2v",
        "Kappa1",
        "Kappa2",
        "Kappa3",
        "HallKierAlpha",
        "LabuteASA",
        "PEOE_VSA_pos",
        "SMR_VSA1",
        "SlogP_VSA1",
        "EState_VSA1",
    ],
    "set3": [
        "MW",
        "logP",
        "TPSA",
        "HBD",
        "HBA",
        "RotBonds",
        "MolRefractivity",
        "FractionCSP3",
        "QED",
        "LipinskiHBD",
        "LipinskiHBA",
        "NumStereoCenters",
        "NumSatRings",
    ],
}


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _cluster_label(df: pd.DataFrame, cluster_id: int) -> str:
    if "cluster_label" not in df.columns:
        return f"Cluster {cluster_id}"
    labels = df.loc[df["cluster"] == cluster_id, "cluster_label"].dropna()
    if labels.empty:
        return f"Cluster {cluster_id}"
    return f"Cluster {cluster_id}: {labels.iloc[0]}"


def _resolve_variables(df: pd.DataFrame, set_name: str | None, variables: list[str] | None) -> list[str]:
    if variables:
        requested = variables
    elif set_name:
        requested = VARIABLE_SETS[set_name]
    else:
        raise ValueError("Provide either --set or --variables.")

    missing = [col for col in requested if col not in df.columns]
    if missing:
        raise KeyError(f"Variable(s) not found in input: {missing}")

    non_numeric = [col for col in requested if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise TypeError(f"Variable(s) are not numeric: {non_numeric}")

    return requested


def merge_cluster_heatmaps(
    input_path: Path = DEFAULT_INPUT,
    output_path: Path = DEFAULT_OUTPUT,
    set_name: str | None = None,
    variables: list[str] | None = None,
    upper_cluster: int = 0,
    lower_cluster: int = 1,
    method: str = "pearson",
    annotate: bool = True,
    figure_size: float | None = None,
) -> Path:
    df = pd.read_csv(input_path)
    if "cluster" not in df.columns:
        raise KeyError("Input must contain a 'cluster' column.")

    selected = _resolve_variables(df, set_name=set_name, variables=variables)
    missing_clusters = [
        cluster_id
        for cluster_id in [upper_cluster, lower_cluster]
        if cluster_id not in set(df["cluster"].dropna())
    ]
    if missing_clusters:
        raise ValueError(f"Cluster(s) not found in input: {missing_clusters}")

    upper_corr = df.loc[df["cluster"] == upper_cluster, selected].corr(method=method)
    lower_corr = df.loc[df["cluster"] == lower_cluster, selected].corr(method=method)

    upper_mask = np.triu(np.ones(upper_corr.shape, dtype=bool), k=1)
    lower_mask = np.tril(np.ones(lower_corr.shape, dtype=bool), k=-1)

    merged_values = np.full(upper_corr.shape, np.nan, dtype=float)
    merged_values[upper_mask] = upper_corr.to_numpy()[upper_mask]
    merged_values[lower_mask] = lower_corr.to_numpy()[lower_mask]
    np.fill_diagonal(merged_values, 1.0)
    merged = pd.DataFrame(merged_values, index=selected, columns=selected)

    size = figure_size or max(8, len(selected) * 0.62)
    fig, ax = plt.subplots(figsize=(size, size))
    sns.heatmap(
        merged,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.25,
        linecolor="white",
        annot=annotate,
        fmt=".2f",
        cbar_kws={"label": f"{method.title()} correlation"},
        ax=ax,
    )
    ax.set_title(
        f"Upper: {_cluster_label(df, upper_cluster)}\n"
        f"Lower: {_cluster_label(df, lower_cluster)}",
        pad=14,
    )
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge two cluster correlation heatmaps into one triangular heatmap.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Clustered CSV input.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output PNG path.")
    parser.add_argument("--set", choices=sorted(VARIABLE_SETS), default=None, help="Predefined variable set.")
    parser.add_argument("--variables", nargs="+", default=None, help="Explicit variable names.")
    parser.add_argument("--upper-cluster", type=int, default=0, help="Cluster used for upper triangle.")
    parser.add_argument("--lower-cluster", type=int, default=1, help="Cluster used for lower triangle.")
    parser.add_argument("--method", choices=["pearson", "spearman", "kendall"], default="pearson")
    parser.add_argument("--no-annotate", action="store_true", help="Hide cell correlation values.")
    parser.add_argument("--figure-size", type=float, default=None, help="Square figure size in inches.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    output = merge_cluster_heatmaps(
        input_path=_resolve_path(args.input),
        output_path=_resolve_path(args.output),
        set_name=args.set,
        variables=args.variables,
        upper_cluster=args.upper_cluster,
        lower_cluster=args.lower_cluster,
        method=args.method,
        annotate=not args.no_annotate,
        figure_size=args.figure_size,
    )
    print(f"Saved merged heatmap: {output}")
