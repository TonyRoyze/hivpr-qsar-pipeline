"""
eda_set1_clusters.py
====================
Cluster-wise EDA for Set 1 - Vidura variables.

Reads:
  data/clusters/cluster_*.csv

Writes:
  reports/eda_set1/
  plots/eda_set1/

Run directly:
  python src/eda_set1_clusters.py
"""

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw
from scipy import stats

warnings.filterwarnings("ignore", message=".*points cannot be placed.*")

ROOT = Path(__file__).resolve().parent.parent
CLUSTER_DIR = ROOT / "data" / "clusters"
REPORT_DIR = ROOT / "reports" / "eda_set1"
PLOT_DIR = ROOT / "plots" / "eda_set1"
ANALYSIS_EXCLUDE_COLS = {
    "pIC50",
    "ExactMW",
    "EStateMin",
    "EStateMax",
    "PEOE_VSA_neg",
    "NumRadicalElec",
}

SIZE_SHAPE_COLS = [
    "NumHeavyAtoms",
    "NumRings",
    "NumAromaticRings",
    "NumAliphRings",
    "RingFusion",
]
ELECTRONIC_COLS = [
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartCharge",
]
FUNCTIONAL_GROUP_COLS = [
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
]
EDA_COLS = SIZE_SHAPE_COLS + ELECTRONIC_COLS + FUNCTIONAL_GROUP_COLS


def _load_clusters(cluster_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(cluster_dir.glob("cluster_*.csv")):
        df = pd.read_csv(path)
        if "cluster" not in df.columns:
            cluster_id = path.stem.split("_")[1]
            df["cluster"] = int(cluster_id)
        df = df.drop(columns=[col for col in ANALYSIS_EXCLUDE_COLS if col in df.columns])
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No cluster CSVs found in {cluster_dir}")
    return pd.concat(frames, ignore_index=True)


def _available_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [col for col in columns if col in df.columns]


def _format_p(value: float) -> str:
    if pd.isna(value):
        return "p=NA"
    if value < 0.001:
        return f"p={value:.2e}"
    return f"p={value:.3f}"


def _welch_ttest_text(df: pd.DataFrame, col: str, group_col: str = "cluster") -> str:
    groups = []
    labels = []
    for label, group_df in df.groupby(group_col):
        values = group_df[col].dropna()
        if len(values) >= 2:
            groups.append(values)
            labels.append(str(label))
    if len(groups) != 2:
        return "Welch t-test: requires exactly two groups with n>=2"
    result = stats.ttest_ind(groups[0], groups[1], equal_var=False, nan_policy="omit")
    return f"Welch t-test cluster {labels[0]} vs {labels[1]}: t={result.statistic:.3g}, {_format_p(result.pvalue)}"


def _split_test_text(group_df: pd.DataFrame, col: str) -> str:
    if "split" not in group_df.columns:
        return "Tests unavailable: no split column"
    values = {
        split: group_df.loc[group_df["split"] == split, col].dropna()
        for split in ["active", "decoy"]
    }
    if any(len(series) == 0 for series in values.values()):
        return "Tests unavailable: active/decoy n=0"

    try:
        mw = stats.mannwhitneyu(values["active"], values["decoy"], alternative="two-sided")
        mw_text = f"Mann-Whitney U {_format_p(mw.pvalue)}"
    except Exception:
        mw_text = "Mann-Whitney U p=NA"

    try:
        med = stats.median_test(values["active"], values["decoy"])
        median_text = f"Median test {_format_p(med.pvalue)}"
    except Exception:
        median_text = "Median test p=NA"

    return f"{mw_text}; {median_text}"


def _summary_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for cluster_id, cluster_df in df.groupby("cluster"):
        cluster_label = cluster_df["cluster_label"].iloc[0] if "cluster_label" in cluster_df else ""
        for col in columns:
            series = cluster_df[col]
            rows.append(
                {
                    "cluster": cluster_id,
                    "cluster_label": cluster_label,
                    "variable": col,
                    "count": int(series.notna().sum()),
                    "missing": int(series.isna().sum()),
                    "missing_fraction": float(series.isna().mean()),
                    "mean": series.mean(),
                    "std": series.std(),
                    "min": series.min(),
                    "q25": series.quantile(0.25),
                    "median": series.median(),
                    "q75": series.quantile(0.75),
                    "max": series.max(),
                    "iqr": series.quantile(0.75) - series.quantile(0.25),
                }
            )
    return pd.DataFrame(rows)


def _cluster_overview(df: pd.DataFrame) -> pd.DataFrame:
    agg_spec = {
        "molecules": ("cluster", "size"),
        "actives": ("label", "sum"),
        "active_fraction": ("label", "mean"),
        "median_MW": ("MW", "median"),
        "median_logP": ("logP", "median"),
        "median_TPSA": ("TPSA", "median"),
    }
    overview = df.groupby("cluster").agg(**agg_spec).reset_index()
    overview["dataset_fraction"] = overview["molecules"] / len(df)
    if "cluster_label" in df.columns:
        labels = df.groupby("cluster")["cluster_label"].first()
        overview.insert(1, "cluster_label", overview["cluster"].map(labels))
    return overview


def _functional_group_frequency(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for cluster_id, cluster_df in df.groupby("cluster"):
        cluster_label = cluster_df["cluster_label"].iloc[0] if "cluster_label" in cluster_df else ""
        for col in columns:
            series = cluster_df[col].fillna(0)
            rows.append(
                {
                    "cluster": cluster_id,
                    "cluster_label": cluster_label,
                    "functional_group": col,
                    "mean_count": series.mean(),
                    "median_count": series.median(),
                    "presence_fraction": (series > 0).mean(),
                    "max_count": series.max(),
                }
            )
    return pd.DataFrame(rows)


def _split_summary_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for (cluster_id, split), group_df in df.groupby(["cluster", "split"]):
        cluster_label = group_df["cluster_label"].iloc[0] if "cluster_label" in group_df else ""
        for col in columns:
            series = group_df[col]
            rows.append(
                {
                    "cluster": cluster_id,
                    "cluster_label": cluster_label,
                    "split": split,
                    "variable": col,
                    "count": int(series.notna().sum()),
                    "mean": series.mean(),
                    "variance": series.var(),
                    "std": series.std(),
                    "median": series.median(),
                    "iqr": series.quantile(0.75) - series.quantile(0.25),
                    "min": series.min(),
                    "max": series.max(),
                }
            )
    return pd.DataFrame(rows)


def _split_variance_comparison(split_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cluster_id, variable), group_df in split_summary.groupby(["cluster", "variable"]):
        cluster_label = group_df["cluster_label"].iloc[0]
        by_split = group_df.set_index("split")
        if not {"active", "decoy"}.issubset(by_split.index):
            continue
        active = by_split.loc["active"]
        decoy = by_split.loc["decoy"]
        decoy_variance = decoy["variance"]
        active_variance = active["variance"]
        rows.append(
            {
                "cluster": cluster_id,
                "cluster_label": cluster_label,
                "variable": variable,
                "active_count": int(active["count"]),
                "decoy_count": int(decoy["count"]),
                "active_mean": active["mean"],
                "decoy_mean": decoy["mean"],
                "mean_difference_active_minus_decoy": active["mean"] - decoy["mean"],
                "active_variance": active_variance,
                "decoy_variance": decoy_variance,
                "variance_difference_active_minus_decoy": active_variance - decoy_variance,
                "variance_ratio_active_to_decoy": active_variance / decoy_variance if decoy_variance else np.nan,
                "active_std": active["std"],
                "decoy_std": decoy["std"],
                "std_ratio_active_to_decoy": active["std"] / decoy["std"] if decoy["std"] else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _save_split_variance_plots(split_comparison: pd.DataFrame, plot_dir: Path) -> list[Path]:
    paths = []
    split_dir = plot_dir / "split_comparison"
    split_dir.mkdir(parents=True, exist_ok=True)

    ranked = split_comparison.assign(
        abs_log_variance_ratio=lambda d: np.abs(np.log2(d["variance_ratio_active_to_decoy"].replace(0, np.nan))),
        abs_mean_difference=lambda d: d["mean_difference_active_minus_decoy"].abs(),
    )
    top_variance = (
        ranked.sort_values(["cluster", "abs_log_variance_ratio"], ascending=[True, False])
        .groupby("cluster")
        .head(10)
    )
    top_mean = (
        ranked.sort_values(["cluster", "abs_mean_difference"], ascending=[True, False])
        .groupby("cluster")
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=top_variance,
        x="variable",
        y="variance_ratio_active_to_decoy",
        hue="cluster_label",
        ax=ax,
    )
    ax.axhline(1, color="black", linewidth=1, linestyle="--")
    ax.set_title("Largest active/decoy variance ratios by cluster")
    ax.set_xlabel("")
    ax.set_ylabel("Variance ratio: active / decoy")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = split_dir / "top_variance_ratios_active_vs_decoy.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(
        data=top_mean,
        x="variable",
        y="mean_difference_active_minus_decoy",
        hue="cluster_label",
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title("Largest active-decoy mean differences by cluster")
    ax.set_xlabel("")
    ax.set_ylabel("Mean(active) - Mean(decoy)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = split_dir / "top_mean_differences_active_vs_decoy.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    for cluster_id, cluster_df in split_comparison.groupby("cluster"):
        label = cluster_df["cluster_label"].iloc[0]
        fig, ax = plt.subplots(figsize=(10, 8))
        plot_df = cluster_df.sort_values("variance_ratio_active_to_decoy", ascending=False)
        sns.barplot(data=plot_df, y="variable", x="variance_ratio_active_to_decoy", ax=ax, color="steelblue")
        ax.axvline(1, color="black", linewidth=1, linestyle="--")
        ax.set_title(f"Active/decoy variance ratio - Cluster {cluster_id}: {label}")
        ax.set_xlabel("Variance ratio: active / decoy")
        ax.set_ylabel("")
        fig.tight_layout()
        path = split_dir / f"cluster_{cluster_id}_variance_ratio_by_variable.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)

    return paths


def _save_split_distribution_plots(df: pd.DataFrame, columns: list[str], plot_dir: Path) -> list[Path]:
    paths = []
    split_dir = plot_dir / "split_distributions"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_palette = {"active": "#1b9e77", "decoy": "#7570b3"}
    split_order = [split for split in ["active", "decoy"] if split in set(df["split"].dropna())]
    for col in columns:
        fig, axes = plt.subplots(2, 1, figsize=(10, 13), sharey=True)
        for ax, (cluster_id, cluster_df) in zip(axes, df.groupby("cluster")):
            label = cluster_df["cluster_label"].iloc[0] if "cluster_label" in cluster_df else f"cluster {cluster_id}"
            medians = cluster_df.groupby("split")[col].median()
            sns.violinplot(
                data=cluster_df,
                x="split",
                y=col,
                order=split_order,
                hue="split",
                hue_order=split_order,
                palette=split_palette,
                legend=False,
                inner=None,
                cut=0,
                linewidth=0.8,
                alpha=0.35,
                ax=ax,
            )
            sns.boxplot(
                data=cluster_df,
                x="split",
                y=col,
                order=split_order,
                hue="split",
                hue_order=split_order,
                palette=split_palette,
                legend=False,
                width=0.22,
                showcaps=True,
                showfliers=False,
                boxprops={"edgecolor": "black", "alpha": 0.8},
                whiskerprops={"color": "black", "linewidth": 1},
                medianprops={"color": "black", "linewidth": 1.4},
                ax=ax,
            )
            if {"active", "decoy"}.issubset(medians.index):
                active_median = medians.loc["active"]
                decoy_median = medians.loc["decoy"]
                median_diff = active_median - decoy_median
                y_min, y_max = ax.get_ylim()
                y_pos = y_max - (y_max - y_min) * 0.08
                ax.plot(
                    [0, 1],
                    [y_pos, y_pos],
                    color="black",
                    linewidth=0.8,
                    clip_on=False,
                )
                ax.text(
                    0.5,
                    y_pos,
                    f"median diff: {median_diff:.3g}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="black",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                )
            ax.set_title(f"Cluster {cluster_id}: {label}")
            ax.set_xlabel("")
            ax.set_ylabel(col if ax is axes[0] else "")
            ax.text(
                0.5,
                -0.24,
                _split_test_text(cluster_df, col),
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="black",
                wrap=True,
            )
        fig.suptitle(f"{col}: violin + box by split within each cluster", y=1.02)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        path = split_dir / f"{col}_active_vs_decoy_by_cluster.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def _save_distribution_plots(df: pd.DataFrame, columns: list[str], plot_dir: Path) -> list[Path]:
    paths = []
    for col in columns:
        fig, axes = plt.subplots(1, 1, figsize=(8, 5))
        sns.histplot(data=df, x=col, hue="cluster_label", kde=True, stat="density", common_norm=False, ax=axes)
        axes.set_title(f"Distribution: {col}")
        axes.set_xlabel(col)
        fig.text(0.5, 0.02, _welch_ttest_text(df, col), ha="center", va="bottom", fontsize=9)

        # sns.boxplot(data=df, x="cluster_label", y=col, ax=axes[1])
        # axes[1].set_title(f"Cluster comparison: {col}")
        # axes[1].set_xlabel("")
        # axes[1].tick_params(axis="x", rotation=20)

        fig.tight_layout(rect=[0, 0.08, 1, 1])
        path = plot_dir / "distributions" / f"{col}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def _save_group_pairplots(df: pd.DataFrame, groups: dict[str, list[str]], plot_dir: Path) -> list[Path]:
    paths = []
    for group_name, cols in groups.items():
        available = _available_columns(df, cols)
        if len(available) < 2:
            continue
        sample_df = df[available + ["cluster_label"]].sample(min(3000, len(df)), random_state=42)
        grid = sns.pairplot(sample_df, vars=available, hue="cluster_label", corner=True, plot_kws={"s": 8, "alpha": 0.45})
        grid.fig.suptitle(f"{group_name} pairwise relationships", y=1.02)
        path = plot_dir / f"{group_name.lower().replace(' ', '_')}_pairplot.png"
        grid.fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(grid.fig)
        paths.append(path)
    return paths


def _save_correlation_heatmaps(df: pd.DataFrame, columns: list[str], plot_dir: Path) -> list[Path]:
    paths = []
    for cluster_id, cluster_df in df.groupby("cluster"):
        label = cluster_df["cluster_label"].iloc[0] if "cluster_label" in cluster_df else f"cluster {cluster_id}"
        corr = cluster_df[columns].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=0.2, ax=ax)
        ax.set_title(f"Correlation heatmap - Cluster {cluster_id}: {label}")
        fig.tight_layout()
        path = plot_dir / "correlations" / f"cluster_{cluster_id}_correlation_heatmap.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def _save_functional_group_plots(freq_df: pd.DataFrame, plot_dir: Path) -> list[Path]:
    paths = []
    for value_col, ylabel in [
        ("presence_fraction", "Fraction with group present"),
        ("mean_count", "Mean count"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(
            data=freq_df,
            x="functional_group",
            y=value_col,
            hue="cluster_label",
            ax=ax,
        )
        ax.set_title(f"Functional group {value_col.replace('_', ' ')} by cluster")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        path = plot_dir / f"functional_group_{value_col}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths


def _representative_molecules(df: pd.DataFrame, columns: list[str], n_total: int = 12) -> pd.DataFrame:
    rows = []
    for cluster_id, cluster_df in df.groupby("cluster"):
        scaled = cluster_df[columns].copy()
        center = scaled.median(numeric_only=True)
        spread = scaled.std(numeric_only=True).replace(0, 1)
        distance = (((scaled - center) / spread) ** 2).sum(axis=1) ** 0.5
        candidates = cluster_df.assign(eda_center_distance=distance)

        active_reps = candidates[candidates["label"] == 1].nsmallest(n_total // 2, "eda_center_distance")
        decoy_reps = candidates[candidates["label"] == 0].nsmallest(n_total - len(active_reps), "eda_center_distance")
        reps = pd.concat([active_reps, decoy_reps], ignore_index=True)
        rows.append(reps)
    return pd.concat(rows, ignore_index=True)


def _save_rdkit_grids(representatives: pd.DataFrame, report_dir: Path) -> list[Path]:
    paths = []
    image_dir = report_dir / "rdkit_diagrams"
    image_dir.mkdir(parents=True, exist_ok=True)

    for cluster_id, cluster_df in representatives.groupby("cluster"):
        mols = []
        legends = []
        for row in cluster_df.itertuples(index=False):
            mol = Chem.MolFromSmiles(str(row.smiles))
            if mol is None:
                continue
            mols.append(mol)
            compound_id = getattr(row, "compound_id", "")
            split = getattr(row, "split", "")
            legends.append(f"{compound_id} | {split}")

        if not mols:
            continue
        img = Draw.MolsToGridImage(
            mols,
            molsPerRow=4,
            subImgSize=(260, 220),
            legends=legends,
            useSVG=False,
        )
        path = image_dir / f"cluster_{cluster_id}_representative_molecules.png"
        img.save(path)
        paths.append(path)
    return paths


def _write_markdown_report(
    overview: pd.DataFrame,
    summary: pd.DataFrame,
    freq_df: pd.DataFrame,
    split_comparison: pd.DataFrame,
    plot_paths: list[Path],
    diagram_paths: list[Path],
    report_dir: Path,
) -> Path:
    def _markdown_table(frame: pd.DataFrame) -> str:
        display = frame.copy()
        for col in display.columns:
            if pd.api.types.is_float_dtype(display[col]):
                display[col] = display[col].map(lambda value: f"{value:.4g}" if pd.notna(value) else "")
        headers = [str(col) for col in display.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in display.astype(str).itertuples(index=False):
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    report_path = report_dir / "set1_cluster_eda.md"
    lines = [
        "# Set 1 - Vidura cluster EDA",
        "",
        "This report summarizes the requested Size & Shape, Electronic, and Functional Group variables separately for each cluster.",
        "",
        "## Variables",
        "",
        f"- Size & Shape: {', '.join(SIZE_SHAPE_COLS)}",
        f"- Electronic: {', '.join(ELECTRONIC_COLS)}",
        f"- Functional Groups: {', '.join(FUNCTIONAL_GROUP_COLS)}",
        "",
        "## Cluster overview",
        "",
        _markdown_table(overview),
        "",
        "## Highest functional-group presence by cluster",
        "",
    ]

    top_fg = (
        freq_df.sort_values(["cluster", "presence_fraction"], ascending=[True, False])
        .groupby("cluster")
        .head(5)
    )
    lines.extend([_markdown_table(top_fg), ""])

    top_variance = (
        split_comparison.assign(
            abs_log_variance_ratio=lambda d: np.abs(np.log2(d["variance_ratio_active_to_decoy"].replace(0, np.nan)))
        )
        .sort_values(["cluster", "abs_log_variance_ratio"], ascending=[True, False])
        .groupby("cluster")
        .head(5)
    )
    top_mean = (
        split_comparison.assign(abs_mean_difference=lambda d: d["mean_difference_active_minus_decoy"].abs())
        .sort_values(["cluster", "abs_mean_difference"], ascending=[True, False])
        .groupby("cluster")
        .head(5)
    )
    lines.extend(
        [
            "## Split variance comparison",
            "",
            "Variance ratios compare actives against decoys inside each cluster. A ratio above 1 means the active molecules vary more than decoys for that variable; below 1 means decoys vary more.",
            "",
            "### Largest active/decoy variance ratio changes",
            "",
            _markdown_table(
                top_variance[
                    [
                        "cluster",
                        "cluster_label",
                        "variable",
                        "active_variance",
                        "decoy_variance",
                        "variance_ratio_active_to_decoy",
                    ]
                ]
            ),
            "",
            "### Largest active-decoy mean shifts",
            "",
            _markdown_table(
                top_mean[
                    [
                        "cluster",
                        "cluster_label",
                        "variable",
                        "active_mean",
                        "decoy_mean",
                        "mean_difference_active_minus_decoy",
                    ]
                ]
            ),
            "",
        ]
    )

    lines.extend(
        [
            "## Saved tables",
            "",
            "- `tables/set1_summary_statistics.csv`",
            "- `tables/set1_functional_group_frequency.csv`",
            "- `tables/set1_cluster_overview.csv`",
            "- `tables/set1_representative_molecules.csv`",
            "- `tables/set1_split_summary_statistics.csv`",
            "- `tables/set1_split_variance_comparison.csv`",
            "",
            "## Saved plots",
            "",
        ]
    )
    lines.extend([f"- `{path.relative_to(report_dir.parent.parent)}`" for path in plot_paths])
    lines.extend(["", "## RDKit molecule diagrams", ""])
    lines.extend([f"- `{path.relative_to(report_dir.parent.parent)}`" for path in diagram_paths])
    lines.append("")
    report_path.write_text("\n".join(lines))
    return report_path


def run(cluster_dir: Path = CLUSTER_DIR, report_dir: Path = REPORT_DIR, plot_dir: Path = PLOT_DIR) -> dict[str, list[Path] | Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir = report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    df = _load_clusters(cluster_dir)
    eda_cols = _available_columns(df, EDA_COLS)
    size_shape_cols = _available_columns(df, SIZE_SHAPE_COLS)
    electronic_cols = _available_columns(df, ELECTRONIC_COLS)
    functional_cols = _available_columns(df, FUNCTIONAL_GROUP_COLS)

    overview = _cluster_overview(df)
    summary = _summary_stats(df, eda_cols)
    freq_df = _functional_group_frequency(df, functional_cols)
    split_summary = _split_summary_stats(df, eda_cols)
    split_comparison = _split_variance_comparison(split_summary)
    representatives = _representative_molecules(df, eda_cols)

    table_paths = [
        table_dir / "set1_cluster_overview.csv",
        table_dir / "set1_summary_statistics.csv",
        table_dir / "set1_functional_group_frequency.csv",
        table_dir / "set1_representative_molecules.csv",
        table_dir / "set1_split_summary_statistics.csv",
        table_dir / "set1_split_variance_comparison.csv",
    ]
    overview.to_csv(table_paths[0], index=False)
    summary.to_csv(table_paths[1], index=False)
    freq_df.to_csv(table_paths[2], index=False)
    representatives.to_csv(table_paths[3], index=False)
    split_summary.to_csv(table_paths[4], index=False)
    split_comparison.to_csv(table_paths[5], index=False)

    plot_paths = []
    plot_paths.extend(_save_distribution_plots(df, eda_cols, plot_dir))
    plot_paths.extend(
        _save_group_pairplots(
            df,
            {
                "Size Shape": size_shape_cols,
                "Electronic": electronic_cols,
                "Functional Groups": functional_cols,
            },
            plot_dir,
        )
    )
    plot_paths.extend(_save_correlation_heatmaps(df, eda_cols, plot_dir))
    plot_paths.extend(_save_functional_group_plots(freq_df, plot_dir))
    plot_paths.extend(_save_split_variance_plots(split_comparison, plot_dir))
    plot_paths.extend(_save_split_distribution_plots(df, eda_cols, plot_dir))

    diagram_paths = _save_rdkit_grids(representatives, report_dir)
    report_path = _write_markdown_report(
        overview,
        summary,
        freq_df,
        split_comparison,
        plot_paths,
        diagram_paths,
        report_dir,
    )

    return {
        "report": report_path,
        "tables": table_paths,
        "plots": plot_paths,
        "rdkit_diagrams": diagram_paths,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Set 1 - Vidura EDA for cluster CSVs.")
    parser.add_argument("--cluster-dir", default=str(CLUSTER_DIR), help="Directory containing cluster_*.csv files.")
    parser.add_argument("--report-dir", default=str(REPORT_DIR), help="Directory for report tables and diagrams.")
    parser.add_argument("--plot-dir", default=str(PLOT_DIR), help="Directory for plot PNGs.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    outputs = run(
        cluster_dir=Path(args.cluster_dir),
        report_dir=Path(args.report_dir),
        plot_dir=Path(args.plot_dir),
    )
    print("Generated Set 1 cluster EDA outputs:")
    print(f"  report: {outputs['report']}")
    for group in ["tables", "plots", "rdkit_diagrams"]:
        print(f"  {group}:")
        for path in outputs[group]:
            print(f"    {path}")
