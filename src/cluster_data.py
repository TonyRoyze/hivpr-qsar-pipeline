"""
cluster_data.py
===============
Cluster the processed HIVPR molecular descriptor data and save summaries.

Default input:
  data/processed/features_50_train.csv

Default outputs:
  results/clustering/features_50_train_clustered.csv
  results/clustering/cluster_summary.csv
  results/clustering/cluster_model_scores.csv
  results/clustering/cluster_descriptor_shifts.csv
  results/clustering/representative_molecules.csv
  results/clustering/preprocessing_summary.csv
  results/clustering/cluster_interpretation.txt
  results/clusters/cluster_0.csv, cluster_1.csv, ...
  reports/clustering/*.png

Run directly:
  python src/cluster_data.py
  python src/cluster_data.py --k 2
  python src/cluster_data.py --sample-size 6000
"""

import argparse
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

ROOT = Path(__file__).resolve().parent.parent
DATA_PRO = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "reports" / "clustering"
CLUSTER_DIR = ROOT / "data" / "clusters"
PLOT_DIR = ROOT / "plots" / "clustering"

DEFAULT_INPUT = DATA_PRO / "features_50_train.csv"
RANDOM_STATE = 42
METADATA_COLS = ["smiles", "compound_id", "label", "split", "dataset_split", "pIC50"]
ANALYSIS_EXCLUDE_COLS = {
    "pIC50",
    "ExactMW",
    "EStateMin",
    "EStateMax",
    "PEOE_VSA_neg",
    "NumRadicalElec",
}


def _prepare_features(
    df: pd.DataFrame,
    missing_threshold: float = 0.20,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    candidate_cols = [
        col
        for col in df.columns
        if col not in METADATA_COLS
        and col not in ANALYSIS_EXCLUDE_COLS
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    missing_fraction = df[candidate_cols].isna().mean()
    dropped_missing = missing_fraction[missing_fraction > missing_threshold].index.tolist()
    usable_cols = [col for col in candidate_cols if col not in dropped_missing]

    variance = df[usable_cols].var(numeric_only=True)
    dropped_constant = variance[variance.fillna(0) == 0].index.tolist()
    feature_cols = [col for col in usable_cols if col not in dropped_constant]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imputed = imputer.fit_transform(df[feature_cols])
    X_scaled = scaler.fit_transform(X_imputed)

    preprocessing_summary = pd.DataFrame(
        [
            {"step": "numeric descriptor candidates", "count": len(candidate_cols), "columns": ""},
            {
                "step": f"dropped for >{missing_threshold:.0%} missing",
                "count": len(dropped_missing),
                "columns": ";".join(dropped_missing),
            },
            {
                "step": "dropped for zero variance",
                "count": len(dropped_constant),
                "columns": ";".join(dropped_constant),
            },
            {"step": "final descriptors used", "count": len(feature_cols), "columns": ";".join(feature_cols)},
        ]
    )
    return X_scaled, feature_cols, preprocessing_summary


def _score_cluster_counts(
    X_scaled: np.ndarray,
    min_k: int,
    max_k: int,
    sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, int]:
    sample_size = min(sample_size, X_scaled.shape[0])
    rng = np.random.default_rng(random_state)
    sample_idx = np.sort(rng.choice(X_scaled.shape[0], size=sample_size, replace=False))
    X_eval = X_scaled[sample_idx]

    rows = []
    for k in range(min_k, max_k + 1):
        model = MiniBatchKMeans(
            n_clusters=k,
            batch_size=2048,
            n_init=20,
            random_state=random_state,
        )
        labels = model.fit_predict(X_eval)
        rows.append(
            {
                "k": k,
                "sample_size": sample_size,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(X_eval, labels),
                "davies_bouldin": davies_bouldin_score(X_eval, labels),
            }
        )

    score_df = pd.DataFrame(rows)
    best_k = int(
        score_df.sort_values(
            ["silhouette", "davies_bouldin"],
            ascending=[False, True],
        ).iloc[0]["k"]
    )
    return score_df, best_k


def _cluster_name(row: pd.Series, dataset_active_fraction: float) -> str:
    active_enriched = row["active_fraction"] > dataset_active_fraction
    active_depleted = row["active_fraction"] <= dataset_active_fraction * 0.75
    inhibitor_sized = row["median_MW"] >= 500 or row["mw_500_800_fraction"] >= 0.45
    small_or_decoy_like = row["median_MW"] < 450 or active_depleted

    if active_enriched and inhibitor_sized:
        return "Larger / Bulkier Molecules"
    if small_or_decoy_like:
        return "Small / Compact Molecules"
    if inhibitor_sized:
        return "Larger / Bulkier Molecules"
    return "Small / Compact Molecules"


def _summarize_clusters(clustered: pd.DataFrame) -> pd.DataFrame:
    dataset_active_fraction = float(clustered["label"].mean()) if "label" in clustered else np.nan
    agg_spec = {
        "molecules": ("cluster", "size"),
        "actives": ("label", "sum"),
        "active_fraction": ("label", "mean"),
        "median_MW": ("MW", "median"),
        "mean_MW": ("MW", "mean"),
        "median_logP": ("logP", "median"),
        "median_TPSA": ("TPSA", "median"),
        "median_NumRings": ("NumRings", "median"),
    }
    if "pIC50" in clustered.columns:
        agg_spec["median_pIC50"] = ("pIC50", "median")

    summary = clustered.groupby("cluster").agg(**agg_spec).reset_index()
    summary["dataset_fraction"] = summary["molecules"] / len(clustered)
    summary["mw_500_800_fraction"] = (
        clustered.assign(_mw_500_800=clustered["MW"].between(500, 800, inclusive="both"))
        .groupby("cluster")["_mw_500_800"]
        .mean()
        .reindex(summary["cluster"])
        .to_numpy()
    )
    summary["active_enrichment_vs_dataset"] = summary["active_fraction"] / dataset_active_fraction
    summary["cluster_label"] = summary.apply(
        _cluster_name,
        axis=1,
        dataset_active_fraction=dataset_active_fraction,
    )
    ordered_cols = [
        "cluster",
        "cluster_label",
        "molecules",
        "dataset_fraction",
        "actives",
        "active_fraction",
        "active_enrichment_vs_dataset",
        "median_pIC50",
        "median_MW",
        "mean_MW",
        "mw_500_800_fraction",
        "median_logP",
        "median_TPSA",
        "median_NumRings",
    ]
    return summary[[col for col in ordered_cols if col in summary.columns]]


def _descriptor_shifts(clustered: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall_mean = clustered[feature_cols].mean(numeric_only=True)
    overall_std = clustered[feature_cols].std(numeric_only=True).replace(0, np.nan)
    cluster_means = clustered.groupby("cluster")[feature_cols].mean(numeric_only=True)
    z_profile = (cluster_means - overall_mean) / overall_std

    rows = []
    for cluster_id, row in z_profile.iterrows():
        for feature in row.abs().sort_values(ascending=False).head(10).index:
            rows.append(
                {
                    "cluster": int(cluster_id),
                    "feature": feature,
                    "z_shift": row[feature],
                    "direction": "higher than average" if row[feature] > 0 else "lower than average",
                }
            )
    return pd.DataFrame(rows), z_profile


def _representatives(
    clustered: pd.DataFrame,
    X_scaled: np.ndarray,
    model: MiniBatchKMeans,
    n_per_cluster: int = 10,
) -> pd.DataFrame:
    rows = []
    distances = model.transform(X_scaled)
    for cluster_id in sorted(clustered["cluster"].unique()):
        members = clustered[clustered["cluster"] == cluster_id].copy()
        member_distances = distances[members.index.to_numpy(), cluster_id]
        reps = members.assign(centroid_distance=member_distances).nsmallest(
            n_per_cluster,
            "centroid_distance",
        )
        rep_cols = [
            "cluster",
            "cluster_label",
            "centroid_distance",
            "compound_id",
            "split",
            "label",
            "pIC50",
            "MW",
            "logP",
            "TPSA",
            "NumRings",
            "smiles",
        ]
        rows.append(reps[[col for col in rep_cols if col in reps.columns]])
    return pd.concat(rows, ignore_index=True)


def _save_plots(
    score_df: pd.DataFrame,
    clustered: pd.DataFrame,
    summary: pd.DataFrame,
    cumulative_explained: np.ndarray,
    z_profile: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(cumulative_explained) + 1), cumulative_explained, marker="o")
    ax.axhline(0.80, color="tab:red", linestyle="--", linewidth=1, label="80% variance")
    ax.axhline(0.90, color="tab:orange", linestyle="--", linewidth=1, label="90% variance")
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA cumulative explained variance")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "pca_explained_variance.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(score_df["k"], score_df["inertia"], marker="o")
    axes[0].set_title("Inertia")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[1].plot(score_df["k"], score_df["silhouette"], marker="o", color="tab:green")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Higher is better")
    axes[2].plot(score_df["k"], score_df["davies_bouldin"], marker="o", color="tab:purple")
    axes[2].set_title("Davies-Bouldin score")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("Lower is better")
    fig.suptitle("Candidate K-Means cluster counts", y=1.03)
    fig.tight_layout()
    path = out_dir / "cluster_count_diagnostics.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    plot_df = clustered.sample(min(10000, len(clustered)), random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="cluster_label",
        palette="tab10",
        s=16,
        linewidth=0,
        alpha=0.65,
        ax=ax,
    )
    ax.set_title("PCA projection colored by cluster label")
    ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    path = out_dir / "pca_clusters.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x_labels = summary["cluster"].astype(str)
    axes[0].bar(x_labels, summary["molecules"])
    axes[0].set_title("Cluster size")
    axes[0].set_xlabel("cluster")
    axes[0].set_ylabel("molecules")
    axes[1].bar(x_labels, summary["active_fraction"], color="tab:green")
    axes[1].set_title("Active fraction by cluster")
    axes[1].set_xlabel("cluster")
    axes[1].set_ylabel("active fraction")
    axes[1].set_ylim(0, max(0.05, summary["active_fraction"].max() * 1.15))
    fig.tight_layout()
    path = out_dir / "cluster_size_active_fraction.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        z_profile,
        cmap="vlag",
        center=0,
        robust=True,
        linewidths=0.2,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Cluster descriptor profile: standardized shift from dataset average")
    ax.set_xlabel("descriptor")
    ax.set_ylabel("cluster")
    fig.tight_layout()
    path = out_dir / "cluster_descriptor_shift_heatmap.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths.append(path)

    return paths


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _save_cluster_csvs(clustered: pd.DataFrame, cluster_dir: Path) -> list[Path]:
    cluster_dir.mkdir(parents=True, exist_ok=True)
    for old_path in cluster_dir.glob("cluster_*.csv"):
        old_path.unlink()

    paths = []
    for cluster_id in sorted(clustered["cluster"].unique()):
        subset = clustered[clustered["cluster"] == cluster_id].copy()
        label = _slug(str(subset["cluster_label"].iloc[0]))
        path = cluster_dir / f"cluster_{cluster_id}_{label}.csv"
        subset.to_csv(path, index=False)
        paths.append(path)
    return paths


def _write_interpretation(summary: pd.DataFrame, path: Path) -> Path:
    lines = [
        "HIVPR descriptor clustering interpretation",
        "",
        "Clusters were fit without using active/decoy labels. Label composition is reported after clustering.",
        "",
    ]
    for row in summary.itertuples(index=False):
        pIC50_text = (
            f" median pIC50 {row.median_pIC50:.2f}."
            if hasattr(row, "median_pIC50") and pd.notna(row.median_pIC50)
            else ""
        )
        lines.append(
            f"Cluster {row.cluster}: {row.cluster_label}. "
            f"{row.molecules:,} molecules; {row.active_fraction:.2%} active; "
            f"{row.active_enrichment_vs_dataset:.2f}x the dataset active fraction; "
            f"median MW {row.median_MW:.1f}; "
            f"{row.mw_500_800_fraction:.2%} in the MW 500-800 inhibitor-sized range."
            f"{pIC50_text}"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def run(
    input_path: Path = DEFAULT_INPUT,
    result_dir: Path = RESULT_DIR,
    cluster_dir: Path = CLUSTER_DIR,
    plot_dir: Path = PLOT_DIR,
    k: int | None = None,
    min_k: int = 2,
    max_k: int = 12,
    sample_size: int = 6000,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[Path] | Path]:
    result_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df = df.drop(columns=[col for col in ANALYSIS_EXCLUDE_COLS if col in df.columns])
    X_scaled, feature_cols, preprocessing_summary = _prepare_features(df)

    pca_full = PCA(random_state=random_state)
    pca_full.fit(X_scaled)
    cumulative_explained = np.cumsum(pca_full.explained_variance_ratio_)
    coords_2d = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)

    score_df, best_k = _score_cluster_counts(
        X_scaled,
        min_k=min_k,
        max_k=max_k,
        sample_size=sample_size,
        random_state=random_state,
    )
    chosen_k = int(k or best_k)

    model = MiniBatchKMeans(
        n_clusters=chosen_k,
        batch_size=4096,
        n_init=30,
        random_state=random_state,
    )
    labels = model.fit_predict(X_scaled)

    clustered = df.copy()
    clustered["cluster"] = labels.astype(int)
    clustered["PC1"] = coords_2d[:, 0]
    clustered["PC2"] = coords_2d[:, 1]

    summary = _summarize_clusters(clustered)
    label_map = summary.set_index("cluster")["cluster_label"].to_dict()
    clustered["cluster_label"] = clustered["cluster"].map(label_map)

    descriptor_shifts, z_profile = _descriptor_shifts(clustered, feature_cols)
    representatives = _representatives(clustered, X_scaled, model)

    score_df["selected"] = score_df["k"] == chosen_k
    score_df["auto_selected_by_silhouette"] = score_df["k"] == best_k

    outputs = {
        "tables": [],
        "plots": [],
        "cluster_csvs": [],
    }

    table_paths = {
        "clustered": result_dir / f"{input_path.stem}_clustered.csv",
        "summary": result_dir / "cluster_summary.csv",
        "scores": result_dir / "cluster_model_scores.csv",
        "descriptor_shifts": result_dir / "cluster_descriptor_shifts.csv",
        "representatives": result_dir / "representative_molecules.csv",
        "preprocessing": result_dir / "preprocessing_summary.csv",
        "interpretation": result_dir / "cluster_interpretation.txt",
    }
    clustered.to_csv(table_paths["clustered"], index=False)
    summary.to_csv(table_paths["summary"], index=False)
    score_df.to_csv(table_paths["scores"], index=False)
    descriptor_shifts.to_csv(table_paths["descriptor_shifts"], index=False)
    representatives.to_csv(table_paths["representatives"], index=False)
    preprocessing_summary.to_csv(table_paths["preprocessing"], index=False)
    _write_interpretation(summary, table_paths["interpretation"])
    outputs["tables"] = list(table_paths.values())

    outputs["cluster_csvs"] = _save_cluster_csvs(clustered, cluster_dir)
    outputs["plots"] = _save_plots(
        score_df,
        clustered,
        summary,
        cumulative_explained,
        z_profile,
        plot_dir,
    )
    return outputs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster HIVPR descriptor data.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="CSV file to cluster.")
    parser.add_argument("--result-dir", default=str(RESULT_DIR), help="Directory for summary CSV outputs.")
    parser.add_argument("--cluster-dir", default=str(CLUSTER_DIR), help="Directory for per-cluster CSVs.")
    parser.add_argument("--plot-dir", default=str(PLOT_DIR), help="Directory for plot PNG outputs.")
    parser.add_argument("--k", type=int, default=None, help="Final number of clusters. Default: choose by silhouette.")
    parser.add_argument("--min-k", type=int, default=2, help="Minimum k to evaluate.")
    parser.add_argument("--max-k", type=int, default=12, help="Maximum k to evaluate.")
    parser.add_argument("--sample-size", type=int, default=6000, help="Rows sampled for cluster-count diagnostics.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    outputs = run(
        input_path=Path(args.input),
        result_dir=Path(args.result_dir),
        cluster_dir=Path(args.cluster_dir),
        plot_dir=Path(args.plot_dir),
        k=args.k,
        min_k=args.min_k,
        max_k=args.max_k,
        sample_size=args.sample_size,
    )

    print("Generated clustering outputs:")
    for group, paths in outputs.items():
        print(f"  {group}:")
        for path in paths:
            print(f"    {path}")
