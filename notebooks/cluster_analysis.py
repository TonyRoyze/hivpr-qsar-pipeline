import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Cluster analysis of the HIV molecular descriptor data

    This notebook looks for natural groups of molecules in `data/processed/features_50_train.csv`.
    The input file already contains 50 RDKit-derived molecular descriptors for each molecule,
    plus metadata such as `label`, `split`, `dataset_split`, and `pIC50`.

    The workflow is:

    1. Load and inspect the processed descriptor table.
    2. Select only numeric molecular descriptors for unsupervised learning.
    3. Remove unusable descriptor columns, impute remaining missing values, and scale features.
    4. Use PCA to understand the dominant variance structure.
    5. Compare candidate cluster counts with inertia, silhouette score, and Davies-Bouldin score.
    6. Fit a final clustering model.
    7. Interpret each cluster by activity enrichment and descriptor shifts.

    Clustering is unsupervised: the active/decoy labels are not used to fit clusters. They are
    used only afterward to describe whether any clusters are enriched for known actives.
    """)
    return


@app.cell
def _():
    from pathlib import Path
    import warnings

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import marimo as mo
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import davies_bouldin_score, silhouette_score
    from sklearn.pipeline import Pipeline

    from sklearn.preprocessing import StandardScaler

    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook")

    ROOT = Path(__file__).resolve().parents[1]
    DATA_PATH = ROOT / "data" / "processed" / "features_50_train.csv"
    RANDOM_STATE = 42
    return (
        DATA_PATH,
        MiniBatchKMeans,
        PCA,
        RANDOM_STATE,
        SimpleImputer,
        StandardScaler,
        davies_bouldin_score,
        mo,
        np,
        pd,
        plt,
        silhouette_score,
        sns,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Load the descriptor table

    Each row represents one molecule. The columns `smiles`, `compound_id`, `label`,
    `split`, `dataset_split`, and `pIC50` are metadata or target-related fields. The
    remaining numeric columns are the molecular descriptors used for clustering.
    """)
    return


@app.cell
def _(DATA_PATH, pd):
    df = pd.read_csv(DATA_PATH)
    df.head()
    return (df,)


@app.cell
def _(df, mo):
    label_summary = (
        df["split"].value_counts(dropna=False).rename_axis("split").reset_index(name="count")
    )
    missing_summary = (
        df.isna()
        .mean()
        .sort_values(ascending=False)
        .head(12)
        .rename("missing_fraction")
    )
    mo.vstack(
        [
            mo.md(
                f"""
                **Rows:** {len(df):,}

                **Columns:** {df.shape[1]:,}

                **Known actives:** {(df['label'] == 1).sum():,}

                **Decoys:** {(df['label'] == 0).sum():,}
                """
            ),
            mo.md("### Label balance"),
            label_summary,
            mo.md("### Columns with the most missing values"),
            missing_summary,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Build the unsupervised feature matrix

    The clustering model should not see identifiers or activity labels. We therefore exclude:

    - `smiles` and `compound_id`, because they identify molecules rather than measure properties.
    - `label` and `split`, because they are known active/decoy annotations.
    - `dataset_split`, because it marks train/test membership rather than chemistry.
    - `pIC50`, because it is an activity measurement and only exists for many active compounds.

    Columns with more than 20% missing values are removed. This avoids letting imputation create
    artificial structure from descriptors that are mostly absent. Remaining missing values are
    filled with the column median, then every descriptor is standardized so that large-scale
    descriptors such as molecular weight do not dominate smaller descriptors such as charge.
    """)
    return


@app.cell
def _(SimpleImputer, StandardScaler, df, pd):
    metadata_cols = ["smiles", "compound_id", "label", "split", "dataset_split", "pIC50"]
    candidate_feature_cols = [
        col
        for col in df.columns
        if col not in metadata_cols and pd.api.types.is_numeric_dtype(df[col])
    ]

    missing_fraction = df[candidate_feature_cols].isna().mean()
    dropped_missing_cols = missing_fraction[missing_fraction > 0.20].index.tolist()
    usable_feature_cols = [
        col for col in candidate_feature_cols if col not in dropped_missing_cols
    ]

    variance = df[usable_feature_cols].var(numeric_only=True)
    dropped_constant_cols = variance[variance.fillna(0) == 0].index.tolist()
    feature_cols = [col for col in usable_feature_cols if col not in dropped_constant_cols]

    X_raw = df[feature_cols].copy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imputed = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imputed)

    preprocessing_summary = pd.DataFrame(
        {
            "step": [
                "numeric descriptor candidates",
                "dropped for >20% missing",
                "dropped for zero variance",
                "final descriptors used",
            ],
            "count": [
                len(candidate_feature_cols),
                len(dropped_missing_cols),
                len(dropped_constant_cols),
                len(feature_cols),
            ],
        }
    )
    X_scaled.shape, preprocessing_summary
    return (
        X_scaled,
        dropped_constant_cols,
        dropped_missing_cols,
        feature_cols,
        preprocessing_summary,
    )


@app.cell
def _(dropped_constant_cols, dropped_missing_cols, mo, preprocessing_summary):
    mo.vstack(
        [
            preprocessing_summary,
            mo.md(
                f"""
                **Dropped for missingness:** `{dropped_missing_cols}`

                **Dropped for zero variance:** `{dropped_constant_cols}`
                """
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. PCA view of descriptor space

    PCA rotates the scaled descriptor matrix into orthogonal directions of maximum variance.
    It is not the clustering model itself; it is used here for diagnostics and visualization.

    The cumulative explained variance plot shows how many components are needed to capture the
    main descriptor variation. The first two components are also used later as a 2D map.
    """)
    return


@app.cell
def _(PCA, RANDOM_STATE, X_scaled, np):
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    explained = pca_full.explained_variance_ratio_
    cumulative_explained = np.cumsum(explained)

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_2d = pca_2d.fit_transform(X_scaled)
    return coords_2d, cumulative_explained, pca_2d


@app.cell
def _(cumulative_explained, np, plt):
    _fig, _ax = plt.subplots(figsize=(8, 4.5))
    _ax.plot(np.arange(1, len(cumulative_explained) + 1), cumulative_explained, marker="o")
    _ax.axhline(0.80, color="tab:red", linestyle="--", linewidth=1, label="80% variance")
    _ax.axhline(0.90, color="tab:orange", linestyle="--", linewidth=1, label="90% variance")
    _ax.set_xlabel("Number of PCA components")
    _ax.set_ylabel("Cumulative explained variance")
    _ax.set_title("How much descriptor variation is captured by PCA?")
    _ax.legend()
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(cumulative_explained, mo, np, pca_2d):
    components_for_80 = int(np.searchsorted(cumulative_explained, 0.80) + 1)
    components_for_90 = int(np.searchsorted(cumulative_explained, 0.90) + 1)
    mo.md(
        f"""
        The first two PCA components explain **{pca_2d.explained_variance_ratio_.sum():.1%}**
        of the scaled descriptor variance.

        Components needed for **80%** explained variance: **{components_for_80}**

        Components needed for **90%** explained variance: **{components_for_90}**
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Compare candidate cluster counts

    K-Means requires choosing the number of clusters `k`. This section fits candidate models
    from `k = 2` through `k = 12` and evaluates them with three complementary diagnostics:

    - **Inertia:** lower is better, but it always improves as `k` increases. Look for an elbow.
    - **Silhouette score:** higher is better. It rewards compact clusters that are separated
      from neighboring clusters.
    - **Davies-Bouldin score:** lower is better. It compares within-cluster spread to
      between-cluster separation.

    The final `k` is selected by the highest silhouette score on a reproducible sample. This is
    a pragmatic default for this dataset size; the plots should still be inspected before using
    clusters for scientific decisions.
    """)
    return


@app.cell
def _(
    MiniBatchKMeans,
    RANDOM_STATE,
    X_scaled,
    davies_bouldin_score,
    np,
    pd,
    silhouette_score,
):
    sample_size = min(6000, X_scaled.shape[0])
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = np.sort(rng.choice(X_scaled.shape[0], size=sample_size, replace=False))
    X_eval = X_scaled[sample_idx]

    cluster_scores = []
    for k in range(2, 13):
        model = MiniBatchKMeans(
            n_clusters=k,
            batch_size=2048,
            n_init=20,
            random_state=RANDOM_STATE,
        )
        labels_eval = model.fit_predict(X_eval)
        cluster_scores.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(X_eval, labels_eval),
                "davies_bouldin": davies_bouldin_score(X_eval, labels_eval),
            }
        )

    score_df = pd.DataFrame(cluster_scores)
    best_k = int(score_df.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]["k"])
    score_df
    return best_k, sample_size, score_df


@app.cell
def _(plt, score_df):
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4))

    _axes[0].plot(score_df["k"], score_df["inertia"], marker="o")
    _axes[0].set_title("Inertia")
    _axes[0].set_xlabel("k")
    _axes[0].set_ylabel("Within-cluster sum of squares")

    _axes[1].plot(score_df["k"], score_df["silhouette"], marker="o", color="tab:green")
    _axes[1].set_title("Silhouette score")
    _axes[1].set_xlabel("k")
    _axes[1].set_ylabel("Higher is better")

    _axes[2].plot(score_df["k"], score_df["davies_bouldin"], marker="o", color="tab:purple")
    _axes[2].set_title("Davies-Bouldin score")
    _axes[2].set_xlabel("k")
    _axes[2].set_ylabel("Lower is better")

    _fig.suptitle("Candidate K-Means cluster counts", y=1.03)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(best_k, mo, sample_size):
    mo.md(f"""
    The default final model will use **k = {best_k}**, selected by the best silhouette score
    on a reproducible sample of **{sample_size:,}** molecules.

    You can change this in the next cell if the diagnostic plots suggest a more interpretable
    number of clusters.
    """)
    return


@app.cell
def _(best_k, mo):
    chosen_k = mo.ui.slider(2, 12, value=best_k, step=1, label="Final number of clusters")
    chosen_k
    return (chosen_k,)


@app.cell
def _(MiniBatchKMeans, RANDOM_STATE, X_scaled, chosen_k, coords_2d, df):
    final_model = MiniBatchKMeans(
        n_clusters=int(chosen_k.value),
        batch_size=4096,
        n_init=30,
        random_state=RANDOM_STATE,
    )
    cluster_labels = final_model.fit_predict(X_scaled)

    clustered = df.copy()
    clustered["cluster"] = cluster_labels
    clustered["PC1"] = coords_2d[:, 0]
    clustered["PC2"] = coords_2d[:, 1]
    clustered["cluster"] = clustered["cluster"].astype(int)

    cluster_counts = (
        clustered.groupby("cluster")
        .agg(
            molecules=("cluster", "size"),
            actives=("label", "sum"),
            active_fraction=("label", "mean"),
            median_pIC50=("pIC50", "median"),
        )
        .reset_index()
    )
    cluster_counts["dataset_fraction"] = cluster_counts["molecules"] / len(clustered)
    cluster_counts = cluster_counts.sort_values("cluster").reset_index(drop=True)
    cluster_counts
    return cluster_counts, clustered


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Cluster map

    The plot below projects molecules onto the first two PCA components and colors each point by
    its assigned cluster. This is a compressed 2D view of a higher-dimensional descriptor space,
    so overlapping points here do not necessarily mean the model sees them as identical.
    """)
    return


@app.cell
def _(clustered, plt, sns):
    plot_df = clustered.sample(min(10000, len(clustered)), random_state=42)
    _fig, _ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="cluster",
        palette="tab10",
        s=16,
        linewidth=0,
        alpha=0.65,
        ax=_ax,
    )
    _ax.set_title("PCA projection colored by final cluster")
    _ax.legend(title="cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(cluster_counts, mo):
    mo.vstack(
        [
            mo.md(
                r"""
                ## 6. Activity enrichment by cluster

                These summaries use labels only after clustering. A cluster with high
                `active_fraction` is enriched for known actives; a low value means the cluster is
                mostly decoys. This can reveal whether the descriptor space separates active-like
                chemistry from decoy-like chemistry.
                """
            ),
            cluster_counts,
        ]
    )
    return


@app.cell
def _(cluster_counts, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))

    _axes[0].bar(cluster_counts["cluster"].astype(str), cluster_counts["molecules"])
    _axes[0].set_title("Cluster size")
    _axes[0].set_xlabel("cluster")
    _axes[0].set_ylabel("molecules")

    _axes[1].bar(
        cluster_counts["cluster"].astype(str),
        cluster_counts["active_fraction"],
        color="tab:green",
    )
    _axes[1].set_title("Active fraction by cluster")
    _axes[1].set_xlabel("cluster")
    _axes[1].set_ylabel("active fraction")
    _axes[1].set_ylim(0, max(0.05, cluster_counts["active_fraction"].max() * 1.15))

    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. What defines each cluster?

    To make the clusters interpretable, this section compares each cluster mean to the overall
    dataset mean for every descriptor, measured in standard-deviation units. Positive values
    mean the cluster is high on that descriptor relative to the dataset; negative values mean
    it is low.

    The table reports the strongest descriptor shifts for each cluster. These are useful for
    describing the chemistry of a cluster, for example higher molecular size, higher polarity,
    more aromatic rings, more halogens, or more rotatable bonds.
    """)
    return


@app.cell
def _(clustered, feature_cols, np, pd):
    overall_mean = clustered[feature_cols].mean(numeric_only=True)
    overall_std = clustered[feature_cols].std(numeric_only=True).replace(0, np.nan)
    cluster_means = clustered.groupby("cluster")[feature_cols].mean(numeric_only=True)
    z_profile = (cluster_means - overall_mean) / overall_std

    top_shift_rows = []
    for _cluster_id, _row in z_profile.iterrows():
        top_features = _row.abs().sort_values(ascending=False).head(8).index
        for feature in top_features:
            top_shift_rows.append(
                {
                    "cluster": int(_cluster_id),
                    "feature": feature,
                    "z_shift": _row[feature],
                    "direction": "higher than average" if _row[feature] > 0 else "lower than average",
                }
            )

    top_shifts = pd.DataFrame(top_shift_rows)
    top_shifts
    return top_shifts, z_profile


@app.cell
def _(plt, sns, z_profile):
    _fig, _ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        z_profile,
        cmap="vlag",
        center=0,
        robust=True,
        linewidths=0.2,
        linecolor="white",
        ax=_ax,
    )
    _ax.set_title("Cluster descriptor profile: standardized shift from dataset average")
    _ax.set_xlabel("descriptor")
    _ax.set_ylabel("cluster")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo, top_shifts):
    mo.vstack(
        [
            mo.md("### Strongest descriptor shifts per cluster"),
            top_shifts,
        ]
    )
    return


@app.cell
def _(cluster_counts, mo, top_shifts):
    strongest = (
        top_shifts.assign(abs_shift=lambda d: d["z_shift"].abs())
        .sort_values(["cluster", "abs_shift"], ascending=[True, False])
        .groupby("cluster")
        .head(3)
    )

    cluster_notes = []
    for _cluster_row in cluster_counts.itertuples(index=False):
        _descriptors = strongest[strongest["cluster"] == _cluster_row.cluster]
        descriptor_text = "; ".join(
            f"{r.feature} {r.direction} ({r.z_shift:+.2f} SD)"
            for r in _descriptors.itertuples(index=False)
        )
        cluster_notes.append(
            f"- **Cluster {_cluster_row.cluster}**: {_cluster_row.molecules:,} molecules, "
            f"{_cluster_row.active_fraction:.1%} active, median pIC50 {_cluster_row.median_pIC50:.2f}. "
            f"Main descriptor signals: {descriptor_text}."
        )

    mo.md(
        "## 8. Plain-language cluster summary\n\n"
        + "\n".join(cluster_notes)
        + "\n\n"
        "Use these summaries as hypotheses about chemical families in the descriptor space. "
        "The next scientific step would be to inspect representative molecules from each cluster "
        "and check whether the descriptor signals correspond to recognizable scaffolds."
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Representative molecules

    The rows below show a few examples from each cluster. They are the molecules nearest to the
    center of each cluster in PCA space, which makes them rough representatives for visual or
    medicinal-chemistry inspection.
    """)
    return


@app.cell
def _(clustered, np, pd):
    representative_rows = []
    for _cluster_id in sorted(clustered["cluster"].unique()):
        _members = clustered[clustered["cluster"] == _cluster_id].copy()
        _pc_center = _members[["PC1", "PC2"]].mean().to_numpy()
        _distance = np.linalg.norm(_members[["PC1", "PC2"]].to_numpy() - _pc_center, axis=1)
        _reps = _members.assign(pca_center_distance=_distance).nsmallest(5, "pca_center_distance")
        representative_rows.append(
            _reps[
                [
                    "cluster",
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
            ]
        )

    representatives = pd.concat(representative_rows, ignore_index=True)
    representatives
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Notes on interpretation

    Clusters found from these 50 descriptors are groups in physicochemical descriptor space,
    not guaranteed scaffold classes. Two molecules can be close in these descriptors while
    having different structural cores, and the opposite can also happen.

    If the goal is scaffold discovery, repeat this analysis with molecular fingerprints and a
    chemistry-aware distance such as Tanimoto distance. If the goal is broad active-like versus
    decoy-like physicochemical grouping, this descriptor-based analysis is the appropriate first
    pass.
    """)
    return


if __name__ == "__main__":
    app.run()
