import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import os
    import sys
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from sklearn.inspection import permutation_importance

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        load_model_artifact,
        models_dir_for_subset,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        plots_dir_for_subset,
        predict_scores,
        results_dir_for_subset,
        slugify,
        xy,
    )

    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook")

    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    plots_dir = plots_dir_for_subset(feature_subset, cluster_label=cluster_label)
    models_dir = models_dir_for_subset(feature_subset, cluster_label=cluster_label)
    sample_size = int(os.environ.get("HIV_IMPORTANCE_SAMPLE", "500"))
    background_size = int(os.environ.get("HIV_SHAP_BACKGROUND", "100"))
    importance_method = os.environ.get("HIV_IMPORTANCE_METHOD", "auto").strip().lower()
    return (
        background_size,
        cluster_label,
        feature_subset,
        importance_method,
        load_feature_tables,
        load_model_artifact,
        mo,
        models_dir,
        pd,
        permutation_importance,
        plots_dir,
        plt,
        predict_scores,
        results_dir,
        sample_size,
        slugify,
        xy,
    )


@app.cell
def _(feature_subset, mo):
    mo.md(f"""
    # Feature importance

    This notebook explains the best held-out model for feature subset
    `{feature_subset}`. It uses SHAP when available and falls back to
    permutation importance.
    """)
    return


@app.cell
def _(models_dir, pd, results_dir, slugify):
    leaderboard_path = results_dir / "model_holdout_leaderboard.csv"
    if not leaderboard_path.exists():
        raise FileNotFoundError(
            f"Missing {leaderboard_path}. Run model_evaluation.py first."
        )

    leaderboard = pd.read_csv(leaderboard_path)
    usable = leaderboard[~leaderboard["model"].isin(["all_decoys", "dummy_stratified"])]
    if usable.empty:
        raise ValueError("No usable trained model found for feature importance.")

    best_row = usable.sort_values(
        ["average_precision", "roc_auc", "f1"],
        ascending=[False, False, False],
    ).iloc[0]
    artifact_path = models_dir / best_row["family"] / f"{slugify(best_row['model'])}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing best-model artifact: {artifact_path}")

    leaderboard, best_row, artifact_path
    return artifact_path, best_row, leaderboard


@app.cell
def _(artifact_path, cluster_label, load_feature_tables, load_model_artifact, xy):
    artifact = load_model_artifact(artifact_path)
    model = artifact["model"]
    feature_cols = list(artifact["feature_cols"])
    _artifact_feature_subset = artifact.get("feature_subset", "all")
    data = load_feature_tables(
        feature_subset=_artifact_feature_subset,
        cluster_label=cluster_label,
    )
    X_test, y_test = xy(data.test, feature_cols)
    artifact
    return X_test, feature_cols, model, y_test


@app.cell
def _(
    X_test,
    background_size,
    feature_cols,
    importance_method,
    model,
    pd,
    permutation_importance,
    predict_scores,
    sample_size,
    y_test,
):
    X_sample = X_test.sample(min(sample_size, len(X_test)), random_state=42)
    y_sample = y_test.loc[X_sample.index]
    method = "permutation_importance"
    details = {"sample_size": int(len(X_sample))}

    try:
        if importance_method == "permutation":
            raise RuntimeError("HIV_IMPORTANCE_METHOD=permutation")
        import shap

        background = X_test.sample(min(background_size, len(X_test)), random_state=17)

        def _score_fn(values):
            frame = pd.DataFrame(values, columns=feature_cols)
            return predict_scores(model, frame)

        explainer = shap.Explainer(_score_fn, background)
        shap_values = explainer(X_sample)
        values = shap_values.values
        if values.ndim == 3:
            values = values[:, :, -1]
        importances = abs(values).mean(axis=0)
        importance_table = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": importances,
                "importance_std": 0.0,
                "method": "shap_mean_abs",
            }
        )
        method = "shap_mean_abs"
        details["background_size"] = int(len(background))
    except Exception as exc:
        permutation = permutation_importance(
            model,
            X_sample,
            y_sample,
            scoring="average_precision",
            n_repeats=10,
            random_state=42,
            n_jobs=1,
        )
        importance_table = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": permutation.importances_mean,
                "importance_std": permutation.importances_std,
                "method": "permutation_average_precision",
            }
        )
        details["fallback_reason"] = f"{type(exc).__name__}: {exc}"

    importance_table = importance_table.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)
    importance_table["rank"] = importance_table.index + 1
    importance_table, method, details
    return details, importance_table, method


@app.cell
def _(best_row, details, importance_table, method, mo, plots_dir, plt, results_dir, sns):
    importance_path = results_dir / "feature_importance.csv"
    importance_table.to_csv(importance_path, index=False)

    plot_df = importance_table.head(25).copy()
    _fig, _ax = plt.subplots(figsize=(8, max(4, 0.3 * len(plot_df))))
    sns.barplot(
        data=plot_df,
        x="importance",
        y="feature",
        color="tab:blue",
        ax=_ax,
    )
    _ax.set_title(f"Feature importance for {best_row['family']}:{best_row['model']}")
    _ax.set_xlabel(method)
    _ax.set_ylabel("")
    _fig.tight_layout()
    importance_plot_path = plots_dir / "feature_importance.png"
    _fig.savefig(importance_plot_path, dpi=180, bbox_inches="tight")

    mo.vstack(
        [
            mo.md(
                f"""
                **Explained model:** `{best_row['family']}:{best_row['model']}`

                **Method:** `{method}`

                **Details:** `{details}`

                **CSV:** `{importance_path}`

                **Plot:** `{importance_plot_path}`
                """
            ),
            importance_table,
            _fig,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
