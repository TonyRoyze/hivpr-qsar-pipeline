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
    import pandas as pd
    from sklearn.model_selection import RandomizedSearchCV

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        RANDOM_STATE,
        cv_splitter,
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        make_model_registry,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        results_dir_for_subset,
        save_metrics,
        save_model_artifact,
        tuning_spaces,
        xy,
    )

    warnings.filterwarnings("ignore")
    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    N_ITER = int(os.environ.get("HIV_TUNING_ITER", "8"))
    CV_SPLITS = int(os.environ.get("HIV_TUNING_CV", "3"))
    return (
        CV_SPLITS,
        N_ITER,
        RANDOM_STATE,
        RandomizedSearchCV,
        cluster_label,
        cv_splitter,
        feature_subset,
        load_feature_tables,
        make_model_registry,
        mo,
        pd,
        results_dir,
        save_metrics,
        save_model_artifact,
        tuning_spaces,
        xy,
    )


@app.cell
def _(CV_SPLITS, N_ITER, mo):
    mo.md(f"""
    # Hyperparameter tuning

    This notebook uses stratified cross-validation and average precision to
    tune the non-dummy models. The search is intentionally bounded so it can
    run as part of the project pipeline.

    **Randomized search iterations per model:** {N_ITER}

    **CV folds:** {CV_SPLITS}
    """)
    return


@app.cell
def _(cluster_label, feature_subset, load_feature_tables, mo, xy):
    data = load_feature_tables(feature_subset=feature_subset, cluster_label=cluster_label)
    X, y = xy(data.train, data.feature_cols)
    mo.md(
        f"""
        **Training rows:** {len(X):,}

        **Descriptor features:** {len(data.feature_cols):,}

        **Feature subset:** `{feature_subset}`

        **Cluster label:** `{cluster_label or "combined"}`
        """
    )
    return X, y


@app.cell
def _(
    CV_SPLITS,
    N_ITER,
    RANDOM_STATE,
    RandomizedSearchCV,
    X,
    cluster_label,
    cv_splitter,
    feature_subset,
    make_model_registry,
    pd,
    results_dir,
    save_model_artifact,
    tuning_spaces,
    y,
):
    registry = make_model_registry(y, random_state=RANDOM_STATE)
    spaces = tuning_spaces()
    cv = cv_splitter(CV_SPLITS, random_state=RANDOM_STATE)
    summary_rows = []
    cv_result_frames = []

    for model_name, estimator in registry.items():
        if model_name == "dummy_stratified" or model_name not in spaces:
            continue

        print(f"Tuning model: {model_name}")
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=spaces[model_name],
            n_iter=N_ITER,
            scoring="average_precision",
            n_jobs=-1,
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            verbose=1,
            error_score="raise",
        )
        search.fit(X, y)

        artifact_path = save_model_artifact(
            search.best_estimator_,
            name=model_name,
            family="tuned",
            feature_cols=list(X.columns),
            feature_subset=feature_subset,
            cluster_label=cluster_label,
            metadata={
                "best_params": search.best_params_,
                "best_score": float(search.best_score_),
                "scoring": "average_precision",
                "cv_splits": CV_SPLITS,
                "n_iter": N_ITER,
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
            },
        )
        summary_rows.append(
            {
                "model": model_name,
                "family": "tuned",
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
                "cv_average_precision": float(search.best_score_),
                "best_params": search.best_params_,
                "artifact": str(artifact_path),
            }
        )
        result_frame = pd.DataFrame(search.cv_results_)
        result_frame["model"] = model_name
        result_frame["feature_subset"] = feature_subset
        result_frame["cluster_label"] = cluster_label
        cv_result_frames.append(result_frame)

    cv_results = pd.concat(cv_result_frames, ignore_index=True)
    cv_results.to_csv(results_dir / "tuning_cv_results.csv", index=False)
    summary_rows
    return (summary_rows,)


@app.cell
def _(mo, results_dir, save_metrics, summary_rows):
    tuned_summary = save_metrics(results_dir / "tuned_model_summary.csv", summary_rows)
    mo.vstack(
        [
            mo.md("## Tuned model summary"),
            tuned_summary.sort_values("cv_average_precision", ascending=False),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
