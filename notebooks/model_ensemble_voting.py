import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import sys
    import warnings

    import marimo as mo

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        WeightedProbabilityBlend,
        binary_metrics,
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        predict_scores,
        prediction_frame,
        refit_clones_on_full_train,
        results_dir_for_subset,
        save_metrics,
        save_model_artifact,
        select_top_artifacts,
        xy,
    )

    warnings.filterwarnings("ignore")
    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    return (
        WeightedProbabilityBlend,
        binary_metrics,
        cluster_label,
        feature_subset,
        load_feature_tables,
        mo,
        predict_scores,
        prediction_frame,
        refit_clones_on_full_train,
        results_dir,
        save_metrics,
        save_model_artifact,
        select_top_artifacts,
        xy,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Soft-voting ensemble

    This notebook selects the strongest previously trained models by
    validation/CV average precision, refits clones on the full training set,
    and averages their active-class scores. It supports both probability models
    and margin-based models such as SVM, so an SVM can participate even when it
    does not expose `predict_proba`.
    """)
    return


@app.cell
def _(cluster_label, feature_subset, load_feature_tables, select_top_artifacts, xy):
    data = load_feature_tables(feature_subset=feature_subset, cluster_label=cluster_label)
    X_train, y_train = xy(data.train, data.feature_cols)
    X_test, y_test = xy(data.test, data.feature_cols)
    selected_paths = select_top_artifacts(
        top_n=3,
        feature_subset=feature_subset,
        cluster_label=cluster_label,
    )
    selected_paths
    return X_test, X_train, data, selected_paths, y_test, y_train


@app.cell
def _(
    WeightedProbabilityBlend,
    X_test,
    X_train,
    binary_metrics,
    cluster_label,
    data,
    feature_subset,
    predict_scores,
    prediction_frame,
    refit_clones_on_full_train,
    results_dir,
    save_model_artifact,
    selected_paths,
    y_test,
    y_train,
):
    estimators = refit_clones_on_full_train(selected_paths, X_train, y_train)
    voting_model = WeightedProbabilityBlend(
        estimators=estimators,
        weights=[1.0] * len(estimators),
    )
    voting_model.fit(X_train, y_train)

    score = predict_scores(voting_model, X_test)
    metrics = binary_metrics(y_test, score)
    metrics.update(
        {
            "model": "soft_voting",
            "family": "ensemble",
            "feature_subset": feature_subset,
            "cluster_label": cluster_label,
        }
    )

    artifact_path = save_model_artifact(
        voting_model,
        name="soft_voting",
        family="ensemble",
        feature_cols=list(X_train.columns),
        feature_subset=feature_subset,
        cluster_label=cluster_label,
        metadata={"members": [str(path) for path in selected_paths], "metrics": metrics},
    )
    pred = prediction_frame(data.test, "ensemble:soft_voting", score)
    prediction_path = results_dir / "predictions" / "ensemble_soft_voting.csv"
    pred.to_csv(prediction_path, index=False)

    metrics, artifact_path, prediction_path
    return artifact_path, metrics, prediction_path


@app.cell
def _(artifact_path, metrics, mo, prediction_path, results_dir, save_metrics):
    ensemble_metrics = save_metrics(
        results_dir / "ensemble_soft_voting_metrics.csv",
        [metrics],
    )
    mo.vstack(
        [
            mo.md("## Soft-voting holdout metrics"),
            ensemble_metrics,
            mo.md(f"**Artifact:** `{artifact_path}`"),
            mo.md(f"**Predictions:** `{prediction_path}`"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
