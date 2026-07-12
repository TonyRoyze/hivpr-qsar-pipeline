import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import sys
    import warnings

    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.base import clone

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        RANDOM_STATE,
        WeightedProbabilityBlend,
        binary_metrics,
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        load_model_artifact,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        predict_scores,
        prediction_frame,
        results_dir_for_subset,
        save_metrics,
        save_model_artifact,
        select_top_artifacts,
        train_validation_split,
        xy,
    )

    warnings.filterwarnings("ignore")
    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    return (
        RANDOM_STATE,
        WeightedProbabilityBlend,
        binary_metrics,
        clone,
        cluster_label,
        feature_subset,
        load_feature_tables,
        load_model_artifact,
        mo,
        np,
        pd,
        predict_scores,
        prediction_frame,
        results_dir,
        save_metrics,
        save_model_artifact,
        select_top_artifacts,
        train_validation_split,
        xy,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Weighted probability blend

    This notebook learns simple ensemble weights from a stratified validation
    split. Each selected model is scored by validation average precision; the
    final prediction is the weighted average of refit full-training
    probabilities.
    """)
    return


@app.cell
def _(cluster_label, feature_subset, load_feature_tables, select_top_artifacts, xy):
    data = load_feature_tables(feature_subset=feature_subset, cluster_label=cluster_label)
    X_train, y_train = xy(data.train, data.feature_cols)
    X_test, y_test = xy(data.test, data.feature_cols)
    selected_paths = select_top_artifacts(
        top_n=4,
        feature_subset=feature_subset,
        cluster_label=cluster_label,
    )
    selected_paths
    return X_test, X_train, data, selected_paths, y_test, y_train


@app.cell
def _(
    RANDOM_STATE,
    X_train,
    binary_metrics,
    cluster_label,
    clone,
    load_model_artifact,
    np,
    predict_scores,
    selected_paths,
    train_validation_split,
    y_train,
):
    X_blend_fit, X_blend_val, y_blend_fit, y_blend_val = train_validation_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    blend_rows = []

    for _path in selected_paths:
        _artifact = load_model_artifact(_path)
        _estimator = clone(_artifact["model"])
        _estimator.fit(X_blend_fit, y_blend_fit)
        _score = predict_scores(_estimator, X_blend_val)
        _metrics = binary_metrics(y_blend_val, _score)
        blend_rows.append(
            {
                "model": str(_artifact["name"]),
                "artifact_family": str(_artifact["family"]),
                "validation_average_precision": _metrics["average_precision"],
                "path": str(_path),
            }
        )

    raw_weights = np.array(
        [max(float(row["validation_average_precision"]), 1e-6) for row in blend_rows]
    )
    weights = (raw_weights / raw_weights.sum()).tolist()
    for row, weight in zip(blend_rows, weights):
        row["blend_weight"] = weight

    blend_rows
    return blend_rows, weights


@app.cell
def _(
    WeightedProbabilityBlend,
    X_test,
    X_train,
    binary_metrics,
    clone,
    data,
    feature_subset,
    load_model_artifact,
    predict_scores,
    prediction_frame,
    results_dir,
    save_model_artifact,
    selected_paths,
    weights,
    y_test,
    y_train,
):
    fitted_members = []
    for _path in selected_paths:
        _artifact = load_model_artifact(_path)
        _estimator = clone(_artifact["model"])
        _estimator.fit(X_train, y_train)
        fitted_members.append((str(_artifact["name"]), _estimator))

    blend_model = WeightedProbabilityBlend(fitted_members, weights)
    score = predict_scores(blend_model, X_test)
    metrics = binary_metrics(y_test, score)
    metrics.update(
        {
            "model": "weighted_probability_blend",
            "family": "ensemble",
            "feature_subset": feature_subset,
            "cluster_label": cluster_label,
        }
    )

    artifact_path = save_model_artifact(
        blend_model,
        name="weighted_probability_blend",
        family="ensemble",
        feature_cols=list(X_train.columns),
        feature_subset=feature_subset,
        cluster_label=cluster_label,
        metadata={"members": [str(_path) for _path in selected_paths], "metrics": metrics},
    )
    pred = prediction_frame(data.test, "ensemble:weighted_probability_blend", score)
    prediction_path = results_dir / "predictions" / "ensemble_weighted_probability_blend.csv"
    pred.to_csv(prediction_path, index=False)

    metrics, artifact_path, prediction_path
    return artifact_path, metrics, prediction_path


@app.cell
def _(
    artifact_path,
    blend_rows,
    metrics,
    mo,
    pd,
    prediction_path,
    results_dir,
    save_metrics,
):
    blend_weight_table = pd.DataFrame(blend_rows)
    blend_weight_table.to_csv(results_dir / "ensemble_blend_weights.csv", index=False)
    ensemble_metrics = save_metrics(
        results_dir / "ensemble_weighted_probability_blend_metrics.csv",
        [metrics],
    )
    mo.vstack(
        [
            mo.md("## Blend weights"),
            blend_weight_table,
            mo.md("## Weighted blend holdout metrics"),
            ensemble_metrics,
            mo.md(f"**Artifact:** `{artifact_path}`"),
            mo.md(f"**Predictions:** `{prediction_path}`"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
