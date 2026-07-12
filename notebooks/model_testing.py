import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import sys
    import warnings

    import marimo as mo
    import pandas as pd

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        binary_metrics,
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        load_model_artifact,
        model_artifact_paths,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        predict_scores,
        prediction_frame,
        results_dir_for_subset,
        save_metrics,
        xy,
    )

    warnings.filterwarnings("ignore")
    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    return (
        binary_metrics,
        cluster_label,
        feature_subset,
        load_feature_tables,
        load_model_artifact,
        mo,
        model_artifact_paths,
        pd,
        predict_scores,
        prediction_frame,
        results_dir,
        save_metrics,
        xy,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Holdout testing

    This notebook applies every baseline and tuned model artifact to
    `features_50_test.csv`, writes per-molecule predictions, and records
    holdout metrics.
    """)
    return


@app.cell
def _(cluster_label, feature_subset, load_feature_tables, mo, model_artifact_paths, xy):
    data = load_feature_tables(feature_subset=feature_subset, cluster_label=cluster_label)
    X_test, y_test = xy(data.test, data.feature_cols)
    artifact_paths = model_artifact_paths(
        ("baseline", "tuned"),
        feature_subset=feature_subset,
        cluster_label=cluster_label,
    )
    mo.md(
        f"""
        **Test rows:** {len(X_test):,}

        **Models to test:** {len(artifact_paths):,}

        **Feature subset:** `{feature_subset}`

        **Cluster label:** `{cluster_label or "combined"}`
        """
    )
    return artifact_paths, data


@app.cell
def _(
    artifact_paths,
    binary_metrics,
    cluster_label,
    data,
    feature_subset,
    load_model_artifact,
    predict_scores,
    prediction_frame,
    results_dir,
):
    metric_rows = []
    prediction_paths = []

    for artifact_path in artifact_paths:
        artifact = load_model_artifact(artifact_path)
        model_name = str(artifact["name"])
        family = str(artifact["family"])
        model = artifact["model"]
        feature_cols = artifact["feature_cols"]

        print(f"Testing model: {family}/{model_name}")
        score = predict_scores(model, data.test[feature_cols])
        metrics = binary_metrics(y_true=data.test["label"], y_score=score)
        metrics.update(
            {
                "model": model_name,
                "family": family,
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
            }
        )
        metric_rows.append(metrics)

        pred = prediction_frame(data.test, f"{family}:{model_name}", score)
        pred_path = results_dir / "predictions" / f"{family}_{model_name}.csv"
        pred.to_csv(pred_path, index=False)
        prediction_paths.append({"model": model_name, "family": family, "path": str(pred_path)})

    metric_rows, prediction_paths
    return metric_rows, prediction_paths


@app.cell
def _(metric_rows, mo, pd, prediction_paths, results_dir, save_metrics):
    test_metrics = save_metrics(results_dir / "test_metrics.csv", metric_rows)
    prediction_table = pd.DataFrame(prediction_paths)
    prediction_table.to_csv(results_dir / "test_prediction_files.csv", index=False)
    mo.vstack(
        [
            mo.md("## Holdout metrics"),
            test_metrics.sort_values("average_precision", ascending=False),
            mo.md("## Prediction files"),
            prediction_table,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
