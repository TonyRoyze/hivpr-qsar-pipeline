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
        RANDOM_STATE,
        binary_metrics,
        ensure_modeling_dirs_for_subset,
        load_feature_tables,
        make_model_registry,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        predict_scores,
        results_dir_for_subset,
        save_metrics,
        save_model_artifact,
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
        binary_metrics,
        cluster_label,
        feature_subset,
        load_feature_tables,
        make_model_registry,
        mo,
        pd,
        predict_scores,
        results_dir,
        save_metrics,
        save_model_artifact,
        train_validation_split,
        xy,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Baseline model training

    This notebook trains several default classifiers on the HIV protease
    descriptor table. It saves fitted model artifacts under `models/baseline`
    and validation metrics under `results/modeling`.
    """)
    return


@app.cell
def _(cluster_label, feature_subset, load_feature_tables, mo, xy):
    data = load_feature_tables(feature_subset=feature_subset, cluster_label=cluster_label)
    X, y = xy(data.train, data.feature_cols)
    mo.md(
        f"""
        **Training rows:** {len(data.train):,}

        **Descriptor features:** {len(data.feature_cols):,}

        **Feature subset:** `{feature_subset}`

        **Cluster label:** `{cluster_label or "combined"}`

        **Active fraction:** {y.mean():.2%}
        """
    )
    return X, y


@app.cell
def _(
    RANDOM_STATE,
    X,
    binary_metrics,
    cluster_label,
    feature_subset,
    make_model_registry,
    predict_scores,
    save_model_artifact,
    train_validation_split,
    y,
):
    X_fit, X_val, y_fit, y_val = train_validation_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    validation_rows = []
    artifact_rows = []
    registry = make_model_registry(y_fit, random_state=RANDOM_STATE)

    for model_name, estimator in registry.items():
        print(f"Training baseline model: {model_name}")
        estimator.fit(X_fit, y_fit)
        validation_score = predict_scores(estimator, X_val)
        metrics = binary_metrics(y_val, validation_score)
        metrics.update(
            {
                "model": model_name,
                "family": "baseline",
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
            }
        )
        validation_rows.append(metrics)

        estimator.fit(X, y)
        artifact_path = save_model_artifact(
            estimator,
            name=model_name,
            family="baseline",
            feature_cols=list(X.columns),
            feature_subset=feature_subset,
            cluster_label=cluster_label,
            metadata={
                "validation_metrics": metrics,
                "training_rows": int(len(X)),
                "random_state": RANDOM_STATE,
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
            },
        )
        artifact_rows.append(
            {
                "model": model_name,
                "family": "baseline",
                "feature_subset": feature_subset,
                "cluster_label": cluster_label,
                "artifact": str(artifact_path),
            }
        )

    validation_rows, artifact_rows
    return artifact_rows, validation_rows


@app.cell
def _(artifact_rows, mo, pd, results_dir, save_metrics, validation_rows):
    validation_metrics = save_metrics(
        results_dir / "baseline_validation_metrics.csv",
        validation_rows,
    )
    artifact_table = pd.DataFrame(artifact_rows)
    artifact_table.to_csv(results_dir / "baseline_artifacts.csv", index=False)

    mo.vstack(
        [
            mo.md("## Baseline validation metrics"),
            validation_metrics.sort_values("average_precision", ascending=False),
            mo.md("## Saved artifacts"),
            artifact_table,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
