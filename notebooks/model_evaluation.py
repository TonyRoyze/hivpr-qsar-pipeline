import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import sys
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

    ROOT = Path(__file__).resolve().parents[1]
    SRC = ROOT / "src"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))

    from modeling_utils import (
        ensure_modeling_dirs_for_subset,
        parse_cluster_label_arg,
        parse_feature_subset_arg,
        plots_dir_for_subset,
        results_dir_for_subset,
    )

    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook")
    feature_subset = parse_feature_subset_arg()
    cluster_label = parse_cluster_label_arg()
    ensure_modeling_dirs_for_subset(feature_subset, cluster_label=cluster_label)
    plots_dir = plots_dir_for_subset(feature_subset, cluster_label=cluster_label)
    results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    return (
        PrecisionRecallDisplay,
        RocCurveDisplay,
        cluster_label,
        feature_subset,
        mo,
        pd,
        plots_dir,
        plt,
        results_dir,
        sns,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Model evaluation

    This notebook ranks baseline, tuned, and ensemble models on the held-out
    test set. It writes summary CSVs and comparison plots for downstream
    reporting.
    """)
    return


@app.cell
def _(pd, results_dir):
    metric_files = [results_dir / "test_metrics.csv"] + sorted(
        results_dir.glob("ensemble_*_metrics.csv")
    )
    existing_metric_files = [path for path in metric_files if path.exists()]
    if not existing_metric_files:
        raise FileNotFoundError("No holdout metric files found. Run model testing first.")

    metric_frames = [pd.read_csv(path) for path in existing_metric_files]
    all_metrics = pd.concat(metric_frames, ignore_index=True)
    all_metrics = all_metrics.drop_duplicates(["family", "model"], keep="last")
    all_metrics = all_metrics.sort_values(
        ["average_precision", "roc_auc", "f1"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    all_decoy_rows = all_metrics[all_metrics["model"] == "all_decoys"]
    if not all_decoy_rows.empty:
        all_decoys = all_decoy_rows.iloc[0]
        all_metrics["ap_lift_vs_all_decoys"] = (
            all_metrics["average_precision"] - all_decoys["average_precision"]
        )
        all_metrics["balanced_accuracy_lift_vs_all_decoys"] = (
            all_metrics["balanced_accuracy"] - all_decoys["balanced_accuracy"]
        )
        all_metrics["true_active_gain_vs_all_decoys"] = (
            all_metrics["true_actives"] - all_decoys["true_actives"]
        )
        all_metrics["false_active_delta_vs_all_decoys"] = (
            all_metrics["false_actives"] - all_decoys["false_actives"]
        )

    all_metrics["rank"] = all_metrics.index + 1
    all_metrics.to_csv(results_dir / "model_holdout_leaderboard.csv", index=False)
    all_metrics
    return all_metrics, existing_metric_files


@app.cell
def _(all_metrics, results_dir):
    display_cols = [
        "rank",
        "family",
        "model",
        "average_precision",
        "roc_auc",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "brier",
        "true_actives",
        "false_actives",
        "missed_actives",
        "true_decoys",
        "false_active_rate",
        "true_active_gain_vs_all_decoys",
        "false_active_delta_vs_all_decoys",
        "ap_lift_vs_all_decoys",
        "balanced_accuracy_lift_vs_all_decoys",
    ]
    leaderboard = all_metrics[[col for col in display_cols if col in all_metrics.columns]]
    leaderboard.to_csv(results_dir / "model_holdout_leaderboard_compact.csv", index=False)
    leaderboard
    return (leaderboard,)


@app.cell
def _(all_metrics, plots_dir, plt, sns):
    _plot_df = all_metrics.copy()
    _plot_df["label"] = _plot_df["family"] + ":" + _plot_df["model"]
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(
        data=_plot_df,
        x="average_precision",
        y="label",
        hue="family",
        dodge=False,
        ax=_axes[0],
    )
    _axes[0].set_title("Average precision on held-out test set")
    _axes[0].set_xlabel("Average precision")
    _axes[0].set_ylabel("")
    _axes[0].legend_.remove()

    sns.barplot(
        data=_plot_df,
        x="roc_auc",
        y="label",
        hue="family",
        dodge=False,
        ax=_axes[1],
    )
    _axes[1].set_title("ROC-AUC on held-out test set")
    _axes[1].set_xlabel("ROC-AUC")
    _axes[1].set_ylabel("")
    _axes[1].legend(title="family", loc="lower right")

    _fig.tight_layout()
    comparison_path = plots_dir / "model_metric_comparison.png"
    _fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    _fig
    return (comparison_path,)


@app.cell
def _(all_metrics, plots_dir, plt, sns):
    _plot_df = all_metrics.copy()
    _plot_df["label"] = _plot_df["family"] + ":" + _plot_df["model"]
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(
        data=_plot_df,
        x="true_actives",
        y="label",
        hue="family",
        dodge=False,
        ax=_axes[0],
    )
    _axes[0].set_title("True actives found on held-out test set")
    _axes[0].set_xlabel("True actives")
    _axes[0].set_ylabel("")
    _axes[0].legend_.remove()

    sns.barplot(
        data=_plot_df,
        x="false_actives",
        y="label",
        hue="family",
        dodge=False,
        ax=_axes[1],
    )
    _axes[1].set_title("False actives on held-out test set")
    _axes[1].set_xlabel("False actives")
    _axes[1].set_ylabel("")
    _axes[1].legend(title="family", loc="lower right")

    _fig.tight_layout()
    active_error_path = plots_dir / "true_vs_false_actives.png"
    _fig.savefig(active_error_path, dpi=180, bbox_inches="tight")
    _fig
    return (active_error_path,)


@app.cell
def _(PrecisionRecallDisplay, all_metrics, pd, plt, plots_dir, results_dir):
    _top_models = all_metrics.head(8)
    _fig, _ax = plt.subplots(figsize=(8, 6))

    plotted = []
    for _row in _top_models.itertuples(index=False):
        _prediction_file = results_dir / "predictions" / f"{_row.family}_{_row.model}.csv"
        if not _prediction_file.exists():
            continue
        _pred = pd.read_csv(_prediction_file)
        PrecisionRecallDisplay.from_predictions(
            _pred["label"],
            _pred["score"],
            name=f"{_row.family}:{_row.model}",
            ax=_ax,
        )
        plotted.append(str(_prediction_file))

    _ax.set_title("Precision-recall curves for top held-out models")
    _fig.tight_layout()
    pr_curve_path = plots_dir / "precision_recall_curves.png"
    pr_curve_path.parent.mkdir(parents=True, exist_ok=True)
    _fig.savefig(pr_curve_path, dpi=180, bbox_inches="tight")
    _fig
    return plotted, pr_curve_path


@app.cell
def _(RocCurveDisplay, all_metrics, pd, plt, plots_dir, results_dir):
    _top_models = all_metrics.head(8)
    _fig, _ax = plt.subplots(figsize=(8, 6))

    for _row in _top_models.itertuples(index=False):
        _prediction_file = results_dir / "predictions" / f"{_row.family}_{_row.model}.csv"
        if not _prediction_file.exists():
            continue
        _pred = pd.read_csv(_prediction_file)
        RocCurveDisplay.from_predictions(
            _pred["label"],
            _pred["score"],
            name=f"{_row.family}:{_row.model}",
            ax=_ax,
        )

    _ax.set_title("ROC curves for top held-out models")
    _fig.tight_layout()
    roc_curve_path = plots_dir / "roc_curves.png"
    roc_curve_path.parent.mkdir(parents=True, exist_ok=True)
    _fig.savefig(roc_curve_path, dpi=180, bbox_inches="tight")
    _fig
    return (roc_curve_path,)


@app.cell
def _(
    all_metrics,
    active_error_path,
    cluster_label,
    comparison_path,
    existing_metric_files,
    feature_subset,
    leaderboard,
    mo,
    plotted,
    pr_curve_path,
    roc_curve_path,
):
    best = all_metrics.iloc[0]
    mo.vstack(
        [
            mo.md("## Holdout leaderboard"),
            leaderboard,
            mo.md(
                f"""
                **Feature subset:** `{feature_subset}`

                **Cluster label:** `{cluster_label or "combined"}`

                **Best model by average precision:** `{best.family}:{best.model}`

                **Average precision:** {best.average_precision:.4f}

                **ROC-AUC:** {best.roc_auc:.4f}

                **Metric files read:** {len(existing_metric_files)}

                **Prediction files plotted:** {len(plotted)}

                **Plots:** `{comparison_path}`, `{active_error_path}`, `{pr_curve_path}`, `{roc_curve_path}`
                """
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
