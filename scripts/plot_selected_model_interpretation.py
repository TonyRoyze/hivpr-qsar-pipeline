#!/usr/bin/env python3
"""Plot interpretation artifacts for the selected HIV QSAR models.

Outputs, per selected model:
  - ROC curve
  - SHAP feature-importance CSV and plots
  - Partial dependence plots for top SHAP features

The selected models are intentionally fixed to match the final analysis set:
  feature_subset=property_clusters:
    - Larger / Bulkier Molecules: tuned SVM
    - Small / Compact Molecules: tuned SVM
  feature_subset=all:
    - Larger / Bulkier Molecules: tuned Hist. Gradient Boosting
    - Larger / Bulkier Molecules: tuned SVM
    - Small / Compact Molecules: tuned CatBoost
    - Small / Compact Molecules: tuned XGBoost
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import auc, roc_curve


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SelectedModel:
    feature_subset: str
    cluster_slug: str
    cluster_label: str
    family: str
    model: str
    label: str
    simpler: bool = False

    @property
    def output_slug(self) -> str:
        return f"{self.feature_subset}/{self.cluster_slug}/{self.family}_{self.model}"


SELECTED_MODELS = [
    SelectedModel(
        feature_subset="property_clusters",
        cluster_slug="larger_bulkier_molecules",
        cluster_label="Larger / Bulkier Molecules",
        family="tuned",
        model="svm",
        label="SVM",
    ),
    SelectedModel(
        feature_subset="property_clusters",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="svm",
        label="SVM",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="larger_bulkier_molecules",
        cluster_label="Larger / Bulkier Molecules",
        family="tuned",
        model="hist_gradient_boosting",
        label="Hist. Gradient Boosting",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="larger_bulkier_molecules",
        cluster_label="Larger / Bulkier Molecules",
        family="tuned",
        model="svm",
        label="SVM",
        simpler=True,
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="catboost",
        label="CatBoost",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="xgboost",
        label="XGBoost",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ROC, PDP, and SHAP plots for selected HIV QSAR models."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "plots/modeling/selected_model_interpretation",
        help="Directory for generated plots and CSVs.",
    )
    parser.add_argument(
        "--max-background",
        type=int,
        default=40,
        help="Maximum background rows for model-agnostic SHAP.",
    )
    parser.add_argument(
        "--max-shap-rows",
        type=int,
        default=80,
        help="Maximum explained rows for model-agnostic SHAP.",
    )
    parser.add_argument(
        "--top-shap-features",
        type=int,
        default=20,
        help="Number of SHAP features to show in bar plots.",
    )
    parser.add_argument(
        "--pdp-features",
        type=int,
        default=6,
        help="Number of top SHAP features to use for PDP plots.",
    )
    parser.add_argument(
        "--pdp-grid-resolution",
        type=int,
        default=25,
        help="Grid resolution for partial dependence plots.",
    )
    parser.add_argument(
        "--pdp-max-rows",
        type=int,
        default=1200,
        help="Maximum rows used for PDP estimation per model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for row sampling.",
    )
    return parser.parse_args()


def model_base(feature_subset: str) -> Path:
    if feature_subset == "property_clusters":
        return ROOT / "models/feature_subsets/property_clusters/cluster_labels"
    if feature_subset == "all":
        return ROOT / "models/cluster_labels"
    raise ValueError(f"Unknown feature subset: {feature_subset}")


def results_base(feature_subset: str) -> Path:
    if feature_subset == "property_clusters":
        return ROOT / "results/modeling/feature_subsets/property_clusters/cluster_labels"
    if feature_subset == "all":
        return ROOT / "results/modeling/cluster_labels"
    raise ValueError(f"Unknown feature subset: {feature_subset}")


def sample_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    rng = np.random.default_rng(seed)
    return df.iloc[rng.choice(len(df), size=n, replace=False)].copy()


def load_bundle(spec: SelectedModel) -> dict:
    path = model_base(spec.feature_subset) / spec.cluster_slug / spec.family / f"{spec.model}.joblib"
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


def load_predictions(spec: SelectedModel) -> pd.DataFrame:
    path = (
        results_base(spec.feature_subset)
        / spec.cluster_slug
        / "predictions"
        / f"{spec.family}_{spec.model}.csv"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_test_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    test = pd.read_csv(ROOT / "data/processed/features_50_test.csv")
    ids = set(predictions["compound_id"])
    return test[test["compound_id"].isin(ids)].reset_index(drop=True)


def active_score_function(bundle: dict):
    pipeline = bundle["model"]
    feature_cols = bundle["feature_cols"]

    def predict_active_score(x):
        if not isinstance(x, pd.DataFrame):
            x = pd.DataFrame(x, columns=feature_cols)
        x = x[feature_cols]
        if hasattr(pipeline, "predict_proba"):
            try:
                return pipeline.predict_proba(x)[:, 1]
            except Exception:
                pass
        if hasattr(pipeline, "decision_function"):
            return np.asarray(pipeline.decision_function(x), dtype=float)
        return pipeline.predict(x).astype(float)

    return predict_active_score


def plot_roc(spec: SelectedModel, predictions: pd.DataFrame, out_dir: Path) -> Path:
    y_true = predictions["label"].astype(int).to_numpy()
    score = predictions["score"].astype(float).to_numpy()
    fpr, tpr, _ = roc_curve(y_true, score)
    roc_auc = auc(fpr, tpr)

    path = out_dir / "roc_curve.png"
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=170)
    ax.plot(fpr, tpr, color="#2563eb", linewidth=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC - {spec.label} - {spec.cluster_label} - {spec.feature_subset}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def compute_shap_values(
    bundle: dict,
    x_background: pd.DataFrame,
    x_explain: pd.DataFrame,
    max_background: int,
    max_shap_rows: int,
    seed: int,
):
    feature_cols = bundle["feature_cols"]
    background = sample_rows(x_background[feature_cols], max_background, seed)
    explain = sample_rows(x_explain[feature_cols], max_shap_rows, seed)
    explainer = shap.Explainer(
        active_score_function(bundle),
        background,
        algorithm="permutation",
    )
    values = explainer(
        explain,
        max_evals=max(2 * len(feature_cols) + 1, 100),
        silent=True,
    )
    return values


def shap_summary(values, feature_cols: list[str]) -> pd.DataFrame:
    return (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": np.abs(values.values).mean(axis=0),
                "mean_signed_shap": values.values.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def plot_shap_bars(summary: pd.DataFrame, spec: SelectedModel, out_dir: Path, top_n: int) -> tuple[Path, Path]:
    abs_path = out_dir / "shap_feature_importance_mean_abs.png"
    signed_path = out_dir / "shap_feature_importance_signed.png"

    top_abs = summary.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, max(4.8, 0.32 * len(top_abs) + 1.3)), dpi=170)
    ax.barh(np.arange(len(top_abs)), top_abs["mean_abs_shap"], color="#2563eb")
    ax.set_yticks(np.arange(len(top_abs)))
    ax.set_yticklabels(top_abs["feature"], fontsize=8)
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title(f"SHAP feature importance - {spec.label} - {spec.cluster_label}")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(abs_path, bbox_inches="tight")
    plt.close(fig)

    top_signed = summary.reindex(summary["mean_signed_shap"].abs().sort_values(ascending=False).index)
    top_signed = top_signed.head(top_n).iloc[::-1]
    colors = ["#dc2626" if value < 0 else "#16a34a" for value in top_signed["mean_signed_shap"]]
    fig, ax = plt.subplots(figsize=(8.5, max(4.8, 0.32 * len(top_signed) + 1.3)), dpi=170)
    ax.barh(np.arange(len(top_signed)), top_signed["mean_signed_shap"], color=colors)
    ax.axvline(0, color="#111827", linewidth=1)
    ax.set_yticks(np.arange(len(top_signed)))
    ax.set_yticklabels(top_signed["feature"], fontsize=8)
    ax.set_xlabel("Mean signed SHAP value toward active score")
    ax.set_title(f"Signed SHAP contribution - {spec.label} - {spec.cluster_label}")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(signed_path, bbox_inches="tight")
    plt.close(fig)

    return abs_path, signed_path


def plot_partial_dependence(
    spec: SelectedModel,
    bundle: dict,
    x_test: pd.DataFrame,
    features: list[str],
    out_dir: Path,
    max_rows: int,
    grid_resolution: int,
    seed: int,
) -> Path:
    feature_cols = bundle["feature_cols"]
    estimator = bundle["model"]
    x_pdp = sample_rows(x_test[feature_cols], max_rows, seed)
    features = [feature for feature in features if feature in x_pdp.columns]
    path = out_dir / "partial_dependence_top_shap_features.png"

    if not features:
        raise ValueError(f"No PDP features available for {spec}")

    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.4 * n_rows), dpi=170)
    ax = np.asarray(ax).reshape(-1)
    PartialDependenceDisplay.from_estimator(
        estimator,
        x_pdp,
        features=features,
        grid_resolution=grid_resolution,
        kind="average",
        ax=ax[: len(features)],
    )
    for extra_ax in ax[len(features) :]:
        extra_ax.axis("off")
    fig.suptitle(
        f"Partial dependence - top SHAP features - {spec.label} - {spec.cluster_label}",
        y=1.02,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def run_for_model(spec: SelectedModel, args: argparse.Namespace) -> dict:
    out_dir = args.out_dir / spec.output_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(spec)
    predictions = load_predictions(spec)
    x_test = load_test_rows(predictions)
    feature_cols = bundle["feature_cols"]

    roc_path = plot_roc(spec, predictions, out_dir)
    shap_values = compute_shap_values(
        bundle=bundle,
        x_background=x_test,
        x_explain=x_test,
        max_background=args.max_background,
        max_shap_rows=args.max_shap_rows,
        seed=args.seed,
    )
    summary = shap_summary(shap_values, feature_cols)
    summary_path = out_dir / "shap_feature_importance.csv"
    summary.to_csv(summary_path, index=False)
    shap_abs_path, shap_signed_path = plot_shap_bars(
        summary=summary,
        spec=spec,
        out_dir=out_dir,
        top_n=args.top_shap_features,
    )

    pdp_features = summary["feature"].head(args.pdp_features).tolist()
    pdp_path = plot_partial_dependence(
        spec=spec,
        bundle=bundle,
        x_test=x_test,
        features=pdp_features,
        out_dir=out_dir,
        max_rows=args.pdp_max_rows,
        grid_resolution=args.pdp_grid_resolution,
        seed=args.seed,
    )

    return {
        "feature_subset": spec.feature_subset,
        "cluster": spec.cluster_slug,
        "cluster_label": spec.cluster_label,
        "family": spec.family,
        "model": spec.model,
        "model_label": spec.label,
        "simpler": spec.simpler,
        "roc_curve": str(roc_path.relative_to(ROOT)),
        "shap_summary": str(summary_path.relative_to(ROOT)),
        "shap_mean_abs_plot": str(shap_abs_path.relative_to(ROOT)),
        "shap_signed_plot": str(shap_signed_path.relative_to(ROOT)),
        "pdp_plot": str(pdp_path.relative_to(ROOT)),
        "pdp_features": ";".join(pdp_features),
    }


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore")
    if not args.out_dir.is_absolute():
        args.out_dir = (ROOT / args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for spec in SELECTED_MODELS:
        print(
            f"Plotting {spec.feature_subset} / {spec.cluster_label} / "
            f"{spec.family} {spec.label}"
        )
        manifest_rows.append(run_for_model(spec, args))

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = args.out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
