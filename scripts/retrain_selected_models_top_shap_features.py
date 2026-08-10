#!/usr/bin/env python3
"""Retrain selected models using top SHAP-ranked features.

This script uses the selected models from the final analysis and retrains each
one using only its top SHAP features. It writes test metrics and predictions
under:

  results/modeling/top_shap_retrained/

The selected models are:
  property_clusters:
    - Larger / Bulkier Molecules: tuned SVM
    - Small / Compact Molecules: tuned SVM
  all:
    - Larger / Bulkier Molecules: tuned Hist. Gradient Boosting
    - Larger / Bulkier Molecules: tuned SVM
    - Small / Compact Molecules: tuned CatBoost
    - Small / Compact Molecules: tuned XGBoost
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from modeling_utils import (  # noqa: E402
    RANDOM_STATE,
    attach_cluster_labels,
    binary_metrics,
    get_feature_columns,
    load_model_artifact,
    predict_scores,
    prediction_frame,
    xy,
)


TRAIN_PATH = ROOT / "data/processed/features_50_train.csv"
TEST_PATH = ROOT / "data/processed/features_50_test.csv"
OUT_ROOT = ROOT / "results/modeling/top_shap_retrained"
MODEL_OUT_ROOT = ROOT / "models/top_shap_retrained"


@dataclass(frozen=True)
class SelectedModel:
    feature_subset: str
    cluster_slug: str
    cluster_label: str
    family: str
    model: str
    display_model: str
    shap_csv: Path
    artifact_path: Path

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
        display_model="SVM",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/property_clusters_svm/larger_bulkier_molecules/tuned_svm/feature_importance_shap.csv",
        artifact_path=ROOT
        / "models/feature_subsets/property_clusters/cluster_labels/larger_bulkier_molecules/tuned/svm.joblib",
    ),
    SelectedModel(
        feature_subset="property_clusters",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="svm",
        display_model="SVM",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/property_clusters_svm/small_compact_molecules/tuned_svm/feature_importance_shap.csv",
        artifact_path=ROOT
        / "models/feature_subsets/property_clusters/cluster_labels/small_compact_molecules/tuned/svm.joblib",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="larger_bulkier_molecules",
        cluster_label="Larger / Bulkier Molecules",
        family="tuned",
        model="hist_gradient_boosting",
        display_model="Hist. Gradient Boosting",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/all/larger_bulkier_molecules/tuned_hist_gradient_boosting/feature_importance_shap.csv",
        artifact_path=ROOT
        / "models/cluster_labels/larger_bulkier_molecules/tuned/hist_gradient_boosting.joblib",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="larger_bulkier_molecules",
        cluster_label="Larger / Bulkier Molecules",
        family="tuned",
        model="svm",
        display_model="SVM",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/all/larger_bulkier_molecules/tuned_svm/feature_importance_shap.csv",
        artifact_path=ROOT / "models/cluster_labels/larger_bulkier_molecules/tuned/svm.joblib",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="catboost",
        display_model="CatBoost",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/all/small_compact_molecules/tuned_catboost/feature_importance_shap.csv",
        artifact_path=ROOT / "models/cluster_labels/small_compact_molecules/tuned/catboost.joblib",
    ),
    SelectedModel(
        feature_subset="all",
        cluster_slug="small_compact_molecules",
        cluster_label="Small / Compact Molecules",
        family="tuned",
        model="xgboost",
        display_model="XGBoost",
        shap_csv=ROOT
        / "plots/modeling/focused_feature_importance/all/small_compact_molecules/tuned_xgboost/feature_importance_shap.csv",
        artifact_path=ROOT / "models/cluster_labels/small_compact_molecules/tuned/xgboost.joblib",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain selected models using top SHAP-ranked features."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top SHAP features to use per selected model.",
    )
    return parser.parse_args()


def feature_columns_for_cluster_assignment(train: pd.DataFrame, feature_subset: str) -> list[str]:
    if feature_subset == "property_clusters":
        return get_feature_columns(train, feature_subset="property_clusters")
    if feature_subset == "all":
        return get_feature_columns(train, feature_subset="all")
    raise ValueError(f"Unknown feature subset: {feature_subset}")


def top_features(shap_csv: Path, top_n: int) -> list[str]:
    if not shap_csv.exists():
        raise FileNotFoundError(shap_csv)
    shap_df = pd.read_csv(shap_csv)
    if "feature" not in shap_df.columns:
        raise ValueError(f"Missing feature column in {shap_csv}")
    return shap_df["feature"].head(top_n).astype(str).tolist()


def cluster_data(feature_subset: str, cluster_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assignment_features = feature_columns_for_cluster_assignment(train, feature_subset)
    train, test = attach_cluster_labels(train, test, assignment_features)
    train = train[train["cluster_label"] == cluster_label].reset_index(drop=True)
    test = test[test["cluster_label"] == cluster_label].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(f"No rows for cluster label: {cluster_label}")
    return train, test


def save_artifact(spec: SelectedModel, model: object, features: list[str], top_n: int) -> Path:
    out_dir = MODEL_OUT_ROOT / spec.output_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.joblib"
    joblib.dump(
        {
            "name": spec.model,
            "family": "top_shap_retrained",
            "source_family": spec.family,
            "feature_subset": spec.feature_subset,
            "cluster_label": spec.cluster_label,
            "feature_cols": features,
            "model": model,
            "metadata": {
                "top_n_shap_features": top_n,
                "source_artifact": str(spec.artifact_path),
                "source_shap_csv": str(spec.shap_csv),
                "random_state": RANDOM_STATE,
            },
        },
        out_path,
    )
    return out_path


def retrain_one(spec: SelectedModel, top_n: int) -> tuple[dict[str, object], dict[str, object]]:
    features = top_features(spec.shap_csv, top_n)
    train, test = cluster_data(spec.feature_subset, spec.cluster_label)

    missing = [feature for feature in features if feature not in train.columns or feature not in test.columns]
    if missing:
        raise ValueError(f"Missing selected features for {spec}: {missing}")

    source_artifact = load_model_artifact(spec.artifact_path)
    estimator = clone(source_artifact["model"])
    X_train, y_train = xy(train, features)
    X_test, y_test = xy(test, features)

    estimator.fit(X_train, y_train)
    score = predict_scores(estimator, X_test)
    metrics = binary_metrics(y_true=y_test, y_score=score)
    artifact_path = save_artifact(spec, estimator, features, top_n)

    metrics.update(
        {
            "feature_subset": spec.feature_subset,
            "cluster_slug": spec.cluster_slug,
            "cluster_label": spec.cluster_label,
            "model": spec.model,
            "model_label": spec.display_model,
            "source_family": spec.family,
            "family": "top_shap_retrained",
            "top_n_features": top_n,
            "selected_features": ";".join(features),
            "source_shap_csv": str(spec.shap_csv.relative_to(ROOT)),
            "artifact": str(artifact_path.relative_to(ROOT)),
        }
    )

    pred = prediction_frame(test, f"top_shap_retrained:{spec.model}", score)
    pred_dir = OUT_ROOT / spec.output_slug / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / "predictions.csv"
    pred.to_csv(pred_path, index=False)

    prediction_row = {
        "feature_subset": spec.feature_subset,
        "cluster_slug": spec.cluster_slug,
        "cluster_label": spec.cluster_label,
        "model": spec.model,
        "family": "top_shap_retrained",
        "path": str(pred_path.relative_to(ROOT)),
    }
    return metrics, prediction_row


def main() -> None:
    args = parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_OUT_ROOT.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    prediction_rows = []
    for spec in SELECTED_MODELS:
        print(
            f"Retraining {spec.feature_subset} / {spec.cluster_label} / "
            f"{spec.family} {spec.display_model} with top {args.top_n} SHAP features"
        )
        metrics, prediction = retrain_one(spec, args.top_n)
        metrics_rows.append(metrics)
        prediction_rows.append(prediction)

    metrics_df = pd.DataFrame(metrics_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    metrics_path = OUT_ROOT / "test_metrics.csv"
    predictions_path = OUT_ROOT / "prediction_files.csv"
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Wrote {metrics_path}")
    print(f"Wrote {predictions_path}")


if __name__ == "__main__":
    main()
