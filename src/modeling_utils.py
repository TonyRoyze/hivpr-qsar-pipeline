"""
Shared utilities for the marimo modeling notebooks.

The notebooks under notebooks/model_*.py are both interactive notebooks and
batch scripts. Keeping common IO, preprocessing, metrics, and model definitions
here makes the notebooks easier to read and keeps pipeline behavior consistent.
"""

from __future__ import annotations

import json
import re
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "modeling"
PLOTS_DIR = ROOT / "plots" / "modeling"

TRAIN_FEATURES = DATA_PROCESSED / "features_50_train.csv"
TEST_FEATURES = DATA_PROCESSED / "features_50_test.csv"
CLUSTERED_TRAIN_FEATURES = ROOT / "reports" / "clustering" / "features_50_train_clustered.csv"

TARGET_COL = "label"
METADATA_COLS = {
    "smiles",
    "compound_id",
    "label",
    "split",
    "dataset_split",
    "pIC50",
}

RANDOM_STATE = 42

PHYSICAL_PROPERTY_FEATURES = [
    "NumHeavyAtoms",
    "NumRings",
    "NumAromaticRings",
    "NumAliphRings",
    "RingFusion",
]

CHEMICAL_PROPERTY_FEATURES = [
    "MW",
    "MolRefractivity",
    "TPSA",
]

SURFACE_PROPERTY_FEATURES = [
    "LabuteASA",
    "Kappa1",
    "Kappa2",
    "Kappa3",
]

PROPERTY_CLUSTER_FEATURES = (
    PHYSICAL_PROPERTY_FEATURES
    + CHEMICAL_PROPERTY_FEATURES
    + SURFACE_PROPERTY_FEATURES
)

FEATURE_SUBSETS = {
    "all": None,
    "property_clusters": PROPERTY_CLUSTER_FEATURES,
    "physical_properties": PHYSICAL_PROPERTY_FEATURES,
    "chemical_properties": CHEMICAL_PROPERTY_FEATURES,
    "surface_properties": SURFACE_PROPERTY_FEATURES,
}

FEATURE_SUBSET_ALIASES = {
    "all": "all",
    "full": "all",
    "all_features": "all",
    "property": "property_clusters",
    "properties": "property_clusters",
    "property_clusters": "property_clusters",
    "combined_properties": "property_clusters",
    "feature_clusters": "property_clusters",
    "clusters": "property_clusters",
    "physical": "physical_properties",
    "physical_properties": "physical_properties",
    "chemical": "chemical_properties",
    "chemical_properties": "chemical_properties",
    "surface": "surface_properties",
    "surface_properties": "surface_properties",
}

FEATURE_CLUSTER_SUBSETS = [
    "physical_properties",
    "chemical_properties",
    "surface_properties",
]


@dataclass(frozen=True)
class DatasetBundle:
    train: pd.DataFrame
    test: pd.DataFrame
    feature_cols: list[str]


def ensure_modeling_dirs() -> None:
    for path in [
        MODELS_DIR / "baseline",
        MODELS_DIR / "tuned",
        MODELS_DIR / "ensemble",
        RESULTS_DIR / "predictions",
        PLOTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def normalize_feature_subset(feature_subset: str | None = None) -> str:
    key = (feature_subset or "all").strip().lower().replace("-", "_")
    if key not in FEATURE_SUBSET_ALIASES:
        valid = ", ".join(sorted(FEATURE_SUBSET_ALIASES))
        raise ValueError(f"Unknown feature subset '{feature_subset}'. Valid values: {valid}")
    return FEATURE_SUBSET_ALIASES[key]


def parse_feature_subset_arg(default: str = "all") -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--featuresubset", default=default)
    args, _ = parser.parse_known_args()
    return normalize_feature_subset(args.featuresubset)


def parse_cluster_label_arg() -> str | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--clusterlabel", default=None)
    args, _ = parser.parse_known_args()
    if args.clusterlabel is None:
        return None
    value = str(args.clusterlabel).strip()
    return value or None


def _cluster_path_part(cluster_label: str | None = None) -> Path | None:
    if cluster_label is None:
        return None
    return Path("cluster_labels") / slugify(cluster_label)


def results_dir_for_subset(
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> Path:
    subset = normalize_feature_subset(feature_subset)
    if subset == "all":
        base = RESULTS_DIR
    else:
        base = RESULTS_DIR / "feature_subsets" / subset
    cluster_part = _cluster_path_part(cluster_label)
    return base if cluster_part is None else base / cluster_part


def plots_dir_for_subset(
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> Path:
    subset = normalize_feature_subset(feature_subset)
    if subset == "all":
        base = PLOTS_DIR
    else:
        base = PLOTS_DIR / "feature_subsets" / subset
    cluster_part = _cluster_path_part(cluster_label)
    return base if cluster_part is None else base / cluster_part


def models_dir_for_subset(
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> Path:
    subset = normalize_feature_subset(feature_subset)
    if subset == "all":
        base = MODELS_DIR
    else:
        base = MODELS_DIR / "feature_subsets" / subset
    cluster_part = _cluster_path_part(cluster_label)
    return base if cluster_part is None else base / cluster_part


def ensure_modeling_dirs_for_subset(
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> None:
    subset_models_dir = models_dir_for_subset(feature_subset, cluster_label=cluster_label)
    subset_results_dir = results_dir_for_subset(feature_subset, cluster_label=cluster_label)
    subset_plots_dir = plots_dir_for_subset(feature_subset, cluster_label=cluster_label)
    for path in [
        subset_models_dir / "baseline",
        subset_models_dir / "tuned",
        subset_models_dir / "ensemble",
        subset_results_dir / "predictions",
        subset_plots_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()


def load_feature_tables(
    train_path: Path = TRAIN_FEATURES,
    test_path: Path = TEST_FEATURES,
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> DatasetBundle:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    feature_cols = get_feature_columns(train, feature_subset=feature_subset)
    missing_in_test = [col for col in feature_cols if col not in test.columns]
    if missing_in_test:
        raise ValueError(f"Test table is missing feature columns: {missing_in_test}")
    if cluster_label is not None:
        train, test = attach_cluster_labels(train, test, feature_cols)
        train = train[train["cluster_label"] == cluster_label].reset_index(drop=True)
        test = test[test["cluster_label"] == cluster_label].reset_index(drop=True)
        if train.empty:
            raise ValueError(f"No training rows found for cluster_label={cluster_label!r}")
        if test.empty:
            raise ValueError(f"No test rows assigned to cluster_label={cluster_label!r}")
    return DatasetBundle(train=train, test=test, feature_cols=feature_cols)


def available_cluster_labels(path: Path = CLUSTERED_TRAIN_FEATURES) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing clustered train file: {path}. Run pipeline step 6 first."
        )
    df = pd.read_csv(path, usecols=["cluster_label"])
    return sorted(df["cluster_label"].dropna().astype(str).unique().tolist())


def attach_cluster_labels(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    clustered_path: Path = CLUSTERED_TRAIN_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not clustered_path.exists():
        raise FileNotFoundError(
            f"Missing clustered train file: {clustered_path}. Run pipeline step 6 first."
        )
    clustered = pd.read_csv(clustered_path)
    required = ["compound_id", "cluster", "cluster_label"]
    missing = [col for col in required if col not in clustered.columns]
    if missing:
        raise ValueError(f"Clustered train file is missing columns: {missing}")

    cluster_cols = clustered[required].drop_duplicates("compound_id")
    train_with_clusters = train.merge(cluster_cols, on="compound_id", how="left")
    if train_with_clusters["cluster_label"].isna().any():
        missing_count = int(train_with_clusters["cluster_label"].isna().sum())
        raise ValueError(f"Could not map cluster labels for {missing_count} training rows.")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(train_with_clusters[feature_cols]))
    X_test = scaler.transform(imputer.transform(test[feature_cols]))

    centroid_rows = []
    centroid_labels = []
    centroid_ids = []
    for (cluster_id, label), group in train_with_clusters.groupby(["cluster", "cluster_label"]):
        centroid_rows.append(X_train[group.index.to_numpy()].mean(axis=0))
        centroid_labels.append(str(label))
        centroid_ids.append(int(cluster_id))
    centroids = np.vstack(centroid_rows)
    distances = ((X_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)

    test_with_clusters = test.copy()
    test_with_clusters["cluster"] = [centroid_ids[i] for i in nearest]
    test_with_clusters["cluster_label"] = [centroid_labels[i] for i in nearest]
    return train_with_clusters, test_with_clusters


def get_feature_columns(
    df: pd.DataFrame,
    feature_subset: str | None = None,
) -> list[str]:
    all_feature_cols = [
        col
        for col in df.columns
        if col not in METADATA_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    subset = normalize_feature_subset(feature_subset)
    requested = FEATURE_SUBSETS[subset]
    if requested is None:
        return all_feature_cols

    missing = [col for col in requested if col not in df.columns]
    if missing:
        raise ValueError(f"Feature subset '{subset}' references missing columns: {missing}")
    non_numeric = [col for col in requested if not pd.api.types.is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"Feature subset '{subset}' has non-numeric columns: {non_numeric}")
    return list(requested)


def xy(df: pd.DataFrame, feature_cols: Iterable[str]) -> tuple[pd.DataFrame, pd.Series]:
    return df[list(feature_cols)].copy(), df[TARGET_COL].astype(int).copy()


def positive_weight(y: pd.Series | np.ndarray) -> float:
    values = pd.Series(y).astype(int)
    positives = int(values.sum())
    negatives = int(len(values) - positives)
    if positives == 0:
        return 1.0
    return negatives / positives


def class_weight_dict(y: pd.Series | np.ndarray) -> dict[int, float]:
    weight = positive_weight(y)
    return {0: 1.0, 1: weight}


def preprocessor(scale: bool) -> list[tuple[str, object]]:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return steps


def make_model_registry(y: pd.Series, random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    pos_weight = positive_weight(y)
    registry: dict[str, Pipeline] = {
        "all_decoys": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DummyClassifier(strategy="constant", constant=0),
                ),
            ]
        ),
        "dummy_stratified": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    DummyClassifier(strategy="stratified", random_state=random_state),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            preprocessor(scale=True)
            + [
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2500,
                        random_state=random_state,
                        solver="lbfgs",
                    ),
                )
            ]
        ),
        "random_forest": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=350,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "extra_trees": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=450,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "decision_tree": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=10,
                        min_samples_split=5,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "svm": Pipeline(
            preprocessor(scale=True)
            + [
                (
                    "model",
                    SVC(
                        C=1.0,
                        kernel="linear",
                        class_weight="balanced",
                        cache_size=1024,
                        max_iter=5000,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "adaboost": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    AdaBoostClassifier(
                        n_estimators=100,
                        learning_rate=0.5,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "gradient_boosting": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        learning_rate=0.08,
                        max_depth=3,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.06,
                        l2_regularization=0.01,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "knn": Pipeline(
            preprocessor(scale=True)
            + [
                (
                    "model",
                    KNeighborsClassifier(
                        n_neighbors=15,
                        weights="distance",
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "gaussian_nb": Pipeline(
            preprocessor(scale=True)
            + [
                (
                    "model",
                    GaussianNB(),
                )
            ]
        ),
    }

    try:
        from catboost import CatBoostClassifier

        registry["catboost"] = Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    CatBoostClassifier(
                        iterations=200,
                        depth=6,
                        learning_rate=0.05,
                        auto_class_weights="Balanced",
                        loss_function="Logloss",
                        eval_metric="PRAUC",
                        random_seed=random_state,
                        verbose=False,
                    ),
                )
            ]
        )
    except Exception:
        pass

    try:
        from xgboost import XGBClassifier

        registry["xgboost"] = Pipeline(
            preprocessor(scale=False)
            + [
                (
                    "model",
                    XGBClassifier(
                        n_estimators=450,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        scale_pos_weight=pos_weight,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        )
    except Exception:
        pass

    return registry


def tuning_spaces() -> dict[str, dict[str, list[object]]]:
    return {
        "logistic_regression": {
            "model__C": [0.01, 0.1, 1.0, 10.0],
        },
        "decision_tree": {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
        },
        "random_forest": {
            "model__n_estimators": [100, 300],
            "model__max_depth": [5, 10, None],
            "model__min_samples_leaf": [1, 2, 5],
            "model__max_features": ["sqrt", "log2"],
        },
        "extra_trees": {
            "model__n_estimators": [200, 500],
            "model__max_depth": [10, 20, None],
            "model__min_samples_leaf": [1, 2, 5],
            "model__max_features": ["sqrt", "log2"],
        },
        "svm": {
            "model__C": [0.1, 1.0, 10.0],
            "model__kernel": ["linear", "rbf"],
        },
        "adaboost": {
            "model__n_estimators": [50, 100, 200],
            "model__learning_rate": [0.05, 0.1, 0.5, 1.0],
        },
        "gradient_boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
        "hist_gradient_boosting": {
            "model__max_iter": [100, 250, 400],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 0.01, 0.1],
        },
        "knn": {
            "model__n_neighbors": [5, 15, 31],
            "model__weights": ["uniform", "distance"],
        },
        "gaussian_nb": {
            "model__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7],
        },
        "catboost": {
            "model__iterations": [100, 200],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.05, 0.1],
        },
        "xgboost": {
            "model__n_estimators": [250, 450, 700],
            "model__max_depth": [2, 3, 4, 6],
            "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
            "model__subsample": [0.75, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.85, 1.0],
            "model__min_child_weight": [1, 3, 8],
        },
    }


def cv_splitter(n_splits: int = 3, random_state: int = RANDOM_STATE) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def train_validation_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def predict_scores(model: object, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            return np.asarray(proba)[:, 1]
        except AttributeError:
            pass
    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(X))
        return 1.0 / (1.0 + np.exp(-decision))
    return np.asarray(model.predict(X), dtype=float)


def binary_metrics(
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_score_arr = np.asarray(y_score).astype(float)
    y_pred = (y_score_arr >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    negatives = int(len(y_true_arr) - y_true_arr.sum())

    metrics: dict[str, float | int] = {
        "n": int(len(y_true_arr)),
        "positives": int(y_true_arr.sum()),
        "decoys": negatives,
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y_true_arr, y_score_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred)),
        "brier": float(brier_score_loss(y_true_arr, y_score_arr)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "true_actives": int(tp),
        "false_actives": int(fp),
        "missed_actives": int(fn),
        "true_decoys": int(tn),
        "active_recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "false_active_rate": float(fp / negatives) if negatives else float("nan"),
        "predicted_actives": int(tp + fp),
        "predicted_decoys": int(tn + fn),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_score_arr))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def prediction_frame(
    source_df: pd.DataFrame,
    model_name: str,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    keep = [
        col
        for col in ["compound_id", "smiles", "split", "dataset_split", TARGET_COL]
        if col in source_df.columns
    ]
    out = source_df[keep].copy()
    out["model"] = model_name
    out["score"] = y_score
    out["prediction"] = (out["score"] >= threshold).astype(int)
    return out


def save_model_artifact(
    model: object,
    name: str,
    family: str,
    feature_cols: list[str],
    feature_subset: str | None = None,
    cluster_label: str | None = None,
    metadata: dict[str, object] | None = None,
) -> Path:
    subset = normalize_feature_subset(feature_subset)
    ensure_modeling_dirs_for_subset(subset, cluster_label=cluster_label)
    path = models_dir_for_subset(subset, cluster_label=cluster_label) / family / f"{slugify(name)}.joblib"
    artifact = {
        "name": name,
        "family": family,
        "feature_subset": subset,
        "cluster_label": cluster_label,
        "feature_cols": feature_cols,
        "model": model,
        "metadata": metadata or {},
    }
    joblib.dump(artifact, path)
    return path


def load_model_artifact(path: Path) -> dict[str, object]:
    return joblib.load(path)


def model_artifact_paths(
    families: Iterable[str] = ("baseline", "tuned"),
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> list[Path]:
    subset_models_dir = models_dir_for_subset(feature_subset, cluster_label=cluster_label)
    paths: list[Path] = []
    for family in families:
        paths.extend(sorted((subset_models_dir / family).glob("*.joblib")))
    return paths


def save_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_metrics(path: Path, rows: list[dict[str, object]]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def load_selection_table(
    feature_subset: str | None = None,
    cluster_label: str | None = None,
) -> pd.DataFrame:
    subset = normalize_feature_subset(feature_subset)
    subset_results_dir = results_dir_for_subset(subset, cluster_label=cluster_label)
    candidates: list[pd.DataFrame] = []
    tuned = subset_results_dir / "tuned_model_summary.csv"
    if tuned.exists():
        tuned_df = pd.read_csv(tuned)
        if "cv_average_precision" in tuned_df.columns:
            tuned_df = tuned_df.rename(columns={"cv_average_precision": "selection_score"})
            tuned_df["artifact_family"] = "tuned"
            candidates.append(tuned_df[["model", "artifact_family", "selection_score"]])

    baseline = subset_results_dir / "baseline_validation_metrics.csv"
    if baseline.exists():
        base_df = pd.read_csv(baseline)
        if "average_precision" in base_df.columns:
            base_df = base_df.rename(columns={"average_precision": "selection_score"})
            base_df["artifact_family"] = "baseline"
            candidates.append(base_df[["model", "artifact_family", "selection_score"]])

    if not candidates:
        raise FileNotFoundError(
            "No model selection metrics found. Run training and tuning notebooks first."
        )
    table = pd.concat(candidates, ignore_index=True)
    table = table.sort_values("selection_score", ascending=False)
    return table.drop_duplicates("model", keep="first").reset_index(drop=True)


def select_top_artifacts(
    top_n: int = 3,
    feature_subset: str | None = None,
    cluster_label: str | None = None,
    exclude_models: Iterable[str] = ("all_decoys", "dummy_stratified"),
) -> list[Path]:
    subset = normalize_feature_subset(feature_subset)
    subset_models_dir = models_dir_for_subset(subset, cluster_label=cluster_label)
    excluded = set(exclude_models)
    table = load_selection_table(subset, cluster_label=cluster_label)
    table = table[~table["model"].isin(excluded)].head(top_n)
    paths: list[Path] = []
    for row in table.itertuples(index=False):
        path = subset_models_dir / row.artifact_family / f"{slugify(row.model)}.joblib"
        if path.exists():
            paths.append(path)
    if len(paths) < 2:
        raise ValueError("At least two fitted models are needed for an ensemble.")
    return paths


class WeightedProbabilityBlend(BaseEstimator, ClassifierMixin):
    """Weighted average of fitted classifiers that expose predict_proba."""

    def __init__(self, estimators: list[tuple[str, object]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        weights = np.asarray(self.weights, dtype=float)
        weights = weights / weights.sum()
        positive = np.zeros(len(X), dtype=float)
        for (_, estimator), weight in zip(self.estimators, weights):
            positive += weight * predict_scores(estimator, X)
        positive = np.clip(positive, 0.0, 1.0)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def refit_clones_on_full_train(
    artifact_paths: list[Path],
    X: pd.DataFrame,
    y: pd.Series,
) -> list[tuple[str, object]]:
    fitted: list[tuple[str, object]] = []
    for path in artifact_paths:
        artifact = load_model_artifact(path)
        name = str(artifact["name"])
        estimator = clone(artifact["model"])
        estimator.fit(X, y)
        fitted.append((slugify(name), estimator))
    return fitted
