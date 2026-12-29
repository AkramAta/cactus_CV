"""Child-wise model benchmarking, evaluation metrics, plots, and persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cactus_cv.modeling.splits import make_child_wise_folds


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Construct baseline -> linear -> bagging -> boosting pipelines.

    WHY ``SimpleImputer`` INSIDE the ``Pipeline``?
      Fitting median imputation inside each CV fold guarantees that validation
      children never leak into training statistics!
    """
    return {
        "dummy_majority": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_depth=6,
                max_iter=200,
                learning_rate=0.05,
                min_samples_leaf=15,
                class_weight="balanced",
                random_state=random_state,
            )),
        ]),
    }


def _evaluate_oof(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    labels: list[Any],
) -> dict[str, Any]:
    is_binary = len(labels) == 2
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": [str(lbl) for lbl in labels],
    }
    if is_binary and y_prob is not None:
        try:
            metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob[:, 1])), 4)
        except ValueError:
            metrics["roc_auc"] = None
    return metrics


def plot_confusion_matrix(
    cm: list[list[int]],
    class_names: list[str],
    title: str,
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title, fontsize=11)

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str,
    save_path: Path,
    top_k: int = 12,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(importances)[-top_k:]
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.barh([feature_names[i] for i in order], importances[order], color="#2a7b88")
    ax.set_xlabel("Importance")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def benchmark_and_save(
    X_df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    task_name: str,
    class_display_names: dict[Any, str],
    model_save_path: Path | None,
    figures_dir: Path | None,
    dataset_source: str,
    notes: str = "",
    n_splits: int = 5,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run strict child-wise CV, save plots + best model artifact bundle."""
    feature_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=np.float64)
    labels = sorted(set(y.tolist()))
    label_names = [class_display_names.get(lbl, str(lbl)) for lbl in labels]

    folds = make_child_wise_folds(groups, y, n_splits=n_splits, random_state=random_state)
    models = build_candidate_models(random_state=random_state)

    results: dict[str, Any] = {}
    oof_preds: dict[str, np.ndarray] = {}

    for name, pipe in models.items():
        y_pred = np.empty_like(y)
        y_prob = np.zeros((len(y), len(labels)), dtype=np.float64)
        has_prob = hasattr(pipe, "predict_proba")

        for tr, va in folds:
            est = clone(pipe)
            est.fit(X[tr], y[tr])
            y_pred[va] = est.predict(X[va])
            if has_prob:
                proba = est.predict_proba(X[va])
                cls_order = list(est.named_steps["clf"].classes_)
                for col_i, c in enumerate(cls_order):
                    if c in labels:
                        y_prob[va, labels.index(c)] = proba[:, col_i]

        metrics = _evaluate_oof(y, y_pred, y_prob if has_prob else None, labels)
        results[name] = metrics
        oof_preds[name] = y_pred

    # Select best non-dummy model by out-of-fold Macro F1.
    real_models = [m for m in results if m != "dummy_majority"]
    best_name = max(real_models, key=lambda m: results[m]["macro_f1"])
    best_metrics = results[best_name]

    # Fit final selected pipeline on all available data for deployment artifact.
    final_pipe = clone(models[best_name])
    final_pipe.fit(X, y)

    # Fit a RandomForest solely for interpretable importance chart if best model lacks it.
    rf_for_imp = final_pipe if best_name == "random_forest" else clone(models["random_forest"]).fit(X, y)
    importances = rf_for_imp.named_steps["clf"].feature_importances_
    top_features = [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in np.argsort(importances)[::-1][:10]
    ]

    # Save visual reports when requested.
    if save_artifacts and figures_dir is not None:
        plot_confusion_matrix(
            best_metrics["confusion_matrix"],
            label_names,
            f"{task_name} — {best_name} (child-wise {len(folds)}-fold CV)",
            figures_dir / f"{task_name}_confusion_matrix.png",
        )
        plot_feature_importance(
            feature_names,
            importances,
            f"{task_name} — Top Feature Importances (RF)",
            figures_dir / f"{task_name}_feature_importance.png",
        )

    class_counts = {class_display_names.get(k, str(k)): int(np.sum(y == k)) for k in labels}
    summary = {
        "task_name": task_name,
        "dataset_source": dataset_source,
        "n_samples": int(len(y)),
        "n_unique_children": int(len(set(groups.tolist()))),
        "n_folds": len(folds),
        "n_features": int(len(feature_names)),
        "feature_names": feature_names,
        "class_distribution": class_counts,
        "selected_model": best_name,
        "selected_metrics": best_metrics,
        "all_models": results,
        "top_features_rf": top_features,
        "notes": notes,
    }

    if save_artifacts and model_save_path is not None:
        model_save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": final_pipe,
                "feature_names": feature_names,
                "classes": labels,
                "class_display_names": class_display_names,
                "selected_model": best_name,
                "metrics": best_metrics,
                "dataset_source": dataset_source,
                "notes": notes,
            },
            model_save_path,
        )
    return summary
