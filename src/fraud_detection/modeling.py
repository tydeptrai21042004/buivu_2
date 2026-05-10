from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def make_models(random_state: int = 42, run_xgboost: bool = True, y_train=None) -> dict[str, object]:
    models: dict[str, object] = {}
    models["LogisticRegression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=random_state)),
    ])

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", LinearSVC(class_weight="balanced", max_iter=5000, random_state=random_state)),
    ])
    try:
        models["LinearSVM_Calibrated"] = CalibratedClassifierCV(estimator=svm_pipeline, method="sigmoid", cv=3)
    except TypeError:  # older sklearn
        models["LinearSVM_Calibrated"] = CalibratedClassifierCV(base_estimator=svm_pipeline, method="sigmoid", cv=3)

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )

    if run_xgboost:
        try:
            from xgboost import XGBClassifier

            if y_train is not None:
                num_neg = int((y_train == 0).sum())
                num_pos = int((y_train == 1).sum())
                scale_pos_weight = num_neg / max(num_pos, 1)
            else:
                scale_pos_weight = 1.0
            models["XGBoost"] = XGBClassifier(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=3,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
                n_jobs=-1,
            )
        except Exception:  # pragma: no cover - optional dependency
            pass
    return models


def get_prediction_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    return model.predict(X).astype(float)


def evaluate_model(model, X, y_true, threshold: float = 0.5) -> dict[str, object]:
    y_score = get_prediction_scores(model, X)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
        "y_score": y_score,
        "y_pred": y_pred,
    }


def run_cross_validation(models: dict[str, object], X, y, n_splits: int = 5, random_state: int = 42) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    rows = []
    for model_name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
        row = {"model": model_name}
        for metric in scoring:
            row[f"{metric}_mean"] = scores[f"test_{metric}"].mean()
            row[f"{metric}_std"] = scores[f"test_{metric}"].std()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("f1_mean", ascending=False).reset_index(drop=True)


def train_holdout(models: dict[str, object], X, y, test_size: float = 0.2, random_state: int = 42):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    rows = []
    trained = {}
    details = {}
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        trained[model_name] = model
        result = evaluate_model(model, X_test, y_test)
        details[model_name] = result
        rows.append({
            "model": model_name,
            "accuracy": result["accuracy"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "roc_auc": result["roc_auc"],
            "pr_auc": result["pr_auc"],
        })
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True), trained, details, (X_train, X_test, y_train, y_test)


def save_model(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
