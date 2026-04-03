"""
model_training.py
-----------------
Trains, evaluates, and persists multiple ML models for churn prediction.
Selects the best model automatically based on ROC-AUC score.

XGBoost is used when available; falls back to GradientBoostingClassifier
if xgboost is not installed.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report,
)
import warnings
warnings.filterwarnings("ignore")

# -- Optional XGBoost --
try:
    from xgboost import XGBClassifier
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False

MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)


# -- Model factory --

def get_models() -> dict:
    """
    Return a dictionary of model name -> estimator instance.
    Uses XGBoost when installed; falls back to GradientBoostingClassifier.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42,
            class_weight="balanced", n_jobs=-1,
        ),
    }
    if _HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            eval_metric="logloss", verbosity=0,
        )
    else:
        models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42,
        )
    return models


# -- Evaluation helper --

def evaluate_model(model, X_test, y_test) -> dict:
    """Compute all classification metrics for a fitted model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    return {
        "accuracy":         round(accuracy_score(y_test, y_pred), 4),
        "precision":        round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":           round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":               round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":          round(roc_auc_score(y_test, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "fpr":              fpr,
        "tpr":              tpr,
        "thresholds":       thresholds,
        "y_pred":           y_pred,
        "y_proba":          y_proba,
        "report":           classification_report(y_test, y_pred, output_dict=True),
    }


# -- Cross-validation --

def cross_validate_model(model, X, y, cv: int = 5) -> dict:
    """Run stratified k-fold CV and return mean +/- std for key metrics."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scoring_keys = {
        "accuracy": "accuracy", "f1": "f1",
        "roc_auc": "roc_auc", "precision": "precision", "recall": "recall",
    }
    results = {}
    for label, scorer in scoring_keys.items():
        scores = cross_val_score(model, X, y, cv=skf, scoring=scorer, n_jobs=-1)
        results[label] = {"mean": round(scores.mean(), 4), "std": round(scores.std(), 4)}
    return results


# -- Feature importance --

def get_feature_importance(model, feature_cols: list) -> pd.DataFrame:
    """Extract feature importance from tree-based / linear models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    return (
        pd.DataFrame({"feature": feature_cols, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# -- Master training routine --

def train_and_evaluate(X, y, test_size: float = 0.2) -> dict:
    """
    Split data, train all models, evaluate, and select the best one.
    Returns a dict with best_model_name, best_model, results, scaler, etc.
    """
    from data_preprocessing import scale_features  # avoid circular at module level

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    models  = get_models()
    results = {}

    for name, model in models.items():
        model.fit(X_train_sc, y_train)
        metrics = evaluate_model(model, X_test_sc, y_test)
        results[name] = {"model": model, **metrics}

    best_name  = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = results[best_name]["model"]

    fi_df = get_feature_importance(best_model, list(X.columns))
    save_model(best_model, scaler, list(X.columns))

    return {
        "best_model_name":    best_name,
        "best_model":         best_model,
        "results":            results,
        "X_train":            X_train_sc,
        "X_test":             X_test_sc,
        "y_train":            y_train,
        "y_test":             y_test,
        "feature_cols":       list(X.columns),
        "feature_importance": fi_df,
        "scaler":             scaler,
    }


# -- Persistence --

def save_model(model, scaler, feature_cols: list, path: str = MODEL_DIR) -> None:
    """Persist the best model, scaler, and feature column list via joblib."""
    joblib.dump(model,        os.path.join(path, "best_model.pkl"))
    joblib.dump(scaler,       os.path.join(path, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(path, "feature_cols.pkl"))


def load_model(path: str = MODEL_DIR) -> tuple:
    """Load persisted model artefacts. Returns (None,None,None) if missing."""
    try:
        model        = joblib.load(os.path.join(path, "best_model.pkl"))
        scaler       = joblib.load(os.path.join(path, "scaler.pkl"))
        feature_cols = joblib.load(os.path.join(path, "feature_cols.pkl"))
        return model, scaler, feature_cols
    except FileNotFoundError:
        return None, None, None


# -- Metrics summary table --

def build_comparison_table(results: dict) -> pd.DataFrame:
    """Convert results dict into a tidy comparison DataFrame."""
    rows = []
    for name, r in results.items():
        rows.append({
            "Model":     name,
            "Accuracy":  r["accuracy"],
            "Precision": r["precision"],
            "Recall":    r["recall"],
            "F1 Score":  r["f1"],
            "ROC-AUC":   r["roc_auc"],
        })
    return pd.DataFrame(rows).set_index("Model")
