import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from backend.utils import log_event
from backend.config import SAVED_MODELS_DIR, MODELS_DIR

def train_and_evaluate_models(df, target_column='defect', problem_type='classification'):
    log_event(f"Initiating ML pipeline for target '{target_column}' ({problem_type})...")

    # Separate X and y
    y = df[target_column]
    X = df.drop(columns=[target_column])

    # Train test split (80% Train, 20% Test, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if problem_type == 'classification' else None
    )

    train_samples = len(X_train)
    test_samples = len(X_test)
    log_event(f"Train/Test split completed. Train: {train_samples} samples, Test: {test_samples} samples")

    models = {}
    if problem_type == 'classification':
        models["Random Forest"] = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        if HAS_XGB:
            models["XGBoost"] = xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', use_label_encoder=False)
        else:
            models["XGBoost (GradientBoosting)"] = GradientBoostingClassifier(n_estimators=40, subsample=0.7, random_state=42)
        models["SVM"] = SVC(max_iter=1000, random_state=42)
    else:
        models["Random Forest"] = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        if HAS_XGB:
            models["XGBoost"] = xgb.XGBRegressor(n_estimators=100, random_state=42)
        else:
            models["XGBoost (GradientBoosting)"] = GradientBoostingRegressor(n_estimators=40, subsample=0.7, random_state=42)
        models["Linear Regression"] = LinearRegression()

    results = []
    best_model_name = None
    best_model_obj = None
    best_score = -1.0 if problem_type == 'classification' else -float('inf')

    fitted_models = {}

    for name, model in models.items():
        log_event(f"Training model: {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fitted_models[name] = model

        metrics = {"model": name}

        if problem_type == 'classification':
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_proba = model.decision_function(X_test)
            else:
                y_proba = None
            
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            roc_auc = float(roc_auc_score(y_test, y_proba)) if y_proba is not None else 0.5
            cm = confusion_matrix(y_test, y_pred).tolist()

            metrics.update({
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1_score": round(f1 * 100, 2),
                "roc_auc": round(roc_auc, 4),
                "confusion_matrix": cm
            })

            # Score criterion for best model selection is F1 / Accuracy
            current_score = f1
        else:
            mae = float(mean_absolute_error(y_test, y_pred))
            mse = float(mean_squared_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, y_pred))

            metrics.update({
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2_score": round(r2, 4)
            })

            current_score = r2

        if current_score > best_score:
            best_score = current_score
            best_model_name = name
            best_model_obj = model

        results.append(metrics)

    # Save the best model using joblib
    best_model_path = SAVED_MODELS_DIR / "best_model.joblib"
    metadata_path = SAVED_MODELS_DIR / "best_model_metadata.joblib"

    metadata = {
        "best_model_name": best_model_name,
        "problem_type": problem_type,
        "feature_names": list(X.columns),
        "target_column": target_column,
        "train_samples": train_samples,
        "test_samples": test_samples
    }

    joblib.dump(best_model_obj, best_model_path)
    joblib.dump(metadata, metadata_path)
    log_event(f"Best model selected: '{best_model_name}' (Score: {best_score:.4f}). Saved to {best_model_path}")

    return {
        "results": results,
        "best_model": best_model_name,
        "problem_type": problem_type,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "feature_names": list(X.columns),
        "fitted_models": fitted_models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }
