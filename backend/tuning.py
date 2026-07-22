from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from backend.utils import log_event

def tune_hyperparameters(X_train, y_train, X_test, y_test, model_name="Random Forest", problem_type="classification"):
    log_event(f"Performing hyperparameter tuning on '{model_name}'...")

    if len(X_train) > 5000:
        import pandas as pd
        sample_idx = X_train.sample(n=5000, random_state=42).index
        X_tr_fit = X_train.loc[sample_idx]
        y_tr_fit = y_train.loc[sample_idx]
    else:
        X_tr_fit = X_train
        y_tr_fit = y_train

    if problem_type == "classification":
        if model_name == "Random Forest":
            base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
            param_grid = {
                'n_estimators': [50, 100, 150],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
        elif "XGBoost" in model_name:
            if HAS_XGB:
                base_model = xgb.XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False)
                param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6],
                    'learning_rate': [0.05, 0.1]
                }
            else:
                base_model = GradientBoostingClassifier(random_state=42)
                param_grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6],
                    'learning_rate': [0.05, 0.1]
                }
        else: # SVM
            base_model = SVC(probability=True, random_state=42)
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear']
            }
        scoring = 'accuracy'
    else:
        if model_name == "Random Forest":
            base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [None, 10]
            }
        elif model_name == "XGBoost":
            base_model = xgb.XGBRegressor(random_state=42)
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [3, 6],
                'learning_rate': [0.05, 0.1]
            }
        else:
            return {"error": "Tuning not applicable"}
        scoring = 'r2'

    # Baseline evaluation before tuning
    base_model.fit(X_tr_fit, y_tr_fit)
    baseline_score = float(base_model.score(X_test, y_test))

    # Grid Search
    grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring=scoring, n_jobs=-1)
    grid_search.fit(X_tr_fit, y_tr_fit)

    best_model = grid_search.best_estimator_
    tuned_score = float(best_model.score(X_test, y_test))

    improvement = round((tuned_score - baseline_score) * 100, 2)

    result = {
        "model_name": model_name,
        "best_params": grid_search.best_params_,
        "best_cv_score": round(float(grid_search.best_score_), 4),
        "baseline_test_score": round(baseline_score * 100 if problem_type == "classification" else baseline_score, 2),
        "tuned_test_score": round(tuned_score * 100 if problem_type == "classification" else tuned_score, 2),
        "accuracy_improvement_pct": improvement
    }

    log_event(f"Tuning finished for {model_name}. Improvement: {improvement}%")
    return result, best_model
