import pandas as pd
from backend.preprocessing import PreprocessingPipeline
from backend.ml_pipeline import train_and_evaluate_models
from backend.tuning import tune_hyperparameters
from backend.utils import log_event
from backend.db import db_manager

def run_all_experiments(raw_df, target_column='defect'):
    log_event("Starting 5-stage experiment pipeline execution...")
    experiments = []

    # Sample for fast execution if dataset is very large
    if len(raw_df) > 10000:
        df_sample = raw_df.sample(n=10000, random_state=42).reset_index(drop=True)
    else:
        df_sample = raw_df.copy()

    # Detect problem type
    target_series = df_sample[target_column].dropna()
    problem_type = "classification" if (not pd.api.types.is_numeric_dtype(target_series) or target_series.nunique() <= 20) else "regression"

    # --- Experiment 1: Raw Dataset ---
    log_event("Running Experiment 1: Raw Dataset...")
    df_exp1 = df_sample.dropna().copy()
    cat_cols = df_exp1.select_dtypes(include=['object']).columns
    for c in cat_cols:
        if c != target_column:
            df_exp1[c] = pd.factorize(df_exp1[c])[0]
    res1 = train_and_evaluate_models(df_exp1, target_column=target_column, problem_type=problem_type)
    exp1_data = {
        "experiment_id": "Exp-1",
        "name": "Raw Dataset",
        "description": "Baseline model trained on uncleaned, unscaled dataset",
        "metrics": res1["results"],
        "best_model": res1["best_model"]
    }
    experiments.append(exp1_data)
    db_manager.save_experiment(exp1_data)

    # --- Experiment 2: Preprocessed Dataset ---
    log_event("Running Experiment 2: Preprocessed Dataset (Imputed & Outliers Handled)...")
    pipe2 = PreprocessingPipeline(target_column=target_column, scaling_type=None, k_features=None)
    df_exp2, _, _ = pipe2.fit_transform(df_sample)
    res2 = train_and_evaluate_models(df_exp2, target_column=target_column, problem_type=problem_type)
    exp2_data = {
        "experiment_id": "Exp-2",
        "name": "Preprocessed Dataset",
        "description": "Duplicates removed, missing values imputed, outliers filtered",
        "metrics": res2["results"],
        "best_model": res2["best_model"]
    }
    experiments.append(exp2_data)
    db_manager.save_experiment(exp2_data)

    # --- Experiment 3: Scaled Dataset ---
    log_event("Running Experiment 3: Scaled Dataset (StandardScaler)...")
    pipe3 = PreprocessingPipeline(target_column=target_column, scaling_type='standard', k_features=None)
    df_exp3, _, _ = pipe3.fit_transform(df_sample)
    res3 = train_and_evaluate_models(df_exp3, target_column=target_column, problem_type=problem_type)
    exp3_data = {
        "experiment_id": "Exp-3",
        "name": "Scaled Dataset",
        "description": "Feature values scaled using StandardScaler",
        "metrics": res3["results"],
        "best_model": res3["best_model"]
    }
    experiments.append(exp3_data)
    db_manager.save_experiment(exp3_data)

    # --- Experiment 4: Feature Selected Dataset ---
    log_event("Running Experiment 4: Feature Selected Dataset...")
    k_sel = max(5, int((df_sample.shape[1] - 1) * 0.6))
    pipe4 = PreprocessingPipeline(target_column=target_column, scaling_type='standard', k_features=k_sel)
    df_exp4, _, _ = pipe4.fit_transform(df_sample)
    res4 = train_and_evaluate_models(df_exp4, target_column=target_column, problem_type=problem_type)
    exp4_data = {
        "experiment_id": "Exp-4",
        "name": "Feature Selected Dataset",
        "description": f"Top {k_sel} features selected via SelectKBest correlation score",
        "metrics": res4["results"],
        "best_model": res4["best_model"]
    }
    experiments.append(exp4_data)
    db_manager.save_experiment(exp4_data)

    # --- Experiment 5: Hyperparameter Tuned Model ---
    log_event("Running Experiment 5: Hyperparameter Tuned Model...")
    best_model_name = res3["best_model"]
    X_tr = res3["X_train"]
    y_tr = res3["y_train"]
    X_te = res3["X_test"]
    y_te = res3["y_test"]

    tune_res, tuned_model_obj = tune_hyperparameters(X_tr, y_tr, X_te, y_te, model_name=best_model_name, problem_type=problem_type)
    exp5_data = {
        "experiment_id": "Exp-5",
        "name": "Hyperparameter Tuned Model",
        "description": f"GridSearchCV hyperparameter tuning on top model ({best_model_name})",
        "metrics": [{
            "model": f"{best_model_name} (Tuned)",
            "accuracy": tune_res.get("tuned_test_score", 0),
            "precision": tune_res.get("tuned_test_score", 0),
            "recall": tune_res.get("tuned_test_score", 0),
            "f1_score": tune_res.get("tuned_test_score", 0),
            "r2_score": tune_res.get("tuned_test_score", 0),
            "improvement": tune_res.get("accuracy_improvement_pct", 0)
        }],
        "best_model": f"{best_model_name} (Tuned)",
        "tuning_details": tune_res
    }
    experiments.append(exp5_data)
    db_manager.save_experiment(exp5_data)

    log_event("All 5 experiments completed successfully!")
    return experiments
