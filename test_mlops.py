import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.dataset_manager import load_dataset, analyze_dataset
from backend.preprocessing import PreprocessingPipeline
from backend.ml_pipeline import train_and_evaluate_models
from backend.tuning import tune_hyperparameters
from backend.experiments import run_all_experiments
from backend.report_generator import generate_pdf_report, export_summary_csv
from backend.config import DEFAULT_DATASET_PATH

def test_pipeline():
    print("==================================================")
    print("TESTING AI-POWERED MLOPS PLATFORM BACKEND PIPELINE")
    print("==================================================")

    # 1. Dataset Loading & Summary
    print("\n[1] Testing Dataset Loading...")
    df, path = load_dataset(DEFAULT_DATASET_PATH)
    assert df is not None and not df.empty, "Dataset load failed!"
    print(f"[OK] Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns.")

    summary = analyze_dataset(df)
    assert summary["target_column"] == "defect", f"Target column mismatch: {summary['target_column']}"
    print(f"[OK] Dataset Analyzed: Target='{summary['target_column']}', Problem='{summary['problem_type']}'.")

    # 2. Preprocessing
    print("\n[2] Testing Preprocessing Pipeline...")
    pipeline = PreprocessingPipeline(target_column="defect", scaling_type="standard", outlier_method="iqr")
    df_proc, before, after = pipeline.fit_transform(df)
    assert not df_proc.empty, "Preprocessing output empty!"
    print(f"[OK] Preprocessing Complete: {before['num_rows']} rows -> {after['num_rows']} rows.")

    # 3. Model Training & Train/Test Split
    print("\n[3] Testing ML Training Pipeline (Random Forest, XGBoost, SVM)...")
    res = train_and_evaluate_models(df_proc, target_column="defect", problem_type="classification")
    assert len(res["results"]) == 3, f"Expected 3 model results, got {len(res['results'])}"
    assert res["train_samples"] + res["test_samples"] == len(df_proc), "Train-test split count mismatch!"
    print(f"[OK] Training Complete! Best Model Selected: '{res['best_model']}'")
    for m in res["results"]:
        print(f"   - {m['model']}: Accuracy = {m['accuracy']}%, F1 = {m['f1_score']}%, ROC-AUC = {m['roc_auc']}")

    # 4. Hyperparameter Tuning
    print("\n[4] Testing Hyperparameter Tuning...")
    tune_res, tuned_model = tune_hyperparameters(
        res["X_train"], res["y_train"], res["X_test"], res["y_test"],
        model_name="Random Forest", problem_type="classification"
    )
    print(f"[OK] Tuning Complete for Random Forest. Tuned Accuracy = {tune_res['tuned_test_score']}%. Improvement = {tune_res['accuracy_improvement_pct']}%.")

    # 5. 5-Stage Experiments
    print("\n[5] Testing 5-Stage Experiments Execution...")
    exps = run_all_experiments(df, target_column="defect")
    assert len(exps) == 5, f"Expected 5 experiments, got {len(exps)}"
    print("[OK] All 5 Experiments Completed Successfully:")
    for e in exps:
        print(f"   - {e['experiment_id']} ({e['name']}): Best Model = '{e['best_model']}'")

    # 6. Report Generation
    print("\n[6] Testing PDF & CSV Report Generation...")
    pdf_path = generate_pdf_report(summary, res["results"], exps, res["best_model"])
    csv_path = export_summary_csv(res["results"], exps)
    assert Path(pdf_path).exists(), "PDF report not created!"
    assert Path(csv_path).exists(), "CSV report not created!"
    print(f"[OK] PDF Report generated: {pdf_path}")
    print(f"[OK] CSV Report generated: {csv_path}")

    print("\n==================================================")
    print("ALL MLOPS PIPELINE TESTS PASSED CLEANLY!")
    print("==================================================")

if __name__ == "__main__":
    test_pipeline()
