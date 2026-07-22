import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

from backend.config import (
    BASE_DIR, DATASETS_DIR, UPLOADS_DIR, SAVED_MODELS_DIR, REPORTS_DIR, GRAPHS_DIR, DEFAULT_DATASET_PATH
)
from backend.dataset_manager import load_dataset, analyze_dataset
from backend.preprocessing import PreprocessingPipeline
from backend.ml_pipeline import train_and_evaluate_models
from backend.tuning import tune_hyperparameters
from backend.experiments import run_all_experiments
from backend.visualization import (
    generate_metric_comparison_chart, generate_confusion_matrix_heatmap,
    generate_roc_curve, generate_feature_importance_chart,
    generate_correlation_heatmap, generate_missing_value_graph,
    generate_dataset_distribution, generate_learning_curve
)
from backend.report_generator import generate_pdf_report, export_summary_csv
from backend.utils import log_event, get_logs, clear_logs
from backend.db import db_manager

frontend_folder = BASE_DIR / "frontend"
app = Flask(__name__, static_folder=str(frontend_folder), static_url_path="")
CORS(app)

# Application Global State
state = {
    "df_raw": None,
    "df_proc": None,
    "dataset_summary": None,
    "preprocessing_summary": None,
    "pipeline": None,
    "ml_results": None,
    "experiments": [],
    "graphs": {},
    "best_model_name": None,
    "fitted_models": {}
}

def _initialize_default_dataset():
    if DEFAULT_DATASET_PATH.exists():
        df, path = load_dataset(DEFAULT_DATASET_PATH)
        state["df_raw"] = df
        state["dataset_summary"] = analyze_dataset(df)
        log_event(f"Default dataset auto-loaded successfully ({df.shape[0]} rows, {df.shape[1]} cols).")

_initialize_default_dataset()

@app.route("/")
def index():
    return send_file(frontend_folder / "index.html")

@app.route("/api/logs", methods=["GET"])
def get_system_logs():
    return jsonify({"logs": get_logs()})

@app.route("/api/dataset/info", methods=["GET"])
def get_dataset_info():
    if state["df_raw"] is None:
        _initialize_default_dataset()
    return jsonify(state["dataset_summary"])

@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    save_path = UPLOADS_DIR / file.filename
    file.save(save_path)
    log_event(f"Uploaded custom dataset saved to: {save_path}")

    df, path = load_dataset(save_path)
    state["df_raw"] = df
    target_col = request.form.get("target_column")
    state["dataset_summary"] = analyze_dataset(df, target_column=target_col)
    return jsonify({"message": "Dataset uploaded and analyzed successfully", "summary": state["dataset_summary"]})

@app.route("/api/preprocess", methods=["POST"])
def preprocess_dataset():
    if state["df_raw"] is None:
        return jsonify({"error": "No dataset loaded"}), 400

    data = request.json or {}
    target_col = data.get("target_column", state["dataset_summary"].get("target_column", "defect"))
    scaling = data.get("scaling", "standard")
    outliers = data.get("outliers", "iqr")
    k_features = data.get("k_features", None)

    pipeline = PreprocessingPipeline(
        target_column=target_col,
        scaling_type=scaling,
        outlier_method=outliers,
        k_features=k_features
    )

    df_proc, before, after = pipeline.fit_transform(state["df_raw"])
    state["df_proc"] = df_proc
    state["pipeline"] = pipeline
    state["preprocessing_summary"] = {"before": before, "after": after}

    return jsonify({
        "message": "Preprocessing completed successfully",
        "before": before,
        "after": after
    })

@app.route("/api/train", methods=["POST"])
def train_models():
    if state["df_proc"] is None:
        if state["df_raw"] is not None:
            # Auto run default preprocessing
            pipeline = PreprocessingPipeline(target_column=state["dataset_summary"]["target_column"])
            df_proc, before, after = pipeline.fit_transform(state["df_raw"])
            state["df_proc"] = df_proc
            state["pipeline"] = pipeline
            state["preprocessing_summary"] = {"before": before, "after": after}
        else:
            return jsonify({"error": "No dataset available for training"}), 400

    target_col = state["dataset_summary"]["target_column"]
    problem_type = state["dataset_summary"]["problem_type"]

    ml_res = train_and_evaluate_models(state["df_proc"], target_column=target_col, problem_type=problem_type)
    state["ml_results"] = ml_res
    state["best_model_name"] = ml_res["best_model"]
    state["fitted_models"] = ml_res["fitted_models"]

    # Generate primary visualization charts
    graphs = {}
    graphs["metric_comparison"] = generate_metric_comparison_chart(ml_res["results"], problem_type)
    
    top_model = ml_res["fitted_models"][ml_res["best_model"]]
    if problem_type == "classification" and "confusion_matrix" in ml_res["results"][0]:
        best_cm = next(r["confusion_matrix"] for r in ml_res["results"] if r["model"] == ml_res["best_model"])
        graphs["confusion_matrix"] = generate_confusion_matrix_heatmap(best_cm, ml_res["best_model"])
        graphs["roc_curve"] = generate_roc_curve(top_model, ml_res["X_test"], ml_res["y_test"], ml_res["best_model"])

    feature_names = ml_res["feature_names"]
    graphs["feature_importance"] = generate_feature_importance_chart(top_model, feature_names)
    graphs["correlation_heatmap"] = generate_correlation_heatmap(state["df_proc"])
    graphs["missing_values"] = generate_missing_value_graph(state["df_raw"])
    graphs["target_distribution"] = generate_dataset_distribution(state["df_raw"], target_col)
    graphs["learning_curve"] = generate_learning_curve(top_model, ml_res["X_train"], ml_res["y_train"], ml_res["best_model"])

    state["graphs"] = graphs

    return jsonify({
        "results": ml_res["results"],
        "best_model": ml_res["best_model"],
        "train_samples": ml_res["train_samples"],
        "test_samples": ml_res["test_samples"],
        "problem_type": problem_type,
        "graphs": graphs
    })

@app.route("/api/tune", methods=["POST"])
def tune_model():
    if not state.get("ml_results"):
        return jsonify({"error": "Train models first before tuning"}), 400

    data = request.json or {}
    model_name = data.get("model", state["best_model_name"])
    
    res = state["ml_results"]
    tune_res, tuned_model = tune_hyperparameters(
        res["X_train"], res["y_train"], res["X_test"], res["y_test"],
        model_name=model_name, problem_type=res["problem_type"]
    )

    state["fitted_models"][f"{model_name} (Tuned)"] = tuned_model
    return jsonify(tune_res)

@app.route("/api/experiments", methods=["POST", "GET"])
def handle_experiments():
    if request.method == "POST":
        if state["df_raw"] is None:
            return jsonify({"error": "No dataset loaded"}), 400
        target_col = state["dataset_summary"]["target_column"]
        exps = run_all_experiments(state["df_raw"], target_column=target_col)
        state["experiments"] = exps
        return jsonify({"experiments": exps})
    else:
        return jsonify({"experiments": state["experiments"] or db_manager.get_experiments()})

@app.route("/api/predict", methods=["POST"])
def predict():
    best_model_path = SAVED_MODELS_DIR / "best_model.joblib"
    if not best_model_path.exists():
        return jsonify({"error": "No trained model found. Please run training first."}), 400

    model = joblib.load(best_model_path)
    metadata = joblib.load(SAVED_MODELS_DIR / "best_model_metadata.joblib")

    if 'file' in request.files:
        file = request.files['file']
        df_new = pd.read_csv(file)
    else:
        input_data = request.json.get("inputs", {})
        df_new = pd.DataFrame([input_data])

    if state["pipeline"] is not None:
        X_trans = state["pipeline"].transform(df_new)
    else:
        X_trans = df_new

    preds = model.predict(X_trans)
    confidences = []
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X_trans)
        confidences = [float(np.max(p)) for p in probas]

    results = []
    for i, p in enumerate(preds):
        rec = df_new.iloc[i].to_dict()
        rec["prediction"] = int(p) if metadata["problem_type"] == "classification" else float(p)
        if confidences:
            rec["confidence_score"] = round(confidences[i] * 100, 2)
        results.append(rec)

    # Save predictions export CSV
    df_res = pd.DataFrame(results)
    export_path = UPLOADS_DIR / "predictions_export.csv"
    df_res.to_csv(export_path, index=False)

    return jsonify({
        "predictions": results,
        "best_model": metadata["best_model_name"],
        "export_csv": "/api/predict/download"
    })

@app.route("/api/predict/download", methods=["GET"])
def download_predictions():
    export_path = UPLOADS_DIR / "predictions_export.csv"
    if export_path.exists():
        return send_file(export_path, as_attachment=True, download_name="predictions.csv")
    return jsonify({"error": "File not found"}), 404

@app.route("/api/reports/download/<format_type>", methods=["GET"])
def download_report(format_type):
    if not state.get("ml_results"):
        return jsonify({"error": "No training completed yet"}), 400

    if format_type == "pdf":
        pdf_path = generate_pdf_report(
            state["dataset_summary"], state["ml_results"]["results"],
            state["experiments"], state["best_model_name"]
        )
        return send_file(pdf_path, as_attachment=True, download_name="MLOps_Performance_Report.pdf")
    else:
        csv_path = export_summary_csv(state["ml_results"]["results"], state["experiments"])
        return send_file(csv_path, as_attachment=True, download_name="MLOps_Experiment_Comparison.csv")

@app.route("/api/models/download", methods=["GET"])
def download_model():
    best_model_path = SAVED_MODELS_DIR / "best_model.joblib"
    if best_model_path.exists():
        return send_file(best_model_path, as_attachment=True, download_name="best_model.joblib")
    return jsonify({"error": "No saved model found"}), 404

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
