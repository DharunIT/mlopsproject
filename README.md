# AI-Powered Self-Managing Software Operations Platform (MLOps Platform)

An end-to-end, self-managing machine learning operations web application built for software defect prediction, dataset preprocessing, multi-model evaluation, hyperparameter tuning, 5-stage experiment tracking, diagnostic visualization, prediction inference, and automated executive PDF/CSV reporting.

---

## Key Features

1. **Automated Dataset Ingestion & EDA**:
   - Supports CSV upload and auto-loads `software_defect_prediction_dataset.csv` (60,000+ rows).
   - Generates summary statistics: row/column count, feature names, target column detection (`defect`), missing value analysis, and duplicate detection.

2. **Full Preprocessing Pipeline**:
   - Imputation: Mean/Median for numerical, Mode for categorical.
   - Outlier filtering: IQR and Z-Score methods.
   - Categorical Encoding: Label Encoding & One-Hot Encoding.
   - Scaling: `StandardScaler` and `MinMaxScaler`.
   - Feature Selection: `SelectKBest` correlation score and feature importances.
   - Generates before-and-after preprocessing summary statistics.

3. **Machine Learning Pipeline (80/20 Split)**:
   - Evaluates **Random Forest Classifier**, **XGBoost Classifier**, and **Support Vector Machines (SVM)**.
   - Split ratio: `train_test_split(test_size=0.2, random_state=42)`.
   - Classification Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix.
   - Best model automatically selected and serialized using `joblib.dump()`.

4. **Hyperparameter Tuning**:
   - Runs `GridSearchCV` & `RandomizedSearchCV` on classifiers.
   - Reports best parameters, tuned scores, and accuracy improvement percentage.

5. **5-Stage Automated Experiment Matrix**:
   - Exp 1: Raw Dataset
   - Exp 2: Preprocessed Dataset
   - Exp 3: Scaled Dataset
   - Exp 4: Feature Selected Dataset
   - Exp 5: Hyperparameter Tuned Model

6. **Interactive Visual Diagnostic Charts**:
   - Metric Comparison Bar Chart
   - Confusion Matrix Heatmap
   - ROC Curve
   - Feature Importance Graph
   - Correlation Heatmap
   - Missing Value Graph
   - Target Dataset Distribution
   - Learning Curve

7. **Real-Time Prediction Engine**:
   - Interactive feature input form or batch CSV upload.
   - Calculates prediction outcome and confidence scores.
   - Exports predictions to CSV.

8. **Automated PDF & CSV Reports**:
   - Downloads styled PDF performance report compiled via ReportLab.
   - Exports experiment matrix summary to CSV.

---

## Directory Structure

```
mlops/
├── backend/
│   ├── app.py                # Main Flask REST API server
│   ├── config.py             # System paths and configuration
│   ├── dataset_manager.py    # CSV loading, target detection, summary stats
│   ├── preprocessing.py      # Imputation, IQR/Z-score outliers, scaling, feature selection
│   ├── ml_pipeline.py        # Random Forest, XGBoost, SVM model training & metrics
│   ├── tuning.py             # GridSearchCV hyperparameter tuning
│   ├── experiments.py        # 5-stage experiment pipeline runner
│   ├── visualization.py      # Plotly/Seaborn dark-mode plot generator
│   ├── report_generator.py   # ReportLab PDF & CSV report compiler
│   ├── db.py                 # PyMongo client with local JSON store fallback
│   └── utils.py              # In-memory logging buffer & helper utilities
├── frontend/
│   ├── index.html            # Main Single-Page Application HTML wrapper
│   ├── css/
│   │   └── styles.css        # Glassmorphism dark mode UI styling
│   ├── js/
│   │   └── app.js            # SPA controller, real-time log polling, API integration
│   └── src/                  # React component architecture
│       ├── App.jsx
│       └── components/
│           ├── DatasetUpload.jsx
│           ├── PreprocessingSummary.jsx
│           ├── ModelComparison.jsx
│           ├── ExperimentMatrix.jsx
│           ├── VisualizationGallery.jsx
│           ├── PredictionPanel.jsx
│           └── ReportDownload.jsx
├── models/
├── datasets/                 # Stores software_defect_prediction_dataset.csv
├── uploads/                  # Uploaded datasets & prediction exports
├── saved_models/             # Joblib model binaries
├── experiments/              # Local DB JSON store & experiment logs
├── reports/                  # Generated PDF & CSV reports
├── graphs/                   # Exported chart PNGs
├── requirements.txt
├── .env.example
└── README.md
```

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- Pip package manager

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Platform
```bash
python backend/app.py
```

Open your browser and navigate to:
```
http://localhost:5000
```
