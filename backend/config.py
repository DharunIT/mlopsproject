import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS_DIR = BASE_DIR / "datasets"
UPLOADS_DIR = BASE_DIR / "uploads"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
REPORTS_DIR = BASE_DIR / "reports"
GRAPHS_DIR = BASE_DIR / "graphs"
MODELS_DIR = BASE_DIR / "models"

# Create directories if they do not exist
for folder in [DATASETS_DIR, UPLOADS_DIR, SAVED_MODELS_DIR, EXPERIMENTS_DIR, REPORTS_DIR, GRAPHS_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Default dataset path
DEFAULT_DATASET_NAME = "software_defect_prediction_dataset.csv"
DEFAULT_DATASET_PATH = DATASETS_DIR / DEFAULT_DATASET_NAME
SOURCE_DATASET_PATH = Path(r"c:\Users\dharu\OneDrive\Desktop\software_defect_prediction_dataset.csv")

# Copy source dataset to default location if needed
if SOURCE_DATASET_PATH.exists() and not DEFAULT_DATASET_PATH.exists():
    import shutil
    shutil.copy(SOURCE_DATASET_PATH, DEFAULT_DATASET_PATH)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "mlops_platform")
