import pandas as pd
import numpy as np
from pathlib import Path
from backend.utils import log_event
from backend.config import DEFAULT_DATASET_PATH, UPLOADS_DIR

def load_dataset(file_path=None):
    """Load dataset from path or fallback to default defect dataset."""
    if file_path is None or not Path(file_path).exists():
        file_path = DEFAULT_DATASET_PATH

    log_event(f"Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)
    return df, str(file_path)

def analyze_dataset(df, target_column=None):
    """Generate detailed summary of dataset features, target, data types, missing values, duplicates."""
    rows, cols = df.shape
    feature_names = df.columns.tolist()

    # Auto detect target column if not specified
    if not target_column or target_column not in feature_names:
        possible_targets = ['defect', 'target', 'label', 'class', 'output', 'y']
        found = [c for c in possible_targets if c in feature_names]
        if found:
            target_column = found[0]
        else:
            target_column = feature_names[-1]

    # Data types dictionary
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Missing values
    missing_dict = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())

    # Duplicate records count
    duplicate_count = int(df.duplicated().sum())

    # Determine problem type (Classification vs Regression)
    target_series = df[target_column].dropna()
    num_unique = target_series.nunique()
    is_numeric = pd.api.types.is_numeric_dtype(target_series)
    
    if is_numeric and num_unique > 20:
        problem_type = "regression"
    else:
        problem_type = "classification"

    summary = {
        "num_rows": rows,
        "num_cols": cols,
        "feature_names": feature_names,
        "target_column": target_column,
        "dtypes": dtypes,
        "missing_values": missing_dict,
        "total_missing": total_missing,
        "duplicate_count": duplicate_count,
        "problem_type": problem_type,
        "sample_data": df.head(10).replace({np.nan: None}).to_dict(orient="records")
    }

    log_event(f"Dataset analyzed: {rows} rows, {cols} cols, target='{target_column}', problem='{problem_type}'")
    return summary
