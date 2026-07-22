import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from backend.utils import log_event

class PreprocessingPipeline:
    def __init__(self, target_column='defect', scaling_type='standard', encoding_type='label',
                 outlier_method='iqr', k_features=None, imputation_strategy='median'):
        self.target_column = target_column
        self.scaling_type = scaling_type
        self.encoding_type = encoding_type
        self.outlier_method = outlier_method
        self.k_features = k_features
        self.imputation_strategy = imputation_strategy
        
        self.scaler = None
        self.label_encoders = {}
        self.feature_selector = None
        self.selected_feature_names = []

    def fit_transform(self, df):
        log_event("Starting data preprocessing pipeline...")
        before_summary = self._compute_summary(df)

        df_proc = df.copy()

        # 1. Remove duplicate records
        duplicates_removed = int(df_proc.duplicated().sum())
        df_proc = df_proc.drop_duplicates().reset_index(drop=True)

        # Separate X and y
        if self.target_column in df_proc.columns:
            y = df_proc[self.target_column]
            X = df_proc.drop(columns=[self.target_column])
        else:
            X = df_proc
            y = None

        # 2. Impute missing values
        X = self._impute_missing(X)

        # 3. Outlier Removal (IQR / Z-score) on numeric features
        outliers_removed = 0
        if self.outlier_method:
            X, y, outliers_removed = self._remove_outliers(X, y)

        # 4. Encode categorical variables
        X = self._encode_categoricals(X)

        # 5. Feature Scaling
        X = self._scale_features(X)

        # 6. Feature Selection
        if y is not None and self.k_features and self.k_features < X.shape[1]:
            X = self._select_features(X, y)

        self.selected_feature_names = list(X.columns)

        if y is not None:
            df_proc = pd.concat([X, y.reset_index(drop=True)], axis=1)
        else:
            df_proc = X

        after_summary = self._compute_summary(df_proc)
        after_summary["duplicates_removed"] = duplicates_removed
        after_summary["outliers_removed"] = outliers_removed

        log_event(f"Preprocessing complete. Rows: {before_summary['num_rows']} -> {after_summary['num_rows']}. Features: {len(X.columns)}")
        return df_proc, before_summary, after_summary

    def transform(self, df):
        """Transform new dataset for prediction using fitted pipeline."""
        df_proc = df.copy()
        if self.target_column in df_proc.columns:
            df_proc = df_proc.drop(columns=[self.target_column])

        df_proc = self._impute_missing(df_proc)
        df_proc = self._encode_categoricals(df_proc, is_fit=False)
        df_proc = self._scale_features(df_proc, is_fit=False)

        if self.selected_feature_names:
            missing_cols = set(self.selected_feature_names) - set(df_proc.columns)
            for c in missing_cols:
                df_proc[c] = 0
            df_proc = df_proc[self.selected_feature_names]

        return df_proc

    def _compute_summary(self, df):
        return {
            "num_rows": len(df),
            "num_cols": df.shape[1],
            "total_missing": int(df.isnull().sum().sum()),
            "missing_per_col": df.isnull().sum().to_dict(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
        }

    def _impute_missing(self, X):
        X_imp = X.copy()
        for col in X_imp.columns:
            if X_imp[col].isnull().sum() > 0:
                if pd.api.types.is_numeric_dtype(X_imp[col]):
                    val = X_imp[col].median() if self.imputation_strategy == 'median' else X_imp[col].mean()
                    X_imp[col] = X_imp[col].fillna(val)
                else:
                    mode_val = X_imp[col].mode()
                    val = mode_val[0] if not mode_val.empty else "Missing"
                    X_imp[col] = X_imp[col].fillna(val)
        return X_imp

    def _remove_outliers(self, X, y):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return X, y, 0

        if self.outlier_method == 'iqr':
            Q1 = X[numeric_cols].quantile(0.25)
            Q3 = X[numeric_cols].quantile(0.75)
            IQR = Q3 - Q1
            mask = ~((X[numeric_cols] < (Q1 - 1.5 * IQR)) | (X[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
        elif self.outlier_method == 'zscore':
            z_scores = np.abs((X[numeric_cols] - X[numeric_cols].mean()) / (X[numeric_cols].std() + 1e-8))
            mask = (z_scores < 3.0).all(axis=1)
        else:
            return X, y, 0

        outliers_count = len(X) - mask.sum()
        X_clean = X[mask].reset_index(drop=True)
        y_clean = y[mask].reset_index(drop=True) if y is not None else None
        return X_clean, y_clean, int(outliers_count)

    def _encode_categoricals(self, X, is_fit=True):
        X_enc = X.copy()
        cat_cols = X_enc.select_dtypes(include=['object', 'category']).columns

        if len(cat_cols) == 0:
            return X_enc

        if self.encoding_type == 'onehot':
            X_enc = pd.get_dummies(X_enc, columns=cat_cols, drop_first=True)
        else: # label encoding
            for col in cat_cols:
                if is_fit:
                    le = LabelEncoder()
                    X_enc[col] = le.fit_transform(X_enc[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders.get(col)
                    if le:
                        X_enc[col] = X_enc[col].astype(str).map(lambda s: le.transform([s])[0] if s in le.classes_ else 0)
                    else:
                        X_enc[col] = 0
        return X_enc

    def _scale_features(self, X, is_fit=True):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return X

        X_scaled = X.copy()
        if self.scaling_type == 'minmax':
            if is_fit:
                self.scaler = MinMaxScaler()
                X_scaled[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
            else:
                if self.scaler:
                    X_scaled[numeric_cols] = self.scaler.transform(X[numeric_cols])
        else: # standard
            if is_fit:
                self.scaler = StandardScaler()
                X_scaled[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
            else:
                if self.scaler:
                    X_scaled[numeric_cols] = self.scaler.transform(X[numeric_cols])

        return X_scaled

    def _select_features(self, X, y):
        is_classification = (y.nunique() <= 20)
        score_func = f_classif if is_classification else f_regression
        self.feature_selector = SelectKBest(score_func=score_func, k=self.k_features)
        X_new = self.feature_selector.fit_transform(X, y)
        selected_cols = X.columns[self.feature_selector.get_support()]
        return pd.DataFrame(X_new, columns=selected_cols)
