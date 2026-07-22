import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import learning_curve, validation_curve

from backend.config import GRAPHS_DIR
from backend.utils import log_event

# Styling configuration for consistent dark theme plots
plt.style.use('dark_background')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.edgecolor': '#334155',
    'axes.linewidth': 1.2,
    'grid.color': '#1e293b',
    'grid.linestyle': '--',
    'grid.alpha': 0.6,
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#0f172a',
    'text.color': '#f8fafc',
    'axes.labelcolor': '#cbd5e1',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8'
})

def _figure_to_base64(fig, filename=None):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor=fig.get_facecolor())
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    
    if filename:
        filepath = GRAPHS_DIR / filename
        fig.savefig(filepath, bbox_inches='tight', dpi=150, facecolor=fig.get_facecolor())
        
    plt.close(fig)
    return image_base64

def generate_metric_comparison_chart(results, problem_type="classification"):
    fig, ax = plt.subplots(figsize=(8, 5))
    df_res = pd.DataFrame(results)

    if problem_type == "classification":
        metrics = ["accuracy", "precision", "recall", "f1_score"]
        df_melt = df_res.melt(id_vars=["model"], value_vars=metrics, var_name="Metric", value_name="Score")
        sns.barplot(data=df_melt, x="model", y="Score", hue="Metric", palette="viridis", ax=ax)
        ax.set_title("Classification Metrics Comparison (%)", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
        ax.set_ylim(0, 105)
    else:
        sns.barplot(data=df_res, x="model", y="r2_score", palette="crest", ax=ax)
        ax.set_title("Regression Model Comparison (R² Score)", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')

    ax.set_xlabel("Model Name", fontweight='bold')
    ax.set_ylabel("Score", fontweight='bold')
    plt.tight_layout()
    return _figure_to_base64(fig, "metric_comparison.png")

def generate_confusion_matrix_heatmap(cm, model_name="Random Forest"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="magma", cbar=True, ax=ax,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
    ax.set_xlabel("Predicted Label", fontweight='bold')
    ax.set_ylabel("Actual Label", fontweight='bold')
    plt.tight_layout()
    return _figure_to_base64(fig, f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png")

def generate_roc_curve(model, X_test, y_test, model_name="Random Forest"):
    fig, ax = plt.subplots(figsize=(6, 5))
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color='#38bdf8', lw=2.5, label=f'ROC curve (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='#64748b', linestyle='--', lw=1.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontweight='bold')
        ax.set_title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
        ax.legend(loc="lower right")
    else:
        ax.text(0.5, 0.5, "ROC Curve not applicable", ha='center', va='center')

    plt.tight_layout()
    return _figure_to_base64(fig, f"roc_curve_{model_name.replace(' ', '_').lower()}.png")

def generate_feature_importance_chart(model, feature_names, top_n=15):
    fig, ax = plt.subplots(figsize=(8, 6))
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).ravel()

    if importances is not None and len(importances) == len(feature_names):
        df_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        df_imp = df_imp.sort_values(by="Importance", ascending=False).head(top_n)
        sns.barplot(data=df_imp, x="Importance", y="Feature", palette="mako", ax=ax)
        ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
    else:
        ax.text(0.5, 0.5, "Feature Importances not available", ha='center', va='center')

    plt.tight_layout()
    return _figure_to_base64(fig, "feature_importance.png")

def generate_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=False, cmap="coolwarm", cbar=True, ax=ax, linewidths=0.5)
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
    plt.tight_layout()
    return _figure_to_base64(fig, "correlation_heatmap.png")

def generate_missing_value_graph(df):
    fig, ax = plt.subplots(figsize=(8, 4))
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        ax.text(0.5, 0.5, "No Missing Values Found!", ha='center', va='center', fontsize=14, color='#4ade80')
        ax.set_title("Missing Values Distribution", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
    else:
        sns.barplot(x=missing.index, y=missing.values, palette="flare", ax=ax)
        ax.set_title("Missing Values per Column", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
        ax.set_ylabel("Missing Count")
        plt.xticks(rotation=45)
    plt.tight_layout()
    return _figure_to_base64(fig, "missing_values.png")

def generate_dataset_distribution(df, target_col='defect'):
    fig, ax = plt.subplots(figsize=(6, 4))
    if target_col in df.columns:
        sns.countplot(data=df, x=target_col, palette="plasma", ax=ax)
        ax.set_title(f"Target Distribution ('{target_col}')", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
        ax.set_xlabel("Class Label", fontweight='bold')
        ax.set_ylabel("Count", fontweight='bold')
    plt.tight_layout()
    return _figure_to_base64(fig, "target_distribution.png")

def generate_learning_curve(model, X, y, model_name="Random Forest"):
    fig, ax = plt.subplots(figsize=(7, 5))
    try:
        train_sizes, train_scores, test_scores = learning_curve(
            model, X, y, cv=3, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5), random_state=42
        )
        train_mean = np.mean(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)

        ax.plot(train_sizes, train_mean, 'o-', color='#38bdf8', label='Training score')
        ax.plot(train_sizes, test_mean, 'o-', color='#f43f5e', label='Cross-validation score')
        ax.set_title(f"Learning Curve - {model_name}", fontsize=14, fontweight='bold', pad=15, color='#38bdf8')
        ax.set_xlabel("Training Samples", fontweight='bold')
        ax.set_ylabel("Score", fontweight='bold')
        ax.legend(loc="best")
    except Exception as e:
        ax.text(0.5, 0.5, f"Learning curve calculation error: {str(e)}", ha='center', va='center')

    plt.tight_layout()
    return _figure_to_base64(fig, "learning_curve.png")
