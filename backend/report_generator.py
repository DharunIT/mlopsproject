import csv
import pandas as pd
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from backend.config import REPORTS_DIR, GRAPHS_DIR
from backend.utils import log_event

def export_summary_csv(results, experiments, filename="final_comparison_report.csv"):
    filepath = REPORTS_DIR / filename
    log_event(f"Generating summary CSV report at {filepath}...")

    # Flatten experiment data
    flat_rows = []
    for exp in experiments:
        exp_id = exp.get("experiment_id")
        exp_name = exp.get("name")
        for m in exp.get("metrics", []):
            row = {
                "Experiment_ID": exp_id,
                "Experiment_Name": exp_name,
                "Model": m.get("model"),
                "Accuracy": m.get("accuracy"),
                "Precision": m.get("precision"),
                "Recall": m.get("recall"),
                "F1_Score": m.get("f1_score"),
                "ROC_AUC": m.get("roc_auc"),
                "R2_Score": m.get("r2_score"),
                "MAE": m.get("mae"),
                "RMSE": m.get("rmse")
            }
            flat_rows.append(row)

    df_out = pd.DataFrame(flat_rows)
    df_out.to_csv(filepath, index=False)
    return str(filepath)

def generate_pdf_report(dataset_summary, model_results, experiments, best_model_name, filename="mlops_performance_report.pdf"):
    filepath = REPORTS_DIR / filename
    log_event(f"Building PDF performance report at {filepath}...")

    doc = SimpleDocTemplate(str(filepath), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    story = []

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=12
    )

    h2_style = ParagraphStyle(
        'Heading2Custom',
        parent=styles['Heading2'],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#0284c7'),
        spaceBefore=14,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        'NormalCustom',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155')
    )

    # Title & Header
    story.append(Paragraph("AI-Powered Self-Managing Operations Platform", title_style))
    story.append(Paragraph(f"<b>Report Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
    story.append(Paragraph(f"<b>Dataset:</b> Software Defect Prediction Dataset ({dataset_summary.get('num_rows', 0)} rows, {dataset_summary.get('num_cols', 0)} features)", normal_style))
    story.append(Paragraph(f"<b>Best Model Selected:</b> <font color='#0284c7'><b>{best_model_name}</b></font>", normal_style))
    story.append(Spacer(1, 15))

    # Section 1: Dataset & Preprocessing Summary
    story.append(Paragraph("1. Dataset Summary & Preprocessing", h2_style))
    ds_data = [
        ["Metric", "Value"],
        ["Total Records", str(dataset_summary.get('num_rows', 0))],
        ["Total Features", str(dataset_summary.get('num_cols', 0))],
        ["Target Column", str(dataset_summary.get('target_column', 'defect'))],
        ["Problem Type", str(dataset_summary.get('problem_type', 'classification')).upper()],
        ["Missing Values Total", str(dataset_summary.get('total_missing', 0))],
        ["Duplicate Records Purged", str(dataset_summary.get('duplicate_count', 0))]
    ]
    t1 = Table(ds_data, colWidths=[200, 300])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor('#0284c7')),
        ('TEXTCOLOR', (0,0), (1,0), colors.whitesmoke),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1'))
    ]))
    story.append(t1)
    story.append(Spacer(1, 15))

    # Section 2: Model Performance Table
    story.append(Paragraph("2. Model Evaluation Comparison", h2_style))
    model_table_data = [["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]]
    for res in model_results:
        model_table_data.append([
            res.get("model", ""),
            f"{res.get('accuracy', 0)}%",
            f"{res.get('precision', 0)}%",
            f"{res.get('recall', 0)}%",
            f"{res.get('f1_score', 0)}%",
            str(res.get('roc_auc', 0))
        ])

    t2 = Table(model_table_data, colWidths=[120, 75, 75, 75, 75, 80])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1'))
    ]))
    story.append(t2)
    story.append(Spacer(1, 15))

    # Section 3: Experiment Comparison Table
    story.append(Paragraph("3. Multi-Experiment Pipeline Results", h2_style))
    exp_table_data = [["Exp ID", "Pipeline Stage", "Top Model", "Description"]]
    for exp in experiments:
        exp_table_data.append([
            exp.get("experiment_id", ""),
            exp.get("name", ""),
            exp.get("best_model", ""),
            exp.get("description", "")
        ])

    t3 = Table(exp_table_data, colWidths=[60, 130, 120, 190])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0284c7')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('GRID', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1'))
    ]))
    story.append(t3)
    story.append(Spacer(1, 15))

    # Attach graphs if available
    metric_img_path = GRAPHS_DIR / "metric_comparison.png"
    if metric_img_path.exists():
        story.append(Paragraph("4. Performance Visualizations", h2_style))
        story.append(Image(str(metric_img_path), width=450, height=270))

    doc.build(story)
    return str(filepath)
