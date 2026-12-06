"""
Model Performance, Sealed Test Benchmark Metrics & Evaluation Analytics Dashboard.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui_components import (
    load_custom_css,
    is_dark_mode,
    render_top_navbar,
    render_sidebar,
    render_header,
    render_section_heading,
    render_disclaimer,
    render_metrics_summary,
    render_footer,
)

st.set_page_config(
    page_title="Model Performance | DermAssist AI",
    page_icon="📊",
    layout="wide",
)

load_custom_css()
render_sidebar()
render_top_navbar(active_page="perf")

render_header(
    title="Model Performance",
    subtitle="Sealed test-partition metrics, melanoma safety audit, confusion matrix, and training curves.",
    badge_text="2,014 Unseen Test Images · 0% Leakage",
)
render_disclaimer()

# ------------------------------------------------------------------------------
# 1. LOAD SAVED EVALUATION ARTIFACTS (STRICTLY GENUINE DATA ONLY)
# ------------------------------------------------------------------------------
reports_dir = PROJECT_ROOT / "reports"
metrics_json_path = reports_dir / "test_metrics.json"
class_csv_path = reports_dir / "classification_report.csv"
history_csv_path = reports_dir / "training_history.csv"

metrics_data, class_df, history_df = None, None, None

if metrics_json_path.exists():
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

if class_csv_path.exists():
    class_df = pd.read_csv(class_csv_path)

if history_csv_path.exists():
    history_df = pd.read_csv(history_csv_path)

if metrics_data is None or class_df is None:
    st.error(
        "Evaluation artifacts not found: missing `reports/test_metrics.json` or `reports/classification_report.csv`."
    )
    st.stop()

# ------------------------------------------------------------------------------
# 2. GLOBAL BENCHMARK KPI STRIP
# ------------------------------------------------------------------------------
render_section_heading("Sealed Test Partition Metrics", "chart")

render_metrics_summary(metrics_data)
st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

col_m1, col_m2, col_m3, col_m4 = st.columns(4, gap="small")
sec_cards = [
    (col_m1, f"{metrics_data.get('macro_precision', 0)*100:.2f}%", "Macro Precision", "Unweighted 7-class mean"),
    (col_m2, f"{metrics_data.get('macro_recall', 0)*100:.2f}%", "Macro Recall", "Balanced sensitivity"),
    (col_m3, f"{metrics_data.get('weighted_f1', 0)*100:.2f}%", "Weighted F1", "Support-weighted F1"),
    (col_m4, f"{metrics_data.get('melanoma_risk_analysis', {}).get('sensitivity_recall', 0.0)*100:.2f}%", "MEL Argmax Recall", "Standard top-1 recall"),
]
for c, val, lbl, sub in sec_cards:
    with c:
        st.markdown(
            f'<div class="spec-tile">'
            f'<div class="spec-tile-val">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

# ------------------------------------------------------------------------------
# 3. MELANOMA SENSITIVITY & CLINICAL SAFETY AUDIT
# ------------------------------------------------------------------------------
render_section_heading("Melanoma Safety Audit", "shield")

mel_data = metrics_data.get("melanoma_risk_analysis", {})
mel_tot = mel_data.get("total_actual_melanoma", 0)
mel_tp = mel_data.get("true_positives", 0)
mel_fn = mel_data.get("false_negatives", 0)
mel_rec = mel_data.get("sensitivity_recall", 0.0) * 100
mel_t030_rec = mel_data.get("screening_threshold_030_recall", 0.0) * 100
mel_t030_tp = mel_data.get("screening_threshold_030_tp", 0)

s1, s2, s3, s4 = st.columns(4, gap="small")
safety_tiles = [
    (s1, f"{mel_tot:,}", "Confirmed Melanomas", "Sealed test-set cases", "#0f2942"),
    (s2, f"{mel_tp} ({mel_rec:.1f}%)", "Argmax True Positives", "Top-1 predicted MEL", "#0d9488"),
    (s3, f"{mel_t030_tp} ({mel_t030_rec:.1f}%)", "Triage Alert TP", "Flagged at P(MEL) ≥ 0.30", "#d97706"),
    (s4, f"{mel_fn}", "Argmax False Negatives", "Missed without alert gate", "#dc2626"),
]
for col, val, lbl, sub, accent in safety_tiles:
    with col:
        st.markdown(
            f'<div class="spec-tile" style="border-top: 3px solid {accent};">'
            f'<div class="spec-tile-val" style="font-size: 1.38rem;">{val}</div>'
            f'<div class="spec-tile-lbl">{lbl}</div>'
            f'<div class="spec-tile-sub">{sub}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
st.markdown(
    f'<div class="risk-card-high" style="padding: 1.05rem 1.25rem; margin-bottom: 0.5rem;">'
    f'<strong>Clinical Safety Verdict:</strong> Not clinically validated for autonomous diagnosis. '
    f'Despite {metrics_data.get("overall_accuracy", 0)*100:.2f}% accuracy and {metrics_data.get("macro_roc_auc", 0):.4f} Macro AUC, '
    f'argmax missed {mel_fn} of {mel_tot} melanomas — dermatoscopic examination by a specialist remains mandatory.'
    f'</div>',
    unsafe_allow_html=True,
)

st.markdown("---")

# ------------------------------------------------------------------------------
# 4. INTERACTIVE PER-CLASS CHART, REPORT TABLE, CONFUSION MATRIX & HISTORY
# ------------------------------------------------------------------------------
render_section_heading("Per-Class Analytics & Convergence", "activity")

tab_interactive, tab_table, tab_cm, tab_history = st.tabs([
    "Interactive Analytics",
    "Classification Table",
    "Confusion Matrix",
    "Training Convergence",
])

with tab_interactive:
    dark = is_dark_mode()
    p_bg = "#0c1b2f" if dark else "#ffffff"
    p_grid = "rgba(148, 163, 184, 0.16)" if dark else "#eef2f7"
    p_txt = "#f1f5f9" if dark else "#0f2942"
    p_tick = "#cbd5e1" if dark else "#334155"

    per_cls_rows = class_df[~class_df["class_code"].isin(["MACRO_AVG", "WEIGHTED_AVG"])].copy()
    fig_cls = go.Figure()
    codes_up = [str(c).upper() for c in per_cls_rows["class_code"]]
    fig_cls.add_trace(go.Bar(name="Precision (%)", x=codes_up, y=per_cls_rows["precision"] * 100, marker_color="#38bdf8" if dark else "#0284c7"))
    fig_cls.add_trace(go.Bar(name="Recall / Sensitivity (%)", x=codes_up, y=per_cls_rows["recall_sensitivity"] * 100, marker_color="#14b8a6" if dark else "#0d9488"))
    fig_cls.add_trace(go.Bar(name="F1-Score (%)", x=codes_up, y=per_cls_rows["f1_score"] * 100, marker_color="#a78bfa" if dark else "#0f2942"))
    fig_cls.update_layout(
        barmode="group",
        title=dict(text="<b>Per-Class Precision, Recall & F1-Score (Sealed Test Set)</b>", font=dict(color=p_txt)),
        yaxis=dict(title=dict(text="Score (%)", font=dict(color=p_tick)), range=[0, 105], gridcolor=p_grid, tickfont=dict(color=p_tick)),
        xaxis=dict(title=dict(text="Diagnostic Class", font=dict(color=p_tick)), tickfont=dict(color=p_tick)),
        plot_bgcolor=p_bg,
        paper_bgcolor=p_bg,
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=p_tick)),
    )
    st.plotly_chart(fig_cls, use_container_width=True)

    if history_df is not None:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=history_df["epoch"], y=history_df["train_acc"] * 100, mode="lines+markers", name="Train Accuracy (%)", line=dict(color="#38bdf8" if dark else "#0284c7", width=2.5)))
        fig_hist.add_trace(go.Scatter(x=history_df["epoch"], y=history_df["val_acc"] * 100, mode="lines+markers", name="Validation Accuracy (%)", line=dict(color="#14b8a6" if dark else "#0d9488", width=2.5)))
        fig_hist.add_trace(go.Scatter(x=history_df["epoch"], y=history_df["val_macro_f1"] * 100, mode="lines+markers", name="Validation Macro F1 (%)", line=dict(color="#fbbf24" if dark else "#d97706", width=2, dash="dot")))
        fig_hist.update_layout(
            title=dict(text="<b>Two-Stage Transfer Learning Convergence Across 25 Epochs</b>", font=dict(color=p_txt)),
            xaxis=dict(title=dict(text="Epoch", font=dict(color=p_tick)), gridcolor=p_grid, tickfont=dict(color=p_tick)),
            yaxis=dict(title=dict(text="Score (%)", font=dict(color=p_tick)), gridcolor=p_grid, tickfont=dict(color=p_tick)),
            plot_bgcolor=p_bg,
            paper_bgcolor=p_bg,
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=p_tick)),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

with tab_table:
    display_df = class_df.copy()
    for col in ["precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc"]:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(
                lambda x: f"{float(x)*100:.2f}%" if str(x).replace(".", "", 1).isdigit() else str(x)
            )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

with tab_cm:
    cm = np.array(metrics_data.get("confusion_matrix", []))
    class_codes = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
    if cm.size > 0:
        cm_df = pd.DataFrame(cm, index=[f"Actual {c}" for c in class_codes], columns=[f"Pred {c}" for c in class_codes])
        st.dataframe(cm_df, use_container_width=True)
    cm_img_path = reports_dir / "confusion_matrix.png"
    if cm_img_path.exists():
        st.image(str(cm_img_path), caption="Sealed Test Partition Confusion Matrix Heatmap", use_container_width=True)

with tab_history:
    if history_df is not None:
        st.dataframe(history_df, use_container_width=True, hide_index=True)
    curves_img_path = reports_dir / "training_curves.png"
    if curves_img_path.exists():
        st.image(str(curves_img_path), caption="Training & Validation Loss, Accuracy & Macro F1 Curves", use_container_width=True)

st.markdown("---")

# ------------------------------------------------------------------------------
# 5. PUBLICATION VISUALIZATIONS GALLERY
# ------------------------------------------------------------------------------
render_section_heading("Analytical Visualization Gallery", "eye")
col_v1, col_v2 = st.columns(2, gap="large")

with col_v1:
    roc_img_path = reports_dir / "roc_curves.png"
    if roc_img_path.exists():
        st.image(str(roc_img_path), caption="Multiclass One-vs-Rest ROC Curves", use_container_width=True)
    class_dist_path = reports_dir / "class_distribution.png"
    if class_dist_path.exists():
        st.image(str(class_dist_path), caption="Test Partition Class Distribution & Imbalance", use_container_width=True)

with col_v2:
    per_class_img_path = reports_dir / "per_class_metrics.png"
    if per_class_img_path.exists():
        st.image(str(per_class_img_path), caption="Per-Class Precision, Recall & F1 Comparison", use_container_width=True)
    st.markdown(
        '<div class="clinical-card" style="margin-top: 1rem;">'
        '<div class="step-card-title" style="margin-bottom: 0.45rem;">Key Takeaways</div>'
        '<div class="kv-grid">'
        '<div class="kv-item"><div class="kv-k">All-Class ROC-AUC</div><div class="kv-v">&gt; 0.90 across all 7</div></div>'
        '<div class="kv-item"><div class="kv-k">Strongest Recalls</div><div class="kv-v">NV 91% · VASC 85%</div></div>'
        '<div class="kv-item"><div class="kv-k">High-Risk Recalls</div><div class="kv-v">AKIEC 72% · BCC 71%</div></div>'
        '<div class="kv-item"><div class="kv-k">Primary Bottleneck</div><div class="kv-v">DF rarity · MEL/NV overlap</div></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

render_footer()
