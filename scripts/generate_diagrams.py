"""
Generate System Architecture, Workflow, and Pipeline Diagrams for Submission Artifacts.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def generate_system_architecture_diagram():
    """Generate high-resolution System Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(14, 8), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Background canvas
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    # Title
    ax.text(7, 7.5, "Dermatology Assistant: End-to-End System Architecture", 
            ha="center", va="center", fontsize=18, fontweight="bold", color="#0f2942")
    ax.text(7, 7.15, "AI2002 - Artificial Intelligence | FAST-NUCES Fall 2026", 
            ha="center", va="center", fontsize=11, color="#475569")

    # Layer 1: Client & User Interface (Left)
    rect_ui = patches.FancyBboxPatch((0.5, 1.2), 3.2, 5.3, boxstyle="round,pad=0.2", 
                                     ec="#cbd5e1", fc="#ffffff", lw=1.5)
    ax.add_patch(rect_ui)
    ax.text(2.1, 6.1, "PRESENTATION LAYER\n(Streamlit UI)", ha="center", va="center", 
            fontsize=12, fontweight="bold", color="#0f2942")
    
    ui_boxes = [
        ("Image Ingestion\n(JPG, JPEG, PNG <= 15MB)", 4.9, "#f0fdfa", "#0d9488"),
        ("Interactive Dashboard\n(Plotly Probabilities)", 3.7, "#f0fdfa", "#0d9488"),
        ("Referral Protocol Card\n(High-Priority / Routine)", 2.5, "#fef2f2", "#dc2626"),
        ("Multi-Page System\n(Eval, Docs, Team)", 1.5, "#f1f5f9", "#475569")
    ]
    for text, y, fc, ec in ui_boxes:
        p = patches.FancyBboxPatch((0.8, y - 0.4), 2.6, 0.7, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1)
        ax.add_patch(p)
        ax.text(2.1, y, text, ha="center", va="center", fontsize=9, color="#1e293b", fontweight="bold")

    # Layer 2: Preprocessing & Security Engine (Middle-Left)
    rect_prep = patches.FancyBboxPatch((4.2, 1.2), 2.8, 5.3, boxstyle="round,pad=0.2", 
                                       ec="#cbd5e1", fc="#ffffff", lw=1.5)
    ax.add_patch(rect_prep)
    ax.text(5.6, 6.1, "PROCESSING ENGINE\n(Quality Assurance)", ha="center", va="center", 
            fontsize=12, fontweight="bold", color="#0f2942")
    
    prep_boxes = [
        ("Format & Integrity Check\n(Decode + Variance Gate)", 4.9, "#f8fafc", "#94a3b8"),
        ("Dimension Validation\n(min 64x64 pixels)", 3.7, "#f8fafc", "#94a3b8"),
        ("Bilinear Interpolation\n(Resize to 224x224)", 2.5, "#f8fafc", "#94a3b8"),
        ("ImageNet Normalization\n(Channel mean & std)", 1.5, "#f8fafc", "#94a3b8"),
    ]
    for text, y, fc, ec in prep_boxes:
        p = patches.FancyBboxPatch((4.4, y - 0.4), 2.4, 0.7, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1)
        ax.add_patch(p)
        ax.text(5.6, y, text, ha="center", va="center", fontsize=9, color="#1e293b")

    # Layer 3: Deep Neural Inference (Middle-Right)
    rect_dl = patches.FancyBboxPatch((7.5, 1.2), 3.0, 5.3, boxstyle="round,pad=0.2", 
                                     ec="#cbd5e1", fc="#ffffff", lw=1.5)
    ax.add_patch(rect_dl)
    ax.text(9.0, 6.1, "INFERENCE ENGINE\n(MobileNetV2)", ha="center", va="center", 
            fontsize=12, fontweight="bold", color="#0f2942")
    
    dl_boxes = [
        ("Pretrained Backbone\n(Inverted Residuals)", 4.9, "#f0fdfa", "#0d9488"),
        ("Depthwise Separable\nConvolutions (2.55M params)", 3.7, "#f0fdfa", "#0d9488"),
        ("2-Layer MLP Head\n(1280 -> 256 -> 7, Dropout)", 2.5, "#f8fafc", "#94a3b8"),
        ("Softmax + Grad-CAM\n(7 Class Probabilities)", 1.5, "#f0fdfa", "#0d9488"),
    ]
    for text, y, fc, ec in dl_boxes:
        p = patches.FancyBboxPatch((7.7, y - 0.4), 2.6, 0.7, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1)
        ax.add_patch(p)
        ax.text(9.0, y, text, ha="center", va="center", fontsize=9, color="#1e293b")

    # Layer 4: Storage & Clinical Knowledge (Right)
    rect_data = patches.FancyBboxPatch((11.0, 1.2), 2.5, 5.3, boxstyle="round,pad=0.2", 
                                       ec="#cbd5e1", fc="#ffffff", lw=1.5)
    ax.add_patch(rect_data)
    ax.text(12.25, 6.1, "KNOWLEDGE &\nARTIFACTS", ha="center", va="center", 
            fontsize=12, fontweight="bold", color="#0f2942")
    
    data_boxes = [
        ("best_model.pth\n(9.98 MB Checkpoint)", 4.9, "#fffbeb", "#d97706"),
        ("HAM10000 Dataset\n(10,015 Records)", 3.7, "#f8fafc", "#94a3b8"),
        ("Sealed Test Split\n(Zero Data Leakage)", 2.5, "#f0fdf4", "#16a34a"),
        ("Audit & Benchmarks\n(test_metrics.json)", 1.5, "#f8fafc", "#94a3b8"),
    ]
    for text, y, fc, ec in data_boxes:
        p = patches.FancyBboxPatch((11.2, y - 0.4), 2.1, 0.7, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1)
        ax.add_patch(p)
        ax.text(12.25, y, text, ha="center", va="center", fontsize=9, color="#1e293b")

    # Connective Arrows
    arrow_props = dict(arrowstyle="->", lw=2, color="#0f2942", mutation_scale=15)
    ax.annotate("", xy=(4.2, 3.8), xytext=(3.7, 3.8), arrowprops=arrow_props)
    ax.annotate("", xy=(7.5, 3.8), xytext=(7.0, 3.8), arrowprops=arrow_props)
    ax.annotate("", xy=(11.0, 3.8), xytext=(10.5, 3.8), arrowprops=arrow_props)

    plt.tight_layout()
    out_path = ASSETS_DIR / "system_architecture.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def generate_workflow_diagram():
    """Generate high-resolution Workflow Diagram."""
    fig, ax = plt.subplots(figsize=(14, 6), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(7, 5.5, "Dermatology Assistant: Diagnostic & Referral Workflow", 
            ha="center", va="center", fontsize=17, fontweight="bold", color="#0f2942")

    stages = [
        ("1. User Upload", "Dermoscopic photo\nJPG/PNG <= 15MB", 1.5, "#f0fdfa", "#0d9488"),
        ("2. Validation Gate", "Format, size & variance\nQA security checks", 4.0, "#fffbeb", "#d97706"),
        ("3. Preprocessing", "Resize to 224x224\nImageNet mean/std", 6.5, "#f8fafc", "#475569"),
        ("4. MobileNetV2", "Forward tensor pass\n7 softmax probabilities", 9.0, "#f0fdfa", "#0d9488"),
        ("5. Risk Triage", "Referral Protocol &\nPatient Next Steps", 11.5, "#fef2f2", "#dc2626"),
    ]

    for title, desc, x, fc, ec in stages:
        p = patches.FancyBboxPatch((x - 1.1, 1.8), 2.2, 2.4, boxstyle="round,pad=0.2", fc=fc, ec=ec, lw=1.5)
        ax.add_patch(p)
        ax.text(x, 3.6, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#0f2942")
        ax.text(x, 2.7, desc, ha="center", va="center", fontsize=9.5, color="#334155")

    arrow_props = dict(arrowstyle="->", lw=2.5, color="#0f2942", mutation_scale=18)
    for x in [2.6, 5.1, 7.6, 10.1]:
        ax.annotate("", xy=(x + 0.3, 3.0), xytext=(x, 3.0), arrowprops=arrow_props)

    plt.tight_layout()
    out_path = ASSETS_DIR / "workflow.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def generate_data_pipeline_diagram():
    """Generate high-resolution Data Pipeline Diagram."""
    fig, ax = plt.subplots(figsize=(14, 6), dpi=200)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")

    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.text(7, 5.5, "HAM10000 Zero-Leakage Dataset Partitioning & Preprocessing Pipeline", 
            ha="center", va="center", fontsize=16, fontweight="bold", color="#0f2942")

    steps = [
        ("Raw HAM10000", "10,015 images\n7,470 unique lesions\n7 diagnostic classes", 1.5, "#f1f5f9", "#475569"),
        ("Grouped Splitting", "StratifiedGroupKFold\nGrouped by lesion_id\nStrict zero overlap", 4.5, "#f0fdf4", "#16a34a"),
        ("Sealed Partitions", "Train: 6,678 cases\nVal: 1,323 cases\nTest: 2,014 cases", 7.5, "#fffbeb", "#d97706"),
        ("Tensor Preparation", "Bilinear to 224x224\nFloat32 scaling [0, 1]\nImageNet normalization", 10.5, "#f0fdfa", "#0d9488"),
    ]

    for title, desc, x, fc, ec in steps:
        p = patches.FancyBboxPatch((x - 1.2, 1.8), 2.4, 2.4, boxstyle="round,pad=0.2", fc=fc, ec=ec, lw=1.5)
        ax.add_patch(p)
        ax.text(x, 3.6, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#0f2942")
        ax.text(x, 2.7, desc, ha="center", va="center", fontsize=9.5, color="#334155")

    arrow_props = dict(arrowstyle="->", lw=2.5, color="#0f2942", mutation_scale=18)
    for x in [2.7, 5.7, 8.7]:
        ax.annotate("", xy=(x + 0.6, 3.0), xytext=(x, 3.0), arrowprops=arrow_props)

    plt.tight_layout()
    out_path = ASSETS_DIR / "data_pipeline.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_system_architecture_diagram()
    generate_workflow_diagram()
    generate_data_pipeline_diagram()
