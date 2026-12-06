"""
Build Aesthetic 20-Slide Executive Defense Presentation for DermAssist AI.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)

Design System: Midnight Clinical (#071426) & Crisp Porcelain (#f5f8fc) with
Surgical Teal (#0d9488), Diagnostic Cyan (#38bdf8), and Coral Alert (#dc2626)
accents, card-first layouts, and exact aspect-ratio image framing.
"""

import json
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

with open(REPORTS_DIR / "test_metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)

# ---------------------------------------------------------------------------
# COLOR PALETTE — MIDNIGHT CLINICAL & PORCELAIN
# ---------------------------------------------------------------------------
BG_DARK = RGBColor(7, 20, 38)          # #071426 Deep Midnight Canvas
CARD_DARK = RGBColor(14, 32, 56)       # #0e2038 Elevated Dark Card
CARD_DARK_2 = RGBColor(19, 43, 74)     # #132b4a Secondary Dark Surface
BORDER_DARK = RGBColor(38, 76, 108)    # #264c6c Subtle Cyan-Slate Border

BG_LIGHT = RGBColor(245, 248, 252)     # #f5f8fc Crisp Porcelain Canvas
CARD_LIGHT = RGBColor(255, 255, 255)   # #ffffff Pure Elevated Card
SURFACE_SOFT = RGBColor(238, 244, 250) # #eef4fa Soft Tint Surface
BORDER_LIGHT = RGBColor(214, 226, 238) # #d6e2ee Hairline Border

NAVY = RGBColor(15, 41, 66)            # #0f2942 Primary Heading Ink
SLATE_700 = RGBColor(51, 65, 85)       # #334155 Body Ink
SLATE_500 = RGBColor(100, 116, 139)    # #64748b Muted Caption Ink
ICE_WHITE = RGBColor(248, 250, 252)    # #f8fafc Dark-Mode Primary Text
ICE_MUTED = RGBColor(168, 187, 210)    # #a8bbd2 Dark-Mode Secondary Text

TEAL = RGBColor(13, 148, 136)          # #0d9488 Primary Clinical Teal
TEAL_BRIGHT = RGBColor(45, 212, 191)   # #2dd4bf Luminous Teal (Dark Mode)
TEAL_TINT = RGBColor(224, 247, 244)    # #e0f7f4 Soft Teal Pill BG
CYAN = RGBColor(2, 132, 199)           # #0284c7 Diagnostic Sky
CYAN_BRIGHT = RGBColor(56, 189, 248)   # #38bdf8 Luminous Sky
CYAN_TINT = RGBColor(224, 242, 254)    # #e0f2fe Soft Sky Pill BG

CORAL = RGBColor(220, 38, 38)          # #dc2626 High-Priority Alert
CORAL_BRIGHT = RGBColor(248, 113, 113) # #f87171 Luminous Red (Dark Mode)
CORAL_TINT = RGBColor(254, 236, 236)   # #feecec Soft Alert BG
AMBER = RGBColor(217, 119, 6)          # #d97706 Warning / Caution
AMBER_TINT = RGBColor(254, 245, 224)   # #fef5e0 Soft Amber BG
GREEN = RGBColor(5, 150, 105)          # #059669 Verified Pass
GREEN_TINT = RGBColor(224, 247, 236)   # #e0f7ec Soft Green BG

FONT_SANS = "Segoe UI"
FONT_MONO = "Consolas"

TOTAL_SLIDES = 20
SLIDE_W = 13.333
SLIDE_H = 7.5


# ---------------------------------------------------------------------------
# PRIMITIVE BUILDERS
# ---------------------------------------------------------------------------
def set_slide_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill_rgb, border_rgb=None, border_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is not None:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_pill(slide, x, y, w, h, text, bg_rgb, fg_rgb, font_size=9.5, mono=False):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    try:
        shp.adjustments[0] = 0.48
    except Exception:
        pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = bg_rgb
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MONO if mono else FONT_SANS
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = fg_rgb
    return shp


def add_text(slide, x, y, w, h, text, size=13, color=SLATE_700, bold=False, italic=False,
             align=PP_ALIGN.LEFT, mono=False, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MONO if mono else FONT_SANS
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_card(slide, x, y, w, h, dark=False, accent_top=None, accent_left=None, fill_override=None, border_override=None):
    bg = fill_override or (CARD_DARK if dark else CARD_LIGHT)
    bd = border_override or (BORDER_DARK if dark else BORDER_LIGHT)
    card = add_rect(slide, x, y, w, h, bg, bd, border_pt=0.9, rounded=True)
    if accent_top is not None:
        add_rect(slide, x + 0.08, y, w - 0.16, 0.055, accent_top, rounded=False)
    if accent_left is not None:
        add_rect(slide, x, y + 0.08, 0.065, h - 0.16, accent_left, rounded=False)
    return card


def add_picture_fit(slide, img_path, x, y, max_w, max_h, frame=True, dark=False):
    """Embed image preserving exact aspect ratio inside (x, y, max_w, max_h)."""
    p = Path(img_path)
    if not p.exists():
        return None
    if frame:
        add_card(slide, x, y, max_w, max_h, dark=dark)
    pad = 0.10 if frame else 0.0
    box_w = max_w - 2 * pad
    box_h = max_h - 2 * pad
    with Image.open(p) as im:
        iw, ih = im.size
    ratio = min(box_w / iw, box_h / ih)
    final_w = iw * ratio
    final_h = ih * ratio
    left = x + (max_w - final_w) / 2.0
    top = y + (max_h - final_h) / 2.0
    return slide.shapes.add_picture(str(p), Inches(left), Inches(top), Inches(final_w), Inches(final_h))


def add_chrome(slide, slide_num, category, title, subtitle="", dark=False):
    """Consistent top bar, badge, title, subtitle, and subtle footer."""
    set_slide_bg(slide, BG_DARK if dark else BG_LIGHT)
    # Top accent hairline
    add_rect(slide, 0, 0, SLIDE_W, 0.06, TEAL_BRIGHT if dark else TEAL)

    # Category pill
    pill_bg = RGBColor(16, 52, 74) if dark else TEAL_TINT
    pill_fg = TEAL_BRIGHT if dark else TEAL
    pill_w = max(1.6, min(3.8, len(category) * 0.095 + 0.45))
    add_pill(slide, 0.65, 0.28, pill_w, 0.28, category, pill_bg, pill_fg, font_size=8.8, mono=True)

    # Title
    add_text(
        slide, 0.65, 0.62, 12.0, 0.52, title,
        size=24, color=ICE_WHITE if dark else NAVY, bold=True,
    )
    if subtitle:
        add_text(
            slide, 0.65, 1.12, 12.0, 0.34, subtitle,
            size=11.5, color=ICE_MUTED if dark else SLATE_500,
        )

    # Subtle bottom divider + footer
    line_col = RGBColor(26, 52, 82) if dark else BORDER_LIGHT
    add_rect(slide, 0.65, 7.05, 12.03, 0.015, line_col)
    add_text(
        slide, 0.65, 7.12, 7.5, 0.28,
        "DermAssist AI  ·  AI2002 Artificial Intelligence  ·  FAST-NUCES Fall 2026",
        size=8.5, color=ICE_MUTED if dark else SLATE_500,
    )
    add_pill(
        slide, 11.88, 7.10, 0.80, 0.26,
        f"{slide_num:02d} / {TOTAL_SLIDES}",
        RGBColor(18, 42, 68) if dark else SURFACE_SOFT,
        TEAL_BRIGHT if dark else NAVY,
        font_size=8.5, mono=True,
    )


def add_stat_tile(slide, x, y, w, h, val, label, sub, accent=TEAL, dark=False, val_size=26):
    add_card(slide, x, y, w, h, dark=dark, accent_top=accent)
    add_text(slide, x + 0.18, y + 0.20, w - 0.36, 0.52, val, size=val_size,
             color=ICE_WHITE if dark else NAVY, bold=True)
    add_text(slide, x + 0.18, y + 0.74, w - 0.36, 0.30, label, size=11.5,
             color=accent if not dark else TEAL_BRIGHT, bold=True)
    add_text(slide, x + 0.18, y + 1.04, w - 0.36, h - 1.16, sub, size=9.8,
             color=ICE_MUTED if dark else SLATE_500)


def add_kv_box(slide, x, y, w, h, k, v, dark=False):
    add_rect(slide, x, y, w, h, CARD_DARK_2 if dark else SURFACE_SOFT,
             BORDER_DARK if dark else BORDER_LIGHT, border_pt=0.6, rounded=True)
    add_text(slide, x + 0.12, y + 0.08, w - 0.24, 0.22, k, size=8.5,
             color=ICE_MUTED if dark else SLATE_500, bold=True)
    add_text(slide, x + 0.12, y + 0.30, w - 0.24, 0.30, v, size=11.5,
             color=ICE_WHITE if dark else NAVY, bold=True, mono=True)


# ---------------------------------------------------------------------------
# MAIN PRESENTATION GENERATOR
# ---------------------------------------------------------------------------
def create_presentation():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]

    mel = METRICS["melanoma_risk_analysis"]
    acc_pct = METRICS["overall_accuracy"] * 100
    bal_pct = METRICS["balanced_accuracy"] * 100
    mf1_pct = METRICS["macro_f1"] * 100
    wf1_pct = METRICS["weighted_f1"] * 100
    auc_val = METRICS["macro_roc_auc"]
    n_test = METRICS["total_test_samples"]

    # =======================================================================
    # SLIDE 1 — DARK HERO COVER
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, BG_DARK)
    # Decorative subtle top & left bars
    add_rect(s1, 0, 0, SLIDE_W, 0.08, TEAL_BRIGHT)
    add_rect(s1, 0, 0.08, 0.12, SLIDE_H - 0.08, RGBColor(13, 148, 136))

    add_pill(s1, 0.72, 0.72, 4.15, 0.34, "FAST-NUCES ISLAMABAD  ·  AI2002 FALL 2026",
             RGBColor(16, 52, 74), TEAL_BRIGHT, font_size=9.5, mono=True)

    add_text(s1, 0.72, 1.32, 6.2, 1.35, "DermAssist AI", size=44, color=ICE_WHITE, bold=True)
    add_text(s1, 0.72, 2.22, 6.0, 0.90,
             "Dermoscopic Skin Lesion Classification\n& Clinical Risk Assessment System",
             size=19, color=TEAL_BRIGHT, bold=True)
    add_text(s1, 0.72, 3.25, 5.8, 0.85,
             "Path A: Software-Based AI Project  ·  MobileNetV2 Two-Stage Transfer Learning, "
             "Grad-CAM Saliency, 3D Dermatology Studio & Live Streamlit Cloud Deployment.",
             size=12, color=ICE_MUTED)

    # Hero quick telemetry strip on cover
    cov_stats = [("81.88%", "Test Accuracy"), ("0.9469", "Macro ROC-AUC"), ("~55 ms", "CPU Latency")]
    for i, (v, l) in enumerate(cov_stats):
        cx = 0.72 + i * 1.92
        add_card(s1, cx, 4.30, 1.78, 0.92, dark=True, accent_top=TEAL_BRIGHT if i < 2 else CYAN_BRIGHT)
        add_text(s1, cx + 0.12, 4.44, 1.54, 0.38, v, size=18, color=ICE_WHITE, bold=True, mono=True)
        add_text(s1, cx + 0.12, 4.84, 1.54, 0.26, l, size=9.0, color=ICE_MUTED)

    # Team monogram cards along bottom-left
    team_cover = [("AM", "Abdullah Mohzar", "24i3124"), ("SS", "Sarim Saeed", "24i3069"), ("TU", "Taaha Urfan", "24i3083")]
    for i, (ini, nm, rl) in enumerate(team_cover):
        tx = 0.72 + i * 1.98
        add_card(s1, tx, 5.58, 1.86, 0.96, dark=True)
        add_pill(s1, tx + 0.12, 5.74, 0.42, 0.38, ini, RGBColor(16, 68, 78), TEAL_BRIGHT, font_size=10, mono=True)
        add_text(s1, tx + 0.62, 5.72, 1.18, 0.34, nm, size=9.2, color=ICE_WHITE, bold=True)
        add_text(s1, tx + 0.62, 6.08, 1.18, 0.26, rl, size=8.5, color=ICE_MUTED, mono=True)

    # Right showcase framed screenshot of new Dark Mode UI
    hero_img = FIGURES_DIR / "ui_hero_new.png"
    if not hero_img.exists():
        hero_img = FIGURES_DIR / "ui_dark_mode.png"
    add_card(s1, 6.90, 0.88, 5.85, 5.66, dark=True, accent_top=CYAN_BRIGHT)
    add_pill(s1, 7.12, 1.08, 2.75, 0.28, "LIVE STREAMLIT CLOUD INTERFACE",
             RGBColor(16, 52, 74), CYAN_BRIGHT, font_size=8.5, mono=True)
    add_picture_fit(s1, hero_img, 7.06, 1.48, 5.53, 3.80, frame=False)
    add_text(s1, 7.12, 5.42, 5.40, 0.92,
             "Interactive 3D Full-Body Dermatological Atlas, 3D Skin Layers Simulator, "
             "Grad-CAM heatmaps, and conservative clinical triage in Light & Dark Mode.",
             size=10.5, color=ICE_MUTED)

    add_text(s1, 0.72, 6.95, 11.9, 0.30,
             "Live App: https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/   ·   GitHub: T-Urfan/DERMATOLOGY_ASSISTANT",
             size=8.8, color=TEAL_BRIGHT, mono=True)

    # =======================================================================
    # SLIDE 2 — THE REAL-WORLD HEALTHCARE CHALLENGE
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(s2, 2, "01 · PROBLEM DEFINITION", "The Real-World Healthcare Challenge",
               "Why dermatoscopic triage is a critical bottleneck in primary care and community clinics.")

    prob_cards = [
        ("5M+ Cases / Yr", "Surging Skin Cancer Burden",
         "Over five million new skin cancer cases are treated annually worldwide, overwhelming dermatology referral pipelines.", TEAL),
        ("~1% → Majority", "Disproportionate Melanoma Lethality",
         "Cutaneous melanoma represents ~1% of skin cancers yet drives the vast majority of skin cancer-related mortality.", CORAL),
        ("50% – 65%", "Primary Care Diagnostic Concordance",
         "Non-specialist general practitioners often miss subtle pigment network cues on early-stage malignant lesions.", AMBER),
        ("Multi-Month", "Specialist Dermoscopy Waitlists",
         "Severe dermatologist scarcity delays physical evaluation, letting early curable lesions progress silently.", CYAN),
    ]
    for idx, (val, lbl, desc, acc) in enumerate(prob_cards):
        col, row = idx % 2, idx // 2
        cx = 0.65 + col * 6.18
        cy = 1.72 + row * 2.48
        add_card(s2, cx, cy, 5.85, 2.18, accent_left=acc)
        add_text(s2, cx + 0.32, cy + 0.24, 5.30, 0.56, val, size=28, color=acc, bold=True)
        add_text(s2, cx + 0.32, cy + 0.86, 5.30, 0.34, lbl, size=14, color=NAVY, bold=True)
        add_text(s2, cx + 0.32, cy + 1.26, 5.30, 0.76, desc, size=11.5, color=SLATE_700)

    # =======================================================================
    # SLIDE 3 — CLINICAL & ENGINEERING MOTIVATION
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(s3, 3, "02 · MOTIVATION", "Clinical & Engineering Motivation",
               "Early detection transforms survival odds; lightweight vision AI brings triage to the point of care.")

    # Left: Visual Survival Gap Comparison Card
    add_card(s3, 0.65, 1.72, 5.35, 5.00, accent_top=TEAL)
    add_pill(s3, 0.92, 1.98, 2.45, 0.28, "THE CURABILITY WINDOW", TEAL_TINT, TEAL, font_size=8.8, mono=True)
    add_text(s3, 0.92, 2.38, 4.80, 0.44, "5-Year Melanoma Survival Rate", size=16, color=NAVY, bold=True)

    # Early bar (>99%)
    add_text(s3, 0.92, 3.04, 3.20, 0.30, "Localized / Early Detection", size=11.5, color=SLATE_700, bold=True)
    add_text(s3, 4.45, 3.00, 1.25, 0.34, "> 99%", size=16, color=TEAL, bold=True, align=PP_ALIGN.RIGHT, mono=True)
    add_rect(s3, 0.92, 3.40, 4.78, 0.34, SURFACE_SOFT, rounded=True)
    add_rect(s3, 0.92, 3.40, 4.72, 0.34, TEAL, rounded=True)

    # Metastatic bar (35%)
    add_text(s3, 0.92, 4.04, 3.20, 0.30, "Delayed / Distant Metastasis", size=11.5, color=SLATE_700, bold=True)
    add_text(s3, 4.45, 4.00, 1.25, 0.34, "~35%", size=16, color=CORAL, bold=True, align=PP_ALIGN.RIGHT, mono=True)
    add_rect(s3, 0.92, 4.40, 4.78, 0.34, SURFACE_SOFT, rounded=True)
    add_rect(s3, 0.92, 4.40, 1.68, 0.34, CORAL, rounded=True)

    add_card(s3, 0.92, 5.06, 4.78, 1.38, fill_override=CORAL_TINT, border_override=RGBColor(252, 165, 165))
    add_text(s3, 1.12, 5.20, 4.38, 0.28, "Clinical Mandate", size=11.5, color=CORAL, bold=True)
    add_text(s3, 1.12, 5.50, 4.38, 0.80,
             "Every week saved in triaging suspicious pigmented lesions directly improves patient prognosis.",
             size=11, color=SLATE_700)

    # Right: 3 stacked engineering cards
    mot_cards = [
        ("01", "Microscopic Visual Pattern Recognition",
         "Convolutional neural networks detect subtle pigment reticulation, blue-white veils, and atypical vascular structures invisible to unaided vision.", TEAL),
        ("02", "Zero-GPU Edge Deployment (~55 ms CPU)",
         "MobileNetV2 (9.98 MB) runs instantaneously on clinic laptops and free cloud CPUs without expensive hospital GPU servers.", CYAN),
        ("03", "Conservative Referral & Fewer Unnecessary Biopsies",
         "Separates routine benign moles from urgent referrals while enforcing explicit uncertainty warnings and dermatologist oversight.", NAVY),
    ]
    for i, (num, hdr, body, acc) in enumerate(mot_cards):
        my = 1.72 + i * 1.72
        add_card(s3, 6.28, my, 6.40, 1.54, accent_left=acc)
        add_pill(s3, 6.56, my + 0.22, 0.46, 0.34, num, SURFACE_SOFT, acc, font_size=10.5, mono=True)
        add_text(s3, 7.14, my + 0.22, 5.34, 0.34, hdr, size=13.5, color=NAVY, bold=True)
        add_text(s3, 6.56, my + 0.66, 5.92, 0.78, body, size=10.8, color=SLATE_700)

    # =======================================================================
    # SLIDE 4 — DARK HERO: PROPOSED SOLUTION
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(s4, 4, "03 · PROPOSED SOLUTION", "DermAssist AI Platform Overview",
               "An end-to-end clinical decision-support pipeline built for transparent, leak-free skin lesion triage.", dark=True)

    sol_cards = [
        ("01", "Real-Time 7-Class Dermoscopic Triage",
         "Ingests JPG/PNG dermoscopic photos through an integrity gate and outputs calibrated probabilities across all 7 HAM10000 categories in ~55 ms.", TEAL_BRIGHT),
        ("02", "MobileNetV2 Two-Stage Transfer Learning",
         "Adapts ImageNet1K_V2 visual filters via Stage 1 head warmup (Ep 1–5) and Stage 2 differential fine-tuning (Ep 6–25) with smoothed class weights.", CYAN_BRIGHT),
        ("03", "Zero-Leakage Lesion-Grouped Splitting",
         "Enforces strict StratifiedGroupKFold partitioning on patient lesion_id (6,678 / 1,323 / 2,014) guaranteeing 0.0% cross-split contamination.", TEAL_BRIGHT),
        ("04", "Explainable & Safety-First Clinical UX",
         "Combines Grad-CAM visual attention overlays, P(MEL) ≥ 0.30 conservative referral alerts, 3 interactive 3D models, and Light/Dark Mode.", CORAL_BRIGHT),
    ]
    for idx, (num, title, desc, acc) in enumerate(sol_cards):
        col, row = idx % 2, idx // 2
        cx = 0.65 + col * 6.18
        cy = 1.72 + row * 2.52
        add_card(s4, cx, cy, 5.85, 2.24, dark=True, accent_top=acc)
        add_pill(s4, cx + 0.24, cy + 0.24, 0.48, 0.32, num, RGBColor(18, 52, 76), acc, font_size=10, mono=True)
        add_text(s4, cx + 0.84, cy + 0.24, 4.78, 0.36, title, size=14, color=ICE_WHITE, bold=True)
        add_text(s4, cx + 0.24, cy + 0.74, 5.36, 1.30, desc, size=11.5, color=ICE_MUTED)

    # =======================================================================
    # SLIDE 5 — OBJECTIVES & SUCCESS CRITERIA (3x2 GRID)
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(s5, 5, "04 · OBJECTIVES", "Project Objectives & Measurable Criteria",
               "Six concrete engineering deliverables mapped directly to AI2002 Path A evaluation criteria.")

    objs = [
        ("01", "Leak-Free Data Curation", "Partition 10,015 HAM10000 images strictly by 7,470 unique lesion_ids with 0% overlap.", TEAL),
        ("02", "Lightweight CNN Training", "Train MobileNetV2 with BN/Dropout head and inverse-frequency loss for class imbalance.", CYAN),
        ("03", "Rigorous Sealed Evaluation", "Report Accuracy, Balanced Acc, Macro F1, OvR ROC-AUC, and confusion matrix on N=2,014.", NAVY),
        ("04", "Interactive Clinical Web App", "Deploy 5-page Streamlit Cloud app with Grad-CAM, Plotly charts, 3D Studio & Dark Mode.", TEAL),
        ("05", "Automated QA & Robustness", "Verify 77 pytest unit/edge tests, 23 QA checks, concurrency safety, and external ISIC data.", GREEN),
        ("06", "Strict Scientific Honesty", "Audit melanoma false negatives transparently without inflating or fabricating metrics.", CORAL),
    ]
    for idx, (num, hdr, desc, acc) in enumerate(objs):
        col, row = idx % 3, idx // 3
        cx = 0.65 + col * 4.10
        cy = 1.72 + row * 2.52
        add_card(s5, cx, cy, 3.84, 2.24, accent_top=acc)
        add_pill(s5, cx + 0.22, cy + 0.24, 0.50, 0.32, num, SURFACE_SOFT, acc, font_size=10, mono=True)
        add_text(s5, cx + 0.22, cy + 0.68, 3.40, 0.36, hdr, size=13.5, color=NAVY, bold=True)
        add_text(s5, cx + 0.22, cy + 1.08, 3.40, 1.02, desc, size=10.8, color=SLATE_700)

    # =======================================================================
    # SLIDE 6 — DATASET OVERVIEW: HAM10000
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(s6, 6, "05 · DATASET", "Dataset Overview: HAM10000 Benchmark",
               "Multi-source dermatoscopic benchmark from Medical University of Vienna & University of Queensland.")

    ds_tiles = [
        ("10,015", "Dermoscopic Images", "7 pigmented lesion classes", TEAL),
        ("7,470", "Unique Lesions", "Grouped strictly by lesion_id", CYAN),
        ("53.3%", "Histopathology Verified", "37% follow-up · 9% consensus", NAVY),
        ("0.0%", "Patient Data Leakage", "6,678 train · 1,323 val · 2,014 test", GREEN),
    ]
    for i, (v, l, sub, acc) in enumerate(ds_tiles):
        add_stat_tile(s6, 0.65 + i * 3.06, 1.66, 2.86, 1.54, v, l, sub, accent=acc, val_size=24)

    # Full-width framed pipeline diagram below (natural wide 2.35:1 ratio!)
    add_picture_fit(s6, ASSETS_DIR / "data_pipeline.png", 0.65, 3.40, 12.03, 3.46, frame=True)

    # =======================================================================
    # SLIDE 7 — SEVEN DIAGNOSTIC CATEGORIES (SPECIMEN DECK)
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(s7, 7, "06 · CLINICAL TAXONOMY", "Seven Diagnostic Cutaneous Categories",
               "Stratified into 3 High-Priority Malignant / Pre-Malignant classes and 4 Routine Follow-Up classes.")

    pc = METRICS["per_class"]
    add_pill(s7, 0.65, 1.56, 3.35, 0.28, "HIGH-PRIORITY REFERRAL TIER (3)", CORAL_TINT, CORAL, font_size=8.8, mono=True)
    hi_cls = [
        ("MEL", f"AUC {pc['mel']['roc_auc']:.3f} · 11.1%", "Melanoma",
         "Malignant melanocytic neoplasm with irregular pigment network and high metastasis risk. Urgent excision advised."),
        ("BCC", f"AUC {pc['bcc']['roc_auc']:.3f} · 5.1%", "Basal Cell Carcinoma",
         "Most common skin cancer; pearly border and arborizing vessels; locally invasive if untreated."),
        ("AKIEC", f"AUC {pc['akiec']['roc_auc']:.3f} · 3.3%", "Actinic Keratoses / Bowen's",
         "UV-induced pre-malignant squamous carcinoma in situ; rough scaly plaque requiring dermatology care."),
    ]
    for i, (code, meta, name, desc) in enumerate(hi_cls):
        cx = 0.65 + i * 4.10
        add_card(s7, cx, 1.94, 3.84, 2.10, accent_top=CORAL)
        add_pill(s7, cx + 0.18, 2.12, 0.78, 0.28, code, CORAL_TINT, CORAL, font_size=9.5, mono=True)
        add_text(s7, cx + 1.05, 2.14, 2.60, 0.26, meta, size=9.0, color=SLATE_500, align=PP_ALIGN.RIGHT, mono=True)
        add_text(s7, cx + 0.18, 2.50, 3.48, 0.34, name, size=13.5, color=NAVY, bold=True)
        add_text(s7, cx + 0.18, 2.88, 3.48, 1.04, desc, size=10.2, color=SLATE_700)

    add_pill(s7, 0.65, 4.24, 3.45, 0.28, "STANDARD ROUTINE FOLLOW-UP TIER (4)", CYAN_TINT, CYAN, font_size=8.8, mono=True)
    lo_cls = [
        ("NV", f"AUC {pc['nv']['roc_auc']:.3f} · 66.9%", "Melanocytic Nevi",
         "Common benign moles with symmetric pigment grids; majority class in HAM10000."),
        ("BKL", f"AUC {pc['bkl']['roc_auc']:.3f} · 11.0%", "Benign Keratosis",
         "Seborrheic keratoses & solar lentigines; stuck-on benign epidermal growths."),
        ("DF", f"AUC {pc['df']['roc_auc']:.3f} · 1.1%", "Dermatofibroma",
         "Firm benign dermal nodules with central white scar-like patch; rarest class."),
        ("VASC", f"AUC {pc['vasc']['roc_auc']:.3f} · 1.4%", "Vascular Lesions",
         "Cherry angiomas & angiokeratomas with red/purple lacunae; benign."),
    ]
    for i, (code, meta, name, desc) in enumerate(lo_cls):
        cx = 0.65 + i * 3.06
        add_card(s7, cx, 4.62, 2.86, 2.22, accent_top=TEAL if i % 2 == 0 else CYAN)
        add_pill(s7, cx + 0.16, 4.80, 0.68, 0.26, code, CYAN_TINT, CYAN, font_size=9.0, mono=True)
        add_text(s7, cx + 0.88, 4.82, 1.82, 0.24, meta, size=8.0, color=SLATE_500, align=PP_ALIGN.RIGHT, mono=True)
        add_text(s7, cx + 0.16, 5.16, 2.54, 0.32, name, size=12.5, color=NAVY, bold=True)
        add_text(s7, cx + 0.16, 5.52, 2.54, 1.20, desc, size=9.8, color=SLATE_700)

    # =======================================================================
    # SLIDE 8 — DATA PREPROCESSING & QUALITY GATE
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(s8, 8, "07 · PREPROCESSING", "Deterministic Preprocessing & QA Gate",
               "Identical input transformation across training evaluation and live inference prevents train/serve skew.")

    prep_steps = [
        ("01", "Integrity Gate", "Validates JPG/PNG decode, enforces ≥64×64 px dimensions, rejects corrupt & blank frames.", TEAL),
        ("02", "Alpha Composite", "Converts RGBA/LA transparent images onto clean white canvas to avoid black border artifacts.", CYAN),
        ("03", "Bilinear 224×224", "Rescales all dermoscopic inputs deterministically to 3 × 224 × 224 RGB tensors.", NAVY),
        ("04", "ImageNet Z-Score", "Scales uint8 [0,255] → [0,1] then normalizes μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225].", TEAL),
    ]
    for i, (num, title, desc, acc) in enumerate(prep_steps):
        px = 0.65 + i * 3.08
        add_card(s8, px, 1.80, 2.80, 2.70, accent_top=acc)
        add_pill(s8, px + 0.20, 2.02, 0.50, 0.34, num, SURFACE_SOFT, acc, font_size=10.5, mono=True)
        add_text(s8, px + 0.20, 2.48, 2.40, 0.36, title, size=14, color=NAVY, bold=True)
        add_text(s8, px + 0.20, 2.90, 2.40, 1.44, desc, size=10.8, color=SLATE_700)
        if i < 3:
            add_text(s8, px + 2.80, 2.95, 0.28, 0.40, "→", size=18, color=TEAL, bold=True, align=PP_ALIGN.CENTER)

    # Bottom banner: Training-Only Augmentation Card
    add_card(s8, 0.65, 4.82, 12.03, 1.98, accent_left=TEAL)
    add_pill(s8, 0.95, 5.04, 2.85, 0.28, "TRAINING-ONLY AUGMENTATIONS", TEAL_TINT, TEAL, font_size=8.8, mono=True)
    add_text(s8, 0.95, 5.42, 11.4, 0.36, "Applied strictly on the training split to improve rotational & lighting invariance", size=12.5, color=NAVY, bold=True)
    aug_pills = [
        ("Random Horizontal Flip (p=0.5)", 0.95, 2.65),
        ("Random Vertical Flip (p=0.5)", 3.74, 2.50),
        ("Random Rotation (±20°)", 6.38, 2.25),
        ("Mild Color Jitter (Brightness/Contrast)", 8.77, 3.55),
    ]
    for txt, ax, aw in aug_pills:
        add_pill(s8, ax, 5.96, aw, 0.44, txt, SURFACE_SOFT, NAVY, font_size=10.0)

    # =======================================================================
    # SLIDE 9 — MOBILENETV2 ARCHITECTURE + 3D FLOW VISUAL
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(s9, 9, "08 · MODEL ARCHITECTURE", "MobileNetV2 Neural Network Architecture",
               "Selected for high representational efficiency, 8–9× lower MAC cost, and instant CPU deployment.")

    arch_stats = [
        ("2.55M", "Total Parameters", "Backbone + 256-unit head", TEAL),
        ("9.98 MB", "Checkpoint Size", "Compact cloud & edge footprint", CYAN),
        ("224 × 224", "Input Resolution", "3-channel RGB tensor", NAVY),
        ("~55 ms", "Mean CPU Latency", "18.2 img/s single-image", GREEN),
    ]
    for i, (v, l, sub, acc) in enumerate(arch_stats):
        add_stat_tile(s9, 0.65 + i * 3.06, 1.62, 2.86, 1.38, v, l, sub, accent=acc, val_size=22)

    # Left: 3 compact mechanic cards
    mechs = [
        ("Depthwise Separable Convolutions", "Factorizes 3×3 spatial filtering from 1×1 channel projection, reducing multiply-accumulate ops by 8–9×.", TEAL),
        ("Inverted Residual Blocks", "Connects narrow bottleneck layers with residual skips, minimizing peak activation memory.", CYAN),
        ("Linear Bottlenecks", "Omits non-linear ReLU inside narrow projection layers so fine pigment manifolds do not collapse.", NAVY),
    ]
    for i, (title, desc, acc) in enumerate(mechs):
        my = 3.22 + i * 1.24
        add_card(s9, 0.65, my, 5.65, 1.12, accent_left=acc)
        add_text(s9, 0.88, my + 0.14, 5.25, 0.30, title, size=12.5, color=NAVY, bold=True)
        add_text(s9, 0.88, my + 0.46, 5.25, 0.58, desc, size=10.0, color=SLATE_700)

    # Right: Interactive 3D Dermoscope -> MobileNetV2 visual
    add_picture_fit(s9, FIGURES_DIR / "ui_3d_dermoscope.png", 6.55, 3.22, 6.13, 3.60, frame=True, dark=True)

    # =======================================================================
    # SLIDE 10 — TWO-STAGE TRANSFER LEARNING PROTOCOL
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(s10, 10, "09 · TRANSFER LEARNING", "Two-Stage Transfer Learning Protocol",
               "Gradual unfreezing preserves ImageNet1K_V2 edge/texture priors while specializing filters to dermoscopy.")

    # Stage 1 Card
    add_card(s10, 0.65, 1.72, 5.85, 3.62, accent_top=TEAL)
    add_pill(s10, 0.90, 1.96, 1.65, 0.30, "STAGE 1  ·  EP 1–5", TEAL_TINT, TEAL, font_size=9.2, mono=True)
    add_text(s10, 0.90, 2.34, 5.35, 0.40, "Classifier Head Warmup", size=17, color=NAVY, bold=True)
    add_text(s10, 0.90, 2.76, 5.35, 0.48, "Stabilizes newly initialized classifier weights before exposing deep convolutional filters to gradients.", size=10.8, color=SLATE_700)
    add_kv_box(s10, 0.90, 3.38, 2.58, 0.78, "Backbone Status", "100% Frozen")
    add_kv_box(s10, 3.64, 3.38, 2.58, 0.78, "Trainable Params", "330,247")
    add_kv_box(s10, 0.90, 4.30, 2.58, 0.78, "Optimizer & LR", "AdamW · 3e-4")
    add_kv_box(s10, 3.64, 4.30, 2.58, 0.78, "LR Schedule", "Cosine Annealing")

    # Stage 2 Card
    add_card(s10, 6.83, 1.72, 5.85, 3.62, accent_top=CYAN)
    add_pill(s10, 7.08, 1.96, 1.85, 0.30, "STAGE 2  ·  EP 6–25", CYAN_TINT, CYAN, font_size=9.2, mono=True)
    add_text(s10, 7.08, 2.34, 5.35, 0.40, "End-to-End Fine-Tuning", size=17, color=NAVY, bold=True)
    add_text(s10, 7.08, 2.76, 5.35, 0.48, "Unfreezes full MobileNetV2 with lower backbone LR to adapt filters to pigment networks & vasculature.", size=10.8, color=SLATE_700)
    add_kv_box(s10, 7.08, 3.38, 2.58, 0.78, "Backbone Status", "Full Unfrozen")
    add_kv_box(s10, 9.82, 3.38, 2.58, 0.78, "Trainable Params", "2,554,119")
    add_kv_box(s10, 7.08, 4.30, 2.58, 0.78, "Differential LRs", "5e-5 / 2e-4")
    add_kv_box(s10, 9.82, 4.30, 2.58, 0.78, "Loss Regularization", "Label Smooth 0.05")

    # Bottom Custom Classifier Head Strip
    add_card(s10, 0.65, 5.56, 12.03, 1.24, dark=True, accent_left=TEAL_BRIGHT)
    add_text(s10, 0.95, 5.72, 11.4, 0.30, "CUSTOM REGULARIZED CLASSIFICATION HEAD", size=9.5, color=TEAL_BRIGHT, bold=True, mono=True)
    add_text(s10, 0.95, 6.08, 11.4, 0.48,
             "GlobalAvgPool (1280)   →   Dropout(0.30)   →   Linear(1280 → 256)   →   BatchNorm1d   →   ReLU   →   Dropout(0.21)   →   Linear(256 → 7)",
             size=11.5, color=ICE_WHITE, bold=True, mono=True)

    # =======================================================================
    # SLIDE 11 — TRAINING METHODOLOGY & CONVERGENCE CURVES
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(s11, 11, "10 · TRAINING PROTOCOL", "Training Methodology & Convergence Curves",
               "25-epoch GPU training with imbalance-aware loss and Validation Macro F1 checkpoint selection.")

    hp_cards = [
        ("Batch 32 · T4 GPU", "Optimization", "AdamW (wd=1e-4) across 25 epochs", TEAL),
        ("Sqrt Inv-Freq", "Imbalance Loss", "Cross-Entropy + 0.05 label smoothing", CYAN),
        ("Val Macro F1", "Model Selection", "Prevents 67% NV majority bias", NAVY),
        ("Patience = 5", "Early Stopping", "Guards against late overfitting", GREEN),
    ]
    for i, (v, l, sub, acc) in enumerate(hp_cards):
        add_stat_tile(s11, 0.65 + i * 3.06, 1.62, 2.86, 1.44, v, l, sub, accent=acc, val_size=18)

    # Wide training_curves.png (2684x778 = 3.45:1) fits cleanly across bottom!
    add_picture_fit(s11, REPORTS_DIR / "training_curves.png", 0.65, 3.24, 12.03, 3.62, frame=True)

    # =======================================================================
    # SLIDE 12 — DECOUPLED 4-LAYER SYSTEM ARCHITECTURE
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(s12, 12, "11 · SYSTEM DESIGN", "Decoupled 4-Layer System Architecture",
               "Clean separation of presentation, inference engine, model artifacts, and automated verification.")

    add_picture_fit(s12, ASSETS_DIR / "system_architecture.png", 0.65, 1.58, 12.03, 4.44, frame=True)

    layers = [
        ("Layer 1 · Presentation", "5-page Streamlit UI, 3D Studio & Dark Mode", TEAL),
        ("Layer 2 · Service & Safety", "Thread-locked inference, Grad-CAM & triage", CYAN),
        ("Layer 3 · PyTorch Engine", "MobileNetV2 weights (9.98 MB) + preprocessing", NAVY),
        ("Layer 4 · QA & CI Tests", "77 pytest tests + 23 QA latency checks", GREEN),
    ]
    for i, (t, s, acc) in enumerate(layers):
        lx = 0.65 + i * 3.06
        add_card(s12, lx, 6.14, 2.86, 0.78, accent_left=acc)
        add_text(s12, lx + 0.18, 6.21, 2.58, 0.26, t, size=10.2, color=NAVY, bold=True)
        add_text(s12, lx + 0.18, 6.48, 2.58, 0.36, s, size=8.6, color=SLATE_500)

    # =======================================================================
    # SLIDE 13 — DARK SHOWCASE: LIVE WEB UI & 3D STUDIO
    # =======================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(s13, 13, "12 · STREAMLIT INTERFACE", "Interactive Web UI & 3D Dermatology Studio",
               "Card-first clinical interface deployed live on Streamlit Cloud with Light & Midnight Dark Mode.", dark=True)

    ui_panels = [
        (FIGURES_DIR / "ui_analysis.png", "Live Screening & Confidence Gauge",
         "JPG/PNG uploader + 7 held-out HAM10000 samples with instant triage cards.", TEAL_BRIGHT),
        (FIGURES_DIR / "ui_gradcam.png", "Grad-CAM Spatial Attention",
         "Visualizes backbone.features[-1] saliency directly over the input lesion.", CYAN_BRIGHT),
        (FIGURES_DIR / "ui_3d_skin_layers.png", "3D Skin Layers & Invasion Depth",
         "Interactive HTML5 3D canvas alongside 3D Human Body Atlas & Dermoscope flow.", TEAL_BRIGHT),
    ]
    for i, (img_p, cap, desc, acc) in enumerate(ui_panels):
        ux = 0.65 + i * 4.10
        add_card(s13, ux, 1.66, 3.84, 4.46, dark=True, accent_top=acc)
        add_picture_fit(s13, img_p, ux + 0.14, 1.84, 3.56, 3.05, frame=False)
        add_text(s13, ux + 0.18, 5.02, 3.48, 0.32, cap, size=12.5, color=ICE_WHITE, bold=True)
        add_text(s13, ux + 0.18, 5.36, 3.48, 0.66, desc, size=9.8, color=ICE_MUTED)

    # Feature chips row along bottom
    feat_chips = [
        ("@st.cache_resource Zero-Lag Load", 0.65, 2.85),
        ("Thread-Locked Grad-CAM Concurrency", 3.68, 3.05),
        ("Midnight Clinical Dark Mode", 6.91, 2.60),
        ("JSON Clinical Summary Export", 9.69, 2.99),
    ]
    for txt, fx, fw in feat_chips:
        add_pill(s13, fx, 6.32, fw, 0.44, txt, RGBColor(16, 48, 72), TEAL_BRIGHT, font_size=9.5, mono=True)

    # =======================================================================
    # SLIDE 14 — PREDICTION WORKFLOW & REFERRAL STRATIFICATION
    # =======================================================================
    s14 = prs.slides.add_slide(blank)
    add_chrome(s14, 14, "13 · CLINICAL TRIAGE", "Prediction Workflow & Referral Stratification",
               "Conservative safety rules decouple raw argmax predictions from clinical escalation cues.")

    add_picture_fit(s14, ASSETS_DIR / "workflow.png", 0.65, 1.60, 12.03, 3.12, frame=True)

    tiers = [
        ("TIER 1 · URGENT SPECIALIST CUE", "High-Priority Escalation",
         "Triggered for MEL, BCC, AKIEC, or whenever P(MEL) ≥ 30% (override) or combined high-risk sum ≥ 40%.",
         CORAL, CORAL_TINT),
        ("TIER 2 · INCONCLUSIVE / REVIEW", "Low-Margin Uncertainty Gate",
         "Triggered when top-1 probability < 50% or top-1 vs top-2 margin < 15%. Prompts professional dermoscopy.",
         AMBER, AMBER_TINT),
        ("TIER 3 · STANDARD FOLLOW-UP", "Routine Benign Guidance",
         "High-confidence benign prediction (NV, BKL, DF, VASC) below all melanoma/high-risk safety thresholds.",
         CYAN, CYAN_TINT),
    ]
    for i, (tag, title, desc, acc, tint) in enumerate(tiers):
        tx = 0.65 + i * 4.10
        add_card(s14, tx, 4.92, 3.84, 1.94, accent_top=acc)
        add_pill(s14, tx + 0.18, 5.10, 3.48, 0.28, tag, tint, acc, font_size=8.4, mono=True)
        add_text(s14, tx + 0.18, 5.46, 3.48, 0.30, title, size=13, color=NAVY, bold=True)
        add_text(s14, tx + 0.18, 5.78, 3.48, 0.96, desc, size=10.0, color=SLATE_700)

    # =======================================================================
    # SLIDE 15 — DARK HERO: QUANTITATIVE BENCHMARKS + ROC CURVES
    # =======================================================================
    s15 = prs.slides.add_slide(blank)
    add_chrome(s15, 15, "14 · SEALED EVALUATION", "Quantitative Benchmarks on Sealed Test Set",
               f"Evaluated strictly on N = {n_test:,} untouched test images with zero patient lesion_id overlap.", dark=True)

    kpi_hero = [
        (f"{acc_pct:.2f}%", "Overall Accuracy", f"Weighted F1: {wf1_pct:.2f}%", TEAL_BRIGHT),
        (f"{auc_val:.4f}", "Macro OvR ROC-AUC", "Every class > 0.90 AUC", CYAN_BRIGHT),
        (f"{bal_pct:.2f}%", "Balanced Accuracy", "Unweighted 7-class recall", TEAL_BRIGHT),
        (f"{mf1_pct:.2f}%", "Macro F1-Score", "Imbalance-sensitive score", CYAN_BRIGHT),
    ]
    for i, (v, l, sub, acc) in enumerate(kpi_hero):
        add_stat_tile(s15, 0.65 + i * 3.06, 1.62, 2.86, 1.54, v, l, sub, accent=acc, dark=True, val_size=26)

    # Bottom left: ROC curves chart; Bottom right: Verified per-class AUC summary card
    add_picture_fit(s15, REPORTS_DIR / "roc_curves.png", 0.65, 3.36, 5.95, 3.52, frame=True, dark=False)

    add_card(s15, 6.85, 3.36, 5.83, 3.52, dark=True, accent_left=TEAL_BRIGHT)
    add_pill(s15, 7.12, 3.56, 2.95, 0.28, "PER-CLASS ONE-VS-REST AUC", RGBColor(16, 52, 74), TEAL_BRIGHT, font_size=8.6, mono=True)
    pc = METRICS["per_class"]
    auc_rows = [
        ("AKIEC", "Actinic Keratoses", pc["akiec"]["roc_auc"], pc["akiec"]["recall"]),
        ("VASC", "Vascular Lesions", pc["vasc"]["roc_auc"], pc["vasc"]["recall"]),
        ("BCC", "Basal Cell Carcinoma", pc["bcc"]["roc_auc"], pc["bcc"]["recall"]),
        ("DF", "Dermatofibroma", pc["df"]["roc_auc"], pc["df"]["recall"]),
        ("NV", "Melanocytic Nevi", pc["nv"]["roc_auc"], pc["nv"]["recall"]),
        ("BKL", "Benign Keratosis", pc["bkl"]["roc_auc"], pc["bkl"]["recall"]),
        ("MEL", "Melanoma", pc["mel"]["roc_auc"], pc["mel"]["recall"]),
    ]
    for idx, (cd, nm, a_val, r_val) in enumerate(auc_rows):
        ry = 3.96 + idx * 0.40
        add_text(s15, 7.12, ry, 0.75, 0.30, cd, size=9.8, color=CORAL_BRIGHT if cd in ("MEL", "BCC", "AKIEC") else TEAL_BRIGHT, bold=True, mono=True)
        add_text(s15, 7.90, ry, 2.25, 0.30, nm, size=9.8, color=ICE_WHITE)
        add_text(s15, 10.18, ry, 1.10, 0.30, f"AUC {a_val:.3f}", size=9.5, color=CYAN_BRIGHT, bold=True, mono=True)
        add_text(s15, 11.35, ry, 1.15, 0.30, f"Rec {r_val*100:.1f}%", size=9.5, color=ICE_MUTED, align=PP_ALIGN.RIGHT, mono=True)

    # =======================================================================
    # SLIDE 16 — CONFUSION MATRIX & PER-CLASS BREAKDOWN
    # =======================================================================
    s16 = prs.slides.add_slide(blank)
    add_chrome(s16, 16, "15 · ERROR STRUCTURE", "Confusion Matrix & Per-Class Breakdown",
               "Strong diagonal discrimination across carcinomas and benign classes; main overlap in pigmented lesions.")

    add_picture_fit(s16, REPORTS_DIR / "confusion_matrix.png", 0.65, 1.62, 5.95, 5.24, frame=True)
    add_picture_fit(s16, REPORTS_DIR / "per_class_metrics.png", 6.82, 1.62, 5.86, 3.06, frame=True)

    add_card(s16, 6.82, 4.86, 5.86, 0.94, accent_left=TEAL)
    add_text(s16, 7.06, 4.94, 5.45, 0.28, "Strong Carcinoma & Vascular Sensitivity", size=11.5, color=NAVY, bold=True)
    add_text(s16, 7.06, 5.24, 5.45, 0.48, f"AKIEC reaches {pc['akiec']['recall']*100:.1f}% recall (AUC {pc['akiec']['roc_auc']:.3f}), BCC {pc['bcc']['recall']*100:.1f}% (AUC {pc['bcc']['roc_auc']:.3f}), NV {pc['nv']['recall']*100:.1f}%, and VASC {pc['vasc']['recall']*100:.1f}%.", size=9.8, color=SLATE_700)

    add_card(s16, 6.82, 5.92, 5.86, 0.94, accent_left=AMBER)
    add_text(s16, 7.06, 6.00, 5.45, 0.28, "Primary Confusion Cluster: MEL ↔ NV / BKL", size=11.5, color=NAVY, bold=True)
    add_text(s16, 7.06, 6.30, 5.45, 0.48, "Visual similarity among dark pigmented nevi, seborrheic keratoses, and early melanoma drives off-diagonal errors.", size=9.8, color=SLATE_700)

    # =======================================================================
    # SLIDE 17 — MELANOMA SAFETY & TRANSPARENCY AUDIT
    # =======================================================================
    s17 = prs.slides.add_slide(blank)
    add_chrome(s17, 17, "16 · CLINICAL SAFETY AUDIT", "Melanoma Sensitivity & Safety Transparency",
               "Honest error disclosure on confirmed melanomas in the untouched test partition.")

    mel_tp = mel["true_positives"]
    mel_fn = mel["false_negatives"]
    mel_tot = mel["total_actual_melanoma"]
    mel_rec = mel["sensitivity_recall"] * 100
    mel_t30_tp = mel.get("screening_threshold_030_tp", 137)
    mel_t30_rec = mel.get("screening_threshold_030_recall", 0.6171) * 100

    mel_tiles = [
        (f"{mel_tot}", "Confirmed Melanomas", "Actual MEL in sealed test set", NAVY),
        (f"{mel_tp} ({mel_rec:.1f}%)", "Argmax True Positives", "Standard top-1 recall (AUC 0.903)", TEAL),
        (f"{mel_t30_tp} ({mel_t30_rec:.1f}%)", "Triage Alert TP", "Flagged via P(MEL) ≥ 0.30 gate", AMBER),
        (f"{mel_fn}", "Argmax False Negatives", "Missed without specialist review", CORAL),
    ]
    for i, (v, l, sub, acc) in enumerate(mel_tiles):
        add_stat_tile(s17, 0.65 + i * 3.06, 1.66, 2.86, 1.68, v, l, sub, accent=acc, val_size=22)

    # Prominent Clinical Safety Verdict Banner
    add_card(s17, 0.65, 3.60, 12.03, 1.72, accent_left=CORAL, fill_override=CORAL_TINT, border_override=RGBColor(252, 165, 165))
    add_pill(s17, 0.95, 3.80, 2.75, 0.28, "CRITICAL CLINICAL AUDIT VERDICT", CORAL, ICE_WHITE, font_size=8.6, mono=True)
    add_text(s17, 0.95, 4.18, 11.4, 0.38, "The model cannot and must not be described as clinically validated or safe for autonomous diagnosis.", size=14, color=CORAL, bold=True)
    add_text(s17, 0.95, 4.58, 11.4, 0.60,
             f"Even with {acc_pct:.2f}% accuracy and {auc_val:.4f} Macro AUC, {mel_fn}/{mel_tot} melanomas were missed under standard argmax "
             f"({mel_tot - mel_t30_tp} under the P≥0.30 triage alert). In-person dermatoscopic evaluation remains mandatory for every lesion.",
             size=11.0, color=SLATE_700)

    # Bottom dual cards: Rare Class + Safety Guardrails
    add_card(s17, 0.65, 5.52, 5.85, 1.32, accent_left=AMBER)
    add_text(s17, 0.90, 5.64, 5.38, 0.30, "Rare-Class Scarcity Impact (DF)", size=12.5, color=NAVY, bold=True)
    add_text(s17, 0.90, 5.98, 5.38, 0.74, "Dermatofibroma (~1.1% prevalence, 22 test samples) yields 27.27% recall despite strong 0.9422 OvR ROC-AUC.", size=10.5, color=SLATE_700)

    add_card(s17, 6.83, 5.52, 5.85, 1.32, accent_left=TEAL)
    add_text(s17, 7.08, 5.64, 5.38, 0.30, "Deployed Safety Mitigations", size=12.5, color=NAVY, bold=True)
    add_text(s17, 7.08, 5.98, 5.38, 0.74, "Non-diagnostic banner on every screen, P(MEL)≥0.30 escalation override, uncertainty flag, and ABCDE checklist.", size=10.5, color=SLATE_700)

    # =======================================================================
    # SLIDE 18 — VERIFIED TESTING & TECHNICAL LIMITATIONS
    # =======================================================================
    s18 = prs.slides.add_slide(blank)
    add_chrome(s18, 18, "17 · QA & LIMITATIONS", "Automated Verification & Known Limitations",
               "Comprehensive reliability testing paired with transparent disclosure of engineering constraints.")

    # Left Column: Verified QA & External Validation
    add_pill(s18, 0.65, 1.60, 3.20, 0.28, "VERIFIED QA & ROBUSTNESS", GREEN_TINT, GREEN, font_size=8.8, mono=True)
    qa_items = [
        ("77 / 77 Passed", "Pytest Unit & Edge Suite", "Corrupt/spoofed files, EXIF, 4-thread concurrency, determinism.", GREEN),
        ("23 / 23 Passed", "Automated QA Benchmark", "100% pass rate · 55.02 ms mean CPU latency (18.17 img/s).", TEAL),
        ("73.3% / 100%", "External Unseen ISIC Test", "35 non-HAM10000 photos: 73.3% malignant recall, 100% benign specificity.", CYAN),
    ]
    for i, (val, lbl, desc, acc) in enumerate(qa_items):
        qy = 2.00 + i * 1.62
        add_card(s18, 0.65, qy, 5.85, 1.44, accent_left=acc)
        add_text(s18, 0.90, qy + 0.14, 2.25, 0.42, val, size=18, color=acc, bold=True, mono=True)
        add_text(s18, 3.15, qy + 0.18, 3.18, 0.32, lbl, size=12.5, color=NAVY, bold=True)
        add_text(s18, 0.90, qy + 0.66, 5.40, 0.66, desc, size=10.2, color=SLATE_700)

    # Right Column: 4 Known Limitations
    add_pill(s18, 6.83, 1.60, 2.95, 0.28, "KNOWN LIMITATIONS (4)", AMBER_TINT, AMBER, font_size=8.8, mono=True)
    lims = [
        ("Melanoma False Negatives", "100/222 missed at argmax (85 under P≥0.30); blocks autonomous screening.", CORAL),
        ("Severe Class Imbalance", "67% NV vs 1.1% DF depresses rare-class recall despite weighted loss.", AMBER),
        ("224×224 Downsampling", "Compresses fine pigment dots & streaks from 600×450 originals.", AMBER),
        ("Unfiltered Artifacts", "Body hair, air bubbles, rulers, and vignetting lack DullRazor filtering.", AMBER),
    ]
    for i, (lbl, desc, acc) in enumerate(lims):
        ly = 2.00 + i * 1.22
        add_card(s18, 6.83, ly, 5.85, 1.08, accent_left=acc)
        add_text(s18, 7.08, ly + 0.14, 5.40, 0.28, lbl, size=12, color=NAVY, bold=True)
        add_text(s18, 7.08, ly + 0.44, 5.40, 0.54, desc, size=9.8, color=SLATE_700)

    # =======================================================================
    # SLIDE 19 — ACTIONABLE TECHNICAL ROADMAP
    # =======================================================================
    s19 = prs.slides.add_slide(blank)
    add_chrome(s19, 19, "18 · FUTURE ROADMAP", "Actionable Technical Improvement Roadmap",
               "Four targeted upgrades designed specifically to close the melanoma sensitivity gap.")

    roadmap = [
        ("PHASE 01", "Focal Loss & Hard Mining",
         "Replace standard Cross-Entropy with Focal Loss (γ=2.0) to focus gradient updates on hard MEL vs. NV/BKL boundary cases.",
         "Target: +8–12% MEL Recall", TEAL),
        ("PHASE 02", "ROC-Calibrated Thresholds",
         "Optimize per-class operating thresholds on validation ROC curves to enforce ≥95% melanoma screening sensitivity.",
         "Target: ≥95% Triage Recall", CYAN),
        ("PHASE 03", "DullRazor Artifact Masking",
         "Integrate morphological hair, ruler, and vignette removal prior to CNN ingestion to eliminate spurious saliency.",
         "Target: Cleaner Grad-CAM", NAVY),
        ("PHASE 04", "Multi-Scale Model Ensemble",
         "Fuse MobileNetV2 with EfficientNet-B0 / ViT-B/16 at 384×384 resolution plus patient metadata (age, anatomical site).",
         "Target: Global Context", GREEN),
    ]
    for i, (ph, title, desc, impact, acc) in enumerate(roadmap):
        rx = 0.65 + i * 3.06
        add_card(s19, rx, 1.78, 2.86, 4.96, accent_top=acc)
        add_pill(s19, rx + 0.20, 2.04, 1.15, 0.30, ph, SURFACE_SOFT, acc, font_size=9.0, mono=True)
        add_text(s19, rx + 0.20, 2.52, 2.46, 0.62, title, size=14.5, color=NAVY, bold=True)
        add_text(s19, rx + 0.20, 3.24, 2.46, 2.40, desc, size=10.8, color=SLATE_700)
        add_pill(s19, rx + 0.20, 6.08, 2.46, 0.40, impact, TEAL_TINT if i % 2 == 0 else CYAN_TINT, acc, font_size=9.0, mono=True)

    # =======================================================================
    # SLIDE 20 — DARK HERO: CONCLUSION & LIVE DEMO
    # =======================================================================
    s20 = prs.slides.add_slide(blank)
    add_chrome(s20, 20, "19 · CONCLUSION", "Summary & Live Demonstration",
               "End-to-end leak-free medical AI pipeline — deployed, verified, and ready for live walkthrough.", dark=True)

    takeaways = [
        ("✓", "Complete End-to-End Lifecycle", "Raw HAM10000 curation → MobileNetV2 GPU fine-tuning → sealed evaluation → live cloud app.", TEAL_BRIGHT),
        ("✓", "Zero Patient Leakage Guarantee", "Strict lesion_id StratifiedGroupKFold splits (6,678 / 1,323 / 2,014) & honest MEL safety audit.", CYAN_BRIGHT),
        ("✓", "Interactive Clinical Experience", "5-page card-first UI, 3 interactive 3D models, Grad-CAM saliency, Dark Mode & ~55 ms CPU speed.", TEAL_BRIGHT),
        ("✓", "100% Automated QA Verification", "77/77 pytest unit & edge tests + 23/23 QA suite checks + 35-photo unseen external ISIC test.", CYAN_BRIGHT),
    ]
    for idx, (chk, hdr, desc, acc) in enumerate(takeaways):
        col, row = idx % 2, idx // 2
        cx = 0.65 + col * 6.18
        cy = 1.66 + row * 1.56
        add_card(s20, cx, cy, 5.85, 1.38, dark=True, accent_left=acc)
        add_pill(s20, cx + 0.24, cy + 0.22, 0.40, 0.36, chk, RGBColor(16, 62, 74), acc, font_size=12, mono=True)
        add_text(s20, cx + 0.76, cy + 0.22, 4.86, 0.34, hdr, size=13.5, color=ICE_WHITE, bold=True)
        add_text(s20, cx + 0.76, cy + 0.60, 4.86, 0.66, desc, size=10.2, color=ICE_MUTED)

    # Glowing Live Demo CTA Banner
    add_card(s20, 0.65, 4.92, 12.03, 1.88, dark=True, accent_top=TEAL_BRIGHT, fill_override=RGBColor(11, 34, 58))
    add_text(s20, 0.95, 5.10, 6.2, 0.48, "Thank You! Ready for Live Demo & Q&A", size=21, color=ICE_WHITE, bold=True)
    add_text(s20, 0.95, 5.64, 7.6, 0.32,
             "Live App:  https://dermatologyassistant-dugtopykk4yhxjf53ukyay.streamlit.app/",
             size=10.5, color=TEAL_BRIGHT, bold=True, mono=True)
    add_text(s20, 0.95, 6.02, 7.6, 0.32,
             "GitHub:    https://github.com/T-Urfan/DERMATOLOGY_ASSISTANT",
             size=10.5, color=CYAN_BRIGHT, mono=True)

    # Right team summary pills inside CTA banner
    for i, (ini, nm, rl) in enumerate(team_cover):
        ty = 5.14 + i * 0.50
        add_pill(s20, 8.95, ty, 0.42, 0.36, ini, RGBColor(16, 68, 78), TEAL_BRIGHT, font_size=9.5, mono=True)
        add_text(s20, 9.48, ty + 0.04, 2.95, 0.30, f"{nm}  ({rl})", size=10.5, color=ICE_WHITE, bold=True)

    out_pptx = REPORTS_DIR / "Dermatology_Assistant_Presentation.pptx"
    prs.save(out_pptx)
    print(f"Saved Aesthetic PPTX Presentation: {out_pptx}")
    return out_pptx


if __name__ == "__main__":
    create_presentation()
