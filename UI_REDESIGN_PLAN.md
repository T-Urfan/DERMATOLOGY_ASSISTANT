# UI/UX Redesign Implementation Plan
## Dermatology Assistant: Skin Lesion Classification & Risk Assessment System
**Stack:** Python 3.12 • Streamlit `1.67.0` • PyTorch (`MobileNetV2`) • Plotly `7.2.0` • HTML5/CSS3/JS (`st.components.v1.html`)

---

## 1. Phase 1 — Existing Architecture & Pipeline Audit

### 1.1 Existing Frontend & Backend Modules
- **Entry Point & Pages:**
  - `app.py` — Home / Landing dashboard
  - `pages/1_🔬_Lesion_Analysis.py` — Image ingestion, preview, live inference trigger, and results dashboard
  - `pages/2_📘_Model_Information.py` — Architecture, two-stage transfer learning, dataset & limitations
  - `pages/3_📊_Model_Performance.py` — Sealed test evaluation (`N = 2,014`), confusion matrix, ROC/training curves
  - `pages/4_ℹ️_About_Project.py` — Team credits, runtime stack telemetry, dataset citations
- **Styling & Shared UI Layer:**
  - `assets/style.css` — Custom CSS stylesheet injected into `.stApp`
  - `src/ui_components.py` — Shared chrome (`render_sidebar`, `render_header`, `render_disclaimer`, `render_footer`), Plotly chart renderer (`render_probability_chart`), triage card (`render_referral_card`), Grad-CAM generator (`generate_gradcam_overlay`), and KPI strip (`render_metrics_summary`)
  - `.streamlit/config.toml` — Light medical theme (`#0f2942` primary, `#f8fafc` canvas)
- **Preserved Core AI Pipeline (Unmodified):**
  - `src/model.py` (`SkinLesionMobileNetV2`, 2,554,119 params, weights in `models/best_model.pth`)
  - `src/preprocessing.py` (`validate_image_quality`, `preprocess_numpy`, ImageNet mean/std normalization, `224x224`)
  - `src/config.py` (`CLASS_MAP`: `akiec, bcc, bkl, df, mel, nv, vasc`; documented clinical descriptions & thresholds)
  - `src/prediction_service.py` (`load_cached_model`, `validate_uploaded_file`, `predict_lesion`)
  - Real benchmark metrics (`reports/test_metrics.json`, `classification_report.csv`, `training_history.csv`)

### 1.2 Technical Strategy for Advanced Visuals in Streamlit
Because Streamlit renders server-driven Python widgets inside a reactive layout container:
1. **Scoped Atmospheric Dark Hero + Crisp Light Workspace:** Use custom CSS (`assets/style.css`) plus a zero-dependency interactive HTML5 Canvas + CSS 3D `perspective(1000px)` component (`st.components.v1.html`) on the Landing Hero (`app.py`), creating an atmospheric midnight-navy focal section while keeping every clinical analysis, result, chart, and evaluation page in clean, high-contrast daylight surfaces.
2. **Offline-Safe, High-FPS Visual Engine:** Implement the 3D dermoscopic neural sphere and volumetric depth layers in pure vanilla Canvas 2D/3D spherical projection + CSS 3D transforms—zero external CDN script dependencies (such as uncached Three.js bundles) so it works offline on university laptops, deploys seamlessly on Streamlit Community Cloud, respects `@media (prefers-reduced-motion: reduce)`, and never delays PyTorch inference.
3. **Stateful Seamless Routing:** Build a sleek persistent top navigation bar using Streamlit's native `st.page_link` alongside a refined Linear/Stripe-inspired sidebar rail.

---

## 2. Phase 2 & 3 — Visual Identity, Color Tokens & Typography

| Token Role | Hex / Value | Usage |
|---|---|---|
| **Midnight Hero Surface** | `#061121` -> `#0c233c` -> `#0e3a4d` | Atmospheric dark Hero & 3D stage background |
| **Clinical Light Canvas** | `#f5f8fc` / `#ffffff` | Primary workspace, analysis, and dashboard surfaces |
| **Primary Navy Ink** | `#0f172a` / `#0f2942` | Display titles, headings, KPI figures |
| **Secondary Body Ink** | `#334155` / `#64748b` | Paragraphs, axis captions, metadata labels |
| **Medical Teal / Cyan Accent** | `#0d9488` / `#0891b2` | Interactive focuses, upload dropzone, neural accents |
| **Informational / Routine Cue** | `#0284c7` / `#0d9488` | Non-priority classes (`NV, BKL, DF, VASC`) — calm clinical blue/teal (never falsely reassuring) |
| **Specialist Assessment Cue** | `#dc2626` / `#b45309` | High-priority screening classes (`MEL, BCC, AKIEC`) — clearly labeled as screening cues, not confirmed diagnosis |

**Typography Pairing:**
- Display & Headings: `'Plus Jakarta Sans'`, `'Manrope'`
- UI & Clinical Prose: `'Inter'`
- Metric Codes & IDs: `'JetBrains Mono'` (`font-variant-numeric: tabular-nums`)

---

## 3. Phase 4 — 3D Visuals, Micro-Interactions & Motion Rules

1. **Interactive 3D Dermoscopic Neural Sphere (`render_hero_3d_widget`):**
   - Rendered inside the right half of the midnight-navy Hero banner via `st.components.v1.html`.
   - Features rotating 3D latitude/longitude neural nodes connected by depth-attenuated synaptic edges, mouse-reactive CSS 3D parallax rings, soft cyan/teal ambient lighting halos, and floating telemetry pills (`2.55M Params`, `81.88% Test Acc`, `~26 ms CPU`).
   - Built-in `prefers-reduced-motion` guard freezes orbital rotation cleanly to a sharp static 3D frame.
2. **Staggered Entrance & Micro-Interactions:**
   - Pure CSS `@keyframes fadeUp` staggered card entrances, `cubic-bezier(0.22, 1, 0.36, 1)` lift transitions, subtle top-edge light borders, animated file-uploader shimmer on drag/hover, animated horizontal softmax confidence bars (`@keyframes barReveal`), skeleton/progress feedback during inference, and focus-visible outlines.

---

## 4. Phase 5–7 — Page-by-Page Redesign Blueprint

1. **Landing / Home (`app.py`):**
   - Translucent Top Clinical Navbar (`Overview` • `Skin Analysis` • `Architecture` • `Performance` • `About`).
   - Full-width Midnight Navy Atmospheric Hero split cleanly into crisp typography + `"Start Skin Lesion Analysis →"` CTA on the left, and the live interactive 3D neural sphere + telemetry HUD on the right.
   - Sealed-Test KPI Bar (`N = 2,014` real metrics from `test_metrics.json`), 3-step pipeline interactive cards, supported HAM10000 7-class catalog, compact medical disclaimer, and sleek footer.
2. **Skin Analysis & Prediction Results (`pages/1_🔬_Lesion_Analysis.py`):**
   - Large interactive drag-and-drop dropzone with animated border highlights + clean real HAM10000 sample browser (`ISIC_*` images).
   - Crisp image preview frame with metadata bar (`Resolution`, `Channels`, `Validation Check`).
   - **Medically Responsible Results Dashboard:**
     - Clearly labels scores as **Model Softmax Confidence** (*not clinical probability or confirmed diagnosis*).
     - Shows all 7 class scores with smooth **animated horizontal score bars** + interactive Plotly visualization.
     - Displays category explanation, **Grad-CAM Visual Attention** comparison, ABCDE guide, and responsible guidance recommending professional dermatological assessment regardless of whether the top prediction is high-priority or benign-appearing.
3. **Model Performance (`pages/3_📊_Model_Performance.py`):**
   - Interactive AI analytics dashboard presenting strictly genuine metrics (`81.88%` accuracy, `65.26%` macro precision, `65.56%` balanced recall, `64.55%` macro F1, `0.9469` ROC-AUC), confusion matrix, melanoma sensitivity audit, per-class report, training/validation curves, and ROC/distribution charts.
4. **Architecture & Information (`pages/2_📘_Model_Information.py`) & About (`pages/4_ℹ️_About_Project.py`):**
   - Structured light-surface technical documentation explaining MobileNetV2, Two-Stage Transfer Learning, HAM10000 dataset governance, 7 diagnostic categories, technical limitations, team credentials, runtime stack versions, and medical disclaimer.

---

## 5. Phase 8 & 9 — Compatibility & QA Checklist
- Zero modification to `src/model.py`, `src/inference.py`, `src/prediction_service.py`, `src/preprocessing.py`, or `models/best_model.pth`.
- Automated checks: `unittest` suite (`16` tests), `test_dataset.py`, Grad-CAM runtime check, and live Playwright/Chrome DevTools browser verification across all 5 pages (desktop + mobile viewport responsiveness, console error audit, image upload & inference execution, screenshot capture).

---

## 6. Master Visual Elevation Addendum (v2.0)

Building directly upon the verified v1 architecture without removing or altering any backend, preprocessing, route, or evaluation logic:
1. **Commercial SaaS Navigation Bar (`render_top_navbar`):** Replace the emoji box with a precision SVG aperture logo, add an explicit CSS active-route pill/underline indicator per page (`active_page`), embed a dedicated `"Start Analysis →"` navbar CTA pill button, make `[data-testid="stHeader"]` clean and translucent, and compact mobile navigation cleanly without vertical column bloat.
2. **Signature Scientific Background System (`assets/style.css`):** Layer a subtle SVG cellular/microscopic lattice backdrop pattern (`opacity ~0.04`) with ambient cyan/teal radial lighting across the application canvas while keeping high-contrast white/frosted cards (`backdrop-filter: blur(10px)`).
3. **Asymmetric Layered Hero & Docked Telemetry Strip (`app.py`):** Upgrade the Midnight Navy Hero with an integrated bottom dark-glass telemetry dock bridging the dark hero into the crisp clinical light workspace, enhanced 3D interactive volumetric sphere with concentric dermoscopic scan rings, and zero cartoon emojis in headers.
4. **Custom SVG Vector Iconography & Non-Uniform Section Rhythm:** Replace inline emojis in headings/feature cards with crisp 1.5px stroke MedTech SVG icons inside styled badge containers; implement an asymmetric Bento layout for the workflow section and separate High-Priority Specialist vs. Standard Follow-Up diagnostic tiers cleanly.
5. **Prediction Confidence Gauge & Subtle 3D Card Depth:** Add a precision SVG radial confidence ring indicator alongside the existing `Model Softmax Confidence` readout, subtle 3D perspective hover tilt + top-edge light sheen on cards, and full re-verification across Playwright desktop + mobile viewports.

