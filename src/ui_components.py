"""
Reusable UI Components, SVG Vector Icons, 3D Hero Visualization & Design System Helpers
for DermAssist AI (Dermatology Assistant) Streamlit Application.

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
Authors: Abdullah Mohzar (24i3124), Sarim Saeed (24i3069), Taaha Urfan (24i3083)
"""

import json
import sys
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_CHECKPOINT,
    CLASS_MAP,
    CLASS_NAMES,
    CLASS_DESCRIPTIONS,
    MEDICAL_DISCLAIMER,
)

# Crisp 1.75px stroke clinical vector icons (Lucide/Linear aesthetic — no cartoon emojis)
SVG_ICONS = {
    "aperture": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="14.31" y1="8" x2="20.05" y2="17.94"/><line x1="9.69" y1="8" x2="21.17" y2="8"/><line x1="7.38" y1="12" x2="13.12" y2="2.06"/><line x1="9.69" y1="16" x2="3.95" y2="6.06"/><line x1="14.31" y1="16" x2="2.83" y2="16"/><line x1="16.62" y1="12" x2="10.88" y2="21.94"/></svg>',
    "activity": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "layers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "cpu": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "grid": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>',
    "upload": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "eye": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
    "chart": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "users": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
}


def is_dark_mode() -> bool:
    """Return True when the user has enabled Midnight Clinical Dark Mode."""
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "light"
    return st.session_state["ui_theme"] == "dark"


def _toggle_theme():
    """Flip between light and dark theme in Streamlit session state."""
    st.session_state["ui_theme"] = "light" if is_dark_mode() else "dark"


def load_custom_css():
    """
    Inject custom CSS styling from assets/style.css (plus assets/dark_theme.css
    when dark mode is active), render the page-navigation progress sweep bar,
    and initialize the lightweight scroll-reveal & reading-progress motion engine.
    """
    css_chunks = []
    css_path = PROJECT_ROOT / "assets" / "style.css"
    if css_path.exists():
        css_chunks.append(css_path.read_text(encoding="utf-8"))
    if is_dark_mode():
        dark_path = PROJECT_ROOT / "assets" / "dark_theme.css"
        if dark_path.exists():
            css_chunks.append(dark_path.read_text(encoding="utf-8"))
    if css_chunks:
        combined_css = "\n".join(css_chunks)
        st.markdown(
            f"<style>{combined_css}</style><div class='page-route-bar'></div>",
            unsafe_allow_html=True,
        )
    inject_scroll_motion_engine()


def inject_scroll_motion_engine():
    """
    Attach a lightweight, GPU-friendly IntersectionObserver scroll-reveal cascade
    and a live top scroll-reading progress bar to the parent Streamlit document.
    Respects prefers-reduced-motion and safely falls back if iframe access is restricted.
    """
    js_html = """
    <script>
    (function() {
        try {
            const doc = window.parent.document;
            const win = window.parent;
            if (!doc || !win) return;
            const prefersReduced = win.matchMedia && win.matchMedia('(prefers-reduced-motion: reduce)').matches;

            // 1. Live Scroll Reading Progress Bar
            let bar = doc.getElementById('dermassist-scroll-progress');
            if (!bar) {
                bar = doc.createElement('div');
                bar.id = 'dermassist-scroll-progress';
                doc.body.appendChild(bar);
            }
            const scroller = doc.querySelector('[data-testid="stAppViewContainer"]') || doc.documentElement;
            let barRaf = false;
            const updateBar = () => {
                if (barRaf) return;
                barRaf = true;
                win.requestAnimationFrame(() => {
                    barRaf = false;
                    const top = scroller.scrollTop || win.scrollY || 0;
                    const max = Math.max(1, (scroller.scrollHeight || doc.documentElement.scrollHeight) - (scroller.clientHeight || win.innerHeight));
                    const pct = Math.min(100, Math.max(0, (top / max) * 100));
                    bar.style.width = pct.toFixed(1) + '%';
                });
            };
            if (!scroller.__daScrollBound) {
                scroller.addEventListener('scroll', updateBar, { passive: true });
                win.addEventListener('scroll', updateBar, { passive: true });
                scroller.__daScrollBound = true;
            }
            updateBar();

            if (prefersReduced) return;

            // 2. Scroll-Down Reveal Cascade via IntersectionObserver
            const SELECTOR = '.clinical-card, .metric-box, .section-head, .category-mini-card, .score-bar-container, .clinical-footer';
            const io = new IntersectionObserver((entries) => {
                let stagger = 0;
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        const el = entry.target;
                        el.style.transitionDelay = Math.min(stagger * 45, 160) + 'ms';
                        stagger++;
                        el.classList.add('da-reveal-visible');
                        io.unobserve(el);
                    }
                });
            }, { threshold: 0.05, rootMargin: '0px 0px -18px 0px' });

            const wireElements = () => {
                const vh = win.innerHeight || 800;
                doc.querySelectorAll(SELECTOR).forEach((el) => {
                    if (el.dataset.daObserved) return;
                    el.dataset.daObserved = '1';
                    const rect = el.getBoundingClientRect();
                    if (rect.top < vh * 0.96) {
                        el.classList.add('da-reveal-visible');
                    } else {
                        el.classList.add('da-reveal');
                        io.observe(el);
                    }
                });
            };
            wireElements();

            // Debounced MutationObserver (avoids per-frame DOM queries during rapid updates)
            if (!doc.__daMutationObserver) {
                let moTimer = null;
                const mo = new MutationObserver(() => {
                    if (moTimer) return;
                    moTimer = win.setTimeout(() => {
                        moTimer = null;
                        wireElements();
                        updateBar();
                    }, 150);
                });
                mo.observe(doc.body, { childList: true, subtree: true });
                doc.__daMutationObserver = mo;
            }
        } catch (e) {
            // Safe no-op fallback: all elements remain naturally visible
        }
    })();
    </script>
    """
    components.html(js_html, height=0, scrolling=False)


def render_scanning_loader(
    stage_text: str = "Extracting MobileNetV2 dermoscopic features...",
    progress_pct: int = 65,
    active_step: int = 2,
) -> str:
    """Return HTML for the animated dermoscopic optical laser-scan loader card."""
    steps = [
        "1. EXIF & RGB Check",
        "2. 224×224 Tensor",
        "3. MobileNetV2 Forward",
        "4. Grad-CAM & Safety Triage",
    ]
    pills = "".join(
        f'<span class="scan-pill {"done" if i <= active_step else ""}">{"✓ " if i < active_step else ""}{lbl}</span>'
        for i, lbl in enumerate(steps)
    )
    return (
        '<div class="scan-loader-card">'
        '<div class="scan-reticle">'
        '<div class="scan-ring-outer"></div>'
        '<div class="scan-ring-inner"></div>'
        '<div class="scan-core"><div class="scan-laser-line"></div></div>'
        '</div>'
        '<div class="scan-body">'
        '<div class="scan-title">Dermoscopic Optical &amp; Neural Analysis Active</div>'
        f'<div class="scan-sub">{stage_text}</div>'
        '<div class="scan-progress-track">'
        f'<div class="scan-progress-fill" style="width: {max(8, min(100, int(progress_pct)))}%;"></div>'
        '</div>'
        f'<div class="scan-steps">{pills}</div>'
        '</div>'
        '</div>'
    )


def render_error_animation(title: str, detail: str):
    """Render an animated shake + self-drawing SVG X error feedback banner."""
    html = (
        '<div class="anim-feedback-banner is-error">'
        '<div class="fb-icon-wrap" style="background:rgba(220,38,38,0.14); color:#dc2626;">'
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
        '<line class="fb-svg-draw" x1="18" y1="6" x2="6" y2="18"/>'
        '<line class="fb-svg-draw" x1="6" y1="6" x2="18" y2="18"/>'
        '</svg>'
        '</div>'
        '<div>'
        f'<div class="fb-title">{title}</div>'
        f'<div class="fb-detail">{detail}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_success_animation(title: str, detail: str, variant: str = "success"):
    """
    Render an animated spring pop-in + expanding ripple feedback banner.
    variant: 'success' (teal check), 'high_alert' (crimson clinical beacon), or 'warning' (amber caution).
    """
    if variant == "high_alert":
        css_cls = "is-high-alert"
        bg_c, fg_c = "rgba(220,38,38,0.14)", "#dc2626"
        icon_svg = (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
            '<path class="fb-svg-draw" d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
            '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>'
            '</svg>'
        )
    elif variant == "warning":
        css_cls = "is-warning"
        bg_c, fg_c = "rgba(217,119,6,0.15)", "#d97706"
        icon_svg = (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
            '<circle class="fb-svg-draw" cx="12" cy="12" r="9"/>'
            '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'
            '</svg>'
        )
    else:
        css_cls = "is-success"
        bg_c, fg_c = "rgba(13,148,136,0.14)", "#0d9488"
        icon_svg = (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">'
            '<polyline class="fb-svg-draw" points="20 6 9 17 4 12"/>'
            '</svg>'
        )

    html = (
        f'<div class="anim-feedback-banner {css_cls}">'
        f'<div class="fb-icon-wrap" style="background:{bg_c}; color:{fg_c};">{icon_svg}</div>'
        '<div>'
        f'<div class="fb-title">{title}</div>'
        f'<div class="fb-detail">{detail}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_heading(title: str, icon_key: str = "activity"):
    """Render crisp vector-icon section heading without raw emojis."""
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["activity"])
    html = (
        f'<div class="section-head">'
        f'<span class="section-icon">{icon_svg}</span>'
        f'<h3>{title}</h3>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_top_navbar(active_page: str = "home"):
    """Render commercial SaaS top navigation bar with SVG logo, active route pill, dark-mode toggle & CTA."""
    logo_svg = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 7v10"/><path d="M7 12h10"/></svg>'
    )
    dark = is_dark_mode()
    brand_color = "#f8fafc" if dark else "#0f2942"
    with st.container():
        st.markdown('<div class="top-nav-marker" style="display:none;"></div>', unsafe_allow_html=True)
        nav_cols = st.columns([1.75, 0.88, 1.04, 1.0, 1.0, 0.80, 0.82, 1.22], gap="small")

        with nav_cols[0]:
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:0.55rem; padding:0.26rem 0.15rem;">'
                f'<span style="display:inline-flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:9px; background:linear-gradient(135deg,#0f2942,#0d9488); box-shadow:0 4px 10px rgba(13,148,136,0.28);">{logo_svg}</span>'
                f'<span style="font-family:\'Plus Jakarta Sans\',sans-serif; font-weight:800; font-size:0.98rem; color:{brand_color}; white-space:nowrap;">DermAssist <span style="color:#14b8a6;">AI</span></span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        links = [
            ("home", "app.py", "Overview"),
            ("analysis", "pages/1_🔬_Lesion_Analysis.py", "Skin Analysis"),
            ("info", "pages/2_📘_Model_Information.py", "Architecture"),
            ("perf", "pages/3_📊_Model_Performance.py", "Performance"),
            ("about", "pages/4_ℹ️_About_Project.py", "About"),
        ]
        for idx, (key, page_path, label) in enumerate(links, start=1):
            with nav_cols[idx]:
                if key == active_page:
                    st.markdown('<div class="nav-active-marker" style="display:none;"></div>', unsafe_allow_html=True)
                st.page_link(page_path, label=label, use_container_width=True)

        with nav_cols[6]:
            theme_lbl = "☀️ Light" if dark else "🌙 Dark"
            st.button(
                theme_lbl,
                key=f"nav_theme_toggle_{active_page}",
                type="secondary",
                use_container_width=True,
                on_click=_toggle_theme,
                help="Switch between Light and Midnight Dark Mode",
            )

        with nav_cols[7]:
            if active_page != "analysis":
                if st.button("Start Analysis →", key=f"nav_cta_{active_page}", type="primary", use_container_width=True):
                    st.switch_page("pages/1_🔬_Lesion_Analysis.py")
            else:
                st.markdown(
                    '<div style="text-align:right; padding:0.42rem 0.2rem; font-family:\'JetBrains Mono\',monospace; font-size:0.72rem; color:#14b8a6; font-weight:700;">● LIVE ENGINE</div>',
                    unsafe_allow_html=True,
                )


def render_sidebar():
    """Render unified clinical navigation & engine telemetry sidebar across all pages."""
    metrics_path = PROJECT_ROOT / "reports" / "test_metrics.json"
    acc_badge = "Verified Benchmark"
    if metrics_path.exists():
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            acc_badge = f"{m.get('overall_accuracy', 0)*100:.2f}% Test Acc • {m.get('macro_roc_auc', 0):.3f} AUC"
        except Exception:
            pass

    with st.sidebar:
        st.markdown(
            '<div style="padding: 0.4rem 0 0.7rem 0;">'
            '<div style="font-family: \'Plus Jakarta Sans\', sans-serif; font-size: 1.15rem; font-weight: 800; color: #0f2942;">DermAssist AI</div>'
            '<div style="font-size: 0.77rem; color: #0d9488; font-weight: 600; margin-top: 0.15rem;">HAM10000 Decision-Support System</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")
        sidebar_theme_lbl = "☀️ Switch to Light Mode" if is_dark_mode() else "🌙 Switch to Dark Mode"
        st.button(
            sidebar_theme_lbl,
            key="sidebar_theme_toggle",
            type="secondary",
            use_container_width=True,
            on_click=_toggle_theme,
        )
        if BEST_MODEL_CHECKPOINT.exists():
            st.success(f"MobileNetV2 Active\n\n`{acc_badge}`")
        else:
            st.error("Model Checkpoint Missing")

        st.markdown(
            '<div style="background: #f8fbff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 0.9rem; margin-top: 0.75rem; font-size: 0.8rem; color: #475569; line-height: 1.55;">'
            '<strong style="color: #0f2942;">AI2002 Semester Project</strong><br>'
            'FAST-NUCES Islamabad • Fall 2026<br>'
            '<span style="color: #64748b;">Path A: Software AI System</span>'
            '</div>',
            unsafe_allow_html=True,
        )


def render_hero_3d_widget(acc_str: str = "81.88%", auc_str: str = "0.9469"):
    """
    Render a smooth 60fps interactive 3D volumetric neural dermoscopy sphere
    using zero-dependency HTML5 Canvas + mouse-reactive CSS 3D parallax rings.
    Respects prefers-reduced-motion accessibility settings.
    """
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
            width: 100%;
            height: 100%;
            background: transparent;
            overflow: hidden;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stage {{
            position: relative;
            width: 100%;
            height: 325px;
            display: flex;
            align-items: center;
            justify-content: center;
            perspective: 1000px;
        }}
        .tilt-shell {{
            position: relative;
            width: 310px;
            height: 310px;
            transform-style: preserve-3d;
            transition: transform 0.18s ease-out;
        }}
        .halo {{
            position: absolute;
            inset: 22px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(20, 184, 166, 0.28) 0%, rgba(6, 182, 212, 0.10) 52%, transparent 72%);
            filter: blur(10px);
            transform: translateZ(-24px);
        }}
        .orbit-ring {{
            position: absolute;
            inset: 10px;
            border-radius: 50%;
            border: 1px solid rgba(94, 234, 212, 0.25);
            transform: rotateX(68deg) rotateY(16deg);
            pointer-events: none;
        }}
        .orbit-ring-2 {{
            position: absolute;
            inset: 32px;
            border-radius: 50%;
            border: 1px dashed rgba(56, 189, 248, 0.30);
            transform: rotateX(-55deg) rotateY(-24deg);
            pointer-events: none;
        }}
        canvas#neuralSphere {{
            position: relative;
            width: 310px;
            height: 310px;
            display: block;
            z-index: 2;
        }}
        .glass-hud {{
            position: absolute;
            background: rgba(6, 17, 33, 0.78);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(94, 234, 212, 0.32);
            border-radius: 12px;
            padding: 8px 13px;
            color: #f8fafc;
            box-shadow: 0 14px 28px rgba(0, 0, 0, 0.34);
            z-index: 4;
            pointer-events: none;
        }}
        .hud-top {{
            top: 14px;
            right: -10px;
            transform: translateZ(38px);
        }}
        .hud-bottom {{
            bottom: 18px;
            left: -10px;
            transform: translateZ(44px);
        }}
        .hud-label {{
            font-size: 9px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #99f6e4;
            font-weight: 700;
        }}
        .hud-value {{
            font-size: 13px;
            font-weight: 700;
            color: #ffffff;
            margin-top: 2px;
        }}
    </style>
    </head>
    <body>
    <div class="stage" id="stage">
        <div class="tilt-shell" id="tiltShell">
            <div class="halo"></div>
            <div class="orbit-ring"></div>
            <div class="orbit-ring-2"></div>
            <canvas id="neuralSphere" width="620" height="620"></canvas>
            <div class="glass-hud hud-top">
                <div class="hud-label">Sealed Test AUC</div>
                <div class="hud-value">{auc_str} OvR • {acc_str} Acc</div>
            </div>
            <div class="glass-hud hud-bottom">
                <div class="hud-label">Neural Backbone</div>
                <div class="hud-value">MobileNetV2 • 7 Classes</div>
            </div>
        </div>
    </div>
    <script>
    (function() {{
        const canvas = document.getElementById('neuralSphere');
        const ctx = canvas.getContext('2d');
        const shell = document.getElementById('tiltShell');
        const stage = document.getElementById('stage');
        const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        const W = canvas.width, H = canvas.height;
        const CX = W / 2, CY = H / 2, R = 190;

        const N = 84;
        const pts = [];
        const golden = Math.PI * (3 - Math.sqrt(5));
        for (let i = 0; i < N; i++) {{
            const y = 1 - (i / (N - 1)) * 2;
            const r = Math.sqrt(1 - y * y);
            const theta = golden * i;
            pts.push({{
                x: Math.cos(theta) * r,
                y: y,
                z: Math.sin(theta) * r,
                highlight: (i % 7 === 0)
            }});
        }}

        let angleY = 0.4, angleX = 0.25;
        let mouseX = 0, mouseY = 0;

        if (!prefersReduced) {{
            stage.addEventListener('mousemove', (e) => {{
                const rect = stage.getBoundingClientRect();
                const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
                const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
                mouseX = nx;
                mouseY = ny;
                shell.style.transform = `rotateY(${{nx * 10}}deg) rotateX(${{-ny * 10}}deg)`;
            }});
            stage.addEventListener('mouseleave', () => {{
                mouseX = 0;
                mouseY = 0;
                shell.style.transform = 'rotateY(0deg) rotateX(0deg)';
            }});
        }}

        function drawFrame() {{
            ctx.clearRect(0, 0, W, H);

            // Dermoscopic calibration reticle
            ctx.save();
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(CX, CY, R * 0.72, 0, Math.PI * 2);
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(CX, CY, R * 1.14, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();

            const cosY = Math.cos(angleY), sinY = Math.sin(angleY);
            const cosX = Math.cos(angleX + mouseY * 0.25), sinX = Math.sin(angleX + mouseY * 0.25);

            const proj = pts.map(p => {{
                const x1 = p.x * cosY - p.z * sinY;
                const z1 = p.z * cosY + p.x * sinY;
                const y2 = p.y * cosX - z1 * sinX;
                const z2 = z1 * cosX + p.y * sinX;
                const scale = 2.6 / (2.6 - z2 * 0.7);
                return {{
                    sx: CX + x1 * R * scale * 0.78,
                    sy: CY + y2 * R * scale * 0.78,
                    z: z2,
                    scale: scale,
                    highlight: p.highlight
                }};
            }});

            for (let i = 0; i < proj.length; i++) {{
                for (let j = i + 1; j < proj.length; j++) {{
                    const dx = proj[i].sx - proj[j].sx;
                    const dy = proj[i].sy - proj[j].sy;
                    const dist = Math.hypot(dx, dy);
                    if (dist < 104) {{
                        const depthAlpha = ((proj[i].z + proj[j].z) * 0.25 + 0.5);
                        const alpha = Math.max(0.03, Math.min(0.45, (1 - dist / 104) * 0.55 * depthAlpha));
                        ctx.strokeStyle = `rgba(45, 212, 191, ${{alpha.toFixed(3)}})`;
                        ctx.lineWidth = 1.3;
                        ctx.beginPath();
                        ctx.moveTo(proj[i].sx, proj[i].sy);
                        ctx.lineTo(proj[j].sx, proj[j].sy);
                        ctx.stroke();
                    }}
                }}
            }}

            proj.sort((a, b) => a.z - b.z);
            for (const p of proj) {{
                const alpha = Math.max(0.18, Math.min(1.0, (p.z + 1.25) * 0.45));
                const radius = (p.highlight ? 6.0 : 3.4) * p.scale * 0.75;
                ctx.beginPath();
                ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
                ctx.fillStyle = p.highlight
                    ? `rgba(56, 189, 248, ${{alpha.toFixed(3)}})`
                    : `rgba(94, 234, 212, ${{alpha.toFixed(3)}})`;
                ctx.fill();
            }}

            if (!prefersReduced) {{
                angleY += 0.0045 + mouseX * 0.004;
                requestAnimationFrame(drawFrame);
            }}
        }}

        drawFrame();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=330, scrolling=False)


def render_header(
    title: str = "Dermatology Assistant",
    subtitle: str = "Deep Learning Skin Lesion Screening & Risk Referral System",
    badge_text: str = "AI2002 Academic Prototype | Fall 2026",
):
    """Render crisp midnight-navy compact page banner transitioning into light clinical workspace."""
    html = (
        f'<div class="medical-hero">'
        f'<div class="hero-pill"><span class="hero-dot"></span> {badge_text}</div>'
        f'<h1>{title}</h1>'
        f'<p>{subtitle}</p>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_disclaimer():
    """Render concise clinical & educational responsibility notice."""
    html = (
        '<div class="disclaimer-banner">'
        '<strong>EDUCATIONAL &amp; CLINICAL RESPONSIBILITY NOTICE:</strong> '
        'Academic decision-support prototype developed under AI2002 (FAST-NUCES) — <strong>NOT</strong> an FDA/CE-cleared medical device. '
        'Outputs represent statistical model confidence across 7 HAM10000 categories and must <strong>never</strong> replace physical examination or biopsy by a qualified dermatologist.'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
    with st.expander("Read full medical disclaimer & ethical boundaries", expanded=False):
        st.caption(MEDICAL_DISCLAIMER)


def render_footer():
    """Render atmospheric midnight-navy clinical footer matching page headers & hero."""
    html = (
        '<div class="clinical-footer">'
        '<div class="footer-brand">DermAssist <span>AI</span> &nbsp;•&nbsp; Dermatology Assistant</div>'
        '<div class="footer-authors">'
        'Abdullah Mohzar (<code>24i3124</code>) &nbsp;•&nbsp; '
        'Sarim Saeed (<code>24i3069</code>) &nbsp;•&nbsp; '
        'Taaha Urfan (<code>24i3083</code>)'
        '</div>'
        '<div class="footer-meta">'
        'FAST-NUCES Islamabad &nbsp;•&nbsp; AI2002 Fall 2026 &nbsp;•&nbsp; Academic Decision-Support Prototype Only'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_confidence_gauge(
    confidence_pct: float,
    predicted_label: str,
    is_uncertain: bool = False,
    is_high_priority: bool = False,
):
    """Render an animated SVG circular ring gauge strictly labeled as Model Confidence."""
    radius = 48
    circumference = 2 * 3.14159265 * radius
    pct = max(0.0, min(100.0, float(confidence_pct)))
    dash_offset = circumference * (1.0 - pct / 100.0)

    if is_high_priority:
        stroke_color = "#dc2626"
        status_note = "Specialist Review Tier" + (" (Uncertain Margin)" if is_uncertain else "")
    elif is_uncertain:
        stroke_color = "#d97706"
        status_note = "Uncertain Margin"
    else:
        stroke_color = "#0284c7"
        status_note = "Standard Follow-Up Tier"

    dark = is_dark_mode()
    track_col = "#172b45" if dark else "#e2e8f0"
    pct_col = "#f8fafc" if dark else "#0f2942"
    sub_col = "#94a3b8" if dark else "#64748b"

    svg_html = (
        '<div class="clinical-card" style="text-align:center; padding: 1.25rem 1rem; margin-bottom: 0;">'
        f'<div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:{sub_col}; margin-bottom:0.6rem;">Model Confidence Gauge</div>'
        '<div style="position:relative; display:inline-block; width:124px; height:124px;">'
        '<svg width="124" height="124" viewBox="0 0 124 124">'
        f'<circle cx="62" cy="62" r="48" fill="none" stroke="{track_col}" stroke-width="10"/>'
        f'<circle cx="62" cy="62" r="48" fill="none" stroke="{stroke_color}" stroke-width="10" stroke-linecap="round" '
        f'stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}" '
        'transform="rotate(-90 62 62)" style="animation: gaugeReveal 0.9s cubic-bezier(0.22,1,0.36,1) both;"/>'
        '</svg>'
        f'<div style="position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;">'
        f'<div style="font-family:\'Plus Jakarta Sans\',sans-serif; font-size:1.38rem; font-weight:800; color:{pct_col};">{pct:.1f}%</div>'
        f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.74rem; font-weight:700; color:{stroke_color};">{predicted_label}</div>'
        '</div>'
        '</div>'
        f'<div style="font-size:0.77rem; font-weight:600; color:{stroke_color}; margin-top:0.45rem;">{status_note}</div>'
        f'<div style="font-size:0.72rem; color:{sub_col}; margin-top:0.15rem;">Not a clinical probability</div>'
        '</div>'
    )
    st.markdown(svg_html, unsafe_allow_html=True)


def render_animated_score_bars(breakdown: List[Dict[str, Any]]):
    """
    Render smooth horizontal animated score bars for all 7 diagnostic classes,
    clearly communicating model confidence without diagnostic confirmation claims.
    """
    rows_html = []
    for idx, item in enumerate(breakdown):
        pct = max(0.0, min(100.0, float(item["percentage"])))
        bar_grad = (
            "linear-gradient(90deg, #dc2626 0%, #f59e0b 100%)"
            if item["is_high_priority"]
            else "linear-gradient(90deg, #0d9488 0%, #0284c7 100%)"
        )
        tier_tag = "Specialist Review Tier" if item["is_high_priority"] else "Standard Follow-Up Tier"
        delay = f"{idx * 0.06:.2f}s"
        rows_html.append(
            f'<div class="score-row">'
            f'<div class="score-row-header">'
            f'<span class="score-row-name"><code>{item["code"]}</code> &nbsp;{item["medical_name"]} '
            f'<span style="color:#64748b; font-size:0.74rem; font-weight:500;">({tier_tag})</span></span>'
            f'<span class="score-row-pct">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="score-track">'
            f'<div class="score-fill" style="width: {max(pct, 0.8):.2f}%; background: {bar_grad}; animation-delay: {delay};"></div>'
            f'</div>'
            f'</div>'
        )

    container_html = (
        '<div class="score-bar-container">'
        '<div style="font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; margin-bottom: 0.85rem;">'
        'Animated 7-Class Model Confidence Distribution'
        '</div>'
        + "".join(rows_html)
        + '</div>'
    )
    st.markdown(container_html, unsafe_allow_html=True)


def render_probability_chart(breakdown: List[Dict[str, Any]]):
    """Render an interactive Plotly horizontal bar chart of all 7 model confidence scores."""
    sorted_items = list(reversed(breakdown))
    categories = [f"{item['code']}  ({item['medical_name'][:22]})" for item in sorted_items]
    percentages = [item["percentage"] for item in sorted_items]

    dark = is_dark_mode()
    txt_col = "#f1f5f9" if dark else "#0f2942"
    tick_col = "#cbd5e1" if dark else "#1e293b"
    grid_col = "rgba(148, 163, 184, 0.16)" if dark else "#eef2f7"
    bg_col = "#0c1b2f" if dark else "#ffffff"
    vline_txt_col = "#fca5a5" if dark else "#b91c1c"

    bar_colors = [
        "#ef4444" if item["is_high_priority"] else ("#14b8a6" if dark else "#0284c7")
        for item in sorted_items
    ]

    fig = go.Figure(
        go.Bar(
            x=percentages,
            y=categories,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color="rgba(255, 255, 255, 0.15)" if dark else "rgba(15, 41, 66, 0.2)", width=1),
                opacity=0.92,
            ),
            text=[f" {p:.1f}%" for p in percentages],
            textposition="outside",
            textfont=dict(size=11, color=txt_col, family="JetBrains Mono, monospace"),
            hovertemplate="<b>%{y}</b><br>Model Confidence: <b>%{x:.2f}%</b><extra></extra>",
        )
    )

    max_p = max(percentages) if percentages else 100
    x_upper = min(108, max(max_p * 1.24, 38))

    fig.add_vline(
        x=30,
        line_width=1.5,
        line_dash="dot",
        line_color="#f87171" if dark else "#dc2626",
        annotation_text="30% MEL Triage Cue",
        annotation_position="top right",
        annotation_font=dict(size=10, color=vline_txt_col),
    )

    fig.update_layout(
        title=dict(
            text="<b>Interactive Model Confidence Breakdown</b>",
            font=dict(size=14, color=txt_col, family="Plus Jakarta Sans, sans-serif"),
            x=0.0,
        ),
        xaxis=dict(
            title=dict(text="Model Softmax Confidence (%)", font=dict(color=tick_col)),
            range=[0, x_upper],
            showgrid=True,
            gridcolor=grid_col,
            tickfont=dict(color=tick_col),
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=11, color=tick_col, family="Inter, sans-serif"),
        ),
        plot_bgcolor=bg_col,
        paper_bgcolor=bg_col,
        margin=dict(l=10, r=25, t=46, b=36),
        height=340,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_referral_card(prediction_result: Dict[str, Any]):
    """
    Render medically responsible assessment card strictly separating model confidence from diagnosis.
    Never creates false reassurance or implies confirmed diagnostic certainty.
    """
    ref = prediction_result["referral"]
    code = prediction_result["predicted_code"].upper()
    name = prediction_result["predicted_name"]
    conf = prediction_result["confidence_percentage"]
    action = ref["action"]
    is_uncertain = prediction_result["is_uncertain"]
    is_high = prediction_result["is_high_priority"]
    mel_override = prediction_result.get("mel_override", False)
    combined_override = prediction_result.get("combined_override", False)

    if mel_override:
        card_class = "risk-card-high"
        header_color = "#b91c1c"
        badge_style = "background-color: #dc2626; color: #ffffff;"
        headline_flag = "HIGH-PRIORITY SAFETY OVERRIDE — MELANOMA CUE ≥ 30%"
        tier_label = "Specialist Assessment Recommended"
    elif combined_override:
        card_class = "risk-card-high"
        header_color = "#b91c1c"
        badge_style = "background-color: #dc2626; color: #ffffff;"
        headline_flag = "HIGH-PRIORITY ESCALATION — COMBINED RISK CUE ≥ 40%"
        tier_label = "Specialist Assessment Recommended"
    elif is_uncertain:
        card_class = "risk-card-uncertain"
        header_color = "#475569"
        badge_style = "background-color: #64748b; color: #ffffff;"
        headline_flag = "INCONCLUSIVE OUTPUT — LOW MODEL CONFIDENCE"
        tier_label = "Uncertain / Clinical Review Advised"
    elif is_high:
        card_class = "risk-card-high"
        header_color = "#b91c1c"
        badge_style = "background-color: #dc2626; color: #ffffff;"
        headline_flag = "HIGH-PRIORITY ASSESSMENT CATEGORY PREDICTED"
        tier_label = "Specialist Assessment Recommended"
    else:
        card_class = "risk-card-routine"
        header_color = "#0369a1"
        badge_style = "background-color: #0284c7; color: #ffffff;"
        headline_flag = "NON-PRIORITY PATTERN PREDICTED (CLINICAL VERIFICATION ADVISED)"
        tier_label = "Clinical Correlation Recommended"

    html = (
        f'<div class="{card_class}">'
        '<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.65rem;">'
        f'<span style="font-weight: 800; font-size: 0.94rem; letter-spacing: 0.02em; color: {header_color};">{headline_flag}</span>'
        f'<span class="badge-tag" style="{badge_style}">{tier_label}</span>'
        '</div>'
        f'<div style="font-family: \'Plus Jakarta Sans\', sans-serif; font-size: 1.32rem; font-weight: 800; color: #0f2942; margin-bottom: 0.35rem;">'
        f'Top Predicted Category: {name} (<code>{code}</code>)'
        '</div>'
        '<div style="font-size: 0.88rem; font-weight: 600; color: #334155; margin-bottom: 0.65rem;">'
        f'Model Softmax Confidence: <span class="mono-metric" style="color: #0f2942;">{conf:.2f}%</span> '
        '<span style="color: #64748b; font-weight: 500;">(Statistical network score — not a clinical probability or confirmed diagnosis)</span>'
        '</div>'
        f'<p style="font-size: 0.94rem; color: #334155; margin-bottom: 0.8rem; line-height: 1.55;">{action}</p>'
        '<div style="font-size: 0.84rem; color: #475569; border-top: 1px solid rgba(15, 41, 66, 0.1); padding-top: 0.55rem;">'
        '<strong>Medical Responsibility Guidance:</strong> Even when the model predicts a non-malignant pattern, automated predictions have false negatives and cannot rule out skin cancer. Always seek assessment from a qualified dermatologist.'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_metrics_summary(metrics_dict: Dict[str, Any]):
    """Render 4-column KPI metric grid for verified evaluation metrics."""
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, f"{metrics_dict.get('overall_accuracy', 0)*100:.2f}%", "Test Accuracy", f"N = {metrics_dict.get('total_test_samples', 0):,} sealed images"),
        (col2, f"{metrics_dict.get('balanced_accuracy', 0)*100:.2f}%", "Balanced Recall", "Unweighted 7-Class Mean"),
        (col3, f"{metrics_dict.get('macro_f1', 0)*100:.2f}%", "Macro F1-Score", f"Weighted F1: {metrics_dict.get('weighted_f1', 0)*100:.2f}%"),
        (col4, f"{metrics_dict.get('macro_roc_auc', 0):.4f}", "Macro ROC-AUC", "One-vs-Rest Multiclass"),
    ]

    for col, val, label, sub in cards:
        with col:
            html = (
                '<div class="metric-box">'
                f'<div class="metric-value">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-sub">{sub}</div>'
                '</div>'
            )
            st.markdown(html, unsafe_allow_html=True)


def render_supported_categories_grid():
    """Render architectural grouped catalog separating High-Priority from Standard Follow-Up categories."""
    high_priority = [
        ("MEL", "Melanoma", "High-Priority Review", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["mel"]),
        ("BCC", "Basal Cell Carcinoma", "High-Priority Review", "#dc2626", "#fef2f2", CLASS_DESCRIPTIONS["bcc"]),
        ("AKIEC", "Actinic Keratosis / Bowen's", "High-Priority Review", "#d97706", "#fffbeb", CLASS_DESCRIPTIONS["akiec"]),
    ]
    standard_followup = [
        ("NV", "Melanocytic Nevus (Mole)", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["nv"]),
        ("BKL", "Benign Keratosis-like", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["bkl"]),
        ("DF", "Dermatofibroma", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["df"]),
        ("VASC", "Vascular Lesion", "Standard Follow-Up", "#0284c7", "#f0f9ff", CLASS_DESCRIPTIONS["vasc"]),
    ]

    st.markdown(
        '<div style="font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:#b91c1c; margin: 0.4rem 0 0.5rem 0;">'
        'Group A • High-Priority Specialist Assessment Categories (3)'
        '</div>',
        unsafe_allow_html=True,
    )
    cols_hp = st.columns(3, gap="medium")
    for idx, (code, name, tier, border_color, bg_color, desc) in enumerate(high_priority):
        with cols_hp[idx]:
            html = (
                f'<div class="category-mini-card" style="border-top: 3px solid {border_color}; background: linear-gradient(180deg, {bg_color} 0%, #ffffff 35%);">'
                '<div style="display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; margin-bottom: 0.4rem;">'
                f'<strong style="color: #0f2942; font-size: 0.94rem;">{name} (<code style="color: {border_color};">{code}</code>)</strong>'
                '</div>'
                f'<div style="margin-bottom: 0.45rem;"><span class="badge-tag" style="background-color: {border_color}; color: #ffffff;">{tier}</span></div>'
                f'<div style="font-size: 0.83rem; color: #475569; line-height: 1.48;">{desc}</div>'
                '</div>'
            )
            st.markdown(html, unsafe_allow_html=True)

    st.markdown(
        '<div style="font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:#0369a1; margin: 0.65rem 0 0.5rem 0;">'
        'Group B • Standard Clinical Follow-Up Categories (4)'
        '</div>',
        unsafe_allow_html=True,
    )
    cols_std = st.columns(2, gap="medium")
    for idx, (code, name, tier, border_color, bg_color, desc) in enumerate(standard_followup):
        with cols_std[idx % 2]:
            html = (
                f'<div class="category-mini-card" style="border-left: 4px solid {border_color}; background: linear-gradient(90deg, {bg_color} 0%, #ffffff 30%);">'
                '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">'
                f'<strong style="color: #0f2942; font-size: 0.95rem;">{name} (<code style="color: {border_color};">{code}</code>)</strong>'
                f'<span class="badge-tag" style="background-color: {border_color}; color: #ffffff;">{tier}</span>'
                '</div>'
                f'<div style="font-size: 0.84rem; color: #475569; line-height: 1.48;">{desc}</div>'
                '</div>'
            )
            st.markdown(html, unsafe_allow_html=True)


_GRADCAM_LOCK = threading.Lock()


def generate_gradcam_overlay(
    image: Image.Image,
    target_class_code: str,
    alpha: float = 0.42,
) -> Optional[Image.Image]:
    """
    Generate a genuine Grad-CAM visual attention heatmap overlay on the input image
    using the cached MobileNetV2 model's final convolutional block (backbone.features[-1]).
    Thread-safe against concurrent Streamlit sessions sharing @st.cache_resource.
    """
    try:
        import torch
        import matplotlib
        from src.prediction_service import load_cached_model, MODEL_INFERENCE_LOCK
        from src.preprocessing import preprocess_numpy

        model, device = load_cached_model()
        target_idx = CLASS_MAP.get(target_class_code.lower())
        if target_idx is None:
            return None

        if image.mode == "RGBA":
            rgb_img = Image.new("RGB", image.size, (255, 255, 255))
            rgb_img.paste(image, mask=image.split()[3])
        else:
            rgb_img = image.convert("RGB")
        chw = preprocess_numpy(rgb_img)
        input_tensor = torch.from_numpy(chw).unsqueeze(0).to(device)
        input_tensor.requires_grad_(True)

        with MODEL_INFERENCE_LOCK:
            captured = []
            target_layer = model.backbone.features[-1]

            def fwd_hook(_module, _inp, out):
                if out.requires_grad:
                    out.retain_grad()
                    captured.append(out)

            handle = target_layer.register_forward_hook(fwd_hook)

            try:
                model.eval()
                model.zero_grad(set_to_none=True)
                logits = model(input_tensor)
                score = logits[0, target_idx]
                score.backward()
            finally:
                handle.remove()

            if not captured or captured[0].grad is None:
                return None

            act = captured[0][0].detach()
            grad = captured[0].grad[0].detach()
            model.zero_grad(set_to_none=True)

        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        orig_w, orig_h = rgb_img.size
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        cam_norm = np.array(cam_img, dtype=np.float32) / 255.0

        cmap = matplotlib.colormaps["jet"] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap("jet")
        heatmap_rgba = cmap(cam_norm)
        heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
        base_np = np.array(rgb_img, dtype=np.float32)
        blended = np.clip((1.0 - alpha) * base_np + alpha * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    except Exception:
        return None
