"""
Interactive 3D Dermatological Canvas Models for DermAssist AI.

Provides zero-dependency, 60 FPS hardware-accelerated HTML5 Canvas 3D models
with mouse/touch drag-to-orbit, auto-rotation, and interactive clinical controls:
  1. render_3d_human_body_atlas()    — Rotating 3D Human Body with 7 HAM10000 anatomical lesion hotspots
  2. render_3d_skin_layers_model()   — Interactive 3D Skin Cross-Section (Epidermis/Dermis/Subcutis & Breslow depth)
  3. render_3d_dermoscope_cnn_model() — Interactive 3D Polarized Dermoscope & MobileNetV2 Feature-Map Pipeline

National University of Computer and Emerging Sciences (FAST-NUCES)
AI2002: Artificial Intelligence - Fall 2026
"""

import streamlit.components.v1 as components


def render_3d_human_body_atlas(
    height: int = 435,
    acc_str: str = "81.88%",
    auc_str: str = "0.9469",
    compact: bool = False,
):
    """
    Render an interactive 3D rotating anatomical human body wireframe/point-cloud
    with 7 clickable HAM10000 lesion predilection hotspots, scanning laser plane,
    mouse drag-to-orbit 360°, and live clinical HUD card.
    """
    canvas_h = 300 if compact else 340
    badge_text = f"3D Body Atlas • {auc_str} AUC" if compact else f"3D Dermatological Body Atlas • {auc_str} AUC"
    drag_hint_html = "" if compact else '<div class="drag-hint">Drag to rotate 360° • Click glowing markers to inspect</div>'
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
            width: 100%;
            height: 100%;
            background: transparent;
            overflow: hidden;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            user-select: none;
        }}
        .atlas-wrap {{
            position: relative;
            width: 100%;
            height: {height - 4}px;
            border-radius: 18px;
            background:
                radial-gradient(420px 300px at 50% 44%, rgba(20, 184, 166, 0.20), transparent 70%),
                radial-gradient(280px 220px at 18% 82%, rgba(56, 189, 248, 0.14), transparent 70%),
                linear-gradient(155deg, rgba(6, 18, 36, 0.94) 0%, rgba(10, 32, 56, 0.92) 55%, rgba(12, 54, 72, 0.90) 100%);
            border: 1px solid rgba(94, 234, 212, 0.24);
            box-shadow: inset 0 0 40px rgba(6, 182, 212, 0.08), 0 18px 40px -12px rgba(2, 10, 24, 0.45);
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }}
        .top-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 10px 14px 4px 14px;
            z-index: 5;
        }}
        .badge-live {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 9.8px;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            white-space: nowrap;
            color: #99f6e4;
            background: rgba(13, 148, 136, 0.18);
            border: 1px solid rgba(94, 234, 212, 0.34);
            padding: 4px 9px;
            border-radius: 999px;
        }}
        .live-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #2dd4bf;
            box-shadow: 0 0 8px #2dd4bf;
            animation: blink 1.8s ease-in-out infinite;
        }}
        @keyframes blink {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.45; transform: scale(1.3); }}
        }}
        .ctrl-row {{
            display: flex;
            gap: 6px;
            align-items: center;
        }}
        .ctrl-btn {{
            background: rgba(15, 41, 66, 0.72);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            font-size: 10px;
            font-weight: 600;
            padding: 4px 8px;
            white-space: nowrap;
            cursor: pointer;
            transition: all 0.18s ease;
        }}
        .ctrl-btn:hover, .ctrl-btn.active {{
            background: rgba(20, 184, 166, 0.24);
            border-color: #5eead4;
            color: #ffffff;
        }}
        .stage-grid {{
            position: relative;
            flex: 1;
            display: grid;
            grid-template-columns: {'1.18fr 0.82fr' if not compact else '1fr'};
            align-items: center;
            min-height: 0;
            overflow: hidden;
        }}
        .canvas-pane {{
            position: relative;
            width: 100%;
            height: 100%;
            min-height: 0;
            cursor: grab;
        }}
        .canvas-pane:active {{
            cursor: grabbing;
        }}
        canvas#bodyCanvas {{
            width: 100%;
            height: 100%;
            display: block;
        }}
        .drag-hint {{
            position: absolute;
            bottom: 8px;
            left: 14px;
            font-size: 10px;
            color: rgba(148, 163, 184, 0.82);
            letter-spacing: 0.04em;
            pointer-events: none;
        }}
        .hud-overlay {{
            {'position: absolute; right: 12px; top: 50%; transform: translateY(-50%); width: 200px;' if compact else 'padding: 8px 14px 10px 4px;'}
            z-index: 5;
        }}
        .hud-card {{
            background: rgba(5, 16, 32, 0.82);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(94, 234, 212, 0.28);
            border-radius: 14px;
            padding: {'10px 12px' if compact else '13px 14px'};
            color: #f8fafc;
            box-shadow: 0 12px 28px rgba(0, 0, 0, 0.32);
            transition: border-color 0.25s ease, transform 0.25s ease;
        }}
        .hud-card.high-risk {{
            border-color: rgba(248, 113, 113, 0.58);
        }}
        .hud-code-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-bottom: 5px;
        }}
        .hud-code {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 11px;
            font-weight: 800;
            padding: 2px 7px;
            border-radius: 6px;
            letter-spacing: 0.06em;
        }}
        .hud-auc {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 10.5px;
            color: #99f6e4;
            font-weight: 700;
        }}
        .hud-title {{
            font-size: {'12.5px' if compact else '14px'};
            font-weight: 800;
            color: #ffffff;
            line-height: 1.22;
            margin-bottom: 4px;
        }}
        .hud-zone {{
            font-size: 10.5px;
            color: #5eead4;
            font-weight: 600;
            margin-bottom: 6px;
        }}
        .hud-desc {{
            font-size: {'10.5px' if compact else '11.4px'};
            color: #cbd5e1;
            line-height: 1.44;
        }}
        .hud-metrics {{
            display: flex;
            gap: 8px;
            margin-top: 8px;
            padding-top: 7px;
            border-top: 1px solid rgba(148, 163, 184, 0.16);
            font-size: 10px;
            color: #94a3b8;
        }}
        .hud-metrics strong {{ color: #e2e8f0; }}
        .pill-dock {{
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            padding: 6px 12px 10px 12px;
            background: rgba(4, 12, 24, 0.56);
            border-top: 1px solid rgba(94, 234, 212, 0.14);
            justify-content: center;
            z-index: 6;
        }}
        .dx-pill {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 10px;
            font-weight: 700;
            padding: 4px 8px;
            border-radius: 999px;
            background: rgba(15, 41, 66, 0.72);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.25);
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .dx-pill:hover {{
            border-color: #5eead4;
            color: #ffffff;
            transform: translateY(-1px);
        }}
        .dx-pill.selected {{
            background: linear-gradient(135deg, #0d9488, #0891b2);
            border-color: #99f6e4;
            color: #ffffff;
            box-shadow: 0 0 12px rgba(20, 184, 166, 0.5);
        }}
        .dx-pill.selected.risk-hi {{
            background: linear-gradient(135deg, #dc2626, #b91c1c);
            border-color: #fca5a5;
            box-shadow: 0 0 12px rgba(239, 68, 68, 0.5);
        }}
    </style>
    </head>
    <body>
    <div class="atlas-wrap">
        <div class="top-bar">
            <div class="badge-live"><span class="live-dot"></span>{badge_text}</div>
            <div class="ctrl-row">
                <button class="ctrl-btn active" id="btnSpin" title="Toggle Auto-Rotation">Auto-Rotate</button>
                <button class="ctrl-btn active" id="btnScan" title="Toggle Optical Scan Plane">Scan Beam</button>
            </div>
        </div>

        <div class="stage-grid">
            <div class="canvas-pane" id="canvasPane">
                <canvas id="bodyCanvas"></canvas>
                {drag_hint_html}
            </div>
            <div class="hud-overlay">
                <div class="hud-card high-risk" id="hudCard">
                    <div class="hud-code-row">
                        <span class="hud-code" id="hudCode" style="background:rgba(239,68,68,0.22); color:#fca5a5;">MEL • HIGH PRIORITY</span>
                        <span class="hud-auc" id="hudAuc">AUC 0.903</span>
                    </div>
                    <div class="hud-title" id="hudTitle">Melanoma</div>
                    <div class="hud-zone" id="hudZone">Primary Site: Upper Back / Trunk</div>
                    <div class="hud-desc" id="hudDesc">Asymmetric pigment network with irregular borders &amp; multiple hues. Urgent specialist dermoscopy advised.</div>
                    <div class="hud-metrics">
                        <span>Test Acc: <strong>{acc_str}</strong></span>
                        <span>•</span>
                        <span>HAM10000: <strong id="hudPrev">11.1%</strong></span>
                    </div>
                </div>
            </div>
        </div>

        <div class="pill-dock" id="pillDock"></div>
    </div>

    <script>
    (function() {{
        const canvas = document.getElementById('bodyCanvas');
        const pane = document.getElementById('canvasPane');
        const ctx = canvas.getContext('2d');
        const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        // Resize canvas crisply for HiDPI
        let W = 400, H = {canvas_h};
        function resize() {{
            const rect = pane.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            W = Math.max(rect.width, 260);
            H = Math.max(rect.height, 260);
            canvas.width = W * dpr;
            canvas.height = H * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener('resize', resize);

        // 7 HAM10000 Anatomical Hotspots (x, y, z in normalized body coordinates: y=-1.55 head top -> +1.55 feet)
        const HOTSPOTS = [
            {{
                code: 'MEL', name: 'Melanoma', risk: 'HIGH PRIORITY', hi: true,
                zone: 'Upper Back & Trunk', auc: '0.903', prev: '11.1%',
                desc: 'Malignant melanocytic neoplasm with irregular pigment network, streaks & blue-white veil. Urgent referral.',
                x: 0.14, y: -0.58, z: -0.25, targetAngle: Math.PI - 0.35, color: '#ef4444'
            }},
            {{
                code: 'BCC', name: 'Basal Cell Carcinoma', risk: 'HIGH PRIORITY', hi: true,
                zone: 'Face / Nose / Sun-Exposed Cheek', auc: '0.970', prev: '5.1%',
                desc: 'Pearly translucent nodule with arborizing telangiectatic vessels and rolled borders on UV-exposed skin.',
                x: 0.08, y: -1.24, z: 0.21, targetAngle: -0.25, color: '#f97316'
            }},
            {{
                code: 'AKIEC', name: 'Actinic Keratosis', risk: 'HIGH PRIORITY', hi: true,
                zone: 'Forehead / Scalp / Ear', auc: '0.980', prev: '3.3%',
                desc: 'Pre-malignant UV-induced scaly erythematous plaque with strawberry-like follicular openings.',
                x: -0.09, y: -1.36, z: 0.18, targetAngle: 0.35, color: '#f59e0b'
            }},
            {{
                code: 'BKL', name: 'Benign Keratosis', risk: 'ROUTINE REVIEW', hi: false,
                zone: 'Anterior Chest / Upper Trunk', auc: '0.935', prev: '11.0%',
                desc: 'Seborrheic keratosis showing milia-like cysts, comedo-like openings & sharply demarcated borders.',
                x: -0.16, y: -0.56, z: 0.24, targetAngle: 0.42, color: '#38bdf8'
            }},
            {{
                code: 'NV', name: 'Melanocytic Nevus', risk: 'ROUTINE REVIEW', hi: false,
                zone: 'Lateral Forearm & Shoulder', auc: '0.946', prev: '67.0%',
                desc: 'Benign symmetric mole with uniform reticular or globular pigment distribution.',
                x: 0.56, y: -0.24, z: 0.08, targetAngle: -1.15, color: '#14b8a6'
            }},
            {{
                code: 'DF', name: 'Dermatofibroma', risk: 'ROUTINE REVIEW', hi: false,
                zone: 'Lower Leg / Anterior Shin', auc: '0.942', prev: '1.2%',
                desc: 'Firm benign dermal nodule displaying a classic central white scar-like patch and fine peripheral network.',
                x: -0.22, y: 0.92, z: 0.15, targetAngle: 0.50, color: '#06b6d4'
            }},
            {{
                code: 'VASC', name: 'Vascular Lesion', risk: 'ROUTINE REVIEW', hi: false,
                zone: 'Abdomen / Upper Torso', auc: '0.952', prev: '1.4%',
                desc: 'Cherry angioma or angiokeratoma composed of sharply demarcated red-purple vascular lacunae.',
                x: 0.12, y: -0.14, z: 0.23, targetAngle: -0.22, color: '#a855f7'
            }}
        ];

        // Build Procedural 3D Anatomical Human Body Mesh (Rings + Spine + Limbs)
        const rings = [];
        const edges = [];
        const pts = [];

        function addRing(y, rx, rz, n, xOff = 0, zOff = 0, group = 'torso') {{
            const startIdx = pts.length;
            for (let i = 0; i < n; i++) {{
                const a = (i / n) * Math.PI * 2;
                pts.push({{
                    x: xOff + Math.cos(a) * rx,
                    y: y,
                    z: zOff + Math.sin(a) * rz,
                    group: group
                }});
            }}
            for (let i = 0; i < n; i++) {{
                edges.push([startIdx + i, startIdx + ((i + 1) % n)]);
            }}
            rings.push({{ start: startIdx, n: n, group: group }});
            return startIdx;
        }}

        function connectRings(r1, r2) {{
            if (r1.n !== r2.n) return;
            for (let i = 0; i < r1.n; i++) {{
                edges.push([r1.start + i, r2.start + i]);
            }}
        }}

        // Head & Neck (ellipsoid stack)
        const headProfile = [
            [-1.48, 0.08, 0.09], [-1.42, 0.15, 0.17], [-1.33, 0.19, 0.21],
            [-1.23, 0.19, 0.21], [-1.13, 0.15, 0.18], [-1.05, 0.10, 0.12],
            [-0.96, 0.11, 0.11], [-0.88, 0.14, 0.12]
        ];
        const headRings = headProfile.map(([y, rx, rz]) => {{
            addRing(y, rx, rz, 14, 0, 0, 'head');
            return rings[rings.length - 1];
        }});
        for (let i = 0; i < headRings.length - 1; i++) connectRings(headRings[i], headRings[i + 1]);

        // Torso (shoulders -> chest -> waist -> pelvis)
        const torsoProfile = [
            [-0.82, 0.42, 0.20], [-0.70, 0.43, 0.23], [-0.54, 0.37, 0.23],
            [-0.36, 0.31, 0.20], [-0.18, 0.28, 0.19], [-0.02, 0.31, 0.21],
            [0.14, 0.35, 0.22], [0.28, 0.33, 0.20]
        ];
        const torsoRings = torsoProfile.map(([y, rx, rz]) => {{
            addRing(y, rx, rz, 18, 0, 0, 'torso');
            return rings[rings.length - 1];
        }});
        for (let i = 0; i < torsoRings.length - 1; i++) connectRings(torsoRings[i], torsoRings[i + 1]);

        // Left & Right Arms
        [-1, 1].forEach(side => {{
            const armNodes = [
                [side * 0.44, -0.74, 0.00, 0.10, 0.10],
                [side * 0.50, -0.54, 0.01, 0.09, 0.09],
                [side * 0.54, -0.32, 0.02, 0.08, 0.08],
                [side * 0.58, -0.10, 0.04, 0.072, 0.072],
                [side * 0.62,  0.12, 0.06, 0.058, 0.058],
                [side * 0.64,  0.26, 0.07, 0.048, 0.036]
            ];
            const armR = armNodes.map(([x, y, z, rx, rz]) => {{
                addRing(y, rx, rz, 10, x, z, 'limb');
                return rings[rings.length - 1];
            }});
            for (let i = 0; i < armR.length - 1; i++) connectRings(armR[i], armR[i + 1]);
        }});

        // Left & Right Legs
        [-1, 1].forEach(side => {{
            const legNodes = [
                [side * 0.18, 0.28, 0.00, 0.15, 0.16],
                [side * 0.19, 0.52, 0.01, 0.135, 0.14],
                [side * 0.20, 0.78, 0.02, 0.105, 0.11],
                [side * 0.21, 1.04, 0.00, 0.10, 0.105],
                [side * 0.22, 1.28, -0.01, 0.075, 0.08],
                [side * 0.22, 1.46, 0.05, 0.07, 0.13]
            ];
            const legR = legNodes.map(([x, y, z, rx, rz]) => {{
                addRing(y, rx, rz, 12, x, z, 'limb');
                return rings[rings.length - 1];
            }});
            for (let i = 0; i < legR.length - 1; i++) connectRings(legR[i], legR[i + 1]);
        }});

        // Build UI Pills
        let selectedIdx = 0;
        let autoSpin = !prefersReduced;
        let showScan = !prefersReduced;
        let rotY = HOTSPOTS[0].targetAngle;
        let targetRotY = null;
        let rotX = 0.08;
        let isDragging = false;
        let lastX = 0, lastY = 0;
        let scanT = 0;
        let projectedPins = [];

        const pillDock = document.getElementById('pillDock');
        HOTSPOTS.forEach((h, idx) => {{
            const btn = document.createElement('button');
            btn.className = 'dx-pill' + (idx === 0 ? ' selected risk-hi' : '');
            btn.textContent = h.code;
            btn.title = h.name + ' — ' + h.zone;
            btn.addEventListener('click', () => selectHotspot(idx, true));
            pillDock.appendChild(btn);
        }});

        function selectHotspot(idx, spinToTarget) {{
            selectedIdx = idx;
            const h = HOTSPOTS[idx];
            if (spinToTarget) {{
                targetRotY = h.targetAngle;
                autoSpin = false;
                document.getElementById('btnSpin').classList.remove('active');
            }}
            document.querySelectorAll('.dx-pill').forEach((el, i) => {{
                el.classList.toggle('selected', i === idx);
                el.classList.toggle('risk-hi', i === idx && h.hi);
            }});
            const card = document.getElementById('hudCard');
            card.classList.toggle('high-risk', h.hi);
            const codeEl = document.getElementById('hudCode');
            codeEl.textContent = h.code + ' • ' + h.risk;
            codeEl.style.background = h.hi ? 'rgba(239,68,68,0.22)' : 'rgba(20,184,166,0.22)';
            codeEl.style.color = h.hi ? '#fca5a5' : '#99f6e4';
            document.getElementById('hudAuc').textContent = 'AUC ' + h.auc;
            document.getElementById('hudTitle').textContent = h.name;
            document.getElementById('hudZone').textContent = 'Site: ' + h.zone;
            document.getElementById('hudDesc').textContent = h.desc;
            document.getElementById('hudPrev').textContent = h.prev;
        }}

        document.getElementById('btnSpin').addEventListener('click', (e) => {{
            autoSpin = !autoSpin;
            targetRotY = null;
            e.target.classList.toggle('active', autoSpin);
        }});
        document.getElementById('btnScan').addEventListener('click', (e) => {{
            showScan = !showScan;
            e.target.classList.toggle('active', showScan);
        }});

        // Mouse / Touch Drag Orbit + Click Marker Hit-Test
        function startDrag(cx, cy) {{
            isDragging = true;
            lastX = cx; lastY = cy;
            targetRotY = null;
        }}
        function moveDrag(cx, cy) {{
            if (!isDragging) return;
            const dx = cx - lastX, dy = cy - lastY;
            lastX = cx; lastY = cy;
            rotY += dx * 0.011;
            rotX = Math.max(-0.42, Math.min(0.42, rotX + dy * 0.006));
        }}
        pane.addEventListener('mousedown', (e) => startDrag(e.clientX, e.clientY));
        window.addEventListener('mousemove', (e) => moveDrag(e.clientX, e.clientY));
        window.addEventListener('mouseup', () => {{ isDragging = false; }});

        pane.addEventListener('touchstart', (e) => {{
            if (e.touches.length) startDrag(e.touches[0].clientX, e.touches[0].clientY);
        }}, {{ passive: true }});
        window.addEventListener('touchmove', (e) => {{
            if (e.touches.length) moveDrag(e.touches[0].clientX, e.touches[0].clientY);
        }}, {{ passive: true }});
        window.addEventListener('touchend', () => {{ isDragging = false; }});

        pane.addEventListener('click', (e) => {{
            const rect = pane.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            for (const pin of projectedPins) {{
                if (Math.hypot(mx - pin.sx, my - pin.sy) < 16) {{
                    selectHotspot(pin.idx, true);
                    break;
                }}
            }}
        }});

        function project(x, y, z) {{
            const cy = Math.cos(rotY), sy = Math.sin(rotY);
            const x1 = x * cy - z * sy;
            const z1 = x * sy + z * cy;
            const cx = Math.cos(rotX), sx = Math.sin(rotX);
            const y2 = y * cx - z1 * sx;
            const z2 = y * sx + z1 * cx;
            const fov = 4.2;
            const scale = (Math.min(W, H) * 0.31) * (fov / (fov + z2 + 1.1));
            const centerX = { 'W * 0.34' if compact else 'W * 0.50' };
            return {{
                sx: centerX + x1 * scale,
                sy: H * 0.50 + y2 * scale,
                z: z2,
                scale: scale
            }};
        }}

        function animate() {{
            ctx.clearRect(0, 0, W, H);
            scanT += 0.022;

            if (!isDragging) {{
                if (targetRotY !== null) {{
                    // Shortest-angle smooth lerp
                    let diff = ((targetRotY - rotY + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
                    rotY += diff * 0.09;
                    if (Math.abs(diff) < 0.01) targetRotY = null;
                }} else if (autoSpin) {{
                    rotY += 0.0085;
                }}
            }}

            // Floor holographic turntable pedestal
            const pedY = 1.56;
            ctx.save();
            for (let r = 0; r < 3; r++) {{
                const rad = 0.55 + r * 0.24;
                ctx.beginPath();
                for (let i = 0; i <= 40; i++) {{
                    const a = (i / 40) * Math.PI * 2;
                    const p = project(Math.cos(a) * rad, pedY, Math.sin(a) * rad);
                    if (i === 0) ctx.moveTo(p.sx, p.sy);
                    else ctx.lineTo(p.sx, p.sy);
                }}
                ctx.strokeStyle = r === 0 ? 'rgba(45, 212, 191, 0.42)' : 'rgba(56, 189, 248, 0.16)';
                ctx.lineWidth = r === 0 ? 1.4 : 1;
                ctx.stroke();
            }}
            ctx.restore();

            // Project all body vertices
            const projPts = pts.map(p => project(p.x, p.y, p.z));
            const scanY = Math.sin(scanT) * 1.45;

            // Draw glowing anatomical wireframe edges
            ctx.lineCap = 'round';
            for (let i = 0; i < edges.length; i++) {{
                const a = projPts[edges[i][0]];
                const b = projPts[edges[i][1]];
                const avgZ = (a.z + b.z) * 0.5;
                const depthAlpha = Math.max(0.08, Math.min(0.62, (1.1 - avgZ) * 0.34));
                const avgY = (pts[edges[i][0]].y + pts[edges[i][1]].y) * 0.5;
                const nearScan = showScan ? Math.max(0, 1 - Math.abs(avgY - scanY) * 4.5) : 0;
                ctx.beginPath();
                ctx.moveTo(a.sx, a.sy);
                ctx.lineTo(b.sx, b.sy);
                if (nearScan > 0.1) {{
                    ctx.strokeStyle = `rgba(94, 234, 212, ${{Math.min(0.95, depthAlpha + nearScan * 0.6)}})`;
                    ctx.lineWidth = 1.0 + nearScan * 1.1;
                }} else {{
                    ctx.strokeStyle = `rgba(56, 189, 248, ${{depthAlpha}})`;
                    ctx.lineWidth = 0.85;
                }}
                ctx.stroke();
            }}

            // Subtle anatomical vertex nodes
            for (let i = 0; i < projPts.length; i += 2) {{
                const p = projPts[i];
                const alpha = Math.max(0.12, Math.min(0.75, (1.1 - p.z) * 0.42));
                ctx.fillStyle = `rgba(153, 246, 228, ${{alpha}})`;
                ctx.beginPath();
                ctx.arc(p.sx, p.sy, 1.35, 0, Math.PI * 2);
                ctx.fill();
            }}

            // Sweeping horizontal laser scan ring
            if (showScan) {{
                ctx.beginPath();
                for (let i = 0; i <= 40; i++) {{
                    const a = (i / 40) * Math.PI * 2;
                    const p = project(Math.cos(a) * 0.72, scanY, Math.sin(a) * 0.46);
                    if (i === 0) ctx.moveTo(p.sx, p.sy);
                    else ctx.lineTo(p.sx, p.sy);
                }}
                ctx.strokeStyle = 'rgba(45, 212, 191, 0.65)';
                ctx.lineWidth = 1.8;
                ctx.shadowColor = '#2dd4bf';
                ctx.shadowBlur = 10;
                ctx.stroke();
                ctx.shadowBlur = 0;
            }}

            // Project & z-sort the 7 HAM10000 anatomical lesion markers
            projectedPins = HOTSPOTS.map((h, idx) => {{
                const p = project(h.x, h.y, h.z);
                return {{ ...p, h, idx }};
            }}).sort((a, b) => b.z - a.z);

            const pulse = (Math.sin(scanT * 2.6) + 1) * 0.5;
            for (const pin of projectedPins) {{
                const isSel = pin.idx === selectedIdx;
                const frontBoost = pin.z < 0.25 ? 1.0 : 0.42;

                // Expanding radar ring on selected or high-priority pins
                if (isSel || pin.h.hi) {{
                    const rPulse = (isSel ? 9 : 6) + pulse * (isSel ? 12 : 6);
                    ctx.beginPath();
                    ctx.arc(pin.sx, pin.sy, rPulse, 0, Math.PI * 2);
                    ctx.strokeStyle = pin.h.color;
                    ctx.globalAlpha = (1 - pulse * 0.75) * frontBoost * (isSel ? 0.85 : 0.45);
                    ctx.lineWidth = isSel ? 2.0 : 1.2;
                    ctx.stroke();
                    ctx.globalAlpha = 1;
                }}

                // Core glowing lesion node
                ctx.beginPath();
                ctx.arc(pin.sx, pin.sy, isSel ? 6.2 : 4.2, 0, Math.PI * 2);
                ctx.fillStyle = pin.h.color;
                ctx.globalAlpha = frontBoost;
                ctx.shadowColor = pin.h.color;
                ctx.shadowBlur = isSel ? 16 : 8;
                ctx.fill();
                ctx.shadowBlur = 0;

                ctx.beginPath();
                ctx.arc(pin.sx, pin.sy, isSel ? 2.4 : 1.6, 0, Math.PI * 2);
                ctx.fillStyle = '#ffffff';
                ctx.fill();
                ctx.globalAlpha = 1;

                // Crisp label tag on selected pin
                if (isSel) {{
                    const lx = pin.sx + 12, ly = pin.sy - 10;
                    ctx.font = '700 10.5px ui-monospace, monospace';
                    const tw = ctx.measureText(pin.h.code).width + 12;
                    ctx.fillStyle = 'rgba(5, 15, 30, 0.86)';
                    ctx.strokeStyle = pin.h.color;
                    ctx.lineWidth = 1.2;
                    ctx.beginPath();
                    ctx.roundRect(lx, ly - 10, tw, 18, 5);
                    ctx.fill();
                    ctx.stroke();
                    ctx.fillStyle = '#ffffff';
                    ctx.fillText(pin.h.code, lx + 6, ly + 2);
                }}
            }}

            if (!prefersReduced) {{
                requestAnimationFrame(animate);
            }}
        }}
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)


def render_3d_skin_layers_model(height: int = 415):
    """
    Render an interactive 3D rotating skin cross-section (Epidermis, Basal Junction,
    Dermis with pulsing capillaries, Subcutis) with live-morphing pathology depth
    visualization across Healthy Skin, MEL, BCC, AKIEC, NV, BKL, and VASC.
    """
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
            width: 100%; height: 100%; background: transparent; overflow: hidden;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            user-select: none;
        }}
        .skin-card {{
            width: 100%;
            height: {height - 4}px;
            border-radius: 18px;
            background: linear-gradient(155deg, #07162a 0%, #0d2742 56%, #0d3b4e 100%);
            border: 1px solid rgba(94, 234, 212, 0.24);
            box-shadow: 0 18px 38px -12px rgba(5, 15, 30, 0.36);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .header-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 11px 16px 6px 16px;
        }}
        .title-chip {{
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #99f6e4;
        }}
        .sub-hint {{
            font-size: 10.5px;
            color: #94a3b8;
        }}
        .body-grid {{
            flex: 1;
            display: grid;
            grid-template-columns: 1.22fr 0.78fr;
            min-height: 0;
            overflow: hidden;
            align-items: center;
        }}
        .canvas-box {{
            position: relative;
            width: 100%;
            height: 100%;
            min-height: 0;
            overflow: hidden;
            cursor: grab;
        }}
        .canvas-box:active {{ cursor: grabbing; }}
        canvas#skinCanvas {{ width: 100%; height: 100%; display: block; }}
        .info-pane {{
            padding: 10px 16px 10px 4px;
            color: #f8fafc;
        }}
        .depth-box {{
            background: rgba(5, 15, 30, 0.78);
            border: 1px solid rgba(94, 234, 212, 0.26);
            border-radius: 14px;
            padding: 13px 14px;
        }}
        .depth-tag {{
            display: inline-block;
            font-family: ui-monospace, monospace;
            font-size: 10px;
            font-weight: 800;
            padding: 2px 8px;
            border-radius: 6px;
            margin-bottom: 6px;
        }}
        .depth-title {{
            font-size: 14.5px;
            font-weight: 800;
            margin-bottom: 4px;
        }}
        .depth-layer {{
            font-size: 11px;
            color: #5eead4;
            font-weight: 600;
            margin-bottom: 6px;
        }}
        .depth-desc {{
            font-size: 11.5px;
            color: #cbd5e1;
            line-height: 1.48;
            margin-bottom: 10px;
        }}
        .layer-legend {{
            display: grid;
            gap: 4px;
            font-size: 10.5px;
            color: #94a3b8;
            border-top: 1px solid rgba(148,163,184,0.16);
            padding-top: 8px;
        }}
        .leg-row {{ display: flex; align-items: center; gap: 7px; }}
        .swatch {{ width: 10px; height: 10px; border-radius: 3px; flex-shrink: 0; }}
        .mode-bar {{
            position: relative;
            z-index: 10;
            flex-shrink: 0;
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            justify-content: center;
            padding: 8px 12px 10px 12px;
            background: rgba(4, 12, 24, 0.78);
            border-top: 1px solid rgba(94, 234, 212, 0.16);
        }}
        .mode-btn {{
            font-size: 10.5px;
            font-weight: 700;
            padding: 5px 10px;
            border-radius: 999px;
            background: rgba(15, 41, 66, 0.72);
            color: #cbd5e1;
            border: 1px solid rgba(148, 163, 184, 0.25);
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .mode-btn:hover {{ border-color: #5eead4; color: #fff; }}
        .mode-btn.active {{
            background: linear-gradient(135deg, #0d9488, #0891b2);
            border-color: #99f6e4;
            color: #ffffff;
            box-shadow: 0 0 12px rgba(20, 184, 166, 0.45);
        }}
        .mode-btn.active.danger {{
            background: linear-gradient(135deg, #dc2626, #b91c1c);
            border-color: #fca5a5;
            box-shadow: 0 0 12px rgba(239, 68, 68, 0.45);
        }}
    </style>
    </head>
    <body>
    <div class="skin-card">
        <div class="header-row">
            <div class="title-chip">3D Cutaneous Histology &amp; Invasion Depth Simulator</div>
            <div class="sub-hint">Drag tissue block to inspect layers • Select pathology below</div>
        </div>
        <div class="body-grid">
            <div class="canvas-box" id="skinBox"><canvas id="skinCanvas"></canvas></div>
            <div class="info-pane">
                <div class="depth-box">
                    <span class="depth-tag" id="dTag" style="background:rgba(239,68,68,0.22); color:#fca5a5;">INVASIVE • HIGH PRIORITY</span>
                    <div class="depth-title" id="dTitle">Melanoma (MEL)</div>
                    <div class="depth-layer" id="dLayer">Depth: Epidermis → Reticular Dermis (Breslow)</div>
                    <div class="depth-desc" id="dDesc">Atypical melanocytes proliferate asymmetrically along the basal junction and invade downward into the vascular dermis.</div>
                    <div class="layer-legend">
                        <div class="leg-row"><span class="swatch" style="background:#f5c6a5;"></span><strong>Epidermis</strong> — Stratum corneum &amp; keratinocytes</div>
                        <div class="leg-row"><span class="swatch" style="background:#2dd4bf;"></span><strong>Basal Junction</strong> — Melanocyte layer (DEJ)</div>
                        <div class="leg-row"><span class="swatch" style="background:#e07a7a;"></span><strong>Dermis</strong> — Collagen matrix &amp; blood vessels</div>
                        <div class="leg-row"><span class="swatch" style="background:#facc15;"></span><strong>Subcutis</strong> — Hypodermal adipose tissue</div>
                    </div>
                </div>
            </div>
        </div>
        <div class="mode-bar" id="modeBar"></div>
    </div>

    <script>
    (function() {{
        const canvas = document.getElementById('skinCanvas');
        const box = document.getElementById('skinBox');
        const ctx = canvas.getContext('2d');
        const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        let W = 400, H = 300;
        function resize() {{
            const r = box.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            W = Math.max(r.width, 240);
            H = Math.max(r.height, 220);
            canvas.width = W * dpr;
            canvas.height = H * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener('resize', resize);

        const PROFILES = [
            {{
                key: 'mel', label: 'Melanoma (MEL)', tag: 'INVASIVE • HIGH PRIORITY', danger: true,
                layer: 'Depth: Epidermis → Deep Dermis (Breslow)',
                desc: 'Irregular asymmetric melanocytic clusters breach the basement membrane, infiltrating collagen and nearby capillaries.',
                lesionRadius: 0.48, lesionDepth: 0.92, domeHeight: 0.14, color: '#451a1a', glow: '#ef4444', asym: 0.36, vessels: 1.5
            }},
            {{
                key: 'bcc', label: 'Basal Cell (BCC)', tag: 'DERMAL NODULE • HIGH PRIORITY', danger: true,
                layer: 'Depth: Basal Layer → Papillary Dermis',
                desc: 'Pearly translucent basaloid nests bud downward from the epidermis accompanied by prominent arborizing vessels.',
                lesionRadius: 0.42, lesionDepth: 0.62, domeHeight: 0.22, color: '#c25959', glow: '#f97316', asym: 0.14, vessels: 1.8
            }},
            {{
                key: 'akiec', label: 'Actinic Keratosis (AKIEC)', tag: 'PRE-MALIGNANT • HIGH PRIORITY', danger: true,
                layer: 'Depth: Superficial Epidermis (In Situ)',
                desc: 'UV-damaged atypical keratinocytes produce rough hyperkeratotic scaling confined above the basement membrane.',
                lesionRadius: 0.52, lesionDepth: 0.20, domeHeight: 0.12, color: '#d97706', glow: '#f59e0b', asym: 0.22, vessels: 0.9
            }},
            {{
                key: 'nv', label: 'Nevus (NV)', tag: 'BENIGN NEST • ROUTINE', danger: false,
                layer: 'Depth: Dermal-Epidermal Junction',
                desc: 'Well-circumscribed, symmetric nests of uniform melanocytes anchored cleanly at the junction without invasion.',
                lesionRadius: 0.32, lesionDepth: 0.28, domeHeight: 0.10, color: '#78350f', glow: '#14b8a6', asym: 0.04, vessels: 0.6
            }},
            {{
                key: 'vasc', label: 'Vascular (VASC)', tag: 'VASCULAR LACUNAE • ROUTINE', danger: false,
                layer: 'Depth: Superficial Dermal Capillaries',
                desc: 'Dilated benign capillary loops cluster near the dermal papillae creating bright red-purple dermoscopic lagoons.',
                lesionRadius: 0.34, lesionDepth: 0.45, domeHeight: 0.18, color: '#b91c1c', glow: '#a855f7', asym: 0.06, vessels: 2.2
            }},
            {{
                key: 'healthy', label: 'Healthy Skin', tag: 'NORMAL HISTOLOGY', danger: false,
                layer: 'Depth: Intact Stratified Architecture',
                desc: 'Uniform epidermal barrier, regular melanocyte spacing along the basal membrane, and organized dermal collagen.',
                lesionRadius: 0.0, lesionDepth: 0.0, domeHeight: 0.0, color: '#2dd4bf', glow: '#2dd4bf', asym: 0.0, vessels: 0.6
            }}
        ];

        let active = PROFILES[0];
        let curDepth = active.lesionDepth, curRad = active.lesionRadius, curDome = active.domeHeight;
        let rotY = 0.62, rotX = 0.42, isDragging = false, lx = 0, ly = 0, t = 0;

        const modeBar = document.getElementById('modeBar');
        PROFILES.forEach((p, idx) => {{
            const b = document.createElement('button');
            b.className = 'mode-btn' + (idx === 0 ? ' active danger' : '');
            b.textContent = p.label;
            b.addEventListener('click', () => {{
                active = p;
                document.querySelectorAll('.mode-btn').forEach((el, i) => {{
                    el.classList.toggle('active', i === idx);
                    el.classList.toggle('danger', i === idx && p.danger);
                }});
                const tagEl = document.getElementById('dTag');
                tagEl.textContent = p.tag;
                tagEl.style.background = p.danger ? 'rgba(239,68,68,0.22)' : 'rgba(20,184,166,0.22)';
                tagEl.style.color = p.danger ? '#fca5a5' : '#99f6e4';
                document.getElementById('dTitle').textContent = p.label;
                document.getElementById('dLayer').textContent = p.layer;
                document.getElementById('dDesc').textContent = p.desc;
            }});
            modeBar.appendChild(b);
        }});

        box.addEventListener('mousedown', e => {{ isDragging = true; lx = e.clientX; ly = e.clientY; }});
        window.addEventListener('mousemove', e => {{
            if (!isDragging) return;
            rotY += (e.clientX - lx) * 0.01;
            rotX = Math.max(0.18, Math.min(0.88, rotX + (e.clientY - ly) * 0.007));
            lx = e.clientX; ly = e.clientY;
        }});
        window.addEventListener('mouseup', () => {{ isDragging = false; }});

        function proj(x, y, z) {{
            const cy = Math.cos(rotY), sy = Math.sin(rotY);
            const x1 = x * cy - z * sy;
            const z1 = x * sy + z * cy;
            const cx = Math.cos(rotX), sx = Math.sin(rotX);
            const y2 = y * cx - z1 * sx;
            const z2 = y * sx + z1 * cx;
            const fov = 4.8;
            const sc = Math.min(W, H) * 0.28 * (fov / (fov + z2 + 1.4));
            return {{ sx: W * 0.48 + x1 * sc, sy: H * 0.49 + y2 * sc, z: z2, sc }};
        }}

        function drawSlab(yTop, yBot, topCol, sideColA, sideColB) {{
            const s = 0.95;
            const c = [
                [-s, yTop, -s], [s, yTop, -s], [s, yTop, s], [-s, yTop, s],
                [-s, yBot, -s], [s, yBot, -s], [s, yBot, s], [-s, yBot, s]
            ].map(([x, y, z]) => proj(x, y, z));

            const faces = [
                {{ idx: [0, 1, 5, 4], col: sideColA }},
                {{ idx: [1, 2, 6, 5], col: sideColB }},
                {{ idx: [2, 3, 7, 6], col: sideColA }},
                {{ idx: [3, 0, 4, 7], col: sideColB }},
                {{ idx: [0, 1, 2, 3], col: topCol }}
            ];
            faces.forEach(f => {{
                f.z = f.idx.reduce((acc, k) => acc + c[k].z, 0) / 4;
            }});
            faces.sort((a, b) => b.z - a.z);
            for (const f of faces) {{
                ctx.beginPath();
                f.idx.forEach((k, i) => {{
                    if (i === 0) ctx.moveTo(c[k].sx, c[k].sy);
                    else ctx.lineTo(c[k].sx, c[k].sy);
                }});
                ctx.closePath();
                ctx.fillStyle = f.col;
                ctx.fill();
                ctx.strokeStyle = 'rgba(255,255,255,0.12)';
                ctx.lineWidth = 0.9;
                ctx.stroke();
            }}
        }}

        function animate() {{
            ctx.clearRect(0, 0, W, H);
            t += 0.025;
            if (!isDragging && !prefersReduced) rotY += 0.0055;

            // Smooth morph transitions
            curDepth += (active.lesionDepth - curDepth) * 0.1;
            curRad += (active.lesionRadius - curRad) * 0.1;
            curDome += (active.domeHeight - curDome) * 0.1;

            // Draw bottom-to-top tissue slabs (Subcutis -> Dermis -> Basal -> Epidermis)
            drawSlab(0.45, 0.85, 'rgba(250, 204, 21, 0.28)', 'rgba(234, 179, 8, 0.34)', 'rgba(202, 138, 4, 0.28)');
            drawSlab(-0.22, 0.45, 'rgba(244, 114, 182, 0.26)', 'rgba(224, 122, 122, 0.36)', 'rgba(190, 90, 95, 0.30)');
            drawSlab(-0.30, -0.22, 'rgba(45, 212, 191, 0.45)', 'rgba(20, 184, 166, 0.55)', 'rgba(13, 148, 136, 0.45)');
            drawSlab(-0.62, -0.30, 'rgba(245, 198, 165, 0.44)', 'rgba(229, 176, 138, 0.40)', 'rgba(204, 148, 110, 0.34)');

            // Pulsing dermal capillaries
            const vPulse = 0.55 + 0.45 * Math.sin(t * 2.2);
            for (let v = 0; v < 5; v++) {{
                const vx = -0.68 + v * 0.34;
                ctx.beginPath();
                for (let k = 0; k <= 14; k++) {{
                    const f = k / 14;
                    const y = 0.42 - f * 0.58;
                    const z = Math.sin(f * Math.PI * 2 + v + t * 0.5) * 0.35;
                    const x = vx + Math.cos(f * Math.PI * 3 + v) * 0.08;
                    const p = proj(x, y, z);
                    if (k === 0) ctx.moveTo(p.sx, p.sy);
                    else ctx.lineTo(p.sx, p.sy);
                }}
                ctx.strokeStyle = `rgba(248, 113, 113, ${{Math.min(0.9, 0.32 * active.vessels * vPulse)}})`;
                ctx.lineWidth = 1.2 + active.vessels * 0.45;
                ctx.stroke();
            }}

            // 3D Live-Morphing Skin Lesion Volume (surface dome + invasive downward cone)
            if (curRad > 0.02) {{
                const slices = 10;
                const segs = 20;
                for (let s = 0; s <= slices; s++) {{
                    const frac = s / slices;
                    const y = (-0.62 - curDome * (1 - frac)) + frac * (curDome + curDepth);
                    const rLayer = curRad * Math.sin(Math.max(0.08, (1 - frac * 0.85)) * Math.PI * 0.85);
                    ctx.beginPath();
                    for (let i = 0; i <= segs; i++) {{
                        const a = (i / segs) * Math.PI * 2;
                        const wobble = 1 + active.asym * Math.sin(a * 3 + 0.8) + active.asym * 0.5 * Math.cos(a * 5);
                        const p = proj(Math.cos(a) * rLayer * wobble, y, Math.sin(a) * rLayer * wobble);
                        if (i === 0) ctx.moveTo(p.sx, p.sy);
                        else ctx.lineTo(p.sx, p.sy);
                    }}
                    ctx.closePath();
                    ctx.fillStyle = active.color;
                    ctx.globalAlpha = 0.24 + (1 - frac) * 0.24;
                    ctx.fill();
                    ctx.strokeStyle = active.glow;
                    ctx.globalAlpha = 0.72;
                    ctx.lineWidth = s === 0 ? 1.8 : 1.0;
                    ctx.stroke();
                    ctx.globalAlpha = 1;
                }}

                // Glowing depth ruler indicator line on right edge of lesion
                const pTop = proj(curRad + 0.14, -0.62, 0);
                const pBot = proj(curRad + 0.14, -0.62 + curDepth, 0);
                ctx.beginPath();
                ctx.moveTo(pTop.sx, pTop.sy);
                ctx.lineTo(pBot.sx, pBot.sy);
                ctx.strokeStyle = active.glow;
                ctx.lineWidth = 2.0;
                ctx.setLineDash([4, 3]);
                ctx.stroke();
                ctx.setLineDash([]);

                ctx.fillStyle = '#ffffff';
                ctx.font = '700 10px ui-monospace, monospace';
                ctx.fillText(`Depth ${{(curDepth * 3.4).toFixed(1)}} mm`, pBot.sx + 6, (pTop.sy + pBot.sy) * 0.5 + 3);
            }}

            if (!prefersReduced) requestAnimationFrame(animate);
        }}
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)


def render_3d_dermoscope_cnn_model(height: int = 365):
    """
    Render an interactive 3D Polarized Dermoscope -> MobileNetV2 Feature-Map Tensor
    Pipeline visualizer with traveling data pulses, drag-to-orbit camera, and
    an interactive 'Fire Forward Pass' button.
    """
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        html, body {{
            width: 100%; height: 100%; background: transparent; overflow: hidden;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            user-select: none;
        }}
        .pipe-wrap {{
            width: 100%;
            height: {height - 4}px;
            border-radius: 18px;
            background:
                radial-gradient(480px 240px at 78% 25%, rgba(6, 182, 212, 0.22), transparent 68%),
                linear-gradient(145deg, #061326 0%, #0b243f 55%, #0d3d52 100%);
            border: 1px solid rgba(94, 234, 212, 0.24);
            box-shadow: 0 18px 36px -12px rgba(5, 15, 30, 0.36);
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }}
        .top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 10px 16px 4px 16px;
        }}
        .lbl {{
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #99f6e4;
        }}
        .fire-btn {{
            background: linear-gradient(135deg, #0d9488, #06b6d4);
            color: #ffffff;
            border: 1px solid rgba(153, 246, 228, 0.5);
            border-radius: 8px;
            padding: 5px 12px;
            font-size: 11px;
            font-weight: 700;
            cursor: pointer;
            box-shadow: 0 0 14px rgba(20, 184, 166, 0.4);
            transition: transform 0.15s ease, filter 0.15s ease;
        }}
        .fire-btn:hover {{ transform: translateY(-1px); filter: brightness(1.1); }}
        .fire-btn:active {{ transform: scale(0.96); }}
        .stage {{
            flex: 1;
            min-height: 0;
            position: relative;
            cursor: grab;
        }}
        .stage:active {{ cursor: grabbing; }}
        canvas#cnnCanvas {{ width: 100%; height: 100%; display: block; }}
        .legend-bar {{
            display: flex;
            justify-content: space-around;
            flex-wrap: wrap;
            gap: 4px 10px;
            padding: 6px 10px 8px 10px;
            background: rgba(4, 12, 24, 0.62);
            border-top: 1px solid rgba(94, 234, 212, 0.14);
            font-family: ui-monospace, monospace;
            font-size: 9.5px;
            color: #cbd5e1;
            flex-shrink: 0;
        }}
        .legend-bar span strong {{ color: #5eead4; }}
    </style>
    </head>
    <body>
    <div class="pipe-wrap">
        <div class="top">
            <div class="lbl">3D Polarized Dermoscope → MobileNetV2 Feature Tensor Flow</div>
            <button class="fire-btn" id="fireBtn">⚡ Fire Forward Pass</button>
        </div>
        <div class="stage" id="cnnStage"><canvas id="cnnCanvas"></canvas></div>
        <div class="legend-bar">
            <span><strong>1.</strong> Polarized Dermoscope</span>
            <span><strong>2.</strong> 224×224×3 RGB</span>
            <span><strong>3.</strong> 17 Inverted Residual Blocks</span>
            <span><strong>4.</strong> 7×7×1280 Grad-CAM</span>
            <span><strong>5.</strong> 7-Class Softmax</span>
        </div>
    </div>
    <script>
    (function() {{
        const canvas = document.getElementById('cnnCanvas');
        const stage = document.getElementById('cnnStage');
        const ctx = canvas.getContext('2d');
        const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

        let W = 680, H = 260;
        function resize() {{
            const r = stage.getBoundingClientRect();
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            W = Math.max(r.width, 320);
            H = Math.max(r.height, 200);
            canvas.width = W * dpr;
            canvas.height = H * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener('resize', resize);

        let rotY = -0.34, rotX = 0.24, dragging = false, lx = 0, ly = 0;
        let t = 0;
        let pulsePos = -2.2;

        document.getElementById('fireBtn').addEventListener('click', () => {{
            pulsePos = -2.1;
        }});

        stage.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
        window.addEventListener('mousemove', e => {{
            if (!dragging) return;
            rotY = Math.max(-0.95, Math.min(0.65, rotY + (e.clientX - lx) * 0.008));
            rotX = Math.max(-0.35, Math.min(0.62, rotX + (e.clientY - ly) * 0.006));
            lx = e.clientX; ly = e.clientY;
        }});
        window.addEventListener('mouseup', () => {{ dragging = false; }});

        function proj(x, y, z) {{
            const cy = Math.cos(rotY), sy = Math.sin(rotY);
            const x1 = x * cy - z * sy;
            const z1 = x * sy + z * cy;
            const cx = Math.cos(rotX), sx = Math.sin(rotX);
            const y2 = y * cx - z1 * sx;
            const z2 = y * sx + z1 * cx;
            const fov = 5.4;
            const sc = Math.min(W * 0.21, H * 0.56) * (fov / (fov + z2 + 1.5));
            return {{ sx: W * 0.50 + x1 * sc, sy: H * 0.50 + y2 * sc, z: z2, sc }};
        }}

        const LAYERS = [
            {{ x: -1.75, h: 0.72, d: 0.72, name: '224×224×3', col: '#38bdf8' }},
            {{ x: -1.10, h: 0.60, d: 0.60, name: '112×112×32', col: '#2dd4bf' }},
            {{ x: -0.45, h: 0.48, d: 0.48, name: '56×56×96', col: '#14b8a6' }},
            {{ x:  0.18, h: 0.38, d: 0.38, name: '28×28×320', col: '#06b6d4' }},
            {{ x:  0.78, h: 0.30, d: 0.30, name: '7×7×1280 CAM', col: '#f59e0b' }},
            {{ x:  1.38, h: 0.52, d: 0.14, name: '256 MLP', col: '#a855f7' }},
            {{ x:  1.92, h: 0.42, d: 0.12, name: '7 Softmax', col: '#ef4444' }}
        ];

        function drawPlane(layer, glowBoost) {{
            const h = layer.h, d = layer.d, x = layer.x;
            const pts = [
                proj(x, -h, -d), proj(x, -h, d), proj(x, h, d), proj(x, h, -d)
            ];
            ctx.beginPath();
            pts.forEach((p, i) => i === 0 ? ctx.moveTo(p.sx, p.sy) : ctx.lineTo(p.sx, p.sy));
            ctx.closePath();
            ctx.fillStyle = layer.col;
            ctx.globalAlpha = 0.18 + glowBoost * 0.32;
            ctx.fill();
            ctx.globalAlpha = 0.85;
            ctx.strokeStyle = glowBoost > 0.2 ? '#ffffff' : layer.col;
            ctx.lineWidth = 1.4 + glowBoost * 1.4;
            if (glowBoost > 0.2) {{
                ctx.shadowColor = layer.col;
                ctx.shadowBlur = 14;
            }}
            ctx.stroke();
            ctx.shadowBlur = 0;
            ctx.globalAlpha = 1;

            // Internal tensor grid lines
            for (let g = -1; g <= 1; g += 1) {{
                const a = proj(x, g * h * 0.5, -d);
                const b = proj(x, g * h * 0.5, d);
                ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy);
                ctx.strokeStyle = 'rgba(255,255,255,0.16)'; ctx.lineWidth = 0.7; ctx.stroke();
            }}

            const lblP = proj(x, h + 0.22, 0);
            ctx.fillStyle = glowBoost > 0.25 ? '#ffffff' : '#cbd5e1';
            ctx.font = '700 9.5px ui-monospace, monospace';
            ctx.textAlign = 'center';
            ctx.fillText(layer.name, lblP.sx, lblP.sy);
        }}

        function animate() {{
            ctx.clearRect(0, 0, W, H);
            t += 0.025;
            if (!prefersReduced) {{
                pulsePos += 0.036;
                if (pulsePos > 2.35) pulsePos = -2.2;
                if (!dragging) rotY = -0.34 + Math.sin(t * 0.45) * 0.14;
            }}

            // Polarized optical cone left of input layer
            const lens = proj(-2.35, 0, 0);
            const t1 = proj(-1.75, -0.58, 0);
            const t2 = proj(-1.75, 0.58, 0);
            ctx.beginPath();
            ctx.moveTo(lens.sx, lens.sy);
            ctx.lineTo(t1.sx, t1.sy);
            ctx.lineTo(t2.sx, t2.sy);
            ctx.closePath();
            ctx.fillStyle = 'rgba(45, 212, 191, 0.14)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(94, 234, 212, 0.45)';
            ctx.lineWidth = 1;
            ctx.stroke();

            // Dermoscope lens ring
            ctx.beginPath();
            ctx.arc(lens.sx, lens.sy, 14, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(6, 182, 212, 0.32)';
            ctx.fill();
            ctx.strokeStyle = '#5eead4';
            ctx.lineWidth = 2.2;
            ctx.stroke();

            // Connecting feature-flow rays between consecutive layers
            for (let i = 0; i < LAYERS.length - 1; i++) {{
                const A = LAYERS[i], B = LAYERS[i + 1];
                [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([sy, sz]) => {{
                    const p1 = proj(A.x, sy * A.h * 0.65, sz * A.d * 0.65);
                    const p2 = proj(B.x, sy * B.h * 0.65, sz * B.d * 0.65);
                    ctx.beginPath();
                    ctx.moveTo(p1.sx, p1.sy);
                    ctx.lineTo(p2.sx, p2.sy);
                    ctx.strokeStyle = 'rgba(94, 234, 212, 0.17)';
                    ctx.lineWidth = 0.9;
                    ctx.stroke();
                }});
            }}

            // Render layers with wave activation glow as pulse passes
            for (const L of LAYERS) {{
                const boost = Math.max(0, 1 - Math.abs(pulsePos - L.x) * 2.1);
                drawPlane(L, boost);
            }}

            // Traveling glowing data packet along central axis
            const packet = proj(pulsePos, Math.sin(t * 4) * 0.08, 0);
            ctx.beginPath();
            ctx.arc(packet.sx, packet.sy, 5.5, 0, Math.PI * 2);
            ctx.fillStyle = '#ffffff';
            ctx.shadowColor = '#2dd4bf';
            ctx.shadowBlur = 16;
            ctx.fill();
            ctx.shadowBlur = 0;

            if (!prefersReduced) requestAnimationFrame(animate);
        }}
        animate();
    }})();
    </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)
