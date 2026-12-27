"""Self-contained pure-WebGL2 single-canvas Before/After Wipe-Slider 3DGS Viewer.

Generates the CSS, HTML markup, and zero-dependency WebGL2/JS runtime for embedding an
interactive orbitable 3D Gaussian Splatting Before/After wipe viewer directly inside the
flagship research essay (served on any static HTTP server), with
automatic static-image fallback on `file://`, WebGL2-disabled browsers, and `@media print`.
"""

from __future__ import annotations

import html
from typing import Any

WEBGL_VIEWER_CSS = """
  /* Interactive WebGL2 3DGS Before/After Wipe Viewer */
  .gl-widget {
    margin: 26px 0 30px;
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    background: #fff;
    box-shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .gl-hdr {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 13px 16px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .gl-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .gl-tab {
    font-size: 12.2px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--ink);
    cursor: pointer;
    transition: all 0.12s;
  }
  .gl-tab.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  .gl-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 10;
    min-height: 300px;
    max-height: 540px;
    background: #eaf0f7;
    overflow: hidden;
    user-select: none;
  }
  .gl-canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  .gl-canvas.dragging { cursor: grabbing; }
  .gl-fallback {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: none;
  }
  .gl-stage.is-fallback .gl-canvas,
  .gl-stage.is-fallback .gl-wipe-line,
  .gl-stage.is-fallback .gl-activate,
  .gl-stage.is-fallback .gl-badge { display: none !important; }
  .gl-stage.is-fallback .gl-fallback { display: block; }
  .gl-wipe-line {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: rgba(255, 255, 255, 0.95);
    box-shadow: 0 0 8px rgba(15, 23, 42, 0.45);
    pointer-events: none;
    z-index: 4;
  }
  .gl-wipe-knob {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #0f172a;
    color: #fff;
    border: 2px solid #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 700;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    pointer-events: auto;
    cursor: ew-resize;
    touch-action: none;
  }
  .gl-badge {
    position: absolute;
    top: 10px;
    padding: 4px 9px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
    background: rgba(15, 23, 42, 0.78);
    color: #fff;
    backdrop-filter: blur(4px);
    z-index: 5;
    pointer-events: none;
  }
  .gl-badge.left { left: 10px; }
  .gl-badge.right { right: 10px; background: rgba(15, 118, 110, 0.88); }
  .gl-activate {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: flex-end;
    justify-content: center;
    padding-bottom: 14px;
    z-index: 6;
    background: linear-gradient(to top, rgba(15, 23, 42, 0.28), transparent 36%);
    cursor: pointer;
  }
  .gl-activate span {
    background: rgba(15, 23, 42, 0.88);
    color: #fff;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
  }
  .gl-activate.hidden { display: none; }
  .gl-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px;
    background: #f8fafc;
    border-top: 1px solid var(--border);
    font-size: 12.2px;
    color: var(--muted);
  }
  .gl-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .gl-controls input[type="range"] { width: 130px; accent-color: var(--accent); }
  .gl-btn {
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--ink);
    cursor: pointer;
  }
  .gl-btn.primary {
    background: var(--win);
    color: #fff;
    border-color: var(--win);
  }
  .gl-btn.active {
    background: #0f172a;
    color: #fff;
    border-color: #0f172a;
  }
  .gl-code-strip {
    display: grid;
    grid-template-columns: 1.36fr 1fr;
    gap: 14px;
    padding: 13px 15px;
    background: #0f172a;
    color: #e2e8f0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    line-height: 1.5;
    border-top: 1px solid #1e293b;
  }
  .gl-code-strip > div { min-width: 0; }
  .gl-code-strip pre { margin: 0; overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
  .gl-code-hdr {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif;
    font-size: 10.8px;
    font-weight: 700;
    letter-spacing: 0.01em;
    color: #cbd5e1;
    margin-bottom: 6px;
  }
  @media (max-width: 720px) {
    .gl-code-strip { grid-template-columns: 1fr; }
    .gl-stage { aspect-ratio: 4 / 3; }
  }
  @media print {
    .gl-widget { break-inside: avoid; page-break-inside: avoid; margin: 10px 0 14px; }
    .gl-hdr { padding: 8px 12px; }
    .gl-canvas, .gl-wipe-line, .gl-activate, .gl-bar, .gl-tabs, .gl-badge { display: none !important; }
    .gl-fallback { display: block !important; position: static !important; width: 100% !important; height: auto !important; }
    .gl-stage { aspect-ratio: auto !important; max-height: none !important; min-height: 0 !important; }
    .gl-code-strip { font-size: 8.8px; padding: 8px 11px; gap: 10px; line-height: 1.36; }
  }
"""


def render_webgl_hero_html(
    *,
    asset_base_url: str = "webgl_assets",
    fallback_img_src: str = "",
    initial_meta: dict[str, Any] | None = None,
) -> str:
    """Return HTML markup for the interactive WebGL2 Hero Before/After 3DGS wipe viewer."""
    m = initial_meta or {}
    card = m.get("card") or {}
    title = html.escape(str(m.get("title") or ""))
    sub = html.escape(str(m.get("agent") or ""))
    badge_l = html.escape(str(card.get("left") or "Before"))
    badge_r = html.escape(str(card.get("right") or "After"))
    code_hdr = html.escape(str(card.get("codeHdr") or ""))
    code_body = html.escape(str(card.get("code") or ""))
    mat_hdr = html.escape(str(card.get("matHdr") or ""))
    mat_body = html.escape(str(card.get("mat") or ""))
    return f"""
  <div class="gl-widget" id="splatGlHero" data-asset-base="{asset_base_url}">
    <div class="gl-hdr">
      <div>
        <div class="wtitle" id="glSceneTitle" style="font-size:15px;">{title}</div>
        <div class="wsub" id="glSceneSub" style="font-size:12.4px;">{sub}</div>
      </div>
      <div class="gl-tabs screen-only">
        <button class="gl-tab active" data-gl-scene="truck_t1">Truck (28K)</button>
        <button class="gl-tab" data-gl-scene="train_t2">Locomotive (28K)</button>
        <button class="gl-tab" data-gl-scene="bonsai_v3">Bonsai (15K)</button>
      </div>
    </div>

    <div class="gl-stage" id="glStage">
      <canvas class="gl-canvas" id="glCanvas" aria-label="Interactive 3D Gaussian Splat Before and After viewer"></canvas>
      <img class="gl-fallback" id="glFallback" src="{fallback_img_src}" alt="Before and After real 3DGS flatbed truck edit">
      <div class="gl-badge left" id="glBadgeLeft" style="display:none;">{badge_l}</div>
      <div class="gl-badge right" id="glBadgeRight">{badge_r}</div>
      <div class="gl-wipe-line" id="glWipeLine" style="display:none;"><div class="gl-wipe-knob" id="glWipeKnob" title="Drag to compare Before vs After">&harr;</div></div>
      <div class="gl-activate" id="glActivate"><span>Click to orbit in live 3D</span></div>
    </div>

    <div class="gl-bar screen-only">
      <div class="gl-controls">
        <button class="gl-btn primary" id="glPlayEdit">&#9654; Play 3D Edit</button>
        <button class="gl-btn" id="glModeBefore">Before</button>
        <button class="gl-btn active" id="glModeAfter">After</button>
        <button class="gl-btn" id="glModeSplit">Split Wipe</button>
        <label for="glWipeRange" id="glRangeLabel">Edit:</label>
        <input type="range" id="glWipeRange" min="0" max="100" value="100">
        <button class="gl-btn" id="glResetCam">Reset Camera</button>
      </div>
      <div id="glStatus">WebGL2 preview (approximate); official scores come from the CPU renderer.</div>
    </div>

    <div class="gl-code-strip">
      <div>
        <div class="gl-code-hdr" id="glCodeHdr">{code_hdr}</div>
<pre id="glCodeBox">{code_body}</pre>
      </div>
      <div>
        <div class="gl-code-hdr" id="glMatHdr">{mat_hdr}</div>
<pre id="glMatrixBox">{mat_body}</pre>
      </div>
    </div>
  </div>
"""


WEBGL_VIEWER_JS = r"""
(function() {
  const root = document.getElementById("splatGlHero");
  if (!root) return;
  const stage = document.getElementById("glStage");
  const canvas = document.getElementById("glCanvas");
  const wipeLine = document.getElementById("glWipeLine");
  const wipeKnob = document.getElementById("glWipeKnob");
  const wipeRange = document.getElementById("glWipeRange");
  const activate = document.getElementById("glActivate");
  const statusEl = document.getElementById("glStatus");
  const titleEl = document.getElementById("glSceneTitle");
  const subEl = document.getElementById("glSceneSub");
  const base = root.getAttribute("data-asset-base") || "webgl_assets";

  function showFallback(reason) {
    stage.classList.add("is-fallback");
    if (statusEl && reason) statusEl.textContent = reason;
  }

  // Graceful fallback on file:// (browser CORS blocks binary fetch) or missing WebGL2
  if (window.location.protocol === "file:") {
    showFallback("Static preview in offline file:// mode — interactive WebGL2 activates automatically when hosted over HTTP/HTTPS.");
    return;
  }
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true });
  if (!gl) {
    showFallback("WebGL2 unavailable in this browser — showing static CPU EWA render.");
    return;
  }

  const VS = `#version 300 es
  precision highp float;
  layout(location=0) in vec2 aQuad;
  layout(location=1) in vec3 aMean;
  layout(location=2) in vec3 aScale;
  layout(location=3) in vec4 aQuat;
  layout(location=4) in vec4 aRgba;

  uniform mat4 uView;
  uniform vec2 uFocal;
  uniform vec2 uViewport;

  out vec2 vLocal;
  out vec4 vColor;

  mat3 quatToMat(vec4 q) {
    float w=q.x, x=q.y, y=q.z, z=q.w;
    // Column-major 3x3 proper rotation matrix R(q)
    return mat3(
      1.0-2.0*(y*y+z*z), 2.0*(x*y+w*z),     2.0*(x*z-w*y),
      2.0*(x*y-w*z),     1.0-2.0*(x*x+z*z), 2.0*(y*z+w*x),
      2.0*(x*z+w*y),     2.0*(y*z-w*x),     1.0-2.0*(x*x+y*y)
    );
  }

  void main() {
    vec4 pc = uView * vec4(aMean, 1.0);
    if (pc.z <= 0.15) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      vColor = vec4(0.0);
      vLocal = vec2(0.0);
      return;
    }
    mat3 R = quatToMat(aQuat);
    mat3 M = mat3(R[0]*aScale.x, R[1]*aScale.y, R[2]*aScale.z);
    mat3 SigmaW = M * transpose(M);
    mat3 Rcam = mat3(uView);
    mat3 SigmaC = Rcam * SigmaW * transpose(Rcam);

    float invZ = 1.0 / pc.z;
    float invZ2 = invZ * invZ;
    // Column-major Jacobian mapping camera (+X right, +Y down, +Z fwd) -> screen (+X right, +Y up)
    mat3 J = mat3(
      uFocal.x * invZ, 0.0, 0.0,
      0.0, -uFocal.y * invZ, 0.0,
      -uFocal.x * pc.x * invZ2, uFocal.y * pc.y * invZ2, 0.0
    );
    mat3 cov = J * SigmaC * transpose(J);
    float a = cov[0][0] + 0.35;
    float b = cov[0][1];
    float c = cov[1][1] + 0.35;

    float mid = 0.5 * (a + c);
    float disc = sqrt(max(0.0, (a - c) * (a - c) * 0.25 + b * b));
    float l1 = max(0.1, mid + disc);
    float l2 = max(0.1, mid - disc);
    vec2 eig1 = (abs(b) > 1e-6 || a > c) ? normalize(vec2(b, l1 - a)) : vec2(1.0, 0.0);
    if (length(eig1) < 0.5) eig1 = vec2(1.0, 0.0);
    vec2 eig2 = vec2(-eig1.y, eig1.x);

    float r1 = min(sqrt(l1) * 3.0, 240.0);
    float r2 = min(sqrt(l2) * 3.0, 240.0);
    vec2 pxCenter = vec2(pc.x * uFocal.x * invZ, -pc.y * uFocal.y * invZ);
    vec2 offset = aQuad.x * eig1 * r1 + aQuad.y * eig2 * r2;
    vec2 ndc = (pxCenter + offset) / (0.5 * uViewport);

    gl_Position = vec4(ndc, 0.0, 1.0);
    vLocal = aQuad * 3.0;
    vColor = aRgba;
  }`;

  const FS = `#version 300 es
  precision highp float;
  in vec2 vLocal;
  in vec4 vColor;
  out vec4 outColor;
  void main() {
    float r2 = dot(vLocal, vLocal);
    if (r2 > 9.0) discard;
    float alpha = vColor.a * exp(-0.5 * r2);
    if (alpha < 0.008) discard;
    outColor = vec4(vColor.rgb * alpha, alpha);
  }`;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    showFallback("WebGL2 shader error — showing static CPU EWA render.");
    return;
  }
  gl.useProgram(prog);
  const uViewLoc = gl.getUniformLocation(prog, "uView");
  const uFocalLoc = gl.getUniformLocation(prog, "uFocal");
  const uViewportLoc = gl.getUniformLocation(prog, "uViewport");

  // Shared unit quad
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);

  function createCloudVao() {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    const instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    const stride = 14 * 4;
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 0);    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 12);   gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 24);   gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 4, gl.FLOAT, false, stride, 40);   gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
    return { vao, instBuf };
  }
  const vaoBefore = createCloudVao();
  const vaoAfter = createCloudVao();
  const vaoMorph = createCloudVao();

  // State
  const cache = {};
  let curScene = null;
  let cam = { target: [-0.2,0,0.72], radius: 9.0, az: 24*Math.PI/180, el: 28*Math.PI/180, fov: 45 };
  let limits = { minEl: 6*Math.PI/180, maxEl: 82*Math.PI/180, minR: 3.5, maxR: 14 };
  let viewMode = "morph"; // "morph" (Before/After/Animate) or "split" (Wipe)
  let morphT = 1.0;       // 0 = Before, 1 = After
  let animPlaying = false;
  let animStart = 0;
  let animFrom = 0;
  let animTo = 1;
  let wipePct = 50;
  let interactive = false;
  let visible = true;
  let dirty = false;
  let lastViewKey = "";
  let lastMorphKey = "";

  function b64ToBytes(b64) {
    const s = atob(b64);
    const a = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
    return a;
  }

  function quatFromMat3(m) {
    const tr = m[0][0] + m[1][1] + m[2][2];
    let w,x,y,z;
    if (tr > 0) { const s=0.5/Math.sqrt(tr+1); w=0.25/s; x=(m[2][1]-m[1][2])*s; y=(m[0][2]-m[2][0])*s; z=(m[1][0]-m[0][1])*s; }
    else if (m[0][0]>m[1][1] && m[0][0]>m[2][2]) { const s=2*Math.sqrt(1+m[0][0]-m[1][1]-m[2][2]); w=(m[2][1]-m[1][2])/s; x=0.25*s; y=(m[0][1]+m[1][0])/s; z=(m[0][2]+m[2][0])/s; }
    else if (m[1][1]>m[2][2]) { const s=2*Math.sqrt(1+m[1][1]-m[0][0]-m[2][2]); w=(m[0][2]-m[2][0])/s; x=(m[0][1]+m[1][0])/s; y=0.25*s; z=(m[1][2]+m[2][1])/s; }
    else { const s=2*Math.sqrt(1+m[2][2]-m[0][0]-m[1][1]); w=(m[1][0]-m[0][1])/s; x=(m[0][2]+m[2][0])/s; y=(m[1][2]+m[2][1])/s; z=0.25*s; }
    const n = Math.hypot(w,x,y,z) || 1;
    return [w/n, x/n, y/n, z/n];
  }
  function qMul(a, b) {
    return [
      a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
      a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
      a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
      a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]
    ];
  }

  function decodeSplat16(meta, ab) {
    const n = meta.n_splats;
    const dv = new DataView(ab);
    const before = new Float32Array(n * 14);
    const pMin = meta.p_min, pMax = meta.p_max;
    const lsMin = meta.log_s_min, lsSpan = meta.log_s_max - lsMin;
    for (let i = 0; i < n; i++) {
      const o = i * 16, d = i * 14;
      before[d]   = pMin[0] + (dv.getUint16(o, true) / 65535) * (pMax[0] - pMin[0]);
      before[d+1] = pMin[1] + (dv.getUint16(o+2, true) / 65535) * (pMax[1] - pMin[1]);
      before[d+2] = pMin[2] + (dv.getUint16(o+4, true) / 65535) * (pMax[2] - pMin[2]);
      before[d+3] = Math.exp(lsMin + (dv.getUint8(o+6) / 255) * lsSpan);
      before[d+4] = Math.exp(lsMin + (dv.getUint8(o+7) / 255) * lsSpan);
      before[d+5] = Math.exp(lsMin + (dv.getUint8(o+8) / 255) * lsSpan);
      const qx = (dv.getUint8(o+13) / 255) * 2 - 1;
      const qy = (dv.getUint8(o+14) / 255) * 2 - 1;
      const qz = (dv.getUint8(o+15) / 255) * 2 - 1;
      const qw = Math.sqrt(Math.max(0, 1 - qx*qx - qy*qy - qz*qz));
      const qn = Math.hypot(qw, qx, qy, qz) || 1;
      before[d+6] = qw/qn; before[d+7] = qx/qn; before[d+8] = qy/qn; before[d+9] = qz/qn;
      before[d+10] = dv.getUint8(o+9) / 255;
      before[d+11] = dv.getUint8(o+10) / 255;
      before[d+12] = dv.getUint8(o+11) / 255;
      before[d+13] = dv.getUint8(o+12) / 255;
    }
    const after = new Float32Array(before);
    const diff = meta.diff;
    let rigidAnim = null;
    if (diff.kind === "rigid_split") {
      const bits = b64ToBytes(diff.mask_bitset_raw_b64);
      const Ml = diff.M_level_4x4, Mo = diff.M_object_4x4;
      const ql = quatFromMat3(Ml), qo = quatFromMat3(Mo);
      for (let i = 0; i < n; i++) {
        const isObj = (bits[i >> 3] & (128 >> (i & 7))) !== 0;
        const M = isObj ? Mo : Ml;
        const qr = isObj ? qo : ql;
        const d = i * 14;
        const x = before[d], y = before[d+1], z = before[d+2];
        after[d]   = M[0][0]*x + M[0][1]*y + M[0][2]*z + M[0][3];
        after[d+1] = M[1][0]*x + M[1][1]*y + M[1][2]*z + M[1][3];
        after[d+2] = M[2][0]*x + M[2][1]*y + M[2][2]*z + M[2][3];
        const qn = qMul(qr, [before[d+6], before[d+7], before[d+8], before[d+9]]);
        after[d+6]=qn[0]; after[d+7]=qn[1]; after[d+8]=qn[2]; after[d+9]=qn[3];
      }
      // Compute leveled-frame relative rotation & exact 2D pivot for rigid animation
      const Rl = [[Ml[0][0],Ml[0][1],Ml[0][2]],[Ml[1][0],Ml[1][1],Ml[1][2]],[Ml[2][0],Ml[2][1],Ml[2][2]]];
      const Ro = [[Mo[0][0],Mo[0][1],Mo[0][2]],[Mo[1][0],Mo[1][1],Mo[1][2]],[Mo[2][0],Mo[2][1],Mo[2][2]]];
      const Rrel = [[0,0,0],[0,0,0],[0,0,0]];
      for (let r=0; r<3; r++) for (let c=0; c<3; c++) Rrel[r][c] = Ro[r][0]*Rl[c][0] + Ro[r][1]*Rl[c][1] + Ro[r][2]*Rl[c][2];
      const tl = [Ml[0][3], Ml[1][3], Ml[2][3]];
      const to = [Mo[0][3], Mo[1][3], Mo[2][3]];
      const trel = [
        to[0] - (Rrel[0][0]*tl[0] + Rrel[0][1]*tl[1] + Rrel[0][2]*tl[2]),
        to[1] - (Rrel[1][0]*tl[0] + Rrel[1][1]*tl[1] + Rrel[1][2]*tl[2]),
        to[2] - (Rrel[2][0]*tl[0] + Rrel[2][1]*tl[1] + Rrel[2][2]*tl[2])
      ];
      const a00 = 1 - Rrel[0][0], a01 = -Rrel[0][1], a10 = -Rrel[1][0], a11 = 1 - Rrel[1][1];
      const det = a00*a11 - a01*a10 || 1;
      const pivX = (a11*trel[0] - a01*trel[1]) / det;
      const pivY = (-a10*trel[0] + a00*trel[1]) / det;
      const yawRad = Math.atan2(Rrel[1][0], Rrel[0][0]);
      const leveled = new Float32Array(before);
      for (let i = 0; i < n; i++) {
        const d = i * 14;
        const x = before[d], y = before[d+1], z = before[d+2];
        leveled[d]   = Ml[0][0]*x + Ml[0][1]*y + Ml[0][2]*z + Ml[0][3];
        leveled[d+1] = Ml[1][0]*x + Ml[1][1]*y + Ml[1][2]*z + Ml[1][3];
        leveled[d+2] = Ml[2][0]*x + Ml[2][1]*y + Ml[2][2]*z + Ml[2][3];
        const qn = qMul(ql, [before[d+6], before[d+7], before[d+8], before[d+9]]);
        leveled[d+6]=qn[0]; leveled[d+7]=qn[1]; leveled[d+8]=qn[2]; leveled[d+9]=qn[3];
      }
      rigidAnim = { bits, leveled, pivX, pivY, yawRad };
    } else if (diff.kind === "sparse_rows" && Array.isArray(diff.rows)) {
      for (const row of diff.rows) {
        const d = row[0] * 14;
        after[d]=row[1]; after[d+1]=row[2]; after[d+2]=row[3];
        after[d+6]=row[4]; after[d+7]=row[5]; after[d+8]=row[6]; after[d+9]=row[7];
      }
    }
    return {
      meta, n, before, after, rigidAnim,
      morphBuf: new Float32Array(before),
      sortedBefore: new Float32Array(n * 14),
      sortedAfter: new Float32Array(n * 14),
      sortedMorph: new Float32Array(n * 14),
      keys: new Int32Array(n),
      counts: new Int32Array(65536),
      order: new Int32Array(n)
    };
  }

  function buildViewMat() {
    const ce = Math.cos(cam.el), se = Math.sin(cam.el);
    const ca = Math.cos(cam.az), sa = Math.sin(cam.az);
    const tx = cam.target[0], ty = cam.target[1], tz = cam.target[2];
    const ex = tx + cam.radius * ce * ca;
    const ey = ty + cam.radius * ce * sa;
    const ez = tz + cam.radius * se;
    let fx = tx - ex, fy = ty - ey, fz = tz - ez;
    const fn = Math.hypot(fx, fy, fz) || 1;
    fx/=fn; fy/=fn; fz/=fn;
    // right = normalize(forward x [0,0,1])
    let rx = fy, ry = -fx, rz = 0;
    const rn = Math.hypot(rx, ry) || 1;
    rx/=rn; ry/=rn;
    // down = forward x right
    const dx = fy*rz - fz*ry, dy = fz*rx - fx*rz, dz = fx*ry - fy*rx;
    // Column-major 4x4 mapping world -> camera (+X right, +Y down, +Z forward)
    return new Float32Array([
      rx, dx, fx, 0,
      ry, dy, fy, 0,
      rz, dz, fz, 0,
      -(rx*ex+ry*ey+rz*ez), -(dx*ex+dy*ey+dz*ez), -(fx*ex+fy*ey+fz*ez), 1
    ]);
  }

  function sortAndUpload(src, dst, vaoObj, view) {
    const n = curScene.n;
    const keys = curScene.keys, counts = curScene.counts, order = curScene.order;
    const m2 = view[2], m6 = view[6], m10 = view[10], m14 = view[14];
    let zMin = 1e9, zMax = -1e9;
    for (let i = 0; i < n; i++) {
      const d = i * 14;
      const z = m2*src[d] + m6*src[d+1] + m10*src[d+2] + m14;
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;
    }
    const span = Math.max(zMax - zMin, 1e-4);
    const scale = 65535 / span;
    counts.fill(0);
    for (let i = 0; i < n; i++) {
      const d = i * 14;
      const z = m2*src[d] + m6*src[d+1] + m10*src[d+2] + m14;
      // Back-to-front: farthest z gets bucket 0!
      const b = 65535 - Math.max(0, Math.min(65535, ((z - zMin) * scale) | 0));
      keys[i] = b;
      counts[b]++;
    }
    let acc = 0;
    for (let b = 0; b < 65536; b++) { const c = counts[b]; counts[b] = acc; acc += c; }
    for (let i = 0; i < n; i++) { order[counts[keys[i]]++] = i; }
    for (let i = 0; i < n; i++) {
      const sOff = order[i] * 14, dOff = i * 14;
      for (let k = 0; k < 14; k++) dst[dOff + k] = src[sOff + k];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, vaoObj.instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, dst, gl.DYNAMIC_DRAW);
  }

  function smoothstep(x) { const c = Math.max(0, Math.min(1, x)); return c*c*(3 - 2*c); }

  function updateMorphCloud(t) {
    const n = curScene.n, dst = curScene.morphBuf, srcB = curScene.before, srcA = curScene.after;
    if (curScene.rigidAnim) {
      const { bits, leveled, pivX, pivY, yawRad } = curScene.rigidAnim;
      if (t <= 0.35) {
        const u = smoothstep(t / 0.35), iu = 1 - u;
        for (let i = 0; i < n; i++) {
          const d = i * 14;
          dst[d]   = iu*srcB[d]   + u*leveled[d];
          dst[d+1] = iu*srcB[d+1] + u*leveled[d+1];
          dst[d+2] = iu*srcB[d+2] + u*leveled[d+2];
          let q0 = iu*srcB[d+6] + u*leveled[d+6], q1 = iu*srcB[d+7] + u*leveled[d+7];
          let q2 = iu*srcB[d+8] + u*leveled[d+8], q3 = iu*srcB[d+9] + u*leveled[d+9];
          const qn = Math.hypot(q0,q1,q2,q3) || 1;
          dst[d+6]=q0/qn; dst[d+7]=q1/qn; dst[d+8]=q2/qn; dst[d+9]=q3/qn;
        }
      } else {
        const v = smoothstep((t - 0.35) / 0.65);
        const ang = v * yawRad, ca = Math.cos(ang), sa = Math.sin(ang);
        const qz = [Math.cos(ang*0.5), 0, 0, Math.sin(ang*0.5)];
        dst.set(leveled);
        for (let i = 0; i < n; i++) {
          if ((bits[i >> 3] & (128 >> (i & 7))) === 0) continue;
          const d = i * 14;
          const rx = leveled[d] - pivX, ry = leveled[d+1] - pivY;
          dst[d]   = ca*rx - sa*ry + pivX;
          dst[d+1] = sa*rx + ca*ry + pivY;
          const qn = qMul(qz, [leveled[d+6], leveled[d+7], leveled[d+8], leveled[d+9]]);
          dst[d+6]=qn[0]; dst[d+7]=qn[1]; dst[d+8]=qn[2]; dst[d+9]=qn[3];
        }
      }
    } else {
      const u = smoothstep(t), iu = 1 - u;
      dst.set(srcB);
      const rows = curScene.meta.diff.rows || [];
      for (const row of rows) {
        const d = row[0] * 14;
        dst[d]   = iu*srcB[d]   + u*srcA[d];
        dst[d+1] = iu*srcB[d+1] + u*srcA[d+1];
        dst[d+2] = iu*srcB[d+2] + u*srcA[d+2];
        const dot = srcB[d+6]*srcA[d+6]+srcB[d+7]*srcA[d+7]+srcB[d+8]*srcA[d+8]+srcB[d+9]*srcA[d+9];
        const s = dot < 0 ? -1 : 1;
        let q0 = iu*srcB[d+6] + u*s*srcA[d+6], q1 = iu*srcB[d+7] + u*s*srcA[d+7];
        let q2 = iu*srcB[d+8] + u*s*srcA[d+8], q3 = iu*srcB[d+9] + u*s*srcA[d+9];
        const qn = Math.hypot(q0,q1,q2,q3) || 1;
        dst[d+6]=q0/qn; dst[d+7]=q1/qn; dst[d+8]=q2/qn; dst[d+9]=q3/qn;
      }
    }
  }

  function updateModeChrome() {
    const bl = document.getElementById("glBadgeLeft");
    const br = document.getElementById("glBadgeRight");
    const lbl = document.getElementById("glRangeLabel");
    const bBefore = document.getElementById("glModeBefore");
    const bAfter = document.getElementById("glModeAfter");
    const bSplit = document.getElementById("glModeSplit");
    if (bBefore) bBefore.classList.toggle("active", viewMode === "morph" && morphT <= 0.02);
    if (bAfter) bAfter.classList.toggle("active", viewMode === "morph" && morphT >= 0.98);
    if (bSplit) bSplit.classList.toggle("active", viewMode === "split");
    if (viewMode === "split") {
      wipeLine.style.display = "block";
      wipeLine.style.left = wipePct + "%";
      wipeRange.value = String(Math.round(wipePct));
      if (lbl) lbl.textContent = "Wipe:";
      if (bl) bl.style.display = "block";
      if (br) {
        br.style.display = "block";
        br.style.background = "rgba(15, 118, 110, 0.88)";
        br.textContent = (curScene && curScene.meta.card && curScene.meta.card.right) || "After";
      }
    } else {
      wipeLine.style.display = "none";
      wipeRange.value = String(Math.round(morphT * 100));
      if (lbl) lbl.textContent = "Edit:";
      const card = (curScene && curScene.meta.card) || {};
      if (bl) bl.style.display = "none";
      if (br) {
        br.style.display = "block";
        if (morphT <= 0.02) { br.textContent = card.left || "Before"; br.style.background = "rgba(15, 23, 42, 0.82)"; }
        else if (morphT >= 0.98) { br.textContent = card.right || "After"; br.style.background = "rgba(15, 118, 110, 0.88)"; }
        else { br.textContent = "Applying 3D edit (" + Math.round(morphT * 100) + "%)"; br.style.background = "rgba(29, 78, 216, 0.88)"; }
      }
    }
  }

  function draw() {
    dirty = false;
    if (!curScene || !visible) return;
    if (animPlaying) {
      const elapsed = (performance.now() - animStart) / 1500;
      if (elapsed >= 1) {
        morphT = animTo;
        animPlaying = false;
      } else {
        morphT = animFrom + (animTo - animFrom) * elapsed;
        requestDraw();
      }
      updateModeChrome();
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; lastViewKey = ""; lastMorphKey = ""; }

    const view = buildViewMat();
    const vKey = curScene.meta.id + "|" + cam.az.toFixed(3) + "|" + cam.el.toFixed(3) + "|" + cam.radius.toFixed(3);
    const bg = curScene.meta.background || [0.92, 0.94, 0.97];
    const f = 0.5 * h / Math.tan((cam.fov * Math.PI / 180) * 0.5);
    gl.viewport(0, 0, w, h);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(prog);
    gl.uniformMatrix4fv(uViewLoc, false, view);
    gl.uniform2f(uFocalLoc, f, f);
    gl.uniform2f(uViewportLoc, w, h);

    if (viewMode === "split") {
      if (vKey !== lastViewKey) {
        sortAndUpload(curScene.before, curScene.sortedBefore, vaoBefore, view);
        sortAndUpload(curScene.after, curScene.sortedAfter, vaoAfter, view);
        lastViewKey = vKey;
      }
      const splitX = Math.round(w * (wipePct / 100));
      gl.enable(gl.SCISSOR_TEST);
      if (splitX > 0) {
        gl.scissor(0, 0, splitX, h);
        gl.clearColor(bg[0], bg[1], bg[2], 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindVertexArray(vaoBefore.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, curScene.n);
      }
      if (splitX < w) {
        gl.scissor(splitX, 0, w - splitX, h);
        gl.clearColor(bg[0], bg[1], bg[2], 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.bindVertexArray(vaoAfter.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, curScene.n);
      }
      gl.disable(gl.SCISSOR_TEST);
    } else {
      gl.disable(gl.SCISSOR_TEST);
      gl.clearColor(bg[0], bg[1], bg[2], 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (morphT <= 0.001 || morphT >= 0.999) {
        if (vKey !== lastViewKey) {
          sortAndUpload(curScene.before, curScene.sortedBefore, vaoBefore, view);
          sortAndUpload(curScene.after, curScene.sortedAfter, vaoAfter, view);
          lastViewKey = vKey;
        }
        gl.bindVertexArray(morphT <= 0.001 ? vaoBefore.vao : vaoAfter.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, curScene.n);
      } else {
        const mKey = vKey + "|" + morphT.toFixed(3);
        if (mKey !== lastMorphKey) {
          updateMorphCloud(morphT);
          sortAndUpload(curScene.morphBuf, curScene.sortedMorph, vaoMorph, view);
          lastMorphKey = mKey;
        }
        gl.bindVertexArray(vaoMorph.vao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, curScene.n);
      }
    }
  }

  function requestDraw() {
    if (!dirty) { dirty = true; requestAnimationFrame(draw); }
  }

  function setWipe(pct) {
    animPlaying = false;
    viewMode = "split";
    wipePct = Math.max(0, Math.min(100, pct));
    updateModeChrome();
    requestDraw();
  }

  function setMorph(t) {
    animPlaying = false;
    viewMode = "morph";
    morphT = Math.max(0, Math.min(1, t));
    updateModeChrome();
    requestDraw();
  }

  function playEdit() {
    viewMode = "morph";
    animFrom = (morphT > 0.5) ? 0.0 : morphT;
    animTo = 1.0;
    morphT = animFrom;
    animStart = performance.now();
    animPlaying = true;
    updateModeChrome();
    requestDraw();
  }

  function resetCamera() {
    if (!curScene) return;
    const dc = curScene.meta.default_camera;
    const ol = curScene.meta.orbit_limits || {};
    cam = {
      target: dc.target.slice(),
      radius: dc.radius,
      az: dc.azimuth_deg * Math.PI / 180,
      el: dc.elevation_deg * Math.PI / 180,
      fov: dc.fov_deg || 45
    };
    limits = {
      minEl: (ol.min_elev_deg || 6) * Math.PI / 180,
      maxEl: (ol.max_elev_deg || 82) * Math.PI / 180,
      minR: ol.min_radius || 0.5,
      maxR: ol.max_radius || 16.0
    };
    lastViewKey = "";
    requestDraw();
  }

  async function loadScene(sceneId) {
    statusEl.textContent = "Loading 3D scene and edit diff...";
    try {
      if (!cache[sceneId]) {
        const meta = await (await fetch(base + "/" + sceneId + ".meta.json")).json();
        const ab = await (await fetch(base + "/" + meta.bin_file)).arrayBuffer();
        cache[sceneId] = decodeSplat16(meta, ab);
      }
      curScene = cache[sceneId];
      titleEl.textContent = curScene.meta.title;
      subEl.textContent = curScene.meta.agent;
      const card = curScene.meta.card;
      if (card) {
        const bl = document.getElementById("glBadgeLeft"); if (bl && card.left) bl.textContent = card.left;
        const br = document.getElementById("glBadgeRight"); if (br && card.right) br.textContent = card.right;
        const ch = document.getElementById("glCodeHdr"); if (ch && card.codeHdr) ch.textContent = card.codeHdr;
        const cb = document.getElementById("glCodeBox"); if (cb && card.code) cb.textContent = card.code;
        const mh = document.getElementById("glMatHdr"); if (mh && card.matHdr) mh.textContent = card.matHdr;
        const mb = document.getElementById("glMatrixBox"); if (mb && card.mat) mb.textContent = card.mat;
      }
      const kb = (curScene.meta.bytes / 1024).toFixed(0);
      const dkb = ((curScene.meta.diff.mask_bytes_compressed || curScene.meta.diff.payload_bytes_compressed || 0) / 1024).toFixed(1);
      statusEl.textContent = curScene.n.toLocaleString() + " splats (" + kb + " KB scene + " + dkb + " KB edit diff). Preview is approximate; official scores come from the CPU renderer.";
      animPlaying = false;
      viewMode = "morph";
      morphT = 1.0;
      lastViewKey = "";
      lastMorphKey = "";
      updateModeChrome();
      resetCamera();
    } catch (err) {
      showFallback("Could not fetch 3D scene assets; showing static CPU render.");
    }
  }

  // Controls & Pointer Events (tap-to-activate avoids mobile scroll hijacking!)
  activate.addEventListener("click", () => {
    interactive = true;
    activate.classList.add("hidden");
    canvas.style.touchAction = "none";
  });

  let draggingOrbit = false, draggingWipe = false, lx = 0, ly = 0;
  canvas.addEventListener("pointerdown", (e) => {
    if (!interactive) { interactive = true; activate.classList.add("hidden"); canvas.style.touchAction = "none"; }
    draggingOrbit = true; lx = e.clientX; ly = e.clientY;
    canvas.classList.add("dragging");
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!draggingOrbit) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    cam.az -= dx * 0.007;
    cam.el = Math.max(limits.minEl, Math.min(limits.maxEl, cam.el + dy * 0.006));
    requestDraw();
  });
  canvas.addEventListener("pointerup", () => { draggingOrbit = false; canvas.classList.remove("dragging"); });
  canvas.addEventListener("wheel", (e) => {
    if (!interactive) return;
    e.preventDefault();
    cam.radius = Math.max(limits.minR, Math.min(limits.maxR, cam.radius * (1 + e.deltaY * 0.001)));
    requestDraw();
  }, { passive: false });

  wipeKnob.addEventListener("pointerdown", (e) => {
    e.stopPropagation(); draggingWipe = true; wipeKnob.setPointerCapture(e.pointerId);
  });
  wipeKnob.addEventListener("pointermove", (e) => {
    if (!draggingWipe) return;
    const r = stage.getBoundingClientRect();
    setWipe(((e.clientX - r.left) / r.width) * 100);
  });
  wipeKnob.addEventListener("pointerup", () => { draggingWipe = false; });
  wipeRange.addEventListener("input", () => {
    const val = Number(wipeRange.value);
    if (viewMode === "split") setWipe(val);
    else setMorph(val / 100);
  });

  document.getElementById("glPlayEdit").addEventListener("click", playEdit);
  document.getElementById("glResetCam").addEventListener("click", resetCamera);
  document.getElementById("glModeBefore").addEventListener("click", () => setMorph(0));
  document.getElementById("glModeAfter").addEventListener("click", () => setMorph(1));
  document.getElementById("glModeSplit").addEventListener("click", () => setWipe(50));

  root.querySelectorAll(".gl-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      root.querySelectorAll(".gl-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadScene(btn.getAttribute("data-gl-scene"));
    });
  });

  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); showFallback("WebGL context lost — showing static render."); });
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      visible = entries[0].isIntersecting;
      if (visible) requestDraw();
    }, { threshold: 0.05 }).observe(stage);
  }
  window.addEventListener("resize", () => { lastViewKey = ""; requestDraw(); });

  loadScene("truck_t1");
})();
"""
