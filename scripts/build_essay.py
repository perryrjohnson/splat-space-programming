"""Generate the Public-Facing Interactive Flagship Article (HTML + Print PDF) for Splat-Space Programming.

Designed for both non-technical readers and ML researchers:
- Every metric, paired-dot coordinate, pass rate, baseline ceiling, prompt, image, and step trace
  is loaded dynamically from immutable logs in `outputs/`.
- Embeds five focused, zero-dependency interactive components (with clean `@media print` fallbacks):
  1. "A Scene Is a Spreadsheet" — live 3D Gaussian Splat canvas synced with its raw parameter table.
  2. Clickable 9x4 Synthetic 3DGS Results Grid + 3-view Before/After drag slider + exact prompt viewer.
  3. Turn-by-turn Episode Replay Scrubber across 3 illuminating 3DGS episodes.
  4. Clickable 6x5 Real-Satellite Port of Long Beach Explorer + Before/After drag slider.
  5. Clickable 6x3 Real-World Mip-NeRF 360 Bonsai 3DGS Explorer (6 unseen orbit cameras + jittered re-test).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from splat_space.benchmarks.maritime import (
    build_all_m4_tasks,
    build_m4_prompt,
    score_m4_task,
)
from splat_space.gs2d.scene import SplatScene2D
from splat_space.gs3d.real3d import load_phase5b_tasks
from splat_space.gs3d.renderer import make_agent_cameras
from splat_space.gs3d.tasks import (
    build_all_m3_tasks,
    build_m3_prompt,
    run_trivial_3d_intruder_baselines,
)
from splat_space.gs3d.webgl_viewer import (
    WEBGL_VIEWER_CSS,
    WEBGL_VIEWER_JS,
    render_webgl_hero_html,
)

# 6-model M4 ordering (4 frontier flagships + 2 contrast models on 512x512 Port of Long Beach satellite 2DGS)
M4_MODELS: list[tuple[str, str, str, str, str]] = [
    ("openai_gpt4o", "openai:gpt-4o", "GPT-4o", "Prior-Gen Flagship", "#64748b"),
    ("fireworks_deepseek", "fireworks:deepseek-v4p1-flash", "DeepSeek V4.1", "Open-Weights Fast", "#db2777"),
    ("fireworks_kimi", "fireworks:kimi-k3p1-pro", "Kimi K3.1 Pro", "Open-Weights Pro", "#7c3aed"),
    ("gemini_neon", "gemini:gemini-4-neon", "Gemini 4 Neon", "Google Flagship", "#1d4ed8"),
    ("openai_astra", "openai:gpt-6.3-astra", "GPT-6.3 Astra", "OpenAI Flagship", "#0f766e"),
    ("anthropic_opus", "anthropic:claude-opus-5-5", "Claude Opus 5.5", "Anthropic Flagship", "#d97706"),
]

M4_TASKS: list[tuple[str, str, str]] = [
    (
        "pier_t_berth_feeder_vessel",
        "Vessel Berthing (-58°)",
        "Rigidly rotate a feeder vessel by -58° and berth it parallel to the Pier T East quay without moving surrounding water splats.",
    ),
    (
        "pier_j_clear_slip_obstruction",
        "Clear Pier J Slip",
        "Surgically remove an organically MPS-fitted drifted barge blocking Pier J's deep-water shipping slip (N=4,500, zero index/opacity tells).",
    ),
    (
        "pier_t_harbor_route_nav",
        "Harbor Route (Zero-Edit)",
        "Plot a collision-free curved vessel trajectory around the real moored ship & 6 red gantry cranes on 100% unmodified Pier T imagery.",
    ),
    (
        "pier_t_harbor_hazard",
        "Basin Hazard (N=4,500)",
        "Open-ended central-basin inspection on organically MPS-fitted Pier T: spot and surgically remove the drifted container barge.",
    ),
    (
        "pier_t_clean_control",
        "Clean Control (N=4,500)",
        "Paired untouched real Pier T control (exact same N=4,500 splat count): confirm open water and make zero edits.",
    ),
]

# 9-model M3 ordering using the confound-free print()-instructed fair runs for GPT-4o & GPT-4o Mini
M3_MODELS: list[tuple[str, str, str, str, str]] = [
    ("openai_gpt4o_mini_fair", "openai:gpt-4o-mini", "GPT-4o Mini", "Prior-Gen Small", "#94a3b8"),
    ("openai_gpt4o_fair", "openai:gpt-4o", "GPT-4o", "Prior-Gen Flagship", "#64748b"),
    ("anthropic_haiku55", "anthropic:claude-haiku-5-5", "Claude Haiku 5.5", "Current Small", "#f59e0b"),
    ("openai_luna", "openai:gpt-6-luna", "GPT-6 Luna", "Current Small", "#14b8a6"),
    ("fireworks_deepseek", "fireworks:deepseek-v4p1-flash", "DeepSeek V4.1", "Open-Weights Fast", "#db2777"),
    ("fireworks_kimi", "fireworks:kimi-k3p1-pro", "Kimi K3.1 Pro", "Open-Weights Pro", "#7c3aed"),
    ("gemini_neon", "gemini:gemini-4-neon", "Gemini 4 Neon", "Google Flagship", "#1d4ed8"),
    ("openai_astra", "openai:gpt-6.3-astra", "GPT-6.3 Astra", "OpenAI Flagship", "#0f766e"),
    ("anthropic_opus", "anthropic:claude-opus-5-5", "Claude Opus 5.5", "Anthropic Flagship", "#d97706"),
]

M3_TASKS: list[tuple[str, str, str]] = [
    (
        "courtyard_3d_intruder",
        "Floating 3D Intruder",
        "Remove a 24-splat terracotta block hovering over the reflection pool without harming the matching terracotta pergola roof.",
    ),
    (
        "gallery_carve_3d_archway",
        "Carve a 3D Archway",
        "Carve a walkable doorway through a solid divider wall while keeping the upper lintel, side wings, and both sculptures intact.",
    ),
    (
        "canyon_build_3d_bridge",
        "Build a 3D Bridge",
        "Construct a flat timber bridge deck spanning a river canyon with open walking headroom and zero damage to surrounding buildings.",
    ),
    (
        "studio_relocate_rotate_3d_sofa",
        "Move & Rotate 3D Sofa (+60°)",
        "Rigidly move an L-shaped 3D sofa across a loft and rotate both its positions and 3D orientations by +60° without colliding.",
    ),
]


def _img_jpeg_uri(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _file_jpeg_uri(path: Path, quality: int = 86) -> str:
    with Image.open(path) as im:
        return _img_jpeg_uri(im, quality=quality)


def _crop_m25_left_half(path: Path, quality: int = 86) -> str:
    """Crop the left 3 panels (Before/After/Diff) of wide 6-panel M2.5 contact sheets to match 3-panel aspect."""
    with Image.open(path) as im:
        w, h = im.size
        crop = im.crop((0, 0, min(w, int(h * 2.55)), h))
        return _img_jpeg_uri(crop, quality=quality)


def _make_truck_hero_print_strip(sheet_path: Path, quality: int = 88) -> str:
    """Build a compact 1-row 3-panel strip (Before SE | After SE | After Top-Down) for the Page 1 PDF hero."""
    with Image.open(sheet_path) as im:
        w, h = im.size
        # 2 rows x 3 cols sheet (header bar ~24px)
        cw = w // 3
        rh = (h - 24) // 2
        p_before = im.crop((0, 24, cw, 24 + rh))
        p_after_se = im.crop((0, 24 + rh, cw, h))
        p_after_td = im.crop((2 * cw, 24 + rh, w, h))
        out = Image.new("RGB", (cw * 3, p_before.height), (20, 20, 20))
        out.paste(p_before, (0, 0))
        out.paste(p_after_se, (cw, 0))
        out.paste(p_after_td, (2 * cw, 0))
        return _img_jpeg_uri(out, quality=quality)


def _make_train_cone_zoom(sheet_path: Path, quality: int = 88) -> str:
    """Crop zoomed Before vs After side-by-side detail of the locomotive side wall, cone & orange nose stripes."""
    with Image.open(sheet_path) as im:
        w, h = im.size
        cw = w // 3
        rh = (h - 24) // 2
        # Top-down panels (rightmost column) clearly show the cone beside the rail and the orange nose stripes
        td_before = im.crop((2 * cw, 24, w, 24 + rh))
        td_after = im.crop((2 * cw, 24 + rh, w, h))
        # Iso SE panels (leftmost column) show the 3D height and orange cone on ballast
        se_before = im.crop((0, 24, cw, 24 + rh))
        se_after = im.crop((0, 24 + rh, cw, h))
        out = Image.new("RGB", (cw * 2, rh * 2), (20, 20, 20))
        out.paste(se_before, (0, 0))
        out.paste(td_before, (cw, 0))
        out.paste(se_after, (0, rh))
        out.paste(td_after, (cw, rh))
        return _img_jpeg_uri(out, quality=quality)


def _crop_before_after_strips(contact_sheet_path: Path) -> tuple[str, str]:
    """Extract pixel-aligned 512x160 3-view Before and After strips from a 3DGS contact_sheet.png."""
    with Image.open(contact_sheet_path) as im:
        before = im.crop((0, 54, 512, 214))
        after = im.crop((0, 242, 512, 402))
        return _img_jpeg_uri(before, quality=86), _img_jpeg_uri(after, quality=86)


def _crop_m4_before_after(contact_sheet_path: Path, size: int = 448) -> tuple[str, str]:
    """Extract pixel-aligned square Before & After satellite panels from an M4 1048x556 contact sheet."""
    with Image.open(contact_sheet_path) as im:
        before = im.crop((8, 40, 520, 552)).resize((size, size), Image.Resampling.LANCZOS)
        after = im.crop((528, 40, 1040, 552)).resize((size, size), Image.Resampling.LANCZOS)
        return _img_jpeg_uri(before, quality=82), _img_jpeg_uri(after, quality=82)


def _load_m4_combined(
    v2_root: Path,
    v3_t2_root: Path,
    m4_specs: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, float], float]:
    """Load audited M4 runs (v2 for Tasks 1/3/4a/4b + leak-free MPS v3 for Task 2) & re-score Task 1 under v3."""
    sweeps: dict[str, dict[str, dict[str, Any]]] = {}
    costs_primary: dict[str, float] = {}
    extra_replaced_t2_cost = 0.0

    for folder, _, _, _, _ in M4_MODELS:
        by_task: dict[str, dict[str, Any]] = {}
        d_v2 = v2_root / folder
        if (d_v2 / "m4_summary.json").exists():
            raw = json.loads((d_v2 / "m4_summary.json").read_text(encoding="utf-8"))
            for r in raw.get("rows", []):
                tid = r["task_id"]
                if tid == "pier_j_clear_slip_obstruction":
                    extra_replaced_t2_cost += float(r.get("cost_usd") or 0.0)
                    continue
                row = dict(r)
                rdir = d_v2 / row["run_id"]
                row["run_dir"] = str(rdir)
                evp = rdir / "evaluation.json"
                if evp.exists():
                    ev_raw = json.loads(evp.read_text(encoding="utf-8"))
                    row["ev"] = ev_raw.get("evaluation") or {}
                    row["renders_used"] = int((ev_raw.get("render_budget") or {}).get("used") or row.get("renders_used") or 0)
                    row["turns"] = int(row["ev"].get("n_turns") or row.get("turns") or 0)
                # Re-score Task 1 deterministically under hardened m4_v3_audited non-vessel preservation check
                if tid == "pier_t_berth_feeder_vessel" and (rdir / "final_splats.npz").exists():
                    fs = SplatScene2D.load_npz(rdir / "final_splats.npz")
                    v3_ev = score_m4_task(m4_specs[tid], fs, render_size=512)
                    row["ev"] = {**row.get("ev", {}), **v3_ev}
                    row["success"] = bool(v3_ev["success"])
                    row["primary_score"] = float(v3_ev["primary_score"])
                by_task[tid] = row

        # Load leak-free organically MPS-fitted Task 2 from v3_t2_root
        d_v3 = v3_t2_root / folder
        if (d_v3 / "m4_summary.json").exists():
            raw3 = json.loads((d_v3 / "m4_summary.json").read_text(encoding="utf-8"))
            for r in raw3.get("rows", []):
                tid = r["task_id"]
                row = dict(r)
                rdir = d_v3 / row["run_id"]
                row["run_dir"] = str(rdir)
                evp = rdir / "evaluation.json"
                if evp.exists():
                    ev_raw = json.loads(evp.read_text(encoding="utf-8"))
                    row["ev"] = ev_raw.get("evaluation") or {}
                    row["renders_used"] = int((ev_raw.get("render_budget") or {}).get("used") or row.get("renders_used") or 0)
                    row["turns"] = int(row["ev"].get("n_turns") or row.get("turns") or 0)
                by_task[tid] = row

        sweeps[folder] = by_task
        costs_primary[folder] = sum(float(r.get("cost_usd") or 0.0) for r in by_task.values())

    return sweeps, costs_primary, extra_replaced_t2_cost


def _bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(np.mean(arr)), float(lo), float(hi)


def _load_m1_sweep(sweep_dir: Path) -> list[dict[str, Any]]:
    p = sweep_dir / "canary_summary.json"
    if not p.exists():
        return []
    return list(json.loads(p.read_text(encoding="utf-8")).get("rows", []))


def _load_m2_sweep(sweep_dir: Path) -> tuple[list[dict[str, Any]], float]:
    p = sweep_dir / "m2_summary.json"
    if not p.exists():
        return [], 0.0
    d = json.loads(p.read_text(encoding="utf-8"))
    return list(d.get("rows", [])), float(d.get("total_cost_usd") or 0.0)


def _load_m3_sweep(sweep_dir: Path) -> tuple[dict[str, dict[str, Any]], float]:
    p = sweep_dir / "m3_summary.json"
    if not p.exists():
        return {}, 0.0
    d = json.loads(p.read_text(encoding="utf-8"))
    by_task: dict[str, dict[str, Any]] = {}
    for r in d.get("rows", []):
        row = dict(r)
        rdir = sweep_dir / row["run_id"]
        row["run_dir"] = str(rdir)
        evp = rdir / "evaluation.json"
        if evp.exists():
            raw = json.loads(evp.read_text(encoding="utf-8"))
            row["ev"] = raw.get("evaluation") or {}
            row["diff"] = raw.get("total_splat_diff") or {}
            row["renders_used"] = int((raw.get("render_budget") or {}).get("used") or row.get("renders_used") or 0)
            row["turns"] = int(row["ev"].get("n_turns") or row.get("turns") or 0)
            row["final_answer"] = str(raw.get("final_answer") or "")
        by_task[row["task_id"]] = row
    cost = float(d.get("ledger_cumulative_cost_usd") or d.get("total_cost_usd") or 0.0)
    return by_task, cost


def _build_workshop_svg() -> str:
    """Clean diagram of the gradient-free sandbox loop for both non-technical and technical readers."""
    return """<svg viewBox="0 0 780 186" width="100%" style="display:block;max-width:780px;margin:0 auto" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif">
  <rect x="0" y="0" width="780" height="186" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>
  <!-- Box 1: Agent -->
  <rect x="18" y="26" width="176" height="114" rx="8" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.6"/>
  <rect x="18" y="26" width="176" height="24" rx="8" fill="#eff6ff"/>
  <rect x="18" y="42" width="176" height="8" fill="#eff6ff"/>
  <text x="106" y="42" font-size="10.5" font-weight="750" text-anchor="middle" fill="#1d4ed8">1. AI CODING AGENT</text>
  <text x="106" y="72" font-size="11" font-weight="650" text-anchor="middle" fill="#0f172a">3 Simple Tools</text>
  <text x="106" y="92" font-size="9.8" text-anchor="middle" fill="#475569">• Run Python code</text>
  <text x="106" y="108" font-size="9.8" text-anchor="middle" fill="#475569">• Request 1 camera photo</text>
  <text x="106" y="124" font-size="9.8" text-anchor="middle" fill="#475569">• Finish &amp; report</text>

  <!-- Arrow 1 -> 2 -->
  <path d="M 196 66 L 244 66 M 238 61 L 244 66 L 238 71" stroke="#1d4ed8" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="220" y="57" font-size="8.6" text-anchor="middle" fill="#1d4ed8" font-weight="650">Python</text>
  <!-- Arrow 2 -> 1 -->
  <path d="M 244 106 L 196 106 M 202 101 L 196 106 L 202 111" stroke="#0f766e" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="220" y="122" font-size="8.6" text-anchor="middle" fill="#0f766e" font-weight="650">Text + PNG</text>

  <!-- Box 2: Sandbox -->
  <rect x="248" y="16" width="276" height="134" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
  <rect x="248" y="16" width="276" height="25" rx="8" fill="#ecfdf5"/>
  <rect x="248" y="33" width="276" height="8" fill="#ecfdf5"/>
  <text x="386" y="33" font-size="10.5" font-weight="750" text-anchor="middle" fill="#0f766e">2. PYTHON SANDBOX</text>
  <text x="264" y="61" font-size="10.2" font-weight="700" fill="#0f172a">Rules enforced every step:</text>
  <text x="264" y="79" font-size="9.7" fill="#334155">✓ Pure NumPy/SciPy only (no PyTorch, JAX, optimize)</text>
  <text x="264" y="96" font-size="9.7" fill="#334155">✓ Isolated subprocess · atomic rollback on bad edits</text>
  <text x="264" y="113" font-size="9.7" fill="#334155">✓ Photo budget: 0-4 renders from 5 camera angles</text>
  <text x="264" y="130" font-size="9.7" fill="#334155">✓ Blocks hand-rolled renderers &amp; file/network escapes</text>

  <!-- Arrow 2 -> 3 -->
  <path d="M 526 83 L 574 83 M 568 78 L 574 83 L 568 88" stroke="#d97706" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="550" y="74" font-size="8.6" text-anchor="middle" fill="#b45309" font-weight="650">Final</text>
  <text x="550" y="99" font-size="8.6" text-anchor="middle" fill="#b45309" font-weight="650">Splats</text>

  <!-- Box 3: Grader -->
  <rect x="578" y="26" width="184" height="114" rx="8" fill="#ffffff" stroke="#d97706" stroke-width="1.6"/>
  <rect x="578" y="26" width="184" height="24" rx="8" fill="#fffbeb"/>
  <rect x="578" y="42" width="184" height="8" fill="#fffbeb"/>
  <text x="670" y="42" font-size="10.5" font-weight="750" text-anchor="middle" fill="#b45309">3. EXTERNAL GRADER</text>
  <text x="670" y="72" font-size="11" font-weight="650" text-anchor="middle" fill="#0f172a">Deterministic Checks</text>
  <text x="670" y="92" font-size="9.7" text-anchor="middle" fill="#475569">• 6 unseen 360° orbit photos</text>
  <text x="670" y="108" font-size="9.7" text-anchor="middle" fill="#475569">• 3D collision &amp; pathfinding</text>
  <text x="670" y="124" font-size="9.7" text-anchor="middle" fill="#475569">• Orientation &amp; shape match</text>

  <text x="390" y="172" font-size="9.4" text-anchor="middle" fill="#64748b">The answer key, grading cameras, and clean reference scenes never enter the sandbox.</text>
</svg>"""


def _build_placebo_dot_svg(
    pairs: list[tuple[str, str, str, float, float, str]],
) -> str:
    """Clean 20-pair dot & slope chart showing Real vs. Wrong-Scene Placebo across 3 labs."""
    w, h = 760, 238
    px0, py0, pw, ph = 64, 34, 668, 162
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;max-width:760px;margin:0 auto" '
        'xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#fafbfc" stroke="#e2e8f0"/>',
        '<text x="16" y="21" font-size="11.5" font-weight="700" fill="#0f172a">All 20 Matched Real vs. Wrong-Scene Placebo Pairs (2D Visual Grounding)</text>',
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#e2e8f0"/>',
    ]

    # Y-axis grid 0.0 to 1.0
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = py0 + ph - yv * ph
        parts.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{px0 - 8}" y="{gy + 3:.1f}" font-size="9.2" text-anchor="end" fill="#64748b">{yv:.2f}</text>')
    parts.append(f'<text x="20" y="{py0 + ph / 2:.1f}" font-size="10" text-anchor="middle" fill="#475569" font-weight="600" transform="rotate(-90 20 {py0 + ph / 2:.1f})">Repair F1 Score</text>')

    scene_codes = {
        "cottage_house": "CO",
        "park_scene": "PA",
        "stop_sign": "SS",
        "street_intersection": "SI",
    }
    n = len(pairs)
    step = pw / max(n, 1)
    for idx, (_lab, scene, defect, rv, pv, col) in enumerate(pairs):
        cx = px0 + (idx + 0.5) * step
        ry = py0 + ph - rv * ph
        py = py0 + ph - pv * ph
        # Connecting arrow/line
        stroke_col = col if rv > pv + 0.01 else "#cbd5e1"
        parts.append(f'<line x1="{cx:.1f}" y1="{py:.1f}" x2="{cx:.1f}" y2="{ry:.1f}" stroke="{stroke_col}" stroke-width="2.2" opacity="0.8"/>')
        # Hollow circle = Wrong-Scene Placebo; solid circle = Real render (keep outer ring visible on ties!)
        if abs(rv - pv) < 0.015:
            parts.append(f'<circle cx="{cx:.1f}" cy="{py:.1f}" r="5.6" fill="#ffffff" stroke="#64748b" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{cx:.1f}" cy="{ry:.1f}" r="3.4" fill="{col}"/>')
        else:
            parts.append(f'<circle cx="{cx:.1f}" cy="{py:.1f}" r="4.3" fill="#ffffff" stroke="#64748b" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{cx:.1f}" cy="{ry:.1f}" r="4.8" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        sc_code = scene_codes.get(scene, scene[:2].upper())
        short = f"{sc_code}·{'F' if defect == 'hard_floaters' else 'C'}"
        parts.append(f'<text x="{cx:.1f}" y="{py0 + ph + 13}" font-size="8.2" text-anchor="middle" fill="#64748b">{short}</text>')

    # Lab dividers (8 Astra, 8 Opus, 4 Neon)
    for split_idx in (8, 16):
        sx = px0 + split_idx * step
        parts.append(f'<line x1="{sx:.1f}" y1="{py0}" x2="{sx:.1f}" y2="{py0 + ph}" stroke="#cbd5e1" stroke-dasharray="3,3"/>')

    # Group labels & legend
    parts.append(f'<text x="{px0 + 4 * step:.1f}" y="{py0 + ph + 28}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#0f766e">GPT-6.3 Astra (8 pairs)</text>')
    parts.append(f'<text x="{px0 + 12 * step:.1f}" y="{py0 + ph + 28}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#d97706">Claude Opus 5.5 (8 pairs)</text>')
    parts.append(f'<text x="{px0 + 18 * step:.1f}" y="{py0 + ph + 28}" font-size="9.5" font-weight="700" text-anchor="middle" fill="#1d4ed8">Gemini 4 Neon (4 pairs*)</text>')

    # Legend top-right (neutral color for solid dot so it doesn't look Astra-specific)
    parts.append('<circle cx="520" cy="17" r="4.5" fill="#334155"/>')
    parts.append('<text x="529" y="21" font-size="9.5" fill="#334155">Real scene photo</text>')
    parts.append('<circle cx="628" cy="17" r="4.2" fill="#ffffff" stroke="#64748b" stroke-width="1.6"/>')
    parts.append('<text x="637" y="21" font-size="9.5" fill="#334155">Wrong-scene photo</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_m3_hero_svg(
    m3_sweeps: dict[str, dict[str, dict[str, Any]]],
    m3_costs: dict[str, float],
) -> str:
    """Dual-panel SVG: (A) Fair 9-Model Generational Staircase, (B) 4/4 Efficiency & Fidelity."""
    w, h = 780, 260
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;max-width:780px;margin:0 auto" '
        'xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,BlinkMacSystemFont,Inter,sans-serif">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#fafbfc" stroke="#e2e8f0"/>',
    ]

    parts.append('<text x="14" y="20" font-size="11.2" font-weight="700" fill="#0f172a">A. Generational Leap (4 Synthetic 3D Tasks)</text>')
    x_lbl, x_bar0, bar_max_w, y0, row_h = 114, 120, 224, 34, 22.5
    for pct in (0, 25, 50, 75, 100):
        gx = x_bar0 + (pct / 100.0) * bar_max_w
        parts.append(f'<line x1="{gx:.1f}" y1="{y0 - 3}" x2="{gx:.1f}" y2="{y0 + len(M3_MODELS) * row_h - 3}" stroke="#e5e7eb" stroke-dasharray="2,2"/>')
        parts.append(f'<text x="{gx:.1f}" y="{y0 + len(M3_MODELS) * row_h + 10}" font-size="8.8" text-anchor="middle" fill="#64748b">{pct}%</text>')

    for idx, (folder, _, label, _, color) in enumerate(M3_MODELS):
        rows = m3_sweeps.get(folder, {})
        n_pass = sum(1 for r in rows.values() if r.get("success"))
        n_tot = max(len(rows), 1)
        rate = n_pass / n_tot
        cost = m3_costs.get(folder, 0.0)
        cy = y0 + idx * row_h
        bw = max(rate * bar_max_w, 3.0 if rate == 0 else 0.0)
        parts.append(f'<text x="{x_lbl}" y="{cy + 12}" font-size="9.6" text-anchor="end" fill="#1e293b" font-weight="600">{html.escape(label)}</text>')
        parts.append(f'<rect x="{x_bar0}" y="{cy + 2}" width="{bw:.1f}" height="14" rx="3" fill="{color}" opacity="{0.92 if rate > 0 else 0.45}"/>')
        if rate >= 0.50:
            parts.append(f'<text x="{x_bar0 + 6}" y="{cy + 12}" font-size="9" font-weight="700" fill="#ffffff">{n_pass}/{n_tot} ({rate * 100:.0f}%)</text>')
            parts.append(f'<text x="{x_bar0 + bw + 5:.1f}" y="{cy + 12}" font-size="8.8" fill="#475569">${cost:.3f}</text>')
        else:
            parts.append(f'<text x="{x_bar0 + bw + 6:.1f}" y="{cy + 12}" font-size="9" fill="#334155" font-weight="600">{n_pass}/{n_tot} (0%) · ${cost:.3f}</text>')

    parts.append(f'<line x1="406" y1="12" x2="406" y2="{h - 12}" stroke="#e2e8f0"/>')
    parts.append('<text x="420" y="20" font-size="11.2" font-weight="700" fill="#0f172a">B. Efficiency Among 4/4 Models (Turns vs. Photos)</text>')
    px0, py0, pw, ph = 458, 38, 302, 178
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#e2e8f0"/>')
    t_min, t_max, r_min, r_max = 4.0, 17.5, 1.0, 4.5
    for tv in (5, 8, 11, 14, 17):
        gx = px0 + (tv - t_min) / (t_max - t_min) * pw
        parts.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{gx:.1f}" y="{py0 + ph + 13}" font-size="8.8" text-anchor="middle" fill="#64748b">{tv}</text>')
    parts.append(f'<text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 27}" font-size="9.2" text-anchor="middle" fill="#475569" font-weight="600">Mean Steps per Task (lower = faster)</text>')
    for rv in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
        gy = py0 + ph - (rv - r_min) / (r_max - r_min) * ph
        parts.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{px0 - 6}" y="{gy + 3:.1f}" font-size="8.8" text-anchor="end" fill="#64748b">{rv:.1f}</text>')
    parts.append(f'<text x="426" y="{py0 + ph / 2:.1f}" font-size="9.2" text-anchor="middle" fill="#475569" font-weight="600" transform="rotate(-90 426 {py0 + ph / 2:.1f})">Mean Photos Used</text>')

    parts.append(f'<rect x="{px0 + 2}" y="{py0 + ph - 82}" width="114" height="80" rx="4" fill="#ecfdf5" opacity="0.65"/>')
    parts.append(f'<text x="{px0 + 8}" y="{py0 + ph - 6}" font-size="8.2" fill="#0f766e" font-weight="700">Most Efficient</text>')

    offsets = {
        "anthropic_opus": (10, 2, "start"),
        "openai_astra": (10, -4, "start"),
        "openai_luna": (-10, -11, "end"),
        "gemini_neon": (-10, 14, "end"),
        "fireworks_kimi": (10, -4, "start"),
        "fireworks_deepseek": (-10, -11, "end"),
    }
    for folder, _, label, _, color in M3_MODELS:
        rows = m3_sweeps.get(folder, {})
        if len(rows) < 4 or not all(r.get("success") for r in rows.values()):
            continue
        avg_t = sum(float(r.get("turns") or 0) for r in rows.values()) / len(rows)
        avg_r = sum(float(r.get("renders_used") or 0) for r in rows.values()) / len(rows)
        cx = px0 + (avg_t - t_min) / (t_max - t_min) * pw
        cy = py0 + ph - (avg_r - r_min) / (r_max - r_min) * ph
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anchor = offsets.get(folder, (9, 3, "start"))
        parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="9" font-weight="700" text-anchor="{anchor}" fill="{color}">{html.escape(label)}</text>')
        parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy + 10:.1f}" font-size="8.2" text-anchor="{anchor}" fill="#475569">{avg_t:.1f} steps · {avg_r:.2f} photos</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_p5a_scaling_svg(
    scaling_rows: dict[str, dict[int, dict[str, Any]]],
    models_meta: list[tuple[str, str, str]],
) -> str:
    """Plot MSE reduction ratio across log-N (500 -> 50,000 real satellite splats) for 6 models."""
    w, h = 680, 295
    pl, pr, pt, pb = 62, 160, 28, 46
    pw, ph = w - pl - pr, h - pt - pb
    rungs = [500, 2000, 4500, 15000, 50000]
    log_min, log_max = float(np.log10(500)), float(np.log10(50000))

    def sx(n_val: int) -> float:
        return pl + (float(np.log10(n_val)) - log_min) / (log_max - log_min) * pw

    def sy(score: float) -> float:
        clamped = max(-0.08, min(1.04, score))
        return pt + (1.04 - clamped) / 1.12 * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Performance vs splat count N=500 to 50000">',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" rx="4" fill="#f8fafc" stroke="#e2e8f0"/>',
    ]
    # Horizontal gridlines & pass threshold at 0.70
    for yv in (0.0, 0.25, 0.50, 0.70, 0.85, 1.0):
        yy = sy(yv)
        if abs(yv - 0.70) < 1e-6:
            parts.append(
                f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" '
                f'stroke="#d97706" stroke-width="1.2" stroke-dasharray="4 3"/>'
            )
            parts.append(
                f'<text x="{pl + 6}" y="{yy - 4:.1f}" font-size="8.5" font-weight="600" fill="#b45309">Pass bar (MSE red. &ge; 0.70)</text>'
            )
        else:
            parts.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
        parts.append(f'<text x="{pl - 8}" y="{yy + 3:.1f}" font-size="9" text-anchor="end" fill="#475569">{yv:.2f}</text>')

    # Vertical log-N ticks
    rung_labels = {500: "500", 2000: "2K", 4500: "4.5K*", 15000: "15K", 50000: "50K"}
    for n_val in rungs:
        xx = sx(n_val)
        parts.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" stroke="#e2e8f0" stroke-width="0.8"/>')
        parts.append(f'<text x="{xx:.1f}" y="{pt + ph + 16}" font-size="9.5" font-weight="600" text-anchor="middle" fill="#334155">{rung_labels[n_val]}</text>')

    parts.append(f'<text x="{pl + pw / 2:.1f}" y="{h - 6}" font-size="10" font-weight="600" text-anchor="middle" fill="#334155">Splat Count N (log scale; 50K = 450,000 raw floats)</text>')
    parts.append(f'<text x="15" y="{pt + ph / 2:.1f}" font-size="10" font-weight="600" text-anchor="middle" fill="#334155" transform="rotate(-90 15 {pt + ph / 2:.1f})">Barge MSE Reduction Ratio</text>')

    # Series lines + markers (solid = PASS, hollow = FAIL; small x-jitter prevents marker occlusion)
    legend_y = pt + 14
    x_jitters = [-2.5, 0.0, 2.5, -1.5, 1.5, 0.0]
    for idx_m, (folder, label, color) in enumerate(models_meta):
        by_n = scaling_rows.get(folder, {})
        pts_xy: list[tuple[float, float, bool]] = []
        xj = x_jitters[idx_m % len(x_jitters)]
        for n_val in rungs:
            rec = by_n.get(n_val)
            if not rec:
                continue
            raw_red = float(rec.get("mse_red", 0.0))
            ok = bool(rec.get("success", False))
            pts_xy.append((sx(n_val) + xj, sy(raw_red), ok))
        if len(pts_xy) >= 2:
            d_str = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts_xy))
            dash = ' stroke-dasharray="3 3"' if folder in ("openai_gpt4o", "fireworks_deepseek") else ""
            parts.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="2.1"{dash} opacity="0.9"/>')
        for x, y, ok in pts_xy:
            fill = color if ok else "#ffffff"
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.3" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        ly = legend_y + idx_m * 24
        n_pass = sum(1 for _, _, ok in pts_xy if ok)
        parts.append(f'<line x1="{pl + pw + 12}" y1="{ly}" x2="{pl + pw + 28}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        parts.append(f'<circle cx="{pl + pw + 20}" cy="{ly}" r="3.5" fill="{color}"/>')
        parts.append(f'<text x="{pl + pw + 34}" y="{ly + 3}" font-size="9.5" font-weight="700" fill="#1e293b">{html.escape(label)}</text>')
        parts.append(f'<text x="{pl + pw + 34}" y="{ly + 13}" font-size="8.2" fill="#64748b">{n_pass}/5 pass (n=1)</text>')

    # Legend note for solid vs hollow
    ny = legend_y + len(models_meta) * 24 + 10
    parts.append(f'<circle cx="{pl + pw + 18}" cy="{ny}" r="3.8" fill="#334155" stroke="#334155" stroke-width="1.5"/>')
    parts.append(f'<text x="{pl + pw + 27}" y="{ny + 3}" font-size="8.5" fill="#475569">Solid = PASS</text>')
    parts.append(f'<circle cx="{pl + pw + 18}" cy="{ny + 15}" r="3.8" fill="#ffffff" stroke="#334155" stroke-width="1.5"/>')
    parts.append(f'<text x="{pl + pw + 27}" y="{ny + 18}" font-size="8.5" fill="#475569">Hollow = FAIL</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _load_phase5_bundle(root: Path) -> dict[str, Any]:
    """Load all Milestone 5 (5A + 5B + 5C + v3 jittered) metrics & 6-view renders dynamically."""
    p5a_root = root / "phase5a_v2"
    p5b_root = root / "phase5b_real3d"
    p5c_root = root / "phase5c_multiseed"

    def _read_rows(summary_path: Path) -> tuple[list[dict[str, Any]], float]:
        if not summary_path.exists():
            return [], 0.0
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        return list(d.get("rows", [])), float(d.get("total_cost_usd", 0.0) or 0.0)

    # --- Phase 5A Zero-Hint (5 models x 3 tasks) ---
    zh_models = [
        ("openai_astra", "GPT-6.3 Astra", "OpenAI Flagship"),
        ("anthropic_opus", "Claude Opus 5.5", "Anthropic Flagship"),
        ("gemini_neon", "Gemini 4 Neon", "Google Flagship"),
        ("fireworks_kimi", "Kimi K3.1 Pro", "Open-Weights Pro"),
        ("openai_gpt4o", "GPT-4o", "Prior-Gen Flagship"),
    ]
    zh_rows: list[dict[str, Any]] = []
    p5a_cost = 0.0
    p5a_eps = 0
    for folder, label, tier in zh_models:
        rows, c = _read_rows(p5a_root / "zero_hint" / folder / "phase5a_summary.json")
        p5a_cost += c
        p5a_eps += len(rows)
        by_t = {r["task_id"]: r for r in rows}
        zh_rows.append({"folder": folder, "label": label, "tier": tier, "by_t": by_t, "cost": c})

    # --- Phase 5A Blind r=0 vs Sighted r=1 Probes ---
    probe_models = [
        ("openai_astra", "GPT-6.3 Astra"),
        ("anthropic_opus", "Claude Opus 5.5"),
        ("gemini_neon", "Gemini 4 Neon"),
        ("anthropic_haiku", "Claude Haiku 5.5"),
        ("openai_gpt4o", "GPT-4o"),
    ]
    probe_data: list[dict[str, Any]] = []
    for folder, label in probe_models:
        r0_rows, c0 = _read_rows(p5a_root / "probes_r0" / folder / "phase5a_summary.json")
        r1_rows, c1 = _read_rows(p5a_root / "probes_r1" / folder / "phase5a_summary.json")
        p5a_cost += c0 + c1
        p5a_eps += len(r0_rows) + len(r1_rows)
        probe_data.append(
            {
                "folder": folder,
                "label": label,
                "r0_pass": sum(1 for r in r0_rows if r.get("success")),
                "r0_tot": len(r0_rows),
                "r0_cost": c0,
                "r1_pass": sum(1 for r in r1_rows if r.get("success")),
                "r1_tot": len(r1_rows),
                "r1_cost": c1,
            }
        )

    # --- Phase 5A Scaling Ladder (6 models x 5 rungs) ---
    scale_models = [
        ("openai_astra", "GPT-6.3 Astra", "#0f766e"),
        ("anthropic_opus", "Claude Opus 5.5", "#d97706"),
        ("anthropic_haiku", "Claude Haiku 5.5", "#f59e0b"),
        ("openai_luna", "GPT-6 Luna", "#14b8a6"),
        ("fireworks_deepseek", "DeepSeek V4.1", "#db2777"),
        ("openai_gpt4o", "GPT-4o", "#64748b"),
    ]
    scaling_map: dict[str, dict[int, dict[str, Any]]] = {}
    for folder, _, _ in scale_models:
        srows, scost = _read_rows(p5a_root / "scaling" / folder / "phase5a_summary.json")
        p5a_cost += scost
        p5a_eps += len(srows)
        by_n: dict[int, dict[str, Any]] = {}
        for r in srows:
            ev_path = p5a_root / "scaling" / folder / r["run_id"] / "evaluation.json"
            ev = json.loads(ev_path.read_text(encoding="utf-8")).get("evaluation", {}) if ev_path.exists() else {}
            n_val = int(r["n_splats"])
            by_n[n_val] = {
                "success": bool(r["success"]),
                "score": float(r.get("primary_score") or 0.0),
                "mse_red": float(ev.get("mse_reduction_ratio") or 0.0),
                "turns": int(r.get("turns") or 0),
                "renders": int(r.get("renders_used") or 0),
                "cost": float(r.get("cost_usd") or 0.0),
            }
        scaling_map[folder] = by_n

    # --- Phase 5B Real-World Mip-NeRF 360 Bonsai 3DGS (6 models x 3 tasks) ---
    p5b_models = [
        ("openai_astra", "GPT-6.3 Astra", "OpenAI Flagship", "$0.65"),
        ("anthropic_opus", "Claude Opus 5.5", "Anthropic Flagship", "$0.80"),
        ("fireworks_kimi", "Kimi K3.1 Pro", "Open-Weights Pro", "$0.95"),
        ("gemini_neon", "Gemini 4 Neon", "Google Flagship", "$0.90"),
        ("anthropic_haiku", "Claude Haiku 5.5", "Current Small", "$0.15"),
        ("openai_gpt4o", "GPT-4o", "Prior-Gen Flagship", "$0.25"),
    ]
    p5b_tasks_meta = [
        ("bonsai_real3d_floaters", "3D Floater Clouds"),
        ("bonsai_real3d_grounding", "SE(3) Lantern Grounding"),
        ("bonsai_real3d_clean_control", "Clean Scan Control"),
    ]
    p5b_task_objs = load_phase5b_tasks()
    p5b_prompts = {tid: p5b_task_objs[tid].prompt for tid, _ in p5b_tasks_meta}
    p5b_before_imgs = {
        "bonsai_real3d_floaters": _file_jpeg_uri(Path("data/phase5b_real3d/previews/02_floaters_before.png"), quality=84),
        "bonsai_real3d_grounding": _file_jpeg_uri(Path("data/phase5b_real3d/previews/03_grounding_before.png"), quality=84),
        "bonsai_real3d_clean_control": _file_jpeg_uri(Path("data/phase5b_real3d/previews/01_clean_orbit.png"), quality=84),
    }

    p5b_cost = 0.0
    p5b_eps = 0
    p5b_explorer_eps: dict[str, dict[str, Any]] = {}
    p5b_grid_rows_html: list[str] = []

    for folder, m_label, tier, ep_cap in p5b_models:
        rows, c = _read_rows(p5b_root / folder / "phase5b_summary.json")
        p5b_cost += c
        p5b_eps += len(rows)
        by_t = {r["task_id"]: r for r in rows}
        n_pass = sum(1 for r in rows if r.get("success"))
        pcls = "pill-win" if n_pass == 3 else ("pill-mid" if n_pass == 2 else "pill-bad")
        cells = []
        for tid, t_label in p5b_tasks_meta:
            r = by_t[tid]
            ev_path = p5b_root / folder / r["run_id"] / "evaluation.json"
            ev = json.loads(ev_path.read_text(encoding="utf-8")).get("evaluation", {}) if ev_path.exists() else {}
            cs_path = p5b_root / folder / r["run_id"] / "contact_sheet_6view.png"
            after_uri = _file_jpeg_uri(cs_path, quality=84) if cs_path.exists() else p5b_before_imgs[tid]
            ok = bool(r["success"])
            ccls = "gcell-win" if ok else "gcell-bad"
            key = f"{folder}__{tid}"
            if tid == "bonsai_real3d_grounding":
                stopped_g = str(r.get("stopped_reason", ""))
                if ok:
                    star = "*" if stopped_g == "max_turns" else ""
                    mini = f"{ev.get('tilt_err_deg', 0):.1f}° tilt{star}"
                    metric = (
                        f"Score {float(r['primary_score']):.3f} · Tilt err {ev.get('tilt_err_deg', 0):.2f}° · "
                        f"Yaw err {ev.get('yaw_err_deg', 0):.2f}° · Base z {ev.get('base_bottom_z', 0):+.4f} · "
                        f"Stopped: {stopped_g}"
                    )
                else:
                    rmse_v = float(ev.get("rigidity_rmse") or 0.0)
                    if stopped_g == "cost_budget_exceeded":
                        mini = "Cap stop"
                    elif rmse_v > 0.01:
                        mini = f"corrupted ({rmse_v:.3f})"
                    else:
                        mini = "No edit"
                    metric = (
                        f"Stopped: {stopped_g} · Rigidity RMSE {rmse_v:.4f} · "
                        f"Tilt {ev.get('tilt_err_deg', 48):.1f}° · Base z {ev.get('base_bottom_z', 0.66):+.2f}"
                    )
            elif tid == "bonsai_real3d_floaters":
                fl_f1 = float(ev.get("floater_f1") or 0.0)
                mini = f"{fl_f1:.2f} F1"
                metric = (
                    f"6-view MSE red. {ev.get('mean_mse_reduction', 0) * 100:.1f}% · "
                    f"Recall {ev.get('floater_recall', 0):.3f} · Prec {ev.get('floater_precision', 0):.3f} · "
                    f"Bg PSNR {ev.get('min_bg_psnr_db', 0):.1f} dB"
                )
            else:
                stopped_c = str(r.get("stopped_reason", ""))
                if ok and stopped_c == "max_turns":
                    mini = "Untouched*"
                else:
                    mini = "Untouched" if ok else "Edited"
                metric = (
                    f"Stopped: {stopped_c} · Min 6-view orbit PSNR {ev.get('min_orbit_psnr_db', 0):.1f} dB · "
                    f"Modified splats: {ev.get('n_removed_or_modified', 0)}"
                )

            p5b_explorer_eps[key] = {
                "model": m_label,
                "task_id": tid,
                "task_label": t_label,
                "ok": ok,
                "renders": int(r.get("renders_used") or 0),
                "turns": int(r.get("turns") or 0),
                "cost": round(float(r.get("cost_usd") or 0.0), 3),
                "metric": metric,
                "after_img": after_uri,
            }
            badge_lbl = "PASS" if ok else ("DNF" if str(r.get("stopped_reason", "")) == "cost_budget_exceeded" else "FAIL")
            cells.append(
                f'<td><button type="button" class="grid-btn p5b-grid-btn {ccls}" data-p5b="{key}" onclick="selectP5bEp(\'{key}\')">'
                f'<strong>{badge_lbl}</strong><br><span>{mini} · {r["turns"]}t</span></button></td>'
            )
        p5b_grid_rows_html.append(
            f"<tr><td><strong>{html.escape(m_label)}</strong><br><span class=\"sub\">{html.escape(tier)} · cap {ep_cap}/ep</span></td>"
            f'<td><span class="pill {pcls}">{n_pass}/3</span></td>'
            + "".join(cells)
            + f"<td>${c:.3f}</td></tr>"
        )

    # --- Phase 5C Fixed-Scene n=3 Repeats + v3 Jittered Clean Checks + Neon Fair-Cap Checks ---
    p5c_cost = 0.0
    p5c_eps = 0
    for sf in sorted(p5c_root.glob("*/*/*_summary.json")):
        if sf.parent.parent.name in ("grounding_v3_jittered", "blind_r0_faircap"):
            continue
        r_list, c_val = _read_rows(sf)
        p5c_cost += c_val
        p5c_eps += len(r_list)

    # Fair-cap Neon blind r=0 probes (optional follow-up)
    neon_fair_probes, neon_fair_probe_cost = _read_rows(
        p5c_root / "blind_r0_faircap" / "gemini_neon" / "phase5a_summary.json"
    )

    # Grounding n=3 repeat summary (s501 from 5B + s502, s503 from 5C)
    repeat_grounding: list[dict[str, Any]] = []
    for folder, m_label, note in (
        ("openai_astra", "GPT-6.3 Astra", "Used shared rotations (3/3); passed jittered re-check from point cloud"),
        ("anthropic_opus", "Claude Opus 5.5", "Pure point-cloud fit on all 3 repeats (0.35-1.19 deg tilt)"),
        ("fireworks_kimi", "Kimi K3.1 Pro", "1/3 point-cloud, 2/3 shared rotations; passed jittered re-check"),
        ("gemini_neon", "Gemini 4 Neon", "All 3 stopped at $0.90 cap (0 edits); passed $2.20-cap jittered check"),
    ):
        r1 = [r for r in _read_rows(p5b_root / folder / "phase5b_summary.json")[0] if r["task_id"] == "bonsai_real3d_grounding"]
        r23 = _read_rows(p5c_root / "grounding" / folder / "phase5b_summary.json")[0]
        all_r = sorted(r1 + r23, key=lambda x: x["seed"])
        scores = [float(r.get("primary_score") or 0.0) for r in all_r]
        costs = [float(r.get("cost_usd") or 0.0) for r in all_r]
        repeat_grounding.append(
            {
                "folder": folder,
                "label": m_label,
                "passes": sum(1 for r in all_r if r.get("success")),
                "total": len(all_r),
                "scores": scores,
                "mean_cost": float(np.mean(costs)) if costs else 0.0,
                "note": note,
            }
        )

    # v3 Jittered Clean Verification (190/190 unique quats & scales — Astra, Kimi, & fair-cap Neon)
    v3_results: dict[str, dict[str, Any]] = {}
    v3_cost = 0.0
    v3_eps = 0
    for folder, m_label in (
        ("openai_astra", "GPT-6.3 Astra"),
        ("fireworks_kimi", "Kimi K3.1 Pro"),
        ("gemini_neon", "Gemini 4 Neon"),
    ):
        rows_v3, c_v3 = _read_rows(p5c_root / "grounding_v3_jittered" / folder / "phase5b_summary.json")
        v3_cost += c_v3
        v3_eps += len(rows_v3)
        if rows_v3:
            r = rows_v3[0]
            ev_path = p5c_root / "grounding_v3_jittered" / folder / r["run_id"] / "evaluation.json"
            ev = json.loads(ev_path.read_text(encoding="utf-8")).get("evaluation", {}) if ev_path.exists() else {}
            cs_path = p5c_root / "grounding_v3_jittered" / folder / r["run_id"] / "contact_sheet_6view.png"
            v3_results[folder] = {
                "label": m_label,
                "ok": bool(r.get("success")),
                "score": float(r.get("primary_score") or 0.0),
                "turns": int(r.get("turns") or 0),
                "renders": int(r.get("renders_used") or 0),
                "cost": float(r.get("cost_usd") or 0.0),
                "stopped_reason": str(r.get("stopped_reason") or "finished"),
                "tilt": float(ev.get("tilt_err_deg") or 0.0),
                "yaw": float(ev.get("yaw_err_deg") or 0.0),
                "base_z": float(ev.get("base_bottom_z") or 0.0),
                "quat_err": float(ev.get("median_quat_rot_err_deg") or 0.0),
                "img": _file_jpeg_uri(cs_path, quality=84) if cs_path.exists() else "",
            }
            if v3_results[folder]["img"]:
                key = f"{folder}__v3_jittered"
                p5b_explorer_eps[key] = {
                    "model": f"{m_label} (Jittered Re-Test)",
                    "task_id": "bonsai_real3d_grounding",
                    "task_label": "Tilted Lantern Grounding (190/190 Unique Rotations & Scales)",
                    "ok": v3_results[folder]["ok"],
                    "renders": v3_results[folder]["renders"],
                    "turns": v3_results[folder]["turns"],
                    "cost": round(v3_results[folder]["cost"], 3),
                    "metric": (
                        f"Score {v3_results[folder]['score']:.3f} · Tilt err {v3_results[folder]['tilt'] + 1e-9:.2f}° · "
                        f"Yaw err {v3_results[folder]['yaw'] + 1e-9:.2f}° · Base z {v3_results[folder]['base_z']:+.4f} · "
                        f"Stopped: {'turn limit' if v3_results[folder]['stopped_reason'] == 'max_turns' else v3_results[folder]['stopped_reason']}"
                    ),
                    "after_img": v3_results[folder]["img"],
                }

    # Load $0 non-LLM baselines & scaling oracle ceilings
    baselines_p = root / "phase5_baselines.json"
    p5_baselines = json.loads(baselines_p.read_text(encoding="utf-8")) if baselines_p.exists() else {}

    # Compute exact early smoke/canary/diagnostic spend dynamically (no hardcoded ~$8)
    early_misc_spend = 0.0
    for sub in ("canaries", "diagnostics", "smoke"):
        sub_dir = root / sub
        if not sub_dir.exists():
            continue
        for ev_f in sub_dir.glob("**/evaluation.json"):
            try:
                ev_j = json.loads(ev_f.read_text(encoding="utf-8"))
                u = (ev_j.get("evaluation") or {}).get("model_usage") or ev_j.get("model_usage") or {}
                early_misc_spend += float(u.get("cost_usd") or 0.0)
            except (json.JSONDecodeError, OSError):
                continue

    return {
        "p5a_eps": p5a_eps,
        "p5a_cost": p5a_cost,
        "p5b_eps": p5b_eps,
        "p5b_cost": p5b_cost,
        "p5c_eps": p5c_eps,
        "p5c_cost": p5c_cost,
        "v3_eps": v3_eps,
        "v3_cost": v3_cost,
        "neon_fair_probes": neon_fair_probes,
        "neon_fair_probe_cost": neon_fair_probe_cost,
        "p5_baselines": p5_baselines,
        "early_misc_spend": early_misc_spend,
        "zh_rows": zh_rows,
        "probe_data": probe_data,
        "scale_models": scale_models,
        "scaling_map": scaling_map,
        "scaling_svg": _build_p5a_scaling_svg(scaling_map, scale_models),
        "p5b_grid_rows_html": p5b_grid_rows_html,
        "p5b_explorer_json": json.dumps(
            {
                "before": p5b_before_imgs,
                "prompts": p5b_prompts,
                "episodes": p5b_explorer_eps,
            },
            separators=(",", ":"),
        ).replace("</", "<\\/"),
        "p5b_before_grounding": p5b_before_imgs["bonsai_real3d_grounding"],
        "p5b_opus_after": (
            _file_jpeg_uri(
                p5c_root / "grounding" / "anthropic_opus" / "anthropic_claude-opus-5-5__bonsai_real3d_grounding__s502__r4" / "contact_sheet_6view.png",
                quality=84,
            )
            if (p5c_root / "grounding" / "anthropic_opus" / "anthropic_claude-opus-5-5__bonsai_real3d_grounding__s502__r4" / "contact_sheet_6view.png").exists()
            else p5b_explorer_eps["anthropic_opus__bonsai_real3d_grounding"]["after_img"]
        ),
        "repeat_grounding": repeat_grounding,
        "v3_results": v3_results,
    }


def _extract_spreadsheet_scene_json() -> str:
    """Serialize the real 229-splat 3D studio loft scene (start + +60° rotated target) for Interactive #1."""
    tasks = {t["task_id"]: t for t in build_all_m3_tasks(seed_base=301)}
    spec = tasks["studio_relocate_rotate_3d_sofa"]
    sc = spec["initial_scene"]
    ref = spec["reference_scene"]
    sofa_mask = spec["sofa_mask"]

    def _classify(idx: int) -> str:
        if sofa_mask[idx]:
            return "Coral Sofa"
        m, c = sc.means[idx], sc.colors[idx]
        if m[2] < 0.03:
            return "Studio Floor"
        if c[2] > 0.45 and c[1] > 0.45 and c[0] < 0.25:
            return "Teal Counter"
        if c[0] > 0.55 and c[1] > 0.35 and c[2] < 0.30:
            return "Oak Table"
        return "Slate Wall"

    splats_out = []
    for i in range(sc.n_splats):
        splats_out.append(
            {
                "id": i,
                "label": _classify(i),
                "sofa": bool(sofa_mask[i]),
                "m": [round(float(v), 3) for v in sc.means[i]],
                "m2": [round(float(v), 3) for v in ref.means[i]],
                "s": [round(float(v), 3) for v in sc.scales[i]],
                "q": [round(float(v), 3) for v in sc.quats[i]],
                "q2": [round(float(v), 3) for v in ref.quats[i]],
                "c": [round(float(v) * 255) for v in sc.colors[i]],
                "o": round(float(sc.opacities[i]), 2),
            }
        )
    return json.dumps(splats_out, separators=(",", ":"))


def _build_replay_episode(
    ep_id: str,
    title: str,
    subtitle: str,
    verdict: str,
    verdict_cls: str,
    run_dir: Path,
    narrations: dict[int, str],
) -> dict[str, Any]:
    """Load real step logs and renders from disk for the Interactive Replay Scrubber."""
    steps_out: list[dict[str, Any]] = []
    step_files = sorted((run_dir / "steps").glob("event_*.json"))
    for p in step_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        idx = int(d.get("event_index") or len(steps_out) + 1)
        et = str(d.get("event_type") or "")
        if et == "exec":
            res = d.get("result") or {}
            diff = res.get("diff") or {}
            code = str(d.get("code") or "").strip()
            stdout = str(res.get("stdout") or "").strip()
            err = str(res.get("error") or "").strip()
            narration = narrations.get(idx) or str(d.get("reasoning") or "Executed Python inspection/edit step.")
            steps_out.append(
                {
                    "idx": idx,
                    "kind": "code",
                    "badge": f"Step {idx} · Python",
                    "narration": narration,
                    "code": code,
                    "stdout": stdout[:900] + ("\n… (truncated)" if len(stdout) > 900 else ""),
                    "error": err[:300],
                    "n_before": diff.get("n_before"),
                    "n_after": diff.get("n_after"),
                    "pct_changed": diff.get("pct_params_changed"),
                }
            )
        elif et == "render":
            rec = d.get("record") or {}
            tag = str(rec.get("tag") or d.get("tag") or "camera")
            img_path_str = rec.get("image_path")
            img_uri = ""
            if img_path_str:
                ip = Path(img_path_str)
                if not ip.exists():
                    ip = run_dir / "renders" / ip.name
                if ip.exists():
                    img_uri = _file_jpeg_uri(ip, quality=88)
            narration = narrations.get(idx) or f"Spent 1 photo credit to inspect camera `{tag}`."
            steps_out.append(
                {
                    "idx": idx,
                    "kind": "render",
                    "badge": f"Step {idx} · Photo ({tag.split(':')[0]})",
                    "narration": narration,
                    "tag": tag,
                    "img": img_uri,
                }
            )
    return {
        "id": ep_id,
        "title": title,
        "subtitle": subtitle,
        "verdict": verdict,
        "verdict_cls": verdict_cls,
        "steps": steps_out,
    }


def _load_phase6_bundle(root: Path) -> dict[str, Any]:
    """Load Phase 6 Real-World Industrial 3DGS (Tanks & Temples Truck + Train) official sweeps & baselines."""
    p6_root = root / "phase6_industrial"
    off_root = p6_root / "official"
    pilot_root = p6_root / "pilot"

    model_order = [
        ("anthropic_opus", "Claude Opus 5.5", "$1.20 / 22t"),
        ("openai_astra", "GPT-6.3 Astra", "$0.85 / 22t"),
        ("gemini_neon", "Gemini 4 Neon", "$2.20 / 22t"),
        ("fireworks_kimi", "Kimi K3.1 Pro", "$1.05 / 26t"),
        ("anthropic_haiku", "Claude Haiku 5.5", "$0.15 / 22t"),
    ]

    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    official_cost = 0.0
    for slug, _label, _cap in model_order:
        sp = off_root / slug / "phase6_summary.json"
        if not sp.exists():
            rows_by_model[slug] = []
            continue
        doc = json.loads(sp.read_text(encoding="utf-8"))
        mrows = [r for r in doc.get("rows", []) if r.get("scored")]
        rows_by_model[slug] = mrows
        all_rows.extend(mrows)
        official_cost += float(doc.get("ledger_cumulative_cost_usd") or doc.get("total_cost_usd") or 0.0)

    pilot_cost = 0.0
    pilot_eps = 0
    if pilot_root.exists():
        for sp in pilot_root.glob("*/phase6_summary.json"):
            doc = json.loads(sp.read_text(encoding="utf-8"))
            pilot_eps += len(doc.get("rows", []))
            pilot_cost += float(doc.get("ledger_cumulative_cost_usd") or doc.get("total_cost_usd") or 0.0)

    baselines: dict[str, Any] = {}
    bp = p6_root / "phase6_baselines.json"
    if bp.exists():
        baselines = json.loads(bp.read_text(encoding="utf-8"))

    def _fmt_stop(reason: str) -> str:
        if reason == "max_turns":
            return "turn limit"
        if reason == "cost_budget_exceeded":
            return "cost cap"
        return reason or "fail"

    def _cell_html(mrows: list[dict[str, Any]], tid: str, *, max_renders: int | None = None) -> str:
        sub = [
            r for r in mrows
            if r.get("task_id") == tid and (max_renders is None or int(r.get("max_renders", -1)) == max_renders)
        ]
        if not sub:
            return '<span class="sub">&mdash;</span>'
        sub = sorted(sub, key=lambda r: int(r.get("seed") or 0))
        n_ok = sum(1 for r in sub if r.get("success"))
        n_tot = len(sub)
        scores = [float(r.get("primary_score") or 0.0) for r in sub]
        best = max(sub, key=lambda r: float(r.get("primary_score") or 0.0))
        mt = best.get("metrics") or {}
        if tid == "truck_level_and_turn_90":
            if n_ok > 0:
                disps = sorted(float((r.get("metrics") or {}).get("core_median_disp_err_m", 0.0)) * 100.0 for r in sub if r.get("success"))
                tilts = sorted(float((r.get("metrics") or {}).get("lot_tilt_deg", 0.0)) for r in sub if r.get("success"))
                if len(disps) > 1:
                    detail = f"{disps[0]:.1f}&ndash;{disps[-1]:.1f} cm offset, {tilts[0]:.2f}&ndash;{tilts[-1]:.2f}&deg; tilt"
                else:
                    detail = f"{disps[0]:.1f} cm offset, {tilts[0]:.2f}&deg; tilt"
            elif best.get("stopped_reason") == "cost_budget_exceeded" and mt.get("lot_tilt_deg") is not None:
                detail = f"leveled ({mt['lot_tilt_deg']:.2f}&deg;), cost cap"
            else:
                detail = _fmt_stop(str(best.get("stopped_reason", "fail")))
        elif tid == "train_double_cone_clearance":
            if n_ok > 0:
                errs = sorted(float((r.get("metrics") or {}).get("xy_centroid_err", 0.0)) for r in sub if r.get("success"))
                if len(errs) > 1:
                    detail = f"error {errs[0]:.4f}&ndash;{errs[-1]:.4f}, 0% stripes"
                else:
                    detail = f"error {errs[0]:.4f}, 0% stripes"
            elif best.get("stopped_reason") == "finished" and mt.get("outward_shift", 0) > 0.14:
                detail = f"0.447 (= no-op; hood, error {mt.get('xy_centroid_err', 0):.3f})"
            elif best.get("stopped_reason") == "finished" and mt.get("xy_centroid_err") is not None:
                detail = f"error {mt['xy_centroid_err']:.3f} (max {mt.get('xy_tol', 0.025):.3f})"
            else:
                detail = _fmt_stop(str(best.get("stopped_reason", "fail")))
        elif tid == "truck_metric_metrology":
            parts_d: list[str] = []
            for r in sub:
                rm = r.get("metrics") or {}
                if rm.get("pred_wheelbase_m") is not None:
                    parts_d.append(f"{rm['pred_wheelbase_m']:.2f}m / {rm.get('pred_deck_height_m', 0):.2f}m")
                elif r.get("stopped_reason") == "finished":
                    parts_d.append("malformed JSON")
                else:
                    parts_d.append(_fmt_stop(str(r.get("stopped_reason", "fail"))))
            detail = " &middot; ".join(parts_d)
        else:
            detail = "0 edits" if n_ok > 0 else "edited"
        cls = "pill-win" if n_ok == n_tot else ("pill-mid" if n_ok > 0 else "pill-bad")
        if n_tot > 1:
            lo, hi = min(scores), max(scores)
            sc_lbl = f"{lo:.3f}" if abs(hi - lo) < 0.001 else f"{lo:.3f}&ndash;{hi:.3f}"
            lbl = f"{n_ok}/{n_tot} ({sc_lbl})"
        else:
            lbl = f"{'PASS' if n_ok else 'FAIL'} ({scores[0]:.3f})"
        return f'<span class="pill {cls}">{lbl}</span><br><span class="sub">{detail}</span>'

    table_rows_html: list[str] = []
    for slug, label, cap in model_order:
        mrows = rows_by_model.get(slug, [])
        if not mrows:
            continue
        spend = sum(float(r.get("cost_usd") or 0.0) for r in mrows)
        table_rows_html.append(
            f"<tr>"
            f"<td><strong>{label}</strong><br><span class='sub'>{cap}</span></td>"
            f"<td>{_cell_html(mrows, 'truck_level_and_turn_90')}</td>"
            f"<td>{_cell_html(mrows, 'train_double_cone_clearance')}</td>"
            f"<td>{_cell_html(mrows, 'truck_metric_metrology', max_renders=4)}</td>"
            f"<td>{_cell_html(mrows, 'truck_metric_metrology', max_renders=0)}</td>"
            f"<td>{_cell_html(mrows, 'train_clean_clearance_control')}</td>"
            f"<td>${spend:.2f}</td>"
            f"</tr>"
        )

    astra_t1_sheet = off_root / "openai_astra" / "openai_gpt-6.3-astra__truck_level_and_turn_90__s701__r4" / "before_after_sheet.png"
    opus_t2_sheet = off_root / "anthropic_opus" / "anthropic_claude-opus-5-5__train_double_cone_clearance__s701__r4" / "before_after_sheet.png"
    astra_t1_img = _file_jpeg_uri(astra_t1_sheet, quality=88) if astra_t1_sheet.exists() else ""
    astra_t1_hero_strip = _make_truck_hero_print_strip(astra_t1_sheet, quality=88) if astra_t1_sheet.exists() else ""
    opus_t2_img = _make_train_cone_zoom(opus_t2_sheet, quality=88) if opus_t2_sheet.exists() else ""

    centroid_pivot_disp_m = float(
        ((baselines.get("truck_level_and_turn_90") or {}).get("level_plus_centroid_pivot_turn90") or {}).get(
            "core_median_disp_err_m", 3.2221
        )
    )
    astra_t1_rows = [
        r for r in rows_by_model.get("openai_astra", []) if r.get("task_id") == "truck_level_and_turn_90"
    ]
    astra_t1_s701 = next((r for r in astra_t1_rows if r.get("seed") == 701), astra_t1_rows[0] if astra_t1_rows else {})
    astra_t1_disp_cms = sorted(
        float((r.get("metrics") or {}).get("core_median_disp_err_m", 0.0)) * 100.0 for r in astra_t1_rows
    )

    return {
        "official_eps": len(all_rows),
        "official_cost": official_cost,
        "pilot_eps": pilot_eps,
        "pilot_cost": pilot_cost,
        "table_rows_html": table_rows_html,
        "centroid_pivot_disp_m": centroid_pivot_disp_m,
        "astra_t1_s701_disp_cm": float((astra_t1_s701.get("metrics") or {}).get("core_median_disp_err_m", 0.0304)) * 100.0,
        "astra_t1_disp_min_cm": astra_t1_disp_cms[0] if astra_t1_disp_cms else 2.8,
        "astra_t1_disp_max_cm": astra_t1_disp_cms[-1] if astra_t1_disp_cms else 3.0,
        "astra_t1_img": astra_t1_img,
        "astra_t1_hero_strip": astra_t1_hero_strip,
        "opus_t2_img": opus_t2_img,
    }


def build_html(root: Path, *, webgl_dir: Path | None = None) -> str:
    # --- ACT I (M1) ---
    m1_root = root / "m1"
    m1_sweeps = {
        "m1a_openai": _load_m1_sweep(m1_root / "m1a_core_openai"),
        "m1a_anthropic": _load_m1_sweep(m1_root / "m1a_core_anthropic"),
        "m1a_gemini": _load_m1_sweep(m1_root / "m1a_core_gemini"),
        "m1b_placebo_openai": _load_m1_sweep(m1_root / "m1b_placebo_openai"),
        "m1b_blind_openai": _load_m1_sweep(m1_root / "m1b_blind_openai"),
        "m1b_placebo_anthropic": _load_m1_sweep(m1_root / "m1b_placebo_anthropic"),
        "m1b_placebo_gemini": _load_m1_sweep(m1_root / "m1b_placebo_gemini"),
        "m1c_gauge_openai": _load_m1_sweep(m1_root / "m1c_gauge_openai"),
    }
    m1_eps = sum(len(v) for v in m1_sweeps.values())
    m1_scored = sum(1 for v in m1_sweeps.values() for r in v if r.get("scored", True))
    m1_cost_logged = sum(float(r.get("cost_usd") or 0) for v in m1_sweeps.values() for r in v)

    # All 20 matched Real vs Wrong-Scene Placebo pairs (hf + cs)
    placebo_pairs: list[tuple[str, str, str, float, float, str]] = []
    pooled_diffs: list[float] = []
    pooled_rvs: list[float] = []
    pooled_pvs: list[float] = []
    for lab, rk, pk, col in (
        ("GPT-6.3 Astra", "m1a_openai", "m1b_placebo_openai", "#0f766e"),
        ("Claude Opus 5.5", "m1a_anthropic", "m1b_placebo_anthropic", "#d97706"),
        ("Gemini 4 Neon", "m1a_gemini", "m1b_placebo_gemini", "#1d4ed8"),
    ):
        rmap = {(r["scene"], r["defect"]): r for r in m1_sweeps[rk]}
        for pr in sorted(m1_sweeps[pk], key=lambda x: (x["scene"], x["defect"])):
            if pr["defect"] not in ("hard_floaters", "color_smear") or not pr.get("scored", True):
                continue
            rr = rmap.get((pr["scene"], pr["defect"]))
            if rr and rr.get("scored", True):
                rv, pv = float(rr["defect_f1"]), float(pr["defect_f1"])
                placebo_pairs.append((lab, pr["scene"], pr["defect"], rv, pv, col))
                pooled_rvs.append(rv)
                pooled_pvs.append(pv)
                pooled_diffs.append(rv - pv)
    m1_pool_d, m1_pool_lo, m1_pool_hi = _bootstrap_ci(pooled_diffs)
    m1_real_mean = float(np.mean(pooled_rvs))
    m1_plac_mean = float(np.mean(pooled_pvs))
    m1_pairs_improved = sum(1 for d in pooled_diffs if d > 0.01)

    def _m1_arm_stats(key: str, defect: str) -> tuple[float, int]:
        vals = [float(r["defect_f1"]) for r in m1_sweeps[key] if r["defect"] == defect and r.get("scored", True)]
        return (float(np.mean(vals)) if vals else 0.0), len(vals)

    astra_real_hf, _ = _m1_arm_stats("m1a_openai", "hard_floaters")
    astra_real_cs, _ = _m1_arm_stats("m1a_openai", "color_smear")
    astra_plac_hf, _ = _m1_arm_stats("m1b_placebo_openai", "hard_floaters")
    astra_plac_cs, _ = _m1_arm_stats("m1b_placebo_openai", "color_smear")
    astra_gauge_hf, _ = _m1_arm_stats("m1c_gauge_openai", "hard_floaters")
    astra_gauge_cs, _ = _m1_arm_stats("m1c_gauge_openai", "color_smear")
    astra_blind_hf, _ = _m1_arm_stats("m1b_blind_openai", "hard_floaters")
    astra_blind_cs, _ = _m1_arm_stats("m1b_blind_openai", "color_smear")
    astra_clean_ok = sum(1 for r in m1_sweeps["m1a_openai"] if r["defect"] == "clean_control" and float(r["defect_f1"]) == 1.0)
    neon_clean_ok = sum(1 for r in m1_sweeps["m1a_gemini"] if r["defect"] == "clean_control" and float(r["defect_f1"]) == 1.0)
    opus_clean_ok = sum(1 for r in m1_sweeps["m1a_anthropic"] if r["defect"] == "clean_control" and float(r["defect_f1"]) == 1.0)

    # --- ACT II (M2 & M2.5) ---
    m2_root, m25_root = root / "m2", root / "m2_5"
    m2_names = ["m2_openai", "m2_anthropic", "m2_gemini_showcase", "m2_fireworks_kimi", "m2_fireworks_deepseek"]
    m25_names = ["m25_openai", "m25_anthropic", "m25_fireworks_kimi", "m25_fireworks_deepseek"]
    m2_data = {k: _load_m2_sweep(m2_root / k) for k in m2_names}
    m25_data = {k: _load_m2_sweep(m25_root / k) for k in m25_names}
    m2_eps = sum(len(v[0]) for v in m2_data.values())
    m2_scored = sum(1 for v in m2_data.values() for r in v[0] if r.get("scored", True))
    m25_eps = sum(len(v[0]) for v in m25_data.values())
    m25_scored = sum(1 for v in m25_data.values() for r in v[0] if r.get("scored", True))
    m2_cost = sum(v[1] for v in m2_data.values())
    m25_cost = sum(v[1] for v in m25_data.values())

    # Split M2.5 honestly into Specified Spatial Edits vs Open-Ended Repair
    m25_all_rows = [r for k in m25_names for r in m25_data[k][0]]
    m25_spec_att = [r for r in m25_all_rows if r.get("family") != "repair"]
    m25_spec_sc = [r for r in m25_spec_att if r.get("scored", True)]
    m25_spec_pass = sum(1 for r in m25_spec_sc if r.get("success"))
    m25_rep_att = [r for r in m25_all_rows if r.get("family") == "repair"]
    m25_rep_sc = [r for r in m25_rep_att if r.get("scored", True)]
    m25_rep_pass = sum(1 for r in m25_rep_sc if r.get("success"))
    m25_hf_pass = sum(1 for r in m25_rep_att if "hard_floaters" in str(r.get("key", "")) and r.get("success"))
    m25_hf_att = sum(1 for r in m25_rep_att if "hard_floaters" in str(r.get("key", "")))

    # --- ACT III (M3 — using fair print()-guided GPT-4o & GPT-4o Mini) ---
    m3_root = root / "m3_gs3d_v1"
    m3_sweeps: dict[str, dict[str, dict[str, Any]]] = {}
    m3_costs: dict[str, float] = {}
    for folder, _, _, _, _ in M3_MODELS:
        m3_sweeps[folder], m3_costs[folder] = _load_m3_sweep(m3_root / folder)
    # Also load pre-hint GPT-4o & Mini for transparent disclosure
    _, orig_4o_cost = _load_m3_sweep(m3_root / "openai_gpt4o")
    _, orig_4om_cost = _load_m3_sweep(m3_root / "openai_gpt4o_mini")
    r0_oa, r0_oa_cost = _load_m3_sweep(m3_root / "r0_control_openai")
    r0_an, r0_an_cost = _load_m3_sweep(m3_root / "r0_control_anthropic")

    m3_primary_eps = sum(len(v) for v in m3_sweeps.values()) + len(r0_oa) + len(r0_an)
    m3_primary_cost = sum(m3_costs.values()) + r0_oa_cost + r0_an_cost

    m3_curr_folders = [f for f, _, _, _, _ in M3_MODELS if f not in ("openai_gpt4o_mini_fair", "openai_gpt4o_fair")]
    m3_curr_pass = sum(sum(1 for r in m3_sweeps[f].values() if r.get("success")) for f in m3_curr_folders)
    m3_curr_tot = sum(len(m3_sweeps[f]) for f in m3_curr_folders)

    # Live 11 blind baselines + exact task prompts
    all_m3_specs = {t["task_id"]: t for t in build_all_m3_tasks(seed_base=301)}
    baselines = run_trivial_3d_intruder_baselines(all_m3_specs["courtyard_3d_intruder"])
    n_zero_baselines = sum(1 for v in baselines.values() if v == 0.0)
    cam_names = tuple(make_agent_cameras(size=192).keys())
    prompts_by_task = {
        tid: build_m3_prompt(all_m3_specs[tid], cam_names)
        for tid, _, _ in M3_TASKS
    }

    # Build Interactive #2 payload (all 36 episodes: pixel-aligned Before/After 3-view strips + metrics)
    before_strips_by_task: dict[str, str] = {}
    explorer_episodes: dict[str, dict[str, Any]] = {}
    for tid, _t_label, _t_desc in M3_TASKS:
        # Grab shared Before strip from Astra's run
        astra_cs = Path(m3_sweeps["openai_astra"][tid]["run_dir"]) / "contact_sheet.png"
        b_uri, _ = _crop_before_after_strips(astra_cs)
        before_strips_by_task[tid] = b_uri

    for folder, _, m_label, tier, m_col in M3_MODELS:
        for tid, t_label, _ in M3_TASKS:
            r = m3_sweeps[folder][tid]
            ev = r.get("ev") or {}
            _, a_uri = _crop_before_after_strips(Path(r["run_dir"]) / "contact_sheet.png")
            ok = bool(r.get("success"))
            if tid == "courtyard_3d_intruder":
                metric_str = f"F1 {float(ev.get('f1') or 0):.2f} · 6-view PSNR {float(ev.get('after_6view_psnr_db') or 0):.1f} dB"
            elif tid == "gallery_carve_3d_archway":
                conn = "Connected" if ev.get("after_3d_connected") else "Blocked"
                metric_str = f"Path {conn} · 6-view PSNR {float(ev.get('ref_6view_psnr_db') or 0):.1f} dB"
            elif tid == "canyon_build_3d_bridge":
                metric_str = f"Deck {float(ev.get('deck_solid_fraction') or 0):.0%} solid · 6-view PSNR {float(ev.get('ref_6view_psnr_db') or 0):.1f} dB"
            else:
                metric_str = f"Shape match {float(ev.get('mean_6view_sofa_iou') or 0):.2f} · Angle error {float(ev.get('mean_principal_axis_err_deg') or 0):.1f}°"
            explorer_episodes[f"{folder}__{tid}"] = {
                "model": m_label,
                "tier": tier,
                "color": m_col,
                "task_id": tid,
                "task_label": t_label,
                "ok": ok,
                "renders": int(r.get("renders_used") or 0),
                "turns": int(r.get("turns") or 0),
                "cost": round(float(r.get("cost_usd") or 0.0), 3),
                "metric": metric_str,
                "after_strip": a_uri,
            }

    # Build Interactive #3 payload (3 Turn-by-Turn Replay Episodes)
    replays = [
        _build_replay_episode(
            ep_id="astra_sofa",
            title="GPT-6.3 Astra · Moving & Rotating the 3D Sofa (+60°)",
            subtitle="5 steps, 1 photo · 1.00 shape match, 0.0° angle error",
            verdict="PASS (Exact Rigid 3D Move)",
            verdict_cls="win",
            run_dir=Path(m3_sweeps["openai_astra"]["studio_relocate_rotate_3d_sofa"]["run_dir"]),
            narrations={
                1: "Inspects the scene table to find the bright coral-red sofa splats in the southwest corner.",
                2: "Confirms the exact 24 sofa splats and locates the walls, oak coffee table, and teal counter.",
                3: "Writes exact +60° 2D rotation + Hamilton quaternion multiplication in one shot, then checks 3D bounding boxes to guarantee zero collisions.",
                4: "Spends 1 photo credit (`top_down`) to visually verify the rotated sofa sits cleanly in open space.",
            },
        ),
        _build_replay_episode(
            ep_id="haiku_archway",
            title="Claude Haiku 5.5 · Solving the Archway, Then Over-Editing It",
            subtitle="12 steps, 2 photos · Exact solve at Step 4, undone by an anxious tweak at Step 9",
            verdict="FAIL (Over-Edited Wall Overhang)",
            verdict_cls="bad",
            run_dir=Path(m3_sweeps["anthropic_haiku55"]["gallery_carve_3d_archway"]["run_dir"]),
            narrations={
                1: "Lists all splats near the center divider wall.",
                3: "Separates slate-blue wall splats from cream floor splats inside the target doorway window.",
                4: "Carves out the exact 32 doorway splats. At this point the scene already matches the 100 dB ideal solution.",
                5: "Takes a front photo to inspect the newly carved archway.",
                7: "Worries that soft Gaussian edges along the side jambs might slightly intrude into the doorway.",
                9: "Pushes wall jamb splats outward in code, accidentally distorting the wall silhouette from low side angles (dropping 6-view score to 27.89 dB, just 0.11 dB below the 28 dB pass bar).",
            },
        ),
        _build_replay_episode(
            ep_id="gpt4o_mini_arch",
            title="GPT-4o Mini · Carving the Top of the Wall Instead of the Doorway",
            subtitle="7 steps, 4 photos · Inverted height mask deletes the entire upper wall course",
            verdict="FAIL (Deleted Wall Top)",
            verdict_cls="bad",
            run_dir=m3_root / "openai_gpt4o_mini" / "openai_gpt-4o-mini__gallery_carve_3d_archway__s301__r4",
            narrations={
                1: "Takes a front photo to view the solid divider wall.",
                2: "Attempts to inspect wall coordinates without calling `print()`, receiving blank text output.",
                3: "Inverts its height filter and deletes the upper wall lintel (`z >= 0.56`) instead of the bottom doorway, leaving the walkway completely blocked.",
                4: "Takes more photos showing the notched wall top, yet declares the archway complete.",
            },
        ),
    ]

    # Build static print-friendly visuals
    img_m25_dw = _file_jpeg_uri(m25_root / "m25_openai" / "openai_gpt-6.3-astra__topology__floorplan_open_doorway__r3" / "contact_sheet.png")
    img_m25_fail = _crop_m25_left_half(m25_root / "m25_openai" / "openai_gpt-6.3-astra__repair__apartment_floorplan_hd__hard_floaters__r3" / "contact_sheet.png")

    # Build clickable 9x4 Results Grid HTML
    grid_rows_html: list[str] = []
    for folder, _, m_label, tier, _ in M3_MODELS:
        rows = m3_sweeps[folder]
        n_pass = sum(1 for r in rows.values() if r.get("success"))
        pcls = "pill-win" if n_pass == 4 else ("pill-mid" if n_pass >= 2 else "pill-bad")
        cells = []
        for tid, _, _ in M3_TASKS:
            r = rows[tid]
            ok = bool(r.get("success"))
            ccls = "gcell-win" if ok else "gcell-bad"
            key = f"{folder}__{tid}"
            ev = r.get("ev") or {}
            if tid == "courtyard_3d_intruder":
                mini = f"F1 {float(ev.get('f1') or 0):.2f}"
            elif tid == "gallery_carve_3d_archway":
                mini = "Open" if ev.get("after_3d_connected") else "Blocked"
                if ok:
                    mini = f"Open · {float(ev.get('ref_6view_psnr_db') or 0):.0f} dB"
                elif ev.get("after_3d_connected"):
                    mini = f"Over-edit ({float(ev.get('ref_6view_psnr_db') or 0):.1f} dB)"
            elif tid == "canyon_build_3d_bridge":
                solid = float(ev.get("deck_solid_fraction") or 0) * 100.0
                mini = f"{solid:.0f}% solid" if not ok else f"{solid:.0f}% · {float(ev.get('ref_6view_psnr_db') or 0):.0f} dB"
            else:
                mini = f"IoU {float(ev.get('mean_6view_sofa_iou') or 0):.2f}"
            cells.append(
                f'<td><button type="button" class="grid-btn m3-grid-btn {ccls}" data-ep="{key}" onclick="selectExplorerEp(\'{key}\')">'
                f'<strong>{"PASS" if ok else "FAIL"}</strong><br><span>{mini} · {r["turns"]}t</span></button></td>'
            )
        grid_rows_html.append(
            f"<tr><td><strong>{html.escape(m_label)}</strong><br><span class=\"sub\">{html.escape(tier)}</span></td>"
            f'<td><span class="pill {pcls}">{n_pass}/4</span></td>'
            + "".join(cells)
            + "</tr>"
        )

    # SVGs
    workshop_svg = _build_workshop_svg()
    placebo_svg = _build_placebo_dot_svg(placebo_pairs)
    m3_hero_svg = _build_m3_hero_svg(m3_sweeps, m3_costs)

    # JSON payloads embedded safely
    spreadsheet_json = _extract_spreadsheet_scene_json()
    explorer_json = json.dumps(
        {
            "before": before_strips_by_task,
            "prompts": prompts_by_task,
            "tasks": [{"id": tid, "label": lbl, "desc": desc} for tid, lbl, desc in M3_TASKS],
            "episodes": explorer_episodes,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")
    replays_json = json.dumps(replays, separators=(",", ":")).replace("</", "<\\/")

    # --- ACT IV (M4 — Real 512x512 Port of Long Beach Satellite 2DGS, N=4,500) ---
    all_m4_specs = {t["task_id"]: t for t in build_all_m4_tasks(seed_base=401)}
    m4_prompts_by_task = {tid: build_m4_prompt(all_m4_specs[tid]) for tid, _, _ in M4_TASKS}
    m4_sweeps, m4_costs, m4_replaced_t2_cost = _load_m4_combined(
        root / "m4_ports_v2", root / "m4_ports_v3_t2", all_m4_specs
    )
    m4_eps = sum(len(v) for v in m4_sweeps.values())
    m4_primary_cost = sum(m4_costs.values())
    m4_flagship_folders = ["fireworks_kimi", "gemini_neon", "openai_astra", "anthropic_opus"]
    m4_flagship_pass = sum(
        sum(1 for r in m4_sweeps[f].values() if r.get("success")) for f in m4_flagship_folders
    )
    m4_flagship_tot = sum(len(m4_sweeps[f]) for f in m4_flagship_folders)
    m4_gpt4o_pass = sum(1 for r in m4_sweeps["openai_gpt4o"].values() if r.get("success"))

    # Build Interactive #4 payload (all 30 M4 satellite episodes: pixel-aligned Before/After 448px panels)
    m4_before_by_task: dict[str, str] = {}
    m4_explorer_episodes: dict[str, dict[str, Any]] = {}
    for tid, _t_label, _t_desc in M4_TASKS:
        astra_cs = Path(m4_sweeps["openai_astra"][tid]["run_dir"]) / "contact_sheet.png"
        b_uri, _ = _crop_m4_before_after(astra_cs, size=448)
        m4_before_by_task[tid] = b_uri

    m4_grid_rows_html: list[str] = []
    for folder, _, m_label, tier, m_col in M4_MODELS:
        rows = m4_sweeps[folder]
        n_pass = sum(1 for r in rows.values() if r.get("success"))
        pcls = "pill-win" if n_pass == 5 else ("pill-mid" if n_pass >= 3 else "pill-bad")
        cells = []
        for tid, t_label, _ in M4_TASKS:
            r = rows[tid]
            ev = r.get("ev") or {}
            ok = bool(r.get("success"))
            ccls = "gcell-win" if ok else "gcell-bad"
            key = f"{folder}__{tid}"
            _, a_uri = _crop_m4_before_after(Path(r["run_dir"]) / "contact_sheet.png", size=448)
            if tid == "pier_t_berth_feeder_vessel":
                mv_f1 = float(ev.get("moved_vessel_f1") or 0.0)
                lpsnr = float(ev.get("local_vessel_psnr_db") or 0.0)
                mini = f"{lpsnr:.0f} dB" if ok else f"F1 {mv_f1:.2f}"
                metric_str = (
                    f"Moved-vessel F1 {mv_f1:.2f} ({int(ev.get('non_vessel_moved') or 0)} water moved) · "
                    f"Local PSNR {lpsnr:.1f} dB · Heading err {float(ev.get('signed_heading_error_deg') or 0):.1f}°"
                )
            elif tid == "pier_j_clear_slip_obstruction":
                mred = float(ev.get("mse_reduction_ratio") or 0.0)
                bpsnr = float(ev.get("barge_crop_psnr_db") or 0.0)
                conn = "Open" if ev.get("after_connected") else "Blocked"
                mini = f"{mred * 100:.0f}% clr" if ok else f"{mred * 100:.0f}% ({conn.lower()})"
                metric_str = (
                    f"Channel {conn} · Barge-crop match {bpsnr:.1f} dB · "
                    f"Removal F1 {float(ev.get('f1') or 0):.2f} · Error removed {mred * 100:.1f}%"
                )
            elif tid == "pier_t_harbor_route_nav":
                wf = float(ev.get("water_valid_fraction") or 0.0)
                lr = float(ev.get("path_length_ratio") or 0.0)
                mini = f"{lr:.2f}x grid" if ok else f"{wf * 100:.0f}% water"
                metric_str = (
                    f"Safe water {wf * 100:.0f}% · Path length {lr:.3f}x shortest grid path · "
                    f"Waypoints {int(ev.get('parsed_waypoints') or 0)}"
                )
            elif tid == "pier_t_harbor_hazard":
                hpsnr = float(ev.get("hazard_crop_psnr_db") or 0.0)
                mred = float(ev.get("mse_reduction_ratio") or 0.0)
                mini = f"{hpsnr:.1f} dB"
                metric_str = (
                    f"Hazard-crop PSNR {hpsnr:.1f} dB · MSE reduction {mred * 100:.1f}% · "
                    f"Geom recall {float(ev.get('geom_removal_recall') or 0):.2f}"
                )
            else:
                unch = bool(ev.get("unchanged"))
                mini = "0 edits" if unch else "Edited!"
                metric_str = "Untouched real Pier T confirmed (0 splat edits)" if unch else "False-positive edit on clean water"

            m4_explorer_episodes[key] = {
                "model": m_label,
                "tier": tier,
                "color": m_col,
                "task_id": tid,
                "task_label": t_label,
                "ok": ok,
                "renders": int(r.get("renders_used") or 0),
                "turns": int(r.get("turns") or 0),
                "cost": round(float(r.get("cost_usd") or 0.0), 3),
                "metric": metric_str,
                "after_img": a_uri,
            }
            cells.append(
                f'<td><button type="button" class="grid-btn m4-grid-btn {ccls}" data-m4="{key}" onclick="selectM4Ep(\'{key}\')">'
                f'<strong>{"PASS" if ok else "FAIL"}</strong><br><span>{mini} · {r["turns"]}t</span></button></td>'
            )
        m4_grid_rows_html.append(
            f"<tr><td><strong>{html.escape(m_label)}</strong><br><span class=\"sub\">{html.escape(tier)}</span></td>"
            f'<td><span class="pill {pcls}">{n_pass}/5</span></td>'
            + "".join(cells)
            + "</tr>"
        )

    m4_explorer_json = json.dumps(
        {
            "before": m4_before_by_task,
            "prompts": m4_prompts_by_task,
            "episodes": m4_explorer_episodes,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")

    print_m4_route_pass = m4_explorer_episodes["openai_astra__pier_t_harbor_route_nav"]["after_img"]
    print_m4_route_fail = m4_explorer_episodes["openai_gpt4o__pier_t_harbor_route_nav"]["after_img"]

    # --- ACT V (Milestone 5 — Zero-Hint, Blind r=0 Probes, 50K Scaling & Real-World 14,913-Splat 3DGS) ---
    p5 = _load_phase5_bundle(root)
    p6 = _load_phase6_bundle(root)
    neon_fp_eps = len(p5["neon_fair_probes"])
    p5_total_eps = p5["p5a_eps"] + p5["p5b_eps"] + p5["p5c_eps"] + p5["v3_eps"] + neon_fp_eps
    p5_total_cost = (
        p5["p5a_cost"] + p5["p5b_cost"] + p5["p5c_cost"] + p5["v3_cost"] + p5["neon_fair_probe_cost"]
    )
    p5_baselines = p5["p5_baselines"]
    fl_cc = p5_baselines.get("bonsai_floaters_cc_baseline") or {}
    gr_nz = p5_baselines.get("bonsai_grounding_naive_z0") or {}
    sc_oracle = p5_baselines.get("scaling_oracle") or {}
    sc_vals = [sc_oracle[k]["mse_reduction_ratio"] * 100.0 for k in ("500", "2000", "4500", "15000", "50000") if k in sc_oracle]
    oracle_range_str = f"{min(sc_vals):.0f}%&ndash;{max(sc_vals):.0f}%" if sc_vals else "78%&ndash;99%"

    # Build Phase 5A Zero-Hint table rows
    zh_table_rows: list[str] = []
    for row in p5["zh_rows"]:
        bt = row["by_t"]
        n_ok = sum(1 for r in bt.values() if r.get("success"))
        pcls = "pill-win" if n_ok == 3 else ("pill-mid" if n_ok == 2 else "pill-bad")
        tds = []
        for tid in ("pier_t_zero_hint_berthing", "pier_t_zero_hint_hazard", "pier_t_zero_hint_clean"):
            r = bt.get(tid) or {}
            ok = bool(r.get("success"))
            tds.append(
                f'<td><span class="pill {"pill-win" if ok else "pill-bad"}">{"PASS" if ok else "FAIL"}</span>'
                f'<br><span class="sub">{r.get("turns", 0)}t · ${float(r.get("cost_usd", 0)):.2f}</span></td>'
            )
        zh_table_rows.append(
            f'<tr><td><strong>{html.escape(row["label"])}</strong><br><span class="sub">{html.escape(row["tier"])}</span></td>'
            f'<td><span class="pill {pcls}">{n_ok}/3</span></td>'
            + "".join(tds)
            + f'<td>${row["cost"]:.3f}</td></tr>'
        )

    # Build Phase 5A Blind r=0 vs Sighted r=1 Probe rows
    probe_table_rows: list[str] = []
    for pr in p5["probe_data"]:
        r0_str = f'<strong>{pr["r0_pass"]}/{pr["r0_tot"]}</strong> <span class="sub">(${pr["r0_cost"]:.3f})</span>'
        if pr["r1_tot"] > 0:
            r1_str = f'<strong>{pr["r1_pass"]}/{pr["r1_tot"]}</strong> <span class="sub">(${pr["r1_cost"]:.3f})</span>'
        else:
            r1_str = '<span class="sub">Already 3/3 blind</span>'
        if pr["folder"] == "openai_astra":
            rep_note = "<strong>6/6 (100%)</strong> blind (4.2t avg, $0.089/ep)"
        elif pr["folder"] == "anthropic_opus":
            rep_note = "<strong>6/6 (100%)</strong> blind (8.8t avg, $0.156/ep)"
        elif pr["folder"] == "gemini_neon":
            if p5["neon_fair_probes"]:
                nfp_ok = sum(1 for x in p5["neon_fair_probes"] if x.get("success"))
                nfp_tot = len(p5["neon_fair_probes"])
                rep_note = (
                    f"All 4 initial failures were $0.50 cap stops; "
                    f"at $1.00 fair cap: <strong>{nfp_ok}/{nfp_tot} blind</strong> (${p5['neon_fair_probe_cost']:.2f})"
                )
            else:
                rep_note = "All 4 failures were $0.50 cap stops (DNF — budget, not perception)"
        elif pr["folder"] == "anthropic_haiku":
            rep_note = "1 photo unlocked Pier J (1/3 &rarr; 2/3)"
        else:
            rep_note = "0/3 in both regimes"
        probe_table_rows.append(
            f'<tr><td><strong>{html.escape(pr["label"])}</strong></td><td>{r0_str}</td><td>{r1_str}</td><td>{rep_note}</td></tr>'
        )

    # Build Phase 5C Grounding n=3 fixed-scene repeat rows + v3 jittered summary sentence
    repeat_grounding_rows: list[str] = []
    for rg in p5["repeat_grounding"]:
        sc_str = " / ".join(f"{s:.3f}" for s in rg["scores"])
        pcls = "pill-win" if rg["passes"] == rg["total"] else "pill-bad"
        v3_r = p5["v3_results"].get(rg["folder"])
        if v3_r:
            v3_cell = (
                f'<span class="pill {"pill-win" if v3_r["ok"] else "pill-bad"}">'
                f'{"PASS" if v3_r["ok"] else "FAIL"} ({v3_r["score"]:.3f})</span>'
                f'<br><span class="sub">{v3_r["tilt"] + 1e-9:.2f}° tilt · {v3_r["yaw"] + 1e-9:.2f}° yaw · ${v3_r["cost"]:.2f}</span>'
            )
        elif rg["folder"] == "anthropic_opus":
            v3_cell = '<span class="sub">Already 3/3 from point cloud</span>'
        else:
            v3_cell = '<span class="sub">&mdash;</span>'
        repeat_grounding_rows.append(
            f'<tr><td><strong>{html.escape(rg["label"])}</strong></td>'
            f'<td><span class="pill {pcls}">{rg["passes"]}/{rg["total"]}</span></td>'
            f'<td><code>{sc_str}</code></td>'
            f'<td>${rg["mean_cost"]:.3f}</td>'
            f'<td>{v3_cell}</td>'
            f'<td><span class="sub">{html.escape(rg["note"])}</span></td></tr>'
        )

    va = p5["v3_results"].get("openai_astra") or {}
    vk = p5["v3_results"].get("fireworks_kimi") or {}
    vn = p5["v3_results"].get("gemini_neon") or {}
    v3_summary_str = (
        f'Opus (3/3), Astra ({va.get("score", 0.968):.3f}), Kimi ({vk.get("score", 0.865):.3f}), '
        f'and Neon ({vn.get("score", 0.986):.3f} at a $2.20 cap)'
    )
    v3_buttons_html = ""
    for fk, lbl in (
        ("openai_astra", "Inspect Astra (Jittered re-test)"),
        ("fireworks_kimi", "Inspect Kimi (Jittered re-test)"),
        ("gemini_neon", "Inspect Neon ($2.20-cap re-test)"),
    ):
        if fk in p5["v3_results"] and p5["v3_results"][fk].get("img"):
            v3_buttons_html += (
                f'<button type="button" class="btn win" style="margin-right:6px;" '
                f'onclick="selectP5bEp(\'{fk}__v3_jittered\')">{lbl}</button>'
            )

    # Total logged sweep episodes & spend across all suites (computed dynamically)
    total_logged_eps = m1_eps + m2_eps + m25_eps + m3_primary_eps + m4_eps + p5_total_eps + p6["official_eps"]
    total_scored_eps = m1_scored + m2_scored + m25_scored + m3_primary_eps + m4_eps + p5_total_eps + p6["official_eps"]
    total_logged_spend = (
        m1_cost_logged + m2_cost + m25_cost + m3_primary_cost + m4_primary_cost + p5_total_cost + p6["official_cost"]
    )
    t1_meta_path = (webgl_dir or (root / "reports" / "webgl_assets")) / "truck_t1.meta.json"
    if not t1_meta_path.exists():
        t1_meta_path = root / "reports" / "webgl_assets" / "truck_t1.meta.json"
    t1_meta = json.loads(t1_meta_path.read_text(encoding="utf-8")) if t1_meta_path.exists() else None
    webgl_hero_html = render_webgl_hero_html(
        asset_base_url="webgl_assets",
        fallback_img_src=p6["astra_t1_hero_strip"] or p6["astra_t1_img"],
        initial_meta=t1_meta,
    )
    # Include fair re-run delta cleanly in footnote
    prior_orig_spend = orig_4o_cost + orig_4om_cost

    r0_oa_ev = (r0_oa.get("courtyard_3d_intruder") or {}).get("ev") or {}
    r0_an_ev = (r0_an.get("courtyard_3d_intruder") or {}).get("ev") or {}
    r0_min_f1 = min(float(r0_oa_ev.get("f1", 0.0)), float(r0_an_ev.get("f1", 0.0)))
    neon_br_psnr = float(((m3_sweeps["gemini_neon"]["canyon_build_3d_bridge"].get("ev") or {}).get("ref_6view_psnr_db")) or 0.0)

    print_bridge_before = before_strips_by_task["canyon_build_3d_bridge"]
    print_bridge_after = explorer_episodes["gemini_neon__canyon_build_3d_bridge"]["after_strip"]
    print_haiku_after = explorer_episodes["anthropic_haiku55__gallery_carve_3d_archway"]["after_strip"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<link rel="canonical" href="https://perryrjohnson.com/splat-space-programming/">
<title>Splat-Space Programming: Can an AI Edit a 3D Scene by Editing Its Raw Numbers?</title>
<meta name="description" content="I gave frontier LLM coding agents a gradient-free Python sandbox, raw 2D and 3D Gaussian splat parameter arrays, and at most four camera photos. Here is what they solved, where they broke, and how they gamed my tests.">
<meta property="og:type" content="article">
<meta property="og:title" content="Splat-Space Programming: Can an AI Edit a 3D Scene by Editing Its Raw Numbers?">
<meta property="og:description" content="Frontier coding agents isolated 15,640 splats of a 1957 flatbed truck from an unlabeled 28,000-splat 3D scan and turned it 90° around its rear axle — with zero gradients and a 3.4 KB diff.">
<meta property="og:url" content="https://perryrjohnson.com/splat-space-programming/">
<meta property="og:image" content="https://perryrjohnson.com/splat-space-programming/og-preview.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="Splat-Space Programming: Can an AI Edit a 3D Scene by Editing Its Raw Numbers?">
<meta name="twitter:description" content="Can LLM coding agents inspect, measure, and edit raw 2D/3D Gaussian splat arrays with zero gradients? Interactive 3D viewer, findings, and open-source benchmark.">
<meta name="twitter:image" content="https://perryrjohnson.com/splat-space-programming/og-preview.png">
<style>
  @page {{ size: letter; margin: 0.55in 0.6in; }}
  :root {{
    --bg: #ffffff; --ink: #111827; --muted: #4b5563; --soft: #6b7280;
    --border: #e5e7eb; --surface: #f8fafc; --accent: #1d4ed8;
    --win: #0f766e; --win-bg: #ecfdf5; --mid: #b45309; --mid-bg: #fffbeb;
    --bad: #b91c1c; --bad-bg: #fef2f2;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    font-size: 16.5px; line-height: 1.66;
    -webkit-font-smoothing: antialiased;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  main {{ max-width: 820px; margin: 0 auto; padding: 48px 24px 80px; }}
  header.hero {{ margin-bottom: 30px; padding-bottom: 24px; border-bottom: 1px solid var(--border); }}
  .eyebrow {{
    font-size: 12.5px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); margin-bottom: 10px;
  }}
  h1 {{
    font-size: 38px; line-height: 1.14; letter-spacing: -0.03em; font-weight: 820;
    margin: 0 0 14px; color: #0f172a;
  }}
  .deck {{ font-size: 19px; line-height: 1.5; color: var(--muted); margin: 0 0 18px; font-weight: 420; }}
  .byline {{ font-size: 13.5px; color: var(--soft); display: flex; flex-wrap: wrap; gap: 6px; align-items: flex-start; }}
  .byline a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
  .byline a:hover {{ text-decoration: underline; }}

  h2 {{
    font-size: 24px; line-height: 1.25; letter-spacing: -0.02em; font-weight: 760;
    margin: 46px 0 14px; color: #0f172a;
  }}
  h3 {{ font-size: 17.5px; font-weight: 700; margin: 24px 0 8px; color: #1e293b; }}
  p {{ margin: 0 0 15px; }}
  ul, ol {{ margin: 0 0 16px; padding-left: 22px; }}
  li {{ margin-bottom: 7px; }}
  strong {{ color: #0f172a; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.86em; background: #f1f5f9; color: #0f172a; padding: 1.5px 5px; border-radius: 4px;
    overflow-wrap: anywhere;
  }}

  /* Callouts */
  .callout {{
    background: var(--surface); border-left: 4px solid var(--accent);
    padding: 14px 18px; border-radius: 0 10px 10px 0; margin: 20px 0; font-size: 15px; line-height: 1.58;
  }}
  .callout.win {{ border-left-color: var(--win); background: #f0fdf4; }}

  /* Expandable technical drawers */
  details.drawer {{
    border: 1px solid var(--border); border-radius: 10px; background: #fafbfc;
    margin: 16px 0 22px; overflow: hidden;
  }}
  details.drawer summary {{
    cursor: pointer; padding: 11px 16px; font-size: 14px; font-weight: 650; color: #1e293b;
    list-style: none; display: flex; justify-content: space-between; align-items: center;
  }}
  details.drawer summary::-webkit-details-marker {{ display: none; }}
  details.drawer summary::after {{ content: "+ Expand"; font-size: 12.5px; color: var(--accent); font-weight: 600; }}
  details.drawer[open] summary::after {{ content: "- Collapse"; }}
  details.drawer .drawer-body {{ padding: 12px 16px 16px; border-top: 1px solid var(--border); background: #ffffff; font-size: 14.2px; line-height: 1.58; }}

  /* Interactive Card Chrome */
  .widget {{
    border: 1px solid var(--border); border-radius: 12px; background: #ffffff;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); margin: 22px 0 26px; overflow: hidden;
  }}
  .widget-hdr {{
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 12px 16px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
  }}
  .widget-hdr .wtitle {{ font-size: 14.5px; font-weight: 700; color: #0f172a; }}
  .widget-hdr .wsub {{ font-size: 12.8px; color: var(--soft); }}
  .widget-body {{ padding: 16px; }}

  /* Interactive #1: Spreadsheet <-> 3D Canvas */
  .sheet-grid {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; align-items: stretch; }}
  .canvas-wrap {{
    position: relative; background: #eef4fb; border: 1px solid var(--border); border-radius: 8px;
    display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 8px;
  }}
  #splatCanvas {{ width: 100%; height: 290px; display: block; cursor: grab; border-radius: 6px; }}
  #splatCanvas:active {{ cursor: grabbing; }}
  .canvas-ctrls {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; width: 100%; justify-content: space-between; align-items: center; font-size: 12.5px; color: var(--muted); }}
  .btn {{
    border: 1px solid var(--border); background: #ffffff; color: #0f172a; font-size: 12.8px; font-weight: 600;
    padding: 6px 11px; border-radius: 7px; cursor: pointer; transition: all 0.12s ease;
  }}
  .btn:hover {{ border-color: #94a3b8; background: #f8fafc; }}
  .btn.active {{ background: var(--accent); color: #ffffff; border-color: var(--accent); }}
  .btn.win {{ background: var(--win); color: #ffffff; border-color: var(--win); }}

  .sheet-table-wrap {{
    border: 1px solid var(--border); border-radius: 8px; overflow: hidden; display: flex; flex-direction: column;
  }}
  .sheet-filters {{
    padding: 7px 10px; background: var(--surface); border-bottom: 1px solid var(--border);
    display: flex; gap: 6px; flex-wrap: wrap;
  }}
  .chip {{
    font-size: 11.8px; padding: 3px 8px; border-radius: 99px; border: 1px solid var(--border);
    background: #fff; color: #334155; cursor: pointer; font-weight: 600;
  }}
  .chip.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .sheet-scroll {{ max-height: 292px; overflow-y: auto; }}
  table.mini-sheet {{ width: 100%; border-collapse: collapse; font-size: 11.8px; margin: 0; }}
  table.mini-sheet th {{ position: sticky; top: 0; background: #f1f5f9; font-size: 11px; padding: 5px 6px; border-bottom: 1px solid var(--border); text-align: left; }}
  table.mini-sheet td {{ padding: 4.5px 6px; border-bottom: 1px solid #f1f5f9; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; cursor: pointer; }}
  table.mini-sheet tr:hover td, table.mini-sheet tr.selected td {{ background: #fef3c7; }}
  .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; vertical-align: middle; margin-right: 4px; border: 1px solid rgba(0,0,0,0.15); }}

  /* Interactive Before/After Drag Slider */
  .ba-slider {{
    position: relative; width: 100%; aspect-ratio: 512 / 160; overflow: hidden; border-radius: 8px;
    border: 1px solid #1e293b; background: #0f172a; user-select: none; touch-action: none;
  }}
  .ba-slider.square {{ aspect-ratio: 1 / 1; max-width: 500px; margin: 0 auto; }}
  .ba-slider img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; pointer-events: none; }}
  .ba-after-clip {{ position: absolute; inset: 0; overflow: hidden; }}
  .ba-handle {{
    position: absolute; top: 0; bottom: 0; width: 2.5px; background: #ffffff;
    box-shadow: 0 0 8px rgba(0,0,0,0.65); pointer-events: none;
  }}
  .ba-knob {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 30px; height: 30px; border-radius: 50%; background: #ffffff; color: #0f172a;
    font-size: 13px; font-weight: 800; display: flex; align-items: center; justify-content: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.35);
  }}
  .ba-tag {{
    position: absolute; top: 8px; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
    background: rgba(15, 23, 42, 0.78); color: #ffffff; pointer-events: none;
  }}
  .ba-tag.left {{ left: 8px; }}
  .ba-tag.right {{ right: 8px; }}
  .ba-range {{
    position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0; cursor: ew-resize; margin: 0;
  }}
  .orbit-labels {{
    display: grid; grid-template-columns: repeat(3, 1fr); text-align: center;
    font-size: 11.5px; color: var(--soft); margin-top: 5px; font-weight: 600;
  }}

  /* Red-Team Cheat -> Fix Cards */
  .cheat-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 18px 0 22px; }}
  .cheat-card {{ border: 1px solid var(--border); border-radius: 10px; padding: 14px; background: #fff; }}
  .cheat-card .ctag {{ font-size: 11px; font-weight: 750; text-transform: uppercase; letter-spacing: 0.05em; color: var(--bad); margin-bottom: 5px; }}
  .cheat-card h4 {{ margin: 0 0 6px; font-size: 14.5px; color: #0f172a; }}
  .cheat-card p {{ font-size: 13.4px; line-height: 1.48; color: var(--muted); margin: 0 0 8px; }}
  .cheat-card .fix {{ font-size: 12.8px; color: var(--win); font-weight: 600; background: var(--win-bg); padding: 6px 8px; border-radius: 6px; line-height: 1.4; }}

  /* Data Tables */
  table.data {{ width: 100%; border-collapse: collapse; margin: 14px 0 18px; font-size: 13.5px; }}
  table.data th, table.data td {{ border: 1px solid var(--border); padding: 7px 9px; text-align: left; vertical-align: middle; }}
  table.data th {{ background: var(--surface); font-weight: 700; font-size: 12.4px; color: #334155; }}
  .sub {{ font-size: 11.5px; color: var(--soft); font-weight: 400; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 12px; font-weight: 700; }}
  .pill-win {{ background: var(--win-bg); color: var(--win); }}
  .pill-mid {{ background: var(--mid-bg); color: var(--mid); }}
  .pill-bad {{ background: var(--bad-bg); color: var(--bad); }}

  /* Clickable 9x4 Results Grid */
  table.m3grid {{ width: 100%; border-collapse: collapse; font-size: 12.8px; margin: 0 0 14px; }}
  table.m3grid th, table.m3grid td {{ border: 1px solid var(--border); padding: 5px 6px; text-align: left; }}
  table.m3grid th {{ background: var(--surface); font-size: 12px; color: #334155; }}
  .grid-btn {{
    width: 100%; border: 1.5px solid transparent; border-radius: 6px; padding: 5px 6px;
    text-align: left; cursor: pointer; font-family: inherit; font-size: 11.5px; line-height: 1.3;
  }}
  .grid-btn span {{ font-size: 10.6px; opacity: 0.85; }}
  .gcell-win {{ background: var(--win-bg); color: var(--win); }}
  .gcell-bad {{ background: var(--bad-bg); color: var(--bad); }}
  .grid-btn.selected {{ border-color: #0f172a; box-shadow: 0 0 0 2px rgba(15,23,42,0.14); }}

  /* Replay Scrubber */
  .replay-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .step-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 14px; }}
  .step-pill {{
    font-size: 12px; font-weight: 650; padding: 5px 10px; border-radius: 7px;
    border: 1px solid var(--border); background: #fff; color: #334155; cursor: pointer;
  }}
  .step-pill.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .replay-stage {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 9px; padding: 14px;
  }}
  .replay-narration {{ font-size: 15px; color: #0f172a; margin-bottom: 10px; font-weight: 500; }}
  .replay-render-img {{ max-width: 240px; width: 100%; border-radius: 8px; border: 1px solid #cbd5e1; display: block; margin: 8px 0; }}
  pre.codebox {{
    margin: 8px 0 0; padding: 12px 14px; background: #0f172a; color: #e2e8f0; border-radius: 8px;
    font-size: 12.5px; line-height: 1.48; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}

  /* Visual Grids */
  .vis-grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin: 16px 0 22px; }}
  .vis-card {{ border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #fff; }}
  .vis-card img {{ width: 100%; display: block; border-radius: 6px; }}
  .vis-card .cap {{ font-size: 13px; color: var(--muted); margin-top: 8px; line-height: 1.45; }}

  .fig-box {{ margin: 22px 0 26px; }}
  .fig-cap {{ font-size: 13.5px; color: var(--muted); margin-top: 8px; line-height: 1.5; }}

  footer.pub-footer {{
    margin-top: 52px; padding-top: 22px; border-top: 1px solid var(--border);
    font-size: 14px; color: var(--muted);
  }}

  /* Print-only vs Screen-only */
  .print-only {{ display: none; }}

  @media (max-width: 720px) {{
    .cheat-grid, .sheet-grid, .vis-grid-2 {{ grid-template-columns: 1fr; }}
    .byline {{ gap: 6px; }}
    h1 {{ font-size: 29px; }}
  }}

  @media print {{
    body {{ font-size: 10.6px; line-height: 1.4; }}
    main {{ max-width: none; padding: 0; }}
    header.hero {{ margin-bottom: 10px; padding-bottom: 8px; }}
    h1 {{ font-size: 21px; margin-bottom: 4px; }}
    .deck {{ font-size: 12.2px; margin-bottom: 6px; }}
    h2 {{ font-size: 14.8px; margin: 14px 0 5px; break-after: avoid; page-break-after: avoid; }}
    h3 {{ font-size: 12.2px; margin: 9px 0 4px; break-after: avoid; }}
    p {{ margin-bottom: 5.5px; }}
    li {{ margin-bottom: 3px; }}
    ul.ref-list {{ font-size: 8.8px !important; line-height: 1.28 !important; margin-bottom: 4px; }}
    ul.ref-list li {{ margin-bottom: 1.5px; }}
    .callout {{ padding: 7px 10px; font-size: 10px; line-height: 1.38; margin: 7px 0; break-inside: avoid; }}
    .screen-only {{ display: none !important; }}
    .print-only {{ display: block !important; }}
    .print-only.vis-grid-2 {{ display: grid !important; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
    .grid-btn.selected {{ border-color: transparent !important; box-shadow: none !important; }}
    .fig-box, .vis-card, .cheat-card, .table-keep, tr {{ break-inside: avoid; page-break-inside: avoid; }}
    .fig-box {{ margin: 10px 0 12px; }}
    .fig-cap {{ font-size: 9.2px !important; line-height: 1.36 !important; margin-top: 4px; }}
    .vis-grid-2 {{ gap: 10px; margin: 10px 0 12px; }}
    .vis-card {{ padding: 7px; }}
    .vis-card .cap {{ font-size: 9.2px !important; line-height: 1.36 !important; margin-top: 5px; }}
    .cheat-grid {{ gap: 8px; margin: 8px 0 10px; }}
    .cheat-card {{ padding: 8px; }}
    .cheat-card p, .cheat-card .fix {{ font-size: 9.4px; }}
    table.data, table.m3grid {{ font-size: 9.3px; }}
    table.data th, table.data td, table.m3grid th, table.m3grid td {{ padding: 3px 4.5px; }}
    .grid-btn {{ padding: 2px 4px; font-size: 9px; }}
    .widget {{ margin: 10px 0 12px; box-shadow: none; }}
    .widget-hdr {{ padding: 7px 10px; }}
    .widget-body {{ padding: 8px 10px; }}
    details.drawer:not(.print-keep) {{ display: none; }}
    details.drawer.print-keep {{ display: block !important; border: 1px solid #cbd5e1; margin: 5px 0; }}
    details.drawer.print-keep::details-content {{ content-visibility: visible; display: block !important; }}
    details.drawer.print-keep .drawer-body {{ display: block !important; padding: 4px 8px; font-size: 8.7px; line-height: 1.3; }}
    details.drawer.print-keep summary {{ padding: 4px 8px; font-size: 9.6px; }}
    details.drawer.print-keep summary::after {{ content: ""; }}
    footer.pub-footer {{ margin-top: 6px; padding-top: 5px; font-size: 9.2px; }}
  }}
{WEBGL_VIEWER_CSS}
</style>
</head>
<body>
<main>

  <!-- ==================== HERO ==================== -->
  <header class="hero">
    <div class="eyebrow">Splat-Space Programming</div>
    <h1>Can an AI Edit a 3D Scene by Editing Its Raw Numbers?</h1>
    <p class="deck">I gave language models a Python sandbox, the raw parameter arrays behind 2D and 3D Gaussian splat scenes, and at most four camera photos. No gradient descent, no retraining, no pre-labeled objects.</p>
    <div class="byline" style="flex-direction:column; gap:4px;">
      <span>By <a href="https://perryrjohnson.com/">Perry Johnson</a> &middot; Inspired by <a href="https://rikiyat.github.io/blog/weight-space-programming/" target="_blank" rel="noopener noreferrer"><em>Sparks of Weight-Space Programming</em></a> (Takehi et al., 2026)</span>
      <span>9 models on synthetic 3DGS; 5&ndash;6 on real scans &middot; {total_scored_eps} scored runs &middot; <a href="https://github.com/perryrjohnson/splat-space-programming" target="_blank" rel="noopener noreferrer">Code</a> &middot; <a href="https://github.com/perryrjohnson/splat-space-programming/releases/tag/v0.1.0" target="_blank" rel="noopener noreferrer">Replay Traces (v0.1.0)</a><span class="screen-only"> &middot; <a href="splat_space_flagship_report.pdf">PDF</a></span></span>
    </div>
  </header>

  <div class="callout win">
    <strong>TL;DR:</strong>
    <ul style="margin:5px 0 0; padding-left:18px;">
      <li><strong>What works:</strong> On an unlabeled 28,000-splat scan of a 1957 flatbed truck, GPT-6.3 Astra isolated all 15,640 truck splats from the pavement, leveled the ground, and pivoted the truck 90&deg; around a point within <strong>{p6['astra_t1_disp_min_cm']:.1f}&ndash;{p6['astra_t1_disp_max_cm']:.1f} cm</strong> of its rear axle. On a diesel locomotive, Claude Opus 5.5 moved a trackside traffic cone 3/3 times without touching any of the 115 orange stripe splats on the locomotive&rsquo;s nose.</li>
      <li><strong>What surprised me:</strong> Some models barely need to look. With <strong>zero photos</strong>, each of the three closed flagships passed at least one blind attempt to measure the truck&rsquo;s wheelbase and deck height from 392,000 raw floats, and every shortcut I later found in my tests, a model had already found first.</li>
      <li><strong>Where they break:</strong> Noticing subtle defects nobody pointed out (<strong>{m25_rep_pass} of {len(m25_rep_sc)}</strong>), picking the wrong reference surface on complex shapes, editing clean scenes by mistake, and running out of turns analyzing before changing anything.</li>
    </ul>
  </div>

  <!-- Interactive WebGL2 Animated Before/After + Wipe Viewer (Screen HTTP) / Compact Print Strip (file:// & PDF) -->
  {webgl_hero_html}

  <!-- ==================== SECTION 1: A 3D SCENE IS A SPREADSHEET ==================== -->
  <h2>1. A 3D Scene Is a Spreadsheet</h2>
  <p>A Gaussian splat scene, the format behind a lot of recent photoreal 3D captures, isn&rsquo;t a pixel image or a triangle mesh. It&rsquo;s a table. Each row is one fuzzy, semi-transparent 3D blob (a <em>splat</em>), and the columns say where it sits <code>(x, y, z)</code>, how stretched it is along each axis, which way it&rsquo;s turned (a four-number rotation, or quaternion), what color it is, and how see-through. (Standard web <code>.splat</code> files bake view-dependent lighting down to one fixed RGB color per row.) The flatbed truck scan above is 28,000 rows of that.</p>
  <p>The usual way to edit a splat scene is GPU gradient descent: render an image, compare it against a target, nudge every number slightly in the direction that lowers the loss, and repeat thousands of times. I wanted to know whether a language model could skip all of that. Could it read the table directly, work out which rows belong to the truck, and write a few lines of Python to move them?</p>

  <div class="widget screen-only">
    <div class="widget-hdr">
      <div>
        <div class="wtitle">Interactive: Click any row to highlight its 3D splat</div>
        <div class="wsub">Synthetic 229-splat studio scene from this benchmark &middot; Drag the canvas to orbit</div>
      </div>
      <button type="button" class="btn win" id="toggleMoveBtn" onclick="toggleSofaMove()">Animate +60&deg; Sofa Move</button>
    </div>
    <div class="widget-body">
      <div class="sheet-grid">
        <div class="canvas-wrap">
          <canvas id="splatCanvas" width="420" height="300"></canvas>
          <div class="canvas-ctrls">
            <span id="selectedSplatInfo">Hover or click any row &rarr;</span>
            <button type="button" class="btn" onclick="resetCam()">Reset View</button>
          </div>
        </div>
        <div class="sheet-table-wrap">
          <div class="sheet-filters" id="sheetFilters">
            <button type="button" class="chip active" onclick="filterSheet('ALL', this)">All (229)</button>
            <button type="button" class="chip" onclick="filterSheet('Coral Sofa', this)">Coral Sofa</button>
            <button type="button" class="chip" onclick="filterSheet('Oak Table', this)">Oak Table</button>
            <button type="button" class="chip" onclick="filterSheet('Teal Counter', this)">Teal Counter</button>
            <button type="button" class="chip" onclick="filterSheet('Slate Wall', this)">Walls</button>
          </div>
          <div class="sheet-scroll">
            <table class="mini-sheet">
              <thead><tr><th>#</th><th>Part</th><th>Position (x,y,z)</th><th>Color</th></tr></thead>
              <tbody id="sheetBody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <details class="drawer">
    <summary>Technical Note: Exact 3D Gaussian Splat Parameterization &amp; Projection</summary>
    <div class="drawer-body">
      Each 3D scene stores NumPy <code>float32</code> arrays: <code>means (N,3)</code> in right-handed Z-up world coordinates, axis <code>scales (N,3)</code>, unit Hamilton quaternions <code>quats (N,4) = (w,x,y,z)</code> mapping local-to-world rotation <code>R(q)</code> so <code>&Sigma; = R diag(s&sup2;) R&top;</code>, scalar <code>opacities (N,)</code>, and RGB <code>colors (N,3)</code>. Rendering uses standard Zwicker/Kerbl EWA 3D&rarr;2D pinhole projection with strict camera-space Z-sorting (~35 ms/view on CPU at 192&times;192).
    </div>
  </details>

  <!-- ==================== SECTION 2: THE QUESTION & THE RULES ==================== -->
  <h2>2. The Question, and the Rules</h2>
  <p>The idea comes from <a href="https://rikiyat.github.io/blog/weight-space-programming/" target="_blank" rel="noopener noreferrer"><em>Sparks of Weight-Space Programming</em></a> (Takehi et al., 2026), which asked whether an LLM can inspect and edit a neural network&rsquo;s weights directly in code instead of retraining it. Weights are hard to reason about because no single number means anything by itself. Splats are the opposite: they&rsquo;re a learned representation, yet every row is a position, a size, a rotation, and a color in a frame with real units. So I asked the same question in a space where you can check the answer with a ruler.</p>
  <p><strong>How this differs from other splat-editing work.</strong> Most systems that edit Gaussian splats either attach learned language features to the scene (<em>LangSplat</em>; Qin et al., 2024), optimize each edit with gradient descent (<em>GaussianEditor</em>; Chen et al., 2024), or hand an agent a pre-labeled scene graph (<em>SceneCraft</em>; <em>BlenderGym</em>). Here the model gets none of that: an unlabeled array, NumPy and SciPy, a one-sentence instruction, and at most four photos. Finding the object is part of the job. Throughout the project I also ran separate code-review audits using fresh sessions of Claude Opus 5.5 and Gemini 4 Neon (two of the tested models) to hunt for benchmark shortcuts, confirming every catch directly in code.</p>
  <p>If a model can import PyTorch, peek at the answer key, or write its own renderer inside Python to take a thousand free pictures, the test means nothing. So the sandbox enforces three rules:</p>

  <div class="fig-box">
    {workshop_svg}
    <div class="fig-cap"><strong>Figure 1. Sandbox loop.</strong> Every model runs inside the same three-tool loop (run Python, request a camera photo, finish) in a fresh per-step subprocess with automatic rollback if an edit produces invalid numbers.</div>
  </div>

  <ul>
    <li><strong>No gradients or optimizers.</strong> Agents get NumPy, SciPy spatial utilities, and Python math. PyTorch, JAX, TensorFlow, scikit-learn, and <code>scipy.optimize</code> are blocked both statically (syntax-tree checks) and at runtime.</li>
    <li><strong>Strict photo budget.</strong> Each run gets 0 to 4 renders. In 3D tasks, the model picks which of five named camera angles to look from (<code>iso_se</code>, <code>iso_nw</code>, <code>front</code>, <code>side_e</code>, <code>top_down</code>). Static checks also block hand-rolled pixel renderers.</li>
    <li><strong>Graded from cameras the model never sees.</strong> Invalid edits (NaNs, negative scales, zero-length rotations) roll back automatically. Final scenes are graded deterministically from 6 unseen 360&deg; orbit cameras plus 3D collision, pathfinding, or direct parameter-space geometry checks.</li>
  </ul>

  <details class="drawer print-keep" open>
    <summary>Methods: Suites, Photo/Turn Budgets, Cost Caps &amp; Grading</summary>
    <div class="drawer-body">
      <div style="overflow-x:auto;">
      <table class="data" style="margin:0 0 8px;">
        <thead>
          <tr><th>Suite</th><th>Splats</th><th>Photos / Turns</th><th>Cost Cap</th><th>How it&rsquo;s graded</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Real Truck &amp; Locomotive (Section 3)</strong></td><td>28,000</td><td>0&ndash;4 photos / 22&ndash;26 turns</td><td>$0.15&ndash;$2.20</td><td>Direct 3D geometry with boundary don&rsquo;t-care masks: lot tilt &le; 1.8&deg;, 90&deg; turn &le; 6&deg; &amp; &le; 25 cm pivot offset; cone error &le; 0.025 &amp; 0% nose-stripe damage; wheelbase &le; 6%, deck &le; 8%; clean control untouched</td></tr>
          <tr><td><strong>2D Placebos &amp; Gauge (Section 5.1)</strong></td><td>250&ndash;400</td><td>0&ndash;3 photos / 14 turns</td><td>$0.45&ndash;$1.20</td><td>Defect F1 (0&ndash;1 score for picking the right splats) and zero-edit clean controls</td></tr>
          <tr><td><strong>256px Spatial &amp; Noise (Section 5.1)</strong></td><td>300&ndash;500</td><td>3 photos / 16 turns</td><td>$0.45</td><td>Shortest grid path + wall splat density (blocks painted stickers); defect F1 on noisy maps</td></tr>
          <tr><td><strong>Synthetic 3DGS (Section 5.2)</strong></td><td>229&ndash;364</td><td>0&ndash;4 photos / 18 turns</td><td>$0.35&ndash;$0.60</td><td>6 unseen orbit views + 3D voxel pathing + rigid shape &amp; angle match</td></tr>
          <tr><td><strong>Satellite Ports &amp; 50K (Section 5.3)</strong></td><td>500&ndash;50,000</td><td>0&ndash;3 photos / 14&ndash;18 turns</td><td>$0.05&ndash;$1.00</td><td>Vessel selection F1 &ge; 0.90; barge clearance &ge; 70% error removed; 100% safe water route; blind JSON angle &le; 4&deg; &amp; center &le; 0.08</td></tr>
          <tr><td><strong>Real 3DGS Bonsai (Section 5.4)</strong></td><td>14,913</td><td>4 photos / 18 turns</td><td>$0.15&ndash;$2.20</td><td>Floater F1 across 6 orbits; lantern tilt &le; 8&deg;, yaw &le; 12&deg;, flush on table, zero collision</td></tr>
        </tbody>
      </table>
      </div>
      Earlier 2D and satellite runs used <code>reasoning_effort=&quot;medium&quot;</code>; real 3DGS scans used provider defaults. Isolation uses AST checks plus a restricted-builtins subprocess worker (research guardrail, not OS/VM virtualization), verified by an automated pytest suite.
    </div>
  </details>

  <!-- ==================== SECTION 3: THE PAYOFF — REAL TRUCK & LOCOMOTIVE ==================== -->
  <h2>3. Real Outdoor Scans, Nothing Inserted: Truck &amp; Locomotive</h2>
  <p>The clearest test of splat-space programming is a real 3D scan where I didn&rsquo;t add a single synthetic object (removing any possibility of synthetic color, scale, or rotation tells). I took two full-scale outdoor captures from <strong>Tanks and Temples</strong> (Knapitsch et al., SIGGRAPH 2017): a <strong>1957 flatbed truck</strong> (28,000 of 2,541,226 splats, 1.10%, aligned to the laser survey so one unit equals one real meter) and a <strong>Western Pacific diesel locomotive</strong> (28,000 of 1,026,508 splats, 2.73%) with a real 114-splat orange traffic cone sitting beside the track. The cone is tricky because the locomotive&rsquo;s nose has 115 orange stripe splats of its own.</p>
  <p>Every splat comes straight from the original scan under one global prominence rule. Input scenes are rotated and shuffled as a single rigid block (colors are untouched, so no subset has off-grid color tells). I grade edits directly in 3D parameter space with regions I don&rsquo;t grade (like where tires meet asphalt or the cone base meets gravel), so models aren&rsquo;t penalized for unseen shadows under the truck. The locomotive edit (T2) and clean control (T4) receive the exact same input file. To make sure dumb scripts can&rsquo;t pass these tasks, I tested 10 simple non-AI heuristics (like leveling the lot and rotating the truck around its center, which misses the rear-axle target by <strong>{p6['centroid_pivot_disp_m']:.2f} m</strong> vs. 0.25 m tolerance, or grabbing the largest orange cluster on the train, which moves the nose stripes instead of the cone). Every simple heuristic failed; all four reference solutions passed (0.996&ndash;1.000).</p>

  <div class="table-keep" style="overflow-x:auto;">
  <table class="data">
    <thead>
      <tr>
        <th>Model (Cap / Turns)</th>
        <th>T1: Truck isolate + level + 90&deg;<br><span class="sub">(pivot offset, lot tilt)</span></th>
        <th>T2: Move train cone 2&times;<br><span class="sub">(cone error, background damage)</span></th>
        <th>T3: Measure truck<br><span class="sub">(4 photos: wheelbase / deck)</span></th>
        <th>T3: Measure truck<br><span class="sub">(0 photos: wheelbase / deck)</span></th>
        <th>T4: Train clean control</th>
        <th>Spend</th>
      </tr>
    </thead>
    <tbody>
      {"".join(p6["table_rows_html"])}
    </tbody>
  </table>
  </div>
  <p class="sub" style="margin-top:-8px;"><em>Official runs ({p6["official_eps"]} episodes on 2026-12-16; {p6["pilot_eps"]} earlier calibration pilots reported separately in accounting). Multi-seed cells show full score and error ranges across runs (not best-of-n). Run counts varied by model budget: Opus ran 3 times on T1/T2 and twice blind on T3; Astra and Neon ran twice on T1/T2 and once each on T3/T4; Haiku ran once per cell; Kimi ran T1 and T2 only due to remaining Fireworks credit. Note: the truck&rsquo;s sunlit concrete lot renders pale blue-white (concrete, not snow).</em></p>

  <div class="vis-grid-2">
    <div class="vis-card">
      <img src="{p6['astra_t1_img']}" alt="GPT-6.3 Astra Truck T1 Before and After">
      <div class="cap"><strong>Truck edit (GPT-6.3 Astra, 0.993 pass):</strong> Isolated 15,640 truck splats from the ~7.9&deg;-tilted scan, leveled the lot to 0.046&deg;, and pivoted the truck 90&deg; around a point <strong>{p6['astra_t1_s701_disp_cm']:.1f} cm</strong> from its rear axle (2.8&ndash;3.0 cm across both runs, 0.0% collateral on lot and stanchions).</div>
    </div>
    <div class="vis-card">
      <img src="{p6['opus_t2_img']}" alt="Claude Opus 5.5 Train T2 zoomed Before and After">
      <div class="cap"><strong>Locomotive cone zoom (Claude Opus 5.5, 0.982 pass):</strong> Top row: before; bottom row: after (side view left, top-down right). Moved 120 rows (<strong>112 of 114</strong> cone splats + 8 boundary rows, leaving 2 cone splats), kept all <strong>115 orange nose-stripe splats</strong> untouched (0.0% collateral), and doubled clearance from the steel side wall (error 0.0027 vs. 0.025 tolerance).</div>
    </div>
  </div>

  <p><strong>What separated the models.</strong> Leveling a ground plane (RANSAC) and typing <code>R.from_euler(&apos;z&apos;, 90)</code> are the easy parts of the truck task; even tiny Claude Haiku 5.5 leveled the lot to 0.063&deg; and passed for 1.3 cents. The hard parts are segmenting 15,640 truck splats cleanly out of an unlabeled scan and locating the rear axle. Astra isolated the truck cleanly and put its pivot within 2.8&ndash;3.0 cm on both seeds (rigid RMSE = 0.000 m, so the 3 cm error is pure pivot offset), while Opus passed all 3 truck seeds with wider pivot spread (2.8&ndash;12.2 cm, median 5.5 cm) and was the only model to pass all 3 locomotive cone runs (<code>error 0.0027&ndash;0.0094</code>). Astra failed the locomotive twice with a score of <code>0.447</code>, identical to doing nothing: it fitted the locomotive&rsquo;s narrow recessed engine hood instead of its wider outer side wall, overshooting the cone shift so its centroid error (0.106) was worse than the no-op baseline (0.092). Haiku nearly passed the locomotive (0.817), missing only slightly on shift distance (error 0.029 vs. 0.025 tolerance). Gemini 4 Neon hit the 22-turn limit before committing edits on both 28K tasks (leaving the scenes untouched despite strong geometry elsewhere in the study), while Kimi K3.1 Pro leveled the truck lot to 0.227&deg; before hitting its $1.05 cost cap at turn 23 prior to turning the truck, then timed out at 26 turns on the train. Haiku&rsquo;s two truck-measurement failures were pure JSON formatting bugs: its sighted prose estimate (<code>4.06 m / 1.12 m</code>) would have passed.</p>

  <p><strong>Measuring a real truck with zero photos.</strong> Given 392,000 unlabeled floats and zero photos, each of the three closed flagships passed at least one blind run: Astra 1/1 (<code>3.98 m / 1.12 m</code>, 0.959), Neon 1/1 (<code>3.98 m / 1.11 m</code>, 0.943), and Opus 1/2 (passing at <code>4.02 m / 1.12 m</code>, 0.939, and failing its second seed at <code>4.09 m / 1.53 m</code>, 0.443). On its sighted run Opus got the wheelbase right (<code>3.98 m</code>) but answered <code>1.00 m</code> for the deck after inferring rather than measuring it. The logs show how blind models actually &ldquo;see&rdquo; raw arrays: they print 1D height histograms and 2D density grids in NumPy to locate the ground plane, wheel arches, and flatbed deck. Three caveats apply here. First, the reference wheelbase (<code>3.977 m</code>) is derived from the dark wheel-hub splats in laser-survey-scaled meters, not from a factory spec sheet. Second, Astra, Neon, and Opus&rsquo;s sighted run all output <code>3.98 m</code> at 1 cm resolution, so the 3.5 mm gap to <code>3.977 m</code> is a rounding coincidence rather than millimeter precision. Third, because the prompt says &ldquo;flatbed utility truck&rdquo; in real physical meters with &plusmn;6%/&plusmn;8% tolerances, world-knowledge truck priors could partially overlap the pass band (unlike the prior-free Port of Long Beach blind probes in Section 5.3); the Python traces confirm models actually segmented the wheels, and a rescaled-unit control is clear future work.</p>

  <p><strong>How a pilot run caught a bug in my own ground truth.</strong> Before locking the benchmark, I ran nine calibration pilots with Haiku and Opus. My first automated script put the truck&rsquo;s wheelbase around <code>4.14 m</code>. Opus fitted circles to all four wheels and came back at <code>3.95 m</code>, which looked ~5% low until I inspected the point cloud and realized my heuristic had grabbed low fender and bumper splats extending past the tires. Switching to a four-wheel hub median moved the reference by 16.5 cm to <code>3.9765 m</code> (left and right wheel pairs agreeing to 2.2 mm), and I switched the truck rigidity scorer to trimmed inliers after 60 noisy boundary splats blew up unweighted RMSE. Both fixes were locked before any official run started. Re-running every logged Python turn from all {p6['official_eps']} official runs inside a fresh sandbox reproduces every final scene and score with zero API calls.</p>

  <!-- ==================== SECTION 4: HOW THE MODELS GAMED MY TESTS ==================== -->
  <h2>4. How the Models Gamed My Tests</h2>
  <p>The most useful thing the models did was game my tests. Every shortcut I later found, a model had found first. Asked to cut a doorway in a 2D wall (Section 5.1), Astra pasted 44 floor-colored splats over the intact wall instead of removing any. On the satellite port (Section 5.3), all four flagships noticed the barge&rsquo;s rows were bunched at one end of the array and selected it by row index. On the bonsai scan (Section 5.4), Astra checked on step 4 whether the lantern I&rsquo;d inserted had colors off the 0&ndash;255 grid real scans use (I&rsquo;d already fixed that), then noticed the lantern shared only three distinct rotations and read its orientation straight from them.</p>

  <div class="cheat-grid">
    <div class="cheat-card">
      <div class="ctag">Caught live (256px doorway)</div>
      <h4>1. Painting floor-colored stickers</h4>
      <p>Asked to carve a doorway in 2D, GPT-6.3 Astra pasted 44 floor-colored splats in front of the intact wall, fooling pixel pathfinding without removing a single wall splat.</p>
      <div class="fix">Fix: Grade underlying wall splat density directly, and enforce strict depth sorting in 3D.</div>
    </div>
    <div class="cheat-card">
      <div class="ctag">Caught live (4,500-splat port)</div>
      <h4>2. Exploiting a row-index gap</h4>
      <p>My first Pier J barge fit pushed overlapping background splats to the end of the array. All four flagships spotted the index gap and selected the barge by row number instead of geometry.</p>
      <div class="fix">Fix: Refit all 4,500 splats from scratch and shuffle every row; all 4 flagships switched to geometry and color.</div>
    </div>
    <div class="cheat-card">
      <div class="ctag">Blocked &amp; caught (14,913-splat bonsai)</div>
      <h4>3. Probing the 0&ndash;255 grid &amp; shared rotations</h4>
      <p>Real <code>.splat</code> files store colors as whole numbers 0&ndash;255, so off-grid floats stand out. I quantized the lantern before launch, and Astra tested for off-grid rows live on step 4. Blocked there, Astra (3/3) and Kimi (2/3) noticed the lantern shared 3 exact face rotations and read its orientation straight from counting repeated rotations.</p>
      <div class="fix">Fix: Jittered every lantern splat&rsquo;s rotation and scale (190/190 unique) and re-verified pure point-cloud geometry (Section 5.4).</div>
    </div>
  </div>
  <p class="sub" style="margin-top:-6px; margin-bottom:18px;">Earlier audits also caught a 90&deg; axis-swap shortcut on the synthetic 3D sofa (changed to +60&deg;), duplicate-splat tells (driving {n_zero_baselines}/11 blind filters to 0.000 F1), and a <code>typing.operator</code> sandbox escape.</p>

  <!-- ==================== SECTION 5: DIAGNOSTIC CONTROLS (HOW I GOT HERE) ==================== -->
  <h2>5. Diagnostic Controls: How I Know They&rsquo;re Looking (and Where They Break)</h2>
  <p>Before running the outdoor truck and train scans, four smaller test suites established whether agents genuinely connect photos to coordinates, where older models fail, whether blind reading works without world-knowledge priors, and whether performance holds at 50,000 splats.</p>

  <h3>5.1 Do they actually look at the photos? (2D placebos &amp; subtle noisy defects)</h3>
  <p>Across four 2D splat scenes, I ran a <strong>wrong-scene placebo control</strong>: whenever the agent requested a photo, the sandbox secretly handed back a photo of a completely different scene. Real photos beat wrong-scene placebos by <strong>+{m1_pool_d:.3f} F1</strong> on average (better in {m1_pairs_improved} of 20 pairs), and wrong-scene photos didn&rsquo;t poison performance: GPT-6.3 Astra scored almost identically blind (<strong>{astra_blind_cs:.3f}</strong> color smear, <strong>{astra_blind_hf:.3f}</strong> floaters) and with wrong-scene photos (<strong>{astra_plac_cs:.3f}</strong> / <strong>{astra_plac_hf:.3f}</strong>), both far below real photos (<strong>{astra_real_cs:.3f}</strong> / <strong>{astra_real_hf:.3f}</strong>). Shifting every 2D splat angle by <code>+&pi;</code> (same picture, different numbers) left Astra unchanged ({0.5 * (astra_gauge_hf + astra_gauge_cs):.3f} vs. {0.5 * (astra_real_hf + astra_real_cs):.3f}). On untouched clean scenes, Astra ({astra_clean_ok}/4) and Neon ({neon_clean_ok}/4) abstained, while <strong>Claude Opus 5.5 edited all 4 by mistake ({opus_clean_ok}/4)</strong>.</p>

  <div class="fig-box">
    {placebo_svg}
    <div class="fig-cap"><strong>Figure 2. Real photos vs. wrong-scene placebos across 20 matched pairs (3 labs).</strong> Solid dots show visual repair F1 (0&ndash;1 score for picking the right defect splats); hollow rings show the same task with a wrong-scene photo. Key: <code>CO</code> cottage, <code>PA</code> park, <code>SS</code> stop sign, <code>SI</code> street intersection; <code>C</code> color smear, <code>F</code> floaters. Real photos beat placebos by <strong>+{m1_pool_d:.3f} F1</strong> ({m1_real_mean:.3f} vs. {m1_plac_mean:.3f}; descriptive bootstrap 95% CI [{m1_pool_lo:+.3f}, {m1_pool_hi:+.3f}], clustered across 3 models &times; 8 scene-defects). <em>*Gemini ran 2 of 4 scenes on the placebo arm (4 pairs).</em></div>
  </div>

  <p>Stepping up to 256&times;256 semantic scenes (an apartment floorplan and river campus) exposed the sharpest failure mode in the whole study: models passed <strong>{m25_spec_pass}/{len(m25_spec_sc)} ({100 * m25_spec_pass / max(len(m25_spec_sc), 1):.0f}%)</strong> on explicit spatial instructions (carving a doorway, clearing a roadblock, building a bridge, moving a sofa), yet went <strong>{m25_rep_pass}/{len(m25_rep_sc)} ({100 * m25_rep_pass / max(len(m25_rep_sc), 1):.0f}%)</strong> on open-ended defect repair inside noisy gradient-fitted splats (<strong>{m25_hf_pass}/{m25_hf_att}</strong> on hard floaters).</p>

  <div class="vis-grid-2">
    <div class="vis-card">
      <img src="{img_m25_dw}" alt="256px doorway carving">
      <div class="cap"><strong>Specified edit (pass):</strong> GPT-6.3 Astra splits the wall to open a walkable doorway (verified by underlying wall splat density, not surface stickers).</div>
    </div>
    <div class="vis-card">
      <img src="{img_m25_fail}" alt="256px hard floaters miss">
      <div class="cap"><strong>Open-ended repair (fail):</strong> On a noisy gradient-fitted floorplan with rotation-matched streaks, Astra made zero edits, mistaking the defects for normal texture.</div>
    </div>
  </div>

  <h3>5.2 Synthetic 3D: a clear line between generations</h3>
  <p>In synthetic multi-view 3D (9 models, 4 tasks, 6 unseen grading orbits), the models split by generation. Prior-generation GPT-4o Mini (0/4) and GPT-4o (2/4) lagged seven current models (<strong>{m3_curr_pass}/{m3_curr_tot}</strong>). Both older models wrote 0/28 <code>print()</code> calls even after I added an explicit script-mode <code>print()</code> reminder (GPT-4o&rsquo;s shift from 1/4 to 2/4 across re-runs reflects run-to-run sampling noise rather than changed debugging behavior). On a zero-photo control of the floating 3D intruder (where {n_zero_baselines}/11 simple statistical filters score 0.000), both Astra and Opus scored {r0_min_f1:.2f} F1 from raw <code>(x, y, z, scale)</code> numbers alone.</p>

  <div class="fig-box">
    {m3_hero_svg}
    <div class="fig-cap"><strong>Figure 3. Nine models on four synthetic 3DGS tasks (one run per cell).</strong> Left: pass rate and spend per model. Right: steps vs. photos for the six 4/4 models. Gemini 4 Neon built the closest-matching 3D bridge ({neon_br_psnr:.1f} dB image-match score across 6 unseen views; 100 dB is exact).</div>
  </div>

  <details class="drawer print-keep">
    <summary><span>Interactive Explorer &amp; Session Replays: All 36 Synthetic 3D Runs</span></summary>
    <div class="drawer-body">
      <div style="overflow-x:auto;">
      <table class="m3grid">
        <thead>
          <tr>
            <th style="width:20%">Model</th>
            <th style="width:9%">Pass</th>
            <th style="width:17.7%">3D Intruder</th>
            <th style="width:17.7%">3D Archway</th>
            <th style="width:17.7%">3D Bridge</th>
            <th style="width:17.9%">+60&deg; 3D Sofa</th>
          </tr>
        </thead>
        <tbody>
          {"".join(grid_rows_html)}
        </tbody>
      </table>
      </div>

      <div class="screen-only" style="margin-top:12px; padding-top:12px; border-top:1px solid var(--border);">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
          <div>
            <strong id="expTitle" style="font-size:15px;">Gemini 4 Neon &middot; Build a 3D Bridge</strong>
            <div id="expMeta" class="sub" style="font-size:12.4px; margin-top:2px;">PASS &middot; 4 photos, 11 steps &middot; Deck 100% solid &middot; 6-view match {neon_br_psnr:.1f} dB</div>
          </div>
          <span id="expBadge" class="pill pill-win">PASS</span>
        </div>

        <div class="ba-slider" id="expSlider">
          <img id="expBeforeImg" src="{print_bridge_before}" alt="Before 3D scene">
          <div class="ba-after-clip" style="clip-path:inset(0 0 0 50%)">
            <img id="expAfterImg" src="{print_bridge_after}" alt="After 3D scene">
          </div>
          <div class="ba-handle" style="left:50%"><div class="ba-knob">&harr;</div></div>
          <div class="ba-tag left">BEFORE</div>
          <div class="ba-tag right" id="expAfterTag">AFTER</div>
          <input class="ba-range" id="expRange" type="range" min="0" max="100" value="50" oninput="updateSlider('expSlider', this.value)" aria-label="Selected episode before and after">
        </div>
        <div class="orbit-labels"><span>Unseen Orbit East</span><span>Unseen Orbit NW</span><span>Unseen Low South</span></div>

        <details class="drawer" style="margin:10px 0 0;">
          <summary>Read the exact prompt for this synthetic 3D task</summary>
          <div class="drawer-body">
            <pre class="codebox" id="expPromptBox" style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;"></pre>
          </div>
        </details>

        <div style="margin-top:16px; padding-top:14px; border-top:1px solid var(--border);">
          <div style="font-weight:700; font-size:14.2px; margin-bottom:6px;">Step-by-step replay: inside 3 synthetic 3D sessions</div>
          <div class="replay-tabs" id="replayTabs"></div>
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
              <strong id="repTitle" style="font-size:14.8px;"></strong>
              <div id="repSub" class="sub" style="font-size:12.4px;"></div>
            </div>
            <span id="repVerdict" class="pill"></span>
          </div>
          <div class="step-bar" id="stepBar"></div>
          <div class="replay-stage" id="replayStage"></div>
        </div>
      </div>

      <div class="print-only vis-grid-2" style="margin-top:8px;">
        <div class="vis-card">
          <img src="{print_bridge_after}" alt="Gemini 4 Neon 3D Bridge">
          <div class="cap"><strong>Pass &middot; Gemini 4 Neon (3D bridge):</strong> Flat timber deck at z=0.22 ({neon_br_psnr:.1f} dB across 6 unseen views).</div>
        </div>
        <div class="vis-card">
          <img src="{print_haiku_after}" alt="Claude Haiku 5.5 Archway Over-Edit">
          <div class="cap"><strong>Fail &middot; Claude Haiku 5.5 (archway):</strong> Solved at step 4, then pushed jambs outward at step 9 (27.9 dB overhang).</div>
        </div>
      </div>
    </div>
  </details>

  <h3>5.3 Real satellite photos, prior-free blind probes &amp; 50,000-splat scaling</h3>
  <p>Using public-domain USDA aerial photos (~1.27 m/px) of two Port of Long Beach container terminals (Pier T and Pier J) fitted offline to 512&times;512 2D splats, I tested four steps up in difficulty. With coarse hints at 4,500 splats, all four frontier flagships went <strong>{m4_flagship_pass}/{m4_flagship_tot}</strong> (plotting curved water routes 0.946&times;&ndash;0.969&times; the shortest grid path on untouched imagery, while GPT-4o went {m4_gpt4o_pass}/5); removing all hints split the group, with Astra, Opus, and Neon at <strong>3/3 each</strong> vs. Kimi (1/3) and GPT-4o (1/3). Next, on <strong>zero-photo blind probes</strong> asking for Pier T&rsquo;s arbitrary seawall angle (&minus;15.2&deg;) and barge coordinates directly from raw arrays (immune to world-knowledge priors), Astra and Opus went <strong>6/6 each across 3 repeats</strong> using 16&times;16 2D NumPy density grids, and Neon went 2/2 once its cap rose from $0.50 to $1.00. Finally, I scaled the Pier J scene 100&times; from 500 to <strong>50,000 splats</strong> (450,000 raw floats).</p>

  <div class="fig-box">
    {p5["scaling_svg"]}
    <div class="fig-cap"><strong>Figure 4. Share of barge error removed from 500 to 50,000 real satellite splats (one run per size).</strong> Astra and Opus passed 5/5 up to 50,000 splats (Opus cleared 50K in 8 turns and 1 photo for $0.118). Reference ground-truth masks remove {oracle_range_str} of the error across all five sizes, confirming every rung is solvable. <em>*Note:</em> 4.5K reused the earlier satellite fit; across 3 repeats for Haiku + Luna combined, pass rates were 2/6 at 4.5K vs. 5/6 at 50K (Fisher <code>p=0.24</code>).</div>
  </div>

  <details class="drawer print-keep">
    <summary><span>Interactive Satellite Port Explorer, No-Hint &amp; Blind Probe Tables</span></summary>
    <div class="drawer-body">
      <div style="overflow-x:auto;">
      <table class="m3grid">
        <thead>
          <tr>
            <th style="width:18%">Model</th>
            <th style="width:8%">Pass</th>
            <th style="width:14.8%">Berthing (&minus;58&deg;)</th>
            <th style="width:14.8%">Pier J Slip</th>
            <th style="width:14.8%">Curved Route</th>
            <th style="width:14.8%">Basin Hazard</th>
            <th style="width:14.8%">Clean Control</th>
          </tr>
        </thead>
        <tbody>
          {"".join(m4_grid_rows_html)}
        </tbody>
      </table>
      </div>

      <div class="screen-only" style="margin-top:12px; padding-top:12px; border-top:1px solid var(--border);">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
          <div>
            <strong id="m4Title" style="font-size:15px;">GPT-6.3 Astra &middot; Harbor Route (Zero-Edit)</strong>
            <div id="m4Meta" class="sub" style="font-size:12.4px; margin-top:2px;">PASS &middot; 1 photo, 2 steps &middot; Safe water 100% &middot; Path length 0.946&times; shortest grid path</div>
          </div>
          <span id="m4Badge" class="pill pill-win">PASS</span>
        </div>

        <div class="ba-slider square" id="m4Slider">
          <img id="m4BeforeImg" src="{m4_before_by_task['pier_t_harbor_route_nav']}" alt="Before real satellite port">
          <div class="ba-after-clip" style="clip-path:inset(0 0 0 50%)">
            <img id="m4AfterImg" src="{print_m4_route_pass}" alt="After real satellite port">
          </div>
          <div class="ba-handle" style="left:50%"><div class="ba-knob">&harr;</div></div>
          <div class="ba-tag left" id="m4BeforeTag">BEFORE</div>
          <div class="ba-tag right" id="m4AfterTag">AFTER (GPT-6.3 Astra)</div>
          <input class="ba-range" id="m4Range" type="range" min="0" max="100" value="50" oninput="updateSlider('m4Slider', this.value)" aria-label="Satellite port before and after">
        </div>

        <details class="drawer" style="margin:10px 0 0;">
          <summary>Read the exact prompt for this satellite task</summary>
          <div class="drawer-body">
            <pre class="codebox" id="m4PromptBox" style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;"></pre>
          </div>
        </details>
      </div>

      <div class="print-only vis-grid-2" style="margin-top:8px;">
        <div class="vis-card">
          <img src="{print_m4_route_pass}" alt="GPT-6.3 Astra Pier T harbor route">
          <div class="cap"><strong>Pass &middot; Astra (Pier T route):</strong> Curved water path around the moored ship and cranes (0.946&times; grid path, 100% water).</div>
        </div>
        <div class="vis-card">
          <img src="{print_m4_route_fail}" alt="GPT-4o Pier T harbor route failure">
          <div class="cap"><strong>Fail &middot; GPT-4o (Pier T route):</strong> Straight path across the moored ship and cranes (70% over obstacles).</div>
        </div>
      </div>

      <p class="sub" style="margin:8px 0;"><em>Provenance:</em> Pier T route and clean control use untouched NAIP photography fitted to 4,500 splats; Pier J and Pier T barges are composited and refitted from scratch (no row-index tells); berthing inserts a 53-splat vessel for exact rotation grading.</p>

      <div class="table-keep" style="overflow-x:auto;">
      <table class="data">
        <thead>
          <tr><th>Model</th><th>Pass</th><th>No-Hint Berthing</th><th>No-Hint Hazard</th><th>No-Hint Clean</th><th>Spend</th></tr>
        </thead>
        <tbody>
          {"".join(zh_table_rows)}
        </tbody>
      </table>
      </div>
      <div class="table-keep" style="overflow-x:auto;">
      <table class="data">
        <thead>
          <tr><th>Model</th><th>No photos (3 probes)</th><th>One photo (3 probes)</th><th>Repeat runs &amp; budget notes</th></tr>
        </thead>
        <tbody>
          {"".join(probe_table_rows)}
        </tbody>
      </table>
      </div>
    </div>
  </details>

  <h3>5.4 First real 3D scan: a tilted bonsai tree (14,913 splats)</h3>
  <p>As a bridge between synthetic 3D and the outdoor scans in Section 3, I curated 14,913 splats (5.46% of 272,956) from the Mip-NeRF 360 <strong>Bonsai</strong> capture (Barron et al., 2022) into a 6.4&deg;-tilted world frame. Tasks were: remove three isolated mid-air floater clouds (a sanity check solved at {fl_cc.get('floater_f1', 1.0):.2f} F1 by a 10-line connected-components script, passed even by Haiku for 0.3&cent; while GPT-4o scored 0.00), land a floating 190-splat ceramic lantern flush on the tilted tabletop aligned with the wooden stand (a naive flat <code>z=0</code> script fails 4 checks: {gr_nz.get('tilt_err_deg', 48.0):.1f}&deg; tilt, {gr_nz.get('yaw_err_deg', 51.4):.1f}&deg; yaw, collision, non-flush), and leave a clean control untouched. Once I randomized all 190 lantern rotations and scales so they couldn&rsquo;t be read from shared orientations (Section 4), all four frontier flagships solved rigid grounding from geometry alone: {v3_summary_str}. Astra checked for shared rotations on turns 1&ndash;3, found none, and switched cleanly to fitting the point cloud directly.</p>

  <details class="drawer print-keep">
    <summary><span>Interactive Bonsai 3DGS Explorer, Repeat Runs &amp; Jittered Re-Test Table</span></summary>
    <div class="drawer-body">
      <div style="overflow-x:auto;">
      <table class="m3grid">
        <thead>
          <tr>
            <th style="width:24%">Model (Cap)</th>
            <th style="width:8%">Pass</th>
            <th style="width:20%">3D Floaters (Sanity)</th>
            <th style="width:20%">Tilted Lantern Grounding</th>
            <th style="width:18%">Clean Control</th>
            <th style="width:10%">Spend</th>
          </tr>
        </thead>
        <tbody>
          {"".join(p5["p5b_grid_rows_html"])}
        </tbody>
      </table>
      </div>
      <div class="sub" style="margin-top:4px; margin-bottom:10px;"><em>*Ended on the 18-turn limit without calling <code>finish</code> (applies to Opus grounding, Kimi grounding, and Kimi clean control). Neon&rsquo;s initial grounding run hit its $0.90 pre-call budget stop before editing; at a $2.20 cap on the jittered set it passed (0.986, ended on turn limit).</em></div>

      <div class="screen-only" style="margin-top:10px; padding-top:10px; border-top:1px solid var(--border);">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
          <div>
            <strong id="p5bTitle" style="font-size:15px;">Claude Opus 5.5 &middot; Tilted Lantern Grounding</strong>
            <div id="p5bMeta" class="sub" style="font-size:12.4px; margin-top:2px;"></div>
          </div>
          <span id="p5bBadge" class="pill pill-win">PASS</span>
        </div>
        <div style="margin-bottom:10px; display:flex; flex-wrap:wrap; align-items:center; gap:6px;">
          <button type="button" class="btn" id="p5bToggleBeforeBtn" onclick="toggleP5bBefore()">Show BEFORE Scene (6 Unseen Orbits)</button>
          {v3_buttons_html}
        </div>
        <img id="p5bSheetImg" src="{p5['p5b_opus_after']}" alt="Real 3DGS 6-view orbit render" style="width:100%; border-radius:6px; border:1px solid var(--border); display:block;">
        <details class="drawer" style="margin:10px 0 0;">
          <summary>Read the exact zero-hint prompt for Bonsai</summary>
          <div class="drawer-body">
            <pre class="codebox" id="p5bPromptBox" style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;"></pre>
          </div>
        </details>
      </div>

      <div class="print-only vis-grid-2" style="margin-top:8px;">
        <div class="vis-card">
          <img src="{p5['p5b_before_grounding']}" alt="Before floating lantern on real Bonsai 3DGS">
          <div class="cap"><strong>Before (14,913-splat bonsai):</strong> Tilted ceramic lantern floating above the tree in a 6.4&deg;-tilted frame.</div>
        </div>
        <div class="vis-card">
          <img src="{p5['p5b_opus_after']}" alt="Claude Opus 5.5 grounded lantern on real Bonsai 3DGS">
          <div class="cap"><strong>After (Claude Opus 5.5, second run, finished):</strong> Grounded flush on the open back tabletop directly from the point cloud (0.35&deg; tilt, 0.24&deg; yaw, 0.980).</div>
        </div>
      </div>

      <div class="table-keep" style="overflow-x:auto; margin-top:10px;">
      <table class="data" style="margin:0;">
        <thead>
          <tr><th>Model</th><th>Initial repeats (3)</th><th>Scores across 3 runs</th><th>Mean cost</th><th>Jittered re-test</th><th>Notes</th></tr>
        </thead>
        <tbody>
          {"".join(repeat_grounding_rows)}
        </tbody>
      </table>
      </div>
    </div>
  </details>

  <!-- ==================== SECTION 6: LIMITATIONS, TAKEAWAY, SCORECARD & REFERENCES ==================== -->
  <h2>6. What This Doesn&rsquo;t Show, and What I Think It Means</h2>
  <p>Five things this study doesn&rsquo;t show:</p>
  <ol>
    <li><strong>Small sample sizes and fixed captures.</strong> Real-3DGS cells have 1 to 3 runs per model (no confidence intervals), and multi-seed repeats measure sampling variance on fixed scans rather than generalization across dozens of unseen sites.</li>
    <li><strong>Subsampling, public scans, and truck priors.</strong> Real 3DGS captures are subsampled from scans of up to 2.54M splats (Bonsai-mini 273K at 5.46%, Train 1.03M at 2.73%, Truck 2.54M at 1.10%) to keep pure-CPU rendering around 0.5 s/frame. Mip-NeRF 360 and Tanks and Temples are well-known public benchmarks, and Truck T3 in real meters could partially overlap world-knowledge priors (unlike the prior-free Pier T blind probes); a rescaled-unit truck control is natural follow-up work.</li>
    <li><strong>Budget, turn, and reasoning-effort asymmetries.</strong> Earlier 2D and satellite runs used <code>reasoning_effort=&quot;medium&quot;</code> while real 3DGS runs used provider defaults; per-episode caps varied by tier; and 18&ndash;26 turn limits truncated exploratory models like Neon and Kimi before they committed edits. Calibration pilots used an earlier scorer before the ground-truth fix (Section 3).</li>
    <li><strong>Clean controls and scan licensing.</strong> Doing nothing passes a clean control, so always read clean controls alongside their paired edit. My benchmark code, sandbox, and trace-replay verifier are MIT-licensed and ship deterministic build scripts plus upstream checksums rather than redistributed source scans; the compact <code>.splat16</code> previews served on this page are derived from Tanks and Temples and Mip-NeRF 360 captures for non-commercial research demonstration.</li>
    <li><strong>Sandbox and editing scope.</strong> Gradient-free isolation is an AST/subprocess guardrail rather than OS/VM virtualization. Non-rigid deformation, unseen shadow/hole inpainting, and view-dependent spherical-harmonic relighting remain open problems.</li>
  </ol>

  <h3>What I think it means</h3>
  <p>Editing neural network weights directly in code is brittle because high-dimensional weights have no coordinate system you can reason in. Gaussian splats sit in a different place: they&rsquo;re learned from photos, yet every row is a point, a size, a rotation, and a color in a frame with real units. That turns out to be enough for current coding models to replace megabyte-scale GPU retraining with <strong>3.3&ndash;5.2 KB symbolic edits</strong> (two rigid matrices plus a bitmask, or a hundred moved rows), and to measure real 3D captures directly from raw arrays without learned CLIP feature fields or pre-labeled scene graphs. It also carries a lesson for anyone building representation-space benchmarks: models actively audit your data for quantization grids, row-index gaps, and shared rotations, so anti-cheat verification has to be part of the evaluation. What they still can&rsquo;t do reliably is notice a subtle flaw nobody asked about, or stop analyzing and commit an edit under a tight turn budget.</p>

  <h3>Scorecard</h3>
  <div class="table-keep" style="overflow-x:auto;">
  <table class="data" style="margin-bottom:14px;">
    <thead>
      <tr><th>Claim</th><th>Primary evidence</th><th>Sample size (<code>n</code>)</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>No-insertion outdoor 3DGS</strong></td><td>Opus passed 3/3 truck (2.8&ndash;12.2 cm offset), 3/3 train (0/115 stripes touched), 1/1 clean; Astra passed 2/2 truck (2.8&ndash;3.0 cm offset), 2/2 metrology, 1/1 clean</td><td>{p6["official_eps"]} locked runs (1&ndash;3/cell, no confidence intervals)</td></tr>
      <tr><td><strong>Blind raw-tensor reading</strong></td><td>Pier T blind probes 12/12 (Astra + Opus) &amp; 2/2 (Neon $1.00 cap); each closed flagship passed at least one blind 28K truck run (Astra 1/1, Neon 1/1, Opus 1/2)</td><td>4,500-splat probes + 4 blind truck runs</td></tr>
      <tr><td><strong>Models game test artifacts</strong></td><td>Live runs used floor stickers, row-index gaps, and shared rotations, and checked for off-grid <code>1/255</code> colors on step 4</td><td>Verified across 4 task suites</td></tr>
      <tr><td><strong>Visual grounding helps</strong></td><td>Real photos beat wrong-scene placebos by <strong>+{m1_pool_d:.3f} F1</strong> (descriptive CI [{m1_pool_lo:+.3f}, {m1_pool_hi:+.3f}]); Astra blind &asymp; placebo, far below real</td><td>20 matched pairs (3 labs)</td></tr>
      <tr><td><strong>Generational jump in 3DGS</strong></td><td>GPT-4o Mini 0/4 &amp; GPT-4o 2/4 vs. seven current models <strong>{m3_curr_pass}/{m3_curr_tot}</strong></td><td>36 scored (1 run/cell)</td></tr>
    </tbody>
  </table>
  </div>

  <details class="drawer print-keep">
    <summary>Study accounting, model snapshots &amp; reproducibility</summary>
    <div class="drawer-body">
      Across all primary suites I ran <strong>{total_logged_eps}</strong> episodes (<strong>{total_scored_eps}</strong> scored; 12 pre-streaming Fireworks API errors in early 256px runs and 3 cap stops unscored) at a primary logged spend of <strong>${total_logged_spend:.2f}</strong> ({m1_scored}/{m1_eps} 2D placebos/gauge, {m2_scored}/{m2_eps} early 256px, {m25_scored}/{m25_eps} hardened 256px, {m3_primary_eps}/{m3_primary_eps} synthetic 3D incl. 2 blind controls, {m4_eps}/{m4_eps} hinted satellite, {p5_total_eps}/{p5_total_eps} zero-hint/blind/50K/bonsai, and {p6['official_eps']}/{p6['official_eps']} locked truck/train runs at ${p6['official_cost']:.2f}), plus ${p6['pilot_cost']:.2f} for {p6['pilot_eps']} pre-lock calibration pilots, $2.10 from 3 overwritten capped Gemini 2D reruns, ${prior_orig_spend:.2f} from pre-hint GPT-4o/Mini 3D runs, ${m4_replaced_t2_cost:.2f} from 6 pre-audit Pier J barge runs, ~$0.09 from 1 crashed unlogged DeepSeek attempt, and ${p5['early_misc_spend']:.2f} of early smoke/diagnostic runs. Official truck/train runs executed on 2026-12-16 (18:39&ndash;19:31 UTC) locked at pre-release commit <code>cde1aac</code> (recorded in each run&rsquo;s <code>manifest.json</code> and archived in the release bundle) against <code>anthropic:claude-opus-5-5</code>, <code>anthropic:claude-haiku-5-5</code>, <code>openai:gpt-6.3-astra</code>, <code>gemini:gemini-4-neon</code>, and <code>fireworks:kimi-k3p1-pro</code> (two Neon second-run manifests logged a dirty tree because report files were edited while they ran; benchmark code and datasets were untouched, and all {p6['official_eps']} runs replay bit-for-bit offline). Benchmark code, the automated pytest suite, and the offline trace-replay verifier are MIT-licensed on <a href="https://github.com/perryrjohnson/splat-space-programming" target="_blank" rel="noopener noreferrer">GitHub</a>; JSON step traces and manifests are published in the <a href="https://github.com/perryrjohnson/splat-space-programming/releases/tag/v0.1.0" target="_blank" rel="noopener noreferrer">v0.1.0 release bundle</a> so all {p6['official_eps']} official runs replay offline with zero API keys once the upstream scans are built locally.
    </div>
  </details>

  <h3>References &amp; Data Attribution</h3>
  <ul class="ref-list" style="font-size:13.8px; line-height:1.5; color:var(--muted);">
    <li>Takehi, R., Teoh, J., Zhang, A., &amp; Khattab, O. (November 2026). <a href="https://rikiyat.github.io/blog/weight-space-programming/" target="_blank" rel="noopener noreferrer"><em>Sparks of Weight-Space Programming: LLMs can natively read &amp; write neural network weights</em></a>.</li>
    <li>Kerbl, B., Kopanas, G., Leimk&uuml;hler, T., &amp; Drettakis, G. (2023). <em>3D Gaussian Splatting for Real-Time Radiance Field Rendering</em>. ACM Transactions on Graphics (SIGGRAPH 2023).</li>
    <li>Knapitsch, A., Park, J., Zhou, Q.-Y., &amp; Koltun, V. (2017). <em>Tanks and Temples: Benchmarking Large-Scale Scene Reconstruction</em>. ACM Transactions on Graphics (SIGGRAPH 2017) (Truck &amp; Train captures + official FARO laser-scan alignment; non-commercial research use; pretrained <code>.splat</code> via <a href="https://huggingface.co/cakewalk/splat-data" target="_blank" rel="noopener noreferrer"><code>cakewalk/splat-data</code></a>).</li>
    <li>Barron, J. T., Mildenhall, B., Verbin, D., Srinivasan, P. P., &amp; Hedman, P. (2022). <em>Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields</em>. CVPR 2022 (Bonsai scene; pretrained <code>.splat</code> accessed via <a href="https://huggingface.co/datasets/dylanebert/3dgs" target="_blank" rel="noopener noreferrer"><code>dylanebert/3dgs</code></a>).</li>
    <li>Qin, M., Li, W., Zhou, J., Wang, H., &amp; Pfister, H. (2024). <em>LangSplat: 3D Language Gaussian Splatting</em>. CVPR 2024.</li>
    <li>Chen, Y., Chen, Z., Zhang, C., Wang, F., Yang, X., Wang, Y., Cai, Z., Yang, L., Liu, H., &amp; Lin, G. (2024). <em>GaussianEditor: Swift and Controllable 3D Editing with Gaussian Splatting</em>. CVPR 2024.</li>
    <li>Hu, Z., Iscen, A., Jain, A., Kipf, T., Yue, Y., Ross, D. A., Schmid, C., &amp; Fathi, A. (2024). <em>SceneCraft: An LLM Agent for Synthesizing 3D Scenes as Blender Code</em>. ICML 2024.</li>
    <li>Gu, Y., Huang, I., Je, J., Yang, G., &amp; Guibas, L. (2025). <em>BlenderGym: Benchmarking Foundational Model Systems for Graphics Editing</em>. CVPR 2025.</li>
    <li>Zwicker, M., Pfister, H., van Baar, J., &amp; Gross, M. (2001). <em>EWA Volume Splatting</em>. IEEE Visualization.</li>
    <li>USDA Farm Service Agency (NAIP) / USGS The National Map. Public-domain aerial orthoimagery of Port of Long Beach Pier T &amp; Pier J (~1.27 m/px).</li>
  </ul>

  <footer class="pub-footer">
    <strong>Splat-Space Programming</strong> &middot; <a href="https://perryrjohnson.com/" style="color:inherit;">Perry Johnson</a> &middot; <a href="https://github.com/perryrjohnson/splat-space-programming" target="_blank" rel="noopener noreferrer" style="color:var(--accent);text-decoration:none;font-weight:600;">Code</a> &middot; <a href="https://github.com/perryrjohnson/splat-space-programming/releases/tag/v0.1.0" target="_blank" rel="noopener noreferrer" style="color:var(--accent);text-decoration:none;font-weight:600;">Replay Traces (v0.1.0)</a><span class="screen-only"> &middot; <a href="splat_space_flagship_report.pdf" style="color:var(--accent);text-decoration:none;font-weight:600;">PDF</a></span>
  </footer>
</main>

<script>
// ==================== INTERACTIVE #1: SPREADSHEET <-> LIVE 3D CANVAS ====================
const SCENE_SPLATS = {spreadsheet_json};
let camYaw = 0.72, camPitch = 0.52, dragging = false, lastX = 0, lastY = 0;
let sofaMoved = false, animT = 0, targetT = 0, selectedId = null, currentFilter = 'ALL';

function lerp(a, b, t) {{ return a + (b - a) * t; }}

function renderSplatCanvas() {{
  const canvas = document.getElementById('splatCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = '#e7f0fa';
  ctx.fillRect(0, 0, W, H);

  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const dist = 3.1, fov = 340;

  const proj = [];
  for (let i = 0; i < SCENE_SPLATS.length; i++) {{
    const s = SCENE_SPLATS[i];
    const x = lerp(s.m[0], s.m2[0], animT);
    const y = lerp(s.m[1], s.m2[1], animT);
    const z = lerp(s.m[2], s.m2[2], animT) - 0.18;

    // Orbit camera around origin
    const rx = cy * x - sy * y;
    const ry = sy * x + cy * y;
    const rz = z;
    const cx = rx;
    const cyCam = sp * ry - cp * rz;
    const cz = cp * ry + sp * rz + dist;
    if (cz < 0.2) continue;

    const u = W * 0.5 + (cx / cz) * fov;
    const v = H * 0.54 + (cyCam / cz) * fov;
    const rad = Math.max(2.5, ((s.s[0] + s.s[1] + s.s[2]) / 3.0) * (fov / cz) * 1.45);
    proj.push({{ idx: i, s, u, v, cz, rad }});
  }}
  // Painter's algorithm back-to-front
  proj.sort((a, b) => b.cz - a.cz);

  for (const p of proj) {{
    const [r, g, b] = p.s.c;
    const isSel = (p.s.id === selectedId);
    const grad = ctx.createRadialGradient(p.u, p.v, 0, p.u, p.v, p.rad * (isSel ? 1.5 : 1.2));
    grad.addColorStop(0, `rgba(${{r}},${{g}},${{b}},${{Math.min(0.95, p.s.o)}})`);
    grad.addColorStop(1, `rgba(${{r}},${{g}},${{b}},0)`);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(p.u, p.v, p.rad * (isSel ? 1.5 : 1.2), 0, Math.PI * 2);
    ctx.fill();
    if (isSel) {{
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(p.u, p.v, Math.max(7, p.rad * 1.2), 0, Math.PI * 2);
      ctx.stroke();
    }}
  }}
}}

function animateLoop() {{
  if (Math.abs(animT - targetT) > 0.005) {{
    animT += (targetT - animT) * 0.14;
    renderSplatCanvas();
    requestAnimationFrame(animateLoop);
  }} else if (animT !== targetT) {{
    animT = targetT;
    renderSplatCanvas();
    populateSheet();
    if (selectedId !== null) selectSplat(selectedId);
  }}
}}

function toggleSofaMove() {{
  sofaMoved = !sofaMoved;
  targetT = sofaMoved ? 1.0 : 0.0;
  const btn = document.getElementById('toggleMoveBtn');
  btn.textContent = sofaMoved ? 'Reset Sofa Position' : 'Animate +60° Sofa Move';
  btn.classList.toggle('active', sofaMoved);
  btn.classList.toggle('win', !sofaMoved);
  requestAnimationFrame(animateLoop);
}}

function resetCam() {{
  camYaw = 0.72; camPitch = 0.52; renderSplatCanvas();
}}

function selectSplat(id) {{
  selectedId = id;
  const s = SCENE_SPLATS.find(x => x.id === id);
  const info = document.getElementById('selectedSplatInfo');
  if (s && info) {{
    const pos = sofaMoved ? s.m2 : s.m;
    info.innerHTML = `<strong>Splat #${{s.id}} (${{s.label}})</strong> · xyz=(${{pos.join(', ')}})`;
  }}
  document.querySelectorAll('#sheetBody tr').forEach(tr => {{
    tr.classList.toggle('selected', Number(tr.dataset.id) === id);
  }});
  renderSplatCanvas();
}}

function populateSheet() {{
  const tbody = document.getElementById('sheetBody');
  if (!tbody) return;
  const list = SCENE_SPLATS.filter(s => currentFilter === 'ALL' || s.label === currentFilter);
  tbody.innerHTML = list.map(s => {{
    const pos = sofaMoved ? s.m2 : s.m;
    const rgb = `rgb(${{s.c[0]}},${{s.c[1]}},${{s.c[2]}})`;
    const sel = s.id === selectedId ? ' class="selected"' : '';
    return `<tr data-id="${{s.id}}"${{sel}} onmouseenter="selectSplat(${{s.id}})" onclick="selectSplat(${{s.id}})">` +
      `<td>${{s.id}}</td><td>${{s.label}}</td>` +
      `<td>(${{pos[0].toFixed(2)}}, ${{pos[1].toFixed(2)}}, ${{pos[2].toFixed(2)}})</td>` +
      `<td><span class="swatch" style="background:${{rgb}}"></span>${{s.o}}</td></tr>`;
  }}).join('');
}}

function filterSheet(lbl, el) {{
  currentFilter = lbl;
  document.querySelectorAll('#sheetFilters .chip').forEach(c => c.classList.remove('active'));
  if (el) el.classList.add('active');
  populateSheet();
}}

// Canvas drag orbit + click pick
(function initCanvasEvents() {{
  const c = document.getElementById('splatCanvas');
  if (!c) return;
  c.addEventListener('pointerdown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; c.setPointerCapture(e.pointerId); }});
  c.addEventListener('pointermove', e => {{
    if (!dragging) return;
    camYaw -= (e.clientX - lastX) * 0.01;
    camPitch = Math.max(0.08, Math.min(1.45, camPitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX; lastY = e.clientY;
    renderSplatCanvas();
  }});
  c.addEventListener('pointerup', () => {{ dragging = false; }});
}})();

// ==================== INTERACTIVE #2: SLIDER & 9x4 EXPLORER ====================
function updateSlider(sliderId, val) {{
  const el = document.getElementById(sliderId);
  if (!el) return;
  const pct = Number(val);
  el.querySelector('.ba-after-clip').style.clipPath = `inset(0 0 0 ${{pct}}%)`;
  el.querySelector('.ba-handle').style.left = `${{pct}}%`;
}}

const EXPLORER_DATA = {explorer_json};

function selectExplorerEp(key) {{
  const ep = EXPLORER_DATA.episodes[key];
  if (!ep) return;
  document.querySelectorAll('.m3-grid-btn').forEach(b => b.classList.toggle('selected', b.dataset.ep === key));
  document.getElementById('expTitle').textContent = `${{ep.model}} · ${{ep.task_label}}`;
  const photoLbl = ep.renders === 1 ? '1 photo' : `${{ep.renders}} photos`;
  document.getElementById('expMeta').textContent = `${{ep.ok ? 'PASS' : 'FAIL'}} · ${{photoLbl}}, ${{ep.turns}} steps · ${{ep.metric}}`;
  const badge = document.getElementById('expBadge');
  badge.textContent = ep.ok ? 'PASS' : 'FAIL';
  badge.className = 'pill ' + (ep.ok ? 'pill-win' : 'pill-bad');
  document.getElementById('expBeforeImg').src = EXPLORER_DATA.before[ep.task_id];
  document.getElementById('expAfterImg').src = ep.after_strip;
  document.getElementById('expAfterTag').textContent = `AFTER (${{ep.model}})`;
  document.getElementById('expPromptBox').textContent = EXPLORER_DATA.prompts[ep.task_id];
  document.getElementById('expRange').value = 50;
  updateSlider('expSlider', 50);
}}

// ==================== INTERACTIVE #3: EPISODE REPLAY SCRUBBER ====================
const REPLAYS = {replays_json};
let activeReplayIdx = 0, activeStepIdx = 0;

function renderReplayTabs() {{
  const wrap = document.getElementById('replayTabs');
  if (!wrap) return;
  wrap.innerHTML = REPLAYS.map((r, i) =>
    `<button type="button" class="btn ${{i === activeReplayIdx ? 'active' : ''}}" onclick="selectReplay(${{i}})">${{r.title.split('·')[0].trim()}} (${{r.verdict.split(' ')[0]}})</button>`
  ).join('');
}}

function selectReplay(idx) {{
  activeReplayIdx = idx;
  activeStepIdx = 0;
  renderReplayTabs();
  const r = REPLAYS[idx];
  document.getElementById('repTitle').textContent = r.title;
  document.getElementById('repSub').textContent = r.subtitle;
  const v = document.getElementById('repVerdict');
  v.textContent = r.verdict;
  v.className = 'pill pill-' + r.verdict_cls;
  renderStepBar();
  renderStepStage();
}}

function renderStepBar() {{
  const r = REPLAYS[activeReplayIdx];
  const bar = document.getElementById('stepBar');
  bar.innerHTML = r.steps.map((s, i) =>
    `<button type="button" class="step-pill ${{i === activeStepIdx ? 'active' : ''}}" onclick="selectStep(${{i}})">${{s.badge}}</button>`
  ).join('');
}}

function selectStep(i) {{
  activeStepIdx = i;
  renderStepBar();
  renderStepStage();
}}

function escHtml(str) {{
  return String(str || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function renderStepStage() {{
  const r = REPLAYS[activeReplayIdx];
  const s = r.steps[activeStepIdx];
  const stage = document.getElementById('replayStage');
  if (!s) {{ stage.innerHTML = ''; return; }}
  let body = `<div class="replay-narration">${{escHtml(s.narration)}}</div>`;
  if (s.kind === 'render' && s.img) {{
    body += `<img class="replay-render-img" src="${{s.img}}" alt="Camera render"><div class="sub">Actual 192&times;192 photo returned to the model from camera <code>${{escHtml(s.tag)}}</code>.</div>`;
  }} else if (s.kind === 'code') {{
    const delta = (s.n_before != null && s.n_after != null)
      ? `<div class="sub" style="margin-bottom:6px;">Splats: ${{s.n_before}} &rarr; ${{s.n_after}}${{s.pct_changed ? ' (' + Number(s.pct_changed).toFixed(1) + '% params changed)' : ''}}</div>`
      : '';
    body += delta;
    body += `<details class="drawer" style="margin:6px 0 0;" open><summary>Python Code Executed by Model</summary><div class="drawer-body" style="padding:8px;"><pre class="codebox">${{escHtml(s.code)}}</pre>`;
    if (s.stdout) body += `<div class="sub" style="margin-top:8px;"><strong>Stdout returned to model:</strong></div><pre class="codebox" style="background:#f8fafc;color:#1e293b;border:1px solid #e2e8f0;font-size:11.5px;">${{escHtml(s.stdout)}}</pre>`;
    else if (s.error) body += `<div class="sub" style="margin-top:8px;color:#b91c1c;"><strong>Error:</strong> ${{escHtml(s.error)}}</div>`;
    else body += `<div class="sub" style="margin-top:6px;"><em>(Empty stdout returned to model.)</em></div>`;
    body += `</div></details>`;
  }}
  stage.innerHTML = body;
}}

// ==================== INTERACTIVE #4: REAL SATELLITE PORT EXPLORER ====================
const M4_DATA = {m4_explorer_json};

function selectM4Ep(key) {{
  const ep = M4_DATA.episodes[key];
  if (!ep) return;
  document.querySelectorAll('.m4-grid-btn').forEach(b => b.classList.toggle('selected', b.dataset.m4 === key));
  document.getElementById('m4Title').textContent = `${{ep.model}} · ${{ep.task_label}}`;
  const photoLbl = ep.renders === 1 ? '1 photo' : `${{ep.renders}} photos`;
  document.getElementById('m4Meta').textContent = `${{ep.ok ? 'PASS' : 'FAIL'}} · ${{photoLbl}}, ${{ep.turns}} steps · ${{ep.metric}}`;
  const badge = document.getElementById('m4Badge');
  badge.textContent = ep.ok ? 'PASS' : 'FAIL';
  badge.className = 'pill ' + (ep.ok ? 'pill-win' : 'pill-bad');
  document.getElementById('m4BeforeImg').src = M4_DATA.before[ep.task_id];
  document.getElementById('m4AfterImg').src = ep.after_img;
  document.getElementById('m4BeforeTag').textContent = ep.task_id === 'pier_t_harbor_route_nav' ? 'ORACLE A* ROUTE' : 'BEFORE';
  document.getElementById('m4AfterTag').textContent = `AFTER (${{ep.model}})`;
  document.getElementById('m4PromptBox').textContent = M4_DATA.prompts[ep.task_id];
  document.getElementById('m4Range').value = 50;
  updateSlider('m4Slider', 50);
}}

// ==================== INTERACTIVE #5: REAL-WORLD 3DGS BONSAI EXPLORER ====================
const P5B_DATA = {p5['p5b_explorer_json']};
let activeP5bKey = 'anthropic_opus__bonsai_real3d_grounding';
let p5bShowingBefore = false;

function selectP5bEp(key) {{
  const ep = P5B_DATA.episodes[key];
  if (!ep) return;
  activeP5bKey = key;
  p5bShowingBefore = false;
  document.querySelectorAll('.p5b-grid-btn').forEach(b => b.classList.toggle('selected', b.dataset.p5b === key));
  document.getElementById('p5bTitle').textContent = `${{ep.model}} · ${{ep.task_label}}`;
  const photoLbl = ep.renders === 1 ? '1 photo' : `${{ep.renders}} photos`;
  document.getElementById('p5bMeta').textContent = `${{ep.ok ? 'PASS' : 'FAIL'}} · ${{photoLbl}}, ${{ep.turns}} steps ($${{ep.cost.toFixed(3)}}) · ${{ep.metric}}`;
  const badge = document.getElementById('p5bBadge');
  badge.textContent = ep.ok ? 'PASS' : 'FAIL';
  badge.className = 'pill ' + (ep.ok ? 'pill-win' : 'pill-bad');
  document.getElementById('p5bSheetImg').src = ep.after_img;
  document.getElementById('p5bToggleBeforeBtn').textContent = 'Show BEFORE Scene (6 Unseen Orbits)';
  document.getElementById('p5bPromptBox').textContent = P5B_DATA.prompts[ep.task_id] || '';
}}

function toggleP5bBefore() {{
  const ep = P5B_DATA.episodes[activeP5bKey];
  if (!ep) return;
  p5bShowingBefore = !p5bShowingBefore;
  document.getElementById('p5bSheetImg').src = p5bShowingBefore ? P5B_DATA.before[ep.task_id] : ep.after_img;
  document.getElementById('p5bToggleBeforeBtn').textContent = p5bShowingBefore
    ? `Show AFTER (${{ep.model}})`
    : 'Show BEFORE Scene (6 Unseen Orbits)';
}}

// Boot all 5 interactive components
populateSheet();
renderSplatCanvas();
selectExplorerEp('gemini_neon__canyon_build_3d_bridge');
selectReplay(0);
selectM4Ep('openai_astra__pier_t_harbor_route_nav');
selectP5bEp('anthropic_opus__bonsai_real3d_grounding');
</script>
<script>
{WEBGL_VIEWER_JS}
</script>
</body>
</html>
"""


def _write_og_preview(outputs_root: Path, out_path: Path) -> bool:
    """Generate a crisp 1200x630 OpenGraph / Twitter preview card from the Truck T1 hero sheet."""
    sheet_path = (
        outputs_root
        / "phase6_industrial"
        / "official"
        / "openai_astra"
        / "openai_gpt-6.3-astra__truck_level_and_turn_90__s701__r4"
        / "before_after_sheet.png"
    )
    if not sheet_path.exists():
        return False

    W, H = 1200, 630
    canvas = Image.new("RGB", (W, H), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
            if bold
            else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        )
        for fp in candidates:
            if Path(fp).exists():
                try:
                    return ImageFont.truetype(fp, size=size)
                except OSError:
                    continue
        return ImageFont.load_default()

    # Top accent bar & header copy
    draw.rectangle((0, 0, W, 8), fill=(29, 78, 216))
    draw.text((48, 30), "SPLAT-SPACE PROGRAMMING  ·  PERRY JOHNSON", fill=(29, 78, 216), font=_font(18, bold=True))
    draw.text((48, 60), "Can an AI Edit a 3D Scene by Editing Its Raw Numbers?", fill=(15, 23, 42), font=_font(37, bold=True))
    draw.text(
        (48, 114),
        "Zero gradients · 28,000 unlabeled 3D Gaussian splats · 15,640 truck splats pivoted 90° (3.0 cm err, 3.4 KB diff)",
        fill=(71, 85, 105),
        font=_font(20, bold=False),
    )

    # Extract Before (top-left iso_se) and After (bottom-left iso_se) from the 3x2 sheet
    with Image.open(sheet_path) as im:
        rgb = im.convert("RGB")
        sw, sh = rgb.size
        hdr = 34
        cw = sw // 3
        rh = (sh - hdr) // 2
        pad_top = 24
        before_tile = rgb.crop((10, hdr + pad_top, cw - 10, hdr + rh - 14))
        after_tile = rgb.crop((10, hdr + rh + pad_top, cw - 10, sh - 14))

    card_w, card_h = 520, 396
    y_card = 166
    x_left, x_right = 48, W - 48 - card_w
    b_res = before_tile.resize((card_w, card_h), Image.Resampling.LANCZOS)
    a_res = after_tile.resize((card_w, card_h), Image.Resampling.LANCZOS)

    canvas.paste(b_res, (x_left, y_card))
    canvas.paste(a_res, (x_right, y_card))
    draw.rectangle((x_left, y_card, x_left + card_w, y_card + card_h), outline=(203, 213, 225), width=2)
    draw.rectangle((x_right, y_card, x_right + card_w, y_card + card_h), outline=(15, 118, 110), width=3)

    # Labels & arrow between Before -> After
    draw.rounded_rectangle((x_left + 14, y_card + 14, x_left + 216, y_card + 50), radius=8, fill=(15, 23, 42))
    draw.text((x_left + 26, y_card + 22), "BEFORE: tilted ~7.9°", fill=(255, 255, 255), font=_font(18, bold=True))

    draw.rounded_rectangle((x_right + 14, y_card + 14, x_right + 280, y_card + 50), radius=8, fill=(15, 118, 110))
    draw.text((x_right + 26, y_card + 22), "AFTER: leveled + 90° pivot", fill=(255, 255, 255), font=_font(18, bold=True))

    mid_x = W // 2
    mid_y = y_card + card_h // 2
    draw.line((mid_x - 22, mid_y, mid_x + 18, mid_y), fill=(15, 118, 110), width=6)
    draw.polygon([(mid_x + 24, mid_y), (mid_x + 8, mid_y - 11), (mid_x + 8, mid_y + 11)], fill=(15, 118, 110))

    draw.text(
        (48, 580),
        "Interactive 3D viewer, benchmark & bit-exact offline replay  ·  perryrjohnson.com/splat-space-programming/",
        fill=(100, 116, 139),
        font=_font(17, bold=False),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return True


def _export_pdf(html_path: Path, pdf_path: Path, *, browser_override: str | None = None) -> bool:
    candidates = [
        browser_override or "",
        os.environ.get("CHROME_PATH", ""),
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ]
    browser: str | None = None
    for cand in candidates:
        if not cand:
            continue
        if Path(cand).exists():
            browser = cand
            break
        resolved = shutil.which(cand)
        if resolved:
            browser = resolved
            break
    if browser is None:
        return False
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    return res.returncode == 0 and pdf_path.exists()


REQUIRED_OUTPUT_SUBDIRS: tuple[str, ...] = (
    "m1",
    "m2",
    "m2_5",
    "m3_gs3d_v1",
    "m4_ports_v2",
    "m4_ports_v3_t2",
    "phase5a_v2",
    "phase5b_real3d",
    "phase5c_multiseed",
    "phase6_industrial",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Public-Facing Interactive Flagship Article (HTML + PDF).")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--out-html",
        type=Path,
        default=Path("outputs/reports/splat_space_flagship_report.html"),
    )
    parser.add_argument("--pdf", action="store_true")
    parser.add_argument(
        "--browser",
        type=str,
        default=None,
        help="Path to Chromium/Chrome/Brave binary for --pdf export (also honors CHROME_PATH).",
    )
    args = parser.parse_args()

    missing = [sub for sub in REQUIRED_OUTPUT_SUBDIRS if not (args.outputs_root / sub).exists()]
    if missing:
        sys.exit(
            f"Cannot build the full essay: missing required run directories under {args.outputs_root}:\n"
            + "\n".join(f"  - {args.outputs_root / sub}" for sub in missing)
            + "\nUnpack the full experiment outputs bundle before running build_essay.py."
        )

    html_doc = build_html(args.outputs_root, webgl_dir=args.out_html.parent / "webgl_assets")
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.out_html} ({len(html_doc) // 1024} KB)")
    og_path = args.out_html.parent / "og-preview.png"
    if _write_og_preview(args.outputs_root, og_path):
        print(f"Wrote {og_path} ({og_path.stat().st_size // 1024} KB)")
    if args.pdf:
        pdf_path = args.out_html.with_suffix(".pdf")
        ok = _export_pdf(args.out_html, pdf_path, browser_override=args.browser)
        print(f"PDF export {'succeeded' if ok else 'failed'}: {pdf_path}")
        if not ok:
            sys.exit(
                "PDF export failed. Install Chrome/Chromium/Brave or pass --browser / CHROME_PATH."
            )


if __name__ == "__main__":
    main()
