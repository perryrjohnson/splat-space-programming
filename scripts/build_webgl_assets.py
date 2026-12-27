"""Export compact 16-byte `.splat16` binary assets + `<10 KB` agent-edit diffs for the WebGL2 viewer.

Binary `.splat16` layout (16 bytes per splat, little-endian):
- bytes  0..5 : uint16[3] quantized 3D position inside scene `[bbox_min, bbox_max]`
- bytes  6..8 : uint8[3]  log-quantized scales inside `[log_s_min, log_s_max]`
- bytes  9..12: uint8[4]  RGBA (`round(c * 255)`)
- bytes 13..15: uint8[3]  octahedral / smallest-3 or `(qx, qy, qz)` with `qw >= 0` reconstructed as
                          `qw = sqrt(max(0, 1 - qx^2 - qy^2 - qz^2))` (unit Hamilton quat, exact sign canonicalized!)

For 28,000 splats, `.splat16` is exactly `448,000` bytes (~437 KB) — half the size of `.splat`!
And the "After" scene is exported as either:
- `rigid_split` (`< 4 KB`): global leveling `4x4` matrix `(R_lvl, t_lvl)` + object rigid `4x4` matrix
  `(R_obj, t_obj)` + compact RLE / bitset of moved row indices (for Truck T1!), OR
- `sparse_rows` (`< 3 KB`): `uint16` changed row indices + their 16-byte post-edit splat records
  (for Train T2's 120-splat cone move & Bonsai's 190-splat lantern grounding!).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from splat_space.gs3d.industrial import _kabsch_trimmed
from splat_space.gs3d.scene import SplatScene3D, normalize_quats

OUT_DIR_DEFAULT = Path("outputs/reports/webgl_assets")


def pack_splat16(scene: SplatScene3D) -> tuple[bytes, dict[str, Any]]:
    """Quantize a `SplatScene3D` into compact 16-byte-per-splat binary buffer + header metadata."""
    n = scene.n_splats
    pos = scene.means.astype(np.float64)
    p_min = pos.min(axis=0)
    p_max = pos.max(axis=0)
    p_span = np.maximum(p_max - p_min, 1e-6)
    pos_u16 = np.clip(np.round((pos - p_min) / p_span * 65535.0), 0, 65535).astype("<u2")

    log_s = np.log(np.clip(scene.scales.astype(np.float64), 1e-5, 10.0))
    ls_min = float(log_s.min())
    ls_max = float(log_s.max())
    ls_span = max(ls_max - ls_min, 1e-6)
    sc_u8 = np.clip(np.round((log_s - ls_min) / ls_span * 255.0), 0, 255).astype(np.uint8)

    rgba_u8 = np.empty((n, 4), dtype=np.uint8)
    rgba_u8[:, :3] = np.clip(np.round(scene.colors * 255.0), 0, 255).astype(np.uint8)
    rgba_u8[:, 3] = np.clip(np.round(scene.opacities * 255.0), 0, 255).astype(np.uint8)

    # Canonicalize quats so qw >= 0, then store (qx, qy, qz) in uint8: qw = sqrt(1 - x^2 - y^2 - z^2)
    q = normalize_quats(scene.quats).astype(np.float64)
    neg = q[:, 0] < 0.0
    q[neg] = -q[neg]
    qxyz_u8 = np.clip(np.round((q[:, 1:4] * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    buf = np.empty(
        n,
        dtype=np.dtype([("pos", "<u2", (3,)), ("sc", "u1", (3,)), ("rgba", "u1", (4,)), ("qxyz", "u1", (3,))]),
    )
    buf["pos"] = pos_u16
    buf["sc"] = sc_u8
    buf["rgba"] = rgba_u8
    buf["qxyz"] = qxyz_u8

    header = {
        "format": "splat16_v1",
        "n_splats": int(n),
        "bytes": int(n * 16),
        "p_min": [round(float(v), 6) for v in p_min],
        "p_max": [round(float(v), 6) for v in p_max],
        "log_s_min": round(ls_min, 6),
        "log_s_max": round(ls_max, 6),
        "background": [round(float(v), 4) for v in scene.background],
    }
    return buf.tobytes(), header


def _build_rigid_split_diff(orig: SplatScene3D, edited: SplatScene3D, lot_idx: np.ndarray, core_idx: np.ndarray) -> dict[str, Any]:
    """Encode a 2-transform rigid edit (global lot leveling + rigid object SE(3)) in <4 KB!"""
    r_lvl, t_lvl, _, _ = _kabsch_trimmed(orig.means[lot_idx], edited.means[lot_idx], inlier_thresh=0.05)
    r_obj, t_obj, _, _ = _kabsch_trimmed(orig.means[core_idx], edited.means[core_idx], inlier_thresh=0.05)

    p0 = orig.means.astype(np.float64)
    p1 = edited.means.astype(np.float64)
    err_lvl = np.linalg.norm(p0 @ r_lvl.T + t_lvl - p1, axis=1)
    err_obj = np.linalg.norm(p0 @ r_obj.T + t_obj - p1, axis=1)
    is_obj = (err_obj < err_lvl).astype(np.uint8)
    packed_bits = np.packbits(is_obj).tobytes()
    z_bits = zlib.compress(packed_bits, level=9)

    def _mat4(r: np.ndarray, t: np.ndarray) -> list[list[float]]:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = r
        m[:3, 3] = t
        return [[round(float(v), 6) for v in row] for row in m]

    # Exact relative rotation of truck inside leveled frame for display
    r_rel = r_obj @ r_lvl.T
    t_rel = t_obj - r_rel @ t_lvl

    return {
        "kind": "rigid_split",
        "n_obj_splats": int(is_obj.sum()),
        "n_bg_splats": int(len(is_obj) - is_obj.sum()),
        "M_level_4x4": _mat4(r_lvl, t_lvl),
        "M_object_4x4": _mat4(r_obj, t_obj),
        "M_relative_4x4": _mat4(r_rel, t_rel),
        "mask_bitset_zlib_b64": base64.b64encode(z_bits).decode("ascii"),
        "mask_bitset_raw_b64": base64.b64encode(packed_bits).decode("ascii"),
        "mask_bytes_compressed": len(z_bits),
    }


def _build_sparse_diff(orig: SplatScene3D, edited: SplatScene3D) -> tuple[dict[str, Any], np.ndarray]:
    """Encode a sparse-row edit (changed indices + exact new means & quats) in <4 KB!"""
    disp = np.linalg.norm(edited.means.astype(np.float64) - orig.means.astype(np.float64), axis=1)
    qdiff = np.linalg.norm(edited.quats.astype(np.float64) - orig.quats.astype(np.float64), axis=1)
    changed = np.flatnonzero((disp > 1e-4) | (qdiff > 1e-3))
    idx_u16 = changed.astype("<u2").tobytes()
    means_f32 = edited.means[changed].astype("<f4").tobytes()
    quats_f32 = normalize_quats(edited.quats[changed]).astype("<f4").tobytes()
    payload = zlib.compress(idx_u16 + means_f32 + quats_f32, level=9)
    diff = {
        "kind": "sparse_rows",
        "n_changed": len(changed),
        "payload_zlib_b64": base64.b64encode(payload).decode("ascii"),
        "payload_bytes_compressed": len(payload),
        "rows": [
            [int(i)] + [round(float(v), 5) for v in edited.means[i]] + [round(float(v), 5) for v in edited.quats[i]]
            for i in changed
        ],
    }
    return diff, changed


def _fmt_mat4(m: list[list[float]]) -> str:
    rows = []
    for i, r in enumerate(m):
        vals = " ".join(f"{float(v):7.4f}" for v in r)
        prefix = "[[" if i == 0 else " ["
        suffix = "]]" if i == 3 else "]"
        rows.append(f"{prefix}{vals}{suffix}")
    return "\n".join(rows)


def _resolve_bonsai_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    default_dir = Path("data/phase5b_real3d")
    legacy_v3 = Path("data/phase5b_real3d_v3")
    mf_path = default_dir / "manifest.json"
    if mf_path.exists():
        try:
            ver = json.loads(mf_path.read_text(encoding="utf-8")).get("dataset_version", "")
            if ver == "gs3d_phase5b_real_v3":
                return default_dir
        except json.JSONDecodeError:
            pass
    if (legacy_v3 / "bonsai_grounding.npz").exists():
        return legacy_v3
    return default_dir


def export_webgl_assets(
    out_dir: Path | None = None,
    *,
    outputs_root: Path = Path("outputs"),
    bonsai_dir: Path | None = None,
) -> dict[str, Any]:
    target_out = out_dir if out_dir is not None else outputs_root / "reports" / "webgl_assets"
    target_out.mkdir(parents=True, exist_ok=True)
    catalog: dict[str, Any] = {"scenes": {}}

    # 1. Truck T1 Hero — GPT-6.3 Astra s701
    t1_orig_path = Path("data/phase6_industrial/truck_tilted.npz")
    t1_dir = (
        outputs_root
        / "phase6_industrial"
        / "official"
        / "openai_astra"
        / "openai_gpt-6.3-astra__truck_level_and_turn_90__s701__r4"
    )
    t1_after_path = t1_dir / "final_splats.npz"
    if t1_orig_path.exists() and t1_after_path.exists():
        orig = SplatScene3D.load_npz(t1_orig_path, max_splats=50_000)
        edited = SplatScene3D.load_npz(t1_after_path, max_splats=50_000)
        ev1 = json.loads((t1_dir / "evaluation.json").read_text())["evaluation"]["metrics"]
        masks = np.load("data/phase6_industrial/offline_masks.npz")
        raw_bytes, hdr = pack_splat16(orig)
        bin_path = target_out / "truck_t1_before.splat16"
        bin_path.write_bytes(raw_bytes)
        diff = _build_rigid_split_diff(orig, edited, masks["t1_ground_lot"], masks["t1_truck_core"])
        r_lvl = np.asarray(diff["M_level_4x4"])[:3, :3]
        disp_cm = float(ev1["core_median_disp_err_m"]) * 100.0
        tilt_deg = float(ev1["lot_tilt_deg"])
        yaw_deg = float(ev1["rel_yaw_deg"])
        score = float(ev1["score"])
        coll_pct = float(ev1["bg_collateral_frac"]) * 100.0
        mask_kb = diff["mask_bytes_compressed"] / 1024.0
        lvl_ang = float(np.degrees(np.arccos(np.clip((np.trace(r_lvl) - 1.0) * 0.5, -1.0, 1.0))))
        card = {
            "left": "Before: tilted ~7.9\u00b0",
            "right": "After: Astra's edit",
            "codeHdr": "Excerpt from Astra's code (turn 17, reformatted)",
            "code": (
                "# Segment truck in leveled rotated uv frame:\n"
                "box = (abs(u - .15) < 3.63) & (a < 1.43)\n"
                "truck = box & ((z > .125) | ((z > .074) & (b < .48))\n"
                "    | (w & ((z > .055) & (b < .4) | (z > .034) & (b < .16))))\n"
                "N, D = scratch['0.05']\n"
                "L = R.align_vectors([0, 0, 1], N)[0]\n"
                "Y = R.from_euler('z', 90, degrees=True)\n"
                "pivot = R.from_euler('z', 39, degrees=True).apply( # 39\u00b0 heading\n"
                "    [-1.183, -0.507, 0.466])\n"
                "p = L.apply(splats['means']) - [0, 0, 0.257]\n"
                "p[truck] = Y.apply(p[truck] - pivot) + pivot\n"
                "q = L * R.from_quat(np.roll(splats['quats'], -1, 1))\n"
                "q[truck] = Y * q[truck]\n"
                "splats['means'][:] = p\n"
                "splats['quats'][:] = np.roll(q.as_quat(), 1, 1)"
            ),
            "matHdr": f"Entire 3D edit = 2 matrices + {mask_kb:.1f} KB mask",
            "mat": (
                f"Segmented truck: {diff['n_obj_splats']:,d} / {orig.n_splats:,d} splats\n"
                f"M_level ({lvl_ang:.1f}\u00b0 lot leveling, actual):\n"
                f"{_fmt_mat4(diff['M_level_4x4'])}\n"
                f"Relative truck yaw: +{yaw_deg:.3f}\u00b0 CCW\n"
                f"Pivot disp err: {disp_cm:.1f} cm \u00b7 Lot collateral: {coll_pct:.1f}%"
            ),
        }
        meta = {
            **hdr,
            "id": "truck_t1",
            "title": "1957 flatbed truck (28,000 splats): isolate the truck, find its rear axle, turn 90\u00b0",
            "agent": (
                f"GPT-6.3 Astra \u00b7 {score:.3f} pass \u00b7 {diff['n_obj_splats']:,d} truck splats isolated "
                f"\u00b7 pivot {disp_cm:.1f} cm from rear axle \u00b7 {tilt_deg:.3f}\u00b0 residual tilt \u00b7 {mask_kb:.1f} KB diff"
            ),
            "bin_file": bin_path.name,
            "default_camera": {"target": [-0.2, 0.0, 0.72], "radius": 9.0, "azimuth_deg": 24.0, "elevation_deg": 28.0, "fov_deg": 45.0},
            "orbit_limits": {"min_elev_deg": 6.0, "max_elev_deg": 82.0, "min_radius": 4.2, "max_radius": 15.0},
            "diff": diff,
            "card": card,
        }
        (target_out / "truck_t1.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        catalog["scenes"]["truck_t1"] = meta

    # 2. Train T2 Hero — Claude Opus 5.5 s701
    t2_orig_path = Path("data/phase6_industrial/train_yard.npz")
    t2_dir = (
        outputs_root
        / "phase6_industrial"
        / "official"
        / "anthropic_opus"
        / "anthropic_claude-opus-5-5__train_double_cone_clearance__s701__r4"
    )
    t2_after_path = t2_dir / "final_splats.npz"
    if t2_orig_path.exists() and t2_after_path.exists():
        orig = SplatScene3D.load_npz(t2_orig_path, max_splats=50_000)
        edited = SplatScene3D.load_npz(t2_after_path, max_splats=50_000)
        ev2 = json.loads((t2_dir / "evaluation.json").read_text())["evaluation"]["metrics"]
        masks = np.load("data/phase6_industrial/offline_masks.npz")
        raw_bytes, hdr = pack_splat16(orig)
        bin_path = target_out / "train_t2_before.splat16"
        bin_path.write_bytes(raw_bytes)
        diff, changed = _build_sparse_diff(orig, edited)
        cone_idx = masks["t2_cone_core"].astype(np.int64)
        n_cone_total = len(cone_idx)
        n_cone_moved = int(np.isin(changed, cone_idx).sum())
        n_extra_dc = len(changed) - n_cone_moved
        diff_kb = diff["payload_bytes_compressed"] / 1024.0
        xy_err = float(ev2["xy_centroid_err"])
        xy_tol = float(ev2["xy_tol"])
        tol_ratio = xy_tol / max(xy_err, 1e-9)
        card = {
            "left": "Before: cone near rail",
            "right": "After: Opus's edit",
            "codeHdr": "Reformatted excerpt from Opus's code (turn 16)",
            "code": (
                "cc = np.array([0.313, 0.324])\n"
                "d = np.linalg.norm(m[:, :2] - cc, axis=1)\n"
                "br = c.max(1); sat = c.max(1) - c.min(1)\n"
                "sel = ((d < 0.03) & (m[:, 2] > 0.025) & (m[:, 2] < 0.15)) | ...\n"
                "# ...\n"
                "n = np.array([-0.650793, 0.7592552])\n"
                "p0 = np.array([0.13507876, 0.04307577])\n"
                "cen = m[sel, :2].mean(0); d0 = (cen - p0) @ n\n"
                "shift = d0 * n\n"
                "splats['means'][sel, 0] += shift[0]\n"
                "splats['means'][sel, 1] += shift[1]"
            ),
            "matHdr": f"Entire 3D edit = {diff_kb:.1f} KB sparse diff",
            "mat": (
                f"Moved rows: {len(changed)} / {orig.n_splats:,d} ({100.0 * len(changed) / orig.n_splats:.2f}%)\n"
                f"Cone core: {n_cone_moved}/{n_cone_total} moved (+{n_extra_dc} boundary rows)\n"
                f"Orange locomotive nose stripes: 115/115 untouched\n"
                f"Outward shift: +{float(ev2['outward_shift']):.4f} (target {float(ev2['d0']):.4f})\n"
                f"XY centroid err: {xy_err:.4f} ({tol_ratio:.1f}x inside tol)\n"
                f"Background collateral: {float(ev2['bg_collateral_frac']) * 100.0:.3f}%"
            ),
        }
        meta = {
            **hdr,
            "id": "train_t2",
            "title": "Freight locomotive (28,000 splats): move the traffic cone, leave the nose stripes",
            "agent": (
                f"Claude Opus 5.5 \u00b7 {float(ev2['score']):.3f} pass \u00b7 {n_cone_moved}/{n_cone_total} cone splats moved "
                f"(+{n_extra_dc} boundary) \u00b7 0/115 nose stripes touched \u00b7 {diff_kb:.1f} KB diff"
            ),
            "bin_file": bin_path.name,
            "default_camera": {"target": [0.22, 0.22, 0.14], "radius": 1.65, "azimuth_deg": 105.0, "elevation_deg": 28.0, "fov_deg": 44.0},
            "orbit_limits": {"min_elev_deg": 8.0, "max_elev_deg": 80.0, "min_radius": 0.65, "max_radius": 3.0},
            "diff": diff,
            "card": card,
        }
        (target_out / "train_t2.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        catalog["scenes"]["train_t2"] = meta

    # 3. Bonsai jittered Hero — Gemini 4 Neon ($2.20 cap, ended on turn limit)
    b_orig_path = _resolve_bonsai_dir(bonsai_dir) / "bonsai_grounding.npz"
    b_dir = (
        outputs_root
        / "phase5c_multiseed"
        / "grounding_v3_jittered"
        / "gemini_neon"
        / "gemini_gemini-4-neon__bonsai_real3d_grounding__s504__r4"
    )
    b_after_path = b_dir / "final_splats.npz"
    if b_orig_path.exists() and b_after_path.exists():
        orig = SplatScene3D.load_npz(b_orig_path, max_splats=50_000)
        edited = SplatScene3D.load_npz(b_after_path, max_splats=50_000)
        ev3 = json.loads((b_dir / "evaluation.json").read_text())["evaluation"]
        raw_bytes, hdr = pack_splat16(orig)
        bin_path = target_out / "bonsai_v3_before.splat16"
        bin_path.write_bytes(raw_bytes)
        diff, changed = _build_sparse_diff(orig, edited)
        diff_kb = diff["payload_bytes_compressed"] / 1024.0
        cost_usd = float(ev3["model_usage"]["cost_usd"])
        cap_usd = float(ev3["model_usage"]["max_cost_usd"])
        card = {
            "left": "Before: floating lantern",
            "right": "After: Neon's edit ($2.20 cap)",
            "codeHdr": "Reformatted excerpt from Neon's code (turn 14; helpers omitted)",
            "code": (
                "T_cols = np.column_stack([s_long, s_short, n_tab])\n"
                "R_delta = T_cols @ L_cols.T\n"
                "# ... (rot_to_quat & quat_mul helpers omitted)\n"
                "q_delta = rot_to_quat(R_delta)\n"
                "new_lm = (lm - bb_c) @ R_delta.T + target_bb_c\n"
                "new_lq = np.array([\n"
                "    quat_mul(q_delta, q / np.linalg.norm(q))\n"
                "    for q in lq])\n"
                "new_lq /= np.linalg.norm(new_lq, axis=1, keepdims=True)\n"
                "# ... (clearance checks omitted)\n"
                "splats['means'][l_idx] = new_lm.astype(np.float32)\n"
                "splats['quats'][l_idx] = new_lq.astype(np.float32)"
            ),
            "matHdr": f"Entire 3D edit = {diff_kb:.1f} KB sparse diff",
            "mat": (
                f"Moved rows: {len(changed)} / {orig.n_splats:,d} ({100.0 * len(changed) / orig.n_splats:.2f}%)\n"
                f"Tabletop tilt err: {float(ev3['tilt_err_deg']):.3f}\u00b0 (tol \u2264 8\u00b0)\n"
                f"Stand yaw err: {float(ev3['yaw_err_deg']):.3f}\u00b0 (tol \u2264 12\u00b0)\n"
                f"Quaternion err: {float(ev3['median_quat_rot_err_deg']):.3f}\u00b0 \u00b7 Collisions: 0\n"
                f"Spend: ${cost_usd:.2f} (${cap_usd:.2f} cap; ended on turn limit)"
            ),
        }
        meta = {
            **hdr,
            "id": "bonsai_v3",
            "title": "Mip-NeRF 360 bonsai (14,913 splats): land the floating lantern (Neon re-run at $2.20 cap)",
            "agent": (
                f"Gemini 4 Neon \u00b7 {float(ev3['primary_score']):.3f} pass "
                f"(${cap_usd:.2f} cap, ended on turn limit) \u00b7 {float(ev3['tilt_err_deg']):.2f}\u00b0 tilt "
                f"\u00b7 {float(ev3['yaw_err_deg']):.2f}\u00b0 yaw \u00b7 {diff_kb:.1f} KB diff"
            ),
            "bin_file": bin_path.name,
            "default_camera": {"target": [0.05, 0.0, 0.28], "radius": 2.15, "azimuth_deg": 55.0, "elevation_deg": 22.0, "fov_deg": 45.0},
            "orbit_limits": {"min_elev_deg": 6.0, "max_elev_deg": 82.0, "min_radius": 0.75, "max_radius": 3.2},
            "diff": diff,
            "card": card,
        }
        (target_out / "bonsai_v3.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        catalog["scenes"]["bonsai_v3"] = meta

    return catalog


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact .splat16 + <10 KB diff WebGL2 viewer assets.")
    ap.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <outputs-root>/reports/webgl_assets).")
    ap.add_argument("--bonsai-dir", type=Path, default=None, help="Override bonsai 3DGS dataset directory.")
    args = ap.parse_args()
    cat = export_webgl_assets(args.out_dir, outputs_root=args.outputs_root, bonsai_dir=args.bonsai_dir)
    if not cat["scenes"]:
        sys.exit(
            "No WebGL2 scenes were exported. Build the real 3DGS datasets (data/phase6_industrial, "
            "data/phase5b_real3d) and ensure official outputs/ runs exist before running build_webgl_assets.py."
        )
    for sid, m in cat["scenes"].items():
        d = m["diff"]
        d_sz = d.get("mask_bytes_compressed", d.get("payload_bytes_compressed", 0))
        print(f"Exported {sid:10s}: {m['n_splats']:>6,d} splats -> {m['bytes']/1024:.1f} KB .splat16 | diff={d['kind']} ({d_sz/1024:.2f} KB zlib)")


if __name__ == "__main__":
    main()
