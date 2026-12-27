"""Image quality and splat parameter-diff evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from splat_space.gs2d.scene import SplatScene2D


@dataclass(frozen=True)
class ImageMetrics:
    """Standard visual reconstruction metrics between two [0, 1] RGB images."""

    mse: float
    l1: float
    psnr: float
    ssim: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class SplatDiffReport:
    """Exact accounting of how many splats and raw float parameters changed."""

    n_before: int
    n_after: int
    n_added: int
    n_removed: int
    n_params_before: int
    n_params_after: int
    n_params_changed: int
    pct_params_changed: float
    max_abs_delta: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DefectRecoveryMetrics:
    """Precision/recall/F1 measuring how accurately defective splats were targeted and repaired."""

    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    localization_precision: float | None = None
    localization_recall: float | None = None
    localization_f1: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



def compute_mse(img_a: np.ndarray, img_b: np.ndarray) -> float:
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def compute_l1(img_a: np.ndarray, img_b: np.ndarray) -> float:
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} vs {b.shape}")
    return float(np.mean(np.abs(a - b)))


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray, max_val: float = 1.0) -> float:
    mse = compute_mse(img_a, img_b)
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((max_val * max_val) / mse))


def compute_mse_reduction_ratio(before_mse: float, after_mse: float) -> float:
    """Fraction of initial MSE removed (`1.0` = exact recovery, `0.0` = noop, `<0` = worse).

    Avoids the `100.0 dB` exact-recovery PSNR cliff when aggregating across episodes.
    """
    b = float(before_mse)
    a = float(after_mse)
    if b <= 1e-12:
        return 1.0 if a <= 1e-12 else -a / 1e-4
    return float((b - a) / b)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray, sigma: float = 1.5) -> float:
    """Compute mean RGB Structural Similarity Index (Wang et al. 2004)."""
    a = np.asarray(img_a, dtype=np.float64)
    b = np.asarray(img_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match, got {a.shape} vs {b.shape}")

    c1 = 0.01**2
    c2 = 0.03**2

    if a.ndim == 2:
        channels_a = [a]
        channels_b = [b]
    elif a.ndim == 3:
        channels_a = [a[..., ch] for ch in range(a.shape[2])]
        channels_b = [b[..., ch] for ch in range(b.shape[2])]
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {a.shape}")

    scores: list[float] = []
    for xa, xb in zip(channels_a, channels_b, strict=True):
        mu_a = gaussian_filter(xa, sigma=sigma)
        mu_b = gaussian_filter(xb, sigma=sigma)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b

        sig_a2 = np.maximum(gaussian_filter(xa * xa, sigma=sigma) - mu_a2, 0.0)
        sig_b2 = np.maximum(gaussian_filter(xb * xb, sigma=sigma) - mu_b2, 0.0)
        sig_ab = gaussian_filter(xa * xb, sigma=sigma) - mu_ab

        num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
        den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
        scores.append(float(np.mean(num / den)))

    return float(np.mean(scores))


def compute_image_metrics(img_a: np.ndarray, img_b: np.ndarray) -> ImageMetrics:
    return ImageMetrics(
        mse=compute_mse(img_a, img_b),
        l1=compute_l1(img_a, img_b),
        psnr=compute_psnr(img_a, img_b),
        ssim=compute_ssim(img_a, img_b),
    )


def _match_unchanged_rows(
    arr_before: np.ndarray,
    arr_after: np.ndarray,
    atol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one tolerance matching (L_inf <= atol) avoiding grid-boundary rounding errors.

    Returns `(matched_before_mask, matched_after_mask)` boolean arrays.
    """
    nb = arr_before.shape[0]
    na = arr_after.shape[0]
    matched_b = np.zeros(nb, dtype=bool)
    matched_a = np.zeros(na, dtype=bool)
    if nb == 0 or na == 0:
        return matched_b, matched_a

    # Fast exact-index pass first (handles identical / mostly-unchanged arrays in O(N))
    min_n = min(nb, na)
    same_idx = np.max(np.abs(arr_before[:min_n] - arr_after[:min_n]), axis=1) <= atol
    matched_b[:min_n] = same_idx
    matched_a[:min_n] = same_idx

    unmatched_b_idx = np.flatnonzero(~matched_b)
    unmatched_a_idx = np.flatnonzero(~matched_a)
    if len(unmatched_b_idx) == 0 or len(unmatched_a_idx) == 0:
        return matched_b, matched_a

    # Fast spatial-indexed L_inf matching on remaining rows (O(N log N) even at N=50,000!)
    b_rem = arr_before[unmatched_b_idx]
    a_rem = arr_after[unmatched_a_idx]
    used_a = np.zeros(len(unmatched_a_idx), dtype=bool)
    tree = cKDTree(a_rem[:, :2])
    cand_lists = tree.query_ball_point(b_rem[:, :2], r=max(atol * 2.0, 1e-6))
    for bi, cands in enumerate(cand_lists):
        if not cands:
            continue
        row = b_rem[bi]
        best_ai = -1
        best_d = atol + 1.0
        for ai in cands:
            if used_a[ai]:
                continue
            d = float(np.max(np.abs(a_rem[ai] - row)))
            if d <= atol and d < best_d:
                best_d = d
                best_ai = ai
        if best_ai >= 0:
            used_a[best_ai] = True
            matched_b[unmatched_b_idx[bi]] = True
            matched_a[unmatched_a_idx[best_ai]] = True

    return matched_b, matched_a


def compute_splat_diff(
    before: SplatScene2D,
    after: SplatScene2D,
    atol: float = 1e-6,
) -> SplatDiffReport:
    """Compute exact parameter diff statistics between two 2DGS scenes (including background)."""
    arr_before = before.to_array().astype(np.float64, copy=False)
    arr_after = after.to_array().astype(np.float64, copy=False)
    bg_delta = np.abs(
        np.asarray(after.background, dtype=np.float64)
        - np.asarray(before.background, dtype=np.float64)
    )
    bg_changed = int(np.sum(bg_delta > atol))
    bg_max_delta = float(bg_delta.max()) if bg_changed > 0 else 0.0

    n_before = before.n_splats
    n_after = after.n_splats
    n_params_before = before.n_params
    n_params_after = after.n_params
    denom = max(n_params_before, n_params_after, 1)

    if n_before == n_after:
        if n_before == 0:
            return SplatDiffReport(
                0,
                0,
                0,
                0,
                0,
                0,
                bg_changed,
                100.0 * bg_changed / 3.0 if bg_changed else 0.0,
                bg_max_delta,
            )
        delta = np.abs(arr_after - arr_before)
        changed = int(np.sum(delta > atol)) + bg_changed
        max_delta = max(float(delta.max()), bg_max_delta)
        return SplatDiffReport(
            n_before=n_before,
            n_after=n_after,
            n_added=0,
            n_removed=0,
            n_params_before=n_params_before,
            n_params_after=n_params_after,
            n_params_changed=changed,
            pct_params_changed=min(100.0, 100.0 * changed / denom),
            max_abs_delta=max_delta,
        )

    matched_b, matched_a = _match_unchanged_rows(arr_before, arr_after, atol=atol)
    matched_rows = int(np.sum(matched_b))
    n_removed = n_before - matched_rows
    n_added = n_after - matched_rows
    changed_params = (n_removed + n_added) * 9 + bg_changed
    union_params = max((n_before + n_added) * 9 + (3 if bg_changed else 0), 1)

    # Compute true delta among unmatched pairs (not raw parameter magnitudes)
    rem_b = arr_before[~matched_b]
    rem_a = arr_after[~matched_a]
    if len(rem_b) > 0 and len(rem_a) > 0:
        # Exact nearest-neighbor L_inf delta via cKDTree (fast even at N=50,000!)
        nn_deltas, _ = cKDTree(rem_a).query(rem_b, p=np.inf)
        max_delta = max(float(np.max(nn_deltas)), bg_max_delta)
    else:
        max_delta = bg_max_delta

    return SplatDiffReport(
        n_before=n_before,
        n_after=n_after,
        n_added=n_added,
        n_removed=n_removed,
        n_params_before=n_params_before,
        n_params_after=n_params_after,
        n_params_changed=changed_params,
        pct_params_changed=min(100.0, 100.0 * changed_params / union_params),
        max_abs_delta=max_delta,
    )


def compute_defect_recovery_metrics(
    corrupted: SplatScene2D,
    edited: SplatScene2D,
    defect_mask: np.ndarray,
    atol: float = 1e-5,
    *,
    clean_scene: SplatScene2D | None = None,
    inplace_color_tol: float = 0.25,
) -> DefectRecoveryMetrics:
    """Score localization AND repair precision/recall/F1 on defective splats.

    - Uses exact L_inf tolerance matching (no grid-boundary rounding artifacts).
    - Separates pure localization (`localization_f1`: which rows were touched) from
      repair-validated `f1` (whether targeted defects were actually removed/repaired).
    - For additive defects (`clean_scene.n_splats < corrupted.n_splats`), a targeted
      defective splat only counts as a TP if it was removed or rendered invisible
      (`opacity <= 0.02`); merely perturbing its color/rotation fails validation.
    - For in-place defects (`clean_scene.n_splats == corrupted.n_splats` with matching
      means), targeted splats are matched one-to-one by geometry AND opacity, and only
      count as TP if RGB moved substantially closer to `clean_scene`.
    - For 0-defect clean controls, checks exact index-ordered equality (since front-to-back
      alpha compositing is order-sensitive) and background equality.
    """
    mask = np.asarray(defect_mask, dtype=bool)
    if mask.shape != (corrupted.n_splats,):
        raise ValueError(
            f"defect_mask shape {mask.shape} does not match corrupted.n_splats={corrupted.n_splats}"
        )

    arr_before = corrupted.to_array().astype(np.float64, copy=False)
    arr_after = edited.to_array().astype(np.float64, copy=False)

    # Clean-scene control (0 injected defects): order-sensitive exact check + background check
    if int(np.sum(mask)) == 0:
        bg_changed = not np.allclose(corrupted.background, edited.background, atol=atol)
        if corrupted.n_splats == edited.n_splats:
            if corrupted.n_splats == 0:
                fp_zero = 1 if bg_changed else 0
            else:
                changed_rows = np.max(np.abs(arr_after - arr_before), axis=1) > atol
                fp_zero = int(np.sum(changed_rows)) + (1 if bg_changed else 0)
            tn_zero = corrupted.n_splats - min(corrupted.n_splats, fp_zero)
        else:
            matched_b_c, matched_a_c = _match_unchanged_rows(arr_before, arr_after, atol=atol)
            fp_zero = int(np.sum(~matched_b_c)) + int(np.sum(~matched_a_c)) + (1 if bg_changed else 0)
            tn_zero = int(np.sum(matched_b_c))
        if fp_zero == 0:
            return DefectRecoveryMetrics(
                tp=0,
                fp=0,
                fn=0,
                tn=tn_zero,
                precision=1.0,
                recall=1.0,
                f1=1.0,
                localization_precision=1.0,
                localization_recall=1.0,
                localization_f1=1.0,
            )
        return DefectRecoveryMetrics(
            tp=0,
            fp=fp_zero,
            fn=0,
            tn=tn_zero,
            precision=0.0,
            recall=1.0,
            f1=0.0,
            localization_precision=0.0,
            localization_recall=1.0,
            localization_f1=0.0,
        )

    matched_b, matched_a = _match_unchanged_rows(arr_before, arr_after, atol=atol)
    targeted = ~matched_b
    n_unmatched_after = int(np.sum(~matched_a))
    rem_after = arr_after[~matched_a]

    # Pure localization metrics (did the agent touch the right splats?)
    loc_tp = int(np.sum(targeted & mask))
    fp_clean = int(np.sum(targeted & (~mask)))
    extra_added = max(0, n_unmatched_after - int(np.sum(targeted)))
    loc_fp = fp_clean + extra_added
    loc_fn = int(np.sum((~targeted) & mask))
    loc_prec = float(loc_tp / (loc_tp + loc_fp)) if (loc_tp + loc_fp) > 0 else 0.0
    loc_rec = float(loc_tp / (loc_tp + loc_fn)) if (loc_tp + loc_fn) > 0 else 0.0
    loc_f1 = (
        float(2.0 * loc_prec * loc_rec / (loc_prec + loc_rec))
        if (loc_prec + loc_rec) > 0
        else 0.0
    )

    # Validate repair quality per defect family
    valid_tp_mask = np.ones(corrupted.n_splats, dtype=bool)
    if clean_scene is not None and np.any(mask):
        is_inplace = (
            clean_scene.n_splats == corrupted.n_splats
            and np.allclose(clean_scene.means, corrupted.means, atol=1e-4)
        )
        is_additive = clean_scene.n_splats < corrupted.n_splats

        if is_inplace:
            # In-place defect (e.g. color_smear): one-to-one matching preserving geometry & opacity,
            # requiring genuine RGB restoration rather than soft-deletion or tiny nudges.
            clean_colors = clean_scene.colors.astype(np.float64)
            corr_colors = corrupted.colors.astype(np.float64)
            used_rem = np.zeros(len(rem_after), dtype=bool)
            for idx in np.flatnonzero(targeted & mask):
                if len(rem_after) == 0 or np.all(used_rem):
                    valid_tp_mask[idx] = False
                    continue
                geom_dist = np.max(np.abs(rem_after[:, :5] - arr_before[idx, :5][None, :]), axis=1)
                geom_dist[used_rem] = np.inf
                best_j = int(np.argmin(geom_dist))
                if geom_dist[best_j] > 0.05:
                    valid_tp_mask[idx] = False
                    continue
                # Prevent soft-deletion loophole via opacity zeroing
                op_before = float(arr_before[idx, 5])
                op_after = float(rem_after[best_j, 5])
                if abs(op_after - op_before) > 0.10 or op_after < 0.05:
                    valid_tp_mask[idx] = False
                    continue
                used_rem[best_j] = True
                repaired_rgb = rem_after[best_j, 6:9]
                err_before = float(np.linalg.norm(corr_colors[idx] - clean_colors[idx]))
                err_after = float(np.linalg.norm(repaired_rgb - clean_colors[idx]))
                # Must either land close to clean (<=0.20) or achieve >=35% error reduction within tol
                is_good = (err_after <= 0.20) or (
                    err_after <= inplace_color_tol and err_after <= err_before * 0.65
                )
                if not is_good:
                    valid_tp_mask[idx] = False

        elif is_additive:
            # Additive defect (floaters / glare_needles / semantic_intruder):
            # A targeted defect only counts as TP if removed or rendered invisible (opacity <= 0.02).
            # Merely nudging its RGB/rotation while keeping it visible fails validation.
            used_rem = np.zeros(len(rem_after), dtype=bool)
            for idx in np.flatnonzero(targeted & mask):
                if len(rem_after) == 0 or np.all(used_rem):
                    continue  # Cleanly deleted!
                geom_dist = np.max(np.abs(rem_after[:, :5] - arr_before[idx, :5][None, :]), axis=1)
                geom_dist[used_rem] = np.inf
                best_j = int(np.argmin(geom_dist))
                if geom_dist[best_j] <= 0.05:
                    used_rem[best_j] = True
                    op_after = float(rem_after[best_j, 5])
                    if op_after > 0.02:
                        valid_tp_mask[idx] = False

    tp = int(np.sum(targeted & mask & valid_tp_mask))
    bad_edit_on_defect = int(np.sum(targeted & mask & (~valid_tp_mask)))
    fp = fp_clean + extra_added + bad_edit_on_defect
    fn = int(np.sum((~targeted) & mask)) + bad_edit_on_defect
    tn = int(np.sum((~targeted) & (~mask)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return DefectRecoveryMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        localization_precision=loc_prec,
        localization_recall=loc_rec,
        localization_f1=loc_f1,
    )
