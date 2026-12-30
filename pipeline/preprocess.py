"""Non-destructive preprocessing, auto-orientation, deskew, border crop, and print diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import YUNET_MODEL_PATH
from .manifest import get_photo_dir, load_manifest, save_manifest

# Suppress harmless OpenCV 5 graph-engine backend warnings
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass


def detect_faces_with_landmarks(
    bgr: np.ndarray,
    score_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Detect upright faces and 5-point landmarks using OpenCV YuNet (FaceDetectorYN)."""
    if not YUNET_MODEL_PATH.exists() or not hasattr(cv2, "FaceDetectorYN"):
        return []

    h, w = bgr.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL_PATH),
        "",
        (sw, sh),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=50,
    )
    _, raw = detector.detect(small)
    # Fallback for heavily embossed honeycomb/silk photo paper where repeating dot texture hides faces from YuNet
    if raw is None or len(raw) == 0:
        smooth = cv2.GaussianBlur(small, (5, 5), 0)
        _, raw = detector.detect(smooth)
    if raw is None or len(raw) == 0:
        return []

    results: list[dict[str, Any]] = []
    inv = 1.0 / scale
    for row in raw:
        x, y, fw, fh = row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv
        re_x, re_y = row[4] * inv, row[5] * inv
        le_x, le_y = row[6] * inv, row[7] * inv
        nose_x, nose_y = row[8] * inv, row[9] * inv
        rm_x, rm_y = row[10] * inv, row[11] * inv
        lm_x, lm_y = row[12] * inv, row[13] * inv
        score = float(row[14])

        # Verify upright facial landmark order: eyes above mouth
        eye_y = 0.5 * (re_y + le_y)
        mouth_y = 0.5 * (rm_y + lm_y)
        is_upright = bool(eye_y < nose_y < mouth_y)

        # Clamp bounding box to image bounds
        bx0 = max(0, int(round(x)))
        by0 = max(0, int(round(y)))
        bx1 = min(w, int(round(x + fw)))
        by1 = min(h, int(round(y + fh)))
        if bx1 <= bx0 or by1 <= by0:
            continue

        results.append(
            {
                "box_px": [bx0, by0, bx1 - bx0, by1 - by0],
                "score": round(score, 4),
                "upright_landmarks": is_upright,
                "landmarks": {
                    "right_eye": [round(float(re_x), 1), round(float(re_y), 1)],
                    "left_eye": [round(float(le_x), 1), round(float(le_y), 1)],
                    "nose": [round(float(nose_x), 1), round(float(nose_y), 1)],
                    "right_mouth": [round(float(rm_x), 1), round(float(rm_y), 1)],
                    "left_mouth": [round(float(lm_x), 1), round(float(lm_y), 1)],
                },
            }
        )

    # Sort left-to-right, then top-to-bottom
    results.sort(key=lambda d: (d["box_px"][0], d["box_px"][1]))
    return results


def detect_faces(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return upright detected face boxes as (x, y, w, h)."""
    return [
        tuple(d["box_px"])  # type: ignore[misc]
        for d in detect_faces_with_landmarks(bgr, score_threshold=0.72)
        if d["upright_landmarks"]
    ]


def _rotate_90_cw(bgr: np.ndarray, degrees_cw: int) -> np.ndarray:
    deg = degrees_cw % 360
    if deg == 0:
        return bgr
    if deg == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Gross rotation must be 0, 90, 180, or 270; got {degrees_cw}")


def estimate_upright_rotation(bgr: np.ndarray) -> tuple[int, dict[int, int]]:
    """Test 0/90/180/270 deg CW rotations with YuNet + upright landmark check."""
    scores: dict[int, float] = {}
    counts: dict[int, int] = {}
    for deg in (0, 90, 180, 270):
        rot = _rotate_90_cw(bgr, deg)
        dets = [d for d in detect_faces_with_landmarks(rot, score_threshold=0.72) if d["upright_landmarks"]]
        counts[deg] = len(dets)
        # Weight by high-confidence detections squared so 4x 0.93 easily beats any stray false positive
        scores[deg] = sum(float(d["score"]) ** 3 for d in dets)

    best_deg = max(scores, key=lambda d: scores[d])
    if counts[best_deg] == 0:
        return 0, counts
    return best_deg, counts


def _find_outer_paper_contour(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Segment the physical photo paper from the surrounding scanner bed margin."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 1400.0 / max(h, w))
    small = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    smooth = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Sample thin 1.5% strip along all 4 outer edges of the raw scan (scanner lid safety margin)
    bw = max(6, int(round(min(sh, sw) * 0.018)))
    border_pixels = np.concatenate(
        [
            lab[:bw, :, :].reshape(-1, 3),
            lab[-bw:, :, :].reshape(-1, 3),
            lab[:, :bw, :].reshape(-1, 3),
            lab[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)
    bg_mad = float(np.median(np.linalg.norm(border_pixels - bg_lab, axis=1)))

    dl = lab[:, :, 0] - bg_lab[0]
    da = (lab[:, :, 1] - bg_lab[1]) * 1.8
    db = (lab[:, :, 2] - bg_lab[2]) * 1.8
    delta_e = np.sqrt(dl * dl + da * da + db * db)

    thresh = max(8.5, min(24.0, bg_mad * 4.5 + 5.5))
    mask = (delta_e > thresh).astype(np.uint8) * 255

    # Also include strong paper-edge gradients so white paper edges on white lid stay connected
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 75)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    combined = cv2.bitwise_or(mask, edges)

    k_close = max(9, int(round(min(sh, sw) * 0.025)) | 1)
    k_open = max(5, int(round(min(sh, sw) * 0.008)) | 1)
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close)))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open)))

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback to entire frame
        full_cnt = np.array([[[0, 0]], [[w - 1, 0]], [[w - 1, h - 1]], [[0, h - 1]]], dtype=np.int32)
        return full_cnt, bg_lab

    largest = max(contours, key=cv2.contourArea)
    # Rescale contour back to full resolution
    full_cnt = np.round(largest.astype(np.float64) / scale).astype(np.int32)
    return full_cnt, bg_lab


def _compute_fine_skew_deg(bgr: np.ndarray, outer_cnt: np.ndarray) -> float:
    """
    Estimate sub-degree skew angle in [-15, 15] deg strictly from the physical outer print contour
    (never from interior image content like diagonal curtains, roofs, or people).
    """
    h, w = bgr.shape[:2]
    scale = min(1.0, 1400.0 / max(h, w))
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    # Draw ONLY the outer paper boundary perimeter on a blank mask and fit Hough segments to its 4 edges
    cnt_small = np.round(outer_cnt.astype(np.float64) * scale).astype(np.int32)
    perim_mask = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(perim_mask, [cnt_small], -1, 255, thickness=2)

    min_len = int(min(sh, sw) * 0.22)
    lines = cv2.HoughLinesP(perim_mask, 1, np.pi / 720.0, threshold=50, minLineLength=min_len, maxLineGap=25)
    line_angles: list[tuple[float, float]] = []
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            length = math.hypot(dx, dy)
            ang = math.degrees(math.atan2(dy, dx))
            while ang <= -45.0:
                ang += 90.0
            while ang > 45.0:
                ang -= 90.0
            if abs(ang) <= 12.0:
                line_angles.append((ang, length))

    if line_angles:
        angs = np.array([a for a, _ in line_angles], dtype=np.float64)
        wts = np.array([l for _, l in line_angles], dtype=np.float64)
        order = np.argsort(angs)
        angs, wts = angs[order], wts[order]
        cum = np.cumsum(wts)
        med_ang = float(angs[np.searchsorted(cum, 0.5 * cum[-1])])
        inliers = np.abs(angs - med_ang) <= 1.2
        if np.any(inliers):
            refined = float(np.sum(angs[inliers] * wts[inliers]) / np.sum(wts[inliers]))
            return round(refined, 3)

    # Fallback: minAreaRect of the outer paper contour
    rect = cv2.minAreaRect(outer_cnt)
    (_, _), (rw, rh), angle = rect
    cand = angle if rw < rh else (angle - 90.0 if angle > 45.0 else angle)
    if cand < -45.0:
        cand += 90.0
    elif cand > 45.0:
        cand -= 90.0
    if abs(cand) <= 15.0:
        return round(float(cand), 3)
    return 0.0


def _rotate_fine(bgr: np.ndarray, angle_deg: float, bg_bgr: tuple[int, int, int]) -> np.ndarray:
    """Deskew by rotating by -angle_deg with Lanczos4 interpolation, expanding canvas minimally."""
    if abs(angle_deg) < 0.05:
        return bgr
    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    # Positive angle_deg means edges tilt downward to the right -> rotate CCW (+angle_deg in cv2.getRotationMatrix2D)
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    return cv2.warpAffine(
        bgr,
        M,
        (w, h),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_bgr,
    )


def _find_inner_photo_box(
    deskewed_bgr: np.ndarray,
    keep_border: bool = False,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """
    Find (outer_paper_box, inner_image_box) as (x0, y0, x1, y1) on the deskewed scan.
    Outer box trims the scanner lid; inner box also cleanly trims vintage cream/white
    (straight or scalloped) paper borders without walking into bright studio backdrops or skies.
    """
    h, w = deskewed_bgr.shape[:2]
    outer_cnt, _ = _find_outer_paper_contour(deskewed_bgr)
    ox, oy, ow, oh = cv2.boundingRect(outer_cnt)
    outer_box = (max(0, ox), max(0, oy), min(w, ox + ow), min(h, oy + oh))

    if keep_border:
        return outer_box, outer_box

    x0, y0, x1, y1 = outer_box
    paper = deskewed_bgr[y0:y1, x0:x1]
    ph, pw = paper.shape[:2]
    if ph < 64 or pw < 64:
        return outer_box, outer_box

    # Step 1: Compute inscribed physical paper rectangle from the outer paper contour mask.
    # For scalloped or slightly trapezoidal hand-cut prints, boundingRect leaves white scanner-lid
    # wedges and dark cut-edge shadows along angled edges; walking inward until >=92% of the central
    # span lies cleanly inside the paper contour skips those lid/cut-edge bands before border detection.
    cnt_shifted = outer_cnt.copy()
    cnt_shifted[:, :, 0] -= x0
    cnt_shifted[:, :, 1] -= y0
    paper_mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.drawContours(paper_mask, [cnt_shifted], -1, 255, thickness=-1)

    ix0, ix1 = int(pw * 0.14), int(pw * 0.86)
    iy0, iy1 = int(ph * 0.14), int(ph * 0.86)
    max_lid_y = int(round(ph * 0.08))
    max_lid_x = int(round(pw * 0.08))

    def _inscribed_offset(mask_strip: np.ndarray, max_off: int) -> int:
        cov = np.mean(mask_strip > 0, axis=1)
        hits = np.where(cov >= 0.94)[0]
        if len(hits) == 0:
            return 0
        # Add a tiny 0.4% margin past the cut/scallop edge shadow to land cleanly on paper surface
        extra = max(4, int(round(len(cov) * 0.05)))
        return min(max_off, int(hits[0]) + extra)

    lid_top = _inscribed_offset(paper_mask[:max_lid_y, ix0:ix1], max_lid_y)
    lid_bot = _inscribed_offset(paper_mask[ph - 1 : ph - 1 - max_lid_y : -1, ix0:ix1], max_lid_y)
    lid_left = _inscribed_offset(paper_mask[iy0:iy1, :max_lid_x].T, max_lid_x)
    lid_right = _inscribed_offset(paper_mask[iy0:iy1, pw - 1 : pw - 1 - max_lid_x : -1].T, max_lid_x)

    # Work inside the inscribed paper rectangle for vintage white/cream border detection
    px0 = lid_left
    py0 = lid_top
    px1 = pw - lid_right
    py1 = ph - lid_bot
    if (px1 - px0) < pw * 0.75 or (py1 - py0) < ph * 0.75:
        px0, py0, px1, py1 = 0, 0, pw, ph

    inscribed = paper[py0:py1, px0:px1]
    ih, iw = inscribed.shape[:2]
    gray = cv2.cvtColor(inscribed, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab_b = cv2.cvtColor(inscribed, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32) - 128.0

    # Scan inward from each inscribed paper edge for a flat, bright paper-border plateau
    # followed by a distinct drop into the photograph image area (up to 22% vertically for
    # vintage postcard-style wide bottom margins, 14% horizontally).
    max_trim_y = int(round(ih * 0.22))
    max_trim_x = int(round(iw * 0.14))
    sx0, sx1 = int(iw * 0.14), int(iw * 0.86)
    sy0, sy1 = int(ih * 0.14), int(ih * 0.86)

    def _find_border_trim(g_strip: np.ndarray, b_strip: np.ndarray, max_trim: int) -> int:
        """
        g_strip, b_strip have shape (max_trim, span_len), ordered from inscribed paper edge inward.
        Locks onto the exact paper-border plateau brightness/color so a darker uniform studio
        backdrop right next to the border is NEVER mistaken for paper border.
        """
        if max_trim < 12:
            return 0
        meds = np.median(g_strip, axis=1)
        p15s = np.percentile(g_strip, 15, axis=1)
        p85s = np.percentile(g_strip, 85, axis=1)
        iqrs = p85s - p15s
        med_bs = np.median(b_strip, axis=1)

        # Find the initial bright, uniform paper-border band near the outer edge (within first ~40 px / 2.5%)
        probe_limit = max(12, min(80, int(round(max_trim * 0.18))))
        cand_mask = (meds[:probe_limit] >= 182.0) & (p15s[:probe_limit] >= 162.0) & (iqrs[:probe_limit] <= 26.0)
        cand_idx = np.where(cand_mask)[0]
        if len(cand_idx) < 4:
            # No bright uniform paper border on this edge
            return 0

        # Sample the plateau reference right after entering the uniform paper border
        start_i = int(cand_idx[0])
        sample_end = min(probe_limit, start_i + max(10, probe_limit // 2))
        ref_slice = cand_idx[(cand_idx >= start_i) & (cand_idx < sample_end)]
        if len(ref_slice) < 4:
            return 0

        ref_g = float(np.median(meds[ref_slice]))
        ref_iqr = float(np.median(iqrs[ref_slice]))
        ref_b = float(np.median(med_bs[ref_slice]))

        # A line belongs to the same paper-border plateau ONLY if its brightness, lower percentile,
        # flatness, and paper-base b* color match the border plateau tightly.
        iqr_tol = max(24.0, ref_iqr * 2.3 + 4.0)
        is_same_plateau = (
            (meds >= ref_g - 9.5)
            & (meds <= ref_g + 16.0)
            & (p15s >= ref_g - 20.0)
            & (iqrs <= iqr_tol)
            & (np.abs(med_bs - ref_b) <= 6.0)
        )

        # Allow jumping across a tiny local speck/shadow crease (<= 0.5% of edge, max 14 px)
        max_gap = max(4, min(14, int(round(max_trim * 0.04))))
        last_border = start_i
        gap_run = 0
        for idx in range(start_i, max_trim):
            if is_same_plateau[idx]:
                last_border = idx
                gap_run = 0
            else:
                gap_run += 1
                if gap_run > max_gap:
                    break

        # Guard against a borderless photo with a bright uniform sky/wall touching the edge:
        # if the plateau never ended before max_trim - max_gap, it is photo background, not a border!
        if last_border >= max_trim - max_gap - 2:
            return 0

        # Confirm a real boundary transition right after last_border (at least a modest drop in medG or p15G)
        after_s = min(max_trim - 1, last_border + 2)
        after_e = min(max_trim, last_border + max(10, int(round(max_trim * 0.08))))
        if after_e > after_s:
            drop_med = ref_g - float(np.median(meds[after_s:after_e]))
            drop_p15 = ref_g - float(np.median(p15s[after_s:after_e]))
            if drop_med < 8.0 and drop_p15 < 16.0:
                return 0

        return last_border + 1

    top_trim = _find_border_trim(gray[:max_trim_y, sx0:sx1], lab_b[:max_trim_y, sx0:sx1], max_trim_y)
    bot_trim = _find_border_trim(
        gray[ih - 1 : ih - 1 - max_trim_y : -1, sx0:sx1],
        lab_b[ih - 1 : ih - 1 - max_trim_y : -1, sx0:sx1],
        max_trim_y,
    )
    left_trim = _find_border_trim(gray[sy0:sy1, :max_trim_x].T, lab_b[sy0:sy1, :max_trim_x].T, max_trim_x)
    right_trim = _find_border_trim(
        gray[sy0:sy1, iw - 1 : iw - 1 - max_trim_x : -1].T,
        lab_b[sy0:sy1, iw - 1 : iw - 1 - max_trim_x : -1].T,
        max_trim_x,
    )

    # Small safety inset (~0.35% of dimension, min 4 px) on sides where a paper border was trimmed
    # so the soft anti-aliased transition of the cream border leaves zero white sliver.
    inset_y = max(4, int(round(ih * 0.0035)))
    inset_x = max(4, int(round(iw * 0.0035)))
    if top_trim > 0:
        top_trim += inset_y
    if bot_trim > 0:
        bot_trim += inset_y
    if left_trim > 0:
        left_trim += inset_x
    if right_trim > 0:
        right_trim += inset_x

    nx0 = x0 + px0 + left_trim
    ny0 = y0 + py0 + top_trim
    nx1 = x0 + px1 - right_trim
    ny1 = y0 + py1 - bot_trim

    # Guard against degenerate crop
    if (nx1 - nx0) < pw * 0.65 or (ny1 - ny0) < ph * 0.65:
        return outer_box, outer_box

    return outer_box, (nx0, ny0, nx1, ny1)


def analyze_print_diagnostics(bgr: np.ndarray, dpi: int | None = None) -> dict[str, Any]:
    """Measure deterministic physical print traits: B&W vs color, dye cast, grain, scratches, texture, clipping."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # 1. Dynamic range & clipping check
    highlight_clip_pct = round(float(np.mean(gray >= 253) * 100.0), 3)
    shadow_clip_pct = round(float(np.mean(gray <= 2) * 100.0), 3)
    p01, p05, p50, p95, p99 = [round(float(x), 1) for x in np.percentile(gray, [1, 5, 50, 95, 99])]

    # 2. B&W / Sepia vs Faded/Vivid Analog Color classification in CIELAB
    # Ignore 3% outer edge to avoid any border remnant biasing color stats
    my, mx = max(1, int(h * 0.03)), max(1, int(w * 0.03))
    inner = bgr[my : h - my, mx : w - mx]
    # Subsample to ~800px for fast exact stats
    scale = min(1.0, 800.0 / max(inner.shape[:2]))
    small = cv2.resize(inner, (max(1, int(inner.shape[1] * scale)), max(1, int(inner.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0

    mean_a = float(np.mean(a_ch))
    mean_b = float(np.mean(b_ch))
    std_a = float(np.std(a_ch))
    std_b = float(np.std(b_ch))

    # Regress out luminance-dependent yellowing/sepia curve a(L), b(L) (quadratic fit).
    # Aged silver-gelatin B&W prints have yellow paper base in highlights and neutral silver in shadows,
    # so (a*, b*) follows a 1D function of L* with almost zero perpendicular hue spread!
    l_flat = l_ch.ravel().astype(np.float64) / 255.0
    a_flat = a_ch.ravel().astype(np.float64)
    b_flat = b_ch.ravel().astype(np.float64)
    pa = np.polyfit(l_flat, a_flat, 2)
    pb = np.polyfit(l_flat, b_flat, 2)
    a_resid = a_flat - np.polyval(pa, l_flat)
    b_resid = b_flat - np.polyval(pb, l_flat)
    chroma_residual = np.sqrt(a_resid ** 2 + b_resid ** 2)
    chroma_p95 = float(np.percentile(chroma_residual, 95))
    chroma_mean = float(np.mean(chroma_residual))

    if chroma_p95 < 3.2 and chroma_mean < 1.5:
        if math.hypot(mean_a, mean_b) > 3.0:
            detected_type = "bw_yellowed_or_sepia"
        else:
            detected_type = "bw_neutral"
    elif chroma_p95 < 12.0:
        detected_type = "faded_analog_color"
    else:
        detected_type = "analog_color"

    cast_parts: list[str] = []
    if mean_a > 3.0:
        cast_parts.append("magenta/red")
    elif mean_a < -3.0:
        cast_parts.append("green/cyan")
    if mean_b > 3.5:
        cast_parts.append("warm/yellow")
    elif mean_b < -3.5:
        cast_parts.append("cool/blue")
    color_cast_desc = " + ".join(cast_parts) if cast_parts else "neutral"

    # 3. Analog grain / noise estimation (Immerkaer fast noise variance estimator on full-res center crop)
    cy0, cy1 = int(h * 0.2), int(h * 0.8)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    center_gray = gray[cy0:cy1, cx0:cx1].astype(np.float32)
    # Limit to max 1600x1600 for fast execution
    if max(center_gray.shape) > 1600:
        s2 = 1600.0 / max(center_gray.shape)
        center_gray = cv2.resize(center_gray, (int(center_gray.shape[1] * s2), int(center_gray.shape[0] * s2)), interpolation=cv2.INTER_AREA)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(center_gray, cv2.CV_32F, kernel)
    noise_sigma = float(np.median(np.abs(conv)) * math.sqrt(math.pi / 2.0) / (6.0 * 0.6745))

    # 4. Dust / scratch impulse density (morphological top-hat & black-hat)
    k_imp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    g_u8 = center_gray.astype(np.uint8)
    tophat = cv2.morphologyEx(g_u8, cv2.MORPH_TOPHAT, k_imp)
    blackhat = cv2.morphologyEx(g_u8, cv2.MORPH_BLACKHAT, k_imp)
    bright_dust_pct = round(float(np.mean(tophat > 28) * 100.0), 3)
    dark_speck_pct = round(float(np.mean(blackhat > 28) * 100.0), 3)

    # 5. Periodic embossed / silk paper texture check via 2D FFT off-axis peak energy
    patch_size = min(512, center_gray.shape[0], center_gray.shape[1])
    py0 = (center_gray.shape[0] - patch_size) // 2
    px0 = (center_gray.shape[1] - patch_size) // 2
    patch = center_gray[py0 : py0 + patch_size, px0 : px0 + patch_size]
    win = np.outer(np.hanning(patch_size), np.hanning(patch_size))
    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((patch - np.mean(patch)) * win))))
    yy, xx = np.ogrid[:patch_size, :patch_size]
    r = np.sqrt((yy - patch_size / 2) ** 2 + (xx - patch_size / 2) ** 2)
    # Periodic paper weave shows sharp peaks in mid-high spatial frequencies away from DC & axes
    mid_ring = (r >= patch_size * 0.08) & (r <= patch_size * 0.42)
    off_axes = (np.abs(yy - patch_size / 2) > 6) & (np.abs(xx - patch_size / 2) > 6)
    ring_vals = fft_mag[mid_ring & off_axes]
    fft_peak_ratio = float((np.percentile(ring_vals, 99.9) - np.median(ring_vals)) / (np.std(ring_vals) + 1e-6)) if len(ring_vals) else 0.0
    textured_paper_likely = bool(fft_peak_ratio > 6.5)

    # 6. Face detection (boxes + 5-point landmarks)
    face_dets = [d for d in detect_faces_with_landmarks(bgr, score_threshold=0.72) if d["upright_landmarks"]]
    faces = [tuple(d["box_px"]) for d in face_dets]

    return {
        "image_size_px": [int(w), int(h)],
        "aspect_ratio": round(w / float(h), 4),
        "dpi": dpi,
        "detected_type": detected_type,
        "color_cast": color_cast_desc,
        "lab_stats": {
            "mean_a": round(mean_a, 2),
            "mean_b": round(mean_b, 2),
            "std_a": round(std_a, 2),
            "std_b": round(std_b, 2),
            "residual_chroma_mean": round(chroma_mean, 2),
            "residual_chroma_p95": round(chroma_p95, 2),
        },
        "tone_percentiles_gray": {"p01": p01, "p05": p05, "p50": p50, "p95": p95, "p99": p99},
        "highlight_clip_pct": highlight_clip_pct,
        "shadow_clip_pct": shadow_clip_pct,
        "grain_noise_sigma": round(noise_sigma, 2),
        "bright_dust_scratch_pct": bright_dust_pct,
        "dark_speck_pct": dark_speck_pct,
        "fft_periodic_texture_zscore": round(fft_peak_ratio, 2),
        "textured_paper_likely": textured_paper_likely,
        "faces_detected": len(faces),
        "face_boxes_px": [[int(x), int(y), int(fw), int(fh)] for (x, y, fw, fh) in faces],
        "faces": face_dets,
    }


def preprocess_photo(
    photo_id: str,
    rotate_cw: int | None = None,
    keep_border: bool = False,
    manual_crop: tuple[int, int, int, int] | None = None,
    skip_deskew: bool = False,
) -> dict[str, Any]:
    """Run non-destructive preprocessing on photos/<photo_id>/01_raw.png -> 02_cropped.png."""
    photo_dir = get_photo_dir(photo_id)
    m = load_manifest(photo_dir)
    raw_name = m.get("scan", {}).get("raw_file", "01_raw.png")
    raw_path = photo_dir / raw_name
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw scan not found: {raw_path}")

    dpi = m.get("scan", {}).get("dpi")
    bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"OpenCV failed to read {raw_path}")

    # 1. Gross 90-degree upright orientation
    if rotate_cw is None:
        gross_deg, rot_face_counts = estimate_upright_rotation(bgr)
        orientation_mode = "auto_face_detection"
    else:
        gross_deg = rotate_cw % 360
        rot_face_counts = {}
        orientation_mode = "manual"

    oriented = _rotate_90_cw(bgr, gross_deg)

    # 2. Fine sub-degree deskew
    outer_cnt_pre, bg_lab = _find_outer_paper_contour(oriented)
    # Convert median Lab background back to BGR for clean border fill during rotation
    bg_bgr_arr = cv2.cvtColor(np.uint8([[np.clip(bg_lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
    bg_bgr = (int(bg_bgr_arr[0]), int(bg_bgr_arr[1]), int(bg_bgr_arr[2]))

    if skip_deskew:
        fine_skew_deg = 0.0
        deskewed = oriented
    else:
        fine_skew_deg = _compute_fine_skew_deg(oriented, outer_cnt_pre)
        deskewed = _rotate_fine(oriented, fine_skew_deg, bg_bgr)

    # 3. Clean border crop
    if manual_crop is not None:
        outer_box = manual_crop
        inner_box = manual_crop
    else:
        outer_box, inner_box = _find_inner_photo_box(deskewed, keep_border=keep_border)

    x0, y0, x1, y1 = inner_box
    cropped = deskewed[y0:y1, x0:x1]

    # Save visual crop verification overlay (downscaled to ~1400px for fast inspection)
    debug_vis = deskewed.copy()
    ox0, oy0, ox1, oy1 = outer_box
    cv2.rectangle(debug_vis, (ox0, oy0), (ox1, oy1), (255, 180, 0), 4)
    cv2.rectangle(debug_vis, (x0, y0), (x1, y1), (40, 230, 40), 5)
    dh, dw = debug_vis.shape[:2]
    dscale = min(1.0, 1400.0 / max(dh, dw))
    debug_small = cv2.resize(debug_vis, (int(dw * dscale), int(dh * dscale)), interpolation=cv2.INTER_AREA)
    debug_path = photo_dir / "02_crop_debug.png"
    cv2.imwrite(str(debug_path), debug_small)

    # Save lossless 02_cropped.png with DPI metadata intact
    cropped_path = photo_dir / "02_cropped.png"
    rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    pil_im = Image.fromarray(rgb)
    save_kwargs: dict[str, Any] = {"format": "PNG", "compress_level": 3}
    if dpi:
        save_kwargs["dpi"] = (int(dpi), int(dpi))
    pil_im.save(cropped_path, **save_kwargs)

    # 4. Measure physical print diagnostics on the clean cropped master
    diagnostics = analyze_print_diagnostics(cropped, dpi=dpi)

    # Update manifest
    m["preprocess"] = {
        "cropped_file": "02_cropped.png",
        "crop_debug_file": "02_crop_debug.png",
        "gross_rotation_cw_deg": gross_deg,
        "orientation_mode": orientation_mode,
        "rotation_face_counts": {str(k): v for k, v in rot_face_counts.items()},
        "fine_deskew_deg": fine_skew_deg,
        "keep_border": keep_border,
        "outer_paper_box_px": list(outer_box),
        "inner_crop_box_px": list(inner_box),
        "diagnostics": diagnostics,
    }
    save_manifest(photo_dir, m)

    return {
        "ok": True,
        "photo_id": photo_id,
        "cropped_png": str(cropped_path),
        "crop_debug_png": str(debug_path),
        "gross_rotation_cw_deg": gross_deg,
        "fine_deskew_deg": fine_skew_deg,
        "diagnostics": diagnostics,
    }


def build_linear_contrast_prep(
    photo_id: str,
    low_pct: float = 0.2,
    high_pct: float = 99.8,
    out_min: float = 6.0,
    out_max: float = 246.0,
    strength: float = 1.0,
) -> dict[str, Any]:
    """
    Create a purely mathematical linear levels-stretched working input (02_prepped_input.png)
    from 02_cropped.png with ZERO ML, ZERO denoising, and ZERO sharpening.
    `strength=1.0` (default) gives Nano Banana maximum contrast clarity to remove 100% of
    grain/scratches and capture fine details in 1 single call; pair with gentle 1D tone finish after.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    photo_dir = get_photo_dir(photo_id)
    m = load_manifest(photo_dir)
    cropped_name = m.get("preprocess", {}).get("cropped_file", "02_cropped.png")
    cropped_path = photo_dir / cropped_name
    if not cropped_path.exists():
        raise FileNotFoundError(f"Cropped original not found: {cropped_path}")

    bgr = cv2.imread(str(cropped_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read {cropped_path}")

    detected_type = m.get("preprocess", {}).get("diagnostics", {}).get("detected_type", "analog_color")
    h, w = bgr.shape[:2]
    # Compute percentiles on inner 94% so any edge pixel doesn't skew black/white points
    my, mx = max(1, int(h * 0.03)), max(1, int(w * 0.03))
    arr = bgr.astype(np.float32)

    if detected_type in ("bw_neutral", "bw_yellowed_or_sepia"):
        # Yellowed paper stains sit mostly in Blue; 0.35*R + 0.55*G + 0.10*B gives cleanest silver detail
        lum = 0.10 * arr[:, :, 0] + 0.55 * arr[:, :, 1] + 0.35 * arr[:, :, 2]
        inner_lum = lum[my : h - my, mx : w - mx]
        lo = float(np.percentile(inner_lum, low_pct))
        hi = float(np.percentile(inner_lum, high_pct))
        span = max(hi - lo, 1.0)
        full_stretched = np.clip((lum - lo) / span * (out_max - out_min) + out_min, 0.0, 255.0)
        blended = np.clip((1.0 - strength) * lum + strength * full_stretched, 0.0, 255.0)
        out_u8 = blended.astype(np.uint8)
        out_bgr = cv2.merge([out_u8, out_u8, out_u8])
        eff_gain = 1.0 + strength * (((out_max - out_min) / span) - 1.0)
        stats = {
            "mode": "bw_neutral_gentle_linear_levels",
            "strength": round(strength, 3),
            "input_percentiles": {"low": round(lo, 2), "high": round(hi, 2)},
            "effective_gain_factor": round(eff_gain, 3),
        }
    else:
        inner = arr[my : h - my, mx : w - mx]
        # Per-channel linear stretch
        per_ch = np.empty_like(arr)
        ch_bounds = {}
        for c, cname in enumerate(("B", "G", "R")):
            lo_c = float(np.percentile(inner[:, :, c], low_pct))
            hi_c = float(np.percentile(inner[:, :, c], high_pct))
            span_c = max(hi_c - lo_c, 1.0)
            per_ch[:, :, c] = np.clip((arr[:, :, c] - lo_c) / span_c * (out_max - out_min) + out_min, 0.0, 255.0)
            ch_bounds[cname] = {"low": round(lo_c, 2), "high": round(hi_c, 2)}
        # Linked global stretch preserves original color ratios
        lo_g = float(np.percentile(inner, low_pct))
        hi_g = float(np.percentile(inner, high_pct))
        span_g = max(hi_g - lo_g, 1.0)
        linked = np.clip((arr - lo_g) / span_g * (out_max - out_min) + out_min, 0.0, 255.0)
        full_stretched = np.clip(0.75 * per_ch + 0.25 * linked, 0.0, 255.0)
        out_bgr = np.clip((1.0 - strength) * arr + strength * full_stretched, 0.0, 255.0).astype(np.uint8)
        stats = {
            "mode": "color_gentle_linear_levels",
            "strength": round(strength, 3),
            "channel_bounds": ch_bounds,
            "global_bounds": {"low": round(lo_g, 2), "high": round(hi_g, 2)},
        }

    out_path = photo_dir / "02_prepped_input.png"
    dpi = m.get("scan", {}).get("dpi")
    pil_im = Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB))
    save_kw: dict[str, Any] = {"format": "PNG", "compress_level": 3}
    if dpi:
        save_kw["dpi"] = (int(dpi), int(dpi))
    pil_im.save(out_path, **save_kw)

    out_gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY)
    out_pcts = [round(float(x), 1) for x in np.percentile(out_gray, [1, 5, 50, 95, 99])]
    stats["output_percentiles_gray"] = dict(zip(["p01", "p05", "p50", "p95", "p99"], out_pcts))

    m.setdefault("preprocess", {})["linear_prep_file"] = out_path.name
    m["preprocess"]["linear_prep_stats"] = stats
    save_manifest(photo_dir, m)

    return {
        "ok": True,
        "photo_id": photo_id,
        "prepped_png": str(out_path),
        "stats": stats,
    }
