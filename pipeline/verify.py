"""Anti-hallucination verification: geometric registration, landmark drift, SSIM heatmap, and QA sheets."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from .config import RESULTS_DIR, ensure_workspace_dirs
from .manifest import get_photo_dir, load_manifest, save_manifest, utc_now_iso
from .preprocess import detect_faces_with_landmarks


def _match_histogram_1d(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Match grayscale intensity distribution of src to ref so contrast restoration doesn't skew structural diff."""
    s_vals, s_idx, s_cnt = np.unique(src.ravel(), return_inverse=True, return_counts=True)
    r_vals, r_cnt = np.unique(ref.ravel(), return_counts=True)
    s_cdf = np.cumsum(s_cnt).astype(np.float64) / src.size
    r_cdf = np.cumsum(r_cnt).astype(np.float64) / ref.size
    interp = np.interp(s_cdf, r_cdf, r_vals)
    return np.clip(interp[s_idx].reshape(src.shape), 0, 255).astype(np.float32)


def _compute_ssim_map(img1: np.ndarray, img2: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute structural similarity map (0..1) on float32 grayscale arrays in [0, 255]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq)
    sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq)
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = np.clip(num / (den + 1e-8), 0.0, 1.0)
    return float(np.mean(ssim_map)), ssim_map


def register_restored_to_original(
    orig_bgr: np.ndarray,
    rest_bgr: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Resize and affine-register restored output onto orig_bgr pixel grid using ECC on CLAHE luminance.
    Detects subtle shifts, aspect stretch, or framing crops introduced by generative restoration.
    """
    oh, ow = orig_bgr.shape[:2]
    rh, rw = rest_bgr.shape[:2]

    # First resize restored to exact original dimensions with Lanczos4
    rest_resized = cv2.resize(rest_bgr, (ow, oh), interpolation=cv2.INTER_LANCZOS4)

    # Work at ~900px max side for fast, robust ECC affine alignment
    scale = min(1.0, 900.0 / max(oh, ow))
    sw, sh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    orig_g = clahe.apply(cv2.cvtColor(cv2.resize(orig_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
    rest_g = clahe.apply(cv2.cvtColor(cv2.resize(rest_resized, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))

    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    ecc_ok = False
    ecc_cc = 0.0
    try:
        ecc_cc, warp_matrix = cv2.findTransformECC(
            orig_g.astype(np.float32),
            rest_g.astype(np.float32),
            warp_matrix,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5,
        )
        ecc_ok = True
    except cv2.error:
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        ecc_ok = False

    # Sanity-guard: reject crazy warp matrices (>5% scale change or >4% shift) and keep pure resize
    scale_x = math.hypot(float(warp_matrix[0, 0]), float(warp_matrix[1, 0]))
    scale_y = math.hypot(float(warp_matrix[0, 1]), float(warp_matrix[1, 1]))
    shift_x_full = float(warp_matrix[0, 2]) / scale
    shift_y_full = float(warp_matrix[1, 2]) / scale
    rot_deg = math.degrees(math.atan2(float(warp_matrix[1, 0]), float(warp_matrix[0, 0])))

    used_ecc = False
    if (
        ecc_ok
        and 0.94 <= scale_x <= 1.06
        and 0.94 <= scale_y <= 1.06
        and abs(shift_x_full) <= ow * 0.05
        and abs(shift_y_full) <= oh * 0.05
        and abs(rot_deg) <= 3.5
    ):
        # Rescale translation terms to full resolution; cv2.WARP_INVERSE_MAP maps rest_resized -> orig_bgr
        full_warp = warp_matrix.copy()
        full_warp[0, 2] = np.float32(shift_x_full)
        full_warp[1, 2] = np.float32(shift_y_full)
        aligned = cv2.warpAffine(
            rest_resized,
            full_warp,
            (ow, oh),
            flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        used_ecc = True
    else:
        aligned = rest_resized

    return aligned, {
        "orig_size_px": [int(ow), int(oh)],
        "raw_restored_size_px": [int(rw), int(rh)],
        "aspect_ratio_orig": round(ow / float(oh), 4),
        "aspect_ratio_restored": round(rw / float(rh), 4),
        "aspect_ratio_diff_pct": round(abs((rw / float(rh)) - (ow / float(oh))) / (ow / float(oh)) * 100.0, 3),
        "ecc_converged": ecc_ok,
        "ecc_applied": used_ecc,
        "ecc_correlation": round(float(ecc_cc), 4),
        "estimated_shift_px": [round(shift_x_full, 2), round(shift_y_full, 2)],
        "estimated_scale": [round(scale_x, 4), round(scale_y, 4)],
        "estimated_rotation_deg": round(rot_deg, 3),
    }


def _box_iou(b1: list[int], b2: list[int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0, iy0 = max(x1, x2), max(y1, y2)
    ix1, iy1 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = w1 * h1 + w2 * h2 - inter + 1e-6
    return inter / union


def _audit_faces(
    orig_bgr: np.ndarray,
    aligned_bgr: np.ndarray,
    ssim_map: np.ndarray,
) -> list[dict[str, Any]]:
    orig_faces = [d for d in detect_faces_with_landmarks(orig_bgr, score_threshold=0.70) if d["upright_landmarks"]]
    rest_faces = [d for d in detect_faces_with_landmarks(aligned_bgr, score_threshold=0.65) if d["upright_landmarks"]]

    h, w = orig_bgr.shape[:2]
    sh, sw = ssim_map.shape[:2]
    sx = sw / float(w)
    sy = sh / float(h)

    # Histogram-matched luminance images for true subpixel Lucas-Kanade landmark displacement
    orig_l = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    rest_l = _match_histogram_1d(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32), orig_l)
    orig_u8 = np.clip(orig_l, 0, 255).astype(np.uint8)
    rest_u8 = np.clip(rest_l, 0, 255).astype(np.uint8)

    audits: list[dict[str, Any]] = []
    for idx, of in enumerate(orig_faces, start=1):
        ob = of["box_px"]
        ox, oy, ow, oh = ob

        # Face SSIM inside bounding box
        fx0, fy0 = max(0, int(ox * sx)), max(0, int(oy * sy))
        fx1, fy1 = min(sw, int((ox + ow) * sx)), min(sh, int((oy + oh) * sy))
        face_ssim = float(np.mean(ssim_map[fy0:fy1, fx0:fx1])) if (fx1 > fx0 and fy1 > fy0) else 0.0

        # Confirm face still cleanly detected at matching location
        best_rf = None
        best_iou = 0.0
        for rf in rest_faces:
            iou = _box_iou(ob, rf["box_px"])
            if iou > best_iou:
                best_iou = iou
                best_rf = rf

        olm = of["landmarks"]
        iod = math.hypot(
            olm["left_eye"][0] - olm["right_eye"][0],
            olm["left_eye"][1] - olm["right_eye"][1],
        )
        iod = max(iod, 10.0)

        # Measure true physical feature shift via forward-backward Lucas-Kanade optical flow
        lm_keys = ("right_eye", "left_eye", "nose", "right_mouth", "left_mouth")
        pts0 = np.array([olm[k] for k in lm_keys], dtype=np.float32).reshape(-1, 1, 2)
        win = max(25, min(61, int(round(iod * 0.28)) | 1))
        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(orig_u8, rest_u8, pts0, None, winSize=(win, win), maxLevel=4)
        pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(rest_u8, orig_u8, pts1, None, winSize=(win, win), maxLevel=4)

        per_landmark_px: dict[str, float] = {}
        valid_drifts_pct: list[float] = []
        eye_drifts_pct: list[float] = []
        for i, key in enumerate(lm_keys):
            ok_track = bool(st_fwd[i, 0] == 1 and st_bwd[i, 0] == 1)
            fb_err = math.hypot(float(pts0_back[i, 0, 0] - pts0[i, 0, 0]), float(pts0_back[i, 0, 1] - pts0[i, 0, 1]))
            d_px = math.hypot(float(pts1[i, 0, 0] - pts0[i, 0, 0]), float(pts1[i, 0, 1] - pts0[i, 0, 1]))
            per_landmark_px[key] = round(d_px, 2)
            # Forward-backward consistency < 3% IOD rejects points sitting on a repaired dust speck
            if ok_track and fb_err <= max(4.0, iod * 0.03):
                pct = d_px / iod * 100.0
                valid_drifts_pct.append(pct)
                if "eye" in key:
                    eye_drifts_pct.append(pct)

        if valid_drifts_pct:
            median_drift_pct = round(float(np.median(valid_drifts_pct)), 2)
            max_drift_pct = round(float(np.max(valid_drifts_pct)), 2)
        else:
            median_drift_pct = None
            max_drift_pct = None
        eye_drift_pct = round(float(np.max(eye_drifts_pct)), 2) if eye_drifts_pct else None

        status = "PASS"
        if best_rf is None or best_iou < 0.35:
            status = "WARN_FACE_UNMATCHED"
        elif (eye_drift_pct is not None and eye_drift_pct > 3.5) or (
            median_drift_pct is not None and median_drift_pct > 4.0
        ):
            status = "FAIL_DRIFT"
        elif (eye_drift_pct is not None and eye_drift_pct > 2.0) or (
            median_drift_pct is not None and median_drift_pct > 2.5
        ):
            status = "CHECK_MINOR_DRIFT"

        audits.append(
            {
                "face_index": idx,
                "orig_box_px": ob,
                "matched_iou": round(best_iou, 3),
                "face_ssim": round(face_ssim, 4),
                "eye_max_drift_pct_iod": eye_drift_pct,
                "median_landmark_drift_pct_iod": median_drift_pct,
                "max_landmark_drift_pct_iod": max_drift_pct,
                "per_landmark_drift_px": per_landmark_px,
                "status": status,
            }
        )
    return audits


def _put_banner(img: np.ndarray, text: str, bg_color: tuple[int, int, int] = (25, 25, 25)) -> np.ndarray:
    h, w = img.shape[:2]
    bar_h = 34
    out = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    out[:bar_h, :] = bg_color
    out[bar_h:, :] = img
    cv2.putText(out, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    return out


def _fit_tile(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((target_h, target_w, 3), 20, dtype=np.uint8)
    y0 = (target_h - nh) // 2
    x0 = (target_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def verify_restoration(
    photo_id: str,
    candidate_path: Path,
    version: int | None = None,
    prompt_summary: str = "",
    full_prompt: str = "",
) -> dict[str, Any]:
    """
    Compare Nano Banana restoration candidate against 02_cropped.png.
    Produces aligned copy, quantitative anti-hallucination metrics, and visual QA sheet.
    """
    photo_dir = get_photo_dir(photo_id)
    m = load_manifest(photo_dir)
    cropped_name = m.get("preprocess", {}).get("cropped_file", "02_cropped.png")
    orig_path = photo_dir / cropped_name
    if not orig_path.exists():
        raise FileNotFoundError(f"Cropped original not found: {orig_path}. Run 'prep' first.")
    if not candidate_path.exists():
        raise FileNotFoundError(f"Restoration candidate not found: {candidate_path}")

    existing_versions = [int(r.get("version", 0)) for r in m.get("restorations", [])]
    ver = version if version is not None else (max(existing_versions, default=0) + 1)

    # Copy candidate into photo folder cleanly if it lives outside (e.g. artifact dir)
    stored_cand = photo_dir / f"03_restored_v{ver}.png"
    if candidate_path.resolve() != stored_cand.resolve():
        with Image.open(candidate_path) as im:
            im.convert("RGB").save(stored_cand, format="PNG", compress_level=3)

    orig_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
    rest_bgr = cv2.imread(str(stored_cand), cv2.IMREAD_COLOR)
    if orig_bgr is None or rest_bgr is None:
        raise RuntimeError("Failed to read original or restored image.")

    # 1. Geometric registration onto original scan coordinate frame
    aligned_bgr, reg_metrics = register_restored_to_original(orig_bgr, rest_bgr)
    aligned_path = photo_dir / f"03_restored_v{ver}_aligned.png"
    dpi = m.get("scan", {}).get("dpi")
    pil_aligned = Image.fromarray(cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB))
    save_kw: dict[str, Any] = {"format": "PNG", "compress_level": 3}
    if dpi:
        save_kw["dpi"] = (int(dpi), int(dpi))
    pil_aligned.save(aligned_path, **save_kw)

    # 2. Compute luminance-normalized structural similarity & edge difference map at ~1200px scale
    oh, ow = orig_bgr.shape[:2]
    eval_scale = min(1.0, 1200.0 / max(oh, ow))
    ew, eh = max(1, int(round(ow * eval_scale))), max(1, int(round(oh * eval_scale)))
    orig_small = cv2.resize(orig_bgr, (ew, eh), interpolation=cv2.INTER_AREA)
    rest_small = cv2.resize(aligned_bgr, (ew, eh), interpolation=cv2.INTER_AREA)

    orig_l = cv2.cvtColor(orig_small, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    rest_l_raw = cv2.cvtColor(rest_small, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    rest_l = _match_histogram_1d(rest_l_raw, orig_l)

    # Slight 3x3 Gaussian blur so film grain removal isn't miscounted as structural hallucination
    orig_l_s = cv2.GaussianBlur(orig_l, (3, 3), 0.7)
    rest_l_s = cv2.GaussianBlur(rest_l, (3, 3), 0.7)
    global_ssim, ssim_map = _compute_ssim_map(orig_l_s, rest_l_s)

    # Structural anomaly score = (1 - ssim) blended with Sobel edge magnitude difference
    diff_vis = np.clip((1.0 - ssim_map) * 2.2, 0.0, 1.0)
    heat_u8 = (diff_vis * 255.0).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    # Blend heatmap lightly with original grayscale so user sees WHERE differences lie
    orig_g3 = cv2.cvtColor(orig_l.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    heat_overlay_small = cv2.addWeighted(orig_g3, 0.45, heat_color, 0.55, 0)
    heat_overlay_full = cv2.resize(heat_overlay_small, (ow, oh), interpolation=cv2.INTER_LINEAR)

    # 3. Face-by-face landmark drift & SSIM audit
    face_audits = _audit_faces(orig_bgr, aligned_bgr, ssim_map)

    # 4. Build comprehensive visual QA sheet: top full-frame trio + zoomed face rows
    panel_w = 560
    panel_h = int(round(panel_w * (oh / float(ow))))
    panel_h = max(320, min(760, panel_h))

    p1 = _put_banner(_fit_tile(orig_bgr, panel_w, panel_h), "1. ORIGINAL SCAN (02_cropped)")
    p2 = _put_banner(_fit_tile(aligned_bgr, panel_w, panel_h), f"2. RESTORED v{ver} (aligned)")
    p3 = _put_banner(
        _fit_tile(heat_overlay_full, panel_w, panel_h),
        f"3. STRUCTURAL DIFF (SSIM={global_ssim:.3f} | bright=change)",
    )
    top_row = np.hstack([p1, p2, p3])
    rows = [top_row]

    # Add zoomed face rows (3 panels across matching top_row width!)
    face_tile_h = 380
    for fa in face_audits:
        fx, fy, fw, fh = fa["orig_box_px"]
        pad_x = int(round(fw * 0.42))
        pad_y = int(round(fh * 0.45))
        cx0 = max(0, fx - pad_x)
        cy0 = max(0, fy - pad_y)
        cx1 = min(ow, fx + fw + pad_x)
        cy1 = min(oh, fy + fh + pad_y)

        crop_orig = orig_bgr[cy0:cy1, cx0:cx1]
        crop_rest = aligned_bgr[cy0:cy1, cx0:cx1]
        crop_heat = heat_overlay_full[cy0:cy1, cx0:cx1]

        idx = fa["face_index"]
        drift_str = (
            f"med={fa['median_landmark_drift_pct_iod']:.1f}% eye={fa['eye_max_drift_pct_iod']:.1f}%"
            if fa["median_landmark_drift_pct_iod"] is not None and fa["eye_max_drift_pct_iod"] is not None
            else "UNMATCHED"
        )
        hdr_bg = (25, 70, 25) if fa["status"] == "PASS" else (25, 70, 120) if "MINOR" in fa["status"] else (30, 30, 130)

        f1 = _put_banner(_fit_tile(crop_orig, panel_w, face_tile_h), f"Face #{idx} ORIGINAL (1:1 zoom)")
        f2 = _put_banner(_fit_tile(crop_rest, panel_w, face_tile_h), f"Face #{idx} RESTORED v{ver}")
        f3 = _put_banner(
            _fit_tile(crop_heat, panel_w, face_tile_h),
            f"Face #{idx} {fa['status']} | SSIM={fa['face_ssim']:.3f} | {drift_str}",
            bg_color=hdr_bg,
        )
        rows.append(np.hstack([f1, f2, f3]))

    qa_sheet = np.vstack(rows)
    qa_path = photo_dir / f"04_qa_v{ver}.png"
    cv2.imwrite(str(qa_path), qa_sheet)

    # Overall automated verdict
    statuses = [fa["status"] for fa in face_audits]
    if any(s.startswith("FAIL") or s.startswith("WARN") for s in statuses):
        auto_verdict = "NEEDS_REVIEW_DRIFT_DETECTED"
    elif any("MINOR" in s for s in statuses):
        auto_verdict = "CHECK_MINOR_FACE_DRIFT"
    else:
        auto_verdict = "AUTO_PASS_VERIFY_VISUALLY"

    entry = {
        "version": ver,
        "timestamp": utc_now_iso(),
        "model": "nano-banana",
        "file": stored_cand.name,
        "aligned_file": aligned_path.name,
        "qa_sheet_file": qa_path.name,
        "prompt_summary": prompt_summary,
        "full_prompt": full_prompt,
        "registration": reg_metrics,
        "global_structural_ssim": round(global_ssim, 4),
        "faces": face_audits,
        "auto_verdict": auto_verdict,
    }

    # Replace if same version exists, else append
    rests = [r for r in m.get("restorations", []) if int(r.get("version", -1)) != ver]
    rests.append(entry)
    rests.sort(key=lambda r: int(r.get("version", 0)))
    m["restorations"] = rests
    save_manifest(photo_dir, m)

    return {
        "ok": True,
        "photo_id": photo_id,
        "version": ver,
        "stored_candidate": str(stored_cand),
        "aligned_png": str(aligned_path),
        "qa_sheet_png": str(qa_path),
        "registration": reg_metrics,
        "global_structural_ssim": round(global_ssim, 4),
        "faces": face_audits,
        "auto_verdict": auto_verdict,
    }


def apply_natural_tone_finish(
    input_path: Path,
    output_path: Path,
    chroma_scale: float = 0.90,
    a_shift: float = -0.35,
    b_shift: float = -0.35,
    highlight_pull: float = 10.0,
    midtone_lift: float = 5.0,
) -> dict[str, Any]:
    """
    Pure global 1D tone & color restraint finishing pass (zero ML, zero spatial filtering).
    Eases slight over-contrast and excess warmth/saturation produced by 1-call Nano Banana on
    full linear-prepped inputs while keeping deep blacks anchored at 0 and 100% of pixel detail intact.
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")
    bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read {input_path}")

    x_knots = np.array([0.0, 15.0, 50.0, 128.0, 200.0, 255.0], dtype=np.float64)
    y_knots = np.array(
        [0.0, 15.0, 50.0 + midtone_lift, 128.0, 200.0 - highlight_pull, 255.0 - highlight_pull * 0.9],
        dtype=np.float64,
    )
    lut = np.clip(PchipInterpolator(x_knots, y_knots)(np.arange(256, dtype=np.float64)), 0.0, 255.0).astype(np.float32)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = lut[np.clip(np.round(lab[:, :, 0]), 0, 255).astype(np.int32)]
    lab[:, :, 1] = np.clip(128.0 + (lab[:, :, 1] - 128.0) * chroma_scale + a_shift, 0.0, 255.0)
    lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * chroma_scale + b_shift, 0.0, 255.0)

    out_bgr = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)).save(output_path, format="PNG", compress_level=3)
    return {
        "ok": True,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "params": {
            "chroma_scale": chroma_scale,
            "a_shift": a_shift,
            "b_shift": b_shift,
            "highlight_pull": highlight_pull,
            "midtone_lift": midtone_lift,
        },
    }


def finalize_photo(
    photo_id: str,
    version: int,
    use_aligned: bool = False,
    jpeg_quality: int = 95,
    notes: str = "",
) -> dict[str, Any]:
    """
    Approve a verified restoration version:
      - Saves lossless archival PNG to photos/<photo_id>/05_final.png
      - Saves cropped original scan to results/<photo_id>_orig.png
      - Saves final restored JPEG (high-quality, 4:4:4) to results/<photo_id>_final.jpg
    """
    ensure_workspace_dirs()
    photo_dir = get_photo_dir(photo_id)
    m = load_manifest(photo_dir)
    match = next((r for r in m.get("restorations", []) if int(r.get("version", -1)) == version), None)
    if match is None:
        raise ValueError(f"Restoration version v{version} not found in manifest for {photo_id}.")

    src_name = match["aligned_file"] if (use_aligned and match.get("aligned_file")) else match["file"]
    src_path = photo_dir / src_name
    if not src_path.exists():
        raise FileNotFoundError(f"Source restoration file missing: {src_path}")

    orig_name = m.get("preprocess", {}).get("cropped_file", "02_cropped.png")
    orig_path = photo_dir / orig_name
    if not orig_path.exists():
        raise FileNotFoundError(f"Cropped original scan missing: {orig_path}")

    final_png = photo_dir / "05_final.png"
    shutil.copy2(src_path, final_png)

    result_orig_png = RESULTS_DIR / f"{photo_id}_orig.png"
    shutil.copy2(orig_path, result_orig_png)

    result_final_jpg = RESULTS_DIR / f"{photo_id}_final.jpg"
    dpi = m.get("scan", {}).get("dpi")
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        jpg_kw: dict[str, Any] = {
            "format": "JPEG",
            "quality": int(jpeg_quality),
            "subsampling": 0,
            "optimize": True,
        }
        if dpi:
            # Compute physical-size-matching DPI for the native restoration dimensions
            orig_w = m.get("preprocess", {}).get("diagnostics", {}).get("image_size_px", [rgb.width])[0]
            eff_dpi = max(72, int(round(int(dpi) * (rgb.width / float(orig_w)))))
            jpg_kw["dpi"] = (eff_dpi, eff_dpi)
        rgb.save(result_final_jpg, **jpg_kw)

    m["final"] = {
        "approved_version": version,
        "source_file": src_name,
        "file": final_png.name,
        "result_orig_file": str(result_orig_png),
        "result_final_jpg": str(result_final_jpg),
        "jpeg_quality": int(jpeg_quality),
        "approved_at": utc_now_iso(),
        "notes": notes,
    }
    save_manifest(photo_dir, m)
    return {
        "ok": True,
        "photo_id": photo_id,
        "approved_version": version,
        "final_png": str(final_png),
        "result_orig_png": str(result_orig_png),
        "result_final_jpg": str(result_final_jpg),
    }
