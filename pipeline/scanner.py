"""Epson Perfection V30/V300 WIA controller and flatbed photo detector."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .config import (
    BED_EDGE_IGNORE_MM,
    DEFAULT_DPI,
    MIN_PHOTO_SIZE_MM,
    PIPELINE_DIR,
    PREVIEW_DPI,
    PREVIEWS_DIR,
    SCAN_MARGIN_MM,
    SCANNER_NAME_HINT,
    SMALL_PRINT_DPI,
    SMALL_PRINT_MAX_DIM_INCHES,
    WIA_MAX_DPI,
    WIA_MIN_DPI,
    ensure_workspace_dirs,
)
from .manifest import (
    get_photo_dir,
    load_manifest,
    next_photo_id,
    save_manifest,
    sha256_file,
)

WIA_SCRIPT = PIPELINE_DIR / "wia_scan.ps1"


class ScannerError(RuntimeError):
    """Raised when WIA scanner discovery or acquisition fails."""


@dataclass
class DetectedRegion:
    index: int
    # Tight detected box in preview pixels
    x_px: int
    y_px: int
    w_px: int
    h_px: int
    # Physical dimensions of detected print (excluding scan safety margin)
    width_mm: float
    height_mm: float
    skew_deg: float
    # Scan region in inches (includes safety margin, clamped to flatbed)
    scan_left_in: float
    scan_top_in: float
    scan_width_in: float
    scan_height_in: float
    recommended_dpi: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_wia_ps(args: list[str], timeout_sec: int = 300) -> dict[str, Any]:
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(WIA_SCRIPT),
        *args,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    stdout = proc.stdout.strip()
    if not stdout:
        raise ScannerError(
            f"WIA helper produced no output (exit={proc.returncode}). stderr: {proc.stderr.strip()}"
        )
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ScannerError(
            f"Failed to parse WIA helper JSON: {exc}\nstdout={stdout[:500]}\nstderr={proc.stderr[:500]}"
        ) from exc

    if not payload.get("ok"):
        raise ScannerError(payload.get("error", "Unknown WIA error"))
    return payload


def get_scanner_info(device_hint: str = SCANNER_NAME_HINT) -> dict[str, Any]:
    """Query connected WIA scanner capabilities without moving the scan head."""
    return _run_wia_ps(["-Action", "info", "-DeviceHint", device_hint], timeout_sec=30)


def scan_region_to_png(
    output_png: Path,
    dpi: int = DEFAULT_DPI,
    region_inches: tuple[float, float, float, float] | None = None,
    brightness: int = 0,
    contrast: int = 0,
    device_hint: str = SCANNER_NAME_HINT,
) -> dict[str, Any]:
    """Acquire a lossless 24-bit RGB scan via WIA and save as lossless PNG with DPI metadata."""
    if not (WIA_MIN_DPI <= dpi <= WIA_MAX_DPI):
        raise ValueError(f"DPI must be between {WIA_MIN_DPI} and {WIA_MAX_DPI}, got {dpi}.")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_bmp = output_png.with_suffix(".wia_tmp.bmp")

    args = [
        "-Action",
        "scan",
        "-DeviceHint",
        device_hint,
        "-Dpi",
        str(dpi),
        "-Brightness",
        str(brightness),
        "-Contrast",
        str(contrast),
        "-OutputBmp",
        str(tmp_bmp),
    ]
    if region_inches is not None:
        left_in, top_in, width_in, height_in = region_inches
        args.extend(
            [
                "-LeftIn",
                f"{left_in:.4f}",
                "-TopIn",
                f"{top_in:.4f}",
                "-WidthIn",
                f"{width_in:.4f}",
                "-HeightIn",
                f"{height_in:.4f}",
            ]
        )

    t0 = time.perf_counter()
    try:
        wia_res = _run_wia_ps(args, timeout_sec=600)
        if not tmp_bmp.exists():
            raise ScannerError(f"Expected temporary BMP was not created at {tmp_bmp}")

        with Image.open(tmp_bmp) as im:
            rgb = im.convert("RGB")
            actual_dpi = int(wia_res["capture"]["dpi_h"])
            rgb.save(
                output_png,
                format="PNG",
                compress_level=3,
                dpi=(actual_dpi, actual_dpi),
            )
            width_px, height_px = rgb.size
    finally:
        if tmp_bmp.exists():
            try:
                tmp_bmp.unlink()
            except OSError:
                pass

    total_sec = round(time.perf_counter() - t0, 2)
    return {
        "scanner": wia_res["scanner"],
        "capture": wia_res["capture"],
        "output_png": str(output_png),
        "width_px": width_px,
        "height_px": height_px,
        "file_size_bytes": output_png.stat().st_size,
        "sha256": sha256_file(output_png),
        "scan_elapsed_sec": wia_res["elapsed_sec"],
        "total_elapsed_sec": total_sec,
    }


def _estimate_lid_background_lab(lab: np.ndarray, gray: np.ndarray, bezel_px: int) -> tuple[np.ndarray, float]:
    """Robustly estimate flatbed lid background Lab color (works for white lid OR dark backing sheet)."""
    h, w = gray.shape
    y0, y1 = bezel_px, max(bezel_px + 1, h - bezel_px)
    x0, x1 = bezel_px, max(bezel_px + 1, w - bezel_px)

    inner_gray = gray[y0:y1, x0:x1]
    inner_lab = lab[y0:y1, x0:x1]

    # Measure smoothness (low gradient = flat lid / backing surface)
    blur = cv2.GaussianBlur(inner_gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    flat_thresh = float(np.percentile(grad, 40))
    flat_mask = grad <= max(flat_thresh, 4.0)
    flat_lab = inner_lab[flat_mask].astype(np.float32)

    if len(flat_lab) < 100:
        flat_lab = inner_lab.reshape(-1, 3).astype(np.float32)

    # Quantize Lab into bins of width 8 to find dominant background mode
    q = (flat_lab // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = uniq[int(np.argmax(counts))]
    mode_pixels = flat_lab[keys == best_key]

    bg_lab = np.median(mode_pixels, axis=0)
    # Estimate noise spread around background
    diffs = np.linalg.norm(mode_pixels - bg_lab, axis=1)
    bg_mad = float(np.median(diffs))
    return bg_lab, bg_mad


def detect_photos_on_bed(
    preview_png: Path,
    dpi: int,
    bed_width_in: float = 8.5,
    bed_height_in: float = 11.7,
    margin_mm: float = SCAN_MARGIN_MM,
    min_size_mm: float = MIN_PHOTO_SIZE_MM,
    overlay_out: Path | None = None,
) -> list[DetectedRegion]:
    """Detect one or more physical photos placed on the flatbed preview scan."""
    bgr = cv2.imread(str(preview_png), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read preview image: {preview_png}")

    h, w = bgr.shape[:2]
    px_per_mm = dpi / 25.4
    bezel_px = max(2, int(round(BED_EDGE_IGNORE_MM * px_per_mm)))
    min_px = max(12, int(round(min_size_mm * px_per_mm)))
    min_area = min_px * min_px

    # Mild blur suppresses scan noise while keeping crisp paper edge shadows
    smooth = cv2.GaussianBlur(bgr, (3, 3), 0)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)

    bg_lab, bg_mad = _estimate_lid_background_lab(lab, gray, bezel_px)

    # Cue 1: Perceptual Lab distance from dominant flatbed background (extra weight on a/b catches cream borders)
    dl = lab[:, :, 0] - bg_lab[0]
    da = (lab[:, :, 1] - bg_lab[1]) * 1.6
    db = (lab[:, :, 2] - bg_lab[2]) * 1.6
    delta_e = np.sqrt(dl * dl + da * da + db * db)

    color_thresh = max(11.0, min(28.0, bg_mad * 5.0 + 7.5))
    mask_color = (delta_e > color_thresh).astype(np.uint8) * 255

    # Cue 2: Edge energy catches thin paper-edge shadows of white-bordered photos on white lids
    edges = cv2.Canny(gray, 25, 75)
    edge_dil_k = max(3, int(round(0.9 * px_per_mm)) | 1)
    mask_edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_dil_k, edge_dil_k)))

    combined = cv2.bitwise_or(mask_color, mask_edges)

    # Mask out outer glass bezel shadow
    combined[:bezel_px, :] = 0
    combined[-bezel_px:, :] = 0
    combined[:, :bezel_px] = 0
    combined[:, -bezel_px:] = 0

    # Moderate morphological closing (2.4 mm) keeps closely placed photos (4-6 mm apart) cleanly
    # separated, then external-contour hole-fill bridges any interior white highlights/skies.
    close_k = max(3, int(round(2.4 * px_per_mm)) | 1)
    open_k = max(3, int(round(2.0 * px_per_mm)) | 1)
    closed = cv2.morphologyEx(
        combined, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    )
    cleaned = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_k, open_k))
    )

    # Fill interior holes of each connected print contour so bright inner regions never split a single print
    ext_contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(cleaned)
    cv2.drawContours(filled, ext_contours, -1, 255, thickness=-1)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int, float, float, float]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if bw < min_px or bh < min_px or area < min_area * 0.5:
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle = rect
        if rw < rh:
            # Normalize angle to [-45, 45]
            skew = angle
            phys_w_px, phys_h_px = rw, rh
        else:
            skew = angle - 90.0 if angle > 45.0 else angle
            phys_w_px, phys_h_px = rw, rh
        if skew < -45.0:
            skew += 90.0
        elif skew > 45.0:
            skew -= 90.0

        # Ensure physical dimensions reflect upright orientation
        if bw >= bh:
            phys_long, phys_short = max(phys_w_px, phys_h_px), min(phys_w_px, phys_h_px)
            w_mm = phys_long / px_per_mm
            h_mm = phys_short / px_per_mm
        else:
            phys_long, phys_short = max(phys_w_px, phys_h_px), min(phys_w_px, phys_h_px)
            w_mm = phys_short / px_per_mm
            h_mm = phys_long / px_per_mm

        raw_boxes.append((x, y, bw, bh, w_mm, h_mm, float(skew)))

    # Sort top-to-bottom (row-grouped), then left-to-right
    raw_boxes.sort(key=lambda b: (b[1] // max(1, int(40 * px_per_mm)), b[0]))

    margin_in = margin_mm / 25.4
    regions: list[DetectedRegion] = []
    for idx, (x, y, bw, bh, w_mm, h_mm, skew) in enumerate(raw_boxes, start=1):
        left_in = max(0.0, (x / dpi) - margin_in)
        top_in = max(0.0, (y / dpi) - margin_in)
        right_in = min(bed_width_in, ((x + bw) / dpi) + margin_in)
        bottom_in = min(bed_height_in, ((y + bh) / dpi) + margin_in)

        scan_w_in = max(0.5, right_in - left_in)
        scan_h_in = max(0.5, bottom_in - top_in)
        longest_in = max(w_mm, h_mm) / 25.4
        rec_dpi = SMALL_PRINT_DPI if longest_in <= SMALL_PRINT_MAX_DIM_INCHES else DEFAULT_DPI

        regions.append(
            DetectedRegion(
                index=idx,
                x_px=int(x),
                y_px=int(y),
                w_px=int(bw),
                h_px=int(bh),
                width_mm=round(w_mm, 1),
                height_mm=round(h_mm, 1),
                skew_deg=round(skew, 2),
                scan_left_in=round(left_in, 4),
                scan_top_in=round(top_in, 4),
                scan_width_in=round(scan_w_in, 4),
                scan_height_in=round(scan_h_in, 4),
                recommended_dpi=rec_dpi,
            )
        )

    if overlay_out is not None:
        vis = bgr.copy()
        for r in regions:
            # Draw scan-margin box in cyan (dashed-like thin line)
            sx0 = int(round(r.scan_left_in * dpi))
            sy0 = int(round(r.scan_top_in * dpi))
            sx1 = int(round((r.scan_left_in + r.scan_width_in) * dpi))
            sy1 = int(round((r.scan_top_in + r.scan_height_in) * dpi))
            cv2.rectangle(vis, (sx0, sy0), (sx1, sy1), (255, 180, 0), 2)

            # Draw tight detected print box in bright green
            cv2.rectangle(vis, (r.x_px, r.y_px), (r.x_px + r.w_px, r.y_px + r.h_px), (40, 220, 40), 3)

            label = f"#{r.index}: {r.width_mm/10:.1f}x{r.height_mm/10:.1f}cm | {r.recommended_dpi}dpi"
            ty = max(24, r.y_px - 10)
            cv2.putText(vis, label, (r.x_px + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, label, (r.x_px + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 255, 60), 2, cv2.LINE_AA)

        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(overlay_out), vis)

    return regions


def capture_preview(
    dpi: int = PREVIEW_DPI,
    device_hint: str = SCANNER_NAME_HINT,
) -> dict[str, Any]:
    """Run a fast full-bed preview scan and auto-detect prints on the glass."""
    ensure_workspace_dirs()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    preview_png = PREVIEWS_DIR / f"preview_{stamp}_{dpi}dpi.png"
    overlay_png = PREVIEWS_DIR / f"preview_{stamp}_{dpi}dpi_detected.png"

    scan_meta = scan_region_to_png(
        output_png=preview_png,
        dpi=dpi,
        region_inches=None,
        device_hint=device_hint,
    )
    scanner = scan_meta["scanner"]
    regions = detect_photos_on_bed(
        preview_png=preview_png,
        dpi=int(scan_meta["capture"]["dpi_h"]),
        bed_width_in=float(scanner["bed_width_in"]),
        bed_height_in=float(scanner["bed_height_in"]),
        overlay_out=overlay_png,
    )

    result = {
        "preview_png": str(preview_png),
        "overlay_png": str(overlay_png),
        "dpi": int(scan_meta["capture"]["dpi_h"]),
        "elapsed_sec": scan_meta["total_elapsed_sec"],
        "scanner": scanner,
        "detected_count": len(regions),
        "regions": [r.to_dict() for r in regions],
    }

    # Save latest preview metadata so `scan --from-last-preview` can reuse it without re-previewing!
    latest_json = PREVIEWS_DIR / "latest_preview.json"
    latest_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def scan_batch_single_pass(
    preview_data: dict[str, Any] | None = None,
    dpi_override: int | None = None,
    label: str | None = None,
    selected_indices: list[int] | None = None,
    device_hint: str = SCANNER_NAME_HINT,
) -> dict[str, Any]:
    """
    Capture multiple photos in ONE single physical high-DPI flatbed pass covering their union
    bounding box, then losslessly split each photo into its own photos/<photo_id>/01_raw.png.
    Uses smart neighbor-aware margins so tightly placed prints never bleed into each other's raw crop.
    """
    ensure_workspace_dirs()
    if preview_data is None:
        preview_data = capture_preview(device_hint=device_hint)

    regions = preview_data.get("regions", [])
    if not regions:
        raise ScannerError(
            "No photos were detected on the flatbed preview. "
            f"Inspect {preview_data.get('preview_png')}."
        )

    if selected_indices:
        regions = [r for r in regions if r["index"] in selected_indices]
        if not regions:
            raise ScannerError(f"None of the requested indices {selected_indices} exist in preview.")

    scanner_info = preview_data.get("scanner", {})
    bed_w_in = float(scanner_info.get("bed_width_in", 8.5))
    bed_h_in = float(scanner_info.get("bed_height_in", 11.7))
    prev_dpi = float(preview_data.get("dpi", PREVIEW_DPI))

    # Compute tight union bounding box in inches across all selected regions (using their scan margins)
    u_left = max(0.0, min(float(r["scan_left_in"]) for r in regions))
    u_top = max(0.0, min(float(r["scan_top_in"]) for r in regions))
    u_right = min(bed_w_in, max(float(r["scan_left_in"]) + float(r["scan_width_in"]) for r in regions))
    u_bottom = min(bed_h_in, max(float(r["scan_top_in"]) + float(r["scan_height_in"]) for r in regions))
    u_w = max(0.5, u_right - u_left)
    u_h = max(0.5, u_bottom - u_top)

    dpi = dpi_override or max(int(r["recommended_dpi"]) for r in regions)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_png = PREVIEWS_DIR / f"batch_{stamp}_{dpi}dpi.png"

    scan_meta = scan_region_to_png(
        output_png=batch_png,
        dpi=dpi,
        region_inches=(u_left, u_top, u_w, u_h),
        device_hint=device_hint,
    )
    actual_dpi = int(scan_meta["capture"]["dpi_h"])
    actual_reg = scan_meta["capture"]["region_inches"]
    act_left = float(actual_reg["left"])
    act_top = float(actual_reg["top"])

    # Compute tight boxes of every region in batch_png pixel coordinates
    sheet_im = Image.open(batch_png)
    sheet_w, sheet_h = sheet_im.size
    tight_boxes: list[tuple[int, int, int, int]] = []
    for r in regions:
        tx0 = int(round((r["x_px"] / prev_dpi - act_left) * actual_dpi))
        ty0 = int(round((r["y_px"] / prev_dpi - act_top) * actual_dpi))
        tx1 = int(round(((r["x_px"] + r["w_px"]) / prev_dpi - act_left) * actual_dpi))
        ty1 = int(round(((r["y_px"] + r["h_px"]) / prev_dpi - act_top) * actual_dpi))
        tight_boxes.append((max(0, tx0), max(0, ty0), min(sheet_w, tx1), min(sheet_h, ty1)))

    # Expand each tight box by desired safety margin, clamped to halfway to any overlapping neighbor
    # along that axis so two nearby prints never appear in the same 01_raw.png
    margin_px = int(round((SCAN_MARGIN_MM / 25.4) * actual_dpi))
    captured: list[dict[str, Any]] = []
    multi = len(regions) > 1

    for i, (r, (tx0, ty0, tx1, ty1)) in enumerate(zip(regions, tight_boxes)):
        cx0 = max(0, tx0 - margin_px)
        cy0 = max(0, ty0 - margin_px)
        cx1 = min(sheet_w, tx1 + margin_px)
        cy1 = min(sheet_h, ty1 + margin_px)

        for j, (ox0, oy0, ox1, oy1) in enumerate(tight_boxes):
            if i == j:
                continue
            # Check vertical overlap for horizontal neighbors
            y_overlap = min(cy1, oy1) - max(cy0, oy0) > 0
            if y_overlap:
                if ox1 <= tx0:
                    mid = (ox1 + tx0) // 2
                    cx0 = max(cx0, mid)
                elif ox0 >= tx1:
                    mid = (tx1 + ox0) // 2
                    cx1 = min(cx1, mid)
            # Check horizontal overlap for vertical neighbors
            x_overlap = min(cx1, ox1) - max(cx0, ox0) > 0
            if x_overlap:
                if oy1 <= ty0:
                    mid = (oy1 + ty0) // 2
                    cy0 = max(cy0, mid)
                elif oy0 >= ty1:
                    mid = (ty1 + oy0) // 2
                    cy1 = min(cy1, mid)

        # Ensure at least the tight box itself is preserved
        cx0 = min(cx0, tx0)
        cy0 = min(cy0, ty0)
        cx1 = max(cx1, tx1)
        cy1 = max(cy1, ty1)

        item_label = f"{label}_{r['index']}" if (label and multi) else label
        photo_id = next_photo_id(item_label)
        photo_dir = get_photo_dir(photo_id)
        photo_dir.mkdir(parents=True, exist_ok=True)
        raw_png = photo_dir / "01_raw.png"

        crop_im = sheet_im.crop((cx0, cy0, cx1, cy1))
        crop_im.save(raw_png, format="PNG", compress_level=3, dpi=(actual_dpi, actual_dpi))
        cw, ch = crop_im.size

        m = load_manifest(photo_dir)
        m["scanner"] = scan_meta["scanner"]
        m["scan"] = {
            "raw_file": "01_raw.png",
            "batch_sheet_file": str(batch_png),
            "batch_crop_box_px": [cx0, cy0, cx1, cy1],
            "preview_file": preview_data.get("preview_png"),
            "preview_overlay_file": preview_data.get("overlay_png"),
            "detected_region": r,
            "dpi": actual_dpi,
            "bits_per_pixel": scan_meta["capture"]["bits_per_pixel"],
            "brightness": scan_meta["capture"]["brightness"],
            "contrast": scan_meta["capture"]["contrast"],
            "region_inches": {
                "left": round(act_left + cx0 / actual_dpi, 4),
                "top": round(act_top + cy0 / actual_dpi, 4),
                "width": round(cw / actual_dpi, 4),
                "height": round(ch / actual_dpi, 4),
            },
            "raw_size_px": [cw, ch],
            "raw_sha256": sha256_file(raw_png),
            "elapsed_sec": scan_meta["total_elapsed_sec"],
            "mode": "single_pass_batch_split",
        }
        save_manifest(photo_dir, m)
        captured.append(
            {
                "photo_id": photo_id,
                "photo_dir": str(photo_dir),
                "raw_png": str(raw_png),
                "dpi": actual_dpi,
                "size_px": [cw, ch],
                "physical_mm": [r["width_mm"], r["height_mm"]],
            }
        )

    sheet_im.close()
    return {
        "ok": True,
        "mode": "single_pass_batch_split",
        "batch_sheet_png": str(batch_png),
        "batch_size_px": [sheet_w, sheet_h],
        "dpi": actual_dpi,
        "elapsed_sec": scan_meta["total_elapsed_sec"],
        "captured_count": len(captured),
        "photos": captured,
    }


def scan_detected_photos(
    preview_data: dict[str, Any] | None = None,
    dpi_override: int | None = None,
    label: str | None = None,
    full_bed: bool = False,
    region_inches: tuple[float, float, float, float] | None = None,
    selected_indices: list[int] | None = None,
    device_hint: str = SCANNER_NAME_HINT,
) -> list[dict[str, Any]]:
    """Capture archival high-DPI lossless scans for detected photos (or explicit/full region)."""
    ensure_workspace_dirs()
    captured: list[dict[str, Any]] = []

    if full_bed or region_inches is not None:
        dpi = dpi_override or DEFAULT_DPI
        photo_id = next_photo_id(label)
        photo_dir = get_photo_dir(photo_id)
        raw_png = photo_dir / "01_raw.png"
        scan_meta = scan_region_to_png(
            output_png=raw_png,
            dpi=dpi,
            region_inches=region_inches,
            device_hint=device_hint,
        )
        m = load_manifest(photo_dir)
        m["scanner"] = scan_meta["scanner"]
        m["scan"] = {
            "raw_file": "01_raw.png",
            "dpi": scan_meta["capture"]["dpi_h"],
            "bits_per_pixel": scan_meta["capture"]["bits_per_pixel"],
            "brightness": scan_meta["capture"]["brightness"],
            "contrast": scan_meta["capture"]["contrast"],
            "region_inches": scan_meta["capture"]["region_inches"],
            "raw_size_px": [scan_meta["width_px"], scan_meta["height_px"]],
            "raw_sha256": scan_meta["sha256"],
            "elapsed_sec": scan_meta["total_elapsed_sec"],
            "mode": "full_bed" if full_bed else "manual_region",
        }
        save_manifest(photo_dir, m)
        captured.append({"photo_id": photo_id, "photo_dir": str(photo_dir), "raw_png": str(raw_png), "scan": m["scan"]})
        return captured

    if preview_data is None:
        preview_data = capture_preview(device_hint=device_hint)

    regions = preview_data.get("regions", [])
    if not regions:
        raise ScannerError(
            "No photos were detected on the flatbed preview. "
            f"Inspect {preview_data.get('preview_png')} or re-run with --full-bed / --region."
        )

    if selected_indices:
        regions = [r for r in regions if r["index"] in selected_indices]
        if not regions:
            raise ScannerError(f"None of the requested indices {selected_indices} exist in preview.")

    multi = len(regions) > 1
    for r in regions:
        dpi = dpi_override or int(r["recommended_dpi"])
        item_label = f"{label}_{r['index']}" if (label and multi) else label
        photo_id = next_photo_id(item_label)
        photo_dir = get_photo_dir(photo_id)
        photo_dir.mkdir(parents=True, exist_ok=True)
        raw_png = photo_dir / "01_raw.png"

        reg_tuple = (
            float(r["scan_left_in"]),
            float(r["scan_top_in"]),
            float(r["scan_width_in"]),
            float(r["scan_height_in"]),
        )
        scan_meta = scan_region_to_png(
            output_png=raw_png,
            dpi=dpi,
            region_inches=reg_tuple,
            device_hint=device_hint,
        )

        m = load_manifest(photo_dir)
        m["scanner"] = scan_meta["scanner"]
        m["scan"] = {
            "raw_file": "01_raw.png",
            "preview_file": preview_data.get("preview_png"),
            "preview_overlay_file": preview_data.get("overlay_png"),
            "detected_region": r,
            "dpi": scan_meta["capture"]["dpi_h"],
            "bits_per_pixel": scan_meta["capture"]["bits_per_pixel"],
            "brightness": scan_meta["capture"]["brightness"],
            "contrast": scan_meta["capture"]["contrast"],
            "region_inches": scan_meta["capture"]["region_inches"],
            "raw_size_px": [scan_meta["width_px"], scan_meta["height_px"]],
            "raw_sha256": scan_meta["sha256"],
            "elapsed_sec": scan_meta["total_elapsed_sec"],
            "mode": "auto_detected_region",
        }
        save_manifest(photo_dir, m)
        captured.append(
            {
                "photo_id": photo_id,
                "photo_dir": str(photo_dir),
                "raw_png": str(raw_png),
                "dpi": dpi,
                "size_px": [scan_meta["width_px"], scan_meta["height_px"]],
                "physical_mm": [r["width_mm"], r["height_mm"]],
                "elapsed_sec": scan_meta["total_elapsed_sec"],
            }
        )

    return captured
