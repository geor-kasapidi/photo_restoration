"""Export all finalized restored photos as classic 10x15 cm (3:2 / 2:3) print-ready JPEGs.

Sources directly from lossless `photos/<photo_id>/05_final.png` (zero double-JPEG loss),
applies visually audited content/face-aware cropping to exact 3:2 / 2:3 ratio, embeds exact
10x15 cm physical DPI metadata for photo-lab kiosks, and writes to `results/printable/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.config import PHOTOS_DIR, RESULTS_DIR

# Visually audited per-photo anchor along the trimmed axis (0.0 = top/left flush, 1.0 = bottom/right flush)
PRINTABLE_10X15_ANCHORS: dict[str, float] = {
    "photo_0002": 0.15,  # Trim Y: keep full headroom above boy & girl
    "photo_0004": 0.30,  # Trim X: center on girl (stands slightly left of frame center)
    "photo_0006": 0.25,  # Trim Y: keep full headroom & medals, trim bottom edge
    "photo_0007": 0.45,  # Trim Y: keep generous headroom + breathing room below pilot wings
    "photo_0008": 0.85,  # Trim X: trim mostly from left lace curtain so man stays balanced
    "photo_0009": 0.52,  # Trim X: centered on officer & full medal rack
    "photo_0010": 0.48,  # Trim X: centered on officer, medals & star belt buckle
    "photo_0011": 0.88,  # Trim Y: trim upper lace curtain so entire silver belt buckle stays intact
    "photo_0013": 0.25,  # Trim X: keep woman's draped arm/hand on left completely intact
    "photo_0015": 0.45,  # Trim Y: balanced headroom & cradling hands
    "photo_0018": 0.85,  # Trim Y: trim upper studio space so mother's & baby's hands stay intact
    "photo_0021": 0.50,  # Trim X: centered on girl, lace veil & folded hands
    "photo_0022": 0.90,  # Trim Y: trim upper trees/sky so all four horse hooves & shadow stay intact
    "photo_0023": 0.95,  # Trim Y: trim upper tree branches so shoes & wooden horse hooves stay intact
    "photo_0024": 0.48,  # Trim X: centered on 3 men & Pushkin Gallery dome
    "photo_0026": 0.95,  # Trim Y: trim upper spruce branches so shoes & walkway stay intact
    "photo_0027": 0.68,  # Trim X: trim slightly more left curtain to keep more New Year tree & ornaments
    "photo_0028": 0.48,  # Trim X: centered on toddler & leather armchair
}


def compute_exact_3_2_crop(w: int, h: int, anchor: float) -> tuple[int, int, int, int, str]:
    """Return (x0, y0, x1, y1, axis_note) cropped to exact 3:2 (landscape) or 2:3 (portrait)."""
    is_land = w >= h
    target_ar = 1.5 if is_land else (2.0 / 3.0)
    cur_ar = w / float(h)

    if abs(cur_ar - target_ar) < 0.002:
        return 0, 0, w, h, "exact_3_2"

    if cur_ar > target_ar:
        # Trim width (X)
        new_w = int(round(h * target_ar))
        trim = w - new_w
        x0 = int(round(trim * anchor))
        x0 = max(0, min(trim, x0))
        return x0, 0, x0 + new_w, h, f"trim_x_{trim}px"

    # Trim height (Y)
    new_h = int(round(w / target_ar))
    trim = h - new_h
    y0 = int(round(trim * anchor))
    y0 = max(0, min(trim, y0))
    return 0, y0, w, y0 + new_h, f"trim_y_{trim}px"


def export_all_printable_10x15(review_sheet_path: Path | None = None) -> dict:
    out_dir = RESULTS_DIR / "printable"
    out_dir.mkdir(parents=True, exist_ok=True)

    finals = sorted(RESULTS_DIR.glob("*_final.jpg"))
    exported = []
    tiles = []

    for final_jpg in finals:
        pid = final_jpg.name.replace("_final.jpg", "")
        # Prefer lossless photos/<pid>/05_final.png to avoid double-JPEG compression
        lossless_png = PHOTOS_DIR / pid / "05_final.png"
        src_path = lossless_png if lossless_png.exists() else final_jpg

        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            anchor = PRINTABLE_10X15_ANCHORS.get(pid, 0.5)
            x0, y0, x1, y1, axis_note = compute_exact_3_2_crop(w, h, anchor)
            cropped = rgb.crop((x0, y0, x1, y1))
            cw, ch = cropped.size

            # Set exact physical DPI metadata so photo-lab kiosks recognize 10.0 x 15.0 cm
            short_px = min(cw, ch)
            long_px = max(cw, ch)
            dpi_short = int(round(short_px / (10.0 / 2.54)))
            dpi_long = int(round(long_px / (15.0 / 2.54)))
            dpi_pair = (dpi_long, dpi_short) if cw >= ch else (dpi_short, dpi_long)

            out_jpg = out_dir / f"{pid}_10x15.jpg"
            cropped.save(
                out_jpg,
                format="JPEG",
                quality=96,
                subsampling=0,
                optimize=True,
                dpi=dpi_pair,
            )

            exported.append(
                {
                    "photo_id": pid,
                    "source": src_path.name,
                    "orig_px": [w, h],
                    "crop_box_px": [x0, y0, x1, y1],
                    "out_px": [cw, ch],
                    "out_ar": round(cw / float(ch), 4),
                    "dpi": list(dpi_pair),
                    "physical_cm": [
                        round(cw / dpi_pair[0] * 2.54, 2),
                        round(ch / dpi_pair[1] * 2.54, 2),
                    ],
                    "trim": axis_note,
                    "file": str(out_jpg),
                    "size_kb": round(out_jpg.stat().st_size / 1024.0, 1),
                }
            )

            if review_sheet_path is not None:
                bgr = cv2.cvtColor(np.array(cropped), cv2.COLOR_RGB2BGR)
                s = min(360.0 / cw, 360.0 / ch)
                tw, th = int(round(cw * s)), int(round(ch * s))
                thumb = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
                card = np.full((396, 380, 3), 24, dtype=np.uint8)
                oy = 28 + (360 - th) // 2
                ox = (380 - tw) // 2
                card[oy : oy + th, ox : ox + tw] = thumb
                cv2.putText(
                    card,
                    f"{pid} ({cw}x{ch})",
                    (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (235, 245, 235),
                    2,
                    cv2.LINE_AA,
                )
                tiles.append(card)

    if review_sheet_path is not None and tiles:
        cols = 6
        rows = []
        for r in range(0, len(tiles), cols):
            row_t = tiles[r : r + cols]
            while len(row_t) < cols:
                row_t.append(np.full((396, 380, 3), 24, dtype=np.uint8))
            rows.append(np.hstack(row_t))
        review_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(review_sheet_path), np.vstack(rows))

    summary = {
        "ok": True,
        "print_size": "10x15 cm (3:2 / 2:3)",
        "output_dir": str(out_dir),
        "count": len(exported),
        "photos": exported,
    }
    (out_dir / "print_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export finalized restored photos as 10x15 cm (3:2 / 2:3) print-ready JPEGs."
    )
    parser.add_argument(
        "--review-sheet",
        type=Path,
        default=None,
        help="Optional output path for a combined visual contact sheet PNG.",
    )
    args = parser.parse_args()
    res = export_all_printable_10x15(review_sheet_path=args.review_sheet)
    print(f"Exported {res['count']} printable 10x15 cm JPEGs to {res['output_dir']}")
    for item in res["photos"]:
        print(
            f"  {item['photo_id']}: {item['out_px'][0]:4d}x{item['out_px'][1]:<4d} "
            f"(ar={item['out_ar']:.4f}, {item['physical_cm'][0]:.1f}x{item['physical_cm'][1]:.1f}cm @ {item['dpi'][0]}dpi) "
            f"[{item['trim']}] -> {item['size_kb']} KB"
        )
