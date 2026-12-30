"""CLI entry point for the Old Photos Restoration v2 pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.config import DEFAULT_DPI, PREVIEW_DPI, PREVIEWS_DIR, ensure_workspace_dirs
from pipeline.manifest import list_photos
from pipeline.preprocess import build_linear_contrast_prep, preprocess_photo
from pipeline.scanner import (
    ScannerError,
    capture_preview,
    get_scanner_info,
    scan_batch_single_pass,
    scan_detected_photos,
)
from pipeline.verify import apply_natural_tone_finish, finalize_photo, verify_restoration


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_info(args: argparse.Namespace) -> int:
    res = get_scanner_info(device_hint=args.device)
    _print_json(res)
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    full_prompt = ""
    if args.prompt_file:
        full_prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        full_prompt = args.prompt
    res = verify_restoration(
        photo_id=args.photo_id,
        candidate_path=Path(args.candidate),
        version=args.version,
        prompt_summary=args.summary or "",
        full_prompt=full_prompt,
    )
    _print_json(res)
    return 0


def cmd_tone_finish(args: argparse.Namespace) -> int:
    res = apply_natural_tone_finish(
        input_path=Path(args.input),
        output_path=Path(args.output),
        chroma_scale=args.chroma_scale,
        a_shift=args.a_shift,
        b_shift=args.b_shift,
        highlight_pull=args.highlight_pull,
        midtone_lift=args.midtone_lift,
    )
    _print_json(res)
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    res = finalize_photo(
        photo_id=args.photo_id,
        version=args.version,
        use_aligned=args.use_aligned,
        jpeg_quality=args.jpeg_quality,
        notes=args.notes or "",
    )
    _print_json(res)
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    res = capture_preview(dpi=args.dpi, device_hint=args.device)
    _print_json(res)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    preview_data = None
    region_tuple = None

    if args.region:
        parts = [float(x) for x in args.region.split(",")]
        if len(parts) != 4:
            raise ValueError("--region must be 'left,top,width,height' in inches.")
        region_tuple = (parts[0], parts[1], parts[2], parts[3])

    if args.from_last_preview:
        latest_json = PREVIEWS_DIR / "latest_preview.json"
        if not latest_json.exists():
            raise ScannerError("No previous preview found. Run 'preview' first or omit --from-last-preview.")
        preview_data = json.loads(latest_json.read_text(encoding="utf-8"))

    indices = None
    if args.only:
        indices = [int(x.strip()) for x in args.only.split(",") if x.strip()]

    if args.single_pass:
        res = scan_batch_single_pass(
            preview_data=preview_data,
            dpi_override=args.dpi,
            label=args.label,
            selected_indices=indices,
            device_hint=args.device,
        )
        _print_json(res)
        return 0

    captured = scan_detected_photos(
        preview_data=preview_data,
        dpi_override=args.dpi,
        label=args.label,
        full_bed=args.full_bed,
        region_inches=region_tuple,
        selected_indices=indices,
        device_hint=args.device,
    )
    _print_json({"ok": True, "captured_count": len(captured), "photos": captured})
    return 0


def cmd_status(_args: argparse.Namespace) -> int:
    ensure_workspace_dirs()
    photos = list_photos()
    _print_json({"photo_count": len(photos), "photos": photos})
    return 0


def cmd_prep(args: argparse.Namespace) -> int:
    manual_crop = None
    if args.crop:
        parts = [int(x) for x in args.crop.split(",")]
        if len(parts) != 4:
            raise ValueError("--crop must be 'x0,y0,x1,y1' in pixels.")
        manual_crop = (parts[0], parts[1], parts[2], parts[3])
    res = preprocess_photo(
        photo_id=args.photo_id,
        rotate_cw=args.rotate,
        keep_border=args.keep_border,
        manual_crop=manual_crop,
        skip_deskew=args.no_deskew,
    )
    if not args.no_linear_prep:
        res["linear_prep"] = build_linear_contrast_prep(args.photo_id, strength=args.prep_strength)
    _print_json(res)
    return 0


def cmd_linear_prep(args: argparse.Namespace) -> int:
    res = build_linear_contrast_prep(
        photo_id=args.photo_id,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
        strength=args.strength,
    )
    _print_json(res)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="restore_cli",
        description="Epson WIA archival scanning and Nano Banana photo restoration CLI.",
    )
    p.add_argument("--device", default="EPSON", help="Scanner name substring hint (default: EPSON).")

    sub = p.add_subparsers(dest="command", required=True)

    sp_info = sub.add_parser("info", help="Query connected Epson scanner capabilities (non-intrusive).")
    sp_info.set_defaults(func=cmd_info)

    sp_prev = sub.add_parser("preview", help="Run a fast full-bed preview scan and auto-detect photos.")
    sp_prev.add_argument("--dpi", type=int, default=PREVIEW_DPI, help=f"Preview DPI (default: {PREVIEW_DPI}).")
    sp_prev.set_defaults(func=cmd_preview)

    sp_scan = sub.add_parser("scan", help="Acquire lossless high-DPI scan(s) for detected or specified regions.")
    sp_scan.add_argument("--dpi", type=int, default=None, help=f"Override DPI (50-1200; auto chooses 600 or 1200 based on print size, default fallback {DEFAULT_DPI}).")
    sp_scan.add_argument("--label", default=None, help="Optional label suffix for photo ID (e.g. 'grandma_1965').")
    sp_scan.add_argument("--from-last-preview", action="store_true", help="Reuse boxes from the last preview without scanning preview again.")
    sp_scan.add_argument("--only", default=None, help="Comma-separated region indices from preview to scan (e.g. '1,2').")
    sp_scan.add_argument("--full-bed", action="store_true", help="Scan the entire 8.5x11.7 inch flatbed.")
    sp_scan.add_argument("--single-pass", action="store_true", help="Scan all detected photos in ONE single high-DPI pass and split them into separate photo folders.")
    sp_scan.add_argument("--region", default=None, help="Explicit scan box 'left,top,width,height' in inches.")
    sp_scan.set_defaults(func=cmd_scan)

    sp_status = sub.add_parser("status", help="List all photos in the workspace and their pipeline stages.")
    sp_status.set_defaults(func=cmd_status)

    sp_prep = sub.add_parser("prep", help="Auto-orient, deskew, crop border, and analyze physical print diagnostics.")
    sp_prep.add_argument("photo_id", help="Photo ID folder name (e.g. photo_0001).")
    sp_prep.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None, help="Manual clockwise rotation override (default: auto face detection).")
    sp_prep.add_argument("--keep-border", action="store_true", help="Keep the vintage physical paper border instead of trimming it.")
    sp_prep.add_argument("--no-deskew", action="store_true", help="Skip fine sub-degree deskew.")
    sp_prep.add_argument("--crop", default=None, help="Manual crop 'x0,y0,x1,y1' in deskewed pixels.")
    sp_prep.add_argument("--no-linear-prep", action="store_true", help="Skip automatic 02_prepped_input.png linear contrast prep.")
    sp_prep.add_argument("--prep-strength", type=float, default=1.0, help="Linear contrast prep blend strength 0..1 (default: 1.0).")
    sp_prep.set_defaults(func=cmd_prep)

    sp_lp = sub.add_parser("linear-prep", help="Generate pure mathematical linear contrast stretched 02_prepped_input.png (zero ML).")
    sp_lp.add_argument("photo_id", help="Photo ID folder name (e.g. photo_0001).")
    sp_lp.add_argument("--low-pct", type=float, default=0.2, help="Black-point percentile (default: 0.2).")
    sp_lp.add_argument("--high-pct", type=float, default=99.8, help="White-point percentile (default: 99.8).")
    sp_lp.add_argument("--strength", type=float, default=1.0, help="Blend strength 0..1 (0=raw, 1=full stretch; default: 1.0).")
    sp_lp.set_defaults(func=cmd_linear_prep)

    sp_tf = sub.add_parser("tone-finish", help="Apply pure global 1D tone ease & natural color restraint (zero ML, zero spatial filter).")
    sp_tf.add_argument("input", help="Input restored image path.")
    sp_tf.add_argument("output", help="Output balanced PNG path.")
    sp_tf.add_argument("--chroma-scale", type=float, default=0.90, help="Global Lab chroma multiplier (default: 0.90).")
    sp_tf.add_argument("--a-shift", type=float, default=-0.35, help="Global Lab a* shift (default: -0.35).")
    sp_tf.add_argument("--b-shift", type=float, default=-0.35, help="Global Lab b* shift (default: -0.35).")
    sp_tf.add_argument("--highlight-pull", type=float, default=10.0, help="Gentle highlight pull at L=200 (default: 10.0).")
    sp_tf.add_argument("--midtone-lift", type=float, default=5.0, help="Gentle dark midtone lift at L=50 (default: 5.0).")
    sp_tf.set_defaults(func=cmd_tone_finish)

    sp_qa = sub.add_parser("qa", help="Register and audit a Nano Banana restoration candidate against 02_cropped.png.")
    sp_qa.add_argument("photo_id", help="Photo ID folder name (e.g. photo_0001).")
    sp_qa.add_argument("candidate", help="Path to Nano Banana output image.")
    sp_qa.add_argument("--version", type=int, default=None, help="Explicit version number (default: next sequential).")
    sp_qa.add_argument("--summary", default="", help="Short summary of prompt / changes.")
    sp_qa.add_argument("--prompt", default="", help="Full prompt text used.")
    sp_qa.add_argument("--prompt-file", default=None, help="Path to file containing full prompt text.")
    sp_qa.set_defaults(func=cmd_qa)

    sp_fin = sub.add_parser("finalize", help="Approve a verified restoration version and save orig scan + final JPEG to results/.")
    sp_fin.add_argument("photo_id", help="Photo ID folder name (e.g. photo_0001).")
    sp_fin.add_argument("--version", type=int, required=True, help="Verified version number to finalize.")
    sp_fin.add_argument("--use-aligned", action="store_true", help="Export ECC-aligned 600 DPI canvas instead of native Nano Banana pixels.")
    sp_fin.add_argument("--jpeg-quality", type=int, default=95, help="Final JPEG quality 1..100 (default: 95, 4:4:4 chroma).")
    sp_fin.add_argument("--notes", default="", help="Optional approval notes.")
    sp_fin.set_defaults(func=cmd_finalize)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ScannerError, ValueError, FileNotFoundError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
