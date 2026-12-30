# Old Photos Restoration Pipeline

An accurate, archival-first scanning and restoration pipeline for physical analog photographs (B&W, sepia, embossed paper, and faded vintage color prints) built for an attached **EPSON Perfection V30/V300** flatbed scanner on Windows and **Nano Banana** 1-call restoration with automated anti-hallucination QA and photo-lab printable export.

## Key Principles

- **Archival non-destructive capture**: Every physical print is scanned via Windows WinRT `Windows.Devices.Scanners.ImageScanner` (WIA 2.0) in lossless 24-bit RGB PNG with neutral `Brightness=0, Contrast=0` and zero driver clipping (`01_raw.png` is never modified). Supports both single-photo scanning and **single-pass multi-photo batch scanning** (`scan --single-pass`) that captures up to 4+ prints in one physical scan pass and splits them with neighbor-aware margins.
- **Accurate preprocessing & diagnostics**:
  - Automatic upright orientation (`0/90/180/270°`) via OpenCV YuNet (`FaceDetectorYN`) with an embossed-paper smoothing fallback.
  - Sub-degree deskew strictly from the physical outer paper contour perimeter (immune to diagonal interior curtains/buildings).
  - Plateau-locked border trimming for straight, scalloped, and wide postcard-style cream paper margins without walking into bright studio backdrops.
  - Luminance-regressed quadratic CIELAB print classifier (`bw_neutral`, `bw_yellowed_or_sepia`, `faded_analog_color`, `analog_color`), grain/dust/FFT texture diagnostics, and pure mathematical linear levels prep (`02_prepped_input.png`, zero ML).
- **1-call pure Nano Banana restoration & zero-stretch geometry**:
  - Classic CV/ML is strictly limited to detection, geometry, and verification — never used for restoration or upscaling.
  - Restores scratches, creases, tears, stains, embossed honeycomb/silk/matte paper textures, film grain, and honest historically grounded colors in 1 direct Nano Banana call + a pure global 1D PCHIP tone/chroma finish (`tone-finish`).
  - For prints whose native aspect ratio differs by `> 1.5%` from Nano Banana's fixed preset ratios (`2:3`, `3:4`, `4:3`, `3:2`), pure black pillarbox/letterbox padding is added before generation and stripped back afterward to keep `< 0.5%` aspect error and zero facial stretching.
- **Anti-hallucination verification**: Every candidate is ECC-registered pixel-for-pixel onto untouched `02_cropped.png`, audited with bidirectional Lucas-Kanade optical flow 5-point facial landmark drift (`% IOD`) and luminance-normalized SSIM, and rendered into a visual QA sheet (`04_qa_vN.png`).
- **Print-ready 10×15 cm export**: `scripts/export_printable.py` exports exact `3:2` / `2:3` (`10×15 cm`) JPEGs (`quality=96`, 4:4:4 chroma, embedded physical DPI) directly from lossless `05_final.png` masters into `results/printable/`.

## Repository Layout

```text
photo_restoration/
├── pyproject.toml                 # uv-managed Python environment
├── uv.lock                        # Locked dependencies
├── models/
│   └── face_detection_yunet_2023mar.onnx
├── pipeline/
│   ├── config.py                  # DPI rules, margins, workspace paths
│   ├── wia_scan.ps1               # WinRT ImageScanner controller for Epson V30/V300
│   ├── scanner.py                 # Preview, multi-photo bed detection, single-pass batch split
│   ├── preprocess.py              # Auto-orient, deskew, plateau border crop, diagnostics, linear prep
│   ├── verify.py                  # ECC registration, LK landmark drift, SSIM QA, 1D tone finish, finalize
│   └── manifest.py                # Per-photo atomic JSON audit trail
├── prompts/
│   └── restoration_rules.md       # 1-call Nano Banana restoration playbook & anti-hallucination rules
└── scripts/
    ├── restore_cli.py             # Main CLI entry point
    └── export_printable.py        # Smart 10x15 cm (3:2 / 2:3) print-ready JPEG exporter
```

Local working folders (`photos/` and `results/`) are created automatically on first run and excluded from git via `.gitignore`.

## Quickstart (`uv`)

```powershell
# 0. Install Python environment
uv sync

# 1. Check connected Epson scanner
uv run python scripts/restore_cli.py info

# 2. Fast 150 DPI full-bed preview + auto-detect 1 or more prints on the glass
uv run python scripts/restore_cli.py preview

# 3. High-DPI lossless capture (single pass for multiple prints on the bed)
uv run python scripts/restore_cli.py scan --from-last-preview --single-pass --dpi 600
# Or per-region capture: uv run python scripts/restore_cli.py scan --from-last-preview

# 4. Auto-orient, deskew, trim paper border, diagnose, and build linear-prepped input
uv run python scripts/restore_cli.py prep photo_0001
# Optional overrides: --rotate 90 --keep-border --no-deskew --crop x0,y0,x1,y1

# 5. Restore 02_prepped_input.png in 1 Nano Banana call (see prompts/restoration_rules.md),
#    then apply pure global 1D tone/chroma finish and run anti-hallucination QA
uv run python scripts/restore_cli.py tone-finish photos/photo_0001/03_restored_v1.png photos/photo_0001/03_restored_v2.png
uv run python scripts/restore_cli.py qa photo_0001 photos/photo_0001/03_restored_v2.png --version 2 --prompt-file photos/photo_0001/prompt_v1.txt

# 6. Approve verified version -> photos/photo_0001/05_final.png + results/photo_0001_orig.png + results/photo_0001_final.jpg
uv run python scripts/restore_cli.py finalize photo_0001 --version 2

# 7. Export all finalized photos to classic 10x15 cm printable JPEGs in results/printable/
uv run python scripts/export_printable.py

# 8. Check status of all photos in the workspace
uv run python scripts/restore_cli.py status
```
