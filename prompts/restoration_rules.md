# Nano Banana Old Photo Restoration Rules & Prompt Playbook

These rules govern every restoration run in `old_photos_restoration_v2`.

## Core Architecture: Profitable 1-Call Pure Nano Banana

- **Classic CV / ML is strictly for detection, geometry, and verification** (`scanner.py`, `preprocess.py`, `verify.py`) — NEVER used for restoration or upscaling.
- **All restoration, de-scratching, de-graining, detail recovery, and honest colorization are done strictly by Nano Banana.**
- **Profitable 1-call-per-photo discipline**:
  - Always generate in **1 direct Nano Banana call** anchored on `02_cropped.png` (never chain multiple generative Nano Banana passes, which increases both cost and hallucination drift!).
  - Only run a retry if our automated + visual QA (`verify.py`) flags a real defect or facial drift.

## Non-Negotiable Restoration Principles

1. **Zero Hallucination & Strict Identity Preservation**
   - Every person's exact facial bone structure, eye shape, gaze direction, eyebrows, nose, lips, mouth expression, ears, wrinkles, facial hair, hairline, age, and proportions MUST remain strictly identical to `02_cropped.png`.
   - Never beautify, de-age, modernize, or invent extra medals, buttons, text, or background items.
   - Always inspect 1:1 600 DPI detail crops of uniforms, medals, inscriptions, and accessories BEFORE writing the single-shot prompt so every historical detail is grounded in the real scan.

2. **100% Spotless Physical Restoration & Optical Clarity**
   - Explicitly instruct Nano Banana in that single call to eliminate **100% of scratches, hairline marks, emulsion scrapes, creases, tears, white dust, dark pinholes, chin/face blemishes, paper aging, and analog film grain** across EVERY surface (curtains, dark coats, dresses, faces, hands).
   - Restore crisp, clear medium-format optical focus (eyes, eyelashes, individual hairs, authentic skin pores and age lines, woven fabrics, sharp badges/filigree) — avoid extreme "ISO-50 digital smoothing" prompts which can bleach natural skin warmth and trigger small accessory hallucinations.

3. **Always Colorize & Restore Honest Natural Colors**
   - B&W / sepia / yellowed prints: lifelike, natural, varied skin tones and historically verified garment/uniform colors.
   - Faded vintage color prints: neutralize asymmetric dye fade/casts and restore authentic original colors.

## Per-Photo Workflow (1 Nano Banana Call — Proven `v4 + tone-finish` Sweet Spot)

1. `preview` → `scan --from-last-preview --single-pass --dpi 600` (archival 600 DPI lossless `01_raw.png`, splitting multi-photo flatbed batches in 1 hardware pass)
2. `prep <photo_id>` (YuNet auto-orientation with embossed-paper fallback, outer-contour deskew, plateau-locked border trim → `02_cropped.png` + diagnostics + `1.0` pure-arithmetic linear contrast prep → `02_prepped_input.png`)
3. **Zero-stretch aspect check**: if `02_cropped.png`'s aspect ratio differs by `> 1.5%` from Nano Banana's fixed preset ratios (`2:3`, `3:4`, `4:3`, `3:2`), symmetrically pad `02_prepped_input.png` with solid pure-black pillarbox/letterbox bars to the nearest enclosing preset, instruct Nano Banana to preserve the bars untouched, and crop the bars back off after generation (`< 0.5%` aspect error, zero facial widening/stretching). If a 1200 DPI scan shows microscopic matte-paper bumpiness, 2× area-resample to 600 DPI before generation and explicitly instruct 100% matte-paper stipple removal.
4. Visually inspect `02_cropped.png` (+ 1:1 detail crops for uniforms, medals, badges, buckles, and fine details)
5. Run **1 direct Nano Banana restoration call** sequentially (never concurrently, to avoid `HTTP 503` capacity bursts) using the proven prompt template below
6. `tone-finish <candidate> <finished.png>` (pure global 1D black-anchored PCHIP highlight/midtone ease + `-10%` chroma restraint + `-0.35` warmth balance — zero ML, zero spatial filtering)
7. `qa <photo_id> <finished.png>` (ECC registration, subpixel LK eye/landmark drift, luminance SSIM diff heatmap, zoomed 1:1 face QA sheet — always audited against untouched `02_cropped.png`)
8. `finalize <photo_id> --version N` → archives `photos/<photo_id>/05_final.png` and exports `results/<photo_id>_orig.png` + `results/<photo_id>_final.jpg` (quality 95, 4:4:4)
9. `uv run python scripts/export_printable.py` → exports exact `10×15 cm` (`3:2` / `2:3`) print-ready JPEGs from lossless `05_final.png` masters into `results/printable/`

## Proven 1-Call Prompt Template (`v4` Baseline — Best Detail + Identity Lock)

```text
Edit and restore the exact scanned photograph located at <ABS_PATH_TO_02_prepped_input.png>.
Keep the EXACT <ASPECT_RATIO> framing and composition (no cropping or zooming).

1. 100% SPOTLESS & ZERO-GRAIN DIGITAL SENSOR CLEANUP (HIGHEST PRIORITY):
   - Render the entire photograph as a completely clean, noiseless modern full-frame digital camera photograph shot at ISO 100 with a sharp prime lens — ZERO film grain, ZERO high-ISO noise, ZERO dark-fabric stippling, ZERO scratches, creases, dark pinholes, white dust specks, fogging, stains, or blemishes across the ENTIRE frame:
     * <LIST SPECIFIC VISIBLE DEFECTS BY LOCATION FROM 1:1 INSPECTION>
2. TRUE OPTICAL CLARITY & DETAIL ENHANCEMENT (WHILE KEEPING 100% EXACT IDENTITY):
   - Restore crisp, clean modern digital optical focus: sharp natural eyes and eyelashes, fine individual eyebrow/hair/beard strands, smooth lifelike natural skin texture (NEVER waxy or plastic), crisp fabric weave, and sharp verified accessories/details:
     * <LIST EXACT VERIFIED DETAILS FROM 1:1 CROP INSPECTION>
   - STRICT IDENTITY LOCK: Preserve EVERY person's exact facial bone structure, eye shape, gaze, eyebrows, nose, lips, expression, ears, wrinkles, hairline, age, and proportions identically to the input. Never beautify, de-age, or invent objects.
3. HONEST, WARM, LIFELIKE NATURAL COLORIZATION:
   - Lifelike, warm, healthy natural skin tones in natural balanced lighting (rich clean blacks without blowing out highlights; avoid "cool-neutral" bleaching).
   - <PER-SUBJECT VERIFIED NATURAL COLORS & BACKGROUND>
```
