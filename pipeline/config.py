"""Central configuration for the old photos restoration pipeline."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = PROJECT_ROOT / "pipeline"
MODELS_DIR = PROJECT_ROOT / "models"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
PHOTOS_DIR = PROJECT_ROOT / "photos"
PREVIEWS_DIR = PHOTOS_DIR / "_previews"
RESULTS_DIR = PROJECT_ROOT / "results"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Epson Perfection V30/V300 WIA defaults
SCANNER_NAME_HINT = "EPSON"
WIA_MIN_DPI = 50
WIA_MAX_DPI = 1200

# Capture settings
PREVIEW_DPI = 150
DEFAULT_DPI = 600
SMALL_PRINT_DPI = 1200
SMALL_PRINT_MAX_DIM_INCHES = 3.6  # Prints <= ~9 cm longest side automatically get 1200 DPI
SCAN_MARGIN_MM = 8.0              # Safety margin around detected prints during high-DPI capture
MIN_PHOTO_SIZE_MM = 22.0          # Ignore specks smaller than ~2.2 cm (still catches 3x4 cm ID photos)
BED_EDGE_IGNORE_MM = 2.0          # Ignore outer 2 mm glass bezel shadow during detection


def ensure_workspace_dirs() -> None:
    """Create standard workspace directories if they do not exist."""
    for d in (PHOTOS_DIR, PREVIEWS_DIR, RESULTS_DIR, PROMPTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
