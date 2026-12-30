"""Per-photo manifest ledger for full auditability and reproducible restoration."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PHOTOS_DIR, ensure_workspace_dirs


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48]


def next_photo_id(label: str | None = None) -> str:
    """Generate the next sequential photo directory name, e.g. photo_0001 or photo_0001_label."""
    ensure_workspace_dirs()
    max_num = 0
    for p in PHOTOS_DIR.iterdir():
        if not p.is_dir() or p.name.startswith("_"):
            continue
        m = re.match(r"^photo_(\d+)", p.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
    base = f"photo_{max_num + 1:04d}"
    if label:
        slug = slugify(label)
        if slug:
            return f"{base}_{slug}"
    return base


def get_photo_dir(photo_id: str) -> Path:
    return PHOTOS_DIR / photo_id


def manifest_path(photo_dir: Path) -> Path:
    return photo_dir / "manifest.json"


def load_manifest(photo_dir: Path) -> dict[str, Any]:
    p = manifest_path(photo_dir)
    if not p.exists():
        return {
            "schema_version": 1,
            "photo_id": photo_dir.name,
            "created_at": utc_now_iso(),
            "source_media": "physical_paper_print",
            "color_policy": "always_colorize_and_restore_honest_colors",
            "scanner": {},
            "scan": {},
            "preprocess": {},
            "restorations": [],
            "final": {},
        }
    return json.loads(p.read_text(encoding="utf-8"))


def save_manifest(photo_dir: Path, data: dict[str, Any]) -> Path:
    photo_dir.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = utc_now_iso()
    p = manifest_path(photo_dir)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def list_photos() -> list[dict[str, Any]]:
    """Return summary entries for all photos in the workspace."""
    ensure_workspace_dirs()
    results: list[dict[str, Any]] = []
    for p in sorted(PHOTOS_DIR.iterdir()):
        if not p.is_dir() or p.name.startswith("_"):
            continue
        m = load_manifest(p)
        results.append(
            {
                "photo_id": p.name,
                "dir": str(p),
                "dpi": m.get("scan", {}).get("dpi"),
                "raw": bool(m.get("scan", {}).get("raw_file") and (p / m["scan"]["raw_file"]).exists()),
                "cropped": bool(
                    m.get("preprocess", {}).get("cropped_file")
                    and (p / m["preprocess"]["cropped_file"]).exists()
                ),
                "print_type": m.get("preprocess", {}).get("diagnostics", {}).get("detected_type"),
                "restorations": len(m.get("restorations", [])),
                "finalized": bool(m.get("final", {}).get("file")),
            }
        )
    return results
