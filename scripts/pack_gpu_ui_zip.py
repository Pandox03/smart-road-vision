"""Build Desktop ZIP: GPU UI pack with ByteTrack."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path.home() / "Desktop" / "PFA_SmartRoadVision_GPU_UI.zip"
PREFIX = "PFA_SmartRoadVision_GPU_UI"

FILES = [
    "README_GPU_UI.md",
    "setup_and_run_ui_gpu.bat",
    "run_web_ui.bat",
    "requirements-ui-gpu.txt",
    "yolo11n.pt",
    "models/best_traffic_violation_yolo11n.pt",
    "models/license_plate_yolov8n.pt",
    "configs/traffic_laws.csv",
    "web/app.py",
    "web/lanes.py",
    "web/speed.py",
    "web/violations.py",
    "web/plates.py",
    "web/templates/index.html",
    "web/static/css/app.css",
    "web/static/js/app.js",
    "data/sample_videos/pexels_traffic_5s.mp4",
    "data/sample_videos/pexels_traffic.mp4",
    "data/sample_videos/recommended_tracking_test.mp4",
    "data/sample_videos/traffic_demo_from_dataset.mp4",
]

# Also include any other web static assets if present
EXTRA_GLOBS = [
    "web/static/**/*",
]


def main() -> None:
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        raise SystemExit("Missing files:\n- " + "\n- ".join(missing))

    if OUT.exists():
        OUT.unlink()

    added: set[str] = set()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in FILES:
            src = ROOT / rel
            arc = f"{PREFIX}/{rel.replace(chr(92), '/')}"
            zf.write(src, arcname=arc)
            added.add(arc)
            print("+", arc, f"({src.stat().st_size / 1e6:.1f} MB)")

        for pattern in EXTRA_GLOBS:
            for src in ROOT.glob(pattern):
                if not src.is_file():
                    continue
                rel = src.relative_to(ROOT).as_posix()
                arc = f"{PREFIX}/{rel}"
                if arc in added:
                    continue
                zf.write(src, arcname=arc)
                added.add(arc)
                print("+", arc)

    print("\nZIP:", OUT)
    print("Size MB:", round(OUT.stat().st_size / 1e6, 1))
    print("Files:", len(added))


if __name__ == "__main__":
    main()
