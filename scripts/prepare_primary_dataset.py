"""Locate / normalize the primary Kaggle YOLO dataset and write configs/data.yaml."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kaggle_traffic_violation"
OUT = ROOT / "data" / "yolo" / "traffic_violation"
CFG = ROOT / "configs" / "data_traffic_violation.yaml"


def find_data_yaml(root: Path) -> Path:
    matches = list(root.rglob("data.yaml"))
    if not matches:
        raise FileNotFoundError(f"No data.yaml under {root}. Download the dataset first.")
    # Prefer the one next to images/labels
    for m in matches:
        if (m.parent / "images").exists() and (m.parent / "labels").exists():
            return m
    return matches[0]


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"Missing {RAW}. Run: python scripts/download_datasets.py --only priority")

    src_yaml = find_data_yaml(RAW)
    src_root = src_yaml.parent
    print(f"Found dataset at: {src_root}")

    OUT.mkdir(parents=True, exist_ok=True)
    # Copy/symlink structure into a clean project path
    for name in ("images", "labels"):
        src = src_root / name
        dst = OUT / name
        if dst.exists():
            shutil.rmtree(dst)
        print(f"Copying {src} -> {dst}")
        shutil.copytree(src, dst)

    with open(src_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names")
    if isinstance(names, dict):
        # YAML may be {0: car, 1: truck} or list
        names = [names[i] for i in sorted(names, key=lambda x: int(x))]

    cfg = {
        "path": str(OUT.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": len(names) if names else int(data.get("nc", 0)),
        "names": names if names else data.get("names"),
    }

    CFG.parent.mkdir(parents=True, exist_ok=True)
    with open(CFG, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    print(f"Wrote {CFG}")
    print(f"Classes ({cfg['nc']}): {cfg['names']}")


if __name__ == "__main__":
    main()
