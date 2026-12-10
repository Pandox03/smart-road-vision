"""Download professor datasets (Kaggle + Roboflow) into data/raw."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

KAGGLE_DATASETS = {
    "traffic-violation": "guisahanes/traffic-violation-detection-dataset",
    "traffic-object": "tailength/traffic-object",
}

ROBOFLOW_DATASETS = {
    # workspace/project/version — adjust version after checking Universe
    "violation-plates": {
        "workspace": "secure-protect",
        "project": "traffic-violation-detection-j6bwp",
        "version": 1,
    },
    "krispi": {
        "workspace": "public-mbdpy",
        "project": "krispi-skcr3",
        "version": 6,
    },
    "traffic-law": {
        "workspace": "zaine",
        "project": "traffic-law-violation",
        "version": 2,
    },
}


def download_kaggle(slug: str, out_dir: Path) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    out_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    print(f"[Kaggle] downloading {slug} -> {out_dir}")
    api.dataset_download_files(slug, path=str(out_dir), unzip=True)
    print(f"[Kaggle] done: {slug}")


def download_roboflow(key: str, name: str, meta: dict, out_dir: Path) -> None:
    from roboflow import Roboflow

    out_dir.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=key)
    project = rf.workspace(meta["workspace"]).project(meta["project"])
    print(f"[Roboflow] downloading {name} v{meta['version']} -> {out_dir}")
    dataset = project.version(meta["version"]).download("yolov8", location=str(out_dir))
    print(f"[Roboflow] done: {dataset.location}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["priority", "kaggle", "roboflow", "all"],
        default="priority",
        help="priority = traffic-violation only (recommended first)",
    )
    args = parser.parse_args()

    if args.only in {"priority", "kaggle", "all"}:
        # Always start with the small YOLO-ready set
        download_kaggle(
            KAGGLE_DATASETS["traffic-violation"],
            RAW / "kaggle_traffic_violation",
        )
        if args.only in {"kaggle", "all"}:
            download_kaggle(
                KAGGLE_DATASETS["traffic-object"],
                RAW / "kaggle_traffic_object",
            )

    if args.only in {"roboflow", "all"}:
        key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not key:
            raise SystemExit(
                "Set ROBOFLOW_API_KEY env var first (Roboflow account → settings → API key)."
            )
        for name, meta in ROBOFLOW_DATASETS.items():
            download_roboflow(key, name, meta, RAW / f"roboflow_{name}")

    print("\nAll requested downloads finished.")
    print(f"Raw data root: {RAW}")


if __name__ == "__main__":
    main()
