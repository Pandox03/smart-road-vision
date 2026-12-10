"""Fine-tune YOLO11n on NVIDIA GPU (RTX A3000 friendly defaults)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "yolo" / "traffic_violation" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="GPU id, e.g. 0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", default="traffic_violation_yolo11n_gpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("Smart Road Vision — GPU Fine-tuning")
    print("=" * 60)
    print(f"CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU            : {torch.cuda.get_device_name(0)}")
        print(f"VRAM (GB)      : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}")
    else:
        raise SystemExit("ERROR: CUDA GPU not detected. Install CUDA PyTorch first.")

    if not args.data.exists():
        raise SystemExit(f"Missing dataset config: {args.data}")

    model_path = args.model
    if args.resume:
        last = ROOT / "runs" / "detect" / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"No checkpoint to resume: {last}")
        model_path = str(last)
        print(f"Resuming from  : {model_path}")

    model = YOLO(model_path)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        patience=20,
        plots=True,
        resume=args.resume,
    )

    best = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    print("\nTraining finished.")
    print(f"Best weights: {best}")
    print("Please send best.pt (+ results.png / results.csv) back to Imad.")


if __name__ == "__main__":
    main()
