import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "clean7-yolo11" / "weights" / "best.pt"


def select_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect clothing in an image.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--device",
        default=None,
        help="Override automatic device selection (CUDA, MPS, then CPU).",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = args.source.resolve()
    weights_path = args.weights.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Image not found: {source_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    model.predict(
        source=str(source_path),
        imgsz=640,
        conf=args.conf,
        device=args.device or select_device(),
        save=True,
        project=str(ROOT / "runs" / "predict"),
        name="clothing-clean7-yolo11",
    )


if __name__ == "__main__":
    main()
