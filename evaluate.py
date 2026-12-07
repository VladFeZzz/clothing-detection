import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "processed" / "data.yaml"
DEFAULT_WEIGHTS = ROOT / "runs" / "detect" / "clean7-yolo11" / "weights" / "best.pt"


def select_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained detector on test data.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--device",
        default=None,
        help="Override automatic device selection (CUDA, MPS, then CPU).",
    )
    parser.add_argument("--batch", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    weights_path = args.weights.resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        batch=args.batch,
        device=args.device or select_device(),
        workers=0,
        project=str(ROOT / "runs" / "detect"),
        name="clean7-test",
    )


if __name__ == "__main__":
    main()
