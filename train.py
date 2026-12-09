"""Train a fresh YOLOv8 detection model on the dataset without using old_best.pt."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training."""
    default_data = Path(__file__).resolve().parent / "data.yaml"
    default_device = "0" if torch.cuda.is_available() else "cpu"

    parser = argparse.ArgumentParser(
        description="Train a fresh YOLOv8 model on the wide2 dataset."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLOv8 model or config (e.g. yolov8n.pt, yolov8s.pt, yolov8n.yaml).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help="Path to data.yaml.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=512, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help="Training device (e.g. '0' for GPU, 'cpu' for CPU).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader worker count (0 is safest on Windows).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Output project directory.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train_fresh",
        help="Run name inside the project directory.",
    )
    return parser.parse_args()


def main() -> None:
    """Load the base model and run training."""
    args = parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
    )

    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        print(f"Training complete. Best weights: {Path(save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
