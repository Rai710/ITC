# Reconstructed from the original checkpoint metadata, not the original training notebook.
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
TRAIN_ARGS = {'epochs': 30, 'imgsz': 640, 'batch': 16, 'optimizer': 'AdamW', 'lr0': 0.001, 'lrf': 0.01, 'weight_decay': 0.0005, 'patience': 30, 'cos_lr': True, 'seed': 0, 'deterministic': True, 'amp': True, 'rect': False}

def main():
    parser = argparse.ArgumentParser(description="Train segment on a local YOLO dataset")
    parser.add_argument("--data", required=True, type=Path, help="Local dataset YAML")
    parser.add_argument("--base-weights", required=True, type=Path, help="Local yolov8n-seg.pt file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not args.data.is_file() or not args.base_weights.is_file():
        parser.error("Provide existing local dataset YAML and base weights.")
    model = YOLO(str(args.base_weights.resolve()), task="segment")
    model.train(data=str(args.data.resolve()), device=args.device, workers=args.workers,
                val=True, project=str(ROOT / "runs"), name="train", **TRAIN_ARGS)

if __name__ == "__main__":
    main()
