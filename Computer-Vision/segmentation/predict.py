import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Run local segment inference")
    parser.add_argument("--source", required=True, help="Local image/video/directory or explicit camera index")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Local checkpoint is missing. Place your authorized best.pt in models/.")
    if not 0 < args.conf <= 1:
        parser.error("Confidence must be in (0, 1].")
    source = int(args.source) if args.source.isdigit() else Path(args.source)
    if isinstance(source, Path) and not source.exists():
        parser.error("Source must be a local file, folder or camera index.")
    model = YOLO(str(args.weights.resolve()), task="segment")
    for _ in model.predict(source=source if isinstance(source, int) else str(source.resolve()),
                           conf=args.conf, device=args.device, imgsz=640, show=args.show,
                           save=True, stream=True, project=str(ROOT / "runs"), name="predict"):
        pass

if __name__ == "__main__":
    main()
