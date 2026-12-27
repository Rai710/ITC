import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Live hair-mask segmentation")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=ROOT/"models"/"best.pt")
    parser.add_argument("--conf", type=float, default=0.5)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Missing local model weights.")
    model = YOLO(str(args.weights.resolve()), task="segment")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera could not be opened.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model(frame, conf=args.conf, verbose=False)[0]
            cv2.imshow("Hair segmentation", result.plot(boxes=False, labels=True))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
