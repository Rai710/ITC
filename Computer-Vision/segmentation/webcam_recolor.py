import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255),
          (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def main():
    parser = argparse.ArgumentParser(description="Interactive hair mask recoloring (original prototype cleaned)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "best.pt")
    parser.add_argument("--conf", type=float, default=0.711)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Missing local model weights.")
    model = YOLO(str(args.weights.resolve()), task="segment")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Camera could not be opened.")
    window = "Hair Segmentation - YOLOv8"
    color_index = 0

    def change_color(event, x, y, flags, param):
        nonlocal color_index
        if event == cv2.EVENT_LBUTTONDOWN and 10 <= x <= 180 and 10 <= y <= 60:
            color_index = (color_index + 1) % len(COLORS)

    try:
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, change_color)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            output = frame.copy()
            results = model(frame, conf=args.conf, retina_masks=True, verbose=False)
            for result in results:
                if result.masks is None:
                    continue
                for mask in result.masks.data.cpu().numpy():
                    mask = cv2.resize(mask, (frame.shape[1], frame.shape[0])) > 0.5
                    color = np.array(COLORS[color_index], dtype=np.float32)
                    output[mask] = (frame[mask] * 0.55 + color * 0.45).astype(np.uint8)
            cv2.rectangle(output, (10, 10), (180, 60), (50, 50, 50), -1)
            cv2.putText(output, "GANTI WARNA", (25, 43), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            cv2.imshow(window, output)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
