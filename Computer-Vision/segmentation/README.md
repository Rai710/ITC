# Hair Type Instance Segmentation

YOLOv8n-seg detects pixel-level hair masks and classifies curly, straight, and wavy
hair. The webcam prototype can overlay masks and change their color interactively.

## Recorded validation

Selected checkpoint from training at 640 px, 30 epochs, batch 16, AdamW,
learning rate 0.001, cosine learning-rate schedule.

| Metric | Box | Mask |
|---|---:|---:|
| Precision | 73.47% | 74.15% |
| Recall | 92.09% | 92.86% |
| mAP50 | 90.21% | 91.05% |
| mAP50–95 | 78.66% | **79.58%** |

The original Colab training log records 125 validation images and 125 instances.
The table is from the stored checkpoint metadata (full precision in JSON).
It is not a fresh test-set evaluation.

![Historical training plot](evaluation/historical-training-plot.png)

- evaluation/validation-history.csv contains 30 recorded epoch rows plus final
  checkpoint re-validation, extracted from the notebook's saved text output.
- evaluation/checkpoint-metadata.json includes exact metrics and model hash.
- train.ipynb is a cleaned reconstruction of the experiment, using local data and
  model weights instead of Roboflow credentials or Google Drive paths.
- webcam_segmentation.py and webcam_recolor.py retain the original demo behavior,
  cleaned up with explicit camera entry points and local model paths.

## Usage

    python predict.py --source path/to/hair-image.jpg
    python webcam_segmentation.py --camera 0
    python webcam_recolor.py --camera 0
    python train.py --data path/to/data.yaml --base-weights path/to/yolov8n-seg.pt --device 0

Press Q or Esc to close the webcam window. Click GANTI WARNA in the recoloring demo.
The camera only activates if you explicitly launch one of the camera commands.
Current camera behavior was not retested. Raw training data, private photos,
credential-bearing notebook cells and unrelated alarm audio were excluded.

## Local smoke test

Both the retained checkpoint and prediction path were tested on a synthetic
640 x 640 gray image using CPU, Ultralytics 8.4.182 and PyTorch 2.14.1+cpu.
The model loaded, returned the expected task and class mapping, and produced zero
detections on that input. See evaluation/smoke-test.json. This confirms loading
and basic inference only, not performance on real traffic or hair images.
