# Traffic Vehicle Object Detection

Detect five vehicle classes: Auto, Bus, Car, Truck, and Two Wheeler. The model
is YOLOv8n trained at 640 px, 30 epochs, batch 16 in the selected D4V6 run.

## Results

Best validation epoch by mAP50–95 from each run:

| Run | Dataset version | Best epoch / total | Precision | Recall | mAP50 at best epoch | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| D4V5 | 4 | 47/50 | 87.95% | 82.66% | 86.04% | 65.37% |
| **D4V6** | 5 | 30/30 | 86.34% | 83.62% | 86.91% | **65.82%** |
| v6 | 3 | 38/40 | 88.22% | 84.04% | 86.07% | 65.05% |

D4V6 has the highest recorded mAP50 and mAP50–95, selected as the main checkpoint.
The dataset versions differ; this does not establish that D4V6 generalizes best
on a common unseen test set. No validation dataset was provided for re-evaluation.
These are saved validation results, not accuracy percentages.

![Training curves](evaluation/D4V6/results.png)

![Normalized confusion matrix](evaluation/D4V6/confusion_matrix_normalized.png)

- evaluation/D4V6/ includes the original metrics and plots for the chosen run.
- evaluation/experiment-logs/ preserves CSV history of all three runs for comparison.
- evaluation/run-comparison.csv records the selection criteria.
- evaluation/checkpoint-metadata.json records metrics and hyperparameters from best.pt.
- models/best.pt is retained locally (gitignored). Other checkpoints stay in original archives.

## Usage
From this folder, with ITC/requirements.txt installed:

    python predict.py --source path/to/traffic.jpg
    python train.py --data path/to/data.yaml --base-weights path/to/yolov8n.pt --device 0

train.py reconstructs core training arguments from the selected checkpoint; original
training data and notebook were not available here. It is not a byte-identical
reproduction. The .pt checkpoint requires compatible Ultralytics/PyTorch.

## Local smoke test

Both the retained checkpoint and prediction path were tested on a synthetic
640 x 640 gray image using CPU, Ultralytics 8.4.182 and PyTorch 2.14.1+cpu.
The model loaded, returned the expected task and class mapping, and produced zero
detections on that input. See evaluation/smoke-test.json. This confirms loading
and basic inference only, not performance on real traffic or hair images.
