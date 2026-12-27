# ITC — Computer Vision Projects

Selected individual computer-vision projects and one collaborative ITC project.

| Project | Task | Selected model | Recorded validation metric |
|---|---|---|---:|
| [Traffic Vehicle Detection](object-detection/) | Bounding-box detection (5 classes) | YOLOv8n, D4V6 | Box mAP50–95: 65.82% |
| [Hair Segmentation](segmentation/) | Instance segmentation (3 hair types) | YOLOv8n-seg | Mask mAP50–95: 79.58% |
| [Face Lab](face-recognition/) | 1:N face identification and 1:1 verification | MediaPipe + OpenCV SFace | 16 tests passed; no accuracy claim |
| [Fall Detection Dashboard](fall-human/) | Per-person fall detection and monitoring | YOLO + ByteTrack + VideoMAE | See the linked project for evaluation and limitations |

The YOLO projects have inference and training entry points, historical evaluation artifacts,
and a locally retained best checkpoint in its models/ directory. D4V6 was selected
from three traffic runs by saved validation mAP50–95. Their dataset versions differ,
so the scores are not a controlled comparison on the same held-out dataset.

## Collaborative project

[Fall Detection Dashboard](https://github.com/Rai710/fall-human) is a team ITC project maintained in a separate repository and pinned here as a Git submodule. Raihan contributed fall-classification model development, backend/API, and model integration; see the linked repository for team roles and attribution.

To initialize the linked repository after cloning ITC, run `git submodule update --init --recursive` from the ITC root. No raw training data or model weights are included in the pinned project snapshot.

## Setup
Create a Python 3.12 environment for the YOLO projects and install requirements.txt. Face Lab uses its own environment and requirements.txt because it needs OpenCV contrib; see its README.
No API key is required. Prepare the authorized dataset YAML and base model weights
locally before training. Run prediction on your own local image/video.

Weights and raw datasets are retained or referenced locally, not committed by
default; see .gitignore. Check the model/data licenses and team permissions before
publishing any checkpoint or data. The Ultralytics checkpoint metadata reports
AGPL-3.0. These are academic project results, not production benchmarks.

Historical notebook outputs have been removed; aggregate metrics and training
plots were retained separately. All source copies were cleaned locally. No raw dataset upload or training rerun was performed.


