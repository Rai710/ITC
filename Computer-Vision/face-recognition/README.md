# Face Lab — Face Recognition

ITC computer vision project for local face enrollment, 1:N identification,
and 1:1 webcam verification. It uses MediaPipe Face Landmarker to locate and
align the face and OpenCV SFace to generate 128-dimensional embeddings.

## Pipeline

1. Detect exactly one face in the captured image.
2. Convert landmarks to five alignment points and align the face crop.
3. Generate and normalize a 128-dimensional SFace embedding.
4. Compare it against enrolled reference vectors using cosine similarity.
5. Report unmatched or uncertain candidates instead of forcing an identity.

The experimental matching threshold is 0.50 with a minimum difference of
0.08 between the two leading candidates. The live 1:1 demo collects 15
reference samples and requires at least four matching frames in a five-frame
window. These parameters are not calibrated as a security guarantee.

## Run locally

Use a separate Python 3.12 environment for this project; do not install
opencv-python together with opencv-contrib-python, as both provide cv2.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Both model files are retained locally in models/ and excluded from Git.
See models/README.md for their sources and setup.

Optional explicit webcam demos:

```powershell
python -m demos.landmarks_live
python -m demos.verify_live
```

Press Q to exit the webcam demo. In verification, R enrolls a temporary
reference and C clears it. Webcam use is opt-in.

## Verification

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic vectors/images, temporary profile storage, and
Streamlit AppTest. They do not open a camera or access actual face profiles.
Results are stored under evaluation/.

## Privacy and limitations

The working copy contains no original face photos, embeddings, or accounts.
data_wajah/ is intentionally empty except for .gitkeep. Enrollment is local;
profiles are not encrypted in this prototype. Do not publish photos or
biometric templates. This ITC project does not implement liveness or
anti-spoofing; those experiments belong to the separate Smart Class Gate
project. No accuracy metric or security capability is claimed beyond the
recorded tests.

Latest verification (27 December 2026): **16/16 tests passed** using the existing
Python environment. SFace successfully loaded and produced a normalized
128-dimensional embedding for a synthetic image, MediaPipe rejected a blank
image, and UI/profile tests passed. See evaluation/test-results.log. Live
recognition with a real person was not retested.
