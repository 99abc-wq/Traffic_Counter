# Traffic_Counter — Real-Time Vehicle and Pedestrian Counting

An end-to-end computer-vision pipeline for detecting, tracking, and counting vehicles and pedestrians across user-defined virtual lines in live webcam feeds and recorded videos. Built with **Ultralytics YOLO11n**, **ByteTrack**, and **OpenCV**.

---

## Features

- **Zero-Training Multimodal Detection:** Recognises `person`, `bicycle`, `car`, `motorcycle`, `bus`, and `truck` using pretrained `yolo11n.pt` weights (`imgsz=1280`).
- **Persistent Multi-Object Tracking:** Uses ByteTrack (`bytetrack.yaml`) to preserve track identities across frames and prevent duplicate counting via a per-session `counted_ids` set.
- **Interactive Virtual Line Selection:** Click any two points on the opening frame to draw horizontal, vertical, or diagonal counting lines, with 2D segment-intersection and cross-product `IN` / `OUT` classification.
- **Live HUD & Export:** Displays real-time FPS, category counts, and colour-coded bounding boxes (blue = uncounted vehicle, green = uncounted pedestrian, yellow = counted) while saving timestamped CSV logs and annotated `.mp4` videos.
- **Automated Ground-Truth Evaluation:** Includes `evaluate.py` to compute signed error and percentage accuracy against manual counts.

---

## Project Structure

```text
Traffic_Counter/
├── main.py                  # Core detection, tracking, line-crossing, and logging pipeline
├── evaluate.py              # Ground-truth accuracy evaluation script
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation and benchmark results
├── .gitignore               # Excludes model weights (*.pt) and large video files (*.mp4)
├── Data/                    # Input video clips (local)
└── Outputs/                 # Exported CSV crossing logs
    ├── counts.csv
    ├── pedestrian_counts.csv
    └── mixed_counts.csv