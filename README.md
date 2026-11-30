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
```

## Benchmark Results

| Test Scenario | Camera Setup | Frames | Avg FPS | Vehicles (Auto / Manual) | Vehicle Accuracy | Pedestrians (Auto / Manual) | Pedestrian Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Highway Traffic** (`traffic.mp4`) | Fixed elevated | 348 | 16.05 | 15 / 15 | 100.00% | 0 / 0 | 100.00% |
| **2. Crowded Street** (`pedestrians.mp4`) | Moving POV | 399 | 16.51 | 1 / 1 | 100.00% | 6 / 8 | 75.00% |
| **3. Urban Crosswalk** (`traffic-1.mp4`) | Fixed overhead | 1,280 | 16.37 | 13 / 14 | 92.86% | 29 / 31 | 93.55% |
| **Total / Aggregate** | — | **2,027** | **16.31** | **29 / 30** | **96.67%** | **35 / 39** | **89.74%** |

### Visual Output Samples

| Highway Traffic | Crowded Street (Foreground) | Crowded Street (Mid-Line) |
| :---: | :---: | :---: |
| ![Highway Output](assets/Highway.png) | ![Street Foreground](assets/street_foreground.png) | ![Street Mid-Line](assets/street_midline.png) |

| Crosswalk Line Setup | Crosswalk Diagonal | Crosswalk Final HUD |
| :---: | :---: | :---: |
| ![Crosswalk Setup](assets/crosswalk_line_setup.png) | ![Crosswalk Diagonal](assets/crosswalk_diagonal.png) | ![Crosswalk Final](assets/crosswalk_final_hud.png) |
