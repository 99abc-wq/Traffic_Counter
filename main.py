import argparse
import csv
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class IDs relevant to vehicles and pedestrians
CLASS_MAP = {
    0: ("person", "Pedestrian"),
    1: ("bicycle", "Vehicle"),
    2: ("car", "Vehicle"),
    3: ("motorcycle", "Vehicle"),
    5: ("bus", "Vehicle"),
    7: ("truck", "Vehicle"),
}
TARGET_CLASSES = list(CLASS_MAP.keys())


def ccw(A, B, C):
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_intersect(A, B, C, D):
    """Return True if line segment AB intersects segment CD."""
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)


def get_side(line_start, line_end, point):
    """Determine which side of the directed line a point lies on."""
    return (line_end[0] - line_start[0]) * (point[1] - line_start[1]) - (
        line_end[1] - line_start[1]
    ) * (point[0] - line_start[0])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-Time Vehicle and Pedestrian Counter (YOLO11n + ByteTrack)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Path to video file or webcam index (e.g., 0)",
    )
    parser.add_argument(
        "--model", type=str, default="yolo11n.pt", help="YOLO model weights"
    )
    parser.add_argument(
        "--conf", type=float, default=0.35, help="Detection confidence threshold"
    )
    parser.add_argument(
        "--line-y",
        type=float,
        default=0.6,
        help="Relative vertical position of the horizontal counting line (0.0 to 1.0)",
    )
    parser.add_argument(
        "--csv-out",
        type=str,
        default="outputs/counts.csv",
        help="Path to save CSV count log",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default="",
        help="Optional path to save annotated output video (e.g., outputs/annotated.mp4)",
    )
    return parser.parse_args()

def select_line_interactive(frame):
    """Click two points on the first frame to define a custom counting line."""
    points = []
    preview = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(preview, (x, y), 6, (0, 255, 255), -1)
            if len(points) == 2:
                cv2.line(preview, points[0], points[1], (0, 255, 255), 3)
            cv2.imshow("Draw Virtual Line (Click 2 points, then press SPACE)", preview)

    win_name = "Draw Virtual Line (Click 2 points, then press SPACE)"
    cv2.imshow(win_name, preview)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord(" ") and len(points) == 2:
            break
        elif key == ord("r"):  # press 'r' to reset points
            points.clear()
            preview = frame.copy()
            cv2.imshow(win_name, preview)
        elif key == ord("q"):
            cv2.destroyWindow(win_name)
            raise SystemExit("Line selection cancelled.")

    cv2.destroyWindow(win_name)
    return points[0], points[1]


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.csv_out) or ".", exist_ok=True)

    # Open video source (webcam index or file path)
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read first frame from video.")
    line_start, line_end = select_line_interactive(first_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind to frame 0

    # Optional video writer
    writer = None
    if args.save_video:
        os.makedirs(os.path.dirname(args.save_video) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, video_fps, (width, height))

    # Load YOLO11n model (auto-downloads on first run)
    model = YOLO(args.model)

    # State tracking
    prev_positions = {}  # track_id -> (cx, cy)
    counted_ids = set()  # prevents duplicate counts for the same track ID
    category_counts = defaultdict(int)  # Pedestrian / Vehicle
    class_counts = defaultdict(int)  # car, person, bus, etc.
    direction_counts = defaultdict(int)  # IN / OUT

    # Open CSV file for logging
    csv_file = open(args.csv_out, mode="w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(
        ["frame_no", "video_time_sec", "track_id", "class_name", "category", "direction"]
    )

    frame_no = 0
    fps_list = []
    prev_time = time.perf_counter()

    print("Processing started. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_no += 1
            curr_time = time.perf_counter()
            inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            fps_list.append(inst_fps)

            # Run YOLO11n detection + ByteTrack tracking
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=TARGET_CLASSES,
                conf=args.conf,
                imgsz=1280,
                verbose=False,
            )

            # Draw virtual counting line
            cv2.line(frame, line_start, line_end, (0, 255, 255), 2)

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                xyxy_list = boxes.xyxy.cpu().numpy()
                track_ids = boxes.id.int().cpu().tolist()
                cls_ids = boxes.cls.int().cpu().tolist()

                for box, track_id, cls_id in zip(xyxy_list, track_ids, cls_ids):
                    x1, y1, x2, y2 = map(int, box)
                    class_name, category = CLASS_MAP[cls_id]

                    # Use bottom-center (footpoint) for more accurate ground-plane crossing
                    cx = (x1 + x2) // 2
                    cy = y2
                    curr_pt = (cx, cy)

                    # Check line crossing
                    if track_id in prev_positions and track_id not in counted_ids:
                        prev_pt = prev_positions[track_id]
                        if segments_intersect(prev_pt, curr_pt, line_start, line_end):
                            counted_ids.add(track_id)
                            side = get_side(line_start, line_end, curr_pt)
                            direction = "IN" if side > 0 else "OUT"

                            category_counts[category] += 1
                            class_counts[class_name] += 1
                            direction_counts[direction] += 1

                            video_time = round(frame_no / video_fps, 2)
                            csv_writer.writerow(
                                [
                                    frame_no,
                                    video_time,
                                    track_id,
                                    class_name,
                                    category,
                                    direction,
                                ]
                            )

                    prev_positions[track_id] = curr_pt

                    # Visualisation: bounding box, ID, and footpoint
                    color = (0, 200, 0) if category == "Pedestrian" else (255, 140, 0)
                    if track_id in counted_ids:
                        color = (0, 255, 255)  # highlight counted objects

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, curr_pt, 4, color, -1)
                    label = f"ID {track_id} | {class_name}"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

            # HUD overlay for live counts and FPS
            overlay_lines = [
                f"FPS: {inst_fps:.1f}",
                f"Vehicles: {category_counts['Vehicle']} | Pedestrians: {category_counts['Pedestrian']}",
                f"IN: {direction_counts['IN']} | OUT: {direction_counts['OUT']}",
            ]
            cv2.rectangle(frame, (10, 10), (420, 105), (0, 0, 0), -1)
            for idx, text in enumerate(overlay_lines):
                cv2.putText(
                    frame,
                    text,
                    (20, 38 + idx * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            if writer:
                writer.write(frame)

            cv2.imshow("Vehicle & Pedestrian Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer:
            writer.release()
        csv_file.close()
        cv2.destroyAllWindows()

    avg_fps = float(np.mean(fps_list)) if fps_list else 0.0
    print("\n--- Run Summary ---")
    print(f"Frames processed : {frame_no}")
    print(f"Average FPS      : {avg_fps:.2f}")
    print(f"Total Vehicles   : {category_counts['Vehicle']}")
    print(f"Total Pedestrians: {category_counts['Pedestrian']}")
    print(f"Per-class counts : {dict(class_counts)}")
    print(f"CSV saved to     : {args.csv_out}")


if __name__ == "__main__":
    main()