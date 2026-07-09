"""
utils/detector.py — Car Color Detection Core Engine
Handles: YOLO detection, color analysis, car/person counting
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────
# YOLO class IDs (COCO dataset)
CAR_CLASSES    = [2, 3, 5, 7]   # car, motorcycle, bus, truck
PERSON_CLASS   = 0

# Box colors (BGR format)
BOX_RED        = (0, 0, 220)    # for BLUE cars
BOX_BLUE       = (220, 80, 0)   # for all other cars
BOX_PERSON     = (0, 220, 120)  # for people

CONF_THRESHOLD = 0.40


# ──────────────────────────────────────────────────────────────
# COLOR DETECTOR
# ──────────────────────────────────────────────────────────────
def detect_car_color(roi: np.ndarray) -> str:
    """
    Detects dominant color of a car ROI using HSV color space.
    Returns color name as string.
    """
    if roi is None or roi.size == 0:
        return "unknown"

    # Resize for speed
    roi = cv2.resize(roi, (64, 64))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Define HSV color ranges
    color_ranges = {
        "blue":   [(100, 50,  50),  (130, 255, 255)],
        "red":    [(0,   50,  50),  (10,  255, 255)],
        "red2":   [(170, 50,  50),  (180, 255, 255)],   # red wraps in HSV
        "white":  [(0,   0,   200), (180, 30,  255)],
        "black":  [(0,   0,   0),   (180, 255, 50)],
        "silver": [(0,   0,   120), (180, 30,  200)],
        "yellow": [(20,  100, 100), (35,  255, 255)],
        "green":  [(40,  50,  50),  (85,  255, 255)],
        "orange": [(10,  100, 100), (20,  255, 255)],
    }

    scores = {}
    total_pixels = hsv.shape[0] * hsv.shape[1]

    for color, (lower, upper) in color_ranges.items():
        mask   = cv2.inRange(hsv,
                             np.array(lower, dtype=np.uint8),
                             np.array(upper, dtype=np.uint8))
        count  = cv2.countNonZero(mask)
        scores[color] = count / total_pixels

    # Merge two red ranges
    scores["red"] = scores.pop("red", 0) + scores.pop("red2", 0)

    dominant = max(scores, key=scores.get)

    # Only return if confident enough (>10% pixels)
    if scores[dominant] < 0.10:
        return "unknown"
    return dominant


# ──────────────────────────────────────────────────────────────
# MAIN DETECTOR CLASS
# ──────────────────────────────────────────────────────────────
class CarColorDetector:
    def __init__(self):
        # YOLOv8n — downloads automatically on first run
        self.model = YOLO("yolov8n.pt")
        self.stats = {
            "total_cars":    0,
            "blue_cars":     0,
            "other_cars":    0,
            "total_people":  0,
            "fps":           0.0,
        }
        self._fps_timer = time.time()

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        # FPS
        elapsed = time.time() - self._fps_timer
        self.stats["fps"] = round(1.0 / elapsed if elapsed > 0 else 0, 1)
        self._fps_timer   = time.time()

        results = self.model(frame,
                             conf=CONF_THRESHOLD,
                             verbose=False)[0]

        car_count    = 0
        blue_count   = 0
        other_count  = 0
        person_count = 0

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ── Person detection ──
            if cls_id == PERSON_CLASS:
                person_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              BOX_PERSON, 2)
                cv2.putText(frame, f"Person {conf:.0%}",
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.55, BOX_PERSON, 1, cv2.LINE_AA)

            # ── Car/vehicle detection ──
            elif cls_id in CAR_CLASSES:
                car_count += 1
                roi   = frame[y1:y2, x1:x2]
                color = detect_car_color(roi)

                if color == "blue":
                    blue_count += 1
                    box_color   = BOX_RED       # red box for blue cars
                    label       = f"BLUE car | conf:{conf:.0%}"
                else:
                    other_count += 1
                    box_color    = BOX_BLUE     # blue box for others
                    label        = f"{color.upper()} car | conf:{conf:.0%}"

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              box_color, 2)
                cv2.putText(frame, label,
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.55, box_color, 1, cv2.LINE_AA)

        # Update stats
        self.stats["total_cars"]   = car_count
        self.stats["blue_cars"]    = blue_count
        self.stats["other_cars"]   = other_count
        self.stats["total_people"] = person_count

        # ── HUD overlay ──
        h, w = frame.shape[:2]
        hud = (f"FPS:{self.stats['fps']}  |  "
               f"Cars:{car_count}  |  "
               f"Blue:{blue_count}  |  "
               f"People:{person_count}")
        cv2.rectangle(frame, (0, h - 28), (w, h), (20, 20, 30), -1)
        cv2.putText(frame, hud, (10, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1, cv2.LINE_AA)

        return frame