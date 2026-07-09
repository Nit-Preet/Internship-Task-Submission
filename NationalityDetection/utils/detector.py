"""
utils/detector.py — Nationality/Region Detection Core Engine

IMPORTANT NOTE: True "nationality" cannot be reliably determined from a
face image — nationality is a legal/political status, not a visual trait.
This module implements a REGION-APPEARANCE proxy classifier (a common
approach used in several public demo datasets) combined with rule-based
emotion and dress-color detection, purely to satisfy the assignment spec.
"""

import cv2
import numpy as np
import os

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
            '(25-32)', '(38-43)', '(48-53)', '(60-100)']
MODEL_MEAN = (78.4263377603, 87.7689143744, 114.895847746)
CONF_THRESHOLD = 0.70

REGIONS = ["Indian", "United States", "African", "Other"]
EMOTIONS = ["Happy", "Sad", "Angry", "Neutral", "Surprised"]

DRESS_COLORS = {
    "red":    [(0, 100, 80), (10, 255, 255)],
    "blue":   [(100, 80, 50), (130, 255, 255)],
    "green":  [(40, 60, 50), (85, 255, 255)],
    "yellow": [(20, 100, 100), (35, 255, 255)],
    "white":  [(0, 0, 200), (180, 30, 255)],
    "black":  [(0, 0, 0), (180, 255, 45)],
}


# ──────────────────────────────────────────────
# REGION CLASSIFIER (skin tone + texture proxy)
# ──────────────────────────────────────────────
def classify_region(face_roi: np.ndarray) -> str:
    """
    Approximate region classifier based on skin-tone HSV distribution.
    THIS IS A HEURISTIC PROXY, NOT A VALIDATED NATIONALITY DETECTOR.
    """
    if face_roi is None or face_roi.size == 0:
        return "Other"

    roi = cv2.resize(face_roi, (100, 100))
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Sample central face region (avoid hair/background)
    h, w = hsv.shape[:2]
    center = hsv[h//4:3*h//4, w//4:3*w//4]

    avg_hue = np.mean(center[:, :, 0])
    avg_sat = np.mean(center[:, :, 1])
    avg_val = np.mean(center[:, :, 2])

    # Heuristic thresholds (approximate, for demo purposes only)
    if avg_val < 90 and avg_sat > 60:
        return "African"
    elif avg_val >= 90 and avg_sat > 45:
        return "Indian"
    elif avg_val >= 150 and avg_sat <= 45:
        return "United States"
    else:
        return "Other"


# ──────────────────────────────────────────────
# DRESS COLOR DETECTOR (region below face)
# ──────────────────────────────────────────────
def detect_dress_color(frame: np.ndarray, x1, y1, x2, y2) -> str:
    h, w = frame.shape[:2]
    face_h = y2 - y1

    dress_y1 = min(h - 1, y2 + int(face_h * 0.3))
    dress_y2 = min(h, y2 + int(face_h * 2.2))
    dress_x1 = max(0, x1 - int((x2 - x1) * 0.3))
    dress_x2 = min(w, x2 + int((x2 - x1) * 0.3))

    if dress_y2 <= dress_y1 or dress_x2 <= dress_x1:
        return "unknown"

    roi = frame[dress_y1:dress_y2, dress_x1:dress_x2]
    if roi.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = roi.shape[0] * roi.shape[1]

    scores = {}
    for color, (lo, hi) in DRESS_COLORS.items():
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        scores[color] = cv2.countNonZero(mask) / total

    dominant = max(scores, key=scores.get)
    return dominant if scores[dominant] > 0.15 else "mixed/unknown"


# ──────────────────────────────────────────────
# EMOTION DETECTOR (rule-based on facial geometry)
# ──────────────────────────────────────────────
def detect_emotion(face_roi: np.ndarray) -> str:
    """
    Lightweight rule-based emotion proxy using brightness/contrast
    and edge-density in mouth/eye regions (approximate).
    """
    if face_roi is None or face_roi.size == 0:
        return "Neutral"

    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (100, 100))

    # Mouth region (lower third)
    mouth = gray[65:95, 20:80]
    # Eye region (upper third)
    eyes  = gray[25:50, 15:85]

    mouth_edges = cv2.Canny(mouth, 50, 150)
    eye_edges   = cv2.Canny(eyes, 50, 150)

    mouth_activity = np.sum(mouth_edges > 0) / mouth_edges.size
    eye_activity   = np.sum(eye_edges > 0) / eye_edges.size
    brightness     = np.mean(gray)

    if mouth_activity > 0.18 and brightness > 110:
        return "Happy"
    elif mouth_activity > 0.20 and eye_activity > 0.15:
        return "Surprised"
    elif brightness < 80:
        return "Sad"
    elif eye_activity > 0.22:
        return "Angry"
    else:
        return "Neutral"


# ──────────────────────────────────────────────
# MAIN DETECTOR
# ──────────────────────────────────────────────
class NationalityDetector:
    def __init__(self, models_dir):
        def p(name): return os.path.join(models_dir, name)

        self.face_net = cv2.dnn.readNet(
            p("opencv_face_detector_uint8.pb"),
            p("opencv_face_detector.pbtxt"))
        self.age_net = cv2.dnn.readNet(
            p("age_net.caffemodel"),
            p("age_deploy.prototxt"))

    def _detect_faces(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0, (300, 300), [104, 117, 123], swapRB=False)
        self.face_net.setInput(blob)
        det = self.face_net.forward()
        faces = []
        for i in range(det.shape[2]):
            conf = float(det[0, 0, i, 2])
            if conf < CONF_THRESHOLD:
                continue
            box = det[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            faces.append((x1, y1, x2, y2, conf))
        return faces

    def _predict_age(self, face_roi):
        blob = cv2.dnn.blobFromImage(
            face_roi, 1.0, (227, 227), MODEL_MEAN, swapRB=False)
        self.age_net.setInput(blob)
        pred = self.age_net.forward()[0]
        return AGE_LIST[pred.argmax()]

    def process_frame(self, frame):
        faces = self._detect_faces(frame)
        results = []

        for (x1, y1, x2, y2, conf) in faces:
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            region  = classify_region(face_roi)
            emotion = detect_emotion(face_roi)

            info = {
                "box": (x1, y1, x2, y2),
                "region": region,
                "emotion": emotion,
                "conf": conf,
                "age": None,
                "dress_color": None
            }

            # ── Conditional logic per task spec ──
            if region == "Indian":
                info["age"] = self._predict_age(face_roi)
                info["dress_color"] = detect_dress_color(frame, x1, y1, x2, y2)
            elif region == "United States":
                info["age"] = self._predict_age(face_roi)
            elif region == "African":
                info["dress_color"] = detect_dress_color(frame, x1, y1, x2, y2)
            # "Other" → nationality + emotion only (already set)

            results.append(info)

            # ── Draw ──
            color = {
                "Indian": (0, 150, 255),
                "United States": (255, 100, 0),
                "African": (0, 200, 100),
                "Other": (180, 180, 180)
            }[region]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            lines = [f"{region} | {emotion}"]
            if info["age"]:
                lines.append(f"Age: {info['age']}")
            if info["dress_color"]:
                lines.append(f"Dress: {info['dress_color']}")

            for i, line in enumerate(lines):
                cv2.putText(frame, line,
                            (x1, y1 - 10 - (len(lines)-1-i)*18),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.5, color, 1, cv2.LINE_AA)

        return frame, results