"""
detector.py — Core detection engine
Handles: face detection, age/gender prediction,
         duplicate prevention, snapshot saving, confidence scores
"""

import cv2
import numpy as np
import pandas as pd
import os
import time
from datetime import datetime

# ──────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────
AGE_LIST    = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
               '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_LIST = ['Male', 'Female']
MODEL_MEAN  = (78.4263377603, 87.7689143744, 114.895847746)

# Midpoint mapping for numeric age comparison
AGE_MIDPOINTS = {
    '(0-2)': 1, '(4-6)': 5, '(8-12)': 10, '(15-20)': 17,
    '(25-32)': 28, '(38-43)': 40, '(48-53)': 50, '(60-100)': 75
}

SENIOR_THRESHOLD    = 60      # age value to classify as senior
DUPLICATE_COOLDOWN  = 30      # seconds before re-logging same face position
IOU_THRESHOLD       = 0.35    # overlap ratio to consider "same face"
PROCESS_EVERY_N     = 10       # only run detection every N frames (FPS boost)
CONFIDENCE_THRESHOLD = 0.70   # minimum face detection confidence


# ──────────────────────────────────────────────────────────────
# MODEL LOADER
# ──────────────────────────────────────────────────────────────
class ModelLoader:
    def __init__(self, models_dir: str):
        self.models_dir = models_dir
        self.face_net   = None
        self.age_net    = None
        self.gender_net = None

    def load(self):
        def p(name): return os.path.join(self.models_dir, name)

        self.face_net   = cv2.dnn.readNet(
            p("opencv_face_detector_uint8.pb"),
            p("opencv_face_detector.pbtxt"))
        self.age_net    = cv2.dnn.readNet(
            p("age_net.caffemodel"), p("age_deploy.prototxt"))
        self.gender_net = cv2.dnn.readNet(
            p("gender_net.caffemodel"), p("gender_deploy.prototxt"))
        return self

    def is_loaded(self):
        return all(n is not None for n in
                   [self.face_net, self.age_net, self.gender_net])


# ──────────────────────────────────────────────────────────────
# DUPLICATE TRACKER  (prevents re-logging same person every frame)
# ──────────────────────────────────────────────────────────────
class DuplicateTracker:
    """
    Stores recently logged bounding boxes + timestamps.
    A new detection is a duplicate if:
      - IOU with any stored box > IOU_THRESHOLD
      - AND time since last log < DUPLICATE_COOLDOWN seconds
    """
    def __init__(self):
        self._logged: list[dict] = []   # [{box, timestamp}]

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / float(area_a + area_b - inter)

    def is_duplicate(self, box) -> bool:
        now = time.time()
        # Clean expired entries
        self._logged = [e for e in self._logged
                        if now - e['ts'] < DUPLICATE_COOLDOWN]
        for entry in self._logged:
            if self._iou(box, entry['box']) > IOU_THRESHOLD:
                return True
        return False

    def register(self, box):
        self._logged.append({'box': box, 'ts': time.time()})


# ──────────────────────────────────────────────────────────────
# CSV / EXCEL LOGGER
# ──────────────────────────────────────────────────────────────
class Logger:
    COLUMNS = ["ID", "Age Range", "Age Value",
               "Gender", "Confidence", "Time of Visit", "Snapshot"]

    def __init__(self, output_dir: str):
        self.csv_path  = os.path.join(output_dir, "senior_log.csv")
        self.snap_dir  = os.path.join(output_dir, "snapshots")
        self.xlsx_path = os.path.join(output_dir, "senior_log.xlsx")
        os.makedirs(self.snap_dir, exist_ok=True)
        self._counter  = self._get_last_id()

    def _get_last_id(self) -> int:
        if os.path.exists(self.csv_path):
            try:
                df = pd.read_csv(self.csv_path)
                return len(df)
            except Exception:
                pass
        return 0

    def log(self, age_label: str, age_val: int,
            gender: str, confidence: float,
            face_roi: np.ndarray) -> str:
        self._counter += 1
        snap_name = ""

        # Save snapshot
        if face_roi is not None and face_roi.size > 0:
            snap_name = f"senior_{self._counter:04d}.jpg"
            snap_path = os.path.join(self.snap_dir, snap_name)
            cv2.imwrite(snap_path, face_roi)

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = {
            "ID": self._counter,
            "Age Range": age_label,
            "Age Value": age_val,
            "Gender": gender,
            "Confidence": f"{confidence:.2f}",
            "Time of Visit": now,
            "Snapshot": snap_name
        }

        if os.path.exists(self.csv_path):
            df = pd.read_csv(self.csv_path)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])

        df.to_csv(self.csv_path, index=False)
        return snap_name

    def export_excel(self):
        if os.path.exists(self.csv_path):
            df = pd.read_csv(self.csv_path)
            df.to_excel(self.xlsx_path, index=False)
            return self.xlsx_path
        return None

    def get_dataframe(self):
        if os.path.exists(self.csv_path):
            return pd.read_csv(self.csv_path)
        return pd.DataFrame(columns=self.COLUMNS)

    def total_logged(self) -> int:
        return self._counter


# ──────────────────────────────────────────────────────────────
# MAIN DETECTOR  (stateful — holds frame counter, tracker, etc.)
# ──────────────────────────────────────────────────────────────
class SeniorDetector:
    def __init__(self, models_dir: str, output_dir: str):
        self.loader    = ModelLoader(models_dir).load()
        self.logger    = Logger(output_dir)
        self.tracker   = DuplicateTracker()

        self._frame_no = 0          # for PROCESS_EVERY_N skipping
        self._last_results = []     # cache last detection results
        self.stats = {
            "total_faces": 0,
            "seniors_detected": 0,
            "fps": 0.0,
            "frame_count": 0
        }
        self._fps_timer = time.time()

    # ── Internal: detect faces ────────────────────────────────
    def _detect_faces(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),  # resize for speed
            1.0, (300, 300), [104, 117, 123], swapRB=False)
        self.loader.face_net.setInput(blob)
        det = self.loader.face_net.forward()

        faces = []
        for i in range(det.shape[2]):
            conf = float(det[0, 0, i, 2])
            if conf < CONFIDENCE_THRESHOLD:
                continue
            box = det[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            faces.append({"box": (x1, y1, x2, y2), "conf": conf})
        return faces

    # ── Internal: predict age + gender ───────────────────────
    def _predict(self, face_roi):
        blob = cv2.dnn.blobFromImage(
            face_roi, 1.0, (227, 227), MODEL_MEAN, swapRB=False)

        self.loader.gender_net.setInput(blob)
        g_pred  = self.loader.gender_net.forward()[0]
        gender  = GENDER_LIST[g_pred.argmax()]
        g_conf  = float(g_pred.max())

        self.loader.age_net.setInput(blob)
        a_pred    = self.loader.age_net.forward()[0]
        age_label = AGE_LIST[a_pred.argmax()]
        age_val   = AGE_MIDPOINTS[age_label]

        return gender, g_conf, age_label, age_val

    # ── Public: process one frame ─────────────────────────────
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        self._frame_no += 1
        self.stats["frame_count"] += 1

        # FPS calculation
        elapsed = time.time() - self._fps_timer
        if elapsed > 0:
            self.stats["fps"] = round(1.0 / elapsed, 1)
        self._fps_timer = time.time()

        # Skip detection frames for speed; reuse last results
        if self._frame_no % PROCESS_EVERY_N != 0:
            return self._draw(frame, self._last_results)

        faces = self._detect_faces(frame)
        results = []

        for face_data in faces:
            x1, y1, x2, y2 = face_data["box"]
            face_conf       = face_data["conf"]
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            gender, g_conf, age_label, age_val = self._predict(face_roi)
            is_senior = age_val >= SENIOR_THRESHOLD
            self.stats["total_faces"] += 1

            snap = ""
            if is_senior and not self.tracker.is_duplicate((x1, y1, x2, y2)):
                self.stats["seniors_detected"] += 1
                self.tracker.register((x1, y1, x2, y2))
                snap = self.logger.log(
                    age_label, age_val, gender, face_conf, face_roi)

            results.append({
                "box": (x1, y1, x2, y2),
                "gender": gender,
                "age_label": age_label,
                "age_val": age_val,
                "face_conf": face_conf,
                "g_conf": g_conf,
                "is_senior": is_senior,
                "snap": snap
            })

        self._last_results = results
        return self._draw(frame, results)

    # ── Internal: draw overlays ───────────────────────────────
    def _draw(self, frame: np.ndarray, results: list) -> np.ndarray:
        out = frame.copy()
        for r in results:
            x1, y1, x2, y2 = r["box"]
            color  = (0, 0, 220) if r["is_senior"] else (50, 200, 50)
            label1 = f"{r['gender']} | {r['age_label']}"
            label2 = f"Conf: {r['face_conf']:.0%}"
            tag    = "  SENIOR CITIZEN" if r["is_senior"] else ""

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Background pill for text
            for idx, text in enumerate([label1 + tag, label2]):
                cv2.putText(out, text,
                            (x1, y1 - 28 + idx * 18),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.55, color, 1, cv2.LINE_AA)

        # HUD overlay
        h, w = out.shape[:2]
        hud = (f"FPS: {self.stats['fps']}  |  "
               f"Faces: {self.stats['total_faces']}  |  "
               f"Seniors Logged: {self.stats['seniors_detected']}")
        cv2.putText(out, hud, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (200, 200, 200), 1, cv2.LINE_AA)
        return out
