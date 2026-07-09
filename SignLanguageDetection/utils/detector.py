"""
utils/detector.py — Sign Language Detection Core Engine
"""

import cv2
import numpy as np
import pickle
import os
import mediapipe as mp
from datetime import datetime

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_ASSET = os.path.join(BASE, "hand_landmarker.task")

BaseOptions       = mp.tasks.BaseOptions
HandLandmarker    = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def is_allowed_time():
    return True   # Change to: 18 <= datetime.now().hour < 22 after testing


class SignDetector:
    def __init__(self, model_path=None):
        self.clf    = None
        self.labels = []

        # Load classifier
        if model_path and os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                data        = pickle.load(f)
                self.clf    = data['model']
                self.labels = data['labels']

        # MediaPipe hand detector
        if os.path.exists(MODEL_ASSET):
            options = HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=MODEL_ASSET),
                running_mode=VisionRunningMode.IMAGE,
                num_hands=1)
            self.detector = HandLandmarker.create_from_options(options)
        else:
            self.detector = None

    def _get_landmarks(self, frame):
        if self.detector is None:
            return None, None
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=rgb)
        result   = self.detector.detect(mp_image)
        if not result.hand_landmarks:
            return None, None
        feats = []
        for lm in result.hand_landmarks[0]:
            feats.extend([lm.x, lm.y])
        return feats, result.hand_landmarks[0]

    def process_frame(self, frame):
        out = frame.copy()

        if not is_allowed_time():
            now = datetime.now().strftime("%H:%M")
            cv2.putText(out,
                f"Active 6PM-10PM only | Now: {now}",
                (20, 50), cv2.FONT_HERSHEY_DUPLEX,
                0.8, (0, 0, 220), 2)
            return out, None, 0.0

        feats, landmarks = self._get_landmarks(frame)

        # Draw dots if hand found
        if landmarks:
            h, w = frame.shape[:2]
            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(out, (cx, cy), 5,
                           (100, 255, 180), -1)

        prediction, conf = None, 0.0
        if feats and self.clf:
            arr  = np.array(feats).reshape(1, -1)
            pred = self.clf.predict(arr)[0]
            prob = self.clf.predict_proba(arr)[0].max()
            if prob > 0.6:
                prediction = pred
                conf       = float(prob)

        if prediction:
            h, w = out.shape[:2]
            cv2.rectangle(out, (0, h-70), (w, h),
                          (20, 20, 40), -1)
            cv2.putText(out, prediction,
                        (20, h-25),
                        cv2.FONT_HERSHEY_DUPLEX,
                        1.5, (100, 255, 180), 2)
            cv2.putText(out, f"Confidence: {conf:.0%}",
                        (20, h-6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (180, 180, 180), 1)
        elif feats:
            cv2.putText(out, "Recognizing...",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (200, 200, 0), 1)

        return out, prediction, conf