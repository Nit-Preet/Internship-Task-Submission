"""
utils/detector.py — Hair Gender Detection Core Engine
Logic: Age 20-30 → judge by hair length | Outside 20-30 → normal gender
"""

import cv2
import numpy as np

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
AGE_LIST    = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
               '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_LIST = ['Male', 'Female']
MODEL_MEAN  = (78.4263377603, 87.7689143744, 114.895847746)

AGE_MIDPOINTS = {
    '(0-2)': 1, '(4-6)': 5, '(8-12)': 10, '(15-20)': 17,
    '(25-32)': 28, '(38-43)': 40, '(48-53)': 50, '(60-100)': 75
}

CONF_THRESHOLD = 0.70


# ──────────────────────────────────────────────
# HAIR LENGTH ANALYSER
# ──────────────────────────────────────────────
def analyse_hair_length(frame, x1, y1, x2, y2):
    """
    Estimates hair length by checking pixels ABOVE the face box.
    If significant dark/coloured region exists above = long hair.
    Returns: 'long' or 'short'
    """
    face_h = y2 - y1
    face_w = x2 - x1

    # Region above face (same width, half face height above)
    above_y1 = max(0, y1 - int(face_h * 0.6))
    above_y2 = max(0, y1)
    above_x1 = max(0, x1 - int(face_w * 0.2))
    above_x2 = min(frame.shape[1], x2 + int(face_w * 0.2))

    # Region beside/below chin (long hair falls to shoulders)
    side_y1  = y1
    side_y2  = min(frame.shape[0], y2 + int(face_h * 0.5))
    left_x1  = max(0, x1 - int(face_w * 0.4))
    left_x2  = max(0, x1)
    right_x1 = min(frame.shape[1], x2)
    right_x2 = min(frame.shape[1], x2 + int(face_w * 0.4))

    score = 0

    # Check above region for hair pixels
    if above_y2 > above_y1:
        above_roi = frame[above_y1:above_y2, above_x1:above_x2]
        if above_roi.size > 0:
            gray  = cv2.cvtColor(above_roi, cv2.COLOR_BGR2GRAY)
            # Hair pixels are typically darker than background
            dark  = np.sum(gray < 100) / gray.size
            score += dark * 2

    # Check side regions for shoulder-length hair
    for sx1, sx2 in [(left_x1, left_x2), (right_x1, right_x2)]:
        if sx2 > sx1 and side_y2 > side_y1:
            side_roi = frame[side_y1:side_y2, sx1:sx2]
            if side_roi.size > 0:
                gray = cv2.cvtColor(side_roi, cv2.COLOR_BGR2GRAY)
                dark = np.sum(gray < 120) / gray.size
                score += dark

    return 'long' if score > 0.35 else 'short'


# ──────────────────────────────────────────────
# MAIN DETECTOR
# ──────────────────────────────────────────────
class HairGenderDetector:
    def __init__(self, models_dir):
        import os
        def p(name): return os.path.join(models_dir, name)

        self.face_net = cv2.dnn.readNet(
            p("opencv_face_detector_uint8.pb"),
            p("opencv_face_detector.pbtxt"))
        self.age_net = cv2.dnn.readNet(
            p("age_net.caffemodel"),
            p("age_deploy.prototxt"))
        self.gender_net = cv2.dnn.readNet(
            p("gender_net.caffemodel"),
            p("gender_deploy.prototxt"))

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

    def _predict_age_gender(self, face_roi):
        blob = cv2.dnn.blobFromImage(
            face_roi, 1.0, (227, 227), MODEL_MEAN, swapRB=False)

        self.gender_net.setInput(blob)
        g_pred  = self.gender_net.forward()[0]
        gender  = GENDER_LIST[g_pred.argmax()]
        g_conf  = float(g_pred.max())

        self.age_net.setInput(blob)
        a_pred    = self.age_net.forward()[0]
        age_label = AGE_LIST[a_pred.argmax()]
        age_val   = AGE_MIDPOINTS[age_label]

        return gender, g_conf, age_label, age_val

    def process_frame(self, frame):
        faces   = self._detect_faces(frame)
        results = []

        for (x1, y1, x2, y2, conf) in faces:
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            gender, g_conf, age_label, age_val = \
                self._predict_age_gender(face_roi)

            # ── Core Logic ──
            in_range = 20 <= age_val <= 30

            if in_range:
                # Override gender based on hair length
                hair = analyse_hair_length(frame, x1, y1, x2, y2)
                predicted_gender = "Female" if hair == "long" else "Male"
                method = f"Hair({hair})"
                box_color = (255, 100, 200) if predicted_gender == "Female" \
                            else (100, 200, 255)
            else:
                # Use normal model prediction
                predicted_gender = gender
                method = "Model"
                hair   = "N/A"
                box_color = (0, 200, 100)

            results.append({
                "box":    (x1, y1, x2, y2),
                "gender": predicted_gender,
                "age":    age_label,
                "age_val": age_val,
                "method": method,
                "hair":   hair,
                "conf":   conf,
                "in_range": in_range,
                "color":  box_color
            })

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Labels
            line1 = f"{predicted_gender} | {age_label}"
            line2 = f"Method: {method} | Conf:{conf:.0%}"
            if in_range:
                line2 += " | AGE RANGE: 20-30"

            cv2.putText(frame, line1, (x1, y1 - 22),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.55, box_color, 1, cv2.LINE_AA)
            cv2.putText(frame, line2, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_DUPLEX,
                        0.45, box_color, 1, cv2.LINE_AA)

        return frame, results