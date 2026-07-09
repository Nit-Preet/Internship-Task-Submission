"""
train.py — Sign Language Data Collection + Training
"""

import cv2
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mediapipe as mp

BASE       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE, "data")
MODEL_DIR  = os.path.join(BASE, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.pkl")
os.makedirs(MODEL_DIR, exist_ok=True)

SIGNS   = ["Hello", "ThankYou", "Yes", "No", "ILoveYou"]
SAMPLES = 100

# ── New MediaPipe API ──
BaseOptions       = mp.tasks.BaseOptions
HandLandmarker    = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_ASSET = "hand_landmarker.task"

def download_hand_model():
    """Download MediaPipe hand landmarker model if not exists"""
    if not os.path.exists(MODEL_ASSET):
        import urllib.request
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        print("⬇️  Downloading hand landmarker model...")
        urllib.request.urlretrieve(url, MODEL_ASSET)
        print("✅ Downloaded!")

def extract_landmarks_from_image(img_path):
    """Extract landmarks from a saved image file"""
    img = cv2.imread(img_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB, data=rgb)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_ASSET),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1)

    with HandLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.hand_landmarks:
        return None

    feats = []
    for lm in result.hand_landmarks[0]:
        feats.extend([lm.x, lm.y])
    return feats

def collect_data():
    """Collect training images via webcam"""
    cap = cv2.VideoCapture(0)

    for sign in SIGNS:
        sign_dir = os.path.join(DATA_DIR, sign)
        os.makedirs(sign_dir, exist_ok=True)
        print(f"\n📸 Get ready for: {sign}")
        print("Press SPACE to start, Q to skip")

        # Wait screen
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.putText(frame,
                f"Sign: {sign} | SPACE=Start  Q=Skip",
                (10, 40), cv2.FONT_HERSHEY_DUPLEX,
                0.7, (0, 255, 0), 2)
            cv2.imshow("Collect Data", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                break
            if key == ord('q'):
                break

        # Collect samples
        count    = 0
        existing = len(os.listdir(sign_dir))
        while count < SAMPLES:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.putText(frame,
                f"Collecting {sign}: {count}/{SAMPLES}",
                (10, 40), cv2.FONT_HERSHEY_DUPLEX,
                0.7, (0, 200, 255), 2)
            cv2.imshow("Collect Data", frame)
            cv2.waitKey(1)
            fname = os.path.join(
                sign_dir, f"{existing+count:04d}.jpg")
            cv2.imwrite(fname, frame)
            count += 1

        print(f"✅ {count} samples collected for {sign}")

    cap.release()
    cv2.destroyAllWindows()

def train_model():
    print("\n🧠 Extracting landmarks and training...")
    X, y = [], []

    for sign in SIGNS:
        sign_dir = os.path.join(DATA_DIR, sign)
        if not os.path.exists(sign_dir):
            print(f"⚠️  No data folder for {sign}")
            continue
        files = [f for f in os.listdir(sign_dir)
                 if f.endswith('.jpg')]
        print(f"  Processing {sign}: {len(files)} images")
        for fname in files:
            path  = os.path.join(sign_dir, fname)
            feats = extract_landmarks_from_image(path)
            if feats:
                X.append(feats)
                y.append(sign)

    if not X:
        print("❌ No usable training data found!")
        print("   Make sure hands are visible in collected images.")
        return

    X = np.array(X)
    y = np.array(y)
    print(f"\n✅ Usable samples: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(
        n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"🎯 Model Accuracy: {acc:.2%}")

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': clf, 'labels': SIGNS}, f)
    print(f"💾 Model saved: {MODEL_PATH}")

if __name__ == "__main__":
    download_hand_model()
    print("\n=== Sign Language Training ===")
    print("1. Collect data")
    print("2. Train only")
    print("3. Collect + Train")
    choice = input("Choice (1/2/3): ").strip()
    if choice == "1":
        collect_data()
    elif choice == "2":
        train_model()
    elif choice == "3":
        collect_data()
        train_model()