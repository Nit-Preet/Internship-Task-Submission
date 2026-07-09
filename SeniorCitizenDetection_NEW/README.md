# 🏥 Senior Citizen Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?style=flat-square&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

A **real-time AI-powered system** that detects multiple persons in video or webcam feeds, predicts their **age and gender**, classifies senior citizens (60+), and automatically logs visit data to CSV/Excel — with both a **desktop GUI** and a **web dashboard**.

---

## ✨ Features

| Feature | Details |
|---|---|
| 👤 Multi-person detection | Detects multiple faces per frame simultaneously |
| 🎂 Age estimation | 8-bucket age classification (0–2 to 60–100) |
| ⚧ Gender prediction | Male / Female classification with confidence |
| 🧓 Senior citizen flagging | Auto-highlights persons aged 60+ in red |
| 📸 Snapshot saving | Auto-saves face crops of detected seniors |
| 🔁 Duplicate prevention | IOU + cooldown tracker prevents repeat logging |
| ⚡ FPS optimisation | Processes every N-th frame; resizes input for speed |
| 📊 CSV + Excel logging | Timestamped records with age, gender, confidence |
| 🖥️ Desktop GUI | Full Tkinter app with live stats panel |
| 🌐 Web Dashboard | Streamlit app with gallery, log viewer, download |

---

## 🖼️ Screenshots

> *(Add screenshots here after running the app — `output/snapshots/` will fill up automatically)*

---

## 📁 Project Structure

```
SeniorCitizenDetection/
│
├── main.py                  ← Desktop GUI (Tkinter)
├── streamlit_app.py         ← Web Dashboard (Streamlit)
├── requirements.txt
├── README.md
│
├── utils/
│   ├── __init__.py
│   └── detector.py          ← Core ML engine (reusable module)
│
├── models/                  ← Pre-trained model files (not in repo)
│   ├── deploy.prototxt
│   ├── res10_300x300_ssd_iter_140000_fp16.caffemodel
│   ├── age_deploy.prototxt
│   ├── age_net.caffemodel
│   ├── gender_deploy.prototxt
│   └── gender_net.caffemodel
│
└── output/
    ├── senior_log.csv       ← Auto-generated log
    ├── senior_log.xlsx      ← Exported on demand
    └── snapshots/           ← Face crops of detected seniors
        ├── senior_0001.jpg
        └── ...
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/SeniorCitizenDetection.git
cd SeniorCitizenDetection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download pre-trained models

Place all 6 files inside the `models/` folder:

| File | Download |
|---|---|
| `deploy.prototxt` | [OpenCV GitHub](https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt) |
| `res10_300x300_ssd_iter_140000_fp16.caffemodel` | [OpenCV 3rdparty](https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel) |
| `age_deploy.prototxt` | [GilLevi/AgeGenderDeepLearning](https://github.com/GilLevi/AgeGenderDeepLearning) |
| `age_net.caffemodel` | Same repo above |
| `gender_deploy.prototxt` | Same repo above |
| `gender_net.caffemodel` | Same repo above |

> **Quick alternative:** Clone [smahesh29/Gender-and-Age-Detection](https://github.com/smahesh29/Gender-and-Age-Detection) and copy the model files.

---

## 🚀 Running the App

### Desktop GUI
```bash
python main.py
```

### Web Dashboard
```bash
streamlit run streamlit_app.py
```
Then open `http://localhost:8501` in your browser.

---

## 🧠 How It Works

```
Video/Webcam Frame
       │
       ▼
 Face Detection  ──── OpenCV DNN (SSD ResNet-10)
       │
       ▼
 Age Estimation  ──── Caffe model (Levi & Hassner, 2015)
 Gender Prediction ── Caffe model (Levi & Hassner, 2015)
       │
       ▼
 Senior? (age ≥ 60)
       │
  ┌────┴────┐
  │ YES     │ NO
  ▼         ▼
 Log to    Draw green
 CSV +     bounding box
 Snapshot
 (if not duplicate)
```

### Duplicate Prevention
A face is only logged once per **30 seconds**. The system uses **Intersection-over-Union (IoU)** to match new detections against recently logged face positions — preventing the same person from being logged hundreds of times during a single visit.

### FPS Optimisation
- Detection runs every **3rd frame** (configurable via `PROCESS_EVERY_N`)
- Input is **resized to 300×300** for the detection network
- Last frame results are cached and redrawn on skipped frames

---

## 📦 Tech Stack

- **Computer Vision:** OpenCV 4.8+, OpenCV DNN module
- **ML Models:** Caffe (Levi & Hassner age/gender), SSD ResNet face detector
- **Desktop GUI:** Tkinter + Pillow
- **Web Dashboard:** Streamlit
- **Data:** Pandas, OpenPyXL

---

## 🔮 Future Improvements

- [ ] Upgrade to **InsightFace** or **DeepFace** for higher accuracy
- [ ] Add **YOLO** for faster multi-person tracking
- [ ] Face **re-identification** across frames
- [ ] **FastAPI** REST endpoint for deployment
- [ ] Docker containerisation
- [ ] Deploy Streamlit app to **Streamlit Cloud**

---

## 📄 References

- Levi, G., & Hassner, T. (2015). *Age and Gender Classification using Convolutional Neural Networks.* CVPR Workshops.
- [OpenCV Face Detector](https://github.com/opencv/opencv/tree/master/samples/dnn/face_detector)
- [smahesh29/Gender-and-Age-Detection](https://github.com/smahesh29/Gender-and-Age-Detection)

---

## 📝 License

MIT License — free to use, modify, and distribute.

---

> Built as part of an AI/ML internship project · Made with ❤️ and Python
