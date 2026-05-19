# AI-Based Human Anomaly Detection & Intelligent Surveillance System

An intelligent real-time surveillance system that detects human anomalies such as falls, unsafe posture, and suspicious body orientation using **YOLOv8**, **MediaPipe**, **Machine Learning**, and **Gemini AI**.

---

# 📌 Project Overview

This project combines:
- Computer Vision
- Pose Estimation
- Machine Learning
- AI-based Reasoning
- Real-Time Monitoring

to create an advanced anomaly detection and intelligent surveillance system.

The system can:
- detect humans in real time
- analyze body posture
- identify anomalies/falls
- generate alerts
- explain anomalies using AI
- log datasets automatically
- train ML models using public + custom datasets

---

# 🚀 Features

## ✅ Real-Time Human Detection
- YOLOv8-based person detection
- Bounding-box tracking

## ✅ Pose Estimation
- MediaPipe landmark detection
- Human skeletal posture analysis

## ✅ Hybrid Anomaly Detection
- Pose-based analysis
- Body-angle analysis
- Aspect-ratio analysis
- Center-position analysis
- Temporal filtering

## ✅ AI-Powered Reasoning
- Gemini AI integration
- Human-readable anomaly explanations

## ✅ Machine Learning Pipeline
- CSV dataset generation
- Logistic Regression training
- Feature engineering

## ✅ Alert System
- Visual alerts
- Voice alerts
- Screenshot capture

## ✅ Dashboard
- Streamlit-based monitoring dashboard
- Dataset visualization
- Analytics

## ✅ Dataset Engineering
- Kaggle dataset integration
- Public surveillance datasets
- Custom webcam dataset logging

---

# 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core Programming |
| OpenCV | Image Processing |
| YOLOv8 | Human Detection |
| MediaPipe | Pose Estimation |
| Scikit-learn | Machine Learning |
| Streamlit | Dashboard |
| Gemini AI | AI Reasoning |
| Pandas | Dataset Handling |
| NumPy | Numerical Operations |
| pyttsx3 | Voice Alerts |

---

# 📂 Project Structure

```bash
anamoly-detection-project/
│
├── main.py
├── train_model.py
├── extract_har_features.py
├── extract_urfall_features.py
├── extract_le2i_features.py
├── merge_datasets.py
├── requirements.txt
│
├── modules/
│   ├── detection.py
│   ├── pose.py
│   ├── feature_extractor.py
│   ├── anomaly.py
│   ├── alert.py
│   ├── explain.py
│   ├── gemini_agent.py
│   ├── dashboard.py
│   └── ml_model.py
│
├── utils/
│   └── helpers.py
│
├── models/
│
├── output/
│   ├── screenshots/
│   └── data_log.csv
│
├── datasets/
│   ├── kaggle/
│   ├── merged/
│   └── processed/
│
└── venv/