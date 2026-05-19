import cv2
import pandas as pd
import csv
import os

from modules.detection import detect_humans
from modules.pose import get_pose
from modules.feature_extractor import extract_features
from modules.anomaly import detect_anomaly

# ---------- OUTPUT ----------
os.makedirs("datasets/merged", exist_ok=True)

csv_path = "datasets/merged/har_features.csv"

csv_file = open(csv_path, mode="w", newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "score",
    "aspect",
    "center_y",
    "label"
])

# ---------- LOAD CSV ----------
train_csv = "datasets/kaggle/har/Human Action Recognition/Training_set.csv"

df = pd.read_csv(train_csv)

print(df.head())

# ---------- LOOP ----------
for index, row in df.head(200).iterrows():
    if index % 20 == 0:
        print(f"Processed {index} images")
    image_name = row["filename"]

    activity = str(row["label"]).lower()

    image_path = os.path.join(
        "datasets/kaggle/har/Human Action Recognition/train",
        image_name
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    persons = detect_humans(image)

    for person in persons:

        x1, y1, x2, y2 = person["box"]

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        landmarks = get_pose(crop)

        features = extract_features(
            landmarks,
            (x1, y1, x2, y2),
            image.shape
        )

        score = detect_anomaly(features)

        # ---------- LABEL ----------
        anomaly_actions = [
            "fall",
            "fight",
            "collapse"
        ]

        label = 0

        for word in anomaly_actions:
            if word in activity:
                label = 1
                break

        # ---------- SAVE ----------
        csv_writer.writerow([
            score,
            features["aspect"],
            features["center_y"],
            label
        ])

print("\nHAR feature extraction completed")

csv_file.close()