import cv2
import os
import csv

from modules.detection import detect_humans
from modules.pose import get_pose
from modules.feature_extractor import extract_features
from modules.anomaly import detect_anomaly

# ---------- OUTPUT ----------
os.makedirs("datasets/merged", exist_ok=True)

csv_path = "datasets/merged/le2i_features.csv"

csv_file = open(csv_path, mode="w", newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "score",
    "aspect",
    "center_y",
    "label"
])

# ---------- DATASET ----------
dataset_path = "datasets/kaggle/le2i"

# ---------- KEYWORDS ----------
anomaly_keywords = [
    "fall",
    "falling",
    "fd"
]

# ---------- LIMIT ----------
count = 0
max_images = 300

# ---------- LOOP ----------
for root, dirs, files in os.walk(dataset_path):

    for file in files:

        # stop after limit
        if count >= max_images:
            break

        if file.endswith(".png") or file.endswith(".jpg"):

            count += 1

            # progress update
            if count % 20 == 0:
                print(f"Processed {count} images")

            path = os.path.join(root, file)

            image = cv2.imread(path)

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
                folder_name = root.lower()

                label = 0

                for word in anomaly_keywords:

                    if word in folder_name:
                        label = 1
                        break

                # ---------- SAVE ----------
                csv_writer.writerow([
                    score,
                    features["aspect"],
                    features["center_y"],
                    label
                ])

csv_file.close()

print("\nLE2I feature extraction completed")