import cv2
import os
import time
import csv
import pyttsx3

from modules.detection import detect_humans
from modules.pose import get_pose
from modules.feature_extractor import extract_features
from modules.anomaly import detect_anomaly
from modules.alert import draw_alert
from modules.gemini_agent import analyze_anomaly
from utils.helpers import crop_person
from modules.ml_model import predict_anomaly

# ---------- FOLDERS ----------
os.makedirs("output/screenshots", exist_ok=True)
os.makedirs("output", exist_ok=True)

# ---------- CSV ----------
csv_path = "output/data_log.csv"

file_exists = os.path.isfile(csv_path)

csv_file = open(csv_path, mode="a", newline="")

csv_writer = csv.writer(csv_file)

if not file_exists:
    csv_writer.writerow([
        "timestamp",
        "x1", "y1", "x2", "y2",
        "score",
        "aspect",
        "center_y",
        "is_anomaly",
        "label"
    ])

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)

# ---------- VOICE ----------
engine = pyttsx3.init()
alert_spoken = False

# ---------- STATES ----------
anomaly_counter = 0
last_state = None
label = 0
blink = False

# ---------- CSV THROTTLING ----------
last_log_time = 0

# ---------- MAIN LOOP ----------
while True:

    ret, frame = cap.read()

    if not ret or frame is None:
        continue

    # resize
    frame = cv2.resize(frame, (640, 480))

    # detect persons
    persons = detect_humans(frame)

    frame_has_anomaly = False

    # ---------- PERSON LOOP ----------
    for person in persons:

        x1, y1, x2, y2 = person["box"]

        confidence = person["confidence"]

        # safe bbox
        H, W = frame.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(W, x2)
        y2 = min(H, y2)

        # crop
        person_img = crop_person(
            frame,
            (x1, y1, x2, y2)
        )

        if person_img.size == 0:
            continue

        # pose
        landmarks = get_pose(person_img)

        # features
        features = extract_features(
            landmarks,
            (x1, y1, x2, y2),
            frame.shape
        )
        if (
        features is None
        or "aspect" not in features
        or "center_y" not in features
        ):
            continue

        # anomaly score
        score = detect_anomaly(features)

       
        # anomaly decision
        features["score"] = score

        prediction, probability = predict_anomaly(features)

        is_anomaly = prediction == 1

        # ---------- DRAW ----------
        draw_alert(
            frame,
            (x1, y1, x2, y2),
            is_anomaly
        )

        # YOLO confidence
        cv2.putText(frame,
                    f"YOLO: {confidence:.2f}",
                    (x1, y1 - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2)

        # score
        cv2.putText(
                frame,
                f"Confidence: {probability:.2f}",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

        # ---------- CSV LOGGING ----------
        current_time = time.time()

        if current_time - last_log_time > 0.3:

            csv_writer.writerow([
                int(current_time),
                x1, y1, x2, y2,
                score,
                features["aspect"],
                features["center_y"],
                int(is_anomaly),
                label
            ])

            csv_file.flush()

            last_log_time = current_time

        # anomaly flag
        if is_anomaly:
            frame_has_anomaly = True

        
    # ---------- TEMPORAL FILTER ----------
    if frame_has_anomaly:
        anomaly_counter += 1
    else:
        anomaly_counter = 0

    final_anomaly = anomaly_counter >= 4
    # ---------- GEMINI AI ----------
    if final_anomaly:
            try:

                explanation = analyze_anomaly(
                    score,
                    features
                )

                print("\nAI ANALYSIS:")
                print(explanation)

            except Exception as e:
                print("Gemini Error:", e)


    # ---------- TERMINAL ----------
    current_state = "ANOMALY" if final_anomaly else "NORMAL"

    if current_state != last_state:

        print("🔴 Anomaly Detected" if final_anomaly else "🟢 Normal")

        last_state = current_state

    # ---------- ALERT UI ----------
    blink = not blink

    if final_anomaly and blink:

        cv2.putText(frame,
                    "ALERT: ANOMALY DETECTED",
                    (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

   # ---------- VOICE ALERT ----------

    if final_anomaly:

    # speak only once per anomaly event
        if not alert_spoken:

            engine.say("Warning anomaly detected")
            engine.runAndWait()

            alert_spoken = True

        else:

            # reset when normal again
             alert_spoken = False

    # ---------- SAVE SCREENSHOT ----------
    if final_anomaly:

        filename = f"output/screenshots/{int(time.time())}.jpg"

        cv2.imwrite(filename, frame)

    # ---------- LABEL DISPLAY ----------
    cv2.putText(frame,
                f"Label: {'ANOMALY' if label else 'NORMAL'}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if label else (0, 255, 0),
                2)

    # ---------- CONTROLS ----------
    cv2.putText(frame,
                "A=Anomaly  N=Normal  S=Screenshot  Q=Quit",
                (10, 460),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2)

    # ---------- DISPLAY ----------
    cv2.imshow("AI Anomaly Detection", frame)

    # ---------- KEYBOARD ----------
    key = cv2.waitKey(1) & 0xFF

    # anomaly label
    if key == ord('a'):

        label = 1

        print("Label set → ANOMALY")

    # normal label
    elif key == ord('n'):

        label = 0

        print("Label set → NORMAL")

    # screenshot
    elif key == ord('s'):

        filename = f"output/screenshots/manual_{int(time.time())}.jpg"

        cv2.imwrite(filename, frame)

        print("Screenshot saved")

    # quit
    elif key == ord('q') or key == 27:
        break

# ---------- CLEANUP ----------
cap.release()

cv2.destroyAllWindows()

csv_file.close()