from ultralytics import YOLO

# load YOLOv8 model
model = YOLO("yolov8n.pt")

# confidence threshold
CONF_THRESHOLD = 0.5

def detect_humans(frame):

    results = model(frame, verbose=False)

    persons = []

    for r in results:

        for box in r.boxes:

            cls = int(box.cls[0])

            conf = float(box.conf[0])

            # class 0 = person
            if cls == 0 and conf > CONF_THRESHOLD:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                persons.append({
                    "box": (x1, y1, x2, y2),
                    "confidence": conf
                })

    return persons