import cv2

def draw_alert(frame, box, is_anomaly):

    x1, y1, x2, y2 = box

    # colors
    if is_anomaly:
        color = (0, 0, 255)   # red
        label = "ANOMALY"
    else:
        color = (0, 255, 0)   # green
        label = "NORMAL"

    # bounding box
    cv2.rectangle(frame,
                  (x1, y1),
                  (x2, y2),
                  color,
                  2)

    # background for text
    cv2.rectangle(frame,
                  (x1, y1 - 30),
                  (x1 + 140, y1),
                  color,
                  -1)

    # label text
    cv2.putText(frame,
                label,
                (x1 + 5, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2)