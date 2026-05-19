# utils/helpers.py

def crop_person(frame, box):

    x1, y1, x2, y2 = box

    H, W = frame.shape[:2]

    # safe bounding box
    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(W, x2)
    y2 = min(H, y2)

    return frame[y1:y2, x1:x2]