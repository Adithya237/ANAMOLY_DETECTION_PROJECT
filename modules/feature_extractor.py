import math


def extract_features(landmarks, box, frame_shape):

    x1, y1, x2, y2 = box

    H, W = frame_shape[:2]

    h = y2 - y1
    w = x2 - x1

    aspect = h / (w + 1e-6)
    center_y = (y1 + y2) / 2 / H

    angle = 0
    nose_y = 0

    if landmarks:

        nose = landmarks[0]
        ls = landmarks[11]
        rs = landmarks[12]
        lh = landmarks[23]
        rh = landmarks[24]

        nose_y = nose.y

        sx = (ls.x + rs.x) / 2
        sy = (ls.y + rs.y) / 2

        hx = (lh.x + rh.x) / 2
        hy = (lh.y + rh.y) / 2

        dx = sx - hx
        dy = sy - hy
        angle = abs(math.degrees(math.atan2(dx, dy)))

    return {
        "aspect": aspect,
        "center_y": center_y,
        "angle": angle,
        "nose_y": nose_y
    }