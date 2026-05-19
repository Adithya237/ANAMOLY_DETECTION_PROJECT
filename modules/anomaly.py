def detect_anomaly(features):

    score = 0

    # nose low
    if features["nose_y"] > 0.75:
        score += 2

    # body tilt
    if features["angle"] > 65:
        score += 2

    # flat posture
    if features["aspect"] < 0.75:
        score += 1

    # lower frame
    if features["center_y"] > 0.65:
        score += 1

    return score