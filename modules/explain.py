def explain(is_anomaly):
    if not is_anomaly:
        return "Normal posture detected"
    return "Possible fall or abnormal posture (low height / horizontal body)"