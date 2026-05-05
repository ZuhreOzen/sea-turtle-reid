# src/utils.py
def calibrate_score(raw_score: float, threshold: float = 0.6) -> float:
    """ArcFace kosinüs skorunu, insanlar için anlaşılır 0-100 yüzdesine çevirir."""
    if raw_score < threshold:
        return raw_score * 100
    calibrated = 70.0 + ((raw_score - threshold) / (1.0 - threshold)) * 29.9
    return min(calibrated, 99.9)