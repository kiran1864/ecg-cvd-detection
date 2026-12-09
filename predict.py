import os
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from features import extract_features, CLASSES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = load_model(os.path.join(BASE_DIR, "model", "ann_model.keras"), compile=False)
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.joblib"))

# "Is this really an ECG?" check (created by build_ecg_check.py)
_check_path = os.path.join(BASE_DIR, "model", "ecg_check.joblib")
ecg_check = joblib.load(_check_path) if os.path.exists(_check_path) else None


def looks_like_ecg(x_scaled):
    """x_scaled: shape (1, n_features). True if close to the training ECG images."""
    if ecg_check is None:
        return True
    diff = x_scaled[0] - ecg_check["mean"]
    dist = float(diff @ ecg_check["precision"] @ diff)
    return dist <= ecg_check["threshold"]


def predict_image(img_path):
    """Returns (label, confidence_percent). Raises ValueError for unsupported / non-ECG images."""
    X = extract_features(img_path).reshape(1, -1)
    X = np.nan_to_num(scaler.transform(X))
    if not looks_like_ecg(X):
        raise ValueError("Not an ECG image")
    probs = model.predict(X, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]) * 100