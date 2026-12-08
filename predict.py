import os
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from features import extract_features, CLASSES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = load_model(os.path.join(BASE_DIR, "model", "ann_model.keras"), compile=False)
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.joblib"))


def predict_image(img_path):
    """Returns (label, confidence_percent). Raises ValueError for unsupported images."""
    X = extract_features(img_path).reshape(1, -1)
    X = np.nan_to_num(scaler.transform(X))
    probs = model.predict(X, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx]) * 100