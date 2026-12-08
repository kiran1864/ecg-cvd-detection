"""Shared feature extraction, used by BOTH training and prediction so they can never drift apart."""
import cv2
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import fft

IMG_SIZE = 128
N_FFT = 50
CLASSES = ["Normal", "Myocardial Infarction", "History of MI", "Abnormal Heartbeat"]


def extract_features(img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image not supported")

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    flat = img.flatten()

    if np.std(flat) < 1e-6:
        raise ValueError("Image not supported")

    s, k = skew(flat), kurtosis(flat)
    if not (np.isfinite(s) and np.isfinite(k)):
        raise ValueError("Image not supported")

    fv = [np.mean(flat), np.std(flat), s, k]
    fv.extend(np.abs(fft(flat))[:N_FFT])
    return np.array(fv, dtype=np.float32)  # 1-D, length 54
