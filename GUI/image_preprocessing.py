import os
os.environ["OMP_NUM_THREADS"] = "7"
import cv2
import numpy as np
from skimage.feature import hog


categories = ['daisy', 'rose', 'sunflower']
img_size = 64
use_crop = True



def hsv_hist(img_rgb, bins=(12, 8, 8)):
    img_rgb = np.ascontiguousarray(img_rgb)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=bins,
        range=[(0, 360), (0, 1), (0, 1)]
    )
    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-8)
    return np.sqrt(hist)


def extract_features(img_rgb):
    m = img_rgb.shape[0] // 4
    full_hist = hsv_hist(img_rgb)
    center_hist = hsv_hist(img_rgb[m:-m, m:-m])
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    hog_feat = hog(
        gray,
        orientations = 9,
        pixels_per_cell = (16, 16),
        cells_per_block = (2, 2),
        block_norm = 'L2-Hys'
    )
    return np.concatenate([full_hist, center_hist, hog_feat])



def preprocess_image(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if use_crop:
        h, w = img.shape[:2]
        s = min(h, w)
        top = (h - s) // 2
        left = (w - s) // 2
        img = img[top: top + s, left: left + s]

    resized = cv2.resize(img, (img_size, img_size))
    features = extract_features(resized.astype('float32') / 255.0)
    return resized, features
