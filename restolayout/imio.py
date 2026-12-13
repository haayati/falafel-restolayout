"""Görüntü okuma/yazma (Windows'ta Türkçe karakterli yollarda da çalışır; RGB sırası)."""
import os

import cv2
import numpy as np


def imread_rgb(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"görüntü okunamadı: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path: str, img: np.ndarray, jpeg_quality: int = 95) -> None:
    ext = os.path.splitext(path)[1].lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), params)
    if not ok:
        raise IOError(f"görüntü yazılamadı: {path}")
    buf.tofile(path)
