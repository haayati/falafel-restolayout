"""Bozulma üreteci arayüzü.

!!! YER TUTUCU !!!  Bu dosyadaki `degrade` öneri belgesindeki tanıma (2.3.1) göre
yazılmış geçici bir sürümdür. Asıl bozulma üreteci Hayati'nindir; A1 görüntüleri onunla
üretildiği için sınıflandırıcı ve ince ayar da AYNI kodla eğitilmelidir.

Hayati'nin kodu gelince iki yol var:
  1) Eğitim betiklerine  --degrader paket.modul:fonksiyon  verin, ya da
  2) aşağıdaki `degrade` fonksiyonunun içini onun koduna yönlendirin.

Beklenen imza:
    degrade(img_bgr: np.ndarray[uint8, HxWx3], dtype: str, severity: str,
            rng: np.random.Generator) -> np.ndarray[uint8, HxWx3]  (aynı boyut)
    dtype    ∈ {"blur", "low_light", "shadow"}
    severity ∈ {"hafif", "orta", "ağır"}
Onun fonksiyonunun imzası farklıysa (ör. tür listesi alıyorsa) küçük bir sarmalayıcı yazın.
"""
from __future__ import annotations

import importlib

import cv2
import numpy as np

TYPES = ["blur", "low_light", "shadow"]
SEVERITIES = ["hafif", "orta", "ağır"]
# Çoklu bozulmada uygulama sırası: önce ışık/gölge (sahne), en son bulanıklık (kamera)
APPLY_ORDER = ["shadow", "low_light", "blur"]


# ------------------------------------------------------------------ yer tutucu
def _motion_kernel(length, angle):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, M, (length, length))
    return k / max(k.sum(), 1e-6)


def _disk_kernel(r):
    d = 2 * int(np.ceil(r)) + 1
    y, x = np.mgrid[:d, :d] - d // 2
    k = (x ** 2 + y ** 2 <= r ** 2).astype(np.float32)
    return cv2.GaussianBlur(k, (0, 0), 0.5) / k.sum()


def _blur(img, s, rng):
    if rng.random() < 0.5:   # hareket bulanıklığı
        length = int(rng.integers(*[(5, 9), (9, 15), (15, 23)][s]))
        k = _motion_kernel(length, rng.uniform(0, 180))
    else:                    # odak bulanıklığı
        k = _disk_kernel(rng.uniform(*[(1.5, 2.5), (2.5, 4.0), (4.0, 6.0)][s]))
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def _low_light(img, s, rng):
    gain = rng.uniform(*[(0.55, 0.75), (0.35, 0.55), (0.18, 0.35)][s])
    gamma = rng.uniform(*[(1.2, 1.6), (1.6, 2.2), (2.2, 3.0)][s])
    sigma = rng.uniform(*[(2, 5), (5, 9), (9, 15)][s])
    x = (img.astype(np.float32) / 255.0) ** gamma * gain * 255.0
    x = x + rng.normal(0, sigma, img.shape[:2])[..., None] + rng.normal(0, sigma * 0.4, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def _shadow(img, s, rng):
    h, w = img.shape[:2]
    small = (max(64, w // 8), max(64, h // 8))
    mask = np.zeros(small[::-1], np.float32)
    # rastgele çokgen gölge (el/telefon), görüntünün bir kenarından girer
    n = int(rng.integers(4, 8))
    cx, cy = rng.uniform(0, small[0]), rng.uniform(0, small[1])
    rad = rng.uniform(0.35, 0.8) * max(small)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    pts = np.stack([cx + rad * rng.uniform(0.5, 1.0, n) * np.cos(ang),
                    cy + rad * rng.uniform(0.5, 1.0, n) * np.sin(ang)], 1).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(2, 8))          # yumuşak kenar
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    strength = rng.uniform(*[(0.2, 0.35), (0.35, 0.55), (0.55, 0.75)][s])
    tint = np.array([1.0, 0.97, 0.94], np.float32) * rng.uniform(0.95, 1.05)  # hafif sıcak ton
    factor = 1 - strength * mask[..., None] * tint
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def degrade(img_bgr, dtype, severity, rng):
    s = SEVERITIES.index(severity)
    return {"blur": _blur, "low_light": _low_light, "shadow": _shadow}[dtype](img_bgr, s, rng)


# ------------------------------------------------------------------ yardımcılar
def load_degrader(spec: str | None):
    """'paket.modul:fonksiyon' -> fonksiyon. None -> bu dosyadaki yer tutucu."""
    if not spec:
        return degrade
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def apply_many(img, types_sev: list[tuple[str, str]], degrade_fn, rng):
    """Birden fazla bozulmayı APPLY_ORDER sırasıyla uygular."""
    for t in APPLY_ORDER:
        for tt, sev in types_sev:
            if tt == t:
                img = degrade_fn(img, tt, sev, rng)
    return img
