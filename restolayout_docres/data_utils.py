"""Eğitim betiklerinin ortak veri yardımcıları."""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import pandas as pd

from degradations import SEVERITIES, TYPES, apply_many

MAX_TRAIN_PIXELS = 4_000_000   # birkaç dev fiş (35 MP'ye kadar) eğitimi yavaşlatmasın


def list_images(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, "*"))
                  if p.lower().endswith((".jpg", ".jpeg", ".png")))


def rid(path):
    return os.path.splitext(os.path.basename(path))[0]


def load_capped(path, max_pixels=MAX_TRAIN_PIXELS):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    if h * w > max_pixels:
        s = (max_pixels / (h * w)) ** 0.5
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


_HAYATI_TYPE = {"blur": "blur", "lowlight": "low_light", "shadow": "shadow"}


def read_meta(path) -> pd.DataFrame:
    """meta.csv'yi ortak biçime çevirir: id, clean_id, type ('+' ile), severity (+ diğer sütunlar).
    İki biçim desteklenir:
      - Hayati'nin manifest.csv'si: file, source, blur, lowlight, shadow, severity, ...
      - eski biçim: id, type, severity"""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "file" in df.columns:
        df.insert(0, "id", df["file"].map(rid))
        df.insert(1, "clean_id", df["source"].map(rid))
        df.insert(2, "type", df.apply(lambda r: "+".join(
            ours for h, ours in _HAYATI_TYPE.items() if str(r[h]) == "1") or "none", axis=1))
    else:
        df.insert(1, "clean_id", df["id"])
    return df


def sample_types(rng, probs=(0.15, 0.45, 0.25, 0.15)):
    """Sınıflandırıcı için 0-3 bozulma (öneri 2.3.1). -> [(tür, şiddet), ...]"""
    k = rng.choice(4, p=probs)
    types = rng.choice(TYPES, size=k, replace=False) if k else []
    return [(str(t), str(rng.choice(SEVERITIES))) for t in types]


def build_val_set(clean_dir, degrade_fn, seed, multi, a1_dir=None, meta=None):
    """Doğrulama listesi: [(id, bozuk_img, temiz_img, [(tür, şiddet)...]), ...]
    a1_dir+meta verilirse Hayati'nin A1 görüntüleri kullanılır (tercih edilen),
    yoksa temiz val görüntüleri sabit tohumla bozulur."""
    out = []
    if a1_dir and meta:
        df = read_meta(meta)
        degs = {rid(q): q for q in list_images(a1_dir)}
        cleans = {rid(q): q for q in list_images(clean_dir)}
        for r in df.itertuples():
            p, clean = degs[r.id], cv2.imread(cleans[r.clean_id])
            types = [t for t in str(r.type).replace(";", "+").split("+") if t in TYPES]
            out.append((r.id, cv2.imread(p), clean, [(t, r.severity) for t in types]))
        return out
    rng = np.random.default_rng(seed)
    for i, p in enumerate(list_images(clean_dir)):
        clean = cv2.imread(p)
        if multi:
            ts = sample_types(rng)
        else:   # tek bozulma, tür ve şiddet dengeli
            ts = [(TYPES[i % 3], SEVERITIES[(i // 3) % 3])]
        out.append((rid(p), apply_many(clean, ts, degrade_fn, rng), clean, ts))
    return out
