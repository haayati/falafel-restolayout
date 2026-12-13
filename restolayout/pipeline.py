"""Uçtan uca RestoLayout akışı: bozulma tespiti -> restorasyon -> OCR -> alan çıkarımı -> son işleme.

    from restolayout.pipeline import process
    r = process(img_rgb, mode="restolayout")
    r["restored"], r["fields"], r["normalized"], r["probs"], r["tasks"], r["timings"]

Kipler (ablation koşullarıyla aynı adlar):
    "restolayout" : sınıflandırıcının seçtiği görevler (A3; A4 ağırlıkları gelince ince ayarlı DocRes)
    "fixed3"      : üç görev sabit sırayla, her fişe (A2)
    "none"        : restorasyon yok (A1)
Görüntüler RGB uint8 alınır/verilir (Gradio ve imio.imread_rgb ile uyumlu).
"""
from __future__ import annotations

import time

import numpy as np

from . import kie, siniflandirici
from .ocr import ocr
from .postprocess import normalize_date, normalize_total
from .restore import ORDER, restore

MODES = {"restolayout": "RestoLayout (sınıflandırıcının seçtiği görevler)",
         "fixed3": "Sabit üç görev (gölge + ışık + bulanıklık)",
         "none": "Restorasyonsuz"}
TASK_TR = {"deshadowing": "gölge giderme", "appearance": "ışık/görünüm düzeltme", "deblurring": "bulanıklık giderme"}
TYPE_TR = {"blur": "Bulanıklık", "lowlight": "Düşük ışık", "shadow": "Gölge"}


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


# Prototipte hız için uzun kenar bundan büyükse küçültülür (deneyler tam çözünürlükte). 1500: DocRes ileri geçişi
# 1536 px üstünde >10 GB ister ve 12 GB kartta sistem RAM'ine taşar (~4x yavaş); 1500'de her adım ~1 MP, ~4 GB.
MAX_SIDE = 1500


def _free_gpu():
    """İstek sonunda PyTorch önbelleğini bırak: farklı boyutlu isteklerde önbellek birikip VRAM'i taşırmasın."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _limit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return img
    import cv2
    s = max_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def process(img: np.ndarray, mode: str = "restolayout", max_side: int = MAX_SIDE) -> dict:
    if mode not in MODES:
        raise ValueError(f"bilinmeyen kip: {mode}")
    img = np.ascontiguousarray(_limit(img[..., :3], max_side))
    t = {}

    t0 = time.time()
    probs = siniflandirici.predict_proba(img, rgb=True)
    _sync(); t["tespit"] = time.time() - t0

    if mode == "restolayout":
        tasks = siniflandirici.predict(img, rgb=True)
    elif mode == "fixed3":
        tasks = list(ORDER)
    else:
        tasks = []

    t0 = time.time()
    restored, steps = restore(img, tasks, rgb=True, return_steps=True)
    _sync(); t["restorasyon"] = time.time() - t0

    t0 = time.time()
    o = ocr(restored, rgb=True)
    t["ocr"] = time.time() - t0

    t0 = time.time()
    fields = kie.extract_fields(o["words"], o["width"], o["height"])
    t["alan_cikarimi"] = time.time() - t0
    t["toplam"] = sum(t.values())
    _free_gpu()

    return {"mode": mode, "probs": probs, "tasks": tasks, "input": img, "restored": restored, "steps": steps,
            "ocr": o, "fields": fields, "kie_backend": kie.backend_name(),
            "normalized": {"date": normalize_date(fields.get("date")),
                           "total": normalize_total(fields.get("total"))},
            "timings": t}


def warmup():
    """Modelleri önceden yükler: ilk isteğin yavaş olmaması için."""
    from .restore import warmup as _w
    _w()
    siniflandirici._load()
    try:  # LayoutLM'i de önceden yükle (ilk istekte ~1,7 sn kazanır)
        kie.extract_fields([{"text": "TOTAL", "box": [10, 10, 60, 30], "conf": 90.0}], 100, 100)
    except Exception:
        pass
