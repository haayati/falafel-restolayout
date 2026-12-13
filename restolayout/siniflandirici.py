"""Bozulma siniflandirici: pipeline icin hazir fonksiyonlar (Ali Berk).

    from siniflandirici import predict, predict_proba

    gorevler = predict(img)           # ornek: ["deshadowing", "appearance"]
    olasiliklar = predict_proba(img)  # {"blur": 0.91, "lowlight": 0.02, "shadow": 0.77}

img: numpy dizisi (H, W, 3), uint8. Varsayilan BGR (cv2.imread). RGB verecekseniz rgb=True.
(Takimin imio.imread_rgb fonksiyonu RGB dondurur, o zaman predict(img, rgb=True) kullanin.)

Donen gorevler DocRes gorev adlaridir ve UYGULAMA SIRASIYLA verilir: deshadowing -> appearance -> deblurring.
Esik best.pt icinde (0.30). Model ilk cagrida bir kez yuklenir.
Gereken dosya: models/classifier_best.pt (ya da CLS_CKPT ortam degiskeni ile baska yol).
"""
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

TYPES = ("blur", "lowlight", "shadow")  # modelin cikis sirasi (egitimdeki ile ayni)
TASK_OF = {"shadow": "deshadowing", "lowlight": "appearance", "blur": "deblurring"}
ORDER = ("shadow", "lowlight", "blur")  # gorev uygulama sirasi

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_W, _H = 320, 512  # egitimdeki boyut

_state = {}


def _load():
    if _state:
        return _state
    ckpt = os.environ.get("CLS_CKPT") or str(Path(__file__).resolve().parents[1] / "models" / "classifier_best.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location=dev)
    m = models.mobilenet_v3_small(weights=None)  # egitim agirliklari best.pt icinde
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(TYPES))
    m.load_state_dict(ck["model"])
    m.to(dev).eval()
    _state.update(model=m, dev=dev, th=float(ck["threshold"]))
    return _state


def _prep(img, rgb):
    x = cv2.resize(img, (_W, _H), interpolation=cv2.INTER_AREA)
    if not rgb:
        x = x[..., ::-1]  # BGR -> RGB
    x = (x.astype(np.float32) / 255.0 - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


@torch.no_grad()
def predict_proba(img, rgb=False):
    s = _load()
    p = torch.sigmoid(s["model"](_prep(img, rgb).to(s["dev"])))[0].cpu().numpy()
    return {t: float(v) for t, v in zip(TYPES, p)}


def predict(img, rgb=False, threshold=None):
    """Uygulanacak DocRes gorevlerinin listesi (bos liste = bozulma yok / restorasyon gerekmez)."""
    th = _load()["th"] if threshold is None else threshold
    p = predict_proba(img, rgb)
    return [TASK_OF[t] for t in ORDER if p[t] >= th]


if __name__ == "__main__":  # hizli deneme: python siniflandirici.py fis.jpg
    import sys
    im = cv2.imread(sys.argv[1])
    print(predict_proba(im))
    print(predict(im))
