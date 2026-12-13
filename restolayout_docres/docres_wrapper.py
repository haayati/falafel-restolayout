"""Pipeline / app.py için DocRes arayüzü (Muhammet Yusuf).

    from docres_wrapper import restore
    out = restore(img_bgr, ["shadow", "appearance", "deblur"])

img_bgr : numpy (H, W, 3) uint8, BGR (cv2.imread). Çıktı aynı boyutta BGR.
tasks   : görev listesi. Kısa adlar (shadow / appearance / deblur) ve DocRes adları
          (deshadowing / appearance / deblurring) kabul edilir; siniflandirici.predict()
          çıktısı doğrudan verilebilir. Görevler sabit sırayla uygulanır:
          gölge -> görünüm -> bulanıklık. Boş liste = görüntü aynen döner.

Ağırlık: varsayılan hazır DocRes (third_party/DocRes/checkpoints/docres.pkl).
İnce ayarlı model (A4) için DOCRES_WEIGHTS=checkpoints/docres_receipt.pkl
ya da restore(..., weights=...) kullanın. Model ilk çağrıda bir kez yüklenir.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docres_restore import DEFAULT_WEIGHTS, DocResRestorer, TASK_ORDER  # noqa: E402

ALIASES = {"shadow": "deshadowing", "deshadow": "deshadowing", "deshadowing": "deshadowing",
           "appearance": "appearance", "lowlight": "appearance", "low_light": "appearance",
           "deblur": "deblurring", "deblurring": "deblurring", "blur": "deblurring"}

_restorers: dict[str, DocResRestorer] = {}


def _get(weights: str | None) -> DocResRestorer:
    w = weights or os.environ.get("DOCRES_WEIGHTS") or DEFAULT_WEIGHTS
    if w not in _restorers:
        _restorers[w] = DocResRestorer(w)
    return _restorers[w]


def normalize_tasks(tasks) -> list[str]:
    wanted = set()
    for t in tasks or []:
        if t not in ALIASES:
            raise ValueError(f"bilinmeyen görev: {t!r} (geçerli: {sorted(ALIASES)})")
        wanted.add(ALIASES[t])
    return [t for t in TASK_ORDER if t in wanted]


def restore(img_bgr, tasks, weights: str | None = None):
    tasks = normalize_tasks(tasks)
    if not tasks:
        return img_bgr.copy()
    return _get(weights).restore(img_bgr, tasks)


if __name__ == "__main__":   # python docres_wrapper.py fis.jpg cikti.png shadow deblur
    import cv2
    im = cv2.imread(sys.argv[1])
    cv2.imwrite(sys.argv[2], restore(im, sys.argv[3:] or ["shadow", "appearance", "deblur"]))
    print("yazıldı:", sys.argv[2])
