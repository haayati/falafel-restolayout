"""Bozulma türü sınıflandırıcısı (öneri 2.3.2).

MobileNetV3-Small (ImageNet ön eğitimli), son katman 3 çıkışlı:
    [blur, low_light, shadow] -> her biri ayrı sigmoid (çok etiketli).
Fişin tamamı INPUT_W x INPUT_H'ye (dikey) küçültülerek verilir. Fişler uzun ve dar olduğu
için kare yerine 512x1024 kullanılır; kare 384'e küçültmek hafif bulanıklığı siler.

Eğitim: train_classifier.py
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

LABELS = ["blur", "low_light", "shadow"]
INPUT_W, INPUT_H = 512, 1024
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_classifier(pretrained: bool = True) -> nn.Module:
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(LABELS))
    return m


def preprocess(img_bgr: np.ndarray) -> torch.Tensor:
    x = cv2.resize(img_bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    return torch.from_numpy(x.transpose(2, 0, 1))


class DegradationClassifier:
    def __init__(self, weights: str, device: str | None = None, threshold: float | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(weights, map_location=self.device, weights_only=False)
        self.model = build_classifier(pretrained=False)
        self.model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        self.model.eval().to(self.device)
        # eşik: doğrulama setinde makro F1'i en yüksek yapan değer (checkpoint'te saklanır)
        self.threshold = threshold if threshold is not None else float(ckpt.get("threshold", 0.5))

    @torch.no_grad()
    def predict_proba(self, img_bgr: np.ndarray) -> dict[str, float]:
        x = preprocess(img_bgr).unsqueeze(0).to(self.device)
        p = torch.sigmoid(self.model(x))[0].cpu().numpy()
        return dict(zip(LABELS, map(float, p)))

    def predict_types(self, img_bgr: np.ndarray) -> list[str]:
        p = self.predict_proba(img_bgr)
        return [k for k in LABELS if p[k] >= self.threshold]


class OracleClassifier:
    """Sınıflandırıcı hazır değilken: meta.csv'deki gerçek bozulma türünü döndürür.
    Sonuçlar raporda 'oracle görev seçimi' diye belirtilmelidir."""

    def __init__(self, id_to_types: dict[str, list[str]]):
        self.map = id_to_types
        self.current_id: str | None = None

    def predict_types(self, img_bgr) -> list[str]:
        return list(self.map[self.current_id])


class ModuleClassifier:
    """Takımın sınıflandırıcısını (Ali Berk, siniflandirici.py) dosya yolundan yükler.
    Modülün predict(img_bgr) fonksiyonu DocRes görev adlarını döndürür
    (deshadowing / appearance / deblurring); burada tür adlarına çevrilir.
    Ağırlık: modülün yanındaki runs/classifier/best.pt ya da CLS_CKPT ortam değişkeni."""

    _TASK_TO_TYPE = {"deshadowing": "shadow", "appearance": "low_light", "deblurring": "blur"}

    def __init__(self, module_path: str, ckpt: str | None = None):
        import importlib.util
        import os
        if ckpt:
            os.environ["CLS_CKPT"] = ckpt
        spec = importlib.util.spec_from_file_location("siniflandirici_ext", module_path)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.threshold = self.mod._load()["th"]

    def predict_types(self, img_bgr) -> list[str]:
        return [self._TASK_TO_TYPE[t] for t in self.mod.predict(img_bgr, rgb=False)]
