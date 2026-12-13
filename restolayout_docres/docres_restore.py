"""DocRes restorasyon modülü (Falafel / RestoLayout).

Resmî DocRes (Zhang ve ark., CVPR 2024) çıkarım kodunun, dosya yolu yerine
numpy dizisiyle çalışan sade bir sürümü. Projede kullanılan üç görev:
    deshadowing  -> gölge giderme
    appearance   -> görünüm iyileştirme (düşük ışık)
    deblurring   -> bulanıklık giderme
Eğiklik düzeltme (dewarping) kullanılmaz: görüntünün geometrisini değiştirir.

Resmî koddan farklar (8 GB GPU'ya sığması için):
  * Resmî kod gölge/görünüm görevlerinde ağı tam çözünürlükte, 1600 px'den büyük
    görüntülerde 1600x1600'e sıkıştırarak çalıştırır; 1600x1600 tek geçiş ~11.6 GB
    ister. Burada ağ girdisi en fazla `max_pixels` (vars. 1.2 MP) olacak şekilde
    küçültülür ve sonuç resmî koddaki oran haritası (shadow map) yöntemiyle
    orijinal çözünürlüğe taşınır. Ağ görüntünün tamamını tek seferde görür.
  * Bulanıklık giderme yerel bir işlem; `max_pixels`'ten büyük görüntülerde
    örtüşen 832x832 parçalarla (tile) yapılır.
  * Çıktı her zaman girdiyle aynı boyuttadır.

Kullanım:
    from docres_restore import DocResRestorer
    r = DocResRestorer()                       # hazır ağırlıklar
    out = r.restore(img_bgr, ["deshadowing", "appearance", "deblurring"])
"""
from __future__ import annotations

import os
import sys
import time
from collections import OrderedDict

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
DOCRES_DIR = os.environ.get("DOCRES_DIR") or next(
    (d for d in (os.path.join(ROOT, "third_party", "DocRes"),                     # bu klasörün kendi kopyası
                 os.path.join(os.path.dirname(ROOT), "third_party", "DocRes"))  # depo kökü (scripts/download_models.py)
     if os.path.isdir(d)), os.path.join(ROOT, "third_party", "DocRes"))
DEFAULT_WEIGHTS = os.path.join(DOCRES_DIR, "checkpoints", "docres.pkl")
if DOCRES_DIR not in sys.path:
    sys.path.insert(0, DOCRES_DIR)
from models import restormer_arch  # noqa: E402

# Görev planlayıcının sırası (öneri 2.3.2): önce gölge ve görünüm, en son bulanıklık.
TASK_ORDER = ["deshadowing", "appearance", "deblurring"]
# Bozulma türü -> DocRes görevi
TYPE_TO_TASK = {"shadow": "deshadowing", "low_light": "appearance", "blur": "deblurring"}
MAX_SIZE = 1600  # resmî koddaki üst sınır (gölge/görünüm)


# ---------------------------------------------------------------- DTSPrompt'lar
# (resmî inference.py'den aynen alınmıştır)
def _background(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (1024, 1024))
    bgs, norms = [], []
    for plane in cv2.split(small):
        dil = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dil, 21)
        bgs.append(bg)
        diff = 255 - cv2.absdiff(plane, bg)
        norms.append(cv2.normalize(diff, None, alpha=0, beta=255,
                                   norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1))
    return cv2.resize(cv2.merge(bgs), (w, h)), cv2.resize(cv2.merge(norms), (w, h))


def deshadow_prompt(img):
    return _background(img)[0]


def appearance_prompt(img):
    return _background(img)[1]


def deblur_prompt(img):
    x = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0))
    y = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1))
    hf = cv2.cvtColor(cv2.addWeighted(x, 0.5, y, 0.5, 0), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(hf, cv2.COLOR_GRAY2BGR)


def stride_integral(img, stride=8):
    h, w = img.shape[:2]
    ph = (stride - h % stride) % stride
    pw = (stride - w % stride) % stride
    if ph or pw:
        img = cv2.copyMakeBorder(img, ph, 0, pw, 0, borderType=cv2.BORDER_REPLICATE)
    return img, ph, pw


def net_size(h, w, max_pixels=1_200_000):
    """Gölge/görünüm için ağ girdi boyutu: resmî kural (>=1600 -> 1600x1600) + piksel bütçesi."""
    th, tw = (h, w) if max(h, w) < MAX_SIZE else (MAX_SIZE, MAX_SIZE)
    if th * tw > max_pixels:
        s = (max_pixels / (th * tw)) ** 0.5
        th, tw = int(th * s) // 8 * 8, int(tw * s) // 8 * 8
    return th, tw


# ---------------------------------------------------------------- model
def build_model():
    return restormer_arch.Restormer(
        inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4],
        num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
        bias=False, LayerNorm_type="WithBias", dual_pixel_task=True)


def load_state(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    out = OrderedDict()
    for k, v in state.items():
        out[k[7:] if k.startswith("module.") else k] = v
    return out


class DocResRestorer:
    def __init__(self, weights: str = DEFAULT_WEIGHTS, device: str | None = None,
                 fp16: bool = True, max_pixels: int = 1_200_000,
                 tile: int = 832, tile_overlap: int = 64):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fp16 = fp16 and self.device.type == "cuda"
        self.tile, self.overlap = tile, tile_overlap
        self.max_pixels = max_pixels
        model = build_model()
        model.load_state_dict(load_state(weights, self.device))
        model.eval().to(self.device)
        self.model = model.half() if self.fp16 else model.float()

    def warmup(self, n: int = 2):
        """Süre ölçmeden önce çağırın (CUDA çekirdekleri ilk geçişte yüklenir)."""
        x = np.full((self.tile, self.tile, 6), 128, np.uint8)
        for _ in range(n):
            self._forward(x)
        self._sync()

    # -- yardımcılar
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def _forward(self, in6: np.ndarray) -> np.ndarray:
        """in6: HxWx6 uint8 (H, W 8'in katı) -> HxWx3 uint8"""
        t = torch.from_numpy(in6.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        t = t.half() / 255.0 if self.fp16 else t.float() / 255.0
        pred = torch.clamp(self.model(t), 0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        return (pred * 255).astype(np.uint8)

    @torch.no_grad()
    def _forward_tiled(self, in6: np.ndarray) -> np.ndarray:
        """Örtüşen TxT parçalarla çıkarım (yalnızca bulanıklık giderme için)."""
        h0, w0 = in6.shape[:2]
        T, O = self.tile, self.overlap
        if h0 < T or w0 < T:
            in6 = cv2.copyMakeBorder(in6, 0, max(T - h0, 0), 0, max(T - w0, 0),
                                     borderType=cv2.BORDER_REPLICATE)
        h, w = in6.shape[:2]
        acc = np.zeros((h, w, 3), np.float32)
        wsum = np.zeros((h, w, 1), np.float32)
        step = T - O
        ys = list(range(0, h - T + 1, step))
        xs = list(range(0, w - T + 1, step))
        if ys[-1] + T < h:
            ys.append(h - T)
        if xs[-1] + T < w:
            xs.append(w - T)
        # kenarlara doğru azalan ağırlık (yumuşak birleştirme)
        ramp = np.minimum(np.arange(T) + 1, np.arange(T)[::-1] + 1).clip(max=O).astype(np.float32) / O
        win = (ramp[:, None] * ramp[None, :])[..., None]
        for y in ys:
            for x in xs:
                acc[y:y + T, x:x + T] += self._forward(in6[y:y + T, x:x + T]).astype(np.float32) * win
                wsum[y:y + T, x:x + T] += win
        out = np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
        return out[:h0, :w0]

    def _net_size(self, h, w):
        return net_size(h, w, self.max_pixels)

    # -- görevler
    def _shadow_like(self, img, prompt):
        """deshadowing / appearance (resmî kodun mantığı)."""
        h, w = img.shape[:2]
        th, tw = self._net_size(h, w)
        if (th, tw) == (h, w):   # tam çözünürlük (resmî: max(h,w) < 1600)
            in6, ph, pw = stride_integral(np.concatenate((img, prompt), -1), 8)
            return self._forward(in6)[ph:, pw:]
        # küçültülmüş geçiş + oran haritası (resmî: max(h,w) >= 1600 yolu)
        small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        small_p = cv2.resize(prompt, (tw, th), interpolation=cv2.INTER_AREA)
        pred = self._forward(np.concatenate((small, small_p), -1))
        pred[pred == 0] = 1
        shadow = small.astype(np.float32) / pred.astype(np.float32)
        shadow = cv2.resize(shadow, (w, h))
        shadow[shadow == 0] = 1e-5
        return np.clip(img.astype(np.float32) / shadow, 0, 255).astype(np.uint8)

    def deshadowing(self, img):
        return self._shadow_like(img, deshadow_prompt(img))

    def appearance(self, img):
        return self._shadow_like(img, appearance_prompt(img))

    def deblurring(self, img):
        padded, ph, pw = stride_integral(img, 8)
        in6 = np.concatenate((padded, deblur_prompt(padded)), -1)
        if padded.shape[0] * padded.shape[1] <= self.max_pixels:
            return self._forward(in6)[ph:, pw:]
        return self._forward_tiled(in6)[ph:, pw:]

    def restore(self, img_bgr: np.ndarray, tasks) -> np.ndarray:
        """Görevleri planlayıcı sırasıyla uygular. tasks boşsa girdi aynen döner."""
        out = img_bgr
        for task in [t for t in TASK_ORDER if t in set(tasks)]:
            out = getattr(self, task)(out)
        assert out.shape == img_bgr.shape, (out.shape, img_bgr.shape)
        return out

    def timed_restore(self, img_bgr, tasks):
        """(çıktı, saniye) — GPU senkronize edilerek ölçülür."""
        self._sync()
        t0 = time.perf_counter()
        out = self.restore(img_bgr, tasks)
        self._sync()
        return out, time.perf_counter() - t0


def tasks_from_types(types) -> list[str]:
    """['blur','shadow'] -> ['deshadowing','deblurring'] (sıralı)."""
    wanted = {TYPE_TO_TASK[t] for t in types}
    return [t for t in TASK_ORDER if t in wanted]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Tek görüntüyü DocRes ile onar")
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--tasks", default="deshadowing,appearance,deblurring")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    a = ap.parse_args()
    r = DocResRestorer(a.weights)
    img = cv2.imread(a.image)
    out, sec = r.timed_restore(img, [t for t in a.tasks.split(",") if t])
    cv2.imwrite(a.out, out)
    print(f"{a.out}  {img.shape[1]}x{img.shape[0]}  {sec:.2f} s")
