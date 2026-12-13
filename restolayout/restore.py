"""DocRes sarmalayıcı: hazır DocRes ağırlıklarıyla restorasyon (A2, A3 ve prototip).

    from restolayout.restore import restore
    out = restore(img, ["deshadowing", "deblurring"])          # img: BGR uint8 (cv2.imread)
    out = restore(img, tasks, rgb=True)                         # RGB dizi verip RGB almak için
    out, steps = restore(img, tasks, return_steps=True)         # ara adımlar (prototipte gösterim)

Görevler her zaman sabit sırayla uygulanır: deshadowing -> appearance -> deblurring
(sınıflandırıcı da bu sırayı verir). Takma adlar: shadow, lowlight, blur, deblur.
Boş liste = görüntü olduğu gibi döner.

Ön işleme (DTSPrompt) ve büyük görüntü kuralları DocRes deposundaki inference.py ile aynıdır
(deshadowing/appearance: kenarı >= 1600 ise 1600x1600'de gölge haritası hesaplanır; deblurring: tam çözünürlük).
Tek fark: deblurring çok büyük görüntülerde GPU belleğine sığsın diye örtüşen parçalarla (tile) çalışır.

Gerekenler: third_party/DocRes (depo) ve third_party/DocRes/checkpoints/docres.pkl.
Yollar DOCRES_DIR / DOCRES_CKPT ortam değişkenleriyle değiştirilebilir.
"""
from __future__ import annotations

import importlib.util
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DOCRES_DIR = Path(os.environ.get("DOCRES_DIR") or ROOT / "third_party" / "DocRes")
DOCRES_CKPT = Path(os.environ.get("DOCRES_CKPT") or DOCRES_DIR / "checkpoints" / "docres.pkl")

ORDER = ("deshadowing", "appearance", "deblurring")
ALIAS = {"shadow": "deshadowing", "deshadow": "deshadowing", "lowlight": "appearance",
         "blur": "deblurring", "deblur": "deblurring"}

MAX_SIZE = 1600          # inference.py'deki sınır (gölge/görünüm)
TILE, OVERLAP = 1024, 64  # deblurring parçaları
TILE_ABOVE = 2_500_000    # bu kadar pikselden büyükse parça parça

_state: dict = {}


# ---------------------------------------------------------------- model
def _load():
    if _state:
        return _state
    spec = importlib.util.spec_from_file_location("docres_restormer", DOCRES_DIR / "models" / "restormer_arch.py")
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)
    model = arch.Restormer(inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4],
                           num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                           bias=False, LayerNorm_type="WithBias", dual_pixel_task=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(DOCRES_CKPT, map_location="cpu", weights_only=True)
    state = OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in ck["model_state"].items())
    model.load_state_dict(state)
    model.eval().to(dev)
    half = dev.type == "cuda"
    if half:
        model.half()
    _state.update(model=model, dev=dev, half=half)
    return _state


@torch.no_grad()
def _forward(x6: np.ndarray) -> np.ndarray:
    """x6: (H, W, 6) uint8, H ve W 8'in katı -> (H, W, 3) uint8."""
    s = _load()
    t = torch.from_numpy(x6.transpose(2, 0, 1).copy()).unsqueeze(0).to(s["dev"])
    t = t.half() / 255.0 if s["half"] else t.float() / 255.0
    pred = torch.clamp(s["model"](t), 0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    return (pred * 255).astype(np.uint8)


def _pad8(img):
    """inference.py'deki stride_integral: üstten ve soldan kenar tekrarıyla 8'in katına tamamla."""
    h, w = img.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        img = cv2.copyMakeBorder(img, ph, 0, pw, 0, borderType=cv2.BORDER_REPLICATE)
    return img, ph, pw


# ---------------------------------------------------------------- DTSPrompt (inference.py'den)
def _bg_planes(img):
    planes, norms = [], []
    for p in cv2.split(cv2.resize(img, (1024, 1024))):
        bg = cv2.medianBlur(cv2.dilate(p, np.ones((7, 7), np.uint8)), 21)
        planes.append(bg)
        diff = 255 - cv2.absdiff(p, bg)
        norms.append(cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1))
    return cv2.merge(planes), cv2.merge(norms)


def _prompt_deshadow(img):
    h, w = img.shape[:2]
    return cv2.resize(_bg_planes(img)[0], (w, h))


def _prompt_appearance(img):
    h, w = img.shape[:2]
    return cv2.resize(_bg_planes(img)[1], (w, h))


def _prompt_deblur(img):
    gx = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0))
    gy = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1))
    hf = cv2.cvtColor(cv2.addWeighted(gx, 0.5, gy, 0.5, 0), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(hf, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- görevler
def _illumination(img, prompt_fn):
    """deshadowing ve appearance: inference.py ile aynı akış."""
    h, w = img.shape[:2]
    x = np.concatenate((img, prompt_fn(img)), -1)
    if max(h, w) < MAX_SIZE:
        x, ph, pw = _pad8(x)
        return _forward(x)[ph:, pw:]
    pred = _forward(cv2.resize(x, (MAX_SIZE, MAX_SIZE)))
    pred[pred == 0] = 1
    shadow = cv2.resize(img, (MAX_SIZE, MAX_SIZE)).astype(float) / pred.astype(float)
    shadow = cv2.resize(shadow, (w, h))
    shadow[shadow == 0] = 1e-5
    return np.clip(img.astype(float) / shadow, 0, 255).astype(np.uint8)


def _deblur(img):
    x, ph, pw = _pad8(img)
    x = np.concatenate((x, _prompt_deblur(x)), -1)
    H, W = x.shape[:2]
    if H * W <= TILE_ABOVE:
        return _forward(x)[ph:, pw:]
    out = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    step = TILE - 2 * OVERLAP
    ys = list(range(0, max(H - TILE, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - TILE, 0) + 1, step)) or [0]
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    ramp = np.minimum(np.arange(TILE) + 1, OVERLAP).astype(np.float32) / OVERLAP
    for y0 in ys:
        for x0 in xs:
            th, tw = min(TILE, H - y0), min(TILE, W - x0)
            p = _forward(x[y0:y0 + th, x0:x0 + tw]).astype(np.float32)
            wy = np.minimum(ramp[:th], ramp[:th][::-1])
            wx = np.minimum(ramp[:tw], ramp[:tw][::-1])
            wt = (wy[:, None] * wx[None, :])[..., None]
            out[y0:y0 + th, x0:x0 + tw] += p * wt
            wsum[y0:y0 + th, x0:x0 + tw] += wt
    out = np.clip(out / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)
    return out[ph:, pw:]


_RUN = {"deshadowing": lambda im: _illumination(im, _prompt_deshadow),
        "appearance": lambda im: _illumination(im, _prompt_appearance),
        "deblurring": _deblur}


def normalize_tasks(tasks) -> list[str]:
    names = {ALIAS.get(t, t) for t in (tasks or [])}
    bad = names - set(ORDER)
    if bad:
        raise ValueError(f"bilinmeyen görev: {sorted(bad)}; geçerli: {ORDER}")
    return [t for t in ORDER if t in names]


def restore(img: np.ndarray, tasks, rgb: bool = False, return_steps: bool = False):
    """img: (H, W, 3) uint8. Görevleri sabit sırayla uygular, aynı renk sırasında döndürür."""
    x = img[..., ::-1].copy() if rgb else img
    steps = []
    for t in normalize_tasks(tasks):
        x = _RUN[t](x)
        steps.append((t, x[..., ::-1].copy() if rgb else x))
    out = x[..., ::-1].copy() if rgb else x
    return (out, steps) if return_steps else out


def warmup():
    """Modeli önceden yükler (prototipte ilk isteğin yavaş olmaması için)."""
    _load()


if __name__ == "__main__":  # python -m restolayout.restore fis.jpg deshadowing deblurring
    import sys
    import time
    im = cv2.imread(sys.argv[1])
    t0 = time.time()
    res = restore(im, sys.argv[2:] or list(ORDER))
    print(f"{im.shape} -> {res.shape}, {time.time() - t0:.1f} sn")
    cv2.imwrite(os.path.splitext(sys.argv[1])[0] + "_restored.jpg", res)
