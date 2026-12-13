"""Fişe özgü bozulma üreteci (Bölüm 2.3.1).

Üç bozulma türü: blur (hareket/odak), lowlight (karartma+gama+gürültü), shadow.
Etiket sırası her yerde aynıdır: [blur, lowlight, shadow]
"""
import numpy as np
import cv2

TYPES = ["blur", "lowlight", "shadow"]
SEVERITIES = ["light", "medium", "heavy"]

# Şiddete göre parametreler (pilot ölçümde ayarlanabilir)
P = {
    "motion_len": {"light": 7, "medium": 15, "heavy": 25},
    "focus_sigma": {"light": 1.0, "medium": 2.0, "heavy": 3.5},
    "alpha": {"light": 0.60, "medium": 0.40, "heavy": 0.25},   # parlaklık çarpanı
    "gamma": {"light": 1.3, "medium": 1.8, "heavy": 2.4},
    "noise": {"light": 4, "medium": 8, "heavy": 14},            # gauss std
    "shadow_dark": {"light": 0.80, "medium": 0.60, "heavy": 0.40},
}


def _to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def blur(img, sev, rng):
    if rng.random() < 0.5:  # hareket bulanıklığı
        k = P["motion_len"][sev]
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, M, (k, k))
        ker /= max(ker.sum(), 1e-6)
        return cv2.filter2D(img, -1, ker)
    s = P["focus_sigma"][sev]  # odak bulanıklığı
    return cv2.GaussianBlur(img, (0, 0), s)


def lowlight(img, sev, rng):
    x = img.astype(np.float32) / 255.0
    x = np.power(x, P["gamma"][sev]) * P["alpha"][sev]
    x += rng.normal(0, P["noise"][sev] / 255.0, x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def shadow(img, sev, rng):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    # rastgele çokgen: kenardan giren yumuşak gölge
    n = rng.integers(3, 6)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = rng.uniform(0.3, 0.7) * max(h, w)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    pts = np.stack([cx + r * np.cos(ang) * rng.uniform(0.6, 1.0, n),
                    cy + r * np.sin(ang) * rng.uniform(0.6, 1.0, n)], 1).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    k = int(0.15 * max(h, w)) | 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    gain = 1.0 - (1.0 - P["shadow_dark"][sev]) * mask
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


FUNCS = {"blur": blur, "lowlight": lowlight, "shadow": shadow}
# Uygulama sırası: ışık/gölge önce, bulanıklık en son (kamera çekimi sırasına yakın)
ORDER = ["shadow", "lowlight", "blur"]


def degrade(img, types, sev, rng):
    """img: BGR/gri uint8. types: TYPES alt kümesi. Dönen: (bozuk_img, etiket[3])."""
    out = _to_bgr(img)
    for t in ORDER:
        if t in types:
            out = FUNCS[t](out, sev, rng)
    label = np.array([int(t in types) for t in TYPES], np.float32)
    return out, label


def random_degrade(img, rng, p_clean=0.15, sev=None):
    """Sınıflandırıcı eğitimi için: 0-3 bozulma. Dönen: (img, etiket, tür_listesi, şiddet)."""
    if rng.random() < p_clean:
        return _to_bgr(img), np.zeros(3, np.float32), [], None
    n = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    types = list(rng.choice(TYPES, size=n, replace=False))
    sev = sev or str(rng.choice(SEVERITIES))
    out, label = degrade(img, types, sev, rng)
    return out, label, types, sev


if __name__ == "__main__":  # hızlı deneme: python degrade.py fis.jpg
    import sys
    img = cv2.imread(sys.argv[1])
    rng = np.random.default_rng(0)
    for t in TYPES:
        for s in SEVERITIES:
            o, _ = degrade(img, [t], s, rng)
            cv2.imwrite(f"demo_{t}_{s}.png", o)
