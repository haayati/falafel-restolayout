"""Fişe özgü bozulma üreteci.

Üç bozulma türü, üç şiddet seviyesi:
    blur      : hareket bulanıklığı (çizgi çekirdeği) veya odak bulanıklığı (disk çekirdeği)
    lowlight  : karartma + gama + sensör gürültüsü (+ hafif sıcak ışık tonu)
    shadow    : yumuşak kenarlı, kenardan giren gölge maskesi (el / telefon gölgesi)

Bulanıklık şiddeti piksel olarak değil, fişteki ORTANCA KARAKTER YÜKSEKLİĞİ cinsinden verilir.
SROIE'de görüntü genişliği 443 ile 4961 piksel arasında değişiyor ve bazı fişler A4 sayfanın
ortasına taranmış; sabit piksel değerli bir çekirdek küçük görüntüyü okunmaz hâle getirirken
büyük görüntüde hiçbir etki yapmaz. Karakter yüksekliğine göre ölçeklemek, aynı "orta" bulanıklığın
her fişte benzer okunabilirlik kaybı yaratmasını sağlar.

Bozulmalar yalnızca piksel değerlerini değiştirir, görüntü boyutu ve geometri korunur; bu yüzden
SROIE'deki kelime kutuları (OCR yer gerçeği) bozuk görüntüde de geçerlidir.

Birden fazla bozulma aynı görüntüye fiziksel sıraya uygun uygulanır:
    gölge (sahnedeki ışık) -> bulanıklık (kamera/odak) -> düşük ışık (pozlama + sensör gürültüsü)

Tüm fonksiyonlar RGB uint8 numpy dizisi alır ve döndürür.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import cv2
import numpy as np

TYPES = ("blur", "lowlight", "shadow")
SEVERITIES = ("hafif", "orta", "agir")
TYPE_TR = {"blur": "Bulanıklık", "lowlight": "Düşük ışık", "shadow": "Gölge"}
SEVERITY_TR = {"hafif": "Hafif", "orta": "Orta", "agir": "Ağır"}

# Şiddet tablosu: her değer (alt, üst) aralığıdır, görüntü başına bu aralıktan rastgele seçilir.
# motion_len ve defocus_r birimi: ortanca yazı (kelime) yüksekliği h_c, bkz. estimate_char_height.
PARAMS = {
    "blur": {
        "hafif": {"motion_len": (0.25, 0.35), "defocus_r": (0.08, 0.11)},
        "orta":  {"motion_len": (0.40, 0.52), "defocus_r": (0.12, 0.16)},
        "agir":  {"motion_len": (0.55, 0.70), "defocus_r": (0.18, 0.23)},
    },
    "lowlight": {
        "hafif": {"brightness": (0.55, 0.68), "gamma": (1.20, 1.40), "noise": (3.0, 6.0)},
        "orta":  {"brightness": (0.40, 0.50), "gamma": (1.40, 1.70), "noise": (6.0, 9.0)},
        "agir":  {"brightness": (0.28, 0.36), "gamma": (1.70, 2.00), "noise": (9.0, 13.0)},
    },
    "shadow": {
        # light: gölgenin içinde kalan ışık oranı (1 = gölge yok)
        # softness: gölge kenarının yumuşaklığı (yazılı bölge boyutuna oranla)
        "hafif": {"light": (0.72, 0.82), "softness": (0.04, 0.07)},
        "orta":  {"light": (0.55, 0.68), "softness": (0.03, 0.06)},
        "agir":  {"light": (0.40, 0.52), "softness": (0.02, 0.04)},
    },
}


# --------------------------------------------------------------------------- yardımcılar

def seed_from(*parts) -> int:
    """Dosya adı vb. parçalardan tekrarlanabilir bir tohum üretir (işlem sırasından bağımsız)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode("utf8")).hexdigest()
    return int(h[:12], 16)


def _u(rng: np.random.Generator, lo_hi) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi))


def text_mask(img: np.ndarray, max_side: int = 1600):
    """Yazı (mürekkep) maskesi ve kullanılan küçültme oranı.

    Global Otsu eşiği, taramadaki siyah tarayıcı zemini olan fişlerde gri termal yazıyı
    kâğıt sanıyor. Bu yüzden önce morfolojik kapama ile yerel arka plan (kâğıt) tahmin
    edilir, görüntü bu arka plana bölünür; arka plandan belirgin koyu pikseller yazı sayılır.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else gray
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    norm = small.astype(np.float32) / (bg.astype(np.float32) + 1.0)
    paper = bg > 60  # siyah tarayıcı zemini dışarıda
    n8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    if paper.sum() > 100:
        t, _ = cv2.threshold(n8[paper].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(t / 255.0, 0.60, 0.88))  # soluk termal baskıda eşik yükselir
    else:
        thr = 0.72
    ink = ((norm < thr) & paper).astype(np.uint8) * 255
    return ink, scale


def estimate_char_height(img: np.ndarray) -> float:
    """Ortanca yazı yüksekliğini (piksel) tahmin eder; bozulma şiddeti bu birimle ölçeklenir.

    Yazı maskesi -> yatay kapama (kopuk nokta vuruşlu harfleri ve harfleri kelimeye birleştirir)
    -> bağlantılı bileşenler -> kelime boyutundaki bileşenlerin yüksekliklerinin ortancası.
    """
    ink, scale = text_mask(img)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    ws = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float32)
    sh = ink.shape[0]
    ok = (hs >= 4) & (hs <= 0.05 * sh) & (ws >= 0.5 * hs)
    if ok.sum() < 10:
        return max(8.0, 0.012 * img.shape[0])  # yedek: görüntü yüksekliğinin %1,2'si
    # genişlikle ağırlıklı ortanca: geniş bileşenler (kelimeler) belirleyici, küçük lekeler etkisiz
    hs, ws = hs[ok], ws[ok]
    order = np.argsort(hs)
    cum = np.cumsum(ws[order])
    med = hs[order][np.searchsorted(cum, cum[-1] / 2.0)]
    return float(med / scale)


def text_bbox(img: np.ndarray):
    """Fişin yazılı bölgesinin sınırları (x0, y0, x1, y1); A4 taramalarda boş kenarları dışarıda bırakır."""
    ink, scale = text_mask(img)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.nonzero(ink)
    h, w = img.shape[:2]
    if len(xs) < 50:
        return 0, 0, w, h
    x0, x1 = np.percentile(xs, [0.5, 99.5]) / scale
    y0, y1 = np.percentile(ys, [0.5, 99.5]) / scale
    return int(x0), int(y0), int(min(w, x1 + 1)), int(min(h, y1 + 1))


# --------------------------------------------------------------------------- bozulmalar

def motion_blur(img: np.ndarray, length: float, angle: float) -> np.ndarray:
    """Hareket bulanıklığı: `angle` derece yönünde `length` piksel uzunluğunda çizgi çekirdeği."""
    length = max(1.0, length)
    k = int(np.ceil(length)) | 1  # tek sayı
    k = max(k, 3)
    ss = 4  # alt piksel hassasiyeti için 4x büyük çiz, sonra küçült
    big = np.zeros((k * ss, k * ss), np.float32)
    c = (k * ss - 1) / 2.0
    dx = np.cos(np.deg2rad(angle)) * (length * ss - 1) / 2.0
    dy = np.sin(np.deg2rad(angle)) * (length * ss - 1) / 2.0
    cv2.line(big, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))),
             1.0, thickness=ss, lineType=cv2.LINE_AA)
    ker = cv2.resize(big, (k, k), interpolation=cv2.INTER_AREA)
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REPLICATE)


def defocus_blur(img: np.ndarray, radius: float) -> np.ndarray:
    """Odak bulanıklığı: yarıçapı `radius` piksel olan disk (pillbox) çekirdeği."""
    radius = max(0.5, radius)
    k = int(np.ceil(radius)) * 2 + 1
    ss = 8
    big = np.zeros((k * ss, k * ss), np.float32)
    cv2.circle(big, (k * ss // 2, k * ss // 2), int(round(radius * ss)), 1.0, -1, cv2.LINE_AA)
    ker = cv2.resize(big, (k, k), interpolation=cv2.INTER_AREA)
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REPLICATE)


def low_light(img: np.ndarray, brightness: float, gamma: float, noise: float,
              rng: np.random.Generator, tint=(1.0, 0.96, 0.88)) -> np.ndarray:
    """Düşük ışık: x' = brightness * x^gamma * renk_tonu + gürültü (x, [0,1] aralığında).

    Gürültü, parlaklığa bağlı (atış gürültüsü benzeri) ve sabit (okuma gürültüsü) iki bileşenden
    oluşur; kanallar arası kısmen ilişkilidir (renkli + parlaklık gürültüsü).
    """
    x = img.astype(np.float32) / 255.0
    x = np.power(x, gamma) * brightness
    x *= np.asarray(tint, np.float32)[None, None, :]
    h, w = x.shape[:2]
    lum = rng.standard_normal((h, w, 1), dtype=np.float32)
    chroma = rng.standard_normal((h, w, 3), dtype=np.float32)
    n = (0.75 * lum + 0.45 * chroma) * (noise / 255.0)
    n *= 0.6 + 0.8 * np.sqrt(np.clip(x, 0, 1))  # parlak bölgede biraz daha fazla gürültü
    x += n
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def shadow_mask(h: int, w: int, softness: float, rng: np.random.Generator, region=None) -> np.ndarray:
    """Yazılı bölgenin bir kenarından giren, yumuşak kenarlı rastgele gölge maskesi (0..1).

    region: (x0, y0, x1, y1) fişin yazılı bölgesi. Gölge bu bölgeye göre yerleştirilir; böylece
    A4 sayfanın boş kenarına düşüp yazıyı hiç etkilemeyen "etiketli ama etkisiz" gölge oluşmaz.
    """
    x0, y0, x1, y1 = region if region is not None else (0, 0, w, h)
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    side = int(rng.integers(4))                     # 0 sol, 1 üst, 2 sağ, 3 alt
    cover = rng.uniform(0.30, 0.60)                  # gölgenin bölgeye girme oranı
    n = int(rng.integers(4, 7))
    # kenar boyunca gölgenin başladığı ve bittiği yerler (bölge kenarına göre oran)
    a, b = sorted(rng.uniform(-0.2, 1.2, 2))
    if b - a < 0.5:
        b = min(1.25, a + 0.5)
    t = np.linspace(a, b, n)
    depth = cover * rng.uniform(0.6, 1.2, n)
    depth[0] = depth[-1] = 0.0
    far = 3.0  # poligonu görüntünün çok dışından kapat
    if side == 0:
        pts = [(di, ti) for ti, di in zip(t, depth)] + [(-far, b), (-far, a)]
    elif side == 1:
        pts = [(ti, di) for ti, di in zip(t, depth)] + [(b, -far), (a, -far)]
    elif side == 2:
        pts = [(1 - di, ti) for ti, di in zip(t, depth)] + [(1 + far, b), (1 + far, a)]
    else:
        pts = [(ti, 1 - di) for ti, di in zip(t, depth)] + [(b, 1 + far), (a, 1 + far)]
    pts = [(x0 + u * rw, y0 + v * rh) for u, v in pts]
    # hız için maskeyi küçük çözünürlükte çizip bulanıklaştır, sonra büyüt
    scale = min(1.0, 1200.0 / max(h, w))
    sh, sw = max(2, int(h * scale)), max(2, int(w * scale))
    m = np.zeros((sh, sw), np.float32)
    poly = np.array([[x * scale, y * scale] for x, y in pts], np.float64)
    poly = np.clip(poly, -4 * max(sh, sw), 5 * max(sh, sw))
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    sigma = max(1.0, softness * max(rw, rh) * scale)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def shadow(img: np.ndarray, light: float, softness: float, rng: np.random.Generator,
           region=None) -> np.ndarray:
    """Gölge: maskenin içinde ışık `light` oranına düşer, gölgede çok hafif mavi-gri ton oluşur."""
    h, w = img.shape[:2]
    m = shadow_mask(h, w, softness, rng, region)[..., None]
    factor = 1.0 - (1.0 - light) * m
    tone = np.array([0.99, 1.0, 1.012], np.float32)[None, None, :]  # R, G, B
    factor = factor * (1.0 - m * (1.0 - tone))
    out = img.astype(np.float32) * factor
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- birleşik arayüz

@dataclass
class DegradeResult:
    image: np.ndarray
    types: tuple
    severity: str | None
    params: dict = field(default_factory=dict)

    @property
    def labels(self) -> dict:
        return {t: int(t in self.types) for t in TYPES}


def degrade(img: np.ndarray, types, severity: str | None, seed: int,
            blur_kind: str | None = None, char_height: float | None = None) -> DegradeResult:
    """Görüntüye `types` içindeki bozulmaları `severity` şiddetinde uygular.

    types      : ("blur", "lowlight", "shadow") alt kümesi; boş ise görüntü aynen döner
    severity   : "hafif" | "orta" | "agir"
    seed       : tekrarlanabilirlik için tohum
    blur_kind  : "motion" | "defocus" | None (None ise rastgele)
    """
    types = tuple(t for t in TYPES if t in set(types))  # sabit sıra
    if not types:
        return DegradeResult(img.copy(), (), None, {})
    if severity not in SEVERITIES:
        raise ValueError(f"şiddet {SEVERITIES} içinden olmalı: {severity}")
    rng = np.random.default_rng(seed)
    out = img
    params: dict = {}

    if "shadow" in types:
        p = PARAMS["shadow"][severity]
        light, soft = _u(rng, p["light"]), _u(rng, p["softness"])
        region = text_bbox(img)
        out = shadow(out, light, soft, rng, region)
        params["shadow"] = {"light": round(light, 3), "softness": round(soft, 4),
                            "region": [int(v) for v in region]}

    if "blur" in types:
        p = PARAMS["blur"][severity]
        hc = char_height if char_height else estimate_char_height(img)
        kind = blur_kind or ("motion" if rng.random() < 0.5 else "defocus")
        if kind == "motion":
            f = _u(rng, p["motion_len"])
            ang = float(rng.uniform(0, 180))
            out = motion_blur(out, f * hc, ang)
            params["blur"] = {"kind": "motion", "len_hc": round(f, 3), "len_px": round(f * hc, 2),
                              "angle": round(ang, 1), "char_h": round(hc, 2)}
        else:
            f = _u(rng, p["defocus_r"])
            out = defocus_blur(out, f * hc)
            params["blur"] = {"kind": "defocus", "r_hc": round(f, 3), "r_px": round(f * hc, 2),
                              "char_h": round(hc, 2)}

    if "lowlight" in types:
        p = PARAMS["lowlight"][severity]
        b, g, n = _u(rng, p["brightness"]), _u(rng, p["gamma"]), _u(rng, p["noise"])
        tint = (1.0, rng.uniform(0.93, 0.99), rng.uniform(0.82, 0.95))
        out = low_light(out, b, g, n, rng, tint)
        params["lowlight"] = {"brightness": round(b, 3), "gamma": round(g, 3), "noise": round(n, 2),
                              "tint": [round(float(v), 3) for v in tint]}

    return DegradeResult(out, types, severity, params)


def params_json(res: DegradeResult) -> str:
    return json.dumps(res.params, ensure_ascii=False, separators=(",", ":"))
