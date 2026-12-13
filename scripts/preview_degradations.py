"""Bozulma üretecinin örnek çıktılarını tek bir şekilde toplar (sunum / rapor için).

Satırlar: bulanıklık (hareket), bulanıklık (odak), düşük ışık, gölge, üçü birden
Sütunlar: temiz, hafif, orta, ağır

Kullanım:
    python scripts/preview_degradations.py --image data/A0_val/X51005200938.jpg --out sekil_bozulmalar.png
    python scripts/preview_degradations.py --image ... --crop 0.30 0.55   # dikey kırpma (oran)
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from restolayout.degrade import SEVERITIES, SEVERITY_TR, degrade, estimate_char_height, text_bbox  # noqa: E402

ROWS = [
    ({"tr": "Hareket bulanıklığı", "en": "Motion blur"}, ("blur",), "motion"),
    ({"tr": "Odak bulanıklığı", "en": "Defocus blur"}, ("blur",), "defocus"),
    ({"tr": "Düşük ışık", "en": "Low light"}, ("lowlight",), None),
    ({"tr": "Gölge", "en": "Shadow"}, ("shadow",), None),
    ({"tr": "Üçü birden", "en": "All three"}, ("blur", "lowlight", "shadow"), None),
]
TXT = {"tr": {"clean": "Temiz", "hafif": "Hafif", "orta": "Orta", "agir": "Ağır",
              "title": "ortanca karakter yüksekliği"},
       "en": {"clean": "Clean", "hafif": "Mild", "orta": "Moderate", "agir": "Severe",
              "title": "median character height"}}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", nargs=2, type=float, default=(0.25, 0.50),
                    help="yazılı bölgenin dikeyde hangi aralığı gösterilsin (0-1)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lang", choices=["tr", "en"], default="tr")
    ap.add_argument("--no_title", action="store_true", help="üstteki dosya adı satırını yazma (makale şekli)")
    a = ap.parse_args()
    tx = TXT[a.lang]

    img = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    hc = estimate_char_height(img)
    x0, y0, x1, y1 = text_bbox(img)
    cy0 = int(y0 + a.crop[0] * (y1 - y0))
    cy1 = int(y0 + a.crop[1] * (y1 - y0))
    pad = int(0.03 * (x1 - x0))
    cx0, cx1 = max(0, x0 - pad), min(img.shape[1], x1 + pad)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    ncol = 1 + len(SEVERITIES)
    crop_h, crop_w = cy1 - cy0, cx1 - cx0
    cell_w = 2.3
    cell_h = cell_w * crop_h / crop_w
    fig, axes = plt.subplots(len(ROWS), ncol, figsize=(cell_w * ncol, cell_h * len(ROWS) + 0.6), dpi=200)
    for r, (name, types, kind) in enumerate(ROWS):
        for c in range(ncol):
            ax = axes[r, c]
            if c == 0:
                im = img
                title = tx["clean"]
            else:
                sev = SEVERITIES[c - 1]
                res = degrade(img, types, sev, seed=a.seed + 10 * r + c, blur_kind=kind, char_height=hc)
                im = res.image
                title = tx[sev] if sev in tx else SEVERITY_TR[sev]
            ax.imshow(im[cy0:cy1, cx0:cx1])
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#999999"); s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(name[a.lang], fontsize=9)
    if not a.no_title:
        fig.suptitle(f"{os.path.basename(a.image)}  ({tx['title']} ≈ {hc:.1f} px)", fontsize=9, y=0.995)
    plt.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.3)
    fig.savefig(a.out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    print("kaydedildi:", a.out)


if __name__ == "__main__":
    main()
