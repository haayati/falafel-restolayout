"""DocRes tekrarı (öneri 2.2.2, Hedef 2): hazır ağırlıklarla TDD ve RealDAE test setleri.

Ölçüm resmî eval.py ile aynıdır:
  - çıktı, girdiyle aynı uzantıda kaydedilip geri okunur (RealDAE'de .jpg -> JPEG kaybı dahil)
  - PSNR: skimage peak_signal_noise_ratio(pred, gt)  (uint8 -> data_range 255)
  - SSIM: skimage structural_similarity(pred, gt, renkli)  (resmî kodda multichannel=True)
  - görüntü başına ortalama

Kipler:
  official : resmî çıkarım kuralı (>=1600 px ise 1600x1600'e sıkıştır, tek geçiş).
             8 GB GPU'da büyük görüntülerde bellek taşar, yavaştır ama sonuç resmîdir.
  ours     : bu repodaki 8 GB sürümü (gölge/görünüm 1.2 MP bütçe, bulanıklık parçalı).
             TDD görüntüleri küçük olduğu için iki kip TDD'de aynı sonucu verir.

  python reproduce_docres.py --dataset tdd --mode official
  python reproduce_docres.py --dataset realdae --mode official
  python reproduce_docres.py --dataset realdae --mode ours
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from docres_restore import DocResRestorer

TASK = {"tdd": "deblurring", "realdae": "appearance"}
PAPER = {"tdd": (27.35, 0.9723), "realdae": (24.65, 0.9219)}   # DocRes makalesi, Tablo 1-2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(TASK), required=True)
    ap.add_argument("--data", help="varsayılan data/repro/<dataset>")
    ap.add_argument("--mode", choices=["official", "ours"], default="official")
    ap.add_argument("--weights", help="varsayılan hazır docres.pkl")
    ap.add_argument("--out", default="results/repro")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    data = a.data or f"data/repro/{a.dataset}"
    ins = sorted(glob.glob(os.path.join(data, "*_in.*")))
    if a.limit:
        ins = ins[:a.limit]
    assert ins, f"{data} içinde *_in.* yok"
    max_pixels = 10**12 if a.mode == "official" else 1_200_000
    kw = {"max_pixels": max_pixels}
    if a.weights:
        kw["weights"] = a.weights
    r = DocResRestorer(**kw)
    r.warmup()
    task = TASK[a.dataset]
    name = f"{a.dataset}_{a.mode}"
    pred_dir = os.path.join(a.out, name)
    os.makedirs(pred_dir, exist_ok=True)

    rows = []
    for p in tqdm(ins, desc=name):
        gt_path = glob.glob(p.replace("_in.", "_gt.").rsplit(".", 1)[0] + ".*")[0]
        img, gt = cv2.imread(p), cv2.imread(gt_path)
        out_path = os.path.join(pred_dir, os.path.basename(p).replace("_in.", "_docres."))
        if os.path.exists(out_path):
            sec = float("nan")
        else:
            r._sync()
            t0 = time.perf_counter()
            out = r.restore(img, [task])
            r._sync()
            sec = time.perf_counter() - t0
            cv2.imwrite(out_path, out)          # resmî kod gibi: aynı uzantı
        pred = cv2.imread(out_path)
        if pred.shape != gt.shape:              # (olmamalı) güvenlik için
            pred = cv2.resize(pred, gt.shape[1::-1])
        rows.append({"image": os.path.basename(p), "h": img.shape[0], "w": img.shape[1],
                     "psnr": peak_signal_noise_ratio(gt, pred),
                     "ssim": structural_similarity(gt, pred, channel_axis=2),
                     "sec": sec})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    p_paper, s_paper = PAPER[a.dataset]
    res = {"dataset": a.dataset, "mode": a.mode, "n": len(df),
           "psnr": round(df.psnr.mean(), 3), "ssim": round(df.ssim.mean(), 4),
           "paper_psnr": p_paper, "paper_ssim": s_paper,
           "psnr_gap": round(df.psnr.mean() - p_paper, 3), "ssim_gap": round(df.ssim.mean() - s_paper, 4),
           "goal2_met": bool(df.psnr.mean() >= p_paper - 1 and df.ssim.mean() >= s_paper - 0.01),
           "mean_sec": round(df.sec.mean(), 3),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "data": os.path.abspath(data)}
    json.dump(res, open(os.path.join(a.out, f"{name}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
