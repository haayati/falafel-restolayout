"""DocRes tekrarı: makaledeki değerlendirme kümelerinde (ör. RealDAE) PSNR / SSIM.

  python scripts/eval_docres_benchmark.py --data data/realdae_eval --dataset realdae --out data/docres_realdae.csv

--data klasöründe DocRes'in değerlendirme düzenindeki çiftler bulunur: <ad>_in.<uzantı> ve <ad>_gt.<uzantı>.
RealDAE'nin test bölmesi arşivdeki task_bleed_test, task_color_test ve task_shadow_test klasörleridir (3 x 50 = 150 çift).

Çıkarım, DocRes deposundaki eval.py'nin kendi fonksiyonlarıyla (inference_one_im) yapılır; ölçüm de oradaki gibidir:
çıktı girdiyle aynı uzantıyla diske yazılıp yeniden okunur, PSNR ve renkli SSIM (scikit-image) uint8 görüntüde hesaplanır.
Tek fark: yeni scikit-image sürümlerinde kaldırılan multichannel=True yerine eşdeğeri channel_axis=2 kullanılır.
"""
import argparse
import csv
import importlib.util
import os
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
DOCRES_DIR = Path(os.environ.get("DOCRES_DIR") or ROOT / "third_party" / "DocRes")
TASKS = {"realdae": "appearance", "docunet_docaligner": "appearance", "kligler": "deshadowing", "jung": "deshadowing",
         "osr": "deshadowing", "tdd": "deblurring"}


def load_docres_eval():
    """eval.py'yi DocRes klasöründen modül olarak yükler (kendi göreli içe aktarmaları için çalışma dizini orası olmalı)."""
    os.chdir(DOCRES_DIR)
    sys.path.insert(0, str(DOCRES_DIR))
    spec = importlib.util.spec_from_file_location("docres_eval", DOCRES_DIR / "eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # eval.py bunu yalnız __main__'de tanımlar
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", default="realdae", choices=sorted(TASKS))
    ap.add_argument("--out", required=True, help="görüntü başına sonuçlar (.csv)")
    ap.add_argument("--save", default=None, help="restore edilen görüntülerin yazılacağı klasör (varsayılan: <out>_docres)")
    a = ap.parse_args()

    data, out = Path(a.data).resolve(), Path(a.out).resolve()
    save = Path(a.save).resolve() if a.save else out.with_name(out.stem + "_docres")
    save.mkdir(parents=True, exist_ok=True)
    ev = load_docres_eval()
    model = ev.model_init(Namespace(model_path=str(DOCRES_DIR / "checkpoints" / "docres.pkl")))
    task = TASKS[a.dataset]

    ins = sorted(p for p in data.iterdir() if p.stem.endswith("_in"))
    rows = []
    for i, p in enumerate(ins, 1):
        gt_path = next(data.glob(p.stem[:-3] + "_gt.*"))
        _, _, _, restored = ev.inference_one_im(model, str(p), task)
        res_path = save / (p.stem[:-3] + "_docres" + p.suffix)
        cv2.imwrite(str(res_path), restored)
        pred, gt = cv2.imread(str(res_path)), cv2.imread(str(gt_path))
        rows.append({"file": p.stem[:-3], "psnr": peak_signal_noise_ratio(pred, gt),
                     "ssim": structural_similarity(pred, gt, channel_axis=2)})
        if i % 10 == 0 or i == len(ins):
            print(f"  {i}/{len(ins)}  ort. PSNR {np.mean([r['psnr'] for r in rows]):.2f}  "
                  f"SSIM {np.mean([r['ssim'] for r in rows]):.4f}", flush=True)

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "psnr", "ssim"])
        w.writeheader(); w.writerows(rows)
    print(f"{a.dataset}: n={len(rows)}  PSNR {np.mean([r['psnr'] for r in rows]):.2f} dB  "
          f"SSIM {np.mean([r['ssim'] for r in rows]):.4f}  -> {out}")


if __name__ == "__main__":
    main()
