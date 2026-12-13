"""Restorasyon kalitesi: PSNR / SSIM (temiz A0'a göre).

Her koşul klasörünü (A1, A2, A3, A4 ...) temiz görüntülerle karşılaştırır;
sonuçları genel, bozulma türü ve şiddet kırılımıyla verir.

  python eval_restoration.py --clean data/A0_val --meta results/val/meta.csv \\
      --cond A1=data/A1_val --cond A2=results/val/A2 --cond A3=results/val/A3 \\
      --out results/val/psnr_ssim.csv
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from run_conditions import find_image


def score(clean, img):
    assert clean.shape == img.shape, (clean.shape, img.shape)
    g1 = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return (peak_signal_noise_ratio(clean, img, data_range=255),
            structural_similarity(g1, g2, data_range=255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--cond", action="append", required=True, help="AD=klasör")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.read_csv(a.meta, dtype=str, keep_default_na=False)
    if "id" not in meta.columns or "file" in meta.columns and "clean_id" not in meta.columns:
        from data_utils import read_meta
        meta = read_meta(a.meta)
    if "clean_id" not in meta.columns:
        meta["clean_id"] = meta["id"]
    conds = dict(c.split("=", 1) for c in a.cond)

    rows = []
    for rec in tqdm(list(meta.itertuples()), desc="PSNR/SSIM"):
        clean = cv2.imread(find_image(a.clean, rec.clean_id))
        for name, folder in conds.items():
            p, s = score(clean, cv2.imread(find_image(folder, rec.id)))
            rows.append({"id": rec.id, "type": rec.type, "severity": rec.severity,
                         "condition": name, "psnr": p, "ssim": s})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)

    pd.set_option("display.width", 160)
    fmt = lambda g: g.agg(psnr=("psnr", "mean"), ssim=("ssim", "mean")).round(4)
    print("\n== Genel ==")
    print(fmt(df.groupby("condition")))
    print("\n== Tür ==")
    print(fmt(df.groupby(["type", "condition"])).unstack("condition"))
    print("\n== Şiddet ==")
    print(fmt(df.groupby(["severity", "condition"])).unstack("condition"))
    print("\nYazıldı:", a.out)


if __name__ == "__main__":
    main()
