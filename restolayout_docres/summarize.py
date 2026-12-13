"""Bütün sonuçları results/SUMMARY.md'de toplar (eksik olan kısımları atlar).
Ayrıca A2/A3/A4 sürelerini tek dosyada birleştirir: results/meta_test_A2_A4.csv"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

R = "results"
out = ["# Yusuf — DocRes sonuçları (otomatik özet)\n"]

# --- süre ve görevler
m23 = f"{R}/final/meta.csv"
if os.path.exists(m23):
    meta = pd.read_csv(m23, dtype={"id": str})
    meta = meta[meta.timing_subset == 1]
    out.append(f"## Onarım süresi (116 fişlik alt küme, NVIDIA L40S, sınıflandırıcı dahil, sn/fiş)\n")
    out.append("| Koşul | ortalama | medyan | toplam |\n|---|---|---|---|")
    for c in ("A2", "A3", "A4"):
        col = f"restore_seconds_{c}"
        if col in meta:
            out.append(f"| {c} | {meta[col].mean():.2f} | {meta[col].median():.2f} | {meta[col].sum():.0f} |")
    if "restore_seconds_A3" in meta:
        red = 100 * (1 - meta.restore_seconds_A3.mean() / meta.restore_seconds_A2.mean())
        out.append(f"\nA3, A2'ye göre **%{red:.1f}** daha kısa (Hedef 5: ≥ %25 → "
                   f"{'tuttu' if red >= 25 else 'TUTMADI'}).")
    if "restore_seconds_A4" in meta:
        out.append("A2, A3 ve A4 aynı koşuda, aynı fişlerde, her fiş için art arda ölçüldü.")
    if "tasks_A3" in meta:
        none = (meta.tasks_A3 == "none").sum()
        out.append(f"\nA3'te sınıflandırıcının restorasyonu atladığı fiş: {none}. "
                   f"Ortalama görev sayısı A3: {meta.tasks_A3.map(lambda s: 0 if s == 'none' else len(s.split('+'))).mean():.2f} (A2: 3).\n")

# --- PSNR/SSIM
ps = f"{R}/final/psnr_ssim_A1_A4.csv"
if not os.path.exists(ps):
    ps = f"{R}/test_A2A3/psnr_ssim.csv"
if os.path.exists(ps):
    df = pd.read_csv(ps)
    out.append(f"## PSNR / SSIM (A0 temiz görüntüye göre; SSIM gri)  — `{ps}`\n")
    g = df.groupby("condition").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean")).round(4)
    out.append(g.to_markdown())
    for key in ("severity", "type"):
        t = df.groupby([key, "condition"]).psnr.mean().unstack("condition").round(2)
        out.append(f"\n### PSNR, {key} kırılımı\n")
        out.append(t.to_markdown())
    if {"A3", "A4"} <= set(df.condition):
        d = g.loc["A4"] - g.loc["A3"]
        out.append(f"\nA4 − A3: PSNR {d.psnr:+.3f} dB, SSIM {d.ssim:+.4f} (Hedef 6'nın görüntü kısmı; F1 Sefa'dan).\n")

# --- ince ayar
lg = "results_modal/docres_receipt_log.csv"
if os.path.exists(lg):
    log = pd.read_csv(lg)
    b = log.loc[log.val_psnr.idxmax()]
    out.append("## DocRes ince ayarı (doğrulama: Hayati'nin deg_val_single alt kümesi)\n")
    out.append(f"Hazır model val PSNR {log.val_psnr.iloc[0]:.3f} → en iyi {b.val_psnr:.3f} "
               f"(adım {int(b.step)}, {b.val_psnr - log.val_psnr.iloc[0]:+.3f} dB). Log: `{lg}`\n")
    out.append(log.round(4).to_markdown(index=False))

# --- tekrar
js = sorted(glob.glob("results_modal/repro/*.json"))
if js:
    out.append("\n## DocRes tekrarı (Hedef 2: makaleden en fazla 1 dB / 0,01 düşük)\n")
    out.append("| Veri seti | Kip | n | PSNR | SSIM | Makale | Fark | Hedef 2 | sn/görüntü |\n|---|---|---|---|---|---|---|---|---|")
    for j in js:
        r = json.load(open(j))
        out.append(f"| {r['dataset']} | {r['mode']} | {r['n']} | {r['psnr']:.2f} | {r['ssim']:.4f} | "
                   f"{r['paper_psnr']} / {r['paper_ssim']} | {r['psnr_gap']:+.2f} / {r['ssim_gap']:+.4f} | "
                   f"{'tuttu' if r['goal2_met'] else 'TUTMADI'} | {r['mean_sec']} |")
    out.append("\nVeri: TDD test (1600) Krek0204/Docres_eval_datasets, RealDAE test (150) FahNos/RealDAE "
               "(resmî OneDrive bağlantıları giriş istediği için Hugging Face kopyaları).")

open(f"{R}/SUMMARY.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
