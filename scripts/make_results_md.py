"""Tüm deney çıktılarından tek bir sonuç belgesi (Markdown) üretir; sayılar elle kopyalanmaz.

  python scripts/make_results_md.py --root data --out docs/SONUCLAR.md

Okur: restored_test/restoration_summary.json + restoration_metrics.csv (PSNR/SSIM),
ocr_test_300dpi/cer_summary_all.json + cer_per_image_all.csv (CER), kie_test/{layoutlm,kural}/kie_summary.json (alan F1),
restored_test/log.csv (sınıflandırıcı, büyük tarama süreleri), restored_test/sure_sicak.csv (adil süre ölçümü).
A4 eklenince ilgili özetlerde A4 sütunu kendiliğinden çıkar.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

GROUPS = [("tumu", "Tümü"), ("siddet_hafif", "Hafif"), ("siddet_orta", "Orta"), ("siddet_agir", "Ağır"),
          ("tur_sayisi_1", "1 tür"), ("tur_sayisi_2", "2 tür"), ("tur_sayisi_3", "3 tür"),
          ("yalniz_blur", "Yalnız bulanıklık"), ("yalniz_lowlight", "Yalnız düşük ışık"), ("yalniz_shadow", "Yalnız gölge")]


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def pval(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    p = wilcoxon(a[m], b[m]).pvalue
    return "< 0,001" if p < 1e-3 else f(p, 3)


def pfmt(p):
    return "< 0,001" if p < 1e-3 else f(p, 3)


def kie_tests(R, sub, conds, B=10_000):
    """Alan doğruluğu için McNemar (fiş × alan) ve F1 farkı için fiş düzeyinde eşleştirilmiş bootstrap %95 GA."""
    from scipy.stats import binomtest
    gt = json.loads((R / "sroie_gt/test_fields.json").read_text(encoding="utf-8"))
    norm = lambda v: " ".join(str(v).split()).strip().upper()  # noqa: E731
    flds = ("company", "date", "address", "total")
    pred = {c: json.loads((R / f"kie_test/{sub}/pred_{c}.json").read_text(encoding="utf-8")) for c in conds}
    stems = sorted(pred[conds[0]])
    cnt, ok = {}, {}
    for c in conds:
        a = np.zeros((len(stems), 3)); o = {}
        for i, s in enumerate(stems):
            for fl in flds:
                g, v = norm(gt[s].get(fl, "")), norm(pred[c][s].get(fl, ""))
                o[(s, fl)] = bool(v) and v == g
                if o[(s, fl)]:
                    a[i, 0] += 1
                elif v:
                    a[i, 1] += 1; a[i, 2] += 1
                else:
                    a[i, 2] += 1
        cnt[c], ok[c] = a, o
    f1 = lambda a: 2 * a[:, 0].sum() / (2 * a[:, 0].sum() + a[:, 1].sum() + a[:, 2].sum())  # noqa: E731
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(stems), (B, len(stems)))
    out = []
    for x, y in (("A3", "A2"), ("A4", "A3"), ("A3", "A1")):
        if x not in cnt or y not in cnt:
            continue
        xy = sum(ok[x][k] and not ok[y][k] for k in ok[x]); yx = sum(ok[y][k] and not ok[x][k] for k in ok[x])
        d = np.array([f1(cnt[x][i]) - f1(cnt[y][i]) for i in idx])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append(f"{x}–{y}: F1 farkı {f(f1(cnt[x]) - f1(cnt[y]))}, fiş düzeyinde bootstrap %95 GA [{f(lo)}; {f(hi)}]; "
                   f"McNemar {xy}/{yx}, p {pfmt(binomtest(xy, xy + yx).pvalue)}.")
    return out + [""] if out else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="..")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = Path(a.root)
    L = []

    # ---- PSNR / SSIM
    ps = json.loads((R / "restored_test/restoration_summary.json").read_text(encoding="utf-8"))
    conds = list(ps)
    rows = []
    for g, ad in GROUPS:
        n = ps[conds[0]][g]["psnr"]["n"]
        rows.append([ad, str(n)] + [f(ps[c][g]["psnr"]["mean"], 2) for c in conds] + [f(ps[c][g]["ssim"]["mean"]) for c in conds])
    L += ["## 1. Restorasyon kalitesi (PSNR dB / SSIM, temiz görüntüye göre, ortalama)", "",
          table(["Grup", "n"] + [f"{c} PSNR" for c in conds] + [f"{c} SSIM" for c in conds], rows), ""]
    pm = pd.read_csv(R / "restored_test/restoration_metrics.csv")
    L += [f"A3–A2 eşleştirilmiş Wilcoxon (tümü): PSNR p {pval(pm.A3_psnr.values, pm.A2_psnr.values)}, "
          f"SSIM p {pval(pm.A3_ssim.values, pm.A2_ssim.values)}. "
          f"A3'ün A2'den yüksek olduğu fiş oranı: PSNR %{100 * (pm.A3_psnr > pm.A2_psnr).mean():.0f}, "
          f"SSIM %{100 * (pm.A3_ssim > pm.A2_ssim).mean():.0f}.", ""]
    if "A4_psnr" in pm:
        L += [f"A4–A3 eşleştirilmiş Wilcoxon (tümü): PSNR p {pval(pm.A4_psnr.values, pm.A3_psnr.values)}, "
              f"SSIM p {pval(pm.A4_ssim.values, pm.A3_ssim.values)}; A4'ün A3'ten yüksek olduğu fiş oranı: "
              f"PSNR %{100 * (pm.A4_psnr > pm.A3_psnr).mean():.0f}.", ""]

    # ---- CER
    cs = json.loads((R / "ocr_test_300dpi/cer_summary_all.json").read_text(encoding="utf-8"))
    cc = [k for k in cs["tumu"] if k != "n"]
    rows = [[ad, str(cs[g]["n"])] + [f"{f(cs[g][c]['corpus_cer'])} ({f(cs[g][c]['median_cer'])})" for c in cc] for g, ad in GROUPS]
    cm = pd.read_csv(R / "ocr_test_300dpi/cer_per_image_all.csv")
    L += ["## 2. OCR karakter hata oranı (Tesseract 5.4, psm 6; korpus CER, parantezde fiş ortancası; düşük iyi)", "",
          table(["Grup", "n"] + cc, rows), "",
          f"A3–A2 eşleştirilmiş Wilcoxon (fiş CER'i): p {pval(cm.A3_cer.values, cm.A2_cer.values)}; "
          f"A3–A1: p {pval(cm.A3_cer.values, cm.A1_cer.values)}"
          + (f"; A4–A3: p {pval(cm.A4_cer.values, cm.A3_cer.values)}" if "A4_cer" in cm else "") + ".", ""]

    # ---- KIE
    for sub, no, title in (("layoutlm", "3a", "LayoutLM (ana)"), ("kural", "3b", "Kural tabanlı (karşılaştırma)")):
        p = R / "kie_test" / sub / "kie_summary.json"
        if not p.exists():
            continue
        ks = json.loads(p.read_text(encoding="utf-8"))
        kc = [k for k in ks["tumu"] if k != "n"]
        rows = [[ad, str(ks[g]["n"])] + [f(ks[g][c]["micro_f1"]) for c in kc] for g, ad in GROUPS if g in ks]
        rows += [[f"alan: {fl}", ""] + [f(ks["tumu"][c][fl]) for c in kc] for fl in ("company", "date", "address", "total")]
        L += [f"## {no}. Alan çıkarımı mikro F1 — {title} (yüksek iyi)", "", table(["Grup", "n"] + kc, rows), ""]
        L += kie_tests(R, sub, kc)

    # ---- sınıflandırıcı
    lg = pd.read_csv(R / "restored_test/log.csv").drop_duplicates("file")
    import torch
    th = float(torch.load(Path(__file__).resolve().parents[1] / "models/classifier_best.pt",
                          map_location="cpu", weights_only=False)["threshold"])  # doğrulamada seçilen karar eşiği
    rows = []
    for t, ad in (("blur", "Bulanıklık"), ("lowlight", "Düşük ışık"), ("shadow", "Gölge")):
        pr, tr = lg[f"p_{t}"] >= th, lg[f"true_{t}"] == 1
        tp, fp, fn = (pr & tr).sum(), (pr & ~tr).sum(), (~pr & tr).sum()
        P, Rc = tp / (tp + fp), tp / (tp + fn)
        rows.append([ad, f(P), f(Rc), f(2 * P * Rc / (P + Rc))])
    exact = np.mean([all((lg[f"p_{t}"].iloc[i] >= th) == (lg[f"true_{t}"].iloc[i] == 1) for t in ("blur", "lowlight", "shadow"))
                     for i in range(len(lg))])
    L += [f"## 4. Bozulma sınıflandırıcısı (A1_test, eşik {f(th, 2)}; A3 görev seçimi bu eşikle yapıldı)", "",
          table(["Tür", "Kesinlik", "Duyarlılık", "F1"], rows), "",
          f"Makro F1 {f(np.mean([float(r[3].replace(',', '.')) for r in rows]))}; görev kümesi tam doğru: %{f(100 * exact, 1)}. "
          f"Ortanca sınıflandırma süresi {f(lg.t_cls.median() * 1000, 0)} ms.", ""]

    # ---- süre
    ss = pd.read_csv(R / "restored_test/sure_sicak.csv").drop_duplicates("file")
    ss["kenar"] = ss[["h", "w"]].max(axis=1)
    sm, md = ss[ss.kenar < 1536], ss[(ss.kenar >= 1536) & (ss.h * ss.w <= 4e6)]
    big = lg[lg.t_deblurring > 0].copy()
    import cv2
    big["mp"] = [np.prod(cv2.imread(str(R / "A1_test" / x), cv2.IMREAD_REDUCED_GRAYSCALE_8).shape) * 64 / 1e6 for x in big.file]
    big = big[big.mp > 10]
    rows = [["Küçük (uzun kenar < 1536 px)", str(len(sm)), f(sm.t_a2.median(), 2), f(sm.t_a3.median(), 2), "adil ölçüm"],
            ["Orta (≥ 1536 px, ≤ 4 MP)", str(len(md)), f(md.t_a2.median(), 2), f(md.t_a3.median(), 2), "adil ölçüm"],
            ["Büyük tarama (> 10 MP)", str(len(big)), f(big.t_a2.median(), 1), f(big.t_a3.median(), 1), "ilk koşu günlüğü"]]
    L += ["## 5. Restorasyon süresi (sn/fiş, ortanca; RTX 5070 12 GB, fp16)", "",
          table(["Boyut sınıfı", "ölçülen fiş", "A2", "A3", "kaynak"], rows), "",
          "Not: DocRes tek ileri geçişte 1536² girdide 10,0 GB, 1600² girdide 10,9 GB tepe bellek ister; 12 GB kartta "
          "(masaüstü ~1,9 GB tutar) uzun kenarı ≥ 1536 px olan fişlerde sürücü sistem RAM'ine taşar ve süre ~4 kat artar. "
          "Büyük taramalarda süreyi bulanıklık giderme (parçalı) belirler; neredeyse hepsinde gerektiği için A3 kazancı küçüktür.", ""]

    head = ["# RestoLayout — deney sonuçları (A1_test, 347 fiş)", "",
            "Koşullar: A0 temiz · A1 bozuk (restorasyonsuz) · A2 üç görev sabit sırayla (gölge → görünüm → bulanıklık) · "
            "A3 RestoLayout (sınıflandırıcının seçtiği görevler) · A4 A3 + fişlerle ince ayarlı DocRes (aynı görevler).", "",
            "OCR protokolü: uzun kenarı 3508 px'i aşan görüntüler (600 dpi taramalar) OCR'dan önce A4-300 dpi'ye küçültülür "
            "+ 3×3 ortanca süzgeç; bütün koşullara aynen uygulanır. GT: SROIE test kutu/metin (CER) ve alanlar (F1), herkese açık kaynak.", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(head + L), encoding="utf-8")
    print("yazıldı:", a.out)


if __name__ == "__main__":
    main()
