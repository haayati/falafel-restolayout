"""Kayıtlı OCR çıktılarından (run_ocr.py JSON'ları) koşul karşılaştırmalı CER tablosu.

  python scripts/cer_table.py --gt data/sroie_gt/test_box --manifest data/A1_test/manifest.csv \
      --cond A0=data/ocr_test_300dpi/A0 --cond A1=data/ocr_test_300dpi/A1 --cond A2=data/ocr_test_300dpi/A2 --cond A3=data/ocr_test_300dpi/A3 \
      --out data/ocr_test_300dpi

CER: metin büyük harfe çevrilir, tüm boşluklar silinir (run_ocr.py ile aynı), korpus CER = toplam edit / toplam
referans karakter. CER 1'i aşabilir (bozuk görüntüde Tesseract fazladan karakter üretir), bu yüzden fiş başına
ortanca da verilir. Yalnız her koşulda çıktısı olan fişler özete girer (eşleştirilmiş karşılaştırma).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_ocr import edit_distance, norm, read_gt  # noqa: E402

TYPES = ("blur", "lowlight", "shadow")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    conds = [c.split("=", 1) for c in a.cond]
    names = [n for n, _ in conds]
    with open(a.manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    per = []  # (row, {cond: (edit, reflen)})
    for r in rows:
        stem = Path(r["file"]).stem
        ref = norm(read_gt(Path(a.gt) / f"{stem}.txt"))
        res = {}
        for n, d in conds:
            p = Path(d) / f"{stem}.json"
            if p.exists():
                hyp = norm(json.loads(p.read_text(encoding="utf-8"))["text"])
                res[n] = (edit_distance(ref, hyp), len(ref))
        if len(res) == len(conds):
            per.append((r, res))
    print(f"{len(per)}/{len(rows)} fiş her koşulda var")

    groups = {"tumu": lambda r: True}
    for s in ("hafif", "orta", "agir"):
        groups[f"siddet_{s}"] = lambda r, s=s: r["severity"] == s
    for k in ("1", "2", "3"):
        groups[f"tur_sayisi_{k}"] = lambda r, k=k: r["n_types"] == k
    for t in TYPES:
        groups[f"yalniz_{t}"] = lambda r, t=t: r[t] == "1" and r["n_types"] == "1"

    summary = {}
    for g, fn in groups.items():
        sel = [res for r, res in per if fn(r)]
        if not sel:
            continue
        summary[g] = {"n": len(sel)}
        for n in names:
            e = sum(x[n][0] for x in sel); L = sum(x[n][1] for x in sel)
            med = float(np.median([x[n][0] / max(x[n][1], 1) for x in sel]))
            summary[g][n] = {"corpus_cer": e / max(L, 1), "median_cer": med}

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "cer_summary_all.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "cer_per_image_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "severity", "n_types"] + list(TYPES) + [f"{n}_cer" for n in names])
        for r, res in per:
            w.writerow([r["file"], r["severity"], r["n_types"]] + [r[t] for t in TYPES]
                       + [f"{res[n][0] / max(res[n][1], 1):.4f}" for n in names])

    print(f"{'grup':16s}{'n':>5s}" + "".join(f"{n + ' CER':>10s}{'(ort.)':>8s}" for n in names))
    for g, s in summary.items():
        print(f"{g:16s}{s['n']:5d}" + "".join(f"{s[n]['corpus_cer']:10.3f}{s[n]['median_cer']:8.3f}" for n in names))
    print("yazıldı:", out)


if __name__ == "__main__":
    main()
