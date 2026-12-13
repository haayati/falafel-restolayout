"""OCR CER sonuçlarını bozulma şiddeti / sayısı / türüne göre kırar.

  python analyze_ocr.py --clean runs\\ocr\\A0_clean --deg runs\\ocr\\A1_degraded --meta data\\restolayout\\test\\meta.json

Gruplar için korpus CER (toplam hata / toplam referans karakter) ve ortalama görüntü CER'i verilir.
Çıktı: <deg>/../ocr_breakdown.json
"""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict


def load(p):
    rows = {}
    with open(Path(p) / "cer_per_image.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["id"]] = (int(r["ref_chars"]), int(r["edit_dist"]), float(r["cer"]))
    return rows


def agg(ids, rows):
    ref = sum(rows[i][0] for i in ids)
    err = sum(rows[i][1] for i in ids)
    mean = sum(rows[i][2] for i in ids) / max(len(ids), 1)
    over1 = sum(rows[i][2] > 1 for i in ids)
    return {"n": len(ids), "corpus_cer": round(err / max(ref, 1), 4),
            "mean_image_cer": round(mean, 4), "images_cer_over_1": over1}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="runs/ocr/A0_clean")
    ap.add_argument("--deg", default="runs/ocr/A1_degraded")
    ap.add_argument("--meta", default="data/restolayout/test/meta.json")
    a = ap.parse_args()

    clean, deg = load(a.clean), load(a.deg)
    meta = json.loads(Path(a.meta).read_text())
    ids = sorted(set(clean) & set(deg) & set(meta))

    groups = defaultdict(list)
    for i in ids:
        m = meta[i]
        groups[f"severity={m['severity']}"].append(i)
        groups[f"n_types={len(m['types'])}"].append(i)
        for t in m["types"]:
            groups[f"has_{t}"].append(i)
        if len(m["types"]) == 1:
            groups[f"only_{m['types'][0]}"].append(i)

    out = {"all": {"clean_A0": agg(ids, clean), "degraded_A1": agg(ids, deg)}, "groups": {}}
    print(f"{'grup':<18}{'n':>5}  {'A0 CER':>8}  {'A1 CER':>8}  {'A1 ort.':>8}  {'A1 >1':>6}")
    print(f"{'tum':<18}{len(ids):>5}  {out['all']['clean_A0']['corpus_cer']:>8}  "
          f"{out['all']['degraded_A1']['corpus_cer']:>8}  {out['all']['degraded_A1']['mean_image_cer']:>8}  "
          f"{out['all']['degraded_A1']['images_cer_over_1']:>6}")
    for g in sorted(groups):
        c, d = agg(groups[g], clean), agg(groups[g], deg)
        out["groups"][g] = {"clean_A0": c, "degraded_A1": d}
        print(f"{g:<18}{d['n']:>5}  {c['corpus_cer']:>8}  {d['corpus_cer']:>8}  {d['mean_image_cer']:>8}  {d['images_cer_over_1']:>6}")

    dst = Path(a.deg).parent / "ocr_breakdown.json"
    dst.write_text(json.dumps(out, indent=1))
    print("yazildi:", dst)
