"""Restorasyon koşullarının PSNR/SSIM değerleri (temiz görüntüye göre), şiddete ve bozulma türüne göre.

  python scripts/eval_restoration.py --ref data/A0_test --manifest data/A1_test/manifest.csv \
      --cond A1=data/A1_test --cond A2=data/restored_test/A2 --cond A3=data/restored_test/A3 --out data/restored_test

Her --cond AD=KLASÖR için klasörde manifest'teki fiş adıyla (.jpg ya da .png) bir görüntü aranır.
A4 (ince ayarlı DocRes) çıktıları gelince aynı komuta --cond A4=... eklemek yeterli.
PSNR ve SSIM renkli, tam çözünürlükte, takımın metrics.py fonksiyonlarıyla hesaplanır.
Çıktı: <out>/restoration_metrics.csv (fiş başına) ve <out>/restoration_summary.json
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restolayout.metrics import psnr, ssim  # noqa: E402

TYPES = ("blur", "lowlight", "shadow")


def find(d, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = Path(d) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def work(job):
    ref_path, conds = job
    ref = cv2.imread(str(ref_path))
    res = {}
    for name, p in conds:
        if p is None:
            continue
        im = cv2.imread(str(p))
        if im is None or im.shape != ref.shape:
            res[name] = (None, None)
            continue
        res[name] = (psnr(ref, im), ssim(ref, im))
    return res


def summarize(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return {"n": len(v), "mean": float(np.mean(v)) if v else None, "median": float(np.median(v)) if v else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="temiz görüntü klasörü (test_temiz ya da A0_val)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cond", action="append", required=True, help="AD=KLASÖR, birden çok verilebilir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    conds = [c.split("=", 1) for c in a.cond]
    with open(a.manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    jobs = []
    for r in rows:
        stem = Path(r["file"]).stem
        jobs.append((Path(a.ref) / r.get("source", r["file"]), [(n, find(d, stem)) for n, d in conds]))

    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(work, jobs, chunksize=2))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in conds]
    with open(out / "restoration_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "severity", "n_types"] + list(TYPES) + [f"{n}_{m}" for n in names for m in ("psnr", "ssim")])
        for r, res in zip(rows, results):
            vals = []
            for n in names:
                p, s = res.get(n, (None, None))
                vals += ["" if p is None else f"{p:.3f}", "" if s is None else f"{s:.4f}"]
            w.writerow([r["file"], r.get("severity", ""), r.get("n_types", "")] + [r[t] for t in TYPES] + vals)

    # eşleştirilmiş karşılaştırma: özetlere yalnız her koşulda değeri olan fişler girer
    full = [all(res.get(n, (None,))[0] is not None for n in names) for res in results]
    if sum(full) < len(rows):
        print(f"uyarı: {len(rows) - sum(full)} fiş en az bir koşulda yok, özet {sum(full)} fiş üzerinden")
    groups = {"tumu": list(full)}
    for sev in sorted({r.get("severity", "") for r in rows}):
        groups[f"siddet_{sev}"] = [r.get("severity") == sev and ok for r, ok in zip(rows, full)]
    for k in sorted({r.get("n_types", "") for r in rows}):
        groups[f"tur_sayisi_{k}"] = [r.get("n_types") == k and ok for r, ok in zip(rows, full)]
    for t in TYPES:
        groups[f"yalniz_{t}"] = [r[t] == "1" and sum(int(r[u]) for u in TYPES) == 1 and ok
                                 for r, ok in zip(rows, full)]

    summary = {}
    for n in names:
        summary[n] = {}
        for g, mask in groups.items():
            sel = [res.get(n, (None, None)) for res, m in zip(results, mask) if m]
            summary[n][g] = {"psnr": summarize([p for p, _ in sel]), "ssim": summarize([s for _, s in sel])}
    (out / "restoration_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{'grup':22s}" + "".join(f"{n + ' PSNR':>11s}{n + ' SSIM':>10s}" for n in names))
    for g in groups:
        line = f"{g:22s}"
        for n in names:
            p, s = summary[n][g]["psnr"]["mean"], summary[n][g]["ssim"]["mean"]
            line += f"{p:11.2f}{s:10.4f}" if p is not None else f"{'-':>11s}{'-':>10s}"
        print(line + f"   (n={summary[names[0]][g]['psnr']['n']})")
    print("yazıldı:", out)


if __name__ == "__main__":
    main()
