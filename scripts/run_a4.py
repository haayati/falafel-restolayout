"""A4 restorasyon koşulu: fişlere ince ayarlı DocRes + sınıflandırıcının seçtiği görevler.

A2/A3 ile aynı protokol (restolayout/restore.py: resmî inference.py kuralları, deblurring parçalı);
tek fark ağırlık. Görev listesi A3'ünkiyle aynıdır (run_restoration.py'nin log.csv'sindeki a3_tasks),
böylece A4 - A3 farkı yalnız ince ayarın etkisini ölçer.

  python scripts/run_a4.py --data ../A1_test --a3_log ../restored_test/log.csv \
      --ckpt ../restolayout_docres/checkpoints/docres_receipt.pkl --out ../restored_test

Çıktı: <out>/A4/<fis>.png, <out>/a4_log.csv (fiş, görevler, süre). Yarıda kalırsa kaldığı yerden sürer.
Görevsiz fiş (sınıflandırıcı bozulma görmedi) olduğu gibi PNG'ye yazılır.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="bozuk görüntülerin klasörü (A1)")
    ap.add_argument("--a3_log", required=True, help="run_restoration.py log.csv (a3_tasks sütunu)")
    ap.add_argument("--ckpt", required=True, help="ince ayarlı DocRes ağırlığı (model_state)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.environ["DOCRES_CKPT"] = str(Path(a.ckpt).resolve())   # restore.py import edilmeden önce
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cv2
    import torch
    from restolayout.restore import _RUN, warmup

    data, out = Path(a.data), Path(a.out)
    (out / "A4").mkdir(parents=True, exist_ok=True)
    with open(a.a3_log, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]

    log_path = out / "a4_log.csv"
    done = set()
    if log_path.exists():
        with open(log_path, newline="", encoding="utf-8") as f:
            done = {r["file"] for r in csv.DictReader(f)}
    new_log = not log_path.exists()
    todo = [r for r in rows if r["file"] not in done]
    print(f"ağırlık: {os.environ['DOCRES_CKPT']}\n{len(rows)} fiş, {len(done)} tamam, {len(todo)} kaldı", flush=True)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    warmup()
    t_start = time.time()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "a4_tasks", "t_a4"])
        if new_log:
            w.writeheader()
        for i, r in enumerate(todo, 1):
            img = cv2.imread(str(data / r["file"]))
            if img is None:
                print("okunamadı:", r["file"], flush=True)
                continue
            tasks = [t for t in r["a3_tasks"].split("+") if t]
            sync(); t0 = time.time()
            y = img
            for t in tasks:
                y = _RUN[t](y)
            sync(); dt = time.time() - t0
            cv2.imwrite(str(out / "A4" / f"{Path(r['file']).stem}.png"), y)
            w.writerow({"file": r["file"], "a4_tasks": "+".join(tasks), "t_a4": f"{dt:.3f}"})
            f.flush()
            el = time.time() - t_start
            print(f"  {i}/{len(todo)} {r['file']} {'+'.join(tasks) or '-'} {dt:.1f} sn  "
                  f"geçen {el / 60:.1f} dk, kalan ~{el / i * (len(todo) - i) / 60:.0f} dk", flush=True)
    print("bitti:", out / "A4", flush=True)


if __name__ == "__main__":
    main()
