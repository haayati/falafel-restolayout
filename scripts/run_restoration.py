"""A2 ve A3 restorasyon koşullarını bozuk bir sette (manifest.csv) çalıştırır.

  A2: hazır DocRes, üç görev sabit sırayla (deshadowing -> appearance -> deblurring), her fişe
  A3: hazır DocRes, yalnız sınıflandırıcının seçtiği görevler (aynı sırayla); boş liste = dokunma

  python scripts/run_restoration.py --data data/A1_test --out data/restored_test
  python scripts/run_restoration.py --data data/A1_val  --out data/restored_val --limit 10   # hızlı deneme

Çıktı:
  <out>/A2/<fis>.png, <out>/A3/<fis>.png   (kayıpsız PNG; metrikler bunlardan hesaplanır)
  <out>/log.csv   fiş başına: gerçek etiketler, sınıflandırıcı olasılıkları, A3 görevleri, süreler (sn)
Yarıda kesilirse aynı komut kaldığı yerden devam eder (log.csv'deki fişler atlanır).

Süre notu: A3'ün görev listesi sabit sıranın bir öneki ise (ör. yalnız deshadowing) sonuç A2'nin ara
adımıyla birebir aynıdır; o zaman yeniden hesaplanmaz, süre olarak A2'deki adımların toplamı yazılır.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restolayout.restore import ORDER, _RUN, warmup  # noqa: E402
from restolayout import siniflandirici  # noqa: E402

FIELDS = ["file", "severity", "n_types", "true_blur", "true_lowlight", "true_shadow",
          "p_blur", "p_lowlight", "p_shadow", "a3_tasks",
          "t_cls", "t_deshadowing", "t_appearance", "t_deblurring", "t_a2", "t_a3"]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="manifest.csv ve bozuk görüntülerin olduğu klasör")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    data, out = Path(a.data), Path(a.out)
    (out / "A2").mkdir(parents=True, exist_ok=True)
    (out / "A3").mkdir(parents=True, exist_ok=True)
    with open(data / "manifest.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]

    log_path = out / "log.csv"
    done = set()
    if log_path.exists():
        with open(log_path, newline="", encoding="utf-8") as f:
            done = {r["file"] for r in csv.DictReader(f)}
    new_log = not log_path.exists()
    todo = [r for r in rows if r["file"] not in done]
    print(f"{len(rows)} fiş, {len(done)} tamam, {len(todo)} kaldı")

    warmup()
    siniflandirici._load()
    t_start = time.time()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_log:
            w.writeheader()
        for i, r in enumerate(todo, 1):
            img = cv2.imread(str(data / r["file"]))
            if img is None:
                print("okunamadı:", r["file"])
                continue
            stem = Path(r["file"]).stem

            sync(); t0 = time.time()
            probs = siniflandirici.predict_proba(img)
            tasks = siniflandirici.predict(img)
            sync(); t_cls = time.time() - t0

            # A2: üç adım zinciri, ara sonuçları sakla
            x, steps, times = img, {}, {}
            for t in ORDER:
                sync(); t0 = time.time()
                x = _RUN[t](x)
                sync(); times[t] = time.time() - t0
                steps[t] = x
            cv2.imwrite(str(out / "A2" / f"{stem}.png"), x)

            # A3: önek ise A2'nin ara adımı, değilse ayrıca hesapla
            if not tasks:
                y, t_a3 = img, 0.0
            elif tasks == list(ORDER[:len(tasks)]):
                y, t_a3 = steps[tasks[-1]], sum(times[t] for t in tasks)
            else:
                y, t_a3 = img, 0.0
                for t in tasks:
                    sync(); t0 = time.time()
                    y = _RUN[t](y)
                    sync(); t_a3 += time.time() - t0
            cv2.imwrite(str(out / "A3" / f"{stem}.png"), y)

            w.writerow({"file": r["file"], "severity": r.get("severity", ""), "n_types": r.get("n_types", ""),
                        "true_blur": r["blur"], "true_lowlight": r["lowlight"], "true_shadow": r["shadow"],
                        "p_blur": f"{probs['blur']:.4f}", "p_lowlight": f"{probs['lowlight']:.4f}",
                        "p_shadow": f"{probs['shadow']:.4f}", "a3_tasks": "+".join(tasks),
                        "t_cls": f"{t_cls:.3f}", **{f"t_{t}": f"{times[t]:.3f}" for t in ORDER},
                        "t_a2": f"{sum(times.values()):.3f}", "t_a3": f"{t_cls + t_a3:.3f}"})
            f.flush()
            el = time.time() - t_start
            print(f"  {i}/{len(todo)} {stem} A3={'+'.join(tasks) or '-'}  "
                  f"geçen {el / 60:.1f} dk, kalan ~{el / i * (len(todo) - i) / 60:.0f} dk", flush=True)
    print("bitti:", out)


if __name__ == "__main__":
    main()
