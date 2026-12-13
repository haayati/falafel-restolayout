"""Bir klasördeki temiz fişlerden bozuk kopyalar + etiket dosyası (manifest.csv) üretir.

Üç kip:
  eval    Doğrulama/test seti (A1). Her fişin TEK bozuk kopyası, dosya adı aynı kalır.
          7 bozulma kombinasyonu (boş olmayan alt kümeler) ve 3 şiddet seviyesi fişlere
          dengeli dağıtılır. Bütün yöntemler (A1-A4) bu sabit görüntülerle karşılaştırılır.
  single  DocRes ince ayarı. Her fiş ve her bozulma türü için tek bozulmalı kopya
          (--copies adet); temiz karşılığı kaynak dosyadır.
  multi   Sınıflandırıcı eğitimi. Her fiş için --copies adet kopya; 0-3 bozulma
          (8 kombinasyon, "hiç bozulma yok" dahil) dengeli dağıtılır.

Aynı fişin kopyaları aynı bölmede kalsın diye bölme (train/val/test) klasör düzeyinde yapılır:
her bölme için betik ayrı çalıştırılır.

Örnekler:
  python scripts/make_degraded.py --src data/A0_val   --dst data/A1_val   --mode eval
  python scripts/make_degraded.py --src data/A0_test  --dst data/A1_test  --mode eval
  python scripts/make_degraded.py --src data/A0_train --dst data/deg_train_single --mode single
  python scripts/make_degraded.py --src data/A0_train --dst data/deg_train_multi  --mode multi --copies 3
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from restolayout.degrade import (SEVERITIES, TYPES, degrade, estimate_char_height,  # noqa: E402
                                 params_json, seed_from)
from restolayout.imio import imread_rgb, imwrite_rgb  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
NONEMPTY = [c for r in range(1, 4) for c in itertools.combinations(TYPES, r)]   # 7 kombinasyon
ALL = [()] + NONEMPTY                                                            # 8 kombinasyon
FIELDS = ["file", "source", "mode", "blur", "lowlight", "shadow", "n_types", "severity",
          "blur_kind", "char_h", "seed", "params"]


def balanced(items, n, rng):
    """`items` listesini n uzunluğa dengeli biçimde (tekrar ederek) yayıp karıştırır."""
    reps = int(np.ceil(n / len(items)))
    seq = (list(items) * reps)[:n]
    order = rng.permutation(n)
    return [seq[i] for i in order]


def plan_jobs(files, mode, copies, seed):
    """Her çıktı görüntüsü için (kaynak, çıktı adı, türler, şiddet, tohum) planı."""
    rng = np.random.default_rng(seed)
    jobs = []
    if mode == "eval":
        combos = balanced(NONEMPTY, len(files), rng)
        sevs = balanced(SEVERITIES, len(files), rng)
        for f, c, s in zip(files, combos, sevs):
            jobs.append((f, f, c, s, seed_from(seed, mode, f)))
    elif mode == "single":
        for t in TYPES:
            n = len(files) * copies
            sevs = balanced(SEVERITIES, n, rng)
            i = 0
            for f in files:
                stem, ext = os.path.splitext(f)
                for k in range(copies):
                    s = sevs[i]; i += 1
                    out = f"{stem}__{t}_{s}_{k}{ext}"
                    jobs.append((f, out, (t,), s, seed_from(seed, mode, f, t, k)))
    elif mode == "multi":
        n = len(files) * copies
        combos = balanced(ALL, n, rng)
        sevs = balanced(SEVERITIES, n, rng)
        i = 0
        for f in files:
            stem, ext = os.path.splitext(f)
            for k in range(copies):
                c, s = combos[i], sevs[i]; i += 1
                jobs.append((f, f"{stem}__m{k}{ext}", c, s if c else "", seed_from(seed, mode, f, k)))
    else:
        raise ValueError(mode)
    return jobs


def run_one(args):
    src_dir, dst_dir, src, out, combo, sev, sd, mode = args
    img = imread_rgb(os.path.join(src_dir, src))
    hc = estimate_char_height(img) if "blur" in combo else None
    res = degrade(img, combo, sev or None, seed=sd, char_height=hc)
    imwrite_rgb(os.path.join(dst_dir, out), res.image)
    lab = res.labels
    return {
        "file": out, "source": src, "mode": mode,
        "blur": lab["blur"], "lowlight": lab["lowlight"], "shadow": lab["shadow"],
        "n_types": len(res.types), "severity": res.severity or "",
        "blur_kind": res.params.get("blur", {}).get("kind", ""),
        "char_h": round(hc, 2) if hc else "", "seed": sd, "params": params_json(res),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="temiz görüntü klasörü")
    ap.add_argument("--dst", required=True, help="çıktı klasörü (yoksa oluşturulur)")
    ap.add_argument("--mode", choices=["eval", "single", "multi"], default="eval")
    ap.add_argument("--copies", type=int, default=None, help="single: 1, multi: 3 (varsayılan)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    copies = a.copies or (3 if a.mode == "multi" else 1)

    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith(EXTS))
    if not files:
        sys.exit(f"görüntü bulunamadı: {a.src}")
    os.makedirs(a.dst, exist_ok=True)

    # aynı içerikli dosya uyarısı (SROIE'de birkaç kopya fiş var)
    hashes = {}
    for f in files:
        with open(os.path.join(a.src, f), "rb") as fh:
            hashes.setdefault(hashlib.md5(fh.read()).hexdigest(), []).append(f)
    dups = [v for v in hashes.values() if len(v) > 1]
    for d in dups:
        print("UYARI: içerikleri birebir aynı dosyalar:", ", ".join(d))

    jobs = plan_jobs(files, a.mode, copies, a.seed)
    print(f"{len(files)} temiz görüntü -> {len(jobs)} bozuk görüntü ({a.mode}), {a.workers} işlemci")
    t0 = time.time()
    tasks = [(a.src, a.dst, src, out, c, s, sd, a.mode) for src, out, c, s, sd in jobs]
    rows = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(run_one, tasks, chunksize=2), 1):
                rows.append(r)
                if i % 50 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f} sn)")
    else:
        for i, t in enumerate(tasks, 1):
            rows.append(run_one(t))
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  ({time.time() - t0:.0f} sn)")

    with open(os.path.join(a.dst, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = {"src": os.path.abspath(a.src), "mode": a.mode, "copies": copies, "seed": a.seed,
            "n_source": len(files), "n_output": len(rows), "duplicates": dups,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(a.dst, "uretim_bilgisi.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    # özet
    from collections import Counter
    print("şiddet:", dict(Counter(r["severity"] or "-" for r in rows)))
    print("tür sayısı:", dict(sorted(Counter(r["n_types"] for r in rows).items())))
    print("tür:", {t: sum(r[t] for r in rows) for t in TYPES})
    print(f"bitti: {a.dst}  ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
