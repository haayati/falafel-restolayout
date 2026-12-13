"""A2/A3 restorasyon sürelerinin adil ölçümü (makaledeki süre tablosu için).

  python scripts/time_restoration.py --data data/A1_test --out data/restored_test/sure_sicak.csv

Neden ayrı betik: DocRes tek bir ağdır; yeni bir görüntü boyutundaki ilk çağrı ~2 sn ek maliyet (cuDNN yürütme
planı) getirir. run_restoration.py'de her fişte önce A2 çalıştığı için bu maliyet log.csv'de hep A2'ye yazılır.
Burada her fişte önce ölçülmeyen bir ısınma çağrısı yapılır; A2 (üç görev) ve A3 (sınıflandırıcı + seçilen görevler)
sıfırdan, sırası fişten fişe değişerek ölçülür. Önlem olarak sürecin Windows güç kısıtlaması da kapatılır.
Satırlar dosyaya anında yazılır; yeniden çalıştırınca ölçülmüş fişler atlanır.

Not: 12 GB'lık kartta uzun kenarı >= 1536 px olan görüntülerde DocRes ileri geçişi (>10 GB) sistem belleğine taşar;
bu fişlerin süreleri hesaplamadan çok bellek trafiğini yansıtır (README, "Bilinen sınırlılıklar").
"""
import argparse
import csv
import ctypes
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from restolayout import siniflandirici  # noqa: E402
from restolayout.restore import ORDER, restore, warmup  # noqa: E402


def no_power_throttling():
    """Windows: bu sürecin EcoQoS/güç kısıtlamasını kapat (ProcessPowerThrottling = 4)."""
    if sys.platform != "win32":
        return
    class S(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    s = S(1, 0x1, 0x0)  # EXECUTION_SPEED denetimi açık, durum kapalı = kısıtlama yok
    k = ctypes.windll.kernel32
    k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s))


def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="bozuk görüntüler + manifest.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    no_power_throttling()
    rows = list(csv.DictReader(open(Path(a.data) / "manifest.csv", encoding="utf-8-sig")))
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {r["file"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if not done:
        w.writerow(["file", "h", "w", "severity", "n_types", "a3_tasks", "t_warm", "t_a2", "t_cls", "t_a3_restore", "t_a3"])

    warmup(); siniflandirici._load()
    todo = [r for r in rows if r["file"] not in done]
    t_start = time.time()
    for i, r in enumerate(todo, 1):
        img = cv2.imread(str(Path(a.data) / r["file"]))
        _, t_warm = timed(lambda: restore(img, list(ORDER)))  # boyut ısınması, ölçüme girmez
        tasks, t_cls = timed(lambda: siniflandirici.predict(img, rgb=False))

        def a2():
            return timed(lambda: restore(img, list(ORDER)))[1]

        def a3():
            return timed(lambda: restore(img, tasks))[1] if tasks else 0.0

        if i % 2:
            t_a2 = a2(); t_a3r = a3()
        else:
            t_a3r = a3(); t_a2 = a2()
        w.writerow([r["file"], img.shape[0], img.shape[1], r["severity"], r["n_types"], "+".join(tasks),
                    f"{t_warm:.3f}", f"{t_a2:.3f}", f"{t_cls:.3f}", f"{t_a3r:.3f}", f"{t_cls + t_a3r:.3f}"])
        f.flush()
        el = (time.time() - t_start) / 60
        print(f"  {i}/{len(todo)} {r['file']} A2 {t_a2:.2f} A3 {t_cls + t_a3r:.2f}  geçen {el:.1f} dk", flush=True)
    f.close()
    print("bitti:", out)


if __name__ == "__main__":
    main()
