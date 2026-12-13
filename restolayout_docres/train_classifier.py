"""Bozulma türü sınıflandırıcısını eğitir (Hedef 3: makro F1 >= 0.90).

Eğitim: 526 train fişi; her örnekte rastgele 0-3 bozulma, rastgele şiddet (anında üretilir).
Doğrulama: Hayati'nin A1 val görüntüleri (--val-a1/--val-meta) ya da temiz val fişlerinin
sabit tohumla bozulmuş kopyaları. Eşik, doğrulamada makro F1'i en yüksek yapan değerdir
(öneri 2.3.2) ve checkpoint'e yazılır.

  python train_classifier.py --train data/train --val-clean data/A0_val \
      --val-a1 data/A1_val --val-meta data/A1_val/meta.csv --out checkpoints/classifier.pt
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from classifier import LABELS, build_classifier, preprocess
from data_utils import build_val_set, list_images, load_capped, sample_types
from degradations import apply_many, load_degrader


def labels_of(types_sev):
    present = {t for t, _ in types_sev}
    return np.array([float(l in present) for l in LABELS], np.float32)


class TrainSet(Dataset):
    def __init__(self, paths, degrade_fn, repeats):
        self.paths, self.degrade_fn, self.repeats = paths, degrade_fn, repeats

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, i):
        rng = np.random.default_rng((torch.initial_seed() + i * 7919) % 2**32)
        img = load_capped(self.paths[i % len(self.paths)])
        ts = sample_types(rng)
        img = apply_many(img, ts, self.degrade_fn, rng)
        return preprocess(img), torch.from_numpy(labels_of(ts))


@torch.no_grad()
def predict(model, xs, device, bs=16):
    model.eval()
    out = []
    for i in range(0, len(xs), bs):
        x = torch.stack(xs[i:i + bs]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(model(x)).float().cpu())
    return torch.cat(out).numpy()


def best_threshold(y, p):
    best = (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.05):
        f = f1_score(y, p >= t, average="macro", zero_division=0)
        if f > best[1]:
            best = (float(round(t, 2)), float(f))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--val-clean", default="data/A0_val")
    ap.add_argument("--val-a1", help="Hayati'nin A1 val klasörü (önerilir)")
    ap.add_argument("--val-meta")
    ap.add_argument("--degrader", help="paket.modul:fonksiyon (Hayati'nin kodu)")
    ap.add_argument("--out", default="checkpoints/classifier.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=4, help="epoch başına her fişin kaç bozuk kopyası")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    degrade_fn = load_degrader(a.degrader)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    print("Doğrulama seti hazırlanıyor...")
    val = build_val_set(a.val_clean, degrade_fn, seed=a.seed, multi=a.val_a1 is None,
                        a1_dir=a.val_a1, meta=a.val_meta)
    val_x = [preprocess(v[1]) for v in val]
    val_y = np.stack([labels_of(v[3]) for v in val])
    print(f"  {len(val)} görüntü, etiket dağılımı {dict(zip(LABELS, val_y.sum(0).astype(int)))}"
          f", kaynak: {'A1 (Hayati)' if a.val_a1 else 'yer tutucu bozulma'}")

    dl = DataLoader(TrainSet(list_images(a.train), degrade_fn, a.repeats), batch_size=a.batch,
                    shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)
    model = build_classifier(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()

    log_path = os.path.splitext(a.out)[0] + "_log.csv"
    log = open(log_path, "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoch", "train_loss", "val_macro_f1", "threshold", *[f"f1_{l}" for l in LABELS], "sec"])
    best_f1 = -1
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, n = tot + loss.item() * len(x), n + len(x)
        p = predict(model, val_x, device)
        thr, f1 = best_threshold(val_y, p)
        per = f1_score(val_y, p >= thr, average=None, zero_division=0)
        dt = time.time() - t0
        print(f"epoch {ep:2d}  loss {tot / n:.4f}  val makro F1 {f1:.4f} (eşik {thr})  "
              + "  ".join(f"{l}:{v:.3f}" for l, v in zip(LABELS, per)) + f"  {dt:.0f}s")
        w.writerow([ep, round(tot / n, 5), round(f1, 5), thr, *[round(float(v), 5) for v in per], round(dt)])
        log.flush()
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "threshold": thr, "val_macro_f1": f1,
                        "epoch": ep, "labels": LABELS, "degrader": a.degrader or "yer_tutucu",
                        "val_source": "A1" if a.val_a1 else "yer_tutucu"}, a.out)
    log.close()
    print(f"\nEn iyi val makro F1 {best_f1:.4f} -> {a.out}   (hedef >= 0.90)\nLog: {log_path}")


if __name__ == "__main__":
    main()
