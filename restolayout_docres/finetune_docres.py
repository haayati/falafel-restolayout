"""DocRes'i fiş verisiyle ince ayarlar (öneri 2.3.3, A4).

Her örnek TEK bozulmalı bir bozuk-temiz çifttir; bozulma türüne karşılık gelen görevin
DTSPrompt'u resmî yöntemle hesaplanır, hedef temiz görüntüdür (L1 kaybı, 256x256 yamalar).
Resmî eğitim ayarları (AdamW, wd 5e-4, cosine, AMP) daha düşük öğrenme oranıyla kullanılır.
Doğrulama PSNR'ı iyileşmeyi bırakınca (patience) durur.

8 GB GPU: Restormer eğitimi batch 4'te ~16.6 GB ister. Transformer bloklarına gradient
checkpointing eklenir (ağırlık adları değişmez) -> ~2.8 GB, ~1.2 sn/adım (RTX 4060).
Öneride üst sınır 10 bin adımdı (~3.3 sa); varsayılan 3000 adım (~1 sa), B planındaki gibi.

Çıkarımla tutarlılık: gölge/görünüm görevlerinde ağ, çıkarımda olduğu gibi en fazla
max_pixels (1.2 MP) çözünürlüğü görür; bulanıklık giderme tam çözünürlükte eğitilir.

Takımın kurulumu (Hayati'nin üreteci her adımda yeni bozulma üretir; doğrulama onun
deg_val_single setidir: 100 val fişi x 3 tür, tek bozulma):
  python finetune_docres.py --train data/train --degrader hayati_adapter:degrade \
      --val-clean data/A0_val --val-a1 data/deg_val_single --val-meta data/deg_val_single/manifest.csv \
      --out checkpoints/docres_receipt.pkl
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Dataset

from data_utils import build_val_set, list_images, load_capped
from degradations import SEVERITIES, TYPES, load_degrader
from docres_restore import (DEFAULT_WEIGHTS, DocResRestorer, TYPE_TO_TASK, appearance_prompt,
                            build_model, deblur_prompt, deshadow_prompt, load_state, net_size,
                            tasks_from_types)

# --- gradient checkpointing (sadece eğitimde; state_dict anahtarları aynı kalır)
from torch.utils.checkpoint import checkpoint  # noqa: E402
from models import restormer_arch as _ra  # noqa: E402

_orig_block_forward = _ra.TransformerBlock.forward


def _ckpt_block_forward(self, x):
    if self.training and torch.is_grad_enabled():
        return checkpoint(_orig_block_forward, self, x, use_reentrant=False)
    return _orig_block_forward(self, x)


_ra.TransformerBlock.forward = _ckpt_block_forward

PROMPT = {"deshadowing": deshadow_prompt, "appearance": appearance_prompt, "deblurring": deblur_prompt}


class PairSet(Dataset):
    def __init__(self, paths, degrade_fn, size, max_pixels, epoch_len):
        self.paths, self.degrade_fn = paths, degrade_fn
        self.size, self.max_pixels, self.epoch_len = size, max_pixels, epoch_len

    def __len__(self):
        return self.epoch_len

    def __getitem__(self, i):
        rng = np.random.default_rng((torch.initial_seed() + i * 104729) % 2**32)
        clean = load_capped(self.paths[int(rng.integers(len(self.paths)))])
        dtype = TYPES[int(rng.integers(3))]
        deg = self.degrade_fn(clean, dtype, SEVERITIES[int(rng.integers(3))], rng)
        task = TYPE_TO_TASK[dtype]
        prompt = PROMPT[task](deg)          # resmî loader gibi: tam görüntüde hesapla, sonra kırp
        if task != "deblurring":            # çıkarımdaki çözünürlüğe indir
            h, w = clean.shape[:2]
            th, tw = net_size(h, w, self.max_pixels)
            if (th, tw) != (h, w):
                deg, prompt, clean = (cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA)
                                      for x in (deg, prompt, clean))
        S = self.size
        h, w = clean.shape[:2]
        if h < S or w < S:
            pad = lambda x: cv2.copyMakeBorder(x, 0, max(S - h, 0), 0, max(S - w, 0), cv2.BORDER_REPLICATE)
            deg, prompt, clean = pad(deg), pad(prompt), pad(clean)
            h, w = clean.shape[:2]
        # metin içeren yama tercih edilir (fişlerde geniş boş kenarlar var)
        for _ in range(8):
            y, x = int(rng.integers(h - S + 1)), int(rng.integers(w - S + 1))
            if clean[y:y + S, x:x + S].std() > 20:
                break
        crop = lambda im: im[y:y + S, x:x + S]
        in6 = np.concatenate((crop(deg), crop(prompt)), -1)
        if rng.random() < 0.5:   # yatay çevirme
            in6, gt = in6[:, ::-1], crop(clean)[:, ::-1]
        else:
            gt = crop(clean)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float() / 255.0
        return to_t(in6), to_t(gt)


def evaluate(restorer, val):
    per_type = {t: [] for t in TYPES}
    ssims = []
    for _, deg, clean, ts in val:
        out = restorer.restore(deg, tasks_from_types([t for t, _ in ts]))
        p = peak_signal_noise_ratio(clean, out, data_range=255)
        per_type[ts[0][0] if ts else "blur"].append(p)
        ssims.append(structural_similarity(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY),
                                           cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), data_range=255))
    allp = [v for vs in per_type.values() for v in vs]
    return float(np.mean(allp)), float(np.mean(ssims)), {t: float(np.mean(v)) if v else float("nan")
                                                          for t, v in per_type.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--val-clean", default="data/A0_val")
    ap.add_argument("--val-a1", help="Hayati'nin A1 val klasörü (önerilir)")
    ap.add_argument("--val-meta")
    ap.add_argument("--val-limit", type=int, default=45, help="her değerlendirmede kaç val fişi")
    ap.add_argument("--degrader", help="paket.modul:fonksiyon (Hayati'nin kodu)")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--out", default="checkpoints/docres_receipt.pkl")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4, help="iyileşmeyen değerlendirme sayısı")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5, help="resmî 2e-4'ün 1/10'u")
    ap.add_argument("--max-pixels", type=int, default=1_200_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    degrade_fn = load_degrader(a.degrader)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    print("Doğrulama seti hazırlanıyor...")
    val = build_val_set(a.val_clean, degrade_fn, seed=a.seed, multi=False,
                        a1_dir=a.val_a1, meta=a.val_meta)
    if a.val_limit and a.val_limit < len(val):   # tür/şiddet dengesini koruyarak seyrelt
        idx = np.linspace(0, len(val) - 1, a.val_limit).round().astype(int)
        val = [val[i] for i in idx]
    print(f"  {len(val)} görüntü, kaynak: {'A1 (Hayati)' if a.val_a1 else 'yer tutucu bozulma'}")

    model = build_model()
    model.load_state_dict(load_state(a.weights, "cpu"))
    model.to(device).train()
    restorer = DocResRestorer(a.weights, max_pixels=a.max_pixels)   # değerlendirme için (fp16 kopya)

    dl = DataLoader(PairSet(list_images(a.train), degrade_fn, a.size, a.max_pixels, a.steps * a.batch),
                    batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True,
                    drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 20)
    scaler = torch.amp.GradScaler()
    l1 = nn.L1Loss()

    log_path = os.path.splitext(a.out)[0] + "_log.csv"
    log = open(log_path, "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "train_l1", "val_psnr", "val_ssim", *[f"psnr_{t}" for t in TYPES], "lr", "sec"])

    def do_eval(step, train_l1):
        torch.cuda.empty_cache()
        restorer.model.load_state_dict(model.state_dict())   # fp16'ya kopyalanır
        p, s, per = evaluate(restorer, val)
        torch.cuda.empty_cache()
        w.writerow([step, round(train_l1, 5), round(p, 4), round(s, 5),
                    *[round(per[t], 3) for t in TYPES], opt.param_groups[0]["lr"], round(time.time() - t0)])
        log.flush()
        print(f"step {step:5d}  L1 {train_l1:.4f}  val PSNR {p:.3f}  SSIM {s:.4f}  "
              + "  ".join(f"{t}:{per[t]:.2f}" for t in TYPES), flush=True)
        return p

    t0 = time.time()
    base = do_eval(0, float("nan"))
    best, bad, run_l1, n = base, 0, 0.0, 0
    torch.save({"model_state": model.state_dict(), "step": 0, "val_psnr": base}, a.out)
    for step, (x, y) in enumerate(itertools.islice(dl, a.steps), start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = l1(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_l1, n = run_l1 + loss.item(), n + 1
        if step % 100 == 0 and step % a.eval_every:
            print(f"  step {step:5d}  L1 {run_l1 / n:.4f}  {time.time() - t0:.0f}s", flush=True)
        if step % a.eval_every == 0:
            model.eval()
            p = do_eval(step, run_l1 / n)
            model.train()
            run_l1, n = 0.0, 0
            if p > best + 0.01:
                best, bad = p, 0
                torch.save({"model_state": model.state_dict(), "step": step, "val_psnr": p,
                            "base_val_psnr": base, "degrader": a.degrader or "yer_tutucu"}, a.out)
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"Doğrulama PSNR {a.patience} değerlendirmedir iyileşmiyor, durduruldu.")
                    break
    log.close()
    print(f"\nHazır DocRes val PSNR {base:.3f} -> en iyi {best:.3f} (+{best - base:.3f} dB)\n"
          f"Ağırlıklar: {a.out}\nLog: {log_path}")


if __name__ == "__main__":
    main()
