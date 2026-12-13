"""Bozulma türü sınıflandırıcısı: MobileNetV3-Small, çok etiketli (Bölüm 2.3.2).

Eğitim: eğitim fişleri (526) üzerinde her epoch yeni rastgele bozulma (0-3 tür).
Doğrulama: make_dataset.py'nin ürettiği sabit val kopyaları.
Eşik: doğrulamada makro F1'i en yükselten eşik seçilir (bozulma başına değil, tek ortak eşik).

  python train_classifier.py --data data/restolayout --epochs 25
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import f1_score
from degrade import random_degrade, TYPES

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
W, H = 320, 512  # fiş uzun ve dar; tamamı küçültülür


def prep(bgr):
    x = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class TrainDS(Dataset):
    def __init__(self, files, seed):
        self.files, self.seed = files, seed
        self.epoch = 0

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = cv2.imread(self.files[i])
        bad, label, _, _ = random_degrade(img, rng)
        return prep(bad), torch.from_numpy(label)


class FixedDS(Dataset):
    def __init__(self, d):
        d = Path(d)
        self.meta = json.loads((d / "meta.json").read_text())
        self.d, self.keys = d, sorted(self.meta)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        img = cv2.imread(str(self.d / f"{k}.png"))
        return prep(img), torch.tensor(self.meta[k]["label"], dtype=torch.float32)


def build_model():
    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(TYPES))
    return m


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    P, Y = [], []
    for x, y in dl:
        P.append(torch.sigmoid(model(x.to(dev))).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def best_threshold(P, Y):
    ths = np.arange(0.2, 0.81, 0.05)
    scores = [f1_score(Y, (P >= t).astype(int), average="macro", zero_division=0) for t in ths]
    return float(ths[int(np.argmax(scores))]), float(max(scores))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/restolayout")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/classifier")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    splits = json.loads((Path(a.data) / "splits.json").read_text())
    tr = TrainDS(splits["train"], a.seed)
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True)
    vl = DataLoader(FixedDS(Path(a.data) / "val"), batch_size=32, num_workers=4)

    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.BCEWithLogitsLoss()
    hist, best = [], -1
    for ep in range(a.epochs):
        tr.epoch = ep
        model.train(); tot = n = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            loss = lossf(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x); n += len(x)
        sched.step()
        P, Y = predict(model, vl, dev)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(P), torch.tensor(Y)))
        th, f1 = best_threshold(P, Y)
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vloss, "val_macro_f1": f1, "threshold": th})
        print(hist[-1])
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "threshold": th}, out / "best.pt")
    (out / "history.json").write_text(json.dumps(hist, indent=1))  # makale grafikleri için
    print("best val macro-F1:", best)
