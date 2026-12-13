"""SROIE bölmesi ve sabit bozuk doğrulama/test kopyaları (Bölüm 2.3.1).

Kullanım:
  python make_dataset.py --sroie_train data/SROIE/train/img --sroie_test data/SROIE/test/img --out data/restolayout

SROIE train (626) -> 526 eğitim + 100 doğrulama; SROIE test (347) -> test.
Bozulma, bölmeden SONRA üretilir. Doğrulama/test için her fişe tek bir bozuk kopya
(rastgele şiddet ve 1-3 bozulma türü) bir kez üretilir, seed sabittir.
"""
import argparse, json, random
from pathlib import Path
import cv2
import numpy as np
from degrade import degrade, TYPES, SEVERITIES


def list_imgs(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def build(files, out_dir, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = {}
    for p in files:
        img = cv2.imread(str(p))
        n = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        types = [str(t) for t in rng.choice(TYPES, size=n, replace=False)]
        sev = str(rng.choice(SEVERITIES))
        bad, label = degrade(img, types, sev, rng)
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), bad)
        meta[p.stem] = {"types": types, "severity": sev, "label": label.tolist(), "clean": str(p)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sroie_train", required=True)
    ap.add_argument("--sroie_test", required=True)
    ap.add_argument("--out", default="data/restolayout")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    train_all = list_imgs(a.sroie_train)
    random.Random(a.seed).shuffle(train_all)
    train, val = train_all[:526], train_all[526:626]
    test = list_imgs(a.sroie_test)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(
        {"train": [str(p) for p in train], "val": [str(p) for p in val], "test": [str(p) for p in test]}, indent=1))
    build(val, out / "val", a.seed + 1)
    build(test, out / "test", a.seed + 2)
    print(f"train={len(train)} val={len(val)} test={len(test)}")
