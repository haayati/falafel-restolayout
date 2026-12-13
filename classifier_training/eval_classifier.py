"""Eğitilmiş sınıflandırıcıyı sabit TEST setinde değerlendirir.

  python eval_classifier.py --data data\\restolayout --ckpt runs\\classifier\\best.pt

Eşik, doğrulama setinde seçilmiş olup (best.pt içinde) test setinde değiştirilmez.
Çıktılar (runs/classifier/ altında): test_results.json, test_predictions.csv
"""
import argparse, json, csv
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from train_classifier import FixedDS, build_model, predict
from degrade import TYPES, SEVERITIES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/restolayout")
    ap.add_argument("--ckpt", default="runs/classifier/best.pt")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(a.ckpt, map_location=dev)
    model = build_model().to(dev)
    model.load_state_dict(ck["model"])
    th = ck["threshold"]

    ds = FixedDS(Path(a.data) / "test")
    P, Y = predict(model, DataLoader(ds, batch_size=a.bs, num_workers=0), dev)
    pred = (P >= th).astype(int)
    Y = Y.astype(int)

    res = {"threshold": th, "n": int(len(Y)),
           "macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
           "per_label": {}, "by_severity": {}, "exact_match": float((pred == Y).all(1).mean())}
    for i, t in enumerate(TYPES):
        res["per_label"][t] = {
            "precision": float(precision_score(Y[:, i], pred[:, i], zero_division=0)),
            "recall": float(recall_score(Y[:, i], pred[:, i], zero_division=0)),
            "f1": float(f1_score(Y[:, i], pred[:, i], zero_division=0)),
            "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(Y[:, i], pred[:, i], labels=[0, 1]).tolist()}
    sev = np.array([ds.meta[k]["severity"] for k in ds.keys])
    for s in SEVERITIES:
        m = sev == s
        if m.sum():
            res["by_severity"][s] = {"n": int(m.sum()),
                                     "macro_f1": float(f1_score(Y[m], pred[m], average="macro", zero_division=0))}

    out = Path(a.ckpt).parent
    (out / "test_results.json").write_text(json.dumps(res, indent=1))
    with open(out / "test_predictions.csv", "w", newline="") as f:  # makale grafikleri / ablation için
        w = csv.writer(f)
        w.writerow(["id", "severity"] + [f"true_{t}" for t in TYPES] + [f"p_{t}" for t in TYPES])
        for k, s, y, p in zip(ds.keys, sev, Y, P):
            w.writerow([k, s] + list(y) + [f"{v:.4f}" for v in p])
    print(json.dumps(res, indent=1))
