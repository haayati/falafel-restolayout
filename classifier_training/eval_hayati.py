"""Egitilmis siniflandiriciyi takimin yeni bozuk setinde (manifest.csv) degerlendirir.

Test:  python eval_hayati.py --dir data\\hayati\\A1_test\\A1_test
Val:   python eval_hayati.py --dir data\\hayati\\A1_val\\A1_val --tag val

Esik best.pt icindeki (eski val'de secilmis) degerdir ve DEGISTIRILMEZ.
Eski sonuc dosyalarinin uzerine yazmaz: runs\\classifier_hayati\\<tag>_results.json ve <tag>_predictions.csv
"""
import argparse, csv, json
from collections import Counter
from pathlib import Path
import cv2, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from train_classifier import prep, build_model, predict
from degrade import TYPES  # sira: blur, lowlight, shadow


class ManifestDS(Dataset):
    def __init__(self, d):
        self.d = Path(d)
        with open(self.d / "manifest.csv", newline="", encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))
        missing = [r["file"] for r in self.rows if not (self.d / r["file"]).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} dosya yok, ornek: {missing[:3]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(self.d / r["file"]))
        if img is None:
            raise RuntimeError("okunamadi: " + r["file"])
        y = np.array([int(r[t]) for t in TYPES], np.float32)
        return prep(img), torch.from_numpy(y)


def macro(Y, pred):
    return float(f1_score(Y, pred, average="macro", zero_division=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="manifest.csv ve gorsellerin oldugu klasor")
    ap.add_argument("--ckpt", default="runs/classifier/best.pt")
    ap.add_argument("--out", default="runs/classifier_hayati")
    ap.add_argument("--tag", default="test")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ck = torch.load(a.ckpt, map_location=dev)
    model = build_model().to(dev)
    model.load_state_dict(ck["model"])
    th = ck["threshold"]

    ds = ManifestDS(a.dir)
    P, Y = predict(model, DataLoader(ds, batch_size=a.bs, num_workers=0), dev)
    pred = (P >= th).astype(int)
    Y = Y.astype(int)
    rows = ds.rows

    res = {"dir": str(a.dir), "threshold": th, "n": int(len(Y)), "macro_f1": macro(Y, pred),
           "exact_match": float((pred == Y).all(1).mean()), "per_label": {}}
    for i, t in enumerate(TYPES):
        res["per_label"][t] = {
            "precision": float(precision_score(Y[:, i], pred[:, i], zero_division=0)),
            "recall": float(recall_score(Y[:, i], pred[:, i], zero_division=0)),
            "f1": float(f1_score(Y[:, i], pred[:, i], zero_division=0)),
            "confusion_matrix [[TN,FP],[FN,TP]]": confusion_matrix(Y[:, i], pred[:, i], labels=[0, 1]).tolist()}

    for key in ("severity", "blur_kind", "n_types"):
        vals = np.array([r.get(key, "") for r in rows])
        res["by_" + key] = {}
        for v in sorted(set(vals)):
            m = vals == v
            res["by_" + key][v or "(bos)"] = {"n": int(m.sum()), "macro_f1": macro(Y[m], pred[m])}

    # gozle okunur ozet: bulaniklik turune gore blur recall'i
    for kind in ("motion", "defocus"):
        m = np.array([r.get("blur_kind") == kind for r in rows]) & (Y[:, 0] == 1)
        if m.sum():
            res.setdefault("blur_recall_by_kind", {})[kind] = {"n": int(m.sum()), "recall": float(pred[m, 0].mean())}

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / f"{a.tag}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "severity", "blur_kind"] + [f"true_{t}" for t in TYPES] + [f"p_{t}" for t in TYPES])
        for r, y, p in zip(rows, Y, P):
            w.writerow([r["file"], r.get("severity", ""), r.get("blur_kind", "")] + list(y) + [f"{v:.4f}" for v in p])

    if a.tag == "val":  # esik taramasi: yalniz val'de yapilir, secilen esik test'e AYNEN uygulanir
        print("esik taramasi (val):")
        best_t, best_f = th, -1
        for t in np.arange(0.2, 0.81, 0.05):
            f = macro(Y, (P >= t).astype(int))
            print(f"  esik={t:.2f}  makro F1={f:.4f}")
            if f > best_f:
                best_t, best_f = float(t), f
        print(f"  -> val'de en iyi esik: {best_t:.2f} (F1={best_f:.4f})")

    print(f"n={res['n']}  esik={th:.2f}  MAKRO F1={res['macro_f1']:.4f}  tam eslesme={res['exact_match']:.3f}")
    for t in TYPES:
        p = res["per_label"][t]
        print(f"  {t:9s} P={p['precision']:.3f} R={p['recall']:.3f} F1={p['f1']:.3f}  cm={p['confusion_matrix [[TN,FP],[FN,TP]]']}")
    for key in ("severity", "blur_kind", "n_types"):
        print(" ", key, {k: (v["n"], round(v["macro_f1"], 3)) for k, v in res["by_" + key].items()})
    print("  blur duyarliligi (tura gore):", res.get("blur_recall_by_kind"))
    print("yazildi:", out)
