"""
make_figures.py - RestoLayout makale/rapor grafikleri (Ali Berk'in kismi)

Uretilen grafikler (figures/<dil>/ altina, PNG 300 dpi + PDF):
  fig1_classifier_loss      Siniflandirici egitim/dogrulama kaybi
  fig2_classifier_f1        Dogrulama makro F1 ve secilen esik
  fig3_confusion            Bozulma turu basina karmasiklik matrisleri (test)
  fig4_classifier_scores    Tur basina P/R/F1 ve siddete gore makro F1 (test)
  fig5_ocr_severity         A0 (temiz) / A1 (bozuk) CER, siddete gore
  fig6_ocr_type             A0 / A1 CER, tek bozulma turune gore

Kullanim (.venv acik, C:\\proje\\restolayout icinde):
  python make_figures.py --lang tr --set eski            (kendi ureteci, figures\\)
  python make_figures.py --lang tr --set yeni --res runs\\classifier_hayati\\test_results.json   (takim seti, figures_yeni\\)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

LANG = "tr"


def num(v, d=2):
    s = f"{v:.{d}f}"
    return s.replace(".", ",") if LANG == "tr" else s


def blabel(ax, bars, d=2, size=8):
    ax.bar_label(bars, labels=[num(b.get_height(), d) for b in bars], fontsize=size, padding=1)


def comma_axis(*axes):
    if LANG == "tr":
        for ax in axes:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

# analyze_ocr.py ciktilari (psm 6). Sutunlar: n, A0 corpus CER, A1 corpus CER
OCR_TABLES = {
    # kendi uretecimiz (10 Aralik)
    "eski": {
        "tum": (347, 0.2301, 0.7831),
        "only_blur": (65, 0.2079, 0.5393),
        "only_lowlight": (54, 0.1962, 2.0855),
        "only_shadow": (53, 0.2403, 0.3253),
        "severity=light": (105, 0.2248, 0.3072),
        "severity=medium": (116, 0.2365, 0.4778),
        "severity=heavy": (126, 0.2285, 1.4752),
    },
    # takimin ortak uretecinin A1_test seti (12 Aralik)
    "yeni": {
        "tum": (347, 0.2301, 1.0118),
        "only_blur": (50, 0.2382, 0.4900),
        "only_lowlight": (50, 0.2461, 1.9319),
        "only_shadow": (50, 0.2289, 0.3279),
        "severity=light": (116, 0.2315, 0.3598),
        "severity=medium": (116, 0.2340, 0.8948),
        "severity=heavy": (115, 0.2248, 1.7968),
    },
}

T = {
    "tr": {
        "epoch": "Epoch", "loss": "Kayıp (BCE)", "train": "Eğitim", "val": "Doğrulama",
        "macro_f1": "Makro F1", "thr": "Seçilen eşik", "target": "Hedef (0,90)",
        "best": "En iyi", "pred": "Tahmin", "true": "Gerçek",
        "absent": "Yok", "present": "Var",
        "labels": {"blur": "Bulanıklık", "lowlight": "Düşük ışık", "shadow": "Gölge"},
        "prec": "Kesinlik", "rec": "Duyarlılık", "f1": "F1",
        "sev": {"light": "Hafif", "medium": "Orta", "heavy": "Ağır"},
        "by_label": "Bozulma türüne göre (test)", "by_sev": "Şiddete göre (test)",
        "cer": "CER (corpus)", "a0": "A0 temiz", "a1": "A1 bozuk",
        "severity": "Bozulma şiddeti", "type": "Bozulma türü (tek bozulmalı fişler)",
        "all": "Tümü",
    },
    "en": {
        "epoch": "Epoch", "loss": "Loss (BCE)", "train": "Train", "val": "Validation",
        "macro_f1": "Macro F1", "thr": "Selected threshold", "target": "Target (0.90)",
        "best": "Best", "pred": "Predicted", "true": "True",
        "absent": "Absent", "present": "Present",
        "labels": {"blur": "Blur", "lowlight": "Low light", "shadow": "Shadow"},
        "prec": "Precision", "rec": "Recall", "f1": "F1",
        "sev": {"light": "Light", "medium": "Medium", "heavy": "Heavy"},
        "by_label": "Per degradation type (test)", "by_sev": "Per severity (test)",
        "cer": "CER (corpus)", "a0": "A0 clean", "a1": "A1 degraded",
        "severity": "Degradation severity", "type": "Degradation type (single-degradation receipts)",
        "all": "All",
    },
}

C0, C1, C2 = "#2F6DB5", "#D9822B", "#5A9E5A"
GRID = "#DDDDDD"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    })


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("yazildi:", os.path.join(out, name + ".png"))


def load_history(path):
    h = json.load(open(path, encoding="utf-8"))
    if isinstance(h, dict):
        if "history" in h:
            h = h["history"]
        elif "epoch" in h and isinstance(h["epoch"], list):  # sozluk-liste bicimi
            h = [dict(zip(h.keys(), v)) for v in zip(*h.values())]
    return sorted(h, key=lambda r: r["epoch"])


def load_ocr(which):
    print("OCR tablosu:", which)
    return OCR_TABLES[which]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="tr", choices=["tr", "en"])
    ap.add_argument("--clf", default=os.path.join("runs", "classifier"))
    ap.add_argument("--set", default="yeni", choices=["eski", "yeni"],
                    help="OCR tablosu: eski=kendi ureteci, yeni=takim ureteci (A1_test)")
    ap.add_argument("--res", default=None, help="siniflandirici test_results.json (varsayilan: --clf altindaki)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = "figures" if a.set == "eski" else "figures_yeni"
    global LANG
    LANG = a.lang
    t = T[a.lang]
    out = os.path.join(a.out, a.lang)
    os.makedirs(out, exist_ok=True)
    style()

    hist = load_history(os.path.join(a.clf, "history.json"))
    res = json.load(open(a.res or os.path.join(a.clf, "test_results.json"), encoding="utf-8"))
    ep = [r["epoch"] for r in hist]

    # fig1 kayip
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(ep, [r["train_loss"] for r in hist], color=C0, marker="o", ms=3, label=t["train"])
    ax.plot(ep, [r["val_loss"] for r in hist], color=C1, marker="s", ms=3, label=t["val"])
    ax.set_xlabel(t["epoch"]); ax.set_ylabel(t["loss"]); ax.legend(); comma_axis(ax)
    save(fig, out, "fig1_classifier_loss")

    # fig2 makro F1 + esik
    f1 = [r["val_macro_f1"] for r in hist]
    b = int(np.argmax(f1))
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.plot(ep, f1, color=C0, marker="o", ms=3, label=t["val"] + " " + t["macro_f1"])
    ax.axhline(0.90, color="#888888", ls="--", lw=1, label=t["target"])
    ax.scatter([ep[b]], [f1[b]], s=60, color=C1, zorder=5,
               label=f"{t['best']}: {num(f1[b], 3)} (epoch {ep[b]})")
    ax2 = ax.twinx()
    ax2.step(ep, [r["threshold"] for r in hist], where="mid", color=C2, lw=1, alpha=0.7)
    ax2.set_ylabel(t["thr"], color=C2); ax2.set_ylim(0, 1); ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel(t["epoch"]); ax.set_ylabel(t["macro_f1"]); ax.set_ylim(0.75, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    comma_axis(ax, ax2)
    save(fig, out, "fig2_classifier_f1")

    # fig3 karmasiklik matrisleri
    labels = ["blur", "lowlight", "shadow"]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    for ax, lb in zip(axes, labels):
        pl = res["per_label"][lb]
        cm = np.array(next(v for k, v in pl.items() if k.startswith("confusion")))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.sum() * 0.4 else "black")
        ax.set_xticks([0, 1], [t["absent"], t["present"]])
        ax.set_yticks([0, 1], [t["absent"], t["present"]])
        ax.set_xlabel(t["pred"]); ax.grid(False)
        ax.set_title(f"{t['labels'][lb]} (F1 {num(pl['f1'], 3)})", fontsize=10)
    axes[0].set_ylabel(t["true"])
    save(fig, out, "fig3_confusion")

    # fig4 P/R/F1 ve siddet
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    x = np.arange(3); w = 0.26
    for k, (key, col) in enumerate([("precision", C0), ("recall", C1), ("f1", C2)]):
        v = [res["per_label"][lb][key] for lb in labels]
        bars = ax.bar(x + (k - 1) * w, v, w, color=col, label=t[{"precision": "prec", "recall": "rec", "f1": "f1"}[key]])
        blabel(ax, bars, 2, 7)
    ax.set_xticks(x, [t["labels"][lb] for lb in labels]); ax.set_ylim(0.8, 1.03)
    ax.set_title(t["by_label"], fontsize=10); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    sv = ["light", "medium", "heavy"]
    alt = {"light": "hafif", "medium": "orta", "heavy": "agir"}
    v = [res["by_severity"].get(s, res["by_severity"].get(alt[s]))["macro_f1"] for s in sv]
    bars = bx.bar([t["sev"][s] for s in sv], v, color=[ "#9DBBE0", "#5F93CF", C0])
    blabel(bx, bars, 3)
    comma_axis(ax, bx)
    bx.set_ylim(0.8, 1.02); bx.set_ylabel(t["macro_f1"]); bx.set_title(t["by_sev"], fontsize=10)
    save(fig, out, "fig4_classifier_scores")

    # fig5/fig6 OCR
    ocr = load_ocr(a.set)

    def pair_bar(groups, names, xlabel, name):
        fig, ax = plt.subplots(figsize=(5.8, 3.4))
        x = np.arange(len(groups)); w = 0.36
        a0 = [ocr[g][1] for g in groups]; a1 = [ocr[g][2] for g in groups]
        b0 = ax.bar(x - w / 2, a0, w, color=C0, label=t["a0"])
        b1 = ax.bar(x + w / 2, a1, w, color=C1, label=t["a1"])
        blabel(ax, b0); blabel(ax, b1); comma_axis(ax)
        ax.set_xticks(x, [f"{nm}\n(n={ocr[g][0]})" for g, nm in zip(groups, names)])
        ax.set_ylabel(t["cer"]); ax.set_xlabel(xlabel); ax.legend()
        ax.set_ylim(0, max(a1) * 1.15)
        save(fig, out, name)

    pair_bar(["severity=light", "severity=medium", "severity=heavy", "tum"],
             [t["sev"]["light"], t["sev"]["medium"], t["sev"]["heavy"], t["all"]],
             t["severity"], "fig5_ocr_severity")
    pair_bar(["only_shadow", "only_blur", "only_lowlight"],
             [t["labels"]["shadow"], t["labels"]["blur"], t["labels"]["lowlight"]],
             t["type"], "fig6_ocr_type")


if __name__ == "__main__":
    main()
