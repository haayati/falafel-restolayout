"""Makaledeki grafikleri deney çıktılarından üretir (Türkçe ve İngilizce, PDF).

  python scripts/make_paper_figures.py --root data --out paper

Okur (--root altında): A1_test/manifest.csv, restored_test/{restoration_metrics.csv, log.csv, sure_sicak.csv},
ocr_test_300dpi/{A0..A3}/*.json + cer_per_image_all.csv, sroie_gt/{test_box, test_fields.json},
kie_test/layoutlm/pred_A*.json; ayrıca models/layoutlm/history.json ve sınıflandırıcı eğitim geçmişi.
Renkler koşula sabittir: A0 gri (referans), A1 turkuaz, A2 mavi, A3 turuncu.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from restolayout.metrics import field_f1  # noqa: E402
from run_ocr import norm, read_gt  # noqa: E402

COL = {"A0": "#8c8c8c", "A1": "#00b894", "A2": "#257de0", "A3": "#f47230", "A4": "#8f1d6b"}  # A4: validate_palette tüm çiftler PASS
SEQ3 = ["#84b9f3", "#2370cd", "#0e3d7e"]  # hafif / orta / ağır (tek ton, açıktan koyuya)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FIELDS = ("company", "date", "address", "total")
COND = ("A0", "A1", "A2", "A3", "A4")

T = {
    "tr": {
        "cond": {"A0": "A0 temiz", "A1": "A1 bozuk", "A2": "A2 sabit 3 görev", "A3": "A3 RestoLayout", "A4": "A4 ince ayarlı DocRes"},
        "sev": {"hafif": "Hafif", "orta": "Orta", "agir": "Ağır"},
        "combo": {"b": "Bulanıklık", "l": "Düşük\nışık", "s": "Gölge", "bl": "Bulanıklık\n+ ışık", "bs": "Bulanıklık\n+ gölge",
                  "ls": "Işık\n+ gölge", "bls": "Üçü\nbirden"},
        "count": "Fiş sayısı", "epoch": "Epoch", "loss": "Kayıp", "train": "Eğitim", "val": "Doğrulama",
        "macro_f1": "Doğrulama makro F1", "micro_f1": "Doğrulama alan F1",
        "true": "Gerçek", "pred": "Tahmin", "yes": "var", "no": "yok",
        "types": {"blur": "Bulanıklık", "lowlight": "Düşük ışık", "shadow": "Gölge"},
        "psnr": "PSNR (dB)", "cer": "CER (düşük iyi)", "f1": "Alan F1 (yüksek iyi)", "ssim": "SSIM",
        "groups": {"b": "Bulanıklık", "l": "Düşük\nışık", "s": "Gölge", "2": "İki\ntür", "3": "Üç\ntür"},
        "severity": "Bozulma şiddeti", "time": "Restorasyon süresi (sn/fiş, ortanca)",
        "size": {"small": "< 1536 px", "mid": "≥ 1536 px, ≤ 4 MP", "big": "> 10 MP tarama"},
        "fields": {"company": "Firma", "date": "Tarih", "address": "Adres", "total": "Toplam"},
        "na": "yok",
        "step": "Eğitim adımı", "l1": "Eğitim L1 kaybı", "val_psnr": "Doğrulama PSNR (dB)", "all": "Tümü",
    },
    "en": {
        "cond": {"A0": "A0 clean", "A1": "A1 degraded", "A2": "A2 fixed 3 tasks", "A3": "A3 RestoLayout", "A4": "A4 fine-tuned DocRes"},
        "sev": {"hafif": "Mild", "orta": "Moderate", "agir": "Severe"},
        "combo": {"b": "Blur", "l": "Low\nlight", "s": "Shadow", "bl": "Blur\n+ light", "bs": "Blur\n+ shadow",
                  "ls": "Light\n+ shadow", "bls": "All\nthree"},
        "count": "Number of receipts", "epoch": "Epoch", "loss": "Loss", "train": "Training", "val": "Validation",
        "macro_f1": "Validation macro F1", "micro_f1": "Validation field F1",
        "true": "True", "pred": "Predicted", "yes": "yes", "no": "no",
        "types": {"blur": "Blur", "lowlight": "Low light", "shadow": "Shadow"},
        "psnr": "PSNR (dB)", "cer": "CER (lower is better)", "f1": "Field F1 (higher is better)", "ssim": "SSIM",
        "groups": {"b": "Blur", "l": "Low\nlight", "s": "Shadow", "2": "Two\ntypes", "3": "Three\ntypes"},
        "severity": "Degradation severity", "time": "Restoration time (s/receipt, median)",
        "size": {"small": "< 1536 px", "mid": "≥ 1536 px, ≤ 4 MP", "big": "> 10 MP scan"},
        "fields": {"company": "Company", "date": "Date", "address": "Address", "total": "Total"},
        "na": "n/a",
        "step": "Training step", "l1": "Training L1 loss", "val_psnr": "Validation PSNR (dB)", "all": "All",
    },
}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panels(axes):
    """Çok panelli grafiklerde (a), (b), (c) harfleri (metinde atıf için)."""
    for i, ax in enumerate(axes):
        ax.text(-0.02, 1.02, f"({chr(97 + i)})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, fontweight="bold", color=INK)


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def bar_labels(ax, bars, fmt, dy=0.0):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2 + dy), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK)


# ------------------------------------------------------------------ veri
def load(root: Path):
    man = pd.read_csv(root / "A1_test/manifest.csv")
    man["stem"] = man.file.str.replace(r"\.\w+$", "", regex=True)
    man["combo"] = man.apply(lambda r: "".join(k for k, c in (("b", "blur"), ("l", "lowlight"), ("s", "shadow"))
                                               if r[c] == 1), axis=1)
    wh = {}
    for p in (root / "ocr_test_300dpi/A1").glob("*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        wh[p.stem] = (j["width"], j["height"])
    man["long"] = man.stem.map(lambda s: max(wh[s]))
    man["mp"] = man.stem.map(lambda s: wh[s][0] * wh[s][1] / 1e6)
    man["size"] = np.select([man.long < 1536, man.mp <= 4], ["small", "mid"], "big")

    cer = pd.read_csv(root / "ocr_test_300dpi/cer_per_image_all.csv")
    cer["stem"] = cer.file.str.replace(r"\.\w+$", "", regex=True)
    reflen = {s: len(norm(read_gt(root / "sroie_gt/test_box" / f"{s}.txt"))) for s in man.stem}
    cer["len"] = cer.stem.map(reflen)
    for c in COND:
        cer[f"{c}_e"] = cer[f"{c}_cer"] * cer["len"]

    gt = json.loads((root / "sroie_gt/test_fields.json").read_text(encoding="utf-8"))
    pred = {c: json.loads((root / f"kie_test/layoutlm/pred_{c}.json").read_text(encoding="utf-8")) for c in COND}
    psnr = pd.read_csv(root / "restored_test/restoration_metrics.csv")
    psnr["stem"] = psnr.file.str.replace(r"\.\w+$", "", regex=True)
    return man, cer, gt, pred, psnr


def corpus_cer(cer, stems, c):
    s = cer[cer.stem.isin(stems)]
    return s[f"{c}_e"].sum() / s["len"].sum()


def f1_of(gt, pred, stems, c, fields=FIELDS):
    return field_f1([gt[s] for s in stems], [pred[c][s] for s in stems], fields)


# ------------------------------------------------------------------ grafikler
def fig_dataset(man, t, out):
    order = ["b", "l", "s", "bl", "bs", "ls", "bls"]
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for sev, col in zip(("hafif", "orta", "agir"), SEQ3):
        v = np.array([((man.combo == o) & (man.severity == sev)).sum() for o in order])
        ax.bar(x, v, 0.62, bottom=bottom, color=col, edgecolor="white", linewidth=1.0, label=t["sev"][sev])
        bottom += v
    for xi, tot in zip(x, bottom):
        ax.annotate(str(int(tot)), (xi, tot), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, [t["combo"][o] for o in order])
    ax.set_ylabel(t["count"]); ax.set_ylim(0, 60)
    ax.legend(ncols=3, loc="lower right", bbox_to_anchor=(1, 1.0))
    save(fig, out, "fig_veri_dagilimi")


def fig_classifier_curves(hist, t, out):
    h = pd.DataFrame(hist)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    a.plot(h.epoch, h.train_loss, color=COL["A2"], label=t["train"])
    a.plot(h.epoch, h.val_loss, color=COL["A3"], ls="--", label=t["val"])
    a.set_xlabel(t["epoch"]); a.set_ylabel(t["loss"]); a.legend()
    b.plot(h.epoch, h.val_macro_f1, color=COL["A2"], marker="o", markersize=3)
    best = h.val_macro_f1.idxmax()
    b.annotate(f"{h.val_macro_f1[best]:.3f}".replace(".", "," if t is T["tr"] else "."),
               (h.epoch[best], h.val_macro_f1[best]), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=7)
    b.set_xlabel(t["epoch"]); b.set_ylabel(t["macro_f1"])
    for ax in (a, b):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    panels((a, b)); fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_siniflandirici_egitim")


def fig_confusion(log, th, t, out):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    for ax, k in zip(axes, ("blur", "lowlight", "shadow")):
        tr = log[f"true_{k}"].values == 1
        pr = log[f"p_{k}"].values >= th
        m = np.array([[(~tr & ~pr).sum(), (~tr & pr).sum()], [(tr & ~pr).sum(), (tr & pr).sum()]])
        ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fe", "#0e3d7e"]))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > m.max() * 0.55 else INK)
        ax.set_xticks([0, 1], [t["no"], t["yes"]]); ax.set_yticks([0, 1], [t["no"], t["yes"]])
        ax.set_xlabel(t["pred"]); ax.set_title(t["types"][k]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel(t["true"])
    fig.tight_layout()
    save(fig, out, "fig_karmasiklik")


def fig_layoutlm_curves(hist, t, out):
    h = pd.DataFrame(hist)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    a.plot(h.epoch, h.loss, color=COL["A2"], marker="o", markersize=3)
    a.set_yscale("log"); a.set_xlabel(t["epoch"]); a.set_ylabel(t["loss"] + " (log)")
    b.plot(h.epoch, h.micro_f1, color=COL["A2"], marker="o", markersize=3)
    best = h.micro_f1.idxmax()
    b.annotate(f"{h.micro_f1[best]:.3f}".replace(".", "," if t is T["tr"] else "."), (h.epoch[best], h.micro_f1[best]),
               xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
    b.set_xlabel(t["epoch"]); b.set_ylabel(t["micro_f1"]); b.set_ylim(0.6, 1.0)
    for ax in (a, b):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    panels((a, b)); fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_layoutlm_egitim")


def fig_docres_finetune(log_csv, t, out):
    """İnce ayarlı DocRes (A4) eğitim günlüğü: (a) eğitim L1, (b) doğrulama PSNR (tümü + tür bazında, doğrudan etiketli)."""
    h = pd.read_csv(log_csv)
    tr_ = h.dropna(subset=["train_l1"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    a.plot(tr_.step, tr_.train_l1, color=COL["A2"], marker="o", markersize=3)
    a.set_xlabel(t["step"]); a.set_ylabel(t["l1"])
    f = fmt_num(t, 1)
    b.plot(h.step, h.val_psnr, color=COL["A2"], marker="o", markersize=3, zorder=3)
    b.annotate(t["all"], (h.step.iloc[-1], h.val_psnr.iloc[-1]), xytext=(4, 0), textcoords="offset points",
               va="center", fontsize=7, color=INK)
    for col, key, ls, dy in (("psnr_blur", "blur", "--", 5), ("psnr_low_light", "lowlight", ":", -5),
                             ("psnr_shadow", "shadow", "-.", 0)):
        b.plot(h.step, h[col], color=INK2, ls=ls, lw=1.2)
        b.annotate(t["types"][key], (h.step.iloc[-1], h[col].iloc[-1]), xytext=(4, dy), textcoords="offset points",
                   va="center", fontsize=7, color=INK2)
    b.annotate(f(h.val_psnr.iloc[0]), (0, h.val_psnr.iloc[0]), xytext=(0, 6), textcoords="offset points",
               ha="center", fontsize=7, color=INK)
    b.annotate(f(h.val_psnr.iloc[-1]), (h.step.iloc[-1], h.val_psnr.iloc[-1]), xytext=(0, 6), textcoords="offset points",
               ha="center", fontsize=7, color=INK)
    b.set_xlabel(t["step"]); b.set_ylabel(t["val_psnr"]); b.set_xlim(-60, h.step.max() * 1.33)
    panels((a, b)); fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_docres_ince_ayar")


def fmt_num(t, d):
    return (lambda v: f"{v:.{d}f}".replace(".", ",")) if t is T["tr"] else (lambda v: f"{v:.{d}f}")


def fig_comparison(man, cer, gt, pred, psnr, t, out):
    stems = list(man.stem)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
    vals = {
        "psnr": [np.nan] + [psnr[f"{c}_psnr"].mean() for c in COND[1:]],
        "cer": [corpus_cer(cer, stems, c) for c in COND],
        "f1": [f1_of(gt, pred, stems, c)["micro_f1"] for c in COND],
    }
    for ax, k, d in zip(axes, ("psnr", "cer", "f1"), (1, 3, 3)):
        bars = ax.bar(range(len(COND)), vals[k], 0.72, color=[COL[c] for c in COND], edgecolor="white", linewidth=1.0)
        bar_labels(ax, bars, fmt_num(t, d))
        ax.set_xticks(range(len(COND)), COND); ax.set_ylabel(t[k])
        if k == "psnr":
            ax.annotate(t["na"], (0, 0.4), ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_ylim(0, max(v for v in vals[k] if np.isfinite(v)) * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[c]) for c in COND]
    fig.legend(handles, [t["cond"][c] for c in COND], ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    panels(axes); fig.tight_layout()
    save(fig, out, "fig_karsilastirma")


def group_stems(man):
    g = {k: list(man.stem[(man.n_types == 1) & (man.combo == k)]) for k in ("b", "l", "s")}
    g["2"] = list(man.stem[man.n_types == 2]); g["3"] = list(man.stem[man.n_types == 3])
    return g


def grouped(ax, groups, conds, val, t, fmt=None, ref=None):
    n = len(conds); w = 0.8 / n; x = np.arange(len(groups))
    for i, c in enumerate(conds):
        v = [val(gs, c) for gs in groups.values()]
        ax.bar(x - 0.4 + w * (i + 0.5), v, w, color=COL[c], edgecolor="white", linewidth=0.8, label=t["cond"][c])
    if ref:
        rv = [val(gs, ref) for gs in groups.values()]
        ax.scatter(x, rv, marker="_", s=260, color=COL[ref], linewidths=1.6, zorder=3, label=t["cond"][ref])
    ax.set_xticks(x, [t["groups"][k] for k in groups])


def fig_ablation(man, cer, gt, pred, t, out):
    g = group_stems(man)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    grouped(a, g, ("A1", "A2", "A3", "A4"), lambda s, c: corpus_cer(cer, s, c), t, ref="A0")
    a.set_ylabel(t["cer"])
    grouped(b, g, ("A1", "A2", "A3", "A4"), lambda s, c: f1_of(gt, pred, s, c)["micro_f1"], t, ref="A0")
    b.set_ylabel(t["f1"])
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    panels((a, b)); fig.tight_layout()
    save(fig, out, "fig_ablation_tur")


def fig_severity(man, cer, gt, pred, psnr, t, out):
    sev = ("hafif", "orta", "agir")
    st = {s: list(man.stem[man.severity == s]) for s in sev}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
    x = np.arange(3)
    for c in COND:
        ls = "--" if c == "A0" else "-"
        if c != "A0":
            axes[0].plot(x, [psnr[psnr.stem.isin(st[s])][f"{c}_psnr"].mean() for s in sev], color=COL[c], marker="o",
                         label=t["cond"][c])
        axes[1].plot(x, [corpus_cer(cer, st[s], c) for s in sev], color=COL[c], ls=ls, marker="o",
                     label=t["cond"][c])
        axes[2].plot(x, [f1_of(gt, pred, st[s], c)["micro_f1"] for s in sev], color=COL[c], ls=ls, marker="o")
    for ax, k in zip(axes, ("psnr", "cer", "f1")):
        ax.set_xticks(x, [t["sev"][s] for s in sev]); ax.set_ylabel(t[k]); ax.set_xlim(-0.25, 2.25)
    axes[1].set_xlabel(t["severity"])
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    panels(axes); fig.tight_layout()
    save(fig, out, "fig_siddet")


def fig_speed(man, gt, pred, root, t, out):
    ss = pd.read_csv(root / "restored_test/sure_sicak.csv").drop_duplicates("file")
    ss["stem"] = ss.file.str.replace(r"\.\w+$", "", regex=True)
    lg = pd.read_csv(root / "restored_test/log.csv").drop_duplicates("file")
    lg["stem"] = lg.file.str.replace(r"\.\w+$", "", regex=True)
    size = man.set_index("stem")["size"]
    ss["size"] = ss.stem.map(size); lg["size"] = lg.stem.map(size)
    times = {("small", "A2"): ss[ss["size"] == "small"].t_a2.median(), ("small", "A3"): ss[ss["size"] == "small"].t_a3.median(),
             ("mid", "A2"): ss[ss["size"] == "mid"].t_a2.median(), ("mid", "A3"): ss[ss["size"] == "mid"].t_a3.median(),
             ("big", "A2"): lg[lg["size"] == "big"].t_a2.median(), ("big", "A3"): lg[lg["size"] == "big"].t_a3.median()}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
    for ax, sz in zip(axes, ("small", "mid", "big")):
        stems = list(man.stem[man["size"] == sz])
        ax.axhline(f1_of(gt, pred, stems, "A0")["micro_f1"], color=COL["A0"], ls="--", lw=1.2, label=t["cond"]["A0"])
        pts = [("A1", 0.0)] + [(c, times[(sz, c)]) for c in ("A2", "A3")]
        for c, tm in pts:
            f = f1_of(gt, pred, stems, c)["micro_f1"]
            ax.scatter(tm, f, s=42, color=COL[c], edgecolors="white", linewidths=1.2, zorder=3, label=t["cond"][c])
            ax.annotate(c, (tm, f), xytext=(5, -3), textcoords="offset points", fontsize=7)
        ax.set_title(f"{t['size'][sz]} (n={len(stems)})")
        ax.set_xlim(-0.06 * max(times[(sz, 'A2')], 1), max(times[(sz, 'A2')], 1) * 1.25)
        ax.grid(True, axis="both")
    axes[0].set_ylabel(t["f1"]); axes[1].set_xlabel(t["time"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    panels(axes); fig.tight_layout()
    save(fig, out, "fig_hiz_dogruluk")


def fig_fields(man, gt, pred, t, out):
    stems = list(man.stem)
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    x = np.arange(4); w = 0.16
    for i, c in enumerate(COND):
        r = f1_of(gt, pred, stems, c)
        ax.bar(x - 0.4 + w * (i + 0.5), [r[f] for f in FIELDS], w, color=COL[c], edgecolor="white", linewidth=0.8,
               label=t["cond"][c])
    ax.set_xticks(x, [t["fields"][f] for f in FIELDS]); ax.set_ylabel(t["f1"]); ax.set_ylim(0, 1)
    ax.legend(ncols=3, loc="upper left", bbox_to_anchor=(0, 1.25))
    save(fig, out, "fig_alanlar")


EXAMPLES = (("X51005361912", "b"), ("X51005745213", "s"), ("X51005724624", "l"))  # tek bozulmalı örnek fişler


def fig_examples(root, cer, psnr, t, out, crop=(0.0, 0.42)):
    """Temiz / bozuk / A2 / A3 yan yana; fişin üst kısmı (başlık ve ilk satırlar) kırpılarak gösterilir."""
    import cv2
    a0 = root / "A0_test" if (root / "A0_test").exists() else root / "test_temiz"  # yerel eski ad
    dirs = {"A0": a0, "A1": root / "A1_test", "A2": root / "restored_test/A2", "A3": root / "restored_test/A3", "A4": root / "restored_test/A4"}
    fig, axes = plt.subplots(len(EXAMPLES), len(COND), figsize=(6.3, 1.75 * len(EXAMPLES)))
    for r, (stem, kind) in enumerate(EXAMPLES):
        pr = psnr[psnr.stem == stem].iloc[0]
        cr = cer[cer.stem == stem].iloc[0]
        for c, cond in enumerate(COND):
            im = cv2.cvtColor(cv2.imread(str(next(dirs[cond].glob(stem + ".*")))), cv2.COLOR_BGR2RGB)
            h = im.shape[0]
            ax = axes[r, c]
            ax.imshow(im[int(crop[0] * h):int(crop[1] * h)])
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#bbbbbb"); s.set_linewidth(0.6)
            f = fmt_num(t, 1); g = fmt_num(t, 2)
            info = f"CER {g(cr[f'{cond}_cer'])}" if cond == "A0" else f"PSNR {f(pr[f'{cond}_psnr'])}\nCER {g(cr[f'{cond}_cer'])}"
            ax.set_xlabel(info, fontsize=7, color=INK)
            if r == 0:
                ax.set_title(t["cond"][cond], fontsize=7)
            if c == 0:
                ax.set_ylabel(t["groups"][kind].replace("\n", " "), fontsize=8)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, out, "fig_ornekler")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--clf_history", default=str(ROOT / "classifier_training/history.json"))
    ap.add_argument("--docres_log", default=str(ROOT / "docs/docres_ince_ayar_log.csv"))
    ap.add_argument("--layoutlm_history", default=str(ROOT / "models/layoutlm/history.json"))
    ap.add_argument("--out", default=str(ROOT / "paper"), help="<out>/<dil>/figures altına yazılır")
    ap.add_argument("--lang", nargs="+", default=["tr", "en"])
    a = ap.parse_args()

    style()
    root = Path(a.root)
    man, cer, gt, pred, psnr = load(root)
    log = pd.read_csv(root / "restored_test/log.csv").drop_duplicates("file")
    import torch
    th = float(torch.load(ROOT / "models/classifier_best.pt", map_location="cpu", weights_only=False)["threshold"])
    clf_hist = json.loads(Path(a.clf_history).read_text(encoding="utf-8"))
    lm_hist = json.loads(Path(a.layoutlm_history).read_text(encoding="utf-8"))
    for lang in a.lang:
        t, out = T[lang], Path(a.out) / lang / "figures"
        fig_dataset(man, t, out)
        fig_classifier_curves(clf_hist, t, out)
        fig_confusion(log, th, t, out)
        fig_layoutlm_curves(lm_hist, t, out)
        fig_docres_finetune(a.docres_log, t, out)
        fig_comparison(man, cer, gt, pred, psnr, t, out)
        fig_ablation(man, cer, gt, pred, t, out)
        fig_severity(man, cer, gt, pred, psnr, t, out)
        fig_speed(man, gt, pred, root, t, out)
        fig_fields(man, gt, pred, t, out)
        fig_examples(root, cer, psnr, t, out)
        print("yazıldı:", out)


if __name__ == "__main__":
    main()
