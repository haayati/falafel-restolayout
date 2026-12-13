"""Koşul karşılaştırmalı alan F1 (SROIE resmi test alanlarına göre, tam eşleşme).

  python scripts/eval_kie.py --gt data/sroie_gt/test_fields.json --manifest data/A1_test/manifest.csv \
      --cond A0=data/ocr_test_300dpi/A0 --cond A1=data/ocr_test_300dpi/A1 --cond A2=data/ocr_test_300dpi/A2 --cond A3=data/ocr_test_300dpi/A3 \
      --out data/kie_test [--backend layoutlm|rule|auto]

Girdi her koşulun OCR JSON'larıdır (run_ocr.py). Alan çıkarımı restolayout.kie üzerinden yapılır:
auto = models/layoutlm varsa LayoutLM, yoksa kural tabanlı.
Karşılaştırma metrics.field_f1: büyük harf + boşluk sadeleştirme sonrası tam eşleşme.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restolayout import kie  # noqa: E402
from restolayout.metrics import field_f1  # noqa: E402

FIELDS = ("company", "date", "address", "total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="auto", choices=["auto", "layoutlm", "rule"])
    a = ap.parse_args()

    if a.backend == "rule":
        fn = lambda w, W, H: kie.rule_based(w)  # noqa: E731
    elif a.backend == "layoutlm":
        from restolayout.layoutlm_kie import extract_fields as fn
    else:
        fn = kie.extract_fields
    name = {"rule": "kural tabanlı", "layoutlm": "LayoutLM (models/layoutlm)"}.get(a.backend, kie.backend_name())
    print("alan çıkarımı:", name)

    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    with open(a.manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    conds = [c.split("=", 1) for c in a.cond]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    preds = {}
    for n, d in conds:
        preds[n] = {}
        for r in rows:
            stem = Path(r["file"]).stem
            o = json.loads((Path(d) / f"{stem}.json").read_text(encoding="utf-8"))
            preds[n][stem] = fn(o["words"], o["width"], o["height"])
        (out / f"pred_{n}.json").write_text(json.dumps(preds[n], indent=1, ensure_ascii=False), encoding="utf-8")

    groups = {"tumu": lambda r: True}
    for s in ("hafif", "orta", "agir"):
        groups[f"siddet_{s}"] = lambda r, s=s: r["severity"] == s
    for t in ("blur", "lowlight", "shadow"):
        groups[f"yalniz_{t}"] = lambda r, t=t: r[t] == "1" and r["n_types"] == "1"

    summary = {"backend": name}
    for g, fn_g in groups.items():
        stems = [Path(r["file"]).stem for r in rows if fn_g(r)]
        summary[g] = {"n": len(stems)}
        for n, _ in conds:
            summary[g][n] = field_f1([gt[s] for s in stems], [preds[n][s] for s in stems])
    (out / "kie_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    names = [n for n, _ in conds]
    print(f"{'grup':16s}{'n':>5s}" + "".join(f"{n:>8s}" for n in names) + "   (mikro F1)")
    for g in groups:
        s = summary[g]
        print(f"{g:16s}{s['n']:5d}" + "".join(f"{s[n]['micro_f1']:8.3f}" for n in names))
    print("alan bazında (tümü):")
    for fld in FIELDS:
        print(f"  {fld:8s}" + "".join(f"{summary['tumu'][n][fld]:8.3f}" for n in names))
    print("yazıldı:", out)


if __name__ == "__main__":
    main()
