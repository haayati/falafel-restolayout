"""LayoutLM tekrarı: SROIE testinde, makaledeki gibi yer gerçeği (GT) kelime ve kutularıyla alan F1.

  python scripts/eval_layoutlm_gt.py --sroie data/indirilen/sroie --fields data/sroie_gt/test_fields.json --out data/kie_test/layoutlm_gt.json

Bu ölçüm OCR hatasını dışarıda bırakır (LayoutLM makalesinin SROIE deneyiyle aynı koşul) ve makaledeki
LayoutLM-BASE sonucuyla (F1 0,9438) karşılaştırılır. İki referans raporlanır:
  resmi   : SROIE'nin resmi test alanları (test_fields.json); deneylerdeki alan F1 ile aynı ölçüt
  etiket  : kelime düzeyindeki BIO etiketlerinden kurulan alanlar (eğitimde model seçimi bu referansla yapıldı)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from restolayout.layoutlm_kie import _load, decode, predict_words  # noqa: E402
from restolayout.metrics import field_f1  # noqa: E402
from train_layoutlm import gold_fields, load_doc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sroie", required=True, help="test/{images,tagged} içeren SROIE klasörü")
    ap.add_argument("--fields", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    s = _load()
    official = json.loads(Path(a.fields).read_text(encoding="utf-8"))
    test = Path(a.sroie) / "test"
    pred, gold_off, gold_lab = [], [], []
    for p in sorted((test / "tagged").glob("*.json")):
        d = load_doc(p, test / "images")
        pred.append(decode(d["words"], predict_words(d["words"], d["boxes"], s["model"], s["tok"], s["dev"])))
        gold_off.append(official[d["id"]])
        gold_lab.append(gold_fields(d))
    res = {"n": len(pred), "resmi": field_f1(gold_off, pred), "etiket": field_f1(gold_lab, pred)}
    for k in ("resmi", "etiket"):
        r = res[k]
        print(f"{k:7s} mikro F1 {r['micro_f1']:.4f}  " +
              "  ".join(f"{f} {r[f]:.3f}" for f in ("company", "date", "address", "total")))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
