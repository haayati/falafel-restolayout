"""LayoutLM'i SROIE alan çıkarımı için ince ayarlar (kelime düzeyinde BIO etiketleme).

  python scripts/train_layoutlm.py --sroie data/indirilen/sroie --val splits/val_takim.txt --out models/layoutlm

Veri: sroie/train/tagged/*.json (words, bbox [piksel], labels) + sroie/train/images.
Bölme: --val klasöründeki fiş adları doğrulama (takımın A0_val'i, 100), kalanlar eğitim (526). Test fişleri kullanılmaz.
Seçim: her epoch sonunda doğrulamada alan F1 (etiketlerden kurulan alanlara göre); en iyisi --out'a kaydedilir.
Eğitim ve doğrulama SROIE'nin kendi kelime/kutu etiketleriyle yapılır; testte her koşulun Tesseract çıktısı kullanılır.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restolayout.layoutlm_kie import BASE, ENTITIES, LABELS, chunk_words, decode, encode, norm_box, predict_words  # noqa: E402
from restolayout.metrics import field_f1  # noqa: E402


def load_doc(tagged: Path, img_dir: Path):
    d = json.loads(tagged.read_text(encoding="utf-8"))
    img = next(img_dir.glob(tagged.stem + ".*"))
    w, h = Image.open(img).size
    boxes = [norm_box(b, w, h) for b in d["bbox"]]
    return {"id": tagged.stem, "words": d["words"], "boxes": boxes, "labels": d["labels"]}


def gold_fields(doc):
    """Etiketlerden alan metinleri (doğrulamada model seçimi için)."""
    out = {}
    for e in ENTITIES:
        out[e.lower()] = " ".join(w for w, l in zip(doc["words"], doc["labels"]) if l.endswith(e))
    return out


def collate(batch, dev):
    L = max(len(b["input_ids"]) for b in batch)
    pad = lambda k, v: [b[k] + [v] * (L - len(b[k])) for b in batch]  # noqa: E731
    return {"input_ids": torch.tensor(pad("input_ids", 0), device=dev),
            "attention_mask": torch.tensor(pad("attention_mask", 0), device=dev),
            "bbox": torch.tensor(pad("bbox", [0, 0, 0, 0]), device=dev),
            "labels": torch.tensor(pad("labels", -100), device=dev)}


def evaluate(model, tok, docs, dev):
    model.eval()
    gold, pred = [], []
    for d in docs:
        pred.append(decode(d["words"], predict_words(d["words"], d["boxes"], model, tok, dev)))
        gold.append(gold_fields(d))
    model.train()
    return field_f1(gold, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sroie", required=True)
    ap.add_argument("--val", required=True, help="doğrulama fişlerinin klasörü ya da ad listesi (.txt)")
    ap.add_argument("--out", default="models/layoutlm")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    from transformers import AutoTokenizer, LayoutLMForTokenClassification, get_linear_schedule_with_warmup
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(a.sroie) / "train"
    vp = Path(a.val)  # klasör (içindeki fiş adları) ya da satır başına bir fiş adı içeren .txt (splits/val_takim.txt)
    val_ids = {p.stem for p in vp.iterdir()} if vp.is_dir() else \
        {Path(s.strip()).stem for s in vp.read_text(encoding="utf-8").splitlines() if s.strip()}
    docs = [load_doc(t, root / "images") for t in sorted((root / "tagged").glob("*.json"))]
    train = [d for d in docs if d["id"] not in val_ids]
    val = [d for d in docs if d["id"] in val_ids]
    print(f"eğitim {len(train)}, doğrulama {len(val)} fiş")

    tok = AutoTokenizer.from_pretrained(BASE)
    model = LayoutLMForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}
    ).to(dev)

    examples = []
    for d in train:
        for s, e in chunk_words(tok, d["words"]):
            examples.append(encode(tok, d["words"][s:e], d["boxes"][s:e], d["labels"][s:e]))
    print(f"{len(examples)} eğitim parçası")

    steps = a.epochs * ((len(examples) + a.bs - 1) // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = dev.type == "cuda"

    best, history = -1.0, []
    out = Path(a.out)
    model.train()
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        random.shuffle(examples)
        losses = []
        for i in range(0, len(examples), a.bs):
            batch = collate(examples[i:i + a.bs], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            losses.append(loss.item())
        f1 = evaluate(model, tok, val, dev)
        history.append({"epoch": ep, "loss": float(np.mean(losses)), **{k: round(v, 4) for k, v in f1.items()}})
        flag = ""
        if f1["micro_f1"] > best:
            best = f1["micro_f1"]
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out); tok.save_pretrained(out)
            flag = "  <- en iyi, kaydedildi"
        print(f"epoch {ep:2d}  kayıp {np.mean(losses):.4f}  val F1 {f1['micro_f1']:.4f} "
              f"(firma {f1['company']:.3f}, tarih {f1['date']:.3f}, adres {f1['address']:.3f}, "
              f"toplam {f1['total']:.3f})  {time.time() - t0:.0f} sn{flag}", flush=True)
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    print("en iyi val F1:", round(best, 4), "->", out)


if __name__ == "__main__":
    main()
