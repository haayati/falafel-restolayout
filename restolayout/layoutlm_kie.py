"""LayoutLM ile alan çıkarımı (SROIE: company, date, address, total).

    from restolayout.layoutlm_kie import extract_fields
    alanlar = extract_fields(words, width, height)   # words: ocr.ocr()["words"], kutular piksel

Model: microsoft/layoutlm-base-uncased, SROIE eğitim fişlerinin kelime/kutu etiketleriyle (BIO) ince ayarlı;
ağırlıklar models/layoutlm/ (scripts/train_layoutlm.py üretir; yol LAYOUTLM_DIR ile değiştirilebilir).
512 token'ı aşan fişler kelime sınırında parçalara bölünür.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch

# transformers 5, model.eval()/train() geçişlerinde Hub'dan "kernel" sorgular: hem ağa bağımlılık hem istek sınırı (429).
# LayoutLM için gerekmez; kapatılır (transformers içe aktarılmadan önce ayarlanmalı).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("LAYOUTLM_DIR") or ROOT / "models" / "layoutlm")
BASE = "microsoft/layoutlm-base-uncased"
ENTITIES = ("COMPANY", "DATE", "ADDRESS", "TOTAL")
LABELS = ["O"] + [f"{p}-{e}" for e in ENTITIES for p in ("B", "I")]
L2I = {l: i for i, l in enumerate(LABELS)}
MAX_TOK = 510

_DATE = re.compile(r"\d{1,4}\s*[./\-]\s*(?:\d{1,2}|[A-Za-z]{3,9})\s*[./\-]\s*\d{2,4}|\d{1,2}\s*[A-Za-z]{3,9}\s*\d{2,4}")

_state: dict = {}


def norm_box(box, width, height):
    x1, y1, x2, y2 = box
    f = lambda v, s: int(min(max(1000 * v / max(s, 1), 0), 1000))  # noqa: E731
    return [f(x1, width), f(y1, height), f(x2, width), f(y2, height)]


def chunk_words(tok, words: list[str]) -> list[tuple[int, int]]:
    """Kelime listesini, her parça <= MAX_TOK token olacak biçimde [başlangıç, bitiş) aralıklarına böler."""
    n_tok = [max(len(tok.tokenize(w)), 1) for w in words]
    spans, s, acc = [], 0, 0
    for i, n in enumerate(n_tok):
        if acc + n > MAX_TOK and i > s:
            spans.append((s, i)); s, acc = i, 0
        acc += n
    spans.append((s, len(words)))
    return spans


def encode(tok, words, boxes, labels=None):
    """Bir parça için LayoutLM girdisi; etiket yalnız kelimenin ilk alt-token'ına verilir (diğerleri -100)."""
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=512)
    wid = enc.word_ids()
    bbox, lab, first = [], [], []
    prev = None
    for w in wid:
        if w is None:
            bbox.append([0, 0, 0, 0]); lab.append(-100); first.append(-1)
        else:
            bbox.append(boxes[w])
            is_first = w != prev
            lab.append(L2I[labels[w]] if (labels is not None and is_first) else -100)
            first.append(w if is_first else -1)
        prev = w
    bbox[-1] = [1000, 1000, 1000, 1000]  # [SEP]
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "bbox": bbox,
            "labels": lab, "first": first}


def _load():
    if _state:
        return _state
    from transformers import AutoTokenizer, LayoutLMForTokenClassification
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = LayoutLMForTokenClassification.from_pretrained(MODEL_DIR).to(dev).eval()
    _state.update(tok=tok, model=model, dev=dev)
    return _state


@torch.no_grad()
def predict_words(words: list[str], boxes: list[list[int]], model=None, tok=None, dev=None):
    """Kelime başına olasılık matrisi (n_kelime, n_etiket). boxes 0-1000 normalize."""
    if model is None:
        s = _load(); model, tok, dev = s["model"], s["tok"], s["dev"]
    probs = np.zeros((len(words), len(LABELS)), np.float32)
    probs[:, 0] = 1.0
    if not words:
        return probs
    for a, b in chunk_words(tok, words):
        e = encode(tok, words[a:b], boxes[a:b])
        t = {k: torch.tensor([e[k]], device=dev) for k in ("input_ids", "attention_mask", "bbox")}
        p = torch.softmax(model(**t).logits[0].float(), -1).cpu().numpy()
        for ti, w in enumerate(e["first"]):
            if w >= 0:
                probs[a + w] = p[ti]
    return probs


def decode(words: list[str], probs: np.ndarray) -> dict:
    """Kelime etiketlerinden alan metinleri. COMPANY/DATE/TOTAL: ortalama olasılığı en yüksek ardışık aralık;
    ADDRESS: adres etiketli tüm kelimeler (OCR sırasıyla). DATE'ten yalnız tarih kısmı alınır."""
    pred = probs.argmax(1)
    out = {}
    for e in ENTITIES:
        ids = {L2I[f"B-{e}"], L2I[f"I-{e}"]}
        runs, cur = [], []
        for i, p in enumerate(pred):
            if p in ids and not (p == L2I[f"B-{e}"] and cur):
                cur.append(i)
            elif p in ids:  # yeni B: yeni aralık
                runs.append(cur); cur = [i]
            else:
                if cur:
                    runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        if not runs:
            out[e.lower()] = ""
            continue
        if e == "ADDRESS":
            sel = [i for r in runs for i in r]
        else:
            score = lambda r: float(np.mean([probs[i, pred[i]] for i in r]))  # noqa: E731
            sel = max(runs, key=score)
        text = " ".join(words[i] for i in sel)
        # TOTAL olduğu gibi bırakılır: SROIE etiketlerinde "RM"/"$" önekleri bazen alanın parçası
        if e == "DATE":  # OCR "DATE:15/01/2019" gibi birleşik kelime verebilir
            m = _DATE.search(text)
            text = m.group(0) if m else text
        out[e.lower()] = text
    return out


def extract_fields(words: list[dict], width: int, height: int) -> dict:
    texts = [w["text"] for w in words]
    boxes = [norm_box(w["box"], width, height) for w in words]
    return decode(texts, predict_words(texts, boxes))


def available() -> bool:
    return (MODEL_DIR / "config.json").exists()
