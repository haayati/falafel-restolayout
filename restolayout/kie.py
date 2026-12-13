"""Anahtar bilgi çıkarımı (KIE): firma, tarih, adres, toplam.

    from restolayout.kie import extract_fields, backend_name
    alanlar = extract_fields(words, width, height)   # {"company", "date", "address", "total"} (ham metin)

İnce ayarlı LayoutLM (models/layoutlm, scripts/train_layoutlm.py) varsa o kullanılır. Yoksa aşağıdaki kural tabanlı
yöntem çalışır; sonuç tablolarında karşılaştırma için ayrıca raporlanır (scripts/eval_kie.py --backend rule).

words: [{"text", "box": [x1, y1, x2, y2] (piksel), "conf"}]  (ocr.ocr çıktısı)
"""
from __future__ import annotations

import re

from . import layoutlm_kie as _lm
from .postprocess import _NUM_DATE, _TXT_DATE, normalize_date, normalize_total

_backend, _backend_name = (_lm, "LayoutLM") if _lm.available() else (None, "kural tabanlı")


def backend_name() -> str:
    return _backend_name


# ------------------------------------------------------------------ kural tabanlı yedek
def words_to_lines(words: list[dict]) -> list[str]:
    """Kelimeleri dikey merkezlerine göre satırlara toplar, satır içinde soldan sağa dizer."""
    ws = sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2)
    lines: list[list[dict]] = []
    for w in ws:
        yc = (w["box"][1] + w["box"][3]) / 2
        h = max(w["box"][3] - w["box"][1], 1)
        if lines:
            last = lines[-1]
            lyc = sum((v["box"][1] + v["box"][3]) / 2 for v in last) / len(last)
            if abs(yc - lyc) < 0.5 * h:
                last.append(w)
                continue
        lines.append([w])
    return [" ".join(v["text"] for v in sorted(ln, key=lambda v: v["box"][0])) for ln in lines]


_COMPANY_HINT = re.compile(r"\b(SDN\.?\s*BHD|BHD|S/B|ENTERPRISE|TRADING|RESTAURANT|STORE|MART|SHOP|HARDWARE|"
                           r"STATIONERY|BOOKS?|PHARMACY|BAKERY|CAFE|MARKET|LTD|LIMITED|SYARIKAT|PERNIAGAAN|KEDAI|RESTORAN|"
                           r"GERAI|TRADING|HOLDINGS|INDUSTRIES|SUPPLY|CENTRE|CENTER|PLT)\b", re.I)
_STOP = re.compile(r"\b(TEL|FAX|GST|CO\.?\s*NO|CO\.?\s*REG|REG|INVOICE|RECEIPT|EMAIL|WEBSITE|WWW|H/P|DATE)\b", re.I)
_TOTAL = re.compile(r"\bTOTAL\b|\bJUMLAH\b|\bGRAND\b|\bNETT?\b|\bAMOUNT\s+DUE\b|\bTOPLAM\b", re.I)
_NOT_TOTAL = re.compile(r"SUB\s*-?\s*TOTAL|TOTAL\s*(QTY|QUANTITY|ITEM|DISC|SAVING|EXCL|TAX\b|GST\b)|"
                        r"\bEXCL|ROUNDING|\bQTY\b", re.I)


def _letters(s: str) -> int:
    return sum(c.isalpha() for c in s)


_MONEY = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})*[.,]\d{2}(?![\d])|(?<![\d.,])\d+[.,]\d{2}(?![\d])")


def _amounts(s: str) -> list[tuple[float, str]]:
    """Satırdaki 2 ondalıklı tutarlar: [(değer, ham metin)]."""
    s = re.sub(r"(\d)\s*([.,])\s*(\d{2})\b", r"\1\2\3", s)
    out = []
    for a in _MONEY.findall(s):
        v = normalize_total(a)
        if v is not None:
            out.append((v, a))
    return out


def rule_based(words: list[dict]) -> dict:
    lines = [ln.strip() for ln in words_to_lines(words) if ln.strip()]
    out = {"company": "", "date": "", "address": "", "total": ""}
    if not lines:
        return out

    # firma: ilk 8 satırda şirket ipucu taşıyan satır, yoksa ilk anlamlı satır
    head = lines[:8]
    ci = next((i for i, ln in enumerate(head) if _COMPANY_HINT.search(ln) and _letters(ln) >= 4), None)
    if ci is None:
        ci = next((i for i, ln in enumerate(head)
                   if _letters(ln) >= 4 and _letters(ln) / max(len(ln.replace(" ", "")), 1) >= 0.7), 0)
    out["company"] = lines[ci]

    # adres: firmadan sonraki satırlar, durdurucu kelimeye (TEL, GST, ...) kadar, en çok 4 satır
    addr = []
    for ln in lines[ci + 1:ci + 7]:
        if _STOP.search(ln) or _letters(ln) < 3:
            if addr:
                break
            continue
        addr.append(ln)
        if len(addr) == 4:
            break
    out["address"] = " ".join(addr)

    # tarih: geçerli tarih çözülen ilk eşleşme (ham hâli)
    for ln in lines:
        for rx in (_NUM_DATE, _TXT_DATE):
            for m in rx.finditer(ln):
                if normalize_date(m.group(0)):
                    out["date"] = m.group(0).strip()
                    break
            if out["date"]:
                break
        if out["date"]:
            break

    # toplam: TOTAL içeren (SUBTOTAL vb. hariç) satırlardaki en büyük tutar
    best = None
    for ln in lines:
        if _TOTAL.search(ln) and not _NOT_TOTAL.search(ln):
            for v, a in _amounts(ln):
                if best is None or v > best[0]:
                    best = (v, a)
    if best is None:  # yedek: fişin alt yarısındaki en büyük tutar
        for ln in lines[len(lines) // 2:]:
            for v, a in _amounts(ln):
                if best is None or v > best[0]:
                    best = (v, a)
    out["total"] = best[1] if best else ""
    return out


def extract_fields(words: list[dict], width: int, height: int) -> dict:
    if _backend is not None:
        r = _backend.extract_fields(words, width, height)
        return {k: (r.get(k) or "") for k in ("company", "date", "address", "total")}
    return rule_based(words)
