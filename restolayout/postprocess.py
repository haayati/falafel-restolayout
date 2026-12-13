"""Son işleme: tarihi GG.AA.YYYY biçimine, toplam tutarı ondalık sayıya çevirir."""
from __future__ import annotations

import re
from datetime import date

MONTHS = {
    # İngilizce / Malayca (SROIE) ve Türkçe kısaltmalar
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    "MEI": 5, "OGOS": 8, "OKT": 10, "DIS": 12, "DES": 12,
    "OCA": 1, "ŞUB": 2, "SUB": 2, "NIS": 4, "HAZ": 6, "TEM": 7, "AĞU": 8,
    "AGU": 8, "EYL": 9, "EKI": 10, "EKİ": 10, "KAS": 11, "ARA": 12,
}

_NUM_DATE = re.compile(r"(?<!\d)(\d{1,4})\s*[./\-]\s*(\d{1,2})\s*[./\-]\s*(\d{2,4})(?!\d)")
_TXT_DATE = re.compile(r"(?<!\d)(\d{1,2})[\s\-/.]*([A-Za-zÇĞİÖŞÜçğıöşü]{3,9})[\s\-/.,]*(\d{2,4})(?!\d)")


def _year(y: int) -> int:
    return y + 2000 if y < 100 else y


def _valid(d: int, m: int, y: int) -> bool:
    try:
        date(y, m, d)
        return 1990 <= y <= 2100
    except ValueError:
        return False


def normalize_date(text: str | None) -> str | None:
    """'12/02/2018', '2018-02-12', '12 Feb 2018', '12.02.18' -> '12.02.2018'. Çözülemezse None."""
    if not text:
        return None
    t = text.strip()
    for m in _NUM_DATE.finditer(t):
        a, b, c = m.groups()
        if len(a) == 4:                       # YYYY-AA-GG
            y, mo, d = int(a), int(b), int(c)
            if _valid(d, mo, y):
                return f"{d:02d}.{mo:02d}.{y:04d}"
            continue
        d, mo, y = int(a), int(b), _year(int(c))
        if _valid(d, mo, y):
            return f"{d:02d}.{mo:02d}.{y:04d}"
        if _valid(mo, d, y):                  # AA/GG/YYYY (ABD biçimi) yedeği
            return f"{mo:02d}.{d:02d}.{y:04d}"
    for m in _TXT_DATE.finditer(t):
        d, mon, y = m.groups()
        mo = MONTHS.get(mon.upper()[:4]) or MONTHS.get(mon.upper()[:3])
        if mo and _valid(int(d), mo, _year(int(y))):
            return f"{int(d):02d}.{mo:02d}.{_year(int(y)):04d}"
    return None


_AMOUNT = re.compile(r"-?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{1,2})|-?\d+(?:[.,]\d{1,2})?")


def normalize_total(text: str | None) -> float | None:
    """'RM 1,234.50', '*305,00', '1.234,50 TL', '112.45' -> 1234.5 / 305.0 / 1234.5 / 112.45."""
    if not text:
        return None
    t = text.replace("O", "0").replace("o", "0") if re.search(r"\d", text) else text
    t = re.sub(r"(\d)\s*([.,])\s*(\d)", r"\1\2\3", t)   # OCR'nin ayraç çevresine koyduğu boşluk: "64. 15"
    cands = _AMOUNT.findall(t)
    if not cands:
        return None
    s = cands[-1].replace(" ", "")
    # son ayraç ondalık ayraç kabul edilir (1.234,50 veya 1,234.50)
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = head.replace(",", "") + ("." + tail if len(tail) in (1, 2) else tail)
    elif s.count(".") > 1:
        head, _, tail = s.rpartition(".")
        s = head.replace(".", "") + "." + tail
    try:
        return round(float(s), 2)
    except ValueError:
        return None
