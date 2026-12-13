"""Tesseract OCR: pipeline icin hazir fonksiyon (Ali Berk). Mantik run_ocr.py ile ayni (psm 6, eng).

    from ocr import ocr

    r = ocr(img)   # img: numpy (H, W, 3) uint8, varsayilan BGR; RGB icin ocr(img, rgb=True)
    r["words"]     # [{"text", "box": [x1,y1,x2,y2] (piksel), "conf"}]
    r["width"], r["height"], r["text"]

Cikti bicimi runs/ocr/*/<fis>.json dosyalariyla BIREBIR ayni, yani LayoutLM extract(words, ...) ona dogrudan baglanir.
Tesseract kurulu olmali (eng). Yol: TESSERACT_CMD ortam degiskeni, yoksa Windows varsayilani.
"""
import os

import cv2
import pytesseract

_TESS = os.environ.get("TESSERACT_CMD") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(_TESS):
    pytesseract.pytesseract.tesseract_cmd = _TESS


def ocr(img, rgb=False, lang="eng", psm=6, min_conf=0.0):
    h, w = img.shape[:2]
    x = img if rgb else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    d = pytesseract.image_to_data(x, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    words, lines = [], {}
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except ValueError:
            conf = -1
        if not t or conf < min_conf:
            continue
        bx, by, bw, bh = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        words.append({"text": t, "box": [bx, by, bx + bw, by + bh], "conf": conf})
        lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(t)
    text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
    return {"width": w, "height": h, "words": words, "text": text}


if __name__ == "__main__":  # hizli deneme: python ocr.py fis.jpg
    import sys
    r = ocr(cv2.imread(sys.argv[1]))
    print(len(r["words"]), "kelime;", r["width"], "x", r["height"])
    print(r["text"][:300])
