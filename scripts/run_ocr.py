"""Tesseract ile OCR: kelime+kutu çıktısı (LayoutLM girdisi) ve CER.

Örnekler:
  # A0: temiz test görüntüleri
  python scripts/run_ocr.py --images data/A0_test --out data/ocr_test_300dpi/A0 --max_side 3508 --gt data/sroie_gt/test_box
  # A1: bozuk test görüntüleri
  python scripts/run_ocr.py --images data/A1_test --out data/ocr_test_300dpi/A1 --max_side 3508 --gt data/sroie_gt/test_box

--gt: SROIE kutu+metin .txt dosyaları ("x1,y1,...,x4,y4,metin"); verilmezse yalnızca OCR çıktısı yazılır.
CER: metinler büyük harfe çevrilir ve TÜM boşluklar silinir (büyük-küçük harf, boşluk ve satır sonu farklarından etkilenmemek için),
sonra toplam edit mesafesi / toplam referans karakter sayısı (korpus CER) hesaplanır.
"""
import argparse, csv, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # çoklu süreçte Tesseract'ın kendi iş parçacıklarını kıs

import cv2
import pytesseract

TESS = os.environ.get("TESSERACT_CMD") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESS):
    pytesseract.pytesseract.tesseract_cmd = TESS

try:
    from rapidfuzz.distance import Levenshtein
    def edit_distance(a, b):
        return Levenshtein.distance(a, b)
except ImportError:  # yavaş yedek
    from restolayout.metrics import edit_distance


def norm(s):
    return "".join(str(s).upper().split())


def read_gt(path):
    """SROIE satırı: 8 koordinat + metin (metin virgül içerebilir)."""
    lines = []
    for ln in Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = ln.split(",", 8)
        if len(parts) == 9 and parts[8].strip():
            lines.append(parts[8].strip())
    return " ".join(lines)


def prep_large(rgb, max_side):
    """Uzun kenarı max_side'ı aşan görüntüyü (600 dpi taramalar) max_side'a küçültür + 3x3 ortanca süzgeç.
    Gürültülü büyük zeminde Tesseract'ın binlerce sahte kelime okumasını önler. Döner: (görüntü, ölçek)."""
    h, w = rgb.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return rgb, 1.0
    s = max_side / max(h, w)
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.medianBlur(small, 3), s


def ocr_image(path, lang, psm, min_conf, max_side=0):
    img = cv2.imread(str(path))
    if img is None:
        return None
    rgb, s = prep_large(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), max_side)
    d = pytesseract.image_to_data(rgb, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    words, lines = [], {}
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except ValueError:
            conf = -1
        if not t or conf < min_conf:
            continue
        x, y, w, h = (round(d[k][i] / s) for k in ("left", "top", "width", "height"))  # özgün koordinat
        words.append({"text": t, "box": [x, y, x + w, y + h], "conf": conf})
        lines.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(t)
    text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
    return {"width": img.shape[1], "height": img.shape[0], "words": words, "text": text}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--lang", default="eng")
    ap.add_argument("--psm", type=int, default=6)
    ap.add_argument("--min_conf", type=float, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_side", type=int, default=0,
                    help="uzun kenarı bunu aşanı küçült + ortanca 3x3 (öneri 3508 = A4 300 dpi; 0 = kapalı)")
    ap.add_argument("--limit", type=int, default=0, help="denemek için ilk N görüntü")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if a.limit:
        files = files[:a.limit]
    print(f"{len(files)} goruntu, psm={a.psm}, lang={a.lang}")

    def work(p):
        r = ocr_image(p, a.lang, a.psm, a.min_conf, a.max_side)
        if r is not None:
            (out / f"{p.stem}.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
        return p.stem, r

    results = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (stem, r) in enumerate(ex.map(work, files), 1):
            results[stem] = r
            if i % 25 == 0:
                print(f"  {i}/{len(files)}")

    if a.gt:
        rows, err, tot, missing = [], 0, 0, 0
        for stem, r in results.items():
            g = Path(a.gt) / f"{stem}.txt"
            if r is None or not g.exists():
                missing += 1
                continue
            ref, hyp = norm(read_gt(g)), norm(r["text"])
            e = edit_distance(ref, hyp)
            err += e; tot += len(ref)
            rows.append([stem, len(ref), e, e / max(len(ref), 1)])
        with open(out / "cer_per_image.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "ref_chars", "edit_dist", "cer"]); w.writerows(rows)
        res = {"images": len(rows), "missing_gt_or_unreadable": missing,
               "corpus_cer": err / max(tot, 1), "mean_image_cer": sum(r[3] for r in rows) / max(len(rows), 1)}
        (out / "cer_summary.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
