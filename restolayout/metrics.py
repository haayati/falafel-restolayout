"""Başarı ölçütleri: PSNR, SSIM, CER, alan bazlı F1."""
import numpy as np


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, channel_axis=-1 if a.ndim == 3 else None, data_range=255))


def edit_distance(ref, hyp):
    """Levenshtein (S+D+I)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    """Tek metin için. Korpus CER'i için cer_corpus kullan."""
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer_corpus(pairs):
    """pairs: [(ref, hyp), ...]; toplam hata / toplam referans karakter."""
    err = sum(edit_distance(r, h) for r, h in pairs)
    return err / max(sum(len(r) for r, _ in pairs), 1)


def _norm(s):
    return " ".join(str(s).split()).strip().upper()


def field_f1(gold, pred, fields=("company", "date", "address", "total")):
    """gold/pred: [{'company':..,'date':..,'address':..,'total':..}, ...] (fiş başına).
    Tam eşleşme = TP; yanlış değer = FP (+ FN); boş tahmin = FN. Alan bazlı ve genel (mikro) döner."""
    res, TP, FP, FN = {}, 0, 0, 0
    for f in fields:
        tp = fp = fn = 0
        for g, p in zip(gold, pred):
            gv, pv = _norm(g.get(f, "")), _norm(p.get(f, ""))
            if pv and pv == gv:
                tp += 1
            elif pv:
                fp += 1; fn += 1
            else:
                fn += 1
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        res[f] = 2 * P * R / (P + R) if P + R else 0.0
        TP += tp; FP += fp; FN += fn
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    res["micro_f1"] = 2 * P * R / (P + R) if P + R else 0.0
    return res
