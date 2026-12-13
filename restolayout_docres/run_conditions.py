"""A2 / A3 / A4 onarım koşullarını üretir ve onarım sürelerini ölçer.

    A2: hazır DocRes, üç görev sabit sırayla (gölge -> görünüm -> bulanıklık)
    A3: hazır DocRes, sınıflandırıcının seçtiği görevler
    A4: fişe ince ayarlı DocRes, sınıflandırıcının seçtiği görevler

Girdi : Hayati'nin A1 klasörü + manifest.csv (ya da id,type,severity içeren meta.csv)
Çıktı : <out>/A2/<id>.png, <out>/A3/<id>.png, <out>/A4/<id>.png
        <out>/meta.csv  -> id,type,severity,restore_seconds_A2,..., tasks_A3, ...

Süre = sınıflandırıcı + DocRes (görüntü bellekteyken; disk okuma/yazma hariç),
GPU senkronize edilerek. Her yeni (boyut, görev) birleşimi önce bir kez ısıtılır,
sonra ölçülür; böylece CUDA'nın ilk-çalıştırma gecikmesi süreye karışmaz.

Örnekler:
  # sınıflandırıcı hazır değilken (görevler meta.csv'den = oracle)
  python run_conditions.py --a1 data/A1_val --meta data/A1_val/meta.csv --out results/val --oracle
  # takımın sınıflandırıcısı (Ali Berk) ve ince ayarlı ağırlıklarla
  python run_conditions.py --a1 data/A1_test --meta data/A1_test/manifest.csv --out results/test \\
      --classifier ../restolayout/siniflandirici.py --classifier-ckpt ../restolayout/runs/classifier/best.pt \\
      --finetuned checkpoints/docres_receipt.pkl
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import pandas as pd
from tqdm import tqdm

from docres_restore import DocResRestorer, TASK_ORDER, tasks_from_types
from classifier import DegradationClassifier, ModuleClassifier, OracleClassifier
from data_utils import read_meta

IMG_EXTS = (".png", ".jpg", ".jpeg")


def parse_types(s) -> list[str]:
    if pd.isna(s) or str(s).strip() in ("", "none", "clean"):
        return []
    return [t.strip() for t in str(s).replace(";", "+").replace(",", "+").split("+") if t.strip()]


def find_image(folder, rid):
    for ext in IMG_EXTS:
        p = os.path.join(folder, rid + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{rid} için görüntü yok: {folder}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1", required=True, help="bozulmuş görüntü klasörü (A1)")
    ap.add_argument("--meta", required=True, help="id,type,severity içeren meta.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default="A2,A3,A4")
    ap.add_argument("--classifier", help="siniflandirici.py (takımın modülü) ya da bu repodaki modelin .pt dosyası")
    ap.add_argument("--classifier-ckpt", help="siniflandirici.py için best.pt (verilmezse modülün varsayılanı)")
    ap.add_argument("--oracle", action="store_true", help="görevleri meta.csv'den al")
    ap.add_argument("--finetuned", help="A4 için ince ayarlı DocRes ağırlıkları")
    ap.add_argument("--limit", type=int, default=0, help="deneme için ilk N fiş")
    ap.add_argument("--skip-existing", action="store_true",
                    help="çıktısı bütün koşullar için var olan fişleri atla; ısınma yapılmaz, süre ölçülmez "
                         "(eksik görüntüleri tamamlamak için) -> <out>/meta_fill.csv")
    ap.add_argument("--start", type=int, default=0, help="ilk N fişi atla (yeniden ölçüm için)")
    ap.add_argument("--times-only", action="store_true",
                    help="görüntü yazma, yalnız süreleri ölç -> <out>/meta_retime.csv")
    a = ap.parse_args()

    meta = read_meta(a.meta)
    if a.limit:
        meta = meta.head(a.limit)
    if a.start:
        meta = meta.iloc[a.start:]
    if a.skip_existing:
        cs = [c.strip() for c in a.conditions.split(",") if c.strip()]
        done = meta.id.map(lambda i: all(os.path.exists(os.path.join(a.out, c, i + ".png")) for c in cs))
        print(f"atlanan (var): {int(done.sum())}, üretilecek: {int((~done).sum())}")
        meta = meta[~done]
    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    if "A4" in conds and not a.finetuned:
        print("! --finetuned verilmedi, A4 atlanıyor")
        conds.remove("A4")
    if any(c in conds for c in ("A3", "A4")) and not (a.classifier or a.oracle):
        ap.error("A3/A4 için --classifier ya da --oracle gerekli")

    if a.classifier and a.classifier.endswith(".py"):
        clf = ModuleClassifier(a.classifier, a.classifier_ckpt)
        clf_name = f"{os.path.abspath(a.classifier)} ckpt={a.classifier_ckpt or 'varsayılan'} esik={clf.threshold}"
    elif a.classifier:
        clf = DegradationClassifier(a.classifier)
        clf_name = os.path.basename(a.classifier)
    else:
        clf = OracleClassifier({r.id: parse_types(r.type) for r in meta.itertuples()})
        clf_name = "oracle(meta.csv)"

    restorers = {}
    base = DocResRestorer()
    restorers["A2"] = restorers["A3"] = base
    if "A4" in conds:
        restorers["A4"] = DocResRestorer(a.finetuned)
    for r in {id(v): v for v in restorers.values()}.values():
        r.warmup()

    for c in conds:
        os.makedirs(os.path.join(a.out, c), exist_ok=True)

    rows = []
    warmed = set()
    for rec in tqdm(list(meta.itertuples()), desc="fişler"):
        img = cv2.imread(find_image(a.a1, rec.id))
        row = {"id": rec.id}
        for c in conds:
            r = restorers[c]

            def run():
                if c == "A2":
                    return list(TASK_ORDER), r.restore(img, TASK_ORDER)
                if isinstance(clf, OracleClassifier):
                    clf.current_id = rec.id
                tasks = tasks_from_types(clf.predict_types(img))
                return tasks, r.restore(img, tasks)

            # ısınma: bu (koşul, boyut, görevler) ilk kez görülüyorsa bir kez çalıştır
            if c != "A2":
                if isinstance(clf, OracleClassifier):
                    clf.current_id = rec.id
                key_tasks = tuple(tasks_from_types(clf.predict_types(img)))
            else:
                key_tasks = tuple(TASK_ORDER)
            key = (c, img.shape, key_tasks)
            if key not in warmed and not a.skip_existing:
                run()
                warmed.add(key)

            r._sync()
            t0 = time.perf_counter()
            tasks, out = run()
            r._sync()
            sec = time.perf_counter() - t0

            assert out.shape == img.shape
            if not a.times_only:
                cv2.imwrite(os.path.join(a.out, c, rec.id + ".png"), out)
            row[f"restore_seconds_{c}"] = round(sec, 4)
            row[f"tasks_{c}"] = "+".join(tasks) if tasks else "none"
        rows.append(row)

    res = meta.merge(pd.DataFrame(rows), on="id", how="left")
    res.to_csv(os.path.join(a.out, "meta_retime.csv" if a.times_only else "meta_fill.csv" if a.skip_existing else "meta.csv"), index=False)
    with open(os.path.join(a.out, "run_info_retime.txt" if a.times_only else "run_info.txt"), "w") as f:
        f.write(f"conditions={conds}\nclassifier={clf_name}\nfinetuned={a.finetuned}\n"
                f"max_pixels={base.max_pixels} tile={base.tile} fp16={base.fp16}\n"
                f"device={base.device} {__import__('torch').cuda.get_device_name(0) if base.device.type == 'cuda' else ''}\n")
    print("\nOrtalama onarım süresi (sn):")
    for c in conds:
        col = res[f"restore_seconds_{c}"]
        print(f"  {c}: ort {col.mean():.2f}  medyan {col.median():.2f}  toplam {col.sum():.0f}")
    if "A2" in conds and "A3" in conds:
        print(f"  A3, A2'ye göre %{100 * (1 - res.restore_seconds_A3.mean() / res.restore_seconds_A2.mean()):.1f} daha kısa (hedef: >= %25)")
    print("Yazıldı:", os.path.join(a.out, "meta.csv"))


if __name__ == "__main__":
    main()
