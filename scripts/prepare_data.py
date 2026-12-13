"""İndirilen SROIE dosyalarından deneylerin kullandığı veri düzenini kurar.

  python scripts/prepare_data.py --sroie data/indirilen/sroie --donut data/indirilen/donut_test_metadata.jsonl --out data

Girdiler (README "Veri" bölümündeki indirme adımları):
  --sroie   SROIE arşivinin açıldığı klasör: train/{images,tagged} (626 fiş), test/{images,tagged} (347 fiş).
            tagged/*.json = {"words", "bbox" [x1,y1,x2,y2], "labels" (BIO)}.
  --donut   SROIE test alanları, Donut biçimi (her satır {"file_name", "ground_truth": {"gt_parse": {...}}}).
  --val     takımın doğrulama fişleri (varsayılan splits/val_takim.txt, 100 fiş; LayoutLM model seçimi ve A1_val).
Çıktılar (<out> altında):
  A0_test/                  347 temiz test görüntüsü (A0 koşulu; A1_test bunlardan make_degraded.py ile üretilir)
  A0_val/                   100 temiz doğrulama görüntüsü
  sroie_gt/test_box/*.txt   satır başına "x1,y1,x2,y1,x2,y2,x1,y2,kelime" (CER referansı)
  sroie_gt/test_fields.json {fiş: {company, date, address, total}} (alan F1 referansı)
"""
import argparse
import json
import shutil
from pathlib import Path

FIELDS = ("company", "date", "address", "total")
ROOT = Path(__file__).resolve().parents[1]


def write_boxes(tagged: Path, out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(tagged.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        lines = [f"{x1},{y1},{x2},{y1},{x2},{y2},{x1},{y2},{w}" for w, (x1, y1, x2, y2) in zip(d["words"], d["bbox"])]
        with open(out / f"{p.stem}.txt", "w", encoding="utf-8", newline="\r\n") as f:
            f.write("\n".join(lines))
        n += 1
    return n


def write_fields(donut: Path, out: Path) -> int:
    fields = {}
    for line in donut.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gt = json.loads(r["ground_truth"])["gt_parse"]
            fields[Path(r["file_name"]).stem] = {k: gt.get(k, "") for k in FIELDS}
    out.write_text(json.dumps(dict(sorted(fields.items())), indent=1, ensure_ascii=False), encoding="utf-8")
    return len(fields)


def copy_images(src: Path, dst: Path, names=None) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and (names is None or p.stem in names):
            shutil.copy2(p, dst / p.name)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sroie", required=True)
    ap.add_argument("--donut", required=True)
    ap.add_argument("--val", default=str(ROOT / "splits" / "val_takim.txt"))
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    sroie, out = Path(a.sroie), Path(a.out)
    val = {s.strip() for s in Path(a.val).read_text(encoding="utf-8").splitlines() if s.strip()}
    print("A0_test :", copy_images(sroie / "test" / "images", out / "A0_test"))
    print("A0_val  :", copy_images(sroie / "train" / "images", out / "A0_val", val))
    print("test_box:", write_boxes(sroie / "test" / "tagged", out / "sroie_gt" / "test_box"))
    print("alanlar :", write_fields(Path(a.donut), out / "sroie_gt" / "test_fields.json"))


if __name__ == "__main__":
    main()
