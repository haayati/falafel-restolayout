"""Takimin manifest.csv dosyasini, analyze_ocr.py ve diger betiklerin bekledigi meta.json bicimine cevirir.

  python manifest_to_meta.py data\\hayati\\A1_test\\A1_test
  -> data\\hayati\\A1_test\\A1_test\\meta.json

Bicim: {"<fis adi (uzantisiz)>": {"severity": "light|medium|heavy", "types": [...], "label": [blur, lowlight, shadow],
                                  "blur_kind": "motion|defocus|"}}
"""
import csv, json, sys
from pathlib import Path

TYPES = ("blur", "lowlight", "shadow")
SEV = {"hafif": "light", "orta": "medium", "agir": "heavy"}

d = Path(sys.argv[1])
meta = {}
with open(d / "manifest.csv", newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        label = [int(r[t]) for t in TYPES]
        meta[Path(r["file"]).stem] = {
            "severity": SEV.get(r["severity"], r["severity"]),
            "types": [t for t, v in zip(TYPES, label) if v],
            "label": label,
            "blur_kind": r.get("blur_kind", ""),
        }
(d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"{len(meta)} fis -> {d / 'meta.json'}")
