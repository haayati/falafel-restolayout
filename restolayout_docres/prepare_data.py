"""SROIE eğitim fişlerini (splits.json'daki 526 train) data/train/ altına çıkarır.

Kaynak, splits.json'daki ile aynı: rth/sroie-2019-v2@ede4bd3 (Hugging Face).
  python prepare_data.py
"""
import json
import os
import urllib.request

import pyarrow.parquet as pq

URL = ("https://huggingface.co/datasets/rth/sroie-2019-v2/resolve/"
       "ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c/data/train-00000-of-00001.parquet")
os.makedirs("data/raw", exist_ok=True)
pq_path = "data/raw/train.parquet"
if not os.path.exists(pq_path):
    print("İndiriliyor (~320 MB)...")
    urllib.request.urlretrieve(URL, pq_path)
rows = pq.read_table(pq_path, columns=["image"]).to_pylist()
imgs = {os.path.splitext(os.path.basename(r["image"]["path"]))[0]: r["image"]["bytes"] for r in rows}
split = json.load(open("data/splits.json"))
for name in ("train", "val"):
    out = "data/train" if name == "train" else "data/val_from_hf"
    os.makedirs(out, exist_ok=True)
    for i in split[name]:
        with open(f"{out}/{i}.jpg", "wb") as f:
            f.write(imgs[i])
    print(f"{name}: {len(split[name])} fiş -> {out}")
