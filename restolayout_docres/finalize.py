"""Laptop + Modal çıktılarını birleştirir, teslim klasörünü hazırlar.

Girdi:
  results/test_A2A3/{A2,A3}         laptop (RTX 4060), 316 fiş
  results_modal/fill_A2A3/{A2,A3}   Modal (L40S), eksik 31 fiş
  results_modal/test_A4/{A4,meta.csv}
  results_modal/timing_subset/meta_retime.csv   116 fiş, A2/A3/A4 süresi (L40S)
Çıktı:
  results/final/{A2,A3,A4}/<id>.png  (347'şer)
  results/final/meta.csv  manifest sütunları + tasks_A2/A3/A4 + restore_seconds_A2/A3/A4 (alt küme)
"""
import os
import shutil

import pandas as pd

from data_utils import read_meta

F = "results/final"
for c in ("A2", "A3", "A4"):
    os.makedirs(f"{F}/{c}", exist_ok=True)

meta = read_meta("data/A1_test/manifest.csv")
ids = list(meta.id)
src = {"A2": ["results/test_A2A3/A2", "results_modal/fill_A2A3/A2"],
       "A3": ["results/test_A2A3/A3", "results_modal/fill_A2A3/A3"],
       "A4": ["results_modal/test_A4/A4"]}
origin = {}
for c, dirs in src.items():
    for i in ids:
        # Modal'ın tamamlama çıktısı laptoptakinden önceliklidir (laptopta yarım kalmış olabilir)
        for d in reversed(dirs):
            p = f"{d}/{i}.png"
            if os.path.exists(p):
                dst = f"{F}/{c}/{i}.png"
                if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(p):
                    shutil.copy(p, dst)
                origin[(c, i)] = "modal_L40S" if "modal" in d else "laptop_RTX4060"
                break
        else:
            raise SystemExit(f"EKSİK: {c}/{i}")

a4 = pd.read_csv("results_modal/test_A4/meta.csv", dtype={"id": str}).set_index("id")
tim = pd.read_csv("results_modal/timing_subset/meta_retime.csv", dtype={"id": str}).set_index("id")
meta["tasks_A2"] = "deshadowing+appearance+deblurring"
meta["tasks_A3"] = meta.id.map(a4.tasks_A4)          # aynı sınıflandırıcı, aynı A1 görüntüsü
meta["tasks_A4"] = meta.id.map(a4.tasks_A4)
for c in ("A2", "A3", "A4"):
    meta[f"restore_seconds_{c}"] = meta.id.map(tim[f"restore_seconds_{c}"])
    assert (meta.loc[meta.id.isin(tim.index), f"tasks_{c}"].values
            == tim.loc[meta.id[meta.id.isin(tim.index)], f"tasks_{c}"].values).all(), c
meta["timing_subset"] = meta.id.isin(tim.index).astype(int)
meta["restore_seconds_A4_all"] = meta.id.map(a4.restore_seconds_A4)
for c in ("A2", "A3"):
    meta[f"source_{c}"] = [origin[(c, i)] for i in meta.id]
meta.to_csv(f"{F}/meta.csv", index=False)
with open(f"{F}/BENIOKU.txt", "w") as f:
    f.write("""A2/A3/A4 onarılmış test görüntüleri (Muhammet Yusuf, DocRes)
- 347 fiş, PNG, A1 ile aynı çözünürlük; dosya adı = fiş id.
- A2: hazır DocRes, 3 görev sabit sıra (gölge -> görünüm -> bulanıklık)
- A3: hazır DocRes, Ali Berk'in sınıflandırıcısının seçtiği görevler (eşik 0,30)
- A4: fişlerle ince ayarlı DocRes (1500 adım), aynı sınıflandırıcı
meta.csv:
- tasks_A2/A3/A4: uygulanan görevler ('none' = restorasyon yok)
- restore_seconds_A2/A3/A4: sınıflandırıcı + DocRes süresi (sn), NVIDIA L40S'te, her 3. fişten
  oluşan 116 fişlik alt kümede ölçüldü (timing_subset=1). Diğer fişlerde boş.
- restore_seconds_A4_all: A4 üretim koşusundaki süre (347 fiş, L40S)
- source_A2/A3: görüntünün üretildiği makine (sonuç aynı yöntem ve ağırlıklarla)
""")
print("final:", {c: len(os.listdir(f"{F}/{c}")) for c in ("A2", "A3", "A4")})
print(meta[[f"restore_seconds_{c}" for c in ("A2", "A3", "A4")]].describe().round(2))
s = meta[meta.timing_subset == 1]
print(f"A3, A2'ye göre %{100 * (1 - s.restore_seconds_A3.mean() / s.restore_seconds_A2.mean()):.1f} daha kısa (ortalama), "
      f"%{100 * (1 - s.restore_seconds_A3.median() / s.restore_seconds_A2.median()):.1f} (medyan)")
