"""Yeniden ölçülen süreleri ana meta.csv'ye işler (görevler aynı olmalı).
  python retime_merge.py results/test_A2A3   (meta_retime.csv -> meta.csv; yedek meta_orig.csv)"""
import os, shutil, sys
import pandas as pd
d = sys.argv[1]
m = pd.read_csv(f"{d}/meta.csv", dtype={"id": str})
r = pd.read_csv(f"{d}/meta_retime.csv", dtype={"id": str}).set_index("id")
if not os.path.exists(f"{d}/meta_orig.csv"):
    shutil.copy(f"{d}/meta.csv", f"{d}/meta_orig.csv")
conds = [c[len("restore_seconds_"):] for c in r.columns if c.startswith("restore_seconds_")]
m["retimed"] = m.get("retimed", 0)
for i, row in m.iterrows():
    if row.id in r.index:
        for c in conds:
            assert row[f"tasks_{c}"] == r.loc[row.id, f"tasks_{c}"], (row.id, c)
            m.at[i, f"restore_seconds_{c}"] = r.loc[row.id, f"restore_seconds_{c}"]
        m.at[i, "retimed"] = 1
m.to_csv(f"{d}/meta.csv", index=False)
print(f"{int(m.retimed.sum())} fişin süresi güncellendi ({', '.join(conds)}).")
