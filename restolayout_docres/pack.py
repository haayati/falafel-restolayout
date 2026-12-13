"""pack.py <zip> <kök klasör> <öğe>...   (sıkıştırmasız zip; PNG zaten sıkıştırılmış)"""
import os, sys, zipfile
dst, root, items = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(os.path.dirname(dst), exist_ok=True)
tmp = dst + ".part"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
    for it in items:
        p = os.path.join(root, it)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                z.write(os.path.join(p, f), f"{it}/{f}")
        elif os.path.exists(p):
            z.write(p, it)
os.replace(tmp, dst)
print("yazıldı:", dst, round(os.path.getsize(dst) / 1e6), "MB")
