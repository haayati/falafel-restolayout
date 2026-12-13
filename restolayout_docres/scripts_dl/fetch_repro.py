"""DocRes tekrarı için veri: TDD (1600 test) ve RealDAE (150 test), HF kopyalarından."""
import io, urllib.error, json, os, urllib.request, zipfile, concurrent.futures as cf
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "repro")
# --- TDD: Krek0204/Docres_eval_datasets (DocRes eval biçimi: *_in / *_gt)
lst = json.load(open(f"{OUT}/tdd_list.json"))
files = [e["path"] for e in lst if e["path"].endswith(("_in.png", "_gt.png"))]
os.makedirs(f"{OUT}/tdd", exist_ok=True)
def get(p):
    dst = f"{OUT}/{p}"
    if os.path.exists(dst): return
    url = f"https://huggingface.co/datasets/Krek0204/Docres_eval_datasets/resolve/main/{p}"
    import time
    for k in range(8):
        try:
            data = urllib.request.urlopen(url).read(); break
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == 7: raise
            time.sleep(30 * (k + 1))
    open(dst + ".part", "wb").write(data); os.rename(dst + ".part", dst)
with cf.ThreadPoolExecutor(4) as ex: list(ex.map(get, files))
print("TDD:", len(os.listdir(f"{OUT}/tdd")), "dosya", flush=True)
# --- RealDAE test: FahNos/RealDAE zip'inden yalnız *_test klasörleri (HTTP range)
url = "https://huggingface.co/datasets/FahNos/RealDAE/resolve/main/RealDAE.zip"
class R(io.RawIOBase):
    def __init__(s):
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD")); s.n = int(r.headers["Content-Length"]); s.p = 0; s.url = r.url
    def seekable(s): return True
    def readable(s): return True
    def seek(s, o, w=0): s.p = {0: o, 1: s.p + o, 2: s.n + o}[w]; return s.p
    def tell(s): return s.p
    def readinto(s, b):
        if s.p >= s.n: return 0
        e = min(s.p + len(b), s.n) - 1
        d = urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": f"bytes={s.p}-{e}"})).read()
        b[:len(d)] = d; s.p += len(d); return len(d)
z = zipfile.ZipFile(io.BufferedReader(R(), buffer_size=8 << 20))
os.makedirs(f"{OUT}/realdae", exist_ok=True)
for n in z.namelist():
    if "_test/" in n and n.endswith((".jpg", ".png")):
        task = n.split("/")[1].replace("task_", "").replace("_test", "")
        dst = f"{OUT}/realdae/{task}_{os.path.basename(n)}"
        if not os.path.exists(dst): open(dst, "wb").write(z.read(n))
print("RealDAE:", len(os.listdir(f"{OUT}/realdae")), "dosya", flush=True)
