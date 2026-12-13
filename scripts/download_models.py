"""Depoya girmeyen kod ve ağırlıkları indirir.

  python scripts/download_models.py               # DocRes + LayoutLM
  python scripts/download_models.py --skip_layoutlm
  python scripts/download_models.py --a4          # + ince ayarlı DocRes (A4)

  1) DocRes deposu (MIT lisanslı), sonuçların alındığı sürüme sabitlenmiş olarak third_party/DocRes'e klonlanır.
  2) Hazır DocRes ağırlıkları (docres.pkl, 175 MB) third_party/DocRes/checkpoints/ altına indirilir ve SHA-256 ile doğrulanır.
  3) SROIE üzerinde ince ayarlanmış LayoutLM ağırlıkları (430 MB) depo sürümünden (GitHub Releases) models/layoutlm/'a açılır.
     İndirmek yerine yeniden eğitmek için: scripts/train_layoutlm.py (tek GPU'da birkaç dakika).
  4) --a4: fişlerle ince ayarlanmış DocRes ağırlıkları (docres_receipt.pkl, 61 MB) depo sürümünden
     restolayout_docres/checkpoints/'a indirilir. Yeniden eğitmek için: restolayout_docres/finetune_docres.py.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCRES_REPO = "https://github.com/ZZZHANG-jx/DocRes.git"
DOCRES_COMMIT = "d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560"
DOCRES_CKPT_URL = ("https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/main/"
                   "checkpoints/docres.pkl")
DOCRES_CKPT_SHA256 = "1d6a89d754fe1e58ffd1865eab0ef3f03344798d39197b2d9a77ce4fbc8c02fd"
LAYOUTLM_URL = "https://github.com/haayati/falafel-restolayout/releases/download/v1.0/layoutlm_sroie.zip"
A4_URL = "https://github.com/haayati/falafel-restolayout/releases/download/v1.0/docres_receipt.pkl"
A4_SHA256 = "77a68b67ee07197ec1ab65ab7d8faa344a9f364bb1d7a0c0bebe79c5d0692cb2"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"indiriliyor: {url}")

    def hook(n, bs, total):
        if total > 0:
            print(f"\r  %{min(100, n * bs * 100 // total):3d}", end="", flush=True)

    urllib.request.urlretrieve(url, dst, hook)
    print()


def get_docres():
    repo = ROOT / "third_party" / "DocRes"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", DOCRES_REPO, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", DOCRES_COMMIT], check=True)
    ckpt = repo / "checkpoints" / "docres.pkl"
    if not ckpt.exists() or sha256(ckpt) != DOCRES_CKPT_SHA256:
        download(DOCRES_CKPT_URL, ckpt)
    if sha256(ckpt) != DOCRES_CKPT_SHA256:
        sys.exit("docres.pkl SHA-256 tutmadı; indirmeyi yeniden deneyin.")
    print("DocRes hazır:", ckpt)


def get_layoutlm(url: str):
    out = ROOT / "models" / "layoutlm"
    if (out / "model.safetensors").exists():
        print("LayoutLM zaten var:", out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "layoutlm.zip"
        download(url, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(Path(tmp) / "x")
        src = next(p.parent for p in (Path(tmp) / "x").rglob("model.safetensors"))
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, out)
    print("LayoutLM hazır:", out)


def get_a4(url: str):
    dst = ROOT / "restolayout_docres" / "checkpoints" / "docres_receipt.pkl"
    if not dst.exists() or sha256(dst) != A4_SHA256:
        download(url, dst)
    if sha256(dst) != A4_SHA256:
        sys.exit("docres_receipt.pkl SHA-256 tutmadı; indirmeyi yeniden deneyin.")
    print("İnce ayarlı DocRes hazır:", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_docres", action="store_true")
    ap.add_argument("--skip_layoutlm", action="store_true")
    ap.add_argument("--layoutlm_url", default=LAYOUTLM_URL)
    ap.add_argument("--a4", action="store_true", help="ince ayarlı DocRes ağırlıklarını da indir")
    ap.add_argument("--a4_url", default=A4_URL)
    a = ap.parse_args()
    if not a.skip_docres:
        get_docres()
    if not a.skip_layoutlm:
        get_layoutlm(a.layoutlm_url)
    if a.a4:
        get_a4(a.a4_url)


if __name__ == "__main__":
    main()
