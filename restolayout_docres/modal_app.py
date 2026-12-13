"""Kalan GPU işlerini Modal'da (L40S, 48 GB) çalıştırır; laptop kapalıyken de sürer.

  modal run modal_app.py::smoke                 # ~2 dk deneme
  modal run --detach modal_app.py::main         # asıl iş (aşamalar sırayla, biten atlanır)
  modal volume get falafel-data /results ./results_modal   # sonuçları indir

Veri volume'da: /vol/data/{A1_test,A0_test,train,A0_val,deg_val_single,repro/...}
Çıktılar:       /vol/results, /vol/checkpoints  (her aşamadan sonra commit)
"""
import os
import subprocess
import time

import modal

ROOT = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.join(ROOT, "data/incoming/restolayout_alib_kod_ve_sonuc")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.11.0", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("opencv-python-headless", "scikit-image", "einops", "tqdm", "pandas", "pillow",
                 "pyarrow", "scikit-learn", "tabulate", "numpy")
    .add_local_dir(ROOT, "/root/falafel", ignore=["data", "results", "results_modal", ".venv", ".git",
                                                    "checkpoints", "**/__pycache__", "third_party/DocRes/input",
                                                    "third_party/DocRes/restorted", "third_party/DocRes/data"])
    .add_local_file(f"{CLS}/siniflandirici.py", "/root/cls/siniflandirici.py")
    .add_local_file(f"{CLS}/runs/classifier/best.pt", "/root/cls/best.pt")
)
vol = modal.Volume.from_name("falafel-data")
app = modal.App("falafel-docres", image=image)

PY = "python -u"
CLSARG = "--classifier /root/cls/siniflandirici.py --classifier-ckpt /root/cls/best.pt"
A1 = "--a1 data/A1_test --meta data/A1_test/manifest.csv"


def stages(smoke: bool):
    lim = " --limit 2" if smoke else ""
    steps = "--steps 20 --eval-every 10 --val-limit 3" if smoke else "--steps 1500 --eval-every 250"
    return [
        ("finetune", f"{PY} finetune_docres.py --degrader hayati_adapter:degrade --workers 8 {steps} "
                     f"--val-clean data/A0_val --val-a1 data/deg_val_single "
                     f"--val-meta data/deg_val_single/manifest.csv --out checkpoints/docres_receipt.pkl"),
        ("A4", f"{PY} run_conditions.py {A1} --out results/test_A4 --conditions A4 "
               f"--finetuned checkpoints/docres_receipt.pkl {CLSARG}{lim}"),
        ("fill_A2A3", f"{PY} run_conditions.py --a1 data/A1_test --meta data/A1_test_fill.csv "
                      f"--out results/fill_A2A3 --conditions A2,A3 {CLSARG}{lim}"),
        ("eval_A4", f"{PY} eval_restoration.py --clean data/A0_test --meta results/test_A4/meta.csv "
                    f"--cond A1=data/A1_test --cond A4=results/test_A4/A4 --out results/psnr_ssim_A1_A4.csv"),
        ("timing", f"{PY} run_conditions.py --a1 data/A1_test --meta data/A1_test_timing_subset.csv "
                   f"--out results/timing_subset --conditions A2,A3,A4 --times-only "
                   f"--finetuned checkpoints/docres_receipt.pkl {CLSARG}{lim}"),
        ("repro_tdd", f"{PY} reproduce_docres.py --dataset tdd --mode official --out results/repro{lim}"),
        ("repro_realdae_ours", f"{PY} reproduce_docres.py --dataset realdae --mode ours --out results/repro{lim}"),
        ("repro_realdae_official", f"{PY} reproduce_docres.py --dataset realdae --mode official --out results/repro{lim}"),
    ]


def run(smoke: bool):
    base = "/vol/smoke" if smoke else "/vol"
    os.makedirs(f"{base}/results", exist_ok=True)
    os.makedirs(f"{base}/checkpoints", exist_ok=True)
    os.chdir("/root/falafel")
    for name, target in (("data", "/vol/data"), ("results", f"{base}/results"),
                         ("checkpoints", f"{base}/checkpoints")):
        if not os.path.islink(name):
            os.symlink(target, name)
    log = open(f"{base}/results/modal_run.log", "a")
    say = lambda m: (print(m, flush=True), log.write(f"[{time.strftime('%H:%M:%S')}] {m}\n"), log.flush())
    say(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                       shell=True, capture_output=True, text=True).stdout.strip())
    for name, cmd in stages(smoke):
        done = f"{base}/results/stage_{name}.done"
        if os.path.exists(done):
            say(f"atla (bitmiş): {name}")
            continue
        say(f"BAŞLADI: {name}")
        t0 = time.time()
        with open(f"{base}/results/{name}.log", "w") as f:
            rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            say(f"HATA: {name} (rc={rc}), results/{name}.log")
            vol.commit()
            if name in ("finetune", "A4"):
                raise SystemExit(1)
            continue
        open(done, "w").close()
        say(f"BİTTİ: {name} ({(time.time() - t0) / 60:.1f} dk)")
        vol.commit()
    say("HEPSİ BİTTİ")
    vol.commit()


@app.function(gpu="L40S", cpu=8, memory=32768, volumes={"/vol": vol}, timeout=60 * 60 * 8)
def pipeline(smoke: bool = False):
    run(smoke)


@app.local_entrypoint()
def smoke():
    pipeline.remote(smoke=True)


@app.local_entrypoint()
def main():
    pipeline.remote(smoke=False)
