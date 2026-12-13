#!/usr/bin/env bash
# Yusuf'un bütün GPU işleri, sırayla ve kendiliğinden (bkz. PLAN.md).
# Her aşama bitince results/stage_<ad>.done yazar; yeniden çalıştırılırsa bitenleri atlar.
# Her aşamadan önce laptop'un şarjda olduğu kontrol edilir (pilde GPU 30 W'a kısılıyor,
# süre ölçümleri bozulur); şarj yoksa takılana kadar bekler.
set -uo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
LOG=results/run_all.log
mkdir -p results checkpoints
CLS_DIR=data/incoming/restolayout_alib_kod_ve_sonuc
CLS="--classifier $CLS_DIR/siniflandirici.py --classifier-ckpt $CLS_DIR/runs/classifier/best.pt"
DELIVER=${DELIVER:-results/teslim}

say() { echo "[$(date '+%d.%m %H:%M:%S')] $*" | tee -a "$LOG"; }
on_ac() { [ "$(cat /sys/class/power_supply/AC1/online 2>/dev/null || echo 1)" = "1" ]; }
wait_ac() {
  if ! on_ac; then
    say "ŞARJ YOK: '$1' aşaması şarj aleti takılana kadar bekliyor..."
    while ! on_ac; do sleep 20; done
    say "Şarj takıldı, devam."
  fi
}
stage() {   # stage <ad> <komut...>
  local name=$1; shift
  if [ -f "results/stage_$name.done" ]; then say "atla (bitmiş): $name"; return 0; fi
  wait_ac "$name"
  say "BAŞLADI: $name"
  if "$@" >> "results/$name.log" 2>&1; then
    touch "results/stage_$name.done"; say "BİTTİ: $name"
  else
    say "HATA: $name (results/$name.log)"; return 1
  fi
}

say "===== run_all başladı (GPU: $(nvidia-smi --query-gpu=name,power.limit --format=csv,noheader)) ====="

# 1) A2 + A3, test (347). Sefa'ya ilk teslim.
stage A2A3 bash -c "rm -rf results/test_A2A3 && $PY -u run_conditions.py --a1 data/A1_test \
    --meta data/A1_test/manifest.csv --out results/test_A2A3 --conditions A2,A3 $CLS" || exit 1

# 1b) PSNR/SSIM (A1-A3) + teslim klasörü (CPU; ince ayarla paralel çalışır)
( stage eval_A2A3 $PY -u eval_restoration.py --clean data/A0_test --meta results/test_A2A3/meta.csv \
      --cond A1=data/A1_test --cond A2=results/test_A2A3/A2 --cond A3=results/test_A2A3/A3 \
      --out results/test_A2A3/psnr_ssim.csv
  stage deliver_A2A3 $PY pack.py $DELIVER/A2_A3_test.zip results/test_A2A3 A2 A3 meta.csv run_info.txt psnr_ssim.csv ) &
SIDE=$!

# 2) DocRes ince ayarı (Hayati'nin üreteci, doğrulama deg_val_single)
stage finetune $PY -u finetune_docres.py --degrader hayati_adapter:degrade \
    --val-clean data/A0_val --val-a1 data/deg_val_single --val-meta data/deg_val_single/manifest.csv \
    --out checkpoints/docres_receipt.pkl || exit 1
wait $SIDE

# 3) A4, test
stage A4 bash -c "rm -rf results/test_A4 && $PY -u run_conditions.py --a1 data/A1_test \
    --meta data/A1_test/manifest.csv --out results/test_A4 --conditions A4 \
    --finetuned checkpoints/docres_receipt.pkl $CLS" || exit 1

# 4) PSNR/SSIM (A1-A4) + birleşik meta + teslim
stage eval_all $PY -u eval_restoration.py --clean data/A0_test --meta results/test_A2A3/meta.csv \
    --cond A1=data/A1_test --cond A2=results/test_A2A3/A2 --cond A3=results/test_A2A3/A3 \
    --cond A4=results/test_A4/A4 --out results/psnr_ssim_test_A1_A4.csv
stage deliver_A4 bash -c "$PY summarize.py && $PY pack.py $DELIVER/A4_test.zip results/test_A4 A4 meta.csv run_info.txt && \
    cp results/meta_test_A2_A4.csv results/SUMMARY.md $DELIVER/"

# 5) DocRes tekrarı (Hedef 2)
stage repro_tdd $PY -u reproduce_docres.py --dataset tdd --mode official
stage repro_realdae_ours $PY -u reproduce_docres.py --dataset realdae --mode ours
stage repro_realdae_official $PY -u reproduce_docres.py --dataset realdae --mode official
stage summary $PY summarize.py
cp results/SUMMARY.md "$DELIVER/" 2>/dev/null
say "===== run_all bitti ====="
