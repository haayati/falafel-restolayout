# RestoLayout — DocRes restorasyonu (A2 / A3 / A4)

Muhammet Yusuf'un kısmı: DocRes tekrarı (TDD, RealDAE), 8 GB GPU'ya uyarlanmış çıkarım, fişlerle ince
ayar ve ablation'daki A2/A3/A4 koşulları. Akıştaki yeri:

Temiz fiş (A0) → bozulma üreteci, Hayati (A1) → sınıflandırıcı, Ali Berk → **DocRes (A2/A3/A4)** →
OCR → LayoutLM, Sefa (F1, CER)

> **Bu klasör `falafel-restolayout` deposunda.** DocRes kodu ve hazır ağırlıkları depo kökünde
> `python scripts/download_models.py` ile `third_party/DocRes`'e iner; buradaki betikler orayı kendiliğinden bulur
> (ya da `DOCRES_DIR`). Bozulma üreteci depo kökündeki `restolayout/degrade.py`'dir (`hayati_adapter.py` onu kullanır).
> İnce ayarlı ağırlık `checkpoints/docres_receipt.pkl` (61 MB) depoya konmadı, depo sürümünden (Releases) iner:
> `python scripts/download_models.py --a4`. Eğitim günlüğü, tekrar sonuçları ve fiş listeleri `sonuclar/` ve `splits/` altında.
>
> **Makaledeki sayılarla fark:** aşağıdaki tablo bu klasörün 8 GB çıkarımıyla (ağ girdisi ≤ 1,2 MP) ölçüldü. Makaledeki
> A2–A4 sayıları DocRes'in resmî çıkarım kuralıyla (depo kökündeki `restolayout/restore.py`, `scripts/run_a4.py`) aynı ağırlıklardan
> üretildi: PSNR/SSIM A2 21,61/0,794 · A3 22,72/0,782 · A4 26,12/0,821. Fark ölçüm yolundan gelir; sıralama ve A4 − A3 farkı aynıdır.

## Sonuçlar (347 test fişi)
| Koşul | PSNR (dB) | SSIM |
|---|---|---|
| A1 bozuk | 11,39 | 0,617 |
| A2 hazır DocRes, 3 görev sabit sırayla | 21,56 | 0,795 |
| A3 hazır DocRes + sınıflandırıcının seçtiği görevler | 22,83 | 0,779 |
| A4 ince ayarlı DocRes + sınıflandırıcı | **26,35** | **0,819** |

- **DocRes tekrarı (hazır ağırlıklar):** TDD 27,37 dB / 0,9727 (makale 27,35 / 0,9723); RealDAE
  24,70 dB / 0,9134 (makale 24,65 / 0,9219, 8 GB sürümüyle).
- **İnce ayar:** doğrulama PSNR 28,12 → 33,03 dB (1500 adım, NVIDIA L40S'te 18 dk).
- **Süre** (116 fişlik alt küme, L40S, sınıflandırıcı dahil): A2 ortalama 3,20 sn, A3 2,67 sn
  (%16,6 kısa; medyan 1,53 → 0,77 sn, %49). Ortalamayı 35 MP'lik taramalar belirliyor: sınıflandırıcı
  bunların 53'ünden 50'sinde bulanıklık seçiyor, gerçekte 33'ü bulanık.

## Kurulum
```bash
# DocRes kodu third_party/DocRes içinde (resmî depo: github.com/ZZZHANG-jx/DocRes, MIT).
# Hazır ağırlık (183 MB) depoya konmadı, indirilir:
mkdir -p third_party/DocRes/checkpoints
curl -L -o third_party/DocRes/checkpoints/docres.pkl \
  https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/main/checkpoints/docres.pkl
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU'ya göre seçin
pip install -r requirements.txt
```
- `docres.pkl`: resmî ağırlıklar (DocRes README'sindeki OneDrive bağlantısının Hugging Face kopyası).
- `checkpoints/docres_receipt.pkl`: bizim ince ayarlı ağırlıklarımız (A4, 61 MB).
- Sınıflandırıcı Ali Berk'in paketinde: `siniflandirici.py` + `runs/classifier/best.pt`.

## Prototipte kullanım
```python
from siniflandirici import predict      # Ali Berk
from docres_wrapper import restore      # bu klasör
out = restore(img_bgr, predict(img_bgr))   # ya da restore(img_bgr, ["shadow", "appearance", "deblur"])
```
- `img_bgr`: `cv2.imread` çıktısı. Çıktı aynı boyutta BGR. Boş görev listesi = görüntü aynen döner.
- İnce ayarlı model (A4): `DOCRES_WEIGHTS=checkpoints/docres_receipt.pkl` ya da `restore(..., weights=...)`.
- Tek görüntü: `python docres_wrapper.py fis.jpg cikti.png shadow deblur`

## Dosyalar
| Dosya | Ne yapar |
|---|---|
| `docres_wrapper.py` | Prototip arayüzü: `restore(img_bgr, tasks)` |
| `docres_restore.py` | `DocResRestorer`: DTSPrompt'lar, 8 GB çıkarım, görevleri sırayla uygular |
| `run_conditions.py` | A1 klasörü + manifest.csv → A2/A3/A4 klasörleri, `restore_seconds_*`, `tasks_*` |
| `eval_restoration.py` | Koşulları A0'a göre PSNR (renkli) / SSIM (gri) ile ölçer; tür ve şiddet kırılımı |
| `finetune_docres.py` | DocRes ince ayarı (tek bozulmalı çiftler, 256 yama, L1, val PSNR ile seçim) |
| `reproduce_docres.py` | DocRes tekrarı: TDD / RealDAE, ölçüm resmî `eval.py` ile aynı |
| `hayati_adapter.py` | Hayati'nin bozulma üretecini (`third_party/bozulma_ureteci_v1`) eğitime bağlar |
| `classifier.py` | Takımın sınıflandırıcısını yükler (`ModuleClassifier`); yedek kendi modelimiz; oracle |
| `data_utils.py` | manifest.csv okuma, doğrulama seti |
| `modal_app.py` | Aynı işleri Modal'da (bulut GPU) çalıştırır |
| `run_all.sh` | Bütün GPU işlerini sırayla yerelde çalıştırır |
| `summarize.py`, `finalize.py`, `pack.py`, `retime_merge.py` | Sonuçları birleştirme, özet, paketleme |
| `prepare_data.py`, `scripts_dl/fetch_repro.py` | SROIE train/val (Hugging Face) ve TDD/RealDAE indirme |
| `degradations.py`, `train_classifier.py` | İlk denemelerden kalan yer tutucu üreteç ve yedek sınıflandırıcı (kullanılmadı) |

## Yeniden üretme
```bash
# veri: data/A1_test (+manifest.csv), data/A0_test, data/train, data/A0_val, data/deg_val_single
python finetune_docres.py --degrader hayati_adapter:degrade --steps 1500 \
    --val-a1 data/deg_val_single --val-meta data/deg_val_single/manifest.csv --out checkpoints/docres_receipt.pkl
python run_conditions.py --a1 data/A1_test --meta data/A1_test/manifest.csv --out results/test \
    --classifier <ali_berk>/siniflandirici.py --classifier-ckpt <ali_berk>/runs/classifier/best.pt \
    --finetuned checkpoints/docres_receipt.pkl
python eval_restoration.py --clean data/A0_test --meta data/A1_test/manifest.csv \
    --cond A1=data/A1_test --cond A2=results/test/A2 --cond A3=results/test/A3 --cond A4=results/test/A4 \
    --out results/test/psnr_ssim.csv
python reproduce_docres.py --dataset tdd --mode official
python reproduce_docres.py --dataset realdae --mode ours
```

## Yöntem notları
- **Görevler:** gölge → deshadowing, düşük ışık → appearance, bulanıklık → deblurring; her zaman bu
  sırayla. Eğiklik düzeltme kullanılmaz (geometriyi değiştirir, OCR kutuları bozulur).
- **Çıktılar** PNG, girdiyle aynı çözünürlükte (yeniden boyutlandırma ya da kırpma yok).
- **8 GB GPU:** Resmî kod gölge/görünümde 1600 px'i aşan görüntüyü 1600×1600'e sıkıştırıyor (~11,6 GB,
  8 GB'ta fiş başına 50–90 sn). Burada ağ girdisi en-boy oranı korunarak en fazla 1,2 MP'ye küçültülür,
  sonuç resmî oran haritası yöntemiyle tam çözünürlüğe taşınır; bu bütçeye sığan görüntülerde çıktı
  resmî kodla aynıdır. Bulanıklık giderme 1,2 MP'yi aşarsa 832×832 örtüşen parçalarla çalışır.
- **İnce ayar:** her adımda Hayati'nin üreteciyle yeni tek bozulmalı çift; AdamW 2e-5, wd 5e-4, kosinüs,
  fp16, batch 4, gradient checkpointing (8 GB'ta 2,8 GB). Doğrulama: `deg_val_single`'dan 45 görüntü.
- **Süre:** sınıflandırıcı + DocRes, GPU senkronize, disk ve model yükleme hariç; her (boyut, görev)
  birleşimi ölçümden önce bir kez ısıtılır (CUDA ilk çalıştırmada 3–4 sn ekler).
