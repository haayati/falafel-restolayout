# RestoLayout

Bulanık, karanlık ya da gölgeli fiş fotoğraflarından firma adı, tarih, adres ve toplam tutarı çıkaran,
bozulmaya duyarlı bir belge işleme hattı. Hat önce fişte hangi bozulmaların bulunduğunu tahmin eder, DocRes ile
yalnızca gereken restorasyon görevlerini çalıştırır, ardından Tesseract OCR ve LayoutLM ile alanları çıkarır.

*RestoLayout is a degradation-aware receipt understanding pipeline: a multi-label classifier predicts blur, low light
and shadow; only the needed DocRes restoration tasks are run; Tesseract OCR and a fine-tuned LayoutLM then extract
company, date, address and total. Experiments use SROIE with synthetic degradations.*

```
fiş fotoğrafı
  -> bozulma sınıflandırıcı (MobileNetV3-Small, çok etiketli: bulanıklık / düşük ışık / gölge)
  -> DocRes, yalnızca gereken görevler (sabit sıra: gölge giderme -> görünüm düzeltme -> bulanıklık giderme)
  -> Tesseract OCR (kelime + kutu)
  -> LayoutLM (firma, tarih, adres, toplam)
  -> son işleme (tarih GG.AA.YYYY, tutar sayı) -> kullanıcı onayı -> SQLite
```

Temel makale DocRes [1]; bilgi çıkarımında LayoutLM [2] kullanılır. Görüntü İşleme dersi, Falafel takımı.
Makale: *RestoLayout: Düşük Kaliteli Fiş Görüntülerinden Bozulmaya Duyarlı Restorasyon ile Anahtar Bilgi Çıkarımı*.

## Sonuçlar

SROIE test kümesi (347 fiş); her fişin bozulma üreteciyle üretilmiş tek bir bozuk kopyası (hafif / orta / ağır:
116 / 116 / 115). PSNR ve SSIM temiz görüntüye göre, CER korpus düzeyinde, alan F1 tam eşleşmeyle (mikro) hesaplanır.

| Koşul | Açıklama | PSNR | SSIM | CER | Alan F1 |
|---|---|---|---|---|---|
| A0 | Temiz görüntü (üst sınır) | – | – | 0,153 | 0,565 |
| A1 | Bozuk görüntü, restorasyon yok | 11,39 | 0,614 | 0,428 | 0,333 |
| A2 | Hazır DocRes, üç görev her fişe sabit sırayla | 21,61 | 0,794 | 0,254 | 0,455 |
| A3 | Hazır DocRes, yalnızca sınıflandırıcının seçtiği görevler | 22,72 | 0,782 | **0,243** | **0,473** |
| A4 | A3 + fişlerle ince ayarlı DocRes (aynı görevler) | **26,12** | **0,821** | 0,245 | 0,467 |

Görev seçimi (A3) F1'i düşürmeden normal boyutlu fişlerde süreyi %37,5 kısaltır; A3–A2 F1 farkı küçüktür
(fiş düzeyinde bootstrap %95 GA [−0,003; 0,037]). İnce ayar (A4) PSNR'ı 3,4 dB artırır ama CER ve F1'de anlamlı
bir değişiklik sağlamaz; ağır bozulmada F1'i 0,341'den 0,372'ye çıkarır, hafif bozulmada düşürür.

Temel yöntemlerin tekrarı:

| Yöntem ve veri | Ölçüt | Makale | Bu depo |
|---|---|---|---|
| LayoutLM-BASE, SROIE (referans metin) | F1 | 0,9438 | 0,940 |
| DocRes, RealDAE (görünüm iyileştirme, 150 test) | PSNR / SSIM | 24,65 / 0,9219 | 24,66 / 0,9220 |
| DocRes, TDD (bulanıklık giderme, 1600 test) | PSNR / SSIM | 27,35 / 0,9723 | 27,37 / 0,9727 |

Restorasyon süresi (saniye/fiş, ortanca, tek GPU, 12 GB):

| Görüntü boyutu | A2 | A3 |
|---|---|---|
| Uzun kenar < 1536 px | 1,02 | 0,70 |
| Uzun kenar ≥ 1536 px, ≤ 4 MP | 14,13 | 8,78 |
| 600 dpi tarama (> 10 MP) | 83,5 | 79,5 |

Grup bazında dökümler (şiddet, bozulma türü ve sayısı), sınıflandırıcı başarımı ve istatistiksel testler
`docs/SONUCLAR.md` dosyasındadır. O dosya `scripts/make_results_md.py` ile deney çıktılarından üretilir.

Yalnızca bulanıklık taşıyan bir test fişi. A2 gereksiz gölge ve görünüm adımlarını da uyguladığı için başlık bandını
koyulaştırıyor; A3 yalnızca bulanıklık gidermeyi çalıştırıyor:

![Temiz, bozuk, A2 ve A3 çıktıları](docs/ornek_A2_A3.jpg)

## Kurulum

Windows 11 ve Python 3.12 ile denendi. Komutlar depo kökünde çalıştırılır.

1. Sanal ortam:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. PyTorch. RTX 50 serisi için CUDA 12.8 sürümü gerekir; GPU yoksa `--index-url` kısmını atlayın:
   ```
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   ```
3. Diğer paketler:
   ```
   pip install -r requirements.txt
   ```
4. Tesseract OCR 5 (İngilizce dil paketiyle):
   ```
   winget install --id UB-Mannheim.TesseractOCR -e
   ```
   Kurulum `C:\Program Files\Tesseract-OCR\` dışındaysa `tesseract.exe` yolunu `TESSERACT_CMD` ortam değişkeniyle verin.
5. DocRes kodu ve ağırlıkları ile ince ayarlı LayoutLM ağırlıkları:
   ```
   python scripts/download_models.py
   ```
   DocRes deposu sonuçların alındığı sürüme sabitlenerek `third_party/DocRes`'e klonlanır. LayoutLM ağırlıkları bu
   deponun Releases sayfasından `models/layoutlm`'e açılır. Sınıflandırıcı ağırlığı (`models/classifier_best.pt`,
   6 MB) depoda gelir. İnce ayarlı DocRes (A4, 61 MB) için `--a4` eklenir; ağırlık
   `restolayout_docres/checkpoints/docres_receipt.pkl`'e iner.

## Prototip

```
python app.py
```

Tarayıcıda `http://127.0.0.1:7860` açılır. Fotoğraf yüklenir ya da `examples/` altındaki örneklerden biri seçilir,
kip seçilir (RestoLayout / sabit üç görev / restorasyonsuz) ve "İşle"ye basılır. Ekranda önce/sonra görüntüsü,
bozulma olasılıkları, uygulanan görevler, adım süreleri ve çıkarılan alanlar görünür. Alanlar düzeltilip
"Onayla ve kaydet" ile `data/fisler.db`'ye yazılır; "Kayıtlar" sekmesinden CSV indirilebilir. Veritabanı modelin
ilk çıktısını da saklar; kullanıcının düzeltme yapıp yapmadığı `user_edited` sütunundadır.

Prototip hız için uzun kenarı 1500 pikseli aşan fotoğrafları küçültür (deneyler tam çözünürlükte yapılır).
Test kümesinden 24 fişte toplam süre ortalama 2,6 sn, en fazla 3,8 sn oldu (restorasyon, OCR ve alan çıkarımı dahil).
40 fişte bu küçültmenin alan F1'ini düşürmediği ayrıca denetlendi (0,549; tam çözünürlükte 0,541).

## Veri

SROIE [3] kullanılır: 626 eğitim ve 347 test fişi. Takımın doğrulama kümesi eğitim fişlerinden ayrılmış 100 fiştir
(`splits/val_takim.txt`); kalan 526 fiş LayoutLM'in ve DocRes ince ayarının eğitiminde kullanılır. Sınıflandırıcı aynı
büyüklükte ayrı bir bölmeyle eğitildi (`classifier_training/`). Test fişleri hiçbir eğitimde kullanılmaz.
Bölmenin nasıl yapıldığı ve kopya fişlerin listesi: [`docs/VERI.md`](docs/VERI.md).

1. SROIE arşivini (görüntüler, kelime kutuları ve BIO etiketleri) indirip `data/indirilen/` altına açın:
   https://drive.google.com/file/d/1ZyxAw1d-9UvhgNLGRvsJK4gBCMf0VpGD
   (Hugging Face'teki `darentang/sroie` veri kümesinin kullandığı arşiv.)
2. Test alanlarını indirin:
   ```
   curl -L -o data/indirilen/donut_test_metadata.jsonl https://huggingface.co/datasets/podbilabs/sroie-donut/resolve/main/test/metadata.jsonl
   ```
3. Deney düzenini kurun (temiz test ve doğrulama görüntüleri, CER ve alan GT'si):
   ```
   python scripts/prepare_data.py --sroie data/indirilen/sroie --donut data/indirilen/donut_test_metadata.jsonl --out data
   ```
4. Bozuk test ve doğrulama kümeleri (tohum 2026, deterministik):
   ```
   python scripts/make_degraded.py --src data/A0_test --dst data/A1_test --mode eval
   python scripts/make_degraded.py --src data/A0_val  --dst data/A1_val  --mode eval
   ```
   Bozulma üretecinin ayrıntıları: `docs/BOZULMA_BENIOKU.md`.

   ![Bozulma türleri ve şiddetleri](docs/sekil_bozulmalar.png)

## Deneyleri yeniden üretme

```
# A2 ve A3 restorasyonu (log.csv: sınıflandırıcı olasılıkları ve A3'ün seçtiği görevler)
python scripts/run_restoration.py --data data/A1_test --out data/restored_test

# A4: ince ayarlı DocRes, A3'ün görevleriyle (ağırlık: python scripts/download_models.py --a4)
python scripts/run_a4.py --data data/A1_test --a3_log data/restored_test/log.csv --ckpt restolayout_docres/checkpoints/docres_receipt.pkl --out data/restored_test

# PSNR / SSIM
python scripts/eval_restoration.py --ref data/A0_test --manifest data/A1_test/manifest.csv --cond A1=data/A1_test --cond A2=data/restored_test/A2 --cond A3=data/restored_test/A3 --cond A4=data/restored_test/A4 --out data/restored_test

# OCR: bütün koşullar, aynı protokol (uzun kenarı 3508 pikseli aşan 600 dpi taramalar 300 dpi'ye indirilir)
python scripts/run_ocr.py --images data/A0_test            --out data/ocr_test_300dpi/A0 --max_side 3508
python scripts/run_ocr.py --images data/A1_test            --out data/ocr_test_300dpi/A1 --max_side 3508
python scripts/run_ocr.py --images data/restored_test/A2   --out data/ocr_test_300dpi/A2 --max_side 3508
python scripts/run_ocr.py --images data/restored_test/A3   --out data/ocr_test_300dpi/A3 --max_side 3508
python scripts/run_ocr.py --images data/restored_test/A4   --out data/ocr_test_300dpi/A4 --max_side 3508

# CER
python scripts/cer_table.py --gt data/sroie_gt/test_box --manifest data/A1_test/manifest.csv --cond A0=data/ocr_test_300dpi/A0 --cond A1=data/ocr_test_300dpi/A1 --cond A2=data/ocr_test_300dpi/A2 --cond A3=data/ocr_test_300dpi/A3 --cond A4=data/ocr_test_300dpi/A4 --out data/ocr_test_300dpi

# LayoutLM ince ayarı (indirilen ağırlıkları kullanmak yerine) ve alan F1
python scripts/train_layoutlm.py --sroie data/indirilen/sroie --val splits/val_takim.txt --out models/layoutlm
python scripts/eval_kie.py --gt data/sroie_gt/test_fields.json --manifest data/A1_test/manifest.csv --cond A0=data/ocr_test_300dpi/A0 --cond A1=data/ocr_test_300dpi/A1 --cond A2=data/ocr_test_300dpi/A2 --cond A3=data/ocr_test_300dpi/A3 --cond A4=data/ocr_test_300dpi/A4 --out data/kie_test/layoutlm --backend layoutlm
python scripts/eval_kie.py --gt data/sroie_gt/test_fields.json --manifest data/A1_test/manifest.csv --cond A0=data/ocr_test_300dpi/A0 --cond A1=data/ocr_test_300dpi/A1 --cond A2=data/ocr_test_300dpi/A2 --cond A3=data/ocr_test_300dpi/A3 --cond A4=data/ocr_test_300dpi/A4 --out data/kie_test/kural --backend rule

# Süre ölçümü (her fişte önce ölçülmeyen bir ısınma geçişi; A2 ve A3 sırası fişten fişe değişir)
python scripts/time_restoration.py --data data/A1_test --out data/restored_test/sure_sicak.csv

# Tüm tablolar ve makale grafikleri (Türkçe ve İngilizce)
python scripts/make_results_md.py --root data --out docs/SONUCLAR.md
python scripts/make_paper_figures.py --root data --out paper
```

Temel yöntemlerin tekrarı:

```
# LayoutLM: SROIE testinde referans kelime ve kutularla alan F1 (makaledeki koşul)
python scripts/eval_layoutlm_gt.py --sroie data/indirilen/sroie --fields data/sroie_gt/test_fields.json --out data/kie_test/layoutlm_gt.json

# DocRes: RealDAE test bölmesi (task_bleed_test, task_color_test, task_shadow_test klasörlerindeki 150 çift tek klasörde)
python scripts/eval_docres_benchmark.py --data data/realdae_eval --dataset realdae --out data/docres_realdae.csv
```

RealDAE, GCDRNet deposundaki (https://github.com/ZZZHANG-jx/GCDRNet) bağlantıdan indirilir. TDD'nin resmî indirme
sayfasına erişilemediği için TDD tekrarı herkese açık bir kopyada, DocRes'in resmî değerlendirme koduyla
`restolayout_docres/reproduce_docres.py --dataset tdd --mode official` ile yapıldı (veri: `restolayout_docres/scripts_dl/fetch_repro.py`).

DocRes'in fişlerle ince ayarı (A4) `restolayout_docres/finetune_docres.py` ile yapıldı (1500 adım, tek bozulmalı çiftler,
L1 kaybı; ayrıntı ve eğitim günlüğü: `restolayout_docres/README.md`, `restolayout_docres/sonuclar/`).

Bozulma sınıflandırıcısının eğitimi `classifier_training/` altındadır (ayrı README).

## Depo yapısı

| Yol | İçerik |
|---|---|
| `restolayout/degrade.py` | Bozulma üreteci: hareket/odak bulanıklığı, düşük ışık, gölge; üç şiddet; yazı boyuna göre ölçekli |
| `restolayout/siniflandirici.py` | Sınıflandırıcı çıkarımı: `predict(img)` görev listesi, `predict_proba(img)` |
| `restolayout/restore.py` | DocRes sarmalayıcı: `restore(img, tasks)`; çok büyük görüntülerde bulanıklık giderme parçalı yapılır |
| `restolayout/ocr.py` | Tesseract: kelime, kutu ve güven skoru |
| `restolayout/layoutlm_kie.py`, `restolayout/kie.py` | LayoutLM ile alan çıkarımı; kural tabanlı karşılaştırma yöntemi |
| `restolayout/postprocess.py` | Tarih ve tutar biçimlendirme |
| `restolayout/pipeline.py` | Uçtan uca hat: `process(img, mode)` |
| `restolayout/db.py` | SQLite şeması ve CSV dışa aktarma |
| `restolayout/metrics.py` | PSNR, SSIM, CER, alan F1 |
| `scripts/` | Veri hazırlığı, deneyler, değerlendirme, tablolar |
| `scripts/run_a4.py` | A4 koşulu: ince ayarlı ağırlık + A3'ün görevleri, A2/A3 ile aynı çıkarım protokolü |
| `classifier_training/` | Sınıflandırıcının eğitimi ve değerlendirmesi |
| `restolayout_docres/` | DocRes tekrarı (TDD, RealDAE), fişlerle ince ayar (A4), 8 GB GPU'ya uyarlanmış çıkarım (ayrı README) |
| `app.py` | Gradio prototipi |

## Bilinen sınırlılıklar

- Bozulmalar yapaydır; gerçek fiş fotoğraflarındaki başarım ayrıca ölçülmedi.
- DocRes'in gölge ve görünüm görevleri büyük görüntüleri 1600×1600'e ölçekleyip tek geçişte işler. Bu geçiş yaklaşık
  11 GB GPU belleği ister; 12 GB'lık kartta sistem belleğine taşar ve yavaşlar.
- Alan F1 tam eşleşmeyle hesaplanır; OCR'ın tek karakterlik hatası (ör. `193,00` / `193.00`) alanı yanlış sayar.
- SROIE'nin resmî bölmesinde 7 test fişinin eğitim/doğrulama fişleri arasında farklı adla birebir kopyası var; bu fişler
  çıkarılınca sonuçlar değişmiyor (A3 F1 0,473; A4 PSNR 26,11 dB).
- İnce ayar piksel düzeyinde L1 ile yapıldı ve model doğrulama PSNR'ına göre seçildi; görüntü kalitesindeki artış OCR'a yansımadı.

## Takım

| Üye | Katkı |
|---|---|
| Hayati Telci | Bozulma üreteci, prototip ve veritabanı, deney ve değerlendirme betikleri |
| Ali Berk Korkmaz | Bozulma sınıflandırıcısı (eğitim ve değerlendirme), OCR modülü, ölçütler, istatistik ve grafikler |
| Sefa Ballı | Veri bölmeleri ve test kümesi, LayoutLM ile alan çıkarımı |
| Muhammet Yusuf Kaydın | DocRes tekrarı (TDD, RealDAE), fişlerle ince ayar (A4), `restolayout_docres/` |

## Kaynaklar

1. J. Zhang, D. Peng, C. Liu, P. Zhang, L. Jin. DocRes: A Generalist Model Toward Unifying Document Image Restoration Tasks. CVPR 2024. arXiv:2405.04408
2. Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, M. Zhou. LayoutLM: Pre-training of Text and Layout for Document Image Understanding. KDD 2020. arXiv:1912.13318
3. Z. Huang vd. ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction. ICDAR 2019.

## Lisans

Bu depodaki kod MIT lisanslıdır (`LICENSE`). DocRes (MIT) ayrı olarak indirilir. SROIE yalnızca araştırma amaçlı
kullanılabilir ve depoya dahil edilmemiştir; `examples/` altındaki dört bozuk örnek SROIE fişlerinden üretilmiştir.
