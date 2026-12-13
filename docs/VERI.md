# Veri: SROIE, bölme ve yinelenen fişler

Bu belge projede kullanılan veriyi anlatır: SROIE'nin nereden ve hangi sürümüyle alındığını, 526 / 100 / 347 bölmesinin
nasıl yapıldığını, veri setinde bulunan yinelenen (kopya) fişleri ve depoda hangi dosyanın neyi tuttuğunu.
Veri hazırlama: Sefa BALLI.

## 1. Kaynak

- **Veri seti:** SROIE 2019 (ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction).
  Görev 3 (anahtar bilgi çıkarımı) alanları kullanılır: `company`, `date`, `address`, `total`.
- **İçerik:** Her fiş için görüntü, kelime düzeyinde metin ve kutular ile dört alanın resmî değerleri. Resmî bölme:
  **626 eğitim, 347 test**.
- **Fiş kimliği:** Görüntünün dosya adı (ör. `X00016469612`). Bütün listelerde ve sonuç dosyalarında bu ad kullanılır.

Depodaki kurulum adımları SROIE'yi README'deki kaynaklardan indirir (`darentang/sroie` arşivi ve
`podbilabs/sroie-donut` test alanları). Takımın doğrulama ve test bölmesi Hugging Face'teki
[`rth/sroie-2019-v2`](https://huggingface.co/datasets/rth/sroie-2019-v2) kopyasından (sabit commit
`ede4bd3cd7e687bd5580d0e3f52cda1b4e9bac1c`) hazırlandı. Fiş adları ve görüntüler iki kaynakta aynıdır;
`scripts/prepare_data.py` aynı deney görüntülerini birebir üretir.

## 2. Bölme: 526 eğitim / 100 doğrulama / 347 test

- **Test (347):** SROIE'nin resmî test kısmı, olduğu gibi. Hiçbir modelin eğitiminde ya da model / ayar seçiminde
  kullanılmamıştır.
- **Eğitim (526) ve doğrulama (100):** SROIE'nin 626 fişlik eğitim kısmı, fiş adlarına göre sıralanıp **seed 42** ile
  karıştırılmış (Python `random.Random(42).shuffle`); ilk 100 fiş doğrulama, kalan 526 fiş eğitim olmuştur.
- **Kontroller:** 626 / 347 sayıları ve eğitim ile test adlarının kesişmediği doğrulanmıştır.
- **Liste:** 100 doğrulama fişi `splits/val_takim.txt` dosyasındadır; eğitim kümesi, 626 eğitim fişinden bu 100 fiş
  çıkarılarak elde edilir.

Ekipteki kullanım:

| Kim / ne | Hangi fişler |
|---|---|
| LayoutLM eğitimi | Eğitim 526; model seçimi doğrulama 100 ile |
| DocRes ince ayarı (A4) | Eğitim 526; doğrulama 100 fişten üretilen tek bozulmalı görüntülerden 45'i |
| Bozulma sınıflandırıcısı | Aynı boyutta (526 / 100) ama farklı rastgele bir bölme; test fişleri kullanılmadı |
| A0–A4 deneyleri | Test 347 (temiz görüntüler ve her fişin tek bozuk kopyası, seed 2026) |

Ekip üyelerine temiz görüntüler bu bölmeye göre zip olarak dağıtılmıştır: `SROIE_train_526_temiz.zip`,
`SROIE_val_100_temiz.zip`, `SROIE_test_347_temiz.zip` (dosya adı = fiş adı, görüntüler parquet'tekiyle birebir aynı).

## 3. Yinelenen (kopya) fişler

`rth/sroie-2019-v2` sayfasında yinelenen görüntülerin ayıklandığı "bildiğim kadarıyla" kaydıyla belirtilse de, bütün
temiz görüntülerin **MD5 özetleri**
karşılaştırıldığında içeriği birebir aynı ama adı farklı **15 fiş çifti** bulunmuştur:

| Tür | Çift sayısı | Fişler |
|---|---|---|
| Eğitim – test | 6 | X51005453729 / X51009453729 · X51006328913 / X51006329388 · X51007135247 / X51006401853 · X51006008095 / X51009008095 · X51005568881 / X51009568881 · X51006329399 / X51006328937 |
| Doğrulama – test | 1 | X51006332575 / X51006328967 |
| Eğitim – doğrulama | 3 | X51005301661 / X51005303661 · X51005453804 / X51009453804 · X51009453801 / X51005453801 |
| Doğrulama – doğrulama | 1 | X51005268262 / X51005301659 |
| Eğitim – eğitim | 1 | X51006401723 / X51007135037 |
| Test – test | 3 | X51005268275 / X51005301666 · X51005447842 / X51009447842 · X510056849111 / X51005684949 |

Her çiftte ilk ad soldaki kümeye, ikinci ad sağdaki kümeye aittir.

- **Etkisi:** 7 test fişinin (6 eğitimde, 1 doğrulamada) içeriği eğitim ya da doğrulama sırasında görülmüştür.
- **Karar:** Bölme sonradan değiştirilmemiştir; sabit bölme bütün ekip tarafından kullanıldığı için değiştirmek
  sonuçları karşılaştırılamaz hâle getirirdi. Bunun yerine test sonuçları bu 7 fiş çıkarılarak ayrıca hesaplanmış ve
  sonuçların değişmediği görülmüştür (makale, Bölüm 4.3).
- **Yeniden üretmek için:** Temiz görüntülerin MD5 özetlerini hesaplayıp aynı özete sahip dosyaları gruplamak
  yeterlidir.

## 4. Depoda veriyle ilgili dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `splits/val_takim.txt` | 100 doğrulama fişinin adları |
| `scripts/prepare_data.py` | İndirilen SROIE'den deney düzenini kurar: 347 temiz test (`A0_test`) ve 100 temiz doğrulama (`A0_val`) görüntüsü, CER referansı (`sroie_gt/test_box`) ve alan F1 referansı (`sroie_gt/test_fields.json`) |
| `restolayout/degrade.py`, `scripts/make_degraded.py` | Bozulma üreteci ve bozuk test / doğrulama kümelerinin üretimi (seed 2026); ayrıntılar `docs/BOZULMA_BENIOKU.md` |
| `classifier_training/data_restolayout/splits.json` | Bozulma sınıflandırıcısının kendi (farklı) bölmesi; test fişleri aynı 347 fiştir |

Görüntüler, bozuk kopyalar ve model ağırlıkları boyutları nedeniyle depoda yoktur (`.gitignore`).
