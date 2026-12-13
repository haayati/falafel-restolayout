# Yusuf — DocRes sonuçları (otomatik özet)

## Onarım süresi (116 fişlik alt küme, NVIDIA L40S, sınıflandırıcı dahil, sn/fiş)

| Koşul | ortalama | medyan | toplam |
|---|---|---|---|
| A2 | 3.20 | 1.53 | 371 |
| A3 | 2.67 | 0.77 | 309 |
| A4 | 2.67 | 0.78 | 310 |

A3, A2'ye göre **%16.6** daha kısa (Hedef 5: ≥ %25 → TUTMADI).
A2, A3 ve A4 aynı koşuda, aynı fişlerde, her fiş için art arda ölçüldü.

A3'te sınıflandırıcının restorasyonu atladığı fiş: 0. Ortalama görev sayısı A3: 1.73 (A2: 3).

## PSNR / SSIM (A0 temiz görüntüye göre; SSIM gri)  — `results/final/psnr_ssim_A1_A4.csv`

| condition   |    psnr |   ssim |
|:------------|--------:|-------:|
| A1          | 11.3898 | 0.6171 |
| A2          | 21.5632 | 0.7954 |
| A3          | 22.8294 | 0.7788 |
| A4          | 26.3531 | 0.8191 |

### PSNR, severity kırılımı

| severity   |    A1 |    A2 |    A3 |    A4 |
|:-----------|------:|------:|------:|------:|
| agir       |  8.82 | 18.73 | 20.54 | 24.11 |
| hafif      | 14.66 | 23.99 | 24.24 | 27.41 |
| orta       | 10.67 | 21.94 | 23.68 | 27.53 |

### PSNR, type kırılımı

| type                  |    A1 |    A2 |    A3 |    A4 |
|:----------------------|------:|------:|------:|------:|
| blur                  | 22.57 | 21.66 | 26.09 | 30.52 |
| blur+low_light        |  5.54 | 17.25 | 15.54 | 21.66 |
| blur+low_light+shadow |  4.98 | 17.03 | 16.35 | 19.52 |
| blur+shadow           | 17.38 | 23.76 | 25.69 | 28.72 |
| low_light             |  5.45 | 22.57 | 21.2  | 25.37 |
| low_light+shadow      |  5.34 | 22.27 | 20.81 | 21.68 |
| shadow                | 18.33 | 26.37 | 34.01 | 36.82 |

A4 − A3: PSNR +3.524 dB, SSIM +0.0403 (Hedef 6'nın görüntü kısmı; F1 Sefa'dan).

## DocRes ince ayarı (doğrulama: Hayati'nin deg_val_single alt kümesi)

Hazır model val PSNR 28.119 → en iyi 33.025 (adım 1500, +4.906 dB). Log: `results_modal/docres_receipt_log.csv`

|   step |   train_l1 |   val_psnr |   val_ssim |   psnr_blur |   psnr_low_light |   psnr_shadow |   lr |   sec |
|-------:|-----------:|-----------:|-----------:|------------:|-----------------:|--------------:|-----:|------:|
|      0 |   nan      |    28.119  |     0.8857 |      25.352 |           23.649 |        35.356 |    0 |   142 |
|    250 |     0.0198 |    31.2955 |     0.8872 |      28.722 |           27.741 |        37.424 |    0 |   308 |
|    500 |     0.0146 |    32.0706 |     0.894  |      29.087 |           28.682 |        38.443 |    0 |   456 |
|    750 |     0.0142 |    32.8901 |     0.9014 |      29.808 |           29.361 |        39.501 |    0 |   605 |
|   1000 |     0.0138 |    32.5654 |     0.9012 |      29.566 |           29.574 |        38.556 |    0 |   756 |
|   1250 |     0.0129 |    32.9466 |     0.8998 |      29.918 |           29.621 |        39.3   |    0 |   908 |
|   1500 |     0.0124 |    33.025  |     0.9    |      30.029 |           29.663 |        39.383 |    0 |  1058 |

## DocRes tekrarı (Hedef 2: makaleden en fazla 1 dB / 0,01 düşük)

| Veri seti | Kip | n | PSNR | SSIM | Makale | Fark | Hedef 2 | sn/görüntü |
|---|---|---|---|---|---|---|---|---|
| realdae | ours | 150 | 24.70 | 0.9134 | 24.65 / 0.9219 | +0.05 / -0.0085 | tuttu | 1.193 |
| tdd | official | 1600 | 27.36 | 0.9727 | 27.35 / 0.9723 | +0.01 / +0.0004 | tuttu | 0.025 |

Veri: TDD test (1600) Krek0204/Docres_eval_datasets, RealDAE test (150) FahNos/RealDAE (resmî OneDrive bağlantıları giriş istediği için Hugging Face kopyaları).
