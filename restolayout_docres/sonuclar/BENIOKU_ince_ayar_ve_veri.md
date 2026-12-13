# İnce ayar ve veri ayrımı (Muhammet Yusuf)

## Hangi fişler
- Eğitim: `train_526.txt` (splits.json'daki "train", rth/sroie-2019-v2@ede4bd3). Bu 526 temiz fiş;
  bozuk-temiz çiftler Hayati'nin üreteciyle (bozulma_ureteci_v1) her adımda yeniden üretildi.
- Doğrulama: Hayati'nin `deg_val_single` seti (val 100 fiş × 3 tür = 300), dengeli 45'lik alt kümesi.
- Test fişleri (`test_347.txt`) ince ayarda KULLANILMADI. Adlar arasında kesişim yok (train∩val = 0, train∩test = 0).

## Dikkat: SROIE'nin kendi kopyaları (içerik olarak birebir aynı, farklı adlı dosyalar; MD5 ile bulundu)
| Eğitim | Diğer bölme |
|---|---|
| X51005453729 | test X51009453729 |
| X51006328913 | test X51006329388 |
| X51007135247 | test X51006401853 |
| X51006008095 | test X51009008095 |
| X51005568881 | test X51009568881 |
| X51006329399 | test X51006328937 |
| X51005453804 | val X51009453804 |
| X51009453801 | val X51005453801 |
| X51005301661 | val X51005303661 |
| (val) X51006332575 | test X51006328967 |

Yani 6 test fişinin temiz görüntüsü ince ayarda (farklı adla) görüldü. Etkisi ihmal edilebilir:

| Koşul | PSNR 347 | PSNR 341 (6 kopya hariç) | SSIM 347 | SSIM 341 |
|---|---|---|---|---|
| A1 | 11,390 | 11,402 | 0,617 | 0,617 |
| A2 | 21,563 | 21,563 | 0,795 | 0,794 |
| A3 | 22,829 | 22,792 | 0,779 | 0,778 |
| A4 | 26,353 | 26,335 | 0,819 | 0,819 |

A4 − A3: 347 fişte +3,52 dB / +0,040; 341 fişte +3,54 dB / +0,042.
Öneri: F1'i de 341 fişte ayrıca verin (bu 6 id'yi çıkarın) ve sınırlılıklarda bir cümleyle belirtin.

## İnce ayarın tam komutu (Modal, NVIDIA L40S)
```
python -u finetune_docres.py --degrader hayati_adapter:degrade --workers 8 --steps 1500 --eval-every 250 \
    --val-clean data/A0_val --val-a1 data/deg_val_single --val-meta data/deg_val_single/manifest.csv \
    --out checkpoints/docres_receipt.pkl
```
Varsayılandan farklı olanlar yalnızca `--steps 1500` (varsayılan 3000) ve `--workers 8` (veri yükleyici
işlem sayısı; yöntemi değiştirmez). Diğerleri varsayılan: batch 4, 256×256 yama, lr 2e-5, AdamW wd 5e-4,
kosinüs (lr/20'ye), fp16, gradyan kırpma 1.0, L1, seed 42, val-limit 45, patience 4, max-pixels 1.2 MP.
Erken durdurma tetiklenmedi; en iyi doğrulama PSNR'ı son adımda (1500) alındı.

## Dosyalar
- `docres_receipt_log.csv`: her 250 adımda train L1, val PSNR/SSIM, tür bazında PSNR, lr, geçen süre (sn)
- `meta.csv`, `psnr_ssim_A1_A4.csv`, `SUMMARY.md`: A1–A4 sonuçları (347 test)
- `repro/tdd_official.{json,csv}`, `repro/realdae_ours.{json,csv}`: DocRes tekrarı (görüntü başına + özet)
- `train_526.txt`, `val_100.txt`, `test_347.txt`: fiş id listeleri
