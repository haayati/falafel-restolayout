# RestoLayout — deney sonuçları (A1_test, 347 fiş)

Koşullar: A0 temiz · A1 bozuk (restorasyonsuz) · A2 üç görev sabit sırayla (gölge → görünüm → bulanıklık) · A3 RestoLayout (sınıflandırıcının seçtiği görevler) · A4 A3 + fişlerle ince ayarlı DocRes (aynı görevler).

OCR protokolü: uzun kenarı 3508 px'i aşan görüntüler (600 dpi taramalar) OCR'dan önce A4-300 dpi'ye küçültülür + 3×3 ortanca süzgeç; bütün koşullara aynen uygulanır. GT: SROIE test kutu/metin (CER) ve alanlar (F1), herkese açık kaynak.

## 1. Restorasyon kalitesi (PSNR dB / SSIM, temiz görüntüye göre, ortalama)

| Grup | n | A1 PSNR | A2 PSNR | A3 PSNR | A4 PSNR | A1 SSIM | A2 SSIM | A3 SSIM | A4 SSIM |
|---|---|---|---|---|---|---|---|---|---|
| Tümü | 347 | 11,39 | 21,61 | 22,72 | 26,12 | 0,614 | 0,794 | 0,782 | 0,821 |
| Hafif | 116 | 14,66 | 24,40 | 24,36 | 27,09 | 0,765 | 0,920 | 0,911 | 0,916 |
| Orta | 116 | 10,67 | 22,07 | 23,86 | 27,29 | 0,600 | 0,867 | 0,842 | 0,846 |
| Ağır | 115 | 8,82 | 18,34 | 19,89 | 23,95 | 0,475 | 0,594 | 0,590 | 0,701 |
| 1 tür | 150 | 15,45 | 23,74 | 26,96 | 30,60 | 0,748 | 0,870 | 0,871 | 0,889 |
| 2 tür | 148 | 9,39 | 21,18 | 20,73 | 23,71 | 0,561 | 0,782 | 0,758 | 0,798 |
| 3 tür | 49 | 4,98 | 16,39 | 15,70 | 19,66 | 0,361 | 0,601 | 0,582 | 0,682 |
| Yalnız bulanıklık | 50 | 22,57 | 21,62 | 26,10 | 30,51 | 0,847 | 0,905 | 0,933 | 0,956 |
| Yalnız düşük ışık | 50 | 5,45 | 23,06 | 21,54 | 25,52 | 0,425 | 0,761 | 0,695 | 0,720 |
| Yalnız gölge | 50 | 18,33 | 26,55 | 33,25 | 35,77 | 0,971 | 0,944 | 0,984 | 0,990 |

A3–A2 eşleştirilmiş Wilcoxon (tümü): PSNR p < 0,001, SSIM p 0,014. A3'ün A2'den yüksek olduğu fiş oranı: PSNR %57, SSIM %56.

A4–A3 eşleştirilmiş Wilcoxon (tümü): PSNR p < 0,001, SSIM p < 0,001; A4'ün A3'ten yüksek olduğu fiş oranı: PSNR %90.

## 2. OCR karakter hata oranı (Tesseract 5.4, psm 6; korpus CER, parantezde fiş ortancası; düşük iyi)

| Grup | n | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|---|
| Tümü | 347 | 0,153 (0,101) | 0,428 (0,351) | 0,254 (0,142) | 0,243 (0,139) | 0,245 (0,145) |
| Hafif | 116 | 0,132 (0,099) | 0,256 (0,198) | 0,132 (0,100) | 0,130 (0,102) | 0,136 (0,102) |
| Orta | 116 | 0,167 (0,107) | 0,416 (0,371) | 0,186 (0,137) | 0,192 (0,137) | 0,225 (0,147) |
| Ağır | 115 | 0,162 (0,102) | 0,615 (0,670) | 0,446 (0,326) | 0,410 (0,285) | 0,375 (0,263) |
| 1 tür | 150 | 0,163 (0,098) | 0,319 (0,239) | 0,172 (0,116) | 0,157 (0,105) | 0,176 (0,109) |
| 2 tür | 148 | 0,151 (0,103) | 0,470 (0,405) | 0,264 (0,164) | 0,251 (0,167) | 0,246 (0,159) |
| 3 tür | 49 | 0,132 (0,100) | 0,623 (0,652) | 0,460 (0,271) | 0,471 (0,288) | 0,437 (0,217) |
| Yalnız bulanıklık | 50 | 0,175 (0,107) | 0,446 (0,408) | 0,200 (0,116) | 0,170 (0,101) | 0,192 (0,109) |
| Yalnız düşük ışık | 50 | 0,175 (0,095) | 0,234 (0,137) | 0,175 (0,127) | 0,154 (0,129) | 0,188 (0,136) |
| Yalnız gölge | 50 | 0,140 (0,090) | 0,272 (0,246) | 0,140 (0,093) | 0,144 (0,095) | 0,147 (0,096) |

A3–A2 eşleştirilmiş Wilcoxon (fiş CER'i): p 0,106; A3–A1: p < 0,001; A4–A3: p 0,994.

## 3a. Alan çıkarımı mikro F1 — LayoutLM (ana) (yüksek iyi)

| Grup | n | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|---|
| Tümü | 347 | 0,565 | 0,333 | 0,455 | 0,473 | 0,467 |
| Hafif | 116 | 0,581 | 0,441 | 0,563 | 0,578 | 0,555 |
| Orta | 116 | 0,559 | 0,316 | 0,460 | 0,479 | 0,462 |
| Ağır | 115 | 0,554 | 0,214 | 0,321 | 0,341 | 0,372 |
| Yalnız bulanıklık | 50 | 0,503 | 0,301 | 0,463 | 0,497 | 0,476 |
| Yalnız düşük ışık | 50 | 0,544 | 0,473 | 0,534 | 0,561 | 0,508 |
| Yalnız gölge | 50 | 0,581 | 0,474 | 0,563 | 0,585 | 0,583 |
| alan: company |  | 0,523 | 0,319 | 0,435 | 0,440 | 0,439 |
| alan: date |  | 0,779 | 0,492 | 0,665 | 0,673 | 0,669 |
| alan: address |  | 0,332 | 0,111 | 0,192 | 0,219 | 0,213 |
| alan: total |  | 0,631 | 0,434 | 0,548 | 0,571 | 0,561 |

A3–A2: F1 farkı 0,017, fiş düzeyinde bootstrap %95 GA [-0,003; 0,037]; McNemar 94/67, p 0,040.
A4–A3: F1 farkı -0,006, fiş düzeyinde bootstrap %95 GA [-0,027; 0,015]; McNemar 94/103, p 0,569.
A3–A1: F1 farkı 0,139, fiş düzeyinde bootstrap %95 GA [0,109; 0,170]; McNemar 283/59, p < 0,001.

## 3b. Alan çıkarımı mikro F1 — Kural tabanlı (karşılaştırma) (yüksek iyi)

| Grup | n | A0 | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|---|
| Tümü | 347 | 0,462 | 0,255 | 0,381 | 0,393 | 0,381 |
| Hafif | 116 | 0,470 | 0,355 | 0,466 | 0,472 | 0,455 |
| Orta | 116 | 0,471 | 0,247 | 0,414 | 0,428 | 0,391 |
| Ağır | 115 | 0,445 | 0,153 | 0,252 | 0,270 | 0,290 |
| Yalnız bulanıklık | 50 | 0,396 | 0,210 | 0,398 | 0,432 | 0,377 |
| Yalnız düşük ışık | 50 | 0,458 | 0,388 | 0,433 | 0,463 | 0,429 |
| Yalnız gölge | 50 | 0,496 | 0,366 | 0,459 | 0,486 | 0,470 |
| alan: company |  | 0,351 | 0,173 | 0,291 | 0,295 | 0,297 |
| alan: date |  | 0,787 | 0,505 | 0,702 | 0,708 | 0,691 |
| alan: address |  | 0,208 | 0,044 | 0,101 | 0,128 | 0,099 |
| alan: total |  | 0,531 | 0,380 | 0,482 | 0,490 | 0,482 |

A3–A2: F1 farkı 0,012, fiş düzeyinde bootstrap %95 GA [-0,005; 0,028]; McNemar 70/54, p 0,178.
A4–A3: F1 farkı -0,012, fiş düzeyinde bootstrap %95 GA [-0,032; 0,007]; McNemar 71/86, p 0,264.
A3–A1: F1 farkı 0,138, fiş düzeyinde bootstrap %95 GA [0,112; 0,163]; McNemar 246/49, p < 0,001.

## 4. Bozulma sınıflandırıcısı (A1_test, eşik 0,30; A3 görev seçimi bu eşikle yapıldı)

| Tür | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| Bulanıklık | 0,804 | 0,914 | 0,856 |
| Düşük ışık | 1,000 | 0,929 | 0,963 |
| Gölge | 0,989 | 0,954 | 0,972 |

Makro F1 0,930; görev kümesi tam doğru: %77,5. Ortanca sınıflandırma süresi 23 ms.

## 5. Restorasyon süresi (sn/fiş, ortanca; RTX 5070 12 GB, fp16)

| Boyut sınıfı | ölçülen fiş | A2 | A3 | kaynak |
|---|---|---|---|---|
| Küçük (uzun kenar < 1536 px) | 28 | 1,02 | 0,70 | adil ölçüm |
| Orta (≥ 1536 px, ≤ 4 MP) | 62 | 14,13 | 8,78 | adil ölçüm |
| Büyük tarama (> 10 MP) | 52 | 83,5 | 79,5 | ilk koşu günlüğü |

Not: DocRes tek ileri geçişte 1536² girdide 10,0 GB, 1600² girdide 10,9 GB tepe bellek ister; 12 GB kartta (masaüstü ~1,9 GB tutar) uzun kenarı ≥ 1536 px olan fişlerde sürücü sistem RAM'ine taşar ve süre ~4 kat artar. Büyük taramalarda süreyi bulanıklık giderme (parçalı) belirler; neredeyse hepsinde gerektiği için A3 kazancı küçüktür.
