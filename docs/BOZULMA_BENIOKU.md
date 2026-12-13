# Bozulma üreteci

SROIE'deki temiz fişlere kontrollü bozulma ekleyip bozuk–temiz görüntü çiftleri ve etiket dosyası (`manifest.csv`) üretir.
Kod: `restolayout/degrade.py`, komut satırı: `scripts/make_degraded.py`.

| Tür | Nasıl üretilir |
|---|---|
| `blur` | hareket bulanıklığı (çizgi çekirdeği, rastgele açı) ya da odak bulanıklığı (disk çekirdeği) |
| `lowlight` | karartma + gama + sensör gürültüsü + hafif sıcak ışık tonu |
| `shadow` | fişin yazılı bölgesine bir kenardan giren, yumuşak kenarlı gölge |

- Şiddet: `hafif` / `orta` / `agir`. Bulanıklık miktarı piksel olarak değil, fişteki ortanca yazı yüksekliğine göre
  ölçeklenir. SROIE'de görüntü genişliği 443 ile 4961 piksel arasında değiştiği için bu ölçekleme sayesinde aynı şiddet
  her fişte benzer okunabilirlik kaybı verir.
- Birden fazla bozulma şu sırayla uygulanır: gölge → bulanıklık → düşük ışık.
- Geometri değişmez (boyut değiştirme, döndürme, kırpma yok). SROIE'deki kelime kutuları ve alan etiketleri bozuk
  görüntüde de geçerlidir; dosya adları korunur.
- Aynı tohumla (`--seed 2026`, varsayılan) yeniden çalıştırıldığında birebir aynı görüntüler çıkar.

## Kullanım

```
# Doğrulama / test (A1 koşulu): her fişin tek bozuk kopyası, dosya adı aynı
python scripts/make_degraded.py --src data/A0_val  --dst data/A1_val  --mode eval
python scripts/make_degraded.py --src data/A0_test --dst data/A1_test --mode eval

# Restorasyon modelinin ince ayarı için: her fiş ve her tür için tek bozulmalı kopya
python scripts/make_degraded.py --src data/A0_train --dst data/deg_train_single --mode single

# Sınıflandırıcı eğitimi için: her fiş için 3 kopya, 0-3 bozulma ("bozulma yok" dahil)
python scripts/make_degraded.py --src data/A0_train --dst data/deg_train_multi --mode multi --copies 3

# Örnek şekil (docs/sekil_bozulmalar.png)
python scripts/preview_degradations.py --image data/A0_val/X51005200938.jpg --out docs/sekil_bozulmalar.png --crop 0.30 0.50 --seed 11 --no_title
```

## Kipler

| Kip | Ne üretir |
|---|---|
| `eval` | Her fişe tek kopya. 7 bozulma kombinasyonu ve 3 şiddet fişlere dengeli dağıtılır. Tüm koşullar (A1–A3) bu sabit görüntülerle karşılaştırılır. |
| `single` | Her fiş × 3 tür için tek bozulmalı kopya. Ad: `<fiş>__<tür>_<şiddet>_<k>.jpg`; temiz karşılığı `source` sütunundadır. |
| `multi` | Her fiş için 3 kopya, 8 kombinasyon (hiç bozulma yok dahil). Ad: `<fiş>__m<k>.jpg`. |

## manifest.csv sütunları

| Sütun | Anlamı |
|---|---|
| `file` | bozuk görüntünün adı |
| `source` | temiz kaynak görüntü |
| `blur`, `lowlight`, `shadow` | 0/1 etiketler (sınıflandırıcının hedefi) |
| `n_types` | uygulanan bozulma sayısı |
| `severity` | hafif / orta / agir (bozulma yoksa boş) |
| `blur_kind` | motion / defocus |
| `char_h` | ölçülen ortanca yazı yüksekliği (piksel) |
| `seed` | o görüntünün tohumu |
| `params` | uygulanan bütün parametreler (JSON) |

DocRes görev eşlemesi: `shadow` → deshadowing, `lowlight` → appearance, `blur` → deblurring.

## Notlar

- Bölme (eğitim / doğrulama / test) klasör düzeyinde yapılır; aynı fişin kopyaları farklı bölmelere düşmez.
- SROIE'de içeriği birebir aynı birkaç fiş vardır (ör. doğrulama kümesinde `X51005268262.jpg` = `X51005301659.jpg`).
  Betik bunları uyarı olarak yazar; veri kümesine dokunulmamıştır.
