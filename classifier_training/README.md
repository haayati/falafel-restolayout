# Bozulma sınıflandırıcısının eğitimi

Bu klasör, hattın ilk adımındaki çok etiketli bozulma sınıflandırıcısını (MobileNetV3-Small; bulanıklık / düşük ışık /
gölge) eğiten ve değerlendiren kodu içerir. Kod Ali Berk'e aittir ve kendi çalışma paketinden değiştirilmeden alınmıştır;
bu yüzden ana paketten bağımsızdır ve komutlar bu klasörün içinden çalıştırılır.

Eğitilmiş ağırlık ve doğrulamada seçilen karar eşiği (0,30) depoda `models/classifier_best.pt` olarak bulunur;
hattın kullandığı çıkarım kodu `restolayout/siniflandirici.py`'dir.

## Dosyalar

| Dosya | İşlev |
|---|---|
| `degrade.py` | Eğitim sırasında her epoch'ta rastgele bozulma (bulanıklık, düşük ışık, gölge; üç şiddet) üretir |
| `make_dataset.py` | SROIE eğitim fişlerini 526 / 100 böler (`data_restolayout/splits.json`, tohum 42) ve doğrulama/test için sabit bozuk kopyalar üretir |
| `train_classifier.py` | Sınıflandırıcıyı eğitir; eşiği doğrulamada makro F1'e göre seçer, `runs/classifier/best.pt` yazar |
| `eval_classifier.py` | Kendi bozuk test setinde değerlendirme |
| `eval_hayati.py` | Takımın ortak bozuk setinde (ör. `A1_test`, `manifest.csv` ile) değerlendirme |
| `manifest_to_meta.py`, `analyze_ocr.py` | OCR hatasını şiddet / tür / bozulma sayısına göre ayırma |
| `make_figures.py` | Makaledeki sınıflandırıcı ve OCR grafikleri (Türkçe ve İngilizce) |

## Çalıştırma

```
cd classifier_training
python make_dataset.py --sroie_train ../data/indirilen/sroie/train/images --sroie_test ../data/indirilen/sroie/test/images --out data/restolayout
python train_classifier.py --data data/restolayout --epochs 25
python eval_classifier.py --data data/restolayout --ckpt runs/classifier/best.pt
python eval_hayati.py --dir ../data/A1_test --ckpt runs/classifier/best.pt
python make_figures.py --lang tr
```

Not: Sınıflandırıcı kendi üretecinin (`degrade.py`) bozulmalarıyla eğitildi ve takımın ortak üretecinin
(`restolayout/degrade.py`) ürettiği `A1_test` setinde yeniden eğitilmeden test edildi. Takımın doğrulama fişleri
(`splits/val_takim.txt`) buradaki 526'lık eğitim bölmesinin içinde kaldığından sınıflandırıcı için yalnızca test
sonucu raporlanır.
