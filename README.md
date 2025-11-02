# ML Iris Classifier 🧠🌸

Bu proje, sklearn'in meşhur **Iris** veri seti üzerinde basit bir makine öğrenmesi sınıflandırıcısı (RandomForest) eğitir.  

## Özellikler
- sklearn'in hazır iris datasını kullanır
- Eğitim / doğrulama ayrımı yapar
- Accuracy çıktısı verir
- Eğitilen modeli `models/model.pkl` dosyasına kaydeder
- Sonradan tek satır veriyle tahmin yapılabilir

## Kurulum

```bash
git clone https://github.com/kullanici-adi/ml-iris-classifier.git
cd ml-iris-classifier
pip install -r requirements.txt
```

## Eğitme

```bash
python -m src.train
```

Çıktı örneği:
```text
Train accuracy: 1.00
Test accuracy: 0.97
Model saved to models/model.pkl
```

## Tahmin

```bash
python -m src.predict --features 5.1 3.5 1.4 0.2
```

Çıktı örneği:
```text
Predicted class: setosa
```
