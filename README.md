# 🕵️‍♂️ Sahte İş İlanı Tespiti (Fake Job Detector)

Doğal Dil İşleme (NLP) ve Makine Öğrenmesi yöntemleri kullanarak iş ilanlarının **gerçek** mi yoksa **sahte (dolandırıcılık amaçlı)** mı olduğunu tahmin eden uçtan uca bir veri bilimi ve web uygulaması projesidir.

## 🌐 Canlı Uygulama (Demo)
Uygulamayı doğrudan tarayıcı üzerinden test etmek için: https://fake--job--detector.streamlit.app/

---

## 🎯 Projenin Amacı
Çevrimiçi iş platformlarında artan sahte ilanlar, iş arayanların kişisel verilerinin çalınmasına veya maddi kayıplar yaşamasına yol açmaktadır. Bu proje, iş ilanı metinlerindeki dil örüntülerini, eksik alanları ve ayırt edici kelimeleri analiz ederek kullanıcıya anlık olarak ilanın güvenilirlik durumunu ve olasılık skorunu sunmayı amaçlar.

---
## 🛠️ Kullanılan Teknolojiler ve Kütüphaneler

- **Programlama Dili:** Python 3
- **Veri Analizi ve İşleme:** Pandas, NumPy
- **Doğal Dil İşleme (NLP) & Makine Öğrenmesi:** Scikit-learn (TF-IDF Vectorizer, Logistic Regression, Naive Bayes, Random Forest)
- **Model Kayıt & Serileştirme:** Joblib
- **Veri Görselleştirme:** Matplotlib, Seaborn
- **Web / Arayüz:** Streamlit 
- **Test:** Pytest
  

## 📂 Proje Klasör Yapısı

```text
fake-job-detector-main/
├── app.py                      # Etkileşimli web/arayüz uygulaması
├── requirements.txt            # Proje bağımlılıkları
├── data/
│   ├── raw/
│   │   └── balanced.csv        # Dengelenmiş ham veri seti
│   └── processed/              # Temizlenmiş veriler, TF-IDF matrisleri ve vektörleyici (.joblib)
├── notebooks/                  # Adım adım veri analizi, ön işleme ve modelleme betikleri
│   ├── 01_veri_inceleme.py
│   ├── 02_metin_analizi.py
│   ├── 03_kelime_analizi.py
│   ├── 04_on_isleme_deneme.py
│   ├── 05_dil_analizi.py
│   ├── 06_on_isleme.py
│   ├── 07_tfidf_hazirlik.py
│   ├── 08_logistic_regression.py
│   ├── 08_naive_bayes.py
│   ├── 09_hata_analizi.py
│   ├── 09_logistic_regression_iyilestirme.py
│   └── 10_random_forest.py
├── reports/                    # Keşifsel veri analizi grafikleri ve haftalık raporlar
│   └── model_results/          # Modellerin performans metrikleri, ROC eğrileri, hata analizleri ve iyileştirme çıktıları
├── src/
│   └── prediction.py           # Eğitilmiş model ve TF-IDF vektörleyici ile tahmin modülü
└── tests/
    └── test_prediction.py      # Tahmin fonksiyonları için birim testleri
```

---

## ⚙️ Metodoloji ve İş Akışı

1. **Veri İnceleme & Keşifsel Analiz (`01` - `05`):**
   - Dengelenmiş veri seti (`balanced.csv`) üzerinde sınıf dağılımları, ilan açıklama uzunlukları, eksik alanların etkisi, dil dağılımı ve gerçek/sahte ilanlarda en sık geçen kelimeler incelendi.
2. **Metin Ön İşleme & Özellik Çıkarımı (`06` - `07`):**
   - Metin temizleme işlemleri uygulanarak `balanced_cleaned.csv` oluşturuldu.
   - **TF-IDF (Term Frequency-Inverse Document Frequency)** yöntemi ile metinler sayısal vektörlere dönüştürüldü ve `tfidf_vektorleyici.joblib` olarak kaydedildi.
3. **Modelleme ve Karşılaştırma (`08` - `10`):**
   - **Logistic Regression** (temel ve hiperparametre iyileştirmeli)
   - **Naive Bayes** (`alpha` parametre denemeleri ile)
   - **Random Forest** (farklı parametre kombinasyonları ve eğitim süresi analizleri ile)
   - Modeller; *Accuracy, Precision, Recall, F1-Score, ROC-AUC* ve *Confusion Matrix* metrikleri üzerinden karşılaştırıldı.
4. **Hata Analizi ve Model İyileştirme (`09`):**
   - Yanlış sınıflandırılan ilanlar metin uzunluğu, eksik alanlar ve kelime sayısına göre analiz edildi; parametre optimizasyonu ile model performansı iyileştirildi.

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/enesmut-projects/fake-job-detector.git
cd fake-job-detector-main
```

### 2. Gerekli Kütüphaneleri Yükleyin
```bash
pip install -r requirements.txt
```

### 3. Uygulamayı Başlatın
```bash
python app.py
```
*(Not: Uygulamanız Streamlit tabanlıysa `streamlit run app.py` komutunu kullanın.)*

### 4. Testleri Çalıştırın
```bash
pytest tests/
```
