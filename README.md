# 👕 Image Classification with TensorFlow (Fashion-MNIST)

[![Streamlit App](https://img.shields.io/badge/Streamlit-Canl%C4%B1_Uygulama-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://anil-image-classification-with-tensorflow-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-Model_Deposu-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Anl08By/Image_Classification_with_TensorFlow_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Kaynak_Kod-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ANIL08BY/Image_Classification_with_TensorFlow_Project)

Bu proje, Zalando Research tarafından oluşturulan **Fashion-MNIST** veri seti kullanılarak 10 farklı giyim ve aksesuar kategorisini sınıflandırmak amacıyla geliştirilmiş uçtan uca bir **Derin Öğrenme (`CNN` & `ANN`)** ve **Makine Öğrenmesi** projesidir. Eğitilen tüm modeller **Hugging Face Hub** üzerinde barındırılmakta ve **Streamlit** canlı web arayüzü üzerinden gerçek zamanlı olarak test edilebilmektedir.

---

## 🔗 Proje Bağlantıları

- 🚀 **Canlı Uygulama (Streamlit):** [https://anil-image-classification-with-tensorflow-project.streamlit.app/](https://anil-image-classification-with-tensorflow-project.streamlit.app/)
- 🤗 **Model Ağırlıkları (Hugging Face):** [https://huggingface.co/Anl08By/Image_Classification_with_TensorFlow_Project/tree/main](https://huggingface.co/Anl08By/Image_Classification_with_TensorFlow_Project/tree/main)
- 💻 **GitHub Reposu:** [https://github.com/ANIL08BY/Image_Classification_with_TensorFlow_Project](https://github.com/ANIL08BY/Image_Classification_with_TensorFlow_Project)
- 📊 **Veri Seti (Kaggle):** [Fashion-MNIST Dataset](https://www.kaggle.com/datasets/zalando-research/fashionmnist)

---

## 📌 Veri Seti ve Sınıflar

Veri seti $28 \times 28$ piksel çözünürlüğünde ($784$ piksel özelliği), gri tonlamalı (`grayscale`) **60.000 eğitim** ve **10.000 test** görüntüsünden oluşmaktadır. Her sınıfta eşit sayıda örnek (%100 dengeli dağılım) yer alır:

| Sınıf Kodu | İngilizce Etiket | Türkçe Karşılığı   |
| :--------: | :--------------- | :----------------- |
|    `0`     | T-shirt/top      | Tişört / Üst Giyim |
|    `1`     | Trouser          | Pantolon           |
|    `2`     | Pullover         | Kazak              |
|    `3`     | Dress            | Elbise             |
|    `4`     | Coat             | Mont / Kaban       |
|    `5`     | Sandal           | Sandalet           |
|    `6`     | Shirt            | Gömlek             |
|    `7`     | Sneaker          | Spor Ayakkabı      |
|    `8`     | Bag              | Çanta              |
|    `9`     | Ankle boot       | Bilek Boy Bot      |

---

## 🛠️ Metodoloji ve İş Akışı

1. **Veri Hazırlığı ve Özellik Mühendisliği (Feature Engineering):**
   - Ham piksel matrislerinden görsel doku ve kontrast yapısını açıklayan **Ortalama Parlaklık (`mean_pixel`)**, **Piksel Standart Sapması / Kontrast (`std_pixel`)**, **Aktif Piksel Adedi (`active_pixels`)** ve **Çerçeve Doluluk Oranı (`fill_ratio`)** özellikleri türetilmiştir.
2. **Alan Bilgisine Uygun Aykırı Değer (Outlier) Yönetimi:**
   - Boxplot analizinde görülen uç parlaklık değerleri hatalı ölçüm değil, beyaz/açık veya koyu renkli gerçek kıyafet varyasyonları olduğundan görüntü kaybı yaşanmaması için satır silinmemiştir. Pikseller `[0, 255]` donanım sınırına baskılanmış (`np.clip`) ve `255.0`'a bölünerek `[0, 1]` aralığına normalize edilmiştir.
3. **Boyut İndirgeme ve Geleneksel ML Karşılaştırması:**
   - `StandardScaler` ve `PCA(30)` dönüşümü uygulanarak 8 farklı klasik makine öğrenmesi algoritması (`XGBClassifier`, `RandomForestClassifier`, `KNeighborsClassifier`, `LogisticRegression`, `AdaBoostClassifier`, `DecisionTreeClassifier`, `GaussianNB`, `BernoulliNB`) kıyaslanmıştır.
4. **Derin Öğrenme Mimarileri (`ANN` & `CNN`):**
   - **ANN:** 784 piksellik düzleştirilmiş girdi üzerinde `256 -> 128 -> 64` nöronlu `ReLU` gizli katmanları, `Dropout(0.2)` ve 10 nöronlu `Softmax` çıkış katmanıyla eğitilmiştir.
   - **TensorFlow CNN:** $(28, 28, 1)$ görüntü tensörleri üzerinde `Conv2D(32)` ve `Conv2D(64)` evrişim blokları, `BatchNormalization`, `MaxPooling2D(2,2)`, `Dropout` ve `EarlyStopping` kullanılarak uzamsal kenar/doku öznitelikleri öğrenilmiştir.

---

## 📈 Model Performans Özeti

| Model Ailesi                 | Öne Çıkan Model         | Test Doğruluğu (Accuracy) | Notlar                                                         |
| :--------------------------- | :---------------------- | :-----------------------: | :------------------------------------------------------------- |
| **Geleneksel ML (`PCA-30`)** | `XGBClassifier` / `KNN` |      ~%84.0 - %86.0       | Boyut indirgenmiş hızlı temel referans                         |
| **Derin Öğrenme (`ANN`)**    | `Sequential Dense ANN`  |      ~%88.5 - %89.5       | Tam bağlantılı piksel sınıflandırması                          |
| **Derin Öğrenme (`CNN`)**    | `TensorFlow Conv2D CNN` |    **~%91.5 - %92.5**     | En düşük `Crossentropy Loss` (~0.22) ve en yüksek sınıf ayrımı |

- `Trouser`, `Sandal`, `Sneaker`, `Bag` ve `Ankle boot` kategorilerinde **%97 - %99 F1-Score** başarısına ulaşılmıştır.

---

## 📂 Proje Dizin Yapısı

```text
Image_Classification_with_TensorFlow_Project/
├── Image_Classification_with_TensorFlow_Project_Solution.ipynb   # Eğitim, EDA ve model karşılaştırma Notebook'u
├── app.py                                                        # Hugging Face entegreli Streamlit web uygulaması
├── requirements.txt                                              # Gerekli Python kütüphaneleri
├── .gitignore                                                    # Git hariç tutma kuralları
└── README.md                                                     # Proje dokümantasyonu
```

> **Not:** Eğitilen `.keras` ve `.pkl` uzantılı model dosyaları (`saved_models_fashion/`) doğrudan [Hugging Face Model Deposu](https://huggingface.co/Anl08By/Image_Classification_with_TensorFlow_Project/tree/main) üzerinden `huggingface_hub` aracılığıyla otomatik çekilmektedir.

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için:

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Image_Classification_with_TensorFlow_Project.git
cd Image_Classification_with_TensorFlow_Project

# 2. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 3. Streamlit uygulamasını başlatın
streamlit run app.py
```
