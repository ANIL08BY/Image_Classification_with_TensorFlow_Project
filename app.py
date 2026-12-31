import streamlit as st
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
import tensorflow as tf

st.set_page_config(
    page_title="Fashion-MNIST Image Classification",
    page_icon="👕",
    layout="wide"
)

REPO_ID = "Anl08By/Image_Classification_with_TensorFlow_Project"
MODEL_FOLDER = "saved_models_fashion"

CLASS_MAP = {
    0: "T-shirt/top (Tişört / Üst Giyim)",
    1: "Trouser (Pantolon)",
    2: "Pullover (Kazak)",
    3: "Dress (Elbise)",
    4: "Coat (Mont / Kaban)",
    5: "Sandal (Sandalet)",
    6: "Shirt (Gömlek)",
    7: "Sneaker (Spor Ayakkabı)",
    8: "Bag (Çanta)",
    9: "Ankle boot (Bilek Boy Bot)"
}

ML_MODEL_NAMES = [
    "XGBClassifier",
    "RandomForestClassifier",
    "KNeighborsClassifier",
    "LogisticRegression",
    "AdaBoostClassifier",
    "DecisionTreeClassifier",
    "GaussianNB",
    "BernoulliNB"
]


def fetch_hf_file(filename: str) -> str:
    """Dosyayı önce saved_models_fashion klasöründen, bulunamazsa kök dizinden indirir."""
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=f"{MODEL_FOLDER}/{filename}")
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=filename)


@st.cache_resource
def load_keras_model(filename: str):
    model_path = fetch_hf_file(filename)
    return tf.keras.models.load_model(model_path)


@st.cache_resource
def load_ml_pipeline(model_name: str):
    scaler = joblib.load(fetch_hf_file("standard_scaler.pkl"))
    pca = joblib.load(fetch_hf_file("pca_30.pkl"))
    clf = joblib.load(fetch_hf_file(f"{model_name}.pkl"))
    return scaler, pca, clf


def preprocess_image(pil_img: Image.Image, invert_bg: bool):
    gray_img = pil_img.convert("L")
    if invert_bg:
        gray_img = ImageOps.invert(gray_img)
    resized_img = gray_img.resize((28, 28))
    raw_arr = np.clip(np.array(resized_img, dtype=np.float32), 0.0, 255.0)
    norm_arr = raw_arr / 255.0
    stats = {
        "Ortalama Parlaklık (mean_pixel)": round(float(raw_arr.mean()), 2),
        "Piksel Kontrastı (std_pixel)": round(float(raw_arr.std()), 2),
        "Aktif Piksel (active_pixels)": int((raw_arr > 0).sum()),
        "Doluluk Oranı (fill_ratio)": f"%{round(float((raw_arr > 0).sum() / 784.0) * 100, 1)}"
    }
    return resized_img, norm_arr, stats


st.title("👕 Fashion-MNIST Görüntü Sınıflandırması (TensorFlow CNN & ANN)")
st.markdown(
    "Yüklenen giyim veya aksesuar görselini **28×28 gri tonlamalı** formata dönüştürerek "
    "**TensorFlow CNN**, **ANN** ve **PCA + Geleneksel Makine Öğrenmesi** modelleriyle 10 kategoriye sınıflandırır."
)

st.sidebar.header("⚙️ Model ve Ön İşleme Ayarları")
model_choice = st.sidebar.selectbox(
    "Kullanılacak Modeli Seçin:",
    ["CNN (TensorFlow - Önerilen)", "ANN (Yapay Sinir Ağı)"] + [f"ML - {m}" for m in ML_MODEL_NAMES]
)
invert_option = st.sidebar.checkbox(
    "Açık/Beyaz Arka Planı Ters Çevir (Invert)",
    value=True,
    help="Fashion-MNIST siyah arka plan (0) üzerine açık renk ürünlerden oluşur. Beyaz arka planlı gerçek ürün fotoğraflarında işaretli bırakın."
)

uploaded_file = st.file_uploader(
    "Bir giyim/ayakkabı/çanta görseli yükleyin (PNG, JPG, JPEG):",
    type=["png", "jpg", "jpeg", "webp"]
)

if uploaded_file is not None:
    original_img = Image.open(uploaded_file)
    proc_img, norm_matrix, img_stats = preprocess_image(original_img, invert_option)

    col1, col2, col3 = st.columns([1, 1, 1.3])
    with col1:
        st.subheader("Orijinal Görsel")
        st.image(original_img, use_container_width=True)
    with col2:
        st.subheader("28×28 Model Girdisi")
        st.image(proc_img.resize((224, 224), Image.NEAREST), caption="28x28 Normalize Matris", use_container_width=True)
    with col3:
        st.subheader("Türetilen Görüntü Özellikleri")
        for k, v in img_stats.items():
            st.metric(label=k, value=v)

    if st.button("🔍 Görüntüyü Sınıflandır", type="primary", use_container_width=True):
        with st.spinner("Model Hugging Face Hub üzerinden yükleniyor ve tahmin üretiliyor..."):
            probs = None
            if model_choice.startswith("CNN"):
                model = load_keras_model("fashion_cnn_model.keras")
                x_input = norm_matrix.reshape(1, 28, 28, 1)
                probs = model.predict(x_input, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
            elif model_choice.startswith("ANN"):
                model = load_keras_model("fashion_ann_model.keras")
                x_input = norm_matrix.reshape(1, 784)
                probs = model.predict(x_input, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
            else:
                ml_name = model_choice.replace("ML - ", "")
                scaler, pca, clf = load_ml_pipeline(ml_name)
                x_flat = norm_matrix.reshape(1, 784)
                x_pca = pca.transform(scaler.transform(x_flat))
                pred_idx = int(clf.predict(x_pca)[0])
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba(x_pca)[0]

            st.success(f"### Tahmin Edilen Sınıf: **{CLASS_MAP[pred_idx]}** (Sınıf Kodu: `{pred_idx}`)")

            if probs is not None:
                prob_df = pd.DataFrame({
                    "Kategori": [CLASS_MAP[i] for i in range(10)],
                    "Olasılık (%)": np.round(probs * 100, 2)
                }).sort_values("Olasılık (%)", ascending=False)
                st.subheader("📊 Sınıf Olasılık Dağılımı")
                st.bar_chart(prob_df.set_index("Kategori"))
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
else:
    st.info("Tahmin başlatmak için yukarıdan bir kıyafet, ayakkabı veya çanta görseli yükleyin.")
