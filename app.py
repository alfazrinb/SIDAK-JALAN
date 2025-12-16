
import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "core_visual_risk_model.h5")

@st.cache_resource
def load_cnn_model():
    model = load_model(MODEL_PATH)
    return model

def preprocess_image(img, target_size=(224, 224)):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def risk_category(prob_fail):
    if prob_fail < 0.2:
        return "Risiko Rendah"
    elif prob_fail < 0.5:
        return "Risiko Sedang"
    else:
        return "Risiko Tinggi"

st.set_page_config(
    page_title="SIDAK JALAN",
    layout="wide"
)

st.title("SIDAK JALAN BERBASIS DEEP LEARNING")
st.markdown("""
Upload **foto permukaan core**. SIDAK JALAN akan memprediksi
apakah core tersebut **berisiko tidak memenuhi spesifikasi** sehingga
perlu dilakukan **uji laboratorium lanjutan**.
""")

if not os.path.exists(MODEL_PATH):
    st.error("Model belum ditemukan. Jalankan dulu `train_cnn.py` untuk melatih model.")
    st.stop()

model = load_cnn_model()

col_left, col_right = st.columns([1, 1])

with col_left:
    uploaded = st.file_uploader("Upload foto core (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Foto core yang diupload", use_column_width=True)

        X = preprocess_image(img)
        prob_fail = float(model.predict(X)[0][0])
        ############ Tambahan ###############
        if prob_fail <0.2:
            prob_color = "#2ecc71"
        elif prob_fail <0.5:
            prob_color = "#f1c40f"
        else:
            prob_color = "#e74c3c"
        label = risk_category(prob_fail)

        percent = prob_fail * 100

        st.markdown("### Hasil Prediksi SIDAK JALAN")
        #st.metric("Probabilitas core berisiko gagal", f"{prob_fail*100:.1f}%")
        ############ Tambahan ############
        st.markdown(
            f"""
    <div style="font-size:20px; margin-bottom:8px;">
        Probabilitas core berisiko gagal:
        <span style="color:{prob_color}; font-weight:bold;">
            {percent:.1f}%
        </span>
    </div>
    """,
    unsafe_allow_html=True,
        )

        st.markdown(
            f"""
    <div style="
        background-color:#eeeeee;
        border-radius:8px;
        width:100%;
        height:24px;
        margin-bottom:10px;
        overflow:hidden;
    ">
        <div style="
            width:{percent:.1f}%;
            height:100%;
            background-color:{prob_color};
            transition:width 0.5s;
        ">
        </div>
    </div>
    """,
    unsafe_allow_html=True,
        )

        st.markdown(f"**Kategori Risiko:** {label}")

        if prob_fail >= 0.5:
            st.warning("Rekomendasi: **Kirim core ini untuk uji laboratorium lanjutan.**")
        elif prob_fail >= 0.2:
            st.info("Rekomendasi: Pertimbangkan uji lab")
        else:
            st.success("Rekomendasi: Risiko rendah, dapat diprioritaskan untuk sampling acak.")

with col_right:
    st.markdown("### Penjelasan Singkat")
    st.write("""
    - Model ini dilatih menggunakan **dataset dummy** berupa foto core sintetis
      yang telah diberi label memenuhi/tidak memenuhi berdasarkan data uji lab simulasi.
    - Pada implementasi nyata, model akan di-*fine-tune* dengan foto core asli
      dan label dari hasil uji laboratorium.
    - Dashboard ini hanya membutuhkan **foto** sebagai input, sehingga dapat
      membantu mengurangi jumlah sampel yang dikirim ke laboratorium dengan
      cara memprioritaskan core berisiko tinggi.
    """)
