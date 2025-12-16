import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model
import tensorflow as tf
import matplotlib.cm as cm
import altair as alt

# ===================== CONFIG & STYLE =====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "core_visual_risk_model.h5")

st.set_page_config(
    page_title="SIDAK JALAN",
    layout="wide"
)

# CSS: tema dark-ish dengan card seperti dashboard modern
st.markdown(
    """
    <style>
    /* background utama */
    .stApp {
        background-color: #f5f7fb;
        color: #111827;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* container utama */
    .main > div {
        padding-top: 0rem;
    }

    /* judul */
    h1, h2, h3 {
        color: #0f172a;
    }

    /* card putih */
    .card {
        background: #ffffff;
        border-radius: 14px;
        padding: 18px 20px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.06);
    }

    .card-soft {
        background: #ffffff;
        border-radius: 12px;
        padding: 12px 14px;
        border: 1px solid #e5e7eb;
    }

    .metric-label {
        font-size: 13px;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #111827;
    }

    .metric-sub {
        font-size: 12px;
        color: #9ca3af;
    }

    /* tabel */
    .stDataFrame {
        background-color: #ffffff;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    /* label input & selectbox */
    label {
        color: #111827 !important;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ===================== GRAD-CAM HELPERS =====================

LAST_CONV_LAYER_NAME = "top_conv"  # ganti kalau layer terakhir cnn beda

def make_gradcam_heatmap(img_array, model, last_conv_layer_name=LAST_CONV_LAYER_NAME):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_channel = predictions[:, 0]  # output sigmoid 1 neuron

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(conv_outputs * pooled_grads, axis=-1)

    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap) + 1e-8
    heatmap /= max_val
    return heatmap

def overlay_gradcam(heatmap, img_pil, alpha=0.4):
    img = np.array(img_pil.convert("RGB"))
    h, w, _ = img.shape

    heatmap_resized = tf.image.resize(
        tf.expand_dims(heatmap, axis=-1), (h, w)
    ).numpy().squeeze()

    colormap = cm.get_cmap("jet")
    heatmap_colored = colormap(heatmap_resized)
    heatmap_colored = np.uint8(255 * heatmap_colored[:, :, :3])

    superimposed = np.uint8(alpha * heatmap_colored + (1 - alpha) * img)
    return Image.fromarray(superimposed)

# ===================== MODEL & PREPROCESS =====================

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

# ===================== HEADER =====================

st.markdown(
    """
    <div class="card" style="margin-bottom:16px;">
        <div style="display:flex; align-items:center; justify-content:space-between;">
            <div>
                <h1 style="margin-bottom:4px;">SIDAK JALAN – Early Warning Core Aspal</h1>
                <p style="margin-top:0; color:#9ca3af;">
                    Sistem deteksi dini mutu lapis perkerasan berbasis <b>Deep Learning</b> dan
                    <b>analisis citra core aspal</b>.
                </p>
            </div>
            <div style="text-align:right; font-size:13px; color:#9ca3af;">
                Prototype · BPK · Ruas Jalan
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Model belum ditemukan. Jalankan dulu `train_cnn.py` untuk melatih model.")
    st.stop()

model = load_cnn_model()

# ===================== LAYOUT UTAMA =====================

col_left, col_right = st.columns([1.15, 0.85])

with col_left:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("1. Upload Foto Core Ruas Jalan")
    st.markdown(
        """
        Upload satu atau beberapa foto core aspal dari ruas yang sama.
        Sistem akan menghitung <b>skor risiko</b> untuk setiap core dan
        memberikan rekomendasi prioritas uji laboratorium.
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Foto core (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if uploaded_files:
        records = []
        images_dict = {}

        for file in uploaded_files:
            img = Image.open(file)
            images_dict[file.name] = img

            X = preprocess_image(img)
            prob_fail = float(model.predict(X)[0][0])
            percent = prob_fail * 100

            if prob_fail < 0.2:
                kategori = "Risiko Rendah"
            elif prob_fail < 0.5:
                kategori = "Risiko Sedang"
            else:
                kategori = "Risiko Tinggi"

            if prob_fail >= 0.5:
                rekom = "Wajib uji lab"
            elif prob_fail >= 0.2:
                rekom = "Pertimbangkan uji lab"
            else:
                rekom = "Sampling saja"

            records.append({
                "filename": file.name,
                "prob_fail": prob_fail,
                "prob_fail_%": f"{percent:.1f}",
                "kategori": kategori,
                "rekomendasi": rekom,
            })

        df = pd.DataFrame(records)
        df = df.sort_values("prob_fail", ascending=False).reset_index(drop=True)

        # ===== Ringkasan Statistik Ruas =====
        total_core = len(df)
        n_high = (df["kategori"] == "Risiko Tinggi").sum()
        n_med = (df["kategori"] == "Risiko Sedang").sum()
        n_low = (df["kategori"] == "Risiko Rendah").sum()

        p_high = n_high / total_core * 100
        p_med = n_med / total_core * 100
        p_low = n_low / total_core * 100
        avg_prob = df["prob_fail"].mean() * 100

        st.markdown("---")
        st.subheader("2. Ringkasan Statistik Ruas Jalan")

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            f"""
            <div class="card-soft">
                <div class="metric-label">Jumlah Core</div>
                <div class="metric-value">{total_core}</div>
                <div class="metric-sub">satu ruas jalan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m2.markdown(
            f"""
            <div class="card-soft">
                <div class="metric-label">Risiko Tinggi</div>
                <div class="metric-value" style="color:#f97373;">{n_high}</div>
                <div class="metric-sub">{p_high:.1f}% dari total core</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m3.markdown(
            f"""
            <div class="card-soft">
                <div class="metric-label">Risiko Sedang</div>
                <div class="metric-value" style="color:#f59e0b;">{n_med}</div>
                <div class="metric-sub">{p_med:.1f}% dari total core</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m4.markdown(
            f"""
            <div class="card-soft">
                <div class="metric-label">Risiko Rendah</div>
                <div class="metric-value" style="color:#22c55e;">{n_low}</div>
                <div class="metric-sub">{p_low:.1f}% dari total core</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div style="margin-top:8px; font-size:13px; color:#9ca3af;">
            Rata-rata probabilitas gagal seluruh core pada ruas ini:
            <b>{avg_prob:.1f}%</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ===== Grafik Batang Distribusi =====
        st.markdown("### Distribusi Jumlah Core per Kategori Risiko")

        df_cat = df.groupby("kategori").size().reset_index(name="jumlah")
        order = ["Risiko Tinggi", "Risiko Sedang", "Risiko Rendah"]
        df_cat["kategori"] = pd.Categorical(df_cat["kategori"], order)
        df_cat = df_cat.sort_values("kategori")

        chart = (
            alt.Chart(df_cat)
            .mark_bar()
            .encode(
                x=alt.X("kategori", title="Kategori Risiko", sort=order),
                y=alt.Y("jumlah", title="Jumlah Core"),
                color=alt.Color(
                    "kategori",
                    scale=alt.Scale(
                        domain=order,
                        range=["#f97373", "#fbbf24", "#22c55e"],
                    ),
                    legend=None,
                ),
                tooltip=["kategori", "jumlah"],
            )
            .properties(height=260, width="container")
        )

        st.altair_chart(chart, use_container_width=True)

        # ===== Tabel Hasil =====
        st.markdown("### Tabel Hasil Prediksi (diurutkan dari risiko tertinggi)")
        st.dataframe(df[["filename", "prob_fail_%", "kategori", "rekomendasi"]])

        st.markdown("</div>", unsafe_allow_html=True)  # tutup card kiri

        # ===== Detail Core + Grad-CAM (di kanan) =====
        with col_right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("3. Detail Core & Penjelasan AI")

            selected_name = st.selectbox(
                "Pilih salah satu core untuk melihat detail",
                df["filename"].tolist()
            )

            selected_row = df[df["filename"] == selected_name].iloc[0]
            selected_img = images_dict[selected_name]
            prob_fail_sel = selected_row["prob_fail"]
            percent_sel = prob_fail_sel * 100

            if prob_fail_sel < 0.2:
                prob_color = "#16a34a"   # hijau
            elif prob_fail_sel < 0.5:
                prob_color = "#f59e0b"   # kuning
            else:
                prob_color = "#f97373"   # merah

            label = selected_row["kategori"]

            # Grad-CAM
            X_sel = preprocess_image(selected_img)
            heatmap = make_gradcam_heatmap(X_sel, model)
            gradcam_img = overlay_gradcam(heatmap, selected_img)

            c1, c2 = st.columns(2)
            with c1:
                st.image(selected_img, caption="Foto Core Asli", use_column_width=True)
            with c2:
                st.image(
                    gradcam_img,
                    caption="Heatmap Grad-CAM\n(area yang dianggap penting oleh model)",
                    use_column_width=True
                )

            st.markdown("### Prediksi AI")
            st.markdown(
                f"""
                <div style="font-size:18px; margin-bottom:8px;">
                    Probabilitas core berisiko gagal:
                    <span style="color:{prob_color}; font-weight:bold;">
                        {percent_sel:.1f}%
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Gauge
            st.markdown(
                f"""
                <div style="
                    background-color:#e5e7eb;
                    border-radius:999px;
                    width:100%;
                    height:20px;
                    margin-bottom:10px;
                    overflow:hidden;
                    border:1px solid #d1d5db;
                ">
                    <div style="
                        width:{percent_sel:.1f}%;
                        height:100%;
                        background:linear-gradient(90deg,#22c55e,#fbbf24,#f97373);
                    ">
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(f"**Kategori Risiko:** `{label}`")

            if prob_fail_sel >= 0.5:
                st.warning("Rekomendasi: **Kirim core ini untuk uji laboratorium lanjutan.**")
            elif prob_fail_sel >= 0.2:
                st.info("Rekomendasi: Pertimbangkan uji lab / sampling tambahan.")
            else:
                st.success("Rekomendasi: Risiko rendah, dapat diprioritaskan untuk sampling acak.")

            st.markdown("### Catatan & Penjelasan")
            st.write(
                """
                - Peta panas (Grad-CAM) menunjukkan area pada foto core yang
                  paling mempengaruhi keputusan model.
                - Jika area merah/kuning muncul pada pori besar, segregasi,
                  atau retak, maka keputusan model sejalan dengan kaidah teknis.
                - Informasi ini dapat digunakan sebagai dasar diskusi antara
                  pemeriksa, laboratorium, dan pihak pelaksana.
                """
            )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.markdown("</div>", unsafe_allow_html=True)
        with col_right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Panduan Singkat")
            st.write(
                """
                1. Upload beberapa foto core dari satu ruas jalan pada panel kiri.\n
                2. Sistem akan menghitung probabilitas risiko gagal untuk setiap core.\n
                3. Lihat ringkasan statistik ruas, grafik distribusi risiko, dan tabel hasil.\n
                4. Pilih salah satu core untuk melihat detail, heatmap Grad-CAM, dan rekomendasi AI.\n
                """
            )
            st.markdown("</div>", unsafe_allow_html=True)