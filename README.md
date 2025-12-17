
# Core EWS Project (Prototype)

Proyek ini adalah prototipe **Early Warning System** untuk core aspal
menggunakan foto permukaan core dan model CNN.

## Struktur Folder

- `data/core_dummy_project_v2/`
  - `images/` : gambar core sintetis (mirip foto nyata)
  - `core_lab_data_dummy.csv` : data lab dummy
  - `core_image_index_dummy.csv` : index gambar + label
- `train_cnn.py` : script untuk melatih model CNN berbasis EfficientNetB0
- `app.py` : dashboard Streamlit untuk upload foto dan melihat skor risiko
- `models/` : folder model terlatih (`core_visual_risk_model.h5`) akan disimpan di sini
- `requirements.txt` : daftar library Python yang dibutuhkan

## Cara Menjalankan di Laptop Anda

1. Buat environment dan install dependensi:

   ```bash
   pip install -r requirements.txt
   ```

2. Latih model CNN (menggunakan dataset dummy):

   ```bash
   python train_cnn.py
   ```

   Setelah selesai, file model akan tersimpan di `models/core_visual_risk_model.h5`.

3. Jalankan dashboard Streamlit:

   ```bash
   streamlit run app.py
   ```

4. Buka alamat yang ditampilkan (biasanya `http://localhost:8501`),
   upload foto core, dan lihat hasil prediksi risiko.
