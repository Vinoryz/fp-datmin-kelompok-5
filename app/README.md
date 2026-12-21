# Aplikasi Streamlit

- Web: https://deteksi-lowongan-palsu-kel5.streamlit.app/
- Repo deploy: https://github.com/AdityaHandrian/streamlit-deteksi-lowongan-palsu
- Panduan: [aplikasi](panduan/Panduan_Aplikasi.pdf) dan [demo Skenario 4](panduan/Panduan_Demo.pdf)

## Menjalankan di lokal

Dari root repo:

```bash
uv sync
uv run python app/core.py                    # latih model demo, sekali saja
uv run streamlit run app/streamlit_app.py
```

Model (`models/app_*.pkl`) tidak disimpan di Git. Jika langkah kedua dilewati, model dilatih otomatis saat pertama kali dipilih di halaman Cek lowongan.

## Isi

| File | Isi |
|---|---|
| `streamlit_app.py` | Tampilan: Ringkasan, Cek lowongan, Hasil per skenario, Evaluasi akhir, Uji McNemar, Data dan EDA |
| `core.py` | Logika aplikasi: membaca `results/`, `preds/`, `laporan/tabel/`, dan memuat model |
| `demo_models.py` | Resep model demo, disalin dari notebook tiap skenario |
| `panduan/` | Panduan aplikasi dan panduan demo S4 (PDF) |
| `hitung_metrik.py` | Menghitung ulang `models/app_metrics.json`; jalankan jika model dilatih ulang |
