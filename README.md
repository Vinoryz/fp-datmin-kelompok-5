# Deteksi Lowongan Kerja Palsu

Final Project Data Mining, Kelompok 5. Proyek ini mendeteksi lowongan kerja palsu dari data teks dan tabular (dataset EMSCAD).

## Setup

Proyek ini memakai [uv](https://docs.astral.sh/uv/), jangan memakai pip atau conda. Python 3.11 diunduh otomatis oleh uv jika belum ada.

```bash
uv sync              # paket inti, cukup untuk ML klasik
uv sync --group dl   # tambah torch (CUDA), transformers, sentence-transformers, bertopic
```

Grup `dl` berukuran beberapa GB dan hanya diperlukan untuk skenario deep learning, embedding, dan BERTopic. Torch versi CUDA tetap berjalan di laptop tanpa GPU NVIDIA, hanya lebih lambat.

Jika sudah memasang grup `dl`, selalu pakai `uv sync --group dl`. Perintah `uv sync` saja akan menghapus paket grup tersebut.

Unduh resource NLTK sekali saja:

```bash
uv run python -c "import nltk; [nltk.download(r) for r in ('stopwords', 'punkt', 'punkt_tab', 'wordnet')]"
```

## Dataset

Unduh "Real or Fake: Fake Job Posting Prediction" dari Kaggle, lalu simpan sebagai `data/raw/fake_job_postings.csv`. File ini tidak disimpan di Git.

## Menjalankan notebook

Di VS Code, buka notebook di folder `notebooks/`, klik **Select Kernel** → **Python Environments** → `.venv`.

Lewat browser:

```bash
uv run jupyter lab
```

## Menjalankan Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

Aplikasi Streamlit belum dibuat. Perintah ini berlaku setelah `app/streamlit_app.py` tersedia.
