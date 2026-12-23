# Deteksi Lowongan Kerja Palsu

Final Project Data Mining, Kelompok 5. Proyek ini mendeteksi lowongan kerja palsu dari data teks dan tabular (dataset EMSCAD).

Video demo aplikasi: https://youtu.be/N1rTTrT_pBE

## Anggota

- Jasmine Putri Alesyah (5025231303)
- Ahmad Fadhilah Mappisara (5025221195)
- Ignatius Devon Andri Putra (5025231159)
- Muhammad Aditya Handrian (5025231292)
- Muhammad Davin Aulia Risky (5025231275)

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

## Baseline dan skenario

Baseline v2 (`s0_baseline`, dibuat di `notebooks/00_split_dan_baseline.ipynb`):

```
5 kolom teks → dibersihkan → TF-IDF (50.000 fitur)           ┐
kolom tabular → flag, one-hot, indikator kosong (100)          ├→ LogisticRegression (class_weight balanced) → prob ≥ 0,5 = palsu
5 kolom teks → dibersihkan → hitung kata → LDA (30 topik)      ┘
```

F1 validasi baseline: **0,650** (precision 0,506, recall 0,911, PR-AUC 0,798). Konfigurasi topik dipilih di `notebooks/01b_topic_modeling.ipynb`.

Hasil di `results/` mencatat versi baseline (kolom `baseline`). Hasil yang dibuat sebelum topik ditambahkan (v1) perlu dijalankan ulang setelah `git merge master`; `check_baseline()` menampilkan daftarnya. Fit LDA per fold disimpan di `.cache/topic`, jadi hanya run pertama yang lama.

Setiap skenario mengganti **tepat satu** bagian, sisanya tetap seperti baseline. Karena itu semua skenario bisa dikerjakan bersamaan.

| Skenario | Yang diganti | Default | PIC |
|---|---|---|---|
| S1 | representasi teks | TF-IDF word 1–2 gram | Jasmine Putri Alesyah |
| S2 | set fitur | teks + tabular + topik | Ahmad Fadhilah Mappisara |
| S3 | penanganan imbalance | class weight balanced | Ignatius Devon Andri Putra |
| S4 | model | LogisticRegression | Muhammad Aditya Handrian |
| S5 | kombinasi model (ensemble) | model tunggal | Muhammad Davin Aulia Risky |

Di Minggu 3, varian terbaik tiap skenario (dipilih dari F1 validasi) digabung. Kombinasinya dicek lagi di validasi, karena efek antarfaktor belum tentu saling menambah. Test set hanya dipakai sekali di akhir.

Kerjakan setiap skenario di branch sendiri, jangan langsung di `master`:

```bash
git switch master && git pull
git switch -c s3        # s1 … s5, eda (notebook 01), app (Streamlit), report
```

Di branch skenario, ubah hanya file milik skenario itu: `notebooks/s{N}_…`, `preds/s{N}_*`, dan `results/s{N}_*`. File bersama (`common.py`, `config.yaml`, `pyproject.toml`, notebook 00, `data/*.csv`) hanya diubah setelah disepakati tim. Gabungkan ke `master` lewat pull request setelah variannya selesai.

Untuk mulai mengerjakan skenario, salin `notebooks/s_template.ipynb` menjadi `notebooks/s{N}_{nama}.ipynb`. Petunjuk dan contoh kode tiap skenario ada di dalamnya. Jangan menjalankan ulang notebook 00.

Cara menjalankan satu varian:

```python
from common import *
X_tr, X_va, X_te = (prepare(load_split(s)) for s in ("train", "val", "test"))
run_variant("s3", "smote", make_estimator, X_tr, X_va, X_te)   # make_estimator(seed) -> estimator sklearn belum di-fit
```

## Menjalankan notebook

Di VS Code, buka notebook di folder `notebooks/`, klik **Select Kernel** → **Python Environments** → `.venv`.

Lewat browser:

```bash
uv run jupyter lab
```

## Menjalankan Streamlit

Web: https://deteksi-lowongan-palsu-kel5.streamlit.app/

Video demo aplikasi: https://youtu.be/N1rTTrT_pBE

Untuk menjalankan di lokal:

```bash
uv run streamlit run app/streamlit_app.py
```

Model demo tidak disimpan di Git. Latih sekali dengan `uv run python app/core.py`, atau biarkan aplikasi melatihnya saat model pertama kali dipilih. Penjelasan isi folder ada di `app/README.md`.

Panduan untuk pembaca dan penilai:

- [Panduan aplikasi](app/panduan/Panduan_Aplikasi.pdf): cara memakai aplikasi dan kaitan tiap halaman dengan bagian laporan.
- [Panduan demo Skenario 4](app/panduan/Panduan_Demo.pdf): langkah mengulang demo S4 beserta hasil yang seharusnya terlihat.
