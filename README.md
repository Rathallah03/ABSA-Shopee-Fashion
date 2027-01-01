# ABSA-Shopee-Fashion

Analisis Sentimen Berbasis Aspek (ABSA) ulasan fesyen Shopee: perbandingan TF-IDF + Logistic Regression, IndoBERT, dan IndoBERTweet.

Proyek ini disusun untuk **I-Smile Research Presentation 2027** (sub-topik NLP — Sentiment Analysis). Judul disetujui tanpa revisi pada 28 Desember 2026.

**Demo live:** https://huggingface.co/spaces/Rathallah/ABSA-Shopee-Fashion — ketik ulasan apa pun dan lihat prediksi ketiga model secara berdampingan.

## Ringkasan

- **Data:** 6.158 ulasan fesyen Shopee berlabel, 6 aspek — kualitas, bahan, ukuran, desain, warna, kenyamanan. Label netral berarti aspek tersebut tidak disebut dalam ulasan.
- **Gold set:** 349 baris anotasi manual dipakai sebagai tes akhir. Desain bersih (*Clean Design B*): train + validasi = 5.809 baris non-gold, tes akhir = 349 baris gold, tanpa kebocoran (leakage 0%).
- **Model yang dibandingkan:** TF-IDF + Logistic Regression (baseline) vs IndoBERT vs IndoBERTweet, masing-masing sebagai satu model multi-task 6-head (IndoBERT dan IndoBERTweet dilatih dengan 5-fold cross-validation).

## Hasil

Angka resmi dari *rerun* satu notebook penuh di Kaggle (GPU T4, 28 Desember 2026). Metrik utama: Macro-F1 per aspek.

| Model | CV silver Macro-F1 | Gold Macro-F1 (N=349) |
| --- | --- | --- |
| TF-IDF + Logistic Regression | 0.7889 | 0.6862 |
| IndoBERT | 0.8579 ± 0.0059 | 0.6983 |
| IndoBERTweet | 0.8284 ± 0.0059 | **0.7430** |

Uji signifikansi pada gold set:

- IndoBERTweet vs LogReg: +0.0568, p = 0.0104 (**signifikan**)
- IndoBERTweet vs IndoBERT: +0.0446, p = 0.0644 (tidak signifikan)
- IndoBERT vs LogReg: p = 0.3532 (tidak signifikan)

**Temuan utama:** peringkat model berbalik antara silver dan gold. IndoBERT menang pada label silver, IndoBERTweet menang pada gold — pretraining pada domain informal (tweet) lebih cocok dengan bahasa gaul ulasan Shopee daripada pretraining formal.

## Struktur Repo

```
ABSA-Shopee-Fashion/
├── README.md
├── notebooks/
│   ├── ismile-shoope.ipynb            # Notebook utama (38 sel, rerun Kaggle T4, 19/19 sel kode jalan tanpa error)
│   ├── fase-1-eda-dan-cek-gold.ipynb
│   ├── fase-2-pipeline-dan-baseline.ipynb
│   ├── fase-3a-indobert-5fold.ipynb
│   ├── fase-3b-indoberttweet-5fold.ipynb
│   └── fase-4-evaluasi-final-gold.ipynb
├── demo/
│   ├── app.py                         # Aplikasi demo Gradio (IndoBERTweet 5-fold Ensemble sebagai model utama)
│   ├── server.py                      # Backend FastAPI + host UI React (dipakai demo live)
│   ├── requirements.txt
│   ├── prepare_offline_assets.py
│   ├── README.md
│   ├── web/                           # Frontend React (Editorial UI) — sumber; dist/ dibangun via npm run build
│   └── assets/
│       ├── indobert_meta/             # config + tokenizer IndoBERT
│       └── indoberttweet_meta/        # config + tokenizer IndoBERTweet
└── results/
    ├── gold_predictions.csv           # Prediksi ketiga model pada 349 gold
    ├── gold_prepared.csv
    ├── gold_anotasi_manual.csv
    ├── dataset_clean_train_val.csv
    ├── oof_logreg.csv
    ├── oof_indobert.csv
    └── oof_indoberttweet.csv
```

## Demo

Demo live di Hugging Face Spaces (FastAPI + React, dengan Gradio di `/gradio` sebagai fallback) menampilkan prediksi 6 aspek dari ketiga model secara berdampingan: https://huggingface.co/spaces/Rathallah/ABSA-Shopee-Fashion

Jalankan lokal (butuh checkpoint model, lihat bawah):

```bash
cd demo
pip install -r requirements.txt
python server.py        # UI React di http://127.0.0.1:7860, Gradio di /gradio
# atau versi Gradio saja:
python app.py
```

Bangun frontend React dari sumber (butuh Node.js):

```bash
cd demo/web
npm install
npm run build           # hasil di demo/web/dist/
```

Checkpoint model (10 file `.pt`, total 2,24 GB) tidak disimpan di repo ini karena batas ukuran GitHub — checkpoint tersedia di Kaggle Output dan di [repo Model Hugging Face](https://huggingface.co/Rathallah/ABSA-Shopee-Fashion-Checkpoints), dan dipakai demo saat berjalan. Slide presentasi (12 slide) diserahkan terpisah melalui LMS I-Smile.

## Catatan

- Notebook utama `ismile-shoope.ipynb` sudah berisi *saved outputs*, jadi bisa dibaca tanpa dijalankan ulang.
- File biner (dataset `.xlsx`, `logreg_5fold.joblib`, tangkapan layar demo) tidak ada di repo ini.
