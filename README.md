# ABSA-Shopee-Fashion

Analisis Sentimen Berbasis Aspek (ABSA) ulasan fesyen Shopee: perbandingan TF-IDF + Logistic Regression, IndoBERT, dan IndoBERTweet.

Proyek ini disusun untuk **I-Smile Research Presentation 2027** (sub-topik NLP — Sentiment Analysis). Judul disetujui tanpa revisi pada 28 Desember 2026.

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
│   ├── requirements.txt
│   ├── prepare_offline_assets.py
│   ├── README.md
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

Demo Gradio berjalan lokal dan menampilkan prediksi 6 aspek dari ketiga model secara berdampingan:

```bash
cd demo
pip install -r requirements.txt
python app.py
```

Checkpoint model (10 file `.pt`, total 2,24 GB) tidak disimpan di repo ini karena batas ukuran GitHub — checkpoint tersedia di Kaggle Output dan dipakai demo saat berjalan. Slide presentasi (12 slide) diserahkan terpisah melalui LMS I-Smile.

## Catatan

- Notebook utama `ismile-shoope.ipynb` sudah berisi *saved outputs*, jadi bisa dibaca tanpa dijalankan ulang.
- File biner (dataset `.xlsx`, `logreg_5fold.joblib`, tangkapan layar demo) tidak ada di repo ini.
