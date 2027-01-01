# Demo Interaktif ABSA Ulasan Fesyen Shopee (3 Model Ensemble 5-Fold)

Aplikasi demo ini membandingkan 3 model secara berdampingan pada 6 aspek produk (`kualitas`, `bahan`, `ukuran`, `desain`, `warna`, `kenyamanan`):
1. **IndoBERTweet (Model Utama)**, 110,6 juta parameter, Ensemble 5-Fold (Gold Macro-F1: 0,7430)
2. **IndoBERT (Pembanding)**, 124,5 juta parameter, Ensemble 5-Fold (Gold Macro-F1: 0,6983)
3. **TF-IDF + Logistic Regression (Baseline)**, Ensemble 5-Fold (Gold Macro-F1: 0,6862)

Seluruh inferensi berjalan lokal di server menggunakan 10 checkpoint `fp16` di `../checkpoints/` serta aset lokal di `demo/assets/`, tanpa memanggil API eksternal.

## Prasyarat Folder

Pastikan struktur direktori proyek utuh:
- `checkpoints/indobert_fold{0..4}_best.pt`
- `checkpoints/indoberttweet_fold{0..4}_best.pt`
- `demo/assets/indobert_meta/`, `demo/assets/indoberttweet_meta/`, `demo/assets/logreg_5fold.joblib`

*(Jika folder `demo/assets/` belum ada, jalankan `python demo/prepare_offline_assets.py` satu kali saat ada internet.)*

## Cara Menjalankan

### Versi Web Modern (Editorial Research · FastAPI + React) — Direkomendasikan
```bash
cd "/home/rathaii/Downloads/Shopee Fashion Reviews"
/home/rathaii/AI/ai-env/bin/python demo/server.py
```
*(Seluruh aset frontend di `demo/web/dist/` dan font sudah dibundel lokal, sehingga bisa dijalankan dari 1 perintah tanpa mengunduh apa pun lagi.)*

### Versi Gradio (Fallback)
```bash
cd "/home/rathaii/Downloads/Shopee Fashion Reviews"
/home/rathaii/AI/ai-env/bin/python demo/app.py
```

### Di Windows (PowerShell, RTX 3050)
```powershell
cd "C:\path\ke\Shopee Fashion Reviews"
pip install -r demo\requirements.txt
python demo\app.py
```

Setelah muncul pesan `Membuka server lokal http://127.0.0.1:7860`, buka **`http://127.0.0.1:7860`** di browser (Chrome / Edge / Firefox).

## Pemecahan Masalah Saat Presentasi

- **Port 7860 sudah dipakai aplikasi lain:** jalankan dengan port lain:
  - Linux: `ABSA_DEMO_PORT=7861 python demo/app.py`
  - Windows PowerShell: `$env:ABSA_DEMO_PORT="7861"; python demo\app.py`
- **Halaman browser tidak muncul otomatis:** buka manual `http://127.0.0.1:7860` (app sengaja tidak memaksa pop-up tab baru).
- **Laptop sedang tidak punya GPU / VRAM penuh:** aplikasi otomatis berjalan di CPU (atau cukup <700 MB VRAM di RTX 3050 karena 10 bobot `fp16` disimpan di RAM dan dimuat bergantian ke GPU).
- **Fallback jika live demo terhambat saat presentasi:** gunakan screenshot hasil uji asli di Slide 10 PPT dan file `gold_predictions.csv`.
