"""Siapkan aset offline (tokenizer, config.json, dan 5-fold LogReg) untuk aplikasi demo.
Cukup dijalankan sekali saat aset belum ada; setelah itu demo berjalan 100% offline.
"""
from pathlib import Path
import warnings
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoConfig, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
ASSETS_DIR = DEMO_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

ASPECTS = ["kualitas", "bahan", "ukuran", "desain", "warna", "kenyamanan"]

def save_hf_meta(model_name: str, out_subdir: str) -> None:
    target = ASSETS_DIR / out_subdir
    target.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(model_name)
    cfg.save_pretrained(target)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(target)
    print(f"[OK] Saved offline config + tokenizer for {model_name} -> {target}")

def fit_and_save_logreg_5fold() -> None:
    csv_path = PROJECT_DIR / "dataset_clean_train_val.csv"
    df = pd.read_csv(csv_path)
    assert len(df) == 5804, f"Expected 5804 rows in {csv_path}, got {len(df)}"
    folds_bundle = []
    for f in range(5):
        tr_mask = df["fold"].values != f
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            max_features=20000,
        )
        X_tr = vec.fit_transform(df.loc[tr_mask, "ulasan"].astype(str))
        clfs = {}
        for a in ASPECTS:
            clf = LogisticRegression(
                C=3.0,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=1000,
                random_state=42,
            )
            clf.fit(X_tr, df.loc[tr_mask, f"aspek_{a}"].values)
            clfs[a] = clf
        folds_bundle.append({"vectorizer": vec, "classifiers": clfs})
    out_path = ASSETS_DIR / "logreg_5fold.joblib"
    joblib.dump(folds_bundle, out_path, compress=3)
    print(f"[OK] Saved 5-fold LogReg ensemble -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    save_hf_meta("indobenchmark/indobert-base-p1", "indobert_meta")
    save_hf_meta("indolem/indobertweet-base-uncased", "indoberttweet_meta")
    fit_and_save_logreg_5fold()
