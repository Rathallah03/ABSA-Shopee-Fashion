"""Demo Interaktif ABSA Ulasan Fesyen Shopee (3 Model Ensemble 5-Fold, Offline).
Model utama: IndoBERTweet (5-Fold Ensemble), pembanding: IndoBERT (124,5M) & TF-IDF + LogReg.
"""
from __future__ import annotations

import html
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    import spaces  # ZeroGPU di Hugging Face Spaces; tidak ada saat jalan lokal
except ImportError:
    spaces = None


def _gpu(fn):
    """Jalankan fn dengan GPU ZeroGPU kalau tersedia, kalau tidak jalan biasa."""
    return spaces.GPU(fn) if spaces is not None else fn

warnings.filterwarnings("ignore")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DEMO_DIR.parent
ASSETS_DIR = DEMO_DIR / "assets"
CKPT_DIR = PROJECT_DIR / "checkpoints"

# Repo model tempat 10 checkpoint .pt disimpan (repo Space gratis cuma boleh
# 1 GB, jadi checkpoint tidak ikut di repo Space). Kalau checkpoint belum ada
# di lokal (mis. saat Space pertama kali jalan), unduh dulu dari repo ini.
CKPT_REPO_ID = "Rathallah/ABSA-Shopee-Fashion-Checkpoints"
EXPECTED_CKPTS = [
    f"{tag}_fold{i}_best.pt"
    for tag in ("indobert", "indoberttweet")
    for i in range(5)
]


def ensure_checkpoints() -> None:
    missing = [n for n in EXPECTED_CKPTS if not (CKPT_DIR / n).is_file()]
    if not missing:
        return
    print(f"[ABSA] Checkpoint belum lengkap ({len(missing)} hilang), mengunduh dari {CKPT_REPO_ID} ...")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=CKPT_REPO_ID, local_dir=str(CKPT_DIR))
    still_missing = [n for n in EXPECTED_CKPTS if not (CKPT_DIR / n).is_file()]
    if still_missing:
        raise FileNotFoundError(f"Checkpoint tetap hilang setelah unduh: {still_missing}")
    print("[ABSA] Checkpoint lengkap.")


ensure_checkpoints()

# Baru sekarang paksa offline: tokenizer/config sudah lokal, dan checkpoint
# sudah dipastikan ada di atas, jadi tidak ada lagi yang perlu diunduh.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ASPECTS = ["kualitas", "bahan", "ukuran", "desain", "warna", "kenyamanan"]
ASPECT_LABELS = {
    "kualitas": "Kualitas",
    "bahan": "Bahan",
    "ukuran": "Ukuran",
    "desain": "Desain",
    "warna": "Warna",
    "kenyamanan": "Kenyamanan",
}
LABELS = ["positif", "negatif", "netral"]
LABEL_DISPLAY = {"positif": "Positif", "negatif": "Negatif", "netral": "Netral"}

PRESET_REVIEWS = [
    "Bahannya adem, warnanya cantik, tapi ukurannya kekecilan.",
    "Kekecilan, kakiku 43.",
    "Bagus banget... NOT.",
]

# Dekoder mojibake identik dengan Fase 2 & Fase 4 (sloppy Windows-1252 -> UTF-8)
CP1252_EXTRA_MAP = {
    0x20AC: 0x80, 0x201A: 0x82, 0x0192: 0x83, 0x201E: 0x84, 0x2026: 0x85,
    0x2020: 0x86, 0x2021: 0x87, 0x02C6: 0x88, 0x2030: 0x89, 0x0160: 0x8A,
    0x2039: 0x8B, 0x0152: 0x8C, 0x017D: 0x8E, 0x2018: 0x91, 0x2019: 0x92,
    0x201C: 0x93, 0x201D: 0x94, 0x2022: 0x95, 0x2013: 0x96, 0x2014: 0x97,
    0x02DC: 0x98, 0x2122: 0x99, 0x0161: 0x9A, 0x203A: 0x9B, 0x0153: 0x9C,
    0x017E: 0x9E, 0x0178: 0x9F,
}


def fix_mojibake_sloppy_cp1252(text: str) -> str:
    if not isinstance(text, str) or not any(ord(c) > 127 for c in text):
        return text
    out = bytearray()
    for ch in text:
        cp = ord(ch)
        if cp <= 0xFF:
            out.append(cp)
        elif cp in CP1252_EXTRA_MAP:
            out.append(CP1252_EXTRA_MAP[cp])
        else:
            return text
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return text


class MultiTaskAspectClassifier(nn.Module):
    def __init__(self, config, num_aspects: int = 6, num_classes: int = 3, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_config(config)
        hidden = config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([nn.Linear(hidden, num_classes) for _ in range(num_aspects)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        return torch.stack([head(pooled) for head in self.heads], dim=1)


class OfflineEnsembleEngine:
    """Memuat 3 model ensemble 5-fold secara lokal tanpa koneksi internet."""

    def __init__(self) -> None:
        # ZeroGPU: operasi CUDA apa pun di luar fungsi @spaces.GPU akan
        # menembus emulasi dan error ("Low-level CUDA init reached").
        # Jadi engine selalu dibangun di CPU; pindah ke GPU hanya lewat
        # ensure_best_device() yang dipanggil di dalam fungsi ber-GPU.
        self.device = torch.device("cpu")
        self.device_label = "CPU"
        self.logreg_folds = self._load_logreg()
        self.ib_tok, self.ib_model, self.ib_states = self._load_transformer("indobert", "indobert_meta")
        self.tw_tok, self.tw_model, self.tw_states = self._load_transformer(
            "indoberttweet", "indoberttweet_meta"
        )

    def ensure_best_device(self) -> torch.device:
        """Pindah model ke device terbaik yang sedang tersedia.

        Di ZeroGPU, CUDA baru ada di dalam fungsi berdekorator @spaces.GPU,
        jadi device dicek ulang tiap prediksi, bukan cuma saat engine dimuat.
        """
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device != dev:
            self.device = dev
            self.device_label = (
                f"GPU: {torch.cuda.get_device_name(0)}"
                if dev.type == "cuda"
                else "CPU"
            )
            self.ib_model.to(dev)
            self.tw_model.to(dev)
        return dev

    def ensure_cpu(self) -> torch.device:
        """Pindah model kembali ke CPU (untuk fallback kalau ZeroGPU gagal)."""
        if self.device.type != "cpu":
            self.device = torch.device("cpu")
            self.device_label = "CPU"
            self.ib_model.to(self.device)
            self.tw_model.to(self.device)
        return self.device

    def _load_logreg(self):
        joblib_path = ASSETS_DIR / "logreg_5fold.joblib"
        if not joblib_path.exists():
            raise FileNotFoundError(
                f"File {joblib_path} belum ada. Jalankan 'python demo/prepare_offline_assets.py' dulu."
            )
        folds = joblib.load(joblib_path)
        # File ini dibuat dengan sklearn >=1.7 (tanpa atribut multi_class).
        # Kalau runtime memakai sklearn lama yang masih membaca atribut itu,
        # isi dulu supaya predict_proba tidak error.
        for bundle in folds:
            for clf in bundle["classifiers"].values():
                if not hasattr(clf, "multi_class"):
                    clf.multi_class = "multinomial"
        return folds

    def _load_transformer(self, tag: str, meta_subdir: str):
        meta_dir = ASSETS_DIR / meta_subdir
        if not meta_dir.exists():
            raise FileNotFoundError(
                f"Folder {meta_dir} belum ada. Jalankan 'python demo/prepare_offline_assets.py' dulu."
            )
        config = AutoConfig.from_pretrained(str(meta_dir), local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(str(meta_dir), local_files_only=True)
        model = MultiTaskAspectClassifier(config).to(self.device)
        model.eval()
        states = []
        for f in range(5):
            ckpt = CKPT_DIR / f"{tag}_fold{f}_best.pt"
            if not ckpt.exists():
                raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")
            # Simpan state_dict fp16 di RAM agar VRAM GPU tetap hemat (<700 MB) saat presentasi
            states.append(torch.load(ckpt, map_location="cpu", weights_only=True))
        return tokenizer, model, states

    def _predict_logreg(self, text: str) -> np.ndarray:
        fold_probs = np.zeros((5, 6, 3), dtype=np.float64)
        for f, bundle in enumerate(self.logreg_folds):
            X = bundle["vectorizer"].transform([text])
            for i, a in enumerate(ASPECTS):
                clf = bundle["classifiers"][a]
                pr = clf.predict_proba(X)[0]
                c2i = {c: idx for idx, c in enumerate(clf.classes_)}
                fold_probs[f, i, :] = [pr[c2i[l]] for l in LABELS]
        return fold_probs.mean(axis=0)

    @torch.no_grad()
    def _predict_transformer(self, text: str, tokenizer, model, states) -> np.ndarray:
        enc = tokenizer(
            [text],
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        fold_probs = np.zeros((5, 6, 3), dtype=np.float64)
        for f, st in enumerate(states):
            model.load_state_dict({k: v.to(self.device, dtype=torch.float32) for k, v in st.items()})
            model.eval()
            with torch.amp.autocast(self.device.type, enabled=(self.device.type == "cuda")):
                logits = model(input_ids, attention_mask)
            fold_probs[f] = torch.softmax(logits.float(), dim=-1).cpu().numpy()[0]
        return fold_probs.mean(axis=0)

    def predict_all(self, raw_text: str) -> Tuple[str, bool, Dict[str, np.ndarray], float]:
        t0 = time.perf_counter()
        cleaned = fix_mojibake_sloppy_cp1252(raw_text.strip())
        moji_fixed = cleaned != raw_text.strip()
        probs = {
            "indoberttweet": self._predict_transformer(cleaned, self.tw_tok, self.tw_model, self.tw_states),
            "indobert": self._predict_transformer(cleaned, self.ib_tok, self.ib_model, self.ib_states),
            "logreg": self._predict_logreg(cleaned),
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return cleaned, moji_fixed, probs, latency_ms


ENGINE: OfflineEnsembleEngine | None = None
ENGINE_LOCK = threading.Lock()
INIT_ERROR: str | None = None


def get_engine() -> OfflineEnsembleEngine:
    global ENGINE, INIT_ERROR
    if ENGINE is None and INIT_ERROR is None:
        with ENGINE_LOCK:
            if ENGINE is None and INIT_ERROR is None:
                try:
                    ENGINE = OfflineEnsembleEngine()
                except Exception as exc:
                    INIT_ERROR = str(exc)
    if INIT_ERROR is not None:
        raise RuntimeError(INIT_ERROR)
    assert ENGINE is not None
    return ENGINE


def render_empty_state() -> str:
    return """
    <section class="absa-state-box" role="status" aria-live="polite">
      <h2 class="absa-state-title">Belum ada ulasan yang dianalisis</h2>
      <p class="absa-state-desc">
        Ketik ulasan produk fesyen Shopee pada kotak di atas atau pilih salah satu dari 3 contoh uji,
        lalu tekan tombol <strong>Prediksi</strong> untuk membandingkan ketiga model ensemble 5-fold secara berdampingan.
      </p>
    </section>
    """


def render_error_state(title: str, detail: str) -> str:
    return f"""
    <section class="absa-state-box absa-state-error" role="alert" aria-live="assertive">
      <h2 class="absa-state-title">{html.escape(title)}</h2>
      <p class="absa-state-desc">{html.escape(detail)}</p>
    </section>
    """


def render_model_card(
    title: str,
    subtitle: str,
    probs: np.ndarray,
    is_primary: bool = False,
) -> str:
    card_cls = "absa-card absa-card-primary" if is_primary else "absa-card"
    role_tag = (
        '<span class="absa-role-tag absa-role-primary">Model Utama</span>'
        if is_primary
        else '<span class="absa-role-tag">Pembanding</span>'
    )
    rows_html: List[str] = []
    mentioned_count = 0
    for i, asp in enumerate(ASPECTS):
        p = probs[i]
        pred_idx = int(np.argmax(p))
        pred_lbl = LABELS[pred_idx]
        conf = float(p[pred_idx]) * 100.0
        if pred_lbl != "netral":
            mentioned_count += 1
        badge_cls = f"absa-badge absa-badge-{pred_lbl}"
        bar_cls = f"absa-bar-fill absa-bar-{pred_lbl}"
        rows_html.append(
            f"""
            <div class="absa-row">
              <div class="absa-row-top">
                <span class="absa-aspect">{ASPECT_LABELS[asp]}</span>
                <div class="absa-row-right">
                  <span class="{badge_cls}">{LABEL_DISPLAY[pred_lbl]}</span>
                  <span class="absa-conf">{conf:.1f}%</span>
                </div>
              </div>
              <div class="absa-bar-track" role="progressbar" aria-label="Confidence {ASPECT_LABELS[asp]}" aria-valuenow="{conf:.1f}" aria-valuemin="0" aria-valuemax="100">
                <div class="{bar_cls}" style="width: {conf:.1f}%;"></div>
              </div>
              <div class="absa-prob-detail">
                Pos {p[0]*100:.1f}% · Neg {p[1]*100:.1f}% · Net {p[2]*100:.1f}%
              </div>
            </div>
            """
        )

    return f"""
    <article class="{card_cls}" aria-label="Hasil prediksi {html.escape(title)}">
      <div class="absa-card-head">
        <div class="absa-card-title-row">
          <h2 class="absa-card-title">{html.escape(title)}</h2>
          {role_tag}
        </div>
        <p class="absa-card-sub">{html.escape(subtitle)}</p>
        <p class="absa-card-meta">Aspek terdeteksi (non-netral): <strong>{mentioned_count} dari 6</strong></p>
      </div>
      <div class="absa-rows">
        {"".join(rows_html)}
      </div>
    </article>
    """


@_gpu
def run_prediction(raw_text: str) -> str:
    if not raw_text or not raw_text.strip():
        return render_error_state(
            "Teks ulasan masih kosong",
            "Masukkan teks ulasan produk fesyen terlebih dahulu, atau klik salah satu dari 3 contoh uji di atas.",
        )
    try:
        eng = get_engine()
        eng.ensure_best_device()
        cleaned, moji_fixed, probs, latency_ms = eng.predict_all(raw_text)
    except Exception as exc:
        return render_error_state(
            "Gagal menjalankan inferensi model",
            f"Detail: {exc}. Pastikan folder checkpoints/ dan demo/assets/ lengkap.",
        )

    moji_note = (
        f" · Mojibake dipulihkan menjadi: \"{html.escape(cleaned)}\""
        if moji_fixed
        else ""
    )
    meta_bar = f"""
    <div class="absa-meta-strip" role="status" aria-live="polite">
      <span><strong>Status:</strong> Ensemble 5-fold selesai dalam {latency_ms:.0f} ms ({html.escape(eng.device_label)}){moji_note}</span>
      <span>Netral = aspek tidak disebut di ulasan</span>
    </div>
    """

    cards = "".join(
        [
            render_model_card(
                "IndoBERTweet (110,6M)",
                "Ensemble 5-Fold · Gold Macro-F1 0,7430 (p = 0,0104 vs LogReg)",
                probs["indoberttweet"],
                is_primary=True,
            ),
            render_model_card(
                "IndoBERT (124,5M)",
                "Ensemble 5-Fold · Gold Macro-F1 0,6983 · CV Silver 0,8579",
                probs["indobert"],
                is_primary=False,
            ),
            render_model_card(
                "TF-IDF + LogReg",
                "Ensemble 5-Fold · Gold Macro-F1 0,6862 · Baseline Klasik",
                probs["logreg"],
                is_primary=False,
            ),
        ]
    )
    return f'{meta_bar}<section class="absa-grid" aria-label="Perbandingan hasil 3 model">{cards}</section>'


def pick_preset(idx: int) -> Tuple[str, str]:
    text = PRESET_REVIEWS[idx]
    return text, run_prediction(text)


def clear_all() -> Tuple[str, str]:
    return "", render_empty_state()


CUSTOM_CSS = """
:root, .dark {
  --bg-paper: #F8F7F4;
  --bg-card: #FFFFFF;
  --bg-muted: #F0EEE8;
  --ink-primary: #18202B;
  --ink-secondary: #4A5568;
  --border-subtle: #D8D5CE;
  --accent: #B83B12;
  --accent-hover: #962E0D;
  --accent-tint: #FEF2EC;
  --pos-fg: #14532D;
  --pos-bg: #DCFCE7;
  --neg-fg: #991B1B;
  --neg-bg: #FEE2E2;
  --net-fg: #374151;
  --net-bg: #F3F4F6;

  /* Override Gradio dark/light system tokens so OS dark mode never leaks */
  --body-background-fill: #F8F7F4 !important;
  --background-fill-primary: #FFFFFF !important;
  --background-fill-secondary: #F0EEE8 !important;
  --block-background-fill: #FFFFFF !important;
  --block-border-color: #D8D5CE !important;
  --block-label-background-fill: #F0EEE8 !important;
  --block-label-text-color: #18202B !important;
  --block-title-text-color: #18202B !important;
  --body-text-color: #18202B !important;
  --body-text-color-subdued: #4A5568 !important;
  --input-background-fill: #FFFFFF !important;
  --input-border-color: #D8D5CE !important;
  --border-color-primary: #D8D5CE !important;
  color-scheme: light !important;
}

body, .gradio-container, .dark .gradio-container {
  background-color: var(--bg-paper) !important;
  color: var(--ink-primary) !important;
  font-family: 'Carlito', 'Calibri', 'Liberation Sans', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  max-width: 1220px !important;
  margin: 0 auto !important;
  padding: 16px 22px 28px !important;
}

/* Header */
.absa-header {
  border-bottom: 2px solid var(--ink-primary);
  padding-bottom: 10px;
  margin-bottom: 14px;
}
.absa-header h1 {
  font-family: Georgia, 'Caladea', 'Liberation Serif', serif !important;
  font-size: 1.65rem !important;
  line-height: 1.2 !important;
  font-weight: 700 !important;
  color: var(--ink-primary) !important;
  margin: 0 0 4px 0 !important;
}
.absa-header p {
  font-size: 0.94rem !important;
  color: var(--ink-secondary) !important;
  margin: 0 !important;
}

/* Form controls & accessibility */
#review-textbox, #review-textbox .wrap, #review-textbox label {
  background: var(--bg-card) !important;
  color: var(--ink-primary) !important;
  border-color: var(--border-subtle) !important;
}
#review-textbox label span, #review-textbox span[data-testid="block-info"] {
  color: var(--ink-primary) !important;
  font-weight: 700 !important;
  font-size: 0.92rem !important;
}
button, .gr-button {
  cursor: pointer !important;
  min-height: 44px !important;
  border-radius: 6px !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
}
button:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--ink-primary) !important;
  outline-offset: 2px !important;
}
textarea {
  font-size: 16px !important;
  line-height: 1.45 !important;
  background: var(--bg-card) !important;
  color: var(--ink-primary) !important;
  border: 1.5px solid var(--border-subtle) !important;
  border-radius: 6px !important;
}
textarea::placeholder {
  color: #64748B !important;
}
#btn-predict {
  background: var(--accent) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--accent) !important;
}
#btn-predict:hover {
  background: var(--accent-hover) !important;
}
#btn-clear, .preset-btn {
  background: var(--bg-card) !important;
  color: var(--ink-primary) !important;
  border: 1px solid var(--border-subtle) !important;
}
#btn-clear:hover, .preset-btn:hover {
  background: var(--bg-muted) !important;
  border-color: var(--ink-primary) !important;
}

.absa-preset-label {
  font-size: 0.86rem !important;
  font-weight: 700 !important;
  color: var(--ink-secondary) !important;
  margin: 2px 0 2px 0;
}

/* Status & State boxes (force explicit high-contrast text on all children) */
.absa-meta-strip {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 12px;
  margin: 10px 0 12px 0;
  background: var(--bg-muted) !important;
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  font-size: 0.88rem;
  color: var(--ink-primary) !important;
}
.absa-meta-strip span, .absa-meta-strip strong {
  color: var(--ink-primary) !important;
}
.absa-state-box {
  margin-top: 12px;
  padding: 20px 18px;
  background: var(--bg-card) !important;
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
}
.absa-state-error {
  border-color: var(--neg-fg) !important;
  background: var(--neg-bg) !important;
}
.absa-state-title {
  font-family: Georgia, 'Caladea', serif !important;
  font-size: 1.12rem !important;
  margin: 0 0 6px 0 !important;
  color: var(--ink-primary) !important;
}
.absa-state-desc, .absa-state-desc strong {
  margin: 0 !important;
  font-size: 0.94rem !important;
  color: var(--ink-secondary) !important;
}
.absa-state-desc strong {
  color: var(--ink-primary) !important;
}
.absa-state-error .absa-state-title,
.absa-state-error .absa-state-desc,
.absa-state-error .absa-state-desc strong {
  color: var(--neg-fg) !important;
}

/* 3-Model Comparison Grid */
.absa-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  align-items: start;
}
.absa-card {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 13px 14px 12px;
}
.absa-card-primary {
  border: 1.5px solid var(--accent);
  border-top: 4px solid var(--accent);
}
.absa-card-head {
  border-bottom: 1px solid var(--border-subtle);
  padding-bottom: 8px;
  margin-bottom: 10px;
}
.absa-card-title-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}
.absa-card-title {
  font-family: Georgia, 'Caladea', serif !important;
  font-size: 1.06rem !important;
  font-weight: 700 !important;
  margin: 0 !important;
  color: var(--ink-primary) !important;
}
.absa-role-tag {
  font-size: 0.76rem !important;
  font-weight: 700 !important;
  padding: 2px 7px;
  border-radius: 4px;
  background: var(--bg-muted) !important;
  color: var(--ink-secondary) !important;
  white-space: nowrap;
}
.absa-role-primary {
  background: var(--accent-tint) !important;
  color: var(--accent) !important;
  border: 1px solid var(--accent);
}
.absa-card-sub {
  font-size: 0.81rem !important;
  color: var(--ink-secondary) !important;
  margin: 4px 0 3px 0 !important;
}
.absa-card-meta, .absa-card-meta strong {
  font-size: 0.82rem !important;
  color: var(--ink-primary) !important;
  margin: 0 !important;
}

.absa-rows {
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.absa-row {
  padding-bottom: 6px;
  border-bottom: 1px solid #ECEAE4;
}
.absa-row:last-child {
  border-bottom: none;
  padding-bottom: 0;
}
.absa-row-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 3px;
}
.absa-aspect {
  font-weight: 700 !important;
  font-size: 0.9rem !important;
  color: var(--ink-primary) !important;
}
.absa-row-right {
  display: flex;
  align-items: center;
  gap: 6px;
}
.absa-badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 4px;
  font-size: 0.79rem !important;
  font-weight: 700 !important;
}
.absa-badge-positif { background: var(--pos-bg) !important; color: var(--pos-fg) !important; }
.absa-badge-negatif { background: var(--neg-bg) !important; color: var(--neg-fg) !important; }
.absa-badge-netral  { background: var(--net-bg) !important; color: var(--net-fg) !important; }

.absa-conf {
  font-variant-numeric: tabular-nums;
  font-size: 0.85rem !important;
  font-weight: 700 !important;
  color: var(--ink-primary) !important;
  min-width: 44px;
  text-align: right;
}
.absa-bar-track {
  width: 100%;
  height: 5px;
  background: #E8E5DE;
  border-radius: 3px;
  overflow: hidden;
  margin-bottom: 2px;
}
.absa-bar-fill {
  height: 100%;
  border-radius: 3px;
}
.absa-bar-positif { background: var(--pos-fg); }
.absa-bar-negatif { background: var(--neg-fg); }
.absa-bar-netral  { background: #6B7280; }

.absa-prob-detail {
  font-size: 0.75rem !important;
  font-variant-numeric: tabular-nums;
  color: var(--ink-secondary) !important;
}

.absa-footer-note {
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px solid var(--border-subtle);
  font-size: 0.82rem !important;
  color: var(--ink-secondary) !important;
}

@media (max-width: 720px) {
  .absa-grid {
    grid-template-columns: 1fr;
  }
  .gradio-container {
    padding: 12px 10px 24px !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  * {
    transition: none !important;
    animation: none !important;
  }
}
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="Demo ABSA Ulasan Fesyen Shopee (I-Smile 2027)",
        analytics_enabled=False,
    ) as demo:
        gr.HTML(
            """
            <header class="absa-header">
              <h1>Analisis Sentimen Berbasis Aspek Ulasan Fesyen Shopee</h1>
              <p>Perbandingan 3 model Ensemble 5-Fold (IndoBERTweet, IndoBERT 124,5M, TF-IDF + LogReg) pada 6 aspek produk. Inferensi berjalan lokal di server, tanpa API eksternal.</p>
            </header>
            """
        )

        review_input = gr.Textbox(
            label="Teks ulasan Shopee",
            placeholder="Ketik atau tempel ulasan produk fesyen Shopee di sini...",
            lines=3,
            elem_id="review-textbox",
        )

        with gr.Row():
            btn_predict = gr.Button("Prediksi", variant="primary", elem_id="btn-predict", scale=2)
            btn_clear = gr.Button("Bersihkan", variant="secondary", elem_id="btn-clear", scale=1)

        gr.HTML('<div class="absa-preset-label">Contoh uji cepat (klik untuk mengisi dan langsung memprediksi):</div>')
        with gr.Row():
            btn_ex1 = gr.Button(
                '1. Multi-aspek: "Bahannya adem, warnanya cantik, tapi ukurannya kekecilan."',
                elem_classes=["preset-btn"],
            )
            btn_ex2 = gr.Button(
                '2. Implisit: "Kekecilan, kakiku 43."',
                elem_classes=["preset-btn"],
            )
            btn_ex3 = gr.Button(
                '3. Negasi/sarkasme: "Bagus banget... NOT."',
                elem_classes=["preset-btn"],
            )

        output_html = gr.HTML(value=render_empty_state(), elem_id="prediction-output")

        gr.HTML(
            """
            <footer class="absa-footer-note">
              Proyek Research Presentation I-Smile 2027 (Raihan Athallah). Dilatih pada 5.804 ulasan bersih (Clean Design B); evaluasi final pada 349 gold manusia.
            </footer>
            """
        )

        btn_predict.click(fn=run_prediction, inputs=[review_input], outputs=[output_html])
        review_input.submit(fn=run_prediction, inputs=[review_input], outputs=[output_html])
        btn_clear.click(fn=clear_all, inputs=[], outputs=[review_input, output_html])

        btn_ex1.click(fn=lambda: pick_preset(0), inputs=[], outputs=[review_input, output_html])
        btn_ex2.click(fn=lambda: pick_preset(1), inputs=[], outputs=[review_input, output_html])
        btn_ex3.click(fn=lambda: pick_preset(2), inputs=[], outputs=[review_input, output_html])

    return demo


if __name__ == "__main__":
    print("Memuat 3 model ensemble 5-fold secara offline...")
    eng = get_engine()
    print(f"Siap pada {eng.device_label}. Membuka server lokal http://127.0.0.1:7860")
    app = build_demo()
    app.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("ABSA_DEMO_PORT", "7860")),
        share=False,
        inbrowser=False,
        theme=gr.themes.Base(),
        css=CUSTOM_CSS,
        head=(
            "<script>"
            "(function(){function f(){document.documentElement.classList.remove('dark');"
            "if(document.body)document.body.classList.remove('dark');}"
            "f();window.addEventListener('DOMContentLoaded',f);"
            "new MutationObserver(f).observe(document.documentElement,{attributes:true,attributeFilter:['class']});})();"
            "</script>"
        ),
        footer_links=[],
    )
