"""FastAPI backend + static host untuk Demo Web ABSA Ulasan Fesyen Shopee.

Membungkus OfflineEnsembleEngine dari demo/app.py agar hasil inferensi 100%
identik dengan Fase 4 dan demo Gradio fallback, sekaligus melayani bundle React
secara lokal & offline dari satu perintah Python.
"""
from __future__ import annotations

import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import gradio as gr

try:
    import spaces  # ZeroGPU di Hugging Face Spaces; tidak ada saat jalan lokal
except ImportError:
    spaces = None


def _gpu(fn):
    """Jalankan fn dengan GPU ZeroGPU kalau tersedia, kalau tidak jalan biasa."""
    return spaces.GPU(fn) if spaces is not None else fn

DEMO_DIR = Path(__file__).resolve().parent
WEB_DIST_DIR = DEMO_DIR / "web" / "dist"

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from app import (  # noqa: E402
    ASPECTS,
    ASPECT_LABELS,
    LABEL_DISPLAY,
    LABELS,
    PRESET_REVIEWS,
    build_demo,
    get_engine,
)
import app as absa_gradio  # noqa: E402 — baca ENGINE tanpa memuat model

MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "logreg",
        "name": "TF-IDF + LogReg",
        "params": "Klasik",
        "role": "Baseline",
        "is_primary": False,
        "gold_macro_f1": "0,6862",
        "subtitle": "Ensemble 5-Fold · Gold Macro-F1 0,6862 · Baseline Klasik",
    },
    {
        "id": "indobert",
        "name": "IndoBERT",
        "params": "124,5M",
        "role": "Pembanding",
        "is_primary": False,
        "gold_macro_f1": "0,6983",
        "subtitle": "Ensemble 5-Fold · Gold Macro-F1 0,6983 · CV Silver 0,8579",
    },
    {
        "id": "indoberttweet",
        "name": "IndoBERTweet",
        "params": "110,6M",
        "role": "Model Utama",
        "is_primary": True,
        "gold_macro_f1": "0,7430",
        "subtitle": "Ensemble 5-Fold · Gold Macro-F1 0,7430 (p = 0,0104 vs LogReg)",
    },
]

PRESET_ITEMS = [
    {
        "id": "multi-aspek",
        "tag": "Multi-aspek",
        "description": "Pujian bahan & warna sekaligus keluhan ukuran",
        "text": PRESET_REVIEWS[0],
    },
    {
        "id": "implisit",
        "tag": "Implisit",
        "description": "Keluhan ukuran tanpa kata sifat eksplisit di aspek lain",
        "text": PRESET_REVIEWS[1],
    },
    {
        "id": "sarkasme",
        "tag": "Negasi / sarkasme",
        "description": "Kata positif yang dibalik oleh penegasian di akhir",
        "text": PRESET_REVIEWS[2],
    },
]


class PredictRequest(BaseModel):
    text: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Model dimuat di thread latar saat startup (tidak memblokir server),
    # supaya badge "Menghubungkan..." berubah sendiri begitu model siap,
    # tanpa menunggu prediksi pertama. Server tetap cepat siap karena
    # unduh checkpoint tidak menahan startup. Engine dibangun di CPU dulu
    # (lihat OfflineEnsembleEngine), jadi aman di luar fungsi @spaces.GPU.
    def _warmup() -> None:
        try:
            get_engine()
            print("Warmup selesai: model siap.")
        except Exception as exc:  # noqa: BLE001 — warmup gagal, prediksi pertama akan mencoba lagi
            print(f"Warmup gagal (prediksi pertama akan mencoba lagi): {exc}")

    threading.Thread(target=_warmup, daemon=True).start()
    print("Server siap. Model (3 ensemble 5-fold) dimuat di latar.")
    yield


app = FastAPI(
    title="ABSA Ulasan Fesyen Shopee API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:7860",
        "http://localhost:7860",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _format_model_result(meta: Dict[str, Any], probs: np.ndarray) -> Dict[str, Any]:
    aspect_rows = []
    mentioned_count = 0
    for idx, asp in enumerate(ASPECTS):
        p = probs[idx]
        pred_idx = int(np.argmax(p))
        pred_lbl = LABELS[pred_idx]
        conf = round(float(p[pred_idx]) * 100.0, 2)
        if pred_lbl != "netral":
            mentioned_count += 1
        aspect_rows.append(
            {
                "key": asp,
                "label": ASPECT_LABELS[asp],
                "prediction": pred_lbl,
                "prediction_label": LABEL_DISPLAY[pred_lbl],
                "confidence": conf,
                "probs": {
                    "positif": round(float(p[0]) * 100.0, 2),
                    "negatif": round(float(p[1]) * 100.0, 2),
                    "netral": round(float(p[2]) * 100.0, 2),
                },
            }
        )

    return {
        **meta,
        "mentioned_count": mentioned_count,
        "aspects": aspect_rows,
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    eng = absa_gradio.ENGINE
    if eng is None:
        return {
            "status": "starting",
            "offline": True,
            "device": None,
            "cuda": torch.cuda.is_available(),
            "aspects": [{"key": a, "label": ASPECT_LABELS[a]} for a in ASPECTS],
            "models": MODEL_CATALOG,
            "presets": PRESET_ITEMS,
        }
    return {
        "status": "ready",
        "offline": True,
        "device": eng.device_label,
        "cuda": torch.cuda.is_available(),
        "aspects": [{"key": a, "label": ASPECT_LABELS[a]} for a in ASPECTS],
        "models": MODEL_CATALOG,
        "presets": PRESET_ITEMS,
    }


@_gpu
def _predict_with_gpu(eng, raw_text: str):
    """Inferensi lewat ZeroGPU. Dipanggil di dalam try di endpoint,
    supaya kalau wrapper GPU gagal, errornya terlihat dan bisa fallback CPU."""
    eng.ensure_best_device()
    return eng.predict_all(raw_text)


@app.post("/api/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    raw_text = (req.text or "").strip()
    if not raw_text:
        raise HTTPException(
            status_code=400,
            detail="Teks ulasan masih kosong. Masukkan teks ulasan produk fesyen atau pilih salah satu contoh uji.",
        )

    try:
        eng = get_engine()
        try:
            cleaned, moji_fixed, probs_map, latency_ms = _predict_with_gpu(eng, raw_text)
        except Exception as gpu_exc:
            # ZeroGPU tidak tersedia/gagal dari endpoint FastAPI — fallback CPU.
            print(f"ZeroGPU gagal ({gpu_exc}), fallback ke CPU.")
            eng.ensure_cpu()
            cleaned, moji_fixed, probs_map, latency_ms = eng.predict_all(raw_text)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal menjalankan inferensi model: {exc}",
        ) from exc

    formatted_models = [
        _format_model_result(meta, probs_map[meta["id"]]) for meta in MODEL_CATALOG
    ]

    disagreements: List[str] = []
    for i, asp in enumerate(ASPECTS):
        preds = {m["aspects"][i]["prediction"] for m in formatted_models}
        if len(preds) > 1:
            disagreements.append(asp)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "mojibake_fixed": moji_fixed,
        "latency_ms": round(latency_ms, 1),
        "device": eng.device_label,
        "disagreements": disagreements,
        "models": formatted_models,
    }


# Gradio fallback di-mount di /gradio SEBELUM static mount, supaya:
# (1) ZeroGPU mendeteksi fungsi @spaces.GPU (run_prediction) saat startup,
# (2) rute /gradio tidak tertelan oleh StaticFiles di "/".
# Urutan rute: /api/* -> /gradio/* -> /* (React SPA).
if WEB_DIST_DIR.exists():
    app = gr.mount_gradio_app(app, build_demo(), path="/gradio")
    app.mount("/", StaticFiles(directory=WEB_DIST_DIR, html=True), name="spa")
else:
    @app.get("/")
    def _no_frontend():
        return JSONResponse(
            {
                "detail": "Frontend belum di-build. Jalankan 'npm run build' di folder demo/web/ terlebih dahulu."
            },
            status_code=503,
        )


def main() -> None:
    host = os.environ.get("ABSA_DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("ABSA_DEMO_PORT", "7860"))
    print(f"Membuka server demo lokal di http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
