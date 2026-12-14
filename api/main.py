"""
Doordristi Model Service — FastAPI Prediction API
Provides real-time Western Ghats species classification using fine-tuned YOLOv8n-cls.
"""

import os
import io
import json
import tempfile
import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

app = FastAPI(
    title="Doordristi Western Ghats Species Classifier",
    description="Inference API serving fine-tuned YOLOv8n classification on 14 Western Ghats indicator classes.",
    version="1.0.0"
)

# Narrow CORS to authorized frontend origins (Vercel production and local development)
ALLOWED_ORIGINS = [
    "https://indradhanu-main.vercel.app",
    "http://localhost:8000",
    "http://localhost:5173",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:5173",
    "http://192.168.10.6:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"https?://.*",
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Path configuration
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_SERVICE_DIR = CURRENT_DIR.parent
WEIGHTS_PATH = ROOT_SERVICE_DIR / "weights" / "best.pt"
SPECIES_JSON_PATH = CURRENT_DIR / "species.json"

# Load taxonomy dictionary
species_registry = {}
if SPECIES_JSON_PATH.exists():
    with open(SPECIES_JSON_PATH, "r", encoding="utf-8") as f:
        species_registry = json.load(f)

# Cached model instance
_model_instance = None
_birdnet_instance = None

def get_model():
    """Loads and caches the fine-tuned YOLO classification model."""
    global _model_instance
    if _model_instance is not None:
        return _model_instance

    if not WEIGHTS_PATH.exists():
        return None

    try:
        from ultralytics import YOLO
        _model_instance = YOLO(str(WEIGHTS_PATH))
        return _model_instance
    except Exception as e:
        print(f"Error loading model from {WEIGHTS_PATH}: {e}")
        return None

def get_birdnet_model():
    """Loads and caches the pre-trained BirdNET model."""
    global _birdnet_instance
    if _birdnet_instance is not None:
        return _birdnet_instance
    try:
        from birdnet.models import ModelV2M4
        _birdnet_instance = ModelV2M4()
        return _birdnet_instance
    except Exception as e:
        print(f"Error loading BirdNET model: {e}")
        return None

TRACKED_BIRD_TAXA = {
    "anthracoceros coronatus": "malabar_pied_hornbill",
    "psilopogon pyrolophus": "fire_tufted_barbet",
    "pavo cristatus": "indian_peafowl",
    "myophonus horsfieldii": "malabar_whistling_thrush"
}

@app.get("/", tags=["Monitoring"])
def root():
    """Service status and link to documentation."""
    return {
        "service": "Doordristi Model Service",
        "status": "online",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", tags=["Monitoring"])
def health_check():
    """
    Lightweight health check endpoint reporting API status.
    Does NOT eagerly load BirdNET or heavy models to prevent memory exhaustion on 512MB containers.
    """
    weights_ok = WEIGHTS_PATH.exists()
    return {
        "status": "ok",
        "model_loaded": _model_instance is not None,
        "birdnet_loaded": _birdnet_instance is not None,
        "weights_path": str(WEIGHTS_PATH),
        "weights_exist": weights_ok
    }

@app.post("/predict", tags=["Inference"])
async def predict_species(file: UploadFile = File(...)):
    """
    Accepts an uploaded field camera trap photo and returns top-1 and top-3 species predictions.
    """
    # 1. Validate uploaded file format first
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file type '{file.content_type}'. Please upload an image file (JPEG, PNG, WEBP)."
        )

    # 2. Verify weights exist before processing
    if not WEIGHTS_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model weights not found. Train the model first (see training/README.md)."
        )

    # 3. Read image bytes and verify with PIL
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid or readable image."
        )

    # 4. Load model
    model = get_model()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model weights not found. Train the model first (see training/README.md)."
        )

    # 5. Execute inference
    try:
        results = model.predict(source=image, imgsz=224, verbose=False)
        probs = results[0].probs
        names = model.names

        top1_idx = int(probs.top1)
        top1_conf = float(probs.top1conf)
        top1_class = names.get(top1_idx, str(top1_idx))

        # Get top 3
        top5_indices = probs.top5[:3]
        top3_list = []
        for idx in top5_indices:
            cls_name = names.get(idx, str(idx))
            conf = float(probs.data[idx])
            meta = species_registry.get(cls_name, {})
            top3_list.append({
                "species": meta.get("common_name", cls_name.replace("_", " ").title()),
                "scientific_name": meta.get("scientific_name", "Unknown Taxon"),
                "class": cls_name,
                "confidence": round(conf, 4)
            })

        top1_meta = species_registry.get(top1_class, {})
        is_verified = bool(top1_conf >= 0.65)

        return {
            "species": top1_meta.get("common_name", top1_class.replace("_", " ").title()),
            "scientific_name": top1_meta.get("scientific_name", "Unknown Taxon"),
            "class": top1_class,
            "confidence": round(top1_conf, 4),
            "is_verified": is_verified,
            "threshold": 0.65,
            "status": "verified" if is_verified else "uncertain_anthropogenic",
            "top3": top3_list
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}"
        )

@app.post("/predict-audio", tags=["Inference"])
async def predict_audio(file: UploadFile = File(...)):
    """
    Accepts an uploaded field bioacoustic recording (.mp3, .wav, .m4a, .ogg)
    and executes BirdNET species classification.
    """
    # 1. Format and extension validation
    filename = (file.filename or "").lower()
    valid_exts = {".mp3", ".wav", ".m4a", ".ogg"}
    file_ext = Path(filename).suffix

    is_audio_content = file.content_type and any(
        file.content_type.startswith(p) for p in ["audio/", "video/ogg", "application/ogg"]
    )

    if file_ext not in valid_exts and not is_audio_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid audio format '{file.content_type}'. Please upload an audio file (.mp3, .wav, .m4a, .ogg)."
        )

    # 2. Check BirdNET model availability
    birdnet_model = get_birdnet_model()
    if birdnet_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="BirdNET bioacoustic model service is currently unavailable."
        )

    # 3. Read audio bytes and enforce 10 MB limit
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio file size exceeds the 10 MB limit."
        )

    # 4. Save to temporary file for BirdNET analysis
    ext = file_ext if file_ext in valid_exts else ".wav"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        temp_file.write(contents)
        temp_file.flush()
        temp_path = Path(temp_file.name)
        temp_file.close()

        # Western Ghats location filter (lat: 17.9, lon: 73.7) if supported
        filter_species = None
        try:
            if hasattr(birdnet_model, "predict_species_at_location_and_time"):
                current_week = datetime.date.today().isocalendar()[1]
                area_species = birdnet_model.predict_species_at_location_and_time(17.9, 73.7, week=current_week)
                if area_species:
                    filter_species = set(area_species.keys())
        except Exception as filter_err:
            print(f"Location filter skipped: {filter_err}")

        # Execute prediction
        if filter_species:
            raw_predictions = birdnet_model.predict_species_within_audio_file(temp_path, filter_species=filter_species)
        else:
            raw_predictions = birdnet_model.predict_species_within_audio_file(temp_path)

        detections = []
        if raw_predictions:
            for (start_sec, end_sec), species_dict in raw_predictions.items():
                if not species_dict:
                    continue
                for label, conf in species_dict.items():
                    conf_float = float(conf)
                    if conf_float >= 0.25:
                        if "_" in label:
                            sci_name, comm_name = label.split("_", 1)
                        else:
                            sci_name, comm_name = label, label

                        sci_clean = sci_name.strip()
                        comm_clean = comm_name.strip()
                        sci_lower = sci_clean.lower()

                        is_tracked = sci_lower in TRACKED_BIRD_TAXA
                        species_id = TRACKED_BIRD_TAXA.get(sci_lower, None)

                        detections.append({
                            "common_name": comm_clean,
                            "scientific_name": sci_clean,
                            "confidence": round(conf_float, 4),
                            "segment_start": float(start_sec),
                            "segment_end": float(end_sec),
                            "tracked_species": is_tracked,
                            "species_id": species_id
                        })

        # Sort detections by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        if not detections:
            return {
                "detections": [],
                "message": "No bird call identified in this recording"
            }

        return {
            "detections": detections,
            "total_detections": len(detections),
            "top_detection": detections[0]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio classification failed: {str(e)}"
        )
    finally:
        try:
            if os.path.exists(temp_file.name):
                os.remove(temp_file.name)
        except Exception:
            pass

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
