# backend/main.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch

from app.model import load_model
from app.inference import predict
from config import settings
from logger import setup_logger

logger = setup_logger("main")

app = FastAPI(title="Disaster Prediction API")


# ---- CORS ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Load Model ----
model, class_names, img_size = load_model(
    settings.MODEL_PATH,
    settings.DEVICE if settings.DEVICE != "auto"
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

DEVICE = settings.DEVICE if settings.DEVICE != "auto" else (
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---- Routes ----

@app.get("/")
def root():
    return {"message": "API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        contents = await file.read()

        result = predict(
            image_bytes=contents,
            model=model,
            class_names=class_names,
            img_size=img_size,
            device=DEVICE
        )

        return result

    except Exception as e:
        logger.error(f"API error: {str(e)}")
        raise HTTPException(status_code=500, detail="Prediction failed")