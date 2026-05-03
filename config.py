# backend/config.py

import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    MODEL_PATH: str = os.getenv("MODEL_PATH", "./models/disaster_model.pth")
    DEVICE: str = os.getenv("DEVICE", "cpu")

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))

    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

settings = Settings()