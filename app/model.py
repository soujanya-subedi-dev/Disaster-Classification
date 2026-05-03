# backend/model.py

import torch
from torchvision import models
from logger import setup_logger

logger = setup_logger("model")

def load_model(model_path: str, device: str = "cpu"):
    logger.info(f"Loading model from {model_path} on {device}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names", None)
        img_size = checkpoint.get("img_size", 224)
    else:
        state_dict = checkpoint
        class_names = None
        img_size = 224

    model = models.efficientnet_b0(pretrained=False)
    model.classifier[1] = torch.nn.Linear(1280, 4)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    logger.info("Model loaded successfully")

    return model, class_names, img_size