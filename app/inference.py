# backend/inference.py

import torch
import torch.nn.functional as F
from torchvision import transforms
from app.utils import read_image
from logger import setup_logger

logger = setup_logger("inference")


def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def predict(image_bytes: bytes, model, class_names, img_size: int, device: str = "cpu"):
    try:
        transform = build_transform(img_size)

        image = read_image(image_bytes)
        tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(tensor)
            probs = F.softmax(outputs, dim=1)

        confidence, pred_idx = torch.max(probs, dim=1)

        prediction = (
            class_names[pred_idx.item()]
            if class_names else str(pred_idx.item())
        )

        result = {
            "prediction": prediction,
            "confidence": float(confidence.item())
        }

        logger.info(f"Prediction: {result}")
        return result

    except Exception as e:
        logger.error(f"Inference error: {str(e)}")
        raise