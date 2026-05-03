# Disaster Image Classification System (FastAPI + PyTorch)

A production-ready backend system for **disaster image classification** using a fine-tuned EfficientNet-B0 model.  
This project demonstrates how to move from a trained deep learning model to a **deployable inference API**.

---

## 🚀 Overview

This system provides a REST API that classifies images into disaster categories:

- Cyclone  
- Earthquake  
- Flood  
- Wildfire  

The backend is built using **FastAPI** and integrates a **PyTorch inference pipeline** for real-time predictions.

---

## 🧠 Model Summary

- **Architecture:** EfficientNet-B0 (ImageNet pretrained)
- **Framework:** PyTorch
- **Input Size:** 224 × 224
- **Techniques Used:**
  - Transfer Learning
  - Mixup Regularization
  - Data Augmentation
  - Partial Fine-Tuning

### 📊 Performance

| Metric              | Score  |
|--------------------|--------|
| Validation Accuracy| ~95.5% |
| Test Accuracy      | ~92.0% |

---

## 🏗️ System Architecture

```

Frontend (optional)
↓
FastAPI Backend
↓
PyTorch Inference
↓
Prediction Response (JSON)

```

---

## 📁 Project Structure

```

backend/
│
├── app/
│   ├── main.py          # FastAPI entry point
│   ├── model.py         # Model loading
│   ├── inference.py     # Prediction logic
│   ├── utils.py         # Image handling
│   ├── config.py        # Environment config
│   ├── logger.py        # Logging setup
│   └── **init**.py
│
├── models/
│   └── disaster_model.pth
│
├── requirements.txt
└── .env

````

---

## ⚙️ Setup Instructions

### 1. Clone Repository

```bash
git clone <your-repo-url>
cd Disaster-Classification/backend
````

---

### 2. Create Virtual Environment

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Configure Environment

Create a `.env` file:

```env
MODEL_PATH=backend/models/disaster_model.pth
DEVICE=cpu
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO
```

---

### 5. Run the Server

```bash
uvicorn app.main:app --reload
```

Open:

```
http://127.0.0.1:8000/docs
```

---

## 🔌 API Endpoints

### 1. Health Check

```
GET /health
```

Response:

```json
{
  "status": "ok",
  "device": "cpu"
}
```

---

### 2. Predict Disaster

```
POST /predict
```

**Input:**

* Multipart form-data
* Image file

**Response:**

```json
{
  "prediction": "flood",
  "confidence": 0.94
}
```

---

## 🧪 Example Usage (Python)

```python
import requests

url = "http://127.0.0.1:8000/predict"
files = {"file": open("test.jpg", "rb")}

response = requests.post(url, files=files)
print(response.json())
```

---

## 🧩 Key Design Decisions

### 1. Metadata-driven model loading

* Class names and image size stored in checkpoint
* Avoids hardcoding

---

### 2. Separation of concerns

* `model.py` → model loading
* `inference.py` → prediction logic
* `main.py` → API layer

---

### 3. Production considerations

* Model loaded once at startup
* Uses `torch.no_grad()` for inference
* Configurable via `.env`
* Logging integrated

---

## ⚠️ Limitations

* Confusion between **Flood and Earthquake** due to visual similarity
* Performance depends on image quality and lighting
* Not intended for critical real-time disaster decision systems

---

## 🔮 Future Improvements

* Add Grad-CAM explainability endpoint
* Batch inference support
* Frontend UI (React)
* Docker deployment
* Model upgrade (EfficientNet-B3 / ConvNeXt)

---

## 📜 License

Apache 2.0

---

## 👤 Author

**Soujanya Subedi**
Machine Learning Engineer / Electronics and Communication Engineer


## Link to Notebook: 
https://www.kaggle.com/code/soujanyasubedi999/disaster-classification

```
---

