from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import io
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    model = YOLO("best.pt")
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
@app.get('/')
async def root():
    return {"message": "Alzheimer Detection API"}
@app.post('/alzheimer')
async def detect_alzheimer(file:UploadFile=File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    results = model(image)
    probs = results[0].probs
    class_id = int(probs.top1)
    confidence = float(probs.top1conf)
    print(results[0].names[class_id])
    print(round(confidence, 3))
    return {
        "prediction": results[0].names[class_id],
        "confidence": round(confidence, 3),
    }
    
