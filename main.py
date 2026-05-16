from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import pickle
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = 'fruit_freshness_model.h5'
LABEL_PATH = 'idx_to_label.pkl'
IMG_SIZE = 128

model = None
labels = None

def load_model():
    global model, labels
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_PATH, 'rb') as f:
        labels = pickle.load(f)
    print("Model loaded")

@app.on_event("startup")
async def startup():
    load_model()

@app.get("/")
async def root():
    return FileResponse("index.html")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        pred = model.predict(img_array, verbose=0)
        idx = int(np.argmax(pred[0]))
        confidence = float(pred[0][idx])
        
        result = labels[idx]
        
        return {
            "result": result,
            "confidence": round(confidence * 100, 2)
        }
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
