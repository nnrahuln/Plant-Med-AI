import io
import os
import pickle

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

BASE = os.path.dirname(os.path.abspath(__file__))
CLASS_FILE = os.path.join(BASE, "class_indices.pkl")
WEIGHTS_FILE = os.path.join(BASE, "model_weights.weights.h5")
EXCEL_FILE = os.path.join(BASE, "sci -123.xlsx")

with open(CLASS_FILE, "rb") as f:
    ci = pickle.load(f)
idx_to_class = {int(v): k for k, v in ci.items()}

base = keras.applications.InceptionV3(weights=None, include_top=False, input_shape=(224, 224, 3))
model = keras.Sequential(
    [
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(idx_to_class), activation="softmax"),
    ]
)
model.build((None, 224, 224, 3))
model.load_weights(WEIGHTS_FILE)

df = pd.read_excel(EXCEL_FILE).fillna("N/A")

app = FastAPI(title="PLANTMED API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def lookup_metadata(plant_name: str) -> dict:
    m = df[df["Scientific_name"].astype(str).str.strip().str.lower() == plant_name.strip().lower()]
    if m.empty:
        return {}
    d = m.iloc[0]
    return {
        "kannada_name": str(d.get("Kannada Name", "N/A")),
        "parts_used": str(d.get("Parts_used", "N/A")),
        "parts_used_kn": str(d.get("Parts_used_kn", d.get("Parts_used", "N/A"))),
        "uses": str(d.get("Uses", "N/A")),
        "uses_kn": str(d.get("Uses_kn", d.get("Uses", "N/A"))),
        "grown_area": str(d.get("Grown_Area", "N/A")),
        "grown_area_kn": str(d.get("Grown_Area_kn", d.get("Grown_Area", "N/A"))),
        "preparation_en": str(d.get("Preparation_method", "N/A")),
        "preparation_kn": str(d.get("Preperation method(Kannada)", "N/A")),
    }


@app.get("/health")
def health():
    return {"status": "ok", "classes": len(idx_to_class), "database_records": len(df)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Upload an image file.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    arr = keras_image.img_to_array(img.resize((224, 224)))
    arr = preprocess_input(np.expand_dims(arr, 0))
    p = model.predict(arr, verbose=0)[0]
    ids = np.argsort(p)[::-1][:5]
    top_name = idx_to_class[int(ids[0])]

    return {
        "prediction": top_name,
        "confidence": round(float(p[ids[0]]) * 100, 2),
        "details": lookup_metadata(top_name),
        "top5": [
            {"name": idx_to_class[int(i)], "confidence": round(float(p[i]) * 100, 2)}
            for i in ids
        ],
    }
