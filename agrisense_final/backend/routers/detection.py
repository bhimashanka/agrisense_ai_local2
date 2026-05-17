"""
Detection Router — CNN-based Plant Disease Detection
FULLY FIXED VERSION
"""

from fastapi import APIRouter, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List
import logging
import io
import os
import json
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)
router = APIRouter()

# =========================================================
# BASE PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_agrisense_model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "models", "class_names.json")

IMG_SIZE = (224, 224)

# =========================================================
# LOAD CLASS NAMES
# =========================================================

# IMPORTANT:
# Create class_names.json from training notebook.
# This guarantees SAME class order as training.

DEFAULT_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Cotton_Healthy",
    "Cotton_Bacterial_Blight",
    "Cotton_Curl_Virus",
    "Rice_Bacterial_leaf_blight",
    "Rice_Brown_spot",
    "Rice_Leaf_smut",
    "Rice_Healthy",
    "Sugarcane_Healthy",
    "Sugarcane_Mosaic",
    "Sugarcane_RedRot",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

if os.path.exists(CLASS_PATH):
    with open(CLASS_PATH, "r") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = DEFAULT_CLASSES

# =========================================================
# RESPONSE MODELS
# =========================================================

class Prediction(BaseModel):
    label: str
    confidence: float


class DetectionResult(BaseModel):
    disease: str
    crop: str
    severity: str
    confidence: float
    top_predictions: List[Prediction]
    model_version: str = "cnn-v2"


_model = None


# =========================================================
# LOAD MODEL
# =========================================================

def get_model():
    global _model

    if _model is not None:
        return _model

    if not os.path.exists(CNN_MODEL_PATH):
        raise RuntimeError(f"Model not found: {CNN_MODEL_PATH}")

    try:
        import tensorflow as tf

        _model = tf.keras.models.load_model(CNN_MODEL_PATH)

        output_units = _model.output_shape[-1]

        logger.info(f"Model output units: {output_units}")
        logger.info(f"CLASS_NAMES count: {len(CLASS_NAMES)}")

        if output_units != len(CLASS_NAMES):
            raise RuntimeError(
                f"Mismatch: model has {output_units} outputs but "
                f"CLASS_NAMES has {len(CLASS_NAMES)} classes"
            )
            
        logger.info("✅ Disease model loaded successfully")

        return _model

    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image_bytes: bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Resize
        img = img.resize(IMG_SIZE)

        # Convert to numpy
        img_array = np.array(img).astype("float32")

        # Normalize
        img_array = img_array / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    except Exception as e:
        raise RuntimeError(f"Image preprocessing failed: {str(e)}")


# =========================================================
# LABEL PARSER
# =========================================================

def parse_label(label: str):

    if "___" in label:
        crop, disease = label.split("___", 1)
    else:
        parts = label.split("_", 1)
        crop = parts[0]
        disease = parts[1] if len(parts) > 1 else "Healthy"

    disease = disease.replace("_", " ")

    return crop, disease


# =========================================================
# SEVERITY
# =========================================================

def compute_severity(disease: str, confidence: float):

    if "healthy" in disease.lower():
        return "Healthy"

    if confidence < 0.60:
        return "Mild"
    elif confidence < 0.85:
        return "Moderate"
    else:
        return "Severe"


# =========================================================
# PREDICTION
# =========================================================

def run_inference(image_bytes: bytes):

    model = get_model()

    img_array = preprocess_image(image_bytes)

    predictions = model.predict(img_array, verbose=0)[0]

    logger.info(f"Raw Predictions: {predictions}")

    # Top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = []

    for idx in top_indices:
        top_predictions.append(
            Prediction(
                label=CLASS_NAMES[idx],
                confidence=float(predictions[idx])
            )
        )

    best_index = top_indices[0]
    best_label = CLASS_NAMES[best_index]
    best_confidence = float(predictions[best_index])

    crop, disease = parse_label(best_label)

    return DetectionResult(
        disease=disease,
        crop=crop,
        severity=compute_severity(disease, best_confidence),
        confidence=best_confidence,
        top_predictions=top_predictions,
    )

# =========================================================
# API ROUTE
# =========================================================

@router.post(
    "/detect",
    response_model=DetectionResult,
    summary="Detect plant disease from image"
)
async def detect_disease(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    try:
        result = run_inference(image_bytes)

        logger.info(
            f"Prediction: {result.crop} | {result.disease} | {result.confidence:.2%}"
        )

        return result

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}", exc_info=True)

        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {str(e)}"
        )