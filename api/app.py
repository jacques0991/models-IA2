from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
import cv2
import io
from PIL import Image
import json
import time
import logging
from datetime import datetime
import psutil
import os

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fashion Classifier API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle
MODEL_PATH = "model/fashion_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Métadonnées du modèle
with open("model/model_metadata.json", "r") as f:
    model_metadata = json.load(f)

CLASS_NAMES = model_metadata["class_names"]

# Métriques en mémoire (pour démonstration)
# En production, utiliser une base de données
prediction_metrics = {
    "total_predictions": 0,
    "successful_predictions": 0,
    "failed_predictions": 0,
    "avg_inference_time": 0,
    "predictions_per_class": {name: 0 for name in CLASS_NAMES}
}

def preprocess_image(image_bytes):
    """Prétraitement de l'image"""
    try:
        # Convertir bytes en image PIL
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        # Redimensionner
        image = image.resize((28, 28))
        
        # Convertir en numpy array
        image_array = np.array(image)
        
        # Normaliser
        image_array = image_array.astype('float32') / 255.0
        
        # Ajouter dimensions batch et channel
        image_array = np.expand_dims(image_array, axis=0)  # batch
        image_array = np.expand_dims(image_array, axis=-1)  # channel
        
        return image_array
    except Exception as e:
        logger.error(f"Erreur prétraitement: {e}")
        raise

@app.get("/")
async def root():
    """Endpoint de santé"""
    return {
        "status": "healthy",
        "service": "fashion-classifier",
        "version": "1.0.0",
        "model_version": model_metadata.get("version", "1.0"),
        "model_accuracy": model_metadata.get("accuracy", "unknown")
    }

@app.get("/health")
async def health_check():
    """Vérification complète de la santé"""
    system_info = {
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_usage": psutil.disk_usage('/').percent,
        "uptime": time.time() - psutil.boot_time()
    }
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "system": system_info,
        "model_loaded": model is not None,
        "total_predictions": prediction_metrics["total_predictions"]
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Endpoint de prédiction"""
    start_time = time.time()
    
    try:
        # Lire l'image
        contents = await file.read()
        
        # Prétraitement
        processed_image = preprocess_image(contents)
        
        # Prédiction
        predictions = model.predict(processed_image, verbose=0)
        
        # Post-traitement
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = float(np.max(predictions[0]))
        
        inference_time = time.time() - start_time
        
        # Mettre à jour les métriques
        prediction_metrics["total_predictions"] += 1
        prediction_metrics["successful_predictions"] += 1
        prediction_metrics["predictions_per_class"][predicted_class] += 1
        
        # Mettre à jour le temps moyen d'inférence
        current_avg = prediction_metrics["avg_inference_time"]
        n = prediction_metrics["successful_predictions"]
        prediction_metrics["avg_inference_time"] = (current_avg * (n-1) + inference_time) / n
        
        logger.info(f"Prédiction réussie: {predicted_class} ({confidence:.2%}) en {inference_time:.3f}s")
        
        return {
            "success": True,
            "prediction": predicted_class,
            "confidence": confidence,
            "all_predictions": [
                {"class": CLASS_NAMES[i], "confidence": float(predictions[0][i])}
                for i in range(len(CLASS_NAMES))
            ],
            "inference_time": inference_time,
            "model_version": model_metadata.get("version", "1.0")
        }
        
    except Exception as e:
        prediction_metrics["failed_predictions"] += 1
        logger.error(f"Erreur prédiction: {e}")
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Endpoint pour récupérer les métriques"""
    return {
        "timestamp": datetime.now().isoformat(),
        "metrics": prediction_metrics,
        "system": {
            "cpu": psutil.cpu_percent(),
            "memory": psutil.virtual_memory().percent,
            "disk": psutil.disk_usage('/').percent
        }
    }

@app.get("/model/info")
async def model_info():
    """Informations sur le modèle"""
    return {
        "name": "Fashion MNIST Classifier",
        "version": model_metadata.get("version", "1.0"),
        "architecture": model_metadata.get("architecture", "CNN"),
        "input_shape": model_metadata.get("input_shape", [28, 28, 1]),
        "classes": CLASS_NAMES,
        "training_accuracy": model_metadata.get("accuracy", "unknown"),
        "last_trained": model_metadata.get("last_trained", "unknown")
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
