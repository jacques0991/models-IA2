"""
Script pour créer un modèle Fashion MNIST de démonstration
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import os

print("🔧 Création du modèle Fashion MNIST de démonstration...")

# Créer le dossier model s'il n'existe pas
os.makedirs('model', exist_ok=True)

# Télécharger les données Fashion MNIST
print("📥 Téléchargement des données Fashion MNIST...")
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Normaliser les images
train_images = train_images / 255.0
test_images = test_images / 255.0

# Ajouter une dimension de canal (pour CNN)
train_images = train_images.reshape((train_images.shape[0], 28, 28, 1))
test_images = test_images.reshape((test_images.shape[0], 28, 28, 1))

# Créer un modèle simple
print("🏗️  Construction du modèle...")
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10, activation='softmax')
])

# Compiler le modèle
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Entraîner le modèle (rapidement)
print("🎯 Entraînement du modèle (2 époques)...")
model.fit(train_images, train_labels, epochs=2, validation_split=0.1, verbose=1)

# Évaluer le modèle
print("📊 Évaluation du modèle...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"✅ Précision sur les données de test: {test_acc:.4f}")

# Sauvegarder le modèle
model_path = 'model/fashion_model.keras'
model.save(model_path)
print(f"💾 Modèle sauvegardé: {model_path}")

# Créer aussi une version .h5 pour compatibilité
model_path_h5 = 'model/fashion_model.h5'
model.save(model_path_h5)
print(f"💾 Modèle sauvegardé (format H5): {model_path_h5}")

# Sauvegarder les métadonnées
metadata = {
    'accuracy': float(test_acc),
    'loss': float(test_loss),
    'input_shape': [28, 28, 1],
    'classes': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
}

import json
with open('model/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("🎉 Modèle créé avec succès!")
print(f"📍 Fichiers créés:")
print(f"  - {model_path}")
print(f"  - {model_path_h5}")
print(f"  - model/model_metadata.json")
