import tensorflow as tf
from tensorflow import keras
import numpy as np
import json
import os

print("🎯 Entraînement d'un modèle Fashion MNIST...")

# Données
fashion_mnist = keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Normaliser et reshape
train_images = train_images.reshape(-1, 28, 28, 1) / 255.0
test_images = test_images.reshape(-1, 28, 28, 1) / 255.0

# Modèle CNN simple
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Entraînement rapide
model.fit(train_images, train_labels, epochs=3, validation_split=0.1, verbose=1)

# Évaluation
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\n✅ Précision test: {test_acc:.4f}")

# Sauvegarde
os.makedirs('model', exist_ok=True)
model.save('model/fashion_model.keras')
print("💾 Modèle sauvegardé")

# Métadonnées
metadata = {
    'accuracy': float(test_acc),
    'loss': float(test_loss),
    'input_shape': [28, 28, 1],
    'classes': ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
}

with open('model/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("🎉 Modèle entraîné et sauvegardé!")
