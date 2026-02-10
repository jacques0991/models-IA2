import numpy as np
from PIL import Image
import os

# Créer le dossier de test
os.makedirs('test_images', exist_ok=True)

# Classes Fashion MNIST pour référence
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

print("🎨 Création d'images de test...")

# 1. Image type "T-shirt" (classe 0)
img_shirt = np.zeros((28, 28), dtype=np.uint8)
# Créer un T-shirt simple
for i in range(5, 23):
    for j in range(3, 8):
        img_shirt[i, j] = 200  # Col
for i in range(28):
    for j in range(8, 20):
        img_shirt[i, j] = 150  # Corps

Image.fromarray(img_shirt).save('test_images/t_shirt.png')
print("✅ test_images/t_shirt.png créé (T-shirt/top)")

# 2. Image type "Trouser" (classe 1)
img_trouser = np.zeros((28, 28), dtype=np.uint8)
# Créer un pantalon
for i in range(12, 16):
    for j in range(5, 12):
        img_trouser[i, j] = 100  # Jambe gauche
    for j in range(16, 23):
        img_trouser[i, j] = 100  # Jambe droite

Image.fromarray(img_trouser).save('test_images/trouser.png')
print("✅ test_images/trouser.png créé (Trouser)")

# 3. Image type "Shoe" (classe 9 - ankle boot)
img_shoe = np.zeros((28, 28), dtype=np.uint8)
# Créer une chaussure
for i in range(18, 26):
    for j in range(10, 18):
        if (i-22)**2/16 + (j-14)**2/9 <= 1:
            img_shoe[i, j] = 80

Image.fromarray(img_shoe).save('test_images/shoe.png')
print("✅ test_images/shoe.png créé (Ankle boot)")

# 4. Image aléatoire pour test
img_random = np.random.randint(0, 255, (28, 28), dtype=np.uint8)
Image.fromarray(img_random).save('test_images/random.png')
print("✅ test_images/random.png créé (aléatoire)")

print(f"\n📁 Images créées dans le dossier test_images/")
print("📝 Pour tester: curl -F 'image=@test_images/t_shirt.png' http://localhost:8000/predict")
