import cv2
import numpy as np
import os
from tqdm import tqdm

# Pfade
input_dir = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision/data/val/images"
output_dir = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision/data/test_augmented"

os.makedirs(output_dir, exist_ok=True)

print("Erzeuge künstliche Nacht-, Regen- und Nebelbilder...")

# Durchlaufe JPG-Dateien
for file in tqdm(os.listdir(input_dir)):
    if not file.endswith(".jpg"):
        continue

    img_path = os.path.join(input_dir, file)
    img = cv2.imread(img_path)

    if img is None:
        print(f"Bild konnte nicht geladen werden: {file}")
        continue

    # Nacht: Helligkeit stark reduzieren
    night = cv2.convertScaleAbs(img, alpha=0.4, beta=0)
    night = cv2.addWeighted(night, 0.9, np.zeros_like(img), 0.1, 0)
    cv2.imwrite(os.path.join(output_dir, f"night_{file}"), night)

    # Regen: Weichzeichnen + leichtes Grau
    rain = cv2.blur(img, (5, 5))
    rain = cv2.addWeighted(rain, 0.8, np.full_like(rain, 80), 0.2, 0)
    cv2.imwrite(os.path.join(output_dir, f"rain_{file}"), rain)

    # Nebel: Weißlicher Schleier
    fog = cv2.addWeighted(img, 0.6, np.full_like(img, 255), 0.4, 0)
    cv2.imwrite(os.path.join(output_dir, f"fog_{file}"), fog)

print("\n Künstliche Testbilder gespeichert unter:")
print(f"Gespeichert undter: {output_dir}")