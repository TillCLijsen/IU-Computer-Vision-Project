import cv2
from tqdm import tqdm
import os

#Pfad Definieren
input_dir = "data/FullIJCNN2013"
output_dir = "data/images"

# Erstelle Ausgabeordner
os.makedirs(output_dir, exist_ok=True)

#durchfphrung konventierung
for file in tqdm(os.listdir(input_dir)):
    if file.lower().endswith(".ppm"):
        in_path = os.path.join(input_dir, file)
        out_path = os.path.join(output_dir, file.replace(".ppm", ".jpg"))

        img = cv2.imread(in_path)
        if img is None:
            print(f"Konnte {file} nicht lesen")
            continue

        cv2.imwrite(out_path, img)

print( "Konvertierung abgeschlossen!")