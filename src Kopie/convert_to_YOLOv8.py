import os
import cv2
from tqdm import tqdm

# OrdnerPfade
image_dir = "data/FullIJCNN2013"
label_file = os.path.join(image_dir, "gt.txt")
output_dir = "data/labels"

#Erstellung von Zielordner wenn nicht vorhanden
os.makedirs(output_dir, exist_ok=True)

# Prüfen der gt.txt
if not os.path.exists(label_file):
    raise FileNotFoundError(f"gt.txt nicht gefunden unter: {label_file}")

print("Konvertiere gt.txt → YOLOv8-Format ...")

# Datei Lesen
with open(label_file) as f:
    lines = f.readlines()

#Umwandlung der Zeilen
for line in tqdm(lines, desc ="Konvertiere Labels"):
    parts = line.strip().split(";")
    if len(parts) < 6:
        print("ungültige Zeile übersprungen:", line)
        continue

    filename = parts[0]
    try:
        x1, y1, x2, y2, class_id = map(int, parts[1:])
    except ValueError:
        print(f"Fehler bei Parsen der Zeile: {line}")
        continue

    img_path = os.path.join(image_dir, filename)
    img = cv2.imread(img_path)

    if img is None:
        print(f"Bild fehlt oder kann nicht gelesen werden: {filename}")
        continue

    h, w, _ = img.shape

    #YOLOv8-Format berechnen
    x_center = (x1 + x2) / 2 / w
    y_center = (y1 + y2) / 2 / h
    width = (x2 - x1) / w
    height = (y2 - y1) / h

    out_file = filename.replace(".ppm", ".txt").replace(".jpg", ".txt")
    out_path = os.path.join(output_dir, out_file)

    with open(out_path, "w") as f_out:
        f_out.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

print("YOLOv8-Labels erfolgreich erstellt!")