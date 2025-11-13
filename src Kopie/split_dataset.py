import os
import random
import shutil
from tqdm import tqdm

#Basisverzeichnisse
base_dir = "data"
images_dir = os.path.join(base_dir, "images")
labels_dir = os.path.join(base_dir, "labels")

#Zielodern und Aufteilungsverhältnis
splits = ["train", "val", "test"]
ratios = [0.7, 0.2, 0.1]

# Ordnerstruktur anlegen
for split in splits:
    os.makedirs(os.path.join(base_dir, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, split, "labels"), exist_ok=True)

# Alle Label-Dateien abrufen
label_files = [f for f in os.listdir(labels_dir) if f.endswith(".txt")]
random.shuffle(label_files)

num_files = len(label_files)
train_end = int(ratios[0] * num_files)
val_end = int((ratios[0] + ratios[1]) * num_files)

print(f"Gesammtzahl Labeldatein: {num_files}")
print("Starte Aufteilung in train/ val/ test ...")

#Datein aufteilen
for i, label_file in enumerate(tqdm(label_files)):
    image_file = label_file.replace(".txt", ".jpg")

    # überprüfung des Bildes
    src_img = os.path.join(images_dir, image_file)
    src_lbl = os.path.join(labels_dir, label_file)
    if not os.path.isfile(src_img):
        print(f"kein passendes Bild gefunden für: {label_file}")
        continue

    if i < train_end:
        split = "train"
    elif i < val_end:
        split = "val"
    else:
        split = "test"

    dest_img = os.path.join(base_dir, split, "images", image_file)
    dest_lbl = os.path.join(base_dir, split, "labels", label_file)

    shutil.copy2(src_img, dest_img)
    shutil.copy2(src_lbl, dest_lbl)

print("Dataset erfolgreich aufgeteilt in train / val / test!")
print(f"Train: {train_end} | Val: {val_end - train_end} | Test: {num_files - val_end}")
