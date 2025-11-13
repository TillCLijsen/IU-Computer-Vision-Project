from ultralytics import YOLO
import os
# Pfade zum Modell und Datensatz
model_path = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision/models/train42/weights/best.pt"
data_path = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision/data/data.yaml"

# Überprüfung des Pfades
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Modell nicht gefunden unter: {model_path}")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Datendatei nicht gefunden unter: {data_path}")

# Modell laden
print(f"Lade YOLOv8 Modell aus: {model_path}")
model = YOLO(model_path)

# Validierung starten
print("\n Starte Evaluation...")
results = model.val(data=data_path, save_json=True)

# Gesamtergebnisse
print("\n Gesamtergebnisse:")
print(f"mAP@0.5: {results.box.map50:.3f}")
print(f"mAP@0.5–0.95: {results.box.map:.3f}")
print(f"Precision: {results.box.mp:.3f}")
print(f"Recall: {results.box.mr:.3f}")

# AP je Klasse ausgeben
print("\n AP@0.5 je Klasse:")
names = model.names

for idx, name in results.names.items():
    try:
        ap = results.box.maps[idx]
        print(f"{name:<40} {ap:.3f}")
    except IndexError:
        print(f"{name:<40} ---")

print("\n Evaluation Abgeschlossen")

