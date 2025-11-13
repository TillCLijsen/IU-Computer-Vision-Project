from ultralytics import YOLO
import os

# Basispfade und Datenpfad
base_dir = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision"
data_path = os.path.join(base_dir, "data/data.yaml")

# Überprüfung ob data.yaml existiert
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Datendatei nicht gefunden: {data_path}")

# Modell initialisieren
model = YOLO("yolov8n.pt")
print("Starte Training von YOLOv8-Model")

# Training starten
model.train(
    data=data_path,
    epochs=250,
    imgsz=640,
    batch=16,
    device="mps",
    project=os.path.join(base_dir, "models"),
    name="train4",
    workers=4,
    verbose=True
)

print("\n Training abgeschlossen")