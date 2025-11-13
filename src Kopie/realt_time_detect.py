from ultralytics import YOLO
import cv2, time
import os

# Pfad zum Modell
model_path = "/Users/tillclijsen/Desktop/PythonProject/Computer-Vision/models/train42/weights/best.pt"
# Prüfen, ob das Modell existiert
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Modell nicht gefunden: {model_path}")

model = YOLO(model_path)
print(f"model geladen: {model_path}")

# Kamera starten
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Konnte Kamera nicht öffnen!")

print("Kamera gestartet — Drücke 'q', um zu beenden.")

#FPS Tracking
prev_time = time.time()
frame_count = 0
fps_values = []
#Loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("Kein Frame empfangen, Kamera-Stream beendet.")
        break

    results = model.predict(source=frame, conf=0.5, device="mps", verbose=False)
    annotated_frame = results[0].plot()

    #FPS Berechnen
    frame_count += 1
    if frame_count % 10 == 0:
        curr_time = time.time()
        fps = frame_count / (curr_time - prev_time)
        fps_values.append(fps)
        print( f"Aktuelle FPS: {fps:.2f}")
        frame_count = 0
        prev_time = curr_time

    #Ergebnisse ausgeben
    if len(results[0].boxes) > 0:
        print("Erkannt:", [model.names[int(c)] for c in results[0].boxes.cls])
    else:
        print("Keine Objekte erkannt.")

    # Anzeige im Fenster
    cv2.imshow("Echtzeit-Verkehrszeichenerkennung", annotated_frame)

    # 'q' zum Beenden
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#Nachbereitung
cap.release()
cv2.destroyAllWindows()
if fps_values:
    avg_fps = sum(fps_values) / len(fps_values)
    print(f"\n average FPS: {avg_fps:.2f}")
else:
    print("Keine FPS-Daten Erfasst.")
print("Echtzeit-Erkennung beendet.")
