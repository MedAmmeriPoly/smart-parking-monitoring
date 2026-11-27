import cv2
import numpy as np
from ultralytics import YOLO

# Charger YOLOv8n
model = YOLO("yolov8n.pt")

# Utilise ta webcam (0) ou mets le chemin vers une vidéo de parking
video_source = 0 
cap = cv2.VideoCapture(video_source)

# Récupérer la taille de la vidéo pour placer notre ligne de comptage
ret, frame = cap.read()
if not ret:
    print("Erreur de lecture de la vidéo.")
    exit()

h, w, _ = frame.shape

# Définir une ligne virtuelle horizontale au milieu de l'écran
# Coordonnées : (x_debut, y_ligne) jusqu'à (x_fin, y_ligne)
line_y = int(h * 0.6)
line_start = (int(w * 0.2), line_y)
line_end = (int(w * 0.8), line_y)

# Compteurs et dictionnaires pour suivre les véhicules déjà comptés
entrees = 0
sorties = 0
vehicules_comptes = set() # Pour éviter de compter 50 fois la même voiture qui stagne

print("Appuie sur 'q' pour quitter.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Application du Tracking avec ByteTrack (uniquement classe 2 : 'car')
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[2], conf=0.4, verbose=False)

    # Dessiner la ligne de comptage virtuelle en bleu
    cv2.line(frame, line_start, line_end, (255, 0, 0), 3)
    cv2.putText(frame, "LIGNE DE COMPTAGE", (line_start[0], line_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Vérifier si des objets sont détectés et suivis
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()  # Coordonnées des boîtes
        track_ids = results[0].boxes.id.int().cpu().numpy()  # ID uniques des véhicules

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)
            
            # Calculer le centre bas du véhicule (point de contact avec le sol)
            center_x = int((x1 + x2) / 2)
            center_y = int(y2)

            # Dessiner le centre du véhicule
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)

            # Logique simple de franchissement de ligne
            # Si le centre du véhicule franchit la ligne y_ligne à ± 5 pixels
            if abs(center_y - line_y) < 8:
                if track_id not in vehicules_comptes:
                    # On comptabilise (par défaut, on simule une entrée pour l'exemple)
                    entrees += 1
                    vehicules_comptes.add(track_id)

    # Afficher les compteurs à l'écran
    cv2.putText(frame, f"Entrees : {entrees}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # Dessiner les annotations de YOLO (boîtes + ID)
    annotated_frame = results[0].plot()
    
    # Rajouter notre ligne et nos compteurs par-dessus
    cv2.line(annotated_frame, line_start, line_end, (255, 0, 0), 3)
    cv2.putText(annotated_frame, f"Entrees : {entrees}", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    cv2.imshow("Smart Parking - Tracking & Comptage", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
