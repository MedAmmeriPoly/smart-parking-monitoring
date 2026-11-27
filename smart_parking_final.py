import cv2
import json
import numpy as np
from ultralytics import YOLO

# 1. Charger le modèle YOLOv8
model = YOLO("yolov8n.pt")

# 2. Charger les zones de parking définies précédemment
try:
    with open("places_parking.json", "r") as f:
        places_parking = json.load(f)
except FileNotFoundError:
    print("Erreur : Le fichier 'places_parking.json' est introuvable. Lance d'abord 'definir_places.py'.")
    exit()

# 3. Ouvrir la source vidéo (Webcam ou fichier vidéo)
video_source = 0  # Remplace par un fichier .mp4 si tu en as un
cap = cv2.VideoCapture(video_source)

print("Système Smart Parking démarré. Appuie sur 'q' pour quitter.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Fin de la vidéo.")
        break

    # Détecter les voitures (classe 2)
    results = model(frame, classes=[2], conf=0.4, verbose=False)
    
    # Récupérer les boîtes de toutes les voitures détectées
    voitures_boxes = []
    if results[0].boxes is not None:
        voitures_boxes = results[0].boxes.xyxy.cpu().numpy()

    # Compteurs
    total_places = len(places_parking)
    places_libres = 0

    # 4. Analyser chaque place de parking
    for nom_place, coords in places_parking.items():
        pts = np.array(coords, np.int32)
        
        # Vérifier si un centre de voiture se trouve dans le polygone de la place
        est_occupee = False
        for box in voitures_boxes:
            x1, y1, x2, y2 = box
            # Point de contact (centre bas du véhicule)
            center_x = int((x1 + x2) / 2)
            center_y = int(y2)
            
            # Fonction OpenCV pour tester si un point est dans un polygone
            resultat_point = cv2.pointPolygonTest(pts, (center_x, center_y), False)
            if resultat_point >= 0:  # >= 0 signifie que le point est dedans ou sur le bord
                est_occupee = True
                break

        # Couleur : Rouge si occupé, Vert si libre
        if est_occupee:
            couleur = (0, 0, 255)  # Rouge (B, G, R)
            label_statut = "Occupe"
        else:
            couleur = (0, 255, 0)  # Vert
            label_statut = "Libre"
            places_libres += 1

        # Dessiner le polygone de la place sur la frame
        cv2.polylines(frame, [pts], True, couleur, 2)
        
        # Afficher le nom et l'état de la place
        cv2.putText(frame, f"{nom_place}: {label_statut}", (pts[0][0], pts[0][1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)

    # 5. Afficher les statistiques globales en haut de l'écran
    texte_stats = f"Places Libres : {places_libres} / {total_places}"
    cv2.putText(frame, texte_stats, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)

    # Afficher la vidéo traitée
    cv2.imshow("Smart Parking - Surveillance des places", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
