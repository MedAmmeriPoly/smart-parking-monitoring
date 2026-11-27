import cv2
from ultralytics import YOLO

# Charger YOLOv8n
model = YOLO("yolov8n.pt")

video_source = 0  # 0 pour la webcam (ou mets le chemin vers une vidéo `.mp4` si tu en as une)

cap = cv2.VideoCapture(video_source)

print("Appuie sur 'q' pour quitter la vidéo.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Fin de la vidéo ou pas de flux caméra.")
        break

    # Détecter uniquement les voitures (classe 2 dans le dataset COCO)
    results = model(frame, classes=[2], conf=0.4, verbose=False)

    # Dessiner les boîtes
    annotated_frame = results[0].plot()

    # Afficher
    cv2.imshow("Test YOLO Smart Parking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
