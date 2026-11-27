import cv2

# On met le nom de la vidéo téléchargée, PAS 0 !
cap = cv2.VideoCapture("parking_test.mp4")
ret, frame = cap.read()

if ret:
    cv2.imwrite("parking_ref.jpg", frame)
    print("Image de référence 'parking_ref.jpg' de la vidéo sauvegardée avec succès !")
else:
    print("Erreur : impossible de lire la vidéo.")

cap.release()
