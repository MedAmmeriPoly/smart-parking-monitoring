import cv2
import json
import numpy as np

# Charger l'image de référence
img = cv2.imread("parking_ref.jpg")
if img is None:
    print("Erreur : Fichier 'parking_ref.jpg' introuvable. Lance d'abord 'capturer_image.py'.")
    exit()

points_place = []
toutes_les_places = {}
compteur_place = 1

def click_event(event, x, y, flags, param):
    global points_place, compteur_place, toutes_les_places
    
    if event == cv2.EVENT_LBUTTONDOWN:
        points_place.append([x, y])
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        
        # Si on a cliqué 4 fois, on forme un polygone (une place)
        if len(points_place) == 4:
            cv2.polylines(img, [np.array(points_place, np.int32)], True, (0, 255, 0), 2)
            cv2.putText(img, f"P{compteur_place}", tuple(points_place[0]), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            toutes_les_places[f"Place_{compteur_place}"] = points_place
            print(f"Place {compteur_place} enregistrée !")
            
            compteur_place += 1
            points_place = [] # Réinitialiser pour la place suivante
            
        cv2.imshow("Dessine les places (4 clics par place) - Appuie sur 's' pour sauvegarder", img)

cv2.imshow("Dessine les places (4 clics par place) - Appuie sur 's' pour sauvegarder", img)
cv2.setMouseCallback("Dessine les places (4 clics par place) - Appuie sur 's' pour sauvegarder", click_event)

print("Instructions : Clique sur les 4 coins de chaque place de parking. Appuie sur 's' pour sauvegarder et quitter.")

while True:
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        # Sauvegarder dans un fichier JSON
        with open("places_parking.json", "w") as f:
            json.dump(toutes_les_places, f, indent=4)
        print("Toutes les places ont été sauvegardées dans 'places_parking.json' !")
        break

cv2.destroyAllWindows()
