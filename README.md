# 🅿️ Smart Parking Monitoring System
Projet Semestriel • 5ème Année Génie Informatique (2026-2027)

Système intelligent de surveillance de parking basé sur la Computer Vision (YOLOv8) et l'analyse géométrique, couplé à un tableau de bord web professionnel (Streamlit).

---

## Structure du Projet
- app.py : Application principale (Dashboard interactif Streamlit & Traitement vidéo).
- capturer_image.py : Script pour extraire la première frame de référence d'une vidéo.
- definir_places.py : Outil interactif à la souris pour tracer manuellement les polygones des places.
- places_parking.json : Fichier de configuration contenant les coordonnées géographiques des places.
- parking_test.mp4 : Fichier vidéo utilisé pour la démonstration.
- requirements.txt : Liste des dépendances et bibliothèques Python.

---

## Guide d'Installation et de Lancement (Étape par Étape)

### 1. Cloner le dépôt GitHub et se placer dans le dossier
git clone https://github.com/MedAmmeriPoly/smart-parking-monitoring.git
cd smart-parking-monitoring

### 2. Créer et activer un environnement virtuel Python
Il est recommandé d'isoler le projet dans un environnement virtuel :
python3 -m venv venv
source venv/bin/activate

### 3. Installer les dépendances
Installez les bibliothèques requises (OpenCV, Ultralytics YOLO, Streamlit, Pandas, etc.) :
pip install -r requirements.txt

---

## Comment configurer et utiliser le système (Captures et Places)

Si vous souhaitez utiliser une nouvelle vidéo ou redéfinir les zones de stationnement, suivez ces étapes :

### Étape A : Fournir la vidéo
Placez votre fichier vidéo au format .mp4 dans le dossier racine du projet et nommez-le parking_test.mp4.

### Étape B : Faire la capture de l'image de référence
Ce script extrait la première image de votre vidéo pour servir de fond à l'outil de dessin :
python capturer_image.py
(Cela génère un fichier parking_ref.jpg).

### Étape C : Définir les places de parking (Interactivement)
Lancez l'outil de définition des polygones :
python definir_places.py
- Une fenêtre s'ouvre avec l'image du parking.
- Cliquez 4 fois avec votre souris pour former un rectangle autour de chaque place de parking (haut-gauche, haut-droite, bas-droite, bas-gauche).
- Répétez l'opération pour toutes les places souhaitées.
- Appuyez sur la touche s de votre clavier pour sauvegarder (cela crée le fichier places_parking.json) et fermer la fenêtre.

### Étape D : Lancer le Dashboard Web (Streamlit)
Démarrez l'application finale de supervision :
streamlit run app.py
Ouvrez ensuite le lien local affiché dans le terminal (généralement http://localhost:8501) dans votre navigateur web.
- Cochez la case "Activer le flux en direct" dans la barre latérale pour lancer la détection YOLO et la mise à jour des statistiques en temps réel !
