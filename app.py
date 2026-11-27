import streamlit as st
import cv2
import json
import numpy as np
import pandas as pd
from datetime import datetime
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 1. Configuration de la page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Supervision du parking",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 2. Identité visuelle : signalétique de parking
#    Béton clair, bleu de panneau, panneau d'affichage de l'entrée en asphalte.
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');

:root {
    --beton: #E5E7E9;
    --papier: #FAFAF9;
    --asphalte: #23272D;
    --encre: #1B1F24;
    --encre-douce: #5B6470;
    --trait: #C9CED4;
    --bleu: #0F3D6E;
    --libre: #1F7A4D;
    --libre-clair: #4FBF86;
    --occupe: #B3372F;
    --occupe-clair: #F08A80;
}

html, body, .stApp, [class*="css"] {
    font-family: 'Barlow', 'Segoe UI', Arial, sans-serif;
}
.stApp {
    background-color: var(--beton);
    color: var(--encre);
}
.stApp p, .stApp label, .stApp span, .stApp li {
    color: var(--encre);
}

/* Interface Streamlit masquée pour un rendu d'application dédiée */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }

/* Barre latérale */
section[data-testid="stSidebar"] {
    background-color: var(--papier);
    border-right: 1px solid var(--trait);
}
section[data-testid="stSidebar"] h3 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 600;
    font-size: 1.35rem;
    color: var(--bleu);
}
.fiche { margin: 0; padding: 0; list-style: none; }
.fiche li {
    display: flex; justify-content: space-between; gap: 12px;
    padding: 7px 0; border-bottom: 1px solid var(--trait);
    font-size: 0.92rem;
}
.fiche li span:first-child { color: var(--encre-douce); }
.fiche li span:last-child  { font-weight: 500; text-align: right; }

/* En-tête */
.entete {
    display: flex; justify-content: space-between; align-items: flex-end;
    padding-bottom: 14px; margin-bottom: 22px;
    border-bottom: 3px solid var(--bleu);
}
.entete h1 {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 700; font-size: 2.5rem; line-height: 1;
    color: var(--bleu); margin: 0; padding: 0;
    letter-spacing: 0.01em;
}
.entete .sous-titre { margin: 6px 0 0 0; color: var(--encre-douce); font-size: 1rem; }
.etat {
    display: inline-flex; align-items: center; gap: 9px;
    padding: 6px 14px; border: 1px solid var(--trait);
    background: var(--papier); font-weight: 600; font-size: 0.95rem;
}
.etat .point { width: 10px; height: 10px; border-radius: 50%; background: #9AA2AB; }
.etat.actif .point { background: var(--libre); animation: clignote 2s ease-in-out infinite; }
@keyframes clignote { 50% { opacity: 0.3; } }
@media (prefers-reduced-motion: reduce) { .etat.actif .point { animation: none; } }

/* Titres de section */
.titre-section {
    font-family: 'Barlow Condensed', sans-serif;
    font-weight: 600; font-size: 1.3rem; color: var(--encre);
    margin: 0 0 10px 0;
}

/* Vidéo */
[data-testid="stImage"] img { border: 1px solid var(--trait); border-radius: 3px; }

/* Panneau d'affichage de l'entrée */
.panneau {
    background: var(--asphalte);
    border: 6px solid #3A4048;
    border-radius: 6px;
    padding: 20px 22px 18px 22px;
    margin-bottom: 18px;
}
.panneau .rangee { display: flex; align-items: flex-end; justify-content: space-between; gap: 10px; }
.panneau .bloc { flex: 1; }
.panneau .legende { color: #AEB6BF !important; font-size: 0.95rem; margin-bottom: 2px; }
.panneau .chiffre {
    font-family: 'Barlow Condensed', sans-serif; font-weight: 700;
    line-height: 0.95; letter-spacing: 0.02em;
}
.panneau .chiffre.grand { font-size: 5.6rem; color: var(--libre-clair) !important; }
.panneau .chiffre.moyen { font-size: 2.6rem; }
.panneau .chiffre.occupe { color: var(--occupe-clair) !important; }
.panneau .chiffre.neutre { color: #E6E9EC !important; }
.panneau .jauge { height: 8px; background: #3A4048; margin-top: 18px; position: relative; }
.panneau .jauge > div { height: 100%; background: var(--occupe-clair); }
.panneau .taux { color: #AEB6BF !important; font-size: 0.9rem; margin-top: 6px; }

/* Plan des places : une case par place, comme les marquages au sol */
.plan {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(54px, 1fr));
    gap: 6px; margin-bottom: 8px;
}
.case {
    height: 44px; display: flex; align-items: center; justify-content: center;
    font-family: 'Barlow Condensed', sans-serif; font-weight: 600; font-size: 1rem;
    color: #fff !important; border-radius: 2px;
    border-top: 3px solid rgba(255,255,255,0.75);
}
.case.libre  { background: var(--libre); }
.case.occupe { background: var(--occupe); }
.case.inconnu { background: #9AA2AB; }
.legende-plan { color: var(--encre-douce); font-size: 0.88rem; margin-bottom: 18px; }
.legende-plan b { display: inline-block; width: 10px; height: 10px; margin: 0 4px 0 12px; }
.legende-plan b:first-child { margin-left: 0; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. Barre latérale
# ---------------------------------------------------------------------------
st.sidebar.markdown("### Contrôle")
run = st.sidebar.checkbox("Activer le flux en direct", value=False)
st.sidebar.markdown("---")
st.sidebar.markdown("### Configuration")
st.sidebar.markdown(
    """
<ul class="fiche">
  <li><span>Modèle</span><span>YOLOv8n (COCO)</span></li>
  <li><span>Suivi</span><span>ByteTrack</span></li>
  <li><span>Source vidéo</span><span>RTSP / MP4</span></li>
</ul>
""",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.caption("Développé par Mohamed Ammeri, 5ème année Génie Informatique")

# ---------------------------------------------------------------------------
# 4. En-tête
# ---------------------------------------------------------------------------
etat_classe = "actif" if run else ""
etat_texte = "Flux en direct" if run else "Flux à l'arrêt"
st.markdown(
    f"""
<div class="entete">
  <div>
    <h1>Supervision du parking</h1>
    <p class="sous-titre">Détection des places libres par vision par ordinateur</p>
  </div>
  <div class="etat {etat_classe}"><span class="point"></span>{etat_texte}</div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 5. Fonctions d'affichage
# ---------------------------------------------------------------------------
def panneau_html(libres, occupees, total):
    """Panneau d'affichage façon entrée de parking."""
    if total:
        taux = round(100 * occupees / total) if isinstance(occupees, int) else 0
    else:
        taux = 0
    taux_txt = f"{taux} % des places sont occupées" if isinstance(occupees, int) else "En attente de données"
    return f"""
<div class="panneau">
  <div class="rangee">
    <div class="bloc">
      <div class="legende">Places libres</div>
      <div class="chiffre grand">{libres}</div>
    </div>
    <div class="bloc">
      <div class="legende">Occupées</div>
      <div class="chiffre moyen occupe">{occupees}</div>
    </div>
    <div class="bloc">
      <div class="legende">Capacité</div>
      <div class="chiffre moyen neutre">{total}</div>
    </div>
  </div>
  <div class="jauge"><div style="width:{taux}%"></div></div>
  <div class="taux">{taux_txt}</div>
</div>
"""


def plan_html(etats):
    """Une case par place : etats = liste de (nom, 'libre' | 'occupe' | 'inconnu')."""
    if not etats:
        return '<div class="legende-plan">Aucune place définie dans places_parking.json.</div>'
    cases = "".join(f'<div class="case {etat}">{nom}</div>' for nom, etat in etats)
    return f"""
<div class="plan">{cases}</div>
<div class="legende-plan">
  <b style="background:var(--libre)"></b>Libre
  <b style="background:var(--occupe)"></b>Occupée
</div>
"""


# ---------------------------------------------------------------------------
# 6. Mise en page principale
# ---------------------------------------------------------------------------
col_video, col_stats = st.columns([2.2, 1], gap="large")

with col_video:
    st.markdown('<div class="titre-section">Caméra principale, zone A</div>', unsafe_allow_html=True)
    video_placeholder = st.empty()

with col_stats:
    panneau_placeholder = st.empty()
    st.markdown('<div class="titre-section">État de chaque place</div>', unsafe_allow_html=True)
    plan_placeholder = st.empty()
    st.markdown('<div class="titre-section">Évolution de l\'occupation</div>', unsafe_allow_html=True)
    chart_placeholder = st.empty()

# ---------------------------------------------------------------------------
# 7. Modèle, zones et vidéo
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()

try:
    with open("places_parking.json", "r") as f:
        places_parking = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    places_parking = {}

cap = cv2.VideoCapture("parking_test.mp4")
history_data = []

# Couleurs OpenCV (BGR), alignées sur la charte : vert signalétique / rouge brique
COULEUR_LIBRE = (77, 122, 31)
COULEUR_OCCUPE = (47, 55, 179)

# ---------------------------------------------------------------------------
# 8. Boucle de traitement
# ---------------------------------------------------------------------------
if run:
    if not cap.isOpened():
        video_placeholder.error("Impossible d'ouvrir la vidéo « parking_test.mp4 ». Vérifiez le nom et l'emplacement du fichier.")
        st.stop()

    while run:
        success, frame = cap.read()
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model(frame, classes=[2], conf=0.4, verbose=False)
        voitures_boxes = []
        if results[0].boxes is not None:
            voitures_boxes = results[0].boxes.xyxy.cpu().numpy()

        total_places = len(places_parking)
        places_libres = 0
        etats = []
        zones = []

        for nom_place, coords in places_parking.items():
            pts = np.array(coords, np.int32)
            est_occupee = False
            for box in voitures_boxes:
                x1, y1, x2, y2 = box
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                if (
                    cv2.pointPolygonTest(pts, (cx, cy), False) >= 0
                    or cv2.pointPolygonTest(pts, (cx, int(y2)), False) >= 0
                ):
                    est_occupee = True
                    break

            if est_occupee:
                couleur = COULEUR_OCCUPE
                etats.append((nom_place, "occupe"))
            else:
                couleur = COULEUR_LIBRE
                places_libres += 1
                etats.append((nom_place, "libre"))
            zones.append((nom_place, pts, couleur))

        # Remplissage translucide des places, puis contours et étiquettes
        calque = frame.copy()
        for _, pts, couleur in zones:
            cv2.fillPoly(calque, [pts], couleur)
        frame = cv2.addWeighted(calque, 0.28, frame, 0.72, 0)

        for nom_place, pts, couleur in zones:
            cv2.polylines(frame, [pts], True, couleur, 3)
            position = (int(pts[0][0]), int(pts[0][1]) - 10)
            cv2.putText(frame, nom_place, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4)
            cv2.putText(frame, nom_place, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)

        places_occupees = total_places - places_libres

        # Historique pour le graphique
        history_data.append(
            {
                "Temps": datetime.now().strftime("%H:%M:%S"),
                "Occupées": places_occupees,
                "Libres": places_libres,
            }
        )
        if len(history_data) > 20:
            history_data.pop(0)

        # Mise à jour de l'interface
        panneau_placeholder.markdown(
            panneau_html(places_libres, places_occupees, total_places), unsafe_allow_html=True
        )
        plan_placeholder.markdown(plan_html(etats), unsafe_allow_html=True)

        df_history = pd.DataFrame(history_data)
        chart_placeholder.line_chart(
            df_history.set_index("Temps")[["Occupées", "Libres"]],
            height=200,
            color=["#B3372F", "#1F7A4D"],
        )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

else:
    video_placeholder.info("Le flux est à l'arrêt. Cochez « Activer le flux en direct » dans la barre latérale pour démarrer l'analyse.")
    panneau_placeholder.markdown(panneau_html("–", "–", len(places_parking)), unsafe_allow_html=True)
    plan_placeholder.markdown(
        plan_html([(nom, "inconnu") for nom in places_parking]), unsafe_allow_html=True
    )
    cap.release()
