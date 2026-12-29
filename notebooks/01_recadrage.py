"""
01_recadrage.py — Recadrage automatique des photos de feuilles de manioc
Projet : Détection et classification des maladies des feuilles de manioc

Principe : sur fond blanc, le papier est peu saturé et la feuille très saturée.
On sépare donc la feuille du fond sur le canal S (saturation) de l'espace HSV,
on garde le plus grand contour (la feuille), on découpe autour avec une marge,
on complète en carré avec du blanc, puis on redimensionne en 224 x 224.

Les photos d'origine ne sont JAMAIS modifiées : les résultats vont dans DOSSIER_SORTIE,
avec la même arborescence de sous-dossiers.

Sources (documentation officielle OpenCV 4.x, consultée le 24/12/2026) :
 [1] Getting Started with Images     https://docs.opencv.org/4.x/db/deb/tutorial_display_image.html
 [2] Changing Colorspaces            https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
 [3] Image Thresholding (Otsu)       https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
 [4] Morphological Transformations   https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
 [5] Contours : Getting Started      https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html
 [6] Contour Features                https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html
 [7] Basic Operations on Images      https://docs.opencv.org/4.x/d3/df2/tutorial_py_basic_ops.html
 [8] Geometric Transformations       https://docs.opencv.org/4.x/da/d6e/tutorial_py_geometric_transformations.html
 [9] Python pathlib                  https://docs.python.org/3/library/pathlib.html
"""
from pathlib import Path
import cv2 as cv
import numpy as np

# ---------------- Paramètres à adapter ----------------
DOSSIER_SOURCE = Path(r"C:\Users\BENIN EXCELLENCE\Documents\_01Master\Intro IA\Feuilles Manioc")
DOSSIER_SORTIE = Path(r"C:\Users\BENIN EXCELLENCE\Documents\projet_manioc\data\recadre")
TAILLE = 224        # taille finale (224 x 224, celle attendue par MobileNetV2)
MARGE = 20          # marge en pixels autour de la feuille (sur l'image réduite)
REDUCTION = 4       # on travaille sur une image 4 fois plus petite : plus rapide, assez précis
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def recadrer(chemin):
    """Retourne l'image recadrée (carrée, TAILLE x TAILLE) ou None si aucune feuille trouvée."""

    # 1. Lire l'image — [1] cv.imread.
    #    Modifié : drapeau IMREAD_REDUCED_COLOR_4 (lecture réduite, voir la liste des drapeaux de imread)
    #    pour aller plus vite sur des photos de 4592 x 2016 pixels.
    # Ajout : cv.imread ne lit pas les chemins Windows avec accents (ex. « mosaïque ») ;
    # on lit les octets avec np.fromfile puis on décode avec cv.imdecode (mêmes drapeaux que imread).
    img = cv.imdecode(np.fromfile(str(chemin), dtype=np.uint8), cv.IMREAD_REDUCED_COLOR_4)
    if img is None:
        return None

    # 2. Passer en HSV et garder le canal S (saturation) — [2] cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    #    Modifié : on ne garde que hsv[:, :, 1] au lieu d'utiliser cv.inRange.
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    s = hsv[:, :, 1]

    # 3. Seuillage d'Otsu après flou gaussien — [3] section "Otsu's Binarization", 3e méthode :
    #       blur = cv.GaussianBlur(img,(5,5),0)
    #       ret3,th3 = cv.threshold(blur,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    #    Modifié : appliqué au canal S au lieu de l'image en niveaux de gris.
    flou = cv.GaussianBlur(s, (5, 5), 0)
    _, masque = cv.threshold(flou, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

    # 4. Nettoyage du masque — [4] sections "Opening" et "Closing" :
    #       kernel = np.ones((5,5),np.uint8)
    #       opening = cv.morphologyEx(img, cv.MORPH_OPEN, kernel)
    #       closing = cv.morphologyEx(img, cv.MORPH_CLOSE, kernel)
    #    Modifié : noyau 7x7 et fermeture répétée 2 fois pour boucher les taches dans la feuille.
    noyau = np.ones((7, 7), np.uint8)
    masque = cv.morphologyEx(masque, cv.MORPH_OPEN, noyau)
    masque = cv.morphologyEx(masque, cv.MORPH_CLOSE, noyau, iterations=2)

    # 5. Contours et plus grand contour — [5] :
    #       contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    #    Modifié : RETR_EXTERNAL (contours extérieurs seulement) ; on garde le plus grand
    #    avec max(..., key=cv.contourArea) — cv.contourArea vient de [6] "Contour Area".
    contours, _ = cv.findContours(masque, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Ajout (27/12) : quand un objet coloré touche le bord de la photo (bord de table en bois, sol...),
    # il peut être plus grand que la feuille. On préfère donc le plus grand contour QUI NE TOUCHE PAS
    # le bord de l'image ; s'il n'y en a aucun, on garde le plus grand. cv.boundingRect : [6].
    H0, W0 = masque.shape[:2]
    def touche_bord(c):
        x, y, w, h = cv.boundingRect(c)
        return x <= 1 or y <= 1 or x + w >= W0 - 1 or y + h >= H0 - 1
    grands = [c for c in contours if cv.contourArea(c) > 0.01 * H0 * W0]
    interieurs = [c for c in grands if not touche_bord(c)]
    feuille = max(interieurs or contours, key=cv.contourArea)

    # 6. Rectangle englobant — [6] section "Straight Bounding Rectangle" :
    #       x,y,w,h = cv.boundingRect(cnt)
    #    Ajout : marge autour, limitée aux bords de l'image.
    x, y, w, h = cv.boundingRect(feuille)
    H, W = img.shape[:2]
    x1, y1 = max(0, x - MARGE), max(0, y - MARGE)
    x2, y2 = min(W, x + w + MARGE), min(H, y + h + MARGE)
    # Découpe par tranches NumPy — [7] section "Image ROI"
    roi = img[y1:y2, x1:x2]

    # 7. Compléter en carré avec du blanc, pour ne pas déformer la feuille au redimensionnement
    #    — [7] section "Making Borders for Images" : cv.copyMakeBorder(..., cv.BORDER_CONSTANT, value=...)
    #    Modifié : bordure blanche (255,255,255) calculée pour obtenir un carré.
    h_roi, w_roi = roi.shape[:2]
    cote = max(h_roi, w_roi)
    haut = (cote - h_roi) // 2
    gauche = (cote - w_roi) // 2
    carre = cv.copyMakeBorder(roi, haut, cote - h_roi - haut, gauche, cote - w_roi - gauche,
                              cv.BORDER_CONSTANT, value=(255, 255, 255))

    # 8. Redimensionner — [8] section "Scaling" : cv.resize(img, (largeur, hauteur), interpolation=cv.INTER_AREA)
    #    (la doc recommande INTER_AREA pour réduire une image)
    return cv.resize(carre, (TAILLE, TAILLE), interpolation=cv.INTER_AREA)


def main():
    # Parcours de tous les fichiers images des sous-dossiers — [9] Path.rglob
    fichiers = [f for f in DOSSIER_SOURCE.rglob("*") if f.suffix.lower() in EXTENSIONS]
    echecs = []
    for i, f in enumerate(fichiers, 1):
        resultat = recadrer(f)
        if resultat is None:
            echecs.append(f.name)
            continue
        # Même arborescence dans le dossier de sortie — [9] relative_to, mkdir(parents=True)
        sortie = DOSSIER_SORTIE / f.relative_to(DOSSIER_SOURCE)
        sortie.parent.mkdir(parents=True, exist_ok=True)
        # [1] cv.imwrite ne gère pas non plus les accents sous Windows : on encode avec cv.imencode puis on écrit les octets
        ok, octets = cv.imencode(".jpg", resultat)
        octets.tofile(str(sortie.with_suffix(".jpg")))
        if i % 100 == 0:
            print(f"{i}/{len(fichiers)} images traitées")
    print(f"Terminé : {len(fichiers) - len(echecs)} images recadrées, {len(echecs)} échecs")
    for nom in echecs:
        print("  échec :", nom)


if __name__ == "__main__":
    main()
