"""
02_caracteristiques.py — Extraction des caractéristiques visuelles (couleur, texture, forme)
Projet : Détection et classification des maladies des feuilles de manioc

Entrée  : data/metadata_4classes.csv (fichier, chemin, classe, date, heure, bloc)
          + les images recadrées 224 x 224 de data/recadre/ (produites par 01_recadrage.py)
Sortie  : data/features.csv — une ligne par image : fichier, classe, bloc, puis les caractéristiques.
          Ce tableau servira au SVM et au Random Forest (03_svm_rf.py).

Caractéristiques (68 valeurs par image) :
  - COULEUR : histogrammes H, S et V calculés sur la feuille seulement (masque) + moyenne et écart-type
  - TEXTURE : propriétés de la GLCM (contraste, dissimilarité, homogénéité, énergie, corrélation)
              + histogramme des LBP uniformes sur la feuille
  - FORME   : 7 moments de Hu (en échelle logarithmique) + élongation, étendue, solidité

Sources (consultées le 25/12/2026) :
 [1] OpenCV — Changing Colorspaces          https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
 [2] OpenCV — Image Thresholding (Otsu)     https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html
 [3] OpenCV — Morphological Transformations https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
 [4] OpenCV — Histograms 1 : Find, Plot     https://docs.opencv.org/4.x/d1/db7/tutorial_py_histogram_begins.html
 [5] scikit-image — GLCM Texture Features   https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_glcm.html
 [6] scikit-image — Local Binary Pattern    https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_local_binary_pattern.html
 [7] OpenCV — Contours : Getting Started    https://docs.opencv.org/4.x/d4/d73/tutorial_py_contours_begin.html
 [8] OpenCV — Contour Features              https://docs.opencv.org/4.x/dd/d49/tutorial_py_contour_features.html
 [9] OpenCV — Contour Properties            https://docs.opencv.org/4.x/d1/d32/tutorial_py_contour_properties.html
[10] OpenCV — HuMoments (API)               https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html
[11] pandas — read_csv / DataFrame.to_csv   https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
[12] scikit-image — graycomatrix / graycoprops (définitions et formules)
                                            https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycoprops
[13] scikit-image — local_binary_pattern (méthode « uniform », invariante à la rotation)
                                            https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.local_binary_pattern
[14] NumPy — numpy.bincount, numpy.roll     https://numpy.org/doc/stable/reference/generated/numpy.bincount.html
"""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2 as cv

# ---------------- Paramètres ----------------
PROJET = Path(r"C:\Users\BENIN EXCELLENCE\Documents\projet_manioc")
FICHIER_META = PROJET / "data" / "metadata_4classes.csv"
FICHIER_SORTIE = PROJET / "data" / "features.csv"

BINS_H, BINS_S, BINS_V = 16, 8, 8          # nombre de cases des histogrammes de couleur
LBP_P, LBP_R = 8, 1                        # LBP : 8 voisins sur un cercle de rayon 1
GLCM_DISTANCES = [1, 3]                    # distances entre pixels pour la GLCM
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
NIVEAUX = 32                               # niveaux de gris pour la GLCM (256 -> 32, voir glcm_numpy)

# REMARQUE : scikit-image est bloqué sur ce PC (« Une stratégie de contrôle d'application a bloqué ce fichier »,
# Windows Smart App Control). La GLCM et le LBP sont donc recodés ci-dessous avec NumPy,
# en suivant les définitions données dans la documentation de scikit-image [5] [6] [12] [13].


def glcm_numpy(gris, distance, angle, niveaux=NIVEAUX):
    """Matrice de co-occurrence normalisée et symétrique (même définition que graycomatrix [12]).
    P[i, j] = nombre de couples (pixel de niveau i, voisin à `distance` dans la direction `angle` de niveau j).
    Ajout : les niveaux sont réduits de 256 à `niveaux` (pratique courante, calcul plus rapide)."""
    q = (gris.astype(np.int32) * niveaux) // 256
    dl = int(round(-np.sin(angle) * distance))          # décalage en lignes (vers le haut pour 90°)
    dc = int(round(np.cos(angle) * distance))           # décalage en colonnes
    h, w = q.shape
    a = q[max(0, -dl):h - max(0, dl), max(0, -dc):w - max(0, dc)]
    b = q[max(0, dl):h - max(0, -dl), max(0, dc):w - max(0, -dc)]
    P = np.bincount((a * niveaux + b).ravel(), minlength=niveaux * niveaux).reshape(niveaux, niveaux).astype(float)  # [14]
    P = P + P.T                                          # symmetric=True
    return P / P.sum()                                   # normed=True


def proprietes_glcm(P):
    """Formules de graycoprops [12] : contraste, dissimilarité, homogénéité, énergie, corrélation."""
    n = P.shape[0]
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    mu_i, mu_j = (I * P).sum(), (J * P).sum()
    sd_i = np.sqrt(((I - mu_i) ** 2 * P).sum()); sd_j = np.sqrt(((J - mu_j) ** 2 * P).sum())
    return {
        "contrast": (P * (I - J) ** 2).sum(),
        "dissimilarity": (P * np.abs(I - J)).sum(),
        "homogeneity": (P / (1.0 + (I - J) ** 2)).sum(),
        "energy": np.sqrt((P ** 2).sum()),
        "correlation": (((I - mu_i) * (J - mu_j) * P).sum() / (sd_i * sd_j)) if sd_i * sd_j > 0 else 1.0,
    }


def lbp_uniforme(gris):
    """LBP à 8 voisins, rayon 1, méthode « uniform » de [13] (motifs invariants à la rotation) :
    - on compare chaque pixel à ses 8 voisins (1 si voisin >= centre) ;
    - si le motif circulaire a au plus 2 transitions 0/1 (motif « uniforme »), le code = nombre de 1 (0 à 8) ;
    - sinon code = 9 (motif non uniforme). Donc 10 valeurs possibles (P + 2).
    Simplification : voisins pris sur la grille 3x3 (pas d'interpolation des diagonales)."""
    g = gris.astype(np.int16)
    decalages = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]   # ordre circulaire
    bits = np.stack([(np.roll(g, (-dy, -dx), axis=(0, 1)) >= g) for dy, dx in decalages]).astype(np.int8)  # [14]
    transitions = np.abs(bits - np.roll(bits, 1, axis=0)).sum(axis=0)
    uns = bits.sum(axis=0)
    return np.where(transitions <= 2, uns, LBP_P + 1)


def masque_feuille(img):
    """Masque binaire de la feuille (même méthode que 01_recadrage.py) — [1] [2] [3]."""
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)                                    # [1]
    flou = cv.GaussianBlur(hsv[:, :, 1], (5, 5), 0)                             # [2] Otsu, 3e méthode
    _, m = cv.threshold(flou, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)        # [2]
    noyau = np.ones((5, 5), np.uint8)
    m = cv.morphologyEx(m, cv.MORPH_OPEN, noyau)                                # [3] Opening
    m = cv.morphologyEx(m, cv.MORPH_CLOSE, noyau, iterations=2)                 # [3] Closing
    return hsv, m


def caracteristiques_couleur(hsv, m):
    """Histogrammes H, S, V sur la feuille seulement — [4] cv.calcHist(images, channels, mask, histSize, ranges).
    Modifié : on passe le masque de la feuille (au lieu de None) pour ignorer le fond blanc,
    et on normalise pour que la taille de la feuille ne compte pas (somme = 1)."""
    valeurs = {}
    for nom, canal, bins, plage in [("h", 0, BINS_H, [0, 180]), ("s", 1, BINS_S, [0, 256]), ("v", 2, BINS_V, [0, 256])]:
        hist = cv.calcHist([hsv], [canal], m, [bins], plage).flatten()          # [4]
        hist = hist / (hist.sum() + 1e-9)
        for i, x in enumerate(hist):
            valeurs[f"coul_{nom}{i:02d}"] = x
        pixels = hsv[:, :, canal][m > 0]                                        # pixels de la feuille (indexation NumPy)
        valeurs[f"coul_{nom}_moy"] = pixels.mean()
        valeurs[f"coul_{nom}_ecart"] = pixels.std()
    return valeurs


def caracteristiques_texture(img, m):
    valeurs = {}
    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # GLCM — principe de [5] (graycomatrix puis graycoprops), recodé avec NumPy (voir glcm_numpy).
    # Modifié par rapport à l'exemple : plusieurs distances et 4 angles ; moyenne sur les angles
    # (invariance à la rotation) ; 5 propriétés au lieu de 2.
    for d in GLCM_DISTANCES:
        props = [proprietes_glcm(glcm_numpy(gris, d, a)) for a in GLCM_ANGLES]
        for prop in GLCM_PROPS:
            valeurs[f"tex_glcm_{prop}_d{d}"] = np.mean([p[prop] for p in props])

    # LBP uniforme — principe de [6] : « The histogram of the LBP result is a good measure to classify textures ».
    # Recodé avec NumPy (voir lbp_uniforme). Histogramme calculé uniquement sur la feuille (masque) et normalisé.
    lbp = lbp_uniforme(gris)
    nb_cases = LBP_P + 2
    hist = np.bincount(lbp[m > 0].ravel(), minlength=nb_cases)[:nb_cases].astype(float)   # [14]
    hist = hist / (hist.sum() + 1e-9)
    for i, x in enumerate(hist):
        valeurs[f"tex_lbp{i:02d}"] = x
    return valeurs


def caracteristiques_forme(m):
    valeurs = {}
    # Plus grand contour — [7] cv.findContours ; RETR_EXTERNAL comme dans 01_recadrage.py
    contours, _ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)                                       # [8] Contour Area

    # Moments de Hu — [10] cv.HuMoments(cv.moments(...)).
    # Ajout : passage en échelle logarithmique -sign(h)*log10|h| (les valeurs brutes sont minuscules),
    # transformation utilisée dans la formule de cv.matchShapes, même page [10].
    hu = cv.HuMoments(cv.moments(c)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    for i, x in enumerate(hu):
        valeurs[f"forme_hu{i + 1}"] = x

    # Propriétés du contour — [9] "Aspect Ratio", "Extent", "Solidity".
    # Modifié : élongation calculée sur le rectangle de surface minimale ([8] "Rotated Rectangle")
    # pour ne pas dépendre de l'orientation de la feuille sur la photo.
    aire = cv.contourArea(c)
    (_, _), (a, b), _ = cv.minAreaRect(c)                                       # [8]
    valeurs["forme_elongation"] = max(a, b) / (min(a, b) + 1e-9)
    x, y, w, h = cv.boundingRect(c)                                             # [8]
    valeurs["forme_etendue"] = aire / (w * h + 1e-9)                            # [9] Extent
    enveloppe = cv.convexHull(c)                                                # [8] Convex Hull
    valeurs["forme_solidite"] = aire / (cv.contourArea(enveloppe) + 1e-9)       # [9] Solidity
    return valeurs


def extraire(chemin):
    # cv.imread ne lit pas les chemins Windows avec accents (ex. « mosaïque ») : on lit les octets avec NumPy
    # puis on décode avec cv.imdecode — même résultat que cv.imread. [14] numpy.fromfile, OpenCV imdecode
    img = cv.imdecode(np.fromfile(str(chemin), dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        return None
    hsv, m = masque_feuille(img)
    forme = caracteristiques_forme(m)
    if forme is None:
        return None
    return {**caracteristiques_couleur(hsv, m), **caracteristiques_texture(img, m), **forme}


def main():
    meta = pd.read_csv(FICHIER_META, sep=";", encoding="utf-8-sig")             # [11]
    lignes, echecs = [], []
    for i, ligne in enumerate(meta.itertuples(), 1):
        chemin = PROJET / Path(ligne.chemin.replace("\\", "/"))
        car = extraire(chemin)
        if car is None:
            echecs.append(ligne.fichier)
            continue
        lignes.append({"fichier": ligne.fichier, "classe": ligne.classe, "bloc": ligne.bloc, **car})
        if i % 100 == 0:
            print(f"{i}/{len(meta)} images traitées")
    tableau = pd.DataFrame(lignes)
    tableau.to_csv(FICHIER_SORTIE, sep=";", index=False, encoding="utf-8-sig")  # [11]
    print(f"Terminé : {len(tableau)} images, {tableau.shape[1] - 3} caractéristiques par image -> {FICHIER_SORTIE}")
    print(tableau["classe"].value_counts())
    if echecs:
        print(f"{len(echecs)} échecs :", echecs)


if __name__ == "__main__":
    main()
