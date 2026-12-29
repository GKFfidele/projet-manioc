# Journal de bord — Détection des maladies des feuilles de manioc

Pour chaque séance : date, ce que j'ai fait, sources consultées (lien + date), ce que j'ai repris, ce que j'ai modifié et pourquoi, problèmes rencontrés.

## 2026-12-23
- Choix de la culture : manioc. Classes : Saine, Mosaïque, Taches brunes, Jaunissement (+ Incertain, exclues).
- Protocole photo : fond blanc (consigne de l'enseignant), une foliole par photo, une seule face pour toute la base, rien d'autre dans le cadre.
- Premiers essais photo ; test d'une application grand public (Pocket Botanist) : elle se trompe d'espèce (frangipanier, manguier, pêcher, laurier-rose) → argument pour un modèle spécialisé. Captures dans docs/captures_appli/.
- Tableau de suivi créé (fichier, plante, classe, date, lieu, face, validation, ensemble).

## 2026-12-24
- Collecte : 951 photos gardées (294 saines, 657 taches brunes), face du dessous, fond blanc. Photos à fond jaune/orangé supprimées.
- Plusieurs photos par foliole (rotations) → risque de fuite entre entraînement et test.
- Solution : regroupement temporel. Les photos d'une même foliole sont consécutives ; on coupe en « blocs » aux pauses de 8 s ou plus (blocs d'au moins 20 photos). Découpage train/val/test PAR BLOC. Vérifié visuellement aux frontières (docs/controle_qualite/frontieres_blocs.jpg).
- Fichier data/metadata.csv : fichier, dossier, classe, date, heure, bloc, contrôle (5 photos signalées à vérifier).

## 2026-12-25
- Recadrage (01_recadrage.py) exécuté : 1 024 images, 0 échec. Classes retenues : Saine (294), Taches brunes (656), Mosaïque (74). Taches brunes avancé : vide pour l'instant.
- Métadonnées mises à jour : data/metadata_3classes.csv (chemin de l'image recadrée + bloc).
- 02_caracteristiques.py : 68 caractéristiques (couleur HSV, GLCM, LBP, moments de Hu, élongation, étendue, solidité). Testé sur 24 images, aucune valeur manquante.
- Point de vigilance : la saturation moyenne de la mosaïque est plus basse (≈72 contre ≈108) — en partie due à la lumière différente des photos de mosaïque → à surveiller (biais d'acquisition).
- Erreur à l'exécution de 02 : « ImportError: DLL load failed while importing _texture: Une stratégie de contrôle d'application a bloqué ce fichier » (Windows bloque la DLL de scikit-image). Solution : GLCM et LBP recodés avec NumPy d'après les définitions de la doc scikit-image ; contraste GLCM vérifié identique à graycoprops (0,3541 = 0,3541).
- features.csv ne contenait que 1 024 images : les 50 nouvelles mosaïques (dossier « mosaïque_25_12_26 », avec accent) n'étaient pas lues. Cause : cv.imread/cv.imwrite ne gèrent pas les chemins avec accents sous Windows. Correction dans 01 et 02 : np.fromfile + cv.imdecode (lecture), cv.imencode + tofile (écriture). Vérifié : images identiques à cv.imread.
- 03_svm_rf.py : découpage par blocs ET par classe (≈20 % des blocs de chaque classe en test, toutes les classes présentes), GridSearchCV avec validation par blocs (F1 macro), SVM (StandardScaler + SVC RBF) et Random Forest, class_weight="balanced". Découpage sauvegardé dans data/split.csv pour réutiliser le même test avec le CNN.
- 04_cnn_mobilenet.ipynb (Google Colab, GPU) : même test que le SVM/RF (split.csv), validation = ~15 % des blocs de chaque classe de l'entraînement. CNN simple (tutoriel TensorFlow « Image classification ») et MobileNetV2 (tutoriel « Transfer learning and fine-tuning » : tête seule puis fine-tuning à partir de la couche 100). Poids des classes, arrêt anticipé, Grad-CAM. Données envoyées sous forme de data/donnees_colab.zip (images recadrées + split + métadonnées, 13 Mo). Code testé de bout en bout avant envoi.

## 2026-12-27
- Nouvelle classe Jaunissement (186 photos) + nouvelle séance Saine (248 photos), fond gris (et non plus papier blanc).
- 01_recadrage.py amélioré : préférence pour le plus grand contour qui ne touche pas le bord (évite de recadrer un bord de table). Vérifié : aucune ancienne image modifiée (0/60).
- Mises de côté (data/exclues et Feuilles Manioc/_exclues) : 6 saines ratées, 1 recadrage raté et 3 fonds bleus en Jaunissement, 14 feuilles jaunes avec taches brunes (classe ambiguë). Les feuilles orange presque sèches sont gardées en Jaunissement (choix de l'équipe).
- metadata_4classes.csv : 1 484 images — Taches brunes 656, Saine 536, Jaunissement 168, Mosaïque 124 (67 blocs).
- SVM : F1 macro 0,975 ; Random Forest : F1 macro 0,971 (test de 281 images, aucun bloc commun). Caractéristiques les plus utiles : luminosité (coul_v01), teinte (coul_h04, h02), LBP, solidité.
- Point de vigilance : Jaunissement photographié uniquement sur fond gris → risque de biais de fond, à discuter dans le rapport.
