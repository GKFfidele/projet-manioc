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

## 30/12/2026 — Nouvelles mosaïques et réentraînement
- 351 nouvelles photos de mosaïque (dossier renommé mosaique_30_12_26, sans accent) ; 351 recadrages réussis, 0 échec (planches : docs/controle_qualite/planche_mosaique_30_12_*.jpg).
- Cette séance : une photo par foliole environ toutes les 9 s ; blocs B068 à B085 (frontières vérifiées : docs/controle_qualite/frontieres_mosaique_30_12.jpg).
- metadata_4classes.csv : 1 835 images — Taches brunes 656, Saine 536, Mosaïque 475, Jaunissement 168 (85 blocs). Anciennes versions gardées (*_avant_30_12.csv).
- Nouveau test : 364 images (Saine 103, Taches brunes 120, Mosaïque 100, Jaunissement 41), aucun bloc commun.
- SVM : F1 macro 0,966 (C=1, gamma=0,01) ; Random Forest : F1 macro 0,982 (500 arbres, min_samples_leaf=3).
- donnees_colab_4classes.zip régénéré (ancien : donnees_colab_4classes_ancien_27_12.zip) pour relancer le notebook 04.
- app/app.py : application Streamlit (recadrage de 01, caractéristiques de 02, MobileNetV2 ou Random Forest, seuil « non reconnu »).
- Colab (31/12, nouveau zip, test de 364 images) : CNN F1 macro 0,933 (rappel mosaïque 0,65 -> 0,95) ; MobileNetV2 F1 macro 0,970 (12 erreurs : 6 taches brunes et 5 mosaïques prises pour saines, 1 tache brune pour jaunissement).
- Classement final : Random Forest 0,982 > MobileNetV2 0,970 > SVM 0,966 > CNN 0,933. Grad-CAM : la zone décisive est sur la feuille (taches, parties déformées), pas sur le fond.
- App : Random Forest proposé par défaut (meilleur score, pas besoin de TensorFlow).
- 03_svm_rf.py réexécuté sur le PC (env manioc, même test de 364 images que Colab) — chiffres officiels : SVM F1 macro 0,973 (C=100, gamma=0,01, 10 erreurs) ; Random Forest F1 macro 0,984 (200 arbres, max_depth=10, min_samples_leaf=3, 6 erreurs). Écart avec la VM dû à la version de scikit-learn.
- app.py : chargement de secours de MobileNetV2 (architecture reconstruite + poids seuls) car le .keras vient de Keras 3.15 (Colab). Testé : 11/12 sur photos brutes.

## 31/12/2026 — Vérification des chiffres et application finale
- Toutes les métriques recalculées à partir des 4 matrices de confusion (PC et Colab) : identiques aux CSV. Guide mis à jour partout (anciens chiffres du 27/12 retirés, sauf dans les comparaisons avant/après).
- results/ : ajout des figures de Colab (matrices CNN et MobileNetV2, courbes, Grad-CAM) et de resultats_cnn.csv.
- app/app.py réécrit (ancienne version : app/app_ancien.py) : 4 modèles (Random Forest, SVM, MobileNetV2, CNN), comparaison des 4 sur la même photo, 3 sources d'image (fichier, caméra, exemples du test), onglet Performances lu dans results/*.csv, thème vert (.streamlit/config.toml).
- Seuils « non reconnu » : 70 % réseaux, 50 % forêt, aucun pour le SVM (scores de décision non calibrés). Exemples : 4 photos du test où les 4 modèles sont d'accord.
- Testé avec streamlit.testing (AppTest) : aucune exception.
- Application sur le PC : CNN et MobileNetV2 « indisponibles » (DLL de TensorFlow bloquée par le contrôle intelligent des applications de Windows, comme scikit-image le 25/12).
- Solution : notebooks/05_export_onnx.py convertit les deux réseaux en ONNX (tf2onnx, sans la couche d'augmentation) ; app.py les exécute avec cv.dnn.readNetFromONNX (OpenCV). Écart avec TensorFlow < 2e-5. Testé avec TensorFlow bloqué : les 4 modèles répondent.
