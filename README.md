# Détection et classification des maladies des feuilles de manioc

Projet de Master (Intro IA) : reconnaître, à partir d'une photo d'une **foliole de manioc sur fond blanc**, si elle est
**saine** ou atteinte de **taches brunes**, de **mosaïque** ou de **jaunissement**, et comparer 4 modèles :
SVM, Random Forest, CNN simple, MobileNetV2 (transfer learning).

Explication complète du projet (choix, méthode, résultats, limites) : voir le document d'équipe partagé.
Le code a été écrit à partir des documentations officielles citées en commentaire dans chaque script.

## Données

| Classe | Photos | Blocs |
|---|---|---|
| Taches brunes | 656 | 25 |
| Saine | 536 | 27 |
| Jaunissement | 168 | 9 |
| Mosaïque | 124 | 6 |
| **Total** | **1 484** | **67** |

- `data/recadre/` : images recadrées 224 × 224, un dossier par classe (l'étiquette = le dossier).
- `data/metadata_4classes.csv` : une ligne par image (fichier, chemin, classe, date, heure, **bloc**).
- `data/features.csv` : 68 caractéristiques (couleur, texture, forme) par image.
- `data/split.csv` : entraînement / test, le même pour les 4 modèles.
- Les photos d'origine (plusieurs Go) ne sont pas dans le dépôt ; elles sont sur le Drive de l'équipe.

**Blocs** : chaque foliole a été photographiée plusieurs fois (rotations). Les photos prises à la suite sont groupées
en blocs, et le découpage entraînement / test se fait par blocs entiers, pour qu'une même foliole ne soit jamais
des deux côtés (sinon fuite de données et score faussement élevé).

## Organisation

| Fichier | Rôle |
|---|---|
| `notebooks/01_recadrage.py` | Isole la feuille du fond blanc (HSV, seuillage d'Otsu, contours) et produit des images 224 × 224 |
| `notebooks/02_caracteristiques.py` | Extrait couleur (histogrammes HSV), texture (GLCM, LBP), forme (moments de Hu, solidité…) |
| `notebooks/03_svm_rf.py` | Découpage par blocs, SVM et Random Forest (GridSearchCV), métriques, matrices de confusion |
| `notebooks/04_cnn_mobilenet_4classes.ipynb` | CNN simple et MobileNetV2, à exécuter sur Google Colab (GPU) |
| `models/` | Modèles entraînés (`svm.joblib`, `random_forest.joblib`) |
| `results/` | Scores, matrices de confusion, importance des caractéristiques |
| `docs/journal_de_bord.md` | Ce qui a été fait chaque jour, problèmes et solutions |
| `docs/sources.md` | Documentations consultées |
| `app/` | Application de diagnostic (Streamlit, à venir) |

## Installation

```bash
conda create -n manioc python=3.11 -y
conda activate manioc
pip install -r requirements.txt
```

Dans les scripts, adapter la variable `PROJET` (ou `DOSSIER_SOURCE`) au chemin du dossier sur votre PC.

## Exécution

```bash
python notebooks/02_caracteristiques.py   # -> data/features.csv
python notebooks/03_svm_rf.py             # -> models/, results/, data/split.csv
```

`01_recadrage.py` n'est à relancer que si de nouvelles photos sont ajoutées (il lit les photos d'origine).
Pour le notebook 04 : zipper `data/recadre` + `data/split.csv` + `data/metadata_4classes.csv` en
`donnees_colab_4classes.zip`, le déposer sur le Drive, ouvrir le notebook dans Colab avec un GPU, tout exécuter.

## Résultats (test : 281 images jamais vues)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| SVM | 0,979 | 0,975 |
| Random Forest | 0,982 | 0,971 |
| CNN simple | à venir | |
| MobileNetV2 | à venir | |

## Limites

- Photos sur fond blanc uniquement (pas testé au champ) ; feuilles jaunes surtout sur fond gris → biais possible.
- Peu de mosaïques (124 photos, 6 blocs).
- Étiquettes non validées par un agronome.

## Liens

- Dossier Drive de l'équipe : https://drive.google.com/drive/folders/1DovWSrwqphlgtoUgQS8ybafRp0jyMpzT
- Tableau de suivi de la collecte : https://docs.google.com/spreadsheets/d/1mr-lUg8KbNGdzc97e2fbtuwQT1QDOHCa5zxDNoWS5nQ/edit
- Notebook 04 sur Colab : https://colab.research.google.com/drive/1JA4BtvPLNvEXPrwcGdKY5xZTnC4vr-HR

## Application en ligne

ManiocScan, l'application de diagnostic (4 modèles) : https://maniocscan.streamlit.app
