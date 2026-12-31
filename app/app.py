"""
app.py — ManiocScan : application Streamlit de diagnostic des feuilles de manioc
Lancement (dans le dossier projet_manioc) :
    & "C:\\Users\\BENIN EXCELLENCE\\anaconda3\\envs\\manioc\\python.exe" -m streamlit run app/app.py

Fonctionnement : l'utilisateur envoie (ou photographie) une foliole posée sur fond blanc ; l'application
 1. la recadre avec la MÊME fonction que l'entraînement (notebooks/01_recadrage.py) ;
 2. la classe avec l'un des 4 modèles du projet (Random Forest, SVM, MobileNetV2, CNN), ou les 4 à la fois ;
 3. affiche la classe, la confiance et un conseil ; sous le seuil de confiance, elle répond « non reconnu ».
Les scores affichés dans l'onglet « Performances » sont LUS dans results/*.csv (aucun chiffre recopié à la main).

Sources (documentation officielle, consultée le 30-31/12/2026) :
 [1] st.file_uploader    https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader
 [2] st.camera_input     https://docs.streamlit.io/develop/api-reference/widgets/st.camera_input
 [3] st.cache_resource   https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource
 [4] st.image            https://docs.streamlit.io/develop/api-reference/media/st.image
 [5] Mise en page : st.columns, st.tabs, st.sidebar, st.container, st.metric, st.dataframe
                         https://docs.streamlit.io/develop/api-reference/layout
 [6] st.markdown(unsafe_allow_html=True)  https://docs.streamlit.io/develop/api-reference/text/st.markdown
 [7] tf.keras.models.load_model  https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model
 [8] tf.nn.softmax       https://www.tensorflow.org/api_docs/python/tf/nn/softmax
 [9] predict_proba / decision_function  https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
[10] joblib.load         https://scikit-learn.org/stable/model_persistence.html
[11] importlib (importer un fichier dont le nom commence par un chiffre)
                         https://docs.python.org/3/library/importlib.html#importing-a-source-file-directly
[12] tempfile            https://docs.python.org/3/library/tempfile.html
[13] Format .keras (archive zip) et load_weights
                         https://keras.io/guides/serialization_and_saving/
[14] zipfile             https://docs.python.org/3/library/zipfile.html
[15] Thème (.streamlit/config.toml)  https://docs.streamlit.io/develop/concepts/configuration/theming
[16] OpenCV dnn, readNetFromONNX  https://docs.opencv.org/4.x/d6/d0f/group__dnn.html
     tf2onnx (conversion)   https://onnxruntime.ai/docs/tutorials/tf-get-started.html
"""
import importlib.util
import tempfile
import traceback
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import streamlit as st

PROJET = Path(__file__).resolve().parent.parent           # dossier projet_manioc
MODELES = PROJET / "models"
RESULTATS = PROJET / "results"
EXEMPLES = Path(__file__).resolve().parent / "exemples"
CLASSES = ["Saine", "Taches brunes", "Mosaique", "Jaunissement"]   # même ordre qu'à l'entraînement
NOMS_AFFICHES = {"Saine": "Saine", "Taches brunes": "Taches brunes", "Mosaique": "Mosaïque",
                 "Jaunissement": "Jaunissement"}
COULEURS = {"Saine": "#2E7D32", "Taches brunes": "#8D5524", "Mosaique": "#6A4C93", "Jaunissement": "#E0A100"}

# Seuil de confiance sous lequel l'application répond « non reconnu ».
# Réseaux : probabilités softmax -> 70 %. Forêt : parts de votes des arbres, plus étalées -> 50 %.
# SVM : enregistré sans probabilités (probability=False) ; on affiche des scores relatifs (softmax des
# scores de décision), qui ne sont pas des probabilités calibrées -> pas de seuil (0) : sa classe est
# toujours affichée, et le score n'est qu'une indication.
SEUILS = {"Random Forest": 0.50, "SVM": 0.0, "MobileNetV2": 0.70, "CNN simple": 0.70}
NATURE_SCORE = {"Random Forest": "part des votes des arbres", "SVM": "score relatif (non calibré)",
                "MobileNetV2": "probabilité (softmax)", "CNN simple": "probabilité (softmax)"}

CONSEILS = {
    "Saine": "Aucun symptôme détecté. Continuer la surveillance régulière du champ.",
    "Taches brunes": "Taches brunes probables (cercosporiose) : retirer les feuilles très atteintes, éviter l'excès "
                     "d'humidité et demander l'avis d'un technicien agricole.",
    "Mosaique": "Mosaïque probable (maladie virale transmise par la mouche blanche et les boutures) : ne pas "
                "reprendre de boutures sur ce pied, arracher les plants très atteints, utiliser des boutures "
                "saines ou des variétés tolérantes.",
    "Jaunissement": "Jaunissement : peut venir d'une carence, d'un stress hydrique ou d'une maladie. Vérifier le "
                    "sol et l'arrosage, puis faire confirmer par un technicien.",
}


# ---------------- Réutilisation du code du projet ----------------
def importer(nom_fichier):
    """[11] importer notebooks/01_recadrage.py et 02_caracteristiques.py (noms commençant par un chiffre)."""
    chemin = PROJET / "notebooks" / nom_fichier
    spec = importlib.util.spec_from_file_location(chemin.stem, chemin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recadrage = importer("01_recadrage.py")
caracteristiques = importer("02_caracteristiques.py")


# ---------------- Chargement des modèles ----------------
def augmentation_keras(tf):
    """Même augmentation que le notebook 04 (inactive pendant une prédiction, gardée pour la structure)."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augmentation")


def construire_mobilenet(tf):
    """Architecture de la cellule MobileNetV2 du notebook 04, sans poids (chargés ensuite)."""
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    entree = tf.keras.Input(shape=(224, 224, 3))
    x = augmentation_keras(tf)(entree)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    return tf.keras.Model(entree, tf.keras.layers.Dense(len(CLASSES))(x), name="mobilenetv2")


def construire_cnn(tf):
    """Architecture de la cellule CNN du notebook 04, sans poids (chargés ensuite)."""
    return tf.keras.Sequential([
        tf.keras.Input(shape=(224, 224, 3)),
        augmentation_keras(tf),
        tf.keras.layers.Rescaling(1. / 255),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(len(CLASSES)),
    ], name="cnn_simple")


@st.cache_resource(show_spinner="Chargement du modèle…")             # [3] chargé une seule fois
def charger_modele(nom):
    if nom in ("Random Forest", "SVM"):
        import joblib
        fichier = "random_forest.joblib" if nom == "Random Forest" else "svm.joblib"
        return joblib.load(MODELES / fichier)                          # [10]
    # Les deux réseaux sont exécutés avec le module dnn d'OpenCV, à partir d'une copie ONNX des modèles
    # (notebooks/05_export_onnx.py) [16]. Raison : sous Windows, le contrôle intelligent des applications
    # bloque les DLL de TensorFlow, alors qu'OpenCV fonctionne. Sorties identiques à TensorFlow (écart < 1e-4).
    onnx = MODELES / ("mobilenetv2.onnx" if nom == "MobileNetV2" else "cnn_simple.onnx")
    if onnx.exists():
        return cv.dnn.readNetFromONNX(str(onnx))                       # [16]
    import tensorflow as tf                                            # sinon TensorFlow (lent à charger)
    chemin = MODELES / ("mobilenetv2.keras" if nom == "MobileNetV2" else "cnn_simple.keras")
    try:
        return tf.keras.models.load_model(chemin)                      # [7]
    except (TypeError, ValueError):
        # Les modèles ont été enregistrés sur Colab (Keras 3.15). Si la version locale de Keras refuse leur
        # configuration, on reconstruit l'architecture dans le code et on ne charge que les poids
        # (model.weights.h5, contenu dans l'archive .keras) [13] [14] : cela ne dépend pas de la version.
        dossier = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(chemin) as archive:
            archive.extract("model.weights.h5", dossier)
        modele = construire_mobilenet(tf) if nom == "MobileNetV2" else construire_cnn(tf)
        modele.load_weights(dossier / "model.weights.h5")
        return modele


def vers_ordre_classes(valeurs, classes_modele):
    """Remet les scores d'un modèle scikit-learn dans l'ordre de CLASSES."""
    return np.array([valeurs[list(classes_modele).index(c)] for c in CLASSES])


def predire(image_224, nom):
    """Renvoie un tableau de 4 scores (somme 1) dans l'ordre de CLASSES."""
    modele = charger_modele(nom)
    if nom in ("MobileNetV2", "CNN simple"):
        rgb = cv.cvtColor(image_224, cv.COLOR_BGR2RGB).astype("float32")   # entraînés en RGB (decode_jpeg)
        if isinstance(modele, cv.dnn.Net):                                  # modèle ONNX lu par OpenCV [16]
            modele.setInput(rgb[None])                                      # forme (1, 224, 224, 3)
            logits = modele.forward()[0]
        else:                                                               # modèle Keras
            logits = modele.predict(rgb[None], verbose=0)[0]                # prétraitement inclus dans le modèle
        e = np.exp(logits - logits.max())                                   # softmax [8]
        return e / e.sum()
    # SVM et forêt : les 68 caractéristiques, calculées comme 02_caracteristiques.py, à partir de l'image
    # recadrée enregistrée en JPEG (exactement comme pendant l'entraînement).
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:      # [12]
        f.write(cv.imencode(".jpg", image_224)[1].tobytes())
    car = caracteristiques.extraire(Path(f.name))
    Path(f.name).unlink(missing_ok=True)
    if car is None:
        raise ValueError("caractéristiques impossibles à calculer sur cette image")
    X = pd.DataFrame([car]).to_numpy(dtype=float)
    if nom == "Random Forest":
        return vers_ordre_classes(modele.predict_proba(X)[0], modele.classes_)          # [9]
    scores = modele.decision_function(X)[0]                                           # [9]
    scores = np.exp(scores - scores.max())
    return vers_ordre_classes(scores / scores.sum(), modele.classes_)


@st.cache_data
def lire_resultats():
    """Scores sur le test (364 photos), lus dans les fichiers produits par 03_svm_rf.py et le notebook 04."""
    lignes = []
    for fichier in ("resultats_classiques.csv", "resultats_cnn.csv"):
        chemin = RESULTATS / fichier
        if chemin.exists():
            lignes.append(pd.read_csv(chemin, sep=";", encoding="utf-8-sig"))
    if not lignes:
        return None
    t = pd.concat(lignes, ignore_index=True)
    t["modele"] = t["modele"].replace({"RF": "Random Forest", "CNN": "CNN simple"})
    t = t.rename(columns={"modele": "Modèle", "accuracy": "Accuracy", "precision_macro": "Précision macro",
                          "rappel_macro": "Rappel macro", "f1_macro": "F1 macro"})
    return t.sort_values("F1 macro", ascending=False).reset_index(drop=True)


# ---------------- Style ----------------
st.set_page_config(page_title="ManiocScan — diagnostic des feuilles de manioc", page_icon="🌿",
                   layout="wide")
st.markdown("""
<style>
.bandeau {background: linear-gradient(120deg, #1B5E20 0%, #2E7D32 55%, #66BB6A 100%);
          color: white; padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;}
.bandeau h1 {color: white; margin: 0; font-size: 2.1rem;}
.bandeau p {color: #E8F5E9; margin: .35rem 0 0 0; font-size: 1.05rem;}
.carte {background: white; border-radius: 16px; padding: 1.2rem 1.4rem;
        box-shadow: 0 2px 10px rgba(27, 94, 32, .10); margin-bottom: 1rem;}
.verdict {border-left: 8px solid var(--c); background: white; border-radius: 14px;
          padding: 1rem 1.3rem; box-shadow: 0 2px 10px rgba(0,0,0,.07); margin-bottom: .8rem;}
.verdict .titre {font-size: 1.7rem; font-weight: 700; color: var(--c); margin: 0;}
.verdict .sous {color: #4A5A4D; margin: .2rem 0 0 0;}
.barre {margin: .35rem 0;}
.barre .lib {display: flex; justify-content: space-between; font-size: .95rem; color: #1B2A1E;}
.barre .fond {background: #E8F1E4; border-radius: 99px; height: 12px; overflow: hidden;}
.barre .plein {height: 12px; border-radius: 99px;}
.pastille {display: inline-block; padding: .15rem .6rem; border-radius: 99px; color: white;
           font-size: .85rem; font-weight: 600;}
.note {color: #5F6F62; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)                                                     # [6]


def barres(probas):
    """Barres horizontales colorées, de la classe la plus probable à la moins probable."""
    html = ""
    for i in np.argsort(-probas):
        c = CLASSES[i]
        html += (f'<div class="barre"><div class="lib"><span>{NOMS_AFFICHES[c]}</span>'
                 f'<span><b>{probas[i]:.1%}</b></span></div><div class="fond"><div class="plein" '
                 f'style="width:{probas[i] * 100:.1f}%;background:{COULEURS[c]}"></div></div></div>')
    st.markdown(html, unsafe_allow_html=True)


def pastille(classe):
    return f'<span class="pastille" style="background:{COULEURS[classe]}">{NOMS_AFFICHES[classe]}</span>'


# ---------------- Barre latérale ----------------
resultats = lire_resultats()
with st.sidebar:                                                                 # [5]
    st.markdown("## 🌿 ManiocScan")
    st.caption("Projet 1 — Détection et classification des maladies des feuilles de manioc")
    nom_modele = st.radio("Modèle utilisé", ["Random Forest", "SVM", "MobileNetV2", "CNN simple"],
                          help="Le Random Forest a le meilleur F1 macro sur le test.")
    comparer = st.toggle("Comparer les 4 modèles", value=True)
    st.divider()
    st.markdown("**Mode d'emploi**")
    st.markdown("1. Détacher **une seule foliole**.\n"
                "2. La poser à plat sur une **feuille de papier blanc**.\n"
                "3. Photographier **de haut**, à la lumière du jour, sans ombre forte.")
    st.caption("Le modèle n'a appris que dans ces conditions : une photo prise au champ peut donner un "
               "résultat faux.")

# ---------------- En-tête ----------------
st.markdown('<div class="bandeau"><h1>🌿 ManiocScan</h1><p>Diagnostic d\'une foliole de manioc à partir '
            'd\'une photo : saine, taches brunes, mosaïque ou jaunissement.</p></div>',
            unsafe_allow_html=True)

onglet_diag, onglet_perf, onglet_projet = st.tabs(["🔍 Diagnostic", "📊 Performances des modèles",
                                                  "ℹ️ À propos du projet"])

# ---------------- Onglet Diagnostic ----------------
with onglet_diag:
    source = st.radio("Image", ["Envoyer une photo", "Prendre une photo", "Essayer un exemple"],
                      horizontal=True, label_visibility="collapsed")
    octets = None
    if source == "Envoyer une photo":
        fichier = st.file_uploader("Photo de la foliole (JPG ou PNG)", type=["jpg", "jpeg", "png"])   # [1]
        if fichier is not None:
            octets = fichier.getvalue()
    elif source == "Prendre une photo":
        photo = st.camera_input("Photo de la foliole")                                            # [2]
        if photo is not None:
            octets = photo.getvalue()
    else:
        choix = st.selectbox("Photo d'exemple (prise dans le test, jamais vue à l'entraînement)",
                             ["Saine", "Taches brunes", "Mosaïque", "Jaunissement"])
        nom_fichier = {"Saine": "saine", "Taches brunes": "taches_brunes", "Mosaïque": "mosaique",
                       "Jaunissement": "jaunissement"}[choix]
        octets = (EXEMPLES / f"{nom_fichier}.jpg").read_bytes()

    if octets is None:
        st.info("Envoyez ou prenez la photo d'une foliole pour obtenir un diagnostic.")
    else:
        # recadrer() lit un fichier : on enregistre l'image reçue dans un fichier temporaire [12]
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(octets)
        image = recadrage.recadrer(Path(f.name))
        Path(f.name).unlink(missing_ok=True)

        if image is None:
            st.error("Aucune feuille trouvée. Reprendre la photo sur un fond blanc uni.")
        else:
            col_photo, col_resultat = st.columns([1, 1.25], gap="large")                         # [5]
            with col_photo:
                a, b = st.columns(2)
                originale = cv.imdecode(np.frombuffer(octets, np.uint8), cv.IMREAD_REDUCED_COLOR_4)
                # vignette carrée (bords clairs) pour que la photo et la foliole recadrée aient la même taille
                h, w = originale.shape[:2]
                cote = max(h, w)
                originale = cv.copyMakeBorder(originale, (cote - h) // 2, cote - h - (cote - h) // 2,
                                              (cote - w) // 2, cote - w - (cote - w) // 2,
                                              cv.BORDER_CONSTANT, value=(244, 248, 242))
                a.image(originale, channels="BGR", caption="Photo envoyée", width="stretch")     # [4]
                b.image(image, channels="BGR", caption="Foliole recadrée (224 × 224)", width="stretch")

            with col_resultat:
                try:
                    with st.spinner(f"Analyse avec {nom_modele}…"):
                        probas = predire(image, nom_modele)
                except Exception as erreur:
                    st.error(f"Le modèle {nom_modele} n'a pas pu être utilisé : {erreur}")
                    with st.expander("Détails techniques de l'erreur"):
                        st.code(traceback.format_exc())
                    probas = None

                if probas is not None:
                    i = int(np.argmax(probas))
                    classe, confiance, seuil = CLASSES[i], float(probas[i]), SEUILS[nom_modele]
                    if confiance < seuil:
                        st.markdown(f'<div class="verdict" style="--c:#9E9E9E"><p class="titre">Non reconnu</p>'
                                    f'<p class="sous">Confiance {confiance:.0%} sous le seuil de {seuil:.0%} '
                                    f'({nom_modele}). Reprendre la photo en suivant le mode d\'emploi, ou faire '
                                    f'vérifier par un technicien.</p></div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="verdict" style="--c:{COULEURS[classe]}"><p class="titre">'
                                    f'{NOMS_AFFICHES[classe]}</p><p class="sous">Score {confiance:.0%} — '
                                    f'{nom_modele} ({NATURE_SCORE[nom_modele]})</p></div>',
                                    unsafe_allow_html=True)
                        st.markdown(f'<div class="carte">💡 {CONSEILS[classe]}</div>', unsafe_allow_html=True)
                    st.markdown("**Score de chaque classe**")
                    barres(probas)

            if comparer:
                st.markdown("### Les 4 modèles sur cette photo")
                colonnes = st.columns(4)
                for col, nom in zip(colonnes, ["Random Forest", "SVM", "MobileNetV2", "CNN simple"]):
                    with col:
                        with st.container(border=True):                                         # [5]
                            st.markdown(f"**{nom}**")
                            try:
                                p = predire(image, nom)
                                j = int(np.argmax(p))
                                if p[j] < SEUILS[nom]:
                                    st.markdown(f"Non reconnu · {p[j]:.0%}")
                                else:
                                    st.markdown(f"{pastille(CLASSES[j])} &nbsp; **{p[j]:.0%}**",
                                                unsafe_allow_html=True)
                                st.caption(NATURE_SCORE[nom])
                            except Exception as erreur:
                                st.caption(f"Indisponible : {erreur}")

    st.markdown('<p class="note">Outil d\'aide au diagnostic, entraîné sur 1 835 photos prises sur fond blanc. '
                'Il ne remplace pas l\'avis d\'un agronome.</p>', unsafe_allow_html=True)

# ---------------- Onglet Performances ----------------
with onglet_perf:
    st.markdown("Scores des 4 modèles sur le **même test de 364 photos** jamais vues (Saine 103, Taches "
                "brunes 120, Mosaïque 100, Jaunissement 41). Chiffres lus dans `results/`.")
    if resultats is None:
        st.warning("Fichiers de résultats introuvables dans results/.")
    else:
        meilleur = resultats.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Meilleur modèle", meilleur["Modèle"])
        m2.metric("F1 macro", f"{meilleur['F1 macro']:.3f}".replace(".", ","))
        m3.metric("Accuracy", f"{meilleur['Accuracy']:.3f}".replace(".", ","))
        tableau = resultats.copy()
        for c in tableau.columns[1:]:
            tableau[c] = tableau[c].map(lambda v: f"{v:.3f}".replace(".", ","))
        st.dataframe(tableau, hide_index=True, width="stretch")                              # [5]
    st.markdown("#### Matrices de confusion")
    figures = [("Random Forest", "matrice_confusion_rf.png"), ("SVM", "matrice_confusion_svm.png"),
               ("MobileNetV2", "matrice_confusion_mobilenetv2.png"), ("CNN simple", "matrice_confusion_cnn.png")]
    for col, (nom, fichier) in zip(st.columns(4), figures):
        if (RESULTATS / fichier).exists():
            col.image(str(RESULTATS / fichier), caption=nom, width="stretch")
    if (RESULTATS / "gradcam_mobilenetv2.png").exists():
        st.markdown("#### Où regarde MobileNetV2 ? (Grad-CAM)")
        st.image(str(RESULTATS / "gradcam_mobilenetv2.png"), width="stretch",
                 caption="En rouge, les zones qui ont le plus pesé dans la décision : elles sont sur la feuille.")

# ---------------- Onglet À propos ----------------
with onglet_projet:
    st.markdown("""
**Données.** 1 835 photos personnelles de folioles de manioc sur fond blanc, en 4 classes : saine (536),
taches brunes (656), mosaïque (475), jaunissement (168). Les photos d'une même foliole sont regroupées en
blocs, et un bloc est entièrement soit dans l'entraînement, soit dans le test : le modèle n'est jamais noté
sur une feuille qu'il a déjà vue.

**Prétraitement.** Saturation HSV, seuillage d'Otsu, nettoyage morphologique, plus grand contour, recadrage
carré, 224 × 224 pixels.

**Modèles.**
- *Random Forest* et *SVM* : décident à partir de 68 caractéristiques calculées sur la feuille
  (couleur, texture GLCM et LBP, forme).
- *CNN simple* : réseau de convolution entraîné de zéro sur les pixels.
- *MobileNetV2* : réseau pré-entraîné sur ImageNet, adapté à nos 4 classes (transfer learning).

**Limites.** Validé uniquement sur des photos prises sur papier blanc ; une photo prise au champ peut donner
un résultat faux. L'erreur la plus fréquente est une feuille malade au tout début prise pour saine.
""")
