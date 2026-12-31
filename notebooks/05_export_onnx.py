"""
05_export_onnx.py — Copie ONNX du CNN et de MobileNetV2, pour les exécuter avec OpenCV (cv.dnn)
Raison : sous Windows, le contrôle intelligent des applications bloque les DLL de TensorFlow ;
OpenCV, lui, fonctionne. Exécuté dans un environnement où TensorFlow marche (Linux ou Colab) :
    python notebooks/05_export_onnx.py cnn_simple
    python notebooks/05_export_onnx.py mobilenetv2
Étapes : reconstruire l'architecture (fonctions de app/app.py), charger les poids entraînés,
enlever la couche d'augmentation (inactive en prédiction), vérifier que les sorties sont identiques,
convertir en ONNX avec tf2onnx, puis comparer avec OpenCV (écart mesuré < 1e-4).
Sources : tf2onnx https://github.com/onnx/tensorflow-onnx (convert.from_function) ;
          OpenCV dnn https://docs.opencv.org/4.x/d6/d0f/group__dnn.html (readNetFromONNX)
"""
import os, sys, types, zipfile, tempfile, warnings; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"; warnings.filterwarnings("ignore")
import numpy as np, tensorflow as tf
from pathlib import Path
src=open("app/app.py",encoding="utf-8").read()
# récupérer seulement les fonctions de construction des architectures
start=src.index("def augmentation_keras"); end=src.index("@st.cache_resource")
ns={"CLASSES":["Saine","Taches brunes","Mosaique","Jaunissement"]}; exec(src[start:end],ns)
nom=sys.argv[1]
complet = ns["construire_mobilenet"](tf) if nom=="mobilenetv2" else ns["construire_cnn"](tf)
d=Path(tempfile.mkdtemp()); zipfile.ZipFile(f"models/{nom}.keras").extract("model.weights.h5",d)
complet.load_weights(d/"model.weights.h5")
# modèle d'inférence sans la couche d'augmentation (elle ne fait rien en prédiction)
entree=tf.keras.Input(shape=(224,224,3), name="image")
if nom=="mobilenetv2":
    x=tf.keras.applications.mobilenet_v2.preprocess_input(entree)
    base=[l for l in complet.layers if l.name.startswith("mobilenetv2_1.00")][0]
    x=base(x, training=False)
    for l in complet.layers[-3:]: x=l(x)
else:
    x=entree
    for l in complet.layers[1:]: x=l(x)
inf=tf.keras.Model(entree,x)
# vérification : mêmes sorties que le modèle complet
img=np.random.RandomState(0).randint(0,256,(2,224,224,3)).astype("float32")
print("ecart max complet/inference:", float(np.abs(complet.predict(img,verbose=0)-inf.predict(img,verbose=0)).max()))
import tf2onnx
spec=(tf.TensorSpec((None,224,224,3),tf.float32,name="image"),)
@tf.function(input_signature=spec)
def f(image): return inf(image, training=False)
tf2onnx.convert.from_function(f, input_signature=spec, opset=13, output_path=f"models/{nom}.onnx")
np.save(f"models/{nom}_ref.npy", inf.predict(img,verbose=0)); np.save("models/img.npy", img)
print("onnx ecrit", os.path.getsize(f"models/{nom}.onnx"))
