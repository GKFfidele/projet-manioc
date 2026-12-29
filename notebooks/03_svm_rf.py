"""
03_svm_rf.py — Classification par SVM et Random Forest à partir des caractéristiques extraites
Projet : Détection et classification des maladies des feuilles de manioc

Entrée  : data/features.csv (produit par 02_caracteristiques.py)
Sorties : data/split.csv                     → ensemble (entrainement / test) de chaque image, réutilisé pour le CNN
          models/svm.joblib, models/random_forest.joblib
          results/resultats_classiques.csv   → accuracy, précision, rappel, F1 (macro) de chaque modèle
          results/matrice_confusion_svm.png, results/matrice_confusion_rf.png
          results/importance_caracteristiques_rf.png

Méthode :
 1. Découpage entraînement / test PAR BLOC (toutes les photos d'un bloc vont du même côté) pour éviter
    qu'une même foliole soit vue à l'entraînement et au test — StratifiedGroupKFold [1].
 2. Réglage des hyperparamètres par validation croisée, elle aussi par blocs, sur l'entraînement seulement
    — GridSearchCV [2] avec cv = StratifiedGroupKFold et groups = blocs.
 3. Évaluation finale UNE seule fois sur le test : accuracy, précision, rappel, F1 (moyenne « macro »
    pour que la petite classe Mosaïque compte autant que les autres) [5] + matrice de confusion [6].
 Les classes sont déséquilibrées (Taches brunes >> Mosaïque) : class_weight="balanced" [3] [4].

Sources (documentation scikit-learn, consultée le 25/12/2026) :
 [1] Cross-validation, données groupées  https://scikit-learn.org/stable/modules/cross_validation.html
     StratifiedGroupKFold                https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
 [2] GridSearchCV                        https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
 [3] Pipeline (StandardScaler + SVC)     https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
     SVC                                 https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
 [4] RandomForestClassifier              https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
 [5] Metrics and scoring                 https://scikit-learn.org/stable/modules/model_evaluation.html
 [6] ConfusionMatrixDisplay              https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
 [7] Model persistence (joblib)          https://scikit-learn.org/stable/model_persistence.html
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")                     # enregistre les figures sans ouvrir de fenêtre
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, ConfusionMatrixDisplay)

# ---------------- Paramètres ----------------
PROJET = Path(r"C:\Users\BENIN EXCELLENCE\Documents\projet_manioc")
GRAINE = 42                                # pour que les résultats soient reproductibles
CLASSES = ["Saine", "Taches brunes", "Mosaique", "Jaunissement"]


def decouper_par_blocs(df, part_test=0.2):
    """Découpage entraînement / test PAR BLOC et PAR CLASSE.
    Principe de [1] (GroupShuffleSplit / StratifiedGroupKFold : « the same group is never in both testing
    and training »). Comme chaque bloc ne contient qu'une seule classe, on tire simplement, pour chaque classe,
    environ 20 % de ses blocs pour le test (au moins 1). Ainsi CHAQUE classe — même la petite Mosaïque —
    est présente dans le test, ce que StratifiedGroupKFold ne garantit pas avec si peu de blocs."""
    rng = np.random.RandomState(GRAINE)
    blocs_test = []
    for classe in sorted(df["classe"].unique()):
        blocs = np.array(sorted(df.loc[df["classe"] == classe, "bloc"].unique()))
        n_test = max(1, int(round(part_test * len(blocs))))
        blocs_test += list(rng.choice(blocs, size=n_test, replace=False))
    return np.where(df["bloc"].isin(blocs_test), "test", "entrainement")


def evaluer(nom, modele, X_test, y_test, dossier):
    """[5] métriques avec average="macro" ; [6] ConfusionMatrixDisplay.from_estimator."""
    y_pred = modele.predict(X_test)
    res = {
        "modele": nom,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "rappel_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    print(f"\n===== {nom} =====")
    print(classification_report(y_test, y_pred, labels=CLASSES, zero_division=0, digits=3))   # [5]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_estimator(modele, X_test, y_test, labels=CLASSES, cmap="Greens",
                                          ax=ax, colorbar=False)                              # [6]
    ax.set_title(f"Matrice de confusion — {nom}")
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Vraie classe")
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(dossier / f"matrice_confusion_{nom.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)
    return res


def main():
    df = pd.read_csv(PROJET / "data" / "features.csv", sep=";", encoding="utf-8-sig")
    colonnes = [c for c in df.columns if c not in ("fichier", "classe", "bloc")]
    (PROJET / "models").mkdir(exist_ok=True)
    resultats = PROJET / "results"
    resultats.mkdir(exist_ok=True)

    # 1. Découpage par blocs, enregistré pour que le CNN utilise exactement le même test
    df["ensemble"] = decouper_par_blocs(df)
    df[["fichier", "classe", "bloc", "ensemble"]].to_csv(PROJET / "data" / "split.csv", sep=";",
                                                        index=False, encoding="utf-8-sig")
    train, test = df[df.ensemble == "entrainement"], df[df.ensemble == "test"]
    print("Images par classe (entraînement / test) :")
    print(pd.crosstab(df["classe"], df["ensemble"]))
    print("Blocs communs entre entraînement et test :", len(set(train.bloc) & set(test.bloc)))   # doit valoir 0

    # Groupes codés en entiers (B001 -> 0, B002 -> 1, ...) avec pandas.factorize : certaines versions de
    # scikit-learn/joblib refusent des groupes en texte (« only integer scalar arrays can be converted... »).
    codes_blocs, _ = pd.factorize(df["bloc"])
    df["bloc_code"] = codes_blocs
    train, test = df[df.ensemble == "entrainement"], df[df.ensemble == "test"]
    X_train = train[colonnes].to_numpy(dtype=float)
    y_train = train["classe"].to_numpy(dtype=str)
    g_train = train["bloc_code"].to_numpy(dtype=int)
    X_test, y_test = test[colonnes].to_numpy(dtype=float), test["classe"].to_numpy(dtype=str)
    cv_interne = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=GRAINE)   # [1] validation par blocs

    # 2a. SVM — [3] Pipeline([('scaler', StandardScaler()), ('svc', SVC())]) ; paramètres via 'svc__C'
    #     Modifié : noyau RBF, class_weight='balanced', grille sur C et gamma, score = F1 macro.
    svm = Pipeline([("scaler", StandardScaler()),
                    ("svc", SVC(kernel="rbf", class_weight="balanced"))])
    grille_svm = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}
    recherche_svm = GridSearchCV(svm, grille_svm, cv=cv_interne, scoring="f1_macro")   # [2] (n_jobs retiré : calcul en série, plus stable sous Windows)
    recherche_svm.fit(X_train, y_train, groups=g_train)
    print("\nSVM — meilleurs paramètres :", recherche_svm.best_params_,
          f"(F1 macro en validation : {recherche_svm.best_score_:.3f})")

    # 2b. Random Forest — [4] ; pas besoin de normaliser (les arbres ne dépendent pas de l'échelle)
    rf = RandomForestClassifier(class_weight="balanced", random_state=GRAINE, n_jobs=-1)
    grille_rf = {"n_estimators": [200, 500], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 3]}
    recherche_rf = GridSearchCV(rf, grille_rf, cv=cv_interne, scoring="f1_macro")      # [2] (la forêt elle-même utilise déjà tous les cœurs)
    recherche_rf.fit(X_train, y_train, groups=g_train)
    print("Random Forest — meilleurs paramètres :", recherche_rf.best_params_,
          f"(F1 macro en validation : {recherche_rf.best_score_:.3f})")

    # 3. Évaluation finale sur le test (une seule fois)
    lignes = [evaluer("SVM", recherche_svm.best_estimator_, X_test, y_test, resultats),
              evaluer("RF", recherche_rf.best_estimator_, X_test, y_test, resultats)]
    tableau = pd.DataFrame(lignes).round(3)
    tableau.to_csv(resultats / "resultats_classiques.csv", sep=";", index=False, encoding="utf-8-sig")
    print("\n", tableau.to_string(index=False))

    # 4. Importance des caractéristiques (Random Forest) — attribut feature_importances_ [4]
    imp = pd.Series(recherche_rf.best_estimator_.feature_importances_, index=colonnes).sort_values()[-15:]
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot.barh(ax=ax, color="#3a7d44")
    ax.set_title("15 caractéristiques les plus utiles (Random Forest)")
    fig.tight_layout(); fig.savefig(resultats / "importance_caracteristiques_rf.png", dpi=150); plt.close(fig)

    # 5. Sauvegarde des modèles — [7] joblib.dump
    joblib.dump(recherche_svm.best_estimator_, PROJET / "models" / "svm.joblib")
    joblib.dump(recherche_rf.best_estimator_, PROJET / "models" / "random_forest.joblib")
    print("\nModèles enregistrés dans models/ ; figures et tableau dans results/")


if __name__ == "__main__":
    main()
