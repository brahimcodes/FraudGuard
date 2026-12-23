
"""
FraudGuard - Module de prediction des transactions suspectes.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import RAW_FEATURES


# Chemin du modele sauvegarde
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


def load_model(model_path=DEFAULT_MODEL_PATH):
    """
    Charge le pipeline deja entraine.
    Aucun nouvel entrainement n'est effectue.
    """
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modele introuvable : {model_path}"
        )

    return joblib.load(model_path)


def validate_transactions(data):
    """
    Verifie la structure et la qualite des transactions.
    Les donnees doivent contenir les 30 variables originales.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Les donnees doivent etre un DataFrame pandas.")

    if data.empty:
        raise ValueError("Le fichier ne contient aucune transaction.")

    if not data.columns.is_unique:
        raise ValueError("Le fichier contient des colonnes dupliquees.")

    missing = set(RAW_FEATURES) - set(data.columns)
    extra = set(data.columns) - set(RAW_FEATURES)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing)}"
        )

    if extra:
        raise ValueError(
            f"Colonnes supplementaires ou invalides : {sorted(extra)}"
        )

    # Respecter l'ordre des variables attendu
    data = data[RAW_FEATURES].copy()

    # Conversion en valeurs numeriques
    for column in RAW_FEATURES:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    # Verifier les valeurs manquantes
    if data.isnull().any().any():
        raise ValueError("Des valeurs manquantes ont ete detectees.")

    # Verifier les valeurs infinies
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Des valeurs infinies ou invalides ont ete detectees.")

    # Verifier les valeurs negatives interdites
    if (data["Amount"] < 0).any():
        raise ValueError("Les montants negatifs sont interdits.")

    if (data["Time"] < 0).any():
        raise ValueError("Les temps negatifs sont interdits.")

    return data


def predict_transactions(data, model=None, threshold=0.5):
    """
    Effectue les predictions sur de nouvelles transactions.

    Retourne les donnees originales avec :
    - Prediction : 0 = normale, 1 = suspecte
    - Fraud_Score : probabilite estimee de la classe 1
    - Status : interpretation de la prediction
    """

    if not 0 <= threshold <= 1:
        raise ValueError("Le seuil doit etre compris entre 0 et 1.")

    # Charger le modele si aucun modele n'est fourni
    if model is None:
        model = load_model()

    # Valider les donnees
    X = validate_transactions(data)

    # Prediction du modele
    predictions = model.predict(X)

    # Calcul des scores de probabilite
    if not hasattr(model, "predict_proba"):
        raise TypeError("Le modele ne permet pas de calculer les probabilites.")

    probabilities = model.predict_proba(X)

    if 1 not in model.classes_:
        raise ValueError("La classe positive 1 est absente du modele.")

    fraud_class_index = list(model.classes_).index(1)
    fraud_scores = probabilities[:, fraud_class_index]

    # Construire les resultats
    results = X.copy()

    results["Prediction"] = (
        fraud_scores >= threshold
    ).astype(int)

    results["Fraud_Score"] = fraud_scores

    results["Status"] = results["Prediction"].map({
        0: "Normale",
        1: "Suspecte"
    })

    return results
