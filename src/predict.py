"""Prédiction FraudGuard : validation des entrées et utilisation du pipeline sauvegardé."""
import csv
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import RAW_FEATURES

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 100_000


def validate_transactions(frame):
    """Renvoie uniquement les variables brutes, dans l'ordre attendu."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Un DataFrame est attendu.")
    if frame.empty:
        raise ValueError("Aucune transaction dans le fichier.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Maximum : {MAX_ROWS:,} transactions par analyse.")
    if not frame.columns.is_unique:
        raise ValueError("Le fichier contient des colonnes dupliquées.")

    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    extra = [c for c in frame.columns if c not in [*RAW_FEATURES, "Class"]]
    if missing:
        raise ValueError("Colonnes manquantes : " + ", ".join(missing))
    if extra:
        raise ValueError("Colonnes inattendues : " + ", ".join(map(str, extra)))

    try:
        X = frame.loc[:, RAW_FEATURES].apply(pd.to_numeric, errors="raise")
        X = X.astype("float64")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Les variables explicatives doivent être numériques.") from exc

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Valeurs manquantes ou infinies détectées.")
    if (X[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time et Amount doivent être positifs ou nuls.")

    if "Class" in frame.columns:
        labels = pd.to_numeric(frame["Class"], errors="coerce")
        if not labels.isin([0, 1]).all():
            raise ValueError("La colonne facultative Class doit contenir 0 ou 1.")

    return X


def read_transactions_csv(content):
    """Lit un CSV UTF-8 séparé par des virgules sans masquer les doublons d'en-tête."""
    if not content:
        raise ValueError("Le fichier est vide.")
    if len(content) > MAX_BYTES:
        raise ValueError("Taille maximale du fichier : 50 Mio.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Utilisez un fichier CSV encodé en UTF-8.") from exc
    if "\x00" in decoded:
        raise ValueError("Le fichier contient des caractères invalides.")

    try:
        reader = csv.reader(io.StringIO(decoded), strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("En-tête CSV absent.")
        if len(header) != len(set(header)):
            raise ValueError("Le fichier contient des colonnes dupliquées.")
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Ligne CSV {reader.line_num} : nombre de champs incorrect.")
            count += 1
            if count > MAX_ROWS:
                raise ValueError(f"Maximum : {MAX_ROWS:,} transactions par analyse.")
        frame = pd.read_csv(io.StringIO(decoded), on_bad_lines="error")
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Le format CSV est invalide.") from exc

    validate_transactions(frame)
    return frame


def load_model(path):
    """Charge uniquement le modèle local de confiance créé pendant la phase 04."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ValueError("Le fichier ne contient pas un classifieur compatible.")
    classes = np.asarray(getattr(model, "classes_", []))
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Le modèle doit représenter les classes binaires 0 et 1.")
    return model


def predict_transactions(model, frame):
    """Prédit sans fit(), sans rééquilibrage et sans modification des entrées."""
    X = validate_transactions(frame)
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Classes du modèle incompatibles.")

    predictions = np.asarray(model.predict(X))
    probabilities = np.asarray(model.predict_proba(X), dtype=float)
    if predictions.shape != (len(X),) or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Prédictions invalides.")
    if probabilities.shape != (len(X), 2):
        raise ValueError("Dimensions des scores invalides.")
    scores = probabilities[:, int(np.flatnonzero(classes == 1)[0])]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores de risque invalides.")

    result = X.copy()
    if "Class" in frame.columns:
        result["Class"] = pd.to_numeric(frame["Class"]).astype(int)
    result["Prediction"] = predictions.astype(int)
    result["Score_risque"] = scores
    result["Statut"] = np.where(predictions == 1, "Suspecte", "Normale")
    return result
