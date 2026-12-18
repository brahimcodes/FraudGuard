
"""
FraudGuard - Module de pré-processing des données.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from src.feature_engineering import (
    create_features,
    RAW_FEATURES
)

RANDOM_STATE = 42

def load_data(file_path):
    """Charge le dataset CSV."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {file_path}"
        )

    return pd.read_csv(file_path)

def validate_data(df):
    """Vérifie la structure et la qualité du dataset."""

    expected_columns = RAW_FEATURES + ["Class"]

    if not df.columns.is_unique:
        raise ValueError("Colonnes dupliquées.")

    if set(df.columns) != set(expected_columns):
        raise ValueError("Structure du dataset invalide.")

    if not all(
        pd.api.types.is_numeric_dtype(df[col])
        for col in expected_columns
    ):
        raise ValueError("Variables non numériques.")

    if df.isnull().any().any():
        raise ValueError("Valeurs manquantes détectées.")

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Valeurs infinies détectées.")

    if set(df["Class"].unique()) != {0, 1}:
        raise ValueError("Classes invalides.")

    if (df["Amount"] < 0).any():
        raise ValueError("Montants négatifs détectés.")

    if (df["Time"] < 0).any():
        raise ValueError("Temps négatifs détectés.")

    return True

def clean_data(df):
    """Supprime les doublons exacts."""

    return df.drop_duplicates().reset_index(drop=True)

def split_features_target(df):
    """Sépare les variables explicatives et la cible."""

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    return X, y

def split_data(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
):
    """Effectue une séparation stratifiée."""

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

def scale_data(X_train, X_test):
    """Ajuste le scaler uniquement sur le Train."""

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_scaled, X_test_scaled, scaler

def balance_data(
    X_train,
    y_train,
    sampling_strategy=1.0,
    random_state=RANDOM_STATE,
    k_neighbors=5
):
    """Applique SMOTE aux données d'entraînement."""

    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=random_state,
        k_neighbors=k_neighbors
    )

    return smote.fit_resample(X_train, y_train)

def prepare_data(
    file_path,
    test_size=0.20,
    random_state=RANDOM_STATE
):
    """
    Charge, valide, nettoie et transforme les données.

    Retourne des ensembles non standardisés et
    non rééquilibrés pour la validation croisée.
    """

    df = load_data(file_path)

    validate_data(df)

    df = clean_data(df)

    X_raw, y = split_features_target(df)

    X = create_features(X_raw)

    return split_data(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

def save_prepared_data(
    X_train,
    X_test,
    y_train,
    y_test,
    output_path
):
    """Sauvegarde les ensembles préparés."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": X_train.columns.tolist()
        },
        output_path,
        compress=3
    )

    return output_path