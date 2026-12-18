
"""
FraudGuard - Module de Feature Engineering.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

PCA_FEATURES = [
    f"V{i}" for i in range(1, 29)
]

RAW_FEATURES = (
    ["Time"] + PCA_FEATURES + ["Amount"]
)

FINAL_FEATURES = (
    PCA_FEATURES + ["Amount_log", "Elapsed_Hour"]
)

def create_features(df):
    """
    Transforme les variables Time et Amount.

    Ne modifie pas le DataFrame original.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Un DataFrame est attendu.")

    if not df.columns.is_unique:
        raise ValueError("Colonnes dupliquées.")

    missing_columns = set(RAW_FEATURES) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {missing_columns}"
        )

    if "Class" in df.columns:
        raise ValueError(
            "La variable cible ne doit pas être fournie."
        )

    data = df[RAW_FEATURES].copy()

    if not all(
        pd.api.types.is_numeric_dtype(data[col])
        for col in RAW_FEATURES
    ):
        raise ValueError("Variables non numériques.")

    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Valeurs numériques invalides.")

    if (data["Amount"] < 0).any():
        raise ValueError("Montant négatif interdit.")

    if (data["Time"] < 0).any():
        raise ValueError("Temps négatif interdit.")

    data["Amount_log"] = np.log1p(data["Amount"])

    data["Elapsed_Hour"] = data["Time"] / 3600

    return data[FINAL_FEATURES]

class FraudFeatureEngineer(
    BaseEstimator,
    TransformerMixin
):
    """
    Transformateur compatible avec les pipelines sklearn.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return create_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(FINAL_FEATURES, dtype=object)