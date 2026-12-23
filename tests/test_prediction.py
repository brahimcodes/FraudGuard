"""Tests unitaires et intégration facultative au modèle existant."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import RAW_FEATURES
from src.predict import (
    load_model, predict_transactions, read_transactions_csv, validate_transactions,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/best_model.joblib"
DEMO = ROOT / "data/processed/demo_transactions.csv"


def sample():
    frame = pd.DataFrame(np.zeros((2, len(RAW_FEATURES))), columns=RAW_FEATURES)
    frame["Amount"] = [20.0, 50.0]
    frame["Time"] = [100.0, 200.0]
    return frame


class FakeModel:
    # Vérifie aussi que le score est extrait par classe, pas par indice présumé.
    classes_ = np.array([1, 0])

    def predict(self, X):
        assert list(X.columns) == list(RAW_FEATURES)
        return (X["Amount"].to_numpy() > 25).astype(int)

    def predict_proba(self, X):
        p = np.where(X["Amount"].to_numpy() > 25, 0.8, 0.1)
        return np.column_stack([p, 1 - p])


class PredictionTests(unittest.TestCase):
    def test_valid_columns_reordered(self):
        X = validate_transactions(sample()[list(reversed(RAW_FEATURES))])
        self.assertEqual(list(X.columns), list(RAW_FEATURES))

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().drop(columns="V1"))

    def test_unexpected_column(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(Amount_log=1))

    def test_empty_frame(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().iloc[:0])

    def test_missing_values(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(V1=np.nan))

    def test_infinite_values(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(V2=np.inf))

    def test_non_numeric(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(V3="invalide"))

    def test_negative_amount(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(Amount=-1))

    def test_negative_time(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(Time=-1))

    def test_optional_class_excluded(self):
        X = validate_transactions(sample().assign(Class=[0, 1]))
        self.assertNotIn("Class", X.columns)

    def test_invalid_class(self):
        with self.assertRaises(ValueError):
            validate_transactions(sample().assign(Class=[0, 3]))

    def test_valid_csv(self):
        data = read_transactions_csv(sample().to_csv(index=False).encode("utf-8-sig"))
        self.assertEqual(len(data), 2)

    def test_duplicate_csv_header(self):
        content = sample().to_csv(index=False).replace("V2,", "V1,", 1)
        with self.assertRaises(ValueError):
            read_transactions_csv(content.encode())

    def test_malformed_csv_row(self):
        content = sample().to_csv(index=False) + "0,1\n"
        with self.assertRaises(ValueError):
            read_transactions_csv(content.encode())

    def test_prediction_and_score(self):
        original = sample().assign(Class=[1, 0])
        copy = original.copy(deep=True)
        result = predict_transactions(FakeModel(), original)
        self.assertEqual(result["Prediction"].tolist(), [0, 1])
        np.testing.assert_allclose(result["Score_risque"], [0.1, 0.8])
        self.assertEqual(result["Statut"].tolist(), ["Normale", "Suspecte"])
        self.assertEqual(result["Class"].tolist(), [1, 0])
        pd.testing.assert_frame_equal(original, copy)

    def test_repeated_rows_preserved(self):
        frame = pd.concat([sample(), sample()], ignore_index=True)
        result = predict_transactions(FakeModel(), frame)
        self.assertEqual(len(result), 4)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_model(Path(tmp) / "missing.joblib")

    @unittest.skipUnless(MODEL.is_file() and DEMO.is_file(),
                         "Le modèle et le CSV de démonstration sont nécessaires.")
    def test_existing_pipeline_integration(self):
        model = load_model(MODEL)
        frame = read_transactions_csv(DEMO.read_bytes())
        X = validate_transactions(frame)
        result = predict_transactions(model, frame)
        np.testing.assert_array_equal(result["Prediction"], model.predict(X))
        self.assertTrue(result["Score_risque"].between(0, 1).all())
        self.assertEqual(len(result), len(frame))


if __name__ == "__main__":
    unittest.main()
