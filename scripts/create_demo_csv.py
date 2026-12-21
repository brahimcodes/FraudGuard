"""Crée un lot Test illustratif, sans entrainer ni sélectionner de modèle."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import load_test_data

ROOT = Path(__file__).resolve().parents[1]


def main():
    X_test, y_test = load_test_data(ROOT)
    data = X_test.copy()
    data["Class"] = np.asarray(y_test, dtype=int)
    normal = data.loc[data["Class"] == 0].sample(n=45, random_state=42)
    fraud = data.loc[data["Class"] == 1].sample(n=5, random_state=42)
    demo = pd.concat([normal, fraud]).sample(frac=1, random_state=42)
    path = ROOT / "data/processed/demo_transactions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(path, index=False, encoding="utf-8")
    print(f"CSV créé : {path}")
    print("50 transactions : 45 normales et 5 frauduleuses (classes réelles).")
    print("Lot de démonstration enrichi en fraudes, non représentatif.")


if __name__ == "__main__":
    main()
