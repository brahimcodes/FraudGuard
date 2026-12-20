"""
FraudGuard - Tests unitaires de la phase 05.
"""

import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

import matplotlib

matplotlib.use("Agg")

from src.feature_engineering import (
    RAW_FEATURES,
    create_features
)

from src.preprocessing import split_data

from src.evaluate import (
    load_test_data,
    load_training_context,
    load_trained_models,
    evaluate_model,
    evaluate_all_models,
    compare_cv_test,
    export_evaluation,
    file_hash,
    METRICS
)


class FixedModel:
    """
    Modèle fictif à prédictions fixes.

    Permet de tester les métriques sans entraînement.
    """

    classes_ = np.array([0, 1])

    def __init__(self, predictions, scores):

        self.predictions = np.array(
            predictions
        )

        self.scores = np.array(scores)

    def predict(self, X):

        return self.predictions[:len(X)]

    def predict_proba(self, X):

        scores = self.scores[:len(X)]

        return np.column_stack([
            1 - scores,
            scores
        ])

    def fit(self, X, y):

        raise AssertionError(
            "Aucun entraînement autorisé."
        )


@pytest.fixture
def sample():

    X = pd.DataFrame({
        "Amount": [10, 20, 30, 40, 50, 60]
    })

    y = pd.Series(
        [0, 0, 0, 1, 1, 1],
        name="Class"
    )

    model = FixedModel(
        predictions=[0, 0, 1, 1, 0, 1],

        scores=[
            0.05,
            0.20,
            0.70,
            0.95,
            0.40,
            0.80
        ]
    )

    return X, y, model


@pytest.fixture
def sample_project(tmp_path):

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(100, 30)),
        columns=RAW_FEATURES
    )

    X["Time"] = np.arange(100) * 60.0

    X["Amount"] = rng.uniform(
        0,
        500,
        size=100
    )

    y = pd.Series(
        [0] * 80 + [1] * 20,
        name="Class"
    )

    raw_dir = tmp_path / "data/raw"

    processed_dir = (
        tmp_path / "data/processed"
    )

    raw_dir.mkdir(parents=True)

    processed_dir.mkdir(parents=True)

    df = X.assign(Class=y)

    path = raw_dir / "creditcard.csv"

    df.to_csv(path, index=False)

    loaded = pd.read_csv(path)

    X_train, X_test, y_train, y_test = (
        split_data(
            loaded[RAW_FEATURES],
            loaded["Class"]
        )
    )

    joblib.dump(
        {
            "X_train": create_features(
                X_train
            ),

            "X_test": create_features(
                X_test
            ),

            "y_train": y_train,

            "y_test": y_test
        },

        processed_dir / "prepared_data.joblib"
    )

    return tmp_path


@pytest.fixture
def model_project(sample, tmp_path):

    X, y, model = sample

    models_dir = tmp_path / "models"

    metrics_dir = (
        tmp_path / "outputs/metrics"
    )

    models_dir.mkdir(parents=True)

    metrics_dir.mkdir(parents=True)

    joblib.dump(
        model,
        models_dir / "model_a.joblib"
    )

    shutil.copyfile(
        models_dir / "model_a.joblib",

        models_dir / "best_model.joblib"
    )

    manifest = {
        "best_model": "model_a",

        "test_used_for_selection": False
    }

    with open(
        metrics_dir / "training_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(manifest, file)

    row = {"model": "model_a"}

    for metric in METRICS:

        row[f"{metric}_mean"] = 0.80

    pd.DataFrame([row]).to_csv(
        metrics_dir / "cv_results.csv",
        index=False
    )

    return tmp_path


def test_load_test_data(sample_project):

    X_test, y_test = load_test_data(
        sample_project
    )

    assert X_test.shape == (20, 30)

    assert y_test.sum() == 4

    assert X_test.columns.tolist() == (
        RAW_FEATURES
    )


def test_test_data_mismatch(
    sample_project
):

    path = (
        sample_project
        / "data/processed/prepared_data.joblib"
    )

    data = joblib.load(path)

    data["X_test"] = (
        data["X_test"].iloc[:-1]
    )

    joblib.dump(data, path)

    with pytest.raises(AssertionError):

        load_test_data(sample_project)


def test_training_context(model_project):

    manifest, cv = (
        load_training_context(
            model_project
        )
    )

    assert manifest["best_model"] == "model_a"

    assert len(cv) == 1


def test_load_models(model_project):

    manifest, cv = (
        load_training_context(
            model_project
        )
    )

    models = load_trained_models(
        model_project,
        manifest,
        cv
    )

    assert "model_a" in models


def test_model_integrity(model_project):

    path = (
        model_project
        / "models/best_model.joblib"
    )

    with open(path, "ab") as file:

        file.write(b"modified")

    manifest, cv = (
        load_training_context(
            model_project
        )
    )

    with pytest.raises(ValueError):

        load_trained_models(
            model_project,
            manifest,
            cv
        )


def test_confusion_matrix(sample):

    X, y, model = sample

    result, _, _ = evaluate_model(
        "model_a",
        model,
        X,
        y
    )

    assert result["tn"] == 2

    assert result["fp"] == 1

    assert result["fn"] == 1

    assert result["tp"] == 2

    assert result["test_size"] == 6


def test_metrics(sample):

    X, y, model = sample

    result, _, _ = evaluate_model(
        "model_a",
        model,
        X,
        y
    )

    assert np.isclose(
        result["accuracy"],
        4 / 6
    )

    assert np.isclose(
        result["precision"],
        2 / 3
    )

    assert np.isclose(
        result["recall"],
        2 / 3
    )

    assert np.isclose(
        result["f1"],
        2 / 3
    )

    assert np.isclose(
        result["specificity"],
        2 / 3
    )

    assert np.isclose(
        result["average_precision"],
        11 / 12
    )


def test_dummy_prediction(sample):

    X, y, _ = sample

    model = FixedModel(
        predictions=[0] * 6,

        scores=[0.0] * 6
    )

    result, _, _ = evaluate_model(
        "dummy",
        model,
        X,
        y
    )

    assert result["recall"] == 0

    assert result["f1"] == 0

    assert result["precision"] == 0

    assert result["roc_auc"] == 0.5

    assert result["average_precision"] == 0.5


def test_no_retraining(sample):

    X, y, model = sample

    # fit() déclencherait une erreur
    # s'il était appelé durant l'évaluation.

    result, _, _ = evaluate_model(
        "model_a",
        model,
        X,
        y
    )

    assert result["test_size"] == 6


def test_curve_values(sample):

    X, y, model = sample

    _, _, curves = evaluate_model(
        "model_a",
        model,
        X,
        y
    )

    for array in curves.values():

        assert np.all(array >= 0)

        assert np.all(array <= 1)


def test_cv_test_comparison(
    sample,
    model_project
):

    X, y, model = sample

    manifest, cv = (
        load_training_context(
            model_project
        )
    )

    results, _, _ = (
        evaluate_all_models(
            {"model_a": model},
            X,
            y,
            manifest["best_model"]
        )
    )

    comparison = compare_cv_test(
        cv,
        results
    )

    assert len(comparison) == 1

    assert np.isclose(
        comparison.iloc[0]["delta_f1"],
        2 / 3 - 0.80
    )


def test_export_results(
    sample,
    model_project
):

    X, y, model = sample

    manifest, cv = (
        load_training_context(
            model_project
        )
    )

    best_path = (
        model_project
        / "models/best_model.joblib"
    )

    hash_before = file_hash(best_path)

    results, reports, curves = (
        evaluate_all_models(
            {"model_a": model},
            X,
            y,
            manifest["best_model"]
        )
    )

    comparison = compare_cv_test(
        cv,
        results
    )

    evaluation_manifest = (
        export_evaluation(
            model_project,
            results,
            reports,
            curves,
            comparison,
            "model_a"
        )
    )

    assert (
        model_project
        / "outputs/metrics/test_results.csv"
    ).exists()

    assert (
        model_project
        / "outputs/figures/test_roc_curves.png"
    ).exists()

    assert (
        evaluation_manifest[
            "retrained_on_test"
        ] is False
    )

    assert (
        file_hash(best_path)
        == hash_before
    )
