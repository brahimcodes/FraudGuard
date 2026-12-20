"""
Tests unitaires - Phase 04 FraudGuard.
"""

import json

import numpy as np
import pandas as pd
import pytest
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.feature_engineering import (
    RAW_FEATURES,
    create_features
)

from src.preprocessing import split_data

from src.train import (
    MODEL_NAMES,
    build_pipeline,
    build_models,
    make_cv,
    evaluate_cv,
    tuning_grid,
    tune_family,
    rank_results,
    select_best,
    load_training_data,
    fit_and_save,
    run_training
)


@pytest.fixture
def sample_data():

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(600, 30)),
        columns=RAW_FEATURES
    )

    X["Time"] = np.arange(600) * 60.0

    X["Amount"] = rng.uniform(
        0,
        500,
        size=600
    )

    y = pd.Series(
        np.zeros(600, dtype=int),
        name="Class"
    )

    y.iloc[:20] = 1

    X.loc[y == 1, "V17"] -= 4

    return X, y


@pytest.fixture
def sample_project(sample_data, tmp_path):

    X, y = sample_data

    raw_dir = tmp_path / "data/raw"

    processed_dir = (
        tmp_path / "data/processed"
    )

    raw_dir.mkdir(parents=True)

    processed_dir.mkdir(parents=True)

    df = X.assign(Class=y)

    file_path = raw_dir / "creditcard.csv"

    df.to_csv(file_path, index=False)

    loaded = pd.read_csv(file_path)

    X_raw = loaded[RAW_FEATURES]

    y_raw = loaded["Class"]

    X_train, X_test, y_train, y_test = (
        split_data(X_raw, y_raw)
    )

    joblib.dump(
        {
            "X_train": create_features(X_train),

            "X_test": create_features(X_test),

            "y_train": y_train,

            "y_test": y_test
        },

        processed_dir / "prepared_data.joblib"
    )

    return tmp_path


def test_model_configurations():

    models = build_models(
        rf_trees=8,
        workers=1
    )

    assert set(models) == set(MODEL_NAMES)

    assert isinstance(
        models["dummy"].named_steps["model"],
        DummyClassifier
    )

    assert isinstance(
        models["logistic_regression"]
        .named_steps["model"],
        LogisticRegression
    )

    assert isinstance(
        models["random_forest"]
        .named_steps["model"],
        RandomForestClassifier
    )

    assert (
        models["random_forest"]
        .named_steps["smote"]
        == "passthrough"
    )

    assert (
        models["random_forest_smote"]
        .named_steps["smote"]
        .sampling_strategy
        == 0.10
    )


def test_stratified_cv(sample_data):

    X, y = sample_data

    cv = make_cv(3)

    for train_idx, val_idx in cv.split(X, y):

        assert set(train_idx).isdisjoint(
            val_idx
        )

        assert y.iloc[val_idx].sum() > 0

        assert abs(
            y.iloc[val_idx].mean()
            - y.mean()
        ) < 0.01


def test_scaler_no_leakage(sample_data):

    X, y = sample_data

    cv = make_cv(3)

    train_idx, val_idx = next(
        cv.split(X, y)
    )

    pipeline = build_pipeline(
        "logistic_regression"
    )

    pipeline.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    scaler = pipeline.named_steps["scaler"]

    assert scaler.n_samples_seen_ == len(
        train_idx
    )

    assert np.allclose(
        scaler.mean_,
        create_features(
            X.iloc[train_idx]
        ).mean()
    )

    assert len(
        pipeline.predict(X.iloc[val_idx])
    ) == len(val_idx)


def test_smote_prediction(
    sample_data,
    monkeypatch
):

    X, y = sample_data

    train_idx, val_idx = next(
        make_cv().split(X, y)
    )

    pipeline = build_pipeline(
        "logistic_regression_smote"
    )

    pipeline.fit(
        X.iloc[train_idx],
        y.iloc[train_idx]
    )

    sampler = pipeline.named_steps["smote"]

    assert sampler.sampling_strategy_[1] > 0

    def forbidden(*args, **kwargs):

        raise AssertionError(
            "SMOTE exécuté pendant predict()."
        )

    monkeypatch.setattr(
        sampler,
        "fit_resample",
        forbidden
    )

    predictions = pipeline.predict(
        X.iloc[val_idx]
    )

    assert len(predictions) == len(val_idx)

    assert pipeline.predict_proba(
        X.iloc[val_idx]
    ).shape == (len(val_idx), 2)


def test_raw_features_required(sample_data):

    X, y = sample_data

    pipeline = build_pipeline(
        "logistic_regression"
    )

    pipeline.fit(X, y)

    with pytest.raises(ValueError):

        pipeline.predict(
            create_features(X)
        )


def test_dummy_metrics(sample_data):

    X, y = sample_data

    results = evaluate_cv(
        "dummy",
        build_pipeline("dummy"),
        X,
        y,
        make_cv(),
        workers=1
    )

    assert results["recall_mean"] == 0

    assert results["f1_mean"] == 0

    assert results["accuracy_mean"] > 0.90

    assert (
        0 <= results["average_precision_mean"]
        <= 1
    )


def test_hyperparameters():

    for key in [
        "logistic_regression",
        "logistic_regression_smote",
        "random_forest",
        "random_forest_smote"
    ]:

        grid = tuning_grid(key)

        assert len(grid) == 3

        assert all(
            len(values) == 1

            for config in grid

            for values in config.values()
        )

        assert all(
            (
                "smote__sampling_strategy"
                in config
            ) == key.endswith("_smote")

            for config in grid
        )


def test_select_best():

    results = pd.DataFrame([
        {
            "model": "dummy",
            "average_precision_mean": 0.99,
            "f1_mean": 0,
            "recall_mean": 0
        },

        {
            "model": "A",
            "average_precision_mean": 0.80,
            "f1_mean": 0.60,
            "recall_mean": 0.70
        },

        {
            "model": "B",
            "average_precision_mean": 0.80,
            "f1_mean": 0.70,
            "recall_mean": 0.70
        }
    ])

    assert rank_results(
        results
    ).iloc[0]["model"] == "dummy"

    assert select_best(results) == "B"


def test_optimization(sample_data):

    X, y = sample_data

    key = "logistic_regression_smote"

    (
        optimized_key,
        optimized,
        summary,
        candidates,
        parameters
    ) = tune_family(
        key,
        build_pipeline(key),
        X,
        y,
        make_cv(),
        workers=1
    )

    assert optimized_key == (
        key + "_optimized"
    )

    assert len(candidates) == 3

    assert summary[
        "average_precision_mean"
    ] == candidates.iloc[0][
        "average_precision_mean"
    ]

    assert optimized.get_params()[
        "model__alpha"
    ] == json.loads(
        parameters["parameters"]
    )["model__alpha"]


def test_reconstruct_training_data(
    sample_project
):

    X_train, y_train = load_training_data(
        sample_project
    )

    assert X_train.shape == (480, 30)

    assert y_train.sum() == 16

    assert X_train.columns.tolist() == (
        RAW_FEATURES
    )


def test_save_model(sample_data, tmp_path):

    X, y = sample_data

    key = "logistic_regression_smote"

    models = {
        key: build_pipeline(key)
    }

    times = fit_and_save(
        models,
        X,
        y,
        key,
        tmp_path,
        workers=1
    )

    model_path = (
        tmp_path / "best_model.joblib"
    )

    assert model_path.exists()

    model = joblib.load(model_path)

    predictions = model.predict(
        X.iloc[:5]
    )

    assert predictions.shape == (5,)

    assert times.iloc[0]["fit_seconds"] >= 0


def test_complete_training(sample_project):

    manifest = run_training(
        sample_project,
        folds=2,
        smote_ratio=0.10,
        rf_trees=8,
        workers=1
    )

    assert manifest["train_size"] == 480

    assert (
        manifest["test_used_for_selection"]
        is False
    )

    metrics_dir = (
        sample_project / "outputs/metrics"
    )

    results = pd.read_csv(
        metrics_dir / "cv_results.csv"
    )

    assert len(results) == 7

    tuning = pd.read_csv(
        metrics_dir / "tuning_results.csv"
    )

    assert len(tuning) == 6

    assert (
        sample_project
        / "models/best_model.joblib"
    ).exists()

    assert (
        sample_project
        / "outputs/figures/training_comparison.png"
    ).exists()
