
"""
Tests unitaires du projet FraudGuard.
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    load_data,
    validate_data,
    clean_data,
    split_features_target,
    split_data,
    scale_data,
    balance_data,
    prepare_data,
    save_prepared_data
)

from src.feature_engineering import (
    create_features,
    FraudFeatureEngineer,
    RAW_FEATURES,
    FINAL_FEATURES
)

import joblib

@pytest.fixture
def sample_data():
    """Génère un petit dataset de test."""

    rng = np.random.default_rng(42)

    data = {
        "Time": np.arange(100) * 60.0
    }

    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=100)

    data["Amount"] = rng.uniform(0, 500, size=100)

    data["Class"] = [0] * 80 + [1] * 20

    return pd.DataFrame(data)

def test_load_data(sample_data, tmp_path):

    path = tmp_path / "test_data.csv"

    sample_data.to_csv(path, index=False)

    loaded = load_data(path)

    assert loaded.shape == (100, 31)

def test_validate_data(sample_data):

    assert validate_data(sample_data) is True

def test_missing_values(sample_data):

    sample_data.loc[0, "Amount"] = np.nan

    with pytest.raises(ValueError):
        validate_data(sample_data)

def test_invalid_class(sample_data):

    sample_data.loc[0, "Class"] = 2

    with pytest.raises(ValueError):
        validate_data(sample_data)

def test_remove_duplicates(sample_data):

    duplicated = pd.concat(
        [sample_data, sample_data.iloc[[0]]],
        ignore_index=True
    )

    cleaned = clean_data(duplicated)

    assert len(cleaned) == 100
    assert cleaned.duplicated().sum() == 0

def test_feature_engineering(sample_data):

    X = sample_data[RAW_FEATURES]

    transformed = create_features(X)

    assert transformed.shape == (100, 30)

    assert transformed.columns.tolist() == FINAL_FEATURES

    assert np.allclose(
        transformed["Amount_log"],
        np.log1p(X["Amount"])
    )

    assert np.allclose(
        transformed["Elapsed_Hour"],
        X["Time"] / 3600
    )

def test_feature_engineering_no_mutation(sample_data):

    X = sample_data[RAW_FEATURES].copy()

    original = X.copy(deep=True)

    create_features(X)

    pd.testing.assert_frame_equal(X, original)

def test_negative_amount(sample_data):

    X = sample_data[RAW_FEATURES].copy()

    X.loc[0, "Amount"] = -100

    with pytest.raises(ValueError):
        create_features(X)

def test_transformer(sample_data):

    X = sample_data[RAW_FEATURES]

    transformer = FraudFeatureEngineer()

    transformed = transformer.fit_transform(X)

    assert transformed.shape == (100, 30)

def test_split_features_target(sample_data):

    X, y = split_features_target(sample_data)

    assert X.shape == (100, 30)
    assert y.shape == (100,)
    assert "Class" not in X.columns

def test_train_test_split(sample_data):

    X, y = split_features_target(sample_data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 80
    assert len(X_test) == 20

    assert y_train.sum() == 16
    assert y_test.sum() == 4

    assert set(X_train.index).isdisjoint(X_test.index)

def test_standardization(sample_data):

    X, y = split_features_target(sample_data)

    X_train, X_test, _, _ = split_data(X, y)

    train_scaled, test_scaled, scaler = scale_data(
        X_train, X_test
    )

    assert np.allclose(
        train_scaled.mean(), 0, atol=1e-8
    )

    assert np.allclose(
        train_scaled.std(ddof=0), 1, atol=1e-8
    )

    assert len(test_scaled) == len(X_test)

    assert scaler.n_samples_seen_ == len(X_train)

def test_scaler_no_test_leakage(sample_data):

    X, y = split_features_target(sample_data)

    X_train, X_test, _, _ = split_data(X, y)

    # Modification volontaire du Test
    X_test_modified = X_test + 100000

    _, _, scaler = scale_data(
        X_train, X_test_modified
    )

    assert np.allclose(
        scaler.mean_,
        X_train.mean().to_numpy()
    )

def test_smote(sample_data):

    X, y = split_features_target(sample_data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train_scaled, _, _ = scale_data(
        X_train, X_test
    )

    X_resampled, y_resampled = balance_data(
        X_train_scaled,
        y_train
    )

    counts = y_resampled.value_counts()

    assert counts[0] == counts[1]

    assert len(X_resampled) == 128

    assert len(X_test) == 20
    assert len(y_test) == 20

def test_complete_preprocessing(sample_data, tmp_path):

    path = tmp_path / "dataset.csv"

    sample_data.to_csv(path, index=False)

    X_train, X_test, y_train, y_test = prepare_data(path)

    assert X_train.shape == (80, 30)
    assert X_test.shape == (20, 30)

    assert "Amount_log" in X_train.columns
    assert "Elapsed_Hour" in X_train.columns

    assert "Class" not in X_train.columns

def test_save_prepared_data(sample_data, tmp_path):

    X, y = split_features_target(sample_data)

    X = create_features(X)

    X_train, X_test, y_train, y_test = split_data(X, y)

    path = tmp_path / "prepared.joblib"

    save_prepared_data(
        X_train,
        X_test,
        y_train,
        y_test,
        path
    )

    assert path.exists()

    loaded = joblib.load(path)

    pd.testing.assert_frame_equal(
        loaded["X_train"],
        X_train
    )

    pd.testing.assert_series_equal(
        loaded["y_test"],
        y_test
    )