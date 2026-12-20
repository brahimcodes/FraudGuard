"""
FraudGuard - Entraînement et optimisation des modèles.
"""

from pathlib import Path
from time import perf_counter
import json
import shutil

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from threadpoolctl import threadpool_limits

from src.feature_engineering import (
    RAW_FEATURES,
    create_features,
    FraudFeatureEngineer
)

from src.preprocessing import (
    load_data,
    validate_data,
    clean_data,
    split_data
)


RANDOM_STATE = 42


# Métriques d'évaluation
SCORING = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "average_precision": "average_precision",

    "roc_auc": "roc_auc"
}


MODEL_NAMES = {
    "dummy": "DummyClassifier",

    "logistic_regression":
        "Logistic Regression",

    "logistic_regression_smote":
        "Logistic Regression + SMOTE",

    "random_forest":
        "Random Forest",

    "random_forest_smote":
        "Random Forest + SMOTE"
}


def load_training_data(root):
    """
    Reconstruit le Train brut de la phase 03.
    Ne retourne pas les données de Test.
    """

    root = Path(root)

    df = load_data(
        root / "data/raw/creditcard.csv"
    )

    validate_data(df)

    df_clean = clean_data(df)

    X = df_clean[RAW_FEATURES]

    y = df_clean["Class"].astype(int)

    X_train, _, y_train, _ = split_data(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    # Vérifier la cohérence avec la phase 03
    saved_path = (
        root
        / "data/processed/prepared_data.joblib"
    )

    prepared_data = joblib.load(saved_path)

    pd.testing.assert_frame_equal(
        create_features(X_train),
        prepared_data["X_train"]
    )

    pd.testing.assert_series_equal(
        y_train,
        prepared_data["y_train"]
    )

    return X_train, y_train


def make_cv(folds=3):
    """Crée une validation croisée stratifiée."""

    return StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )


def build_pipeline(
    key,
    smote_ratio=0.10,
    rf_trees=60,
    workers=2
):
    """Construit un pipeline Machine Learning."""

    if key not in MODEL_NAMES:
        raise ValueError(
            f"Modèle inconnu : {key}"
        )

    if not 0 < smote_ratio <= 1:
        raise ValueError(
            "Ratio SMOTE invalide."
        )

    if key == "dummy":

        model = DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_STATE
        )

    elif key.startswith("logistic_regression"):

        model = LogisticRegression(
        alpha=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    else:

        model = RandomForestClassifier(
            n_estimators=rf_trees,
            max_depth=16,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=workers,
            random_state=RANDOM_STATE
        )

    if key.endswith("_smote"):

        sampler = SMOTE(
            sampling_strategy=smote_ratio,
            random_state=RANDOM_STATE,
            k_neighbors=5
        )

    else:

        sampler = "passthrough"

    scaler = (
        "passthrough"
        if key == "dummy"
        else StandardScaler()
    )

    return Pipeline([
        ("features", FraudFeatureEngineer()),
        ("scaler", scaler),
        ("smote", sampler),
        ("model", model)
    ])


def build_models(
    smote_ratio=0.10,
    rf_trees=60,
    workers=2
):
    """Construit les cinq configurations."""

    return {
        key: build_pipeline(
            key,
            smote_ratio,
            rf_trees,
            workers
        )

        for key in MODEL_NAMES
    }


def evaluate_cv(
    key,
    pipeline,
    X_train,
    y_train,
    cv,
    workers=2
):
    """Évalue un modèle par validation croisée."""

    print(f"Validation croisée : {key}")

    start = perf_counter()

    with threadpool_limits(limits=workers):

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=1,
            error_score="raise",
            return_train_score=False
        )

    results = {
        "model": key,
        "phase": "baseline",

        "cv_seconds":
            perf_counter() - start,

        "mean_fit_seconds":
            float(scores["fit_time"].mean())
    }

    for metric in SCORING:

        values = scores[f"test_{metric}"]

        results[f"{metric}_mean"] = float(
            values.mean()
        )

        results[f"{metric}_std"] = float(
            values.std()
        )

    return results


def rank_results(results):
    """Classe les modèles selon leurs performances."""

    return results.sort_values(
        by=[
            "average_precision_mean",
            "f1_mean",
            "recall_mean",
            "model"
        ],

        ascending=[
            False,
            False,
            False,
            True
        ],

        kind="stable"

    ).reset_index(drop=True)


def tuning_grid(
    key,
    rf_trees=60,
    smote_ratio=0.10
):
    """Définit trois configurations à tester."""

    if key not in MODEL_NAMES or key == "dummy":
        raise ValueError("Modèle invalide.")

    if key.startswith("logistic_regression"):

       configs = [
        {"model__alpha": [1.0]},
        {"model__alpha": [10.0]},
        {"model__alpha": [0.1]}
    ]

    else:

        configs = [
            {
                "model__n_estimators": [rf_trees],
                "model__max_depth": [16],
                "model__min_samples_leaf": [2]
            },

            {
                "model__n_estimators":
                    [max(20, rf_trees - 20)],

                "model__max_depth": [12],
                "model__min_samples_leaf": [4]
            },

            {
                "model__n_estimators":
                    [rf_trees + 20],

                "model__max_depth": [22],
                "model__min_samples_leaf": [1]
            }
        ]

    if key.endswith("_smote"):

        ratios = [
            smote_ratio,
            max(0.01, smote_ratio / 2),
            min(1.0, smote_ratio * 2)
        ]

        for config, ratio in zip(configs, ratios):

            config["smote__sampling_strategy"] = [
                ratio
            ]

    return configs


def tune_family(
    key,
    pipeline,
    X_train,
    y_train,
    cv,
    rf_trees=60,
    smote_ratio=0.10,
    workers=2
):
    """Optimise une famille de modèles."""

    print(f"Optimisation : {key}")

    search = GridSearchCV(
        estimator=pipeline,

        param_grid=tuning_grid(
            key,
            rf_trees,
            smote_ratio
        ),

        scoring=SCORING,

        cv=cv,

        refit=False,

        n_jobs=1,

        error_score="raise",

        return_train_score=False,

        verbose=1
    )

    start = perf_counter()

    with threadpool_limits(limits=workers):

        search.fit(X_train, y_train)

    duration = perf_counter() - start

    all_rows = []

    for i, params in enumerate(
        search.cv_results_["params"]
    ):

        row = {
            "model": f"{key}_candidate_{i + 1}",

            "base_model": key,

            "parameters": json.dumps(params),

            "phase": "tuning_candidate",

            "candidate_index": i,

            "mean_fit_seconds": float(
                search.cv_results_[
                    "mean_fit_time"
                ][i]
            )
        }

        for metric in SCORING:

            row[f"{metric}_mean"] = float(
                search.cv_results_[
                    f"mean_test_{metric}"
                ][i]
            )

            row[f"{metric}_std"] = float(
                search.cv_results_[
                    f"std_test_{metric}"
                ][i]
            )

        all_rows.append(row)

    candidates = rank_results(
        pd.DataFrame(all_rows)
    )

    best_index = int(
        candidates.iloc[0]["candidate_index"]
    )

    best_params = search.cv_results_[
        "params"
    ][best_index]

    optimized = clone(pipeline).set_params(
        **best_params
    )

    optimized_key = f"{key}_optimized"

    summary = candidates.iloc[0].to_dict()

    summary.update({
        "model": optimized_key,
        "phase": "optimized",
        "cv_seconds": duration
    })

    parameters = {
        "model": optimized_key,
        "base_model": key,
        "parameters": json.dumps(best_params)
    }

    return (
        optimized_key,
        optimized,
        summary,
        candidates,
        parameters
    )


def select_best(results):
    """Sélectionne le meilleur modèle hors Dummy."""

    eligible = results[
        results["model"] != "dummy"
    ]

    if eligible.empty:
        raise ValueError(
            "Aucun modèle disponible."
        )

    ranked = rank_results(eligible)

    return ranked.iloc[0]["model"]


def fit_and_save(
    models,
    X_train,
    y_train,
    best_key,
    model_dir,
    workers=2
):
    """Entraîne et sauvegarde les pipelines."""

    model_dir = Path(model_dir)

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    training_times = []

    for key, pipeline in models.items():

        print(f"Entraînement final : {key}")

        start = perf_counter()

        fitted = clone(pipeline)

        with threadpool_limits(limits=workers):

            fitted.fit(X_train, y_train)

        duration = perf_counter() - start

        path = model_dir / f"{key}.joblib"

        # Vérification minimale des prédictions
        probe = X_train.iloc[:5]

        predictions = fitted.predict(probe)

        probabilities = fitted.predict_proba(
            probe
        )

        assert len(predictions) == len(probe)

        assert probabilities.shape == (
            len(probe), 2
        )

        assert np.isfinite(probabilities).all()

        joblib.dump(
            fitted,
            path,
            compress=3
        )

        training_times.append({
            "model": key,
            "fit_seconds": duration,
            "file": path.name,
            "size_bytes": path.stat().st_size
        })

    shutil.copyfile(
        model_dir / f"{best_key}.joblib",
        model_dir / "best_model.joblib"
    )

    return pd.DataFrame(training_times)


def export_results(
    root,
    results,
    tuning_candidates,
    parameters,
    times,
    best_key,
    folds,
    smote_ratio,
    rf_trees,
    train_size
):
    """Exporte les résultats et graphiques."""

    import matplotlib.pyplot as plt

    root = Path(root)

    metrics_dir = root / "outputs/metrics"

    figures_dir = root / "outputs/figures"

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results = rank_results(results)

    results.to_csv(
        metrics_dir / "cv_results.csv",
        index=False
    )

    tuning_candidates.to_csv(
        metrics_dir / "tuning_results.csv",
        index=False
    )

    parameters.to_csv(
        metrics_dir / "best_parameters.csv",
        index=False
    )

    times.to_csv(
        metrics_dir / "training_times.csv",
        index=False
    )

    results.merge(
        times,
        on="model",
        how="left"
    ).to_csv(
        metrics_dir / "training_summary.csv",
        index=False
    )

    best_row = results.loc[
        results["model"] == best_key
    ].iloc[0]

    manifest = {
        "best_model": best_key,

        "selection_metric":
            "average_precision",

        "cv_average_precision": float(
            best_row["average_precision_mean"]
        ),

        "cv_f1": float(
            best_row["f1_mean"]
        ),

        "train_size": int(train_size),

        "folds": int(folds),

        "baseline_smote_ratio":
            float(smote_ratio),

        "baseline_rf_trees":
            int(rf_trees),

        "random_state": RANDOM_STATE,

        "test_used_for_selection": False,

        "raw_features": list(RAW_FEATURES),

        "model_file": "best_model.joblib"
    }

    with open(
        metrics_dir / "training_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False
        )

    columns = [
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "average_precision_mean"
    ]

    plot_data = results.set_index(
        "model"
    )[columns].rename(columns={
        "precision_mean": "Precision",
        "recall_mean": "Recall",
        "f1_mean": "F1-score",
        "average_precision_mean":
            "Average Precision"
    })

    ax = plot_data.plot(
        kind="barh",
        figsize=(12, 7)
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 1)

    ax.set_title(
        "FraudGuard - Comparaison des modèles"
    )

    ax.set_xlabel(
        "Score moyen en validation croisée"
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        figures_dir / "training_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(ax.figure)

    return manifest


def run_training(
    root,
    folds=3,
    smote_ratio=0.10,
    rf_trees=60,
    workers=2
):
    """Exécute automatiquement toute la phase 04."""

    X_train, y_train = load_training_data(root)

    models = build_models(
        smote_ratio,
        rf_trees,
        workers
    )

    cv = make_cv(folds)

    baseline = pd.DataFrame([
        evaluate_cv(
            key,
            model,
            X_train,
            y_train,
            cv,
            workers
        )

        for key, model in models.items()
    ])

    rows = [baseline]

    candidates_tables = []

    parameter_rows = []

    for family in [
        "logistic_regression",
        "random_forest"
    ]:

        family_results = baseline[
            baseline["model"].str.startswith(
                family
            )
        ]

        key = rank_results(
            family_results
        ).iloc[0]["model"]

        (
            optimized_key,
            optimized,
            summary,
            candidates,
            parameters
        ) = tune_family(
            key,
            models[key],
            X_train,
            y_train,
            cv,
            rf_trees,
            smote_ratio,
            workers
        )

        models[optimized_key] = optimized

        rows.append(
            pd.DataFrame([summary])
        )

        candidates_tables.append(candidates)

        parameter_rows.append(parameters)

    results = rank_results(
        pd.concat(rows, ignore_index=True)
    )

    best_key = select_best(results)

    times = fit_and_save(
        models,
        X_train,
        y_train,
        best_key,
        Path(root) / "models",
        workers
    )

    return export_results(
        root,
        results,
        pd.concat(
            candidates_tables,
            ignore_index=True
        ),
        pd.DataFrame(parameter_rows),
        times,
        best_key,
        folds,
        smote_ratio,
        rf_trees,
        len(X_train)
    )


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]

    manifest = run_training(ROOT)

    print(json.dumps(manifest, indent=2))
