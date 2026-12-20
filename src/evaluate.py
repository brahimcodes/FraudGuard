"""
FraudGuard - Évaluation finale des modèles Machine Learning.

Ce module utilise exclusivement les modèles déjà entraînés.
Aucun réentraînement n'est effectué sur le Test.
"""

from pathlib import Path
import json
import hashlib
import re

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

from src.preprocessing import (
    load_data,
    validate_data,
    clean_data,
    split_data
)

from src.feature_engineering import (
    RAW_FEATURES,
    create_features
)


RANDOM_STATE = 42

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "average_precision",
    "roc_auc"
]


def load_test_data(root):
    """
    Reconstruit les données Test brutes de la phase 03.

    Vérifie leur cohérence avec prepared_data.joblib.
    """

    root = Path(root)

    df = load_data(
        root / "data/raw/creditcard.csv"
    )

    validate_data(df)

    df_clean = clean_data(df)

    X = df_clean[RAW_FEATURES]

    y = df_clean["Class"].astype(int)

    _, X_test, _, y_test = split_data(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    prepared = joblib.load(
        root
        / "data/processed/prepared_data.joblib"
    )

    pd.testing.assert_frame_equal(
        create_features(X_test),
        prepared["X_test"]
    )

    pd.testing.assert_series_equal(
        y_test,
        prepared["y_test"]
    )

    assert set(X_test.index).isdisjoint(
        prepared["X_train"].index
    )

    return X_test, y_test


def load_training_context(root):
    """Charge les résultats de la phase 04."""

    root = Path(root)

    metrics_dir = root / "outputs/metrics"

    with open(
        metrics_dir / "training_manifest.json",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    cv_results = pd.read_csv(
        metrics_dir / "cv_results.csv"
    )

    best_key = manifest["best_model"]

    if cv_results["model"].duplicated().any():

        raise ValueError(
            "Modèles dupliqués dans cv_results.csv."
        )

    if best_key not in cv_results["model"].values:

        raise ValueError(
            "Meilleur modèle introuvable."
        )

    if manifest.get(
        "test_used_for_selection"
    ) is not False:

        raise ValueError(
            "Le Test doit rester indépendant."
        )

    return manifest, cv_results


def file_hash(path):
    """Calcule l'empreinte SHA-256 d'un fichier."""

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_trained_models(
    root,
    manifest,
    cv_results
):
    """
    Charge les configurations évaluées en phase 04.
    Ne sélectionne pas de nouveau modèle.
    """

    root = Path(root)

    model_dir = root / "models"

    best_key = manifest["best_model"]

    models = {}

    # Vérifier que best_model.joblib correspond
    # toujours au modèle sélectionné en phase 04.

    selected_path = (
        model_dir / f"{best_key}.joblib"
    )

    best_path = (
        model_dir / "best_model.joblib"
    )

    if file_hash(selected_path) != file_hash(
        best_path
    ):

        raise ValueError(
            "best_model.joblib ne correspond pas "
            "au modèle sélectionné en phase 04."
        )

    for key in cv_results["model"]:

        if not re.fullmatch(
            r"[a-zA-Z0-9_]+",
            key
        ):

            raise ValueError(
                f"Nom de modèle invalide : {key}"
            )

        if key == best_key:

            path = best_path

        else:

            path = (
                model_dir / f"{key}.joblib"
            )

        if not path.exists():

            raise FileNotFoundError(
                f"Modèle introuvable : {path}"
            )

        models[key] = joblib.load(path)

        print(f"Modèle chargé : {key}")

    return models


def evaluate_model(
    name,
    model,
    X_test,
    y_test
):
    """
    Évalue un modèle déjà entraîné.

    Utilise son seuil de classification par défaut.
    """

    print(f"Évaluation : {name}")

    y_true = np.asarray(y_test)

    y_pred = np.asarray(
        model.predict(X_test)
    )

    classes = list(model.classes_)

    if set(classes) != {0, 1}:

        raise ValueError(
            "Classes du modèle invalides."
        )

    fraud_index = classes.index(1)

    y_scores = model.predict_proba(
        X_test
    )[:, fraud_index]

    if len(y_pred) != len(y_true):

        raise ValueError(
            "Nombre de prédictions incorrect."
        )

    if len(y_scores) != len(y_true):

        raise ValueError(
            "Nombre de scores incorrect."
        )

    if not np.isfinite(y_scores).all():

        raise ValueError(
            "Scores numériques invalides."
        )

    if not np.isin(y_pred, [0, 1]).all():

        raise ValueError(
            "Prédictions invalides."
        )

    if set(np.unique(y_true)) != {0, 1}:

        raise ValueError(
            "Le Test doit contenir les deux classes."
        )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results = {
        "model": name,

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "average_precision":
            average_precision_score(
                y_true, y_scores
            ),

        "roc_auc": roc_auc_score(
            y_true, y_scores
        ),

        "specificity": tn / (tn + fp),

        "false_positive_rate":
            fp / (tn + fp),

        "false_negative_rate":
            fn / (fn + tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp),

        "test_size": len(y_true),

        "fraud_count": int(y_true.sum()),

        "alerts_count": int(tp + fp)
    }

    report = classification_report(
        y_true,
        y_pred,

        labels=[0, 1],

        target_names=[
            "Normale",
            "Fraude"
        ],

        output_dict=True,

        zero_division=0
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_true,
        y_scores
    )

    precision, recall, pr_thresholds = (
        precision_recall_curve(
            y_true,
            y_scores
        )
    )

    curves = {
        "fpr": fpr,
        "tpr": tpr,
        "precision": precision,
        "recall": recall
    }

    return results, report, curves


def evaluate_all_models(
    models,
    X_test,
    y_test,
    best_key
):
    """Évalue les modèles sans apprentissage."""

    if best_key not in models:

        raise ValueError(
            "Modèle sélectionné absent."
        )

    rows = []

    reports = []

    all_curves = {}

    for name, model in models.items():

        result, report, curves = (
            evaluate_model(
                name,
                model,
                X_test,
                y_test
            )
        )

        result["is_selected"] = (
            name == best_key
        )

        rows.append(result)

        all_curves[name] = curves

        for label in [
            "Normale",
            "Fraude",
            "macro avg",
            "weighted avg"
        ]:

            reports.append({
                "model": name,
                "class": label,
                **report[label]
            })

    return (
        pd.DataFrame(rows),
        pd.DataFrame(reports),
        all_curves
    )


def compare_cv_test(
    cv_results,
    test_results
):
    """Compare les résultats CV et Test."""

    cv_columns = [
        f"{metric}_mean"
        for metric in METRICS
    ]

    cv = cv_results[
        ["model"] + cv_columns
    ].copy()

    cv = cv.rename(columns={
        f"{metric}_mean": f"cv_{metric}"

        for metric in METRICS
    })

    test = test_results[
        ["model", "is_selected"] + METRICS
    ].copy()

    test = test.rename(columns={
        metric: f"test_{metric}"

        for metric in METRICS
    })

    comparison = cv.merge(
        test,
        on="model",
        how="inner",
        validate="one_to_one"
    )

    for metric in METRICS:

        comparison[f"delta_{metric}"] = (
            comparison[f"test_{metric}"]
            - comparison[f"cv_{metric}"]
        )

    return comparison


def plot_confusion_matrices(
    results,
    output_path
):
    """
    Trace les matrices de confusion.

    Les couleurs représentent les proportions
    calculées séparément pour chaque classe réelle.
    Les nombres affichés restent les effectifs réels.
    """

    n_models = len(results)

    n_cols = min(4, n_models)

    n_rows = int(
        np.ceil(n_models / n_cols)
    )

    fig, axes = plt.subplots(
        n_rows,
        n_cols,

        figsize=(
            4.5 * n_cols,
            4.5 * n_rows
        ),

        squeeze=False
    )

    axes = axes.flatten()

    for ax, (_, row) in zip(
        axes,
        results.iterrows()
    ):

        cm = np.array([
            [row["tn"], row["fp"]],
            [row["fn"], row["tp"]]
        ], dtype=int)

        normalized = (
            cm
            / cm.sum(axis=1, keepdims=True)
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(2):

            for j in range(2):

                color = (
                    "white"
                    if normalized[i, j] > 0.5
                    else "black"
                )

                ax.text(
                    j,
                    i,

                    f"{cm[i, j]:,}\n"
                    f"{normalized[i, j]:.1%}",

                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12
                )

        ax.set_xticks(
            [0, 1],
            labels=["Normale", "Fraude"]
        )

        ax.set_yticks(
            [0, 1],
            labels=["Normale", "Fraude"]
        )

        ax.set_xlabel("Classe prédite")

        ax.set_ylabel("Classe réelle")

        title = row["model"].replace(
            "_", " "
        )

        ax.set_title(title, fontsize=10)

    for ax in axes[n_models:]:

        ax.axis("off")

    fig.suptitle(
        "FraudGuard - Matrices de confusion",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_roc_curves(
    results,
    curves,
    output_path,
    best_key
):
    """Génère les courbes ROC."""

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    for _, row in results.iterrows():

        name = row["model"]

        curve = curves[name]

        ax.plot(
            curve["fpr"],
            curve["tpr"],

            label=(
                f"{name} "
                f"(AUC={row['roc_auc']:.4f})"
            ),

            linewidth=3
            if name == best_key
            else 1.5
        )

    ax.plot(
        [0, 1],
        [0, 1],

        linestyle="--",

        color="gray",

        label="Référence aléatoire"
    )

    ax.set_title(
        "FraudGuard - Courbes ROC sur Test"
    )

    ax.set_xlabel("Taux de faux positifs")

    ax.set_ylabel("Taux de vrais positifs")

    ax.legend(loc="lower right")

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_pr_curves(
    results,
    curves,
    output_path,
    best_key
):
    """Génère les courbes Precision-Recall."""

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    for _, row in results.iterrows():

        name = row["model"]

        curve = curves[name]

        ax.plot(
            curve["recall"],
            curve["precision"],

            label=(
                f"{name} "
                f"(AP={row['average_precision']:.4f})"
            ),

            linewidth=3
            if name == best_key
            else 1.5
        )

    prevalence = (
        results.iloc[0]["fraud_count"]
        / results.iloc[0]["test_size"]
    )

    ax.axhline(
        prevalence,

        linestyle="--",

        color="gray",

        label="Prévalence de la fraude"
    )

    ax.set_title(
        "FraudGuard - Courbes Precision-Recall"
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1.01)

    ax.set_ylim(0, 1.01)

    ax.legend(loc="lower left")

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_test_comparison(
    results,
    output_path
):
    """Génère la comparaison des métriques Test."""

    data = results.set_index("model")[
        [
            "precision",
            "recall",
            "f1",
            "average_precision"
        ]
    ]

    ax = data.plot(
        kind="barh",
        figsize=(13, 8)
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 1)

    ax.set_xlabel("Score sur Test")

    ax.set_title(
        "FraudGuard - Comparaison sur Test"
    )

    ax.legend([
        "Precision",
        "Recall",
        "F1-score",
        "Average Precision"
    ])

    ax.figure.tight_layout()

    ax.figure.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(ax.figure)


def export_evaluation(
    root,
    results,
    reports,
    curves,
    comparison,
    best_key
):
    """Exporte les résultats et figures."""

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

    results.to_csv(
        metrics_dir / "test_results.csv",
        index=False
    )

    reports.to_csv(
        metrics_dir / "classification_reports.csv",
        index=False
    )

    results[
        ["model", "tn", "fp", "fn", "tp"]
    ].to_csv(
        metrics_dir / "confusion_matrices.csv",
        index=False
    )

    comparison.to_csv(
        metrics_dir / "cv_test_comparison.csv",
        index=False
    )

    selected = results.loc[
        results["model"] == best_key
    ]

    selected.to_csv(
        metrics_dir / "best_model_test_results.csv",
        index=False
    )

    plot_confusion_matrices(
        results,
        figures_dir / "test_confusion_matrices.png"
    )

    plot_confusion_matrices(
        selected,
        figures_dir / "best_model_confusion_matrix.png"
    )

    plot_roc_curves(
        results,
        curves,
        figures_dir / "test_roc_curves.png",
        best_key
    )

    plot_pr_curves(
        results,
        curves,
        figures_dir / "test_precision_recall_curves.png",
        best_key
    )

    plot_test_comparison(
        results,
        figures_dir / "test_model_comparison.png"
    )

    manifest = {
        "selected_model": best_key,

        "selection_source":
            "Phase 04 - Cross-validation",

        "test_size": int(
            selected.iloc[0]["test_size"]
        ),

        "fraud_count": int(
            selected.iloc[0]["fraud_count"]
        ),

        "models_evaluated": len(results),

        "retrained_on_test": False,

        "optimized_on_test": False,

        "threshold_optimized_on_test": False,

        "best_model_sha256": file_hash(
            root / "models/best_model.joblib"
        )
    }

    with open(
        metrics_dir / "evaluation_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False
        )

    return manifest


def run_evaluation(root):
    """Automatise toute la phase 05."""

    X_test, y_test = load_test_data(root)

    manifest, cv_results = (
        load_training_context(root)
    )

    best_key = manifest["best_model"]

    models = load_trained_models(
        root,
        manifest,
        cv_results
    )

    results, reports, curves = (
        evaluate_all_models(
            models,
            X_test,
            y_test,
            best_key
        )
    )

    comparison = compare_cv_test(
        cv_results,
        results
    )

    export_evaluation(
        root,
        results,
        reports,
        curves,
        comparison,
        best_key
    )

    return results


if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]

    results = run_evaluation(ROOT)

    print(results.to_string(index=False))
