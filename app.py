"""FraudGuard — application de démonstration Streamlit."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.feature_engineering import RAW_FEATURES
from src.predict import MAX_BYTES, load_model, predict_transactions, read_transactions_csv

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/best_model.joblib"
METRICS = ROOT / "outputs/metrics"
FIGURES = ROOT / "outputs/figures"
DEMO_PATH = ROOT / "data/processed/demo_transactions.csv"
SELECTED = "random_forest_smote_optimized"

NAMES = {
    "dummy": "DummyClassifier",
    "logistic_regression": "Logistic Regression",
    "logistic_regression_smote": "Logistic Regression + SMOTE",
    "logistic_regression_smote_optimized": "Logistic Regression + SMOTE optimisée",
    "random_forest": "Random Forest",
    "random_forest_smote": "Random Forest + SMOTE",
    SELECTED: "Random Forest + SMOTE optimisé",
}

st.set_page_config(page_title="FraudGuard", page_icon="🛡️", layout="wide")


@st.cache_resource
def cached_model(path, stamp):
    # Le changement de date ou de taille du fichier invalide le cache.
    return load_model(path)


def model_stamp():
    stat = MODEL_PATH.stat()
    return (stat.st_mtime_ns, stat.st_size)


def read_metrics():
    path = METRICS / "test_results.csv"
    try:
        metrics = pd.read_csv(path)
        fields = ["model", "accuracy", "precision", "recall", "f1",
                  "average_precision", "roc_auc", "tn", "fp", "fn", "tp"]
        if not set(fields).issubset(metrics.columns):
            raise ValueError("Colonnes de métriques manquantes.")
        metrics[fields[1:]] = metrics[fields[1:]].apply(pd.to_numeric, errors="raise")
        if metrics[fields[1:]].isna().any().any():
            raise ValueError("Métriques manquantes.")
        selected = metrics.loc[metrics["model"] == SELECTED]
        if len(selected) != 1:
            raise ValueError("Modèle sélectionné introuvable ou dupliqué.")
        return metrics, selected.iloc[0]
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"Résultats d'évaluation indisponibles : {exc}")
        return None, None


def show_figure(filename, caption):
    path = FIGURES / filename
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure non disponible : {filename}")


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def home():
    st.title("FraudGuard")
    st.subheader("Détection de fraudes sur les transactions bancaires")
    st.write("Analysez un fichier de transactions anonymisées avec le modèle "
             "Random Forest optimisé, entraîné et évalué lors des phases précédentes.")
    st.markdown("#### Jeu de données d'origine")
    a, b, c, d = st.columns(4)
    a.metric("Transactions", "284 807")
    b.metric("Transactions réelles frauduleuses", "492")
    c.metric("Taux de fraude", "0,173 %")
    d.metric("Variables explicatives", "30")
    st.divider()
    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Analyser des transactions")
        st.write("1. Importer un CSV avec les variables brutes.\n"
                 "2. Valider les données et lancer la prédiction.\n"
                 "3. Consulter les alertes et exporter les résultats.")
        st.caption("Le modèle utilise V1 à V28, Time et Amount du dataset original. "
                   "Il ne prend pas en charge les données bancaires ordinaires non transformées.")
    with right:
        st.markdown("### Modèle sélectionné")
        st.write("Random Forest avec SMOTE et optimisation des hyperparamètres.")
        st.write("Sélection par Average Precision en validation croisée, sur le Train.")
        if MODEL_PATH.is_file():
            st.success("Fichier du modèle disponible.")
        else:
            st.error("Le fichier models/best_model.joblib est absent.")
        _, m = read_metrics()
        if m is not None:
            st.metric("Average Precision sur le Test historique", f"{m['average_precision']:.2%}")
    st.info("Prototype académique : une alerte indique une transaction suspecte, "
            "et non une fraude confirmée. Le score n'est pas une probabilité calibrée.")


def detection():
    st.title("Détection de fraude")
    st.write("Importez un fichier UTF-8 séparé par des virgules. "
             "Les 30 variables brutes sont obligatoires ; Class est facultative.")
    with st.expander("Format attendu"):
        st.code(",".join(RAW_FEATURES), language="text")
        st.write("Ne fournissez pas Amount_log ni Elapsed_Hour : le pipeline les calcule.")
        st.download_button("Télécharger l'en-tête CSV",
                           csv_bytes(pd.DataFrame(columns=RAW_FEATURES)),
                           file_name="fraudguard_template.csv", mime="text/csv")
    if DEMO_PATH.is_file():
        st.download_button("Télécharger le CSV de démonstration", DEMO_PATH.read_bytes(),
                           file_name="demo_transactions.csv", mime="text/csv")
        st.caption("Échantillon du Test enrichi en fraudes pour la démonstration ; non représentatif.")
    uploaded = st.file_uploader("Fichier de transactions", type=["csv"], key="fg_upload")
    if uploaded is None:
        if st.session_state.get("fg_batch"):
            st.info("Les résultats de la dernière analyse restent disponibles dans Résultats.")
        return

    if uploaded.size > MAX_BYTES:
        st.session_state.pop("fg_batch", None)
        st.error("Fichier trop volumineux : maximum 50 Mio.")
        return
    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    old = st.session_state.get("fg_batch")
    if old and old["digest"] != digest:
        st.session_state.pop("fg_batch", None)
    try:
        # Évite de parser à nouveau le même fichier à chaque interaction.
        cached = st.session_state.get("fg_input")
        if cached is None or cached["digest"] != digest:
            frame = read_transactions_csv(content)
            st.session_state["fg_input"] = {"digest": digest, "frame": frame}
        else:
            frame = cached["frame"]
    except Exception as exc:
        st.session_state.pop("fg_batch", None)
        st.error(f"Fichier refusé : {exc}")
        return

    st.success(f"Fichier valide : {len(frame):,} transactions.")
    st.dataframe(frame.head(10), hide_index=True, width="stretch")
    if st.button("Lancer la détection", type="primary"):
        st.session_state.pop("fg_batch", None)
        try:
            stamp = model_stamp()
            with st.spinner("Analyse des transactions en cours..."):
                model = cached_model(str(MODEL_PATH), stamp)
                result = predict_transactions(model, frame)
                if stamp != model_stamp():
                    raise RuntimeError("Le modèle a changé pendant l'analyse ; relancez-la.")
            st.session_state["fg_batch"] = {
                "digest": digest, "filename": uploaded.name,
                "stamp": stamp, "result": result,
            }
            st.success("Analyse terminée. Ouvrez la page Résultats dans le menu.")
        except Exception as exc:
            st.error(f"Impossible d'effectuer la prédiction : {exc}")


def results():
    st.title("Résultats des prédictions")
    batch = st.session_state.get("fg_batch")
    if not batch:
        st.info("Importez et analysez d'abord un fichier dans Détection de fraude.")
        return
    try:
        if batch["stamp"] != model_stamp():
            raise ValueError("Le modèle a changé.")
    except (OSError, ValueError):
        st.session_state.pop("fg_batch", None)
        st.warning("Le modèle a changé ou n'est plus disponible. Relancez l'analyse.")
        return
    result = batch["result"]
    total = len(result)
    suspicious = result.loc[result["Prediction"] == 1]
    normal_count = total - len(suspicious)
    st.caption(f"Fichier analysé : {batch['filename']}")
    a, b, c, d = st.columns(4)
    a.metric("Transactions analysées", f"{total:,}")
    b.metric("Normales prédites", f"{normal_count:,}")
    c.metric("Suspectes prédites", f"{len(suspicious):,}")
    d.metric("Taux d'alertes", f"{len(suspicious) / total:.2%}")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Répartition des prédictions")
        st.bar_chart(pd.DataFrame({"Classe": ["Normales", "Suspectes"],
                                   "Transactions": [normal_count, len(suspicious)]}),
                     x="Classe", y="Transactions")
    with right:
        st.markdown("#### Distribution des montants signalés")
        if suspicious.empty:
            st.info("Aucune transaction suspecte dans ce lot.")
        else:
            bins = min(10, max(1, suspicious["Amount"].nunique()))
            counts = pd.cut(suspicious["Amount"], bins=bins,
                            duplicates="drop").value_counts(sort=False)
            amounts = pd.DataFrame({"Montant": counts.index.astype(str),
                                    "Transactions": counts.to_numpy()})
            st.bar_chart(amounts, x="Montant", y="Transactions")
    st.markdown("### Transactions")
    only_suspicious = st.checkbox("Afficher uniquement les transactions suspectes", value=True)
    view = suspicious if only_suspicious else result
    view = view.sort_values("Score_risque", ascending=False)
    cols = ["Time", "Amount", "Prediction", "Statut", "Score_risque"]
    if "Class" in view.columns:
        cols.append("Class")
    st.dataframe(view[cols], hide_index=True, width="stretch",
                 column_config={"Score_risque": st.column_config.ProgressColumn(
                     "Score de risque", min_value=0.0, max_value=1.0, format="%.3f"),
                     "Class": st.column_config.NumberColumn("Classe réelle (fichier)")})
    st.caption("Score entre 0 et 1, non calibré. Les alertes sont les prédictions "
               "du modèle, pas des fraudes confirmées. La colonne Class, si présente, "
               "n'a pas été utilisée pour prédire.")
    a, b = st.columns(2)
    a.download_button("Exporter toutes les prédictions", csv_bytes(result),
                      file_name="fraudguard_predictions.csv", mime="text/csv")
    b.download_button("Exporter les transactions suspectes", csv_bytes(suspicious),
                      file_name="fraudguard_alertes.csv", mime="text/csv",
                      disabled=suspicious.empty)


def performance():
    st.title("Performance du modèle")
    st.caption("Résultats historiques de la phase 05, sur le Test original. "
               "Ils sont indépendants du CSV importé.")
    manifest_path = METRICS / "evaluation_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("best_model_sha256")
        if expected and MODEL_PATH.is_file():
            actual = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
            if actual.lower() != str(expected).lower():
                st.warning("Le fichier du modèle ne correspond pas à l'empreinte "
                           "de l'évaluation historique.")
            else:
                st.success("Le fichier correspond au modèle évalué (empreinte SHA-256).")
    except (OSError, ValueError, AttributeError):
        pass
    metrics, m = read_metrics()
    if m is not None:
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{m['accuracy']:.2%}")
        b.metric("Precision", f"{m['precision']:.2%}")
        c.metric("Recall", f"{m['recall']:.2%}")
        d.metric("F1-score", f"{m['f1']:.2%}")
        a, b = st.columns(2)
        a.metric("Average Precision", f"{m['average_precision']:.2%}")
        b.metric("ROC-AUC", f"{m['roc_auc']:.2%}")
        a, b, c, d = st.columns(4)
        a.metric("Vrais négatifs", f"{int(m['tn']):,}")
        b.metric("Faux positifs", int(m["fp"]))
        c.metric("Faux négatifs", int(m["fn"]))
        d.metric("Vrais positifs", int(m["tp"]))
        st.markdown("### Comparaison des modèles")
        fields = ["accuracy", "precision", "recall", "f1", "average_precision", "roc_auc"]
        table = metrics.set_index("model")[fields].copy()
        table.index = table.index.map(lambda name: NAMES.get(name, name))
        table = (100 * table).round(2)
        table.columns = ["Accuracy (%)", "Precision (%)", "Recall (%)",
                         "F1 (%)", "AP (%)", "ROC-AUC (%)"]
        st.dataframe(table, width="stretch")
        st.bar_chart(table[["Precision (%)", "Recall (%)", "F1 (%)"]])
        st.caption("Le modèle a été choisi en validation croisée sur le Train, "
                   "et non à partir de ces résultats Test.")
    st.markdown("### Visualisations de l'évaluation")
    confusion, roc, pr = st.tabs(["Matrice de confusion", "Courbe ROC", "Precision–Recall"])
    with confusion:
        show_figure("best_model_confusion_matrix.png", "Matrice de confusion du modèle sélectionné")
    with roc:
        show_figure("test_roc_curves.png", "Courbes ROC des modèles")
    with pr:
        show_figure("test_precision_recall_curves.png", "Courbes Precision–Recall")

    st.info("Limites : classes très déséquilibrées, observation sur environ 48 heures "
            "et variables anonymisées propres au dataset. Ce prototype ne constitue "
            "pas un dispositif bancaire de production.")


with st.sidebar:
    st.title("FraudGuard")
    st.caption("Projet de fin de module · Python Avancé")
    page = st.radio("Navigation", ["Accueil", "Détection de fraude", "Résultats", "Performance"])
    st.divider()
    st.caption("Master MD3SI · 2026–2027")
    st.caption("Modèle sauvegardé — aucun réentraînement")

{"Accueil": home, "Détection de fraude": detection,
 "Résultats": results, "Performance": performance}[page]()
